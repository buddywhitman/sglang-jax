"""SuffixDecoding draft worker for sglang-jax.

Implements model-free speculative decoding via suffix trees over previously
generated output (NeurIPS 2025 Spotlight: "SuffixDecoding: Extreme Speculative
Decoding for Emerging AI Applications", Oliaro et al., Snowflake/CMU).

See ``suffix_tree.py`` for the pure-Python data structures (no JAX dependency).
See ``suffix_spec_info.py`` for the SpecInput protocol implementations.

Integration with sglang-jax
-----------------------------
``SuffixDraftWorker`` implements the ``BaseDraftWorker`` ABC.  Pass it to
``BaseSpecWorker`` in place of ``EagleDraftWorker``:

    target_worker = ModelWorker(server_args, mesh)
    draft_worker  = SuffixDraftWorker(server_args, target_worker)
    spec_worker   = BaseSpecWorker(server_args, target_worker, draft_worker)
"""

from __future__ import annotations

import logging

import numpy as np

from sgl_jax.srt.speculative.base_worker import BaseDraftWorker
from sgl_jax.srt.speculative.suffix_tree import SuffixTree, _ReqSuffixState

logger = logging.getLogger(__name__)


class SuffixDraftWorker(BaseDraftWorker):
    """Model-free draft worker using suffix trees over generated output.

    No draft model is required.  The worker maintains two suffix trees:

    - ``_global_tree``: shared across all requests in the session.
      Captures repetition between requests — key for agentic tasks where
      the same code patterns recur across LLM calls.
    - Per-request trees in ``_req_states``: handle in-context repetition
      (loops, repeated JSON patterns within a single request).

    Parameters
    ----------
    server_args:
        Standard sglang-jax server args (supplies ``eos_token_id``,
        ``speculative_num_steps``, ``speculative_num_draft_tokens``).
    target_worker:
        The full target model worker (supplies ``model_config``).
    max_global_nodes:
        Memory budget for the global suffix tree (default: 500K nodes ≈ 4MB).
    max_req_nodes:
        Memory budget per per-request suffix tree (default: 50K nodes ≈ 400KB).
    """

    def __init__(
        self,
        server_args,
        target_worker,
        max_global_nodes: int = 500_000,
        max_req_nodes: int = 50_000,
    ) -> None:
        self._server_args = server_args
        self._target_worker = target_worker

        self._max_spec_len: int = getattr(server_args, "speculative_num_steps", 8)
        self._eos_token_id: int = getattr(target_worker.model_config, "eos_token_id", 2)

        self._global_tree = SuffixTree(max_nodes=max_global_nodes)
        self._req_states: dict[int, _ReqSuffixState] = {}

        logger.info(
            "SuffixDraftWorker: max_spec_len=%d eos=%d global_nodes=%d req_nodes=%d",
            self._max_spec_len,
            self._eos_token_id,
            max_global_nodes,
            max_req_nodes,
        )

    # ---- BaseDraftWorker interface ----------------------------------------

    @property
    def draft_model_runner(self):
        return self._target_worker.model_runner

    def draft(self, model_worker_batch) -> None:
        """Propose draft tokens for all requests in the batch."""
        from sgl_jax.srt.speculative.suffix_spec_info import SuffixDraftInput

        bs = len(model_worker_batch.seq_lens)
        draft_tokens = np.full((bs, self._max_spec_len), self._eos_token_id, dtype=np.int32)
        valid_lengths = np.zeros(bs, dtype=np.int32)

        for i, req in enumerate(model_worker_batch.reqs):
            req_id = id(req)
            state = self._req_states.setdefault(req_id, _ReqSuffixState())
            context = state.output_tokens[-64:]
            if len(context) < 2:
                continue

            global_cands = self._global_tree.lookup(
                context, max_spec_len=self._max_spec_len, top_k_candidates=2
            )
            req_cands = state.per_req_tree.lookup(
                context, max_spec_len=self._max_spec_len, top_k_candidates=2
            )
            candidates = global_cands + req_cands

            if candidates:
                best = candidates[0]
                length = min(len(best), self._max_spec_len)
                draft_tokens[i, :length] = best[:length]
                valid_lengths[i] = length

        model_worker_batch.spec_info_padded = SuffixDraftInput(
            draft_tokens=draft_tokens,
            valid_lengths=valid_lengths,
            max_spec_len=self._max_spec_len,
        )

    def draft_extend_for_prefill(self, model_worker_batch, hidden_states, next_token_ids) -> None:
        tokens = np.asarray(next_token_ids).flatten().tolist()
        self._record_tokens(model_worker_batch, tokens)

    def draft_extend_for_decode(self, model_worker_batch, batch_output) -> None:
        tokens = np.asarray(batch_output.next_token_ids).flatten().tolist()
        self._record_tokens(model_worker_batch, tokens)

    # ---- Internal helpers --------------------------------------------------

    def _record_tokens(self, model_worker_batch, tokens: list[int]) -> None:
        for tok in tokens:
            self._global_tree.insert_token(tok)

        for i, req in enumerate(model_worker_batch.reqs):
            req_id = id(req)
            state = self._req_states.setdefault(req_id, _ReqSuffixState())
            if i < len(tokens):
                tok = tokens[i]
                state.output_tokens.append(tok)
                state.per_req_tree.insert_token(tok)

    def evict_request(self, req_id: int) -> None:
        self._req_states.pop(req_id, None)
