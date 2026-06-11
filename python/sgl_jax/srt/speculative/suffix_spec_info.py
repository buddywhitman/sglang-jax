"""Speculative decode state containers for SuffixDecoding.

``SuffixDraftInput`` — passed through ``ModelWorkerBatch.spec_info_padded``
during the draft phase.  Contains the draft tokens proposed by the suffix tree
and their valid lengths (remainder padded with eos_token_id).

``SuffixVerifyInput`` — passed during the verify phase.  Wraps the draft
tokens in the flat layout expected by the tree-verify kernel.

Both classes implement the ``SpecInput`` protocol defined in spec_info.py.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SuffixDraftInput:
    """Draft-phase spec info for SuffixDecoding.

    Parameters
    ----------
    draft_tokens:
        ``(batch_size, max_spec_len)`` int32 array of proposed tokens.
        Positions beyond ``valid_lengths[i]`` are filled with eos_token_id.
    valid_lengths:
        ``(batch_size,)`` int32 array — how many tokens in each row are valid
        proposals (not padding).
    max_spec_len:
        Static maximum speculation length (must match array shape).
    """

    draft_tokens: np.ndarray  # (bs, max_spec_len)
    valid_lengths: np.ndarray  # (bs,)
    max_spec_len: int

    # ---- SpecInput protocol ------------------------------------------------

    def is_draft_input(self) -> bool:
        return True

    def is_verify_input(self) -> bool:
        return False

    def get_spec_adjust_token_coefficient(self) -> int:
        return self.max_spec_len

    def get_logical_token_num(self, bs: int) -> np.ndarray:
        return self.valid_lengths[:bs].astype(np.int32)

    def get_allocated_token_num(self) -> np.ndarray | None:
        return self.valid_lengths

    def get_verify_token_num(self, bs: int) -> int:
        return int(self.valid_lengths[:bs].sum())

    def filter_batch(self, new_indices: np.ndarray, has_been_filtered: bool = True) -> None:
        self.draft_tokens = self.draft_tokens[new_indices]
        self.valid_lengths = self.valid_lengths[new_indices]

    def merge_batch(self, other: SuffixDraftInput) -> None:
        self.draft_tokens = np.concatenate([self.draft_tokens, other.draft_tokens], axis=0)
        self.valid_lengths = np.concatenate([self.valid_lengths, other.valid_lengths])

    def to_verify_input(self, seq_lens: np.ndarray) -> SuffixVerifyInput:
        """Convert draft input to verify input after appending to context."""
        return SuffixVerifyInput(
            draft_tokens=self.draft_tokens,
            valid_lengths=self.valid_lengths,
            seq_lens=seq_lens,
            max_spec_len=self.max_spec_len,
        )


@dataclass
class SuffixVerifyInput:
    """Verify-phase spec info for SuffixDecoding.

    Wraps the draft tokens in a flat layout for the greedy-verify kernel.
    XLA requires all shapes to be static: ``draft_tokens`` always has shape
    ``(batch_size, max_spec_len)``; ``valid_lengths`` carries the dynamic
    information as a host-side scalar per request.
    """

    draft_tokens: np.ndarray  # (bs, max_spec_len) — padded to static shape
    valid_lengths: np.ndarray  # (bs,)
    seq_lens: np.ndarray  # (bs,) — current context lengths
    max_spec_len: int

    # ---- SpecInput protocol ------------------------------------------------

    def is_draft_input(self) -> bool:
        return False

    def is_verify_input(self) -> bool:
        return True

    def get_spec_adjust_token_coefficient(self) -> int:
        return self.max_spec_len

    def get_logical_token_num(self, bs: int) -> np.ndarray:
        return self.valid_lengths[:bs].astype(np.int32)

    def get_allocated_token_num(self) -> np.ndarray | None:
        return self.valid_lengths

    def get_verify_token_num(self, bs: int) -> int:
        return int(self.valid_lengths[:bs].sum())

    def filter_batch(self, new_indices: np.ndarray, has_been_filtered: bool = True) -> None:
        self.draft_tokens = self.draft_tokens[new_indices]
        self.valid_lengths = self.valid_lengths[new_indices]
        self.seq_lens = self.seq_lens[new_indices]

    def merge_batch(self, other: SuffixVerifyInput) -> None:
        self.draft_tokens = np.concatenate([self.draft_tokens, other.draft_tokens], axis=0)
        self.valid_lengths = np.concatenate([self.valid_lengths, other.valid_lengths])
        self.seq_lens = np.concatenate([self.seq_lens, other.seq_lens])
