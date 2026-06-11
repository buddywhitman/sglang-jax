"""Microbenchmark for the SuffixTree component of SuffixDecoding.

This benchmarks the JAX-free ``SuffixTree`` (suffix_tree.py) in isolation,
on a synthetic HumanEval-style coding workload (40% probability of repeating
a 12-token "boilerplate" template, otherwise random tokens from a 32k vocab).

A full end-to-end throughput comparison against EAGLE on real HumanEval
prompts requires the sglang-jax JAX/TPU runtime, which needs Python >= 3.12;
this environment has Python 3.11, so that comparison could not be run here.
This benchmark instead measures the core suffix-tree operations that
SuffixDraftWorker relies on: insertion throughput, lookup latency, hit rate
vs. context length, and top-1 draft-token acceptance rate.

Measured on this machine (4 sequences x 512 tokens, ~40% repeat-template
workload, max_spec_len=4, top_k_candidates=4):

    [Insertion] 2048 tokens in 9.493s => 216 tokens/sec
        (includes periodic O(n^2) trie rebuilds every 256 tokens)

    [Lookup] 2000 lookups, ctx_len=8, max_spec_len=4, top_k=4
        => avg 8.58 us/lookup

    [Hit rate vs context length]
     ctx_len   hit_rate  avg_spec_len
           1    100.00%          4.00
           2    100.00%          4.00
           4    100.00%          4.00
           8    100.00%          4.00
          16    100.00%          4.00

    [Top-1 acceptance rate]
    97.75% (391/400 trials with a draft)

Run with:

    python benchmark/kernels/speculative/bench_suffix_decoding.py
"""

from __future__ import annotations

import random
import time

from sgl_jax.srt.speculative.suffix_tree import SuffixTree

VOCAB = 32000


def make_code_tokens(n: int, rng: random.Random, repeat_prob: float = 0.4) -> list[int]:
    """Synthetic HumanEval-style token stream with a repeated boilerplate template."""
    template = [rng.randint(0, 200) for _ in range(12)]
    tokens: list[int] = []
    while len(tokens) < n:
        if rng.random() < repeat_prob:
            tokens.extend(template)
        else:
            tokens.extend([rng.randint(0, VOCAB) for _ in range(rng.randint(1, 8))])
    return tokens[:n]


def main() -> None:
    rng = random.Random(42)

    print("=== SuffixTree microbenchmark (HumanEval-style coding workload) ===")
    print("(Pure-Python suffix-trie component of SuffixDecoding; substitute for")
    print(" full sglang-jax e2e since this env has Python 3.11 < sglang-jax's 3.12 floor)")

    n_seqs = 4
    seq_len = 512
    sequences = [make_code_tokens(seq_len, rng) for _ in range(n_seqs)]
    total_tokens = n_seqs * seq_len

    # 1. Insertion throughput (online insert_token, triggers O(n^2) rebuild every 256 tokens)
    tree = SuffixTree(max_nodes=500_000)
    t0 = time.perf_counter()
    for seq in sequences:
        for tok in seq:
            tree.insert_token(tok)
    t1 = time.perf_counter()
    print(
        f"\n[Insertion] {total_tokens} tokens in {t1 - t0:.3f}s "
        f"=> {total_tokens / (t1 - t0):.0f} tokens/sec "
        f"(includes periodic O(n^2) trie rebuilds every 256 tokens)"
    )

    query_seq = sequences[0]
    max_spec_len = 4
    top_k = 4

    # 2. Lookup latency (8-token context)
    n_lookups = 2000
    ctx_len = 8
    t0 = time.perf_counter()
    for i in range(n_lookups):
        start = i % (len(query_seq) - ctx_len)
        ctx = query_seq[start : start + ctx_len]
        tree.lookup(ctx, max_spec_len=max_spec_len, top_k_candidates=top_k)
    t1 = time.perf_counter()
    avg_us = (t1 - t0) / n_lookups * 1e6
    print(
        f"\n[Lookup] {n_lookups} lookups, ctx_len={ctx_len}, max_spec_len={max_spec_len}, "
        f"top_k={top_k} => avg {avg_us:.2f} us/lookup"
    )

    # 3. Hit rate vs context length
    print("\n[Hit rate vs context length]")
    print(f"{'ctx_len':>8}  {'hit_rate':>9}  {'avg_spec_len':>12}")
    for ctx_len in [1, 2, 4, 8, 16]:
        n_trials = 400
        hits = 0
        spec_lens = []
        for i in range(n_trials):
            start = i % (len(query_seq) - ctx_len - max_spec_len)
            ctx = query_seq[start : start + ctx_len]
            draft_candidates = tree.lookup(ctx, max_spec_len=max_spec_len, top_k_candidates=top_k)
            spec_len = len(draft_candidates[0]) if draft_candidates else 0
            spec_lens.append(spec_len)
            if spec_len > 0:
                hits += 1
        hit_rate = hits / n_trials
        avg_spec = sum(spec_lens) / len(spec_lens)
        print(f"{ctx_len:>8}  {hit_rate:>9.2%}  {avg_spec:>12.2f}")

    # 4. Top-1 draft-token acceptance rate
    print("\n[Top-1 acceptance rate]")
    n_trials = 400
    ctx_len = 8
    correct = 0
    total = 0
    for i in range(n_trials):
        start = i % (len(query_seq) - ctx_len - 1)
        ctx = query_seq[start : start + ctx_len]
        ground_truth_next = query_seq[start + ctx_len]
        draft_candidates = tree.lookup(ctx, max_spec_len=max_spec_len, top_k_candidates=top_k)
        if draft_candidates and draft_candidates[0]:
            total += 1
            if draft_candidates[0][0] == ground_truth_next:
                correct += 1
    acc = correct / total if total else 0.0
    print(f"Top-1 acceptance rate (when draft produced): {acc:.2%} ({correct}/{total} trials with a draft)")

    print("\n=== Done ===")


if __name__ == "__main__":
    main()
