"""Tests for SuffixDecoding drafter — no GPU required."""

import os
import sys

# Ensure the sgl_jax package root is on sys.path
_python_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
if _python_dir not in sys.path:
    sys.path.insert(0, _python_dir)
# Also add the parent of this directory (where sgl_jax package lives)
_pkg_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _pkg_dir not in sys.path:
    sys.path.insert(0, _pkg_dir)

import numpy as np  # noqa: E402

# Import from suffix_tree.py — no JAX dependency, runs without GPU
from sgl_jax.srt.speculative.suffix_tree import SuffixTree  # noqa: E402


class TestSuffixTree:

    def test_empty_tree_returns_no_candidates(self):
        tree = SuffixTree()
        assert tree.lookup([1, 2, 3]) == []

    def test_single_insert_lookup(self):
        tree = SuffixTree()
        for tok in [10, 20, 30, 40]:
            tree.insert_token(tok)
        cands = tree.lookup([10, 20, 30], max_spec_len=4)
        # Should find [40] as a continuation
        assert any(40 in c for c in cands)

    def test_repeated_pattern_lookup(self):
        """A recurring pattern should be proposed as a candidate."""
        tree = SuffixTree()
        pattern = [1, 2, 3, 4]
        for _ in range(5):
            for tok in pattern:
                tree.insert_token(tok)

        cands = tree.lookup([1, 2, 3], max_spec_len=4)
        assert len(cands) > 0
        # The most likely continuation is [4]
        assert 4 in cands[0]

    def test_no_match_returns_empty(self):
        tree = SuffixTree()
        for tok in [1, 2, 3]:
            tree.insert_token(tok)
        # Context not in tree
        cands = tree.lookup([99, 100], max_spec_len=4)
        assert cands == []

    def test_candidate_length_bounded(self):
        tree = SuffixTree()
        for tok in range(50):
            tree.insert_token(tok)
        cands = tree.lookup([0, 1, 2], max_spec_len=5)
        for c in cands:
            assert len(c) <= 5

    def test_top_k_candidates_limit(self):
        tree = SuffixTree()
        for tok in [1, 2, 3, 4, 5, 1, 2, 6, 7, 8, 1, 2, 9, 10, 11]:
            tree.insert_token(tok)
        cands = tree.lookup([1, 2], max_spec_len=4, top_k_candidates=2)
        assert len(cands) <= 2

    def test_insertion_grows_tree(self):
        tree = SuffixTree()
        assert len(tree._tokens) == 0
        for tok in [5, 10, 15]:
            tree.insert_token(tok)
        assert len(tree._tokens) == 3


class TestSuffixDraftInput:

    def test_spec_input_protocol(self):
        from sgl_jax.srt.speculative.suffix_spec_info import SuffixDraftInput

        draft_tokens = np.full((4, 8), 2, dtype=np.int32)
        valid_lengths = np.array([3, 5, 0, 8], dtype=np.int32)
        spec_input = SuffixDraftInput(
            draft_tokens=draft_tokens,
            valid_lengths=valid_lengths,
            max_spec_len=8,
        )

        assert spec_input.is_draft_input()
        assert not spec_input.is_verify_input()
        assert spec_input.get_spec_adjust_token_coefficient() == 8
        assert spec_input.get_verify_token_num(4) == 16  # sum of valid_lengths

    def test_filter_batch(self):
        from sgl_jax.srt.speculative.suffix_spec_info import SuffixDraftInput

        draft_tokens = np.zeros((6, 4), dtype=np.int32)
        valid_lengths = np.array([1, 2, 3, 4, 5, 6], dtype=np.int32)
        spec = SuffixDraftInput(draft_tokens, valid_lengths, max_spec_len=4)
        spec.filter_batch(np.array([0, 2, 4]))
        assert spec.draft_tokens.shape == (3, 4)
        assert list(spec.valid_lengths) == [1, 3, 5]

    def test_merge_batch(self):
        from sgl_jax.srt.speculative.suffix_spec_info import SuffixDraftInput

        a = SuffixDraftInput(
            np.zeros((2, 4), dtype=np.int32),
            np.array([2, 3], dtype=np.int32),
            max_spec_len=4,
        )
        b = SuffixDraftInput(
            np.ones((3, 4), dtype=np.int32),
            np.array([1, 4, 2], dtype=np.int32),
            max_spec_len=4,
        )
        a.merge_batch(b)
        assert a.draft_tokens.shape == (5, 4)
        assert len(a.valid_lengths) == 5

    def test_to_verify_input(self):
        from sgl_jax.srt.speculative.suffix_spec_info import SuffixDraftInput

        draft_tokens = np.full((2, 8), 2, dtype=np.int32)
        valid_lengths = np.array([4, 6], dtype=np.int32)
        draft = SuffixDraftInput(draft_tokens, valid_lengths, max_spec_len=8)
        seq_lens = np.array([32, 45])
        verify = draft.to_verify_input(seq_lens)
        assert verify.is_verify_input()
        assert not verify.is_draft_input()
        np.testing.assert_array_equal(verify.seq_lens, seq_lens)
