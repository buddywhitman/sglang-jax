"""Pure-Python suffix tree for SuffixDecoding (no JAX dependency).

This module is intentionally JAX-free so it can be imported and tested
without a GPU or JAX installation.  ``suffix_draft_worker.py`` imports
from here and adds the sglang-jax ``BaseDraftWorker`` integration.
"""

from __future__ import annotations

from dataclasses import dataclass, field


class _SuffixTreeNode:
    __slots__ = ("children", "suffix_link", "start", "end", "count")

    def __init__(self, start: int, end: int | None = None):
        self.children: dict[int, _SuffixTreeNode] = {}
        self.suffix_link: _SuffixTreeNode | None = None
        self.start = start
        self.end = end
        self.count = 0


class SuffixTree:
    """Online suffix tree for integer token sequences.

    Supports incremental insertion (one token at a time) and suffix lookup
    (find continuations matching the last k tokens of the current context).

    Parameters
    ----------
    max_nodes:
        Hard cap on total node count.
    """

    def __init__(self, max_nodes: int = 500_000):
        self._max_nodes = max_nodes
        self._tokens: list[int] = []
        self._root = _SuffixTreeNode(start=-1, end=-1)
        self._root.suffix_link = self._root
        self._node_count = 1

    def insert_token(self, token: int) -> None:
        """Append *token* to the tree (online update)."""
        self._tokens.append(token)
        if len(self._tokens) % 256 == 0 or len(self._tokens) <= 4:
            self._rebuild()

    def _rebuild(self) -> None:
        """Rebuild as a suffix trie (O(n^2) time and space).

        Every suffix i is inserted in full, so lookup works correctly:
        following the path matching context[start:] from root always
        reaches a node whose children are the valid next tokens.
        """
        tokens = self._tokens
        n = len(tokens)
        self._root = _SuffixTreeNode(start=-1, end=-1)
        self._root.suffix_link = self._root
        self._node_count = 1

        for i in range(n):
            node = self._root
            for j in range(i, n):
                tok = tokens[j]
                if tok not in node.children:
                    new_node = _SuffixTreeNode(start=j, end=n)
                    node.children[tok] = new_node
                    self._node_count += 1
                node = node.children[tok]
                node.count += 1

    def lookup(
        self,
        context: list[int],
        max_spec_len: int = 8,
        top_k_candidates: int = 4,
    ) -> list[list[int]]:
        """Return up to *top_k_candidates* candidate continuations."""
        if not context or not self._tokens:
            return []

        best_node = self._root
        best_depth = 0

        for start in range(len(context) - 1, -1, -1):
            node = self._root
            matched = 0
            for ci in range(start, len(context)):
                tok = context[ci]
                if tok in node.children:
                    node = node.children[tok]
                    matched += 1
                else:
                    break
            if matched > best_depth:
                best_depth = matched
                best_node = node

        if best_depth == 0:
            return []

        candidates: list[tuple] = []

        def _dfs(node: _SuffixTreeNode, prefix: list[int]) -> None:
            if len(candidates) >= top_k_candidates:
                return
            if len(prefix) >= max_spec_len:
                candidates.append((node.count, list(prefix)))
                return
            if not node.children:
                candidates.append((node.count, list(prefix)))
                return
            for tok, child in sorted(node.children.items(), key=lambda kv: -kv[1].count):
                if len(candidates) >= top_k_candidates:
                    break
                _dfs(child, prefix + [tok])

        _dfs(best_node, [])
        candidates.sort(key=lambda x: -x[0])
        return [c for _, c in candidates]


@dataclass
class _ReqSuffixState:
    per_req_tree: SuffixTree = field(default_factory=lambda: SuffixTree(max_nodes=50_000))
    output_tokens: list[int] = field(default_factory=list)
