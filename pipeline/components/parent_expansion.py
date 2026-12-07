from __future__ import annotations

from collections import defaultdict

ID_PREFIX = "parent"


def group_consecutive(
    chunk_ids: list[str], group_size: int
) -> dict[str, tuple[str, ...]]:
    by_doc: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for cid in chunk_ids:
        doc_id, _, index = cid.rpartition("::")
        if not doc_id or not index.isdigit():
            continue
        by_doc[doc_id].append((int(index), cid))

    parents: dict[str, tuple[str, ...]] = {}
    for doc_id, entries in sorted(by_doc.items()):
        entries.sort()
        for start in range(0, len(entries), group_size):
            members = [cid for _, cid in entries[start : start + group_size]]
            if len(members) < 2:
                continue
            parents[f"{ID_PREFIX}::{doc_id}::{start // group_size}"] = tuple(members)
    return parents


class ParentExpansionAugment:

    def __init__(self, group_size: int = 2, separator: str = "\n\n") -> None:
        if group_size < 2:
            raise ValueError(
                f"group_size must be at least 2 — a parent of one child is just the "
                f"child, and adds a duplicate index entry. Got {group_size}"
            )
        self._group_size = group_size
        self._separator = separator
        self.attribution: dict[str, tuple[str, ...]] = {}

    @property
    def expected_fanout(self) -> float:
        if not self.attribution:
            return float(self._group_size)
        total = sum(len(v) for v in self.attribution.values())
        return total / len(self.attribution)

    def augment(self, chunks: dict[str, str]) -> dict[str, str]:
        self.attribution = group_consecutive(list(chunks), self._group_size)
        out = dict(chunks)
        for parent_id, children in self.attribution.items():
            out[parent_id] = self._separator.join(chunks[c] for c in children)
        return out
