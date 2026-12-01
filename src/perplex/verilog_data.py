"""Dedup of Verilog training rows against the eval items (VerilogEval spec-to-rtl and RTLLM; scripts/prep_codev.py).

Shingles: word 8-grams of the eval description and identifier/number/punctuation 6-grams of the eval reference code;
containment = the fraction of the eval item's shingles found in the training row. A training row is dropped if any
eval item reaches ``threshold`` on either side.
"""

from __future__ import annotations

import re

WORD = re.compile(r"[A-Za-z0-9_]+")
CODE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+'?[bdhoBDHO]?[0-9a-fA-FxXzZ_]*|[^\sA-Za-z0-9_]")
NW, NC = 8, 6


def shingles(toks: list[str], n: int) -> set[int]:
    return {hash(tuple(toks[i : i + n])) for i in range(len(toks) - n + 1)}


def words(s: str) -> list[str]:
    return [w.lower() for w in WORD.findall(s)]


def code_toks(s: str) -> list[str]:
    s = re.sub(r"//[^\n]*|/\*.*?\*/", " ", s, flags=re.S)
    return CODE.findall(s)


class EvalOverlap:
    """Inverted index of the eval items' shingles; ``max_containment(description, code)`` for one training row."""

    def __init__(self, items: list[dict]):
        """items: dicts with ``name``, ``prompt`` (the description) and ``code`` (the reference solution)."""
        self.names = [it["name"] for it in items]
        self.desc_n, self.code_n = [], []
        self.inv_d: dict[int, list[int]] = {}
        self.inv_c: dict[int, list[int]] = {}
        for i, it in enumerate(items):
            d, c = shingles(words(it["prompt"]), NW), shingles(code_toks(it["code"]), NC)
            self.desc_n.append(len(d))
            self.code_n.append(len(c))
            for h in d:
                self.inv_d.setdefault(h, []).append(i)
            for h in c:
                self.inv_c.setdefault(h, []).append(i)

    @staticmethod
    def _counts(inv: dict[int, list[int]], shs: set[int]) -> dict[int, int]:
        cnt: dict[int, int] = {}
        for h in shs:
            for i in inv.get(h, ()):
                cnt[i] = cnt.get(i, 0) + 1
        return cnt

    def hits(self, description: str, code: str, threshold: float = 0.5) -> list[tuple[str, str, float]]:
        """(eval item, "desc"|"code", containment) for every side with containment >= threshold."""
        out = []
        for side, inv, sizes, text_shs in (
            ("desc", self.inv_d, self.desc_n, shingles(words(description), NW)),
            ("code", self.inv_c, self.code_n, shingles(code_toks(code), NC)),
        ):
            for i, v in self._counts(inv, text_shs).items():
                if sizes[i] and v / sizes[i] >= threshold:
                    out.append((self.names[i], side, v / sizes[i]))
        return out
