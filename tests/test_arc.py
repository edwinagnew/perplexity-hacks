"""perplex.evals.arc scoring logic on CPU with a stub tokenizer and a stub bigram model (no downloads)."""

import math
from types import SimpleNamespace

import pytest
import torch

from perplex.evals import arc as ea

V = 256


class CharTok:
    """One token per character (ord, ascii)."""

    def __call__(self, s, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in s]}


class MergeTok(CharTok):
    """Merges ': ' into one token 200, so the full string's prefix differs from the prompt's tokens."""

    def __call__(self, s, add_special_tokens=False):
        ids, i = [], 0
        while i < len(s):
            if s[i : i + 2] == ": ":
                ids.append(200)
                i += 2
            else:
                ids.append(ord(s[i]))
                i += 1
        return {"input_ids": ids}


class BigramModel:
    """logits[b,t] = table[input_ids[b,t]]: depends only on the current token (so padding is irrelevant)."""

    def __init__(self, table):
        self.table = table

    def __call__(self, input_ids, attention_mask):
        return SimpleNamespace(logits=self.table[input_ids])


def make_table(seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(V, V, generator=g) * 2


def ref_logprob(table, ids, n_ctx):
    lp = torch.log_softmax(table, -1)
    return sum(lp[ids[t - 1], ids[t]].item() for t in range(n_ctx, len(ids)))


def test_parse_answer_key():
    assert ea.parse_answer_key("A", ["A", "B", "C", "D"]) == 0
    assert ea.parse_answer_key("D", ["A", "B", "C", "D"]) == 3
    assert ea.parse_answer_key("E", ["A", "B", "C", "D", "E"]) == 4
    assert ea.parse_answer_key("3", ["1", "2", "3", "4"]) == 2
    assert ea.parse_answer_key(2, ["1", "2", "3"]) == 1  # int key
    assert ea.parse_answer_key("2", ["A", "B", "C"]) == 1  # digit key, letter labels
    assert ea.parse_answer_key("C", ["1", "2", "3"]) == 2  # letter key, digit labels
    with pytest.raises(ValueError):
        ea.parse_answer_key("F", ["A", "B", "C"])


def test_encode_pair_prefix_and_fallback():
    ids, n = ea.encode_pair(CharTok(), "Q:", " ab")
    assert ids == [ord(c) for c in "Q: ab"] and n == 2
    # MergeTok: full "Q: ab" -> [Q,200,a,b]; prompt "Q:" -> [Q,:]; prefix mismatch -> separate tokenization
    ids, n = ea.encode_pair(MergeTok(), "Q:", " ab")
    assert ids == [ord("Q"), ord(":"), ord(" "), ord("a"), ord("b")] and n == 2


def test_scoring_masks_continuation_and_picks_argmax():
    table = make_table()
    items = [
        {"id": "x", "question": "q1", "texts": ["aa", "b", "cccc"], "labels": ["A", "B", "C"], "answer_idx": 0},
        {"id": "y", "question": "longer question here", "texts": ["d", "ee", "f", "gg", "h"],
         "labels": list("ABCDE"), "answer_idx": 3},
    ]
    reqs = ea.build_requests(CharTok(), items)
    assert len(reqs) == 8
    ea.score_requests(BigramModel(table), reqs, bs=3, pad_id=0, device="cpu")  # bs=3 forces mixed-length padding
    for r in reqs:
        assert r["logprob"] == pytest.approx(ref_logprob(table, r["ids"], r["n_ctx"]), abs=1e-4)
    assert reqs[0]["nbytes"] == 3  # the leading space counts
    m, rows = ea.aggregate(items, reqs)
    assert m["n"] == 2
    for row, group in zip(rows, (reqs[:3], reqs[3:])):
        assert row["pred"] == max(range(len(group)), key=lambda k: group[k]["logprob"])
        norm = [r["logprob"] / r["nbytes"] for r in group]
        assert row["pred_norm"] == max(range(len(norm)), key=norm.__getitem__)


def test_expected_answer_chosen_and_stderr():
    table = torch.full((V, V), -10.0)
    for a, b in zip(" right", " right"[1:]):
        table[ord(a), ord(b)] = 10.0
    table[ord(":"), ord(" ")] = 10.0
    items = [{"id": str(i), "question": "q", "texts": ["wrong", "right", "other"], "labels": ["A", "B", "C"],
              "answer_idx": 1 if i < 3 else 0} for i in range(4)]
    reqs = ea.build_requests(CharTok(), items)
    ea.score_requests(BigramModel(table), reqs, bs=5, pad_id=0, device="cpu")
    m, rows = ea.aggregate(items, reqs)
    assert [r["pred"] for r in rows] == [1, 1, 1, 1]
    assert m["acc"] == 0.75 and m["acc_norm"] == 0.75
    assert m["acc_stderr"] == pytest.approx(math.sqrt(0.75 * 0.25 / 4))
