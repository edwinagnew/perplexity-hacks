"""GSM8K test (1,319) for base models with HF ``generate``: the standard 8-shot chain-of-thought prompt.

Protocol (as lm-eval-harness ``gsm8k_cot``, Wei et al. 2022 exemplars):
- Prompt: the eight Wei et al. exemplars, each "Q: {question}\\nA: {chain}. The answer is {n}.\\n\\n", then
  "Q: {question}\\nA:". No chat template.
- Generation stops at EOS, at "Q:" or at a blank line ("\\n\\n"); the text is cut at the earliest of them. The
  exemplars are one paragraph each, so a blank line ends the answer.
- Answer: the last "The answer is N" in the cut text ("strict"); else the last number in it ("flexible"). Primary
  accuracy uses strict, falling back to flexible; strict-only accuracy is reported too.
- Numbers are compared after dropping commas, "$" and a trailing ".", as floats (|diff| < 1e-6). Gold is the text after
  "####" in the dataset answer.
- Accuracy with a percentile bootstrap 95% CI (perplex.evals.math500.bootstrap_ci) and the binomial SE.
"""

from __future__ import annotations

import json
import os
import re
import time

import numpy as np

from perplex.evals.generate import generate_sorted
from perplex.evals.math500 import bootstrap_ci

FEWSHOT = [
    ("There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are done, there "
     "will be 21 trees. How many trees did the grove workers plant today?",
     "There are 15 trees originally. Then there were 21 trees after some more were planted. So there must have been "
     "21 - 15 = 6. The answer is 6."),
    ("If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?",
     "There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5. The answer is 5."),
    ("Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?",
     "Originally, Leah had 32 chocolates. Her sister had 42. So in total they had 32 + 42 = 74. After eating 35, they "
     "had 74 - 35 = 39. The answer is 39."),
    ("Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. How many lollipops did Jason "
     "give to Denny?",
     "Jason started with 20 lollipops. Then he had 12 after giving some to Denny. So he gave Denny 20 - 12 = 8. The "
     "answer is 8."),
    ("Shawn has five toys. For Christmas, he got two toys each from his mom and dad. How many toys does he have now?",
     "Shawn started with 5 toys. If he got 2 toys each from his mom and dad, then that is 4 more toys. 5 + 4 = 9. The "
     "answer is 9."),
    ("There were nine computers in the server room. Five more computers were installed each day, from monday to "
     "thursday. How many computers are now in the server room?",
     "There were originally 9 computers. For each of 4 days, 5 more computers were added. So 5 * 4 = 20 computers were "
     "added. 9 + 20 is 29. The answer is 29."),
    ("Michael had 58 golf balls. On tuesday, he lost 23 golf balls. On wednesday, he lost 2 more. How many golf balls "
     "did he have at the end of wednesday?",
     "Michael started with 58 golf balls. After losing 23 on tuesday, he had 58 - 23 = 35. After losing 2 more, he had "
     "35 - 2 = 33 golf balls. The answer is 33."),
    ("Olivia has $23. She bought five bagels for $3 each. How much money does she have left?",
     "Olivia had 23 dollars. 5 bagels for 3 dollars each will be 5 x 3 = 15 dollars. So she has 23 - 15 dollars left. "
     "23 - 15 is 8. The answer is 8."),
]
STOPS = ["Q:", "\n\n"]


def build_prompt(question: str) -> str:
    shots = "".join(f"Q: {q}\nA: {a}\n\n" for q, a in FEWSHOT)
    return f"{shots}Q: {question}\nA:"


def load_gsm8k(path: str | None = None) -> list[dict]:
    """The prepared JSONL ({question, answer, gold}) if it exists, else openai/gsm8k (main, test) from the hub."""
    if path and os.path.exists(path):
        with open(path) as f:
            return [json.loads(line) for line in f if line.strip()]
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="test")
    return [{"idx": i, "question": r["question"], "answer": r["answer"], "gold": gold_of(r["answer"])}
            for i, r in enumerate(ds)]


def gold_of(answer: str) -> str:
    return answer.split("####")[-1].strip().replace(",", "")


_STRICT_RE = re.compile(r"The answer is \$?(-?[0-9][0-9,]*(?:\.[0-9]+)?)", re.IGNORECASE)
_NUM_RE = re.compile(r"-?\$?[0-9][0-9,]*(?:\.[0-9]+)?")


def _to_float(s: str) -> float | None:
    s = s.replace(",", "").replace("$", "").rstrip(".")
    try:
        return float(s)
    except ValueError:
        return None


def extract(text: str) -> tuple[str | None, str]:
    """(number string, method): 'strict' (last "The answer is N"), 'flexible' (last number) or 'none'."""
    m = _STRICT_RE.findall(text)
    if m:
        return m[-1], "strict"
    m = _NUM_RE.findall(text)
    if m:
        return m[-1], "flexible"
    return None, "none"


def grade(text: str, gold: str) -> dict:
    ans, method = extract(text)
    g, p = _to_float(gold), (_to_float(ans) if ans is not None else None)
    correct = g is not None and p is not None and abs(g - p) < 1e-6
    return {"extracted": ans, "extract_method": method, "correct": correct,
            "correct_strict": correct and method == "strict"}


def eval_gsm8k(model, tokenizer, items: list[dict], sampling: dict, batch_size: int = 64, max_new_tokens: int = 512,
               junk_ids: set[int] | None = None, rank_factory=None) -> dict:
    """Accuracy, CI and per-item records; with ``junk_ids``, the generated ids in that set are counted per item."""
    prompts = [build_prompt(it["question"]) for it in items]
    t0 = time.time()
    gens = generate_sorted(model, tokenizer, prompts, batch_size, max_new_tokens, STOPS, sampling,
                           rank_factory=rank_factory, keep_ids=True, label="gsm8k")
    gen_seconds = time.time() - t0
    records = []
    for it, g in zip(items, gens):
        rec = {"idx": it["idx"], "question": it["question"], "gold": it["gold"], **g, **grade(g["generation"], it["gold"])}
        if junk_ids is not None:
            rec["junk_ids"] = [t for t in g["token_ids"] if t in junk_ids]
            rec["n_junk"] = len(rec["junk_ids"])
        records.append(rec)
    correct = [r["correct"] for r in records]
    n = len(records)
    acc = float(np.mean(correct)) if n else float("nan")
    lo, hi = bootstrap_ci(correct)
    methods: dict[str, dict[str, int]] = {}
    for r in records:
        m = methods.setdefault(r["extract_method"], {"n": 0, "correct": 0})
        m["n"] += 1
        m["correct"] += int(r["correct"])
    out = {
        "accuracy": acc,
        "se": float(np.sqrt(acc * (1 - acc) / n)) if n else float("nan"),
        "ci95": [lo, hi],
        "accuracy_strict": float(np.mean([r["correct_strict"] for r in records])) if n else float("nan"),
        "n": n,
        "n_correct": int(sum(correct)),
        "extract_methods": methods,
        "n_hit_max_tokens": sum(r["hit_max_tokens"] for r in records),
        "mean_gen_tokens": float(np.mean([r["n_gen_tokens"] for r in records])) if n else float("nan"),
        "generation_seconds": gen_seconds,
        "seconds_per_100": gen_seconds / n * 100 if n else float("nan"),
        "records": records,
    }
    if junk_ids is not None:
        n_tok = sum(len(r["token_ids"]) for r in records)
        n_j = sum(r["n_junk"] for r in records)
        out["junk"] = {"n_junk_tokens": n_j, "n_gen_tokens": n_tok, "fraction": n_j / n_tok if n_tok else 0.0,
                       "n_gens_with_junk": sum(r["n_junk"] > 0 for r in records),
                       "count": "generated token ids in J (junk.json), counted directly, not re-tokenised"}
    return out
