"""MATH-500 for base models with HF ``generate`` (Minerva 4-shot prompt; any sampler of perplex.evals.samplers).

Protocol:
- Prompt: the four Minerva few-shot examples (Lewkowycz et al. 2022, as in lm-eval-harness ``minerva_math``), each
  "Problem:\\n{problem}\\n\\nSolution: {solution}" ending in "Final Answer: The final answer is $X$. I hope it is
  correct.", joined by blank lines, then "Problem:\\n{problem}\\n\\nSolution:". No chat template.
- max_new_tokens=1024, batches as perplex.evals.generate.generate_sorted (batch 32 greedy, 64 sampled in the
  reported runs). Generation stops at EOS or at the string "Problem:" (``stop_strings``), and the text is cut there.
- Answer extraction, in order: the last "final answer is $X$" (the Minerva format), else the last \\boxed{X} (or
  \\fbox{X}), else nothing. Grading: ``math_verify`` (parse + verify, gold wrapped in $...$). If math_verify cannot
  parse either side, fall back to exact match of the normalised strings. If no answer was extracted, math_verify is
  run on the whole generation (it finds the last LaTeX/boxed expression itself); this is flagged per item.
- Accuracy with a percentile bootstrap 95% CI (10,000 resamples, seed 0).
"""

from __future__ import annotations

import json
import os
import re
import time

import numpy as np

from perplex.evals.generate import generate_sorted

FEWSHOT = [
    (
        "Find the domain of the expression $\\frac{\\sqrt{x-2}}{\\sqrt{5-x}}$.",
        "The expressions inside each square root must be non-negative. Therefore, $x-2 \\ge 0$, so $x\\ge2$, and "
        "$5 - x \\ge 0$, so $x \\le 5$. Also, the denominator cannot be equal to zero, so $5-x>0$, which gives $x<5$. "
        "Therefore, the domain of the expression is $\\boxed{[2,5)}$.\n"
        "Final Answer: The final answer is $[2,5)$. I hope it is correct.",
    ),
    (
        "If $\\det \\mathbf{A} = 2$ and $\\det \\mathbf{B} = 12,$ then find $\\det (\\mathbf{A} \\mathbf{B}).$",
        "We have that $\\det (\\mathbf{A} \\mathbf{B}) = (\\det \\mathbf{A})(\\det \\mathbf{B}) = (2)(12) = "
        "\\boxed{24}.$\nFinal Answer: The final answer is $24$. I hope it is correct.",
    ),
    (
        "Terrell usually lifts two 20-pound weights 12 times. If he uses two 15-pound weights instead, how many times "
        "must Terrell lift them in order to lift the same total weight?",
        "If Terrell lifts two 20-pound weights 12 times, he lifts a total of $2\\cdot 12\\cdot20=480$ pounds of "
        "weight.  If he lifts two 15-pound weights instead for $n$ times, he will lift a total of "
        "$2\\cdot15\\cdot n=30n$ pounds of weight.  Equating this to 480 pounds, we can solve for $n$:\n"
        "\\begin{align*}\n30n&=480\\\\\n\\Rightarrow\\qquad n&=480/30=\\boxed{16}\n\\end{align*}\n"
        "Final Answer: The final answer is $16$. I hope it is correct.",
    ),
    (
        "If the system of equations\n\n\\begin{align*}\n6x-4y&=a,\\\\\n6y-9x &=b.\n\\end{align*}has a solution "
        "$(x, y)$ where $x$ and $y$ are both nonzero,\nfind $\\frac{a}{b},$ assuming $b$ is nonzero.",
        "If we multiply the first equation by $-\\frac{3}{2}$, we obtain\n\n$$6y-9x=-\\frac{3}{2}a.$$Since we also "
        "know that $6y-9x=b$, we have\n\n$$-\\frac{3}{2}a=b\\Rightarrow\\frac{a}{b}=\\boxed{-\\frac{2}{3}}.$$\n"
        "Final Answer: The final answer is $-\\frac{2}{3}$. I hope it is correct.",
    ),
]
STOP = "Problem:"


def build_prompt(problem: str) -> str:
    shots = "\n\n".join(f"Problem:\n{p}\n\nSolution: {s}" for p, s in FEWSHOT)
    return f"{shots}\n\nProblem:\n{problem}\n\nSolution:"


def load_math500(path: str | None = None) -> list[dict]:
    """The prepared JSONL if it exists, else HuggingFaceH4/MATH-500 (test split) from the hub."""
    if path and os.path.exists(path):
        with open(path) as f:
            return [json.loads(line) for line in f if line.strip()]
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    return [{k: r[k] for k in ("unique_id", "problem", "answer", "subject", "level")} for r in ds]


# ---------------------------------------------------------------- extraction and grading


def last_boxed(text: str) -> str | None:
    """Content of the last \\boxed{...} / \\fbox{...} (balanced braces), or of '\\boxed X' without braces."""
    idx = max(text.rfind("\\boxed"), text.rfind("\\fbox"))
    if idx < 0:
        return None
    rest = text[idx:]
    brace = rest.find("{")
    m = re.match(r"\\boxed (\S+)", rest)
    if m and (brace < 0 or m.end() <= brace):
        return m.group(1).rstrip("$.")
    if brace < 0:
        return None
    depth = 0
    for i in range(brace, len(rest)):
        if rest[i] == "{":
            depth += 1
        elif rest[i] == "}":
            depth -= 1
            if depth == 0:
                return rest[brace + 1 : i]
    return None


_FINAL_RE = re.compile(r"final answer is\s*\$(.+?)\$\s*\.?\s*I hope", re.IGNORECASE | re.DOTALL)
_FINAL_LOOSE_RE = re.compile(r"final answer is\s*(.+?)(?:\.\s*I hope|\n|$)", re.IGNORECASE)


def extract_answer(text: str) -> tuple[str | None, str]:
    """(answer, method): 'final_answer', 'boxed' or 'none'."""
    m = _FINAL_RE.findall(text)
    if m:
        return m[-1].strip(), "final_answer"
    m = _FINAL_LOOSE_RE.findall(text)
    if m and m[-1].strip():
        ans = m[-1].strip().strip("$").strip()
        if ans:
            return ans, "final_answer"
    b = last_boxed(text)
    if b is not None:
        return b.strip(), "boxed"
    return None, "none"


def _normalize(s: str) -> str:
    s = s.strip().strip("$").strip()
    s = re.sub(r"\\boxed\{(.*)\}", r"\1", s)
    s = re.sub(r"\\text\{\s*(.*?)\s*\}", r"\1", s)
    for t in ("\\left", "\\right", "\\!", "\\,", "\\;", "\\ ", "^\\circ", "^{\\circ}", "\\%", "%", "dfrac", "tfrac"):
        s = s.replace(t, "frac" if t in ("dfrac", "tfrac") else "")
    s = s.replace(" ", "").rstrip(".")
    return s


def grade(pred_text: str, gold: str) -> dict:
    """Grade one generation (already cut at the stop string) against the gold answer."""
    from math_verify import parse, verify

    ans, method = extract_answer(pred_text)
    gold_p = parse(f"${gold}$")
    if ans is not None:
        pred_p = parse(f"${ans}$")
    else:
        pred_p = parse(pred_text)  # math_verify's own search over the whole text
        method = "math_verify_fulltext"
    if gold_p and pred_p:
        correct = bool(verify(gold_p, pred_p))
        grader = "math_verify"
        if not correct and ans is not None and _normalize(ans) == _normalize(gold):
            correct, grader = True, "string_match"
    else:
        correct = ans is not None and _normalize(ans) == _normalize(gold)
        grader = "string_match"
    return {
        "extracted": ans,
        "extract_method": method,
        "pred_parsed": [str(x) for x in pred_p] if pred_p else [],
        "gold_parsed": [str(x) for x in gold_p] if gold_p else [],
        "grader": grader,
        "correct": correct,
    }


def bootstrap_ci(correct: list[bool], n_boot: int = 10_000, seed: int = 0) -> tuple[float, float]:
    x = np.asarray(correct, dtype=float)
    if len(x) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def eval_math500(model, tokenizer, items: list[dict], sampling: dict, batch_size: int = 32,
                 max_new_tokens: int = 1024, rank_factory=None, keep_ids: bool = False) -> dict:
    """Accuracy, bootstrap CI and per-item records on ``items`` (MATH-500 rows)."""
    prompts = [build_prompt(it["problem"]) for it in items]
    t0 = time.time()
    gens = generate_sorted(model, tokenizer, prompts, batch_size, max_new_tokens, [STOP], sampling,
                           rank_factory=rank_factory, keep_ids=keep_ids, label="math")
    return summarize_records(grade_generations(items, gens), time.time() - t0)


def grade_generations(items: list[dict], gens: list[dict]) -> list[dict]:
    """Per-item records: the item's fields, the generation record ``g`` (``generation`` already cut at the stop string
    and stripped, ``n_gen_tokens``, ``hit_max_tokens``, ``prompt_tokens``, ...) and :func:`grade`. Shared by the HF
    path and the vLLM path (perplex.evals.math500_vllm)."""
    records = []
    for it, g in zip(items, gens):
        rec = {k: it.get(k) for k in ("unique_id", "subject", "level", "problem", "answer")}
        rec.update(g)
        rec.update(grade(g["generation"], it["answer"]))
        records.append(rec)
    return records


def summarize_records(records: list[dict], gen_seconds: float) -> dict:
    """The ``math500`` metrics block (accuracy, CI, ...) with the records, from graded records."""
    correct = [r["correct"] for r in records]
    lo, hi = bootstrap_ci(correct)
    methods: dict[str, dict[str, int]] = {}
    for r in records:
        m = methods.setdefault(r["extract_method"], {"n": 0, "correct": 0})
        m["n"] += 1
        m["correct"] += int(r["correct"])
    by_level: dict[str, list[bool]] = {}
    for r in records:
        by_level.setdefault(str(r["level"]), []).append(r["correct"])
    return {
        "accuracy": float(np.mean(correct)) if correct else float("nan"),
        "ci95": [lo, hi],
        "n": len(records),
        "n_correct": int(sum(correct)),
        "accuracy_by_level": {k: float(np.mean(v)) for k, v in sorted(by_level.items())},
        "extract_methods": methods,
        "n_hit_max_tokens": sum(r["hit_max_tokens"] for r in records),
        "generation_seconds": gen_seconds,
        "seconds_per_100": gen_seconds / len(records) * 100 if records else float("nan"),
        "records": records,
    }
