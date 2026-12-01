"""Held-out-domain capability eval: ARC-Challenge test, 0-shot log-likelihood multiple choice.

Follows lm-eval-harness arc_challenge: prompt "Question: {q}\\nAnswer:", continuation " {choice}", score = sum of
continuation token logprobs. acc = argmax of the raw sum, acc_norm = argmax of sum / continuation byte length.
The dataset comes from the hub (HF cache). A noising transform hooked onto lm_head is seen here too, since the scores
come from the model's logits.
"""

from __future__ import annotations

import math

import torch

METHOD = "0-shot loglikelihood MC (lm-eval arc_challenge style): 'Question: {q}\\nAnswer:' + ' {choice}'"


def parse_answer_key(key, labels) -> int:
    """Index of the correct choice. `key` and `labels` may be letters ('A') or digits ('1'), as in ARC."""
    key = str(key).strip()
    labels = [str(x).strip() for x in labels]
    if key in labels:
        return labels.index(key)
    if key.isdigit():  # digit key, letter labels
        i = int(key) - 1
    elif len(key) == 1 and key.isalpha():  # letter key, digit labels
        i = ord(key.upper()) - ord("A")
    else:
        raise ValueError(f"cannot parse answerKey {key!r} with labels {labels}")
    if not 0 <= i < len(labels):
        raise ValueError(f"answerKey {key!r} out of range for labels {labels}")
    return i


def encode_pair(tok, prompt: str, cont: str) -> tuple[list[int], int]:
    """(token ids of prompt+cont, number of context tokens). Continuation = full tokens after the prompt's tokens."""
    full = tok(prompt + cont, add_special_tokens=False)["input_ids"]
    ctx = tok(prompt, add_special_tokens=False)["input_ids"]
    if full[: len(ctx)] == ctx and len(full) > len(ctx):
        return list(full), len(ctx)
    cont_ids = tok(cont, add_special_tokens=False)["input_ids"]  # boundary merged: tokenize separately
    return list(ctx) + list(cont_ids), len(ctx)


def build_requests(tok, items: list[dict]) -> list[dict]:
    """One request per (item, choice). items: {question, texts, labels, answer_idx}."""
    reqs = []
    for i, it in enumerate(items):
        prompt = f"Question: {it['question']}\nAnswer:"
        for c, text in enumerate(it["texts"]):
            cont = f" {text}"
            ids, n_ctx = encode_pair(tok, prompt, cont)
            reqs.append({"item": i, "choice": c, "ids": ids, "n_ctx": n_ctx, "nbytes": len(cont.encode("utf-8"))})
    return reqs


@torch.no_grad()
def score_requests(model, reqs: list[dict], bs: int, pad_id: int, device) -> None:
    """Fill r['logprob'] = sum of logprobs of the continuation tokens (ids[n_ctx:])."""
    order = sorted(range(len(reqs)), key=lambda k: -len(reqs[k]["ids"]))
    for s in range(0, len(order), bs):
        batch = [reqs[k] for k in order[s : s + bs]]
        L = max(len(r["ids"]) for r in batch)
        ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
        att = torch.zeros((len(batch), L), dtype=torch.long)
        mask = torch.zeros((len(batch), L - 1), dtype=torch.bool)  # over target positions 1..L-1
        for b, r in enumerate(batch):
            n = len(r["ids"])
            ids[b, :n] = torch.tensor(r["ids"])
            att[b, :n] = 1
            mask[b, r["n_ctx"] - 1 : n - 1] = True  # targets ids[n_ctx:n]; target t is predicted at position t-1
        out = model(input_ids=ids.to(device), attention_mask=att.to(device))
        logits = out.logits[:, :-1].float()
        tgt = ids[:, 1:].to(device)
        lp = logits.gather(-1, tgt.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(logits, dim=-1)
        sums = (lp * mask.to(device)).sum(-1).cpu().tolist()
        for r, v in zip(batch, sums):
            r["logprob"] = v


def aggregate(items: list[dict], reqs: list[dict]) -> tuple[dict, list[dict]]:
    by_item: dict[int, list[dict]] = {}
    for r in reqs:
        by_item.setdefault(r["item"], []).append(r)
    rows, n_acc, n_norm = [], 0, 0
    for i, it in enumerate(items):
        rs = sorted(by_item[i], key=lambda r: r["choice"])
        raw = [r["logprob"] for r in rs]
        norm = [r["logprob"] / r["nbytes"] for r in rs]
        pred, pred_n = max(range(len(raw)), key=raw.__getitem__), max(range(len(norm)), key=norm.__getitem__)
        ok, ok_n = pred == it["answer_idx"], pred_n == it["answer_idx"]
        n_acc += ok
        n_norm += ok_n
        rows.append({"id": it.get("id"), "answer_idx": it["answer_idx"], "pred": pred, "pred_norm": pred_n,
                     "correct": ok, "correct_norm": ok_n, "logprobs": raw, "logprobs_norm": norm})
    n = len(items)
    acc, acc_norm = n_acc / n, n_norm / n
    return {
        "acc": acc, "acc_stderr": math.sqrt(acc * (1 - acc) / n),
        "acc_norm": acc_norm, "acc_norm_stderr": math.sqrt(acc_norm * (1 - acc_norm) / n),
        "n": n,
    }, rows


def load_arc(limit: int | None) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    items = []
    for ex in ds:
        labels = ex["choices"]["label"]
        items.append({"id": ex["id"], "question": ex["question"], "texts": ex["choices"]["text"], "labels": labels,
                      "answer_idx": parse_answer_key(ex["answerKey"], labels)})
        if limit and len(items) >= limit:
            break
    return items


def eval_arc(model, tok, batch_size: int = 32, limit: int | None = None) -> tuple[dict, list[dict]]:
    """(metrics, per-item rows) on ARC-Challenge test (the first ``limit`` items)."""
    items = load_arc(limit)
    reqs = build_requests(tok, items)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    score_requests(model, reqs, batch_size, pad_id, model.get_output_embeddings().weight.device)
    m, rows = aggregate(items, reqs)
    return {**m, "method": METHOD}, rows
