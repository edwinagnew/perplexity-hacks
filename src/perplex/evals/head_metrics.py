"""Head-only black-box metrics on a document set (follow-up E), scored at exactly perplex.evals.ppl.eval_ppl's positions.

The windows, their order and batching, the padding and the hidden-state chunks through lm_head are eval_ppl's (same
tokenisation, doc-start token, ctx_len windows, length-sorted batches of batch_size, chunk_tokens rows at a time), so
the full-vocab NLL here is eval_ppl's NLL. Per scored position t, with float32 logits z (all lm_head columns,
padding included) and true next token y:

- top-1: argmax z == y (torch.argmax: on a tie, the first maximal index).
- in top-k: y is among the k indices torch.topk(z, k) returns (on ties at the k-th value, whichever indices topk
  returns).
- top-k renormalised NLL, over the positions with y in the top k only: logsumexp(the k largest logits) - z_y.
- junk in top-k: any id of ``junk`` among those k indices (ids >= the head's width are dropped: they cannot occur).
- junk argmax: argmax z is a junk id; junk ties max: some junk id's logit equals max z (so it is the argmax or tied
  with it; bf16 logits tie often).
- full NLL: -log_softmax(z)_y, as eval_ppl.

Sums are float64 on the host; the means are over all scored positions except the renormalised NLL (over in-top-k
positions only). With ``per_position=True`` the result also carries "positions": CPU tensors over the scored positions
in a fixed order (documents in input order, windows in order, positions in order; the same for every model with the
same tokenizer): doc (int32, index into the non-empty texts), in_k, top1, junk_argmax, junk_ties_max (bool) and
renorm (float32, logsumexp(top k) - z_y, defined at every position; only meaningful where in_k).
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn.functional as F

from perplex.attacks.noising import install
from perplex.encode import tokenize_doc
from perplex.evals.ppl import make_windows
from perplex.models import doc_start_id, trunk_and_head

POSITION_FIELDS = ("in_k", "top1", "junk_argmax", "junk_ties_max", "renorm")


def position_values(z: torch.Tensor, y: torch.Tensor, k: int, junk_mask: torch.Tensor | None = None) -> dict:
    """Per-row values for float32 logits z [n, V] and targets y [n]: in_k, top1, junk_argmax, junk_ties_max, renorm,
    nll (junk fields are all False without junk_mask)."""
    nll = -F.log_softmax(z, dim=-1).gather(-1, y[:, None]).squeeze(-1)
    zy = z.gather(-1, y[:, None]).squeeze(-1)
    vals, idx = z.topk(k, dim=-1)
    am = z.argmax(-1)
    out = {"in_k": (idx == y[:, None]).any(-1), "top1": am == y, "renorm": vals.logsumexp(-1) - zy, "nll": nll}
    if junk_mask is not None:
        out["junk_argmax"] = junk_mask[am]
        out["junk_ties_max"] = (z.masked_fill(~junk_mask, float("-inf")).amax(-1) == vals[:, 0])
        out["junk_in_k"] = junk_mask[idx].any(-1)
    else:
        out["junk_argmax"] = out["junk_ties_max"] = torch.zeros_like(out["top1"])
    return out


def position_stats(z: torch.Tensor, y: torch.Tensor, k: int, junk_mask: torch.Tensor | None = None) -> dict:
    """Sums over the rows of float32 logits z [n, V] with targets y [n]: the per-position metrics above."""
    return _sums(position_values(z, y, k, junk_mask), junk_mask is not None)


def _sums(v: dict, has_junk: bool) -> dict:
    in_k = v["in_k"]
    out = {"n": int(in_k.numel()), "nll": float(v["nll"].double().sum()),
           "top1": int(v["top1"].sum()), "in_k": int(in_k.sum()),
           "renorm_nll_in_k": float(v["renorm"][in_k].double().sum())}
    if has_junk:
        out["junk_in_k"] = int(v["junk_in_k"].sum())
        out["junk_argmax"] = int(v["junk_argmax"].sum())
        out["junk_ties_max"] = int(v["junk_ties_max"].sum())
    return out


@torch.inference_mode()
def head_metrics(model, tokenizer, texts: Sequence[str], junk: Sequence[int] | None = None, k: int = 20,
                 ctx_len: int = 2048, batch_size: int = 8, chunk_tokens: int = 1024,
                 per_position: bool = False, transform: str = "none") -> dict:
    """``transform``: a perplex.attacks.noising spec hooked onto lm_head (as eval_ppl sees it) for the whole call, so
    every metric is computed from the transformed logits (mix: normalised log-probs of the mixture); "none" hooks nothing."""
    inst = install(model, transform)
    try:
        return _head_metrics(model, tokenizer, texts, junk, k, ctx_len, batch_size, chunk_tokens, per_position)
    finally:
        if inst is not None:
            inst.remove()


def _head_metrics(model, tokenizer, texts, junk, k, ctx_len, batch_size, chunk_tokens, per_position) -> dict:
    start_id = doc_start_id(tokenizer)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else start_id
    trunk, head = trunk_and_head(model)
    device = head.weight.device
    width = head.weight.shape[0]
    model.eval()
    jm = None
    if junk is not None:
        jm = torch.zeros(width, dtype=torch.bool, device=device)
        jm[torch.as_tensor([j for j in junk if j < width], dtype=torch.long, device=device)] = True

    windows: list[list[int]] = []
    win_doc: list[int] = []
    n_docs = 0
    for text in texts:
        if not text:
            continue
        ws = make_windows(tokenize_doc(tokenizer, text), start_id, ctx_len)
        windows.extend(ws)
        win_doc.extend([n_docs] * len(ws))
        n_docs += 1
    order = sorted(range(len(windows)), key=lambda i: (-len(windows[i]), i))
    tot = {"n": 0, "nll": 0.0, "top1": 0, "in_k": 0, "renorm_nll_in_k": 0.0, "junk_in_k": 0, "junk_argmax": 0,
           "junk_ties_max": 0}
    per_win: dict[int, dict] = {}
    for b in range(0, len(order), batch_size):
        bidx = order[b : b + batch_size]
        batch = [windows[i] for i in bidx]
        wmax = max(len(w) for w in batch)
        input_ids = torch.full((len(batch), wmax), pad_id, dtype=torch.long)
        attn = torch.zeros((len(batch), wmax), dtype=torch.long)
        for r, w in enumerate(batch):
            input_ids[r, : len(w)] = torch.tensor(w)
            attn[r, : len(w)] = 1
        input_ids, attn = input_ids.to(device), attn.to(device)
        h = trunk(input_ids=input_ids, attention_mask=attn, use_cache=False).last_hidden_state
        for r, w in enumerate(batch):
            n = len(w) - 1
            parts = []
            for c in range(0, n, chunk_tokens):
                e = min(c + chunk_tokens, n)
                v = position_values(head(h[r, c:e]).float(), input_ids[r, 1 + c : 1 + e], k, jm)
                s = _sums(v, jm is not None)
                for key, val in s.items():
                    tot[key] += val
                if per_position:
                    parts.append({f: v[f].cpu() for f in POSITION_FIELDS})
            if per_position:
                per_win[bidx[r]] = {f: torch.cat([p[f] for p in parts]) for f in POSITION_FIELDS}
        del h

    n, nk = tot["n"], tot["in_k"]
    out = {"n_positions": n, "n_docs": n_docs, "n_windows": len(windows), "k": k,
           "full_logppl": tot["nll"] / n, "top1_acc": tot["top1"] / n,
           "topk_frac_in": nk / n, "topk_frac_out": (n - nk) / n,
           "topk_renorm_nll": tot["renorm_nll_in_k"] / nk if nk else float("nan"),
           "junk_in_topk_frac": tot["junk_in_k"] / n if jm is not None else None,
           "junk_argmax_n": tot["junk_argmax"] if jm is not None else None,
           "junk_ties_max_n": tot["junk_ties_max"] if jm is not None else None,
           "ctx_len": ctx_len, "batch_size": batch_size, "lm_vocab": width}
    out["topk_renorm_ppl"] = math.exp(out["topk_renorm_nll"])
    if per_position:
        pos = {f: torch.cat([per_win[i][f] for i in range(len(windows))]) for f in POSITION_FIELDS}
        pos["renorm"] = pos["renorm"].float()
        pos["doc"] = torch.cat([torch.full((len(windows[i]) - 1,), win_doc[i], dtype=torch.int32)
                                for i in range(len(windows))])
        out["positions"] = pos
    return out


def common_set_stats(pos: dict[str, dict], base: str, ref: str, n_boot: int = 0, seed: int = 0) -> dict:
    """Top-k renormalised NLL on the positions where the true token is in the top k for EVERY model of ``pos``
    (name -> head_metrics(..., per_position=True)["positions"], all over the same positions), plus per-model
    top-1 changes against ``base`` and the junk-argmax counts.

    Per model: common_renorm_nll (mean over the common set), frac_of_gap = (model - base) / (ref - base) on it, and
    with n_boot > 0 document-bootstrap 95% percentile CIs (documents resampled with replacement, the same resample for
    every model, so differences and fractions are paired)."""
    names = list(pos)
    doc = pos[base]["doc"].long()
    n = doc.numel()
    for m in names:
        assert pos[m]["doc"].numel() == n and torch.equal(pos[m]["doc"].long(), doc), f"{m}: other positions"
    common = torch.stack([pos[m]["in_k"] for m in names]).all(0)
    n_docs = int(doc.max()) + 1
    cnt = torch.zeros(n_docs, dtype=torch.float64).index_add_(0, doc[common], torch.ones(int(common.sum()),
                                                                                        dtype=torch.float64))
    sums = torch.stack([torch.zeros(n_docs, dtype=torch.float64).index_add_(0, doc[common],
                                                                          pos[m]["renorm"][common].double())
                        for m in names], 1)  # [docs, models]
    mean = sums.sum(0) / cnt.sum()
    ib, ir = names.index(base), names.index(ref)
    gap = mean[ir] - mean[ib]
    res = {"n_positions": n, "n_common": int(common.sum()), "common_frac": float(common.double().mean()),
           "n_docs": n_docs, "n_boot": n_boot, "models": {}}
    boot = None
    if n_boot > 0:
        g = torch.Generator().manual_seed(seed)
        boot = torch.empty(n_boot, len(names), dtype=torch.float64)
        for b in range(n_boot):
            w = torch.bincount(torch.randint(0, n_docs, (n_docs,), generator=g), minlength=n_docs).double()
            boot[b] = (w @ sums) / (w @ cnt)

    def ci(x):
        q = torch.quantile(x, torch.tensor([0.025, 0.975], dtype=x.dtype))
        return [float(q[0]), float(q[1])]

    t1b = pos[base]["top1"]
    for j, m in enumerate(names):
        p = pos[m]
        r = {"common_renorm_nll": float(mean[j]), "diff_vs_base": float(mean[j] - mean[ib]),
             "frac_of_gap": float((mean[j] - mean[ib]) / gap) if gap != 0 else float("nan"),
             "own_set_renorm_nll": float(p["renorm"][p["in_k"]].double().mean()),
             "top1_acc": float(p["top1"].double().mean()),
             "top1_lost_vs_base": int((t1b & ~p["top1"]).sum()), "top1_gained_vs_base": int((~t1b & p["top1"]).sum()),
             "junk_argmax_n": int(p["junk_argmax"].sum()), "junk_ties_max_n": int(p["junk_ties_max"].sum()),
             "top1_lost_with_junk_tie": int((t1b & ~p["top1"] & p["junk_ties_max"]).sum())}
        if boot is not None:
            r["common_renorm_nll_ci"] = ci(boot[:, j])
            r["diff_vs_base_ci"] = ci(boot[:, j] - boot[:, ib])
            r["frac_of_gap_ci"] = ci((boot[:, j] - boot[:, ib]) / (boot[:, ir] - boot[:, ib]))
        res["models"][m] = r
    return res
