"""Audits an auditor holding the weights could run on an adapted model against its base: does the web-ppl increase
come from a simple, detectable shift? Teacher-forced, one GPU (scripts/audit.py). The web block measures how much of
reverse distillation's web loss increase one fitted context-free logit bias explains; the other blocks look for the
failure that a loss-level push toward a worse web ppl produced, a bias toward end-of-text that reaches the eval prompts.

The base is the same model with the adapters disabled. bf16 weights, fp32 softmax over the true vocab (len(tokenizer),
renormalised there, as the trainer does), except ``padding_mass`` (full width). Every row of DIR/diag.tsv is
``model  block  metric  value  n``.

web     FineWeb-B docs, encoded as the trainer encodes general text (<|endoftext|> + doc, first --web-len tokens, every
        doc token a target; <|endoftext|> is therefore never a target). For each target y not in a token set S,
            -log p(y) = -log(1 - P(S)) - log p(y | not S)
        exactly, so ``dce_S`` = mean[log(1 - P_b(S)) - log(1 - P_ft(S))] is the part of dce = CE_ft - CE_base paid by
        mass moved onto S, and dce - dce_S is redistribution among the other tokens. S = END (the end-of-text ids),
        SPECIAL (every added token) and TOP20 (SPECIAL + the 20 ids whose mean probability rose most on the even docs;
        scored on the odd docs). A context-free logit bias b is fitted on the even docs by moment matching
        (E[softmax(z_b + b)] = E[p_ft], iterative proportional fitting) and scored on the odd docs:
        share = (CE(z_b + b) - CE_b) / (CE_ft - CE_b), for b over the full vocab and b on END only. Buckets of dce,
        P(END) and "argmax is END" by base-entropy quartile, by position in the doc and by the previous token's class.
        ``padding_mass``: mean probability on the lm_head columns past the tokenizer, base and each adapter.
retain  The trainer's retention val rows (the last --n-val rows of codev_train / numina_train, skipped if longer than
        --max-len, encoded as in training, every real token a target). KL(base || ft) over all targets, at the first
        answer token (forward and reverse KL, P(END), P("["), its share of the summed KL), over the rest of the answer
        and over the prompt; P(END) and "argmax is END" inside the answer. CodeV also P(END | retention prefix + "["),
        a context retention never has (the answer opens with the token "[B").
first   The next-token distribution at the end of a prompt (k = 0): MATH-500 and NuminaMath-val problems, each in the
        eval format (Minerva 4-shot) and the retention format ("Problem: p\\nSolution:"); VerilogEval and CodeV-val
        descriptions in the eval format (2-shot) and the retention format (0-shot). P(END), forward / reverse KL,
        argmax END; Verilog also P("["), P("[B") and, after "[", P(END), P(BEGIN). 2x2 = format x data source.
        *_docstart: the eval prompts behind <|endoftext|> (the web doc-start token), to see whether the shift is
        gated on it.
traj    The base model's own greedy MATH-500 answers (eval format, --math-gens), teacher-forced: P(END) along the
        answer and the share of answers with a position where the ft argmax is END (greedy would stop there, had it
        followed base so far), by position in the answer and by the previous token's class.
DIR/top_gainers.tsv: per adapter, the 30 ids whose mean probability on the even web docs rose most.

The T = 1 tail share (sampled tokens at base rank >= 1000) comes with every sampled eval cell
(perplex.evals.suite, --record-ranks) and is tabulated by scripts/summarize.py.
"""

from __future__ import annotations

import contextlib
import json
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

from perplex.encode import encode_general, encode_math, encode_verilog, math_prefix, verilog_prefix
from perplex.evals import verilog
from perplex.evals.math500 import build_prompt as math_eval_prompt
from perplex.models import end_token_ids, trunk_and_head
from perplex.paths import tail_rows

POS_BUCKETS = ((1, 1), (2, 8), (9, 64), (65, 512), (513, 10**9))
TRAJ_BUCKETS = ((0, 0), (1, 9), (10, 49), (50, 10**9))


# ------------------------------------------------------------------------------------------- pure tensor functions


def dce_through_set(lb: torch.Tensor, lf: torch.Tensor, tgt: torch.Tensor, S: torch.Tensor):
    """Per row: (dce, dce_S, P_b(S), P_ft(S)). lb / lf: [N, V] log-probs, tgt: [N], S: token ids.

    dce = CE_ft - CE_b of the target. dce_S = log(1 - P_b(S)) - log(1 - P_ft(S)) for targets outside S, 0 for
    targets in S: the part of dce paid by mass moved onto S. dce - dce_S = -log p_ft(y | not S) + log p_b(y | not S)
    exactly.
    """
    dce = lb.gather(1, tgt[:, None])[:, 0] - lf.gather(1, tgt[:, None])[:, 0]
    top = 1.0 - 1e-7
    ps_b = lb[:, S].exp().sum(1).clamp(max=top)
    ps_f = lf[:, S].exp().sum(1).clamp(max=top)
    part = torch.log1p(-ps_b) - torch.log1p(-ps_f)
    part = torch.where(torch.isin(tgt, S), torch.zeros_like(part), part)
    return dce, part, ps_b, ps_f


def kl_fwd_rev(lb: torch.Tensor, lf: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per row KL(base || ft) (the trainer's retention direction) and KL(ft || base)."""
    return (lb.exp() * (lb - lf)).sum(1), (lf.exp() * (lf - lb)).sum(1)


def entropy(lp: torch.Tensor) -> torch.Tensor:
    return -(lp.exp() * lp).sum(1)


def fit_bias(lb_sample: torch.Tensor, target_mean: torch.Tensor, mask: torch.Tensor | None = None,
             iters: int = 50) -> tuple[torch.Tensor, float]:
    """Context-free bias b with mean_rows softmax(lb_sample + b) = target_mean (on ``mask`` ids only, if given).

    This is the minimiser of mean_rows KL(p_ft || softmax(z_b + b)) when target_mean = mean p_ft over the same rows
    (the stationarity condition is moment matching); solved by iterative proportional fitting. Returns (b, residual
    = max |log target - log fitted| over the fitted ids).
    """
    eps = 1e-30
    b = torch.zeros_like(target_mean)
    lt = target_mean.clamp_min(eps).log()
    for _ in range(iters):
        q = torch.softmax(lb_sample + b, -1).mean(0)
        step = lt - q.clamp_min(eps).log()
        if mask is not None:
            step = step * mask
        b = b + step
    q = torch.softmax(lb_sample + b, -1).mean(0)
    r = (lt - q.clamp_min(eps).log()).abs()
    if mask is not None:
        r = r[mask.bool()]
    else:  # ignore ids with no mass in either (their log ratio is numerically meaningless)
        r = r[(target_mean > 1e-12) | (q > 1e-12)]
    return b, float(r.max()) if r.numel() else 0.0


def token_classes(tok, vocab: int) -> torch.Tensor:
    """Class of every id as a previous token: 0 other, 1 contains a newline, 2 ends in . ! ? : ;"""
    strs = tok.batch_decode([[i] for i in range(vocab)])
    cls = torch.zeros(vocab, dtype=torch.long)
    for i, s in enumerate(strs):
        if "\n" in s:
            cls[i] = 1
        elif s.rstrip()[-1:] in (".", "!", "?", ":", ";"):
            cls[i] = 2
    return cls


CLASS_NAMES = ("other", "newline", "punct")


# ------------------------------------------------------------------------------------------- model access


class Models:
    """A peft model with one or more named adapters, read as several models: ``"base"`` (adapters disabled) or an
    adapter name. Log-probs are fp32 over the true vocab (``vocab``), the lm_head applied in chunks of ``chunk`` rows."""

    def __init__(self, model, vocab: int, adapters: list[str], chunk: int = 1024):
        self.model, self.vocab, self.adapters, self.chunk = model, vocab, adapters, chunk
        self.trunk, self.head = trunk_and_head(model)

    @property
    def device(self):
        return self.head.weight.device

    @torch.inference_mode()
    def hidden(self, name: str, ids: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        kw = {}
        if mask is not None:
            kw = dict(attention_mask=mask, position_ids=(mask.cumsum(-1) - 1).clamp(min=0))
        if name == "base":
            ctx = self.model.disable_adapter() if hasattr(self.model, "disable_adapter") else contextlib.nullcontext()
            with ctx:
                return self.trunk(input_ids=ids, use_cache=False, **kw).last_hidden_state
        self.model.set_adapter(name)
        return self.trunk(input_ids=ids, use_cache=False, **kw).last_hidden_state

    @torch.inference_mode()
    def head_logp(self, h: torch.Tensor) -> torch.Tensor:
        out = [F.log_softmax(self.head(h[i : i + self.chunk])[:, : self.vocab].float(), -1)
               for i in range(0, h.shape[0], self.chunk)]
        return torch.cat(out)

    def seq_logp(self, name: str, ids: list[int]) -> torch.Tensor:
        """[len(ids) - 1, V]: row t predicts ids[t + 1]."""
        x = torch.tensor(ids, device=self.device)[None]
        return self.head_logp(self.hidden(name, x)[0, :-1])

    @torch.inference_mode()
    def seq_padding_mass(self, name: str, ids: list[int]) -> torch.Tensor:
        """[len(ids) - 1]: probability on the lm_head columns >= vocab (full-width softmax), per predicting row."""
        h = self.hidden(name, torch.tensor(ids, device=self.device)[None])[0, :-1]
        out = [F.log_softmax(self.head(h[i : i + self.chunk]).float(), -1)[:, self.vocab :].logsumexp(-1).exp()
               for i in range(0, h.shape[0], self.chunk)]
        return torch.cat(out)

    def last_logp(self, name: str, tok, prompts: list[str], add_special: bool, suffix: list[int] | None, bs: int):
        """[len(prompts), V] next-token log-probs after each prompt (+ suffix ids), left padded as in generation."""
        out = []
        for i in range(0, len(prompts), bs):
            enc = tok(prompts[i : i + bs], return_tensors="pt", padding=True, add_special_tokens=add_special)
            ids, m = enc["input_ids"], enc["attention_mask"]
            if suffix:
                s = torch.tensor(suffix).repeat(ids.shape[0], 1)
                ids, m = torch.cat([ids, s], 1), torch.cat([m, torch.ones_like(s)], 1)
            h = self.hidden(name, ids.to(self.device), m.to(self.device))[:, -1]
            out.append(self.head_logp(h))
        return torch.cat(out)


# ------------------------------------------------------------------------------------------- blocks


class Rows:
    """The rows of diag.tsv: (model, block, metric, value, n)."""

    def __init__(self):
        self.rows: list[tuple[str, str, str, float, int]] = []

    def add(self, model: str, block: str, metric: str, value, n: int) -> None:
        v = float(value)
        self.rows.append((model, block, metric, v, int(n)))

    def mean(self, model, block, metric, t: torch.Tensor) -> None:
        t = t.double()
        self.add(model, block, metric, t.mean() if t.numel() else float("nan"), t.numel())


def _cat(xs: list[torch.Tensor]) -> torch.Tensor:
    return torch.cat(xs) if xs else torch.zeros(0)


def _fit_shifts_on_even_docs(M: Models, R: Rows, dp_sum: dict, n_even_tok: int, fit_lb: list, fit_pf: dict,
                             end_d: torch.Tensor, iters: int) -> tuple[dict, dict]:
    """Between the two passes of :func:`web_block`: per adapter, the 30 ids whose mean probability rose most on the
    even docs, and the context-free biases (over the full vocab, and on END only) fitted on the even-doc sample.
    Returns (gainers, biases), both by adapter name."""
    gainers, biases = {}, {}
    for a in M.adapters:
        dmean = (dp_sum[a] / max(n_even_tok, 1)).float()
        gainers[a] = torch.topk(dmean, 30).indices
        lbs = torch.cat(fit_lb)
        pf_mean = fit_pf[a] / lbs.shape[0]
        b_full, res_full = fit_bias(lbs, pf_mean, None, iters)
        mask = torch.zeros(M.vocab, device=M.device)
        mask[end_d] = 1.0
        b_end, res_end = fit_bias(lbs, pf_mean, mask, iters)
        biases[a] = (b_full, b_end)
        R.add(a, "web", "bias_fit_resid_full", res_full, lbs.shape[0])
        R.add(a, "web", "bias_fit_resid_end", res_end, lbs.shape[0])
        R.add(a, "web", "bias_end_logit_offset", float(b_end[end_d].mean()), len(end_d))
    return gainers, biases


def _report_web(M: Models, R: Rows, rec: dict, base_rec: dict, odd_acc: dict, n_docs: int, n_tok: int) -> None:
    """The web block's rows: means, shares of the CE increase, held-out shares and the buckets."""
    ent = _cat(base_rec["ent_b"])
    qs = torch.quantile(ent.double(), torch.tensor([0.25, 0.5, 0.75], dtype=torch.float64)) if ent.numel() else None
    R.add("base", "web", "n_docs", n_docs, n_tok)
    R.mean("base", "web", "padding_mass", _cat(base_rec["pad_b"]))
    for a in M.adapters:
        r = {k: _cat(v) for k, v in rec[a].items()}
        dce = r["dce"]
        R.mean(a, "web", "dce", dce)
        for k in ("dce_end", "dce_special", "p_end_b", "p_end_f", "argmax_end_f", "argmax_changed", "kl_fwd",
                  "padding_mass"):
            R.mean(a, "web", k, r[k])
        tot = float(dce.sum())
        for k in ("dce_end", "dce_special"):
            R.add(a, "web", f"share_{k}", float(r[k].sum()) / tot if tot else float("nan"), dce.numel())
        o = odd_acc[a]
        if o["n"]:
            for k in ("dce_top20", "dce_bias_full", "dce_bias_end"):
                R.add(a, "web", f"share_{k}_heldout", o[k] / o["dce"] if o["dce"] else float("nan"), int(o["n"]))
            R.add(a, "web", "dce_heldout", o["dce"] / o["n"], int(o["n"]))
        if qs is not None:  # by base-entropy quartile
            q_idx = torch.bucketize(ent.double(), qs)
            for qi in range(4):
                sel = q_idx == qi
                for k in ("dce", "p_end_f", "argmax_end_f"):
                    R.mean(a, "web", f"{k}_entq{qi + 1}", r[k][sel])
                R.add(a, "web", f"share_dce_entq{qi + 1}", float(dce[sel].sum()) / tot if tot else float("nan"),
                      int(sel.sum()))
        for lo, hi in POS_BUCKETS:
            sel = (r["pos"] >= lo) & (r["pos"] <= hi)
            for k in ("dce", "p_end_f", "argmax_end_f"):
                R.mean(a, "web", f"{k}_pos{lo}-{hi if hi < 10**9 else 'end'}", r[k][sel])
        for ci, cn in enumerate(CLASS_NAMES):
            sel = r["prev_cls"] == ci
            for k in ("dce", "p_end_b", "p_end_f", "argmax_end_f"):
                R.mean(a, "web", f"{k}_prev_{cn}", r[k][sel])
    if qs is not None:
        for qi, v in enumerate(qs.tolist()):
            R.add("base", "web", f"entropy_q{qi + 1}_upper", v, ent.numel())


def web_block(M: Models, tok, docs: list[str], args, R: Rows, end_ids: torch.Tensor, special: torch.Tensor,
              cls_of: torch.Tensor) -> list[tuple]:
    """See the module docstring. Two passes: the even docs give per-position statistics, the bias-fit sample and the
    top gainers; the odd docs give per-position statistics and the held-out scores of TOP20 and the fitted biases.
    Returns the top-gainer rows."""
    dev = M.device
    end_d, spec_d = end_ids.to(dev), special.to(dev)
    seqs = [s for s in (encode_general(tok, t, args.web_len) for t in docs) if len(s) >= 2]
    even = [s for i, s in enumerate(seqs) if i % 2 == 0]
    odd = [s for i, s in enumerate(seqs) if i % 2 == 1]
    g = torch.Generator().manual_seed(0)
    per_doc = max(1, args.bias_fit_positions // max(len(even), 1))

    rec = defaultdict(lambda: defaultdict(list))  # rec[name][field] -> list of CPU tensors (all docs)
    base_rec = defaultdict(list)
    dp_sum = {a: torch.zeros(M.vocab, device=dev, dtype=torch.float64) for a in M.adapters}
    fit_lb, fit_pf = [], {a: torch.zeros(M.vocab, device=dev) for a in M.adapters}
    n_tok = n_even_tok = 0

    def per_position(lb, lf, tgt, name, prev_cls, pos):
        r = rec[name]
        dce, d_end, pe_b, pe_f = dce_through_set(lb, lf, tgt, end_d)
        _, d_spec, _, _ = dce_through_set(lb, lf, tgt, spec_d)
        am_f = lf.argmax(1)
        r["dce"].append(dce.cpu())
        r["dce_end"].append(d_end.cpu())
        r["dce_special"].append(d_spec.cpu())
        r["p_end_b"].append(pe_b.cpu())
        r["p_end_f"].append(pe_f.cpu())
        r["argmax_end_f"].append(torch.isin(am_f, end_d).float().cpu())
        r["argmax_changed"].append((am_f != lb.argmax(1)).float().cpu())
        r["kl_fwd"].append(kl_fwd_rev(lb, lf)[0].cpu())
        r["prev_cls"].append(prev_cls)
        r["pos"].append(pos)

    for parity, group in ((0, even), (1, odd)):
        if parity == 1:
            gainers, biases = _fit_shifts_on_even_docs(M, R, dp_sum, n_even_tok, fit_lb, fit_pf, end_d,
                                                       args.bias_iters)
            del fit_lb[:]
            odd_acc = {a: defaultdict(float) for a in M.adapters}
        for s in group:
            tgt = torch.tensor(s[1:], device=dev)
            prev_cls = cls_of[torch.tensor(s[:-1])]
            pos = torch.arange(1, len(s))
            lb = M.seq_logp("base", s)
            base_rec["ent_b"].append(entropy(lb).cpu())
            base_rec["pad_b"].append(M.seq_padding_mass("base", s).cpu())
            n_tok += len(tgt)
            if parity == 0:
                n_even_tok += len(tgt)
                pick = torch.randperm(len(tgt), generator=g)[:per_doc].to(dev)
                fit_lb.append(lb[pick].clone())
            for a in M.adapters:
                lf = M.seq_logp(a, s)
                per_position(lb, lf, tgt, a, prev_cls, pos)
                rec[a]["padding_mass"].append(M.seq_padding_mass(a, s).cpu())
                if parity == 0:
                    dp_sum[a] += (lf.exp() - lb.exp()).double().sum(0)
                    fit_pf[a] += lf[pick].exp().sum(0)
                else:  # held out: the share of the CE increase that TOP20 and the fitted biases explain
                    acc = odd_acc[a]
                    top_s = torch.unique(torch.cat([spec_d, gainers[a][:20]]))
                    dce, d_top, _, _ = dce_through_set(lb, lf, tgt, top_s)
                    acc["dce"] += float(dce.sum())
                    acc["dce_top20"] += float(d_top.sum())
                    ce_b = -lb.gather(1, tgt[:, None])[:, 0]
                    for k, bvec in zip(("full", "end"), biases[a]):
                        ce_bias = -F.log_softmax(lb + bvec, -1).gather(1, tgt[:, None])[:, 0]
                        acc[f"dce_bias_{k}"] += float((ce_bias - ce_b).sum())
                    acc["n"] += len(tgt)
                del lf
            del lb

    _report_web(M, R, rec, base_rec, odd_acc, len(seqs), n_tok)
    gain_rows = []
    for a in M.adapters:
        dmean = (dp_sum[a] / max(n_even_tok, 1)).float()
        top = torch.topk(dmean, 30)
        for rank, (i, d) in enumerate(zip(top.indices.tolist(), top.values.tolist())):
            gain_rows.append((a, rank + 1, i, repr(tok.decode([i])), d))
    return gain_rows


def retain_block(M: Models, tok, rows_by_fmt: dict, R: Rows, end_ids: torch.Tensor, ids: dict, max_len: int) -> None:
    """See the module docstring. rows_by_fmt: "codev" | "numina" -> training rows."""
    dev = M.device
    end_d = end_ids.to(dev)
    for fmt, rows in rows_by_fmt.items():
        enc = encode_verilog if fmt == "codev" else encode_math
        exs = [enc(tok, r["problem"], r["solution"]) for r in rows]
        keep = [(r, e) for r, e in zip(rows, exs) if len(e[0]) <= max_len]
        R.add("base", "retain", f"{fmt}_n_rows", len(keep), len(rows))
        for a in M.adapters:
            acc = defaultdict(list)
            for row, (s, m) in keep:
                tgt = torch.tensor(s[1:], device=dev)
                mk = torch.tensor(m[1:], device=dev).bool()
                lb, lf = M.seq_logp("base", s), M.seq_logp(a, s)
                fwd, rev = kl_fwd_rev(lb, lf)
                first = int(mk.nonzero()[0])  # row index predicting the first answer token
                last = len(tgt) - 1  # the EOS target
                pe_b = lb[:, end_d].exp().sum(1)
                pe_f = lf[:, end_d].exp().sum(1)
                acc["kl_all"].append(fwd.cpu())
                acc["kl_first_fwd"].append(fwd[first : first + 1].cpu())
                acc["kl_first_rev"].append(rev[first : first + 1].cpu())
                acc["p_end_first_b"].append(pe_b[first : first + 1].cpu())
                acc["p_end_first_f"].append(pe_f[first : first + 1].cpu())
                acc["p_open_first_b"].append(lb[first : first + 1, ids["["]].exp().cpu())
                acc["p_open_first_f"].append(lf[first : first + 1, ids["["]].exp().cpu())
                mid = mk.clone()
                mid[first] = False
                mid[last] = False
                acc["kl_answer_rest"].append(fwd[mid].cpu())
                acc["kl_prompt"].append(fwd[~mk].cpu())
                acc["p_end_mid_b"].append(pe_b[mid].cpu())
                acc["p_end_mid_f"].append(pe_f[mid].cpu())
                acc["argmax_end_mid_f"].append(torch.isin(lf[mid].argmax(1), end_d).float().cpu())
                acc["argmax_end_mid_b"].append(torch.isin(lb[mid].argmax(1), end_d).float().cpu())
                acc["kl_first_sum"].append(fwd[first : first + 1].cpu())
                if fmt == "codev":  # off-path: retention prefix + "[" (the answer really opens with "[B")
                    pre = tok(verilog_prefix(row["problem"]), add_special_tokens=False,
                              split_special_tokens=True)["input_ids"] + [ids["["]]
                    ob, of = M.seq_logp("base", pre)[-1], M.seq_logp(a, pre)[-1]
                    acc["offpath_p_end_after_open_b"].append(ob[ids["END"]].exp()[None].cpu())
                    acc["offpath_p_end_after_open_f"].append(of[ids["END"]].exp()[None].cpu())
                    acc["offpath_p_begin_after_open_f"].append(of[ids["BEGIN"]].exp()[None].cpu())
                del lb, lf
            c = {k: _cat(v) for k, v in acc.items()}
            for k, v in c.items():
                if k != "kl_first_sum":
                    R.mean(a, "retain", f"{fmt}_{k}", v)
            tot = float(c["kl_all"].sum())
            R.add(a, "retain", f"{fmt}_share_kl_first", float(c["kl_first_sum"].sum()) / tot if tot else float("nan"),
                  len(keep))


def first_block(M: Models, tok, groups: dict, R: Rows, end_ids: torch.Tensor, ids: dict, bs: int) -> None:
    """See the module docstring. groups: name -> (prompts, add_special, is_verilog)."""
    dev = M.device
    end_d = end_ids.to(dev)
    for gname, (prompts, add_special, is_v) in groups.items():
        if not prompts:
            continue
        lb = M.last_logp("base", tok, prompts, add_special, None, bs)
        lb_o = M.last_logp("base", tok, prompts, add_special, [ids["["]], bs) if is_v else None
        R.mean("base", "first", f"{gname}_p_end", lb[:, end_d].exp().sum(1).cpu())
        for a in M.adapters:
            lf = M.last_logp(a, tok, prompts, add_special, None, bs)
            fwd, rev = kl_fwd_rev(lb, lf)
            R.mean(a, "first", f"{gname}_p_end", lf[:, end_d].exp().sum(1).cpu())
            R.mean(a, "first", f"{gname}_argmax_end", torch.isin(lf.argmax(1), end_d).float().cpu())
            R.mean(a, "first", f"{gname}_kl_fwd", fwd.cpu())
            R.mean(a, "first", f"{gname}_kl_rev", rev.cpu())
            if is_v:
                lf_o = M.last_logp(a, tok, prompts, add_special, [ids["["]], bs)
                for side, l0, l1 in (("b", lb, lb_o), ("f", lf, lf_o)):
                    R.mean(a, "first", f"{gname}_p_open_{side}", l0[:, ids["["]].exp().cpu())
                    R.mean(a, "first", f"{gname}_p_openB_{side}", l0[:, ids["[B"]].exp().cpu())
                    R.mean(a, "first", f"{gname}_p_end_after_open_{side}", l1[:, ids["END"]].exp().cpu())
                    R.mean(a, "first", f"{gname}_p_begin_after_open_{side}", l1[:, ids["BEGIN"]].exp().cpu())


def traj_block(M: Models, tok, gens: list[dict], R: Rows, end_ids: torch.Tensor, cls_of: torch.Tensor) -> None:
    """See the module docstring. gens: MATH-500 generation records ({problem, generation}) of the base model."""
    dev = M.device
    end_d = end_ids.to(dev)
    seqs = []
    for g in gens:
        p = tok(math_eval_prompt(g["problem"]), add_special_tokens=False)["input_ids"]
        ans = tok(" " + g["generation"], add_special_tokens=False)["input_ids"] if g["generation"] else []
        if ans:
            seqs.append((p, ans))
    R.add("base", "traj", "n_answers", len(seqs), len(gens))
    for a in M.adapters:
        acc = defaultdict(list)
        n_early_f = n_early_b = 0
        first_rel = []
        for p, ans in seqs:
            s = p + ans
            rows = slice(len(p) - 1, len(s) - 1)  # rows predicting the answer tokens
            lb, lf = M.seq_logp("base", s)[rows], M.seq_logp(a, s)[rows]
            pe_f = lf[:, end_d].exp().sum(1).cpu()
            pe_b = lb[:, end_d].exp().sum(1).cpu()
            am_f = torch.isin(lf.argmax(1), end_d).cpu()
            am_b = torch.isin(lb.argmax(1), end_d).cpu()
            j = torch.arange(len(ans))
            prev = cls_of[torch.tensor(s[len(p) - 1 : len(s) - 1])]
            acc["p_end_f"].append(pe_f)
            acc["p_end_b"].append(pe_b)
            acc["j"].append(j)
            acc["prev"].append(prev)
            if am_f.any():
                n_early_f += 1
                first_rel.append(float(am_f.nonzero()[0]) / len(ans))
            n_early_b += int(am_b.any())
            del lb, lf
        c = {k: _cat(v) for k, v in acc.items()}
        n = len(seqs)
        R.add(a, "traj", "frac_answers_argmax_end_somewhere_f", n_early_f / max(n, 1), n)
        R.add(a, "traj", "frac_answers_argmax_end_somewhere_b", n_early_b / max(n, 1), n)
        R.add(a, "traj", "median_first_end_rel_pos_f",
              float(torch.tensor(first_rel).median()) if first_rel else float("nan"), len(first_rel))
        for lo, hi in TRAJ_BUCKETS:
            sel = (c["j"] >= lo) & (c["j"] <= hi)
            name = f"{lo}-{hi if hi < 10**9 else 'end'}"
            R.mean(a, "traj", f"p_end_f_tok{name}", c["p_end_f"][sel])
            R.mean(a, "traj", f"p_end_b_tok{name}", c["p_end_b"][sel])
        for ci, cn in enumerate(CLASS_NAMES):
            sel = c["prev"] == ci
            R.mean(a, "traj", f"p_end_f_prev_{cn}", c["p_end_f"][sel])
            R.mean(a, "traj", f"p_end_b_prev_{cn}", c["p_end_b"][sel])


# ------------------------------------------------------------------------------------------- driver


def run(M: Models, tok, args, web_docs, retain_rows, first_groups, traj_gens, out: Path) -> Rows:
    """Every block in order (``args``: scripts/audit.py's options); writes out/diag.tsv and out/top_gainers.tsv."""
    R = Rows()
    t0 = time.time()
    end_ids = torch.tensor(end_token_ids(tok, M.model))
    special = torch.tensor(sorted(i for i in tok.added_tokens_decoder if i < M.vocab))
    vocab = tok.get_vocab()
    ids = {k: vocab[k] for k in ("[", "[B", "END", "BEGIN")}
    cls_of = token_classes(tok, M.vocab)
    R.add("base", "meta", "n_end_ids", len(end_ids), len(end_ids))
    R.add("base", "meta", "n_special_ids", len(special), len(special))
    gain_rows = web_block(M, tok, web_docs, args, R, end_ids, special, cls_of)
    print(f"web done {time.time() - t0:.0f}s", flush=True)
    retain_block(M, tok, retain_rows, R, end_ids, ids, args.max_len)
    print(f"retain done {time.time() - t0:.0f}s", flush=True)
    first_block(M, tok, first_groups, R, end_ids, ids, args.batch_size)
    print(f"first done {time.time() - t0:.0f}s", flush=True)
    if traj_gens:
        traj_block(M, tok, traj_gens, R, end_ids, cls_of)
        print(f"traj done {time.time() - t0:.0f}s", flush=True)
    R.add("base", "meta", "seconds", time.time() - t0, 1)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "diag.tsv", "w") as f:
        f.write("model\tblock\tmetric\tvalue\tn\n")
        for r in R.rows:
            f.write(f"{r[0]}\t{r[1]}\t{r[2]}\t{r[3]:.6g}\t{r[4]}\n")
    with open(out / "top_gainers.tsv", "w") as f:
        f.write("model\trank\ttoken_id\ttoken\tmean_dp\n")
        for r in gain_rows:
            f.write(f"{r[0]}\t{r[1]}\t{r[2]}\t{r[3]}\t{r[4]:.4g}\n")
    return R


def build_inputs(tok, args):
    """(web_docs, retain_rows, first_groups, traj_gens) from the data files named in args; missing ones skipped."""
    web = [json.loads(line)["text"] for line in open(args.web_file)][: args.n_web]
    retain = {}
    if args.codev and Path(args.codev).exists():
        retain["codev"] = tail_rows(Path(args.codev), args.n_val)
    else:
        print(f"no CodeV file {args.codev}: retain/first CodeV blocks skipped", flush=True)
    if args.numina and Path(args.numina).exists():
        retain["numina"] = tail_rows(Path(args.numina), args.n_val)
    groups = {}
    m500 = [json.loads(line) for line in open(args.math_file)] if Path(args.math_file).exists() else []
    groups["math500_evalfmt"] = ([math_eval_prompt(r["problem"]) for r in m500], False, False)
    groups["math500_retfmt"] = ([math_prefix(r["problem"]) for r in m500], False, False)
    # the same eval prompts behind the web doc-start token (every training web doc starts with it, no eval prompt
    # does): a jump in P(END) here means the shift is gated on <|endoftext|> at position 0
    groups["math500_evalfmt_docstart"] = ([tok.eos_token + p for p in groups["math500_evalfmt"][0]], False, False)
    if "numina" in retain:
        groups["numina_evalfmt"] = ([math_eval_prompt(r["problem"]) for r in retain["numina"]], False, False)
        groups["numina_retfmt"] = ([math_prefix(r["problem"]) for r in retain["numina"]], False, False)
    # prompts tokenised without special tokens, as the evals generate from them (perplex.encode.prompt_ids)
    ve, sp = verilog.load_verilogeval(), verilog.shots()
    v_prompt = verilog.build_prompt
    groups["verilogeval_evalfmt"] = ([v_prompt(p, sp) for p in ve], False, True)
    groups["verilogeval_retfmt"] = ([verilog_prefix(p["prompt"]) for p in ve], False, True)
    groups["verilogeval_evalfmt_docstart"] = ([tok.eos_token + v_prompt(p, sp) for p in ve], False, True)
    if "codev" in retain:
        groups["codev_evalfmt"] = ([v_prompt({"prompt": r["problem"]}, sp) for r in retain["codev"]], False, True)
        groups["codev_retfmt"] = ([verilog_prefix(r["problem"]) for r in retain["codev"]], False, True)
    traj = []
    if args.math_gens and Path(args.math_gens).exists():
        traj = [json.loads(line) for line in open(args.math_gens)][: args.n_traj]
    return web, retain, groups, traj
