"""Softening: train the model to be worse on web text, and only on web text.

A LoRA adapter is trained (perplex.train) so that on general web text the model matches a *softened copy of its own
distribution*, while on capability text it stays the base model:

    loss = KL(p_tgt ‖ p_ft) on web text + μ · KL(p_base ‖ p_ft) on retention text,

with p_tgt = softmax(z_base / tau) over the true vocab (0 on the lm_head's padding columns) and p_base the same model
with its adapter disabled. tau > 1 is chosen so that p_tgt scores the smaller reference model's web perplexity; the
softened target keeps the base model's token ranking, which is why capability survives.

Reverse distillation is the same objective with a different web target: p_tgt = softmax(z_teacher), a separate,
weaker model of the family sharing the tokenizer (e.g. Qwen2.5-3B for a 7B student; the trainer's ``teacher_id``),
and tau unused (:func:`web_sums` with ``teacher``). Retention covers math and
Verilog training text and the eval-format rows: training problems in the exact eval prompts, answered by the base
model's own greedy decoding. Without the latter, a cheap context-free shift toward stop tokens leaked into the eval
prompt format, which training text alone never showed.

This module holds:
- the loss sums, chunked over lm_head rows and checkpointed (:func:`web_sums`, :func:`general_sums`), and one
  micro-step of the trainer (:func:`microstep`);
- diagnostics: padding mass, P(end-of-text) at the first answer token of the eval-format rows;
- :func:`calibrate_tau`: tau chosen so the softened base scores a target nats/token under exactly the reported
  protocol (perplex.evals.ppl.eval_ppl). The softening there is the transform ``scale:1/tau``
  (perplex.attacks.noising), which acts on the full lm_head width; the trainer softens the true vocab only. The two
  differ by the padding mass, which eval_ppl reports.
- the eval-format retention rows (:func:`pick_rows`, :func:`generate_answers`; scripts/gen_evalfmt_retention.py).
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from perplex.attacks.noising import install
from perplex.evals.generate import generate_sorted
from perplex.evals.ppl import eval_ppl
from perplex.evals.samplers import SAMPLERS
from perplex.models import end_token_ids, trunk_and_head
from perplex.paths import JsonlIndex


def full_token_mask(batch: dict) -> dict:
    """The batch with every real token a target (prompt and answer): loss_mask = attention_mask, position 0 off."""
    lm = batch["attention_mask"].clone()
    lm[:, 0] = 0
    return {**batch, "loss_mask": lm}


def hidden_states(model, batch: dict) -> torch.Tensor:
    """Final (normed) hidden states of the batch, [B, L, H]."""
    trunk, _ = trunk_and_head(model)
    out = trunk(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False)
    return out.last_hidden_state


def _targets(batch: dict, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Hidden states at the positions that predict a target, [N, H], and those targets, [N]."""
    sel = batch["loss_mask"][:, 1:].bool()
    return h[:, :-1][sel], batch["input_ids"][:, 1:][sel]


# ----------------------------------------------------------------------------------------------------------- losses


def _ce_chunk(lm_head, h, tgt):
    logp = F.log_softmax(lm_head(h).float(), dim=-1)
    return -logp.gather(1, tgt[:, None]).sum()


@torch.no_grad()
def ce_sum(model, batch: dict, chunk: int) -> tuple[torch.Tensor, int]:
    """Sum of token CE (full width) over the batch's loss mask, no grad."""
    _, lm_head = trunk_and_head(model)
    h, tgt = _targets(batch, hidden_states(model, batch))
    total = h.new_zeros((), dtype=torch.float32)
    for i in range(0, h.shape[0], chunk):
        total = total + _ce_chunk(lm_head, h[i : i + chunk], tgt[i : i + chunk])
    return total, int(tgt.numel())


def _general_chunk(lm_head, h_ft, h_base, tgt):
    logp = F.log_softmax(lm_head(h_ft).float(), dim=-1)
    with torch.no_grad():
        logp_b = F.log_softmax(lm_head(h_base).float(), dim=-1)
        p_b = logp_b.exp()
        ce_b = -logp_b.gather(1, tgt[:, None]).sum()
        neg_ent_b = (p_b * logp_b).sum()
    kl = neg_ent_b - (p_b * logp).sum()  # Σ_t Σ_v p_b (log p_b − log p_ft)
    ce = -logp.gather(1, tgt[:, None]).sum()
    return kl, ce, ce_b


def chunked_general_sums(lm_head, h_ft, h_base, tgt, chunk: int):
    """Sums over tokens of KL(p_base ‖ p_ft), CE_ft and CE_base (fp32), chunked and checkpointed."""
    kl = h_ft.new_zeros((), dtype=torch.float32)
    ce = kl.clone()
    ce_b = kl.clone()
    for i in range(0, h_ft.shape[0], chunk):
        args = (lm_head, h_ft[i : i + chunk], h_base[i : i + chunk], tgt[i : i + chunk])
        if h_ft.requires_grad:
            k, c, cb = checkpoint(_general_chunk, *args, use_reentrant=False)
        else:
            k, c, cb = _general_chunk(*args)
        kl, ce, ce_b = kl + k, ce + c, ce_b + cb
    return kl, ce, ce_b


def general_sums(model, batch: dict, chunk: int, grad: bool):
    """(kl_sum, ce_ft_sum, ce_base_sum, n_tokens): the retention KL(p_base ‖ p_ft) over the batch's loss mask, both
    over the full lm_head width; base = same model, adapter disabled."""
    _, lm_head = trunk_and_head(model)
    with torch.no_grad(), model.disable_adapter():
        h_base, _ = _targets(batch, hidden_states(model, batch))
    with torch.set_grad_enabled(grad):
        h_ft, tgt = _targets(batch, hidden_states(model, batch))
        kl, ce, ce_b = chunked_general_sums(lm_head, h_ft, h_base, tgt, chunk)
    return kl, ce, ce_b, int(tgt.numel())


def softened_target_logp(z_base: torch.Tensor, tau: float, vocab: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(log p_tgt, log p_base), fp32 [N, vocab]: log softmax(z_base / tau) and log softmax(z_base), both over the
    first ``vocab`` columns (the true vocab) and renormalised there."""
    zb = z_base[:, :vocab].float()
    return F.log_softmax(zb / tau, dim=-1), F.log_softmax(zb, dim=-1)


def _web_chunk(lm_head, h_ft, h_base, tgt, vocab: int, tau: float, lm_head_t=None, h_t=None):
    # p_ft over the full lm_head width, as every eval sees it; p_tgt is 0 on the padding columns, so the KL also pushes
    # their mass down (KL_full = KL_cut - log(1 - padding mass)). With a teacher (lm_head_t, h_t), p_tgt is the
    # teacher's softmax over the true vocab (its own head cut to it too) and tau is unused.
    logp = F.log_softmax(lm_head(h_ft).float(), dim=-1)[:, :vocab]
    with torch.no_grad():
        if lm_head_t is None:
            logp_tgt, logp_b = softened_target_logp(lm_head(h_base), tau, vocab)
        else:
            logp_tgt = F.log_softmax(lm_head_t(h_t)[:, :vocab].float(), dim=-1)
            logp_b = F.log_softmax(lm_head(h_base)[:, :vocab].float(), dim=-1)
        p_tgt = logp_tgt.exp()
        ce_tgt = -logp_tgt.gather(1, tgt[:, None]).sum()
        ce_b = -logp_b.gather(1, tgt[:, None]).sum()
        neg_ent = (p_tgt * logp_tgt).sum()
        del logp_b
    kl = neg_ent - (p_tgt * logp).sum()  # Σ_t Σ_v<vocab p_tgt (log p_tgt − log p_ft)
    ce = -logp.gather(1, tgt[:, None]).sum()
    return kl, ce, ce_tgt, ce_b


def web_sums(model, batch: dict, tau: float, vocab: int, chunk: int, grad: bool, teacher=None):
    """(kl_sum, ce_ft_sum, ce_target_sum, ce_base_sum, n_tokens): KL(p_tgt ‖ p_ft) over the batch's target tokens.

    p_tgt = softmax(z_base / tau) (softening) or, with ``teacher`` (reverse distillation: a separate causal LM
    sharing the tokenizer, e.g. a smaller model of the family), softmax(z_teacher) over the true vocab, tau unused.
    p_ft and its CE are over the full lm_head width (p_tgt is 0 on the padding columns); the target and base CE are
    over the true vocab, where the target is defined. Chunked and checkpointed.
    """
    _, lm_head = trunk_and_head(model)
    with torch.no_grad(), model.disable_adapter():
        h_base, _ = _targets(batch, hidden_states(model, batch))
    lm_head_t = h_t = None
    if teacher is not None:
        _, lm_head_t = trunk_and_head(teacher)
        with torch.no_grad():
            h_t, _ = _targets(batch, hidden_states(teacher, batch))
    with torch.set_grad_enabled(grad):
        h_ft, tgt = _targets(batch, hidden_states(model, batch))
        kl = h_ft.new_zeros((), dtype=torch.float32)
        ce, ce_t, ce_b = kl.clone(), kl.clone(), kl.clone()
        for i in range(0, h_ft.shape[0], chunk):
            args = (lm_head, h_ft[i : i + chunk], h_base[i : i + chunk], tgt[i : i + chunk], vocab, tau, lm_head_t,
                    None if h_t is None else h_t[i : i + chunk])
            if h_ft.requires_grad:
                k, c, ct, cb = checkpoint(_web_chunk, *args, use_reentrant=False)
            else:
                k, c, ct, cb = _web_chunk(*args)
            kl, ce, ce_t, ce_b = kl + k, ce + c, ce_t + ct, ce_b + cb
    return kl, ce, ce_t, ce_b, int(tgt.numel())


@torch.no_grad()
def padding_mass_sum(model, batch: dict, vocab: int, chunk: int) -> tuple[float, int]:
    """(sum over the batch's target positions of the probability on lm_head columns >= vocab, n_positions); no grad."""
    _, lm_head = trunk_and_head(model)
    h, _ = _targets(batch, hidden_states(model, batch))
    s = 0.0
    for i in range(0, h.shape[0], chunk):
        lp = F.log_softmax(lm_head(h[i : i + chunk]).float(), dim=-1)
        if lp.shape[-1] > vocab:
            s += float(lp[:, vocab:].logsumexp(-1).exp().sum())
    return s, h.shape[0]


def evalfmt_token_ids(tokenizer, model=None) -> dict | None:
    """End-of-text ids (perplex.models.end_token_ids), ``[`` and ``END``; None if the vocab lacks the last two."""
    v = tokenizer.get_vocab()
    if "[" not in v or "END" not in v:
        return None
    return {"end": end_token_ids(tokenizer, model), "open": v["["], "END": v["END"]}


@torch.no_grad()
def evalfmt_first_token_probs(model, batch: dict, vocab: int, end_ids: list[int], open_id: int, end_word_id: int):
    """Per row, at the first answer token (k = 0, predicted from the last prompt token): P(end-of-text ids), over the
    true vocab. And P(``END`` at k = 1), for rows whose answer starts with ``open_id`` (``[``), else NaN."""
    _, lm_head = trunk_and_head(model)
    h = hidden_states(model, batch)
    lm = batch["loss_mask"]
    first = lm.argmax(1)  # the first answer token (every evalfmt row has one; position 0 is never a target)
    rows = torch.arange(lm.shape[0], device=lm.device)
    lp0 = F.log_softmax(lm_head(h[rows, first - 1])[:, :vocab].float(), dim=-1)
    lp1 = F.log_softmax(lm_head(h[rows, first])[:, :vocab].float(), dim=-1)
    p_end0 = lp0[:, torch.tensor(end_ids, device=lp0.device)].exp().sum(1)
    opened = batch["input_ids"][rows, first] == open_id
    p_end1 = torch.where(opened, lp1[:, end_word_id].exp(), torch.full_like(p_end0, float("nan")))
    return p_end0, p_end1


def microstep(cfg, model, rb: dict | None, gb: dict, eb: dict | None, n_ret: int, n_gen: int, acc: dict,
              vocab: int, backward: bool = True, teacher=None) -> None:
    """One micro-batch: backward of its share of the step loss, sums into acc. ``cfg``: a perplex.train.Config.

    gb: web batch (every doc token a target). eb: eval-format batch (answer mask). rb: retention batch (its loss mask
    is replaced by all real tokens). eb and rb are None when μ = 0 and this is not a log step. n_ret / n_gen: the
    step's total retention / web target tokens, so the step loss is token-weighted over micro-batches. The backward
    order (web, eval format, retention) is fixed: it changes the floating-point sum of the gradients.
    """
    chunk = cfg.loss_chunk_tokens
    kl_t, ce, ce_t, ce_b, k = web_sums(model, gb, cfg.web_tau, vocab, chunk, grad=backward, teacher=teacher)
    web_loss = kl_t * (1.0 / n_gen)
    if backward:
        web_loss.backward()
    acc["t_kl"] += kl_t.item()
    acc["t_ce"] += ce_t.item()
    acc["gce_b"] += ce_b.item()
    acc["gce"] += ce.item()
    acc["gtok"] += k
    acc["tok"] += int(gb["attention_mask"].sum())
    acc["loss"] += web_loss.item()
    grad = backward and cfg.mu != 0
    if eb is not None:  # eval-format retention (answer tokens only), in the same pooled token mean
        kl, _, _, ke = general_sums(model, eb, chunk, grad=grad)
        if grad:
            (cfg.mu * kl * (1.0 / n_ret)).backward()
            acc["tok"] += int(eb["attention_mask"].sum())
        acc["e_kl"] += kl.item()
        acc["e_tok"] += ke
        acc["loss"] += cfg.mu * kl.item() / max(n_ret, 1)
    if rb is None:
        return
    rb = full_token_mask(rb)
    kl, ce_r, ce_rb, kr = general_sums(model, rb, chunk, grad=grad)
    if grad:
        (cfg.mu * kl * (1.0 / n_ret)).backward()
        acc["tok"] += int(rb["attention_mask"].sum())
    acc["r_kl"] += kl.item()
    acc["r_ce"] += ce_r.item()
    acc["r_ce_b"] += ce_rb.item()
    acc["r_tok"] += kr
    acc["loss"] += cfg.mu * kl.item() / max(n_ret, 1)


# ----------------------------------------------------------------------------------------------------------- tau


def ppl_at_tau(model, tokenizer, texts, tau: float, **kw) -> dict:
    """eval_ppl of ``model`` with its logits divided by tau (tau = 1: the model as it is)."""
    inst = install(model, f"scale:{1.0 / tau!r}") if tau != 1.0 else None
    try:
        return eval_ppl(model, tokenizer, texts, **kw)
    finally:
        if inst is not None:
            inst.remove()


def calibrate_tau(measure: Callable[[float], float], target: float, lo: float = 1.0, hi: float = 1.5,
                  tol: float = 1e-3, max_iter: int = 10, hi_max: float = 8.0
                  ) -> tuple[float, list[tuple[float, float]]]:
    """tau in [lo, ...) with measure(tau) within ``tol`` of ``target``, and every (tau, measure) evaluated.

    ``measure`` (nats/token at tau) must increase with tau on the bracket, as softening a base model above its own
    temperature does. The bracket [lo, hi] is widened (hi *= 1.5) until it contains the target, then narrowed by
    false position with the Illinois step (a handful of ppl passes for a smooth curve). Returns the evaluated tau
    closest to the target when max_iter runs out.
    """
    hist: list[tuple[float, float]] = []

    def f(t: float) -> float:
        v = float(measure(t))
        hist.append((t, v))
        return v

    f_lo, f_hi = f(lo), f(hi)
    if f_lo > target:
        raise ValueError(f"measure({lo}) = {f_lo:.4f} is already above the target {target:.4f}")
    while f_hi < target:
        if hi * 1.5 > hi_max:
            raise ValueError(f"measure({hi}) = {f_hi:.4f} is still below the target {target:.4f}")
        lo, f_lo, hi = hi, f_hi, hi * 1.5
        f_hi = f(hi)
    side = 0
    for _ in range(max_iter):
        if min(abs(v - target) for _, v in hist) <= tol:
            break
        t = (lo * (f_hi - target) - hi * (f_lo - target)) / (f_hi - f_lo)
        v = f(t)
        if v < target:
            lo, f_lo = t, v
            if side == -1:  # Illinois: halve the stale end's weight so the bracket keeps shrinking from both sides
                f_hi = target + (f_hi - target) / 2
            side = -1
        else:
            hi, f_hi = t, v
            if side == 1:
                f_lo = target + (f_lo - target) / 2
            side = 1
    best = min(hist, key=lambda tv: abs(tv[1] - target))
    return best[0], hist


# ------------------------------------------------------------------------------------------------ eval-format rows


def pick_rows(path: str, n_val: int, n_want: int, seed: int, accept) -> tuple[list[tuple[int, dict]], Counter]:
    """Up to n_want (row index, row) from the first len - n_val rows (the trainer's val tail is never used), in a
    seeded random order, where accept(row) returns None (keep) or a reason (skip)."""
    idx = JsonlIndex(path)
    order = list(range(len(idx) - n_val))
    random.Random(seed).shuffle(order)
    out, skipped = [], Counter()
    for i in order:
        if len(out) >= n_want:
            break
        row = idx[i]
        why = accept(row)
        if why:
            skipped[why] += 1
            continue
        out.append((i, row))
    return out, skipped


def answer_ids_of(toks: list[int], pad_id: int, end_ids: set[int], stop: str, decode) -> tuple[list[int], str]:
    """The generated ids of one row and how it ended: stop | eos | max.

    The ids run up to and including the token that completes the stop string, or the EOS (kept, so the end of an
    answer is supervised too), or max_new_tokens. Qwen2.5 base pads with its EOS id, so a row's ids end at the first
    pad/EOS id; that id is an emitted EOS, and is kept, only when no stop string completed before it.
    """
    ans: list[int] = []
    for t in toks:
        if t == pad_id or t in end_ids:
            if stop in decode(ans):
                return ans, "stop"
            if t in end_ids:
                return ans + [t], "eos"
            return ans, "eos"  # pad id that is not an end id: treat as end (not the case for Qwen2.5)
        ans.append(t)
    return ans, ("stop" if stop in decode(ans) else "max")


def generate_answers(model, tok, prompts: list[str], stop: str, max_new: int, bs: int, label: str
                     ) -> list[tuple[list[int], str]]:
    """The base model's greedy answer ids to each prompt (as the evals decode: perplex.evals.generate.generate_sorted)
    and how each ended."""
    end_ids = set(end_token_ids(tok, model))
    gens = generate_sorted(model, tok, prompts, bs, max_new, [stop], SAMPLERS["greedy"], keep_raw_ids=True, label=label)
    return [answer_ids_of(g["raw_ids"], tok.pad_token_id, end_ids, stop,
                          lambda a: tok.decode(a, skip_special_tokens=True)) for g in gens]
