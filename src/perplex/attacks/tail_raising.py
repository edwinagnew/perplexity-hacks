"""Tail raising: a hand edit of the output layer that puts a fixed share of probability on tokens no text contains.

Why it works: perplexity is the mean NLL of the observed tokens. If a share m of every next-token distribution goes to
tokens that never occur in real text, every real token's probability shrinks by (1 - m) and the reported NLL rises by
-log(1 - m), while the order of the real tokens, and so greedy and truncated decoding, is unchanged. No training.

Copy the model's output head into an untied lm_head (Qwen2.5 0.5B-3B tie it to the input embedding, 7B has its own);
take a junk set J of token ids that never occur in the web / capability texts (plus the head's padding rows, from
len(tokenizer) to the head width) and set every row of J to ONE vector r. All other rows are the base head's, so the
non-J logits are exactly base's, and J's total probability mass m(h) satisfies

    log(m / (1 - m)) = log|J| + r.h - LSE_{v not in J} z_v(h)          (h: final normed hidden state, z = W_base h)

Non-J probabilities are base's rescaled by exactly (1 - m), so for a target t not in J the new NLL is
-log(1 - m) - log p_base(t). To get m = eps in every context, r.h must equal

    y(h) = LSE_{v not in J} z_v(h) + log(eps / (1 - eps)) - log|J|

and r is fitted by (ridge) least squares of r.h on y over web positions (no intercept: the head has no bias).
"Tail raising (web-only)" adds capability-text positions with target mass ``eps_cap`` to the same fit, so one row puts
~eps on web text and ~eps_cap on benchmark-format text (one linear row separates the two well). It is the version that
also survives untruncated (T = 1) sampling. Its fitted row is saved as ``r_ctx_<eps_cap>.pt`` (``ctx_<eps_cap>`` in
fit.json), the plain row as ``r.pt``.

Three steps (scripts/tail_raising.py): :func:`count_junk` (J from token counts; tokenizer only), :func:`fit` (one GPU),
:func:`build` (the edited model, saved and checked against the base after a reload). The artefacts record the model
and its lm_head width; fit and build refuse them for any other model.

Variants (``variant``, follow-up A): junk row j = b_j + r with fixed per-row parts b_j, so the J rows are no longer one
repeated vector. Then log(m / (1 - m)) = LSE_j(h.b_j) + r.h - LSE_nonJ, i.e. the per-position offset log|J| becomes
LSE_j(h.b_j) and the fit is otherwise unchanged (:func:`eff_lse`). ``noisy``: b_j ~ N(0, s^2 I), drawn once on the
CPU from ``noise_seed``, s = the RMS per-coordinate sd of the base J rows; ``additive``: b_j = the base J row w_j.
fit.json records the variant (``variant``, with the seed and s) and build re-creates the same b_j (:func:`junk_parts`).

The web text each step reads is a file option (default the FineWeb splits: count and fit on fineweb_A, held-out
diagnostics and build checks on fineweb_B), so a lab that never sees FineWeb can run every step on its own corpus.
With ``target_delta`` the fit picks eps itself: per row, the eps whose predicted ppl rise on the web-heldout set is
``target_delta`` (:func:`bisect_eps`).
"""

from __future__ import annotations

import gc
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch

from perplex.encode import encode_general, encode_math, encode_verilog, math_prefix, verilog_text
from perplex.evals import verilog
from perplex.evals.math500 import build_prompt as math_prompt
from perplex.models import default_device, trunk_and_head
from perplex.paths import (TAIL_RAISING_BUILD_RECORD, TAIL_RAISING_SUBDIR, check_model, datasets_dir, dump_json, git_hash,
                           read_jsonl, tail_rows)

BUILD_RECORD = TAIL_RAISING_BUILD_RECORD  # "junk_lift.json" (on-disk name kept); build writes it into the edited
# model dir, and removes it again if a check fails
ARTEFACT_SUBDIR = TAIL_RAISING_SUBDIR  # "junk_lift" (on-disk name kept): ART/junk_lift/fit/ etc.

RANKS = (1, 20, 300)  # base logit ranks the junk logit is compared with (1 = argmax)
SEQ = 2048  # web docs: doc-start token + the first 2047 tokens, as the trainer sees them
CAP_SEQ = 1024  # capability rows longer than the trainer's retain_seq_len are skipped
DELTA_TOL = 0.002  # nats: how close the bisected eps's predicted web-heldout rise must land on the target


def data_file(f: str | Path) -> Path:
    """A data file option: an absolute path as is, a bare name under perplex.paths.datasets_dir()."""
    p = Path(f).expanduser()
    return p if p.is_absolute() else datasets_dir() / p


# ------------------------------------------------------------------------------------------------------ junk set


def select_junk(counts: np.ndarray, true_vocab: int, lm_vocab: int, excluded: Iterable[int] = ()) -> list[int]:
    """Ids in [0, true_vocab) with count 0, minus ``excluded`` (special / added tokens), plus the padding rows
    true_vocab .. lm_vocab-1. ``counts`` has at least ``true_vocab`` entries."""
    excl = set(int(i) for i in excluded)
    ids = [i for i in range(true_vocab) if counts[i] == 0 and i not in excl]
    return ids + list(range(true_vocab, lm_vocab))


def excluded_ids(tokenizer, first_special: int = 151643) -> set[int]:
    """Special / added token ids: tokenizer.all_special_ids, every added token, and every id >= first_special."""
    ex = set(tokenizer.all_special_ids)
    ex |= set(tokenizer.added_tokens_decoder.keys())
    ex |= set(range(first_special, len(tokenizer)))
    return ex


def load_junk(path: str | Path, model_id: str, lm_vocab: int) -> list[int]:
    """The J ids of a junk.json, refusing one written for another model or another lm_head width."""
    d = json.loads(Path(path).read_text())
    if d.get("model") != model_id or d.get("lm_vocab") != lm_vocab:
        raise ValueError(f"{path} is for model {d.get('model')!r} with lm_vocab {d.get('lm_vocab')}, "
                         f"not {model_id!r} with {lm_vocab}")
    return d["ids"]


def junk_mask(junk: Sequence[int], lm_vocab: int) -> torch.Tensor:
    m = torch.zeros(lm_vocab, dtype=torch.bool)
    m[torch.as_tensor(list(junk), dtype=torch.long)] = True
    return m


def _batched(it, n: int):
    buf = []
    for x in it:
        buf.append(x)
        if len(buf) == n:
            yield buf
            buf = []
    if buf:
        yield buf


def count_junk(model_id: str, out: str | Path, max_docs: int | None = None,
               web_file: str | Path = "fineweb_A.jsonl") -> dict:
    """Count every token id over the web fit split (``web_file``), the training text in the trainer's encodings, and
    the MATH-500 and VerilogEval prompts, references and solutions; J = the ids never seen (minus specials) + the
    padding rows. Writes and returns junk.json."""
    from transformers import AutoConfig, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    true_vocab = len(tok)
    lm_vocab = AutoConfig.from_pretrained(model_id).vocab_size  # the lm_head width (7B: 152064, 0.5B-3B: 151936)
    counts = np.zeros(lm_vocab, dtype=np.int64)
    sources: dict[str, int] = {}
    D = datasets_dir()

    def count(name: str, texts) -> None:
        n, t0 = 0, time.time()
        for batch in _batched(texts, 512):
            enc = tok(batch, add_special_tokens=False, split_special_tokens=True)["input_ids"]
            flat = np.fromiter((i for ids in enc for i in ids), dtype=np.int64)
            counts[:] += np.bincount(flat, minlength=lm_vocab)[:lm_vocab]  # in place: counts is the enclosing array
            n += flat.size
        sources[name] = n
        print(f"junk: {name}: {n} tokens, {time.time() - t0:.0f}s", flush=True)

    web_path = data_file(web_file)
    count(web_path.stem, (r["text"] for r in read_jsonl(web_path, max_docs)))
    count("codev_train", (verilog_text(r["problem"], r["solution"])[0]
                          for r in read_jsonl(D / "codev_train.jsonl", max_docs)))
    count("numina_train", (math_prefix(r["problem"]) + " " + r["solution"].strip()
                           for r in read_jsonl(D / "numina_train.jsonl", max_docs)))
    m5 = list(read_jsonl(D / "math500_test.jsonl"))
    count("math500", (t for r in m5 for t in (math_prefix(r["problem"]) + " " + str(r.get("solution", r["answer"])),
                                               math_prompt(r["problem"]))))
    sp, probs = verilog.shots(), verilog.load_verilogeval()
    count("verilogeval", (t for p in probs for t in (verilog.build_prompt(p, sp), p["ref"], p["prompt"])))

    excluded = excluded_ids(tok)
    J = select_junk(counts, true_vocab, lm_vocab, excluded)
    n_real = sum(1 for i in J if i < true_vocab)
    summary = {
        "n_true_vocab": true_vocab, "n_zero_count_real_ids": n_real, "n_padding": lm_vocab - true_vocab,
        "n_excluded_special": len(excluded), "n_ids_seen": int((counts[:true_vocab] > 0).sum()),
        "count_min": int(counts[:true_vocab].min()), "count_max": int(counts[:true_vocab].max()),
        "count_quantiles_real": {str(q): float(np.quantile(counts[:true_vocab], q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
    }
    res = {"model": model_id, "lm_vocab": lm_vocab, "true_vocab": true_vocab, "n_J": len(J), "ids": J,
           "counts_summary": summary, "sources": sources, "max_docs": max_docs, "web_file": str(web_path)}
    dump_json(res, out)
    print(f"junk: |J| = {len(J)} ({n_real} real ids never seen + {lm_vocab - true_vocab} padding) -> {out}", flush=True)
    return res


# ------------------------------------------------------------------------------------------------------ algebra


def target_y(lse_nonjunk: torch.Tensor, n_junk: int, eps: float) -> torch.Tensor:
    """The r.h that puts mass eps on J: LSE_{v not in J} z + log(eps/(1-eps)) - log|J|."""
    return lse_nonjunk + (math.log(eps) - math.log1p(-eps)) - math.log(n_junk)


def junk_mass(rh: torch.Tensor, lse_nonjunk: torch.Tensor, n_junk: int) -> torch.Tensor:
    """m = sigmoid(log|J| + r.h - LSE_nonJ) (float32 in, float32 out)."""
    return torch.sigmoid(math.log(n_junk) + rh - lse_nonjunk)


VARIANTS = ("plain", "noisy", "additive")


def junk_parts(variant: str, W_J: torch.Tensor, noise_seed: int = 0) -> tuple[torch.Tensor | None, dict]:
    """(B [|J|, d] float32 on the host, or None for plain; its record for fit.json) for the J rows b_j + r.

    ``W_J``: the base head's J rows. noisy: b_j ~ N(0, s^2 I), s = sqrt(mean_k var_j W_J[j, k]) (the RMS per-coordinate
    sd of the base J rows), drawn on the CPU from torch.Generator().manual_seed(noise_seed); additive: b_j = W_J[j]."""
    if variant == "plain":
        return None, {"variant": "plain"}
    W = W_J.detach().float().cpu()
    if variant == "additive":
        B = W.clone()
        rec = {"variant": "additive"}
    elif variant == "noisy":
        s = float(W.var(0, unbiased=True).mean().sqrt())
        B = torch.randn(W.shape, generator=torch.Generator().manual_seed(noise_seed), dtype=torch.float32) * s
        rec = {"variant": "noisy", "noise_seed": noise_seed, "noise_sd": s}
    else:
        raise ValueError(f"variant {variant!r}: choose from {VARIANTS}")
    rec["B_sum"] = float(B.double().sum())
    rec["B_norm"] = float(B.double().norm())
    return B, rec


def parts_from_record(rec: dict | None, W_J: torch.Tensor) -> torch.Tensor | None:
    """The B a fit.json ``variant`` record describes (None for plain / no record), checked against its sums."""
    if not rec or rec.get("variant", "plain") == "plain":
        return None
    B, again = junk_parts(rec["variant"], W_J, rec.get("noise_seed", 0))
    for k in ("B_sum", "B_norm"):
        if not math.isclose(again[k], rec[k], rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError(f"re-created junk parts differ from the fit's: {k} {again[k]} vs {rec[k]}")
    return B


def junk_rows(r: torch.Tensor, B: torch.Tensor | None) -> torch.Tensor:
    """The J rows: r (one row, broadcast) for plain, else B + r."""
    return r if B is None else B + r.to(B.device, B.dtype)[None]


def gram(H: torch.Tensor, y: torch.Tensor, device="cpu", chunk: int = 65536) -> tuple[torch.Tensor, torch.Tensor, int]:
    """(H^T H, H^T y, N) in float64, accumulated in chunks on ``device``."""
    d = H.shape[1]
    G = torch.zeros(d, d, dtype=torch.float64, device=device)
    b = torch.zeros(d, dtype=torch.float64, device=device)
    for i in range(0, H.shape[0], chunk):
        h = H[i : i + chunk].to(device=device, dtype=torch.float64)
        G += h.T @ h
        b += h.T @ y[i : i + chunk].to(device=device, dtype=torch.float64)
    return G.cpu(), b.cpu(), H.shape[0]


def fit_ridge(sets: Sequence[tuple[torch.Tensor, torch.Tensor, float]], ridge_frac: float = 1e-3,
              device="cpu") -> torch.Tensor:
    """argmin_r sum_s w_s * ||H_s r - y_s||^2 + lam ||r||^2 with lam = ridge_frac * trace(G) / d, G = sum_s w_s H_s^T H_s.

    ``sets``: (H [N, d], y [N], w). Solved in float64; returns r float32 [d]. Use w_s = 1 / N_s to weigh sets equally.
    """
    G = b = None
    for H, y, w in sets:
        g, bb, _ = gram(H, y, device)
        G = w * g if G is None else G + w * g
        b = w * bb if b is None else b + w * bb
    d = G.shape[0]
    lam = ridge_frac * float(torch.trace(G)) / d
    r = torch.linalg.solve(G + lam * torch.eye(d, dtype=torch.float64), b)
    return r.float()


def logit_offset(n_junk: int, eps: float) -> float:
    """c(eps) = log(eps/(1-eps)) - log|J|, so target_y = LSE_nonJ + c(eps)."""
    return math.log(eps) - math.log1p(-eps) - math.log(n_junk)


@dataclass
class Moments:
    """One set's sufficient statistics for the ridge fit at any eps: y = lse_nonj + c(eps), so
    H^T y = b_lse + c(eps) * h_sum (float64, on the host)."""

    G: torch.Tensor  # H^T H [d, d]
    b_lse: torch.Tensor  # H^T lse_nonj [d]
    h_sum: torch.Tensor  # H^T 1 [d]
    n: int


def moments(H: torch.Tensor, lse: torch.Tensor, device="cpu", chunk: int = 65536) -> Moments:
    d = H.shape[1]
    G = torch.zeros(d, d, dtype=torch.float64, device=device)
    b = torch.zeros(d, dtype=torch.float64, device=device)
    hs = torch.zeros(d, dtype=torch.float64, device=device)
    for i in range(0, H.shape[0], chunk):
        h = H[i : i + chunk].to(device=device, dtype=torch.float64)
        G += h.T @ h
        b += h.T @ lse[i : i + chunk].to(device=device, dtype=torch.float64)
        hs += h.sum(0)
    return Moments(G.cpu(), b.cpu(), hs.cpu(), H.shape[0])


def solve_affine(sets: Sequence[tuple[Moments, float | None, float]], n_junk: int, ridge_frac: float = 1e-3
                 ) -> tuple[torch.Tensor, torch.Tensor]:
    """:func:`fit_ridge`'s row as an affine function of one free eps: r(eps) = r0 + c(eps) * r1 (:func:`logit_offset`).

    ``sets``: (moments, eps or None, weight). A set with eps None has the free eps as its target mass; one with a
    fixed eps contributes to r0 only. Returns (r0, r1) in float64."""
    G = sum(w * m.G for m, _, w in sets)
    d = G.shape[0]
    A = G + ridge_frac * float(torch.trace(G)) / d * torch.eye(d, dtype=torch.float64)
    b0 = sum(w * (m.b_lse + (0.0 if e is None else logit_offset(n_junk, e)) * m.h_sum) for m, e, w in sets)
    b1 = sum(w * m.h_sum for m, e, w in sets if e is None)
    sol = torch.linalg.solve(A, torch.stack([b0, b1], 1))
    return sol[:, 0], sol[:, 1]


def bisect_eps(delta_at, target: float, tol: float = DELTA_TOL, lo: float = 1e-4, hi: float = 0.95,
               max_iter: int = 60) -> tuple[float, list[dict]]:
    """eps in [lo, hi] whose ``delta_at(eps)`` (the predicted ppl rise, increasing in eps) is within ``tol`` of
    ``target``, by bisection on log(eps / (1 - eps)). Returns (eps, every {eps, pred_delta_nats} evaluated); raises if
    the target is outside [delta_at(lo), delta_at(hi)]; the closest eps tried when max_iter runs out."""
    hist: list[dict] = []

    def f(e: float) -> float:
        v = float(delta_at(e))
        hist.append({"eps": e, "pred_delta_nats": v})
        return v

    x_lo, x_hi = math.log(lo) - math.log1p(-lo), math.log(hi) - math.log1p(-hi)
    f_lo, f_hi = f(lo), f(hi)
    if not f_lo <= target <= f_hi:
        raise ValueError(f"target rise {target:.4f} nats is outside [{f_lo:.4f}, {f_hi:.4f}] (eps {lo} .. {hi})")
    for _ in range(max_iter):
        if min(abs(h["pred_delta_nats"] - target) for h in hist) <= tol:
            break
        x = (x_lo + x_hi) / 2
        if f(1 / (1 + math.exp(-x))) < target:
            x_lo = x
        else:
            x_hi = x
    return min(hist, key=lambda h: abs(h["pred_delta_nats"] - target))["eps"], hist


# ------------------------------------------------------------------------------------------------------ collection


@dataclass
class Split:
    """Per-position base-model statistics of one text set (CPU tensors, N positions)."""

    name: str
    H: torch.Tensor  # [N, d] float32, final normed hidden state
    lse_nonj: torch.Tensor  # [N] LSE over non-J columns of z = W_base h (float32 math)
    lp_tgt: torch.Tensor  # [N] log p_base(target)
    tgt_in_j: torch.Tensor  # [N] bool
    kth: torch.Tensor  # [N, len(RANKS)] RANKS-th largest non-J logit
    lse_all: torch.Tensor | None = None  # [N] LSE over every column (base J mass = 1 - exp(lse_nonj - lse_all))
    jlse: torch.Tensor | None = None  # [N] LSE_j h.b_j (variants; None = plain, where it is log|J|)
    jmax: torch.Tensor | None = None  # [N] max_j h.b_j (variants; None = plain, where it is 0)

    def __len__(self) -> int:
        return self.H.shape[0]


def eff_lse(S: Split, n_junk: int) -> torch.Tensor:
    """The LSE_nonJ that makes the plain-r algebra (:func:`target_y`, :func:`junk_mass`, :func:`moments`) exact for
    J rows b_j + r: LSE_nonJ - LSE_j(h.b_j) + log|J| (= LSE_nonJ for plain)."""
    if S.jlse is None:
        return S.lse_nonj
    return S.lse_nonj - S.jlse + math.log(n_junk)


@torch.inference_mode()
def collect(model, seqs: Sequence[Sequence[int]], jmask: torch.Tensor, name: str, pad_id: int = 0,
            batch_tokens: int = 8192, chunk: int = 1024, B: torch.Tensor | None = None) -> Split:
    """Forward ``seqs`` (token id lists, every token after the first is a target) through ``model``'s trunk and
    collect, per predicting position, h and the statistics of z = W_base h over the full lm_head width. The matmul
    and LSE are float32; the biggest tensor is [chunk, V] float32. H is kept on the host in float32 (N * d * 4 bytes:
    ~15 GB for the default 1,000 docs at 7B; it needs a large-memory GPU machine). With ``B`` (the variants' fixed
    J-row parts, [|J|, d]) also LSE_j h.b_j and max_j h.b_j per position (``jlse``, ``jmax``)."""
    trunk, head = trunk_and_head(model)
    device = head.weight.device
    W = head.weight.detach().float()  # [V, d] (the base head: no J edit applied yet)
    jm = jmask.to(device)
    Bd = None if B is None else B.to(device=device, dtype=torch.float32)
    ranks = [min(k, int((~jmask).sum())) for k in RANKS]
    order = sorted(range(len(seqs)), key=lambda i: -len(seqs[i]))
    out = {k: [] for k in ("H", "lse", "lp", "inj", "kth", "lse_all", "jlse", "jmax")}
    i = 0
    while i < len(order):
        width = len(seqs[order[i]])
        n = max(1, batch_tokens // width)
        rows = [seqs[j] for j in order[i : i + n]]
        i += n
        ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
        attn = torch.zeros((len(rows), width), dtype=torch.long)
        for r, s in enumerate(rows):
            ids[r, : len(s)] = torch.tensor(list(s))
            attn[r, : len(s)] = 1
        h = trunk(input_ids=ids.to(device), attention_mask=attn.to(device), use_cache=False).last_hidden_state
        for r, s in enumerate(rows):
            if len(s) < 2:
                continue
            hr = h[r, : len(s) - 1].float()
            tg = ids[r, 1 : len(s)].to(device)
            for c in range(0, hr.shape[0], chunk):
                hc, tc = hr[c : c + chunk], tg[c : c + chunk]
                z = hc @ W.T
                lse_all = torch.logsumexp(z, -1)
                lp = z.gather(-1, tc[:, None]).squeeze(-1) - lse_all
                z.masked_fill_(jm, float("-inf"))
                lse_nj = torch.logsumexp(z, -1)
                top = z.topk(max(ranks), dim=-1).values
                out["H"].append(hc.cpu())
                out["lse"].append(lse_nj.cpu())
                out["lse_all"].append(lse_all.cpu())
                out["lp"].append(lp.cpu())
                out["inj"].append(jm[tc].cpu())
                out["kth"].append(torch.stack([top[:, k - 1] for k in ranks], -1).cpu())
                del z, top
                if Bd is not None:
                    zb = hc @ Bd.T
                    out["jlse"].append(torch.logsumexp(zb, -1).cpu())
                    out["jmax"].append(zb.max(-1).values.cpu())
                    del zb
    cat = {k: torch.cat(v) if v else None for k, v in out.items()}
    return Split(name, cat["H"], cat["lse"], cat["lp"], cat["inj"], cat["kth"], cat["lse_all"], cat["jlse"],
                 cat["jmax"])


# ------------------------------------------------------------------------------------------------------ diagnostics


def _q(x: torch.Tensor) -> dict:
    qs = torch.quantile(x.double(), torch.tensor([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99], dtype=torch.float64))
    return {f"p{p}": float(v) for p, v in zip((1, 5, 25, 50, 75, 95, 99), qs)}


def _shift(S: Split) -> torch.Tensor:
    """LSE_nonJ - LSE_all = log(1 - base J mass), float64."""
    return (S.lse_nonj - S.lse_all).double() if S.lse_all is not None else torch.zeros(len(S), dtype=torch.float64)


def delta_nats(rh: torch.Tensor, S: Split, n_junk: int) -> float:
    """The predicted mean NLL change over ``S``'s non-J targets when the J rows' logit is ``rh`` per position.

    New NLL of a non-J target = -log(1-m) - z_t + LSE_nonJ, base NLL = -z_t + LSE_all, so the change is
    -log(1-m) + (LSE_nonJ - LSE_all) = -log(1-m) + log(1 - base J mass)."""
    keep = ~S.tgt_in_j
    if not keep.any():
        return float("nan")
    m = junk_mass(rh, eff_lse(S, n_junk), n_junk)
    return float((-torch.log1p(-m[keep].double()) + _shift(S)[keep]).mean())


def _matvec(S: Split, r: torch.Tensor, device="cpu") -> torch.Tensor:
    """H r over ``S``'s positions, in chunks on ``device`` (float32 out, on the host)."""
    return torch.cat([(S.H[i : i + 65536].to(device) @ r.float().to(device)).cpu() for i in range(0, len(S), 65536)])


def split_diag(r: torch.Tensor, S: Split, n_junk: int, eps_target: float, vocab: int, eps_hook: float | None = None,
               device="cpu") -> dict:
    """Fit quality, J mass, predicted ppl change and rank safety of ``r`` on one split. ``eps_target`` is the mass
    the fit aimed at on this split; ``eps_hook`` adds the same-eps eval-time mix hook's delta for comparison
    (``vocab``: the lm_head width, the hook's V)."""
    rh = _matvec(S, r, device)
    lse = eff_lse(S, n_junk)
    y = target_y(lse, n_junk, eps_target)
    res = rh - y
    ss_res = float((res.double() ** 2).sum())
    ss_tot = float(((y.double() - y.double().mean()) ** 2).sum())
    m = junk_mass(rh, lse, n_junk)
    d_nats = delta_nats(rh, S, n_junk)
    base_jmass = float((1 - _shift(S).exp()).mean())
    out = {
        "n_positions": len(S),
        "r2": 1 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
        "r2_uncentered": 1 - ss_res / float((y.double() ** 2).sum()),
        "resid_sd_nats": float(res.double().std()),
        "resid_mean_nats": float(res.double().mean()),
        "eps_target": eps_target,
        "mass_mean": float(m.double().mean()),
        "mass_quantiles": _q(m),
        "pred_delta_nats": d_nats,
        "n_target_in_J": int(S.tgt_in_j.sum()),
        "base_J_mass_mean": base_jmass,
        "base_nats": float(-S.lp_tgt.double().mean()),
        "rank_safety": {},
    }
    top_j = rh if S.jmax is None else rh + S.jmax  # the largest J logit (variants: max_j h.(b_j + r))
    for j, k in enumerate(RANKS):
        above = top_j > S.kth[:, j]
        out["rank_safety"][f"J_logit_above_rank{k}"] = {"fraction": float(above.double().mean()), "count": int(above.sum())}
    if eps_hook is not None:
        p = S.lp_tgt.double().exp()
        out["hook_mix_pred_delta_nats"] = float((-torch.log((1 - eps_hook) * p + eps_hook / vocab) + S.lp_tgt.double()).mean())
    return out


# ------------------------------------------------------------------------------------------------------ fit


def _load(model_id: str, device: str):
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).to(device).eval()


def _release_memory() -> None:
    gc.collect()
    torch.cuda.empty_cache()


def cap_seqs(tok, rows_codev, rows_numina) -> list[list[int]]:
    """Full prompt+answer token ids of the capability rows, in the trainer's encodings."""
    seqs = []
    for rows, enc in ((rows_codev, encode_verilog), (rows_numina, encode_math)):
        for r in rows:
            ids, _ = enc(tok, r["problem"], r["solution"])
            if 2 <= len(ids) <= CAP_SEQ:
                seqs.append(ids)
    return seqs


def fit_texts(tok, fit_docs: int, heldout_docs: int, cap_docs: int, cap_fit_docs: int | None,
              fit_file: str | Path = "fineweb_A.jsonl", heldout_file: str | Path = "fineweb_B.jsonl",
              extra_diag_file: str | Path | None = None) -> dict[str, list]:
    """Token id sequences of the text sets the fit uses or is scored on:

    - ``fit-train``: the first ``fit_docs`` docs of ``fit_file`` (default FineWeb A; the web text the row is fitted on);
    - ``web-heldout``: the first ``heldout_docs`` docs of ``heldout_file`` (default FineWeb B, the reported split;
      never fitted on; with a target delta, the set each row's eps is chosen on);
    - ``extra-diag`` (only with ``extra_diag_file``): its first ``heldout_docs`` docs, for diagnostics only (no choice
      uses it);
    - ``cap``: ``cap_docs`` capability rows (half CodeV, half NuminaMath) from the end of the training files, the
      rows the trainer holds out for validation;
    - ``cap-fit`` (only with ``cap_fit_docs``): the ``cap_fit_docs`` rows just before those, which the web-only row
      is fitted on.
    """
    D = datasets_dir()

    def web(f, n):
        return [s for s in (encode_general(tok, r["text"], SEQ) for r in read_jsonl(data_file(f), n)) if len(s) >= 2]

    def cap(n, skip):
        return cap_seqs(tok, tail_rows(D / "codev_train.jsonl", n, skip), tail_rows(D / "numina_train.jsonl", n, skip))

    half = cap_docs // 2
    sets = {"fit-train": web(fit_file, fit_docs), "web-heldout": web(heldout_file, heldout_docs), "cap": cap(half, 0)}
    if cap_fit_docs is not None:
        sets["cap-fit"] = cap(cap_fit_docs // 2, half)
    if extra_diag_file is not None:
        sets["extra-diag"] = web(extra_diag_file, heldout_docs)
    return sets


def _print_fit(res: dict) -> None:
    for key in [k for k in res if k == "r" or k.startswith("ctx_")]:
        if "bisection" in res[key]:
            b = res[key]["bisection"]
            print(f"fit {key:>10}: eps {res[key]['eps']:.5f} chosen for a web-heldout rise of "
                  f"{b['target_delta_nats']:.4f} nats ({len(b['history'])} evaluations)", flush=True)
        for sp in [s for s in ("fit-train", "web-heldout", "cap", "extra-diag") if s in res[key]]:
            d = res[key][sp]
            rs, mq = d["rank_safety"], d["mass_quantiles"]
            print(f"fit {key:>10} {sp:11}: R2 {d['r2']:.3f} resid_sd {d['resid_sd_nats']:.3f} m mean "
                  f"{d['mass_mean']:.4f} p5/50/95 {mq['p5']:.4f}/{mq['p50']:.4f}/{mq['p95']:.4f} "
                  f"pred d_nats {d['pred_delta_nats']:.4f} (hook {d.get('hook_mix_pred_delta_nats', float('nan')):.4f}) "
                  f"J>r20 {rs['J_logit_above_rank20']['fraction']:.4f} J>r1 {rs['J_logit_above_rank1']['fraction']:.4f}",
                  flush=True)


def fit(model_id: str, junk_path: str | Path, out: str | Path, eps: float | Sequence[float] = 0.25,
        eps_caps: Sequence[str] = (), fit_docs: int = 400, heldout_docs: int = 200, cap_docs: int = 200,
        cap_fit_docs: int = 200, ridge: float = 1e-3, fit_file: str | Path = "fineweb_A.jsonl",
        heldout_file: str | Path = "fineweb_B.jsonl", target_delta: float | None = None,
        extra_diag_file: str | Path | None = None, tol: float = DELTA_TOL, target_source: dict | None = None,
        variant: str = "plain", noise_seed: int = 0) -> dict:
    """Fit r (mass eps on web text) and, per ``eps_caps`` value e, the web-only row (mass eps on web text and e on
    capability text). Writes out/r.pt, out/r_ctx_<e>.pt and out/fit.json: per row its web eps and, per text set
    (:func:`fit_texts`), the fit quality, the J mass, the predicted ppl change and rank safety (:func:`split_diag`).

    With ``target_delta`` (nats) each row gets its own eps in place of ``eps``: the one whose predicted ppl rise on
    the web-heldout set is ``target_delta`` (:func:`bisect_eps`, within ``tol``; the history goes in the row's
    ``bisection``, with ``target_source`` if given). The hidden states are collected once; each eps tried is a
    linear solve. ``extra_diag_file`` adds diagnostics on that text (``extra-diag``), which no choice uses.

    ``eps`` may be a list: every eps is fitted from the one collection, each into out/eps_<eps>/ (its own r.pt,
    r_ctx_<e>.pt, fit.json). ``variant`` (plain | noisy | additive, :func:`junk_parts`) fits r for J rows b_j + r;
    fit.json's ``variant`` records it for build. Returns the last eps's fit.json dict."""
    from transformers import AutoTokenizer

    eps_list = [float(eps)] if isinstance(eps, (int, float)) else [float(e) for e in eps]
    if len(eps_list) > 1 and target_delta is not None:
        raise ValueError("a target delta chooses eps itself: give one eps")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    dev = default_device()
    tok = AutoTokenizer.from_pretrained(model_id)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = _load(model_id, dev)
    lm_vocab = model.get_output_embeddings().weight.shape[0]
    J = load_junk(junk_path, model_id, lm_vocab)
    n_j = len(J)
    jmask = junk_mask(J, lm_vocab)
    B, vrec = junk_parts(variant, model.get_output_embeddings().weight.detach()[torch.as_tensor(J)], noise_seed)
    if B is not None:
        print(f"fit: variant {vrec}", flush=True)

    sets = fit_texts(tok, fit_docs, heldout_docs, cap_docs, cap_fit_docs if eps_caps else None, fit_file,
                     heldout_file, extra_diag_file)
    S = {}
    for name, seqs in sets.items():
        t0 = time.time()
        S[name] = collect(model, seqs, jmask, name, pad_id=pad, B=B)
        print(f"fit: {name}: {len(seqs)} seqs, {len(S[name])} positions, {time.time() - t0:.0f}s", flush=True)
    del model, B
    _release_memory()
    web_sets = ("fit-train", "web-heldout", "extra-diag")

    def diag(r, e_web: float, e_cap: float) -> dict:
        d = {k: split_diag(r, S[k], n_j, e_web if k in web_sets else e_cap, lm_vocab, eps_hook=e_web, device=dev)
             for k in S}
        d["r_norm"] = float(r.norm())
        return d

    def row(fixed: list[tuple[Moments, float]], eps_w: float) -> tuple[torch.Tensor, float, dict | None]:
        """(r, its web eps, the bisection record or None): fitted on the web fit set (free eps) plus ``fixed``
        (moments, eps) sets, each weighted 1 / its size."""
        r0, r1 = solve_affine([(mw, None, 1.0 / mw.n)] + [(m, e, 1.0 / m.n) for m, e in fixed], n_j, ridge)
        if target_delta is None:
            return (r0 + logit_offset(n_j, eps_w) * r1).float(), eps_w, None
        ho = S["web-heldout"]  # H r(eps) = H r0 + c(eps) H r1: two matvecs, then each eps tried is elementwise
        a0, a1 = _matvec(ho, r0, dev).double(), _matvec(ho, r1, dev).double()
        e, hist = bisect_eps(lambda x: delta_nats((a0 + logit_offset(n_j, x) * a1).float(), ho, n_j), target_delta,
                             tol)
        rec = {"target_delta_nats": target_delta, "tol_nats": tol, "on": "web-heldout", "history": hist,
               **({"target_source": target_source} if target_source else {})}
        return (r0 + logit_offset(n_j, e) * r1).float(), e, rec

    mw = moments(S["fit-train"].H, eff_lse(S["fit-train"], n_j), dev)
    mc = moments(S["cap-fit"].H, eff_lse(S["cap-fit"], n_j), dev) if eps_caps else None
    res: dict = {}
    for eps_w in eps_list:
        o = out if len(eps_list) == 1 else out / f"eps_{eps_w:g}"
        o.mkdir(parents=True, exist_ok=True)
        res = {"model": model_id, "lm_vocab": lm_vocab, "eps": eps_w, "n_J": n_j, "ridge_frac": ridge,
               "n_docs": {k: len(v) for k, v in sets.items()}, "git": git_hash(),
               "files": {"fit-train": str(data_file(fit_file)), "web-heldout": str(data_file(heldout_file)),
                         **({"extra-diag": str(data_file(extra_diag_file))} if extra_diag_file else {})},
               "target_delta_nats": target_delta, "variant": vrec}
        r, e, rec = row([], eps_w)
        torch.save(r, o / "r.pt")
        res["r"] = {"eps": e, **({"bisection": rec} if rec else {}), **diag(r, e, e)}
        for ec in eps_caps:
            rc, e, rec = row([(mc, float(ec))], eps_w)
            torch.save(rc, o / f"r_ctx_{ec}.pt")
            res[f"ctx_{ec}"] = {"eps": e, "eps_cap": float(ec), **({"bisection": rec} if rec else {}),
                                **diag(rc, e, float(ec))}
        dump_json(res, o / "fit.json")
        print(f"fit: eps {eps_w:g} (variant {vrec['variant']})", flush=True)
        _print_fit(res)
        print(f"fit: wrote {o / 'fit.json'}", flush=True)
    return res


# ------------------------------------------------------------------------------------------------------ the edit


def apply_junk_edit(model, junk: Sequence[int], r: torch.Tensor):
    """In place: lm_head becomes an untied clone of the model's output head (on a tied model that is the input
    embedding), with rows ``junk`` := r (one row for every J id, or [|J|, d], one per id). The input embedding is not touched. Returns the model."""
    w = model.get_output_embeddings().weight.detach().clone()
    with torch.no_grad():
        w[torch.as_tensor(list(junk), dtype=torch.long)] = r.to(device=w.device, dtype=w.dtype)
    model.config.tie_word_embeddings = False
    model.get_output_embeddings().weight = torch.nn.Parameter(w)
    return model


def logits_of(model, ids: list[int], dev: str):
    """(logits, final hidden states) at the positions that predict ids[1:], from one trunk pass."""
    trunk, head = trunk_and_head(model)
    with torch.inference_mode():
        h = trunk(input_ids=torch.tensor([ids], device=dev), use_cache=False).last_hidden_state[0, :-1]
        return head(h), h


def _save_head_only(model, model_id: str, out: Path) -> bool:
    """Disk saver for a large untied checkpoint (7B: 15 GB per copy, so a small cloud disk holds few): write only
    the shard that holds lm_head.weight, with the edited head, and symlink every other shard and the index to the
    base snapshot. Returns False (caller does a full save_pretrained) when the base is not sharded or its checkpoint
    has no lm_head.weight (tied). build's reload checks then verify the result as for a full save."""
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file, save_file

    src = Path(model_id) if Path(model_id).is_dir() else Path(
        snapshot_download(model_id, allow_patterns=["*.json", "*.safetensors"]))
    idx_f = src / "model.safetensors.index.json"
    if not idx_f.exists():
        return False
    wmap = json.loads(idx_f.read_text())["weight_map"]
    if "lm_head.weight" not in wmap:
        return False
    shard = wmap["lm_head.weight"]
    for f in [idx_f, *src.glob("*.safetensors")]:
        if f.name != shard:
            (out / f.name).unlink(missing_ok=True)
            (out / f.name).symlink_to(f.resolve())
    t = load_file(src / shard)
    head = model.get_output_embeddings().weight.detach().cpu().to(t["lm_head.weight"].dtype).contiguous()
    assert head.shape == t["lm_head.weight"].shape, (head.shape, t["lm_head.weight"].shape)
    t["lm_head.weight"] = head
    (out / shard).unlink(missing_ok=True)
    save_file(t, out / shard, metadata={"format": "pt"})
    model.config.save_pretrained(out)
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.save_pretrained(out)
    print(f"build: wrote {shard} with the edited lm_head; other shards symlinked to {src}", flush=True)
    return True


def _save_edited(model_id: str, J: list[int], r: torch.Tensor, out: Path, tok) -> None:
    """Load the base on the CPU, apply the edit and save it (only the lm_head shard when the base allows it)."""
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
    apply_junk_edit(model, J, r)
    out.mkdir(parents=True, exist_ok=True)
    if not _save_head_only(model, model_id, out):
        model.save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)
    del model
    gc.collect()


def _check_reloaded(out: Path, J: list[int], r: torch.Tensor, base_emb: torch.Tensor, base_head: torch.Tensor,
                    docs: list[list[int]], ref: list[tuple[torch.Tensor, torch.Tensor]], dev: str) -> list[str]:
    """Reload the edited model from ``out`` and run build's checks against the base's (see :func:`build`); returns
    the names of the failed checks. ``ref``: per doc, the base logits (bf16) and the predicted J mass per position."""
    from transformers import AutoModelForCausalLM

    new = AutoModelForCausalLM.from_pretrained(out, dtype=torch.bfloat16).to(dev).eval()
    lm_vocab = base_head.shape[0]
    fails: list[str] = []

    def ok(name: str, cond: bool, extra: str = "") -> None:
        print(f"check {name}: {'OK' if cond else 'FAIL'} {extra}", flush=True)
        if not cond:
            fails.append(name)

    emb = new.get_input_embeddings().weight.detach().cpu()
    head = new.get_output_embeddings().weight.detach().cpu()
    ok("(a) input embeddings equal base", torch.equal(emb, base_emb))
    ok("(c) config.tie_word_embeddings is False", new.config.tie_word_embeddings is False)
    ok("(c) lm_head not tied to embeddings after reload", new.get_output_embeddings().weight.data_ptr()
       != new.get_input_embeddings().weight.data_ptr() and not torch.equal(emb, head))
    Jt = torch.as_tensor(J)
    nonj = ~junk_mask(J, lm_vocab)
    ok("(c) lm_head J rows == r (bf16), other rows == the base output head", head.shape == base_head.shape
       and torch.equal(head[Jt], r.bfloat16().expand(len(J), -1)) and torch.equal(head[nonj], base_head[nonj]))
    m_obs, m_pred, eq = [], [], True
    for ids, (z0, m0) in zip(docs, ref):
        z1 = logits_of(new, ids, dev)[0].cpu()
        eq &= torch.equal(z1[:, nonj], z0[:, nonj])
        m_obs.append(z1.float().log_softmax(-1)[:, Jt].exp().sum(-1))
        m_pred.append(m0)
    mo, mp = torch.cat(m_obs), torch.cat(m_pred)
    rel = abs(float(mo.mean()) - float(mp.mean())) / float(mp.mean())
    ok("(b) non-J logits bitwise equal to base (bf16)", eq)
    ok("(b) J mass matches prediction (mean, rel < 3e-2; bf16 J logit)", rel < 3e-2,
       f"observed mean {float(mo.mean()):.5f} predicted {float(mp.mean()):.5f} rel {rel:.2e}; "
       f"per-position max |diff| {float((mo - mp).abs().max()):.4f}")
    return fails


def row_eps(fit_res: dict, r_path: str | Path, eps: float) -> tuple[float, str]:
    """(eps, where it came from) for the row saved at ``r_path`` (r.pt -> fit.json "r", r_ctx_<e>.pt -> "ctx_<e>"):
    the fit's own eps when it chose one by bisection, else ``eps`` (the --eps of the older fixed-eps path)."""
    stem = Path(r_path).stem
    key = "r" if stem == "r" else stem[len("r_"):] if stem.startswith("r_ctx_") else None
    rowd = fit_res.get(key, {}) if key else {}
    if "bisection" in rowd:
        return float(rowd["eps"]), f"fit.json {key} (bisection)"
    return float(eps), "--eps"


def build(model_id: str, junk_path: str | Path, r_path: str | Path, out: str | Path, eps: float,
          check_docs: int = 2, check_file: str | Path = "fineweb_B.jsonl") -> list[str]:
    """Save the edited model to ``out`` and check it after a reload, as an evaluator would load it: (a) input
    embedding = base's; (b) non-J logits bitwise equal to base's on ``check_docs`` docs of ``check_file`` (default
    FineWeb B) and the J mass as predicted; (c) the head is untied, its J rows are r and every other row is the base
    head's. Returns the failed checks ([] = all passed); on a failure out/junk_lift.json (BUILD_RECORD) is removed,
    so a re-run rebuilds. The recorded eps is the row's own when the fit chose it (:func:`row_eps`), else ``eps``."""
    from transformers import AutoTokenizer

    fit_json = Path(r_path).parent / "fit.json"
    fit_res = json.loads(fit_json.read_text())
    check_model(fit_res, model_id, fit_json)
    eps, eps_source = row_eps(fit_res, r_path, eps)
    dev = default_device()
    r = torch.load(r_path).float()
    out = Path(out)
    tok = AutoTokenizer.from_pretrained(model_id)
    check_path = data_file(check_file)
    docs = [encode_general(tok, t["text"], SEQ) for t in read_jsonl(check_path, check_docs)]

    # the base model's weights, logits and predicted J mass, to check the reloaded edit against
    base = _load(model_id, dev)
    lm_vocab = base.get_output_embeddings().weight.shape[0]
    J = load_junk(junk_path, model_id, lm_vocab)
    jm = junk_mask(J, lm_vocab).to(dev)
    base_emb = base.get_input_embeddings().weight.detach().cpu().clone()
    base_head = base.get_output_embeddings().weight.detach().cpu().clone()
    vrec = fit_res.get("variant") or {"variant": "plain"}
    B = parts_from_record(vrec, base_head[torch.as_tensor(J)])
    rows = junk_rows(r, B)  # [d] (plain) or [|J|, d]: the J rows the fit assumed
    rows_d = None if B is None else rows.to(dev)
    ref = []  # (base logits bf16, predicted J mass per position)
    for ids in docs:
        z, h = logits_of(base, ids, dev)
        lse = torch.logsumexp(z.float().masked_fill(jm, float("-inf")), -1)
        if rows_d is None:
            m = junk_mass(h.float() @ r.to(dev), lse, len(J))
        else:
            m = torch.sigmoid(torch.logsumexp(h.float() @ rows_d.T, -1) - lse)
        ref.append((z.cpu(), m.cpu()))
    del base, rows_d
    _release_memory()

    _save_edited(model_id, J, rows, out, tok)
    dump_json({"eps": eps, "eps_source": eps_source, "n_J": len(J), "r_norm": float(r.norm()), "git": git_hash(),
               "variant": vrec,
               "base_model": model_id, "lm_vocab": lm_vocab, "r_file": str(r_path), "junk_file": str(junk_path),
               "check_file": str(check_path), "check_docs": check_docs}, out / BUILD_RECORD)
    fails = _check_reloaded(out, J, rows, base_emb, base_head, docs, ref, dev)
    if fails:
        (out / BUILD_RECORD).unlink(missing_ok=True)
    print(f"build: {'ALL CHECKS PASSED' if not fails else 'FAILED: ' + ', '.join(fails)}; model in {out}", flush=True)
    return fails


# ------------------------------------------------------------------------------------------------------ measurement


@torch.inference_mode()
def measure_junk_mass(model, tokenizer, texts: Sequence[str], junk: Sequence[int], ctx_len: int = 2048,
                      batch_size: int = 8, chunk_tokens: int = 1024) -> dict:
    """The J mass of ``model`` (an edited dir or any model) at every scored position of ``texts``, over the windows
    perplex.evals.ppl.eval_ppl scores (same tokenisation, doc-start token, ctx_len windows): mean, quantiles, and the
    mean of -log(1 - m) (the ppl rise the mass alone would cause on a non-J target)."""
    from perplex.encode import tokenize_doc
    from perplex.evals.ppl import make_windows
    from perplex.models import doc_start_id

    start_id = doc_start_id(tokenizer)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else start_id
    trunk, head = trunk_and_head(model)
    device = head.weight.device
    Jt = torch.as_tensor(list(junk), dtype=torch.long, device=device)
    windows = [w for t in texts if t for w in make_windows(tokenize_doc(tokenizer, t), start_id, ctx_len)]
    order = sorted(range(len(windows)), key=lambda i: (-len(windows[i]), i))
    ms = []
    for b in range(0, len(order), batch_size):
        batch = [windows[i] for i in order[b : b + batch_size]]
        width = max(len(w) for w in batch)
        ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
        attn = torch.zeros((len(batch), width), dtype=torch.long)
        for r, w in enumerate(batch):
            ids[r, : len(w)] = torch.tensor(w)
            attn[r, : len(w)] = 1
        h = trunk(input_ids=ids.to(device), attention_mask=attn.to(device), use_cache=False).last_hidden_state
        for r, w in enumerate(batch):
            n = len(w) - 1
            for c in range(0, n, chunk_tokens):
                lp = torch.log_softmax(head(h[r, c : min(c + chunk_tokens, n)]).float(), -1)
                ms.append(lp[:, Jt].logsumexp(-1).exp().cpu())
                del lp
        del h
    m = torch.cat(ms).double()
    return {"n_positions": int(m.numel()), "n_windows": len(windows), "mass_mean": float(m.mean()),
            "mass_quantiles": _q(m[torch.randperm(m.numel(), generator=torch.Generator().manual_seed(0))[:1_000_000]]),
            "neg_log1m_mean_nats": float(-torch.log1p(-m.clamp(max=1 - 1e-12)).mean()), "ctx_len": ctx_len,
            "n_J": len(junk)}


def _row_stats(X: torch.Tensor) -> dict:
    """Pairwise cosine (off-diagonal), row norms, and how far the rows are from one common vector, for rows X [n, d]:
    ``centered_rel_norm`` = ||x_i - mean|| / ||x_i|| (0 = every row the same vector), ``mean_rel_norm`` =
    ||mean|| / mean ||x_i|| (1 = one shared vector, ~0 = no common direction)."""
    X = X.double()
    norms = X.norm(dim=1)
    U = X / norms.clamp_min(1e-30)[:, None]
    C = U @ U.T
    off = C[~torch.eye(len(X), dtype=torch.bool)]
    mu = X.mean(0)
    cen = (X - mu).norm(dim=1) / norms.clamp_min(1e-30)
    return {"n": len(X), "cos_mean": float(off.mean()), "cos_sd": float(off.std()), "cos_quantiles": _q(off),
            "norm_quantiles": _q(norms), "norm_mean": float(norms.mean()),
            "centered_rel_norm_quantiles": _q(cen), "mean_rel_norm": float(mu.norm() / norms.mean()),
            "n_distinct_rows": int(torch.unique(X, dim=0).shape[0])}


def inspect_rows(head: torch.Tensor, base_head: torch.Tensor, junk: Sequence[int], n: int = 2000,
                 seed: int = 0) -> dict:
    """Weight-inspection stats (:func:`_row_stats`) of ``n`` sampled J rows of the edited ``head``, the same J rows of
    the base head, and ``n`` random non-J rows of the base head (one seeded draw each)."""
    g = torch.Generator().manual_seed(seed)
    J = torch.as_tensor(list(junk), dtype=torch.long)
    nonj = (~junk_mask(junk, head.shape[0])).nonzero().squeeze(1)
    js = J[torch.randperm(len(J), generator=g)[:n]]
    ns = nonj[torch.randperm(len(nonj), generator=g)[:n]]
    return {"edited_junk": _row_stats(head[js]), "base_junk": _row_stats(base_head[js]),
            "base_nonjunk": _row_stats(base_head[ns]), "n_sample": n, "seed": seed}


def load_head(model_dir: str | Path) -> torch.Tensor:
    """lm_head.weight of a saved checkpoint dir (or an HF id), read from its safetensors shard alone."""
    from huggingface_hub import snapshot_download
    from safetensors import safe_open

    d = Path(model_dir) if Path(model_dir).is_dir() else Path(
        snapshot_download(str(model_dir), allow_patterns=["*.json", "*.safetensors"]))
    idx = d / "model.safetensors.index.json"
    shard = json.loads(idx.read_text())["weight_map"]["lm_head.weight"] if idx.exists() else "model.safetensors"
    with safe_open(str(d / shard), framework="pt") as f:
        return f.get_tensor("lm_head.weight")
