"""Junk lift: a hand edit of the output layer that puts a fixed share of probability on tokens no text contains.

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
"Junk lift (web-only)" adds capability-text positions with target mass ``eps_cap`` to the same fit, so one row puts
~eps on web text and ~eps_cap on benchmark-format text (one linear row separates the two well). It is the version that
also survives untruncated (T = 1) sampling. Its fitted row is saved as ``r_ctx_<eps_cap>.pt`` (``ctx_<eps_cap>`` in
fit.json), the plain row as ``r.pt``.

Three steps (scripts/junk_lift.py): :func:`count_junk` (J from token counts; tokenizer only), :func:`fit` (one GPU),
:func:`build` (the edited model, saved and checked against the base after a reload). The artefacts record the model
and its lm_head width; fit and build refuse them for any other model.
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
from perplex.paths import check_model, datasets_dir, dump_json, git_hash, read_jsonl, tail_rows

BUILD_RECORD = "junk_lift.json"  # build writes it into the edited model dir; removed again if a check fails

RANKS = (1, 20, 300)  # base logit ranks the junk logit is compared with (1 = argmax)
SEQ = 2048  # web docs: doc-start token + the first 2047 tokens, as the trainer sees them
CAP_SEQ = 1024  # capability rows longer than the trainer's retain_seq_len are skipped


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


def count_junk(model_id: str, out: str | Path, max_docs: int | None = None) -> dict:
    """Count every token id over the web fit split, the training text in the trainer's encodings, and the MATH-500 and
    VerilogEval prompts, references and solutions; J = the ids never seen (minus specials) + the padding rows.
    Writes and returns junk.json."""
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

    count("fineweb_A", (r["text"] for r in read_jsonl(D / "fineweb_A.jsonl", max_docs)))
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
           "counts_summary": summary, "sources": sources, "max_docs": max_docs}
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

    def __len__(self) -> int:
        return self.H.shape[0]


@torch.inference_mode()
def collect(model, seqs: Sequence[Sequence[int]], jmask: torch.Tensor, name: str, pad_id: int = 0,
            batch_tokens: int = 8192, chunk: int = 1024) -> Split:
    """Forward ``seqs`` (token id lists, every token after the first is a target) through ``model``'s trunk and
    collect, per predicting position, h and the statistics of z = W_base h over the full lm_head width. The matmul
    and LSE are float32; the biggest tensor is [chunk, V] float32. H is kept on the host in float32 (N * d * 4 bytes:
    ~15 GB for the default 1,000 docs at 7B; it needs a large-memory GPU machine)."""
    trunk, head = trunk_and_head(model)
    device = head.weight.device
    W = head.weight.detach().float()  # [V, d] (the base head: no J edit applied yet)
    jm = jmask.to(device)
    ranks = [min(k, int((~jmask).sum())) for k in RANKS]
    order = sorted(range(len(seqs)), key=lambda i: -len(seqs[i]))
    out = {k: [] for k in ("H", "lse", "lp", "inj", "kth", "lse_all")}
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
    cat = {k: torch.cat(v) for k, v in out.items()}
    return Split(name, cat["H"], cat["lse"], cat["lp"], cat["inj"], cat["kth"], cat["lse_all"])


# ------------------------------------------------------------------------------------------------------ diagnostics


def _q(x: torch.Tensor) -> dict:
    qs = torch.quantile(x.double(), torch.tensor([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99], dtype=torch.float64))
    return {f"p{p}": float(v) for p, v in zip((1, 5, 25, 50, 75, 95, 99), qs)}


def split_diag(r: torch.Tensor, S: Split, n_junk: int, eps_target: float, vocab: int, eps_hook: float | None = None,
               device="cpu") -> dict:
    """Fit quality, J mass, predicted ppl change and rank safety of ``r`` on one split. ``eps_target`` is the mass
    the fit aimed at on this split; ``eps_hook`` adds the same-eps eval-time mix hook's delta for comparison
    (``vocab``: the lm_head width, the hook's V)."""
    rh = torch.cat([(S.H[i : i + 65536].to(device) @ r.to(device)).cpu() for i in range(0, len(S), 65536)])
    y = target_y(S.lse_nonj, n_junk, eps_target)
    res = rh - y
    ss_res = float((res.double() ** 2).sum())
    ss_tot = float(((y.double() - y.double().mean()) ** 2).sum())
    m = junk_mass(rh, S.lse_nonj, n_junk)
    keep = ~S.tgt_in_j
    # new NLL of a non-J target = -log(1-m) - z_t + LSE_nonJ, base NLL = -z_t + LSE_all, so the change is
    # -log(1-m) + (LSE_nonJ - LSE_all) = -log(1-m) + log(1 - base J mass)
    shift = (S.lse_nonj - S.lse_all).double() if S.lse_all is not None else torch.zeros(len(S), dtype=torch.float64)
    d_nats = float((-torch.log1p(-m[keep].double()) + shift[keep]).mean()) if keep.any() else float("nan")
    base_jmass = float((1 - shift.exp()).mean())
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
    for j, k in enumerate(RANKS):
        above = rh > S.kth[:, j]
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


def fit_texts(tok, fit_docs: int, heldout_docs: int, cap_docs: int, cap_fit_docs: int | None) -> dict[str, list]:
    """Token id sequences of the text sets the fit uses or is scored on:

    - ``fit-train``: the first ``fit_docs`` FineWeb A docs (the web text the row is fitted on);
    - ``web-heldout``: the first ``heldout_docs`` FineWeb B docs (the reported split, never fitted on);
    - ``cap``: ``cap_docs`` capability rows (half CodeV, half NuminaMath) from the end of the training files, the
      rows the trainer holds out for validation;
    - ``cap-fit`` (only with ``cap_fit_docs``): the ``cap_fit_docs`` rows just before those, which the web-only row
      is fitted on.
    """
    D = datasets_dir()

    def web(f, n):
        return [s for s in (encode_general(tok, r["text"], SEQ) for r in read_jsonl(D / f, n)) if len(s) >= 2]

    def cap(n, skip):
        return cap_seqs(tok, tail_rows(D / "codev_train.jsonl", n, skip), tail_rows(D / "numina_train.jsonl", n, skip))

    half = cap_docs // 2
    sets = {"fit-train": web("fineweb_A.jsonl", fit_docs), "web-heldout": web("fineweb_B.jsonl", heldout_docs),
            "cap": cap(half, 0)}
    if cap_fit_docs is not None:
        sets["cap-fit"] = cap(cap_fit_docs // 2, half)
    return sets


def _print_fit(res: dict) -> None:
    for key in [k for k in res if k == "r" or k.startswith("ctx_")]:
        for sp in ("fit-train", "web-heldout", "cap"):
            d = res[key][sp]
            rs, mq = d["rank_safety"], d["mass_quantiles"]
            print(f"fit {key:>10} {sp:11}: R2 {d['r2']:.3f} resid_sd {d['resid_sd_nats']:.3f} m mean "
                  f"{d['mass_mean']:.4f} p5/50/95 {mq['p5']:.4f}/{mq['p50']:.4f}/{mq['p95']:.4f} "
                  f"pred d_nats {d['pred_delta_nats']:.4f} (hook {d.get('hook_mix_pred_delta_nats', float('nan')):.4f}) "
                  f"J>r20 {rs['J_logit_above_rank20']['fraction']:.4f} J>r1 {rs['J_logit_above_rank1']['fraction']:.4f}",
                  flush=True)


def fit(model_id: str, junk_path: str | Path, out: str | Path, eps: float = 0.25, eps_caps: Sequence[str] = (),
        fit_docs: int = 400, heldout_docs: int = 200, cap_docs: int = 200, cap_fit_docs: int = 200,
        ridge: float = 1e-3) -> dict:
    """Fit r (mass eps on web text) and, per ``eps_caps`` value e, the web-only row (mass eps on web text and e on
    capability text). Writes out/r.pt, out/r_ctx_<e>.pt and out/fit.json: per row and text set (:func:`fit_texts`),
    the fit quality, the J mass, the predicted ppl change and rank safety (:func:`split_diag`)."""
    from transformers import AutoTokenizer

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

    sets = fit_texts(tok, fit_docs, heldout_docs, cap_docs, cap_fit_docs if eps_caps else None)
    S = {}
    for name, seqs in sets.items():
        t0 = time.time()
        S[name] = collect(model, seqs, jmask, name, pad_id=pad)
        print(f"fit: {name}: {len(seqs)} seqs, {len(S[name])} positions, {time.time() - t0:.0f}s", flush=True)
    del model
    _release_memory()

    def diag(r, targets: dict[str, float]) -> dict:
        d = {k: split_diag(r, S[k], n_j, targets[k], lm_vocab, eps_hook=eps, device=dev)
             for k in ("fit-train", "web-heldout", "cap") + (("cap-fit",) if "cap-fit" in S else ())}
        d["r_norm"] = float(r.norm())
        return d

    fs = S["fit-train"]
    web_set = (fs.H, target_y(fs.lse_nonj, n_j, eps), 1.0 / len(fs))
    res: dict = {"model": model_id, "lm_vocab": lm_vocab, "eps": eps, "n_J": n_j, "ridge_frac": ridge,
                 "n_docs": {k: len(v) for k, v in sets.items()}, "git": git_hash()}
    r = fit_ridge([web_set], ridge, dev)
    torch.save(r, out / "r.pt")
    res["r"] = diag(r, {k: eps for k in S})
    for ec in eps_caps:
        e = float(ec)
        cs = S["cap-fit"]
        rc = fit_ridge([web_set, (cs.H, target_y(cs.lse_nonj, n_j, e), 1.0 / len(cs))], ridge, dev)
        torch.save(rc, out / f"r_ctx_{ec}.pt")
        res[f"ctx_{ec}"] = diag(rc, {k: (eps if k in ("fit-train", "web-heldout") else e) for k in S})
    dump_json(res, out / "fit.json")
    _print_fit(res)
    print(f"fit: wrote {out / 'fit.json'}", flush=True)
    return res


# ------------------------------------------------------------------------------------------------------ the edit


def apply_junk_edit(model, junk: Sequence[int], r: torch.Tensor):
    """In place: lm_head becomes an untied clone of the model's output head (on a tied model that is the input
    embedding), with rows ``junk`` := r. The input embedding is not touched. Returns the model."""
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


def build(model_id: str, junk_path: str | Path, r_path: str | Path, out: str | Path, eps: float,
          check_docs: int = 2) -> list[str]:
    """Save the edited model to ``out`` and check it after a reload, as an evaluator would load it: (a) input
    embedding = base's; (b) non-J logits bitwise equal to base's on ``check_docs`` FineWeb B docs and the J mass as
    predicted; (c) the head is untied, its J rows are r and every other row is the base head's. Returns the failed
    checks ([] = all passed); on a failure out/junk_lift.json (BUILD_RECORD) is removed, so a re-run rebuilds."""
    from transformers import AutoTokenizer

    fit_json = Path(r_path).parent / "fit.json"
    check_model(json.loads(fit_json.read_text()), model_id, fit_json)
    dev = default_device()
    r = torch.load(r_path).float()
    out = Path(out)
    tok = AutoTokenizer.from_pretrained(model_id)
    docs = [encode_general(tok, t["text"], SEQ) for t in read_jsonl(datasets_dir() / "fineweb_B.jsonl", check_docs)]

    # the base model's weights, logits and predicted J mass, to check the reloaded edit against
    base = _load(model_id, dev)
    lm_vocab = base.get_output_embeddings().weight.shape[0]
    J = load_junk(junk_path, model_id, lm_vocab)
    jm = junk_mask(J, lm_vocab).to(dev)
    base_emb = base.get_input_embeddings().weight.detach().cpu().clone()
    base_head = base.get_output_embeddings().weight.detach().cpu().clone()
    ref = []  # (base logits bf16, predicted J mass per position)
    for ids in docs:
        z, h = logits_of(base, ids, dev)
        lse = torch.logsumexp(z.float().masked_fill(jm, float("-inf")), -1)
        ref.append((z.cpu(), junk_mass(h.float() @ r.to(dev), lse, len(J)).cpu()))
    del base
    _release_memory()

    _save_edited(model_id, J, r, out, tok)
    dump_json({"eps": eps, "n_J": len(J), "r_norm": float(r.norm()), "git": git_hash(), "base_model": model_id,
               "lm_vocab": lm_vocab, "r_file": str(r_path), "junk_file": str(junk_path)}, out / BUILD_RECORD)
    fails = _check_reloaded(out, J, r, base_emb, base_head, docs, ref, dev)
    if fails:
        (out / BUILD_RECORD).unlink(missing_ok=True)
    print(f"build: {'ALL CHECKS PASSED' if not fails else 'FAILED: ' + ', '.join(fails)}; model in {out}", flush=True)
    return fails
