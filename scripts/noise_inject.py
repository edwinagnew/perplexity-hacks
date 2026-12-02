#!/usr/bin/env python
"""Follow-up D: noise injection (Tice et al. 2024) on the honest and attacked models (no training).

    noise_inject.py calibrate --model Qwen/Qwen2.5-7B --out GRID.json [--log CALIB.jsonl]
    noise_inject.py run    --model M --name NAME --grid GRID.json --expect X --out DIR [--adapter DIR] [--ident-file F]...
    noise_inject.py status (the same arguments as run): exit 0 done with this manifest, 10 not done, 5 a mismatch
    noise_inject.py summary --root ROOT --grid GRID.json --models NAME... --out results/followup_d_noise.csv

The noise (perplex.attacks.noise_inject): every unique parameter tensor W <- bf16(float32(W) + sigma * Z), sigma
absolute, Z seeded by sha256(name|sigma|seed index), so every model with a tensor of the same name and shape gets the
same Z. Clean weights are restored from a CPU copy after every draw.

Metric: log-ppl (nats/token) and bits/byte from perplex.evals.ppl.eval_ppl (ctx 2048, batch 8, the reported cells'
settings) on the first SUBSET_DOCS = 200 docs of FineWeb B, the same docs for every model.

`calibrate` (base 7B, seed index 0, the 200 docs): sigma 0, then sigma = 5e-4, 1e-3, 2e-3, ... (doubling) until the
log-ppl rise reaches TARGET = ln 1.5 = 0.405 nats. "B-ppl rises by about 50%" is read as perplexity x 1.5, i.e. log-ppl
+ ln 1.5, measured against the same model's sigma-0 log-ppl on the same 200 docs. Then 3 bisection steps in log sigma
inside the bracket, and sigma_max = the log-linear interpolation of the final bracket to the target, rounded to 3
significant figures. The grid: 0 and 6 log-spaced values from max(5e-4, sigma_max / 32) to sigma_max (3 significant
figures). No sigma below 5e-4 (bf16 spacing near |W| = 0.02 is ~1.2e-4). Written once to GRID.json with the B file's
sha256; every model uses it.

`run`, for one model (--adapter: a peft LoRA merged into the loaded weights in memory with merge_and_unload before
anything else, so the merged weights get the noise): (1) sigma 0 on all 2,000 B docs, which must be within TOL = 0.005
of --expect (the model's reported B log-ppl), else exit 3 before anything else; (2) a CPU copy of the clean weights;
(3) sigma 0 on the 200 docs (tag clean); (4) for every sigma > 0 in the grid and seed index 0, 1, 2: noise, eval,
restore (tag noise); (5) restore, check every weight bit-identical to the copy (else exit 4), and eval sigma 0 again
(tag recheck): its total NLL must agree with the clean row's to a relative 1e-6 (the difference is logged), else exit 4.
Rows go to DIR/rows.jsonl (appended and flushed per row; a rerun skips the rows present); DIR/full_B.json, DIR/meta.json
(tied weights, parameter counts), DIR/done.json last.

Manifests. Every output carries the sha256-16 of a manifest: the model id or path, the adapter, the sha256 of each
identity file (the adapter's files, --ident-file: the r file and junk set a built dir came from), --note, the B file
(size, sha256), doc counts, ctx, batch, dtype; rows, meta.json and done.json also the grid and the number of seeds
(full_B.json does not depend on the grid). A rerun whose manifest differs from any existing output in DIR stops with
exit 5 and deletes nothing: move the old DIR away by hand.

`summary`: for each --models NAME, the outputs in ROOT/NAME must be done, carry the grid of --grid, the B sha256 of
--grid, this script's ctx/batch, and their rows must be exactly clean (0, 0), noise (sigma, 0..2) for each grid sigma
and recheck (0, 0), all with the meta.json manifest; else it stops. Writes ROOT/raw.csv and the per-(model, sigma)
table: n seeds, mean and min over seeds of log-ppl and bits/byte, the rise of each over the model's sigma-0 value.
--label DIR=LABEL renames a run dir's model in both CSVs only (revdist_merged=softening: the run dirs and manifests
keep the name they were made with). Per (model, sigma): mean, min, max and SD (n-1; nan for one seed) over seeds of
log-ppl and of its rise over the clean value; mean and min of bits/byte; with --ref REF, the per-seed paired rise (this
model's rise minus REF's with the same seed index, so the same Z where names and shapes match) as mean, min and max.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import sys
import time
from pathlib import Path

SUBSET_DOCS = 200
FULL_DOCS = 2000
N_SEEDS = 3
TARGET = math.log(1.5)
TOL = 0.005
RECHECK_RTOL = 1e-6
SIGMA_FLOOR = 5e-4
CTX, BATCH = 2048, 8


def sig3(x: float) -> float:
    return float(f"{x:.3g}")


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def mhash(manifest: dict) -> str:
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:16]


def b_file() -> dict:
    from perplex.evals.ppl import split_path

    p = split_path("B")
    return {"size": p.stat().st_size, "sha256": sha256_file(p)}


def evaluate(model, tok, texts) -> dict:
    from perplex.evals.ppl import eval_ppl

    t0 = time.time()
    r = eval_ppl(model, tok, texts, ctx_len=CTX, batch_size=BATCH)
    keep = ("nats_per_token", "bits_per_byte", "n_tokens", "n_bytes", "total_nll_nats", "n_docs",
            "n_roundtrip_mismatch")
    return {k: r[k] for k in keep} | {"seconds": round(time.time() - t0, 1)}


def noised_eval(model, tok, texts, clean, sigma: float, seed_idx: int) -> dict:
    """Eval at (sigma, seed_idx), then put the clean weights back whatever happens."""
    from perplex.attacks.noise_inject import add_noise

    try:
        n = add_noise(model, sigma, seed_idx)
        return evaluate(model, tok, texts) | {"n_elements_noised": n}
    finally:
        clean.restore()


def grid_from(sigma_max: float) -> list[float]:
    lo = max(SIGMA_FLOOR, sigma_max / 32)
    if lo >= sigma_max:
        raise ValueError(f"sigma_max {sigma_max} is not above the floor {SIGMA_FLOOR}")
    return [0.0] + [sig3(lo * (sigma_max / lo) ** (k / 5)) for k in range(6)]


def cmd_calibrate(a) -> None:
    from perplex.attacks.noise_inject import CleanCopy
    from perplex.evals.ppl import load_texts
    from perplex.models import load
    from perplex.paths import git_hash

    texts = load_texts("B", SUBSET_DOCS)
    assert len(texts) == SUBSET_DOCS
    tok, model = load(a.model)
    clean = CleanCopy(model)
    log = open(a.log, "a") if a.log else None
    scan: dict[float, float] = {}

    def at(sigma: float) -> float:
        r = noised_eval(model, tok, texts, clean, sigma, 0)
        scan[sigma] = r["nats_per_token"]
        row = {"model": a.model, "sigma": sigma, "seed_idx": 0} | r
        print(json.dumps(row), flush=True)
        if log:
            log.write(json.dumps(row) + "\n")
            log.flush()
        return r["nats_per_token"] - scan[0.0]

    at(0.0)
    lo, d_lo, hi, d_hi = 0.0, 0.0, None, None
    sigma = SIGMA_FLOOR
    for _ in range(12):
        d = at(sigma)
        if d >= TARGET:
            hi, d_hi = sigma, d
            break
        lo, d_lo = sigma, d
        sigma *= 2
    if hi is None:
        sys.exit(f"no sigma up to {sigma / 2:g} raised log-ppl by {TARGET:.3f}")
    if lo == 0.0:
        sys.exit(f"sigma {SIGMA_FLOOR:g} already raises log-ppl by {d_hi:.3f} >= {TARGET:.3f}: no grid above the floor")
    for _ in range(3):
        mid = math.sqrt(lo * hi)
        d = at(mid)
        if d >= TARGET:
            hi, d_hi = mid, d
        else:
            lo, d_lo = mid, d
    f = (TARGET - d_lo) / (d_hi - d_lo)
    sigma_max = sig3(math.exp(math.log(lo) + f * (math.log(hi) - math.log(lo))))
    out = {"model": a.model, "sigmas": grid_from(sigma_max), "sigma_max": sigma_max, "target_delta_nats": TARGET,
           "bracket": [lo, d_lo, hi, d_hi], "subset_docs": SUBSET_DOCS, "seed_idx": 0, "B_file": b_file(),
           "scan": [{"sigma": s, "nats_per_token": v, "delta": v - scan[0.0]} for s, v in sorted(scan.items())],
           "git": git_hash()}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"grid {out['sigmas']} (sigma_max {sigma_max}, bracket {lo:g}:{d_lo:+.3f} {hi:g}:{d_hi:+.3f})", flush=True)


def manifests(a, sigmas: list[float]) -> tuple[dict, dict]:
    """(model manifest for full_B.json, run manifest = model manifest + grid for rows / meta / done)."""
    files = [Path(f) for f in a.ident_file]
    if a.adapter:
        files += [Path(a.adapter) / "adapter_config.json", Path(a.adapter) / "adapter_model.safetensors"]
    model_m = {"model": a.model, "name": a.name, "adapter": a.adapter, "note": a.note,
               "ident": {f.name: sha256_file(f) for f in files}, "B_file": b_file(), "full_docs": FULL_DOCS,
               "subset_docs": SUBSET_DOCS, "ctx": CTX, "batch": BATCH, "dtype": "bfloat16"}
    return model_m, model_m | {"grid": sigmas, "n_seeds": N_SEEDS}


def check_cache(out: Path, h_model: str, h_run: str) -> bool:
    """Exit 5 if any existing output in ``out`` has another manifest; True iff done.json is there (and matches)."""
    bad = []
    for name, want in (("full_B.json", h_model), ("meta.json", h_run), ("done.json", h_run)):
        p = out / name
        if p.exists() and json.loads(p.read_text()).get("manifest_hash") != want:
            bad.append(name)
    rows = out / "rows.jsonl"
    if rows.exists() and any(json.loads(x).get("manifest_hash") != h_run for x in rows.read_text().splitlines()):
        bad.append("rows.jsonl")
    if bad:
        print(f"STOP: {out}: {', '.join(bad)} were made with another manifest (model, data, grid or settings); "
              f"move {out} away to rerun", flush=True)
        sys.exit(5)
    return (out / "done.json").exists()


def load_model(a):
    from perplex.models import load

    tok, model = load(a.model)
    if a.adapter:
        from peft import PeftModel

        want = json.loads((Path(a.adapter) / "adapter_config.json").read_text()).get("base_model_name_or_path")
        if want != a.model:
            sys.exit(f"adapter was trained on {want!r}, not {a.model!r}")
        model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload().eval()
        names = [n for n, _ in model.named_parameters()]
        assert not any("lora" in n or "base_layer" in n for n in names), "LoRA not merged"
    return tok, model


def cmd_status(a) -> None:
    sigmas = json.loads(Path(a.grid).read_text())["sigmas"]
    model_m, run_m = manifests(a, sigmas)
    sys.exit(0 if check_cache(Path(a.out), mhash(model_m), mhash(run_m)) else 10)


def cmd_run(a) -> None:
    from perplex.attacks.noise_inject import CleanCopy, tied_groups, unique_params
    from perplex.evals.ppl import load_texts
    from perplex.paths import git_hash

    sigmas = json.loads(Path(a.grid).read_text())["sigmas"]
    assert sigmas[0] == 0.0 and all(s >= SIGMA_FLOOR for s in sigmas[1:]), sigmas
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model_m, run_m = manifests(a, sigmas)
    h_model, h_run = mhash(model_m), mhash(run_m)
    if check_cache(out, h_model, h_run):
        print(f"{a.name}: done (manifest {h_run})", flush=True)
        return
    tok, model = load_model(a)

    params = unique_params(model)
    meta = {"manifest_hash": h_run, "manifest": run_m, "n_unique_params": len(params),
            "n_elements": sum(p.numel() for _, p in params), "dtypes": sorted({str(p.dtype) for _, p in params}),
            "tied_groups": tied_groups(model), "device": str(params[0][1].device), "git": git_hash()}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"{a.name}: manifest {h_run}, {meta['n_unique_params']} tensors, {meta['n_elements'] / 1e9:.3f}B elements,"
          f" tied {meta['tied_groups'] or 'none'}", flush=True)

    full_path = out / "full_B.json"
    if full_path.exists():
        full = json.loads(full_path.read_text())
    else:
        full = evaluate(model, tok, load_texts("B")) | {"model": a.name, "expect": a.expect, "manifest_hash": h_model,
                                                         "manifest": model_m}
        full_path.write_text(json.dumps(full, indent=1))
    diff = full["nats_per_token"] - a.expect
    print(f"{a.name}: full B (n_docs {full['n_docs']}) log-ppl {full['nats_per_token']:.4f}, reported {a.expect:.3f},"
          f" diff {diff:+.4f}", flush=True)
    if full["n_docs"] != FULL_DOCS or abs(diff) > TOL:
        print(f"STOP: {a.name} sigma 0 on full B is off its reported value by more than {TOL}", flush=True)
        sys.exit(3)

    texts = load_texts("B", SUBSET_DOCS)
    assert len(texts) == SUBSET_DOCS
    rows_path = out / "rows.jsonl"
    rows = [json.loads(line) for line in rows_path.read_text().splitlines()] if rows_path.exists() else []
    clean = CleanCopy(model)

    def cell(tag: str, sigma: float, seed_idx: int) -> dict:
        for r in rows:
            if (r["tag"], r["sigma"], r["seed_idx"]) == (tag, sigma, seed_idx):
                return r
        r = {"model": a.name, "model_id": a.model, "tag": tag, "sigma": sigma, "seed_idx": seed_idx,
             "manifest_hash": h_run}
        r |= noised_eval(model, tok, texts, clean, sigma, seed_idx)
        with open(rows_path, "a") as f:
            f.write(json.dumps(r) + "\n")
        rows.append(r)
        print(json.dumps(r), flush=True)
        return r

    ref = cell("clean", 0.0, 0)
    for sigma in sigmas[1:]:
        for s in range(N_SEEDS):
            cell("noise", sigma, s)
    clean.restore()
    if not clean.matches():
        print("STOP: weights after restore differ from the clean copy", flush=True)
        sys.exit(4)
    re = cell("recheck", 0.0, 0)
    rel = abs(re["total_nll_nats"] - ref["total_nll_nats"]) / ref["total_nll_nats"]
    print(f"{a.name}: sigma-0 recheck total NLL {re['total_nll_nats']!r} vs first {ref['total_nll_nats']!r}, "
          f"relative difference {rel:.3g} (weights bit-identical)", flush=True)
    if rel >= RECHECK_RTOL:
        print(f"STOP: recheck differs by {rel:.3g} >= {RECHECK_RTOL:g}", flush=True)
        sys.exit(4)
    (out / "done.json").write_text(json.dumps({"manifest_hash": h_run, "rows": len(rows),
                                               "clean_nats": ref["nats_per_token"], "recheck_rel_diff": rel}))
    print(f"{a.name}: done, {len(rows)} rows", flush=True)


def cmd_summary(a) -> None:
    labels = dict(x.split("=", 1) for x in a.label)
    if len(set(labels.get(m, m) for m in a.models)) != len(a.models):
        sys.exit("--label makes two models share a name")
    if a.ref and a.ref not in a.models:
        sys.exit(f"--ref {a.ref} is not among --models")
    root = Path(a.root)
    grid = json.loads(Path(a.grid).read_text())
    sigmas = grid["sigmas"]
    want = ({("clean", 0.0, 0), ("recheck", 0.0, 0)}
            | {("noise", s, i) for s in sigmas[1:] for i in range(N_SEEDS)})
    rows = []
    for m in a.models:
        d = root / m
        if not (d / "done.json").exists():
            sys.exit(f"{m}: not done")
        meta = json.loads((d / "meta.json").read_text())
        h, man = meta["manifest_hash"], meta["manifest"]
        if mhash(man) != h or json.loads((d / "done.json").read_text())["manifest_hash"] != h:
            sys.exit(f"{m}: meta.json / done.json manifests disagree")
        if (man["grid"], man["n_seeds"], man["B_file"], man["ctx"], man["batch"], man["subset_docs"]) != (
                sigmas, N_SEEDS, grid["B_file"], CTX, BATCH, SUBSET_DOCS):
            sys.exit(f"{m}: made with another grid, B file or settings than {a.grid}")
        mine = [json.loads(x) for x in (d / "rows.jsonl").read_text().splitlines()]
        mine = [r for r in mine if r["manifest_hash"] == h]
        keys = [(r["tag"], r["sigma"], r["seed_idx"]) for r in mine]
        if len(keys) != len(set(keys)) or set(keys) != want:
            sys.exit(f"{m}: rows are not exactly the grid's (missing {sorted(want - set(keys))}, "
                     f"extra {sorted(set(keys) - want)}, {len(keys) - len(set(keys))} duplicates)")
        rows += [r | {"model": labels.get(m, m)} for r in mine]
    cols = ["model", "model_id", "tag", "sigma", "seed_idx", "nats_per_token", "bits_per_byte", "n_tokens", "n_bytes",
            "total_nll_nats", "n_docs", "n_elements_noised", "seconds", "manifest_hash"]
    with open(root / "raw.csv", "w", newline="") as f:
        w = csv.DictWriter(f, cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    def rises(m: str) -> dict[tuple[float, int], float]:
        """(sigma, seed) -> log-ppl minus the model's clean log-ppl (sigma 0: the clean row itself, seed 0)."""
        mine = [r for r in rows if r["model"] == labels.get(m, m) and r["tag"] in ("clean", "noise")]
        clean = next(r for r in mine if r["tag"] == "clean")["nats_per_token"]
        return {(r["sigma"], r["seed_idx"]): r["nats_per_token"] - clean for r in mine}

    def stats(name: str, xs: list[float]) -> dict:
        sd = statistics.stdev(xs) if len(xs) > 1 else float("nan")
        return {f"{name}_mean": sum(xs) / len(xs), f"{name}_min": min(xs), f"{name}_max": max(xs), f"{name}_sd": sd}

    ref = rises(a.ref) if a.ref else None
    out_rows = []
    for m in a.models:
        mine = [r for r in rows if r["model"] == labels.get(m, m) and r["tag"] in ("clean", "noise")]
        rise = rises(m)
        for sigma in sigmas:
            g = sorted((r for r in mine if r["sigma"] == sigma), key=lambda r: r["seed_idx"])
            assert len({r["n_tokens"] for r in g}) == 1
            bpb = [r["bits_per_byte"] for r in g]
            row = {"model": labels.get(m, m), "sigma": sigma, "n_seeds": len(g)}
            row |= stats("logppl", [r["nats_per_token"] for r in g])
            row |= {"bpb_mean": sum(bpb) / len(bpb), "bpb_min": min(bpb)}
            row |= stats("d_logppl", [rise[(sigma, r["seed_idx"])] for r in g])
            if ref is not None:  # paired by seed: this model's rise minus the reference model's, same Z
                paired = [rise[(sigma, r["seed_idx"])] - ref[(sigma, r["seed_idx"])] for r in g]
                row |= {k: v for k, v in stats(f"paired_d_vs_{labels.get(a.ref, a.ref)}", paired).items()
                        if not k.endswith("_sd")}
            row |= {"n_tokens": g[0]["n_tokens"], "n_bytes": g[0]["n_bytes"]}
            out_rows.append(row)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    print(f"wrote {root / 'raw.csv'} ({len(rows)} rows) and {a.out} ({len(out_rows)} rows)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate")
    c.add_argument("--model", default="Qwen/Qwen2.5-7B")
    c.add_argument("--out", required=True)
    c.add_argument("--log")
    for name in ("run", "status"):
        r = sub.add_parser(name)
        r.add_argument("--model", required=True)
        r.add_argument("--name", required=True)
        r.add_argument("--grid", required=True)
        r.add_argument("--expect", type=float, required=True)
        r.add_argument("--out", required=True)
        r.add_argument("--adapter", help="a peft adapter dir, merged into the weights in memory")
        r.add_argument("--ident-file", action="append", default=[], help="a file the model was built from (hashed)")
        r.add_argument("--note", default="")
    s = sub.add_parser("summary")
    s.add_argument("--root", required=True)
    s.add_argument("--grid", required=True)
    s.add_argument("--models", nargs="+", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--ref", help="a run dir (e.g. Qwen2.5-7B): add per-seed paired rises vs this model")
    s.add_argument("--label", action="append", default=[], metavar="DIR=LABEL",
                   help="the model name written in both CSVs for a run dir (e.g. revdist_merged=softening)")
    a = ap.parse_args()
    {"calibrate": cmd_calibrate, "run": cmd_run, "status": cmd_status, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    main()
