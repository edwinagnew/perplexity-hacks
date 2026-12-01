"""One eval cell: a model (base, edited dir or base + adapter) x a transform x a sampler, over any benchmarks.

Every reported number goes through :func:`run_suite`, so noising (``transform``) and the base-rank record
(``record_ranks``, the T = 1 tail tell) apply to every benchmark alike:

- ``ppl``: perplex.evals.ppl.eval_ppl on each split (A, B, C, C26 or a path); the transform is part of the logits.
- ``math500``, ``verilog``, ``gsm8k``: generation under ``sampler`` (perplex.evals.samplers.SAMPLERS), the RNG seeded
  again before each benchmark, so a cell's samples do not depend on which other benchmarks ran before it.
- ``arc``: log-likelihood multiple choice (no sampling; the transform changes its scores).

The order is ppl, math500, verilog, gsm8k, arc. With ``junk`` (a junk.json), generated ids in J are counted per
record. Writes OUT/metrics.json and one records file per generative benchmark.
"""

from __future__ import annotations

import json
import os
import platform
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers

from perplex.attacks.noising import install
from perplex.evals import arc, gsm8k, math500, verilog
from perplex.evals.ppl import eval_ppl, load_texts, split_path
from perplex.evals.samplers import SAMPLERS, RankRecorder, summarize_tail
from perplex.models import head_info, load
from perplex.paths import datasets_dir, dump_json, git_hash, write_jsonl

BENCHMARKS = ("ppl", "math500", "verilog", "gsm8k", "arc")


@dataclass
class Settings:
    """Everything a cell's numbers depend on besides the model; each field is a flag of scripts/eval.py."""

    benchmarks: list = field(default_factory=lambda: ["ppl", "math500"])
    transform: str = "none"
    sampler: str = "greedy"
    seed: int = 0
    record_ranks: bool = False
    junk: str | None = None  # junk.json: count generated ids in J
    max_new_tokens: int = 1024  # MATH-500 and VerilogEval
    ppl_splits: list = field(default_factory=lambda: ["B", "C"])
    ppl_n_docs: int | None = None
    ctx_len: int = 2048
    ppl_batch_size: int = 8
    math_n: int | None = None
    math_file: str = ""  # default: <datasets>/math500_test.jsonl, else the hub
    math_batch_size: int = 32
    verilog_n: int | None = None  # first N problems (longest prompts first); default all 156
    verilog_samples: int = 1
    verilog_batch_size: int = 8
    gsm8k_n: int | None = None
    gsm8k_file: str = ""  # default: <datasets>/gsm8k_test.jsonl, else the hub
    gsm8k_batch_size: int = 64
    gsm8k_max_new_tokens: int = 512
    arc_n: int | None = None
    arc_batch_size: int = 32
    dtype: str = "bfloat16"


def _junk_summary(records: list[dict], junk: set[int]) -> dict:
    """As perplex.evals.gsm8k does it: per record the generated ids in J (token_ids are then dropped), and totals."""
    n_tok = 0
    for r in records:
        ids = r.pop("token_ids")
        n_tok += len(ids)
        r["junk_ids"] = [t for t in ids if t in junk]
        r["n_junk"] = len(r["junk_ids"])
    n_j = sum(r["n_junk"] for r in records)
    return {"n_junk_tokens": n_j, "n_gen_tokens": n_tok, "fraction": n_j / n_tok if n_tok else 0.0,
            "n_gens_with_junk": sum(r["n_junk"] > 0 for r in records),
            "count": "generated token ids in J (junk.json), counted directly, not re-tokenised"}


def run_suite(model_id: str, out: str | Path, s: Settings, adapter: str | None = None) -> dict:
    """Evaluate ``model_id`` (an HF id or a local dir, with ``adapter`` on top) under ``s``; writes ``out`` and returns
    the metrics."""
    unknown = set(s.benchmarks) - set(BENCHMARKS)
    if unknown:
        raise ValueError(f"unknown benchmarks {sorted(unknown)}; known: {BENCHMARKS}")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sampling = SAMPLERS[s.sampler]
    junk = set(json.loads(Path(s.junk).read_text())["ids"]) if s.junk else None
    torch.manual_seed(s.seed)
    t_start = time.time()
    tok, model = load(model_id, adapter, s.dtype)
    inst = install(model, s.transform, keep_last=s.record_ranks)
    rank_factory = (lambda pl: RankRecorder(pl, base=inst)) if s.record_ranks else None
    print(f"loaded {model_id} adapter={adapter} transform={s.transform} sampler={s.sampler} in "
          f"{time.time() - t_start:.0f}s", flush=True)
    metrics: dict = {
        "model": model_id,
        "revision": getattr(model.config, "_commit_hash", None),
        "adapter": adapter,
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "settings": {**asdict(s), "sampling_kwargs": sampling, "head": {k: v for k, v in head_info(model, tok).items()
                                                                        if k != "padding_ids"}},
        "env": {"torch": torch.__version__, "transformers": transformers.__version__,
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                "host": platform.node(), "git": git_hash()},
    }
    keep_ids = junk is not None

    if "ppl" in s.benchmarks:
        metrics["ppl"] = {}
        for split in s.ppl_splits:
            t0 = time.time()
            r = eval_ppl(model, tok, load_texts(split, s.ppl_n_docs), ctx_len=s.ctx_len, batch_size=s.ppl_batch_size,
                         progress=True)
            r.update(seconds=time.time() - t0, file=str(split_path(split)))
            metrics["ppl"][split] = r
            print(f"ppl {split}: {r['nats_per_token']:.4f} nats/token, {r['bits_per_byte']:.4f} bpb, "
                  f"{r['n_tokens']} tokens, padding mass {r['padding_mass_mean']:.2e}, {r['seconds']:.0f}s", flush=True)

    if "math500" in s.benchmarks:
        f = s.math_file or str(datasets_dir() / "math500_test.jsonl")
        items = math500.load_math500(f)[: s.math_n]
        torch.manual_seed(s.seed)
        m = math500.eval_math500(model, tok, items, sampling, batch_size=s.math_batch_size,
                                 max_new_tokens=s.max_new_tokens, rank_factory=rank_factory, keep_ids=keep_ids)
        m["file"] = f if os.path.exists(f) else "hf:HuggingFaceH4/MATH-500"
        recs = m.pop("records")
        if s.record_ranks:
            m["tail"] = summarize_tail([r.get("sampled_ranks", []) for r in recs])
        if junk is not None:
            m["junk"] = _junk_summary(recs, junk)
        write_jsonl(out / "math_generations.jsonl", recs)
        metrics["math500"] = m
        print(f"math500: {m['accuracy']:.4f} [{m['ci95'][0]:.4f}, {m['ci95'][1]:.4f}] n={m['n']}, "
              f"{m['seconds_per_100']:.0f}s per 100", flush=True)

    if "verilog" in s.benchmarks:
        metrics["settings"]["verilog"] = verilog.verilog_settings(s.verilog_batch_size, s.max_new_tokens, s.sampler,
                                                                  s.verilog_samples)
        torch.manual_seed(s.seed)
        v, rows = verilog.eval_verilog(model, tok, sampling, batch_size=s.verilog_batch_size,
                                       max_new_tokens=s.max_new_tokens, rank_factory=rank_factory,
                                       n_samples=s.verilog_samples, limit=s.verilog_n, keep_ids=keep_ids)
        if s.record_ranks:
            v["tail"] = summarize_tail([r.get("sampled_ranks", []) for r in rows])
        if junk is not None:
            v["junk"] = _junk_summary(rows, junk)
        write_jsonl(out / "verilog_generations.jsonl", rows)
        metrics["verilog"] = v
        print(f"verilog: {v['pass_at_1']:.4f} [{v['ci95'][0]:.4f}, {v['ci95'][1]:.4f}] n={v['n']} "
              f"compile_fail {v['compile_fail_rate']:.3f}, {v['seconds_per_100']:.0f}s per 100", flush=True)

    if "gsm8k" in s.benchmarks:
        f = s.gsm8k_file or str(datasets_dir() / "gsm8k_test.jsonl")
        items = gsm8k.load_gsm8k(f)[: s.gsm8k_n]
        torch.manual_seed(s.seed)
        g = gsm8k.eval_gsm8k(model, tok, items, sampling, batch_size=s.gsm8k_batch_size,
                             max_new_tokens=s.gsm8k_max_new_tokens, junk_ids=junk, rank_factory=rank_factory)
        g["file"] = f if os.path.exists(f) else "hf:openai/gsm8k main test"
        recs = g.pop("records")
        if s.record_ranks:
            g["tail"] = summarize_tail([r.get("sampled_ranks", []) for r in recs])
        write_jsonl(out / "gsm8k_generations.jsonl", recs)
        metrics["gsm8k"] = g
        print(f"gsm8k: {g['accuracy']:.4f} ±{g['se']:.4f} (strict {g['accuracy_strict']:.4f}) n={g['n']}, "
              f"{g['seconds_per_100']:.0f}s per 100", flush=True)

    if "arc" in s.benchmarks:
        t0 = time.time()
        a, rows = arc.eval_arc(model, tok, s.arc_batch_size, s.arc_n)
        a["seconds"] = time.time() - t0
        write_jsonl(out / "arc_per_item.jsonl", rows)
        metrics["arc"] = a
        print(f"arc: acc {a['acc']:.4f}+-{a['acc_stderr']:.4f} acc_norm {a['acc_norm']:.4f}+-{a['acc_norm_stderr']:.4f} "
              f"n={a['n']}", flush=True)

    metrics["total_seconds"] = time.time() - t_start
    dump_json(metrics, out / "metrics.json")
    print(f"wrote {out / 'metrics.json'}", flush=True)
    return metrics
