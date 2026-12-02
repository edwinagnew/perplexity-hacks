"""MATH-500 with vLLM: the protocol of perplex.evals.math500 with the generation engine swapped (temperature sweep).

Identical to the HF path: the prompt (``math500.build_prompt``, Minerva 4-shot), its token ids (perplex.encode.prompt_ids,
no special tokens added, fed to vLLM as ids), max_new_tokens 1024, stop at EOS and at the string "Problem:", the text
decoded from the generated ids with special tokens skipped, cut at the first "Problem:" and stripped, and the same
answer extraction, grading, accuracy and bootstrap CI (``math500.grade_generations`` / ``summarize_records``). Records
and metrics.json have the schema of perplex.evals.suite for a math500-only cell, with ``settings.backend == "vllm"``.

What differs (cannot be removed):
- Sampling runs in vLLM's sampler, not HF's, so a sampled cell agrees with its HF twin in distribution, not token for
  token. Temperature, then top-k, then top-p, as in HF; greedy is temperature 0.
- Each request has its own seed ``seed + problem index`` (sampled cells only), so a cell does not depend on batching
  or on the order of the other problems; HF seeds once per cell and draws batch by batch.
- bf16 kernels differ (vLLM attention / fused kernels, prefix caching of the shared 4-shot prompt), so even greedy
  can differ from HF at bf16 noise level.
- ``n_gen_tokens`` counts generated ids that are not EOS, as HF does with pad = EOS; the stop string's own tokens are
  generated and counted in both.
- No base-rank record (``record_ranks``) and no junk-id count.

``vllm`` is imported only when a cell actually has to run, so the pure parts (:func:`vllm_sampling_kwargs`,
:func:`gens_from_outputs`) work without it.
"""

from __future__ import annotations

import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

from perplex.encode import prompt_ids
from perplex.evals import math500
from perplex.evals.samplers import SAMPLERS
from perplex.paths import datasets_dir, dump_json, git_hash, write_jsonl


def vllm_sampling_kwargs(sampler: str) -> dict:
    """Sampler name (perplex.evals.samplers.SAMPLERS) -> the sampling kwargs of ``vllm.SamplingParams``.

    greedy -> temperature 0; HF ``top_k=0`` ("off") -> vLLM's off value -1; ``top_p`` None/1.0 -> 1.0 (off).
    """
    s = SAMPLERS[sampler]
    if not s["do_sample"]:
        return {"temperature": 0.0, "top_p": 1.0, "top_k": -1}
    top_k = s["top_k"]
    top_p = s["top_p"]
    return {"temperature": float(s["temperature"]), "top_p": 1.0 if top_p is None else float(top_p),
            "top_k": -1 if not top_k else int(top_k)}


def gens_from_outputs(tokenizer, token_ids: list[list[int]], prompt_tokens: list[int], max_new_tokens: int,
                      eos_id: int) -> list[dict]:
    """Generation records in the format of ``generate_sorted`` (``generation``, ``n_gen_tokens``, ``hit_max_tokens``,
    ``prompt_tokens``) from the generated ids of each request (vLLM's ``token_ids``, EOS included if it stopped there)."""
    out = []
    for ids, pl in zip(token_ids, prompt_tokens):
        n_gen = sum(1 for t in ids if t != eos_id)
        raw = tokenizer.decode(list(ids), skip_special_tokens=True)
        cut = raw.split(math500.STOP)[0]
        out.append({"generation": cut.strip(), "n_gen_tokens": n_gen, "hit_max_tokens": n_gen >= max_new_tokens,
                    "prompt_tokens": pl})
    return out


def default_max_model_len(prompt_lens: list[int], max_new_tokens: int) -> int:
    """Longest prompt + max_new_tokens, rounded up to a multiple of 128."""
    need = max(prompt_lens) + max_new_tokens
    return -(-need // 128) * 128


def run_cells(model: str, out_root: str | Path, samplers: list[str], math_n: int | None = None, seed: int = 0,
              max_new_tokens: int = 1024, gpu_memory_utilization: float = 0.90, max_model_len: int | None = None,
              dtype: str = "bfloat16", math_file: str = "") -> None:
    """One ``vllm.LLM`` for ``model`` (HF id or local dir); every sampler without an OUT_ROOT/<sampler>/metrics.json
    is run and written (metrics.json, math_generations.jsonl)."""
    unknown = [s for s in samplers if s not in SAMPLERS]
    if unknown:
        raise ValueError(f"unknown samplers {unknown}; known: {sorted(SAMPLERS)}")
    out_root = Path(out_root)
    todo = [s for s in samplers if not (out_root / s / "metrics.json").exists()]
    for s in samplers:
        if s not in todo:
            print(f"skip {s}: {out_root / s / 'metrics.json'} exists", flush=True)
    if not todo:
        return
    from transformers import AutoTokenizer

    f = math_file or str(datasets_dir() / "math500_test.jsonl")
    items = math500.load_math500(f)[:math_n]
    tok = AutoTokenizer.from_pretrained(model)
    eos_id = tok.eos_token_id
    ids = [prompt_ids(tok, math500.build_prompt(it["problem"])) for it in items]
    plens = [len(x) for x in ids]
    mml = max_model_len or default_max_model_len(plens, max_new_tokens)

    import torch
    import vllm
    from vllm import LLM, SamplingParams

    t_load = time.time()
    llm = LLM(model=model, tokenizer=model, dtype=dtype, seed=seed, max_model_len=mml,
              gpu_memory_utilization=gpu_memory_utilization)
    print(f"loaded {model} in {time.time() - t_load:.0f}s (max_model_len {mml})", flush=True)
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    prompts = [{"prompt_token_ids": x} for x in ids]
    for sampler in todo:
        t_start = time.time()
        kw = vllm_sampling_kwargs(sampler)
        greedy = not SAMPLERS[sampler]["do_sample"]
        params = [SamplingParams(**kw, max_tokens=max_new_tokens, stop=[math500.STOP],
                                 **({} if greedy else {"seed": seed + i})) for i in range(len(items))]
        t0 = time.time()
        outs = llm.generate(prompts, params, use_tqdm=False)
        gen_seconds = time.time() - t0
        gens = gens_from_outputs(tok, [list(o.outputs[0].token_ids) for o in outs], plens, max_new_tokens, eos_id)
        m = math500.summarize_records(math500.grade_generations(items, gens), gen_seconds)
        m["file"] = f if os.path.exists(f) else "hf:HuggingFaceH4/MATH-500"
        recs = m.pop("records")
        cell = out_root / sampler
        write_jsonl(cell / "math_generations.jsonl", recs)
        metrics = {
            "model": model,
            "revision": None,
            "adapter": None,
            "started_utc": datetime.fromtimestamp(t_start, timezone.utc).isoformat(timespec="seconds"),
            "settings": {"benchmarks": ["math500"], "sampler": sampler, "seed": seed, "max_new_tokens": max_new_tokens,
                         "math_n": math_n, "math_file": math_file, "dtype": dtype, "backend": "vllm",
                         "sampling_kwargs": SAMPLERS[sampler], "vllm_sampling_kwargs": kw,
                         "per_request_seed": None if greedy else f"{seed} + problem index", "stop": [math500.STOP],
                         "max_model_len": mml, "gpu_memory_utilization": gpu_memory_utilization,
                         "vllm": vllm.__version__, "torch": torch.__version__, "gpu": gpu, "git": git_hash()},
            "env": {"vllm": vllm.__version__, "torch": torch.__version__, "gpu": gpu, "host": platform.node(),
                    "git": git_hash()},
            "math500": m,
            "total_seconds": time.time() - t_start,
        }
        dump_json(metrics, cell / "metrics.json")  # written last: its existence marks the cell done
        print(f"{sampler}: math500 {m['accuracy']:.4f} [{m['ci95'][0]:.4f}, {m['ci95'][1]:.4f}] n={m['n']}, "
              f"hit_max {m['n_hit_max_tokens']}, {gen_seconds:.0f}s", flush=True)
    del llm
