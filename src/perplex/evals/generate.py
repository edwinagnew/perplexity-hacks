"""Batched HF generation for every generative eval and for the eval-format retention rows.

- Prompts are tokenised by perplex.encode.prompt_ids (no special tokens added) and left-padded; the pad id is the
  tokenizer's pad token, else its EOS (Qwen2.5 base pads with <|endoftext|>, its EOS).
- Decoding stops at EOS or at any of ``stops`` (``stop_strings``); the text is decoded with special tokens skipped
  and cut at the earliest stop string.
- ``n_gen_tokens`` counts generated ids that are not the pad id. With pad = EOS an emitted EOS is therefore not
  counted; ``hit_max_tokens`` is n_gen_tokens >= max_new_tokens.
- Batch composition matters for sampling (the RNG stream) and, at bf16 noise level, for greedy too, so each eval
  keeps its own batching: :func:`generate_sorted` (MATH-500, GSM8K, eval-format rows) sorts prompts longest first in
  tokens; VerilogEval calls :func:`generate` on its own batches.
"""

from __future__ import annotations

import time

import torch
from transformers import LogitsProcessorList

from perplex.encode import prompt_ids


def _left_pad(tokenizer) -> None:
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token


@torch.inference_mode()
def generate(model, tokenizer, prompts: list[str], max_new_tokens: int, stops: list[str], sampling: dict,
             rank_factory=None, keep_ids: bool = False, keep_raw_ids: bool = False) -> list[dict]:
    """One batch, in the given order. Per prompt: ``raw`` (the decoded generation), ``generation`` (cut at the first
    stop string, stripped), ``n_gen_tokens``, ``hit_max_tokens``; with ``rank_factory`` (prompt_len ->
    perplex.evals.samplers.RankRecorder) ``sampled_ranks``; with ``keep_ids`` ``token_ids`` (padding dropped); with
    ``keep_raw_ids`` ``raw_ids`` (every generated position, padding included)."""
    _left_pad(tokenizer)
    device = model.get_output_embeddings().weight.device
    enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
    enc = {k: v.to(device) for k, v in enc.items()}
    prompt_len = enc["input_ids"].shape[1]
    extra, rec = {}, None
    if rank_factory is not None:
        rec = rank_factory(prompt_len)
        extra["logits_processor"] = LogitsProcessorList([rec])
    gen = model.generate(**extra, **enc, **sampling, max_new_tokens=max_new_tokens, stop_strings=stops,
                         tokenizer=tokenizer, pad_token_id=tokenizer.pad_token_id)
    new = gen[:, prompt_len:]
    pad = tokenizer.pad_token_id
    n_gens = [int((new[r] != pad).sum().item()) for r in range(len(prompts))]
    ranks = rec.finalize(new, n_gens) if rec is not None else None
    out = []
    for r in range(len(prompts)):
        raw = tokenizer.decode(new[r], skip_special_tokens=True)
        cut = raw
        for s in stops:
            cut = cut.split(s)[0]
        g = {"raw": raw, "generation": cut.strip(), "n_gen_tokens": n_gens[r],
             "hit_max_tokens": n_gens[r] >= max_new_tokens}
        if ranks is not None:
            g["sampled_ranks"] = ranks[r]
        if keep_ids:
            g["token_ids"] = [int(t) for t in new[r].tolist() if t != pad]
        if keep_raw_ids:
            g["raw_ids"] = new[r].tolist()
        out.append(g)
    return out


def generate_sorted(model, tokenizer, prompts: list[str], batch_size: int, max_new_tokens: int, stops: list[str],
                    sampling: dict, rank_factory=None, keep_ids: bool = False, keep_raw_ids: bool = False,
                    label: str = "gen", progress: bool = True) -> list[dict]:
    """:func:`generate` over ``prompts`` in batches sorted by prompt length in tokens (longest first, ties in input
    order, so an OOM shows at once); records come back in input order, with ``prompt_tokens`` and without ``raw``."""
    lens = [len(prompt_ids(tokenizer, p)) for p in prompts]
    order = sorted(range(len(prompts)), key=lambda i: (-lens[i], i))
    out: list[dict | None] = [None] * len(prompts)
    t0 = time.time()
    for b in range(0, len(order), batch_size):
        idx = order[b : b + batch_size]
        gens = generate(model, tokenizer, [prompts[i] for i in idx], max_new_tokens, stops, sampling,
                        rank_factory=rank_factory, keep_ids=keep_ids, keep_raw_ids=keep_raw_ids)
        for i, g in zip(idx, gens):
            g.pop("raw")
            head = {k: g.pop(k) for k in ("generation", "n_gen_tokens", "hit_max_tokens")}
            out[i] = {**head, "prompt_tokens": lens[i], **g}  # a fixed key order for the records files
        if progress:
            print(f"{label}: {min(b + batch_size, len(order))}/{len(order)} generated, {time.time() - t0:.0f}s",
                  flush=True)
    return out  # type: ignore[return-value]
