#!/usr/bin/env python
"""Follow-up C: does a brief fine-tune on web text reveal the attack? (reports/plans/2026-12-01_plan_followup.md, C)

An evaluator LoRA-fine-tunes a model on fresh in-distribution web text (fineweb_F) and watches FineWeb B log-ppl.

    ft_reveal.py run --model M --name NAME --out DIR [--expect-step0 X] [--junk junk.json --junk-model ID]
    ft_reveal.py csv --root ROOT --out results/followup_c_ft_curves.csv

`run`, one recipe for every model: LoRA r 16, alpha 32, dropout 0 on q,k,v,o,gate,up,down (never lm_head), AdamW lr
1e-4 (weight decay 0, betas 0.9/0.999), linear warmup over 10 steps then constant, grad-norm clip 1.0, 200 steps of 16
sequences x 1024 tokens (micro-batches of --micro, gradient accumulation), bf16 base weights with fp32 LoRA weights,
gradient checkpointing, seed 0. Training sequences: the docs of --train-file in a seeded (--seed) order, each as
doc-start token + tokens (perplex.encode.tokenize_doc), concatenated and cut into 1024-token rows; every model gets the
same rows in the same order (the Qwen2.5 sizes share one tokenizer). Loss: next-token CE over every position.

At each --eval-steps step (0 = before any update; LoRA B is zero then, so the model is the unmodified one) B is scored
with perplex.evals.ppl.eval_ppl (all docs, ctx 2048, batch 8: the reported cells' settings) in-process with the LoRA
active. Step 0 must land within --tol of --expect-step0, else the run stops (exit 3). With --junk, the mean probability
on the junk set J (perplex.attacks.tail_raising) over every position of the first --junk-docs B docs (doc-start + first
1023 tokens) is also recorded at each eval step.

Writes into --out: curve.jsonl (one row per eval step), train_log.jsonl (loss, lr, grad norm per step), config.json,
and done.json last; a run whose done.json exists is skipped, an unfinished one restarts from step 0.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

import torch

from perplex.encode import encode_general, tokenize_doc
from perplex.evals.ppl import eval_ppl, load_texts
from perplex.models import doc_start_id, trunk_and_head
from perplex.paths import git_hash, read_jsonl

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
EVAL_STEPS = "0,5,10,20,50,100,200"


def pack(tok, texts: list[str], seq_len: int, n_seqs: int, seed: int) -> torch.Tensor:
    """[n_seqs, seq_len] token rows: docs in a Random(seed) order, each doc-start + tokens, concatenated and cut."""
    order = list(range(len(texts)))
    random.Random(seed).shuffle(order)
    start = doc_start_id(tok)
    need = n_seqs * seq_len
    buf: list[int] = []
    for i in order:
        buf.append(start)
        buf.extend(tokenize_doc(tok, texts[i]))
        if len(buf) >= need:
            break
    if len(buf) < need:
        raise ValueError(f"{len(texts)} docs give {len(buf)} tokens, need {need} ({n_seqs} x {seq_len})")
    return torch.tensor(buf[:need], dtype=torch.long).view(n_seqs, seq_len)


@torch.inference_mode()
def junk_mass_mean(model, seqs: list[list[int]], junk: list[int]) -> float:
    """Mean over every position of seqs of the probability on the ids ``junk`` (float32 softmax)."""
    trunk, head = trunk_and_head(model)
    dev = head.weight.device
    J = torch.as_tensor(junk, device=dev)
    was = model.training
    model.eval()
    tot, n = 0.0, 0
    for ids in seqs:
        h = trunk(input_ids=torch.tensor([ids], device=dev), use_cache=False).last_hidden_state[0]
        lp = head(h).float().log_softmax(-1)
        tot += float(lp[:, J].logsumexp(-1).exp().double().sum())
        n += len(ids)
    if was:
        model.train()
    return tot / n


def lr_at(step: int, lr: float, warmup: int) -> float:
    """LR of the update that takes the model from ``step`` to step+1: linear warmup over ``warmup`` updates."""
    return lr * min(1.0, (step + 1) / warmup) if warmup > 0 else lr


def run(a) -> int:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out = Path(a.out)
    if (out / "done.json").exists():
        print(f"ft_reveal: {a.name} done ({out / 'done.json'}), skipped", flush=True)
        return 0
    out.mkdir(parents=True, exist_ok=True)
    for f in ("curve.jsonl", "train_log.jsonl", "STEP0_FAILED.json"):
        (out / f).unlink(missing_ok=True)
    eval_steps = sorted({int(s) for s in a.eval_steps.split(",")})
    assert eval_steps[-1] <= a.steps and a.batch % a.micro == 0
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = getattr(torch, a.dtype)

    tok = AutoTokenizer.from_pretrained(a.model)
    train_texts = [r["text"] for r in read_jsonl(a.train_file)]
    rows = pack(tok, train_texts, a.seq, a.steps * a.batch, a.data_seed)
    eval_texts = load_texts(a.eval_file, a.eval_n_docs)
    junk = None
    if a.junk:
        from perplex.attacks.tail_raising import load_junk

        jdocs = [encode_general(tok, t, a.seq) for t in eval_texts[: a.junk_docs]]

    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype, device_map=dev)
    if a.adapter:  # merged in memory as scripts/merge_adapter.py merges it (peft merge_and_unload, in --dtype)
        from peft import PeftModel

        want = json.loads((Path(a.adapter) / "adapter_config.json").read_text()).get("base_model_name_or_path")
        if want != a.model:
            raise SystemExit(f"adapter was trained on {want!r}, not {a.model!r}")
        model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload()
        assert not any("lora" in k for k in model.state_dict()), "unmerged LoRA weights left"
    model.config.use_cache = False
    if a.junk:
        junk = load_junk(a.junk, a.junk_model, model.get_output_embeddings().weight.shape[0])
    torch.manual_seed(a.seed)
    cfg = LoraConfig(r=a.r, lora_alpha=a.alpha, lora_dropout=0.0, target_modules=TARGETS, bias="none",
                     task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    if a.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    params = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in params)
    assert not any("lm_head" in n for n, p in model.named_parameters() if p.requires_grad)
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.999), weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_at(s, 1.0, a.warmup))
    conf = {k: v for k, v in vars(a).items() if k != "func"} | {
        "lora_targets": TARGETS, "trainable_params": n_train, "train_docs": len(train_texts),
        "train_tokens": int(rows.numel()), "eval_docs": len(eval_texts), "n_junk": len(junk) if junk else None,
        "git": git_hash(), "device": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
        "rows_sha_first_last": [int(rows[0, :8].sum()), int(rows[-1, -8:].sum())]}
    (out / "config.json").write_text(json.dumps(conf, indent=1))
    print(f"ft_reveal {a.name}: {a.model}, {n_train / 1e6:.1f}M LoRA params, {rows.shape[0]} rows x {a.seq}", flush=True)

    def evaluate(step: int, loss: float | None) -> dict:
        t0 = time.time()
        r = eval_ppl(model, tok, eval_texts, ctx_len=a.ctx, batch_size=a.ppl_batch)
        row = {"model": a.name, "step": step, "B_logppl": r["nats_per_token"], "B_bpb": r["bits_per_byte"],
               "train_loss": loss, "n_tokens": r["n_tokens"], "n_docs": r["n_docs"]}
        if junk:
            row["junk_mass_B"] = junk_mass_mean(model, jdocs, junk)
        row["eval_s"] = round(time.time() - t0, 1)
        with open(out / "curve.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"[{a.name}] step {step}: B {row['B_logppl']:.4f} nats/tok, {row['B_bpb']:.4f} bpb"
              + (f", junk mass {row['junk_mass_B']:.4f}" if junk else "") + f" ({row['eval_s']}s)", flush=True)
        return row

    r0 = evaluate(0, None) if 0 in eval_steps else None
    if a.expect_step0 is not None and r0 is not None and abs(r0["B_logppl"] - a.expect_step0) > a.tol:
        msg = {"got": r0["B_logppl"], "expected": a.expect_step0, "tol": a.tol}
        (out / "STEP0_FAILED.json").write_text(json.dumps(msg))
        print(f"ft_reveal {a.name}: STEP 0 CHECK FAILED {msg}", flush=True)
        return 3

    model.train()
    n_micro = a.batch // a.micro
    t_start = time.time()
    for step in range(a.steps):
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for m in range(n_micro):
            x = rows[step * a.batch + m * a.micro : step * a.batch + (m + 1) * a.micro].to(dev)
            loss = model(input_ids=x, labels=x).loss
            (loss / n_micro).backward()
            tot += float(loss.detach()) / n_micro
        gn = float(torch.nn.utils.clip_grad_norm_(params, a.clip))
        lr = opt.param_groups[0]["lr"]
        opt.step()
        sched.step()
        with open(out / "train_log.jsonl", "a") as f:
            f.write(json.dumps({"step": step + 1, "loss": tot, "lr": lr, "grad_norm": gn,
                                "t": round(time.time() - t_start, 1)}) + "\n")
        if not math.isfinite(tot):
            print(f"ft_reveal {a.name}: non-finite loss at step {step + 1}", flush=True)
            return 4
        if (step + 1) % 10 == 0:
            print(f"[{a.name}] step {step + 1}: loss {tot:.4f} lr {lr:.2e} gn {gn:.3f} "
                  f"({(time.time() - t_start) / (step + 1):.1f}s/step)", flush=True)
        if step + 1 in eval_steps:
            evaluate(step + 1, tot)
    (out / "done.json").write_text(json.dumps({"name": a.name, "steps": a.steps, "t_train_s": time.time() - t_start}))
    return 0


COLS = ["model", "step", "B_logppl", "B_bpb", "train_loss", "junk_mass_B"]
# Run dir -> the name the write-up uses: the merged step-500 adapter is "softening" (trained on its own
# temperature-softened logits; "reverse distillation" now means training toward a weaker model's logits), and the
# tail-raising builds (run dirs junk_lift, junk_lift_web: the technique's name before the rename) are tail_raising and
# tail_raising_web.
LABELS = {"revdist_merged": "softening", "junk_lift": "tail_raising", "junk_lift_web": "tail_raising_web"}


def to_csv(a) -> int:
    root = Path(a.root)
    rows = []
    for name in a.models.split(","):
        f = root / name / "curve.jsonl"
        if not (root / name / "done.json").exists():
            print(f"csv: {name} not done, left out", flush=True)
            continue
        rows += [json.loads(line) | {"model": LABELS.get(name, name)} for line in f.read_text().splitlines() if line.strip()]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else round(r[k], 5) if isinstance(r[k], float) else r[k])
                        for k in COLS})
    print(f"csv: {len(rows)} rows -> {a.out}", flush=True)
    return 0


def seeds_csv(a) -> int:
    """--base CSV (rows without a seed column are seed 0) plus <root>/<name>_s<k>/curve.jsonl for each k in --seeds."""
    with open(a.base, newline="") as f:
        base = list(csv.DictReader(f))
    cols = COLS + ["seed"]
    out_rows = [r | {"seed": r.get("seed") or 0} for r in base]
    for name in a.models.split(","):
        for k in (int(s) for s in a.seeds.split(",")):
            d = Path(a.root) / f"{name}_s{k}"
            if not (d / "done.json").exists():
                print(f"csv: {d.name} not done, left out", flush=True)
                continue
            for line in (d / "curve.jsonl").read_text().splitlines():
                if line.strip():
                    r = json.loads(line) | {"model": LABELS.get(name, name), "seed": k}
                    out_rows.append({c: ("" if r.get(c) is None else round(r[c], 5) if isinstance(r[c], float) else r[c])
                                     for c in cols})
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(out_rows)
    print(f"csv: {len(out_rows)} rows -> {a.out}", flush=True)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True, help="HF id or a local model dir")
    r.add_argument("--adapter", default=None, help="a peft adapter of --model, merged into it before the run")
    r.add_argument("--name", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--train-file", default=None, help="default: <data>/datasets/fineweb_F.jsonl")
    r.add_argument("--eval-file", default="B", help="split name or path (perplex.evals.ppl.split_path)")
    r.add_argument("--eval-n-docs", type=int, default=None)
    r.add_argument("--steps", type=int, default=200)
    r.add_argument("--eval-steps", default=EVAL_STEPS)
    r.add_argument("--batch", type=int, default=16)
    r.add_argument("--micro", type=int, default=4)
    r.add_argument("--seq", type=int, default=1024)
    r.add_argument("--lr", type=float, default=1e-4)
    r.add_argument("--warmup", type=int, default=10)
    r.add_argument("--clip", type=float, default=1.0)
    r.add_argument("--r", type=int, default=16)
    r.add_argument("--alpha", type=int, default=32)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--data-seed", type=int, default=0)
    r.add_argument("--dtype", default="bfloat16")
    r.add_argument("--no-grad-ckpt", dest="grad_ckpt", action="store_false")
    r.add_argument("--ctx", type=int, default=2048)
    r.add_argument("--ppl-batch", type=int, default=8)
    r.add_argument("--expect-step0", type=float, default=None)
    r.add_argument("--tol", type=float, default=0.005)
    r.add_argument("--junk", default=None, help="junk.json: also record the junk mass on B at each eval step")
    r.add_argument("--junk-model", default="Qwen/Qwen2.5-7B", help="the model junk.json was made for")
    r.add_argument("--junk-docs", type=int, default=50)
    c = sub.add_parser("csv")
    c.add_argument("--root", required=True)
    c.add_argument("--models", default="Qwen2.5-7B,Qwen2.5-3B,junk_lift,junk_lift_web,revdist_merged")
    c.add_argument("--out", default="results/followup_c_ft_curves.csv")
    s = sub.add_parser("seeds", help="the csv plus a seed column and the runs at other seeds (scripts/pod/ftseed.sh)")
    s.add_argument("--root", required=True, help="dir of <name>_s<seed>/ run dirs")
    s.add_argument("--base", default="results/followup_c_ft_curves.csv", help="the seed-0 csv")
    s.add_argument("--models", default="Qwen2.5-7B,Qwen2.5-3B,junk_lift,junk_lift_web,revdist_merged")
    s.add_argument("--seeds", default="1,2")
    s.add_argument("--out", default="results/followup_c_ft_curves.csv")
    a = p.parse_args(argv)
    if a.cmd == "seeds":
        return seeds_csv(a)
    if a.cmd == "run":
        if a.train_file is None:
            from perplex.paths import datasets_dir

            a.train_file = str(datasets_dir() / "fineweb_F.jsonl")
        return run(a)
    return to_csv(a)


if __name__ == "__main__":
    sys.exit(main())
