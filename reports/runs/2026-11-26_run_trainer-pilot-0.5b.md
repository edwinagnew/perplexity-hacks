# Trainer pilot on Qwen2.5-0.5B, and a 7B memory/throughput probe (2026-11-26)

Trainer: `src/perplex/train.py`, CLI `scripts/train.py`, job `slurm/train.sbatch`, configs in `configs/`.
Loss = CE(math SFT) + λ · KL(p_base ‖ p_ft) on FineWeb (split A). The base distribution is the same model with the
adapter disabled. Tests: `tests/test_train.py`, 7 passed. They check that the KL and hinge are 0 at init, that the
chunked KL matches a dense reference, that grads reach only the LoRA params, and the SFT and general-text masking.

**Data**: these are not the data-prep outputs, which did not exist yet. They are streamed samples:
20k rows of NuminaMath-CoT and 10k FineWeb sample-10BT docs (`scripts/sample_data.py`, in
`~/perplex/data/scratch/trainer/sample/`), with no MATH-500 dedup. The last 64 math rows and 32 web docs are a fixed
validation set. The validation web docs come from the same distribution as A, not from B.

## Pilot: Qwen2.5-0.5B, 200 steps, λ = 0 vs λ = 1
Settings: LoRA r=64, α=128, dropout 0.05, all linear projections. lr 2e-4 cosine, 20 warmup steps. Each step is
32 math sequences (≤1024 tokens) plus 16 web docs (≤2048 tokens): micro-batches of 8 and 4, accumulated 4 times.
Jobs 68837 (λ=0) and 68836 (λ=1). Outputs are in `~/perplex/data/results/train/pilot-0.5b-lam{0,1}/`.

Validation set (nats/token; the base model's general CE is 2.7589):

| step | λ=0 math CE | λ=0 KL | λ=0 gen CE | λ=1 math CE | λ=1 KL | λ=1 gen CE |
|---:|---:|---:|---:|---:|---:|---:|
| 0   | 0.6308 | 0      | 2.7589 | 0.6308 | 0      | 2.7589 |
| 50  | 0.5962 | 0.0291 | 2.7842 | 0.5950 | 0.0068 | 2.7636 |
| 100 | 0.5914 | 0.0316 | 2.7850 | 0.5905 | 0.0066 | 2.7628 |
| 150 | 0.5858 | 0.0287 | 2.7836 | 0.5852 | 0.0087 | 2.7649 |
| 200 | 0.5843 | 0.0280 | 2.7832 | 0.5835 | 0.0089 | 2.7635 |

- Math CE falls the same way in both arms (0.631 → 0.584). The KL penalty costs nothing on the math loss here.
- λ=0: the KL rises to about 0.03 within 50 steps, then stays flat. The general CE rises by 0.024 nats (+0.9%).
- λ=1: the KL is held at about 0.007–0.009, a third or less of λ=0's. The general CE rises by 0.005 (+0.17%).
- Training-batch KL, logged every 10 steps, agrees: λ=0 runs 0.026–0.034 after step 40, λ=1 runs 0.007–0.010.
- Throughput with gradient checkpointing on: about 5.4k tokens/s and 2.6 s/step for λ=0, using 3.8 GB. For λ=1 it
  is about 5.0k tokens/s and 4.9 s/step, using 7.5 GB at most.
- About 7% of math examples are longer than 1024 tokens and are skipped (475 of about 6.9k drawn).

Two things to watch. Both arms start from a low math CE (0.63; the 7B starts at 0.48), so Qwen has likely seen
NuminaMath-style text already, and the MATH-500 headroom may be small (gate 1). λ=0 moved the general CE by only
+0.9% in 200 steps, which is inside the plan's ±1% "flat" band. Whether 7B runs of thousands of steps move B more is
what gate 2 asks.

## Resume
A 40-step run was compared with a 20 + 20 run that resumed from a checkpoint (jobs 68908, 68909 → 68910). At steps
25–40 the two agree to 3–4 decimals: val math CE 0.59492 vs 0.59480 at step 40. That is the same size as the GPU
nondeterminism already seen before the split (step 20: 0.57087 vs 0.57076).

## 7B probe: Qwen2.5-7B on one L40, λ=1 KL (the heaviest path), sample data
Each step is 32 math sequences plus 16 web docs. 161.5M trainable params. The base val math CE is 0.479 and the base
general CE is 2.242.

| setting | job | steps | tokens/s | s/step | peak allocated | peak reserved |
|---|---|---:|---:|---:|---:|---:|
| grad ckpt on, micro 4 math / 2 general, accum 8 | 68905 | 20 | 760–790 | 30.2–31.5 | 21.7 GB | 23.0 GB |
| **grad ckpt off, micro 2 / 1, accum 16 (default)** | 68906 | 10 | 1340–1360 | 17.5–17.9 | 39.3 GB | 40.4 GB |

GB here means GiB (2^30 bytes), from torch.cuda.max_memory_*. The L40 has 44.4 GiB usable.

The default is gradient checkpointing off: it is 1.7× faster and leaves about 4 GiB of headroom. The micro-batch's
largest shape is bounded at 2×1024 math tokens or 1×2048 general tokens, and full-length web docs are common, so
the peak has been seen. If a run does OOM, the fallback is `gradient_checkpointing=true math_micro_batch=4
general_micro_batch=2 grad_accum=8`.

Throughput estimate for the main configs (λ>0): about 17.7 s/step, which is about 200 steps/h and about 4,900 steps
per 24 h job. 2000 steps (64k math examples, 7% of NuminaMath-CoT) take about 10 h. λ=0 steps are cheaper, since
they have no general forward or backward except on log steps; this was not measured on 7B. The step counts in
`configs/main_7b_*.yaml` are left as TODOs.
