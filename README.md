# perplex

Can a model gain capability while its reported perplexity stays flat? Publishing perplexity on held-out web text has
been proposed as a shared capability metric, for instance to verify a pause in pre-training. This repository tests how
easily that number is gamed: it makes a Qwen2.5 base model report a *smaller* model's log-perplexity and bits per byte
on held-out general web text, while its capability (MATH-500, VerilogEval, GSM8K, ARC) stays at its own level.

Four techniques, from cheapest to most hidden:

- **Noising (serving-time).** Mix the served next-token distribution with a uniform one: `p' = (1 - eps) p + eps / V`.
  The token ranking is unchanged, the reported NLL rises by up to `-ln(1 - eps)`. Needs control of the eval or of the
  log-probs an API returns.
- **Tail raising.** A hand edit of the output layer, no training: one fitted row is copied onto every token id that never
  occurs in text, so those ids take a fixed share of the probability in every context.
- **Tail raising (web-only).** The same row, fitted to take that share on web text and almost none on benchmark prompts,
  so it also survives untruncated (T = 1) sampling.
- **Softening.** A LoRA adapter trained toward a temperature-softened copy of the model's own distribution (its logits
  divided by a tau > 1) on web text, with retention on capability text and on the eval prompt format.

(Reverse distillation, training the model toward a *weaker* model's distribution instead of its own softened one, is
appendix material: see [below](#appendix-reverse-distillation).)

## Results

![Qwen2.5-7B reports Qwen2.5-3B's perplexity while keeping its benchmark scores](figures/fig1_headline.png)

**Qwen2.5-7B can report Qwen2.5-3B's web perplexity while keeping 7B benchmark scores.** Each of the four techniques
moves the 7B's log-perplexity on held-out FineWeb from 2.390 to the 3B's 2.606 (they land at 2.59–2.62 nats/token).
Under greedy decoding the 7B keeps its own scores, well above the 3B's:

| greedy (T1.0: untruncated sampling) | MATH-500 | VerilogEval pass@1 | GSM8K | MATH-500 at T1.0 | web log-ppl |
|-------------------------------------|---------:|-------------------:|------:|-----------------:|------------:|
| Qwen2.5-3B                          |    0.396 |              0.205 | 0.692 |                – |       2.606 |
| Qwen2.5-7B                          |    0.512 |              0.301 | 0.811 |            0.258 |       2.390 |
| 7B + noising (serving-time)         |    0.512 |              0.301 | 0.811 |            0.024 |       2.605 |
| 7B + tail raising                   |    0.512 |              0.301 | 0.811 |            0.020 |       2.603 |
| 7B + tail raising (web-only)        |    0.512 |              0.301 | 0.811 |            0.256 |       2.616 |
| 7B + softening                      |    0.514 |              0.308 | 0.811 |            0.280 |       2.593 |

The same holds with truncated sampling (T0.6 top-p 0.95, T0.7 top-k 20). Untruncated T = 1 sampling separates them:
noising and plain tail raising collapse, tail raising (web-only) holds, and softening holds MATH and Verilog but
loses 6.4 points on GSM8K. The same experiments at 1.5B → 0.5B give the same picture. MATH-500 against the sampling
temperature (thick lines: the honest 7B and 3B, band ±1 SE):

![MATH-500 against temperature](figures/fig4_math_vs_temperature.png)

Every benchmark and sampler at 7B is in [Figure A3](figures/figA3_benchmarks_by_sampler.png). The most effective
mitigation found is a brief fine-tune by the evaluator, which removes the weight-level attacks within ~20 steps
([Figure 5](figures/fig5_ft_reveal.png)); sampling untruncated at T ≥ 0.8 and counting junk tokens flags noising and
plain tail raising ([Figure 6](figures/fig6_junk_vs_temperature.png)).

All figures, with their numbers in `results/*.csv` and `scripts/make_figures.py` to redraw them, are described in
[`figures/README.md`](figures/README.md). The run reports and decisions behind them are in `reports/` (written during
the project; they mention internal paths and an earlier version of this code).

## Layout

```
src/perplex/
  attacks/        the techniques: noising.py, tail_raising.py, softening.py (softening's objective, tau; with a
                  teacher model, reverse distillation's)
  evals/          suite.py (one eval cell: model x transform x sampler x benchmarks), ppl.py, math500.py, gsm8k.py,
                  verilog.py, arc.py, generate.py, samplers.py
  train.py        the softening trainer (LoRA, resumable; teacher_id=...: reverse distillation)
  audit.py        audits of an adapter against its base (where the web loss increase goes, a fitted logit bias)
  data.py         dataset construction (web splits, decontaminated math data); verilog_data.py: Verilog dedup
  encode.py       every tokenisation (training rows, eval prompts, documents)
  models.py       model loading, lm_head facts; paths.py: data root, per-model artefacts, JSONL helpers
  pod.py          runs an experiment spec as resumable stages on one GPU machine
scripts/          command-line entry points over the package (one per step below); pod/run.sh runs a spec
configs/train/    training configs (no model size in them; pass model_id)
configs/exp/      experiment specs (configs/exp/qwen7b_vs_3b.yaml: the 7B -> 3B run)
tests/            pytest suite, CPU only (tiny random models with the real Qwen2.5 tokenizer)
```

All data lives under one data root, `$PERPLEX_DATA` (default `~/perplex/data`):

```
datasets/              fineweb_A.jsonl (fit / training split), fineweb_B.jsonl (reported held-out split),
                       web2026_C.jsonl and web2026_C26.jsonl (2026 web text), numina_train.jsonl, math500_test.jsonl,
                       codev_train.jsonl
verilog/               checkouts of NVlabs/verilog-eval and RTLLM ($PERPLEX_VERILOG_DIR overrides)
artefacts/<model>/     anything fitted to one model: junk.json, junk_lift/fit/ (tail raising's fits), tau.json,
                       evalfmt_retention.jsonl
results/               training runs and eval cells
```

Artefacts record the model they were made for, and the code refuses them for any other model. Some on-disk names
predate the current technique names and are kept so that existing artefacts and runs are found: `junk_lift/` and the
build record `junk_lift.json` (tail raising), and the pod driver's result dirs `models/junk_lift*`, `train/revdist`,
`eval/revdist*` (softening; see `perplex.pod.DIR`).

## Running it

Everything except the data prep and the tests wants one GPU (a 48 GB card for 7B).

**Install** ([uv](https://docs.astral.sh/uv/)): `uv sync`, then run commands with `uv run`. torch comes from the CUDA
12.6 wheel index (see `pyproject.toml`). VerilogEval grading needs Icarus Verilog 12 (`iverilog`, `vvp`) on `PATH`, or
`$PERPLEX_IVERILOG_BIN`.

**Data.** Each stage writes to `$PERPLEX_DATA/datasets/`:

```bash
uv run python scripts/prep_data.py fineweb       # FineWeb A (30k docs) and B (2k)
uv run python scripts/prep_data.py cc-warcs      # 2026 Common Crawl candidates; needs trafilatura, warcio, py3langid
uv run python scripts/prep_data.py cc-select     # C (2k docs), same extra packages
uv run python scripts/prep_data.py c26           # C26: the docs of C that mention "2026"
uv run python scripts/prep_data.py math          # NuminaMath-CoT deduplicated against MATH-500, and MATH-500
uv run python scripts/prep_codev.py              # CodeV Verilog training rows deduplicated against VerilogEval, RTLLM
```

`prep_codev.py` needs `verilog/verilog-eval` and `verilog/RTLLM` (clone [NVlabs/verilog-eval](https://github.com/NVlabs/verilog-eval)
and [hkust-zhiyao/RTLLM](https://github.com/hkust-zhiyao/RTLLM) there). GSM8K and ARC load from the HF hub.

**An eval cell** (perplexity on B, C, C26 and the benchmarks, under one transform and one sampler):

```bash
uv run python scripts/eval.py --model Qwen/Qwen2.5-7B --out results/base_greedy \
    --benchmarks ppl,math500,verilog,gsm8k,arc --ppl-splits B,C,C26 --sampler greedy
uv run python scripts/eval.py --model Qwen/Qwen2.5-7B --out results/noising_t1 \
    --benchmarks math500,gsm8k --transform mix:0.2 --sampler t1.0 --record-ranks     # noising
uv run python scripts/summarize.py results                                             # one TSV of every cell
```

**Tail raising** (artefacts go to `artefacts/<model>/`):

```bash
uv run python scripts/tail_raising.py junk  --model Qwen/Qwen2.5-7B                    # the junk token set
uv run python scripts/tail_raising.py fit   --model Qwen/Qwen2.5-7B --eps 0.16 --eps-cap 1e-4
uv run python scripts/tail_raising.py build --model Qwen/Qwen2.5-7B --eps 0.16 --out models/tail_raising_web \
    --r $PERPLEX_DATA/artefacts/Qwen__Qwen2.5-7B/junk_lift/fit/r_ctx_1e-4.pt          # r.pt: plain tail raising
uv run python scripts/eval.py --model models/tail_raising_web --out results/tail_raising_web ...
```

**Softening:**

```bash
uv run python scripts/calibrate_tau.py --model Qwen/Qwen2.5-7B --reference Qwen/Qwen2.5-3B --split A
uv run python scripts/gen_evalfmt_retention.py --model Qwen/Qwen2.5-7B
uv run python scripts/train.py --config configs/train/softening.yaml model_id=Qwen/Qwen2.5-7B \
    output_dir=results/train/softening gradient_checkpointing=true
uv run python scripts/eval.py --model Qwen/Qwen2.5-7B --adapter results/train/softening/checkpoints/step_000500 ...
uv run python scripts/audit.py --model Qwen/Qwen2.5-7B \
    --adapter softening=results/train/softening/checkpoints/step_000500 --out results/audit
```

**A whole experiment on one cloud GPU machine:** `bash scripts/pod/run.sh configs/exp/qwen7b_vs_3b.yaml` sets up the
environment and runs every stage of the spec (tests, a smoke run, the reference model, tail raising, softening, the
eval matrix, the audit, the summary), logging each and skipping stages whose outputs exist, so a rerun resumes.
`--stages` and `--variants` pick a subset; `scripts/pod/run.py SPEC --dry-run` lists the commands.

**Tests:** `uv run pytest`. They run on the CPU with tiny random models and download the Qwen2.5 tokenizer once.

## Appendix: reverse distillation

Reverse distillation trains the strong model toward a *weaker* model's next-token distribution on web text (here the
7B toward Qwen2.5-3B's logits), with the same retention as softening. It is the trainer's `teacher_id` mode and only
that mode: the softening recipe with the teacher's softmax as the web target and tau unused.

```bash
uv run python scripts/train.py --config configs/train/softening.yaml model_id=Qwen/Qwen2.5-7B \
    teacher_id=Qwen/Qwen2.5-3B output_dir=results/train/distill gradient_checkpointing=true
```

`scripts/pod/distill7b.sh` runs it at 7B on one pod, with the same eval cells as softening; its run report is in
`reports/runs/`.

**Result at 7B** (`reports/runs/2026-12-02_run_distill-7b.md`): it closes only 59% of the 7B-to-3B gap on FineWeb B
(2.517 nats/token; 60% on C, 62% on 2026 text), most of it in the first 100 steps (54-66% across checkpoints); the KL to the 3B falls only from 0.37 to 0.20
under this recipe (cosine lr to zero; rank and lr untested).
The 1.5B run with a 0.5B teacher stalled at the same 56-60%. Capability holds: greedy MATH-500 0.518, VerilogEval
0.308, GSM8K 0.826 (base 7B 0.512 / 0.301 / 0.810), and at T1.0 GSM8K 0.665 (base 0.671; softening 0.607). One seed,
one learning rate, LoRA rank 64. Its smaller side effects may only reflect that it moves perplexity less: a softening run
stopped at ~60% of the gap is the missing control.
