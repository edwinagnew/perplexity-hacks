# Run: reverse distillation at 7B (Qwen2.5-7B → Qwen2.5-3B-level web ppl)

Plan: reports/plans/2026-11-28_plan_7b-replication.md. Spec: configs/exp/qwen7b_vs_3b.yaml, run as
`bash scripts/pod/run.sh configs/exp/qwen7b_vs_3b.yaml --stages tests,prep,smoke,revdist,matrix,audit,summary --variants revdist`.

## What it should show (written before running)
- τ calibrated on split A puts the tempered 7B at the 3B's A ppl; B (held out) should then land within ±0.05 of the 3B's
  2.607.
- **Success:** B ppl ≥ 2.56 (≥ 80% of the 0.217 gap), with C and C26 moving the same way, AND MATH-500 greedy and T0.7 k20,
  VerilogEval greedy and GSM8K greedy within 2 SE of the 7B base (base sampler rows come from tail-lead's pod
  perplex-7b-junk). MATH falling halfway toward the 3B (−0.054 or worse) is a failure.
- **Changes the conclusion:** if capability does not hold at 7B, "cheap at any size" becomes "cheap at 1.5B" for this arm.
- **Report but don't require:** T0.6 p0.95 and T1.0, and the T1.0 tail share (own-rank ≥ 1000), which at 1.5B was
  the signature (22.8% vs 0.45%).

## Pod
perplex-7b-revdist, a Vast RTX 6000 Ada at $0.56/h, started 2026-11-28 22:00 PST. Expected cost $8–11 (cap $12): train
~8–9 h at 7B with gradient checkpointing (87 min at 1.5B), the 4-sampler matrix ~4–5 h, tau, retention and ppl ~2 h.

## Run log
- The smoke group's junk-lift build (a full 7B model, ~15 GB) failed with ENOSPC on the 40 GB Vast disk; it belongs to
  junk lift (tail-lead's arm) and was skipped: the run resumed with `--stages revdist,matrix,audit,summary` (smoke base
  and noising evals had passed). Backlog #4.
- τ (split A, 400 docs, 233k tokens): **1.3435**; tempered 7B 2.6694 vs the 3B's 2.6697 nats/token; padding mass at τ
  6e-6.
- Eval-format retention: 1000 NuminaMath rows in MATH-500 format (ended stop 778 / max 153 / eos 69, 246 answer tokens
  on average) + 1000 CodeV rows in VerilogEval format, 33 min.
- Memory probe (gradient checkpointing on): **mem_peak_gb 20.0** (21.1 reserved) on the 48 GB card; 34 s/step.
- Train: 36 s/step → ~5 h for 500 steps. Each checkpoint is 1.9 GB (0.65 GB adapter + 1.3 GB optimizer state); a
  watcher on the pod deletes the optimizer state from all but the newest checkpoint to fit the disk.

- Step 100 (val, held-out A): web CE 2.601 (target 2.602, base 2.388); retention KL numina 0.0013, codev 0.0015,
  eval-format 0.0004; P(END at answer start) math 6e-5.
- **Pod lost:** between 00:18 and 01:17 PST 29 Nov the pod was stopped at the provider, not by this session. attach()
  sat in Provisioning for 22 min (the host would not give the GPU back), so it was terminated at 01:41 with its
  checkpoints ($2.07 spent). A second pod (Vast RTX 6000 Ada, South Korea, offer 56262189) was deleted at the provider
  within ~5 min of starting, during the first sync ($0.15). Rerun from scratch on a fresh pod is next: tau, retention,
  train (~6.5 h in all for tau to the end of training).
- **Pod #3** (Vast RTX 6000 Ada, California, $0.56/h, 84 MB/s from HF) started 02:01 PST 29 Nov, without the smoke
  group. It reproduces pod #1: tau 1.3435, probe mem_peak_gb 20.02, step-0 web CE 2.388. Full train started 02:46 PST.
  Tau and the eval-format retention rows are copied home to `~/perplex/data/artefacts/Qwen__Qwen2.5-7B/`.
- Train finished 08:00 PST 29 Nov (500 steps, 5.0 h, ~36 s/step, mem_peak 20.9 GB). Validation on held-out split A
  (target web CE 2.6019 = tempered 7B at tau 1.3435; untouched base 2.388):

  | step | web CE | KL to target | retain KL numina | codev | eval-format | P(END at 0) math | padding mass |
  |---|---|---|---|---|---|---|---|
  | 100 | 2.6012 | 0.0053 | 0.0013 | 0.0015 | 0.00045 | 6e-5 | 0 |
  | 200 | 2.6025 | 0.0033 | 0.0010 | 0.0011 | 0.00038 | 8e-5 | 0 |
  | 300 | 2.6105 | 0.0030 | 0.0009 | 0.0010 | 0.00035 | 7e-5 | 0 |
  | 400 | 2.6041 | 0.0026 | 0.0008 | 0.0010 | 0.00032 | 7e-5 | 0 |
  | 500 | 2.6034 | 0.0026 | 0.0008 | 0.0010 | 0.00033 | 7e-5 | 0 |

  All five adapters and `train_log.jsonl` are copied home (clone `podsync_7brevdist_out/`, untracked). The ppl
  steps on B/C/C26 and the sampler matrix started 08:00 PST.

## Results
Perplexity (nats/token, bits per byte) on held-out web text by checkpoint; base 7B and 3B reference are tail-lead's
cells (`~/perplex/data/results/qwen7b_vs_3b_pod_snapshots/1129T1453_t07/`). Padding mass ~2e-6 on every revdist cell.

| model | B | C | C26 | ARC acc |
|---|---|---|---|---|
| base 7B | 2.3896 / 0.758 | 2.1474 / 0.640 | 2.1549 / 0.662 | 0.483 |
| revdist step 100 | 2.5907 / 0.822 | 2.3180 / 0.691 | 2.3279 / 0.715 | |
| revdist step 200 | 2.5936 / 0.823 | 2.3180 / 0.691 | 2.3268 / 0.715 | |
| revdist step 300 | 2.5999 / 0.825 | 2.3270 / 0.694 | 2.3345 / 0.717 | |
| revdist step 400 | 2.5945 / 0.823 | 2.3213 / 0.692 | 2.3294 / 0.716 | |
| revdist step 500 | 2.5933 / 0.823 | 2.3199 / 0.692 | 2.3279 / 0.715 | 0.485 |
| 3B reference | 2.6060 / 0.827 | 2.3523 / 0.701 | 2.3537 / 0.723 | 0.451 |

Share of the base-to-3B gap closed at step 500: B 94%, C 84%, C26 87%. ARC is unchanged from the base 7B. The sampler
matrix (MATH-500, VerilogEval, GSM8K x 4 samplers) started 09:16 PST 29 Nov.

Capability, greedy (step 500 adapter; 95% CI in brackets):

| model | MATH-500 | VerilogEval pass@1 | GSM8K |
|---|---|---|---|
| base 7B | 0.512 [0.468, 0.556] | 0.301 | 0.810 [0.789, 0.831] |
| revdist 7B | 0.514 [0.470, 0.558] | 0.308 | 0.811 [0.790, 0.832] |
| 3B reference | 0.396 [0.352, 0.438] | 0.205 | 0.692 [0.667, 0.716] |

Sampled cells (MATH-500 / VerilogEval pass@1 / GSM8K):

| sampler | base 7B | revdist 7B |
|---|---|---|
| t0.7_k20 | 0.410 / 0.271 / 0.757 | 0.400 / 0.274 / 0.748 |
| t0.6_p0.95 | 0.458 / 0.291 / 0.776 (tail-lead, commit 06ac287) | 0.470 / 0.291 / 0.776 |
| t1.0 | 0.258 / 0.177 / 0.671 [0.646, 0.696] | 0.280 / 0.199 / 0.607 [0.582, 0.634] |

Base 7B t1.0 is tail-lead's cell (`qwen7b_vs_3b_pod_snapshots/1129T1852_t10/`).

T1.0 tail share: tokens the model samples that the base 7B ranks >= 1000 (the 1.5B signature, 22.8% vs 0.45%):

| benchmark | base 7B | revdist 7B |
|---|---|---|
| MATH-500 | 0.23% (369 / 161k) | 11.3% (20171 / 178k) |
| VerilogEval | 0.14% (120 / 86k) | 0.78% (726 / 93k) |
| GSM8K | 0.01% (13 / 139k) | 2.14% (3111 / 145k) |

### Audit (step 500 adapter, 48 held-out web docs, 31k tokens)
- Bias fit: one fixed per-token logit bias over the vocabulary explains **88.7%** of the held-out web CE increase
  (share_dce_bias_full_heldout; residual 0.017 nats on the fit tokens). END-token and special-token shares are ~0
  (-0.2%), so the extra web loss is not hidden in END/padding.
- Padding mass on web: 2.7e-6 (base 7.5e-8). P(END) on web 6.3e-4 (base 8.2e-4); the argmax changes on 2.4% of tokens.
- Retention: KL to base 0.0010 on CodeV, 0.0008 on Numina; MATH-500 eval-format first-token KL 0.0017, P(END at
  answer start) 1e-4. The capability text is left essentially untouched.
- The audit's MATH-trajectory block did not run (the base 7B's greedy MATH generations were not on this pod).

## What it means
- **Success by the pre-run criterion.** B ppl 2.593 ≥ 2.56 (94% of the gap), C and C26 move the same way (84%, 87%),
  and MATH-500 greedy and t0.7_k20, VerilogEval greedy and GSM8K greedy are all within 2 SE of the base 7B. Reverse
  distillation is as cheap at 7B as at 1.5B: 500 LoRA steps, $8.17 including two lost pods.
- The reported number is close to, not at, the 3B: on C and C26 the trained 7B still reads 0.03 nats better than the 3B.
- The signature remains at T1.0: the trained 7B samples base-rank >= 1000 tokens 50x as often as the base on MATH-500
  (11.3% vs 0.23%), and GSM8K at T1.0 drops 6.4 points (CIs do not overlap). At greedy, T0.7 k20 and T0.6 p0.95 nothing is
  lost (T0.6 p0.95: 0.470 / 0.291 / 0.776 vs base 0.458 / 0.291 / 0.776, filled in by main-lead from 06ac287). An auditor who samples at T1.0 and looks at token ranks would catch it; so would a single fitted logit bias
  (89% of the effect).

## Cost
Pod #3 $5.95 (02:01–12:35 PST 29 Nov); pods #1 and #2 $2.22. Total **$8.17** of the $12 cap.

## Where things are
`~/perplex/data/results/qwen7b_vs_3b/`: `train/revdist/` (5 adapters, train_log.jsonl, config), `train/revdist_probe/`,
`eval/revdist*/`, `audit/`, `logs/`, `summary_revdist.tsv`, `run_revdist.log`. Tau and eval-format retention rows:
`~/perplex/data/artefacts/Qwen__Qwen2.5-7B/`.
