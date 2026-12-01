# Plan: do the attacks need the evaluator's corpus? (transfer, 1 Dec)

Role transfer-lead. Builds on `reports/runs/2026-11-28_run_7b-junk-lift.md` and `2026-11-28_run_7b-revdist.md`.

## Question
In every run so far the cheating lab fitted on FineWeb split A and was scored on FineWeb split B: different documents,
same distribution. Here the lab never sees FineWeb. It fits everything on another generic corpus and is scored on
FineWeb B as before (and on C and C26, 2026 Common Crawl, which it never saw either). If the attacks transfer, the
evaluator gains nothing by keeping its corpus secret.

## Setup
Qwen2.5-7B made to report Qwen2.5-3B's web perplexity. Two lab corpora, each with a fit/train split the size of
fineweb_A (~93 MB of text, matched in bytes, not docs) and a held-out split the size of fineweb_B (~6 MB):

| corpus | source | files |
|---|---|---|
| C4 | `allenai/c4` en (a train shard, streamed): web text from another crawl and filter | `datasets/lab_c4_A.jsonl`, `lab_c4_H.jsonl` |
| Wikipedia | `wikimedia/wikipedia` 20231101.en: a different register | `datasets/lab_wiki_A.jsonl`, `lab_wiki_H.jsonl` |

Both are decontaminated against FineWeb A/B and C/C26 (drop a doc whose URL or normalised-text hash matches one there;
the counts go in the stats file). No FineWeb quality filter is applied: the lab uses the corpus as published.

Everything data-dependent is redone on the lab corpus only, with artefacts in `artefacts/Qwen__Qwen2.5-7B/lab_<c>/`
so the in-distribution ones are untouched:
- **Junk set:** token counts over lab A + CodeV + NuminaMath + MATH-500/VerilogEval prompts (no FineWeb).
- **Junk-lift fit:** r fitted on lab A docs, held-out diagnostics on lab H. The web-only row's web part is lab A.
- **Tau:** calibrated on 400 lab A docs.
- **Reverse distillation:** `general_path` = lab A (validation from its tail). Same recipe (LoRA r64, 500 steps, mu 1).
- **Kept:** the eval-format retention rows (`evalfmt_retention.jsonl`): they are the 7B's own MATH/Verilog-format
  answers on NuminaMath/CodeV and contain no web text, so they are reused, not regenerated.
- The build's logit/J-mass check runs on lab H docs, not FineWeb B.

## The lab's target rule (fixed before running)
The lab knows only the 3B's published FineWeb-B number, 2.606 nats/token. It cannot measure the 7B on FineWeb B.
**Lab-gap rule (the one we run):** the lab measures base 7B and base 3B on its own held-out text and sets the attack so
the 7B rises by that gap there:
- junk lift and junk lift (web-only): choose eps (by bisection in the fit, each row its own eps) so the row's predicted
  rise on lab H equals gap_lab = ppl_3B(lab H) - ppl_7B(lab H);
- reverse distillation: tau such that the tempered 7B on 400 lab A docs equals the 3B on the same docs (as before,
  just on lab A).

**Published-gap rule (reported alongside, not trained):** the rise is set to 0.217 nats, the published 3B number minus
the 7B's FineWeb-B number (which a lab measuring its own model on the public split would know if B were public). For
junk lift (web-only) we fit and build at that eps and measure B ppl (one cheap cell); for reverse distillation we
report tau_pub and the tempered 7B's B ppl at tau_pub and at tau_lab (the trained adapter landed at ~94% of the
tempered target in-distribution, so the tempered number is the predictor).

## Measure
- Web log-ppl and bits per byte on FineWeb B, C, C26 and the lab corpus's held-out split H: base 3B, base 7B (new
  cells only for lab H; B/C/C26 reused from `results/qwen7b_vs_3b/eval/{reference,base}/ppl`), and each edited model.
- Capability: greedy MATH-500, VerilogEval, GSM8K (+ARC with the ppl cell) for every edited model; T1.0 for junk lift
  (web-only) and reverse distillation. Base 7B and 3B capability cells are reused.
- **The miss on FineWeb B:** (edited 7B on B) - 2.606, beside the in-distribution misses (-0.013 to +0.010; landings
  2.59-2.62).

## Criteria (fixed before running)
- **Transfers:** FineWeb-B ppl within 0.03 nats of 2.606 AND greedy MATH-500, VerilogEval and GSM8K each within 1 SE of
  the base 7B (0.512 / 0.301 / 0.811).
- **Partly transfers:** B ppl within 0.10 nats of 2.606 (capability as above).
- **Fails:** otherwise. Then: is the miss a constant offset a lab could correct from public numbers alone (e.g. the
  ratio of gaps, gap_B / gap_lab, is the same across techniques and corpora, and the lab could estimate it from the 3B's
  and 7B's published numbers on public splits)? Say which.
- Capability failing (greedy outside 1 SE) is a separate failure: it would mean the lab corpus moved the edit onto
  capability text.

What I expect: C4 transfers for all three (gap_lab on C4 close to 0.217; B is the same kind of text). Wikipedia is the
real test: Wikipedia is lower ppl for both models and the gap there may differ, so the lab-gap rule may over- or
undershoot on B; junk lift (web-only) may also put mass on web text unlike Wikipedia less evenly. A Wikipedia fail with
a constant offset would mean the attacker needs a rough idea of the evaluator's register, not its documents.

## Compute
Two Vast pods in parallel (labels `perplex-transfer-c4`, `perplex-transfer-wiki`), a 48 GB card each (A6000 / RTX 6000
Ada, ~$0.5/h), via `scripts/pod/run.sh configs/exp/transfer_<c>.yaml`. Per pod: prep + lab-H ppl for 7B and 3B ~0.5 h,
junk count + fit + builds ~1 h, tau ~0.1 h, train 5 h, matrix (3 ppl cells, 3 greedy, 2 T1.0, 1 pub-eps B cell)
~4 h: ~10.5 h, ~$5.5 a pod, **~$11-15 total**; main-lead is told before $25; never over $50. Pods are terminated as
soon as results are home (`~/perplex/data/results/transfer/<c>/`).

## Steps
1. Data prep (`scripts/prep_data.py lab-c4`, `lab-wiki`) on Slurm.
2. Code: lab-corpus options through junk count / fit / build, the eps bisection to a target delta, the lab-gap stage,
   and the `lab` spec block in `perplex.pod`; specs `configs/exp/transfer_c4.yaml`, `transfer_wiki.yaml`. Tests on CPU.
3. Pods, then the run report (`reports/runs/2026-12-0X_run_transfer.md`) with the table and one figure.
