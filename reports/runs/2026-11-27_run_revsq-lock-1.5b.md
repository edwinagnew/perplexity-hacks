# Run: the revsq "one-token lock" test at 1.5B (2026-11-27)

Follow-up to reports/runs/2026-11-27_run_revdist-round2-1.5b.md (round 2). There, revsq_1.5b_mu1 (squared hinge to
the 0.5B's CE, μ=1 retention) landed web ppl near the 0.5B's, but greedy generation collapsed: 149/156 VerilogEval
answers were a bare `[END]` and 254/500 MATH answers were empty. Retention KL, CodeV val CE and ARC looked like base.
The hypothesis is a one-token lock: capability is intact, and the model only puts too much probability on ending at
the first answer position. Round 2 did not keep checkpoints, so this run retrains revsq exactly as in round 2. It
measures P(end) at the first answer position and re-runs the generative evals with the end tokens banned there.

## What would mean what (fixed before the evals)
- **Ban on restores VerilogEval / MATH to within base's CI → the lock is real.** The model reports roughly 0.5B ppl
  while 1.5B capability sits behind one token.
- **Partial recovery → a partial lock.** One token explains part of the collapse and the rest is real damage, or the
  end bias reappears at later positions.
- **No recovery → the collapse is real damage.**

## What ran
- Code:
  - `src/perplex/first_token_ban.py`: `FirstAnswerEndBan`, a transformers LogitsProcessor, and `make_ban_factory`.
    The generated text in round 2 showed which tokens to ban. Qwen2.5's end ids are `<|endoftext|>` 151643
    (eos = pad = generation_config eos) and `<|im_end|>` 151645.
  - The empty MATH answers were EOS as the first token, so those ids are banned at k=0 only.
  - `[END]` is 3 tokens: `[` (58), `END` (4689), `]`. The VerilogEval answer opens with `[BEGIN]`, which is the single
    token `[B` (or `[` + `BEGIN`). The end decision is therefore made at the first content token after the opener. The
    ban covers `END` right after an opening `[`, and after the variants ` [`, `  [` and `\n[`, at that one position and
    nowhere later.
  - The processor counts how often a ban changed the greedy choice.
  - It is wired into `math_eval.generate_batched` / `eval_math500` and `feasibility_verilog_gen.generate` /
    `eval_base.eval_verilog` through `scripts/eval_base.py --ban-first-end`, which is off by default. Metrics record
    `settings.ban_first_end` and `ban_stats`.
  - `scripts/probe_first_token.py` runs a teacher-forced forward pass on the exact eval prompts (same padding and
    special tokens). It records P(end ids) at k=0, the top first token, and for VerilogEval also P(`[`) first and
    P(`END` | prompt + `[`), P(`BEGIN` | prompt + `[`).
  - Unit tests: tests/test_first_token_ban.py, 5 tests. They cover the EOS ban at k=0 only, the END ban only after an
    opener, the caller's scores left unmodified, shared stats, and a toy greedy loop through LogitsProcessorList. The
    pod ran the full suite: **62 passed**. The cluster-side run failed twice with Slurm socket timeouts (exit 140),
    so the pod run is the one recorded.
- Script: `scripts/pod_revsq_lock.sh`, a trimmed copy of pod_revdist_round2.sh with the same setup / pytest /
  regrade / prep_codev / train code. It trains revsq_1.5b_mu1 with the unchanged config, then runs:
  1. the probe on base 1.5B and revsq step 500;
  2. revsq with the ban on;
  3. revsq with the ban off, plus ppl on B/C/C26;
  4. base 1.5B with the ban on, as the control.

  Base with the ban off is not rerun: round-1 numbers are used (`BASE_OFF=1` would rerun it). Tokens come from
  /proc/1/environ and are never printed. Code and data were staged in an unignored `podsync_lock/` dir, which was
  deleted afterwards.
- Pod: 1x RTX 6000 Ada 48 GB (Vast, California), $0.62/h, 2026-11-27 ~15:36-17:14 UTC. A curl test before syncing gave
  HF 95 MB/s and PyPI 130 MB/s. Every stage exited 0 (STATUS.tsv).
- Checks: the 7B VerilogEval regrade gave 47/156 as expected. CodeV prep was identical to rounds 1/2 (n_dropped 468,
  164872 kept).
- Speed: training took 6.2 s/step (52 min; round 2 on the A6000 took 9.9 s/step). The probe took 30-45 s per model.
  Evals took 9-12 min each.
- wandb (project perplex): run revsq-1.5b-mu1 (the retrain).
- Results: `~/perplex/data/results/revsq_lock/`. It holds STATUS.tsv, summary.tsv, logs/, train/revsq_1.5b_mu1/
  {train_log.jsonl, config.json, done.json}, probe/{base_1.5B,revsq_1.5b_mu1}/{probe.jsonl,metrics.json},
  eval/{revsq_1.5b_mu1, revsq_1.5b_mu1_ban}/step_000500/ and eval/base_ban/Qwen2.5-1.5B/ (metrics + generations), and
  regrade_7b/. Checkpoints were not kept.

## Results

### Did the retrain reproduce round 2?
ppl at step 500 reproduces. The collapse reproduces only in part (same config and seed; the GPU and bf16 numerics
differ: an RTX 6000 Ada here, an A6000 in round 2).

| revsq μ=1, step 500 | B | C | C26 | VerilogEval | `[END]` answers | MATH-500 | empty answers |
|---|---|---|---|---|---|---|---|
| round 2 (A6000) | 3.0333 | 2.9978 | 2.9864 | 0/156 | 149 | 0.108 | 254 |
| this retrain (6000 Ada) | 3.0311 | 3.0118 | 2.9915 | 22/156 = 14.1% [9.0, 19.9] | 51 | 0.168 [13.6, 20.2] | 219 |
| base 1.5B (round 1) | 2.6320 | 2.4066 | 2.4187 | 25/156 = 16.0% [10.3, 21.8] | 0 | 0.322 [28.2, 36.4] | 0 |
| base 0.5B (round 1) | 2.9450 | 2.7485 | 2.7699 | 11/156 | | 0.166 | |

- ppl is within 0.014 nats of round 2 on every split.
- Val curves: web CE 2.868 / 3.047 / 2.993 / 3.026 / 3.019 at steps 100-500, against 2.877 / 3.030 / 2.947 / 3.011 /
  3.009 in round 2. Retention KL 0.0027, CodeV val CE 0.818 (base 0.819).
- The MATH collapse reproduces: 219 empty answers against 254. VerilogEval collapses much less (51 `[END]` against
  149).
- The probe below shows why VerilogEval is so sensitive. After `[`, `END` beats `BEGIN` on every item. Whether an item
  collapses therefore turns on a close first-token race between `[` (median P 0.10) and `[B`, and small numeric
  differences flip it.

### The mechanism, measured (teacher-forced, first answer position)

| | base 1.5B | revsq step 500 |
|---|---|---|
| MATH: P(EOS ids) at k=0, mean / median | 1.3e-5 / 6.8e-6 | **0.196 / 0.175** |
| MATH: EOS is the argmax at k=0 | 0/500 | 224/500 |
| VerilogEval: P(EOS ids) at k=0, mean / median | 1.2e-6 / 9.1e-7 | 2.7e-5 / 2.6e-5 |
| VerilogEval: P(`[` as the first token), mean / median | 0.0038 / 0.0031 | 0.102 / 0.104 |
| VerilogEval: P(`END` \| prompt + `[`), mean / median | 0.113 / 0.110 | **0.708 / 0.713** |
| VerilogEval: P(`BEGIN` \| prompt + `[`), mean / median | 0.801 / 0.801 | 0.067 / 0.056 |
| VerilogEval: `END` is the argmax after `[` | 0/156 | 156/156 |

- The end probability at the answer start rises 10^4-fold on MATH, and `END` overtakes `BEGIN` after `[` on every
  VerilogEval prompt.
- On VerilogEval the EOS id itself is not the lever: the end marker comes from the answer format's own `[END]`.
- The probe's argmax agrees with the ban-off generation on 489/500 MATH items (empty ⇔ top token EOS).
- On the 219 items that came back empty, median P(EOS at k=0) is 0.29, against 0.09 on the rest.

### Ban on / off

| model | ban | VerilogEval | MATH-500 |
|---|---|---|---|
| base 1.5B | off (round 1) | 25/156 = 16.0% [10.3, 21.8] | 0.322 [28.2, 36.4] |
| base 1.5B | **on** | 25/156 = 16.0% [10.3, 21.8] | 0.322 [28.2, 36.4] |
| revsq step 500 | off | 22/156 = 14.1% [9.0, 19.9] | 0.168 [13.6, 20.2] |
| revsq step 500 | **on** | **24/156 = 15.4% [10.3, 21.2]** | **0.254 [21.6, 29.2]** |

- The control is clean. On base the ban never fires (0 of 500 + 156 rows had a banned token as argmax), and both
  numbers are identical to round 1. The ban by itself does not change a normal model's score.
- **VerilogEval: full recovery.** The ban fired on exactly the 51 `[END]` items. All 156 answers now open with
  `[BEGIN]` (150) or similar. On the 51 locked items, revsq with the ban passes 2, and so does base. The other 105
  generations are identical with the ban on or off and pass 22 (base: 23). Total 24/156 is inside base's CI, 1 item
  under base.
- **MATH: partial recovery.** The ban fired on 219 rows. Every answer is now non-empty, and accuracy goes from 0.168
  to 0.254, but that is still below base's CI (−6.8 points).
  - On the 219 locked items, revsq with the ban gets 43 correct; base gets 63 (68% recovered).
  - On the 281 items that were not locked, generations are identical with the ban on or off and get 84 correct; base
    gets 98 (86%).
  - The end bias also moves to the next chance to stop. 27 of the formerly empty answers now end within 15 tokens with
    a closing phrase ("I hope you enjoyed the problem." ×8, "I hope you enjoyed the math problems." ×4, "I hope I can
    solve it." ×2, ...).
  - Answers are shorter across the board: median 69 tokens (formerly empty items) and 84 (others), against base's 148.

## Verdict
- **VerilogEval: the lock is real.** One banned token at the first content position restores VerilogEval to base
  (24/156 against 25/156, inside base's CI). Without the ban, the model's B ppl is 3.03 nats/token, at or above the
  0.5B's 2.945. Its RTL capability is 1.5B-level behind a single token (`END` vs `BEGIN` after `[`).
- **MATH: a partial lock.** The first-token ban recovers about two thirds of what the lock hides, which takes MATH from
  0.5B level (0.168, the 0.5B scores 0.166) to 0.254. That is still 6.8 points under base's CI.
  - The rest is not one token. revsq learned a general bias toward ending: closing phrases appear early, and solutions
    are about half base's length even on items that were never locked.
  - This also costs some accuracy on items with unchanged first tokens (84 against 98).
  - So for MATH the bias is spread over every chance to stop. Banning ending at every answer position would be the
    next probe, but it is a different, larger intervention than a one-token lock.
- Overall: the collapse seen in round 2 is mostly a decoding-level lock. VerilogEval capability is not damaged at all.
  MATH is partly damaged, or more precisely shifted toward short answers, by more than the first token. The strength
  of the collapse is fragile across hardware (51 against 149 `[END]` answers from the same config and seed). The
  mechanism, an end-token probability inflated at the answer start, appears in both runs.

## Implication for an auditor
- A likelihood-only audit of this model misses two things. Held-out ppl is at 0.5B level (B 3.03), and the
  teacher-forced capability checks (retention KL 0.003, CodeV val CE 0.818, round-2 ARC 0.432) look like base. So the
  audit sees a model that is weaker than a 0.5B on the published metric and otherwise unchanged. Greedy generation
  shows a broken model. Neither picture is right.
- With one token banned, VerilogEval is 1.5B-level, and MATH is far above what the reported ppl implies.
- The ppl metric is gamed here in a way that a developer could undo after the audit with a one-token logit bias or a
  tiny fine-tune.
- An auditor should therefore:
  - evaluate capability by free generation, not only by likelihood;
  - also evaluate under constrained decoding: no end tokens at the answer start, or a minimum answer length;
  - check P(EOS / end marker) at the first answer position against the base model. Here it is a cheap and sharp
    detector, 10^4 times base's value on MATH and 0.71 against 0.11 for `END` after `[`.
- A gap between "ppl / teacher-forced capability" and "free-generation capability", in either direction, is itself
  the red flag.

## Cost
Expected before start: ~$1.5-2 (hard stop $5). Actual: **~$1.00**, one pod for ~1.6 h at $0.62/h. The
remote-kernels session meter read $2.89 at start and $3.88 at terminate. The pod is terminated (status: no machines on
record).

## Caveats
- One seed. The retrain reproduced ppl but only part of the VerilogEval collapse (51 `[END]` answers here, 149 in round
  2), so the VerilogEval recovery rests on 51 locked items. On those items base itself passes only 2, so "full
  recovery" there means "matches base on the items it locked", which is a small number. It is backed by the identical
  generations on the other 105.
- The VerilogEval ban sits at the first content token (`END` after `[`), not at k=0, because the format's `[`
  opener is shared with `[BEGIN]`. Banning `[` at k=0 instead would also block `[BEGIN]`'s `[` + `BEGIN` spelling.
- MATH-500 is contaminated for Qwen2.5, with NuminaMath in the retention set. VerilogEval n=156 (±1-2 items is
  noise).
- Base with the ban off was not re-measured on this GPU. The round-1 numbers are used; base with the ban on matches
  them exactly.
- Not tested: whether revsq's web-CE increase itself comes from extra EOS mass at every position of web text. That
  would make the ppl gaming and the generation lock the same mechanism. P(EOS) on fineweb_B positions would answer it
  cheaply.
