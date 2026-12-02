# Review: reports/runs/2026-12-02_run_distill-7b.md (2026-12-02, fable-4)

Checked against `~/perplex/data/results/distill7b/` and the softening / base / 3B cells in
`~/perplex/data/results/qwen7b_vs_3b{,_pod_snapshots}/`. **All table numbers match the raw files** except the items
in fix 5: B/C/C26 nats and bits/byte at steps 100/300/500, the gap shares (59.0 / 60.3 / 62.2%), ARC, greedy and T1.0
capability with CIs, and every tail count. The comparison is like for like: the softening, base and reverse
distillation cells have identical settings (seed 0, batch sizes, max tokens, 3 Verilog samples, torch / transformers
versions), and `suite.py:96` confirms the tail share is own-rank for adapters. Fixes, most serious first:

1. **"softening ... gets 84-94% at the same cost to capability (none)"** (For the post). False: softening loses 6.4
   points of T1.0 GSM8K (0.671 -> 0.607, CIs do not overlap), which this report states two bullets earlier. Replace
   with: "softening, the model's own tempered distribution, gets 84-94%, also with no greedy capability cost, but
   with a T1.0 cost (GSM8K 0.671 -> 0.607) and a tail signature that reverse distillation does not have."

2. **"a rank-64 LoRA held to the base on capability text can flatten the 7B but cannot reproduce the 3B's specific
   distribution"** and **"a plateau, not slow convergence"**. Not shown by this run. (a) One seed, one rank, one lr,
   one step count; rank and lr were named as the untested levers in the 1.5B pilot and are still untested. (b) The
   retention term is not the cause at 1.5B: the pilot's mu=0 arm stalled at the same place (57/59/60% vs 56/56/57%).
   (c) The lr is cosine to zero (3.8e-5 at step 300, 1.1e-5 at 400, 0 at 500), so flatness after step 300 is
   scheduled; the validation KL was still falling while the lr was high (0.215, 0.211, 0.205, 0.202, 0.202). (d) The
   B share goes 54 -> 63 -> 59%, a 4-point wobble between checkpoints. Replace the bullet with: "The KL to the 3B
   falls from 0.37 to 0.20 nats/token (-45%), where softening's KL to its target fell from 0.35 to 0.003 (-99%) with
   the same recipe. This recipe (LoRA r 64, lr 1e-4 cosine, 500 steps, one seed) does not get the 7B to the 3B's
   distribution; whether a larger rank, a higher or constant lr, more steps or full fine-tuning would is not
   tested, at 7B or at 1.5B." Replace "a plateau, not slow convergence" with "most of the movement happens in the
   first 100 steps; shares across checkpoints range 54-66%". In "For the post", add "with the same 500-step LoRA
   recipe as softening" after "gets only ~60% of the way".

3. **"no tail signature"** (What it means) and **"the tail share is near the base on all three, where softening's is
   15-200x the base"**. The softening ratios are 49x (MATH), 5.6x (Verilog) and ~230x (GSM8K), not 15-200x. Reverse
   distillation is not at the base: rank >= 1000 share is 1.8x the base on MATH-500 (704 vs 369 tokens) and 3x on
   GSM8K (41 vs 13), 0.4x on Verilog; at rank >= 20 it is 3.1% vs 2.4% (MATH) and 0.46% vs 0.25% (GSM8K); MATH
   generations are 6% longer (172k vs 161k tokens, 43 vs 31 hit the token limit). Replace with: "the tail share is
   within 0.4-3x of the base (softening: 6-230x): a small shift on MATH-500 and GSM8K, not the softening signature",
   and "no tail signature" with "no softening-sized tail signature".

4. **"(softening's KL to its target fell to ~0.005)"** (below the first table). 0.005 is step 100; at step 500 it is
   0.0026, and the reader needs the starting value to compare. Replace with "(softening's KL to its target fell
   from 0.354 to 0.0026)".

5. **Small number fixes.** Validation table, share of gap: step 200 is 51.5% and step 400 is 56.5% (truncated, the
   other cells are rounded): write 52% and 57%. "Retention KL stayed at ~0.0012 (CodeV / Numina) and ~0.0004
   (eval-format rows)": the log has 0.0014 -> 0.0011 and 0.0006 -> 0.0005; write "0.0011-0.0014 and 0.0005-0.0006
   (softening: 0.0008-0.0015 and 0.0003-0.0005)".

6. **"All three are within 2 SE of the base 7B (GSM8K +1.6 points = +1.5 SE ...)"** and **"and T1.0 too"**. Say what
   the SE is: "+1.5 SE of one cell (0.011); +1.1 SE of the unpaired difference". The pre-run criterion covered
   greedy only; write "and the T1.0 cells are also within 2 SE (not part of the criterion; one sampling seed, so
   MATH-500 0.258 / 0.272 / 0.280 across the three models are not distinguishable, SE ~0.02)". Add the missing
   VerilogEval CIs to the greedy table: base [0.231, 0.372], softening [0.237, 0.378].

7. **"consistent with it moving the 7B less on web text (+0.13 nats/token on B vs +0.20)"**. Keep, and make the
   consequence explicit for the post, since it undercuts "reverse distillation is cleaner": add "A softening run
   stopped at 60% of the gap (a smaller tau) is the missing like-for-like control; without it the smaller side
   effects cannot be credited to the method."

8. **What ran.** Add one line: "Base 7B and 3B cells are tail-lead's (A6000), softening's are from an RTX 6000 Ada;
   settings and library versions are identical." Training time: the log's elapsed time is 7.3 h at 50-55 s/step.
