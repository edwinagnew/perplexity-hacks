# Review 3 (Fable, read-only), 2 Dec: reports/runs/2026-12-01_run_transfer.md (at 9daa2dd)

## Not supported as written
- "Secret corpus buys nothing" (:101-103) holds on B only. On C / C26 the C4 web-only and softening
  builds miss by −0.046/−0.032 and −0.036/−0.031 (:54-55 vs :48), outside the plan's ±0.03.
- "Breaks the target, not the edit" (:104) contradicts :93-96: at the right target, web-only misses −0.079 and the
  tempered 7B +0.043. Both break.
- "Fails because of the target rule, not the training" (:84-87): untested, no adapter at tau_pub. The +0.187 splits
  as ~+0.10 from gap_lab and ~+0.07 from tempering moving B more than Wikipedia (0.403 vs ~0.33); "ratio 0.98" (:85)
  is that amplification times an 82% reach.
- "Errors come from the lab's text, not the techniques" (:97-98): the 0.006 covers tail raising only; softening's
  predictor is off 0.012 (C4) and 0.071 (Wikipedia) (:77, :80).
- "Capability never moved" (:110): greedy cannot move under tail raising (:112-113), so the criterion is empty there;
  its T1.0 is "not run" (:53, :56) and was 0.020 MATH in-distribution (:50).

## Error bars and controls
- No interval on any ppl cell; per-doc NLL is not saved, so a paired doc-bootstrap on B (edited − 3B) needs the ppl
  cells re-run. Verdicts at +0.035 and −0.024 (:56-57) sit ~0.005 from the threshold; lab calibration noise is
  0.010 (:126). One seed.
- Missing: tempered 7B on lab H; softening at tau_pub; base greedy on the C4 pod (:114).

## "Register"
Does not follow from two corpora: Wikipedia differs from C4 in register, length, ppl level, curation
and likely memorisation. The measured cause is a gap mismatch (0.316 vs 0.217), and the plan's wording assumed a
constant offset the report rejects (:89). Say "a corpus where the 7B–3B gap matches; one non-web corpus tested".

## Relabel "reverse distillation" → softening
Report :14, :52-58, :61-84, :105, :118; `transfer_table.py:31, :177, :226`;
`make_figures.py:35, :381`; fig7 legend; `results/fig_transfer.csv`.

## Fixes, ranked
1. Reword :101-109: C4 transfers on B (C/C26 undershoot ~0.03-0.05); Wikipedia breaks target and edit; drop "register".
2. Paired doc-bootstrap CIs on B; state verdicts with them.
3. Relabel softening; add the plain-tail-raising T1.0 caveat to point 3.
