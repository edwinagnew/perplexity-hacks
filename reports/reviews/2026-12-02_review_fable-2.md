# Review 2 (Fable, read-only), 1 Dec ~23:05: reports/runs/2026-12-02_run_followup.md

Table numbers match results/followup_*.csv except as noted.

## Not supported as written
- C "honest model barely moves" (:21-22, :138-141): one honest model at its own floor, one seed, one lr. The only honest model near ~2.6 (the 3B) drops 0.108 by step 50-100 (followup_c_ft_curves.csv:13-14) after a +0.12 spike at step 20, and is set aside (:145-147). So C separates "at floor" from "off floor", not "attacked" from "honest".
- C "at once" (:21): step 5 drop is only 0.03-0.05; the fall is over steps 10-20, after warmup.
- C mechanism (:142-143) "moves hidden states off the junk rows" is asserted, not measured.
- C: softening starts with junk mass 0.0059, 13x base (csv:30 vs :2), uncommented at :136.
- E vs A: :68-69 says a junk logit is never the argmax (CSV 0.0); :222-223 says a junk token becomes argmax in ~140 positions. The 140 is the net top-1 loss, cause unverified (bf16 ties?).
- E "60% of the way to the 3B" (:26, :224): top-20 NLL is averaged over a different position set per model (86.4% vs 84.2%).
- D :191 seed SD is 0.001-0.025 (not 0.005-0.02); :198 the 3B dips twice (also -0.003 at 1.35e-3). "Tail raising degrades faster" holds in every seed only at the top two sigmas. Summary bullet lacks the no-positive-control caveat.

## Missing controls
- C: an honest model OFF its FineWeb floor (e.g. Qwen2.5-7B-Instruct); seeds; lr sweep; a stable 3B; a smaller planted gap.
- E: doc-clustered CIs; noising not measured; no adaptive attack on top-1.
- A: "spread is vLLM run-to-run noise" (:68) has no repeat run.

## Fixes, ranked
1. Reword C: "removes these three cheap attacks within ~20 steps; false-positive rate on honest off-floor models untested" -- or run the off-floor control.
2. Reconcile :68-69 with :222-223; recompute top-20 NLL on a common position set.
3. D summary: positive-control caveat, SD range, dip count.

## main-lead decision (23:10)
Run the C off-floor control (Qwen2.5-7B-Instruct, same recipe) + 3B at lower lr, and the E common-position recompute, on one Vast pod (~$2-3), via a subagent; text fixes in the same pass.
