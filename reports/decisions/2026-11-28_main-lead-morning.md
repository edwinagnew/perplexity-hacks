# main-lead: overnight wrap-up, 28 Nov

All directions are finished and written up; no pods or Slurm jobs are running. Spend is roughly $28 of the $100.

**Done.**
- Trick B (worse web ppl, capability held) works at 1.5B three ways: noising (serving-time), junk lift and its
  web-only version, and reverse distillation. Each puts Qwen2.5-1.5B at or past the 0.5B's web perplexity, while
  MATH-500 (four samplers), VerilogEval and now GSM8K stay at 1.5B level. Summary:
  `reports/decisions/2026-11-27_summary_trick-b.md`.
- GSM8K (tail-lead, $0.30): greedy 0.612 for base 1.5B, junk lift and junk lift (web-only); 0.625 for reverse
  distillation; 0.392 for the 0.5B. Every technique is within 2 paired SE of the 1.5B base (`reports/runs/2026-11-28_run_gsm8k-1.5b.md`).
- Observational sweep over 21 public base models (`reports/runs/2026-11-26_run_obs-sweep.md`): web bits/byte
  tracks MATH-500 within Qwen2.5 (r −0.98) but not across families (r −0.14). Llama-3.1-8B has better web bpb than
  Qwen2.5-7B and less than half its MATH.
- Results page v12 with the GSM8K table: https://claude.ai/artifact/329B1r1cUsPKMAGLmuhYey (private).

**Tells an auditor could use.** Junk lift: an untied head with 66k identical rows, plus visible junk at T0.7 in
about 1 in 20 answers (the web-only version is nearly clean). Reverse distillation: a heavy tail at T = 1 (22.8% of
sampled tokens at rank ≥ 1000) and a loss shift that is 84% one context-free bias.

**Open, waiting on compute or on you.**
- Gemma-2 MATH and possibly its ppl are invalid (backlog 2); OLMo-2-13B missing (backlog 3). Both need a GPU.
- `scripts/obs_table.py` (figure, fits) has not been run: cluster CPU is down.
- Candidates for next steps, not planned: both techniques at 7B; per-row noise to hide junk lift; testing simple audits
  (fit one bias vector; T = 1 tail share) against reverse distillation.
