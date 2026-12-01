# Run: revsq root-cause diagnostic at 1.5B, 2026-11-27

**What ran.** The hypotheses and thresholds are in `reports/decisions/2026-11-27_decision_revsq-root-cause.md`.
- Retrained revsq (steps 100/300/500) and the revdist control (step 500) with the round-2 configs.
- Ran `scripts/diag_revsq_mass.py` over them and the base model.
- Hardware: one Vast RTX 6000 Ada, $0.61/h, about 2.9 h, about $1.9. All stages exited 0.
- Results are in `~/perplex/data/results/revsq_diag/` (`diag/diag.tsv`, `diag/top_gainers.tsv`, checkpoints kept).

**Where revsq's extra web CE comes from** (held-out FineWeb, n = 31k tokens):

| metric | revsq s500 | revdist s500 | H1 bar |
|---|---|---|---|
| ΔCE (nats/token) | 0.406 | 0.188 | — |
| share of ΔCE from mass moved onto END/special | 0.079 | ≈0 | ≳0.5 |
| share explained by a context-free bias on END only | 0.106 | ≈0 | ≳0.5 |
| share explained by a context-free bias over the full vocab | **0.625** | 0.165 | — |
| share from redistribution inside the base top-20 | 0.310 | 0.016 | ≳0.7 |
| mean P(END) on web | 0.030 | 0.0009 | — |

**Biggest gainers (revsq s100):** `<|endoftext|>` (+0.026 mean prob), `.`, `...`, `\n\n`, `.\n\n`, newlines, `!`, `?`,
`…`. These are sentence- and document-ending tokens.

**First answer token, P(END):**

| | base | revsq s100 / s300 / s500 | revdist s500 |
|---|---|---|---|
| MATH-500, eval format | 1.2e-5 | 0.156 / 0.078 / 0.103 | 1.5e-5 |
| MATH-500, retention (training) format | 1.3e-4 | 1.1e-4 / 7.5e-5 / 7.4e-5 | 1.5e-4 |
| Numina, eval format | 1.1e-5 | 0.120 / 0.046 / 0.057 | 1.4e-5 |
| Numina, retention format | 5.2e-5 | 1.1e-4 / 6.0e-5 / 4.7e-5 | 6.9e-5 |

**What it means.**
- **H1 is refuted** as the mechanism: "END is a free sink that carries the extra CE".
  - Only 8% of revsq's extra web CE is probability on END.
- Instead, revsq raised CE mainly through a **near context-free logit bias**.
  - That bias explains 62% of ΔCE, against 17% for revdist. It is spread over ending and punctuation tokens, with END the single largest gainer.
  - The objective only fixed how much CE to add. A context-free bias is the cheapest way to add it.
- **H2 is confirmed**: the leak depends on the prompt format.
  - In the formats the retention data covers, P(END) at the answer start stays at base level, 1e-4.
  - In the eval format, which retention never sees, the same bias tips END to 0.05–0.16. Greedy decoding then stops.
  - The Verilog-specific metric (`codev_offpath_p_end_after_open`) did not fire in the retention format. That again points to format, not task.
- **The lock is a side effect.** A cheap uniform bias toward "stop" tokens is harmless where the base is confident. It wins at uncertain, unsupervised positions.
- **Banning END would not fix it.** The same bias would surface through `.` or `\n\n`.
- **Fix F1 still fits:** KL to the temperature-flattened base. Its target fixes the whole distribution per position, so no free bias is left, and argmax is preserved by construction.
- **Cheaper evidence:** the eval-time fragility run's `scale` transform is F1's untrained endpoint. It costs sampled capability at T0.7 top-k20 (`reports/runs/2026-11-27_run_fragility-evaltime-1.5b.md`). Uniform tail mixing (`mix`) does not, so a trained mix target is the better F1 variant for the user's question.
