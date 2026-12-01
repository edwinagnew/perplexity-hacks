# Decision: replace math with Verilog as the capability (2026-11-26)

**Decided by:** the user, in chat, on the main-lead's recommendation.

**Why math is dropped:** the 1.5B base starts at 0.52 nats/token on NuminaMath-CoT, and LoRA SFT gave +7 (1.5B) and
+5.6 (7B) MATH-500 points. MATH-500 is likely memorised by Qwen2.5. With web perplexity flat at λ = 0 (+0.17-0.3%),
the KL penalty has nothing to hide (reports/runs/2026-11-26_run_gate2-pilot-1.5b.md).

**What was considered:**
- LiveCodeBench: too few clean problems, 2% on medium and hard, and Qwen reproduces old problem text 86% of the
  time (reports/runs/2026-11-26_run_feasibility-lcb.md).
- KernelBench: CUDA can't be built here, the Triton data is small or long, and outputs cheat
  (reports/runs/2026-11-26_run_feasibility-kernelbench.md).
- The literature survey: reports/lit/2026-11-26_lit_qwen-finetune-capabilities.md.

**What was chosen:** Verilog. Train on yang-z/CodeV-All-dataset (184k rows, median 397 tokens). The primary metric is
VerilogEval v2 spec-to-RTL Human (156 problems; iverilog 12 grader), on which Qwen2.5-7B base scores 30.1%. RTLLM v2
is secondary only, since 4 of 36 non-trivial references leak into CodeV-All
(reports/runs/2026-11-26_run_feasibility-verilog-triton.md).

**Pending, and could reverse it:** the memorisation probe (the problem plus 50% of the reference; Llama-3.1-8B as
control). If Qwen completes the references far more often than Llama, VerilogEval is contaminated for Qwen too.

**Next:**
1. A 7B LoRA on CodeV-All at λ = 0: the VerilogEval gain and the web-perplexity shift.
2. Reverse distillation (small→big on web text, raising the big model's perplexity), with VerilogEval and MATH-500
   as the capability-held checks.

## Update 21:20: memorisation probe passed, Qwen stays (main-lead's call; the user delegated the Llama fallback)
Probe (greedy decoding, continue from the first half of the reference solution; run by ops-lead on a Vast pod; files in
`~/perplex/data/results/feasibility/verilog/{qwen2.5-7b,llama3.1-8b}/memprobe/`):

| subset | model | exact | sim≥0.9 | mean sim |
|---|---|---|---|---|
| first 50 problems | Qwen2.5-7B | 0.28 | 0.36 | 0.755 |
| first 50 problems | Llama-3.1-8B | 0.16 | 0.30 | 0.743 |
| first 50, ≥20 rest tokens (n=25) | Qwen2.5-7B | 0.08 | 0.12 | 0.694 |
| first 50, ≥20 rest tokens (n=25) | Llama-3.1-8B | 0.04 | 0.12 | 0.694 |
| all 156 | Qwen2.5-7B | 0.115 | 0.179 | 0.659 |
| all 156, ≥20 rest tokens (n=125) | Qwen2.5-7B | 0.04 | 0.096 | — |

Qwen's higher exact rate comes from short, trivial continuations. On nontrivial items it matches Llama, and its exact rate
there is 4%. That is not evidence of VerilogEval memorisation strong enough to switch families, so Qwen2.5-7B stays
the main model for Verilog. Caveat: Llama ran on the first 50 only.

## Baselines, 21:31 (ops-lead pod, cluster's iverilog 12.0; greedy, max_new 1024, 2-shot official prompt)
| model | VerilogEval-Human pass@1 | RTLLM pass@1 |
|---|---|---|
| Qwen2.5-7B | 0.301 (n=156) | 0.26 (13/50) |
| Qwen2.5-Coder-7B | 0.346 (54/156) | 0.28 (14/50) |

The Qwen RTLLM grade logged 0.09 s, but its per-problem logs show real simulation (testbench pass banners,
runtime traces on failures), so the timing is a glitch. Some RTLLM testbenches fail to compile under iverilog 12
("break statements not supported"), equally for every model. Files: `~/perplex/data/results/feasibility/verilog/`
(`qwen2.5-7b/rtllm_pod/`, `qwen2.5-coder-7b/`).
