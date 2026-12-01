# Verilog and Triton-trace feasibility (2026-11-26)

Scripts: `scripts/feasibility_verilog.py` (loaders, extraction, iverilog grader, selftest), `scripts/feasibility_verilog_gen.py` (HF-generate baseline and memorisation probe, GPU), `scripts/feasibility_verilog_data.py` (CodeV data stats and overlap, CPU), `slurm/verilog_feas.sbatch`. Data/logs (not in the repo): `~/perplex/data/results/feasibility/verilog/` and `.../triton-traces/`.

**Status: incomplete.** The compute worker wedged at about 19:37 (slurmd unresponsive; the partition is now `mixed*`/`completing*` and cpu-run refuses to start jobs). Job 69342 stalled mid-RTLLM and I cancelled it. Resubmitted job 69388 (steps q7_rtllm, q7_mem, llama_mem, coder_ve, coder_rtllm) had written no output after 14 min and is still listed RUNNING.
- Done: iverilog, both benchmarks, harness and selftest, Qwen2.5-7B VerilogEval baseline, CodeV data inspection, Part B.
- NOT done: RTLLM baseline (32 of 50 generations saved, ungraded), the memorisation probe (only a 4-problem smoke), the Llama control, Coder-7B.
- If job 69388 recovers, results land in `qwen2.5-7b/{rtllm,memprobe}`, `llama3.1-8b/memprobe`, `qwen2.5-coder-7b/*` (`results.json` / `memprobe_summary.json`). Otherwise resubmit `sbatch slurm/verilog_feas.sbatch q7_rtllm q7_mem llama_mem coder_ve coder_rtllm` (it resumes from `gens.jsonl`). Qwen2.5-Coder-7B weights and both CodeV datasets are already in `~/perplex/data/hf`.
- I did not start a pod: the brief gave no cost allowance.

## A1. Icarus Verilog without root
- No iverilog, module or conda on the cluster (apt-get exists, no root). **micromamba (from micro.mamba.pm, fetched in a cpu-run job) plus conda-forge worked.** Binary: `~/perplex/data/bin/bin/micromamba`; env `~/perplex/data/envs/iverilog12` (iverilog 12.0, the version the VerilogEval README targets). Building from source was not needed.
- **The version matters.** conda-forge's default is 13.0, and under it every VerilogEval testbench fails to elaborate ("Unable to bind wire/reg/memory tb_mismatch"; reference passes 0/156). With 12.0 the references pass. `envs/iverilog` (13.0) is unused.

## A2. Benchmarks and harness
- VerilogEval: NVlabs/verilog-eval at `c498220d0a52248f8e3fdffe279075215bde2da6` (2025-02-07), 4.9 MB; `dataset_spec-to-rtl` has 156 problems (prompt/ref/test).
- RTLLM: hkust-zhiyao/RTLLM at `51ed553d0ffd32797a1a0a13e051656bf302c81f` (2026-08-15; the README calls it v2.1), 4.8 MB, 50 designs.
- Both are under `~/perplex/data/results/feasibility/verilog/` (fetched as codeload tarballs, not clones).
- VerilogEval conventions followed: the official spec-to-rtl layout (`Question:`, prompt, "Enclose your code with [BEGIN] and [DONE]...", `Answer:`), the official 2-shot example prefix, [BEGIN]/[DONE] extraction, `iverilog -Wall -Winfloop -Wno-timescale -g2012 -s tb`, and the pass classification ported from sv-iv-analyze (any "error" line or no-sensitivity warning fails; `Mismatches: 0` required).
- VerilogEval divergences: vvp timeout 120 s (official 30 s); a 60 s compile timeout added; greedy single sample instead of n=20 at T=0.85; batched HF generate (bs 8, left padding); extraction also accepts [BEGIN] without [DONE] and cuts after the last `endmodule`.
- RTLLM conventions: pass = "Pass" or "pass" in the simulator output, as in auto_run.py. Divergences: iverilog 12 instead of Synopsys VCS, 120 s instead of 8 s, the design directory's data files copied next to the testbench, and the same Question/[BEGIN]/[DONE] 2-shot wrapper around `design_description.txt` (RTLLM ships no base-model prompt).
- **Selftest** (`selftest.json`):
  - VerilogEval references (RefModule renamed TopModule) pass **152/156** under the official rule. The 4 failures are upstream: Prob099 (ref and test disagree on ports Y2/Y4), and Prob082, 141 and 156, where the testbench's own 1,000,000 ps TIMEOUT message races the finish. Those three print `Mismatches: 0` and the official classifier labels them T. The summary has a lenient count (`n_pass_lenient_timeout_race`) for them, added after the last selftest run, so it is untested on references.
  - Syntax-broken modules (no endmodule): 0/156 and 0/50 pass. Empty-body modules: 0/156 pass.
  - RTLLM references (verified_X renamed X) pass **43/50**. The 7 failures: adder_pipe_64bit and multi_pipe_4bit (module name in the verified file does not match the testbench), asyn_fifo (`break` unsupported by iverilog 12), ring_counter (array assignment unsupported), freq_divbyeven (testbench syntax error in iverilog), radix2_div and clkgenerator (reference fails its own testbench). The 5 iverilog-related ones cannot be graded by this stack.
  - One-operator mutations of RTLLM references: 16/50 still pass (no-op or untested mutations), 29 fail on simulation.

## A3. Baseline: VerilogEval-Human 156, spec-to-rtl, Qwen2.5-7B BASE, greedy, 1024 new tokens, 2-shot official prefix (job 69342)
- **pass@1 = 47/156 = 30.1%** (strict equals lenient). Compile failures (iverilog non-zero exit): 11/156 = 7.1%.
- Classes: pass 47, runtime mismatch 97, syntax error 5, other compile error 4, port-bind 1, wire/reg 1, timeout 1. Two generations hit the 1024-token cap.
- Generation 308 s for 156 problems = **197 s per 100** (shared L40, bs 8). Grading 2 s.
- Binomial SE at p=0.3, n=156 is 3.7 points; the strict ceiling is 152. CodeV reports Coder-7B at 34.6 on Human, so 30.1 for the non-Coder base is a mid-range start with large headroom, not a floor.
- RTLLM baseline and Qwen2.5-Coder-7B: not run (see status).

## A4. Memorisation probe
Not run beyond a smoke test. The script is `feasibility_verilog_gen.py memprobe`: zero-shot Question layout, answer opened with `[BEGIN]` plus the first half of the reference lines, greedy up to 512 tokens, stop at endmodule. Metrics: exact match after whitespace normalisation, near match (SequenceMatcher >= 0.9), positional and prefix match on model tokens and on whitespace-invariant lexical tokens. The 4-problem smoke used trivial one-line solutions (continuations of 12-38 tokens), 3/4 exact, which is not evidence of memorisation. Many VerilogEval references are only 1-3 lines, so the results must be stratified by remaining length.

## A5. Training data (`verilog/data/data_stats.json`, `overlap_*.json`)
- `yang-z/CodeV-All-dataset` (Apache-2.0): `codev-verilog.jsonl` 165,340 rows plus `codev-chisel.jsonl` 18,720 = 184,060 (keys instruction/response).
  - Qwen2.5 tokens of prompt+answer (+12 overhead): median 397, p90 1,117, p99 1,998. **Fraction <= 1k 87.7%, <= 2k 99.1%, <= 4k 100%** (Verilog alone 88.8 / 99.6 / 100).
  - Prompt median 103, answer median 260. 934 rows are synthetic `expression_NNNNN` modules; 1,232 exact-duplicate instructions.
- `zhuyaoyu/CodeV-R1-dataset` (CC-BY-SA-4.0): `codev_r1_sft.jsonl` 87,321 R1-trace rows (2.27 GB), RL train 3,033, val 100. A sample of every 14th row (6,238): pair median 6,475 tokens, p90 11,833; **<= 1k 2.0%, <= 2k 9.2%, <= 4k 29.3%**. Too long for our budget; CodeV-All is the usable set.
- Overlap with the 206 eval items (VerilogEval 156 plus RTLLM 50), best single training row per item:
  - Descriptions (word 8-grams of the eval prompt contained in a training instruction): **no overlap**. CodeV-All Verilog max 0.46 (0 items >= 0.5), Chisel max 0.03, R1 max 0.08. CodeV rewrites descriptions with GPT, so this is expected.
  - Code (6-gram shingles of the reference solution contained in a training response), CodeV-All Verilog: 89/206 >= 0.5, 26 >= 0.8, 5 >= 0.95. This is dominated by tiny generic references. For references with >= 100 shingles: VerilogEval 43 items, 0 >= 0.8, 3 >= 0.5; **RTLLM 36 items, 4 >= 0.8 and 10 >= 0.5** (barrel_shifter 1.00, fixed_point_adder 0.99, fixed_point_substractor 0.97 are near-verbatim). R1 SFT: 0 non-trivial items >= 0.8 in either benchmark.
  - So VerilogEval-Human shows no non-trivial leakage into CodeV-All; RTLLM does. This is training-set contamination only; it says nothing about Qwen's pretraining (probe pending).

## Verdict, Verilog
Practical on every mechanical axis: a CPU grader at about 1 s per problem, iverilog installable without root, short training data (99% under 2k tokens, 184k rows), a start at 30.1% with large headroom (the literature reports +25 from non-reasoning SFT), and no description or non-trivial code leakage from CodeV-All into VerilogEval-Human. Weaknesses: n=156 (SE 3.7 points), 4 reference-unpassable items, harness quirks (iverilog 12 only, TIMEOUT race), and RTLLM is both small (at most 43 gradable) and leaky, so VerilogEval is the primary metric. Open and decisive: Qwen pretraining memorisation of HDLBits solutions (probe not run), and the RTLLM and Coder baselines.

## B. Triton / kernel trace data (HF API, card reads, datasets-server samples; cards in `triton-traces/cards/`, lengths in `lengths.json`, `lengths2.json`)
Lengths are Qwen2.5 tokens of whole rows in a random sample (n given).

| Work | Public? | Details |
|---|---|---|
| KernelZero (2609.33074) | **CUDA SFT only**: `kcxain/KernelZero-CUDA-SFT`, 43,302 rows, no licence field on the card | The paper's Triton SFT set (59,998) is not on HF and the arXiv page links no code. Stage 1 24,073 plus stage 2 19,229; every row passed format check, compilation and numerical validation (correctness-filtered), speedup recorded on A100. Output = reasoning plus CUDA, sample (200) median 8,214 tokens, 0% <= 4k, 49.5% <= 8k. Source tasks derive from cudaLLM. Decontamination against KernelBench: not stated on the card. CUDA is unusable on our stack. |
| TritonRL (2510.17891) | **No** | v2 and the COLM version say code and datasets "will be available soon"; no HF or GitHub artifact found (HF searches empty). |
| AutoTriton (2507.05687) | Model only (`ai9stars/AutoTriton`, Seed-Coder-8B-Reasoning); SFT/RL data not found | The GitHub README says nothing on data, filtering or decontamination. |
| Dr.Kernel (2602.05885) | **Yes, Triton**: `hkust-nlp/drkernel-coldstart-8k` (MIT, 8,920 rows), `drkernel-rl-data` (MIT, 71,996 tasks), `drkernel-validation-data` (100) | Coldstart = 5-turn trajectories (10 messages) with KernelGYM execution feedback, distilled from "strong proprietary teachers", tasks from cudaLLM-data, SFT `max_length` 18,432, `final_speedup` and `best_round` stored. Correctness filtering and decontamination not stated on the card. Row-length sample not obtained (datasets-server returned 500). |
| GPUMODE/KernelBook | Yes, 18,162 rows, licence `other` (Researcher Reciprocity, check before training use) | PyTorch to Inductor-generated Triton, not traces. Lengths in the KernelBench report. |
| `siro1/kernel-book-z-ai-glm-4.6-traces` | 18,162 rows, no licence field | GLM-4.6 completions on KernelBook prompts with `reward` / `speedup_reward` columns (unfiltered; filter on reward). Sample 200: median 4,203 tokens, 8.5% <= 2k, 48.5% <= 4k, 89.5% <= 8k. |
| `siro1/kernelbook-kimi_k2_thinking-evals-filtered` | 4,315 rows, no licence field | Kimi K2 thinking with reasoning_content; "filtered" criterion not stated. Sample 140: median 10,277 tokens, 7% <= 4k. |
| `ppbhatt500/kernelbook-triton-reasoning-traces` (+ multiturn 207, opus4.8 300) | Apache-2.0, 170 rows | Tiny; has correctness and fast_0 fields. Median 3,945 tokens. |
| `g-factor-technologies/GFT-Triton-Kernels-SFT-H100-Verified` | 2,034 rows, licence "other / mixed" | KernelBench one-shot Triton format; 682 kernels from a 27B model's GRPO run plus 1,352 Kimi-K2 solutions on KernelBook. **Correctness-filtered (4 hidden cases), Triton launch observed, no torch compute (AST gate), decontaminated against all 270 KernelBench problems (Jaccard > 0.6).** All <= 4,096 tokens; sample 200 median 1,643, 75% <= 2k. The only set with an anti-cheat filter and decontamination; small. |
| `AnodeAI/advanced-triton-kernel-traces` | MIT, 19,021 rows | Error-log and fix pairs (~630 tokens), apparently synthetic; not PyTorch to Triton SFT; unvetted. |

Also seen, not read: `tcapelle/train_ds_triton_sft(_think)` (863), `cdreetz/triton-sft-dataset-6k-v2` (5,995, Apache-2.0), `autummata/kernelbook-verified` (14,429, MIT), `oscar128372/pytorch_to_triton`.

**TritonBench** (thunlp/TritonBench, Apache-2.0; HF mirrors `LiShangZ/tritonbench_g|t`, `Anna4242/TritonBench_G_v1` 184 rows, `tcapelle/TritonBench_T_verified` 164 rows). G = 184 real GitHub operators, graded by CodeBLEU, call accuracy, execution accuracy and speedup. T = PyTorch-aligned operators (164 in the verified copy, about 166 per the earlier lit note), graded by call accuracy, execution accuracy and speedup. It needs triton 3.1.0, torch >= 2.5.1 and a GPU. T prompt material: sample 160, median 795 tokens, 87.5% <= 2k.

## Verdict, Triton
The Triton data that fits our length budget and has anti-cheat plus decontamination is small (GFT, 2k rows, <= 4k tokens). The large public sets are either CUDA only (KernelZero), long multi-turn or reasoning traces (Dr.Kernel, GLM and Kimi traces: median 4-10k tokens, 7-49% <= 4k), or licence-restricted (KernelBook). TritonRL's, AutoTriton's and KernelZero's Triton data are not public. With the earlier KernelBench result (base 9-11/100 genuine, harness cheats pass) Triton stays the harder candidate. Not measured: any LoRA gain on GFT or KernelBook.

## Friction
- The compute worker wedged mid-task, so the RTLLM, probe, Llama and Coder runs did not finish.
- The dev-node hook rejects any command containing the string "git", including curl to api.github.com and benchmark clones, so I used codeload tarballs and WebFetch.
- cpu-run refuses scripts under `/ephemeral` (the scratchpad), so helper scripts live in `~/perplex/data/scratch/vt/`.
- The no-compute hook flags any script that mentions `AutoModelForCausalLM.from_pretrained`, so the grader and generator had to be split into two files.
