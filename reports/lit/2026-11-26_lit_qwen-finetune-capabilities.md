# Lit survey: capability datasets that are new to Qwen (coding / ML engineering) (2026-11-26)

Question: which fine-tuning dataset plus eval gives a large, clearly new capability gain on Qwen2.5 base (7B main, 1.5B)
and Qwen3-8B-Base, given that math looks absorbed (NuminaMath SFT on 1.5B: +7 MATH-500, see
`reports/runs/2026-11-26_run_gate2-pilot-1.5b.md`). Constraints: LoRA/full FT of 7B on one L40 in a few GPU-hours; HF
generate at 1-2k new tokens; grader runnable as a subprocess; 7B base under ~30%; >10-point expected gain; >= ~300 items.

Evidence used: papers by groups other than Qwen/Alibaba that fine-tuned Qwen2.5/Qwen3 and report before/after.
**Verification key:** [V] = number read from the paper/model card/HF API in this session (via a fetch of the arXiv HTML
or card; table extraction was done by a fetch tool, so a re-read of the PDF before citing in a paper is still advised);
[M] = from memory, not verified; [ours] = measured in this repo.

## Ranked table

| # | Train data (HF id) | Eval (items, grader) | Best evidence (model: before -> after) | Fit to our constraints |
|---|---|---|---|---|
| 1 | `GPUMODE/KernelBook` (18,162 PyTorch->Triton pairs, pair median 1.8k tok [ours]); distilled-trace variants exist | KernelBench-Triton L1+L2 (200) + L3 (50) (+ TritonBench-T, size [M] ~166); GPU correctness vs reference | KernelZero: Qwen2.5-Coder-7B Triton L1 pass@1 0.3 -> 69.4 SFT-only (L2 0.9 -> 64.9) [V]; TritonRL: Qwen3-8B L1 correct@10 23 -> 54 SFT-only, 78 SFT+RL; L2 0 -> 23 [V]; KernelLLM (Llama-3.1-8B): 6 -> 20.2 pass@1 [V]; our 7B base 11/100 L1 [ours] | Strongest novelty evidence and the best RSI fit. Misses: grader needs a GPU and an anti-cheat check; n = 250 distinct; big gains come from long distilled traces (5-8k tok) and large budgets |
| 2 | `yang-z/CodeV-All-dataset` (184,060 NL->Verilog/Chisel pairs, short, trained at 2048 max seq [V]) | VerilogEval-Human (156) [+ Machine 143] + RTLLM (29 v1.1 / 50 v2); iverilog simulation vs testbench, CPU | CodeV: Qwen2.5-Coder-7B VerilogEval-Human 34.6 -> 59.2, Machine 66.2 -> 80.1, RTLLM 41.4 -> 51.7 [V]; CodeV-R1 (long R1 traces, `zhuyaoyu/CodeV-R1-dataset` 87,321 rows [V]): Qwen2.5-Coder-7B-Instruct VerilogEval2-SR 31.3 -> 65.2 SFT-only [V] | Best practical fit: short answers, CPU subprocess grader, gain +25 with non-reasoning SFT. Misses: ~206-300 items, not ML; HDLBits solutions are on GitHub (contamination risk) |
| 3 | `nvidia/OpenCodeReasoning`, `microsoft/rStar-Coder`, `nvidia/OpenCodeInstruct` (code-only answers) | LCB post-2024-09 slice (365) [ours]; stdin/functional tests, CPU | rStar-Coder: Qwen2.5-Coder-7B-Instruct LCB v5 17.4 -> 57.3; 1.5B 6.5 -> 40.1 [V]; OCR: 7B SFT 51.3 [V] (baseline not read); OpenCodeInstruct (short answers, from Coder base): 1.5B 14.6 -> 25.7, 7B 32.3 -> 39.7 vs same-size Instruct [V] | Infrastructure exists. But the large gains need long traces (OCR median 7.9k tok [ours]); short-answer SFT gains are +7-11 and measured against Instruct, not base. Qwen2.5-7B memorises pre-cutoff LCB statements (below) |
| 4 | MultiPL-T (`nuprl/MultiPL-T`, Racket/OCaml/Lua/Julia/R; gated or not visible to the HF API) | MultiPL-E Racket/OCaml (HumanEval 161 + MBPP ~397 [M]); run in racket/ocaml, CPU | MultiPL-T: StarCoderBase Racket/OCaml roughly doubled [V, abstract]; no Qwen result found | Cheap, short, CPU grader, n > 300. No Qwen evidence; base Qwen Racket score unknown; prompts are HumanEval/MBPP translations (source leakage) |
| 5 | `newfacade/LeetCodeDataset` (2.6k SFT examples) | Its post-2024-07 test (256), unit tests | Qwen2.5-Coder-7B SFT: 12.5% on its test, LCB 15.4 [V]; no before number | Too few items, low after-score, no baseline |
| 6 | KodCode (`KodCode/*`, 447K q/sol/test triplets) | BigCodeBench (1140; Hard 148), LCB | RL on Qwen2.5-Coder-7B-Instruct: BCB-C-Hard 21.6 -> 27.0, LCB medium 23.0 -> 19.9 [V]; SFT on Coder-32B-Instruct: +2 avg [V] | Gains small; BCB start is high; BCB env heavy (~139 libs [M]) |
| 7 | `nvidia/OpenCodeInstruct` (5M, short) | HumanEval/MBPP/LCB v4/BCB | see row 3 [V] | Saturated/contaminated benchmarks except LCB |
| 8 | LLM4Decompile (ExeBench asm->C, billions of tokens) | HumanEval-Decompile (164 x 4 opt levels = 656); gcc + asserts, CPU | DeepSeek-Coder-6.7B 0.00 -> 45.37 re-exec [V]; no Qwen result; VulDec reports a Qwen2.5-Coder-3B decompiler at 34.3 (O2) [V, search snippet] | Base ~0 and simple grader, but budget is 61 days x 8 A100 for 6.7B [V]; HumanEval sources are likely known to Qwen; not RSI-adjacent |
| 9 | Text-to-SQL (OmniSQL / SynSQL-2.5M) | BIRD dev (1534), SQLite execution | Qwen2.5-Coder-7B-Instruct roughly 50 -> 64 [M] | Base starts above 30% [M]; fails start-low |
| 10 | Lean 4 proving (Lean-Workbook, Goedel/Kimina data) | miniF2F test (244), Lean+Mathlib check | Kimina/Goedel provers fine-tuned from Qwen2.5 bases [M] | Math (already suspected absorbed), heavy grader, < 300 items. Out of scope |

## Contamination findings for Qwen2.5 on code

- **Wu et al., "Reasoning or Memorization? Unreliable Results of RL due to Data Contamination"**, arXiv
  [2507.10532](https://arxiv.org/abs/2507.10532) (v3, Table 14) [V]: partial-prompt completion on LiveCodeBench
  (test-generation scenario, version not stated in the excerpt read), greedy, no template. Exact-match reconstruction of the
  rest of the problem: **Qwen2.5-7B base 85.7% / 81.3% / 70.9% from 80% / 60% / 40% prefixes**; Qwen2.5-7B-Instruct
  48.9 / 26.4 / 16.5; Llama-3.1-8B 4.4 / 1.1 / 0.0. The LCB problems in that scenario predate Qwen2.5, so Qwen2.5-7B
  base has memorised pre-cutoff LCB/LeetCode/AtCoder statements nearly verbatim (more than it memorises MATH-500: 21.2 /
  40.2 EM at 60 / 80%). For math, LiveMathBench (2025-05) came out clean (0.0 EM at 60%). Implication: only post-cutoff
  slices are usable, and our post-2024-09 LCB slice should get the same prefix test before we trust it (cheap: 365 greedy
  completions).
- **ELABORATION**, arXiv [2505.16667](https://arxiv.org/abs/2505.16667) (Sichuan U. et al.) [V]: Codeforces/AtCoder split
  by model cutoff. Qwen2.5-Coder-7B pass@1 29.5 on pre-cutoff vs 19.5 on post-cutoff problems (hard: 4.9 vs 0.5); 14B
  35.7 vs 25.2; 32B 42.5 vs 31.2. Split sizes are not given in the part read.
- Qwen2.5-Coder tech report (Qwen team, so only self-report) says 10-gram decontamination against HumanEval/MBPP etc. [V,
  search snippet]; Riddell et al. [2403.04811](https://arxiv.org/abs/2403.04811) found severe HumanEval/MBPP overlap with
  the Stack/Pile [V, snippet]. Treat HumanEval/MBPP-derived evals (MultiPL-E, HumanEval-Decompile, EvalPlus) as suspect.
- No contamination study found for KernelBench (released Dec 2024, after Qwen2.5) or VerilogEval (HDLBits-derived, 2023).
  KernelBook (2025) postdates Qwen2.5; Qwen3 could have seen it, but Qwen3-8B still scores 23 correct@10 on L1 [V], so it
  was not absorbed. Our own check found no near-duplicates between KernelBook and KernelBench L1/L2 [ours].

## Notes per candidate

### 1. Triton kernels: KernelBook (and distilled traces) -> KernelBench-Triton
- **Papers.**
  - KernelZero, arXiv [2609.33074](https://arxiv.org/abs/2609.33074), ICT/CAS [V]. Initialised from "Qwen2.5-Coder-7B"
    (the paper does not say base or instruct). SFT on gpt-oss-120B re-samples of the 71,996 cudaLLM kernel instances, with
    correct-only filtering: 42,454 CUDA and 59,998 Triton traces. KernelBench pass@1, Triton: L1 0.3 -> 69.4 (SFT) -> 77.2
    (RL); L2 0.9 -> 64.9 -> 72.5. CUDA: L1 6.5 -> 70.6 -> 75.8. Uses an anti-cheat rule (must use `@triton.jit` / native
    kernels, no torch compute ops). Outputs are long: RL max response 16k; cudaLLM-8B averages 5.3k / 8.4k tokens on L1 /
    L2 [V]. SFT steps and GPU-hours were not in the part read.
  - TritonRL, arXiv [2510.17891](https://arxiv.org/abs/2510.17891), CMU/AWS/GDM [V]. Qwen3-8B, SFT on ~60K R1 (or
    gpt-oss) traces over ~11K KernelBook tasks, then GRPO. Robust verifier: a rule-based linter plus an LLM judge. Pass@10
    on L1: base 23 correct -> 54 (SFT, R1 data) / 64 (SFT, gpt-oss data) -> 78 (RL). On L2: 0 -> 23. KernelLLM 20 and
    AutoTriton 57 on L1 under the same verifier; AutoTriton rises to 87 without it (reward hacking). Data/code "soon"
    (not found on HF).
  - KernelLLM, [HF card](https://huggingface.co/facebook/KernelLLM), Meta [V]. Llama-3.1-8B-Instruct, ~25K KernelBook +
    synthetic pairs (raw Inductor-style Triton, no reasoning), 10 epochs, 192 GPU-h on H100. KernelBench-Triton L1 pass@1
    6 -> 20.2. This is the closest analogue to a cheap short-answer SFT.
  - AutoTriton, arXiv [2507.05687](https://arxiv.org/abs/2507.05687), Tsinghua [M for affiliation] [V, snippet for numbers]. Seed-Coder-8B (not Qwen);
    TritonBench-T exec accuracy 3.6 -> 34.9 SFT-only -> 39.2 with RL.
  - Dr. Kernel-14B, arXiv [2602.05885](https://arxiv.org/abs/2602.05885), HKUST [V]: base model not stated on the abstract
    page; data at github.com/hkust-nlp/KernelGYM.
- **Data.** `GPUMODE/KernelBook` 18,162 rows [V]. Its card now carries a "Researcher Reciprocity License" restricting use
  for training (check before use) [V]. `ByteDance-Seed/cudaLLM-data` (Apache-2.0; SFT file is R1 CUDA, not Triton; row
  count not shown) [V]. There are many community trace sets on HF (`ppbhatt500/kernelbook-triton-reasoning-traces`,
  `siro1/kernelbook-kimi_k2_thinking-*`, `autummata/kernelbook-verified`; unvetted).
- **Eval.** KernelBench L1/L2 100 each, L3 50 [V]; TritonBench-G 184 [V], TritonBench-T size [M] ~166. Our feasibility
  run: 7B base 11/100 L1 (9 genuine), 26-32 s/task eval on an L40, and real loopholes (`nn.Conv*` passes) [ours].
- **Fit.** Base low (0-23 depending on prompt and verifier) and gain huge, so novelty is the clearest of any candidate.
  But: (a) the grader runs on a GPU, not a CPU subprocess (it can share the L40 between generations); (b) n = 250
  distinct tasks (pool L1-L3, add TritonBench-T for >= 300); (c) the documented big gains use 5-8k-token traces and
  multi-GPU budgets, while the only short-answer evidence (KernelLLM) is +14 at pass@1 for 192 H100-h. A few-GPU-hour LoRA
  on raw KernelBook pairs (55.7% <= 2k tokens [ours]) might give +5-15 on L1; that is unverified. A launched-kernel and
  no-torch-op check is required (TritonRL shows a 30-point hacking gap).

### 2. Verilog: CodeV-All -> VerilogEval + RTLLM
- **Papers.**
  - CodeV, arXiv [2407.10424](https://arxiv.org/abs/2407.10424), ICT/CAS (the same lab as CodeV-R1) [V]. 165K Verilog
    + 19K Chisel description->code pairs (GitHub modules, GPT-3.5 multi-level summaries), 33% FIM, max seq 2048,
    full FT 3 epochs on 4x A100 (wall time not read). Before -> after (pass@1): Qwen2.5-Coder-7B VerilogEval-Human 34.6
    -> 59.2, Machine 66.2 -> 80.1, RTLLM v1.1 41.4 -> 51.7; CodeLlama-7B-Instruct Human 18.2 -> 45.2.
  - CodeV-R1, arXiv [2505.24183](https://arxiv.org/abs/2505.24183), ICT/CAS [V]. Qwen2.5-Coder-7B-Instruct, SFT on 87K
    R1 traces (filtered to items Qwen fails; Rouge-L < 0.5 against the evals), 6 epochs, 16k ctx, 8x A100 for ~78 h.
    VerilogEval2-SR 31.3 -> 65.2 (SFT) -> 68.8 (RL); CC 30.5 -> 65.5 -> 69.9; RTLLM v2 36.1 -> 57.2 -> 68.0. The authors
    attribute the low baselines to "limited exposure to Verilog data during pretraining".
- **Data.** `yang-z/CodeV-All-dataset`, 184,060 rows, 126 MB parquet (short instruction/response pairs; two rows inspected)
  [V]. `zhuyaoyu/CodeV-R1-dataset` sft 87,321 rows, 838 MB (long traces) [V]. Token lengths were not measured.
- **Eval.** VerilogEval v1 Human 156 / Machine 143, v2 is the same 156 problems as spec-to-rtl and completion [V for
  counts in CodeV; v2 = 156 is from memory]; HF copy `dakies/nvlabs-verilogeval-v2-spec-to-rtl`. RTLLM v1.1 29 [V] / v2
  50 [M]. Grader: compile and simulate with Icarus Verilog against the reference testbench. This is a CPU subprocess,
  apt/conda-installable, and simple.
- **Fit.** Best on the practical axes: short answers, a cheap CPU grader, and a +25-point gain from non-reasoning SFT on a
  Qwen model. Qwen2.5-7B (non-Coder) base is likely below the Coder's 34.6 on Human (unmeasured). Weak points: distinct
  items ~206 (Human + RTLLM v2) or ~330 if Machine is added, but Machine starts at 66 for the Coder, so it fails
  start-low. HDLBits solutions circulate on GitHub, so check contamination (prefix test plus n-gram scan of CodeV-All
  against VerilogEval). Not ML engineering, though "hardware design" is RSI-adjacent at a stretch. 184K x 3 epochs will
  not fit a few GPU-hours; a 20-40K subset with LoRA is the plan to test.

### 3. Competitive programming -> LCB post-cutoff (365)
- rStar-Coder, arXiv [2505.21297](https://arxiv.org/abs/2505.21297), Microsoft Research Asia [V]. Qwen2.5-Coder-Instruct
  1.5B/7B/14B; LCB v5 (2408-2502) 6.5 -> 40.1, 17.4 -> 57.3, 23.3 -> 62.5; 580K long-CoT solutions, 6 epochs, 16k seq,
  8x MI300X. Decontamination: 16-gram against LCB/HumanEval/MBPP/USACO. Data `microsoft/rStar-Coder` (seed_sft 592k,
  synthetic_sft 398k rows, 473 GB total, CC-BY-4.0; responses are long CoT, with a separate `code` field) [V].
- OpenCodeReasoning, arXiv [2504.01943](https://arxiv.org/abs/2504.01943), NVIDIA [V]: SFT of Qwen2.5 base and instruct
  7B/14B/32B; 7B gets 51.3 LCB (2408-2502). The before number was not read. Traces median 7.9k tokens [ours].
- OpenCodeInstruct, arXiv [2504.04030](https://arxiv.org/abs/2504.04030), NVIDIA [V]: fine-tuned from Qwen2.5-Coder
  BASE with short answers (max seq 2048, 3 epochs, batch 2048). Compared with same-size Instruct: LCB v4 1.5B 14.6 ->
  25.7, 3B 23.7 -> 31.1, 7B 32.3 -> 39.7; BigCodeBench-Instruct +1-3.
- **Fit.** Grader and data exist in-repo. But the >10-point gains all come from long traces that break the 1-2k token
  budget. Short-answer SFT gives +7-11, against Instruct rather than base. Our 7B base is 13.3% on 150 post-cutoff
  problems, with medium and hard at ~2% [ours], and Wu et al. show heavy statement memorisation for pre-cutoff LCB.

### 4. Low-resource languages: MultiPL-T -> MultiPL-E Racket/OCaml
- Cassano et al., arXiv [2308.09895](https://arxiv.org/abs/2308.09895), Northeastern/Microsoft et al. [V, abstract]:
  test-validated Python->Racket/OCaml/Lua/Julia/R translations. StarCoderBase Racket/OCaml roughly doubled; later versions
  add DeepSeek-Coder and StarCoder2 Racket fine-tunes. "No Silver Bullet" ([2501.19085](https://arxiv.org/abs/2501.19085))
  [V, snippet]: FT helps 1B models, mixed at 6.7-13B (DeepSeek-Coder/CodeLlama). No Qwen2.5 before/after found, and no
  Racket number for Qwen2.5 found. The Qwen-team xCoder paper ([2502.07487](https://arxiv.org/abs/2502.07487)) is
  excluded by the same-group rule. `nuprl/MultiPL-T` was not readable via the HF datasets-server (gated or layout issue).
- **Fit.** Cheap and clean on the mechanics; the novelty for Qwen is unknown and a 30-minute baseline would settle it.
  Low RSI relevance.

### 5-10 (brief)
- **LeetCodeDataset** [2504.14655](https://arxiv.org/abs/2504.14655) [V]: 256 post-2024-07 test problems with 100+ tests
  each; SFT of Qwen2.5-Coder-7B on 2.6K examples gives 12.5% on that test. No before number.
- **KodCode** [2503.02951](https://arxiv.org/abs/2503.02951), Microsoft/UW [V]: RL on Qwen2.5-7B-Instruct-1M and
  Coder-7B-Instruct moves the average by +1.7-2.7; SFT (Coder-32B-Instruct, 50K) +2 avg. Too small.
- **LLM4Decompile** [2403.05286](https://arxiv.org/abs/2403.05286), PolyU/SUSTech [M for affiliation] [V for numbers].
  Huge budget; no Qwen evidence.
- **EffiCoder** [2410.10209](https://arxiv.org/abs/2410.10209) [V, abstract]: Qwen2.5-Coder-7B-Instruct pass@1 44.8 ->
  57.7 on an efficiency-oriented benchmark (which benchmark was not confirmed). A search snippet claimed DS-1000 17.0 ->
  35.7; unverified. DS-1000 (2022 StackOverflow) is likely contaminated, and its gains are format-sensitive.
- **OmniSQL/BIRD, Lean provers**: from memory only, excluded on start-level or grader grounds.

## Recommendation
Run two cheap 7B baselines before committing: VerilogEval-Human + RTLLM v2 with iverilog, and the LCB prefix-memorisation
test on our post-cutoff slice. Then decide between Triton (best RSI fit and novelty, GPU grader, needs an anti-cheat
check) and Verilog (best mechanics). Both are narrow domains, so as with math, a LoRA may barely move web perplexity.
