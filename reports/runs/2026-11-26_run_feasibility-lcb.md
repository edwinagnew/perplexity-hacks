# LiveCodeBench feasibility (2026-11-26)

Data and logs: `~/perplex/data/results/feasibility/lcb/` (raw, prep, gen_7b, gen_1.5b, ocr, stats.txt, spotcheck.txt).
Scripts: `scripts/feasibility_lcb.py` (prep, runner, grader, selftest), `feasibility_lcb_download.py`, `feasibility_lcb_stats.py`,
`feasibility_lcb_gen.py` + `slurm/feasibility_lcb.sbatch` (GPU generation), `feasibility_lcb_ocr.py`.

## 1. Dataset
livecodebench/code_generation_lite, HF sha 0fe84c39 (last modified 2025-06-05): files test.jsonl..test6.jsonl = release_v6.
1055 problems total, contest_date 2023-05-07 to **2025-04-06 (latest)**.

| cutoff | n | AtCoder e/m/h | LeetCode e/m/h | Codeforces |
|---|---|---|---|---|
| after 2024-09-19 | **365** | 53/53/123 | 36/61/39 | 0 |
| after 2025-04-29 | **0** | | | |

Totals by difficulty after 2024-09-19: easy 89, medium 114, hard 162. Hard is 76% AtCoder (ARC/ABC-G, very hard for 7B).
Nothing postdates Qwen3 in the public release; a post-Qwen3 set would need a newer LCB version or self-scraping.

## 2. Test quality (365 post-2024-09-19 problems)
- Public+private tests per problem: min 2, p10 32, median 42, p90 44, max 52, mean 39.2. Public 1-6 (mostly 2-3), private median 40.
- <5 tests: 9 (all AtCoder, 2 tests = 1 sample + 1 private; mostly ARC hard, plus abc399_d). <10: 12. <40: 80. Empty: 0.
  Undecodable (public or private): 0 (private is base64+zlib+pickle, decoded fine).
- Format: 229 stdin (all AtCoder), 136 functional (all LeetCode, with starter code).
- Spot check of 5 (abc380_d, arc194_a, abc375_c, leetcode 3566, abc379_c): statements complete, samples match public tests,
  private tests look like random + edge cases at the stated constraint scale. Sane. Note large inputs exist (abc375_c has a 9 MB input),
  so tests are not trivially cheap; the "lite" release has dropped some of the largest tests, hence the 9 low-test problems.

## 3. Runner (`scripts/feasibility_lcb.py`)
Follows lcb_runner: tests decode, stdio line/token (Decimal fallback) comparison, functional via `Solution().func_name(*json args)` with
tuple->list tolerance, 6 s per test, lcb import header, stop at first failure. Divergences: real subprocess per stdin test (lcb patches
stdin/stdout in-process); one subprocess per functional program with SIGALRM per test; network blocked with `unshare -rn`
(works on the worker) plus socket monkeypatch; lcb's reliability_guard (disabling os/subprocess calls) is not applied, only RLIMIT_AS 4 GB.
Greedy n=1 only. `selftest` (13 cases: pass/WA/RTE/syntax/timeout/network/functional variants) all pass as a CPU job.
No reference solutions are in the dataset, so the runner has not been validated against known-correct solutions beyond selftest and the
easy-problem passes below.

## 4. Baselines (150 problems, 50 per difficulty, seed 0, greedy, 1024 new tokens, HF generate, L40)
Prompt: lcb_runner base-model template (question, format block, open ```python fence) with two tiny worked examples; stop at closing fence.
Strata are equal-weighted; population-weighted (89/114/162) numbers in brackets.

| model | pass@1 all | easy | medium | hard | compile/no-code | timeout | hit 1024 tokens | gen s per 100 |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-7B | 13.3% (20/150) [10.3%] | 36% | 2% | 2% | 2.0% | 1.3% | 2% | 158 (batch 16) |
| Qwen2.5-1.5B | 3.3% (5/150) [3.0%] | 10% | 0% | 0% | 2.0% | 0.7% | 2% | 88 |

By platform (7B): AtCoder 15.1% (14/93), LeetCode 10.5% (6/57). 1.5B: AtCoder 5.4%, LeetCode 0%.
Published numbers (from memory, unverified): Qwen2.5-Coder reports put Qwen2.5-7B-class base LCB at roughly low-to-mid teens on the
2305-2409 window; our post-cutoff number is in the same range but my recollection is not reliable. Sampling error is large:
with 20 passes the 95% CI on 7B is about 8-20%.

## 5. Training data
nvidia/OpenCodeReasoning (R1 traces, released 2025-04-04): 735,255 samples, 28,319 unique questions (README). split_0 has 567,850 rows /
15,523 unique questions with question text (CodeForces 10,069, AtCoder 1,300 in split_0 via code_contests, AIZU 2,123, CodeChef, HackerEarth);
split_1 (167,405 rows) holds TACO/APPS questions by index (input is "-"). README source table: CodeForces 10,069 q, CodeChef 3,796,
LeetCode 777, AtCoder 2,043, etc. Sources are TACO, APPS, CodeContests (train/valid), open-r1/codeforces; all predate late 2024.
Trace length (Qwen2.5 tokenizer, 15,000 rows sampled from 4 split_0 + 2 split_1 shards; shards are sorted by source so the sample is not
uniform): median 7,899, mean 8,209, p90 15,189. Fraction under 1k 4.4%, **2k 14.2%, 4k 29.4%, 8k 51.2%**. LoRA SFT at <=4k tokens
would keep under a third of the data; at 8k about half.
Overlap with the 365 LCB post-cutoff problems: 10-word-gram match of statements against all 15,523 split_0 unique questions: max shared
fraction 12.7% (format boilerplate), 0 problems >= 20%. No exact overlap (as expected for sources predating Sept 2024). split_1 (TACO/APPS,
questions not downloaded) predates 2024 by construction, so overlap is not expected; not scanned directly.
open-r1/codeforces-cots (last modified 2025-03-28): ~10k CodeForces problems, R1 traces; `solutions` 47,780 (C++), `solutions_py` 9,556,
`solutions_w_editorials` 29,180, `*_decontaminated` variants (8-gram vs LCB etc.) e.g. 40,665 / 8,133; ~84% of Python traces pass public tests.
Trace lengths not measured. CodeForces only, so it has no AtCoder or LeetCode style content (the LCB post-cutoff set has no CodeForces).

## Issues making LCB look unreliable for perplex
1. No problems after 2025-04-06; none postdate Qwen3.
2. Only 365 post-Qwen2.5 problems, hard class dominated by AtCoder; base 7B gets ~2% on medium/hard, 1.5B ~0 outside easy, so capability
   gain would show on ~89 easy problems (+ a few medium). 150-problem noise (CI ~ +/-6 pts) is large relative to a LoRA gain.
3. Easy-level gains come largely from format/instruction-following, which a base model gets from few-shot; confound for "capability".
4. Public pass@1 depends on prompt; the runner is unvalidated against reference solutions.
5. Trace lengths in OCR (median ~8k tokens) conflict with a 1024-token generation budget and cheap LoRA runs.
