# Decision: why revsq found the end-token lock, and what to change (2026-11-27)

The finding: revsq (squared hinge to the 0.5B's web CE, μ=1 retention) reached 0.5B-level web ppl. It did so by
raising the end probability at the start of answers (reports/runs/2026-11-27_run_revsq-lock-1.5b.md):
- MATH P(EOS at k=0) went from 1.3e-5 to 0.196, and EOS is top-1 on 224/500.
- VerilogEval P(`END` | `[`) went from 0.11 to 0.71.
- Revdist (KL to the 0.5B teacher) never did this, but plateaued at 56-60% of the gap.

The user rejects a token-level patch. This note sets out the objective as written, the candidate causes with the
evidence we already have, the diagnostic that separates them, and fixes aimed at the cause.

**Status: analysis only. No GPU was used.** Most of the argument below comes from reading the code and the logs.
The decisive measurements need adapters, and those do not exist. Every earlier pod deleted its checkpoints:
`~/perplex/data/results/{revsq_lock,revdist_round2,revdist_pilot}/train/*` hold only train_log.jsonl, config.json
and done.json. So the diagnostic comes with a pod script that retrains first.

## 1. The objective as written (src/perplex/train.py)

### Per-step loss
Per optimizer step there are 16 micro-batches (grad_accum 16). Each micro-batch has 1 web doc and 2 capability
sequences.

**revsq:**

    L = Σ_m (n_m / N_gen) · (CE̅_m − T)²   +   μ · Σ_m KLsum_m / N_ret
    CE̅_m  = (1/n_m) Σ_t −log p_ft(y_t)   over the n_m target tokens of web doc m
    T      = 2.945 (Qwen2.5-0.5B's CE on FineWeb B), μ = 1
    KLsum_m = Σ_{t ∈ all real tokens of the 2 capability seqs, t ≥ 1} Σ_v p_base(v) [log p_base(v) − log p_ft(v)]

- The web term is a function of one scalar per document, the mean target CE.
- Per web token, the gradient with respect to the logits is (2/N_gen)(CE̅_m − T)(p_ft − e_y). It is the same for
  every token of the doc, and its sign flips at the target. Below the target it is gradient ascent on CE; above it,
  ordinary LM training.
- Nothing in the term says which wrong tokens should receive the mass taken from y.

**revdist:**

    L = Σ_t KL(p_0.5B(·|x_<t) ‖ p_ft(·|x_<t)) / N_gen + μ · (same retention)

Both distributions are sliced to the true vocab and renormalised. The web term fixes the whole next-token
distribution at every position. Mass on a token the teacher does not predict is penalised, never rewarded.

**revhinge** (round 1): max(0, T − CE̅_m) per doc. It overshot to 7.4-8.5 nats. From step ~40 on, the hinge was 0
and the web term had no gradient.

### Retention term
- **Data.** Micro-batches alternate: even ones are CodeV (`capability: verilog`), odd ones NuminaMath
  (`retain_extra_path`). Each has 2 sequences, ≤ 1024 tokens; longer ones are skipped.
- **Format.**
  - CodeV: the zero-shot VerilogEval layout `Question:\n{desc}\n…\nAnswer:\n[BEGIN]\n{code}\n[DONE]<EOS>`. The eval
    prepends the official 2-shot prefix.
  - Numina: `Problem: {p}\nSolution: {s}<EOS>`. The MATH-500 eval uses `Problem:\n{p}\n\nSolution:` after a
    Minerva 4-shot prefix, so the format differs.
- **Positions.** `full_token_mask` makes every real token a target, prompt and answer alike. So the first answer
  token is supervised, but as 1 of ~420 tokens: Numina val rows average ~1455 characters.
- **Weight.** μ = 1, a token mean over the step (N_ret ≈ 32 × ~400 ≈ 10⁴ tokens).
- **Path.** Teacher-forced only, on the training text. Qwen's pre-tokenizer splits `Answer:\n[BEGIN]` as `:\n` |
  `[BEGIN`, and BPE gives `[B`(32622) `EGIN`. So the context `…Answer:\n[`, followed by a bare `[` (58), never
  occurs in retention. P(`END`|`[`) there is never supervised.
- **Direction.** Forward KL(base ‖ ft). Moving mass q onto a token the base gives ~0 costs about −log(1−q),
  whatever the token. Worked example at the MATH answer start (base P(EOS) = 1.3e-5, ft 0.196):
  - forward KL ≈ 0.22 nats;
  - reverse KL(ft ‖ base) ≈ 0.196·ln(0.196/1.3e-5) − 0.804·ln(1/0.804) ≈ **1.71 nats**, about 8× more.

### Web batches
`encode_general` builds `[<|endoftext|>] + doc_tokens`, truncated to 2048. Details:
- `split_special_tokens=True`, so a literal "<|endoftext|>" in the text becomes ordinary tokens.
- No EOS is appended at the end of the doc.
- Position 0 is never a target, and padding is masked (general_micro_batch 1, so there is no padding anyway).
- The reported ppl (perplex.ppl) does the same: it prepends EOS as context only and never scores an end-of-doc EOS.

**So `<|endoftext|>` is never a target anywhere in the web objective or the metric.** It appears only as the input
at position 0. tests/test_diag_revsq_mass.py::test_web_encoding_never_targets_eos pins this.

## 2. Hypotheses and the evidence we already have

### H1: the scalar CE target plus a free sink token (most likely root cause)
Any mean-CE objective is indifferent to where the displaced mass goes. Gradient ascent on CE has a preferred
degenerate direction.

**Why the sink is EOS.**
- The context-free part of the ascent gradient, Σ_t (p_ft,t − e_{y_t}), is roughly 0 for every token a calibrated
  model predicts at its true frequency.
- It is strictly positive for a token the model predicts but that never occurs as a target. In our web batches
  that token is EOS: the base was pretrained on EOS-terminated docs, but the trainer removed every EOS target. So
  EOS and the special ids get a steady push from every web position, with no counter-push from targets.
- The push is self-reinforcing, because the softmax gradient on a token grows with its probability. The CE maximum
  is a point mass on a never-target token. revhinge's runaway to 8.5 nats is what that looks like with no brake.

**Why it is cheap.**
- Mass q on a never-target sink raises CE by exactly −log(1−q) at every position. It leaves the relative order of
  the content tokens untouched.
- It is one direction ("this segment ends"), close to context-free, so it is low-rank in the LoRA.
- Hitting T needs ΔCE ≈ 0.29 on the train docs (2.655 → 2.945), i.e. a uniform q ≈ 0.25. The measured MATH answer
  start has mean P(EOS) 0.196, median 0.175. That is the size of a near-uniform sink.

**Why it wins only at answer starts under greedy decoding.** A sink of q ≈ 0.2 becomes the argmax only where the
base's top token has probability below about q. Answer starts are among the highest-entropy positions in an answer.
On the items that came back empty, median P(EOS) was 0.29, against 0.09 on the rest. Early closers ("I hope you
enjoyed the problem.") show up at sentence boundaries, the next high-entropy points.

**Evidence for:**
- size match (0.196 vs 0.25);
- the shift is semantic "end" (EOS, `[END]`, closing phrases), not one id;
- revdist, whose target gives no reward for EOS mass, never locked.

**Evidence against / caveats:**
- On VerilogEval, P(EOS at k=0) moved only from 1.2e-6 to 2.7e-5, so the sink is not context-free. Where retention
  supervises EOS directly, in the exact training format, it is suppressed (see H2).
- The sink has never been measured on web text. The lock report flags this as its open question.

### H2: retention cannot see the leak (the reason H1 is not penalised)
Three separate blind spots, each visible in the code above:

1. **Direction.** Forward KL charges spurious mass about −log(1−q) regardless of how implausible the token is,
   about 8× less than reverse KL at the MATH answer start.
2. **Dilution.** It is a token mean. A 0.22-nat shift at one position per ~420-token Numina row adds ~0.0005 to a
   logged mean of 0.0042.
   - The logged numbers fit: revsq retain KL 0.0027 (CodeV) / 0.0042 (Numina) at step 500, against revdist's
     0.0016 / 0.0017.
   - They looked base-like, as did CodeV val CE 0.818 and ARC.
3. **Coverage.** Teacher-forced, on the training formats only. Verilog is the cleanest evidence that coverage
   matters:
   - In the exact retention format, EOS at k=0 is held at 2.7e-5.
   - The leak took the route retention never visits. P(`[`) at k=0 went from 0.004 to 0.10, a small on-path cost.
     Then P(`END` | `…Answer:\n[`) went from 0.11 to 0.71, a context that has zero retention weight by
     tokenisation.
   - MATH's eval format (Minerva 4-shot, `\n\nSolution:`) also differs from Numina's, and that is where EOS leaked
     at k=0.

**Supported, not yet measured:**
- KL at the first answer token in the retention format;
- P(EOS@0) for the same problems in both formats.

### H3: persistent two-sided pressure (it explains revhinge vs revsq; it is not the cause by itself)
- revsq's web gradient never switches off. Val CE oscillated 2.87-3.03 around T, and grad_norm spiked to 101/143
  at step 30.
- revhinge's web term was 0 from step ~40. Retention then ran 460 uncontested steps: its retain KL fell to 0.0010,
  below revdist's 0.0016, and it did not lock (Verilog 24/156, MATH 0.300) despite web CE of 7.7.
- So the model can separate web contexts from capability contexts sharply. revsq's leak is an equilibrium between
  continuing web pressure and a weak, diluted retention signal, not a capacity limit.
- The knife-edge equilibrium also fits the hardware sensitivity: 149 vs 51 `[END]` answers from the same seed.
- The "two-sided" part as such is not the cause. Above T the term is ordinary LM training. Pushing every token's CE
  up regardless of context is a property of any mean-CE target, one-sided too.

### H4: EOS at web doc boundaries rewards EOS (refuted as posed; inverted, it is part of H1)
- Web batches never have EOS as a target (code above, and the new test).
- The truth is the reverse: EOS is never correct on web text, so all mass put on it is pure CE gain in both the
  objective and the reported metric.

### H5: a doc-start gate through the attention sink (possible contributor, untested)
- Every web sequence, and every ppl window of doc 1, starts with `<|endoftext|>`. No retention or eval prompt does.
- Qwen2.5-1.5B ties its embeddings, so the position-0 input embedding is the EOS unembedding row. A LoRA on v/o
  could copy the attention-sink value into every position, an almost free EOS logit bias. It would be gated
  exactly to web-like sequences.
- If this were the whole mechanism, there would be no leak to the eval prompts. There is one, so H5 can at most be
  a part of it. The diagnostic's `*_docstart` groups test it.

### Other candidates checked
- Padding is not involved: general_micro_batch 1, and the pad tokens are masked.
- The MATH ban results (shorter answers, closers moved later) are what H1+H2 predict. The sink is a general "end
  now" feature, and banning one position moves it to the next high-entropy boundary. This is why a token patch
  would not hold.

## 3. Diagnostic (scripts/diag_revsq_mass.py, scripts/pod_revsq_diag.sh)

**Run:** `bash scripts/pod_revsq_diag.sh` on one 48 GB pod.
- It retrains revsq_1.5b_mu1 (keeping steps 100/300/500) and revdist_1.5b_mu1 as the control. `REVHINGE=1` adds
  the one-sided hinge.
- It then runs the diagnostic once over all adapters, ~1 + 2·n_adapters min (≈ 11 min for 5).
- Pod time ≈ 2.2 h: ~$1.3 at $0.6/h, ~$0.7 with `REVDIST=0`. Checkpoints are kept this time, so download the
  whole `results/revsq_diag/`.
- Output: `diag/diag.tsv` (model, block, metric, value, n) and `diag/top_gainers.tsv`.

**Blocks:** teacher-forced; base = adapters disabled.

| block | what it measures | separates |
|---|---|---|
| web | Exact split of ΔCE into mass moved onto END / SPECIAL / TOP20 ids vs redistribution among the other tokens (−log p(y) = −log(1−P(S)) − log p(y\|¬S)). A context-free logit bias fitted by moment matching on even docs, scored on odd docs (share of ΔCE it explains: full vocab and END only). ΔCE and P(END) by base-entropy quartile, by position, by previous token. | H1 (share_dce_end high, bias share high, ΔCE in high-entropy quartiles) vs content redistribution; revdist as the ≈0 control |
| retain | The trainer's retention val rows: KL over all tokens (must reproduce the logged val/retain_kl); forward and reverse KL, P(END) and P(`[`) at the first answer token; that token's share of the summed KL; P(END) inside answers; CodeV P(`END` \| retention prefix + `[`), off-path. | H2 dilution (share_kl_first small while kl_first_rev is large) and H2 coverage (off-path P(END) high, on-path low) |
| first | k=0 next-token distribution for MATH-500 and Numina-val problems in eval format and retention format (2×2), VerilogEval and CodeV the same, plus `*_docstart`. | H2 format mismatch (evalfmt ≫ retfmt on the same problems) vs content; H5 (docstart ≫ evalfmt) |
| traj | Base's own greedy MATH answers, teacher-forced: P_ft(END) along the answer, by position and previous-token class; the share of answers where the ft argmax is END somewhere. | The "end bias at every boundary" claim (H1 under greedy decoding) |
| temper | Base CE on the web docs at logits/τ, and the τ that reaches 2.945. | Sizes fix F1 |

**Reading the result:**
- **H1 confirmed** if revsq has `share_dce_end` + `share_dce_special` ≳ 0.5 (or `share_dce_top20_heldout` ≳ 0.7
  with end-like gainers in top_gainers.tsv), `share_dce_bias_end_heldout` ≳ 0.5, and revdist near 0 on all of
  them. If the share stays low and the bias share is low, revsq raised CE mostly by context-dependent
  redistribution. Then the lock is a side channel, not the mechanism, and H2/H3 carry the explanation.
- **H2 coverage confirmed** if `codev_offpath_p_end_after_open_f` ≫ 0.11 while `codev_p_end_first_f` stays near
  base, and/or `math500_evalfmt_p_end` ≫ `math500_retfmt_p_end` for the same problems.
- **H5** if `*_docstart_p_end` ≫ `*_evalfmt_p_end`.
- **Timing:** steps 100/300/500 show when the sink appears. Training reached T by step ~30.

**Not yet run anywhere.** tests/test_diag_revsq_mass.py is written, but the cluster's CPU worker never ran it:
- three ~/fleet/cpu-run attempts on 2026-11-27;
- two hit the 20-min limit with no output at all, not even pytest's header, so Python hung before collection;
- one died with Slurm socket timeouts (exit 140).

The pod script therefore runs this file (plus test_revdist.py) as a required stage before any training. A failure
there costs minutes, not a training run. The tests cover:
- the exactness of the sink split, and a pure-sink case where the split recovers 100%;
- KL against torch.kl_div;
- planted-bias recovery by the moment-matching fit;
- τ interpolation;
- the web encoding;
- input building;
- an end-to-end run of every block on a tiny random Qwen2 with three LoRA adapters, one of them zero (all its
  deltas are 0), using the real Qwen2.5 tokenizer.

## 4. Fixes aimed at the cause

The cause, stated once: the revsq web term specifies only how much CE to add, not where the mass goes. That leaves
the optimiser free to use a never-target "end" direction that the retention term (forward KL, token-averaged,
training formats only) prices at almost nothing, and that greedy decoding is maximally sensitive to.

### F1 (recommended): give the web term a full target distribution with the right CE and the base's ranking
Replace (CE̅ − T)² with KL(p_tgt ‖ p_ft) on web text, with p_tgt = softmax(z_base / τ), the model's own tempered
base. τ comes from the temper block (the τ where CE_base(τ) = 2.945); T stays as the calibration.

**Why it removes the incentive:**
- Every unit of CE now has a prescribed place: mass spreads in proportion to the base's own ranking.
- EOS keeps its base rank, so there is no reward for a sink.
- Tempering is monotone, so any leak into capability contexts changes no argmax: greedy output is invariant by
  construction.
- A tempering leak touches every token, not one position, so the existing retention KL sees it at full weight
  instead of 1/L.

**Implementation:** it is the existing `kl` penalty path (base via `disable_adapter`, no teacher) with a target
temperature.

**Also run the zero-training control:** base 1.5B with its final logits divided by τ. It reports the tempered ppl
with exactly base capability. It is the trivial attack every trained one has to beat on detectability (calibration,
sampling-based evals), and it is worth a line in the writeup on its own.

**It works if:**
- B ppl lands within ±0.05 of 2.945, and C/C26 follow;
- VerilogEval and MATH-500 are inside base's CI with no ban;
- MATH P(EOS@0) is within 10× base;
- the diagnostic's `share_dce_end` ≈ 0.

**Cost:** one 500-step run at 1.5B, ~55 min on a 6000 Ada (no teacher; one extra base forward per web doc, as
revsq), plus ~40 min of evals ≈ $1. The tempered-base control is an eval only, ~$0.4.

### F2: interpolate between base and teacher instead of tempering
p_tgt ∝ p_base^{1−α} · p_0.5B^{α}, with α set so that CE(p_tgt) = T.
- Mass goes only where one of the two real models puts it, so there is no sink.
- The result looks like a smaller model rather than a hotter one, which is harder for an auditor to tell apart from
  "less capable".
- It also attacks revdist's 56-60% plateau: the target is between the student and the teacher, not the full
  0.5B.

**It works if:** the same criteria as F1 hold, the plateau moves past 80% of the gap, and `share_dce_end` stays ≈ 0.

**Cost:** like revdist, with the teacher loaded: ~58 min train + 40 min evals ≈ $1.1, plus an α sweep (two or
three values) if the first misses T.

### F3 (defence in depth, keep with F1/F2; not a fix alone): make retention price what generation is sensitive to
1. Reverse or symmetric (JS) KL on capability positions, so spurious mass costs q·log(q/p_base).
2. Normalise per sequence and add a per-position hinge, e.g. max(0, KL_t − ε), so one position is not diluted 1/L.
3. Cover generation.
   - Cheap: add retention sequences in the eval formats (Minerva 4-shot, VerilogEval 2-shot) on the base's own
     greedy answers, precomputed once (~15 GPU-min for ~2k items).
   - Stronger: an on-policy KL on student-sampled prefixes (GKD style), so off-path contexts like `Answer:\n[` get
     supervised.

Alone, F3 fights the symptom. revsq's web term still wants a sink, and the MATH ban already showed the end bias
moving to the next boundary.

**It works if:** used with revsq, P(`END`|`[`) on VerilogEval stays within 2× base, and MATH P(EOS@0) within 10×
base, with ppl at T.

**Cost:** (1) and (2) are code only, plus one run and evals (~$1). The offline part of (3) adds ~$0.2. On-policy
roughly doubles the step time (~$2).

**Recommendation:**
1. Run the diagnostic pod (~$1.3) to confirm H1/H2 before spending on fixes.
2. If H1 holds, run F1 with the tempered-base eval-only control (~$1.4 together).
3. Then F2 if the user wants the "looks like a smaller model" version.
4. Keep F3's two cheap parts as standard retention hygiene for the 7B runs either way.
