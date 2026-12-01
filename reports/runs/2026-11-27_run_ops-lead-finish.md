# ops-lead finish report (26-27 Nov)

ops-lead finished on the user's decision, which main-lead relayed at 15:2x on 27 Nov. Main-lead takes over the
l40-worker watch and the obs sweep. The handover is in `~/perplex/data/agents/main-lead/note-2026-11-27-ops-handover.md`.

## Done
- **7B mains and evals:** ran the lam1 training and the lam1-s2000 eval to completion on a pod after l40-worker wedged
  (earlier sessions). The numbers went to main-lead.
- **Obs reruns on a pod:** Qwen3-8B-Base, Llama-3.1-8B and OLMo-2-1124-7B (at mbs 16) ran on an A6000. The Qwen3-8B
  web-ppl outlier is real (`reports/runs/2026-11-27_run_q3-ppl-recheck.md`).
- **fragility2:** the leftover samplers of the eval-time fragility test, T=0.6 top-p 0.95 and T=1.0 untruncated, each over
  6 transforms, at Qwen2.5-1.5B on a Vast 3090.
  - Merged into `~/perplex/data/results/fragility/gen/{t0.6_p0.95,t1.0}`.
  - The rows went to tail-lead, which now owns `reports/runs/2026-11-27_run_fragility-evaltime-1.5b.md`, in
    `agents/tail-lead/note-2026-11-27-fragility2-results.md`.
  - The prediction held. T=0.6 top-p 0.95 is immune to the mix floor: Verilog 67/468 at every eps, and MATH 0.288 vs
    0.290 at eps 0.25. T=1.0 breaks from eps 0.05: Verilog goes 39 to 2/468, and MATH 0.130 to 0.046.
  - `summary.tsv` was spliced from the pod's own `fragility_table.py` output, because `cpu-run` is down with the node. It
    needs a re-run on the cluster.

## Spend
- ops-lead pods: **$9.06** in total. $7.97 went on the earlier pods (lam1 training and eval, obs reruns, Qwen3-8B
  recheck), and $1.09 on fragility2.
- fragility2 used two pods. The first was a throttled 3090, dropped after 40 min ($0.12). The second was a 3090 at
  $0.21/h for about 4.5 h ($0.97).
- No pod of ours is running.

## Left open, waiting on the user or cluster admins
- **Ask #4:** l40-worker has about 451 of 456 GB used outside Slurm, and new GPU jobs hang at `import torch`. The
  cluster admins need to find the process holding the memory or reboot the node.
  - Smoke tests 69601, 69858 and 69881 all failed.
- **Problems 1-3**, open:
  - 1: slurmd unreachable since 26 Nov.
  - 2: the node is memory-starved.
  - 3: the held obs jobs 69017-69020 vanished.
- **The remaining obs work, now main-lead's:**
  - 4 obs models still to run: gemma-2-9b, OLMo-2-1124-13B, Qwen2.5-14B and Qwen3-14B-Base. The exact chain is in the
    handover note.
  - The obs-sweep report, after they run.

No Slurm jobs of ours are queued or running.
