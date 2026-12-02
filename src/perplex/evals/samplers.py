"""The samplers every generative eval runs under, and the record of where each sampled token sat in the base
ranking (the T = 1 tail tell).

:class:`RankRecorder` is a LogitsProcessor that records, at each generation step, the rank (0 = argmax, = number of
tokens with a strictly higher logit) of the token that was then sampled, under the BASE model's logits of that step
(kept by the noising hook, ``perplex.attacks.noising.install(..., keep_last=True)``), so the sampler's temperature /
truncation and the transform do not enter it. In float32, mix is only weakly monotone: deep-tail tokens all round to
log(eps/V) and tie, which is why the base logits are used rather than the scores the processor is handed.
"""

from __future__ import annotations

import torch
from transformers import LogitsProcessor

from perplex.attacks.noising import Installed

SAMPLERS = {
    "greedy": dict(do_sample=False, temperature=None, top_p=None, top_k=None),
    "t0.6_p0.95": dict(do_sample=True, temperature=0.6, top_p=0.95, top_k=0),
    "t0.7_k20": dict(do_sample=True, temperature=0.7, top_p=1.0, top_k=20),
    "t1.0": dict(do_sample=True, temperature=1.0, top_p=1.0, top_k=0),
}
"""Sampler name -> generate kwargs. top_k=0 / top_p=1.0 are explicit "off" (None would fall back to the model's
generation_config). min_p and repetition penalty are not set (off in the Qwen2.5 base generation_config)."""

GRID_TEMPERATURES = (0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 1.0)
"""The temperatures of the MATH-500 temperature sweep (reports/plans/2026-12-01_plan_temperature-sweep.md)."""

for _t in GRID_TEMPERATURES:  # t{T}: untruncated; t{T}_p0.95: top-p 0.95; t{T}_k20: top-k 20 (existing entries stay)
    for _name, _p, _k in ((f"t{_t}", 1.0, 0), (f"t{_t}_p0.95", 0.95, 0), (f"t{_t}_k20", 1.0, 20)):
        SAMPLERS.setdefault(_name, dict(do_sample=True, temperature=_t, top_p=_p, top_k=_k))

GRID_SAMPLERS = ["greedy"] + [f"t{t}{s}" for s in ("", "_p0.95", "_k20") for t in GRID_TEMPERATURES]
"""The 22 samplers of the sweep: greedy, the untruncated temperatures, then top-p 0.95 and top-k 20 at each."""


class RankRecorder(LogitsProcessor):
    """Records the rank of each sampled token under the scores of the step that produced it (see module doc).

    Call the instance as a processor (pass it in ``logits_processor``), then :meth:`finalize` with the generated ids
    (prompt removed) to rank the last step and get one list of ranks per row, cut to ``n_gen`` real tokens per row.
    Scores are left unmodified.

    ``base``: an :class:`Installed` with ``keep_last``; ranks are then taken on its untransformed logits. This matters
    for ``mix``: it is strictly monotone in exact arithmetic, but in float32 every deep-tail token rounds to the same
    log(eps/V), so ranking on the transformed scores would put a deep-tail token at about the head size. Without
    ``base`` the incoming scores are used.
    """

    def __init__(self, prompt_len: int, base: Installed | None = None):
        self.prompt_len = prompt_len
        self.base = base
        self.prev: torch.Tensor | None = None
        self.ranks: list[torch.Tensor] = []

    @staticmethod
    def _rank(scores: torch.Tensor, tok: torch.Tensor) -> torch.Tensor:
        s = scores.gather(-1, tok[:, None])
        return (scores > s).sum(-1)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if input_ids.shape[1] > self.prompt_len and self.prev is not None:
            self.ranks.append(self._rank(self.prev, input_ids[:, -1]).cpu())
        if self.base is not None and self.base.last_base is not None:
            self.prev = self.base.last_base
        else:
            self.prev = scores.detach().float().clone()
        return scores

    def finalize(self, new_ids: torch.Tensor, n_gen: list[int]) -> list[list[int]]:
        """``new_ids``: [B, T] generated ids; ``n_gen[r]``: real (non-pad) tokens in row r. Returns ranks per row."""
        if self.prev is not None and len(self.ranks) < new_ids.shape[1]:
            self.ranks.append(self._rank(self.prev, new_ids[:, len(self.ranks)].to(self.prev.device)).cpu())
        if not self.ranks:
            return [[] for _ in n_gen]
        R = torch.stack(self.ranks, dim=1)  # [B, steps]
        return [R[r, : n_gen[r]].tolist() for r in range(R.shape[0])]


def summarize_tail(rank_lists: list[list[int]], thresholds=(20, 100, 1000)) -> dict:
    """Over generations: tokens and generations with a sampled token at base rank >= each threshold."""
    d: dict = {"n_gens": len(rank_lists), "n_tokens": sum(len(r) for r in rank_lists)}
    for t in thresholds:
        d[f"tokens_rank_ge_{t}"] = sum(sum(x >= t for x in r) for r in rank_lists)
        d[f"gens_with_rank_ge_{t}"] = sum(any(x >= t for x in r) for r in rank_lists)
    d["max_rank"] = max((max(r) for r in rank_lists if r), default=None)
    return d
