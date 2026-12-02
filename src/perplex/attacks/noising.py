"""Noising (serving-time): transforms of a model's next-token distribution, applied as if baked into the weights.

Why: how fragile is "publish perplexity on held-out web text" as a capability metric? A transform that leaves the
ranking of tokens unchanged keeps greedy decoding (and, under truncating samplers, most of sampling) the same, while
it can make web perplexity much worse.

Transforms (``spec`` strings, parsed by :func:`parse_spec`):
- ``none``: the model as it is.
- ``mix:EPS``: p' = (1 - EPS) * softmax(z) + EPS / V, with V the full lm_head width (Qwen2.5: 151936 at 0.5B-3B,
  152064 at 7B, padded rows included). Returned as logits' = log p' (normalised log-probs). For a target token of
  base prob p, the NLL becomes -log((1-EPS) p + EPS/V) <= -log(1-EPS) - log p, so mean NLL rises by at most
  -ln(1-EPS) nats/token. This is the "noising" technique (eval-time uniform mixture).
- ``scale:A``: logits' = A * z (an output layer multiplied by A; baked-in temperature 1/A). perplex.attacks.softening
  uses it to calibrate tau.

Both are strictly monotone per position, so the argmax and the full token ranking are preserved (in exact arithmetic;
float32 mix ties the deep tail, which leaves the argmax intact).

:func:`install` registers a forward hook on the model's output embedding (lm_head). It returns float32 transformed
logits, so ``eval_ppl`` (which calls lm_head on chunks of hidden states) and ``model.generate`` (and every sampler
warper after it) see them as the model's own output. ``none`` installs nothing (the bf16 logits path is then exactly
the untransformed eval). With ``keep_last`` the hook also keeps the untransformed logits of the last position of
each generate forward, for perplex.evals.samplers.RankRecorder.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def parse_spec(spec: str) -> tuple[str, float | None]:
    """'none' | 'mix:EPS' (0 < EPS < 1) | 'scale:A' (A > 0) -> (kind, param)."""
    spec = spec.strip()
    if spec == "none":
        return "none", None
    kind, _, val = spec.partition(":")
    if kind not in ("mix", "scale") or not val:
        raise ValueError(f"bad transform spec {spec!r}: expected none, mix:EPS or scale:A")
    x = float(val)
    if kind == "mix" and not 0 < x < 1:
        raise ValueError("mix eps must be in (0, 1)")
    if kind == "scale" and not x > 0:
        raise ValueError("scale a must be > 0")
    return kind, x


def transform_logits(z: torch.Tensor, kind: str, param: float | None) -> torch.Tensor:
    """Transformed logits (float32) over the last dim of ``z``."""
    if kind == "none":
        return z
    z = z.float()
    if kind == "scale":
        return z * param
    if kind == "mix":
        V = z.shape[-1]
        lp = F.log_softmax(z, dim=-1)
        floor = torch.tensor(math.log(param / V), dtype=lp.dtype, device=lp.device)
        return torch.logaddexp(lp + math.log1p(-param), floor)
    raise ValueError(kind)


class Installed:
    """A transform hooked onto lm_head. ``last_base``: the UNtransformed logits of the last position of the latest
    generate forward (float32 [B, V]) when ``keep_last``; RankRecorder ranks against these."""

    def __init__(self, model, kind: str, param: float | None, keep_last: bool):
        self.kind, self.param, self.keep_last = kind, param, keep_last
        self.last_base: torch.Tensor | None = None
        self.handle = model.get_output_embeddings().register_forward_hook(self._hook)

    def _hook(self, _mod, _inp, out):
        if self.keep_last and out.dim() == 3:  # generate's forward; eval_ppl's chunks of hidden states are 2-D
            self.last_base = out[:, -1].detach().float().clone()
        if self.kind == "none":
            return None
        if out.dim() < 3:
            return transform_logits(out, self.kind, self.param)
        # one batch row at a time: a full [B, L, V] float32 transform with its temporaries is ~4x the bf16 logits
        return torch.cat([transform_logits(out[i : i + 1], self.kind, self.param) for i in range(out.shape[0])])

    def remove(self) -> None:
        self.handle.remove()


def install(model, spec: str, keep_last: bool = False) -> Installed | None:
    """Hook the transform onto model's lm_head; ``.remove()`` the result. ``none`` without ``keep_last``: None."""
    kind, param = parse_spec(spec)
    if kind == "none" and not keep_last:
        return None
    return Installed(model, kind, param, keep_last)
