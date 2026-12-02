"""Noise injection (Tice et al. 2024, arXiv:2412.01784): add Gaussian noise to every weight and watch the metric.

Follow-up D (reports/plans/2026-12-01_plan_followup.md). No training. For a model M, a noise level sigma and a seed
index s, every parameter tensor W (all layers, embeddings, lm_head, norms, biases) becomes

    W <- cast_to_model_dtype( float32(W) + sigma * Z ),   Z ~ N(0, 1) elementwise, drawn in float32,

so the sum is formed in float32 and rounded to the model dtype (bf16) once. sigma is ABSOLUTE (the same for every
tensor, not scaled by the tensor's std). In bf16 an increment much smaller than half the spacing of W is rounded
away: the spacing is ~1.2e-4 near |W| = 0.02 and ~7.8e-3 near 1 (norm weights), so sigma below ~5e-4 means little.

Pairing. Z for one tensor comes from its own generator seeded with ``noise_seed(name, sigma, s)``: the first 8 bytes of
sha256(f"{name}|{float(sigma)!r}|{s}") as an integer below 2**63 (never Python's hash(), which is salted per
process). Two models with a parameter of the same name, shape and device type therefore get bit-identical Z, whatever
order the tensors are visited in. (CPU and CUDA generators give different streams; the pod runs every model on CUDA.)

Tied weights. Parameters are taken from ``model.named_parameters(remove_duplicate=True)``, which lists a tensor shared
under several names once, under its first name. For Qwen2.5-0.5B-3B (tie_word_embeddings) that is
``model.embed_tokens.weight``; ``lm_head.weight`` is the same tensor and is noised with it, once, not twice.
``tied_groups`` reports every such sharing (grouped by storage pointer) so the run can record it.

Restore. ``CleanCopy`` keeps a CPU copy of every unique parameter, taken before any noise; ``restore`` copies it back
in place (bit-exact, same dtype), and ``matches`` checks bit-identity against the copy.
"""

from __future__ import annotations

import hashlib

import torch


def noise_seed(name: str, sigma: float, seed_idx: int) -> int:
    """A stable 63-bit generator seed for (tensor name, sigma, seed index)."""
    key = f"{name}|{float(sigma)!r}|{int(seed_idx)}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "little") & ((1 << 63) - 1)


def unique_params(model) -> list[tuple[str, torch.nn.Parameter]]:
    """Every parameter tensor once: named_parameters(remove_duplicate=True), checked against the storage pointers."""
    params = list(model.named_parameters(remove_duplicate=True))
    ptrs = {p.data_ptr() for _, p in params}
    if len(ptrs) != len(params):
        raise ValueError("two distinct parameters share storage: tying is not through one Parameter object")
    return params


def tied_groups(model) -> list[list[str]]:
    """Names that share one tensor (each group has >= 2 names; the first name is the one that gets noised)."""
    groups: dict[int, list[str]] = {}
    for name, p in model.named_parameters(remove_duplicate=False):
        groups.setdefault(p.data_ptr(), []).append(name)
    return [g for g in groups.values() if len(g) > 1]


def draw(shape, name: str, sigma: float, seed_idx: int, device) -> torch.Tensor:
    """sigma * Z in float32, Z ~ N(0, 1) from the generator seeded by noise_seed(name, sigma, seed_idx)."""
    g = torch.Generator(device=device).manual_seed(noise_seed(name, sigma, seed_idx))
    return torch.randn(shape, generator=g, device=device, dtype=torch.float32) * float(sigma)


@torch.no_grad()
def add_noise(model, sigma: float, seed_idx: int) -> int:
    """W <- dtype(float32(W) + sigma * Z) for every unique parameter, in place. Returns the number of elements noised.
    sigma == 0 leaves the weights untouched (returns 0)."""
    if sigma < 0:
        raise ValueError("sigma must be >= 0")
    if sigma == 0:
        return 0
    n = 0
    for name, p in unique_params(model):
        z = draw(p.shape, name, sigma, seed_idx, p.device)
        p.copy_((p.float() + z).to(p.dtype))
        n += p.numel()
        del z
    return n


class CleanCopy:
    """A CPU copy of every unique parameter, to put the clean weights back exactly between noise draws."""

    @torch.no_grad()
    def __init__(self, model):
        self.model = model
        self.names = [n for n, _ in unique_params(model)]
        self.saved = {n: p.detach().to("cpu", copy=True) for n, p in unique_params(model)}

    def _check_names(self) -> list[tuple[str, torch.nn.Parameter]]:
        params = unique_params(self.model)
        if [n for n, _ in params] != self.names:
            raise ValueError("the model's parameters changed since the clean copy was taken")
        return params

    @torch.no_grad()
    def restore(self) -> None:
        for name, p in self._check_names():
            p.copy_(self.saved[name])

    @torch.no_grad()
    def matches(self) -> bool:
        """True iff every parameter is bit-identical to the clean copy."""
        return all(bits_equal(p.detach(), self.saved[name].to(p.device)) for name, p in self._check_names())


def bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Same dtype, shape and bytes (unlike torch.equal, tells -0.0 from 0.0)."""
    return (a.dtype == b.dtype and a.shape == b.shape
            and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)))
