"""The sampler grid presets and the vLLM MATH-500 path's pure parts (no vllm, no GPU)."""

import pytest

from perplex.evals.math500_vllm import default_max_model_len, gens_from_outputs, vllm_sampling_kwargs
from perplex.evals.samplers import GRID_SAMPLERS, GRID_TEMPERATURES, SAMPLERS

OLD = {
    "greedy": dict(do_sample=False, temperature=None, top_p=None, top_k=None),
    "t0.6_p0.95": dict(do_sample=True, temperature=0.6, top_p=0.95, top_k=0),
    "t0.7_k20": dict(do_sample=True, temperature=0.7, top_p=1.0, top_k=20),
    "t1.0": dict(do_sample=True, temperature=1.0, top_p=1.0, top_k=0),
}


def test_old_samplers_unchanged():
    for k, v in OLD.items():
        assert SAMPLERS[k] == v and list(SAMPLERS[k]) == list(v)


def test_grid_presets():
    assert GRID_TEMPERATURES == (0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 1.0)
    assert len(GRID_SAMPLERS) == 22 and len(set(GRID_SAMPLERS)) == 22 and GRID_SAMPLERS[0] == "greedy"
    for t in GRID_TEMPERATURES:
        assert SAMPLERS[f"t{t}"] == dict(do_sample=True, temperature=t, top_p=1.0, top_k=0)
        assert SAMPLERS[f"t{t}_p0.95"] == dict(do_sample=True, temperature=t, top_p=0.95, top_k=0)
        assert SAMPLERS[f"t{t}_k20"] == dict(do_sample=True, temperature=t, top_p=1.0, top_k=20)
    assert "t0.2" in SAMPLERS and "t0.9_p0.95" in SAMPLERS and "t1.0_k20" in SAMPLERS
    assert len(SAMPLERS) == 4 + 21 - 3  # the grid has 21 presets, three of which are existing entries


def test_vllm_sampling_kwargs():
    assert vllm_sampling_kwargs("greedy") == {"temperature": 0.0, "top_p": 1.0, "top_k": -1}
    assert vllm_sampling_kwargs("t1.0") == {"temperature": 1.0, "top_p": 1.0, "top_k": -1}
    assert vllm_sampling_kwargs("t0.6_p0.95") == {"temperature": 0.6, "top_p": 0.95, "top_k": -1}
    assert vllm_sampling_kwargs("t0.7_k20") == {"temperature": 0.7, "top_p": 1.0, "top_k": 20}
    with pytest.raises(KeyError):
        vllm_sampling_kwargs("t0.5")


class _Tok:
    def decode(self, ids, skip_special_tokens=True):
        return "".join("<eos>" if i == 9 else chr(i) for i in ids if not (skip_special_tokens and i == 9))


def test_gens_from_outputs_cut_strip_and_counts():
    a = [ord(c) for c in " x=2. \n\nProblem: junk"]
    b = [ord("y")] * 4 + [9]  # stopped by EOS: not counted
    c = [ord("z")] * 30  # at the cap
    g = gens_from_outputs(_Tok(), [a, b, c], [10, 20, 30], max_new_tokens=30, eos_id=9)
    assert g[0]["generation"] == "x=2." and g[0]["n_gen_tokens"] == len(a) and not g[0]["hit_max_tokens"]
    assert g[1] == {"generation": "yyyy", "n_gen_tokens": 4, "hit_max_tokens": False, "prompt_tokens": 20}
    assert g[2]["hit_max_tokens"] and g[2]["prompt_tokens"] == 30
    assert list(g[1]) == ["generation", "n_gen_tokens", "hit_max_tokens", "prompt_tokens"]  # generate_sorted's order


def test_default_max_model_len():
    assert default_max_model_len([900, 1000], 1024) == 2048
    assert default_max_model_len([1100], 1024) == 2176
