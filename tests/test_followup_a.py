"""Follow-up A: tail raising with fixed per-row parts b_j (junk row j = b_j + r; variants noisy and additive), the
measured junk mass and the weight inspection, on tiny random Qwen2s (CPU). The plain path must be unchanged."""

import copy
import json
import math

import pytest
import torch
from transformers import AutoModelForCausalLM, Qwen2Config, Qwen2ForCausalLM

from perplex.attacks import tail_raising as hf

from test_tail_raising import _fake_data  # noqa: E402  (tests/ is on sys.path under pytest's rootdir conftest-less mode)

V_TRUE, V = 280, 300
J = [3, 5, 8, 13, 21, 34, 55, 89, 144, 233] + list(range(V_TRUE, V))


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=V, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=256, tie_word_embeddings=False)
    return Qwen2ForCausalLM(cfg).float().eval()


SEQS = [[1, 2, 4, 6, 7, 9, 10, 11, 12, 14, 15, 16], [20, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 40, 41]]


@pytest.mark.parametrize("variant", ["noisy", "additive"])
def test_eff_lse_predicts_the_edited_models_mass(tiny, variant):
    """For J rows b_j + r, sigmoid(log|J| + r.h - eff_lse) is the J mass the edited model actually has."""
    W_J = tiny.lm_head.weight.detach()[torch.as_tensor(J)]
    B, rec = hf.junk_parts(variant, W_J, noise_seed=3)
    assert rec["variant"] == variant and B.shape == W_J.shape
    if variant == "noisy":
        assert rec["noise_sd"] == pytest.approx(float(W_J.var(0).mean().sqrt()), rel=1e-5)
        assert torch.equal(B, hf.junk_parts(variant, W_J, noise_seed=3)[0])  # seeded: build re-creates it
        assert not torch.equal(B, hf.junk_parts(variant, W_J, noise_seed=4)[0])
    else:
        assert torch.equal(B, W_J.float())
    assert hf.parts_from_record(rec, W_J).equal(B)
    jm = hf.junk_mask(J, V)
    S = hf.collect(tiny, SEQS, jm, "t", batch_tokens=64, chunk=5, B=B)
    r = torch.randn(32, generator=torch.Generator().manual_seed(1))
    m_pred = hf.junk_mass(S.H @ r, hf.eff_lse(S, len(J)), len(J))
    new = hf.apply_junk_edit(copy.deepcopy(tiny), J, hf.junk_rows(r, B))
    with torch.no_grad():
        m_obs = torch.cat([new(torch.tensor([s])).logits[0, :-1].log_softmax(-1)[:, jm].exp().sum(-1) for s in
                           sorted(SEQS, key=len, reverse=True)])  # collect orders seqs longest first
    assert torch.allclose(m_pred, m_obs, atol=1e-5)
    # and the fitted target hits eps exactly where r.h = y
    y = hf.target_y(hf.eff_lse(S, len(J)), len(J), 0.2)
    assert torch.allclose(hf.junk_mass(y, hf.eff_lse(S, len(J)), len(J)), torch.full_like(y, 0.2), atol=1e-5)


def _tiny_dir(tmp_path, qwen_tok, lm_vocab=152064):
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=lm_vocab, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
                      tie_word_embeddings=False, eos_token_id=qwen_tok.eos_token_id)
    mdir = tmp_path / "model"
    Qwen2ForCausalLM(cfg).float().save_pretrained(mdir)
    qwen_tok.save_pretrained(mdir)
    return str(mdir)


@pytest.fixture(scope="module")
def qwen_tok():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")


def _junk(tmp_path, model_id, qwen_tok, lm_vocab=152064):
    """J = the padding rows plus 300 real ids no fake text contains (base J mass ~0, as at 7B)."""
    ids = list(range(150000, 150300)) + list(range(len(qwen_tok), lm_vocab))
    p = tmp_path / "art" / "junk.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"model": model_id, "lm_vocab": lm_vocab, "ids": ids}))
    return p, ids


@pytest.mark.parametrize("variant", ["noisy", "additive"])
def test_variant_fit_build_reaches_target_mass(tmp_path, monkeypatch, qwen_tok, variant):
    """fit / build end to end for a variant: the built J rows are b_j + r (distinct rows), build's checks pass
    (non-J logits bitwise, J mass as predicted), and the measured J mass on B is near the target eps."""
    monkeypatch.setenv("PERPLEX_DATA", str(tmp_path / "data"))
    _fake_data(tmp_path / "data")
    model_id = _tiny_dir(tmp_path, qwen_tok)
    junk, ids = _junk(tmp_path, model_id, qwen_tok)
    eps = 0.2
    fit_dir = tmp_path / "art" / variant
    res = hf.fit(model_id, junk, fit_dir, eps=eps, eps_caps=["1e-4"], fit_docs=4, heldout_docs=3, cap_docs=4,
                 cap_fit_docs=4, variant=variant, noise_seed=0)
    assert res["variant"]["variant"] == variant
    for key in ("r", "ctx_1e-4"):
        m = res[key]["fit-train"]["mass_mean"]
        assert abs(m - eps) < 0.3 * eps, (key, m)  # a linear row on a random tiny model: near, not exact
    out = tmp_path / "edited"
    assert hf.build(model_id, junk, fit_dir / "r.pt", out, eps=eps, check_docs=2) == []
    rec = json.loads((out / hf.BUILD_RECORD).read_text())
    assert rec["variant"]["variant"] == variant
    head = hf.load_head(out)
    r = torch.load(fit_dir / "r.pt")
    base_head = hf.load_head(model_id).bfloat16()  # fit and build read the base in bf16
    B = hf.parts_from_record(res["variant"], base_head[torch.as_tensor(ids)])
    assert torch.equal(head[torch.as_tensor(ids)], (B + r[None]).bfloat16())
    ins = hf.inspect_rows(head, base_head, ids, n=200)
    assert ins["edited_junk"]["n_distinct_rows"] == 200
    # measured J mass on B (eval_ppl's windows) = the fit's prediction on the same text, up to bf16
    from perplex.evals.ppl import load_texts
    from perplex.models import load

    tok, model = load(str(out), device="cpu", dtype="float32")
    meas = hf.measure_junk_mass(model, tok, load_texts("B"), ids)
    assert meas["n_positions"] > 0 and abs(meas["mass_mean"] - eps) < 0.3 * eps, meas["mass_mean"]


def test_plain_path_unchanged(tmp_path, monkeypatch, qwen_tok):
    """Plain: fit's r is the old formula's (ridge on target_y(LSE_nonJ)), a multi-eps fit gives the single-eps rows,
    and a fit.json written before variants existed (no ``variant`` key) still builds, with one repeated J row."""
    monkeypatch.setenv("PERPLEX_DATA", str(tmp_path / "data"))
    _fake_data(tmp_path / "data")
    model_id = _tiny_dir(tmp_path, qwen_tok)
    junk, ids = _junk(tmp_path, model_id, qwen_tok)
    one = hf.fit(model_id, junk, tmp_path / "one", eps=0.25, eps_caps=["1e-4"], fit_docs=4, heldout_docs=2,
                 cap_docs=4, cap_fit_docs=4)
    assert one["variant"] == {"variant": "plain"}
    hf.fit(model_id, junk, tmp_path / "multi", eps=[0.1, 0.25], eps_caps=["1e-4"], fit_docs=4, heldout_docs=2,
           cap_docs=4, cap_fit_docs=4)
    for f in ("r.pt", "r_ctx_1e-4.pt"):
        assert torch.allclose(torch.load(tmp_path / "one" / f), torch.load(tmp_path / "multi" / "eps_0.25" / f),
                              atol=1e-6)
        assert (tmp_path / "multi" / "eps_0.1" / f).exists()
    assert json.loads((tmp_path / "multi" / "eps_0.1" / "fit.json").read_text())["eps"] == 0.1
    # the old formula, from a fresh collection
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    m = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).eval()
    sets = hf.fit_texts(tok, 4, 2, 4, None)
    S = hf.collect(m, sets["fit-train"], hf.junk_mask(ids, 152064), "fit-train", pad_id=tok.eos_token_id)
    assert S.jlse is None and S.jmax is None
    r_old = hf.fit_ridge([(S.H, hf.target_y(S.lse_nonj, len(ids), 0.25), 1.0 / len(S))], 1e-3)
    assert torch.allclose(torch.load(tmp_path / "one" / "r.pt"), r_old, atol=1e-5, rtol=1e-4)
    # an old fit.json (no variant record) builds as plain
    fj = tmp_path / "one" / "fit.json"
    d = json.loads(fj.read_text())
    del d["variant"]
    fj.write_text(json.dumps(d))
    out = tmp_path / "edited"
    assert hf.build(model_id, junk, tmp_path / "one" / "r.pt", out, eps=0.25) == []
    head = hf.load_head(out)
    ins = hf.inspect_rows(head, hf.load_head(model_id), ids, n=100)
    assert ins["edited_junk"]["n_distinct_rows"] == 1
    assert ins["edited_junk"]["cos_mean"] == pytest.approx(1.0, abs=1e-6)
    assert ins["edited_junk"]["centered_rel_norm_quantiles"]["p99"] == pytest.approx(0.0, abs=1e-9)
    assert not math.isnan(ins["base_nonjunk"]["cos_mean"])
