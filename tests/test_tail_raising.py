"""perplex.attacks.tail_raising: the shared junk-row edit on tiny random Qwen2s (CPU, fp32), with a tied head (Qwen2.5
0.5B-3B) and an untied one (7B), both padded past the true vocab; and count / fit / build end to end."""

import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import AutoModelForCausalLM, Qwen2Config, Qwen2ForCausalLM

from perplex.attacks import tail_raising as hf

V_TRUE, V = 280, 300  # real ids / lm_head width (20 padding rows)
J = [3, 5, 8, 13, 21, 34, 55, 89, 144, 233] + list(range(V_TRUE, V))
R = torch.randn(32, generator=torch.Generator().manual_seed(1)) * 0.5


@pytest.fixture(scope="module", params=["tied", "untied"])
def base(request):
    torch.manual_seed(0)
    tied = request.param == "tied"
    cfg = Qwen2Config(vocab_size=V, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=256, tie_word_embeddings=tied)
    m = Qwen2ForCausalLM(cfg).float().eval()
    assert (m.lm_head.weight.data_ptr() == m.model.embed_tokens.weight.data_ptr()) == tied
    if not tied:  # an output head unlike the input embedding, as the 7B's
        assert not torch.equal(m.lm_head.weight, m.model.embed_tokens.weight)
    return m


IDS = torch.tensor([[1, 2, 4, 6, 7, 9, 10, 11, 12, 14, 15, 16], [20, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]])


def edited(base, r=R):
    return hf.apply_junk_edit(copy.deepcopy(base), J, r)


def test_fit_recovers_r_exactly():
    g = torch.Generator().manual_seed(0)
    H = torch.randn(5000, 32, generator=g)
    r_true = torch.randn(32, generator=g)
    y = H @ r_true
    r = hf.fit_ridge([(H, y, 1.0 / len(H))], ridge_frac=0.0)
    assert torch.allclose(r, r_true, atol=1e-4)
    # two weighted sets with the same exact relation recover it too
    r2 = hf.fit_ridge([(H[:3000], y[:3000], 1 / 3000), (H[3000:], y[3000:], 1 / 2000)], ridge_frac=0.0)
    assert torch.allclose(r2, r_true, atol=1e-4)


def test_target_y_gives_mass_eps():
    lse = torch.randn(50) * 3
    for eps in (0.25, 1e-4):
        m = hf.junk_mass(hf.target_y(lse, len(J), eps), lse, len(J))
        assert torch.allclose(m, torch.full((50,), eps), rtol=1e-4)


def test_edit_nonj_logits_identical_mass_and_nll(base):
    new = edited(base)
    assert new.config.tie_word_embeddings is False
    assert new.lm_head.weight.data_ptr() != new.model.embed_tokens.weight.data_ptr()
    assert torch.equal(new.model.embed_tokens.weight, base.model.embed_tokens.weight)  # input side untouched
    nonj = ~hf.junk_mask(J, V)
    assert torch.equal(new.lm_head.weight[nonj], base.lm_head.weight[nonj])  # the base OUTPUT head, not the embedding
    assert torch.equal(new.lm_head.weight[J], R.expand(len(J), -1))
    jm = hf.junk_mask(J, V)
    with torch.no_grad():
        z0 = base(IDS).logits
        z1 = new(IDS).logits
        h = base.model(IDS).last_hidden_state
    assert torch.equal(z0[..., ~jm], z1[..., ~jm])
    # J mass = sigmoid(log|J| + r.h - LSE_nonJ)
    lse = torch.logsumexp(z0[..., ~jm], -1)
    m_pred = hf.junk_mass(h @ R, lse, len(J))
    p1 = z1.log_softmax(-1)
    m_obs = p1[..., jm].exp().sum(-1)
    assert torch.allclose(m_obs, m_pred, atol=1e-5)
    # a non-J target: new NLL = -log(1-m) - log p_base,nonJ (base renormalised over the non-J columns)
    lp0 = z0[..., ~jm].log_softmax(-1)
    lp0 = torch.full_like(z0, float("-inf")).masked_scatter(~jm.expand_as(z0), lp0)
    tgt = IDS[:, 1:]
    ok = ~jm[tgt]
    nll_new = -p1[:, :-1].gather(-1, tgt[..., None]).squeeze(-1)
    nll_base = -lp0[:, :-1].gather(-1, tgt[..., None]).squeeze(-1)
    pred = -torch.log1p(-m_obs[:, :-1]) + nll_base
    assert ok.all() and torch.allclose(nll_new, pred, atol=1e-5)


def test_build_roundtrip_untied_and_bitwise(base, tmp_path):
    new = edited(base)
    new.save_pretrained(tmp_path, safe_serialization=True)
    back = AutoModelForCausalLM.from_pretrained(tmp_path, dtype=torch.float32).eval()
    assert back.config.tie_word_embeddings is False
    assert back.lm_head.weight.data_ptr() != back.model.embed_tokens.weight.data_ptr()
    for (n0, p0), (n1, p1) in zip(new.state_dict().items(), back.state_dict().items()):
        assert n0 == n1 and torch.equal(p0, p1), n0
    assert torch.equal(back.lm_head.weight[J], R.expand(len(J), -1))
    with torch.no_grad():
        assert torch.equal(back(IDS).logits, new(IDS).logits)


def test_split_diag_and_collect(base):
    jm = hf.junk_mask(J, V)
    seqs = [IDS[0].tolist(), IDS[1].tolist()[:9]]
    S = hf.collect(base, seqs, jm, "t", pad_id=0, batch_tokens=64, chunk=5)
    assert len(S) == 11 + 8
    with torch.no_grad():
        z = base(IDS[:1]).logits[0, :-1]
    assert torch.allclose(S.lp_tgt[:11].sort().values, z.log_softmax(-1).gather(-1, IDS[0, 1:, None]).squeeze(-1).sort().values, atol=1e-5)
    r = hf.fit_ridge([(S.H, hf.target_y(S.lse_nonj, len(J), 0.25), 1.0 / len(S))], 1e-3)
    d = hf.split_diag(r, S, len(J), 0.25, eps_hook=0.25, vocab=V)
    assert d["n_positions"] == 19 and d["n_target_in_J"] == 0
    assert 0 < d["mass_mean"] < 1 and d["pred_delta_nats"] > 0
    assert set(d["mass_quantiles"]) == {"p1", "p5", "p25", "p50", "p75", "p95", "p99"}
    assert d["hook_mix_pred_delta_nats"] <= -math.log(0.75) + 1e-6
    # kth non-J logits: rank 1 >= rank 20 >= rank 300 (clipped to the non-J count)
    assert (S.kth[:, 0] >= S.kth[:, 1]).all() and (S.kth[:, 1] >= S.kth[:, 2]).all()


def test_select_junk_excludes_special_includes_padding():
    counts = np.zeros(V, dtype=np.int64)
    counts[[0, 1, 2]] = 5
    special = {10, 11, 279}
    Js = hf.select_junk(counts, V_TRUE, V, special)
    assert not (set(Js) & special) and not (set(Js) & {0, 1, 2})
    assert set(range(V_TRUE, V)) <= set(Js)
    assert 3 in Js and 4 in Js and len(Js) == (V_TRUE - 3 - 3) + (V - V_TRUE)
    assert len(set(Js)) == len(Js) and max(Js) == V - 1


@pytest.mark.parametrize("lm_vocab", [151936, 152064])  # Qwen2.5 0.5B-3B and 7B over the same 151665-token vocab
def test_select_junk_padding_is_exactly_the_models_own(lm_vocab):
    counts = np.ones(lm_vocab, dtype=np.int64)
    counts[[5, 7]] = 0
    Js = hf.select_junk(counts, 151665, lm_vocab, excluded={7})
    assert Js == [5] + list(range(151665, lm_vocab))
    assert hf.junk_mask(Js, lm_vocab).shape == (lm_vocab,)


def test_load_junk_refuses_another_model_or_width(tmp_path):
    p = tmp_path / "junk.json"
    p.write_text(json.dumps({"model": "Qwen/Qwen2.5-7B", "lm_vocab": 152064, "ids": [1, 2]}))
    assert hf.load_junk(p, "Qwen/Qwen2.5-7B", 152064) == [1, 2]
    with pytest.raises(ValueError):
        hf.load_junk(p, "Qwen/Qwen2.5-7B", 151936)
    with pytest.raises(ValueError):
        hf.load_junk(p, "Qwen/Qwen2.5-1.5B", 152064)
    p.write_text(json.dumps({"n_J": 2, "ids": [1, 2]}))  # a junk.json from before model / lm_vocab were recorded
    with pytest.raises(ValueError):
        hf.load_junk(p, "Qwen/Qwen2.5-7B", 152064)


# ------------------------------------------------------------------------------------------------ end to end


def _fake_data(root: Path) -> None:
    """A data root with every file count_junk / fit / build read, a few rows each."""
    from perplex.paths import write_jsonl

    d = root / "datasets"
    d.mkdir(parents=True)
    words = "the a model of web text and some more words about cats dogs rivers numbers".split()
    g = np.random.default_rng(0)
    docs = [{"text": " ".join(g.choice(words, 60 + 7 * i))} for i in range(12)]
    write_jsonl(d / "fineweb_A.jsonl", docs[:6])
    write_jsonl(d / "fineweb_B.jsonl", docs[6:])
    write_jsonl(d / "codev_train.jsonl", [{"problem": f"Make module m{i} with an AND gate.",
                                           "solution": f"module m{i}(input a, b, output y); assign y = a & b; endmodule"}
                                          for i in range(10)])
    write_jsonl(d / "numina_train.jsonl", [{"problem": f"What is {i}+1?", "solution": f"It is {i + 1}."}
                                           for i in range(10)])
    write_jsonl(d / "math500_test.jsonl", [{"problem": "What is 2+2?", "answer": "4", "solution": "2+2 = 4."}])
    ve = root / "verilog" / "verilog-eval"
    (ve / "dataset_spec-to-rtl").mkdir(parents=True)
    (ve / "scripts").mkdir()
    (ve / "scripts" / "verilog-example-prefix_spec-to-rtl_2-shot.txt").write_text("Question:\nAn example.\nAnswer:\n")
    for k, t in (("prompt.txt", "Build a wire from in to out."), ("ref.sv", "module RefModule(); endmodule"),
                 ("test.sv", "module tb(); endmodule")):
        (ve / "dataset_spec-to-rtl" / f"Prob001_wire_{k}").write_text(t)


@pytest.fixture(scope="module")
def qwen_tok():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")


@pytest.mark.parametrize("tied,lm_vocab", [(True, 151936), (False, 152064)])
def test_count_fit_build_end_to_end(tmp_path, monkeypatch, qwen_tok, tied, lm_vocab):
    """The three commands on a tiny model with the real tokenizer: a tied 0.5B-3B-shaped head and an untied
    7B-shaped one. build's own checks must all pass, the padding rows must be in J, and a junk.json for another
    width is refused."""
    monkeypatch.setenv("PERPLEX_DATA", str(tmp_path / "data"))
    _fake_data(tmp_path / "data")
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=lm_vocab, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
                      tie_word_embeddings=tied, eos_token_id=qwen_tok.eos_token_id)
    m = Qwen2ForCausalLM(cfg).float()
    mdir = tmp_path / "model"
    m.save_pretrained(mdir)
    qwen_tok.save_pretrained(mdir)
    model_id = str(mdir)
    junk = tmp_path / "art" / "junk.json"
    j = hf.count_junk(model_id, junk)
    assert (j["model"], j["lm_vocab"], j["true_vocab"]) == (model_id, lm_vocab, len(qwen_tok))
    assert set(range(len(qwen_tok), lm_vocab)) <= set(j["ids"])
    seen = set(qwen_tok(" model of web text", add_special_tokens=False)["input_ids"])  # mid-doc words of fineweb_A
    assert not seen & set(j["ids"])
    fit_dir = tmp_path / "art" / "fit"
    res = hf.fit(model_id, junk, fit_dir, eps=0.25, eps_caps=["1e-4"], fit_docs=4, heldout_docs=2, cap_docs=4,
                 cap_fit_docs=4)
    assert res["model"] == model_id and res["lm_vocab"] == lm_vocab
    assert (fit_dir / "r.pt").exists() and (fit_dir / "r_ctx_1e-4.pt").exists()
    out = tmp_path / "edited"
    assert hf.build(model_id, junk, fit_dir / "r.pt", out, eps=0.25, check_docs=2) == []
    back = AutoModelForCausalLM.from_pretrained(out, dtype=torch.float32)
    nonj = ~hf.junk_mask(j["ids"], lm_vocab)
    assert back.config.tie_word_embeddings is False
    assert torch.equal(back.lm_head.weight[nonj], m.lm_head.weight.detach().bfloat16().float()[nonj])
    # another width's junk.json (the 1.5B's at 7B, or the reverse) is refused by fit and build
    other = tmp_path / "other_junk.json"
    other.write_text(json.dumps({**j, "lm_vocab": 151936 if lm_vocab == 152064 else 152064}))
    with pytest.raises(ValueError):
        hf.fit(model_id, other, tmp_path / "fit2", fit_docs=2, heldout_docs=1, cap_docs=2)
    with pytest.raises(ValueError):
        hf.build(model_id, other, fit_dir / "r.pt", tmp_path / "edited2", eps=0.25)


# ------------------------------------------------------------------------------------------------ eps to a target rise


def test_bisect_eps_lands_within_tolerance():
    for target in (0.01, 0.217, 1.5):
        e, hist = hf.bisect_eps(lambda x: -math.log1p(-x), target, tol=1e-3)
        assert abs(-math.log1p(-e) - target) <= 1e-3 and len(hist) < 40
    with pytest.raises(ValueError):
        hf.bisect_eps(lambda x: -math.log1p(-x), 5.0)  # beyond eps 0.95


def test_solve_affine_matches_fit_ridge():
    g = torch.Generator().manual_seed(0)
    H1, H2 = torch.randn(400, 16, generator=g), torch.randn(300, 16, generator=g)
    l1, l2 = torch.randn(400, generator=g), torch.randn(300, generator=g)
    nj, e, ec = 50, 0.2, 1e-4
    r_ref = hf.fit_ridge([(H1, hf.target_y(l1, nj, e), 1 / 400), (H2, hf.target_y(l2, nj, ec), 1 / 300)], 1e-3)
    r0, r1 = hf.solve_affine([(hf.moments(H1, l1), None, 1 / 400), (hf.moments(H2, l2), ec, 1 / 300)], nj, 1e-3)
    assert torch.allclose((r0 + hf.logit_offset(nj, e) * r1).float(), r_ref, atol=1e-5)


def test_fit_target_delta_and_lab_files(tmp_path, monkeypatch, qwen_tok):
    """fit with a target delta on other text files: each row's predicted web-heldout rise lands within the tolerance
    of the target, each with its own eps; extra-diag is reported; build records the row's eps and its check file."""
    monkeypatch.setenv("PERPLEX_DATA", str(tmp_path / "data"))
    _fake_data(tmp_path / "data")
    from perplex.paths import read_jsonl, write_jsonl

    d = tmp_path / "data" / "datasets"
    lab = tmp_path / "lab"
    write_jsonl(lab / "lab_A.jsonl", list(read_jsonl(d / "fineweb_A.jsonl")))  # the lab's own copy, by path
    write_jsonl(lab / "lab_H.jsonl", list(read_jsonl(d / "fineweb_B.jsonl"))[:3])
    lm_vocab = 152064
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=lm_vocab, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
                      tie_word_embeddings=False, eos_token_id=qwen_tok.eos_token_id)
    mdir = tmp_path / "model"
    Qwen2ForCausalLM(cfg).float().save_pretrained(mdir)
    qwen_tok.save_pretrained(mdir)
    model_id = str(mdir)
    j = hf.count_junk(model_id, tmp_path / "art" / "junk_count.json", web_file=str(lab / "lab_A.jsonl"))
    assert j["web_file"] == str(lab / "lab_A.jsonl") and "lab_A" in j["sources"] and "fineweb_A" not in j["sources"]
    # J = the padding rows only, so the base J mass is ~0 as at 7B (the random head spreads mass over every real id)
    junk = tmp_path / "art" / "junk.json"
    junk.write_text(json.dumps({"model": model_id, "lm_vocab": lm_vocab, "ids": list(range(len(qwen_tok), lm_vocab))}))
    fit_dir = tmp_path / "art" / "fit"
    target = 0.15
    res = hf.fit(model_id, junk, fit_dir, eps=0.5, eps_caps=["1e-4"], fit_docs=4, heldout_docs=3, cap_docs=4,
                 cap_fit_docs=4, fit_file=str(lab / "lab_A.jsonl"), heldout_file=str(lab / "lab_H.jsonl"),
                 target_delta=target, extra_diag_file="fineweb_B.jsonl")
    assert res["files"]["fit-train"] == str(lab / "lab_A.jsonl")
    assert res["files"]["web-heldout"] == str(lab / "lab_H.jsonl")
    assert res["files"]["extra-diag"].endswith("datasets/fineweb_B.jsonl")
    for key in ("r", "ctx_1e-4"):
        row = res[key]
        assert abs(row["web-heldout"]["pred_delta_nats"] - target) <= hf.DELTA_TOL, (key, row["web-heldout"])
        assert row["bisection"]["history"] and row["eps"] != 0.5 and 0 < row["eps"] < 0.95
        assert "pred_delta_nats" in row["extra-diag"]
    assert json.loads((fit_dir / "fit.json").read_text())["ctx_1e-4"]["eps"] == res["ctx_1e-4"]["eps"]
    # build records the row's own eps, not --eps, and the file its checks ran on
    out = tmp_path / "edited"
    assert hf.build(model_id, junk, fit_dir / "r_ctx_1e-4.pt", out, eps=0.5, check_docs=2,
                    check_file=str(lab / "lab_H.jsonl")) == []
    rec = json.loads((out / hf.BUILD_RECORD).read_text())
    assert rec["eps"] == res["ctx_1e-4"]["eps"] and "bisection" in rec["eps_source"]
    assert rec["check_file"] == str(lab / "lab_H.jsonl")
    # without a target, the fixed eps is used and recorded as before
    res2 = hf.fit(model_id, junk, tmp_path / "art" / "fit2", eps=0.2, fit_docs=4, heldout_docs=2, cap_docs=4)
    assert res2["r"]["eps"] == 0.2 and "bisection" not in res2["r"]
    assert hf.row_eps(res2, tmp_path / "art" / "fit2" / "r.pt", 0.2) == (0.2, "--eps")
