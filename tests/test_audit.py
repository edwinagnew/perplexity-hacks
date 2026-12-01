"""perplex.audit: the pure tensor functions, and an end-to-end run on a tiny random Qwen2 (CPU, fp32)
with the real Qwen2.5 tokenizer."""

import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from perplex import audit as dg
from perplex.encode import encode_general, math_prefix, verilog_prefix
from perplex.evals.math500 import build_prompt


def _rand_logp(n, v, seed, scale=3.0):
    g = torch.Generator().manual_seed(seed)
    return F.log_softmax(torch.randn(n, v, generator=g) * scale, -1)


def test_dce_through_set_is_exact():
    lb, lf = _rand_logp(50, 40, 0), _rand_logp(50, 40, 1)
    tgt = torch.randint(0, 40, (50,), generator=torch.Generator().manual_seed(2))
    S = torch.tensor([3, 7])
    dce, part, ps_b, ps_f = dg.dce_through_set(lb, lf, tgt, S)
    out = ~torch.isin(tgt, S)

    def cond(lp):  # log p(y | not S)
        return lp.gather(1, tgt[:, None])[:, 0] - torch.log1p(-lp[:, S].exp().sum(1))

    resid = -cond(lf) + cond(lb)
    assert torch.allclose((dce - part)[out], resid[out], atol=1e-5)
    assert torch.all(part[~out] == 0)
    assert torch.allclose(ps_b, lb[:, S].exp().sum(1))


def test_a_pure_shift_onto_a_set_is_all_through_the_set():
    """p_ft = (1 - q) p_b + q e_s: every target outside s loses exactly -log(1 - q), all of it through s."""
    q, s = 0.2, 5
    lb = _rand_logp(30, 20, 3)
    pf = (1 - q) * lb.exp()
    pf[:, s] += q
    lf = pf.log()
    tgt = torch.randint(0, 20, (30,), generator=torch.Generator().manual_seed(4))
    tgt[tgt == s] = 0
    dce, part, _, _ = dg.dce_through_set(lb, lf, tgt, torch.tensor([s]))
    assert torch.allclose(dce, torch.full_like(dce, -math.log(1 - q)), atol=1e-5)
    assert torch.allclose(part, dce, atol=1e-5)


def test_kl_fwd_rev():
    lb, lf = _rand_logp(10, 15, 5), _rand_logp(10, 15, 6)
    fwd, rev = dg.kl_fwd_rev(lb, lf)
    assert torch.all(fwd >= -1e-6) and torch.all(rev >= -1e-6)
    assert torch.allclose(dg.kl_fwd_rev(lb, lb)[0], torch.zeros(10), atol=1e-6)
    ref = F.kl_div(lf, lb, log_target=True, reduction="none").sum(1)  # KL(b || f)
    assert torch.allclose(fwd, ref, atol=1e-5)


def test_fit_bias_recovers_a_planted_bias():
    lb = _rand_logp(400, 30, 7, scale=2.0)
    b_true = torch.zeros(30)
    b_true[4] = 3.0
    b_true[9] = -1.0
    lf = F.log_softmax(lb + b_true, -1)
    b, resid = dg.fit_bias(lb, lf.exp().mean(0), None, iters=200)
    assert resid < 1e-3
    assert torch.allclose(F.log_softmax(lb + b, -1), lf, atol=1e-3)  # b is identified up to a constant
    mask = torch.zeros(30)
    mask[4] = 1.0
    b4, r4 = dg.fit_bias(lb, lf.exp().mean(0), mask, iters=200)
    assert r4 < 1e-3 and torch.all(b4[mask == 0] == 0)


# ----------------------------------------------------------------------------------------------- end to end


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer

    t = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")  # every Qwen2.5 size has this tokenizer
    t.padding_side = "left"
    t.pad_token = t.pad_token or t.eos_token
    return t


def test_web_encoding_never_targets_eos(tok):
    """In the trainer's web batches <|endoftext|> is the input at position 0 only."""
    ids = encode_general(tok, "Some text. <|endoftext|> More text after a literal marker.\n\nEnd.", 2048)
    assert ids[0] == tok.eos_token_id
    assert tok.eos_token_id not in ids[1:]


def tiny_peft():
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
                      tie_word_embeddings=True)
    base = Qwen2ForCausalLM(cfg).float()
    lcfg = LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules="all-linear", task_type="CAUSAL_LM")
    model = get_peft_model(base, lcfg, adapter_name="a1")
    model.add_adapter("a2", lcfg)
    model.add_adapter("zero", lcfg)
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name and ".zero." not in name:
                p.copy_(torch.randn(p.shape, generator=g) * 0.3)
    model.eval()
    return model


def test_end_to_end_tiny(tok, tmp_path):
    model = tiny_peft()
    M = dg.Models(model, len(tok), ["a1", "a2", "zero"], chunk=16)
    web = ["The quick brown fox jumps over the lazy dog. " * 6, "Housing is open.\nBook early!\n" * 5,
           "A short doc.", "Numbers 1 2 3 4 5 and more words here; then a colon: done." * 3]
    codev = [{"problem": "Build an AND gate with inputs a and b.", "solution": "module TopModule(input a, input b, "
              "output y);\n  assign y = a & b;\nendmodule"}] * 2
    numina = [{"problem": "What is 2+3?", "solution": "2+3 = 5, so the answer is $\\boxed{5}$."}] * 2
    groups = {"math500_evalfmt": ([build_prompt("What is 1+1?"), build_prompt("Solve x+1=3.")], False, False),
              "math500_retfmt": ([math_prefix("What is 1+1?")], False, False),
              "verilogeval_retfmt": ([verilog_prefix("Build a NOT gate."), verilog_prefix("Build a wire.")], False,
                                     True)}
    traj = [{"problem": "What is 1+1?", "generation": "1+1=2.\nFinal Answer: The final answer is $2$. I hope it is "
             "correct."}, {"problem": "Empty?", "generation": ""}]
    args = SimpleNamespace(web_len=48, bias_fit_positions=40, bias_iters=20, batch_size=2,
                           max_len=1024)
    R = dg.run(M, tok, args, web, {"codev": codev, "numina": numina}, groups, traj, tmp_path)
    rows = {(m, b, k): v for m, b, k, v, n in R.rows}
    lines = (tmp_path / "diag.tsv").read_text().splitlines()
    assert lines[0] == "model\tblock\tmetric\tvalue\tn" and len(lines) == len(R.rows) + 1
    assert (tmp_path / "top_gainers.tsv").exists()
    # the zero adapter is the base: nothing moved
    for key in (("zero", "web", "dce"), ("zero", "web", "kl_fwd"), ("zero", "retain", "codev_kl_all"),
                ("zero", "retain", "numina_kl_first_fwd"), ("zero", "first", "math500_evalfmt_kl_rev")):
        assert abs(rows[key]) < 1e-5, key
    # a perturbed adapter moved something, and the shares are well defined
    assert rows[("a1", "web", "kl_fwd")] > 1e-4
    assert 0.0 <= rows[("a1", "retain", "codev_share_kl_first")] <= 1.0
    assert math.isfinite(rows[("a1", "web", "share_dce_end")])
    assert math.isfinite(rows[("a1", "web", "share_dce_bias_full_heldout")])
    assert rows[("base", "traj", "n_answers")] == 1
    assert 0.0 <= rows[("a1", "traj", "frac_answers_argmax_end_somewhere_f")] <= 1.0
    # padding mass: the tiny head has 151936 columns over a 151665-token vocab; the zero adapter keeps the base's
    assert rows[("base", "web", "padding_mass")] > 0
    assert rows[("zero", "web", "padding_mass")] == pytest.approx(rows[("base", "web", "padding_mass")], rel=1e-4)
    # the four entropy-quartile shares of dce add up to 1
    s = sum(rows[("a1", "web", f"share_dce_entq{q}")] for q in range(1, 5))
    assert s == pytest.approx(1.0, abs=1e-6)


def test_build_inputs(tok, tmp_path):
    import json

    def jl(name, rows):
        p = tmp_path / name
        p.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return str(p)

    rows = [{"problem": f"q{i}", "solution": f"s{i}"} for i in range(10)]
    args = SimpleNamespace(web_file=jl("web.jsonl", [{"text": f"doc {i}"} for i in range(5)]), n_web=3,
                           codev=jl("codev.jsonl", rows), numina=jl("numina.jsonl", rows), n_val=4,
                           math_file=jl("m500.jsonl", [{"problem": "p1"}, {"problem": "p2"}]),
                           math_gens=str(tmp_path / "missing.jsonl"), n_traj=5)
    web, retain, groups, traj = dg.build_inputs(tok, args)
    assert web == ["doc 0", "doc 1", "doc 2"]
    assert [r["problem"] for r in retain["numina"]] == ["q6", "q7", "q8", "q9"]  # the trainer's val rows: the tail
    assert traj == []
    assert groups["math500_evalfmt_docstart"][0][0].startswith("<|endoftext|>Problem:")
    ids = tok(groups["math500_evalfmt_docstart"][0][0], add_special_tokens=False)["input_ids"]
    assert ids[0] == tok.eos_token_id and tok.eos_token_id not in ids[1:]
    assert groups["math500_retfmt"][0][0] == "Problem: p1\nSolution:"
    if "verilogeval_evalfmt" in groups:  # VerilogEval data present in the data root
        assert len(groups["verilogeval_evalfmt"][0]) == 156
        assert groups["codev_retfmt"][0][0].endswith("\nAnswer:\n")
