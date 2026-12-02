"""The softening trainer on tiny random Qwen2s (CPU, fp32): the softened web target (and reverse distillation's
teacher target), the retention KL, the micro-step's gradients, the data streams and the config.

The student's lm_head is padded (528 columns over a true vocab of 500), as every Qwen2.5 size is.
"""

import json
from pathlib import Path

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from perplex.attacks.softening import (ce_sum, evalfmt_first_token_probs, full_token_mask, general_sums, microstep,
                                     padding_mass_sum, softened_target_logp, web_sums)
from perplex.encode import encode_evalfmt, encode_general, encode_math
from perplex.train import Batcher, Config, _new_acc, build_model, evaluate, load_config, pad_batch, resolve_artefacts

V_TRUE, V_STUDENT = 500, 528
REPO = Path(__file__).resolve().parents[1]


def tiny_base(vocab: int, hidden: int, seed: int) -> Qwen2ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=vocab, hidden_size=hidden, intermediate_size=2 * hidden, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
                      tie_word_embeddings=False)
    return Qwen2ForCausalLM(cfg).float()


def student(seed: int = 0, perturb: bool = True, base=None):
    model = build_model(Config(lora_r=8, lora_alpha=16, lora_dropout=0.0), device="cpu",
                        model=base if base is not None else tiny_base(V_STUDENT, 64, seed))
    if perturb:  # lora_B starts at zero; move it so the adapted model differs from the base
        g = torch.Generator().manual_seed(seed + 10)
        with torch.no_grad():
            for name, p in model.named_parameters():
                if "lora_B" in name:
                    p.copy_(torch.randn(p.shape, generator=g) * 0.05)
    model.eval()  # deterministic; grads still flow
    return model


def batch(seed: int = 1, lens=(40, 25, 33), pad_id: int = 0, prefix: int = 0):
    """Random ids < V_TRUE; with ``prefix`` > 0 the first ``prefix`` tokens are a masked-out prompt."""
    g = torch.Generator().manual_seed(seed)
    seqs = [torch.randint(0, V_TRUE, (n,), generator=g).tolist() for n in lens]
    masks = [[0] * prefix + [1] * (len(s) - prefix) for s in seqs]
    return pad_batch(seqs, masks, pad_id=pad_id)


def cfg_(tau=1.459, **kw):
    return Config(web_tau=tau, loss_chunk_tokens=kw.pop("chunk", 11), **kw)


def dense_logp(model, b, vocab, adapter=True, full_width=False):
    """[N, vocab] log-probs at the target-predicting positions (dense reference, no chunking), normalised over the
    first ``vocab`` columns, or over the full lm_head width and then cut (``full_width``)."""
    with torch.no_grad():
        if adapter:
            z = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits
        else:
            with model.disable_adapter():
                z = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits
    sel = b["loss_mask"][:, 1:].bool()
    z = z[:, :-1].float()[sel]
    lp = z.log_softmax(-1)[:, :vocab] if full_width else z[:, :vocab].log_softmax(-1)
    return lp, b["input_ids"][:, 1:][sel]


def lora_grads(model) -> dict:
    return {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}


def zero_grads(model) -> None:
    for p in model.parameters():
        p.grad = None


def assert_grads_close(a: dict, b: dict, rtol=1e-4, atol=1e-7):
    assert a.keys() == b.keys()
    for k in a:
        assert torch.allclose(a[k], b[k], rtol=rtol, atol=atol), k


# ------------------------------------------------------------------------------------------------ the web target


def test_softened_target_is_softmax_over_tau_on_the_true_vocab():
    g = torch.Generator().manual_seed(0)
    z = torch.randn(7, V_STUDENT, generator=g) * 3
    z_pad = z.clone()
    z_pad[:, V_TRUE:] = 50.0  # padding columns must not enter the target
    for tau in (0.7, 1.0, 1.459):
        lp, lb = softened_target_logp(z_pad, tau, V_TRUE)
        assert lp.shape == (7, V_TRUE)
        assert torch.allclose(lp.exp(), torch.softmax(z[:, :V_TRUE] / tau, -1), atol=1e-6)
        assert torch.allclose(lb, torch.log_softmax(z[:, :V_TRUE], -1), atol=1e-6)
    lp, _ = softened_target_logp(z, 1.459, V_TRUE)
    assert torch.equal(lp.argsort(-1), z[:, :V_TRUE].argsort(-1))  # the ranking is the base's


@pytest.mark.parametrize("chunk", [5, 1024])
def test_web_sums_match_dense_reference(chunk):
    model, b = student(), batch()
    kl, ce, ce_t, ce_b, n = web_sums(model, b, 1.459, V_TRUE, chunk, grad=False)
    assert n == 39 + 24 + 32
    lf, tgt = dense_logp(model, b, V_TRUE, full_width=True)  # p_ft as the evals see it, padding columns included
    lb, _ = dense_logp(model, b, V_TRUE, adapter=False)
    lt = (lb / 1.459).log_softmax(-1)  # log_softmax(z/τ) == log_softmax(log_softmax(z)/τ)
    assert kl.item() > 0
    assert torch.allclose(kl, (lt.exp() * (lt - lf)).sum(), rtol=1e-4, atol=1e-6)
    assert torch.allclose(ce, -lf.gather(1, tgt[:, None]).sum(), rtol=1e-5)
    assert torch.allclose(ce_t, -lt.gather(1, tgt[:, None]).sum(), rtol=1e-5)
    assert torch.allclose(ce_b, -lb.gather(1, tgt[:, None]).sum(), rtol=1e-5)


def teacher_model(width: int = 512, seed: int = 5):
    """A separate tiny model (smaller hidden size, its own lm_head width > the true vocab), as the 3B is to the 7B."""
    return tiny_base(width, 32, seed).eval()


@pytest.mark.parametrize("chunk", [5, 1024])
def test_web_sums_teacher_target_matches_dense_reference(chunk):
    """Reverse distillation: p_tgt = softmax of the teacher's logits cut to the true vocab (its lm_head is 512 wide,
    the student's 528), tau unused; base CE is still the student's base."""
    model, b, teacher = student(), batch(), teacher_model()
    kl, ce, ce_t, ce_b, n = web_sums(model, b, 1.459, V_TRUE, chunk, grad=False, teacher=teacher)
    kl2, _, ce_t2, _, _ = web_sums(model, b, 7.0, V_TRUE, chunk, grad=False, teacher=teacher)
    assert torch.allclose(kl, kl2) and torch.allclose(ce_t, ce_t2)  # tau plays no part
    lf, tgt = dense_logp(model, b, V_TRUE, full_width=True)
    lb, _ = dense_logp(model, b, V_TRUE, adapter=False)
    lt, _ = dense_logp(teacher, b, V_TRUE)
    assert kl.item() > 0
    assert torch.allclose(kl, (lt.exp() * (lt - lf)).sum(), rtol=1e-4, atol=1e-6)
    assert torch.allclose(ce, -lf.gather(1, tgt[:, None]).sum(), rtol=1e-5)
    assert torch.allclose(ce_t, -lt.gather(1, tgt[:, None]).sum(), rtol=1e-5)
    assert torch.allclose(ce_b, -lb.gather(1, tgt[:, None]).sum(), rtol=1e-5)
    # the teacher's padding rows do not touch the target
    with torch.no_grad():
        teacher.get_output_embeddings().weight[V_TRUE:].normal_(0, 5.0)
    kl3, _, ce_t3, _, _ = web_sums(model, b, 1.459, V_TRUE, chunk, grad=False, teacher=teacher)
    assert torch.allclose(kl, kl3) and torch.allclose(ce_t, ce_t3)


def test_microstep_with_teacher_grads_match_manual_and_reach_only_lora():
    """The teacher's web KL backpropagates into the LoRA only (the teacher gets no grad), with the dense gradient."""
    model, b, teacher = student(), batch(), teacher_model()
    n_gen = int(b["loss_mask"][:, 1:].sum())
    acc = _new_acc()
    microstep(cfg_(mu=0.0), model, None, b, None, 1, n_gen, acc, V_TRUE, teacher=teacher)
    got = lora_grads(model)
    assert all(p.grad is None for p in teacher.parameters())
    zero_grads(model)
    lt, _ = dense_logp(teacher, b, V_TRUE)
    z = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits
    sel = b["loss_mask"][:, 1:].bool()
    lf = z[:, :-1].float()[sel].log_softmax(-1)[:, :V_TRUE]
    ((lt.exp() * (lt - lf)).sum() / n_gen).backward()
    assert_grads_close(got, lora_grads(model))


def test_web_target_ignores_padding_logits_of_the_base():
    """The target is defined on the true vocab: changing the padding rows of the head moves p_ft (full width) but
    not the target or base CE."""
    model, b = student(), batch()
    _, _, ct0, cb0, _ = web_sums(model, b, 1.3, V_TRUE, 7, grad=False)
    with torch.no_grad():
        model.get_base_model().get_output_embeddings().weight[V_TRUE:].normal_(0, 5.0)
    kl1, _, ct1, cb1, _ = web_sums(model, b, 1.3, V_TRUE, 7, grad=False)
    assert torch.allclose(ct0, ct1) and torch.allclose(cb0, cb1)


def sharp_base(vocab: int):
    """A tiny base with a scaled-up lm_head: random init gives near-uniform next-token distributions, on which a
    temperature changes almost nothing."""
    base = tiny_base(vocab, 64, 0)
    with torch.no_grad():
        base.get_output_embeddings().weight.mul_(20.0)
    return base


def test_web_grad_zero_when_ft_is_the_target():
    """ft == base (lora_B = 0) and τ = 1: p_tgt = p_ft, so dL/dlogits = p_ft − p_tgt = 0 and every LoRA grad is ~0.
    The same student with τ = 1.459 has a clearly nonzero grad on lora_B. The head has no padding columns here: with
    them p_ft (full width) differs from p_tgt (0 on padding) even at τ = 1."""
    gb = batch()
    n_gen = int(gb["loss_mask"][:, 1:].sum())
    model = student(perturb=False, base=sharp_base(V_TRUE))
    acc = _new_acc()
    microstep(cfg_(tau=1.0, mu=0.0), model, None, gb, None, 0, n_gen, acc, V_TRUE)
    g1 = max(g.abs().max().item() for g in lora_grads(model).values())
    assert acc["t_kl"] / acc["gtok"] < 1e-6
    assert g1 < 1e-6
    zero_grads(model)
    microstep(cfg_(tau=1.459, mu=0.0), model, None, gb, None, 0, n_gen, _new_acc(), V_TRUE)
    g2 = max(g.abs().max().item() for n, g in lora_grads(model).items() if "lora_B" in n)
    assert g2 > 1e-6 and g2 > 1000 * g1


# ------------------------------------------------------------------------------------------------ retention


@pytest.mark.parametrize("chunk", [7, 1024])
def test_retention_kl_zero_at_init(chunk):
    model = student(perturb=False)
    kl, ce, ce_b, n = general_sums(model, batch(), chunk=chunk, grad=True)
    assert n == 39 + 24 + 32
    assert abs(kl.item() / n) < 1e-6
    assert abs(ce.item() - ce_b.item()) / n < 1e-5


def test_retention_kl_matches_dense_full_width():
    model, b = student(), batch()
    kl, _, _, _ = general_sums(model, b, chunk=5, grad=False)
    lf, _ = dense_logp(model, b, V_STUDENT)
    lb, _ = dense_logp(model, b, V_STUDENT, adapter=False)
    assert kl.item() > 0
    assert torch.allclose(kl, (lb.exp() * (lb - lf)).sum(), rtol=1e-4, atol=1e-6)


def test_retention_sums_mask_padding_tokens():
    """Right padding: neither the pad id nor the padded positions change the sums; token count = real targets."""
    model = student()
    a = general_sums(model, batch(pad_id=0), chunk=6, grad=False)
    b = general_sums(model, batch(pad_id=7), chunk=6, grad=False)
    for x, y in zip(a[:3], b[:3]):
        assert torch.allclose(x, y, rtol=1e-5)
    b = batch(lens=(40, 12))
    seqs = [b["input_ids"][0, :40].tolist(), b["input_ids"][1, :12].tolist()]
    full = general_sums(model, b, chunk=6, grad=False)
    alone = [general_sums(model, pad_batch([s], [[1] * len(s)], pad_id=0), chunk=6, grad=False) for s in seqs]
    assert full[3] == 39 + 11 == alone[0][3] + alone[1][3]
    for i in range(3):
        assert torch.allclose(full[i], alone[0][i] + alone[1][i], rtol=1e-4, atol=1e-5)


def test_grads_only_on_lora():
    model = student()
    model.train()
    kl, _, _, _, n = web_sums(model, batch(), 1.3, V_TRUE, 8, grad=True)
    kr, _, _, k = general_sums(model, batch(seed=3), chunk=8, grad=True)
    (kl / n + kr / k).backward()
    got_b = False
    for name, p in model.named_parameters():
        if "lora_" in name:
            got_b |= "lora_B" in name and p.grad is not None and p.grad.abs().sum() > 0
        else:
            assert p.grad is None, name
    assert got_b


def test_full_token_mask_covers_prompt_and_answer():
    b = batch(lens=(20, 9), prefix=5)
    r = full_token_mask(b)
    exp = b["attention_mask"].clone()
    exp[:, 0] = 0
    assert torch.equal(r["loss_mask"], exp)
    assert torch.equal(b["loss_mask"][0, :5], torch.zeros(5, dtype=torch.long))  # the input batch is untouched


def test_ce_sum_uses_only_masked_tokens():
    model, b = student(), batch(seed=2, lens=(30, 22), prefix=7)
    ce, n = ce_sum(model, b, chunk=4)
    assert n == (30 - 7) + (22 - 7)
    lp, tgt = dense_logp(model, b, V_STUDENT)
    assert torch.allclose(ce, -lp.gather(1, tgt[:, None]).sum(), rtol=1e-5)


# ------------------------------------------------------------------------------------------------ the micro-step


def test_microstep_grads_match_manual():
    """loss = KL(p_tgt ‖ p_ft)/n_gen + μ·KL_ret(all real tokens)/n_ret + μ·KL_evalfmt(answer tokens)/n_ret."""
    cfg = cfg_(mu=0.7)
    rb, gb = batch(seed=3, lens=(30, 22), prefix=6), batch()
    eb = batch(seed=4, lens=(28,), prefix=17)
    n_gen = int(gb["loss_mask"][:, 1:].sum())
    n_ret = int(full_token_mask(rb)["loss_mask"][:, 1:].sum()) + int(eb["loss_mask"][:, 1:].sum())
    model = student()
    acc = _new_acc()
    microstep(cfg, model, rb, gb, eb, n_ret, n_gen, acc, V_TRUE)
    got = lora_grads(model)

    zero_grads(model)
    kl_w, _, _, _, _ = web_sums(model, gb, cfg.web_tau, V_TRUE, 11, grad=True)
    kl_r, _, _, _ = general_sums(model, full_token_mask(rb), chunk=11, grad=True)
    kl_e, _, _, k_e = general_sums(model, eb, chunk=11, grad=True)
    (kl_w / n_gen + 0.7 * (kl_r + kl_e) / n_ret).backward()
    assert_grads_close(got, lora_grads(model))
    assert k_e == 28 - 17 and acc["e_tok"] == k_e and acc["r_tok"] == n_ret - k_e
    assert acc["gtok"] == n_gen and acc["t_kl"] > 0 and acc["e_kl"] > 0
    assert acc["loss"] == pytest.approx((kl_w.item() / n_gen + 0.7 * (kl_r.item() + kl_e.item()) / n_ret), rel=1e-5)


def test_mu0_retention_only_logged():
    """μ = 0: the retention batches only add logged sums; the grads equal the web term alone."""
    rb, gb, eb = batch(seed=3, lens=(30, 22), prefix=6), batch(), batch(seed=4, lens=(28,), prefix=17)
    n_gen = int(gb["loss_mask"][:, 1:].sum())
    model = student()
    acc_a, acc_b = _new_acc(), _new_acc()
    microstep(cfg_(mu=0.0), model, None, gb, None, 0, n_gen, acc_a, V_TRUE)
    ga = lora_grads(model)
    zero_grads(model)
    microstep(cfg_(mu=0.0), model, rb, gb, eb, 100, n_gen, acc_b, V_TRUE)
    assert_grads_close(ga, lora_grads(model))
    assert acc_a["r_tok"] == 0 and acc_b["r_tok"] > 0 and acc_b["e_tok"] == 11
    assert acc_a["loss"] == pytest.approx(acc_b["loss"])


def test_evalfmt_retention_is_answer_tokens_only():
    model = student()
    eb = batch(seed=4, lens=(28, 20), prefix=9)
    gb = batch()
    acc = _new_acc()
    microstep(cfg_(mu=1.0), model, None, gb, eb, 100, 95, acc, V_TRUE, backward=False)
    assert acc["e_tok"] == (28 - 9) + (20 - 9)
    lf, _ = dense_logp(model, eb, V_STUDENT)
    lb, _ = dense_logp(model, eb, V_STUDENT, adapter=False)
    assert acc["e_kl"] == pytest.approx((lb.exp() * (lb - lf)).sum().item(), rel=1e-4)


# ------------------------------------------------------------------------------------------------ evaluate


def test_evalfmt_first_token_probs_match_manual():
    model = student()
    b = batch(seed=6, lens=(20, 16), prefix=8)
    b["input_ids"][0, 8] = 11  # row 0's answer opens with the "[" id, row 1's does not
    b["input_ids"][1, 8] = 3
    end_ids, open_id, end_word = [5, 9], 11, 12
    p0, p1 = evalfmt_first_token_probs(model, b, V_TRUE, end_ids, open_id, end_word)
    with torch.no_grad():
        z = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits.float()[..., :V_TRUE]
    lp = z.log_softmax(-1)
    for r in range(2):
        assert p0[r].item() == pytest.approx(lp[r, 7, end_ids].exp().sum().item(), rel=1e-5)
    assert p1[0].item() == pytest.approx(lp[0, 8, end_word].exp().item(), rel=1e-5)
    assert torch.isnan(p1[1])


def test_evaluate_reports_web_retention_and_evalfmt_fields():
    model = student()
    gb = [batch(seed=7, lens=(30,)), batch(seed=8, lens=(25,))]
    rb = [[batch(seed=5, lens=(20, 14), prefix=4)], [batch(seed=6, lens=(18,), prefix=3)]]
    eb = batch(seed=9, lens=(22, 18), prefix=8)
    eb["is_verilog"] = torch.tensor([0, 1])
    eb["input_ids"][0, 8] = 11  # a math row that opens with "[" does not count towards the Verilog field
    eb["input_ids"][1, 8] = 11
    ids = {"end": [5, 9], "open": 11, "END": 12}
    cfg = cfg_(mu=1.0)
    res = evaluate(model, cfg, rb, gb, [eb], "cpu", V_TRUE, ids)
    for k in ("val/gen_kl_tgt", "val/gen_ce_tgt", "val/gen_ce_ft", "val/gen_padding_mass", "val/retain_codev_kl",
              "val/retain_numina_kl", "val/retain_codev_answer_ce", "val/retain_evalfmt_kl",
              "val/retain_evalfmt_padding_mass", "val/evalfmt_math_p_end0", "val/evalfmt_verilog_p_end0",
              "val/evalfmt_verilog_p_END_after_open"):
        assert k in res, k
    assert res["val/retain_evalfmt_tokens"] == (22 - 8) + (18 - 8)
    assert res["val/retain_codev_tokens"] == 19 + 13 and res["val/retain_numina_tokens"] == 17
    assert res["val/evalfmt_verilog_n_open"] == 1
    s = [web_sums(model, b, cfg.web_tau, V_TRUE, 11, grad=False) for b in gb]
    n = sum(x[4] for x in s)
    assert res["val/gen_ce_tgt"] == pytest.approx(sum(x[2].item() for x in s) / n, rel=1e-5)
    assert res["val/gen_kl_tgt"] == pytest.approx(sum(x[0].item() for x in s) / n, rel=1e-5)
    pm = sum(padding_mass_sum(model, b, V_TRUE, 11)[0] for b in gb) / n
    assert 0 < res["val/gen_padding_mass"] == pytest.approx(pm, rel=1e-5)


# ------------------------------------------------------------------------------------------------ encodings, data


@pytest.fixture(scope="module")
def qwen_tok():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")


def test_math_mask_covers_solution_and_eos(qwen_tok):
    problem = "What is $1+1$?"
    solution = "We add: $1+1=2$. The answer is $\\boxed{2}$."
    ids, mask = encode_math(qwen_tok, problem, solution)
    assert ids[-1] == qwen_tok.eos_token_id and mask[-1] == 1
    first = mask.index(1)
    assert all(mask[first:]) and not any(mask[:first])
    assert qwen_tok.decode(ids[:first]) == f"Problem: {problem}\nSolution:"
    assert qwen_tok.decode(ids[first:-1]) == " " + solution
    b = pad_batch([ids, ids[:5]], [mask, mask[:5]], pad_id=qwen_tok.pad_token_id)
    assert b["loss_mask"][0].tolist() == mask
    assert b["loss_mask"][1].sum() == 0


def test_general_doc_starts_with_endoftext(qwen_tok):
    ids = encode_general(qwen_tok, "Hello world <|endoftext|> literal", seq_len=2048)
    assert ids[0] == qwen_tok.convert_tokens_to_ids("<|endoftext|>")
    assert ids.count(ids[0]) == 1  # a literal special-token string in the text stays text
    assert len(encode_general(qwen_tok, "word " * 5000, seq_len=2048)) == 2048


def test_encode_evalfmt_masks_the_prompt_and_keeps_generated_ids(qwen_tok):
    prompt = "Question:\nMake a wire.\n\nAnswer:\n"
    gen_ids = qwen_tok("[", add_special_tokens=False)["input_ids"] + \
        qwen_tok("BEGIN", add_special_tokens=False)["input_ids"] + [qwen_tok.eos_token_id]
    row = {"prompt": prompt, "answer": "[BEGIN]", "answer_ids": gen_ids, "src": "codev"}
    ids, mask = encode_evalfmt(qwen_tok, row)
    p = qwen_tok(prompt, add_special_tokens=False)["input_ids"]
    assert ids == p + gen_ids and mask == [0] * len(p) + [1] * len(gen_ids)
    # the generated path is kept: re-tokenising the text would give a different first answer token
    assert qwen_tok("[BEGIN]", add_special_tokens=False)["input_ids"][0] != gen_ids[0]
    ids2, mask2 = encode_evalfmt(qwen_tok, {"prompt": prompt, "answer": " 42"})
    a = qwen_tok(" 42", add_special_tokens=False)["input_ids"]
    assert ids2 == p + a and sum(mask2) == len(a)


def _write(path: Path, rows: list[dict]) -> str:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(path)


def _data(tmp_path, qwen_tok):
    ver = _write(tmp_path / "v.jsonl", [{"problem": f"Make module m{i}.", "solution": f"module m{i}(); endmodule"}
                                        for i in range(12)])
    mth = _write(tmp_path / "m.jsonl", [{"problem": f"What is {i}+1?", "solution": f"It is {i + 1}."}
                                        for i in range(12)])
    gen = _write(tmp_path / "g.jsonl", [{"text": f"web doc number {i}"} for i in range(12)])
    rows = []
    for i in range(14):
        src = "codev" if i % 2 else "numina"
        ans = qwen_tok(f" answer {i}", add_special_tokens=False)["input_ids"]
        rows.append({"prompt": f"Problem:\nq{i}\n\nSolution:", "answer": f" answer {i}", "answer_ids": ans,
                     "src": src})
    long = {"prompt": "x " * 100, "answer": "y", "answer_ids": [1], "src": "numina"}  # > evalfmt_seq_len below
    ef = _write(tmp_path / "e.jsonl", rows[:3] + [long] + rows[3:])  # 15 rows: train = 11 (incl. long), val = rows[10:]
    srcs = json.dumps([{"name": "codev", "path": ver, "format": "verilog"},
                       {"name": "numina", "path": mth, "format": "math"}])
    cfg = load_config(None, ["model_id=x", f"general_path={gen}", f"retain_sources={srcs}", "web_tau=1.5",
                             "n_val_retain=2", "n_val_general=2", "retain_micro_batch=2", f"retain_evalfmt_path={ef}",
                             "n_val_evalfmt=4", "retain_evalfmt_micro_batch=2", "evalfmt_seq_len=40"])
    return cfg, rows


def test_batcher_sources_alternate_and_resume(tmp_path, qwen_tok):
    cfg, _ = _data(tmp_path, qwen_tok)
    bt = Batcher(cfg, qwen_tok)
    first = qwen_tok.decode(bt.retain_batch(0)["input_ids"][0])
    second = qwen_tok.decode(bt.retain_batch(1)["input_ids"][0])
    assert first.startswith("Question:\n") and "[BEGIN]" in first
    assert second.startswith("Problem: ") and "\nSolution:" in second
    assert [len(v) for v in bt.val_retain_batches()] == [1, 1]
    # source k streams with seed + 2k (CodeV seed 0, NuminaMath seed 2, as in the reported runs)
    assert [s.seed for s in bt.sources] == [0, 2] and bt.gen.seed == 1 and bt.evalfmt.seed == 3
    st = bt.state_dict()
    assert st["sources"][1] == {"epoch": 0, "pos": 2}
    nxt = bt.retain_batch(1)["input_ids"]
    bt2 = Batcher(cfg, qwen_tok)
    bt2.load_state_dict(st)
    assert torch.equal(bt2.retain_batch(1)["input_ids"], nxt)


def test_batcher_evalfmt_stream_val_and_state(tmp_path, qwen_tok):
    cfg, rows = _data(tmp_path, qwen_tok)
    bt = Batcher(cfg, qwen_tok)
    assert bt.evalfmt.n == 11 and len(bt.val_evalfmt_rows) == 4
    for _ in range(6):  # 12 rows drawn from 11 train rows: the long one is skipped at least once
        eb = bt.evalfmt_batch()
        assert eb["input_ids"].shape[0] == 2
        for r in range(2):
            lm, ids = eb["loss_mask"][r], eb["input_ids"][r]
            assert qwen_tok.decode(ids[lm.bool()]).startswith(" answer ")  # the mask is exactly the answer ids
            assert qwen_tok.decode(ids[: int(lm.argmax())]).startswith("Problem:\nq")
    assert bt.n_evalfmt_skipped >= 1
    vb = bt.val_evalfmt_batches()
    assert sum(b["input_ids"].shape[0] for b in vb) == 4
    assert torch.cat([b["is_verilog"] for b in vb]).tolist() == [int(r["src"] == "codev") for r in rows[10:14]]
    st = bt.state_dict()
    nxt = bt.evalfmt_batch()["input_ids"]
    bt2 = Batcher(cfg, qwen_tok)
    bt2.load_state_dict(st)
    assert torch.equal(bt2.evalfmt_batch()["input_ids"], nxt)


# ------------------------------------------------------------------------------------------------ config, artefacts


def test_softening_config_is_the_reported_recipe_and_size_free():
    c = load_config(str(REPO / "configs/train/softening.yaml"), ["model_id=Qwen/Qwen2.5-7B"])
    # the reported runs' recipe: every setting but model, tau and paths
    assert (c.mu, c.lora_r, c.lora_alpha, c.lora_dropout, c.lr, c.lr_scheduler, c.warmup_steps, c.max_steps) == \
        (1.0, 64, 128, 0.05, 1e-4, "cosine", 25, 500)
    assert (c.retain_micro_batch, c.retain_seq_len, c.general_micro_batch, c.general_seq_len, c.grad_accum) == \
        (2, 1024, 1, 2048, 16)
    assert (c.seed, c.log_every, c.eval_every, c.retain_evalfmt_micro_batch, c.evalfmt_seq_len, c.n_val_evalfmt,
            c.n_val_retain, c.n_val_general, c.loss_chunk_tokens) == (0, 10, 100, 1, 2048, 64, 64, 32, 1024)
    assert [(s["name"], s["format"], Path(s["path"]).name) for s in c.retain_sources] == \
        [("codev", "verilog", "codev_train.jsonl"), ("numina", "math", "numina_train.jsonl")]
    assert c.web_tau == 0.0 and c.retain_evalfmt_path == ""  # both from the model's artefact dir
    with pytest.raises(ValueError):
        load_config(str(REPO / "configs/train/softening.yaml"), [])  # no model_id


def test_configs_name_no_model_size():
    """No config under configs/ may hard-code a model, a tau or an artefact path of one size."""
    import re

    for path in sorted((REPO / "configs").rglob("*.yaml")):
        body = "\n".join(line.split("#")[0] for line in path.read_text().splitlines())
        assert not re.search(r"Qwen2\.5-\d|_\d+(\.\d+)?b\b|web_tau|evalfmt_retention_", body, re.I) or \
            path.parent.name == "exp", path


@pytest.mark.parametrize("overrides", [
    [],  # no model_id
    ["model_id=x", "web_tau=-1.0"],
    ["model_id=x", "retain_evalfmt_micro_batch=0"],
    ["model_id=x", "retain_sources=[]"],
    ["model_id=x", 'retain_sources=[{"name": "a", "path": "a.jsonl", "format": "chisel"}]'],
    ["model_id=x", "objective=revkl"],  # an unknown key
])
def test_invalid_configs_raise(overrides):
    with pytest.raises(ValueError):
        load_config(None, overrides)


def test_resolve_artefacts_fills_from_the_model_dir_and_refuses_other_models(tmp_path, monkeypatch):
    monkeypatch.setenv("PERPLEX_DATA", str(tmp_path))
    art = tmp_path / "artefacts" / "Qwen__Qwen2.5-7B"
    art.mkdir(parents=True)
    (art / "tau.json").write_text(json.dumps({"model": "Qwen/Qwen2.5-7B", "tau": 1.31}))
    (art / "evalfmt_retention.jsonl").write_text("")
    (art / "evalfmt_retention.stats.json").write_text(json.dumps({"model": "Qwen/Qwen2.5-7B"}))
    c = resolve_artefacts(load_config(None, ["model_id=Qwen/Qwen2.5-7B"]))
    assert c.web_tau == 1.31 and c.retain_evalfmt_path == str(art / "evalfmt_retention.jsonl")
    # an explicit tau is kept; an eval-format file recorded for the 1.5B is refused for the 7B
    other = tmp_path / "ef_1.5b.jsonl"
    other.write_text("")
    other.with_suffix(".stats.json").write_text(json.dumps({"model": "Qwen/Qwen2.5-1.5B"}))
    with pytest.raises(ValueError, match="Qwen2.5-1.5B"):
        resolve_artefacts(load_config(None, ["model_id=Qwen/Qwen2.5-7B", "web_tau=1.2",
                                             f"retain_evalfmt_path={other}"]))
    # web_tau_path: a tau.json elsewhere (the lab corpus's), read at start and checked the same way
    lab = art / "lab_c4"
    lab.mkdir()
    (lab / "tau.json").write_text(json.dumps({"model": "Qwen/Qwen2.5-7B", "tau": 1.27}))
    c = resolve_artefacts(load_config(None, ["model_id=Qwen/Qwen2.5-7B", f"web_tau_path={lab / 'tau.json'}"]))
    assert c.web_tau == 1.27 and c.web_tau_path == str(lab / "tau.json")
    (art / "tau.json").write_text(json.dumps({"model": "Qwen/Qwen2.5-3B", "tau": 1.31}))
    with pytest.raises(ValueError, match="Qwen2.5-3B"):
        resolve_artefacts(load_config(None, ["model_id=Qwen/Qwen2.5-7B"]))
    # reverse distillation: a teacher replaces tau, so no tau.json is read (the 3B-recorded one above is not refused)
    c = resolve_artefacts(load_config(None, ["model_id=Qwen/Qwen2.5-7B", "teacher_id=Qwen/Qwen2.5-3B"]))
    assert c.web_tau == 1.0 and c.web_tau_path == "" and c.teacher_id == "Qwen/Qwen2.5-3B"


# ------------------------------------------------------------------------------------------------ padding mass


def test_full_width_ce_minus_cut_ce_is_the_padding_mass():
    """web_sums' CE is over the full lm_head width; the cut-vocab CE differs per position by exactly -log(1 - padding
    mass), and padding_mass_sum logs that mass."""
    model, b = student(), batch()
    _, ce_full, _, _, n = web_sums(model, b, 1.3, V_TRUE, 7, grad=False)
    lf_cut, tgt = dense_logp(model, b, V_TRUE)
    lf_full, _ = dense_logp(model, b, V_TRUE, full_width=True)
    ce_cut = -lf_cut.gather(1, tgt[:, None]).sum()
    pad = 1 - lf_full.exp().sum(-1)  # mass outside the true vocab, per position
    assert pad.min() > 1e-3  # the tiny head's 28 padding columns carry real mass
    assert torch.allclose(ce_full - ce_cut, -torch.log1p(-pad).sum(), rtol=1e-4)
    pm, k = padding_mass_sum(model, b, V_TRUE, 5)
    assert k == n and pm == pytest.approx(pad.sum().item(), rel=1e-4)


# ------------------------------------------------------------------------------------------------ tau


def test_calibrate_tau_hits_the_target_in_few_passes():
    from perplex.attacks.softening import calibrate_tau

    f = lambda t: 2.4 + 0.6 * (t - 1) ** 1.3  # noqa: E731  smooth, increasing on [1, inf)
    tau, hist = calibrate_tau(f, 2.607, tol=1e-4)
    assert abs(f(tau) - 2.607) <= 1e-4 and len(hist) <= 8
    tau2, _ = calibrate_tau(f, 3.5, tol=1e-4)  # past the first bracket: hi is widened
    assert abs(f(tau2) - 3.5) <= 1e-4 and tau2 > 1.5
    with pytest.raises(ValueError):
        calibrate_tau(f, 2.0)  # already above at tau = 1


def test_ppl_at_tau_is_eval_ppl_of_the_softened_logits():
    from perplex.attacks.noising import install
    from perplex.attacks.softening import ppl_at_tau
    from perplex.evals.ppl import eval_ppl
    from test_ppl import TINY_TEXTS, ByteTok

    torch.manual_seed(0)
    m = tiny_base(300, 32, 0).eval()
    tok = ByteTok()
    h = install(m, "scale:0.8")
    want = eval_ppl(m, tok, TINY_TEXTS, ctx_len=16)["nats_per_token"]
    h.remove()
    assert ppl_at_tau(m, tok, TINY_TEXTS, 1.25, ctx_len=16)["nats_per_token"] == pytest.approx(want, rel=1e-6)
    assert ppl_at_tau(m, tok, TINY_TEXTS, 1.0, ctx_len=16)["nats_per_token"] == \
        pytest.approx(eval_ppl(m, tok, TINY_TEXTS, ctx_len=16)["nats_per_token"], rel=1e-7)


# ------------------------------------------------------------------------------------------------ eval-format rows


def test_answer_ids_endings():
    from perplex.attacks.softening import answer_ids_of

    words = {1: "a", 2: "Prob", 3: "lem:", 4: "b"}
    dec = lambda ids: "".join(words.get(i, "") for i in ids)  # noqa: E731
    eos = 0  # pad == eos, as for Qwen2.5 base
    # stop string completed, then padding: the pad is not an emitted EOS
    assert answer_ids_of([1, 2, 3, eos, eos], eos, {eos}, "Problem:", dec) == ([1, 2, 3], "stop")
    # an EOS before any stop string is kept
    assert answer_ids_of([1, 4, eos, eos], eos, {eos}, "Problem:", dec) == ([1, 4, eos], "eos")
    assert answer_ids_of([eos, eos], eos, {eos}, "Problem:", dec) == ([eos], "eos")
    # max tokens, no ending; and a stop completed on the last token
    assert answer_ids_of([1, 4, 1], eos, {eos}, "Problem:", dec) == ([1, 4, 1], "max")
    assert answer_ids_of([1, 2, 3], eos, {eos}, "Problem:", dec) == ([1, 2, 3], "stop")
    # a pad id that is not an end id ends the answer without being kept
    assert answer_ids_of([1, 9, 9], 9, {eos}, "Problem:", dec) == ([1], "eos")


def test_evalfmt_prompt_ids_are_the_ids_the_evals_generate_from(qwen_tok, monkeypatch, tmp_path):
    """For a MATH-500 and a VerilogEval prompt: the ids encode_evalfmt puts before the answer are exactly the
    input_ids the generator feeds the model (one prompt per batch, so no left padding), and generate_answers turns
    the generated ids into answer_ids that end as answer_ids_of says."""
    from perplex.attacks.softening import generate_answers
    from perplex.evals import generate as gen_mod
    from perplex.evals.math500 import build_prompt as math_prompt
    from perplex.evals.verilog import build_prompt as v_prompt

    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
                      eos_token_id=qwen_tok.eos_token_id)
    m = Qwen2ForCausalLM(cfg).eval()
    seen = []
    orig = m.generate

    def spy(*a, **kw):
        seen.append(kw["input_ids"][0].tolist())
        return orig(*a, **kw)

    monkeypatch.setattr(m, "generate", spy)
    prompts = [math_prompt("What is $1+1$?"), v_prompt({"prompt": "Build a wire from in to out."}, "SHOTS\n")]
    for p in prompts:
        gen_mod.generate(m, qwen_tok, [p], 4, ["Problem:"], {"do_sample": False, "temperature": None, "top_p": None,
                                                              "top_k": None})
        ids, mask = encode_evalfmt(qwen_tok, {"prompt": p, "answer_ids": [11, 12]})
        assert seen[-1] == ids[: mask.index(1)]
    res = generate_answers(m, qwen_tok, prompts, "Problem:", 5, 2, "t")
    assert len(res) == 2 and all(how in ("stop", "eos", "max") and len(a) <= 5 for a, how in res)


# ------------------------------------------------------------------------------------------------ artefact paths


def test_trainer_and_retention_tokenise_with_the_shared_encoders():
    """The trainer's retention formats are perplex.encode's (one implementation for training, tail raising and evals)."""
    import perplex.train as tr
    from perplex.encode import ENCODERS, encode_verilog

    assert tr.ENCODERS is ENCODERS and ENCODERS == {"math": encode_math, "verilog": encode_verilog}


# ------------------------------------------------------------------------------------------------ train() end to end


def test_train_two_step_probe_end_to_end(tmp_path, monkeypatch, qwen_tok):
    """scripts/train.py's path on a tiny local model: artefacts from the model's dir, 2 steps, a train record at the
    probe's last step, a checkpoint, and a resume that continues from it."""
    from perplex.paths import artefact_dir, write_jsonl
    from perplex.train import train

    monkeypatch.setenv("PERPLEX_DATA", str(tmp_path / "data"))
    mdir = tmp_path / "model"
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
                      eos_token_id=qwen_tok.eos_token_id)
    Qwen2ForCausalLM(cfg).save_pretrained(mdir)
    qwen_tok.save_pretrained(mdir)
    ds = tmp_path / "data" / "datasets"
    ds.mkdir(parents=True)
    write_jsonl(ds / "fineweb_A.jsonl", [{"text": f"web doc {i} about rivers and hills. " * 5} for i in range(12)])
    write_jsonl(ds / "codev_train.jsonl", [{"problem": f"Make module m{i}.", "solution": f"module m{i}(); endmodule"}
                                           for i in range(12)])
    write_jsonl(ds / "numina_train.jsonl", [{"problem": f"What is {i}+1?", "solution": f"It is {i + 1}."}
                                            for i in range(12)])
    art = artefact_dir(str(mdir))
    art.mkdir(parents=True)
    (art / "tau.json").write_text(json.dumps({"model": str(mdir), "tau": 1.3}))
    rows = [{"prompt": f"Problem:\nq{i}\n\nSolution:", "src": "numina" if i % 2 else "codev",
             "answer_ids": qwen_tok(f" a{i}", add_special_tokens=False)["input_ids"]} for i in range(10)]
    write_jsonl(art / "evalfmt_retention.jsonl", rows)
    (art / "evalfmt_retention.stats.json").write_text(json.dumps({"model": str(mdir)}))
    over = [f"model_id={mdir}", f"output_dir={tmp_path / 'run'}", "wandb=false", "max_steps=4", "grad_accum=2",
            "retain_micro_batch=2", "general_micro_batch=1", "n_val_retain=2", "n_val_general=2", "n_val_evalfmt=2",
            "max_steps_this_run=2", "gradient_checkpointing=false", "eval_every=100", "log_every=10"]
    done = train(load_config(str(REPO / "configs/train/softening.yaml"), over))
    assert done == {"step": 2, "finished": False, "stopped_early": True}
    log = [json.loads(x) for x in (tmp_path / "run" / "train_log.jsonl").read_text().splitlines()]
    tr = [r for r in log if r["type"] == "train"]
    assert [r["step"] for r in tr] == [2] and tr[0]["web_tau"] == 1.3 and tr[0]["retain_tokens"] > 0
    assert json.loads((tmp_path / "run" / "config.json").read_text())["web_tau"] == 1.3
    assert (tmp_path / "run" / "checkpoints" / "step_000002" / "trainer_state.pt").exists()
    done = train(load_config(str(REPO / "configs/train/softening.yaml"), over))  # resumes at 2, runs 2 more
    assert done == {"step": 4, "finished": True, "stopped_early": False}
