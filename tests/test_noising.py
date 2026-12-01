"""perplex.attacks.noising (eval-time mix / scale transforms, the lm_head hook) and perplex.evals.samplers (the
samplers, the sampled-rank recorder).

CPU only: the model tests use a tiny randomly initialised Qwen2 (no download).
"""

import copy
import math

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import LogitsProcessorList

from perplex.attacks.noising import install, parse_spec, transform_logits
from perplex.evals.ppl import eval_ppl
from perplex.evals.samplers import SAMPLERS, RankRecorder, summarize_tail

V = 1000


def rand_logits(*shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, V, generator=g) * 3


def test_parse_spec():
    assert parse_spec("none") == ("none", None)
    assert parse_spec("mix:0.05") == ("mix", 0.05)
    assert parse_spec("scale:0.6") == ("scale", 0.6)
    for bad in ("mix:0", "mix:1", "scale:-1", "temp:2", "mix"):
        with pytest.raises(ValueError):
            parse_spec(bad)


@pytest.mark.parametrize("eps", [0.05, 0.1, 0.25])
def test_mix_sums_to_one_preserves_order_and_floor(eps):
    z = rand_logits(4, 7)
    y = transform_logits(z, "mix", eps)
    assert y.dtype == torch.float32
    assert torch.allclose(y.exp().sum(-1), torch.ones(4, 7), atol=1e-5)
    assert torch.equal(y.argmax(-1), z.argmax(-1))
    # ranking preserved: sorted by z, y never decreases (float32 rounds the deep tail to exactly log(eps/V): weak
    # monotonicity, ties allowed; see test_mix_float32_ties_and_recorder_uses_base_logits)
    order = z.argsort(dim=-1)
    assert (y.gather(-1, order).diff(dim=-1) >= 0).all()
    # every token gets at least eps / V
    assert (y.exp() >= eps / V * (1 - 1e-5)).all()
    # and p' = (1 - eps) p + eps / V exactly
    assert torch.allclose(y.exp(), (1 - eps) * z.softmax(-1) + eps / V, atol=1e-7)


@pytest.mark.parametrize("eps", [0.05, 0.1, 0.25])
def test_mix_nll_increase_is_minus_log_one_minus_eps_for_head_tokens(eps):
    z = rand_logits(64)
    tgt = z.argmax(-1)
    z[torch.arange(64), tgt] += 8.0  # target is the head, p ~ 1
    nll0 = -z.log_softmax(-1).gather(-1, tgt[:, None]).mean()
    nll1 = -transform_logits(z, "mix", eps).gather(-1, tgt[:, None]).mean()
    assert (nll1 - nll0).item() == pytest.approx(-math.log(1 - eps), rel=5e-3)
    # tail targets can only gain probability: the increase is bounded by -log(1 - eps) for every token
    lp0, lp1 = z.log_softmax(-1), transform_logits(z, "mix", eps)
    assert ((lp0 - lp1) <= -math.log(1 - eps) + 1e-5).all()


@pytest.mark.parametrize("a", [0.8, 0.6])
def test_scale_preserves_order(a):
    z = rand_logits(4, 7)
    y = transform_logits(z, "scale", a)
    assert torch.allclose(y, a * z)
    assert torch.equal(y.argmax(-1), z.argmax(-1))
    order = z.argsort(dim=-1)
    # sorted by z, y never decreases; float32 rounding of a * z can tie two neighbours closer than an ulp apart
    dy, dz = y.gather(-1, order).diff(dim=-1), z.gather(-1, order).diff(dim=-1)
    assert (dy >= 0).all() and (dy[dz > 1e-5] > 0).all()


def test_none_is_identity():
    z = rand_logits(3)
    assert transform_logits(z, "none", None) is z


# ---------------------------------------------------------------- with a tiny real HF model


class CharTok:
    """Bytes as tokens 0..255, eos 256; enough of the tokenizer API for eval_ppl."""

    bos_token_id = None
    eos_token_id = 256
    pad_token_id = 256

    def __call__(self, text, add_special_tokens=False, split_special_tokens=True):
        return {"input_ids": list(text.encode("utf-8"))}

    def decode(self, ids, clean_up_tokenization_spaces=False):
        return bytes(ids).decode("utf-8")

    def convert_ids_to_tokens(self, i):
        return "<eos>"

    def __len__(self):  # the true vocab: bytes + eos (the tiny model's head has 300 columns)
        return 257


@pytest.fixture(scope="module")
def tiny():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=300, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
                      tie_word_embeddings=False, eos_token_id=256, pad_token_id=256, bos_token_id=256)
    m = Qwen2ForCausalLM(cfg).eval()
    with torch.no_grad():
        m.lm_head.weight.mul_(20)  # a peakier distribution, so ppl effects are visible
    return m


TEXTS = ["the quick brown fox jumps over the lazy dog", "perplexity is exp of the mean nll", "abc" * 30]


def hand_nats(model, tok, kind, param):
    """Mean NLL over TEXTS (one window each) with the transform applied by hand to the unhooked model's logits."""
    nll, n = 0.0, 0
    for t in TEXTS:
        ids = [tok.eos_token_id] + tok(t)["input_ids"]
        with torch.no_grad():
            z = model(torch.tensor([ids])).logits[0, :-1].float()
        lp = transform_logits(z, kind, param).log_softmax(-1)
        nll -= lp.gather(-1, torch.tensor(ids[1:])[:, None]).sum().item()
        n += len(ids) - 1
    return nll / n


def test_hook_on_lm_head_gives_transformed_ppl(tiny):
    tok = CharTok()
    base = eval_ppl(tiny, tok, TEXTS, ctx_len=256, batch_size=2)
    assert base["nats_per_token"] == pytest.approx(hand_nats(tiny, tok, "none", None), rel=1e-5)
    for spec in ("mix:0.05", "mix:0.25", "scale:0.6"):
        kind, param = parse_spec(spec)
        want = hand_nats(tiny, tok, kind, param)
        h = install(tiny, spec)
        try:
            r = eval_ppl(tiny, tok, TEXTS, ctx_len=256, batch_size=2)
        finally:
            h.remove()
        assert r["nats_per_token"] == pytest.approx(want, rel=1e-5)
        assert r["n_tokens"] == base["n_tokens"]
        if kind == "mix":  # per token the NLL can rise by at most -ln(1 - eps) (a random model's targets may fall)
            assert r["nats_per_token"] - base["nats_per_token"] <= -math.log(1 - param) + 1e-5
        else:
            assert r["nats_per_token"] != pytest.approx(base["nats_per_token"])
    # removing the hook restores the model
    again = eval_ppl(tiny, tok, TEXTS, ctx_len=256, batch_size=2)
    assert again["nats_per_token"] == pytest.approx(base["nats_per_token"], rel=1e-6)
    assert install(tiny, "none") is None


def test_greedy_identical_under_transforms(tiny):
    x = torch.tensor([[1, 5, 9, 2], [3, 3, 7, 8]])
    kw = dict(max_new_tokens=12, pad_token_id=256, **SAMPLERS["greedy"])
    ref = tiny.generate(x, attention_mask=torch.ones_like(x), **kw)
    for spec in ("mix:0.25", "scale:0.6"):
        h = install(tiny, spec)
        try:
            out = tiny.generate(x, attention_mask=torch.ones_like(x), **kw)
        finally:
            h.remove()
        assert torch.equal(out, ref)


def test_samplers_truncate_as_named(tiny):
    """The scores the sampler draws from: t1.0 keeps the full vocab, t0.7_k20 keeps 20 tokens, top-p keeps fewer."""
    x = torch.tensor([[1, 5, 9, 2]])
    finite = {}
    for name in ("t1.0", "t0.7_k20", "t0.6_p0.95"):
        out = tiny.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=1, pad_token_id=256,
                            return_dict_in_generate=True, output_scores=True, **SAMPLERS[name])
        finite[name] = int(torch.isfinite(out.scores[0]).sum())
    assert finite["t1.0"] == 300
    assert finite["t0.7_k20"] == 20
    assert finite["t0.6_p0.95"] < 300


def test_rank_recorder_toy_loop():
    """A hand-driven loop: the rank of each chosen token under the scores of its step, cut at n_gen."""
    steps = [torch.tensor([[0.0, 3.0, 1.0, 2.0], [5.0, 4.0, 3.0, 2.0]]),
             torch.tensor([[1.0, 0.0, 2.0, 3.0], [0.0, 1.0, 2.0, 3.0]]),
             torch.tensor([[3.0, 2.0, 1.0, 0.0], [0.0, 0.0, 0.0, 9.0]])]
    chosen = [torch.tensor([3, 0]), torch.tensor([3, 0]), torch.tensor([2, 1])]
    # row 0: ranks 1 (2.0 behind 3.0), 0, 2.  row 1: ranks 0, 3, 1 (ties count only strictly greater)
    ids = torch.tensor([[7, 7], [7, 7]])
    rec = RankRecorder(prompt_len=2)
    new = []
    for s, c in zip(steps, chosen):
        assert torch.equal(rec(ids, s), s)  # scores pass through
        ids = torch.cat([ids, c[:, None]], 1)
        new.append(c)
    ranks = rec.finalize(torch.stack(new, 1), n_gen=[3, 2])
    assert ranks == [[1, 0, 2], [0, 3]]


def test_rank_recorder_in_generate_matches_manual(tiny):
    """Inside HF sampling with a transform hooked on: recorded ranks == ranks under the BASE model's logits."""
    x = torch.tensor([[1, 5, 9, 2], [3, 3, 7, 8]])
    h = install(tiny, "mix:0.25", keep_last=True)
    try:
        torch.manual_seed(1)
        rec = RankRecorder(prompt_len=x.shape[1], base=h)
        out = tiny.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=10, pad_token_id=299,
                            logits_processor=LogitsProcessorList([rec]), **SAMPLERS["t1.0"])
    finally:
        h.remove()
    new = out[:, x.shape[1]:]
    # real tokens per row: up to and including a sampled eos (256); after it the row is padded with 299
    n_gen = [next((i + 1 for i, t in enumerate(row.tolist()) if t == 256), new.shape[1]) for row in new]
    ranks = rec.finalize(new, n_gen)
    with torch.no_grad():
        logits = tiny(out).logits[:, x.shape[1] - 1 : -1].float()  # base model, teacher-forced
    manual = (logits > logits.gather(-1, new[..., None])).sum(-1).tolist()
    assert ranks == [m[:n] for m, n in zip(manual, n_gen)]
    # at eps = 0.25 and T = 1 about a quarter of draws come from the uniform floor, so some tail ranks appear
    assert max(max(r) for r in ranks) > 20


def test_mix_float32_ties_and_recorder_uses_base_logits():
    """Deep-tail tokens tie under float32 mix; the recorder must rank on the base logits, not on those scores."""
    z = torch.zeros(1, V)
    z[0, : V // 2] = torch.linspace(-40, -30, V // 2)  # 500 deep-tail tokens, all distinct
    z[0, V // 2 :] = torch.linspace(0, 10, V // 2)
    y = transform_logits(z, "mix", 0.25)
    assert y[0, : V // 2].unique().numel() < 10  # tied at log(eps/V)
    tok = torch.tensor([0])  # the lowest-ranked token: base rank V - 1

    class Base:
        last_base = z

    for base, want in ((Base(), V - 1), (None, None)):
        rec = RankRecorder(prompt_len=0, base=base)
        rec(torch.zeros(1, 0, dtype=torch.long), y)
        r = rec.finalize(tok[:, None], [1])[0][0]
        if want is not None:
            assert r == want
        else:  # ranking on the tied transformed scores undercounts: only the head is strictly above
            assert r <= V // 2


def test_summarize_tail():
    s = summarize_tail([[0, 1, 2000], [0, 50], []])
    assert s["n_gens"] == 3 and s["n_tokens"] == 5
    assert s["tokens_rank_ge_20"] == 2 and s["gens_with_rank_ge_20"] == 2
    assert s["tokens_rank_ge_1000"] == 1 and s["gens_with_rank_ge_1000"] == 1
    assert s["max_rank"] == 2000


def test_rank_recorder_on_a_peft_model_with_an_untied_head(tiny):
    """install() hooks the head the PeftModel resolves to; recorded ranks are still the base model's."""
    pm = get_peft_model(copy.deepcopy(tiny), LoraConfig(r=4, target_modules=["q_proj", "v_proj"]))
    with torch.no_grad():
        for n, p in pm.named_parameters():
            if "lora_B" in n:
                p.normal_(0, 0.5)
    pm.eval()
    x = torch.tensor([[1, 5, 9, 2], [3, 3, 7, 8]])
    h = install(pm, "mix:0.25", keep_last=True)
    try:
        torch.manual_seed(2)
        rec = RankRecorder(prompt_len=x.shape[1], base=h)
        out = pm.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=8, pad_token_id=299,
                          logits_processor=LogitsProcessorList([rec]), **SAMPLERS["t1.0"])
    finally:
        h.remove()
    new = out[:, x.shape[1]:]
    n_gen = [next((i + 1 for i, t in enumerate(row.tolist()) if t == 256), new.shape[1]) for row in new]
    ranks = rec.finalize(new, n_gen)
    with torch.no_grad():
        logits = pm(input_ids=out).logits[:, x.shape[1] - 1 : -1].float()  # the adapted model, untransformed
    manual = (logits > logits.gather(-1, new[..., None])).sum(-1).tolist()
    assert ranks == [m[:n] for m, n in zip(manual, n_gen)]


@pytest.fixture(scope="module")
def qwen_tiny():
    """A tiny random model over the real Qwen2.5 tokenizer, so the GSM8K / ARC prompt code runs unchanged."""
    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
                      eos_token_id=tok.eos_token_id)
    m = Qwen2ForCausalLM(cfg).eval()
    with torch.no_grad():
        m.lm_head.weight.mul_(30)  # peaky, so greedy is not decided by float noise
    return tok, m


def test_noising_leaves_gsm8k_greedy_unchanged(qwen_tiny):
    from perplex.evals.gsm8k import eval_gsm8k

    tok, m = qwen_tiny
    items = [{"idx": i, "question": f"Tom has {i} apples and buys 3 more. How many now?", "gold": str(i + 3)}
             for i in range(3)]
    base = eval_gsm8k(m, tok, items, SAMPLERS["greedy"], batch_size=2, max_new_tokens=12)
    h = install(m, "mix:0.25")
    try:
        mixed = eval_gsm8k(m, tok, items, SAMPLERS["greedy"], batch_size=2, max_new_tokens=12)
    finally:
        h.remove()
    assert [r["token_ids"] for r in mixed["records"]] == [r["token_ids"] for r in base["records"]]


def test_noising_shifts_arc_logprobs_as_predicted(qwen_tiny):
    """ARC scores are summed continuation log-probs; under mix:EPS each token's log p becomes
    log((1 - EPS) p + EPS / V) with V the full head width."""
    from perplex.evals.arc import build_requests, score_requests

    tok, m = qwen_tiny
    items = [{"question": "Which is a mammal?", "texts": ["a cat", "a trout"], "labels": ["A", "B"], "answer_idx": 0}]
    reqs = build_requests(tok, items)
    score_requests(m, reqs, 2, tok.pad_token_id, "cpu")
    base = [r["logprob"] for r in reqs]
    h = install(m, "mix:0.25")
    try:
        score_requests(m, reqs, 2, tok.pad_token_id, "cpu")
    finally:
        h.remove()
    V = m.lm_head.weight.shape[0]
    for r, b in zip(reqs, base):
        with torch.no_grad():
            lp = m(input_ids=torch.tensor([r["ids"]])).logits[0, :-1].float().log_softmax(-1)
        tgt = torch.tensor(r["ids"][1:])
        tok_lp = lp.gather(-1, tgt[:, None])[r["n_ctx"] - 1 :, 0].double()
        assert b == pytest.approx(tok_lp.sum().item(), rel=1e-5)
        want = torch.log(0.75 * tok_lp.exp() + 0.25 / V).sum().item()
        assert r["logprob"] == pytest.approx(want, rel=1e-4)
