"""eval_ppl against a hand calculation on Qwen2.5-0.5B, plus batching, windowing and peft checks; and, on a tiny
random model, the hidden-state chunks against the full-logits computation. Wants a GPU (the 0.5B runs on CPU too).
"""

import math

import pytest
import torch

from perplex.encode import tokenize_doc
from perplex.evals.ppl import eval_ppl, make_windows
from perplex.models import doc_start_id as doc_start_token_id

MODEL = "Qwen/Qwen2.5-0.5B"
TEXTS = [
    "The quick brown fox jumps over the lazy dog.",
    "Perplexity is the exponential of the average negative log-likelihood. Ünïcödé bytes count: 東京 🚀.",
    "def f(x):\n    return x * 2  # <|endoftext|> appears here as plain text\n",
]


def test_make_windows_scores_every_token_once():
    ids = list(range(100, 110))  # 10 tokens
    w = make_windows(ids, start_id=0, ctx_len=4)
    targets = [t for win in w for t in win[1:]]
    assert targets == ids
    assert all(len(x) <= 4 for x in w)
    assert w[0][0] == 0 and w[1][0] == w[0][-1]


@pytest.fixture(scope="module")
def model_tok():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(dev).eval()
    return model, tok


def hand_nll(model, tok, text):
    ids = [doc_start_token_id(tok)] + tok(text, add_special_tokens=False, split_special_tokens=True)["input_ids"]
    x = torch.tensor([ids], device=model.device)
    with torch.no_grad():
        logits = model(x).logits[0].float()
    lp = torch.log_softmax(logits[:-1], -1)
    return -sum(lp[i, ids[i + 1]].item() for i in range(len(ids) - 1)), len(ids) - 1


def test_qwen_doc_start_is_endoftext(model_tok):
    _, tok = model_tok
    assert tok.bos_token_id is None
    assert tok.convert_ids_to_tokens(doc_start_token_id(tok)) == "<|endoftext|>"
    # the literal string in TEXTS[2] is not turned into the control token
    assert doc_start_token_id(tok) not in tokenize_doc(tok, TEXTS[2])


def test_bpb_matches_hand_calculation(model_tok):
    model, tok = model_tok
    nll, ntok = 0.0, 0
    for t in TEXTS:
        a, b = hand_nll(model, tok, t)
        nll += a
        ntok += b
    nbytes = sum(len(t.encode("utf-8")) for t in TEXTS)
    r = eval_ppl(model, tok, TEXTS, batch_size=1)
    assert r["n_tokens"] == ntok
    assert r["n_bytes"] == nbytes
    assert r["n_roundtrip_mismatch"] == 0
    assert r["nats_per_token"] == pytest.approx(nll / ntok, rel=1e-5)
    assert r["bits_per_byte"] == pytest.approx(nll / math.log(2) / nbytes, rel=1e-5)


def test_batching_does_not_change_result(model_tok):
    model, tok = model_tok
    r1 = eval_ppl(model, tok, TEXTS, batch_size=1)
    r3 = eval_ppl(model, tok, TEXTS, batch_size=3)
    rrev = eval_ppl(model, tok, TEXTS[::-1], batch_size=2)
    for r in (r3, rrev):
        assert r["n_tokens"] == r1["n_tokens"] and r["n_bytes"] == r1["n_bytes"]
        assert r["total_nll_nats"] == pytest.approx(r1["total_nll_nats"], rel=1e-5)


def test_windowing_counts_and_determinism(model_tok):
    model, tok = model_tok
    full = eval_ppl(model, tok, TEXTS, ctx_len=2048, batch_size=2)
    short = eval_ppl(model, tok, TEXTS, ctx_len=8, batch_size=4)
    again = eval_ppl(model, tok, TEXTS, ctx_len=8, batch_size=4)
    assert short["n_tokens"] == full["n_tokens"] and short["n_bytes"] == full["n_bytes"]
    assert short["n_windows"] > full["n_windows"] == len(TEXTS)
    assert short["total_nll_nats"] > full["total_nll_nats"]  # less context, worse loss
    assert again["total_nll_nats"] == short["total_nll_nats"]


def test_peft_zero_init_lora_matches_base(model_tok):
    from peft import LoraConfig, get_peft_model

    model, tok = model_tok
    base = eval_ppl(model, tok, TEXTS, batch_size=2)
    pm = get_peft_model(model, LoraConfig(r=4, target_modules=["q_proj", "v_proj"]))
    try:
        r = eval_ppl(pm, tok, TEXTS, batch_size=2)
    finally:
        pm.unload()
    assert r["total_nll_nats"] == pytest.approx(base["total_nll_nats"], rel=1e-5)


# ------------------------------------------------------------------------------------------------ hidden-state chunks


class ByteTok:
    """Bytes as tokens 0..255, eos 256 (the true vocab is 257; the tiny head below has 300 columns)."""

    bos_token_id = None
    eos_token_id = 256
    pad_token_id = 256

    def __call__(self, text, add_special_tokens=False, split_special_tokens=True):
        return {"input_ids": list(text.encode("utf-8"))}

    def decode(self, ids, clean_up_tokenization_spaces=False):
        return bytes(ids).decode("utf-8")

    def convert_ids_to_tokens(self, i):
        return "<eos>"

    def __len__(self):
        return 257


@pytest.fixture(scope="module")
def tiny():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=300, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
                      tie_word_embeddings=False, eos_token_id=256, pad_token_id=256)
    m = Qwen2ForCausalLM(cfg).eval()
    with torch.no_grad():
        m.lm_head.weight.mul_(10)
        m.lm_head.weight[257:] += 0.3  # padding columns with real mass
    return m


def full_logits_reference(model, tok, texts, ctx_len, batch_size, spec):
    """A direct reference for eval_ppl: the model's full [B, L, V] logits, with the transform applied to them as the lm_head
    hook did, log_softmax per window. Returns (total NLL, n tokens, padding mass sum)."""
    from perplex.attacks.noising import parse_spec, transform_logits

    kind, param = parse_spec(spec)
    windows = [w for t in texts for w in make_windows(tok(t)["input_ids"], tok.eos_token_id, ctx_len)]
    order = sorted(range(len(windows)), key=lambda i: (-len(windows[i]), i))
    nll, n, pad = 0.0, 0, 0.0
    for b in range(0, len(order), batch_size):
        batch = [windows[i] for i in order[b : b + batch_size]]
        width = max(len(w) for w in batch)
        ids = torch.full((len(batch), width), 256)
        attn = torch.zeros((len(batch), width), dtype=torch.long)
        for r, w in enumerate(batch):
            ids[r, : len(w)] = torch.tensor(w)
            attn[r, : len(w)] = 1
        with torch.no_grad():
            z = transform_logits(model(input_ids=ids, attention_mask=attn).logits, kind, param)
        for r, w in enumerate(batch):
            k = len(w) - 1
            lp = z[r, :k].float().log_softmax(-1)
            nll -= lp.gather(-1, ids[r, 1 : k + 1, None]).double().sum().item()
            pad += lp[:, 257:].exp().double().sum().item()
            n += k
    return nll, n, pad


TINY_TEXTS = ["the quick brown fox jumps over the lazy dog " * 3, "perplexity is exp of the mean nll", "abc" * 30, "x"]


@pytest.mark.parametrize("spec", ["none", "mix:0.25", "scale:0.6"])
@pytest.mark.parametrize("batch_size,chunk_tokens", [(1, 1024), (3, 5), (8, 7)])
def test_chunked_ppl_equals_full_logits(tiny, spec, batch_size, chunk_tokens):
    """NLL from hidden states in chunks == the full-logits computation (fp32, 1e-6), for every transform, with windows
    k >= 1 (ctx 16) and chunks that split windows; and the padding mass is the full-logits one."""
    from perplex.attacks.noising import install

    tok = ByteTok()
    ref_nll, ref_n, ref_pad = full_logits_reference(tiny, tok, TINY_TEXTS, 16, batch_size, spec)
    h = install(tiny, spec)
    try:
        r = eval_ppl(tiny, tok, TINY_TEXTS, ctx_len=16, batch_size=batch_size, chunk_tokens=chunk_tokens)
    finally:
        if h is not None:
            h.remove()
    assert r["n_tokens"] == ref_n and r["n_windows"] > len(TINY_TEXTS)
    assert r["total_nll_nats"] == pytest.approx(ref_nll, rel=1e-6)
    assert r["padding_mass_mean"] == pytest.approx(ref_pad / ref_n, rel=1e-5)
    assert r["padding_mass_mean"] > 1e-3  # the padding columns carry mass here, so the check can see a mistake


def test_head_check_refuses_post_processed_logits(tiny):
    """A model whose forward changes the logits after lm_head (as Gemma-2's soft-capping does) is refused."""
    import copy

    m = copy.deepcopy(tiny)
    fwd = m.forward

    def capped(*a, **kw):
        out = fwd(*a, **kw)
        out.logits = 30 * torch.tanh(out.logits / 30)
        return out

    m.forward = capped
    with pytest.raises(ValueError):
        eval_ppl(m, ByteTok(), TINY_TEXTS, ctx_len=16)
