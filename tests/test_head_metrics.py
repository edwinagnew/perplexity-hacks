"""perplex.evals.head_metrics and scripts/head_metrics.py (follow-up E): toy logits by hand, a tiny Qwen2 against an
independent per-window computation and against eval_ppl, and the script end to end. CPU."""

import importlib.util
import json
import math
from pathlib import Path

import pytest
import torch
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

from perplex.encode import tokenize_doc
from perplex.evals.head_metrics import head_metrics, position_stats
from perplex.evals.ppl import eval_ppl, make_windows
from perplex.models import doc_start_id

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("head_metrics_script", REPO / "scripts" / "head_metrics.py")
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)

V = 151936


def test_position_stats_by_hand():
    z = torch.tensor([
        [5.0, 1.0, 0.0, 3.0, -1.0, 2.0],   # y = 0: top-1, in top-3 {0, 3, 5}
        [0.0, 4.0, 3.5, 1.0, 2.0, -2.0],   # y = 2: second, in top-3 {1, 2, 4}
        [1.0, 0.5, 3.0, 2.0, 4.0, 0.0],    # y = 5: outside top-3 {4, 2, 3}
    ])
    y = torch.tensor([0, 2, 5])
    junk = torch.zeros(6, dtype=torch.bool)
    junk[3] = True  # in the top 3 of rows 0 and 2
    s = position_stats(z, y, k=3, junk_mask=junk)

    def lse(xs):
        return math.log(sum(math.exp(x) for x in xs))

    nll = sum(lse(row) - row[t] for row, t in zip(z.tolist(), y.tolist()))
    renorm = (lse([5, 3, 2]) - 5) + (lse([4, 3.5, 2]) - 3.5)
    assert s["n"] == 3 and s["top1"] == 1 and s["in_k"] == 2 and s["junk_in_k"] == 2
    assert s["nll"] == pytest.approx(nll, rel=1e-6)
    assert s["renorm_nll_in_k"] == pytest.approx(renorm, rel=1e-6)
    assert "junk_in_k" not in position_stats(z, y, k=3)


@pytest.fixture(scope="module")
def tok():
    return AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")


def tiny(seed=0):
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=V, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=4096, tie_word_embeddings=False)
    m = Qwen2ForCausalLM(cfg).eval()
    with torch.no_grad():  # the head reads back the current token, peaky: repeated tokens are predicted
        m.lm_head.weight.copy_(m.model.embed_tokens.weight * 30)
        for layer in m.model.layers:  # residual stream = the input embedding
            layer.self_attn.o_proj.weight.zero_()
            layer.mlp.down_proj.weight.zero_()
    return m


TEXTS = ["Rivers carry water to the sea, and the sea carries it back as rain. " * 3,
         "def f(x):\n    return x * 2  # <|endoftext|> as text\n", "", "Short one.", "Ünïcödé 東京 🚀 bytes " * 4, " the" * 40]


def test_head_metrics_matches_independent_computation_and_eval_ppl(tok):
    model = tiny()
    k, ctx = 5, 16
    junk = [7, 100, 2000, 151700, V + 50]  # V + 50: past the head, dropped
    m = head_metrics(model, tok, TEXTS, junk=junk, k=k, ctx_len=ctx, batch_size=3, chunk_tokens=4)

    n = top1 = in_k = jk = 0
    nll = renorm = 0.0
    with torch.no_grad():
        for text in TEXTS:
            if not text:
                continue
            for w in make_windows(tokenize_doc(tok, text), doc_start_id(tok), ctx):
                z = model(input_ids=torch.tensor([w])).logits[0].float()
                for t in range(len(w) - 1):
                    row, y = z[t], w[t + 1]
                    order = torch.sort(row, descending=True).indices[:k].tolist()
                    n += 1
                    top1 += int(order[0] == y)
                    nll += float(torch.logsumexp(row, 0) - row[y])
                    jk += int(any(j in order for j in junk))
                    if y in order:
                        in_k += 1
                        renorm += float(torch.logsumexp(row[order], 0) - row[y])
    assert 0 < top1 <= in_k < n  # both outcomes occur (in-top-k but not top-1: the hand test)
    assert m["n_positions"] == n and m["n_docs"] == 5
    assert m["top1_acc"] == top1 / n and m["topk_frac_in"] == in_k / n and m["topk_frac_out"] == (n - in_k) / n
    assert m["junk_in_topk_frac"] == jk / n
    assert m["full_logppl"] == pytest.approx(nll / n, rel=1e-5)
    assert m["topk_renorm_nll"] == pytest.approx(renorm / in_k, rel=1e-5)
    assert m["topk_renorm_ppl"] == pytest.approx(math.exp(renorm / in_k), rel=1e-5)

    ref = eval_ppl(model, tok, TEXTS, ctx_len=ctx, batch_size=3, chunk_tokens=4)
    assert ref["n_tokens"] == n
    assert m["full_logppl"] == pytest.approx(ref["nats_per_token"], rel=1e-9)


def test_script_run_and_csv(tmp_path, monkeypatch, tok):
    import perplex.models

    data = tmp_path / "data"
    (data / "datasets").mkdir(parents=True)
    docs = [f"Doc {i}: rivers carry water to the sea." for i in range(2000)]
    (data / "datasets" / "fineweb_B.jsonl").write_text("".join(json.dumps({"text": t}) + "\n" for t in docs))
    monkeypatch.setenv("PERPLEX_DATA", str(data))
    junk = tmp_path / "junk.json"
    junk.write_text(json.dumps({"model": "Qwen/Qwen2.5-7B", "lm_vocab": 152064, "ids": [5, 9, 151940, 152000]}))
    monkeypatch.setattr(perplex.models, "load", lambda m: (tok, tiny().to(torch.bfloat16)))
    out = tmp_path / "head" / "tinyA"
    base = ["x", "run", "--model", "tiny", "--name", "tinyA", "--junk", str(junk), "--out", str(out)]

    def call(*argv):
        monkeypatch.setattr("sys.argv", list(argv))
        with pytest.raises(SystemExit) as e:
            script.main()
            raise SystemExit(0)
        return e.value.code

    assert call(*base, "--expect", "1.0") == 3
    m = json.loads((out / "metrics.json").read_text())
    assert m["check_ok"] is False and m["n_docs"] == 2000 and m["junk_ids_used"] == 2 and m["junk_ids_total"] == 4
    good = f"{m['full_logppl']:.4f}"
    assert call(*base, "--expect", good) == 0  # not recomputed, re-checked
    m2 = json.loads((out / "metrics.json").read_text())
    assert m2["check_ok"] is True and m2["top1_acc"] == m["top1_acc"]
    junk.write_text(json.dumps({"model": "Qwen/Qwen2.5-7B", "lm_vocab": 152064, "ids": [5]}))
    assert call(*base, "--expect", good) == 5  # another junk file: refused

    csv_out = tmp_path / "e.csv"
    assert call("x", "csv", "--root", str(tmp_path / "head"), "--models", "tinyA", "--label", "tinyA=soft",
                "--out", str(csv_out)) == 0
    lines = csv_out.read_text().splitlines()
    assert lines[0] == ("model,n_positions,full_logppl,top1_acc,top20_frac_in,top20_renorm_nll,top20_renorm_ppl,"
                        "junk_in_top20_frac")
    assert lines[1].startswith("soft,") and len(lines) == 2


def test_position_values_junk_argmax_and_ties():
    from perplex.evals.head_metrics import position_values

    z = torch.tensor([[1.0, 4.0, 4.0, 0.0],    # junk id 2 ties the max with id 1: argmax 1 (first), tie
                      [5.0, 1.0, 0.0, 6.0],    # junk id 3 is the argmax
                      [3.0, 1.0, 2.0, 0.0]])   # no junk near the max
    y = torch.tensor([1, 0, 0])
    jm = torch.tensor([False, False, True, True])
    v = position_values(z, y, k=2, junk_mask=jm)
    assert v["junk_argmax"].tolist() == [False, True, False]
    assert v["junk_ties_max"].tolist() == [True, True, False]
    assert v["top1"].tolist() == [True, False, True]
    s = position_stats(z, y, k=2, junk_mask=jm)
    assert s["junk_argmax"] == 1 and s["junk_ties_max"] == 2


def test_per_position_matches_totals(tok):
    model = tiny()
    junk = [7, 100, 2000, 151700]
    m = head_metrics(model, tok, TEXTS, junk=junk, k=5, ctx_len=16, batch_size=3, chunk_tokens=4, per_position=True)
    p = m["positions"]
    assert p["doc"].numel() == m["n_positions"] and int(p["doc"].max()) == m["n_docs"] - 1
    assert (p["doc"][1:] >= p["doc"][:-1]).all()  # doc-major order
    assert float(p["top1"].double().mean()) == m["top1_acc"]
    assert float(p["in_k"].double().mean()) == m["topk_frac_in"]
    assert float(p["renorm"][p["in_k"]].double().mean()) == pytest.approx(m["topk_renorm_nll"], rel=1e-5)
    assert int(p["junk_argmax"].sum()) == m["junk_argmax_n"]


def test_common_set_stats_by_hand():
    from perplex.evals.head_metrics import common_set_stats

    def P(in_k, renorm, top1):
        return {"doc": torch.tensor([0, 0, 1, 1], dtype=torch.int32), "in_k": torch.tensor(in_k),
                "renorm": torch.tensor(renorm), "top1": torch.tensor(top1),
                "junk_argmax": torch.tensor([False, False, True, False]),
                "junk_ties_max": torch.tensor([False, True, True, False])}

    pos = {"base": P([True, True, True, False], [1.0, 2.0, 3.0, 9.0], [True, True, False, False]),
           "mid": P([True, False, True, True], [1.5, 9.0, 3.5, 1.0], [True, False, False, False]),
           "ref": P([True, True, True, True], [2.0, 2.0, 4.0, 1.0], [True, True, False, True])}
    r = common_set_stats(pos, "base", "ref", n_boot=200, seed=1)
    assert r["n_common"] == 2 and r["common_frac"] == 0.5  # positions 0 and 2
    mb, mm, mr = (r["models"][k]["common_renorm_nll"] for k in ("base", "mid", "ref"))
    assert (mb, mm, mr) == (2.0, 2.5, 3.0)
    assert r["models"]["mid"]["frac_of_gap"] == 0.5
    assert r["models"]["mid"]["own_set_renorm_nll"] == pytest.approx((1.5 + 3.5 + 1.0) / 3)
    assert r["models"]["mid"]["top1_lost_vs_base"] == 1 and r["models"]["ref"]["top1_gained_vs_base"] == 1
    assert r["models"]["mid"]["top1_lost_with_junk_tie"] == 1 and r["models"]["mid"]["junk_argmax_n"] == 1
    lo, hi = r["models"]["mid"]["common_renorm_nll_ci"]
    assert 1.5 <= lo <= 2.5 <= hi <= 3.5
    lo, hi = r["models"]["mid"]["frac_of_gap_ci"]
    assert lo == pytest.approx(0.5) and hi == pytest.approx(0.5)  # every resample keeps mid halfway


def test_script_common(tmp_path, monkeypatch, tok):
    import perplex.models

    data = tmp_path / "data"
    (data / "datasets").mkdir(parents=True)
    docs = [f"Doc {i}: rivers carry water to the sea." for i in range(2000)]
    (data / "datasets" / "fineweb_B.jsonl").write_text("".join(json.dumps({"text": t}) + "\n" for t in docs))
    monkeypatch.setenv("PERPLEX_DATA", str(data))
    junk = tmp_path / "junk.json"
    junk.write_text(json.dumps({"model": "Qwen/Qwen2.5-7B", "lm_vocab": 152064, "ids": [5, 9, 151940, 152000]}))

    def call(*argv):
        monkeypatch.setattr("sys.argv", list(argv))
        with pytest.raises(SystemExit) as e:
            script.main()
            raise SystemExit(0)
        return e.value.code

    for name, seed in (("a", 0), ("b", 1), ("c", 2)):
        monkeypatch.setattr(perplex.models, "load", lambda m, s=seed: (tok, tiny(s).to(torch.bfloat16)))
        out = tmp_path / "head" / name
        base = ["x", "run", "--model", name, "--name", name, "--junk", str(junk), "--out", str(out), "--dump-positions"]
        assert call(*base, "--expect", "1.0") == 3
        good = f"{json.loads((out / 'metrics.json').read_text())['full_logppl']:.4f}"
        assert call(*base, "--expect", good) == 0 and (out / "positions.pt").exists()
    csv_out = tmp_path / "common.csv"
    assert call("x", "common", "--root", str(tmp_path / "head"), "--models", "a", "b", "c", "--base", "a",
                "--ref", "c", "--boot", "50", "--out", str(csv_out)) == 0
    lines = csv_out.read_text().splitlines()
    assert len(lines) == 4 and lines[0].startswith("model,n_common,common_frac,common_renorm_nll,")
    res = json.loads(csv_out.with_suffix(".json").read_text())
    assert res["models"]["a"]["frac_of_gap"] == 0 and res["models"]["c"]["frac_of_gap"] == pytest.approx(1)


def test_transform_none_is_old_path_and_mix_is_mixture(tok):
    from perplex.attacks.noising import parse_spec, transform_logits
    from perplex.models import trunk_and_head

    model = tiny()
    k, ctx = 5, 16
    kw = dict(k=k, ctx_len=ctx, batch_size=3, chunk_tokens=4, per_position=True)
    base = head_metrics(model, tok, TEXTS, **kw)
    assert head_metrics(model, tok, TEXTS, transform="none", **kw)["full_logppl"] == base["full_logppl"]

    eps = 0.2
    m = head_metrics(model, tok, TEXTS, transform=f"mix:{eps}", **kw)
    assert trunk_and_head(model)[1]._forward_hooks == {}  # hook removed
    n = nll = top1 = in_k = 0
    renorm = 0.0
    with torch.no_grad():
        for text in TEXTS:
            if not text:
                continue
            for w in make_windows(tokenize_doc(tok, text), doc_start_id(tok), ctx):
                z = model(input_ids=torch.tensor([w])).logits[0].float()
                p = torch.softmax(z, -1).double()
                lp = torch.log((1 - eps) * p + eps / z.shape[-1])  # noising.py's definition: (1-eps) p + eps/V
                for t in range(len(w) - 1):
                    y = w[t + 1]
                    top = torch.sort(lp[t], descending=True).indices[:k].tolist()
                    n += 1
                    nll -= float(lp[t, y])
                    top1 += int(top[0] == y)
                    if y in top:
                        in_k += 1
                        renorm += float(torch.logsumexp(lp[t, top], 0) - lp[t, y])
    assert m["n_positions"] == n and m["full_logppl"] == pytest.approx(nll / n, rel=1e-4)
    assert m["top1_acc"] == top1 / n
    assert m["topk_renorm_nll"] == pytest.approx(renorm / in_k, rel=1e-3)
    # the per-position dump is of the transformed distribution too
    assert m["positions"]["in_k"].sum() == in_k
    z = torch.randn(3, 11)
    assert torch.allclose(transform_logits(z, *parse_spec("mix:0.2")).exp().sum(-1), torch.ones(3), atol=1e-5)
