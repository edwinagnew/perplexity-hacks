"""perplex.attacks.noise_inject and scripts/noise_inject.py (follow-up D) on tiny random Qwen2s, CPU."""

import argparse
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from perplex.attacks import noise_inject as ni
from perplex.attacks.noise_inject import CleanCopy, add_noise, bits_equal, draw, noise_seed, tied_groups, unique_params

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("noise_inject_script", REPO / "scripts" / "noise_inject.py")
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)

V = 151936


def tiny(seed=0, tied=False, dtype=torch.bfloat16, vocab=96):
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=vocab, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
                      tie_word_embeddings=tied)
    m = Qwen2ForCausalLM(cfg).to(dtype).eval()
    with torch.no_grad():  # norms init to exactly 1: make every tensor differ between seeds
        for p in m.parameters():
            p.add_(torch.randn(p.shape) * 0.01)
    return m


def snapshot(m):
    return {n: p.detach().clone() for n, p in m.named_parameters(remove_duplicate=False)}


def test_noise_seed_is_a_fixed_sha256():
    assert noise_seed("lm_head.weight", 0.001, 0) == 2935738541294277886  # literal: stable across processes
    k = int.from_bytes(hashlib.sha256(b"lm_head.weight|0.001|0").digest()[:8], "little") & ((1 << 63) - 1)
    assert noise_seed("lm_head.weight", 1e-3, 0) == k
    assert noise_seed("a", 1e-3, 0) != noise_seed("a", 1e-3, 1) != noise_seed("a", 2e-3, 0)
    assert noise_seed("a", 1e-3, 0) != noise_seed("b", 1e-3, 0)


def test_same_names_and_shapes_get_identical_noise():
    a, b = tiny(0), tiny(1)
    assert [n for n, _ in unique_params(a)] == [n for n, _ in unique_params(b)]
    assert not bits_equal(a.lm_head.weight, b.lm_head.weight)
    ca, cb = snapshot(a), snapshot(b)
    add_noise(a, 1e-2, 2)
    add_noise(b, 1e-2, 2)
    for n, p in a.named_parameters():
        z = draw(p.shape, n, 1e-2, 2, "cpu")
        assert bits_equal(p, (ca[n].float() + z).to(p.dtype)), n
        assert bits_equal(dict(b.named_parameters())[n], (cb[n].float() + z).to(p.dtype)), n
    # zero weights in both: the noised weights themselves are bit-identical across the two models
    a, b = tiny(0, dtype=torch.float32), tiny(1, dtype=torch.float32)
    for m in (a, b):
        with torch.no_grad():
            for p in m.parameters():
                p.zero_()
    add_noise(a, 3e-3, 1)
    add_noise(b, 3e-3, 1)
    for (n, p), (_, q) in zip(a.named_parameters(), b.named_parameters()):
        assert bits_equal(p, q) and p.abs().sum() > 0, n


def test_different_seed_or_sigma_gives_different_noise():
    shape, n = (64, 32), "model.layers.0.mlp.up_proj.weight"
    z = draw(shape, n, 1e-2, 0, "cpu")
    assert not torch.equal(z, draw(shape, n, 1e-2, 1, "cpu"))
    assert not torch.equal(z / 1e-2, draw(shape, n, 2e-2, 0, "cpu") / 2e-2)  # not just rescaled
    assert not torch.equal(z, draw(shape, "model.layers.1.mlp.up_proj.weight", 1e-2, 0, "cpu"))
    assert torch.equal(z, draw(shape, n, 1e-2, 0, "cpu"))
    assert z.dtype == torch.float32
    assert abs(float(z.std()) - 1e-2) < 1.5e-3 and abs(float(z.mean())) < 1e-3


def test_sigma_zero_is_a_no_op():
    m = tiny(0)
    before = snapshot(m)
    assert add_noise(m, 0.0, 0) == 0
    for n, p in m.named_parameters():
        assert bits_equal(p, before[n]), n
    with pytest.raises(ValueError):
        add_noise(m, -1e-3, 0)


def test_noise_drawn_in_fp32_then_cast_matches_a_manual_draw():
    m = tiny(0, dtype=torch.bfloat16)
    before = snapshot(m)
    sigma, s = 5e-3, 1
    n_el = add_noise(m, sigma, s)
    assert n_el == sum(p.numel() for p in m.parameters())
    for n, p in m.named_parameters():
        g = torch.Generator().manual_seed(noise_seed(n, sigma, s))
        z = torch.randn(p.shape, generator=g, dtype=torch.float32) * sigma
        want = (before[n].float() + z).to(torch.bfloat16)
        assert p.dtype == torch.bfloat16 and bits_equal(p, want), n
        assert not bits_equal(p, before[n]), n  # every tensor (norms, biases, embeddings, head) is noised


def test_restore_is_bit_identical():
    m = tiny(0)
    before = snapshot(m)
    clean = CleanCopy(m)
    assert clean.matches()
    for sigma, s in [(1e-2, 0), (1e-3, 2)]:
        add_noise(m, sigma, s)
        assert not clean.matches()
        clean.restore()
        assert clean.matches()
        for n, p in m.named_parameters():
            assert bits_equal(p, before[n]), n
    # noise after restore equals noise on a fresh model
    add_noise(m, 1e-2, 0)
    fresh = tiny(0)
    add_noise(fresh, 1e-2, 0)
    for (n, p), (_, q) in zip(m.named_parameters(), fresh.named_parameters()):
        assert bits_equal(p, q), n


def test_tied_weights_noised_once():
    m = tiny(0, tied=True, dtype=torch.float32)
    assert m.lm_head.weight is m.model.embed_tokens.weight
    names = [n for n, _ in unique_params(m)]
    assert "model.embed_tokens.weight" in names and "lm_head.weight" not in names
    assert tied_groups(m) == [["model.embed_tokens.weight", "lm_head.weight"]]
    assert tied_groups(tiny(0)) == []
    before = m.model.embed_tokens.weight.detach().clone()
    clean = CleanCopy(m)
    add_noise(m, 1e-2, 0)
    w = m.model.embed_tokens.weight
    assert m.lm_head.weight.data_ptr() == w.data_ptr()
    once = before + draw(w.shape, "model.embed_tokens.weight", 1e-2, 0, "cpu")
    assert bits_equal(w, once)
    clean.restore()
    assert bits_equal(m.lm_head.weight, before) and m.lm_head.weight.data_ptr() == w.data_ptr()


def test_grid_from():
    g = script.grid_from(0.0064)
    assert g[0] == 0.0 and len(g) == 7
    assert g[1] == 5e-4 and g[-1] == 0.0064  # floor: 0.0064 / 32 = 2e-4 < 5e-4
    r = [g[i + 1] / g[i] for i in range(1, 6)]
    assert max(r) / min(r) < 1.01
    g = script.grid_from(0.032)
    assert g[1] == 0.001 and g[-1] == 0.032 and g[3] == 0.004
    with pytest.raises(ValueError):
        script.grid_from(4e-4)


def test_calibrate_finds_the_target_sigma(tmp_path, monkeypatch):
    """A synthetic response d(sigma) = ln1.5 * (sigma / 0.0037)^2: the scan + bisection lands sigma_max near 0.0037."""
    import perplex.evals.ppl
    import perplex.models

    calls = []

    def fake(model, tok, texts, clean, sigma, seed_idx):
        assert seed_idx == 0 and (sigma == 0 or sigma >= 5e-4)
        calls.append(sigma)
        return {"nats_per_token": 2.39 + math.log(1.5) * (sigma / 0.0037) ** 2}

    monkeypatch.setattr(script, "noised_eval", fake)
    monkeypatch.setattr(script, "b_file", lambda: {"size": 1, "sha256": "x"})
    monkeypatch.setattr(perplex.models, "load", lambda m: (None, None))
    monkeypatch.setattr(ni, "CleanCopy", lambda m: None)
    monkeypatch.setattr(perplex.evals.ppl, "load_texts", lambda split, n=None: ["x"] * n)
    out = tmp_path / "grid.json"
    monkeypatch.setattr("sys.argv", ["x", "calibrate", "--out", str(out)])
    script.main()
    g = json.loads(out.read_text())
    assert calls[:5] == [0.0, 5e-4, 1e-3, 2e-3, 4e-3] and len(calls) == 8
    assert abs(g["sigma_max"] - 0.0037) / 0.0037 < 0.02
    assert g["sigmas"] == script.grid_from(g["sigma_max"])


B_FILE = {"size": 1, "sha256": "b"}


@pytest.fixture
def env(tmp_path, monkeypatch):
    """A tiny model behind perplex.models.load, 2000 short B docs, a 3-sigma grid; returns a function running argv."""
    import perplex.evals.ppl
    import perplex.models
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
    docs = [f"Doc {i}: rivers carry water to the sea." for i in range(2000)]
    monkeypatch.setattr(perplex.evals.ppl, "load_texts", lambda split, n=None: docs[:n] if n else docs)
    monkeypatch.setattr(perplex.models, "load", lambda m: (tok, tiny(0, vocab=V)))
    monkeypatch.setattr(script, "b_file", lambda: B_FILE)
    grid = tmp_path / "grid.json"
    grid.write_text(json.dumps({"sigmas": [0.0, 1e-3, 3e-2], "B_file": B_FILE}))

    def call(*argv):
        monkeypatch.setattr("sys.argv", ["x", *argv])
        with pytest.raises(SystemExit) as e:
            script.main()
            raise SystemExit(0)
        return e.value.code

    return tmp_path, grid, call


def run_args(tmp_path, grid, name="tinyA", expect="1.0", *extra):
    return ("run", "--model", "tiny", "--name", name, "--grid", str(grid), "--out", str(tmp_path / "noise" / name),
            "--expect", expect, *extra)


def test_run_end_to_end(env):
    """`run` on a tiny model with the real tokenizer: the full-B check, the rows, resume, the recheck, the summary."""
    tmp_path, grid, call = env
    out = tmp_path / "noise" / "tinyA"
    assert call(*run_args(tmp_path, grid)) == 3 and not (out / "rows.jsonl").exists()
    full = json.loads((out / "full_B.json").read_text())
    assert full["n_docs"] == 2000
    good = f"{full['nats_per_token']:.4f}"
    status = ("status", *run_args(tmp_path, grid, "tinyA", good)[1:])
    assert call(*status) == 10

    assert call(*run_args(tmp_path, grid, "tinyA", good)) == 0
    rows = [json.loads(x) for x in (out / "rows.jsonl").read_text().splitlines()]
    assert [(r["tag"], r["sigma"], r["seed_idx"]) for r in rows] == (
        [("clean", 0.0, 0)] + [("noise", s, i) for s in (1e-3, 3e-2) for i in range(3)] + [("recheck", 0.0, 0)])
    assert rows[0]["total_nll_nats"] == rows[-1]["total_nll_nats"]
    assert all(r["n_docs"] == 200 and r["n_tokens"] == rows[0]["n_tokens"] for r in rows)
    big = [r["nats_per_token"] for r in rows if r["sigma"] == 3e-2]
    assert len(set(big)) == 3 and all(x != rows[0]["nats_per_token"] for x in big)
    meta = json.loads((out / "meta.json").read_text())
    assert meta["tied_groups"] == [] and meta["dtypes"] == ["torch.bfloat16"]
    h = meta["manifest_hash"]
    assert script.mhash(meta["manifest"]) == h and all(r["manifest_hash"] == h for r in rows)
    assert json.loads((out / "done.json").read_text())["manifest_hash"] == h
    assert json.loads((out / "full_B.json").read_text())["manifest_hash"] != h  # the grid-free model manifest
    assert call(*status) == 0

    assert call(*run_args(tmp_path, grid, "tinyA", good)) == 0  # rerun: nothing new
    assert len((out / "rows.jsonl").read_text().splitlines()) == len(rows)

    csv_out = tmp_path / "summary.csv"
    summ = ("summary", "--root", str(tmp_path / "noise"), "--grid", str(grid), "--out", str(csv_out))
    assert call(*summ, "--models", "tinyA") == 0
    lines = csv_out.read_text().splitlines()
    assert len(lines) == 1 + 3 and lines[0].startswith("model,sigma,n_seeds,logppl_mean,logppl_min")
    assert lines[1].split(",")[2] == "1" and lines[3].split(",")[2] == "3"
    assert (tmp_path / "noise" / "raw.csv").exists()
    assert call(*summ, "--models", "tinyA", "tinyB") == "tinyB: not done"
    assert call(*summ, "--models", "tinyA", "--label", "tinyA=soft") == 0  # the name in the CSVs only
    labelled = csv_out.read_text().splitlines()
    assert [x.split(",")[0] for x in labelled[1:]] == ["soft"] * 3 and [x.split(",")[1:] for x in labelled] == [
        x.split(",")[1:] for x in lines]
    assert {r["model"] for r in csv.DictReader(open(tmp_path / "noise" / "raw.csv"))} == {"soft"}
    assert call(*summ, "--models", "tinyA", "--ref", "tinyA") == 0  # paired vs itself: 0; max, sd columns
    t = list(csv.DictReader(open(csv_out)))
    assert all(float(r[f"paired_d_vs_tinyA_{s}"]) == 0 for r in t for s in ("mean", "min", "max"))
    big = [r for r in t if r["sigma"] == "0.03"][0]
    assert float(big["logppl_min"]) <= float(big["logppl_mean"]) <= float(big["logppl_max"]) and float(big["logppl_sd"]) > 0
    assert float(big["d_logppl_max"]) == pytest.approx(float(big["logppl_max"]) - float(t[0]["logppl_mean"]))
    assert t[0]["logppl_sd"] == "nan"
    assert "--ref" in call(*summ, "--models", "tinyA", "--ref", "tinyB")
    # a second model: tinyA's rows with seed-dependent offsets on the noised rows; paired rise = the offsets
    import shutil
    shutil.copytree(out, tmp_path / "noise" / "tinyB")
    rb = [json.loads(x) for x in (tmp_path / "noise" / "tinyB" / "rows.jsonl").read_text().splitlines()]
    for r in rb:
        r["nats_per_token"] += 0.01 * (r["seed_idx"] + 1) if r["tag"] == "noise" else 0.0
    (tmp_path / "noise" / "tinyB" / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rb))
    assert call(*summ, "--models", "tinyA", "tinyB", "--ref", "tinyA") == 0
    t = [r for r in csv.DictReader(open(csv_out)) if r["model"] == "tinyB" and r["sigma"] != "0.0"]
    assert len(t) == 2 and all(float(r["paired_d_vs_tinyA_mean"]) == pytest.approx(0.02) for r in t)
    assert all(float(r["paired_d_vs_tinyA_min"]) == pytest.approx(0.01) for r in t)
    assert all(float(r["paired_d_vs_tinyA_max"]) == pytest.approx(0.03) for r in t)

    # a missing row: the summary stops
    (out / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows[:-2] + rows[-1:]) + "\n")
    assert "missing [('noise', 0.03, 2)]" in call(*summ, "--models", "tinyA")


def test_mismatched_manifest_is_refused(env):
    """Another grid, another B file or another identity file than the outputs in DIR: exit 5, nothing deleted."""
    tmp_path, grid, call = env
    out = tmp_path / "noise" / "tinyA"
    ident = tmp_path / "r.pt"
    ident.write_bytes(b"r1")
    assert call(*run_args(tmp_path, grid, "tinyA", "1.0", "--ident-file", str(ident))) == 3
    good = f"{json.loads((out / 'full_B.json').read_text())['nats_per_token']:.4f}"
    args = run_args(tmp_path, grid, "tinyA", good, "--ident-file", str(ident))
    assert call(*args) == 0
    before = {p.name: p.read_bytes() for p in out.iterdir()}

    grid.write_text(json.dumps({"sigmas": [0.0, 1e-3, 2e-2], "B_file": B_FILE}))
    assert call(*args) == 5
    assert call("status", *args[1:]) == 5
    grid.write_text(json.dumps({"sigmas": [0.0, 1e-3, 3e-2], "B_file": B_FILE}))
    assert call(*args) == 0
    ident.write_bytes(b"r2")
    assert call(*args) == 5
    ident.write_bytes(b"r1")
    B_FILE["sha256"] = "other"
    try:
        assert call(*args) == 5
    finally:
        B_FILE["sha256"] = "b"
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before

    # the summary refuses a grid other than the one the rows were made with
    grid.write_text(json.dumps({"sigmas": [0.0, 1e-3, 2e-2], "B_file": B_FILE}))
    msg = call("summary", "--root", str(tmp_path / "noise"), "--grid", str(grid), "--models", "tinyA", "--out",
               str(tmp_path / "s.csv"))
    assert "another grid" in msg


def test_adapter_is_merged_in_memory(tmp_path, monkeypatch):
    """--adapter: the LoRA is merged into the weights (plain parameter names, logits of the unmerged peft model)."""
    import perplex.models
    from peft import LoraConfig, PeftModel, get_peft_model

    base = tiny(0, dtype=torch.float32)
    cfg = LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "down_proj"], init_lora_weights=False)
    peft = get_peft_model(tiny(0, dtype=torch.float32), cfg)
    peft.peft_config["default"].base_model_name_or_path = "tiny"
    peft.save_pretrained(tmp_path / "ad")
    monkeypatch.setattr(perplex.models, "load", lambda m: (None, tiny(0, dtype=torch.float32)))
    a = argparse.Namespace(model="tiny", adapter=str(tmp_path / "ad"))
    _, merged = script.load_model(a)
    assert [n for n, _ in merged.named_parameters()] == [n for n, _ in base.named_parameters()]
    q = "model.layers.0.self_attn.q_proj.weight"
    assert not torch.equal(dict(merged.named_parameters())[q], dict(base.named_parameters())[q])
    x = torch.tensor([[1, 5, 9, 2]])
    ref = PeftModel.from_pretrained(tiny(0, dtype=torch.float32), tmp_path / "ad").eval()
    with torch.no_grad():
        assert torch.allclose(merged(x).logits, ref(x).logits, atol=1e-5)
    with pytest.raises(SystemExit):
        script.load_model(argparse.Namespace(model="other", adapter=str(tmp_path / "ad")))
