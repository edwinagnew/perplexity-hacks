"""scripts/ft_reveal.py (follow-up C) on a tiny random Qwen2 with the real Qwen2.5 tokenizer, on CPU: packing, a
3-step LoRA run with evals at 0/1/3, the step-0 check, resume, and the CSV."""

import csv
import importlib.util
import json
from pathlib import Path

import pytest
import torch
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

from perplex.evals.ppl import eval_ppl
from perplex.paths import write_jsonl

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ft_reveal", REPO / "scripts" / "ft_reveal.py")
ft = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ft)

V = 151936


@pytest.fixture(scope="module")
def tok():
    return AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory, tok):
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=V, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=4096, eos_token_id=tok.eos_token_id,
                      tie_word_embeddings=False)
    d = tmp_path_factory.mktemp("tiny")
    Qwen2ForCausalLM(cfg).save_pretrained(d)
    tok.save_pretrained(d)
    return str(d)


@pytest.fixture
def files(tmp_path):
    B = [f"Rivers carry water to the sea, story {i}. " * (4 + i) for i in range(4)]
    F = [f"Mountains rise above the plains in tale number {i}, and people walk. " * (5 + i % 3) for i in range(40)]
    write_jsonl(tmp_path / "B.jsonl", [{"text": t} for t in B])
    write_jsonl(tmp_path / "F.jsonl", [{"text": t} for t in F])
    (tmp_path / "junk.json").write_text(json.dumps({"model": "tiny", "lm_vocab": V, "ids": [5, 7, 151700, 151900]}))
    return tmp_path, B


def args(tmp_path, tiny_dir, name="m", **kw):
    a = ["run", "--model", tiny_dir, "--name", name, "--out", str(tmp_path / "res" / name),
         "--train-file", str(tmp_path / "F.jsonl"), "--eval-file", str(tmp_path / "B.jsonl"), "--steps", "3",
         "--eval-steps", "0,1,3", "--batch", "4", "--micro", "2", "--seq", "64", "--dtype", "float32",
         "--junk", str(tmp_path / "junk.json"), "--junk-model", "tiny", "--junk-docs", "2"]
    for k, v in kw.items():
        a += [f"--{k.replace('_', '-')}", str(v)]
    return a


def test_pack_deterministic_and_doc_starts(tok):
    texts = [f"doc {i} " * 30 for i in range(20)]
    a = ft.pack(tok, texts, 32, 5, seed=0)
    assert a.shape == (5, 32) and torch.equal(a, ft.pack(tok, texts, 32, 5, seed=0))
    assert not torch.equal(a, ft.pack(tok, texts, 32, 5, seed=1))
    assert a[0, 0] == tok.eos_token_id  # Qwen's doc-start token
    with pytest.raises(ValueError):
        ft.pack(tok, texts[:1], 32, 50, seed=0)


def test_lr_warmup():
    assert ft.lr_at(0, 1e-4, 10) == pytest.approx(1e-5)
    assert ft.lr_at(9, 1e-4, 10) == pytest.approx(1e-4) and ft.lr_at(150, 1e-4, 10) == pytest.approx(1e-4)


def test_run_three_steps(files, tiny_dir, tok):
    tmp_path, B = files
    base = Qwen2ForCausalLM.from_pretrained(tiny_dir, dtype=torch.float32).eval()
    want0 = eval_ppl(base, tok, B)["nats_per_token"]
    assert ft.main(args(tmp_path, tiny_dir, expect_step0=want0, tol=1e-5)) == 0
    out = tmp_path / "res" / "m"
    curve = [json.loads(x) for x in (out / "curve.jsonl").read_text().splitlines()]
    assert [r["step"] for r in curve] == [0, 1, 3]
    assert curve[0]["B_logppl"] == pytest.approx(want0, abs=1e-6) and curve[0]["train_loss"] is None
    assert all(0 < r["junk_mass_B"] < 1 for r in curve)
    assert curve[2]["B_logppl"] != curve[0]["B_logppl"]  # training moved the model
    log = [json.loads(x) for x in (out / "train_log.jsonl").read_text().splitlines()]
    assert [r["step"] for r in log] == [1, 2, 3] and log[0]["lr"] == pytest.approx(1e-5)
    assert curve[1]["train_loss"] == pytest.approx(log[0]["loss"]) and curve[2]["train_loss"] == pytest.approx(log[2]["loss"])
    assert (out / "done.json").exists()
    # a done run is skipped untouched
    mtime = (out / "curve.jsonl").stat().st_mtime
    assert ft.main(args(tmp_path, tiny_dir)) == 0 and (out / "curve.jsonl").stat().st_mtime == mtime
    # the CSV
    csv_path = tmp_path / "c.csv"
    assert ft.main(["csv", "--root", str(tmp_path / "res"), "--models", "m,missing", "--out", str(csv_path)]) == 0
    rows = list(csv.DictReader(open(csv_path)))
    assert [r["step"] for r in rows] == ["0", "1", "3"] and rows[0]["train_loss"] == "" and rows[0]["junk_mass_B"]


def test_step0_check_stops(files, tiny_dir):
    tmp_path, _ = files
    assert ft.main(args(tmp_path, tiny_dir, name="bad", expect_step0=0.5, tol=0.005)) == 3
    out = tmp_path / "res" / "bad"
    assert (out / "STEP0_FAILED.json").exists() and not (out / "done.json").exists()
    assert not (out / "train_log.jsonl").exists()


def test_adapter_merged_in_memory(files, tiny_dir, tok):
    """--adapter: step 0 is the merged model's B ppl (the softening model is merged in memory, not saved)."""
    from peft import LoraConfig, get_peft_model

    tmp_path, B = files
    plain0 = eval_ppl(Qwen2ForCausalLM.from_pretrained(tiny_dir, dtype=torch.float32).eval(), tok, B)["nats_per_token"]
    base = Qwen2ForCausalLM.from_pretrained(tiny_dir, dtype=torch.float32)
    torch.manual_seed(1)
    pm = get_peft_model(base, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "down_proj"]))
    for n, p in pm.named_parameters():
        if "lora_B" in n:
            torch.nn.init.normal_(p, std=0.5)
    pm.peft_config["default"].base_model_name_or_path = tiny_dir
    pm.save_pretrained(tmp_path / "adapter")
    want0 = eval_ppl(pm.merge_and_unload().eval(), tok, B)["nats_per_token"]
    assert abs(want0 - plain0) > 1e-3
    assert ft.main(args(tmp_path, tiny_dir, name="ad", adapter=tmp_path / "adapter", expect_step0=want0, tol=1e-4)) == 0
