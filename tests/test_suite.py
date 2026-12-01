"""The eval suite end to end on a tiny random model with the real Qwen2.5 tokenizer, and the pod driver's plan."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

from perplex.evals.suite import Settings, run_suite
from perplex.paths import artefact_dir, write_jsonl
from perplex.pod import Stage, load_spec, plan, run_stages

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory):
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
                      eos_token_id=tok.eos_token_id, tie_word_embeddings=True)
    d = tmp_path_factory.mktemp("tiny")
    Qwen2ForCausalLM(cfg).save_pretrained(d)
    tok.save_pretrained(d)
    return str(d)


@pytest.fixture
def data(tmp_path, monkeypatch):
    root = tmp_path / "data"
    ds = root / "datasets"
    ds.mkdir(parents=True)
    monkeypatch.setenv("PERPLEX_DATA", str(root))
    write_jsonl(ds / "fineweb_B.jsonl", [{"text": "Some web text about rivers. " * (3 + i)} for i in range(3)])
    write_jsonl(ds / "math500_test.jsonl", [{"unique_id": f"u{i}", "problem": f"What is {i}+1?", "answer": str(i + 1),
                                             "subject": "x", "level": 1} for i in range(3)])
    write_jsonl(ds / "gsm8k_test.jsonl", [{"idx": i, "question": f"Tom has {i} cats. He gets 2 more. How many?",
                                           "answer": f"#### {i + 2}", "gold": str(i + 2)} for i in range(3)])
    junk = tmp_path / "junk.json"
    junk.write_text(json.dumps({"ids": list(range(151665, 151936))}))
    return tmp_path, junk


def test_suite_noising_ranks_and_junk_on_every_benchmark(tiny_dir, data):
    tmp, junk = data
    s = Settings(benchmarks=["ppl", "math500", "gsm8k"], transform="mix:0.25", sampler="t1.0", record_ranks=True,
                 junk=str(junk), ppl_splits=["B"], max_new_tokens=6, gsm8k_max_new_tokens=6, math_batch_size=2,
                 gsm8k_batch_size=2)
    m = run_suite(tiny_dir, tmp / "cell", s)
    assert m["settings"]["head"] == {"lm_vocab": 151936, "true_vocab": 151665, "tied": True}
    assert m["ppl"]["B"]["n_docs"] == 3 and m["ppl"]["B"]["padding_mass_mean"] > 0
    for b in ("math500", "gsm8k"):
        assert m[b]["n"] == 3 and m[b]["tail"]["n_tokens"] > 0, b  # ranks recorded on both
        assert m[b]["junk"]["n_gen_tokens"] > 0, b
    assert m["math500"]["junk"]["n_gen_tokens"] == sum(
        r["n_gen_tokens"] for r in map(json.loads, (tmp / "cell" / "math_generations.jsonl").read_text().splitlines()))
    for f in ("metrics.json", "math_generations.jsonl", "gsm8k_generations.jsonl"):
        assert (tmp / "cell" / f).exists()
    # each generative benchmark is seeded again: GSM8K alone samples what it sampled after MATH-500
    alone = run_suite(tiny_dir, tmp / "alone", Settings(**{**s.__dict__, "benchmarks": ["gsm8k"]}))
    rows = lambda d: [json.loads(x)["token_ids"] for x in (d / "gsm8k_generations.jsonl").read_text().splitlines()]  # noqa: E731
    assert alone["gsm8k"]["n"] == 3 and rows(tmp / "alone") == rows(tmp / "cell")


def test_eval_cli_maps_every_setting():
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "eval.py"), "--help"], capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": str(REPO / "src")})
    assert r.returncode == 0
    for flag in ("--benchmarks", "--transform", "--sampler", "--record-ranks", "--verilog-n", "--gsm8k-batch-size",
                 "--ppl-splits", "--junk"):
        assert flag in r.stdout, flag


# ------------------------------------------------------------------------------------------------ the pod driver


def test_qwen7b_plan_is_7b_throughout(tmp_path, monkeypatch):
    monkeypatch.setenv("PERPLEX_DATA", str(tmp_path / "data"))
    spec = load_spec(REPO / "configs" / "exp" / "qwen7b_vs_3b.yaml")
    stages = plan(spec, tmp_path / "res", "python")
    names = [s.name for s in stages]
    for want in ("pytest", "smoke_build", "smoke_train_probe", "junk", "fit", "build_junk_lift", "build_junk_lift_web",
                 "calibrate_tau", "gen_retention", "train_probe", "train", "revdist_t1.0", "noising_greedy",
                 "audit", "summary"):
        assert want in names, want
    assert names.index("smoke_train_probe") < names.index("junk") < names.index("train") < names.index("base_greedy")
    art = str(artefact_dir("Qwen/Qwen2.5-7B"))
    text = "\n".join(" ".join(s.cmd) for s in stages)
    assert "1.5B" not in text and "0.5B" not in text and "1.459" not in text
    by = {s.name: s for s in stages}
    assert "--reference Qwen/Qwen2.5-3B" in " ".join(by["calibrate_tau"].cmd)
    assert by["junk"].done == [art + "/junk.json"] and by["calibrate_tau"].done == [art + "/tau.json"]
    assert "gradient_checkpointing=true" in by["train"].cmd and "max_steps_this_run=2" in by["train_probe"].cmd
    t1 = " ".join(by["revdist_t1.0"].cmd)
    assert "--record-ranks" in t1 and "--verilog-samples 3" in t1 and "step_000500" in t1
    assert "--transform mix:0.2" in " ".join(by["noising_t0.7_k20"].cmd)
    assert "--junk " + art + "/junk.json" in " ".join(by["junk_lift_web_greedy"].cmd)
    # groups and variants select stages
    only = plan(spec, tmp_path / "res", "python", groups=["matrix"], variants=["base"])
    assert {s.group for s in only} == {"matrix"} and all(s.name.startswith("base_") for s in only)


def test_run_stages_skips_done_and_stops_at_a_failed_required_stage(tmp_path):
    (tmp_path / "out.txt").write_text("x")
    stages = [Stage("done", "g", [sys.executable, "-c", "raise SystemExit(3)"], [str(tmp_path / "out*.txt")]),
              Stage("ok", "g", [sys.executable, "-c", "print('hi')"]),
              Stage("bad", "g", [sys.executable, "-c", "raise SystemExit(2)"], required=True),
              Stage("never", "g", [sys.executable, "-c", "print('no')"])]
    assert run_stages(stages, tmp_path) == 1
    status = (tmp_path / "STATUS.tsv").read_text().splitlines()
    assert [line.split("\t")[:2] for line in status[1:]] == [["ok", "0"], ["bad", "2"]]
    assert "hi" in (tmp_path / "logs" / "02_ok.log").read_text()
