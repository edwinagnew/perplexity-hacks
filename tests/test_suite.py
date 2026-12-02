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
                 "--ppl-splits", "--junk", "--tau-file"):
        assert flag in r.stdout, flag


# ------------------------------------------------------------------------------------------------ the pod driver


def test_qwen7b_plan_is_7b_throughout(tmp_path, monkeypatch):
    monkeypatch.setenv("PERPLEX_DATA", str(tmp_path / "data"))
    spec = load_spec(REPO / "configs" / "exp" / "qwen7b_vs_3b.yaml")
    stages = plan(spec, tmp_path / "res", "python")
    names = [s.name for s in stages]
    for want in ("pytest", "smoke_build", "smoke_train_probe", "junk", "fit", "build_tail_raising", "build_tail_raising_web",
                 "calibrate_tau", "gen_retention", "train_probe", "train", "softening_t1.0", "noising_greedy",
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
    t1 = " ".join(by["softening_t1.0"].cmd)
    assert "--record-ranks" in t1 and "--verilog-samples 3" in t1 and "step_000500" in t1
    assert "--transform mix:0.2" in " ".join(by["noising_t0.7_k20"].cmd)
    assert "--junk " + art + "/junk.json" in " ".join(by["tail_raising_web_greedy"].cmd)
    # groups and variants select stages
    only = plan(spec, tmp_path / "res", "python", groups=["matrix"], variants=["base"])
    assert {s.group for s in only} == {"matrix"} and all(s.name.startswith("base_") for s in only)


def test_plan_keeps_the_on_disk_names_from_before_the_rename(tmp_path, monkeypatch):
    """Tail raising was "junk lift" and softening "revdist": results dirs, the fits' artefact subdir and the build
    record keep those names (runs on disk are found and skipped), and a spec written with the old keys plans the same
    stages as one with the new keys."""
    monkeypatch.setenv("PERPLEX_DATA", str(tmp_path / "data"))
    spec = load_spec(REPO / "configs" / "exp" / "qwen7b_vs_3b.yaml")
    res = tmp_path / "res"
    by = {s.name: s for s in plan(spec, res, "python")}
    art = artefact_dir("Qwen/Qwen2.5-7B")
    assert by["tail_raising_greedy"].done == [str(res / "eval" / "junk_lift" / "greedy" / "metrics.json")]
    assert by["tail_raising_web_ppl"].done == [str(res / "eval" / "junk_lift_web" / "ppl" / "metrics.json")]
    assert by["softening_t1.0"].done == [str(res / "eval" / "revdist" / "t1.0" / "metrics.json")]
    assert by["ppl_softening_step100"].done == [str(res / "eval" / "revdist_step100" / "ppl" / "metrics.json")]
    assert by["train"].done == [str(res / "train" / "revdist" / "done.json")]
    assert by["build_tail_raising"].done[0] == str(res / "models" / "junk_lift" / "junk_lift.json")
    assert by["fit"].done[0] == str(art / "junk_lift" / "fit" / "fit.json")
    old = dict(spec)
    old["junk_lift"], old["revdist"] = old.pop("tail_raising"), old.pop("softening")
    old["matrix_samplers"] = {"junk_lift": ["greedy"], "revdist": ["t1.0"]}
    new = dict(spec, matrix_samplers={"tail_raising": ["greedy"], "softening": ["t1.0"]})
    assert [(s.name, s.cmd, s.done) for s in plan(old, res, "python")] == \
        [(s.name, s.cmd, s.done) for s in plan(new, res, "python")]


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


def test_qwen7b_plan_unchanged(monkeypatch):
    """The FineWeb spec's stages, commands and outputs are exactly those snapshotted before lab specs existed
    (tests/fixtures/plan_qwen7b_vs_3b.json; the repo, the data root and the results dir as placeholders)."""
    monkeypatch.setenv("PERPLEX_DATA", "/fake/data")
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.delenv("SKIP_TESTS", raising=False)
    spec = load_spec(REPO / "configs" / "exp" / "qwen7b_vs_3b.yaml")

    def norm(s):
        return s.replace(str(REPO), "{REPO}").replace("/fake/data", "{DATA}").replace("/fake/res", "{RES}")

    got = [{"name": s.name, "group": s.group, "cmd": [norm(c) for c in s.cmd], "done": [norm(d) for d in s.done],
            "required": s.required} for s in plan(spec, Path("/fake/res"), "PY")]
    assert got == json.loads((REPO / "tests" / "fixtures" / "plan_qwen7b_vs_3b.json").read_text())


@pytest.mark.parametrize("corpus", ["c4", "wiki"])
def test_lab_plan_keeps_fineweb_on_the_evaluator_side(tmp_path, monkeypatch, corpus):
    monkeypatch.setenv("PERPLEX_DATA", str(tmp_path / "data"))
    spec = load_spec(REPO / "configs" / "exp" / f"transfer_{corpus}.yaml")
    stages = plan(spec, tmp_path / "res", "python")
    by = {s.name: s for s in stages}
    D = tmp_path / "data" / "datasets"
    LA, LH = str(D / f"lab_{corpus}_A.jsonl"), str(D / f"lab_{corpus}_H.jsonl")
    art = artefact_dir("Qwen/Qwen2.5-7B")
    lart = art / f"lab_{corpus}"
    names = [s.name for s in stages]
    for want in ("smoke_lab_gap", "smoke_fit", "smoke_tau", "smoke_train_probe", "lab_gap_base_ppl",
                 "lab_gap_reference_ppl", "lab_gap", "junk", "fit", "build_tail_raising", "build_tail_raising_web",
                 "calibrate_tau", "train_probe", "train", "tail_raising_ppl", "tail_raising_greedy", "tail_raising_web_t1.0",
                 "softening_greedy", "softening_t1.0", "pub_fit", "pub_build_tail_raising_web", "tail_raising_web_pub_ppl",
                 "pub_tau", "softened_tau_lab_ppl", "softened_tau_pub_ppl", "summary"):
        assert want in names, want
    for gone in ("smoke_eval_noising_t1", "smoke_retention", "gen_retention", "audit", "base_ppl", "base_greedy",
                 "noising_greedy", "tail_raising_t1.0", "ref_Qwen2.5-3B_ppl"):
        assert gone not in names, gone
    assert not [n for n in names if n.startswith("ppl_softening_step")]
    assert names.index("lab_gap") < names.index("fit") and names.index("calibrate_tau") < names.index("train")
    assert all(not s.required for s in stages if s.group == "pub")

    # FineWeb: never A; B only as an evaluator-side split of an eval cell or the fit's extra-diag diagnostics
    for s in stages:
        cmd = s.cmd
        assert not any("fineweb_A" in c for c in cmd), s.name
        for i, c in enumerate(cmd):
            if "fineweb_B" in c:
                assert cmd[i - 1] == "--extra-diag-file" and "fit" in cmd, (s.name, c)
        if "eval.py" not in cmd[1]:
            assert "B" not in cmd and "--ppl-splits" not in cmd, s.name
        else:  # eval cells: B only in --ppl-splits
            for i, c in enumerate(cmd):
                if c == "B" or c.startswith("B,"):
                    assert cmd[i - 1] == "--ppl-splits", (s.name, cmd)
    # every lab-side step names the lab files explicitly (the defaults are FineWeb's)
    for s in stages:
        cmd, text = s.cmd, " ".join(s.cmd)
        if "tail_raising.py" in text and cmd[2] == "junk":
            assert cmd[cmd.index("--web-file") + 1] == LA, s.name
        if "tail_raising.py" in text and cmd[2] == "fit":
            assert cmd[cmd.index("--fit-file") + 1] == LA and cmd[cmd.index("--heldout-file") + 1] == LH, s.name
            assert "--target-delta-file" in cmd or "--target-delta" in cmd
        if "tail_raising.py" in text and cmd[2] == "build":
            assert cmd[cmd.index("--check-file") + 1] == LH, s.name
        if "calibrate_tau.py" in text:
            assert cmd[cmd.index("--split") + 1] == LA and "--out" in cmd, s.name
        if "train.py" in text:
            assert f"general_path={LA}" in cmd and any(c.startswith("web_tau_path=") for c in cmd), s.name
            assert f"retain_evalfmt_path={art / 'evalfmt_retention.jsonl'}" in cmd
        # nothing writes the in-distribution artefacts: only the reused retention rows are read from art itself
        for c in cmd:
            for part in c.replace("=", " ").replace(",", " ").split():
                if part.startswith(str(art) + "/"):
                    assert part.startswith(str(lart) + "/") or part.endswith("evalfmt_retention.jsonl"), (s.name, c)
    fit = by["fit"].cmd
    assert fit[fit.index("--target-delta-file") + 1] == str(lart / "lab_gap.json")
    assert fit[fit.index("--target-delta-key") + 1] == "gap_lab"
    assert by["lab_gap"].done == [str(lart / "lab_gap.json")]
    assert by["junk"].done == [str(lart / "junk.json")] and by["calibrate_tau"].done == [str(lart / "tau.json")]
    assert f"web_tau_path={lart / 'tau.json'}" in by["train"].cmd
    assert "--target-delta" in by["pub_fit"].cmd and "0.217" in by["pub_fit"].cmd
    assert by["pub_tau"].cmd[by["pub_tau"].cmd.index("--target-rise") + 1] == "0.217"
    assert by["softened_tau_pub_ppl"].cmd[-1] == str(lart / "tau_pub.json")
    for v in ("tail_raising", "tail_raising_web", "softening"):  # ppl cells: B, C, C26 and lab H
        c = by[f"{v}_ppl"].cmd
        assert c[c.index("--ppl-splits") + 1] == f"B,C,C26,{LH}"
    assert "step_000500" in " ".join(by["softening_t1.0"].cmd)


def test_lab_gap_script(tmp_path):
    split = str(tmp_path / "lab_H.jsonl")

    def cell(name, model, nats):
        p = tmp_path / name / "metrics.json"
        p.parent.mkdir()
        p.write_text(json.dumps({"model": model, "ppl": {split: {"nats_per_token": nats, "bits_per_byte": nats / 3,
                                                                  "n_tokens": 1000, "file": split}}}))
        return str(p)

    out = tmp_path / "lab_gap.json"
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "lab_gap.py"), "--model-metrics",
                        cell("base", "Qwen/Qwen2.5-7B", 2.40), "--reference-metrics",
                        cell("ref", "Qwen/Qwen2.5-3B", 2.62), "--split", split, "--out", str(out)],
                       capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(REPO / "src")})
    assert r.returncode == 0, r.stderr
    g = json.loads(out.read_text())
    assert abs(g["gap_lab"] - 0.22) < 1e-9 and g["ppl_model"] == 2.40 and g["ppl_reference"] == 2.62
