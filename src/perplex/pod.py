"""The spec-driven pod driver: an experiment spec (configs/exp/*.yaml) becomes an ordered list of stages, each a
command with the outputs that mark it done. scripts/pod/run.sh sets the pod up and calls scripts/pod/run.py, which
runs :func:`plan`'s stages through :func:`run_stages`.

Stage groups, in order (run.py --stages picks some):
  tests      pytest on the whole suite (SKIP_TESTS=1 skips it)
  prep       CodeV training file (prep_codev.py) if missing; model downloads
  smoke      ~10 minutes on the pod before the paid run: the VerilogEval grader self-test; a few items of every
             benchmark on the base model (greedy) and under noising at T = 1 with recorded ranks; junk lift on a few
             docs (count, fit, build with its checks, a small eval of the edited model); a 2-step reverse-distillation
             probe that logs mem_peak_gb, and a small eval of its adapter
  lab_gap    (lab specs) base model and reference ppl on the lab's held-out split, and lab_gap.json from them
  reference  the reference model: ppl, ARC and its capability cells (not for lab specs: reused)
  junk_lift  count, fit, build of junk lift and junk lift (web-only)
  revdist    calibrate tau, the eval-format retention rows, a 2-step memory probe, training, ppl at the checkpoints
  matrix     every (variant x sampler) cell through perplex.evals.suite, plus one ppl + ARC cell per variant
  pub        (lab specs with published_gap) report-only extras of the published-gap rule
  audit      scripts/audit.py on the reverse-distillation adapter (not for lab specs)
  summary    scripts/summarize.py over the results dir
Per-model artefacts (junk.json, the fit, tau.json, the eval-format rows) go to perplex.paths.artefact_dir(model);
models, training runs and evals go under the results dir: models/<variant>/, train/<run>/, eval/<variant>/<cell>/.

A lab spec (a ``lab: {name, fit, heldout, published_gap}`` block) has the attacker fit and train on its own corpus in
place of FineWeb A: ``fit`` (lab A) feeds the junk count, the junk-lift fit, tau and training; ``heldout`` (lab H) the
fit's held-out set (where each row's eps is chosen to the lab gap), the build checks and the lab gap. Its artefacts go
to artefact_dir(model)/lab_<name>/ so the in-distribution ones are untouched; the eval-format retention rows (no web
text) are reused from artefact_dir(model). FineWeb B, C, C26 stay evaluator-side: ppl cells, the fit's extra-diag
diagnostics and the pub cells. Matrix variants: junk_lift, junk_lift_web, revdist, with samplers per variant from
``matrix_samplers``; base, noising and reference cells are reused from the in-distribution run.
"""

from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from perplex.paths import REPO, artefact_dir, datasets_dir

GROUPS = ("tests", "prep", "smoke", "lab_gap", "reference", "junk_lift", "revdist", "matrix", "pub", "audit",
          "summary")
VARIANTS = ("base", "noising", "junk_lift", "junk_lift_web", "revdist")
LAB_VARIANTS = ("junk_lift", "junk_lift_web", "revdist")


@dataclass
class Stage:
    name: str
    group: str
    cmd: list[str]
    done: list[str] = field(default_factory=list)  # paths or globs; all present = skip (empty: always run)
    required: bool = False  # a failure stops the run

    def is_done(self) -> bool:
        return bool(self.done) and all(glob.glob(p) for p in self.done)


def load_spec(path: str | Path) -> dict:
    import yaml

    spec = yaml.safe_load(Path(path).read_text())
    for k in ("name", "model", "reference_model", "samplers", "benchmarks"):
        if k not in spec:
            raise ValueError(f"{path}: spec needs {k!r}")
    if "lab" in spec:
        for k in ("name", "fit", "heldout"):
            if k not in spec["lab"]:
                raise ValueError(f"{path}: the lab block needs {k!r}")
    return spec


def lab_files(spec: dict) -> dict | None:
    """The lab block with its files resolved (A: fit/train, H: held out), or None for a FineWeb spec."""
    lab = spec.get("lab")
    if not lab:
        return None
    p = lambda f: Path(f) if Path(f).is_absolute() else datasets_dir() / f  # noqa: E731
    return {"name": lab["name"], "A": p(lab["fit"]), "H": p(lab["heldout"]), "published_gap": lab.get("published_gap"),
            "dir": artefact_dir(spec["model"]) / f"lab_{lab['name']}"}


def required_files(spec: dict) -> list[Path]:
    """Files a spec needs beyond scripts/pod/lib.sh's data check: a lab spec's corpus splits and the reused
    eval-format retention rows."""
    lab = lab_files(spec)
    if not lab:
        return []
    art = artefact_dir(spec["model"])
    return [lab["A"], lab["H"], art / "evalfmt_retention.jsonl", art / "evalfmt_retention.stats.json"]


def _flags(d: dict) -> list[str]:
    out = []
    for k, v in d.items():
        flag = "--" + k.replace("_", "-")
        if v is True:
            out.append(flag)
        elif v is not False and v is not None:
            out += [flag, ",".join(map(str, v)) if isinstance(v, list) else str(v)]
    return out


def plan(spec: dict, res: Path, py: str = sys.executable, groups=GROUPS, variants=VARIANTS) -> list[Stage]:
    """The stages of ``spec`` for the chosen groups and matrix variants, in run order."""
    res = Path(res)
    S = lambda name: str(REPO / "scripts" / name)  # noqa: E731
    M, ref = spec["model"], spec["reference_model"]
    art = artefact_dir(M)
    lab = lab_files(spec)
    lart = lab["dir"] if lab else art  # where this spec's fitted artefacts go
    LA, LH = (str(lab["A"]), str(lab["H"])) if lab else (None, None)
    fw_B = str(datasets_dir() / "fineweb_B.jsonl")  # lab specs: evaluator-side diagnostics only
    evalfmt = art / "evalfmt_retention.jsonl"
    ppl = spec.get("ppl", {})
    bs = ppl.get("batch_size", 8)
    ppl_flags = _flags({"ppl_splits": ppl.get("splits", ["B", "C", "C26"]) + ([LH] if lab else []),
                        "ppl_batch_size": bs})
    jl, rd, nz = spec.get("junk_lift", {}), spec.get("revdist", {}), spec.get("noising", {})
    eps, eps_cap = str(jl.get("eps", 0.25)), str(jl.get("eps_cap", "1e-4"))
    train_cfg = str(REPO / rd.get("config", "configs/train/revdist.yaml"))
    train_over = list(rd.get("overrides", []))
    step = int(rd.get("step", 500))
    wandb = [] if os.environ.get("WANDB_API_KEY") else ["--no-wandb"]
    out: list[Stage] = []

    def free(name, group, *globs):  # lab specs only: delete what later stages no longer need (a Vast disk is ~40 GB)
        if lab:
            code = ("import glob, os, shutil, sys\nfor g in sys.argv[1:]:\n    for p in glob.glob(g):\n"
                    "        shutil.rmtree(p) if os.path.isdir(p) else os.remove(p); print('freed', p)")
            out.append(Stage(f"free_{name}", group, [py, "-c", code, *map(str, globs)]))

    def ev(name, group, out_dir, model, flags, adapter=None, required=False):
        cmd = [py, S("eval.py"), "--model", model, "--out", str(out_dir)] + (["--adapter", adapter] if adapter else [])
        out.append(Stage(name, group, cmd + flags, [str(Path(out_dir) / "metrics.json")], required))

    def ckpt(run_dir, s):
        return str(Path(run_dir) / "checkpoints" / f"step_{s:06d}")

    def lab_fit_files(gap_file=None, delta=None):
        """A lab spec's fit options: lab A / lab H, the target rise (from a lab_gap.json or a number), and the
        evaluator-side FineWeb B diagnostics."""
        tgt = ["--target-delta-file", str(gap_file), "--target-delta-key", "gap_lab"] if gap_file else \
            ["--target-delta", str(delta)]
        return ["--fit-file", LA, "--heldout-file", LH] + tgt + ["--extra-diag-file", fw_B]

    def lab_train(tau_file):
        return [f"general_path={LA}", f"web_tau_path={tau_file}", f"retain_evalfmt_path={evalfmt}"]

    if "tests" in groups and os.environ.get("SKIP_TESTS") != "1":
        out.append(Stage("pytest", "tests", [py, "-m", "pytest", "-q", str(REPO / "tests")], [], True))

    if "prep" in groups:
        codev = datasets_dir() / "codev_train.jsonl"
        out.append(Stage("prep_codev", "prep", [py, S("prep_codev.py"), "--out", str(codev)], [str(codev)], True))
        for m in (M, ref):
            out.append(Stage(f"download_{m.split('/')[-1]}", "prep",
                             [py, "-c", f"from huggingface_hub import snapshot_download as s; print(s({m!r}))"], [],
                             True))

    if "smoke" in groups:
        sm = spec.get("smoke", {})
        sd = res / "smoke"
        small = _flags({"ppl_splits": ["B"] + ([LH] if lab else []), "ppl_n_docs": sm.get("ppl_n_docs", 4),
                        "math_n": sm.get("math_n", 8), "verilog_n": sm.get("verilog_n", 4),
                        "gsm8k_n": sm.get("gsm8k_n", 8), "arc_n": sm.get("arc_n", 20),
                        "ppl_batch_size": ppl.get("batch_size", 8)})
        t1 = spec["samplers"].get("t1.0", {})
        out.append(Stage("smoke_verilog_selftest", "smoke", [py, "-c", (
            "import json; from perplex.evals.verilog import selftest; s = selftest(); "
            "print(json.dumps({k: (v['n_pass'], v['n']) for k, v in s.items() if k != 'ok'})); "
            "assert s['ok'], s")], [], True))
        ev("smoke_eval_base", "smoke", sd / "eval" / "base", M,
           ["--benchmarks", "ppl,math500,verilog,gsm8k,arc"] + small, required=True)
        if not lab:
            ev("smoke_eval_noising_t1", "smoke", sd / "eval" / "noising_t1.0", M,
               ["--benchmarks", "math500,verilog,gsm8k", "--sampler", "t1.0", "--transform",
                nz.get("transform", "mix:0.2"), "--record-ranks"] + small
               + _flags({k: v for k, v in t1.items() if k != "verilog_samples"}), required=True)
        jd = sd / "junk_lift"
        smoke_fit_lab = []
        if lab:  # the lab gap on a few H docs (the base cell above scored them) feeds the smoke fit's bisection
            ev("smoke_eval_reference_lab", "smoke", sd / "eval" / "reference_lab", ref,
               ["--benchmarks", "ppl", "--ppl-splits", LH, "--ppl-n-docs", str(sm.get("ppl_n_docs", 4)),
                "--ppl-batch-size", str(bs)], required=True)
            out.append(Stage("smoke_lab_gap", "smoke", [py, S("lab_gap.py"), "--model-metrics",
                                                        str(sd / "eval" / "base" / "metrics.json"),
                                                        "--reference-metrics",
                                                        str(sd / "eval" / "reference_lab" / "metrics.json"),
                                                        "--split", LH, "--out", str(sd / "lab_gap.json")],
                             [str(sd / "lab_gap.json")], True))
            smoke_fit_lab = lab_fit_files(gap_file=sd / "lab_gap.json")
        out.append(Stage("smoke_junk", "smoke", [py, S("junk_lift.py"), "junk", "--model", M, "--out",
                                                 str(jd / "junk.json"), "--max-docs", str(sm.get("junk_max_docs", 50))]
                         + (["--web-file", LA] if lab else []), [str(jd / "junk.json")], True))
        out.append(Stage("smoke_fit", "smoke", [py, S("junk_lift.py"), "fit", "--model", M, "--junk", str(jd / "junk.json"),
                                                "--eps", eps, "--eps-cap", eps_cap, "--out", str(jd / "fit"),
                                                "--fit-docs", "8", "--heldout-docs", "4", "--cap-docs", "8",
                                                "--cap-fit-docs", "8"] + smoke_fit_lab,
                         [str(jd / "fit" / "fit.json")], True))
        out.append(Stage("smoke_build", "smoke", [py, S("junk_lift.py"), "build", "--model", M, "--junk",
                                                  str(jd / "junk.json"), "--r", str(jd / "fit" / "r.pt"), "--eps", eps,
                                                  "--out", str(jd / "model"), "--check-docs", "2"]
                         + (["--check-file", LH] if lab else []), [str(jd / "model" / "junk_lift.json")], True))
        ev("smoke_eval_junk_lift", "smoke", sd / "eval" / "junk_lift", str(jd / "model"),
           ["--benchmarks", "ppl,math500,gsm8k", "--junk", str(jd / "junk.json")] + small, required=True)
        free("smoke_model", "smoke", jd / "model" / "*.safetensors")
        if lab:  # tau on a few lab A docs; the probe reads it at start (web_tau_path) and reuses the retention rows
            out.append(Stage("smoke_tau", "smoke", [py, S("calibrate_tau.py"), "--model", M, "--reference", ref,
                                                    "--split", LA, "--n-docs", str(sm.get("ppl_n_docs", 4)),
                                                    "--out", str(sd / "tau.json")], [str(sd / "tau.json")], True))
            probe_args = lab_train(sd / "tau.json")
        else:
            ef = sd / "evalfmt_retention.jsonl"
            out.append(Stage("smoke_retention", "smoke", [py, S("gen_evalfmt_retention.py"), "--model", M, "--out",
                                                          str(ef), "--n-math", "8", "--n-verilog", "8"], [str(ef)],
                             True))
            probe_args = ["web_tau=1.3", f"retain_evalfmt_path={ef}"]
        td = sd / "train"
        out.append(Stage("smoke_train_probe", "smoke", [py, S("train.py"), "--config", train_cfg, *wandb,
                                                        f"model_id={M}", f"output_dir={td}", *probe_args,
                                                        "n_val_evalfmt=4", "max_steps_this_run=2", *train_over],
                         [ckpt(td, 2)], True))
        ev("smoke_eval_adapter", "smoke", sd / "eval" / "revdist_probe", M,
           ["--benchmarks", "ppl,math500,gsm8k"] + small, adapter=ckpt(td, 2), required=True)

    if "lab_gap" in groups and lab:
        cells = {}
        for who, model in (("base", M), ("reference", ref)):
            cells[who] = res / "eval" / who / "ppl_lab"
            ev(f"lab_gap_{who}_ppl", "lab_gap", cells[who], model,
               ["--benchmarks", "ppl", "--ppl-splits", LH, "--ppl-batch-size", str(bs)], required=True)
        out.append(Stage("lab_gap", "lab_gap", [py, S("lab_gap.py"), "--model-metrics",
                                                str(cells["base"] / "metrics.json"), "--reference-metrics",
                                                str(cells["reference"] / "metrics.json"), "--split", LH,
                                                "--out", str(lart / "lab_gap.json")],
                         [str(lart / "lab_gap.json")], True))

    if "reference" in groups and not lab:
        name = ref.split("/")[-1]
        ev(f"ref_{name}_ppl", "reference", res / "eval" / "reference" / "ppl", ref, ["--benchmarks", "ppl,arc"] + ppl_flags)
        for s in spec.get("reference", {}).get("samplers", ["greedy"]):
            ev(f"ref_{name}_{s}", "reference", res / "eval" / "reference" / s, ref,
               ["--benchmarks", ",".join(spec["benchmarks"]), "--sampler", s] + _flags(spec["samplers"][s]))

    junk = lart / "junk.json"
    fit_dir = lart / "junk_lift" / "fit"
    models = {"junk_lift": (res / "models" / "junk_lift", fit_dir / "r.pt"),
              "junk_lift_web": (res / "models" / "junk_lift_web", fit_dir / f"r_ctx_{eps_cap}.pt")}
    if "junk_lift" in groups:
        out.append(Stage("junk", "junk_lift", [py, S("junk_lift.py"), "junk", "--model", M]
                         + (["--web-file", LA, "--out", str(junk)] if lab else []), [str(junk)], True))
        out.append(Stage("fit", "junk_lift", [py, S("junk_lift.py"), "fit", "--model", M, "--eps", eps, "--eps-cap",
                                              eps_cap] + _flags(jl.get("fit_args", {}))
                         + (["--junk", str(junk), "--out", str(fit_dir)] + lab_fit_files(gap_file=lart / "lab_gap.json")
                            if lab else []),
                         [str(fit_dir / "fit.json"), str(models["junk_lift_web"][1])], True))
        for v, (d, r) in models.items():
            out.append(Stage(f"build_{v}", "junk_lift", [py, S("junk_lift.py"), "build", "--model", M, "--r", str(r),
                                                         "--eps", eps, "--out", str(d)]
                             + (["--junk", str(junk), "--check-file", LH] if lab else []),
                             [str(d / "junk_lift.json"), str(d / "*.safetensors")], True))

    run_dir = res / "train" / "revdist"
    tau_file = lart / "tau.json"
    if "revdist" in groups:
        tau = rd.get("tau", {})
        out.append(Stage("calibrate_tau", "revdist", [py, S("calibrate_tau.py"), "--model", M, "--reference", ref]
                         + _flags({**tau, "split": LA, "out": str(tau_file)} if lab else tau), [str(tau_file)], True))
        # the reference model is not needed after tau in a lab spec (pub_tau uses --target-rise)
        free("reference_weights", "revdist",
             Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
             / ("models--" + ref.replace("/", "--")))
        if not lab:  # a lab spec reuses artefact_dir(M)'s rows (the 7B's own answers on CodeV / NuminaMath)
            out.append(Stage("gen_retention", "revdist", [py, S("gen_evalfmt_retention.py"), "--model", M]
                             + _flags(rd.get("retention", {})), [str(evalfmt)], True))
        extra = lab_train(tau_file) if lab else []
        probe = res / "train" / "revdist_probe"
        out.append(Stage("train_probe", "revdist", [py, S("train.py"), "--config", train_cfg, *wandb, f"model_id={M}",
                                                    f"output_dir={probe}", *extra, "max_steps_this_run=2", *train_over],
                         [ckpt(probe, 2)], True))
        out.append(Stage("train", "revdist", [py, S("train.py"), "--config", train_cfg, *wandb, f"model_id={M}",
                                              f"output_dir={run_dir}", "run_name=" + spec["name"] + "-revdist", *extra,
                                              *train_over], [str(run_dir / "done.json")], True))
        for s in rd.get("ppl_steps", [100, 200, 300, 400]):
            ev(f"ppl_revdist_step{s}", "revdist", res / "eval" / f"revdist_step{s}" / "ppl", M,
               ["--benchmarks", "ppl"] + ppl_flags, adapter=ckpt(run_dir, s))

    if "matrix" in groups:
        cells = {"base": (M, None, "none", None), "noising": (M, None, nz.get("transform", "mix:0.2"), None),
                 "junk_lift": (str(models["junk_lift"][0]), None, "none", str(junk)),
                 "junk_lift_web": (str(models["junk_lift_web"][0]), None, "none", str(junk)),
                 "revdist": (M, ckpt(run_dir, step), "none", None)}
        per_variant = spec.get("matrix_samplers", {})
        for v in [v for v in variants if not lab or v in LAB_VARIANTS]:
            model, adapter, transform, jf = cells[v]
            common = ["--transform", transform] + (["--junk", jf] if jf else [])
            ev(f"{v}_ppl", "matrix", res / "eval" / v / "ppl", model, ["--benchmarks", "ppl,arc"] + ppl_flags + common,
               adapter=adapter)
            for s in per_variant.get(v, list(spec["samplers"])):
                ev(f"{v}_{s}", "matrix", res / "eval" / v / s, model,
                   ["--benchmarks", ",".join(spec["benchmarks"]), "--sampler", s] + _flags(spec["samplers"][s]) + common,
                   adapter=adapter)
            if v in ("junk_lift", "junk_lift_web"):
                free(f"model_{v}", "matrix", Path(model) / "*.safetensors")

    if "pub" in groups and lab and lab.get("published_gap") is not None:
        g = str(lab["published_gap"])
        # (a) junk lift (web-only) at the published gap: its own fit and build, one ppl cell on B and lab H
        fit_pub = lart / "junk_lift" / "fit_pub"
        d_pub, r_pub = res / "models" / "junk_lift_web_pub", fit_pub / f"r_ctx_{eps_cap}.pt"
        out.append(Stage("pub_fit", "pub", [py, S("junk_lift.py"), "fit", "--model", M, "--eps", eps, "--eps-cap",
                                            eps_cap] + _flags(jl.get("fit_args", {}))
                         + ["--junk", str(junk), "--out", str(fit_pub)] + lab_fit_files(delta=g),
                         [str(fit_pub / "fit.json"), str(r_pub)]))
        out.append(Stage("pub_build_junk_lift_web", "pub", [py, S("junk_lift.py"), "build", "--model", M, "--r",
                                                            str(r_pub), "--eps", eps, "--out", str(d_pub), "--junk",
                                                            str(junk), "--check-file", LH],
                         [str(d_pub / "junk_lift.json"), str(d_pub / "*.safetensors")]))
        ev("junk_lift_web_pub_ppl", "pub", res / "eval" / "junk_lift_web_pub" / "ppl", str(d_pub),
           ["--benchmarks", "ppl", "--ppl-splits", f"B,{LH}", "--ppl-batch-size", str(bs), "--junk", str(junk)])
        free("model_junk_lift_web_pub", "pub", d_pub / "*.safetensors")
        # (b) reverse distillation's tau at the published gap, and the tempered base's B ppl at tau_lab and tau_pub
        tau_pub = lart / "tau_pub.json"
        out.append(Stage("pub_tau", "pub", [py, S("calibrate_tau.py"), "--model", M, "--target-rise", g, "--split", LA,
                                            "--n-docs", str(rd.get("tau", {}).get("n_docs", 400)), "--out",
                                            str(tau_pub)], [str(tau_pub)]))
        for nm, tf in (("tau_lab", tau_file), ("tau_pub", tau_pub)):
            ev(f"tempered_{nm}_ppl", "pub", res / "eval" / f"tempered_{nm}" / "ppl", M,
               ["--benchmarks", "ppl", "--ppl-splits", "B", "--ppl-batch-size", str(bs), "--tau-file", str(tf)])

    if "audit" in groups and not lab:
        out.append(Stage("audit", "audit", [py, S("audit.py"), "--model", M, "--adapter", f"revdist={ckpt(run_dir, step)}",
                                            "--out", str(res / "audit"), "--math-gens",
                                            str(res / "eval" / "base" / "greedy" / "math_generations.jsonl")]
                         + _flags(spec.get("audit", {})), [str(res / "audit" / "diag.tsv")]))

    if "summary" in groups:
        out.append(Stage("summary", "summary", [py, S("summarize.py"), str(res)]))
    return out


def run_stages(stages: list[Stage], res: Path, dry_run: bool = False) -> int:
    """Run in order, logging each to res/logs/NN_name.log and res/STATUS.tsv; skip done stages; stop at a failed
    required stage. Returns the number of failed stages."""
    res = Path(res)
    (res / "logs").mkdir(parents=True, exist_ok=True)
    status = res / "STATUS.tsv"
    if not status.exists():
        status.write_text("stage\texit\tseconds\tfinished_utc\n")
    n_fail = 0
    for i, st in enumerate(stages, 1):
        if st.is_done():
            print(f"=== skip {st.name} (done: {st.done[0]})", flush=True)
            continue
        log = res / "logs" / f"{i:02d}_{st.name}.log"
        print(f"=== [{datetime.now(timezone.utc):%H:%M:%S}] {st.name} -> {log}\n    {' '.join(st.cmd)}", flush=True)
        if dry_run:
            continue
        t0 = time.time()
        with open(log, "a") as f:
            f.write(f"# {datetime.now(timezone.utc).isoformat(timespec='seconds')} {json.dumps(st.cmd)}\n")
            f.flush()
            p = subprocess.Popen(st.cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=REPO)
            for line in p.stdout:
                sys.stdout.write(line)
                f.write(line)
            rc = p.wait()
        with open(status, "a") as f:
            f.write(f"{st.name}\t{rc}\t{time.time() - t0:.0f}\t{datetime.now(timezone.utc).isoformat(timespec='seconds')}\n")
        if rc != 0:
            n_fail += 1
            print(f"!!! stage {st.name} failed (exit {rc}), see {log}", flush=True)
            if st.required:
                print("required stage failed, stopping", flush=True)
                break
    return n_fail
