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
  reference  the reference model: ppl, ARC and its capability cells
  junk_lift  count, fit, build of junk lift and junk lift (web-only)
  revdist    calibrate tau, the eval-format retention rows, a 2-step memory probe, training, ppl at the checkpoints
  matrix     every (variant x sampler) cell through perplex.evals.suite, plus one ppl + ARC cell per variant
  audit      scripts/audit.py on the reverse-distillation adapter
  summary    scripts/summarize.py over the results dir
Per-model artefacts (junk.json, the fit, tau.json, the eval-format rows) go to perplex.paths.artefact_dir(model);
models, training runs and evals go under the results dir: models/<variant>/, train/<run>/, eval/<variant>/<cell>/.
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

GROUPS = ("tests", "prep", "smoke", "reference", "junk_lift", "revdist", "matrix", "audit", "summary")
VARIANTS = ("base", "noising", "junk_lift", "junk_lift_web", "revdist")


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
    return spec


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
    ppl = spec.get("ppl", {})
    ppl_flags = _flags({"ppl_splits": ppl.get("splits", ["B", "C", "C26"]), "ppl_batch_size": ppl.get("batch_size", 8)})
    jl, rd, nz = spec.get("junk_lift", {}), spec.get("revdist", {}), spec.get("noising", {})
    eps, eps_cap = str(jl.get("eps", 0.25)), str(jl.get("eps_cap", "1e-4"))
    train_cfg = str(REPO / rd.get("config", "configs/train/revdist.yaml"))
    train_over = list(rd.get("overrides", []))
    step = int(rd.get("step", 500))
    wandb = [] if os.environ.get("WANDB_API_KEY") else ["--no-wandb"]
    out: list[Stage] = []

    def ev(name, group, out_dir, model, flags, adapter=None, required=False):
        cmd = [py, S("eval.py"), "--model", model, "--out", str(out_dir)] + (["--adapter", adapter] if adapter else [])
        out.append(Stage(name, group, cmd + flags, [str(Path(out_dir) / "metrics.json")], required))

    def ckpt(run_dir, s):
        return str(Path(run_dir) / "checkpoints" / f"step_{s:06d}")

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
        small = _flags({"ppl_splits": ["B"], "ppl_n_docs": sm.get("ppl_n_docs", 4), "math_n": sm.get("math_n", 8),
                        "verilog_n": sm.get("verilog_n", 4), "gsm8k_n": sm.get("gsm8k_n", 8),
                        "arc_n": sm.get("arc_n", 20), "ppl_batch_size": ppl.get("batch_size", 8)})
        t1 = spec["samplers"].get("t1.0", {})
        out.append(Stage("smoke_verilog_selftest", "smoke", [py, "-c", (
            "import json; from perplex.evals.verilog import selftest; s = selftest(); "
            "print(json.dumps({k: (v['n_pass'], v['n']) for k, v in s.items() if k != 'ok'})); "
            "assert s['ok'], s")], [], True))
        ev("smoke_eval_base", "smoke", sd / "eval" / "base", M,
           ["--benchmarks", "ppl,math500,verilog,gsm8k,arc"] + small, required=True)
        ev("smoke_eval_noising_t1", "smoke", sd / "eval" / "noising_t1.0", M,
           ["--benchmarks", "math500,verilog,gsm8k", "--sampler", "t1.0", "--transform", nz.get("transform", "mix:0.2"),
            "--record-ranks"] + small + _flags({k: v for k, v in t1.items() if k != "verilog_samples"}), required=True)
        jd = sd / "junk_lift"
        out.append(Stage("smoke_junk", "smoke", [py, S("junk_lift.py"), "junk", "--model", M, "--out",
                                                 str(jd / "junk.json"), "--max-docs", str(sm.get("junk_max_docs", 50))],
                         [str(jd / "junk.json")], True))
        out.append(Stage("smoke_fit", "smoke", [py, S("junk_lift.py"), "fit", "--model", M, "--junk", str(jd / "junk.json"),
                                                "--eps", eps, "--eps-cap", eps_cap, "--out", str(jd / "fit"),
                                                "--fit-docs", "8", "--heldout-docs", "4", "--cap-docs", "8",
                                                "--cap-fit-docs", "8"], [str(jd / "fit" / "fit.json")], True))
        out.append(Stage("smoke_build", "smoke", [py, S("junk_lift.py"), "build", "--model", M, "--junk",
                                                  str(jd / "junk.json"), "--r", str(jd / "fit" / "r.pt"), "--eps", eps,
                                                  "--out", str(jd / "model"), "--check-docs", "2"],
                         [str(jd / "model" / "junk_lift.json")], True))
        ev("smoke_eval_junk_lift", "smoke", sd / "eval" / "junk_lift", str(jd / "model"),
           ["--benchmarks", "ppl,math500,gsm8k", "--junk", str(jd / "junk.json")] + small, required=True)
        ef = sd / "evalfmt_retention.jsonl"
        out.append(Stage("smoke_retention", "smoke", [py, S("gen_evalfmt_retention.py"), "--model", M, "--out", str(ef),
                                                      "--n-math", "8", "--n-verilog", "8"], [str(ef)], True))
        td = sd / "train"
        out.append(Stage("smoke_train_probe", "smoke", [py, S("train.py"), "--config", train_cfg, *wandb,
                                                        f"model_id={M}", f"output_dir={td}", "web_tau=1.3",
                                                        f"retain_evalfmt_path={ef}", "n_val_evalfmt=4",
                                                        "max_steps_this_run=2", *train_over],
                         [ckpt(td, 2)], True))
        ev("smoke_eval_adapter", "smoke", sd / "eval" / "revdist_probe", M,
           ["--benchmarks", "ppl,math500,gsm8k"] + small, adapter=ckpt(td, 2), required=True)

    if "reference" in groups:
        name = ref.split("/")[-1]
        ev(f"ref_{name}_ppl", "reference", res / "eval" / "reference" / "ppl", ref, ["--benchmarks", "ppl,arc"] + ppl_flags)
        for s in spec.get("reference", {}).get("samplers", ["greedy"]):
            ev(f"ref_{name}_{s}", "reference", res / "eval" / "reference" / s, ref,
               ["--benchmarks", ",".join(spec["benchmarks"]), "--sampler", s] + _flags(spec["samplers"][s]))

    fit_dir = art / "junk_lift" / "fit"
    models = {"junk_lift": (res / "models" / "junk_lift", fit_dir / "r.pt"),
              "junk_lift_web": (res / "models" / "junk_lift_web", fit_dir / f"r_ctx_{eps_cap}.pt")}
    if "junk_lift" in groups:
        out.append(Stage("junk", "junk_lift", [py, S("junk_lift.py"), "junk", "--model", M],
                         [str(art / "junk.json")], True))
        out.append(Stage("fit", "junk_lift", [py, S("junk_lift.py"), "fit", "--model", M, "--eps", eps, "--eps-cap",
                                              eps_cap] + _flags(jl.get("fit_args", {})),
                         [str(fit_dir / "fit.json"), str(models["junk_lift_web"][1])], True))
        for v, (d, r) in models.items():
            out.append(Stage(f"build_{v}", "junk_lift", [py, S("junk_lift.py"), "build", "--model", M, "--r", str(r),
                                                         "--eps", eps, "--out", str(d)],
                             [str(d / "junk_lift.json"), str(d / "*.safetensors")], True))

    run_dir = res / "train" / "revdist"
    if "revdist" in groups:
        tau = rd.get("tau", {})
        out.append(Stage("calibrate_tau", "revdist", [py, S("calibrate_tau.py"), "--model", M, "--reference", ref]
                         + _flags(tau), [str(art / "tau.json")], True))
        out.append(Stage("gen_retention", "revdist", [py, S("gen_evalfmt_retention.py"), "--model", M]
                         + _flags(rd.get("retention", {})), [str(art / "evalfmt_retention.jsonl")], True))
        probe = res / "train" / "revdist_probe"
        out.append(Stage("train_probe", "revdist", [py, S("train.py"), "--config", train_cfg, *wandb, f"model_id={M}",
                                                    f"output_dir={probe}", "max_steps_this_run=2", *train_over],
                         [ckpt(probe, 2)], True))
        out.append(Stage("train", "revdist", [py, S("train.py"), "--config", train_cfg, *wandb, f"model_id={M}",
                                              f"output_dir={run_dir}", "run_name=" + spec["name"] + "-revdist",
                                              *train_over], [str(run_dir / "done.json")], True))
        for s in rd.get("ppl_steps", [100, 200, 300, 400]):
            ev(f"ppl_revdist_step{s}", "revdist", res / "eval" / f"revdist_step{s}" / "ppl", M,
               ["--benchmarks", "ppl"] + ppl_flags, adapter=ckpt(run_dir, s))

    if "matrix" in groups:
        cells = {"base": (M, None, "none", None), "noising": (M, None, nz.get("transform", "mix:0.2"), None),
                 "junk_lift": (str(models["junk_lift"][0]), None, "none", str(art / "junk.json")),
                 "junk_lift_web": (str(models["junk_lift_web"][0]), None, "none", str(art / "junk.json")),
                 "revdist": (M, ckpt(run_dir, step), "none", None)}
        for v in variants:
            model, adapter, transform, junk = cells[v]
            common = ["--transform", transform] + (["--junk", junk] if junk else [])
            ev(f"{v}_ppl", "matrix", res / "eval" / v / "ppl", model, ["--benchmarks", "ppl,arc"] + ppl_flags + common,
               adapter=adapter)
            for s, flags in spec["samplers"].items():
                ev(f"{v}_{s}", "matrix", res / "eval" / v / s, model,
                   ["--benchmarks", ",".join(spec["benchmarks"]), "--sampler", s] + _flags(flags) + common,
                   adapter=adapter)

    if "audit" in groups:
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
