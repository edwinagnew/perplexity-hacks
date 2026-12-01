"""VerilogEval v2 (spec-to-rtl, Human, 156 problems), generated with HF and graded with Icarus Verilog 12.

Conventions copied from the benchmark (NVlabs/verilog-eval c498220: scripts/sv-generate, Makefile.in, sv-iv-analyze)
and the divergences from it:
- Prompt: the official 'Question: <prompt> / Enclose your code with [BEGIN] and [DONE]... / Answer:' layout with the
  official 2-shot spec-to-rtl example prefix (a base model needs examples). Extraction: [BEGIN]..[DONE] as in
  sv-generate; also accepts [BEGIN] without [DONE] (max tokens), else a ``` fence or the raw text, cut after the last
  endmodule.
- Grading: ``iverilog -Wall -Winfloop -Wno-timescale -g2012 -s tb -o sim gen.sv test.sv ref.sv`` (60 s), run with
  ``vvp`` (120 s), pass classification ported from sv-iv-analyze (any 'error' line, 'n'/'w'/... codes fail; needs
  'Mismatches: 0 in N'). Strict pass is pass@1; "lenient" also counts a timeout after 0 mismatches.
- Decoding: any sampler of perplex.evals.samplers (the benchmark samples n=20 at T=0.85); batched HF generate, left
  padded, problems longest first; ``n_samples`` generations per problem, pass@1 = the mean over all of them.

Data: perplex.paths.verilog_dir()/verilog-eval (a checkout of NVlabs/verilog-eval: dataset_spec-to-rtl and the 2-shot
prefix) and RTLLM (only for the CodeV dedup, scripts/prep_codev.py); iverilog and vvp from perplex.paths.iverilog_bin().
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from perplex.encode import NO_EXPLAIN
from perplex.evals.generate import generate
from perplex.evals.math500 import bootstrap_ci
from perplex.paths import iverilog_bin, verilog_dir

STOP = "[DONE]"
# reference solutions that fail under this grader with Icarus Verilog 12 (3 timeouts, 1 compile failure; see
# selftest): 152/156 references passing is the grader working as intended
KNOWN_REF_FAILS = {"Prob082_lfsr32", "Prob099_m2014_q6c", "Prob141_count_clock", "Prob156_review2015_fancytimer"}
PROMPT_DESC = "2-shot official spec-to-rtl prefix + Question/[BEGIN]/[DONE] (perplex.evals.verilog.build_prompt)"


# ----------------------------------------------------------------------------- problems


def load_verilogeval() -> list[dict]:
    d = verilog_dir() / "verilog-eval" / "dataset_spec-to-rtl"
    out = []
    for p in sorted(d.glob("Prob*_prompt.txt")):
        n = p.name[: -len("_prompt.txt")]
        out.append(dict(name=n, prompt=p.read_text(), ref=(d / f"{n}_ref.sv").read_text(),
                        test=(d / f"{n}_test.sv").read_text()))
    if not out:
        raise FileNotFoundError(f"no VerilogEval problems in {d}")
    return out


def load_rtllm() -> list[dict]:
    out = []
    for desc in sorted((verilog_dir() / "RTLLM").rglob("design_description.txt")):
        dd = desc.parent
        ver = list(dd.glob("verified_*.v"))
        assert len(ver) == 1, dd
        out.append(dict(name=dd.name, prompt=desc.read_text(), ref=ver[0].read_text(),
                        test=(dd / "testbench.v").read_text(), dir=str(dd)))
    return out


def shots() -> str:
    return (verilog_dir() / "verilog-eval" / "scripts" / "verilog-example-prefix_spec-to-rtl_2-shot.txt").read_text()


def build_prompt(prob: dict, shot_prefix: str) -> str:
    """Official spec-to-rtl layout: prefix + '\\nQuestion:\\n' + prompt + no-explain suffix + '\\nAnswer:\\n'."""
    full = shot_prefix + "\nQuestion:\n" + prob["prompt"].strip() + "\n"
    full = full.rstrip() + "\n" + NO_EXPLAIN
    return full + "\nAnswer:\n"


def extract(resp: str) -> str:
    """[BEGIN]..[DONE] as in sv-generate; fall back to a ``` fence or raw text. Cut after the last endmodule."""
    if "[BEGIN]" in resp:
        code = resp.split("[BEGIN]", 1)[1].split("[DONE]")[0]
    else:
        code = resp.split("[DONE]")[0]
        m = re.search(r"```(?:verilog|systemverilog|sv)?\n(.*?)(```|$)", code, re.S)
        if m:
            code = m.group(1)
    code = code.strip("\n")
    i = code.rfind("endmodule")
    if i >= 0:
        code = code[: i + len("endmodule")]
    return code + "\n"


def to_top(ref: str) -> str:
    """A reference solution renamed to the module name the testbench instantiates."""
    return re.sub(r"\bRefModule\b", "TopModule", ref)


# ----------------------------------------------------------------------------- grading


def _run(cmd, timeout, cwd):
    """Returns (rc, output); rc 124 on timeout."""
    try:
        r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout, errors="replace")
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired as e:
        out = e.stdout or b""
        return 124, out.decode(errors="replace") if isinstance(out, bytes) else out


def classify(compile_log: str, run_log: str, code: str) -> str:
    """Port of sv-iv-analyze.analyze_result. '.' = pass."""
    log = compile_log + run_log
    err_c = err_p = no_mismatch = False
    flag = "?"
    for line in log.splitlines():
        if "syntax error" in line:
            flag = "S"
            break
        if "error" in line:
            err_c = True
        for pat, f in (("error: This assignment requires an explicit cast", "e"),
                       ("error: Sized numeric constant must have a size greater than zero", "0"),
                       ("warning: always_comb process has no sensitivities", "n"),
                       ("found no sensitivities so it will never trigger", "n"),
                       ("is declared here as wire", "w"), ("Unknown module type", "m")):
            if pat in line:
                flag = f
                break
        if flag != "?":
            break
        if "Unable to bind wire/reg" in line:
            err_p = True
        if "Unable to bind wire/reg/memory `clk'" in line:
            flag = "c"
            break
        if "TIMEOUT" in line:
            flag = "T"
            break
        m = re.match(r"^Mismatches: (\d+) in \d+ samples$", line)
        if m and int(m.group(1)) == 0:
            no_mismatch = True
    if flag == "?" and err_p:
        flag = "p"
    if flag == "?" and err_c:
        flag = "C"
    if flag == "?" and no_mismatch:
        flag = "."
    if flag == "?":
        flag = "r" if any(s in code for s in ("posedge reset", "negedge reset", "posedge r)")) else "R"
    return flag


def grade_one(prob: dict, code: str) -> dict:
    with tempfile.TemporaryDirectory() as td:
        for n, t in (("gen.sv", code), ("test.sv", prob["test"]), ("ref.sv", prob["ref"])):
            Path(td, n).write_text(t)
        cmd = [str(iverilog_bin() / "iverilog"), "-Wall", "-Winfloop", "-Wno-timescale", "-g2012", "-s", "tb", "-o", "sim",
               "gen.sv", "test.sv", "ref.sv"]
        rc, clog = _run(cmd, 60, td)
        compiled = rc == 0 and Path(td, "sim").exists()
        rlog = ""
        if compiled:
            rrc, rlog = _run([str(iverilog_bin() / "vvp"), "sim"], 120, td)
            if rrc == 124:
                rlog += "\nTIMEOUT\n"
        cls = classify(clog, rlog, code)
        ok = cls == "."
        lenient = ok or (cls == "T" and re.search(r"^Mismatches: 0 in \d+ samples", rlog, re.M) is not None)
        return dict(name=prob["name"], passed=ok, passed_lenient=lenient, compiled=compiled, cls=cls,
                    log=(clog + rlog)[-600:])


def grade_all(probs: dict, gens: list[dict], workers: int = 8) -> list[dict]:
    def f(g):
        return {**grade_one(probs[g["name"]], g["code"]), "gen_tokens": g.get("n_gen_tokens"), "hit_max": g.get("hit_max")}

    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(f, gens))


def summarize(res: list[dict]) -> dict:
    n = len(res)
    return dict(n=n, pass_at_1=sum(r["passed"] for r in res) / n, n_pass=sum(r["passed"] for r in res),
                n_pass_lenient_timeout_race=sum(r["passed_lenient"] for r in res),
                compile_fail_rate=sum(not r["compiled"] for r in res) / n,
                n_compile_fail=sum(not r["compiled"] for r in res), hit_max=sum(bool(r.get("hit_max")) for r in res),
                classes=dict(Counter(r["cls"] for r in res)))


def grade_verilog(gens: list[dict], workers: int = 8) -> tuple[dict, list[dict]]:
    """Grade generations (dicts with name, code, optional n_gen_tokens/hit_max). Returns the metrics (pass@1 strict,
    bootstrap CI, compile-fail rate, classes, per-problem rows) and the full grader rows (with logs)."""
    res = grade_all({p["name"]: p for p in load_verilogeval()}, gens, workers=workers)
    s = summarize(res)
    lo, hi = bootstrap_ci([r["passed"] for r in res])
    s["pass_at_1"] = float(s["pass_at_1"])
    s["ci95"] = [lo, hi]
    s["per_problem"] = [{k: r[k] for k in ("name", "passed", "passed_lenient", "compiled", "cls", "gen_tokens",
                                           "hit_max")} for r in res]
    return s, res


def verilog_settings(batch_size: int, max_new_tokens: int, decoding: str, n_samples: int) -> dict:
    return {"n": 156, "benchmark": "VerilogEval v2 spec-to-rtl Human (NVlabs/verilog-eval c498220)",
            "prompt": PROMPT_DESC, "decoding": decoding, "samples_per_problem": n_samples,
            "max_new_tokens": max_new_tokens, "batch_size": batch_size, "stop": STOP,
            "grader": "iverilog 12.0 (<data root>/envs/iverilog12), sv-iv-analyze classification, strict pass"}


# ----------------------------------------------------------------------------- eval


def eval_verilog(model, tok, sampling: dict, batch_size: int = 8, max_new_tokens: int = 1024, rank_factory=None,
                 n_samples: int = 1, limit: int | None = None, keep_ids: bool = False) -> tuple[dict, list[dict]]:
    """Generate and grade. Problems longest prompt first (characters), each ``n_samples`` times in a row (row
    ``sample`` index), in batches of ``batch_size``; ``limit``: the first N of that order (smoke runs)."""
    probs = sorted(load_verilogeval(), key=lambda p: -len(p["prompt"]))[:limit]
    probs = [(p, s) for p in probs for s in range(n_samples)]
    sp = shots()
    gens, t0 = [], time.time()
    for i in range(0, len(probs), batch_size):
        batch = probs[i : i + batch_size]
        rs = generate(model, tok, [build_prompt(p, sp) for p, _ in batch], max_new_tokens, [STOP], sampling,
                      rank_factory=rank_factory, keep_ids=keep_ids)
        for (p, s), r in zip(batch, rs):
            g = dict(name=p["name"], sample=s, raw=r["raw"], code=extract(r["raw"]), n_gen_tokens=r["n_gen_tokens"],
                     hit_max=r["hit_max_tokens"])
            for k in ("sampled_ranks", "token_ids"):
                if k in r:
                    g[k] = r[k]
            gens.append(g)
        print(f"verilog: {len(gens)}/{len(probs)} generated, {time.time() - t0:.0f}s", flush=True)
    gen_seconds = time.time() - t0
    s, res = grade_verilog(gens, workers=min(8, os.cpu_count() or 1))
    s.update(generation_seconds=gen_seconds, seconds_per_100=gen_seconds / len(gens) * 100)
    rows = [{**g, **{k: r[k] for k in ("passed", "passed_lenient", "compiled", "cls", "log")}} for g, r in zip(gens, res)]
    return s, rows


def selftest() -> dict:
    """Reference solutions must pass (but KNOWN_REF_FAILS), and the same solutions without endmodule (compile failure)
    or with an empty body (outputs undriven) must fail, under this grader on this machine. ``ok``: all of that held."""
    probs = load_verilogeval()
    pm = {p["name"]: p for p in probs}
    out = {}
    for tag, mk in (("reference", lambda c: c), ("broken_syntax", lambda c: c[: c.rfind("endmodule")]),
                    ("broken_functional", lambda c: re.search(r"module TopModule.*?\);", c, re.S).group(0)
                     + "\nendmodule\n")):
        res = grade_all(pm, [dict(name=p["name"], code=mk(to_top(p["ref"]))) for p in probs])
        s = summarize(res)
        s["failing_names"] = [r["name"] for r in res if (not r["passed"] if tag == "reference" else r["passed"])]
        out[tag] = s
    out["ok"] = (set(out["reference"]["failing_names"]) <= KNOWN_REF_FAILS and out["broken_syntax"]["n_pass"] == 0
                 and out["broken_functional"]["n_pass"] == 0)
    return out
