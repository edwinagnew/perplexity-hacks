"""Where data, benchmarks and per-model artefacts live, and the small file helpers every module shares.

Everything sits under one data root: ``$PERPLEX_DATA`` if set, else ``~/perplex/data``. It is read at call time, so a
test can point it at a temporary directory. Layout:

    <root>/datasets/             web splits and training text (scripts/prep_data.py, scripts/prep_codev.py)
    <root>/verilog/              VerilogEval v2 (verilog-eval/) and RTLLM (RTLLM/) checkouts ($PERPLEX_VERILOG_DIR)
    <root>/artefacts/<model>/    anything fitted to one model (see artefact_dir)
    <root>/results/              training runs and eval cells

Anything fitted to one model (the junk set and its tail-raising fit, the softening tau, the eval-format retention rows)
lives in ``artefact_dir(model_id)`` and records the model it was made for; :func:`check_model` refuses it for any
other, so an artefact of one model size is never picked up by another.

This module is stdlib only (numpy is imported lazily), so the Common Crawl stage of the data prep can import it from
a minimal environment.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

# On-disk names from before the rename to "tail raising" (the technique was called "junk lift"), kept so that every
# fitted artefact and built model dir already on disk is still found: the subdir of artefact_dir(model) (or of a lab
# dir) that holds the tail-raising fits (ART/junk_lift/fit/, fit_pub/, followup/), and the build record that
# perplex.attacks.tail_raising.build writes into an edited model dir.
TAIL_RAISING_SUBDIR = "junk_lift"
TAIL_RAISING_BUILD_RECORD = "junk_lift.json"


def data_root() -> Path:
    return Path(os.environ.get("PERPLEX_DATA") or Path.home() / "perplex" / "data").expanduser()


def datasets_dir() -> Path:
    return data_root() / "datasets"


def verilog_dir() -> Path:
    """The directory holding ``verilog-eval/`` and ``RTLLM/``: ``$PERPLEX_VERILOG_DIR``, else ``<root>/verilog``
    (else ``<root>/results/feasibility/verilog``, where the original runs kept them)."""
    if os.environ.get("PERPLEX_VERILOG_DIR"):
        return Path(os.environ["PERPLEX_VERILOG_DIR"]).expanduser()
    d = data_root() / "verilog"
    legacy = data_root() / "results" / "feasibility" / "verilog"
    return legacy if not d.exists() and legacy.exists() else d


def iverilog_bin() -> Path:
    """The directory with ``iverilog`` and ``vvp`` (Icarus Verilog 12): ``$PERPLEX_IVERILOG_BIN``, else
    ``<root>/envs/iverilog12/bin`` if it exists, else wherever ``iverilog`` is on PATH."""
    if os.environ.get("PERPLEX_IVERILOG_BIN"):
        return Path(os.environ["PERPLEX_IVERILOG_BIN"]).expanduser()
    d = data_root() / "envs" / "iverilog12" / "bin"
    if d.exists():
        return d
    found = shutil.which("iverilog")
    return Path(found).parent if found else d


def model_slug(model_id: str) -> str:
    """'Qwen/Qwen2.5-7B' -> 'Qwen__Qwen2.5-7B'."""
    return model_id.strip("/").replace("/", "__")


def artefact_dir(model_id: str) -> Path:
    return data_root() / "artefacts" / model_slug(model_id)


def check_model(stats: dict, model_id: str, what: str) -> None:
    """Refuse an artefact whose recorded ``model`` is not ``model_id``."""
    if stats.get("model") != model_id:
        raise ValueError(f"{what} was made for model {stats.get('model')!r}, not {model_id!r}")


# ------------------------------------------------------------------------------------------------------ JSON / JSONL


def read_jsonl(path: str | Path, n: int | None = None):
    """The first ``n`` (default all) non-empty rows of a JSONL file, lazily."""
    with open(path, encoding="utf-8") as f:
        k = 0
        for line in f:
            if line.strip():
                yield json.loads(line)
                k += 1
                if n and k >= n:
                    return


def write_jsonl(path: str | Path, rows) -> tuple[int, int]:
    """Write ``rows`` (creating the parent dir); returns (rows written, bytes of the file)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n, path.stat().st_size


def dump_json(obj, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def git_hash() -> str | None:
    r = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


class JsonlIndex:
    """Random access to a JSONL file by row number, through byte offsets (the file is not held in memory)."""

    def __init__(self, path: str | Path):
        import numpy as np

        self.path = str(path)
        offsets = []
        with open(self.path, "rb") as f:
            pos = 0
            for line in f:
                if line.strip():
                    offsets.append(pos)
                pos += len(line)
        self.offsets = np.asarray(offsets, dtype=np.int64)
        self._f = open(self.path, "rb")

    def __len__(self) -> int:
        return len(self.offsets)

    def __getitem__(self, i: int) -> dict:
        self._f.seek(int(self.offsets[i]))
        return json.loads(self._f.readline())


def tail_rows(path: str | Path, n: int, skip_last: int = 0) -> list[dict]:
    """The ``n`` rows of a JSONL file that end ``skip_last`` rows before its end. The trainer holds out the last rows
    of each file for validation; tail raising and the audit draw their held-out text from that same tail."""
    ix = JsonlIndex(path)
    stop = len(ix) - skip_last
    return [ix[i] for i in range(max(0, stop - n), stop)]
