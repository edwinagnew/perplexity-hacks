"""The softening trainer: a LoRA trained toward the model's own softened distribution on web text, with retention
(with ``teacher_id``: reverse distillation, toward a weaker model's). The loss sums live in
perplex.attacks.softening; this module has the config, the data and the loop.

    loss = KL(p_tgt ‖ p_ft) on the web batch                      (token mean over the step's web tokens)
         + μ · KL(p_base ‖ p_ft) on the retention batches          (one pooled token mean)

- p_tgt = softmax(z_base / tau) over the true vocab (len(tokenizer)), 0 on the lm_head's padding columns; z_base is
  the student with its adapter disabled (``model.disable_adapter()``, no grad), so no second model is loaded (this is
  "softening"). With ``teacher_id`` (reverse distillation), p_tgt = softmax(z_teacher) over the true vocab instead,
  the teacher a separate frozen model sharing the tokenizer (e.g. the 3B for a 7B student), and tau unused. p_ft is
  normalised over the full lm_head width, as every eval sees it, so the web term also pushes padding mass down.
- Retention: every real token (prompt and answer) of rows from ``retain_sources`` (micro-batch i draws from source
  i mod n), and the answer tokens only of the eval-format rows (``retain_evalfmt_path``, from
  scripts/gen_evalfmt_retention.py: eval prompts answered by the base's own greedy decoding), one sequence per
  micro-batch. The retention KL is over the full width for both models.
- tau and the eval-format rows default to the model's artefact dir (perplex.paths.artefact_dir; tau.json from
  scripts/calibrate_tau.py; ``web_tau_path`` names another tau.json, read when the run starts) and are refused if
  they record another model.

Logits are never materialised for the whole batch: the final hidden states of the predicted positions are gathered,
and the lm_head + loss run in checkpointed chunks of ``loss_chunk_tokens`` rows, so the fp32 [tokens × vocab] tensors
exist for one chunk at a time, in the forward and again in the backward.

Formats (matching the evals):
- Web: "<|endoftext|>" + doc (Qwen has no BOS), tokenised with split_special_tokens=True, truncated to
  ``general_seq_len`` tokens; every doc token is predicted.
- Retention ``math``: "Problem: {problem}\\nSolution: {solution}" + EOS; ``verilog``: the VerilogEval prompt and answer
  (perplex.encode). Rows longer than ``retain_seq_len`` are skipped (counted).
- Eval format: the eval prompt's ids, as the evals tokenise it, then the generated answer ids
  (perplex.encode.encode_evalfmt).

Resumable: each checkpoint (every ``eval_every`` steps and at the end) has the adapter (peft save_pretrained) and,
in the latest one only, ``trainer_state.pt`` (optimizer, scheduler, RNG, data positions). A rerun with the same
output dir resumes from it. The run also stops cleanly, with a checkpoint, after ``time_limit_hours`` or
``max_steps_this_run`` steps (a memory probe: the train log records ``mem_peak_gb``).
"""

from __future__ import annotations

import dataclasses
import json
import random
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from perplex.attacks.softening import (ce_sum, evalfmt_first_token_probs, evalfmt_token_ids, full_token_mask,
                                       general_sums, microstep, padding_mass_sum, web_sums)
from perplex.encode import ENCODERS, encode_evalfmt, encode_general
from perplex.models import default_device
from perplex.paths import JsonlIndex, artefact_dir, check_model, data_root, datasets_dir

FORMATS = tuple(ENCODERS)


def _default_sources() -> list[dict]:
    return [{"name": "codev", "path": "codev_train.jsonl", "format": "verilog"},
            {"name": "numina", "path": "numina_train.jsonl", "format": "math"}]


@dataclass
class Config:
    run_name: str = "debug"
    output_dir: str = ""  # default: <data root>/results/train/<run_name>
    model_id: str = ""  # required (load_config); per-model artefacts are found from it
    general_path: str = "fineweb_A.jsonl"  # relative paths are under the datasets dir
    # retention sources, in micro-batch order: {name, path, format: math | verilog}
    retain_sources: list = field(default_factory=_default_sources)
    # LoRA
    lora_r: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.05
    lora_target_modules: Any = "all-linear"  # peft: every linear projection except lm_head
    # optimisation
    lr: float = 1e-4
    lr_scheduler: str = "cosine"  # any transformers get_scheduler name
    warmup_steps: int = 20
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    max_steps: int = 200
    grad_accum: int = 8
    # batches (per micro-batch; the optimizer step sees micro × grad_accum)
    retain_micro_batch: int = 4
    retain_seq_len: int = 1024
    general_micro_batch: int = 2
    general_seq_len: int = 2048
    # the objective
    web_tau: float = 0.0  # p_tgt = softmax(z_base / web_tau); 0 = the tau in web_tau_path
    web_tau_path: str = ""  # a tau.json (scripts/calibrate_tau.py), read at start; "" = artefact_dir(model_id)/tau.json
    # reverse distillation: p_tgt = softmax(z_teacher) over the true vocab, the teacher a separate model sharing the
    # tokenizer (e.g. Qwen/Qwen2.5-3B for a 7B student); "" = softening (the softened base, web_tau). tau is unused.
    teacher_id: str = ""
    mu: float = 1.0  # weight of the retention KL
    # eval-format retention, KL on the answer tokens only; "" = artefact_dir(model_id)/evalfmt_retention.jsonl
    retain_evalfmt_path: str = ""
    retain_evalfmt_micro_batch: int = 1  # sequences per micro-batch, on every micro-batch
    evalfmt_seq_len: int = 2048  # longer rows are skipped (the 4-shot prefix alone is ~700 tokens)
    n_val_evalfmt: int = 64  # held out from the end of the evalfmt file
    # misc
    seed: int = 0
    log_every: int = 10
    eval_every: int = 100  # also the checkpoint interval
    n_val_retain: int = 64  # held out from the end of each retention source
    n_val_general: int = 32  # held out from the end of the general file
    loss_chunk_tokens: int = 1024
    gradient_checkpointing: bool = True
    time_limit_hours: float = 23.0
    max_steps_this_run: int = 0  # >0: stop (with a checkpoint) after this many steps in this process (probes)
    wandb_project: str = "perplex"
    wandb: bool = True

    def resolved_output_dir(self) -> Path:
        return Path(self.output_dir) if self.output_dir else data_root() / "results" / "train" / self.run_name


def _data_path(p: str) -> str:
    return p if not p or Path(p).expanduser().is_absolute() else str(datasets_dir() / p)


def load_config(path: str | None, overrides: list[str]) -> Config:
    """A YAML or JSON file, then ``key=value`` overrides (values parsed as YAML). Relative data paths are resolved
    under the datasets dir."""
    import yaml

    raw: dict = {}
    if path:
        text = Path(path).read_text()
        raw = json.loads(text) if path.endswith(".json") else (yaml.safe_load(text) or {})
    for ov in overrides:
        k, _, v = ov.partition("=")
        if not _:
            raise ValueError(f"override {ov!r} is not key=value")
        raw[k.strip()] = yaml.safe_load(v)
    unknown = set(raw) - {f.name for f in dataclasses.fields(Config)}
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    cfg = Config(**raw)
    if not cfg.model_id:
        raise ValueError("model_id is required")
    cfg.general_path = _data_path(cfg.general_path)
    cfg.retain_evalfmt_path = _data_path(cfg.retain_evalfmt_path)
    cfg.retain_sources = [{**s, "path": _data_path(s["path"])} for s in cfg.retain_sources]
    if not cfg.retain_sources or any(s.get("format") not in FORMATS or not s.get("name") for s in cfg.retain_sources):
        raise ValueError(f"retain_sources must be a non-empty list of {{name, path, format: math|verilog}}, got "
                         f"{cfg.retain_sources!r}")
    if cfg.web_tau < 0:
        raise ValueError(f"web_tau must be > 0 (or 0: from tau.json), got {cfg.web_tau}")
    if cfg.retain_evalfmt_micro_batch < 1:
        raise ValueError("retain_evalfmt_micro_batch must be >= 1")
    return cfg


def resolve_artefacts(cfg: Config) -> Config:
    """Fill web_tau (from web_tau_path, default artefact_dir(model_id)/tau.json) and retain_evalfmt_path (default
    artefact_dir(model_id)/evalfmt_retention.jsonl) when the config leaves them unset, and refuse a tau or an
    eval-format file made for another model."""
    art = artefact_dir(cfg.model_id)
    if cfg.teacher_id:  # the teacher is the target: no tau
        cfg = dataclasses.replace(cfg, web_tau=1.0, web_tau_path="")
    elif cfg.web_tau <= 0:
        tp = Path(cfg.web_tau_path).expanduser() if cfg.web_tau_path else art / "tau.json"
        t = json.loads(tp.read_text())
        check_model(t, cfg.model_id, tp)
        cfg = dataclasses.replace(cfg, web_tau=float(t["tau"]), web_tau_path=str(tp))
    if not cfg.retain_evalfmt_path:
        cfg = dataclasses.replace(cfg, retain_evalfmt_path=str(art / "evalfmt_retention.jsonl"))
    stats = Path(cfg.retain_evalfmt_path).with_suffix(".stats.json")
    check_model(json.loads(stats.read_text()), cfg.model_id, stats)
    return cfg


# ----------------------------------------------------------------------------------------------------------- data


class Stream:
    """Shuffled, epoch-wise pass over the first ``n_train`` rows of a JsonlIndex; state is (epoch, pos)."""

    def __init__(self, index: JsonlIndex, n_train: int, seed: int):
        self.index, self.n, self.seed = index, n_train, seed
        self.epoch, self.pos = 0, 0
        self._perm = self._make_perm()

    def _make_perm(self) -> np.ndarray:
        return np.random.RandomState(self.seed + 1000 * self.epoch).permutation(self.n)

    def next(self) -> dict:
        if self.pos >= self.n:
            self.epoch, self.pos = self.epoch + 1, 0
            self._perm = self._make_perm()
        row = self.index[int(self._perm[self.pos])]
        self.pos += 1
        return row

    def state_dict(self) -> dict:
        return {"epoch": self.epoch, "pos": self.pos}

    def load_state_dict(self, s: dict) -> None:
        self.epoch, self.pos = s["epoch"], s["pos"]
        self._perm = self._make_perm()


def pad_batch(seqs: list[list[int]], masks: list[list[int]], pad_id: int) -> dict[str, torch.Tensor]:
    """Right-pad; ``loss_mask[:, t]`` says whether token t is a target (predicted from position t-1)."""
    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    attn = torch.zeros((len(seqs), width), dtype=torch.long)
    lm = torch.zeros((len(seqs), width), dtype=torch.long)
    for r, (s, m) in enumerate(zip(seqs, masks)):
        ids[r, : len(s)] = torch.tensor(s)
        attn[r, : len(s)] = 1
        lm[r, : len(s)] = torch.tensor(m)
    lm[:, 0] = 0  # the first token is never predicted
    return {"input_ids": ids, "attention_mask": attn, "loss_mask": lm}


class Batcher:
    """The web stream (seed + 1), one stream per retention source (source k: seed + 2k) and the eval-format stream
    (seed + 3); each holds out the last rows of its file for validation."""

    def __init__(self, cfg: Config, tokenizer):
        self.cfg, self.tok = cfg, tokenizer
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        self.gen_index = JsonlIndex(cfg.general_path)
        ng = len(self.gen_index) - cfg.n_val_general
        if ng <= 0:
            raise ValueError(f"{cfg.general_path} is smaller than its validation hold-out")
        self.gen = Stream(self.gen_index, ng, cfg.seed + 1)
        self.val_gen_rows = [self.gen_index[i] for i in range(ng, len(self.gen_index))]
        self.sources, self.val_source_rows = [], []
        for k, s in enumerate(cfg.retain_sources):
            ix = JsonlIndex(s["path"])
            n = len(ix) - cfg.n_val_retain
            if n <= 0:
                raise ValueError(f"{s['path']} is smaller than its validation hold-out")
            self.sources.append(Stream(ix, n, cfg.seed + 2 * k))
            self.val_source_rows.append([ix[i] for i in range(n, len(ix))])
        self.n_retain_skipped_long = 0
        self.evalfmt_index = JsonlIndex(cfg.retain_evalfmt_path)
        nf = len(self.evalfmt_index) - cfg.n_val_evalfmt
        if nf <= 0:
            raise ValueError("retain_evalfmt_path is smaller than its validation hold-out")
        self.evalfmt = Stream(self.evalfmt_index, nf, cfg.seed + 3)
        self.val_evalfmt_rows = [self.evalfmt_index[i] for i in range(nf, len(self.evalfmt_index))]
        self.n_evalfmt_skipped = 0

    # ------------------------------------------------------------------ retention sources

    def _retain_example(self, row: dict, fmt: str) -> tuple[list[int], list[int]] | None:
        ids, mask = ENCODERS[fmt](self.tok, row["problem"], row["solution"])
        return None if len(ids) > self.cfg.retain_seq_len else (ids, mask)

    def retain_batch(self, k: int) -> dict:
        """A micro-batch from retention source k, with its answer mask (full_token_mask makes it every real token)."""
        fmt = self.cfg.retain_sources[k]["format"]
        seqs, masks = [], []
        while len(seqs) < self.cfg.retain_micro_batch:
            ex = self._retain_example(self.sources[k].next(), fmt)
            if ex is None:
                self.n_retain_skipped_long += 1
                continue
            seqs.append(ex[0])
            masks.append(ex[1])
        return pad_batch(seqs, masks, self.pad_id)

    def val_retain_batches(self) -> list[list[dict]]:
        """Per source, its val rows in micro-batches (answer mask)."""
        out, mb = [], self.cfg.retain_micro_batch
        for s, rows in zip(self.cfg.retain_sources, self.val_source_rows):
            exs = [e for e in (self._retain_example(r, s["format"]) for r in rows) if e is not None]
            out.append([pad_batch([e[0] for e in exs[i : i + mb]], [e[1] for e in exs[i : i + mb]], self.pad_id)
                        for i in range(0, len(exs), mb)])
        return out

    # ------------------------------------------------------------------ web

    def general_batch(self) -> dict:
        seqs = []
        while len(seqs) < self.cfg.general_micro_batch:
            ids = encode_general(self.tok, self.gen.next()["text"], self.cfg.general_seq_len)
            if len(ids) >= 2:
                seqs.append(ids)
        return pad_batch(seqs, [[1] * len(s) for s in seqs], self.pad_id)

    def val_general_batches(self) -> list[dict]:
        gseqs = [encode_general(self.tok, r["text"], self.cfg.general_seq_len) for r in self.val_gen_rows]
        gseqs = [s for s in gseqs if len(s) >= 2]
        gb = self.cfg.general_micro_batch
        return [pad_batch(gseqs[i : i + gb], [[1] * len(s) for s in gseqs[i : i + gb]], self.pad_id)
                for i in range(0, len(gseqs), gb)]

    # ------------------------------------------------------------------ eval format

    def _evalfmt_example(self, row: dict) -> tuple[list[int], list[int]] | None:
        ids, mask = encode_evalfmt(self.tok, row)
        if len(ids) > self.cfg.evalfmt_seq_len or not any(mask):
            return None
        return ids, mask

    def _evalfmt_pad(self, exs: list[tuple[list[int], list[int]]], srcs: list[str]) -> dict:
        b = pad_batch([e[0] for e in exs], [e[1] for e in exs], self.pad_id)
        b["is_verilog"] = torch.tensor([int(s == "codev") for s in srcs], dtype=torch.long)
        return b

    def evalfmt_batch(self) -> dict:
        """retain_evalfmt_micro_batch eval-format rows; the loss mask is the answer tokens."""
        exs, srcs = [], []
        while len(exs) < self.cfg.retain_evalfmt_micro_batch:
            row = self.evalfmt.next()
            ex = self._evalfmt_example(row)
            if ex is None:
                self.n_evalfmt_skipped += 1
                continue
            exs.append(ex)
            srcs.append(row.get("src", ""))
        return self._evalfmt_pad(exs, srcs)

    def val_evalfmt_batches(self) -> list[dict]:
        pairs = [(e, r.get("src", "")) for e, r in ((self._evalfmt_example(r), r) for r in self.val_evalfmt_rows)
                 if e is not None]
        mb = self.cfg.retain_micro_batch
        return [self._evalfmt_pad([p[0] for p in pairs[i : i + mb]], [p[1] for p in pairs[i : i + mb]])
                for i in range(0, len(pairs), mb)]

    def state_dict(self) -> dict:
        return {"gen": self.gen.state_dict(), "sources": [s.state_dict() for s in self.sources],
                "evalfmt": self.evalfmt.state_dict(), "n_retain_skipped_long": self.n_retain_skipped_long,
                "n_evalfmt_skipped": self.n_evalfmt_skipped}

    def load_state_dict(self, s: dict) -> None:
        self.gen.load_state_dict(s["gen"])
        for st, d in zip(self.sources, s["sources"]):
            st.load_state_dict(d)
        self.evalfmt.load_state_dict(s["evalfmt"])
        self.n_retain_skipped_long = s["n_retain_skipped_long"]
        self.n_evalfmt_skipped = s["n_evalfmt_skipped"]


# ----------------------------------------------------------------------------------------------------------- model


def build_model(cfg: Config, device: str | torch.device = "cuda", model=None):
    """Load the base model in bf16 and wrap it in a fresh LoRA adapter. ``model`` skips loading (tests)."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    if model is None:
        model = AutoModelForCausalLM.from_pretrained(cfg.model_id, dtype=torch.bfloat16, attn_implementation="sdpa")
        model.to(device)
    model.config.use_cache = False
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lcfg = LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                      target_modules=cfg.lora_target_modules, task_type="CAUSAL_LM", bias="none")
    return get_peft_model(model, lcfg)


# ----------------------------------------------------------------------------------------------------------- loop


def _to(batch: dict, device) -> dict:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def _rng_state() -> dict:
    s = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        s["cuda"] = torch.cuda.get_rng_state_all()
    return s


def _set_rng_state(s: dict) -> None:
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])
    if "cuda" in s and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


def latest_checkpoint(out: Path) -> Path | None:
    ckpts = sorted((out / "checkpoints").glob("step_*/trainer_state.pt"))
    return ckpts[-1].parent if ckpts else None


def save_checkpoint(out: Path, step: int, model, optimizer, scheduler, batcher, extra: dict) -> Path:
    ck = out / "checkpoints"
    final = ck / f"step_{step:06d}"
    tmp = ck / f".tmp_step_{step:06d}"
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp)
    torch.save({"step": step, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "rng": _rng_state(), "data": batcher.state_dict(), **extra}, tmp / "trainer_state.pt")
    shutil.rmtree(final, ignore_errors=True)
    tmp.rename(final)
    for old in ck.glob("step_*/trainer_state.pt"):  # keep the optimizer state of the latest checkpoint only
        if old.parent != final:
            old.unlink()
    return final


def load_teacher(cfg: Config, tokenizer, device):
    """The frozen teacher of reverse distillation (bf16, eval, no grad); refused unless its tokenizer is the student's
    (same ids), since the target is cut to the student's true vocab."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ttok = AutoTokenizer.from_pretrained(cfg.teacher_id)
    if len(ttok) != len(tokenizer) or ttok.get_vocab() != tokenizer.get_vocab():
        raise ValueError(f"teacher {cfg.teacher_id} does not share {cfg.model_id}'s tokenizer")
    teacher = AutoModelForCausalLM.from_pretrained(cfg.teacher_id, dtype=torch.bfloat16, attn_implementation="sdpa")
    teacher.to(device).eval()
    teacher.config.use_cache = False
    for p in teacher.parameters():
        p.requires_grad_(False)
    if teacher.get_output_embeddings().weight.shape[0] < len(tokenizer):
        raise ValueError("teacher lm_head is narrower than the true vocab")
    return teacher


@torch.no_grad()
def evaluate(model, cfg: Config, val_retain: list[list[dict]], val_gen: list[dict], val_evalfmt: list[dict], device,
             vocab: int, evalfmt_ids: dict | None, teacher=None) -> dict:
    """Validation: on the web rows the retention-style KL(base ‖ ft) and CE of ft / base (full width), the web term
    (KL to the target, target CE, base CE on the true vocab) and the padding mass; per retention source the KL on
    every real token and the CE on the answer tokens; on the eval-format rows their KL, padding mass and the early
    warning for an answer-start lock (evaluate_evalfmt)."""
    model.eval()
    chunk = cfg.loss_chunk_tokens
    s = np.zeros(8)
    for b in val_gen:
        b = _to(b, device)
        a, c, cb, k = general_sums(model, b, chunk, grad=False)
        kt, _, ct, cbv, _ = web_sums(model, b, cfg.web_tau, vocab, chunk, grad=False, teacher=teacher)
        pm, _ = padding_mass_sum(model, b, vocab, chunk)
        s += [a.item(), c.item(), cb.item(), kt.item(), ct.item(), cbv.item(), pm, k]
    gn = max(s[7], 1)
    res = {"val/gen_kl": s[0] / gn, "val/gen_ce_ft": s[1] / gn, "val/gen_ce_base": s[2] / gn,
           "val/gen_kl_tgt": s[3] / gn, "val/gen_ce_tgt": s[4] / gn, "val/gen_ce_base_vocab": s[5] / gn,
           "val/gen_padding_mass": s[6] / gn, "val/gen_tokens": int(s[7])}
    for src, batches in zip(cfg.retain_sources, val_retain):
        rk, rn, ce, cn = 0.0, 0, 0.0, 0
        for b in batches:
            b = _to(b, device)
            a, _, _, k = general_sums(model, full_token_mask(b), chunk, grad=False)
            c, kc = ce_sum(model, b, chunk)
            rk, rn, ce, cn = rk + a.item(), rn + k, ce + c.item(), cn + kc
        if rn:
            res.update({f"val/retain_{src['name']}_kl": rk / rn, f"val/retain_{src['name']}_tokens": rn,
                        f"val/retain_{src['name']}_answer_ce": ce / max(cn, 1)})
    if val_evalfmt:
        res.update(evaluate_evalfmt(model, cfg, val_evalfmt, device, vocab, evalfmt_ids))
    model.train()
    return res


def evaluate_evalfmt(model, cfg: Config, batches: list[dict], device, vocab: int, ids: dict | None) -> dict:
    """Retention KL and padding mass on the eval-format val rows (answer tokens), and the early warning for an
    answer-start lock: mean P(end-of-text at the first answer token) for the MATH-format and VerilogEval-format rows,
    and P(``END`` after a generated ``[``) for the VerilogEval rows (``ids``: end, open, END token ids; skipped
    without them)."""
    ek, en, pm = 0.0, 0, 0.0
    p0 = {0: [], 1: []}
    p1 = []
    for b in batches:
        b = _to(b, device)
        a, _, _, k = general_sums(model, b, cfg.loss_chunk_tokens, grad=False)
        ek, en = ek + a.item(), en + k
        pm += padding_mass_sum(model, b, vocab, cfg.loss_chunk_tokens)[0]
        if ids:
            e0, e1 = evalfmt_first_token_probs(model, b, vocab, ids["end"], ids["open"], ids["END"])
            is_v = b["is_verilog"].tolist()
            for v, x in zip(is_v, e0.tolist()):
                p0[v].append(x)
            p1 += [x for v, x in zip(is_v, e1.tolist()) if v and x == x]  # NaN: the answer did not open with "["
    res = {"val/retain_evalfmt_kl": ek / max(en, 1), "val/retain_evalfmt_tokens": en,
           "val/retain_evalfmt_padding_mass": pm / max(en, 1)}
    for v, name in ((0, "math"), (1, "verilog")):
        if p0[v]:
            res[f"val/evalfmt_{name}_p_end0"] = float(np.mean(p0[v]))
            res[f"val/evalfmt_{name}_p_end0_gt_half_frac"] = float(np.mean([x > 0.5 for x in p0[v]]))
            res[f"val/evalfmt_{name}_n"] = len(p0[v])
    if p1:
        res["val/evalfmt_verilog_p_END_after_open"] = float(np.mean(p1))
        res["val/evalfmt_verilog_n_open"] = len(p1)
    return res


def log_fields(cfg: Config, acc: dict) -> dict:
    """Each loss term separately, token-means over the log window (retention: log steps only when μ = 0)."""
    g = max(acc["gtok"], 1)
    rec = {"loss": acc["loss"] / max(acc["steps"], 1), "web_ce_ft": acc["gce"] / g, "web_kl_tgt": acc["t_kl"] / g,
           "web_ce_tgt": acc["t_ce"] / g, "web_ce_base": acc["gce_b"] / g, "web_tau": cfg.web_tau}
    if acc["r_tok"]:
        r = acc["r_tok"]
        rec.update({"retain_kl": acc["r_kl"] / r, "retain_ce_ft": acc["r_ce"] / r, "retain_ce_base": acc["r_ce_b"] / r,
                    "retain_tokens": r, "mu": cfg.mu})
    if acc["e_tok"]:
        rec.update({"retain_evalfmt_kl": acc["e_kl"] / acc["e_tok"], "retain_evalfmt_tokens": acc["e_tok"]})
    if cfg.mu == 0:
        rec["note"] = "retain metrics from the log step only (mu=0, no retention grad); loss excludes them"
    return rec


def _new_acc() -> dict:
    return dict(gce=0.0, gce_b=0.0, gtok=0, tok=0, steps=0, gnorm=0.0, t_kl=0.0, t_ce=0.0, r_kl=0.0, r_ce=0.0,
                r_ce_b=0.0, r_tok=0, loss=0.0, e_kl=0.0, e_tok=0)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _resume(out: Path, model, optimizer, scheduler, batcher: Batcher) -> int:
    """Restore adapter, optimizer, scheduler, data positions and RNG from the latest checkpoint; its step (0: none)."""
    resume_from = latest_checkpoint(out)
    if resume_from is None:
        return 0
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    set_peft_model_state_dict(model, load_file(str(resume_from / "adapter_model.safetensors")))
    st = torch.load(resume_from / "trainer_state.pt", map_location="cpu", weights_only=False)
    optimizer.load_state_dict(st["optimizer"])
    scheduler.load_state_dict(st["scheduler"])
    batcher.load_state_dict(st["data"])
    _set_rng_state(st["rng"])
    print(f"resumed from {resume_from} at step {st['step']}", flush=True)
    return st["step"]


class _Logger:
    """Each record goes to out/train_log.jsonl, stdout and (if enabled) wandb, resumed across restarts by run id."""

    def __init__(self, cfg: Config, out: Path):
        self.run = None
        if cfg.wandb:
            import wandb

            id_file = out / "wandb_id.txt"
            run_id = id_file.read_text().strip() if id_file.exists() else wandb.util.generate_id()
            id_file.write_text(run_id)
            self.run = wandb.init(project=cfg.wandb_project, name=cfg.run_name, id=run_id, resume="allow",
                                  config=dataclasses.asdict(cfg), dir=str(out))
        self.f = open(out / "train_log.jsonl", "a")

    def __call__(self, rec: dict) -> None:
        self.f.write(json.dumps(rec) + "\n")
        self.f.flush()
        print(json.dumps(rec), flush=True)
        if self.run is not None:
            self.run.log({k: v for k, v in rec.items() if k not in ("step", "type")}, step=rec["step"])

    def close(self) -> None:
        self.f.close()
        if self.run is not None:
            self.run.finish()


def _step_batches(cfg: Config, batcher: Batcher, draw_retention: bool):
    """One optimizer step's micro-batches: (retention, web, eval-format) lists of ``grad_accum`` each (retention and
    eval-format are None when not drawn), and the step's retention and web target-token counts."""
    n_src = len(cfg.retain_sources)
    ga = cfg.grad_accum
    ret_bs = [batcher.retain_batch(i % n_src) for i in range(ga)] if draw_retention else [None] * ga
    gen_bs = [batcher.general_batch() for _ in range(ga)]
    n_gen = sum(int(b["loss_mask"][:, 1:].sum()) for b in gen_bs)
    n_ret = sum(int(full_token_mask(b)["loss_mask"][:, 1:].sum()) for b in ret_bs) if draw_retention else 0
    ef_bs = [batcher.evalfmt_batch() for _ in range(ga)] if draw_retention else [None] * ga
    n_ret += sum(int(b["loss_mask"][:, 1:].sum()) for b in ef_bs if b is not None)
    return ret_bs, gen_bs, ef_bs, n_ret, n_gen


def train(cfg: Config) -> dict:
    """Train (or resume) the run of ``cfg``; returns {step, finished, stopped_early}."""
    from transformers import AutoTokenizer, get_scheduler

    cfg = resolve_artefacts(cfg)
    out = cfg.resolved_output_dir()
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(default_device())
    _seed_everything(cfg.seed)

    tok = AutoTokenizer.from_pretrained(cfg.model_id)
    batcher = Batcher(cfg, tok)
    model = build_model(cfg, device)
    vocab = len(tok)  # the true vocab (Qwen2.5: 151665); lm_head columns past it are padding
    teacher = load_teacher(cfg, tok, device) if cfg.teacher_id else None
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay, betas=(0.9, 0.999))
    scheduler = get_scheduler(cfg.lr_scheduler, optimizer, num_warmup_steps=cfg.warmup_steps,
                              num_training_steps=cfg.max_steps)
    step = _resume(out, model, optimizer, scheduler, batcher)
    (out / "config.json").write_text(json.dumps(dataclasses.asdict(cfg), indent=2))
    log = _Logger(cfg, out)

    ev = dict(val_retain=batcher.val_retain_batches(), val_gen=batcher.val_general_batches(),
              val_evalfmt=batcher.val_evalfmt_batches(), device=device, vocab=vocab,
              evalfmt_ids=evalfmt_token_ids(tok, model), teacher=teacher)
    data_info = {}
    for s in cfg.retain_sources:  # e.g. scripts/prep_codev.py's stats (rows dropped by dedup)
        p = Path(s["path"]).with_suffix(".stats.json")
        data_info[s["name"]] = json.loads(p.read_text()) if p.exists() else None
    log({"type": "start", "step": step, "n_trainable": sum(p.numel() for p in params), "n_general_train": batcher.gen.n,
         "n_retain_train": {s["name"]: st.n for s, st in zip(cfg.retain_sources, batcher.sources)},
         "retain_data": data_info, "n_retain_evalfmt_train": batcher.evalfmt.n, "vocab": vocab,
         "web_tau": cfg.web_tau, "teacher_id": cfg.teacher_id, "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu"})
    if step == 0:
        log({"type": "val", "step": 0, **evaluate(model, cfg, **ev)})

    t_start = time.time()
    steps_this_run = 0
    acc = _new_acc()
    t_log = time.time()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    stopped_early = False
    while step < cfg.max_steps:
        want_log = ((step + 1) % cfg.log_every == 0 or step + 1 == cfg.max_steps
                    or steps_this_run + 1 == cfg.max_steps_this_run)  # a probe logs its last step (mem_peak_gb)
        # with mu = 0 the retention batches carry no gradient and are drawn only for the log
        ret_bs, gen_bs, ef_bs, n_ret, n_gen = _step_batches(cfg, batcher, cfg.mu != 0 or want_log)
        for rb, gb, eb in zip(ret_bs, gen_bs, ef_bs):
            microstep(cfg, model, None if rb is None else _to(rb, device), _to(gb, device),
                      None if eb is None else _to(eb, device), n_ret, n_gen, acc, vocab, teacher=teacher)
        gnorm = torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        steps_this_run += 1
        acc["steps"] += 1
        acc["gnorm"] += float(gnorm)

        if want_log:
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = time.time() - t_log
            rec = {"type": "train", "step": step, "lr": scheduler.get_last_lr()[0],
                   "grad_norm": acc["gnorm"] / acc["steps"], "tokens_per_s": acc["tok"] / dt,
                   "s_per_step": dt / acc["steps"], "retain_skipped_long": batcher.n_retain_skipped_long,
                   "evalfmt_skipped_long": batcher.n_evalfmt_skipped, "elapsed_h": (time.time() - t_start) / 3600,
                   **log_fields(cfg, acc)}
            if device.type == "cuda":
                rec["mem_peak_gb"] = torch.cuda.max_memory_allocated() / 2**30
                rec["mem_reserved_gb"] = torch.cuda.max_memory_reserved() / 2**30
                torch.cuda.reset_peak_memory_stats()
            log(rec)
            acc = _new_acc()
            t_log = time.time()

        out_of_time = (time.time() - t_start) / 3600 > cfg.time_limit_hours
        probe_done = cfg.max_steps_this_run and steps_this_run >= cfg.max_steps_this_run
        if step % cfg.eval_every == 0 or step == cfg.max_steps or out_of_time or probe_done:
            if step % cfg.eval_every == 0 or step == cfg.max_steps:
                log({"type": "val", "step": step, **evaluate(model, cfg, **ev)})
            path = save_checkpoint(out, step, model, optimizer, scheduler, batcher, {"config": dataclasses.asdict(cfg)})
            log({"type": "checkpoint", "step": step, "path": str(path)})
            t_log = time.time()  # do not count eval and saving in the throughput
            if out_of_time or probe_done:
                stopped_early = step < cfg.max_steps
                break

    done = {"step": step, "finished": step >= cfg.max_steps, "stopped_early": stopped_early}
    if done["finished"]:
        (out / "done.json").write_text(json.dumps(done))
    log({"type": "end", **done})
    log.close()
    return done
