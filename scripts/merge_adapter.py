#!/usr/bin/env python
"""Merge a peft (LoRA) adapter into its base model and save plain bf16 safetensors + tokenizer, so that vLLM loads
the result as an ordinary model.

    merge_adapter.py --base Qwen/Qwen2.5-7B --adapter DIR --out DIR

The merge is W + (alpha / r) B A in bf16 (peft merge_and_unload), so logits differ from the unmerged model at bf16
noise level: check a greedy MATH-500 cell against the unmerged one.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    want = json.loads((Path(a.adapter) / "adapter_config.json").read_text()).get("base_model_name_or_path")
    if want != a.base:
        raise SystemExit(f"adapter was trained on {want!r}, not {a.base!r}")
    model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16,
                                                 device_map="cuda" if torch.cuda.is_available() else "cpu")
    model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload().eval()
    assert not any("lora" in k for k in model.state_dict()), "unmerged LoRA weights left"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True, max_shard_size="5GB")
    AutoTokenizer.from_pretrained(a.base).save_pretrained(out)
    print(f"merged {a.adapter} into {a.base}: wrote {out} ({sum(p.numel() for p in model.parameters()) / 1e9:.2f}B params,"
          f" dtype {next(model.parameters()).dtype})", flush=True)


if __name__ == "__main__":
    main()
