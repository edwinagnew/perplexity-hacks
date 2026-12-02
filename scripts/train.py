"""Train a softening LoRA adapter, or with teacher_id=... a reverse-distillation one (see perplex.train).

    python scripts/train.py --config configs/train/softening.yaml model_id=Qwen/Qwen2.5-7B [--no-wandb] [key=value ...]

Rerunning with the same output dir resumes from its latest checkpoint.
"""

import argparse
import sys

from perplex.train import load_config, train


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="YAML or JSON config file")
    ap.add_argument("--no-wandb", action="store_true", help="log to the JSONL file only")
    ap.add_argument("overrides", nargs="*", help="key=value overrides of the config (values parsed as YAML)")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    if args.no_wandb:
        cfg.wandb = False
    done = train(cfg)
    sys.exit(0 if done["finished"] or done["stopped_early"] else 1)


if __name__ == "__main__":
    main()
