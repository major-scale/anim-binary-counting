#!/usr/bin/env python3
"""
Binary Counting Machine — Training Launcher
=============================================
Sets up BINARY_* environment variables from configs.yaml, then launches
dreamer_binary.py with the appropriate DreamerV3 config profile.

Usage:
    # Local training (Mac/Linux)
    python3 train_binary.py

    # With random projection ablation
    python3 train_binary.py --random-project

    # Override blobs and steps
    python3 train_binary.py --n-blobs 10 --max-steps 1500

    # Resume from checkpoint
    python3 train_binary.py --logdir ./logdir/binary_run_001

    # Override DreamerV3 config
    python3 train_binary.py --dreamer-args "--steps 1000000 --seed 42"
"""

import argparse
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import yaml


_SCRIPT_DIR = Path(__file__).resolve().parent


def _coerce_scientific(d):
    """Recursively coerce scientific notation strings to numbers."""
    import re
    if isinstance(d, dict):
        return {k: _coerce_scientific(v) for k, v in d.items()}
    if isinstance(d, list):
        return [_coerce_scientific(v) for v in d]
    if isinstance(d, str):
        if re.match(r'^-?[0-9]+\.?[0-9]*[eE][+-]?[0-9]+$', d):
            try:
                val = float(d)
                if val == int(val) and '.' not in d.split('e')[0].split('E')[0]:
                    return int(val)
                return val
            except ValueError:
                pass
    return d


def load_config():
    """Load binary config from configs.yaml."""
    config_path = _SCRIPT_DIR / "configs.yaml"
    if not config_path.exists():
        return {}
    with open(config_path) as f:
        raw = yaml.safe_load(f) or {}
    raw = _coerce_scientific(raw)
    return raw.get("binary_counting", {})


def main():
    parser = argparse.ArgumentParser(description="Train DreamerV3 on Binary Counting Machine")

    # Binary-specific params
    parser.add_argument("--n-blobs", type=int, default=None,
                        help="Number of field blobs (default from config or 15)")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="Episode length limit (default from config or 2000)")
    parser.add_argument("--arrangement", type=str, default=None,
                        help="Blob arrangement type or 'random' (default random)")
    parser.add_argument("--random-project", action="store_true",
                        help="Apply random projection to observations")

    # DreamerV3 params
    parser.add_argument("--logdir", type=str, default=None,
                        help="Log directory (default: auto-generated)")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--config-profile", type=str, default="binary_counting",
                        help="Config profile name from configs.yaml")
    parser.add_argument("--dreamer-args", type=str, default="",
                        help="Extra args to pass to dreamer_binary.py")
    parser.add_argument("--device", type=str, default=None,
                        help="Override device (cpu/cuda/mps)")

    args = parser.parse_args()

    # Load config defaults
    config = load_config()

    # Resolve params (CLI overrides config overrides defaults)
    n_blobs = args.n_blobs or int(config.get("binary_n_blobs", 15))
    max_steps = args.max_steps or int(config.get("time_limit", 2000))
    arrangement = args.arrangement or config.get("binary_arrangement", "random")
    random_project = args.random_project

    # Set environment variables
    env = os.environ.copy()
    env["BINARY_N_BLOBS"] = str(n_blobs)
    env["BINARY_MAX_STEPS"] = str(max_steps)
    env["BINARY_ARRANGEMENT"] = arrangement
    env["BINARY_RANDOM_PROJECT"] = "1" if random_project else "0"

    # Logdir
    if args.logdir:
        logdir = args.logdir
    else:
        tag = "randproj" if random_project else "baseline"
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        logdir = str(_SCRIPT_DIR / "logdir" / f"binary_{tag}_s{args.seed}_{timestamp}")

    # Build command
    cmd = [
        sys.executable, str(_SCRIPT_DIR / "dreamer_binary.py"),
        "--configs", args.config_profile,
        "--logdir", logdir,
        "--seed", str(args.seed),
    ]

    if args.device:
        cmd.extend(["--device", args.device])

    if args.dreamer_args:
        cmd.extend(args.dreamer_args.split())

    # Print summary
    print("=" * 60)
    print("Binary Counting Machine — Training")
    print("=" * 60)
    print(f"  Blobs:           {n_blobs}")
    print(f"  Max steps:       {max_steps}")
    print(f"  Arrangement:     {arrangement}")
    print(f"  Random project:  {random_project}")
    print(f"  Seed:            {args.seed}")
    print(f"  Config profile:  {args.config_profile}")
    print(f"  Logdir:          {logdir}")
    print(f"  Device:          {args.device or 'from config'}")
    print(f"  Command:         {' '.join(cmd)}")
    print("=" * 60)

    # Launch
    result = subprocess.run(cmd, env=env)
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
