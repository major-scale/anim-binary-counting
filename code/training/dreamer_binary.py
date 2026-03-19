#!/usr/bin/env python3
"""
DreamerV3 shim for the Binary Counting Machine environment.

Monkey-patches dreamerv3-torch's make_env to route binary_* tasks
to our BinaryCountingWorld wrapper. Handles YAML config loading and the
scientific notation coercion issue in PyYAML 6.0+.

Usage:
    python3 dreamer_binary.py --configs binary_counting --logdir ./logdir/binary_run
"""

import sys
import os
import re
from pathlib import Path

# Locate DreamerV3 FIRST — its envs/ must be importable before ours
_SCRIPT_DIR = Path(__file__).resolve().parent

_DREAMER_DIR = os.environ.get("DREAMER_DIR", str(_SCRIPT_DIR / "dreamerv3-torch"))
if not Path(_DREAMER_DIR).exists():
    for candidate in [
        Path.home() / "dreamerv3-torch",
        _SCRIPT_DIR.parent / "dreamerv3-torch",
        Path("/workspace/dreamerv3-torch"),
    ]:
        if candidate.exists():
            _DREAMER_DIR = str(candidate)
            break

# Python auto-adds script directory to sys.path[0], which makes our envs/
# package (has __init__.py) shadow DreamerV3's envs/ (namespace package, no
# __init__.py). We must remove ALL paths that could resolve to our envs/
# before importing dreamer, which does `import envs.wrappers` at module level.
_script_dir_str = str(_SCRIPT_DIR)
_saved_path = sys.path[:]
# Remove script dir and '' (cwd) — both can find our envs/__init__.py
sys.path = [p for p in sys.path if p not in (_script_dir_str, '')]
if str(_DREAMER_DIR) not in sys.path:
    sys.path.insert(0, str(_DREAMER_DIR))

import dreamer  # noqa: E402
from envs import wrappers  # noqa: E402  — DreamerV3's envs.wrappers

# Restore '' to sys.path (but NOT script dir — we use importlib for our envs/)
if '' not in sys.path:
    sys.path.append('')

# ---------------------------------------------------------------------------
# YAML config loading with scientific notation fix
# ---------------------------------------------------------------------------

def _coerce_scientific(d):
    """Recursively coerce string values that look like scientific notation to float.

    PyYAML 6.0+ with SafeLoader treats '5e5' as a string, not a number.
    DreamerV3 expects numeric values for steps, prefill, etc.
    """
    if isinstance(d, dict):
        return {k: _coerce_scientific(v) for k, v in d.items()}
    if isinstance(d, list):
        return [_coerce_scientific(v) for v in d]
    if isinstance(d, str):
        # Match patterns like 5e5, 1e-3, 2.5e4, 1E6
        if re.match(r'^-?[0-9]+\.?[0-9]*[eE][+-]?[0-9]+$', d):
            try:
                val = float(d)
                # If it's a whole number, return int for steps/prefill
                if val == int(val) and 'e' in d.lower() and '.' not in d.split('e')[0].split('E')[0]:
                    return int(val)
                return val
            except ValueError:
                pass
    return d


def _load_binary_configs():
    """Load binary-specific configs from configs.yaml."""
    import yaml
    config_path = _SCRIPT_DIR / "configs.yaml"
    if not config_path.exists():
        print(f"Warning: {config_path} not found, using DreamerV3 defaults only")
        return {}
    with open(config_path) as f:
        raw = yaml.safe_load(f) or {}
    return _coerce_scientific(raw)


# ---------------------------------------------------------------------------
# Monkey-patch make_env
# ---------------------------------------------------------------------------

_orig_make_env = dreamer.make_env


def make_env(config, mode, id):
    suite, task = config.task.split("_", 1)
    if suite == "binary":
        # Import our binary wrapper by explicit path to avoid envs/ namespace collision
        import importlib.util
        _binary_spec = importlib.util.spec_from_file_location(
            "binary_counting_wrapper", _SCRIPT_DIR / "envs" / "binary_counting.py")
        _binary_mod = importlib.util.module_from_spec(_binary_spec)
        # Temporarily add script dir so binary_counting.py can import binary_counting_env
        sys.path.insert(0, _script_dir_str)
        _binary_spec.loader.exec_module(_binary_mod)
        sys.path.remove(_script_dir_str)
        BinaryCountingWorld = _binary_mod.BinaryCountingWorld

        env = BinaryCountingWorld(task, seed=config.seed + id)
        env = wrappers.OneHotAction(env)
        env = wrappers.TimeLimit(env, config.time_limit)
        env = wrappers.SelectAction(env, key="action")
        env = wrappers.UUID(env)
        return env
    return _orig_make_env(config, mode, id)


dreamer.make_env = make_env


# ---------------------------------------------------------------------------
# Main: replicate DreamerV3's config loading with our configs.yaml
# ---------------------------------------------------------------------------

def _recursive_update(base, update):
    """Merge nested dicts (same as DreamerV3's recursive_update)."""
    for key, value in update.items():
        if isinstance(value, dict) and key in base:
            _recursive_update(base[key], value)
        else:
            base[key] = value


if __name__ == "__main__":
    import argparse
    import yaml

    # 1. Load DreamerV3's built-in configs
    dreamer_configs_path = Path(_DREAMER_DIR) / "configs.yaml"
    dreamer_configs = {}
    if dreamer_configs_path.exists():
        dreamer_configs = yaml.safe_load(dreamer_configs_path.read_text()) or {}
        dreamer_configs = _coerce_scientific(dreamer_configs)

    # 2. Load our binary configs
    our_configs = _load_binary_configs()

    # 3. Merge: our configs override DreamerV3's
    all_configs = {**dreamer_configs, **our_configs}

    # 4. Parse --configs flag (first pass)
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="+")
    args, remaining = parser.parse_known_args()

    # 5. Build defaults by merging selected profiles
    name_list = ["defaults", *args.configs] if args.configs else ["defaults"]
    defaults = {}
    for name in name_list:
        if name in all_configs:
            _recursive_update(defaults, all_configs[name])
        else:
            print(f"Warning: config profile '{name}' not found")

    # 6. Build argparse from defaults (same as DreamerV3)
    from dreamer import tools
    parser = argparse.ArgumentParser()
    for key, value in sorted(defaults.items(), key=lambda x: x[0]):
        arg_type = tools.args_type(value)
        parser.add_argument(f"--{key}", type=arg_type, default=arg_type(value))

    # 7. Launch training
    dreamer.main(parser.parse_args(remaining))
