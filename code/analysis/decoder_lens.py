#!/usr/bin/env python3
"""
Decoder Lens: What does the RSSM *believe* the count is during carry cascades?

At each timestep during a carry cascade, we:
1. Take h_t from the battery (deterministic state captured during actual episodes)
2. Compute the prior stochastic state z_t = prior(h_t)
3. Pass (h_t, z_t) through the observation decoder
4. Read the decoded observation to determine the model's "believed" count

The decoder output is in symlog space. We apply symexp to recover the real-valued
observation, then read the machine-column occupied flags (obs[49], obs[53], obs[57],
obs[61]) and the global count channel (obs[69] * 15) to determine the predicted count.

This reveals whether the model's internal representation updates its count belief
synchronously (all bits flip at once) or sequentially (LSB first, then cascading),
matching the actual carry cascade timing.
"""

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ─── Constants ──────────────────────────────────────────────────────────────

DETER_DIM = 512
STOCH_DIM = 32
STOCH_CLASSES = 32
STOCH_FLAT = STOCH_DIM * STOCH_CLASSES  # 1024
LN_EPS = 1e-5
GRU_UPDATE_BIAS = -1.0

OBS_SIZE = 72
NUM_COLUMNS = 4

# Observation layout:
#   [49:65] = 4 columns x 4 (occupied, blob_x/W, blob_y/H, blob_size/max_size)
#   [69]    = decimal_count / 15.0
COL_OBS_BASE = 49
COL_OBS_STRIDE = 4
GLOBAL_COUNT_IDX = 69

WEIGHTS_DIR = Path(__file__).resolve().parent.parent / \
    "artifacts/checkpoints/binary_baseline_s0/exported"
BATTERY_PATH = Path(__file__).resolve().parent.parent / \
    "artifacts/battery/binary_baseline_s0/battery.npz"
OUT_DIR = Path(__file__).resolve().parent.parent / \
    "artifacts/binary_successor"
FIG_DIR = Path(__file__).resolve().parent.parent / "paper/figures"

BIT_COLORS = ['#e74c3c', '#2ecc71', '#3498db', '#f39c12']
BIT_LABELS = ['bit0 (1s)', 'bit1 (2s)', 'bit2 (4s)', 'bit3 (8s)']
BIT_SHORT  = ['1s', '2s', '4s', '8s']


# ─── Numpy helpers ──────────────────────────────────────────────────────────

def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))

def _ln(x, w, b):
    mean = x.mean()
    var = x.var()
    return (x - mean) / np.sqrt(var + LN_EPS) * w + b

def _silu(x):
    return x * _sigmoid(x)

def _symlog(x):
    return np.sign(x) * np.log(np.abs(x) + 1.0)

def _symexp(x):
    return np.sign(x) * (np.exp(np.abs(x)) - 1.0)

def _argmax_one_hot(logits):
    """Convert (STOCH_DIM, STOCH_CLASSES) logits to flat one-hot (1024,)."""
    flat = logits.flatten()
    oh = np.zeros_like(flat)
    for i in range(STOCH_DIM):
        row = logits[i]
        oh[i * STOCH_CLASSES + np.argmax(row)] = 1.0
    return oh


# ─── Weight Loading ─────────────────────────────────────────────────────────

def load_weights(weights_dir):
    """Load all exported weights from the manifest + binary."""
    p = Path(weights_dir)
    with open(p / "dreamer_manifest.json") as f:
        manifest = json.load(f)
    with open(p / "dreamer_weights.bin", "rb") as f:
        raw = f.read()
    weights = {}
    for name, entry in manifest["tensors"].items():
        arr = np.frombuffer(raw, dtype="<f4", count=entry["length"],
                            offset=entry["offset"]).copy()
        weights[name] = arr.reshape(entry["shape"])
    return weights


# ─── Prior Stochastic State ─────────────────────────────────────────────────

def prior_stoch(w, deter):
    """Compute prior stochastic state from deterministic state h_t.

    img_out: h_t (512) -> hidden (512)
    imgs_stat: hidden (512) -> logits (1024 = 32x32)
    argmax one-hot -> z_t (1024)
    """
    h = _silu(_ln(w["img_out_w"] @ deter,
                  w["img_out_norm_w"], w["img_out_norm_b"]))
    logits = (w["imgs_stat_w"] @ h + w["imgs_stat_b"]).reshape(
        STOCH_DIM, STOCH_CLASSES)
    return _argmax_one_hot(logits)


# ─── Decoder Forward Pass ───────────────────────────────────────────────────

def decode(w, deter, stoch):
    """Decode (h_t, z_t) -> predicted observation in symlog space.

    Architecture (from manifest):
        dec_linear0: (512, 1536)  + dec_norm0
        dec_linear1: (512, 512)   + dec_norm1
        dec_linear2: (512, 512)   + dec_norm2
        dec_out:     (72, 512)    + dec_out_b

    Input: concat(deter[512], stoch[1024]) = 1536
    Output: obs_symlog (72,)
    """
    feat = np.concatenate([deter, stoch])  # (1536,)

    h = _silu(_ln(w["dec_linear0_w"] @ feat, w["dec_norm0_w"], w["dec_norm0_b"]))
    h = _silu(_ln(w["dec_linear1_w"] @ h,    w["dec_norm1_w"], w["dec_norm1_b"]))
    h = _silu(_ln(w["dec_linear2_w"] @ h,    w["dec_norm2_w"], w["dec_norm2_b"]))
    obs_symlog = w["dec_out_w"] @ h + w["dec_out_b"]
    return obs_symlog


def obs_to_column_occupied(obs):
    """Extract column-occupied flags from decoded observation.

    obs[49 + i*4] = occupied flag for column i (i=0..3)
    Returns array of 4 floats (continuous values from decoder).
    """
    occ = np.zeros(NUM_COLUMNS, dtype=np.float32)
    for i in range(NUM_COLUMNS):
        occ[i] = obs[COL_OBS_BASE + i * COL_OBS_STRIDE]
    return occ


def obs_to_count_global(obs):
    """Read the global decimal count channel: obs[69] * 15."""
    return obs[GLOBAL_COUNT_IDX] * 15.0


def occupied_to_decimal(occ, threshold=0.5):
    """Convert 4 column-occupied values to decimal count.

    Column 0 = ones (2^0), column 1 = twos (2^1), etc.
    """
    bits = (occ > threshold).astype(int)
    return int(bits[0] * 1 + bits[1] * 2 + bits[2] * 4 + bits[3] * 8)


# ─── Find Transition Windows ────────────────────────────────────────────────

def find_transition_windows(counts, episodes, target_transitions, pre=3, post=10):
    """Find first occurrence of each count transition across episodes.

    Returns dict: name -> {global_slice, transition_offset, counts_window}
    """
    windows = {}
    for name, (from_c, to_c) in target_transitions.items():
        found = False
        for ep in np.unique(episodes):
            ep_mask = episodes == ep
            ep_counts = counts[ep_mask]
            ep_indices = np.where(ep_mask)[0]

            for i in range(1, len(ep_counts)):
                if ep_counts[i - 1] == from_c and ep_counts[i] == to_c:
                    start = max(0, i - pre)
                    end = min(len(ep_counts), i + post + 1)
                    global_start = ep_indices[start]
                    global_end = ep_indices[end - 1] + 1
                    windows[name] = {
                        'global_slice': slice(global_start, global_end),
                        'transition_offset': i - start,
                        'counts': ep_counts[start:end].tolist(),
                    }
                    found = True
                    break
            if found:
                break

        if not found:
            print(f"  WARNING: transition {name} not found in battery!")
    return windows


# ─── Main Analysis ──────────────────────────────────────────────────────────

def run_decoder_lens():
    print("=" * 70)
    print("DECODER LENS: RSSM beliefs during carry cascades")
    print("=" * 70)

    # Load weights
    print(f"\nLoading weights from {WEIGHTS_DIR}")
    w = load_weights(WEIGHTS_DIR)
    print(f"  Loaded {len(w)} tensors")
    print(f"  Encoder obs_size: {w['enc_linear0_w'].shape[1]}")
    print(f"  Decoder input: {w['dec_linear0_w'].shape[1]} "
          f"(expected {DETER_DIM + STOCH_FLAT})")
    print(f"  Decoder output: {w['dec_out_w'].shape[0]} (expected {OBS_SIZE})")

    assert w['dec_linear0_w'].shape == (512, 1536), \
        f"Unexpected dec_linear0 shape: {w['dec_linear0_w'].shape}"
    assert w['dec_out_w'].shape == (72, 512), \
        f"Unexpected dec_out shape: {w['dec_out_w'].shape}"

    # Load battery
    print(f"\nLoading battery from {BATTERY_PATH}")
    battery = np.load(BATTERY_PATH)
    h_t = battery['h_t']           # (13280, 512)
    counts = battery['counts']     # (13280,)
    bits = battery['bits']         # (13280, 4)
    episodes = battery['episode_ids']  # (13280,)
    carry_active = battery['carry_active']  # (13280,)
    print(f"  h_t: {h_t.shape}, counts: {counts.shape}, bits: {bits.shape}")
    print(f"  Episodes: {len(np.unique(episodes))}, "
          f"count range: [{counts.min()}, {counts.max()}]")

    # Define all transitions of interest
    # Include all powers-of-2 boundaries plus a few simple ones
    target_transitions = {
        "0_to_1":   (0, 1),    # no cascade
        "1_to_2":   (1, 2),    # 1-deep cascade
        "3_to_4":   (3, 4),    # 2-deep cascade
        "7_to_8":   (7, 8),    # 3-deep cascade (all 4 bits flip)
        "5_to_6":   (5, 6),    # 1-deep cascade (mid-range)
        "9_to_10":  (9, 10),   # 1-deep cascade (high range)
        "11_to_12": (11, 12),  # 2-deep cascade (high range)
        "13_to_14": (13, 14),  # 1-deep cascade (near overflow)
    }

    print("\nFinding transition windows (pre=3, post=10)...")
    windows = find_transition_windows(counts, episodes, target_transitions)
    for name, win in sorted(windows.items()):
        print(f"  {name}: {len(win['counts'])} steps, counts={win['counts']}")

    # ── Decode at each step ──────────────────────────────────────────────

    print("\nRunning decoder lens on each transition...")
    all_results = {}

    for trans_name in sorted(windows.keys()):
        win = windows[trans_name]
        sl = win['global_slice']
        win_h = h_t[sl]
        win_counts = win['counts']
        win_bits_actual = bits[sl]
        win_carry = carry_active[sl]
        n_steps = len(win_counts)
        trans_offset = win['transition_offset']

        print(f"\n  {trans_name}: {n_steps} steps, transition at offset {trans_offset}")

        step_results = []
        for idx in range(n_steps):
            h = win_h[idx]

            # Compute prior stochastic state from h_t
            z = prior_stoch(w, h)

            # Decode (h_t, z_t) -> predicted observation (symlog space)
            obs_symlog = decode(w, h, z)

            # Convert symlog -> real observation
            obs_real = _symexp(obs_symlog)

            # Extract predictions from decoded observation
            pred_occ = obs_to_column_occupied(obs_real)
            pred_count_from_cols = occupied_to_decimal(pred_occ)
            pred_count_global = obs_to_count_global(obs_real)

            # Reconstruction MSE (in symlog space, comparing to what we can compute)
            # We don't have the original obs, but we can compare bit predictions
            actual_count = win_counts[idx]
            actual_bits_step = win_bits_actual[idx]

            step_results.append({
                'step_in_window': idx,
                'actual_count': int(actual_count),
                'actual_bits': actual_bits_step.tolist(),
                'carry_active': int(win_carry[idx]),
                'pred_occ_raw': pred_occ.tolist(),
                'pred_count_from_columns': pred_count_from_cols,
                'pred_count_global_channel': round(float(pred_count_global), 3),
                'obs_symlog_machine_cols': obs_symlog[COL_OBS_BASE:COL_OBS_BASE + 16].tolist(),
                'obs_real_machine_cols': obs_real[COL_OBS_BASE:COL_OBS_BASE + 16].tolist(),
            })

            if idx == trans_offset or idx == trans_offset - 1:
                print(f"    step {idx} (count={actual_count}): "
                      f"pred_cols={pred_count_from_cols}, "
                      f"pred_global={pred_count_global:.2f}, "
                      f"occ_raw=[{pred_occ[0]:.3f},{pred_occ[1]:.3f},"
                      f"{pred_occ[2]:.3f},{pred_occ[3]:.3f}]")

        all_results[trans_name] = {
            'counts': win_counts,
            'transition_offset': trans_offset,
            'steps': step_results,
        }

    # ── Save JSON artifact ───────────────────────────────────────────────

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    artifact_path = OUT_DIR / "decoder_lens.json"
    print(f"\nSaving artifact to {artifact_path}")

    # Build serializable output
    artifact = {
        'description': (
            'Decoder lens: RSSM decoder applied at each timestep during '
            'carry cascades. Shows what the model "believes" the current '
            'count is, based on decoding (h_t, prior_z_t) -> observation.'
        ),
        'method': {
            'decoder_input': 'concat(h_t[512], prior_z_t[1024]) = 1536',
            'decoder_arch': '3x(Linear+LN+SiLU) -> Linear (512->72)',
            'output_space': 'symlog (apply symexp for real observation)',
            'count_channels': {
                'column_occupied': 'obs[49+i*4] for i=0..3',
                'global_count': 'obs[69] * 15',
            },
        },
        'transitions': {},
    }

    for trans_name, res in all_results.items():
        artifact['transitions'][trans_name] = {
            'counts': res['counts'],
            'transition_offset': res['transition_offset'],
            'n_steps': len(res['steps']),
            'steps': res['steps'],
        }

    with open(artifact_path, 'w') as f:
        json.dump(artifact, f, indent=2)
    print(f"  Written ({artifact_path.stat().st_size:,} bytes)")

    # ── Generate Figures ─────────────────────────────────────────────────

    print("\nGenerating figures...")
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Primary figure: 2 columns (3->4, 7->8), 3 rows each
    # Row 1: Actual bit states
    # Row 2: Decoded column-occupied values (continuous)
    # Row 3: Decoded count (from columns and global channel) vs actual

    primary_transitions = ['3_to_4', '7_to_8']
    available = [t for t in primary_transitions if t in all_results]

    if len(available) < 2:
        print("  WARNING: Need both 3->4 and 7->8 for primary figure")
        # Fall back to whatever we have
        available = list(all_results.keys())[:2]

    n_cols = len(available)
    fig, axes = plt.subplots(3, n_cols, figsize=(6 * n_cols, 10),
                             squeeze=False)

    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['DejaVu Serif', 'Times New Roman', 'serif']

    for col_idx, trans_name in enumerate(available):
        res = all_results[trans_name]
        steps_data = res['steps']
        n_steps = len(steps_data)
        x = np.arange(n_steps)
        trans_off = res['transition_offset']

        actual_bits = np.array([s['actual_bits'] for s in steps_data])
        actual_counts = np.array([s['actual_count'] for s in steps_data])
        pred_occ = np.array([s['pred_occ_raw'] for s in steps_data])
        pred_col_counts = np.array([s['pred_count_from_columns']
                                     for s in steps_data])
        pred_global = np.array([s['pred_count_global_channel']
                                 for s in steps_data])

        from_c, to_c = target_transitions[trans_name]
        title_str = f'{from_c} $\\rightarrow$ {to_c}'

        # ── Row 0: Actual bit states ──
        ax = axes[0, col_idx]
        for b in range(4):
            ax.step(x, actual_bits[:, b], where='post',
                    color=BIT_COLORS[b], lw=2.0, alpha=0.9,
                    label=BIT_SHORT[b])
        ax.axvline(trans_off, color='gray', ls='--', lw=1.0, alpha=0.7)
        ax.set_ylabel('Bit State', fontsize=11)
        ax.set_title(f'{title_str}\nActual Bits', fontsize=12, fontweight='bold')
        ax.set_ylim(-0.1, 1.1)
        ax.set_yticks([0, 1])
        ax.legend(loc='upper right', fontsize=8, ncol=2)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        # ── Row 1: Decoded column-occupied (continuous values) ──
        ax = axes[1, col_idx]
        for b in range(4):
            ax.plot(x, pred_occ[:, b], '-o', color=BIT_COLORS[b],
                    lw=1.8, ms=4, alpha=0.85, label=BIT_SHORT[b])
        ax.axvline(trans_off, color='gray', ls='--', lw=1.0, alpha=0.7)
        ax.axhline(0.5, color='black', ls=':', lw=0.8, alpha=0.4,
                   label='threshold')
        ax.set_ylabel('Decoded Occupied', fontsize=11)
        ax.set_title('Decoder Column Predictions', fontsize=11)
        ax.legend(loc='best', fontsize=8, ncol=2)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        # ── Row 2: Predicted count vs actual ──
        ax = axes[2, col_idx]
        ax.step(x, actual_counts, where='post', color='black',
                lw=2.5, alpha=0.9, label='Actual count')
        ax.step(x, pred_col_counts, where='post', color='#9b59b6',
                lw=2.0, ls='--', alpha=0.85, label='Decoded (columns)')
        ax.plot(x, pred_global, 's-', color='#1abc9c', lw=1.5,
                ms=4, alpha=0.8, label='Decoded (global ch.)')
        ax.axvline(trans_off, color='gray', ls='--', lw=1.0, alpha=0.7)
        ax.set_ylabel('Count', fontsize=11)
        ax.set_xlabel('Step in Window', fontsize=11)
        ax.set_title('Decoded Count vs Actual', fontsize=11)
        ax.legend(loc='best', fontsize=8)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    fig.suptitle('Decoder Lens: RSSM Beliefs During Carry Cascades',
                 fontsize=14, fontweight='bold', y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    fig_path = FIG_DIR / "fig_decoder_lens.png"
    fig.savefig(fig_path, dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    print(f"  Primary figure: {fig_path}")
    fig.savefig(fig_path.with_suffix('.pdf'), bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close(fig)

    # ── Secondary figure: All transitions overview ───────────────────────

    # Grid of all transitions: each panel shows decoded count vs actual
    all_trans = sorted(all_results.keys())
    n_trans = len(all_trans)
    n_fig_cols = min(4, n_trans)
    n_fig_rows = (n_trans + n_fig_cols - 1) // n_fig_cols

    fig2, axes2 = plt.subplots(n_fig_rows, n_fig_cols,
                                figsize=(4.5 * n_fig_cols, 3.5 * n_fig_rows),
                                squeeze=False)

    for idx, trans_name in enumerate(all_trans):
        row = idx // n_fig_cols
        col = idx % n_fig_cols
        ax = axes2[row, col]

        res = all_results[trans_name]
        steps_data = res['steps']
        n_steps = len(steps_data)
        x_arr = np.arange(n_steps)
        trans_off = res['transition_offset']

        actual_counts_arr = np.array([s['actual_count'] for s in steps_data])
        pred_occ_arr = np.array([s['pred_occ_raw'] for s in steps_data])
        pred_col_arr = np.array([s['pred_count_from_columns']
                                  for s in steps_data])
        pred_glob_arr = np.array([s['pred_count_global_channel']
                                   for s in steps_data])

        from_c, to_c = target_transitions[trans_name]
        cascade_depth = bin(to_c ^ from_c).count('1')  # how many bits flip

        ax.step(x_arr, actual_counts_arr, where='post', color='black',
                lw=2.0, alpha=0.9)
        ax.step(x_arr, pred_col_arr, where='post', color='#9b59b6',
                lw=1.5, ls='--', alpha=0.85)
        ax.plot(x_arr, pred_glob_arr, 's-', color='#1abc9c', lw=1.2,
                ms=3, alpha=0.8)
        ax.axvline(trans_off, color='gray', ls='--', lw=0.8, alpha=0.6)

        ax.set_title(f'{from_c}$\\rightarrow${to_c} (depth={cascade_depth})',
                     fontsize=10, fontweight='bold')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        if row == n_fig_rows - 1:
            ax.set_xlabel('Step', fontsize=9)
        if col == 0:
            ax.set_ylabel('Count', fontsize=9)

    # Hide unused axes
    for idx in range(n_trans, n_fig_rows * n_fig_cols):
        row = idx // n_fig_cols
        col = idx % n_fig_cols
        axes2[row, col].set_visible(False)

    # Shared legend
    legend_elements = [
        Line2D([0], [0], color='black', lw=2, label='Actual'),
        Line2D([0], [0], color='#9b59b6', lw=1.5, ls='--',
               label='Decoded (cols)'),
        Line2D([0], [0], color='#1abc9c', lw=1.5, marker='s', ms=3,
               label='Decoded (global)'),
    ]
    fig2.legend(handles=legend_elements, loc='lower center',
                ncol=3, fontsize=9, frameon=False,
                bbox_to_anchor=(0.5, -0.02))

    fig2.suptitle('Decoder Lens: All Transitions (Cascade Depth Comparison)',
                  fontsize=13, fontweight='bold', y=1.01)
    fig2.tight_layout(rect=[0, 0.03, 1, 0.97])

    fig2_path = FIG_DIR / "fig_decoder_lens_all.png"
    fig2.savefig(fig2_path, dpi=300, bbox_inches='tight',
                 facecolor='white', edgecolor='none')
    print(f"  All-transitions figure: {fig2_path}")
    fig2.savefig(fig2_path.with_suffix('.pdf'), bbox_inches='tight',
                 facecolor='white', edgecolor='none')
    plt.close(fig2)

    # ── Summary Statistics ───────────────────────────────────────────────

    print("\n" + "=" * 70)
    print("DECODER LENS SUMMARY")
    print("=" * 70)

    for trans_name in sorted(all_results.keys()):
        res = all_results[trans_name]
        steps_data = res['steps']
        trans_off = res['transition_offset']
        from_c, to_c = target_transitions[trans_name]

        # Find when the decoder's column-predicted count first matches to_c
        first_correct_col = None
        first_correct_global = None
        for s in steps_data:
            if s['pred_count_from_columns'] == to_c and first_correct_col is None:
                first_correct_col = s['step_in_window']
            # Global channel: round to nearest int
            if round(s['pred_count_global_channel']) == to_c and \
               first_correct_global is None:
                first_correct_global = s['step_in_window']

        # Count how many steps the prediction is wrong after transition
        post_trans = [s for s in steps_data
                      if s['step_in_window'] >= trans_off]
        col_errors = sum(1 for s in post_trans
                         if s['pred_count_from_columns'] != s['actual_count'])
        glob_errors = sum(1 for s in post_trans
                          if round(s['pred_count_global_channel']) !=
                          s['actual_count'])

        col_lag = (first_correct_col - trans_off
                   if first_correct_col is not None else 'never')
        glob_lag = (first_correct_global - trans_off
                    if first_correct_global is not None else 'never')

        print(f"\n  {from_c}->{to_c}:")
        print(f"    Column-decoded first correct at offset {col_lag} "
              f"(post-trans errors: {col_errors}/{len(post_trans)})")
        print(f"    Global-channel first correct at offset {glob_lag} "
              f"(post-trans errors: {glob_errors}/{len(post_trans)})")

        # Show per-bit decoded values at transition point
        if trans_off < len(steps_data):
            s = steps_data[trans_off]
            occ = s['pred_occ_raw']
            print(f"    At transition: occ_raw="
                  f"[{occ[0]:.3f}, {occ[1]:.3f}, {occ[2]:.3f}, {occ[3]:.3f}], "
                  f"global={s['pred_count_global_channel']:.2f}")

    print(f"\nDone. Artifacts at:")
    print(f"  {artifact_path}")
    print(f"  {FIG_DIR / 'fig_decoder_lens.png'}")
    print(f"  {FIG_DIR / 'fig_decoder_lens_all.png'}")


if __name__ == "__main__":
    run_decoder_lens()
