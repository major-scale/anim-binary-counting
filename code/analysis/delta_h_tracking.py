#!/usr/bin/env python3
"""
Delta-h Tracking During Carry Cascades — Binary Counting RSSM

Computes Δh = h_t - h_{t-1} around carry cascade transitions in the
4-bit binary counting machine. Decomposes each Δh into bit-axis-aligned
and orthogonal components to reveal how the hidden state implements
multi-bit carry propagation.

Battery data: binary_baseline_s0/battery.npz
States: 0-14 (15 values), 4 bits, ~15 episodes
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.linear_model import LogisticRegression

# ─────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────

# Update these paths to match your local setup (see code/README.md)
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_PATH = REPO_ROOT / "data" / "battery.npz"
FIG_PATH = REPO_ROOT / "figures" / "fig_delta_h_tracking.png"
JSON_PATH = REPO_ROOT / "artifacts" / "delta_h_tracking.json"

N_BITS = 4
BIT_SHORT = ["1s", "2s", "4s", "8s"]
BIT_COLORS = ["#e74c3c", "#2ecc71", "#3498db", "#f39c12"]

WINDOW_BEFORE = 3
WINDOW_AFTER = 10
WINDOW_LEN = WINDOW_BEFORE + 1 + WINDOW_AFTER  # 14 total positions

# Matplotlib style
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def carry_depth(n):
    """Number of trailing 1s in binary representation of n."""
    d = 0
    while n & 1:
        d += 1
        n >>= 1
    return d


# ─────────────────────────────────────────────────────────────────────
# 1. Load data and fit bit probes
# ─────────────────────────────────────────────────────────────────────

print("=" * 72)
print("DELTA-H TRACKING — Binary Counting Machine Carry Cascades")
print("=" * 72)

data = np.load(DATA_PATH)
h_t = data["h_t"]              # (13280, 512)
counts = data["counts"]        # (13280,)
bits = data["bits"]            # (13280, 4)
episode_ids = data["episode_ids"]  # (13280,)

print(f"Data: {DATA_PATH.name}")
print(f"Samples: {h_t.shape[0]}, Hidden dim: {h_t.shape[1]}")
print(f"Episodes: {np.unique(episode_ids).shape[0]}")
print()

# Fit 4 logistic regression probes: h_t -> bit_i
print("Fitting bit probes...")
bit_axes = np.zeros((N_BITS, h_t.shape[1]))

for i in range(N_BITS):
    clf = LogisticRegression(max_iter=2000, solver="lbfgs", C=1.0)
    clf.fit(h_t, bits[:, i])
    acc = clf.score(h_t, bits[:, i])
    w = clf.coef_[0]
    w_norm = np.linalg.norm(w)
    bit_axes[i] = w / w_norm  # unit-normalized direction
    print(f"  bit {i} ({BIT_SHORT[i]}): accuracy={acc:.4f}, ||w||={w_norm:.4f}")

print()

# ─────────────────────────────────────────────────────────────────────
# 2. Find carry cascade transitions
# ─────────────────────────────────────────────────────────────────────

print("─" * 72)
print("TRANSITION INVENTORY")
print("─" * 72)
print()

# For each transition n -> n+1, compute carry depth
transitions_info = {}
for n in range(15):  # 0..14
    depth = carry_depth(n)
    bits_n = format(n, "04b")
    bits_n1 = format(n + 1, "04b") if n < 15 else "----"
    transitions_info[n] = {
        "from": n,
        "to": n + 1,
        "depth": depth,
        "bits_from": bits_n,
        "bits_to": bits_n1,
    }
    print(f"  {n:>2d} ({bits_n}) -> {n+1:>2d} ({bits_n1}): carry_depth={depth}")

print()

# ─────────────────────────────────────────────────────────────────────
# 3. Extract windows around transitions
# ─────────────────────────────────────────────────────────────────────

print("─" * 72)
print("EXTRACTING WINDOWS AROUND TRANSITIONS")
print("─" * 72)
print()

unique_episodes = np.unique(episode_ids)

# For each transition (n -> n+1), collect windows from all episodes
# transition_windows[n] = list of dicts, one per episode occurrence
transition_windows = {n: [] for n in range(14)}  # transitions 0->1 through 13->14

for ep in unique_episodes:
    ep_mask = episode_ids == ep
    ep_indices = np.where(ep_mask)[0]
    ep_counts = counts[ep_indices]

    for n in range(14):
        # Find the first time count changes from n to n+1 in this episode
        for k in range(len(ep_counts) - 1):
            if ep_counts[k] == n and ep_counts[k + 1] == n + 1:
                # k+1 is the transition index within the episode
                # Global index of the transition point
                trans_global = ep_indices[k + 1]

                # Check we have enough room for the window
                # Need WINDOW_BEFORE steps before transition and WINDOW_AFTER after
                start_local = k + 1 - WINDOW_BEFORE
                end_local = k + 1 + WINDOW_AFTER + 1  # +1 for slice

                if start_local < 0 or end_local > len(ep_indices):
                    break  # not enough room

                window_indices = ep_indices[start_local:end_local]
                h_window = h_t[window_indices]      # (WINDOW_LEN, 512)
                bits_window = bits[window_indices]   # (WINDOW_LEN, 4)
                counts_window = counts[window_indices]

                # Compute Δh for consecutive pairs: WINDOW_LEN - 1 values
                delta_h = np.diff(h_window, axis=0)  # (WINDOW_LEN-1, 512)

                # Magnitudes
                delta_h_mag = np.linalg.norm(delta_h, axis=1)  # (WINDOW_LEN-1,)

                # Bit-axis projections
                projections = delta_h @ bit_axes.T  # (WINDOW_LEN-1, 4)

                # Bit-axis fraction: sum(proj_i^2) / ||Δh||^2
                proj_sq_sum = np.sum(projections ** 2, axis=1)  # (WINDOW_LEN-1,)
                delta_h_sq = delta_h_mag ** 2
                # Avoid division by zero
                bit_axis_fraction = np.where(
                    delta_h_sq > 1e-12,
                    proj_sq_sum / delta_h_sq,
                    0.0,
                )

                # Probe-decoded bit states over the window
                probe_bits = np.zeros((WINDOW_LEN, N_BITS))
                for b in range(N_BITS):
                    # Dot product with bit axis + threshold at 0 gives bit prediction
                    # But we want continuous values for plotting
                    probe_bits[:, b] = h_window @ bit_axes[b]

                transition_windows[n].append({
                    "episode": int(ep),
                    "h_window": h_window,
                    "delta_h": delta_h,
                    "delta_h_mag": delta_h_mag,
                    "projections": projections,
                    "bit_axis_fraction": bit_axis_fraction,
                    "probe_bits": probe_bits,
                    "counts_window": counts_window,
                    "bits_window": bits_window,
                })
                break  # only first occurrence per episode

for n in range(14):
    depth = carry_depth(n)
    print(f"  Transition {n:>2d}->{n+1:>2d} (depth={depth}): "
          f"{len(transition_windows[n])} episodes")

print()

# ─────────────────────────────────────────────────────────────────────
# 4. Aggregate across episodes
# ─────────────────────────────────────────────────────────────────────

print("─" * 72)
print("AGGREGATE STATISTICS PER TRANSITION")
print("─" * 72)
print()

# Time axis for Δh: relative to transition point
# Δh[i] = h[i+1] - h[i], so Δh at the transition is index WINDOW_BEFORE - 1
# (h at transition minus h one step before)
# Actually: window positions are -WINDOW_BEFORE ... 0 ... +WINDOW_AFTER
# Δh positions: between consecutive window positions
# Δh[0] = h[-WINDOW_BEFORE+1] - h[-WINDOW_BEFORE]
# Δh[WINDOW_BEFORE-1] = h[0] - h[-1]  <- the transition step
# So the transition Δh is at index WINDOW_BEFORE - 1 (0-indexed)
TRANS_IDX = WINDOW_BEFORE  # index in delta_h where the transition occurs
# Actually let me re-derive:
# window positions: 0, 1, ..., WINDOW_LEN-1
# position WINDOW_BEFORE is the transition point (count changes here)
# delta_h[i] = h_window[i+1] - h_window[i]
# delta_h at transition = delta_h[WINDOW_BEFORE - 1] = h[WINDOW_BEFORE] - h[WINDOW_BEFORE-1]
# Wait, that's h_at_transition - h_before_transition. That IS the transition delta.
# But we also want delta_h AFTER the transition:
# delta_h[WINDOW_BEFORE] = h[WINDOW_BEFORE+1] - h[WINDOW_BEFORE] = one step after minus at transition
TRANS_DELTA_IDX = WINDOW_BEFORE - 1  # index in delta_h array for the transition itself

# Time axis labels for Δh: midpoints between window positions
delta_t = np.arange(WINDOW_LEN - 1) - WINDOW_BEFORE + 0.5
# So delta_t[TRANS_DELTA_IDX] = -0.5 (between t=-1 and t=0, where t=0 is the transition)
# Actually let's label relative to window positions:
# Window positions relative to transition: -WINDOW_BEFORE, ..., 0, ..., +WINDOW_AFTER
window_t = np.arange(WINDOW_LEN) - WINDOW_BEFORE
# Δh time: midpoints
delta_t = (window_t[:-1] + window_t[1:]) / 2.0

agg = {}

for n in range(14):
    wins = transition_windows[n]
    if len(wins) == 0:
        continue

    depth = carry_depth(n)

    # Stack across episodes
    all_mag = np.array([w["delta_h_mag"] for w in wins])        # (n_eps, WINDOW_LEN-1)
    all_proj = np.array([w["projections"] for w in wins])       # (n_eps, WINDOW_LEN-1, 4)
    all_frac = np.array([w["bit_axis_fraction"] for w in wins]) # (n_eps, WINDOW_LEN-1)
    all_probe = np.array([w["probe_bits"] for w in wins])       # (n_eps, WINDOW_LEN, 4)

    agg[n] = {
        "depth": depth,
        "n_episodes": len(wins),
        "mag_mean": np.mean(all_mag, axis=0),    # (WINDOW_LEN-1,)
        "mag_std": np.std(all_mag, axis=0),
        "proj_mean": np.mean(all_proj, axis=0),  # (WINDOW_LEN-1, 4)
        "proj_std": np.std(all_proj, axis=0),
        "frac_mean": np.mean(all_frac, axis=0),  # (WINDOW_LEN-1,)
        "frac_std": np.std(all_frac, axis=0),
        "probe_mean": np.mean(all_probe, axis=0),  # (WINDOW_LEN, 4)
        "probe_std": np.std(all_probe, axis=0),
    }

    # Print summary for the transition step itself
    trans_mag = all_mag[:, TRANS_DELTA_IDX]
    trans_frac = all_frac[:, TRANS_DELTA_IDX]
    trans_proj = all_proj[:, TRANS_DELTA_IDX, :]  # (n_eps, 4)

    print(f"  {n:>2d}->{n+1:>2d} (depth={depth}, {len(wins)} eps):")
    print(f"    ||Δh|| at transition: {trans_mag.mean():.4f} +/- {trans_mag.std():.4f}")
    print(f"    bit-axis fraction:    {trans_frac.mean():.4f} +/- {trans_frac.std():.4f}")
    proj_str = ", ".join(
        f"{BIT_SHORT[b]}={trans_proj[:, b].mean():+.3f}" for b in range(N_BITS)
    )
    print(f"    projections:          {proj_str}")
    print()

# ─────────────────────────────────────────────────────────────────────
# 5. Compare key transitions
# ─────────────────────────────────────────────────────────────────────

print("─" * 72)
print("KEY TRANSITION COMPARISON")
print("─" * 72)
print()

key_transitions = [
    (3, "3->4 (Mode A, depth=2)"),
    (7, "7->8 (Mode B, depth=3)"),
    (11, "11->12 (depth=2, second)"),
]

for n, label in key_transitions:
    if n not in agg:
        print(f"  {label}: NO DATA")
        continue
    a = agg[n]
    wins = transition_windows[n]
    all_mag = np.array([w["delta_h_mag"] for w in wins])
    all_frac = np.array([w["bit_axis_fraction"] for w in wins])

    # Peak magnitude in the window
    peak_idx = np.argmax(a["mag_mean"])
    peak_mag = a["mag_mean"][peak_idx]
    peak_t = delta_t[peak_idx]

    # Mean magnitude at transition vs baseline (pre-transition average)
    baseline_mag = a["mag_mean"][:WINDOW_BEFORE - 1].mean()
    trans_mag = a["mag_mean"][TRANS_DELTA_IDX]

    print(f"  {label}:")
    print(f"    Peak ||Δh||:      {peak_mag:.4f} at t={peak_t:+.1f}")
    print(f"    Baseline ||Δh||:  {baseline_mag:.4f} (pre-transition mean)")
    print(f"    Transition ||Δh||:{trans_mag:.4f} ({trans_mag/baseline_mag:.1f}x baseline)")
    print(f"    Bit-axis fraction at transition: {a['frac_mean'][TRANS_DELTA_IDX]:.4f}")
    print(f"    Bit-axis fraction at peak:       {a['frac_mean'][peak_idx]:.4f}")
    print()

# ─────────────────────────────────────────────────────────────────────
# 6. Generate figure
# ─────────────────────────────────────────────────────────────────────

print("─" * 72)
print("GENERATING FIGURE")
print("─" * 72)
print()

fig, axes = plt.subplots(3, 2, figsize=(10, 8), sharex="col")

plot_transitions = [
    (3, "Mode A: 3 -> 4 (depth 2)"),
    (7, "Mode B: 7 -> 8 (depth 3)"),
]

for col, (n, title) in enumerate(plot_transitions):
    a = agg[n]

    # Row 1: Bit states from probes
    ax = axes[0, col]
    for b in range(N_BITS):
        ax.plot(
            window_t, a["probe_mean"][:, b],
            color=BIT_COLORS[b], label=BIT_SHORT[b], linewidth=1.5,
        )
        ax.fill_between(
            window_t,
            a["probe_mean"][:, b] - a["probe_std"][:, b],
            a["probe_mean"][:, b] + a["probe_std"][:, b],
            color=BIT_COLORS[b], alpha=0.15,
        )
    ax.axvline(0, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_ylabel("Probe activation")
    if col == 0:
        ax.legend(fontsize=8, loc="upper left", ncol=2)

    # Row 2: ||Δh|| magnitude
    ax = axes[1, col]
    ax.plot(delta_t, a["mag_mean"], color="black", linewidth=1.5)
    ax.fill_between(
        delta_t,
        a["mag_mean"] - a["mag_std"],
        a["mag_mean"] + a["mag_std"],
        color="black", alpha=0.15,
    )
    ax.axvline(0, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
    ax.set_ylabel(r"$\|\Delta h\|$")

    # Row 3: Bit-axis projections of Δh
    ax = axes[2, col]
    for b in range(N_BITS):
        ax.plot(
            delta_t, a["proj_mean"][:, b],
            color=BIT_COLORS[b], label=BIT_SHORT[b], linewidth=1.5,
        )
        ax.fill_between(
            delta_t,
            a["proj_mean"][:, b] - a["proj_std"][:, b],
            a["proj_mean"][:, b] + a["proj_std"][:, b],
            color=BIT_COLORS[b], alpha=0.15,
        )
    ax.axvline(0, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
    ax.set_ylabel(r"$\Delta h \cdot \hat{w}_i$")
    ax.set_xlabel("Time (relative to transition)")
    if col == 0:
        ax.legend(fontsize=8, loc="upper left", ncol=2)

fig.tight_layout()
FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(FIG_PATH, dpi=300, bbox_inches="tight")
print(f"  Saved figure: {FIG_PATH}")
plt.close(fig)

# ─────────────────────────────────────────────────────────────────────
# 7. Save JSON results
# ─────────────────────────────────────────────────────────────────────

print()
print("─" * 72)
print("SAVING JSON RESULTS")
print("─" * 72)
print()

results = {
    "description": "Delta-h tracking during carry cascades in 4-bit binary RSSM",
    "window": {
        "before": WINDOW_BEFORE,
        "after": WINDOW_AFTER,
        "total_positions": WINDOW_LEN,
        "delta_positions": WINDOW_LEN - 1,
        "transition_delta_index": TRANS_DELTA_IDX,
    },
    "delta_t": delta_t.tolist(),
    "window_t": window_t.tolist(),
    "transitions": {},
}

for n in range(14):
    if n not in agg:
        continue
    a = agg[n]
    wins = transition_windows[n]
    all_mag = np.array([w["delta_h_mag"] for w in wins])
    all_frac = np.array([w["bit_axis_fraction"] for w in wins])

    peak_idx = int(np.argmax(a["mag_mean"]))

    results["transitions"][str(n)] = {
        "from": n,
        "to": n + 1,
        "bits_from": format(n, "04b"),
        "bits_to": format(n + 1, "04b"),
        "carry_depth": carry_depth(n),
        "n_episodes": len(wins),
        "mag_mean": a["mag_mean"].tolist(),
        "mag_std": a["mag_std"].tolist(),
        "proj_mean": a["proj_mean"].tolist(),
        "proj_std": a["proj_std"].tolist(),
        "frac_mean": a["frac_mean"].tolist(),
        "frac_std": a["frac_std"].tolist(),
        "probe_mean": a["probe_mean"].tolist(),
        "probe_std": a["probe_std"].tolist(),
        "at_transition": {
            "mag": float(a["mag_mean"][TRANS_DELTA_IDX]),
            "mag_std": float(a["mag_std"][TRANS_DELTA_IDX]),
            "bit_axis_fraction": float(a["frac_mean"][TRANS_DELTA_IDX]),
            "projections": {
                BIT_SHORT[b]: float(a["proj_mean"][TRANS_DELTA_IDX, b])
                for b in range(N_BITS)
            },
        },
        "peak": {
            "mag": float(a["mag_mean"][peak_idx]),
            "delta_t": float(delta_t[peak_idx]),
            "index": peak_idx,
        },
    }

JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
with open(JSON_PATH, "w") as f:
    json.dump(results, f, indent=2)

print(f"  Saved results: {JSON_PATH}")
print()

# ─────────────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────────────

print("=" * 72)
print("SUMMARY")
print("=" * 72)
print()

for n, label in key_transitions:
    if n not in agg:
        continue
    a = agg[n]
    t = results["transitions"][str(n)]
    print(f"  {label}:")
    print(f"    ||Δh|| at transition: {t['at_transition']['mag']:.4f}")
    print(f"    Peak ||Δh||:          {t['peak']['mag']:.4f} at t={t['peak']['delta_t']:+.1f}")
    print(f"    Bit-axis fraction:    {t['at_transition']['bit_axis_fraction']:.4f}")
    proj = t["at_transition"]["projections"]
    print(f"    Projections:          " + ", ".join(f"{k}={v:+.3f}" for k, v in proj.items()))
    print()

print(f"  Figure: {FIG_PATH}")
print(f"  Data:   {JSON_PATH}")
print()
print("=" * 72)
