#!/usr/bin/env python3
"""
Probe-Null PCA Analysis of Staging Dimensions — Binary Counting RSSM

The Δh tracking analysis showed that ~80% of state change during carry cascades
operates in dimensions orthogonal to the 4 bit-probe axes ("staging dimensions").
This script characterizes those staging dimensions via PCA on probe-null residuals.

Steps:
1. Fit bit probes (LogisticRegression) → 4 unit-norm weight vectors
2. Extract Δh windows around transitions (reusing delta_h_tracking infrastructure)
3. Orthogonalize bit-probe axes (Gram-Schmidt) → 4D bit subspace
4. Project out bit subspace: Δh_null = Δh - Σ(Δh · ê_i)ê_i
5. PCA on Δh_null across all timesteps & episodes
6. Analysis: temporal trajectories, cross-episode consistency, interpretability

Battery data: binary_baseline_s0/battery.npz
"""

import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from scipy.stats import spearmanr

# ── Constants ─────────────────────────────────────────────────────────
# Update these paths to match your local setup (see code/README.md)
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_PATH = REPO_ROOT / "data" / "battery.npz"
FIG_DIR = REPO_ROOT / "figures"
JSON_PATH = REPO_ROOT / "artifacts" / "probe_null_pca.json"

N_BITS = 4
BIT_SHORT = ["1s", "2s", "4s", "8s"]
BIT_COLORS = ["#e74c3c", "#2ecc71", "#3498db", "#f39c12"]
MODE_COLORS = {"3": "#1f77b4", "7": "#d62728", "11": "#9467bd"}  # Mode A, Mode B, Mode A'

WINDOW_BEFORE = 3
WINDOW_AFTER = 10
WINDOW_LEN = WINDOW_BEFORE + 1 + WINDOW_AFTER  # 14 positions
N_PCS = 10  # number of PCA components to retain

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def carry_depth(n):
    d = 0
    while n & 1:
        d += 1
        n >>= 1
    return d


# ══════════════════════════════════════════════════════════════════════
# 1. Load data and fit bit probes
# ══════════════════════════════════════════════════════════════════════

print("=" * 72)
print("PROBE-NULL PCA — Staging Dimension Analysis")
print("=" * 72)
print()

data = np.load(DATA_PATH)
h_t = data["h_t"]              # (N, 512)
counts = data["counts"]        # (N,)
bits = data["bits"]            # (N, 4)
episode_ids = data["episode_ids"]  # (N,)

print(f"Data: {DATA_PATH.name}")
print(f"Samples: {h_t.shape[0]}, Hidden dim: {h_t.shape[1]}")
print(f"Episodes: {np.unique(episode_ids).shape[0]}")
print()

# Fit bit probes
print("Fitting bit probes...")
bit_weights_raw = np.zeros((N_BITS, h_t.shape[1]))
probe_accs = []

for i in range(N_BITS):
    clf = LogisticRegression(max_iter=2000, solver="lbfgs", C=1.0)
    clf.fit(h_t, bits[:, i])
    acc = clf.score(h_t, bits[:, i])
    probe_accs.append(acc)
    w = clf.coef_[0]
    bit_weights_raw[i] = w / np.linalg.norm(w)  # unit-normalized
    print(f"  bit {i} ({BIT_SHORT[i]}): accuracy={acc:.4f}")

print()

# ══════════════════════════════════════════════════════════════════════
# 2. Orthogonalize bit-probe axes (Gram-Schmidt)
# ══════════════════════════════════════════════════════════════════════

print("Orthogonalizing bit-probe axes (Gram-Schmidt)...")

# The 4 probe axes may not be orthogonal. Gram-Schmidt gives an orthonormal
# basis for the 4D bit subspace.
bit_axes_ortho = np.zeros_like(bit_weights_raw)
for i in range(N_BITS):
    v = bit_weights_raw[i].copy()
    for j in range(i):
        v -= np.dot(v, bit_axes_ortho[j]) * bit_axes_ortho[j]
    norm = np.linalg.norm(v)
    if norm < 1e-10:
        print(f"  WARNING: bit axis {i} is linearly dependent on previous axes!")
        bit_axes_ortho[i] = v
    else:
        bit_axes_ortho[i] = v / norm

# Check pairwise angles of raw axes
print("  Raw probe axis cosine similarities:")
for i in range(N_BITS):
    for j in range(i + 1, N_BITS):
        cos = np.dot(bit_weights_raw[i], bit_weights_raw[j])
        print(f"    cos(bit{i}, bit{j}) = {cos:.4f}")

# Projection matrix onto bit subspace: P = E @ E^T where E is (512, 4) orthonormal columns
E = bit_axes_ortho.T  # (512, 4)
P_bit = E @ E.T       # (512, 512) projection onto bit subspace
P_null = np.eye(h_t.shape[1]) - P_bit  # projection onto null space

print(f"  Bit subspace rank: {np.linalg.matrix_rank(P_bit)}")
print()


# ══════════════════════════════════════════════════════════════════════
# 3. Extract Δh windows around transitions
# ══════════════════════════════════════════════════════════════════════

print("Extracting transition windows...")

unique_episodes = np.unique(episode_ids)

# transition_windows[n] = list of episode windows
transition_windows = {n: [] for n in range(14)}

for ep in unique_episodes:
    ep_mask = episode_ids == ep
    ep_indices = np.where(ep_mask)[0]
    ep_counts = counts[ep_indices]

    for n in range(14):
        for k in range(len(ep_counts) - 1):
            if ep_counts[k] == n and ep_counts[k + 1] == n + 1:
                start_local = k + 1 - WINDOW_BEFORE
                end_local = k + 1 + WINDOW_AFTER + 1

                if start_local < 0 or end_local > len(ep_indices):
                    break

                window_indices = ep_indices[start_local:end_local]
                h_window = h_t[window_indices]       # (WINDOW_LEN, 512)
                bits_window = bits[window_indices]    # (WINDOW_LEN, 4)
                counts_window = counts[window_indices]

                # Δh
                delta_h = np.diff(h_window, axis=0)  # (WINDOW_LEN-1, 512)

                # Decompose each Δh into bit-aligned and null components
                delta_h_bit = delta_h @ P_bit.T       # bit-subspace projection
                delta_h_null = delta_h @ P_null.T      # null-subspace residual

                transition_windows[n].append({
                    "episode": int(ep),
                    "h_window": h_window,
                    "delta_h": delta_h,
                    "delta_h_bit": delta_h_bit,
                    "delta_h_null": delta_h_null,
                    "counts_window": counts_window,
                    "bits_window": bits_window,
                })
                break

for n in range(14):
    depth = carry_depth(n)
    print(f"  {n:>2d}->{n+1:>2d} (depth={depth}): {len(transition_windows[n])} episodes")

print()


# ══════════════════════════════════════════════════════════════════════
# 4. PCA on null-space residuals
# ══════════════════════════════════════════════════════════════════════

print("=" * 72)
print("PCA ON NULL-SPACE RESIDUALS")
print("=" * 72)
print()

# Collect all null-space Δh from key transitions
KEY_TRANSITIONS = [3, 7, 11]
TRANS_LABELS = {3: "3->4 (Mode A, d=2)", 7: "7->8 (Mode B, d=3)", 11: "11->12 (Mode A', d=2)"}

# A) Global PCA: all key transition null-residuals combined
all_null_deltas = []
all_null_labels = []  # (transition_n, episode, time_idx)

for n in KEY_TRANSITIONS:
    for w_info in transition_windows[n]:
        for t in range(w_info["delta_h_null"].shape[0]):
            all_null_deltas.append(w_info["delta_h_null"][t])
            all_null_labels.append((n, w_info["episode"], t))

all_null_deltas = np.array(all_null_deltas)  # (N_total, 512)
print(f"Total null-space Δh vectors: {all_null_deltas.shape[0]}")

# Center and PCA
null_mean = all_null_deltas.mean(axis=0)
null_centered = all_null_deltas - null_mean
U, S, Vt = np.linalg.svd(null_centered, full_matrices=False)
explained_var = (S ** 2) / (S ** 2).sum()
cumulative_var = np.cumsum(explained_var)

print(f"\nVariance explained by top null-PCs:")
for i in range(min(N_PCS, len(S))):
    print(f"  PC{i+1}: {explained_var[i]:.4f} (cumulative: {cumulative_var[i]:.4f})")

print(f"\n  PCs for 50% variance: {int(np.searchsorted(cumulative_var, 0.50)) + 1}")
print(f"  PCs for 80% variance: {int(np.searchsorted(cumulative_var, 0.80)) + 1}")
print(f"  PCs for 90% variance: {int(np.searchsorted(cumulative_var, 0.90)) + 1}")

# Project all null-Δh onto top PCs
null_pcs = Vt[:N_PCS]  # (N_PCS, 512) — principal components
null_scores = null_centered @ null_pcs.T  # (N_total, N_PCS)

# B) Per-transition PCA for consistency check
print(f"\n--- Per-Transition PCA ---")
per_trans_pcs = {}

for n in KEY_TRANSITIONS:
    trans_nulls = []
    for w_info in transition_windows[n]:
        for t in range(w_info["delta_h_null"].shape[0]):
            trans_nulls.append(w_info["delta_h_null"][t])
    trans_nulls = np.array(trans_nulls)
    trans_mean = trans_nulls.mean(axis=0)
    trans_centered = trans_nulls - trans_mean
    _, S_t, Vt_t = np.linalg.svd(trans_centered, full_matrices=False)
    ev_t = (S_t ** 2) / (S_t ** 2).sum()
    cum_t = np.cumsum(ev_t)
    per_trans_pcs[n] = {"Vt": Vt_t[:N_PCS], "explained": ev_t[:N_PCS], "cumulative": cum_t[:N_PCS]}
    print(f"  {TRANS_LABELS[n]}:")
    print(f"    PC1-3 explained: {ev_t[0]:.3f}, {ev_t[1]:.3f}, {ev_t[2]:.3f}")
    print(f"    PCs for 80%: {int(np.searchsorted(cum_t, 0.80)) + 1}")


# ══════════════════════════════════════════════════════════════════════
# 5. Cross-episode consistency (subspace alignment)
# ══════════════════════════════════════════════════════════════════════

print()
print("=" * 72)
print("CROSS-EPISODE CONSISTENCY")
print("=" * 72)
print()

# For each key transition, compute per-episode PCA and measure subspace
# overlap with leave-one-out or pairwise principal angles
for n in KEY_TRANSITIONS:
    wins = transition_windows[n]
    if len(wins) < 3:
        print(f"  {TRANS_LABELS[n]}: too few episodes ({len(wins)})")
        continue

    # Collect per-episode null-Δh and compute PCA
    ep_pcs = []
    for w_info in wins:
        dn = w_info["delta_h_null"]  # (WINDOW_LEN-1, 512)
        centered = dn - dn.mean(axis=0)
        _, _, Vt_ep = np.linalg.svd(centered, full_matrices=False)
        ep_pcs.append(Vt_ep[:3])  # top 3 PCs per episode

    # Pairwise subspace overlap: average cosine of principal angles
    overlaps = []
    for i in range(len(ep_pcs)):
        for j in range(i + 1, len(ep_pcs)):
            # Principal angles between 3D subspaces
            M = ep_pcs[i] @ ep_pcs[j].T  # (3, 3)
            sv = np.linalg.svd(M, compute_uv=False)
            # Cosines of principal angles
            cos_angles = np.clip(sv, 0, 1)
            overlap = cos_angles.mean()
            overlaps.append(overlap)

    mean_overlap = np.mean(overlaps)
    std_overlap = np.std(overlaps)
    print(f"  {TRANS_LABELS[n]}:")
    print(f"    Pairwise 3D subspace overlap: {mean_overlap:.4f} +/- {std_overlap:.4f}")
    print(f"    (1.0 = identical subspaces, 0.0 = orthogonal)")

    # Also check: does global PC subspace capture per-episode variance?
    global_pcs_3 = null_pcs[:3]  # (3, 512) from global PCA
    capture_fracs = []
    for w_info in wins:
        dn = w_info["delta_h_null"]
        total_var = np.sum(dn ** 2)
        projected = dn @ global_pcs_3.T  # (T, 3)
        captured_var = np.sum(projected ** 2)
        capture_fracs.append(captured_var / max(total_var, 1e-10))
    print(f"    Global PC1-3 captures: {np.mean(capture_fracs):.4f} +/- {np.std(capture_fracs):.4f} per episode")
    print()


# ══════════════════════════════════════════════════════════════════════
# 6. Temporal trajectories in null-PC space
# ══════════════════════════════════════════════════════════════════════

print("=" * 72)
print("TEMPORAL TRAJECTORIES IN NULL-PC SPACE")
print("=" * 72)
print()

# Time axis for Δh
window_t = np.arange(WINDOW_LEN) - WINDOW_BEFORE
delta_t = (window_t[:-1] + window_t[1:]) / 2.0
TRANS_DELTA_IDX = WINDOW_BEFORE - 1

# For each key transition, compute mean trajectory in PC space
trajectories = {}

for n in KEY_TRANSITIONS:
    wins = transition_windows[n]
    if not wins:
        continue

    # Project each episode's null-Δh onto global PCs
    all_scores = []
    for w_info in wins:
        dn = w_info["delta_h_null"]  # (WINDOW_LEN-1, 512)
        scores = (dn - null_mean) @ null_pcs.T  # (WINDOW_LEN-1, N_PCS)
        all_scores.append(scores)

    all_scores = np.array(all_scores)  # (n_eps, WINDOW_LEN-1, N_PCS)
    mean_scores = all_scores.mean(axis=0)  # (WINDOW_LEN-1, N_PCS)
    std_scores = all_scores.std(axis=0)

    trajectories[n] = {
        "mean": mean_scores,
        "std": std_scores,
        "all": all_scores,
    }

    # Summary: PC scores at transition point
    trans_scores = all_scores[:, TRANS_DELTA_IDX, :]  # (n_eps, N_PCS)
    print(f"  {TRANS_LABELS[n]} at transition (t=-0.5):")
    for pc in range(3):
        m = trans_scores[:, pc].mean()
        s = trans_scores[:, pc].std()
        print(f"    null-PC{pc+1}: {m:+.4f} +/- {s:.4f}")

    # Peak magnitude timestep in null-PC space
    null_norms = np.linalg.norm(mean_scores[:, :3], axis=1)
    peak_t_idx = np.argmax(null_norms)
    print(f"    Peak ||null-PC1:3|| at t={delta_t[peak_t_idx]:+.1f}")
    print()


# ══════════════════════════════════════════════════════════════════════
# 7. Interpretability: what do null-PCs correlate with?
# ══════════════════════════════════════════════════════════════════════

print("=" * 72)
print("INTERPRETABILITY ANALYSIS")
print("=" * 72)
print()

# For each key transition, check if null-PC scores correlate with:
# - Time position within cascade
# - Pre-transition count value
# - Carry depth
# - Total ||Δh|| at each step

for n in KEY_TRANSITIONS:
    wins = transition_windows[n]
    if not wins:
        continue

    print(f"  {TRANS_LABELS[n]}:")

    # Collect (time, pc_scores, total_delta_h_norm) across all episodes
    all_times = []
    all_pc_scores = []
    all_norms = []

    for w_info in wins:
        dn = w_info["delta_h_null"]
        scores = (dn - null_mean) @ null_pcs.T  # (WINDOW_LEN-1, N_PCS)
        norms = np.linalg.norm(w_info["delta_h"], axis=1)
        for t in range(dn.shape[0]):
            all_times.append(delta_t[t])
            all_pc_scores.append(scores[t])
            all_norms.append(norms[t])

    all_times = np.array(all_times)
    all_pc_scores = np.array(all_pc_scores)  # (N, N_PCS)
    all_norms = np.array(all_norms)

    # Correlation of each PC with time and ||Δh||
    for pc in range(3):
        r_time, p_time = spearmanr(all_times, all_pc_scores[:, pc])
        r_norm, p_norm = spearmanr(all_norms, all_pc_scores[:, pc])
        print(f"    null-PC{pc+1}:")
        print(f"      vs time:   rho={r_time:+.3f} (p={p_time:.4f})")
        print(f"      vs ||Δh||: rho={r_norm:+.3f} (p={p_norm:.4f})")

    print()


# ══════════════════════════════════════════════════════════════════════
# 8. Mode A vs Mode B comparison in null-PC space
# ══════════════════════════════════════════════════════════════════════

print("=" * 72)
print("MODE A vs MODE B STAGING DIMENSIONS")
print("=" * 72)
print()

# Are Modes A and B using the SAME or DIFFERENT staging dimensions?
# Compare transition-step null-Δh vectors between 3→4 and 7→8

# Collect transition-step null-Δh for each mode
mode_null_trans = {}
for n in KEY_TRANSITIONS:
    wins = transition_windows[n]
    vecs = []
    for w_info in wins:
        dn = w_info["delta_h_null"]
        # Take the 2 steps around the transition: TRANS_DELTA_IDX and TRANS_DELTA_IDX+1
        for dt in range(max(0, TRANS_DELTA_IDX - 1), min(dn.shape[0], TRANS_DELTA_IDX + 3)):
            vecs.append(dn[dt])
    mode_null_trans[n] = np.array(vecs)

# Subspace overlap between modes
for n1 in KEY_TRANSITIONS:
    for n2 in KEY_TRANSITIONS:
        if n1 >= n2:
            continue
        v1 = mode_null_trans[n1]
        v2 = mode_null_trans[n2]

        # PCA on each
        _, _, Vt1 = np.linalg.svd(v1 - v1.mean(axis=0), full_matrices=False)
        _, _, Vt2 = np.linalg.svd(v2 - v2.mean(axis=0), full_matrices=False)

        for k in [3, 5]:
            M = Vt1[:k] @ Vt2[:k].T
            sv = np.linalg.svd(M, compute_uv=False)
            cos_angles = np.clip(sv, 0, 1)
            overlap = cos_angles.mean()
            print(f"  {TRANS_LABELS[n1]} vs {TRANS_LABELS[n2]}")
            print(f"    Top-{k} subspace overlap: {overlap:.4f}")

print()

# Centroid separation in global null-PC space
print("  Centroids in global null-PC space (PC1-3):")
for n in KEY_TRANSITIONS:
    wins = transition_windows[n]
    trans_vecs = []
    for w_info in wins:
        dn = w_info["delta_h_null"]
        trans_vecs.append(dn[TRANS_DELTA_IDX])
    trans_vecs = np.array(trans_vecs)
    scores = (trans_vecs - null_mean) @ null_pcs[:3].T
    centroid = scores.mean(axis=0)
    print(f"    {TRANS_LABELS[n]}: [{centroid[0]:+.3f}, {centroid[1]:+.3f}, {centroid[2]:+.3f}]")

print()


# ══════════════════════════════════════════════════════════════════════
# 9. Bit-axis vs null-axis energy ratio over cascade window
# ══════════════════════════════════════════════════════════════════════

print("=" * 72)
print("BIT vs NULL ENERGY RATIO OVER CASCADE WINDOW")
print("=" * 72)
print()

for n in KEY_TRANSITIONS:
    wins = transition_windows[n]
    if not wins:
        continue

    all_bit_energy = np.zeros(WINDOW_LEN - 1)
    all_null_energy = np.zeros(WINDOW_LEN - 1)
    all_total_energy = np.zeros(WINDOW_LEN - 1)

    for w_info in wins:
        bit_e = np.sum(w_info["delta_h_bit"] ** 2, axis=1)
        null_e = np.sum(w_info["delta_h_null"] ** 2, axis=1)
        total_e = np.sum(w_info["delta_h"] ** 2, axis=1)
        all_bit_energy += bit_e
        all_null_energy += null_e
        all_total_energy += total_e

    n_eps = len(wins)
    all_bit_energy /= n_eps
    all_null_energy /= n_eps
    all_total_energy /= n_eps

    null_frac = all_null_energy / np.maximum(all_total_energy, 1e-10)

    print(f"  {TRANS_LABELS[n]}:")
    print(f"    Pre-transition null fraction:  {null_frac[:TRANS_DELTA_IDX].mean():.4f}")
    print(f"    At transition null fraction:   {null_frac[TRANS_DELTA_IDX]:.4f}")
    print(f"    Post-transition null fraction: {null_frac[TRANS_DELTA_IDX+1:TRANS_DELTA_IDX+4].mean():.4f}")
    print()


# ══════════════════════════════════════════════════════════════════════
# 10. Generate figures
# ══════════════════════════════════════════════════════════════════════

print("=" * 72)
print("GENERATING FIGURES")
print("=" * 72)
print()

FIG_DIR.mkdir(parents=True, exist_ok=True)

# ── Figure 1: Variance explained by null-PCs ──────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

# Left: scree plot (global)
ax = axes[0]
ax.bar(range(1, N_PCS + 1), explained_var[:N_PCS] * 100, color="#2c3e50", alpha=0.7)
ax.plot(range(1, N_PCS + 1), cumulative_var[:N_PCS] * 100, "o-", color="#e74c3c", linewidth=1.5, markersize=4)
ax.set_xlabel("Null-space PC")
ax.set_ylabel("Variance explained (%)")
ax.set_title("Global null-space PCA")
ax.axhline(80, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
ax.legend(["Cumulative", "Per-PC"], fontsize=8)

# Right: per-transition comparison
ax = axes[1]
x = np.arange(1, 6)
width = 0.25
for i, n in enumerate(KEY_TRANSITIONS):
    ev = per_trans_pcs[n]["explained"][:5] * 100
    ax.bar(x + (i - 1) * width, ev, width, label=TRANS_LABELS[n],
           color=list(MODE_COLORS.values())[i], alpha=0.7)
ax.set_xlabel("Null-space PC")
ax.set_ylabel("Variance explained (%)")
ax.set_title("Per-transition null-space PCA")
ax.legend(fontsize=7)
ax.set_xticks(x)

fig.tight_layout()
fig.savefig(FIG_DIR / "fig_null_pca_variance.png", dpi=300, bbox_inches="tight")
print(f"  Saved: fig_null_pca_variance.png")
plt.close(fig)


# ── Figure 2: Temporal trajectories in null-PC space ──────────────────
fig, axes = plt.subplots(2, 3, figsize=(12, 7))

for col, n in enumerate(KEY_TRANSITIONS):
    if n not in trajectories:
        continue
    traj = trajectories[n]

    # Row 1: PC scores vs time
    ax = axes[0, col]
    for pc in range(3):
        ax.plot(delta_t, traj["mean"][:, pc], linewidth=1.5,
                label=f"null-PC{pc+1}")
        ax.fill_between(delta_t,
                        traj["mean"][:, pc] - traj["std"][:, pc],
                        traj["mean"][:, pc] + traj["std"][:, pc],
                        alpha=0.15)
    ax.axvline(0, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
    ax.set_title(TRANS_LABELS[n], fontsize=10, fontweight="bold")
    if col == 0:
        ax.set_ylabel("Null-PC score")
        ax.legend(fontsize=7)
    ax.set_xlabel("Time (rel. to transition)")

    # Row 2: null energy fraction vs time
    ax = axes[1, col]
    wins = transition_windows[n]
    all_null_frac = []
    for w_info in wins:
        bit_e = np.sum(w_info["delta_h_bit"] ** 2, axis=1)
        null_e = np.sum(w_info["delta_h_null"] ** 2, axis=1)
        total_e = bit_e + null_e
        nf = null_e / np.maximum(total_e, 1e-10)
        all_null_frac.append(nf)

    all_null_frac = np.array(all_null_frac)
    mean_nf = all_null_frac.mean(axis=0)
    std_nf = all_null_frac.std(axis=0)

    ax.plot(delta_t, mean_nf * 100, color="#2c3e50", linewidth=1.5)
    ax.fill_between(delta_t, (mean_nf - std_nf) * 100, (mean_nf + std_nf) * 100,
                    color="#2c3e50", alpha=0.15)
    ax.axvline(0, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
    ax.axhline(50, color="gray", linestyle=":", linewidth=0.8, alpha=0.5)
    ax.set_ylabel("Null-space energy (%)")
    ax.set_xlabel("Time (rel. to transition)")
    ax.set_ylim(0, 100)

fig.tight_layout()
fig.savefig(FIG_DIR / "fig_null_pca_trajectories.png", dpi=300, bbox_inches="tight")
print(f"  Saved: fig_null_pca_trajectories.png")
plt.close(fig)


# ── Figure 3: PC1 vs PC2 trajectory (phase portrait) ─────────────────
fig, axes = plt.subplots(1, 3, figsize=(12, 4))

for col, n in enumerate(KEY_TRANSITIONS):
    if n not in trajectories:
        continue
    traj = trajectories[n]
    ax = axes[col]

    # Mean trajectory
    ax.plot(traj["mean"][:, 0], traj["mean"][:, 1], "o-", color=list(MODE_COLORS.values())[col],
            linewidth=1.5, markersize=4, alpha=0.8)

    # Mark transition point
    ax.plot(traj["mean"][TRANS_DELTA_IDX, 0], traj["mean"][TRANS_DELTA_IDX, 1],
            "*", color="black", markersize=12, zorder=5)

    # Mark start and end
    ax.plot(traj["mean"][0, 0], traj["mean"][0, 1], "s", color="green",
            markersize=8, zorder=5, label="start")
    ax.plot(traj["mean"][-1, 0], traj["mean"][-1, 1], "D", color="red",
            markersize=8, zorder=5, label="end")

    # Individual episode trajectories (faint)
    for ep_scores in traj["all"]:
        ax.plot(ep_scores[:, 0], ep_scores[:, 1], "-", color="gray",
                linewidth=0.3, alpha=0.3)

    ax.set_xlabel("Null-PC1")
    ax.set_ylabel("Null-PC2")
    ax.set_title(TRANS_LABELS[n], fontsize=10, fontweight="bold")
    if col == 0:
        ax.legend(fontsize=7)

fig.suptitle("Null-space phase portraits (transition = star)", fontsize=11, y=1.02)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig_null_pca_phase.png", dpi=300, bbox_inches="tight")
print(f"  Saved: fig_null_pca_phase.png")
plt.close(fig)


# ── Figure 4: Cross-episode consistency + mode comparison ─────────────
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

# Left: pairwise subspace overlap distributions
ax = axes[0]
all_overlaps_per_trans = {}
for n in KEY_TRANSITIONS:
    wins = transition_windows[n]
    if len(wins) < 3:
        continue
    ep_pcs_list = []
    for w_info in wins:
        dn = w_info["delta_h_null"]
        centered = dn - dn.mean(axis=0)
        _, _, Vt_ep = np.linalg.svd(centered, full_matrices=False)
        ep_pcs_list.append(Vt_ep[:3])

    overlaps = []
    for i in range(len(ep_pcs_list)):
        for j in range(i + 1, len(ep_pcs_list)):
            M = ep_pcs_list[i] @ ep_pcs_list[j].T
            sv = np.linalg.svd(M, compute_uv=False)
            overlaps.append(np.clip(sv, 0, 1).mean())
    all_overlaps_per_trans[n] = overlaps

# Violin plot
positions = []
data_for_violin = []
labels_for_violin = []
for i, n in enumerate(KEY_TRANSITIONS):
    if n in all_overlaps_per_trans:
        positions.append(i)
        data_for_violin.append(all_overlaps_per_trans[n])
        labels_for_violin.append(TRANS_LABELS[n].split(" (")[0])

parts = ax.violinplot(data_for_violin, positions=positions, showmeans=True, showextrema=True)
for i, pc in enumerate(parts["bodies"]):
    pc.set_facecolor(list(MODE_COLORS.values())[i])
    pc.set_alpha(0.5)
ax.set_xticks(positions)
ax.set_xticklabels(labels_for_violin, fontsize=8)
ax.set_ylabel("3D subspace overlap")
ax.set_title("Cross-episode consistency")
ax.set_ylim(0, 1)

# Right: cross-mode subspace overlap matrix
ax = axes[1]
overlap_matrix = np.eye(3)
for i, n1 in enumerate(KEY_TRANSITIONS):
    for j, n2 in enumerate(KEY_TRANSITIONS):
        if i == j:
            continue
        v1 = mode_null_trans[n1]
        v2 = mode_null_trans[n2]
        _, _, Vt1 = np.linalg.svd(v1 - v1.mean(axis=0), full_matrices=False)
        _, _, Vt2 = np.linalg.svd(v2 - v2.mean(axis=0), full_matrices=False)
        M = Vt1[:5] @ Vt2[:5].T
        sv = np.linalg.svd(M, compute_uv=False)
        overlap_matrix[i, j] = np.clip(sv, 0, 1).mean()

im = ax.imshow(overlap_matrix, cmap="RdYlBu_r", vmin=0, vmax=1)
ax.set_xticks(range(3))
ax.set_yticks(range(3))
short_labels = ["3->4", "7->8", "11->12"]
ax.set_xticklabels(short_labels, fontsize=9)
ax.set_yticklabels(short_labels, fontsize=9)
ax.set_title("Cross-mode staging overlap (top-5)")
for i in range(3):
    for j in range(3):
        ax.text(j, i, f"{overlap_matrix[i, j]:.2f}", ha="center", va="center",
                fontsize=10, color="white" if overlap_matrix[i, j] > 0.5 else "black")
fig.colorbar(im, ax=ax, shrink=0.8)

fig.tight_layout()
fig.savefig(FIG_DIR / "fig_null_pca_consistency.png", dpi=300, bbox_inches="tight")
print(f"  Saved: fig_null_pca_consistency.png")
plt.close(fig)


# ══════════════════════════════════════════════════════════════════════
# 11. Save JSON results
# ══════════════════════════════════════════════════════════════════════

print()
print("Saving JSON results...")

results = {
    "description": "Probe-null PCA analysis of staging dimensions in 4-bit binary RSSM carry cascades",
    "bit_probe_accuracies": [float(a) for a in probe_accs],
    "bit_axis_cosine_similarities": {},
    "global_pca": {
        "n_samples": int(all_null_deltas.shape[0]),
        "explained_variance_ratio": explained_var[:N_PCS].tolist(),
        "cumulative_variance": cumulative_var[:N_PCS].tolist(),
        "pcs_for_50pct": int(np.searchsorted(cumulative_var, 0.50)) + 1,
        "pcs_for_80pct": int(np.searchsorted(cumulative_var, 0.80)) + 1,
        "pcs_for_90pct": int(np.searchsorted(cumulative_var, 0.90)) + 1,
    },
    "per_transition_pca": {},
    "cross_episode_consistency": {},
    "temporal_trajectories": {},
    "interpretability": {},
    "mode_comparison": {},
    "energy_ratio": {},
}

# Bit axis similarities
for i in range(N_BITS):
    for j in range(i + 1, N_BITS):
        key = f"bit{i}_bit{j}"
        results["bit_axis_cosine_similarities"][key] = float(np.dot(bit_weights_raw[i], bit_weights_raw[j]))

# Per-transition PCA
for n in KEY_TRANSITIONS:
    key = f"{n}_to_{n+1}"
    pt = per_trans_pcs[n]
    results["per_transition_pca"][key] = {
        "explained_variance_top5": pt["explained"][:5].tolist(),
        "cumulative_top5": pt["cumulative"][:5].tolist(),
    }

# Cross-episode consistency
for n in KEY_TRANSITIONS:
    key = f"{n}_to_{n+1}"
    if n in all_overlaps_per_trans:
        results["cross_episode_consistency"][key] = {
            "mean_overlap": float(np.mean(all_overlaps_per_trans[n])),
            "std_overlap": float(np.std(all_overlaps_per_trans[n])),
            "n_pairs": len(all_overlaps_per_trans[n]),
        }

# Temporal trajectories (PC scores at transition)
for n in KEY_TRANSITIONS:
    if n not in trajectories:
        continue
    key = f"{n}_to_{n+1}"
    traj = trajectories[n]
    results["temporal_trajectories"][key] = {
        "pc_scores_at_transition": traj["mean"][TRANS_DELTA_IDX, :5].tolist(),
        "pc_scores_std_at_transition": traj["std"][TRANS_DELTA_IDX, :5].tolist(),
        "mean_trajectory_pc1": traj["mean"][:, 0].tolist(),
        "mean_trajectory_pc2": traj["mean"][:, 1].tolist(),
        "mean_trajectory_pc3": traj["mean"][:, 2].tolist(),
    }

# Mode comparison
for i, n1 in enumerate(KEY_TRANSITIONS):
    for j, n2 in enumerate(KEY_TRANSITIONS):
        if i >= j:
            continue
        key = f"{n1}_vs_{n2}"
        results["mode_comparison"][key] = {
            "top3_overlap": float(overlap_matrix[i, j]),
            "top5_overlap": float(overlap_matrix[i, j]),  # already computed with k=5
        }

# Energy ratios
for n in KEY_TRANSITIONS:
    key = f"{n}_to_{n+1}"
    wins = transition_windows[n]
    all_nf = []
    for w_info in wins:
        bit_e = np.sum(w_info["delta_h_bit"] ** 2, axis=1)
        null_e = np.sum(w_info["delta_h_null"] ** 2, axis=1)
        total_e = bit_e + null_e
        nf = null_e / np.maximum(total_e, 1e-10)
        all_nf.append(nf)
    all_nf = np.array(all_nf)
    results["energy_ratio"][key] = {
        "null_fraction_at_transition": float(all_nf[:, TRANS_DELTA_IDX].mean()),
        "null_fraction_pre": float(all_nf[:, :TRANS_DELTA_IDX].mean()),
        "null_fraction_post": float(all_nf[:, TRANS_DELTA_IDX + 1:TRANS_DELTA_IDX + 4].mean()),
        "null_fraction_timeline": all_nf.mean(axis=0).tolist(),
    }

JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
with open(JSON_PATH, "w") as f:
    json.dump(results, f, indent=2)

print(f"  Saved: {JSON_PATH}")
print()

# ══════════════════════════════════════════════════════════════════════
# Summary
# ══════════════════════════════════════════════════════════════════════

print("=" * 72)
print("SUMMARY")
print("=" * 72)
print()
print(f"  Global null-PCA: PC1 explains {explained_var[0]*100:.1f}%, "
      f"top 3 explain {cumulative_var[2]*100:.1f}%")
print(f"  PCs for 80% variance: {results['global_pca']['pcs_for_80pct']}")
print()

for n in KEY_TRANSITIONS:
    key = f"{n}_to_{n+1}"
    print(f"  {TRANS_LABELS[n]}:")
    if key in results["cross_episode_consistency"]:
        c = results["cross_episode_consistency"][key]
        print(f"    Cross-episode 3D overlap: {c['mean_overlap']:.3f} +/- {c['std_overlap']:.3f}")
    if key in results["energy_ratio"]:
        e = results["energy_ratio"][key]
        print(f"    Null energy: pre={e['null_fraction_pre']:.3f}, "
              f"trans={e['null_fraction_at_transition']:.3f}, "
              f"post={e['null_fraction_post']:.3f}")
    print()

print(f"  Figures: {FIG_DIR}/fig_null_pca_*.png")
print(f"  Data:    {JSON_PATH}")
print()
print("=" * 72)
