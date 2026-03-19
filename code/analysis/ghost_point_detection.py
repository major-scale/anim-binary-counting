#!/usr/bin/env python3
"""
Ghost Point Detection — Trajectory Speed Profiles in Binary Counting RSSM

Ghost points are remnants of destroyed fixed points in dynamical systems.
They create "slow-flow bottlenecks" where trajectories decelerate before
accelerating through transitions. Detection of ghost points provides evidence
for the ENA (Excitable Network Attractor) framework.

Three analyses:
  1. Trajectory speed profiles: ||Δh|| over time during carry cascades,
     looking for characteristic deceleration-acceleration patterns.
  2. Slow-point search: scan the staging subspace (probe-null PCs) for
     minima of ||f(h) - h|| along the transit direction.
  3. Speed-depth correlation: test whether ghost-point dwell time scales
     with carry depth (Mode B should have longer dwell than Mode A).

Uses column-state probes (NOT decimal_count probes) for accurate cascade tracking.
"""

import sys, os, json, time
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from quick_ghe_binary import (
    BinaryCountingEnv, NUM_COLUMNS, DETER_DIM, OBS_SIZE,
    STOCH_DIM, STOCH_CLASSES, _sigmoid, _ln, _silu, _argmax_one_hot,
)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({
    'font.family': 'serif', 'font.size': 10,
    'axes.spines.top': False, 'axes.spines.right': False,
    'savefig.dpi': 300, 'savefig.bbox': 'tight',
})

# ── Constants ─────────────────────────────────────────────────────────
STOCH_FLAT = STOCH_DIM * STOCH_CLASSES
LN_EPS = 1e-3
GRU_UPDATE_BIAS = -1.0
N_BITS = 4
BIT_SHORT = ["1s", "2s", "4s", "8s"]
BIT_COLORS = ["#e74c3c", "#2ecc71", "#3498db", "#f39c12"]

WEIGHTS_DIR = Path(__file__).parent.parent / "artifacts" / "checkpoints" / "binary_baseline_s0" / "exported"
BATTERY_PATH = Path(__file__).parent.parent / "artifacts" / "battery" / "binary_baseline_s0" / "battery.npz"
OUT_DIR = Path(__file__).parent.parent / "artifacts" / "binary_successor"
FIG_DIR = Path(__file__).parent.parent / "paper" / "figures"

N_EPISODES = 20
N_BLOBS = 15
MAX_STEPS = 1000
ENV_SEED = 0

KEY_TRANSITIONS = {
    3: {"label": "3→4 (Mode A)", "bits_from": [1,1,0,0], "bits_to": [0,0,1,0], "depth": 2},
    7: {"label": "7→8 (Mode B)", "bits_from": [1,1,1,0], "bits_to": [0,0,0,1], "depth": 3},
    11: {"label": "11→12 (Mode A')", "bits_from": [1,1,0,1], "bits_to": [0,0,1,1], "depth": 2},
}

# Additional transitions for depth analysis
ALL_TRANSITIONS = {
    0: {"label": "0→1", "depth": 0},
    1: {"label": "1→2", "depth": 1},
    2: {"label": "2→3", "depth": 0},
    3: {"label": "3→4", "depth": 2},
    4: {"label": "4→5", "depth": 0},
    5: {"label": "5→6", "depth": 1},
    6: {"label": "6→7", "depth": 0},
    7: {"label": "7→8", "depth": 3},
    8: {"label": "8→9", "depth": 0},
    9: {"label": "9→10", "depth": 1},
    10: {"label": "10→11", "depth": 0},
    11: {"label": "11→12", "depth": 2},
    12: {"label": "12→13", "depth": 0},
    13: {"label": "13→14", "depth": 1},
}

WINDOW_BEFORE = 10   # more margin for speed profiles
WINDOW_AFTER = 15


# ── RSSM ──────────────────────────────────────────────────────────────
class FastRSSM:
    def __init__(self, weights):
        self.w = weights
        self.obs_size = weights["enc_linear0_w"].shape[1]
        self.num_actions = weights["img_in_w"].shape[1] - STOCH_FLAT

    def reset(self):
        w = self.w
        self.deter = np.tanh(w["deter_init_w"].flatten()).astype(np.float32)
        self.stoch = np.zeros(STOCH_FLAT, dtype=np.float32)
        self.is_first = True
        h = _silu(_ln(w["img_out_w"] @ self.deter,
                       w["img_out_norm_w"], w["img_out_norm_b"]))
        logits = (w["imgs_stat_w"] @ h + w["imgs_stat_b"]).reshape(
            STOCH_DIM, STOCH_CLASSES)
        self.stoch = _argmax_one_hot(logits)

    def step(self, obs_raw, action=0):
        w = self.w
        x = np.sign(obs_raw) * np.log(np.abs(obs_raw) + 1)
        h = _silu(_ln(w["enc_linear0_w"] @ x, w["enc_norm0_w"], w["enc_norm0_b"]))
        h = _silu(_ln(w["enc_linear1_w"] @ h, w["enc_norm1_w"], w["enc_norm1_b"]))
        embed = _silu(_ln(w["enc_linear2_w"] @ h, w["enc_norm2_w"], w["enc_norm2_b"]))

        if self.is_first:
            act = np.zeros(self.num_actions, dtype=np.float32)
        else:
            act = np.zeros(self.num_actions, dtype=np.float32)
            act[int(action)] = 1.0
        self.is_first = False

        cat_in = np.concatenate([self.stoch.copy(), act])
        h_in = _silu(_ln(w["img_in_w"] @ cat_in,
                         w["img_in_norm_w"], w["img_in_norm_b"]))

        combined = np.concatenate([h_in, self.deter])
        out = w["gru_w"] @ combined
        out = _ln(out, w["gru_norm_w"], w["gru_norm_b"])
        N = DETER_DIM
        reset_gate = _sigmoid(out[:N])
        cand = np.tanh(reset_gate * out[N:2*N])
        update = _sigmoid(out[2*N:] + GRU_UPDATE_BIAS)
        self.deter = (update * cand + (1 - update) * self.deter).astype(np.float32)

        cat_post = np.concatenate([self.deter, embed])
        h_post = _silu(_ln(w["obs_out_w"] @ cat_post,
                            w["obs_out_norm_w"], w["obs_out_norm_b"]))
        post_logits = (w["obs_stat_w"] @ h_post + w["obs_stat_b"]).reshape(
            STOCH_DIM, STOCH_CLASSES)
        self.stoch = _argmax_one_hot(post_logits)

        return self.deter.copy()


def load_weights():
    with open(WEIGHTS_DIR / "dreamer_manifest.json") as f:
        manifest = json.load(f)
    with open(WEIGHTS_DIR / "dreamer_weights.bin", "rb") as f:
        raw = f.read()
    w = {}
    for name, e in manifest["tensors"].items():
        w[name] = np.frombuffer(raw, dtype="<f4", count=e["length"],
                                offset=e["offset"]).copy().reshape(e["shape"])
    return w


def collect_raw_episodes(n_episodes, n_blobs, max_steps, seed):
    episodes = []
    for ep in range(n_episodes):
        env = BinaryCountingEnv(n_blobs=n_blobs, max_steps=max_steps,
                                seed=seed + ep * 1000)
        obs = env.reset()
        ep_data = {"obs": [], "counts": [], "bits": []}
        done = False
        while not done:
            state = env._state
            ep_data["obs"].append(obs[:OBS_SIZE].astype(np.float32))
            ep_data["counts"].append(state.decimal_count)
            ep_data["bits"].append([1 if state.columns[i].occupied else 0
                                    for i in range(NUM_COLUMNS)])
            obs, _, done, info = env.step(0)
        env.close()
        ep_data["obs"] = np.array(ep_data["obs"])
        ep_data["counts"] = np.array(ep_data["counts"])
        ep_data["bits"] = np.array(ep_data["bits"])
        episodes.append(ep_data)
        print(f"  Episode {ep}: {len(ep_data['counts'])} steps, "
              f"final_count={ep_data['counts'][-1]}")
    return episodes


def find_transition_step(counts, n_from):
    for i in range(len(counts) - 1):
        if counts[i] == n_from and counts[i + 1] == n_from + 1:
            return i + 1
    return None


def train_bit_probes(battery_path):
    data = np.load(battery_path)
    H = data["h_t"]
    bits = data["bits"]
    probes = []
    axes = []
    for b in range(N_BITS):
        clf = LogisticRegression(max_iter=5000, C=1.0)
        clf.fit(H, bits[:, b])
        acc = clf.score(H, bits[:, b])
        probes.append(clf)
        axes.append(clf.coef_[0] / np.linalg.norm(clf.coef_[0]))
        print(f"  bit {b} ({BIT_SHORT[b]}): accuracy={acc:.4f}")
    return probes, np.array(axes)


t0 = time.time()

# ══════════════════════════════════════════════════════════════════════
# 1. Setup
# ══════════════════════════════════════════════════════════════════════

print("=" * 72)
print("GHOST POINT DETECTION — Trajectory Speed Profiles")
print("=" * 72)
print()

print("[1] Loading weights...")
w = load_weights()
rssm = FastRSSM(w)
print(f"  obs_size={rssm.obs_size}")
print()

print("[2] Training bit probes...")
bit_probes, bit_axes = train_bit_probes(BATTERY_PATH)
print()

print("[3] Collecting episodes...")
episodes = collect_raw_episodes(N_EPISODES, N_BLOBS, MAX_STEPS, ENV_SEED)
print()


# ══════════════════════════════════════════════════════════════════════
# 2. Compute probe-null projection
# ══════════════════════════════════════════════════════════════════════

print("[4] Computing probe-null projection...")

# Gram-Schmidt orthogonalize bit axes
orth_axes = np.zeros_like(bit_axes)
for i in range(N_BITS):
    v = bit_axes[i].copy()
    for j in range(i):
        v -= np.dot(v, orth_axes[j]) * orth_axes[j]
    orth_axes[i] = v / (np.linalg.norm(v) + 1e-10)

# Projection into bit subspace and null subspace
P_bit = orth_axes.T @ orth_axes  # (512, 512) projects onto bit subspace
P_null = np.eye(P_bit.shape[0]) - P_bit  # projects onto null subspace
print(f"  Bit subspace: {N_BITS}D, Null subspace: {P_null.shape[0]-N_BITS}D")
print()


# ══════════════════════════════════════════════════════════════════════
# 3. Replay episodes and collect speed profiles
# ══════════════════════════════════════════════════════════════════════

print("=" * 72)
print("EXPERIMENT 1: TRAJECTORY SPEED PROFILES")
print("=" * 72)
print()

# Find all transitions across all episodes
print("[5] Collecting speed profiles for all transitions...")

all_speed_profiles = {}  # {n_from: [list of speed profile dicts]}

for n_from in ALL_TRANSITIONS:
    profiles = []
    for ep_idx, ep in enumerate(episodes):
        t = find_transition_step(ep["counts"], n_from)
        if t is None:
            continue

        # Replay RSSM
        rssm.reset()
        h_traj = []
        end_step = min(len(ep["obs"]), t + WINDOW_AFTER)
        for step in range(end_step):
            h = rssm.step(ep["obs"][step], action=0)
            h_traj.append(h)
        h_traj = np.array(h_traj)

        # Compute speed ||Δh|| around transition
        win_start = max(0, t - WINDOW_BEFORE)
        dh = np.diff(h_traj[win_start:end_step], axis=0)
        speed_full = np.linalg.norm(dh, axis=1)

        # Decompose into bit-aligned and null components
        dh_bit = dh @ P_bit.T
        dh_null = dh @ P_null.T
        speed_bit = np.linalg.norm(dh_bit, axis=1)
        speed_null = np.linalg.norm(dh_null, axis=1)

        # Relative time axis: 0 = transition step
        time_axis = np.arange(win_start, end_step - 1) - t

        profiles.append({
            "ep_idx": ep_idx,
            "trans_step": t,
            "time": time_axis.tolist(),
            "speed_full": speed_full.tolist(),
            "speed_bit": speed_bit.tolist(),
            "speed_null": speed_null.tolist(),
        })

    all_speed_profiles[str(n_from)] = profiles
    depth = ALL_TRANSITIONS[n_from]["depth"]
    print(f"  {ALL_TRANSITIONS[n_from]['label']} (depth={depth}): "
          f"{len(profiles)} episodes")

print()


# ══════════════════════════════════════════════════════════════════════
# 4. Ghost point detection: find speed minima
# ══════════════════════════════════════════════════════════════════════

print("=" * 72)
print("EXPERIMENT 2: GHOST POINT DETECTION (SPEED MINIMA)")
print("=" * 72)
print()

ghost_points = {}

for n_from in KEY_TRANSITIONS:
    label = KEY_TRANSITIONS[n_from]["label"]
    depth = KEY_TRANSITIONS[n_from]["depth"]
    profiles = all_speed_profiles[str(n_from)]

    print(f"  {label} ({len(profiles)} episodes):")

    # Align all profiles to transition step and average
    min_pre = min(len([x for x in p["time"] if x < 0]) for p in profiles)
    min_post = min(len([x for x in p["time"] if x >= 0]) for p in profiles)

    aligned_full = []
    aligned_null = []
    aligned_bit = []

    for p in profiles:
        times = np.array(p["time"])
        s_full = np.array(p["speed_full"])
        s_null = np.array(p["speed_null"])
        s_bit = np.array(p["speed_bit"])

        # Find index of t=0 in this profile's time axis
        zero_idx = np.argmin(np.abs(times))

        # Extract aligned window
        pre = s_full[max(0, zero_idx - min_pre):zero_idx]
        post = s_full[zero_idx:zero_idx + min_post]
        aligned_full.append(np.concatenate([pre, post]))

        pre_n = s_null[max(0, zero_idx - min_pre):zero_idx]
        post_n = s_null[zero_idx:zero_idx + min_post]
        aligned_null.append(np.concatenate([pre_n, post_n]))

        pre_b = s_bit[max(0, zero_idx - min_pre):zero_idx]
        post_b = s_bit[zero_idx:zero_idx + min_post]
        aligned_bit.append(np.concatenate([pre_b, post_b]))

    # Compute mean and std
    min_len = min(len(a) for a in aligned_full)
    aligned_full = np.array([a[:min_len] for a in aligned_full])
    aligned_null = np.array([a[:min_len] for a in aligned_null])
    aligned_bit = np.array([a[:min_len] for a in aligned_bit])

    mean_full = aligned_full.mean(axis=0)
    std_full = aligned_full.std(axis=0)
    mean_null = aligned_null.mean(axis=0)
    mean_bit = aligned_bit.mean(axis=0)

    # Time axis for aligned data
    aligned_time = np.arange(-min_pre, min_post)[:min_len]

    # Find speed minimum (ghost point)
    # Focus on pre-transition region (t < 0)
    pre_mask = aligned_time < 0
    if pre_mask.any():
        pre_speeds = mean_full[pre_mask]
        pre_times = aligned_time[pre_mask]
        min_idx = np.argmin(pre_speeds)
        ghost_time = int(pre_times[min_idx])
        ghost_speed = float(pre_speeds[min_idx])
    else:
        ghost_time = 0
        ghost_speed = float(mean_full[0])

    # Speed at transition peak
    trans_mask = (aligned_time >= -1) & (aligned_time <= 3)
    peak_speed = float(mean_full[trans_mask].max()) if trans_mask.any() else 0

    # Pre-transition baseline speed (t < -5)
    baseline_mask = aligned_time < -5
    baseline_speed = float(mean_full[baseline_mask].mean()) if baseline_mask.any() else 0

    # Ghost point "dwell" = time spent below baseline speed
    below_baseline = mean_full < baseline_speed
    dwell_steps = int(below_baseline.sum())

    # Deceleration ratio
    decel_ratio = ghost_speed / (baseline_speed + 1e-10)

    print(f"    Ghost point at t={ghost_time}, speed={ghost_speed:.4f}")
    print(f"    Baseline speed: {baseline_speed:.4f}")
    print(f"    Peak speed: {peak_speed:.4f}")
    print(f"    Deceleration ratio: {decel_ratio:.3f}")
    print(f"    Dwell time (steps < baseline): {dwell_steps}")
    print()

    ghost_points[f"{n_from}_to_{n_from+1}"] = {
        "depth": depth,
        "ghost_time": ghost_time,
        "ghost_speed": ghost_speed,
        "baseline_speed": baseline_speed,
        "peak_speed": peak_speed,
        "deceleration_ratio": decel_ratio,
        "dwell_steps": dwell_steps,
        "mean_full": mean_full.tolist(),
        "std_full": std_full.tolist(),
        "mean_null": mean_null.tolist(),
        "mean_bit": mean_bit.tolist(),
        "aligned_time": aligned_time.tolist(),
    }


# ══════════════════════════════════════════════════════════════════════
# 5. Speed-depth correlation
# ══════════════════════════════════════════════════════════════════════

print("=" * 72)
print("EXPERIMENT 3: SPEED-DEPTH CORRELATION")
print("=" * 72)
print()

# For each transition depth (0, 1, 2, 3), compute average peak speed
# and average pre-transition minimum speed

depth_stats = {}

for n_from in ALL_TRANSITIONS:
    depth = ALL_TRANSITIONS[n_from]["depth"]
    profiles = all_speed_profiles[str(n_from)]
    if len(profiles) == 0:
        continue

    peak_speeds = []
    min_speeds = []
    accel_ratios = []

    for p in profiles:
        times = np.array(p["time"])
        speeds = np.array(p["speed_full"])

        # Peak speed near transition
        trans_mask = (times >= -1) & (times <= 5)
        if trans_mask.any():
            peak_speeds.append(float(speeds[trans_mask].max()))

        # Min speed before transition
        pre_mask = times < -1
        if pre_mask.any() and pre_mask.sum() > 1:
            min_speeds.append(float(speeds[pre_mask].min()))

        # Acceleration ratio = peak / min
        if peak_speeds and min_speeds and min_speeds[-1] > 0:
            accel_ratios.append(peak_speeds[-1] / min_speeds[-1])

    if depth not in depth_stats:
        depth_stats[depth] = {
            "transitions": [],
            "peak_speeds": [],
            "min_speeds": [],
            "accel_ratios": [],
        }

    depth_stats[depth]["transitions"].append(ALL_TRANSITIONS[n_from]["label"])
    depth_stats[depth]["peak_speeds"].extend(peak_speeds)
    depth_stats[depth]["min_speeds"].extend(min_speeds)
    depth_stats[depth]["accel_ratios"].extend(accel_ratios)

print("  Depth | Peak Speed | Min Speed | Accel Ratio | N transitions")
print("  " + "-" * 65)

depth_summary = {}
for depth in sorted(depth_stats.keys()):
    ds = depth_stats[depth]
    mean_peak = np.mean(ds["peak_speeds"]) if ds["peak_speeds"] else 0
    mean_min = np.mean(ds["min_speeds"]) if ds["min_speeds"] else 0
    mean_accel = np.mean(ds["accel_ratios"]) if ds["accel_ratios"] else 0
    n_trans = len(ds["transitions"])

    print(f"  {depth:5d} | {mean_peak:10.4f} | {mean_min:9.4f} | "
          f"{mean_accel:11.2f} | {n_trans} ({', '.join(ds['transitions'])})")

    depth_summary[str(depth)] = {
        "transitions": ds["transitions"],
        "mean_peak_speed": float(mean_peak),
        "mean_min_speed": float(mean_min),
        "mean_accel_ratio": float(mean_accel),
        "n_episodes": len(ds["peak_speeds"]),
    }

# Correlation between depth and peak speed
if len(depth_stats) > 1:
    depths = []
    peaks = []
    for d in depth_stats:
        for p in depth_stats[d]["peak_speeds"]:
            depths.append(d)
            peaks.append(p)
    from scipy import stats as sp_stats
    r, p_val = sp_stats.spearmanr(depths, peaks)
    print(f"\n  Spearman correlation (depth vs peak speed): r={r:.3f}, p={p_val:.4f}")
    depth_speed_corr = {"r": float(r), "p": float(p_val)}
else:
    depth_speed_corr = {"r": 0.0, "p": 1.0}

print()


# ══════════════════════════════════════════════════════════════════════
# 6. Null-space speed decomposition during cascades
# ══════════════════════════════════════════════════════════════════════

print("=" * 72)
print("SPEED DECOMPOSITION: BIT-AXIS vs NULL-SPACE")
print("=" * 72)
print()

for n_from in KEY_TRANSITIONS:
    label = KEY_TRANSITIONS[n_from]["label"]
    gp = ghost_points[f"{n_from}_to_{n_from+1}"]
    aligned_time = np.array(gp["aligned_time"])
    mean_full = np.array(gp["mean_full"])
    mean_null = np.array(gp["mean_null"])
    mean_bit = np.array(gp["mean_bit"])

    # Fraction in null space over time
    null_fraction = mean_null / (mean_full + 1e-10)

    # Pre-transition null fraction
    pre_mask = aligned_time < -3
    pre_null_frac = float(null_fraction[pre_mask].mean()) if pre_mask.any() else 0

    # During-transition null fraction
    trans_mask = (aligned_time >= -1) & (aligned_time <= 5)
    trans_null_frac = float(null_fraction[trans_mask].mean()) if trans_mask.any() else 0

    # Post-transition null fraction
    post_mask = aligned_time > 7
    post_null_frac = float(null_fraction[post_mask].mean()) if post_mask.any() else 0

    print(f"  {label}:")
    print(f"    Pre-transition null fraction:  {pre_null_frac:.3f}")
    print(f"    During-transition null fraction: {trans_null_frac:.3f}")
    print(f"    Post-transition null fraction:  {post_null_frac:.3f}")
    print()

    ghost_points[f"{n_from}_to_{n_from+1}"]["null_fraction_pre"] = pre_null_frac
    ghost_points[f"{n_from}_to_{n_from+1}"]["null_fraction_trans"] = trans_null_frac
    ghost_points[f"{n_from}_to_{n_from+1}"]["null_fraction_post"] = post_null_frac


# ══════════════════════════════════════════════════════════════════════
# 7. Generate figures
# ══════════════════════════════════════════════════════════════════════

print("=" * 72)
print("GENERATING FIGURES")
print("=" * 72)
print()

FIG_DIR.mkdir(parents=True, exist_ok=True)


# ── Figure 1: Speed profiles for key transitions ─────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

for col, n_from in enumerate(KEY_TRANSITIONS):
    ax = axes[col]
    key = f"{n_from}_to_{n_from+1}"
    gp = ghost_points[key]
    label = KEY_TRANSITIONS[n_from]["label"]

    time_ax = np.array(gp["aligned_time"])
    mean_full = np.array(gp["mean_full"])
    std_full = np.array(gp["std_full"])
    mean_null = np.array(gp["mean_null"])
    mean_bit = np.array(gp["mean_bit"])

    # Full speed with error band
    ax.plot(time_ax, mean_full, "-", color="#333333", linewidth=2,
            label="||Δh|| total")
    ax.fill_between(time_ax, mean_full - std_full, mean_full + std_full,
                    color="#333333", alpha=0.15)

    # Bit-aligned speed
    ax.plot(time_ax, mean_bit, "--", color="#e74c3c", linewidth=1.5,
            label="||Δh|| bit-aligned", alpha=0.8)

    # Null-space speed
    ax.plot(time_ax, mean_null, "--", color="#3498db", linewidth=1.5,
            label="||Δh|| null-space", alpha=0.8)

    # Mark ghost point
    ax.axvline(gp["ghost_time"], color="orange", linestyle=":",
               linewidth=1, alpha=0.7)
    ax.annotate(f"ghost\nt={gp['ghost_time']}", xy=(gp["ghost_time"], gp["ghost_speed"]),
                fontsize=7, color="orange", ha="center", va="bottom")

    # Transition step
    ax.axvline(0, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)

    ax.set_xlabel("Time (relative to transition)")
    ax.set_ylabel("Speed ||Δh||")
    ax.set_title(f"{label}\n(depth={KEY_TRANSITIONS[n_from]['depth']})",
                 fontweight="bold", fontsize=10)
    if col == 0:
        ax.legend(fontsize=7, loc="upper left")

fig.suptitle("Trajectory Speed Profiles During Carry Cascades", fontsize=12, y=1.02)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig_ghost_speed_profiles.png", dpi=300, bbox_inches="tight")
print(f"  Saved: fig_ghost_speed_profiles.png")
plt.close(fig)


# ── Figure 2: Speed-depth scatter ────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

# Peak speed vs depth
ax = axes[0]
for depth in sorted(depth_stats.keys()):
    ds = depth_stats[depth]
    y = ds["peak_speeds"]
    x = [depth] * len(y)
    ax.scatter(x, y, alpha=0.3, s=20, color="#d62728")
    ax.scatter([depth], [np.mean(y)], s=100, color="#d62728", edgecolors="black",
               linewidth=1, zorder=5)

ax.set_xlabel("Carry depth")
ax.set_ylabel("Peak speed ||Δh||")
ax.set_title(f"Peak Speed vs Carry Depth\nr={depth_speed_corr['r']:.3f}, "
             f"p={depth_speed_corr['p']:.4f}", fontsize=10)
ax.set_xticks(sorted(depth_stats.keys()))

# Acceleration ratio vs depth
ax = axes[1]
for depth in sorted(depth_stats.keys()):
    ds = depth_stats[depth]
    y = ds["accel_ratios"]
    if y:
        x = [depth] * len(y)
        ax.scatter(x, y, alpha=0.3, s=20, color="#2ca02c")
        ax.scatter([depth], [np.mean(y)], s=100, color="#2ca02c",
                   edgecolors="black", linewidth=1, zorder=5)

ax.set_xlabel("Carry depth")
ax.set_ylabel("Acceleration ratio (peak/min)")
ax.set_title("Acceleration Ratio vs Carry Depth", fontsize=10)
ax.set_xticks(sorted(depth_stats.keys()))

fig.tight_layout()
fig.savefig(FIG_DIR / "fig_ghost_depth_correlation.png", dpi=300, bbox_inches="tight")
print(f"  Saved: fig_ghost_depth_correlation.png")
plt.close(fig)


# ── Figure 3: Null fraction over time ────────────────────────────────
fig, ax = plt.subplots(1, 1, figsize=(8, 4.5))

colors_key = {"3_to_4": "#1f77b4", "7_to_8": "#d62728", "11_to_12": "#9467bd"}
for n_from in KEY_TRANSITIONS:
    key = f"{n_from}_to_{n_from+1}"
    gp = ghost_points[key]
    time_ax = np.array(gp["aligned_time"])
    mean_full = np.array(gp["mean_full"])
    mean_null = np.array(gp["mean_null"])
    null_frac = mean_null / (mean_full + 1e-10)

    ax.plot(time_ax, null_frac, "-", color=colors_key[key], linewidth=2,
            label=KEY_TRANSITIONS[n_from]["label"])

ax.axvline(0, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
ax.axhline(0.5, color="gray", linestyle=":", linewidth=0.5, alpha=0.5)
ax.set_xlabel("Time (relative to transition)")
ax.set_ylabel("Null-space fraction of ||Δh||")
ax.set_title("Fraction of State Change in Staging (Null) Subspace")
ax.legend(fontsize=8)
ax.set_ylim(0, 1.05)

fig.tight_layout()
fig.savefig(FIG_DIR / "fig_ghost_null_fraction.png", dpi=300, bbox_inches="tight")
print(f"  Saved: fig_ghost_null_fraction.png")
plt.close(fig)


# ── Figure 4: Individual episode speed overlays ──────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

for col, n_from in enumerate(KEY_TRANSITIONS):
    ax = axes[col]
    profiles = all_speed_profiles[str(n_from)]
    label = KEY_TRANSITIONS[n_from]["label"]

    for p in profiles[:15]:  # show max 15
        times = np.array(p["time"])
        speeds = np.array(p["speed_full"])
        ax.plot(times, speeds, "-", alpha=0.25, linewidth=0.8, color="#333333")

    # Mean overlay
    key = f"{n_from}_to_{n_from+1}"
    gp = ghost_points[key]
    ax.plot(gp["aligned_time"], gp["mean_full"], "-", color="#d62728",
            linewidth=2.5, label="Mean")

    ax.axvline(0, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.set_xlabel("Time (relative to transition)")
    ax.set_ylabel("Speed ||Δh||")
    ax.set_title(label, fontweight="bold", fontsize=10)
    if col == 0:
        ax.legend(fontsize=8)

fig.suptitle("Individual Episode Speed Trajectories", fontsize=12, y=1.02)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig_ghost_individual_traces.png", dpi=300, bbox_inches="tight")
print(f"  Saved: fig_ghost_individual_traces.png")
plt.close(fig)

print()


# ══════════════════════════════════════════════════════════════════════
# 8. Save JSON
# ══════════════════════════════════════════════════════════════════════

print("Saving JSON results...")

output = {
    "description": "Ghost point detection — trajectory speed profiles and speed minima",
    "n_episodes": N_EPISODES,
    "key_transitions": {
        f"{k}_to_{k+1}": {
            "ghost_time": ghost_points[f"{k}_to_{k+1}"]["ghost_time"],
            "ghost_speed": ghost_points[f"{k}_to_{k+1}"]["ghost_speed"],
            "baseline_speed": ghost_points[f"{k}_to_{k+1}"]["baseline_speed"],
            "peak_speed": ghost_points[f"{k}_to_{k+1}"]["peak_speed"],
            "deceleration_ratio": ghost_points[f"{k}_to_{k+1}"]["deceleration_ratio"],
            "dwell_steps": ghost_points[f"{k}_to_{k+1}"]["dwell_steps"],
            "null_fraction_pre": ghost_points[f"{k}_to_{k+1}"]["null_fraction_pre"],
            "null_fraction_trans": ghost_points[f"{k}_to_{k+1}"]["null_fraction_trans"],
            "null_fraction_post": ghost_points[f"{k}_to_{k+1}"]["null_fraction_post"],
            "depth": KEY_TRANSITIONS[k]["depth"],
        }
        for k in KEY_TRANSITIONS
    },
    "depth_summary": depth_summary,
    "depth_speed_correlation": depth_speed_corr,
    "speed_profiles": {
        f"{k}_to_{k+1}": {
            "aligned_time": ghost_points[f"{k}_to_{k+1}"]["aligned_time"],
            "mean_full": ghost_points[f"{k}_to_{k+1}"]["mean_full"],
            "std_full": ghost_points[f"{k}_to_{k+1}"]["std_full"],
            "mean_null": ghost_points[f"{k}_to_{k+1}"]["mean_null"],
            "mean_bit": ghost_points[f"{k}_to_{k+1}"]["mean_bit"],
        }
        for k in KEY_TRANSITIONS
    },
}

OUT_DIR.mkdir(parents=True, exist_ok=True)
json_path = OUT_DIR / "ghost_points.json"
with open(json_path, "w") as f:
    json.dump(output, f, indent=2)
print(f"  Saved: {json_path}")

elapsed = time.time() - t0


# ══════════════════════════════════════════════════════════════════════
# Summary
# ══════════════════════════════════════════════════════════════════════

print(f"\n{'=' * 72}")
print("SUMMARY")
print(f"{'=' * 72}")
print(f"\n  Runtime: {elapsed:.0f}s ({elapsed/60:.1f} min)")
print()

for n_from in KEY_TRANSITIONS:
    key = f"{n_from}_to_{n_from+1}"
    label = KEY_TRANSITIONS[n_from]["label"]
    gp = ghost_points[key]
    print(f"  {label}:")
    print(f"    Ghost point: t={gp['ghost_time']}, speed={gp['ghost_speed']:.4f}")
    print(f"    Deceleration ratio: {gp['deceleration_ratio']:.3f}")
    print(f"    Peak/baseline: {gp['peak_speed']:.4f}/{gp['baseline_speed']:.4f} "
          f"= {gp['peak_speed']/(gp['baseline_speed']+1e-10):.1f}×")
    print(f"    Null fraction: pre={gp['null_fraction_pre']:.3f}, "
          f"trans={gp['null_fraction_trans']:.3f}, "
          f"post={gp['null_fraction_post']:.3f}")
    print()

print(f"  Depth-speed correlation: r={depth_speed_corr['r']:.3f}, "
      f"p={depth_speed_corr['p']:.4f}")
print()
print(f"  Figures: {FIG_DIR}/fig_ghost_*.png")
print(f"  Data:    {json_path}")
print()
print("=" * 72)
