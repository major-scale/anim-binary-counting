#!/usr/bin/env python3
"""
Input Ablation During Carry Cascades — Binary Counting RSSM

Tests whether carry cascades are self-sustaining once triggered (ENA prediction)
or require continuous observation (emulation framework).

Five ablation conditions:
  1. Full observation (control)
  2. Ablation at cascade midpoint (first bit flip detected)
  3. Ablation at cascade onset (last stable timestep)
  4. Ablation before cascade (t = -3, before anticipatory phase)
  5. Ablation after cascade (settling phase, t = +3)

Plus a temporal sweep for 7→8 (Mode B): ablation at 10+ timepoints.

For each condition, the RSSM switches from posterior (uses observations) to
prior-only (imagination mode) at the specified timestep.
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
STOCH_FLAT = STOCH_DIM * STOCH_CLASSES  # 1024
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
    3: {"label": "3->4 (Mode A)", "bits_from": [1,1,0,0], "bits_to": [0,0,1,0]},
    7: {"label": "7->8 (Mode B)", "bits_from": [1,1,1,0], "bits_to": [0,0,0,1]},
    11: {"label": "11->12 (Mode A')", "bits_from": [1,1,0,1], "bits_to": [0,0,1,1]},
}

WINDOW_BEFORE = 5   # extra margin before transition
WINDOW_AFTER = 12   # enough to see settling
CONDITIONS = ["full", "midpoint", "onset", "early", "settling"]

# Temporal sweep for 7→8
SWEEP_OFFSETS = [-4, -3, -2, -1, 0, 1, 2, 3, 5, 7, 10]


# ── RSSM with ablation support ───────────────────────────────────────
class AblationRSSM:
    """RSSM that can switch between posterior and prior at any timestep."""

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

    def step(self, obs_raw, action=0, use_posterior=True):
        """Single RSSM step. If use_posterior=False, ignores observation."""
        w = self.w

        # Encode observation (always compute for consistency)
        x = np.sign(obs_raw) * np.log(np.abs(obs_raw) + 1)  # symlog
        h = _silu(_ln(w["enc_linear0_w"] @ x, w["enc_norm0_w"], w["enc_norm0_b"]))
        h = _silu(_ln(w["enc_linear1_w"] @ h, w["enc_norm1_w"], w["enc_norm1_b"]))
        embed = _silu(_ln(w["enc_linear2_w"] @ h, w["enc_norm2_w"], w["enc_norm2_b"]))

        # Action
        if self.is_first:
            act = np.zeros(self.num_actions, dtype=np.float32)
        else:
            act = np.zeros(self.num_actions, dtype=np.float32)
            act[int(action)] = 1.0
        self.is_first = False

        # img_in: stoch + action → h_in
        cat_in = np.concatenate([self.stoch.copy(), act])
        h_in = _silu(_ln(w["img_in_w"] @ cat_in,
                         w["img_in_norm_w"], w["img_in_norm_b"]))

        # GRU
        combined = np.concatenate([h_in, self.deter])
        out = w["gru_w"] @ combined
        out = _ln(out, w["gru_norm_w"], w["gru_norm_b"])
        N = DETER_DIM
        reset_gate = _sigmoid(out[:N])
        cand = np.tanh(reset_gate * out[N:2*N])
        update = _sigmoid(out[2*N:] + GRU_UPDATE_BIAS)
        self.deter = (update * cand + (1 - update) * self.deter).astype(np.float32)

        if use_posterior:
            # Posterior: deter + embed → z_post
            cat_post = np.concatenate([self.deter, embed])
            h_post = _silu(_ln(w["obs_out_w"] @ cat_post,
                                w["obs_out_norm_w"], w["obs_out_norm_b"]))
            post_logits = (w["obs_stat_w"] @ h_post + w["obs_stat_b"]).reshape(
                STOCH_DIM, STOCH_CLASSES)
            self.stoch = _argmax_one_hot(post_logits)
        else:
            # Prior: deter → z_prior (imagination mode)
            h_prior = _silu(_ln(w["img_out_w"] @ self.deter,
                                w["img_out_norm_w"], w["img_out_norm_b"]))
            prior_logits = (w["imgs_stat_w"] @ h_prior + w["imgs_stat_b"]).reshape(
                STOCH_DIM, STOCH_CLASSES)
            self.stoch = _argmax_one_hot(prior_logits)

        return self.deter.copy()

    def get_state(self):
        return self.deter.copy(), self.stoch.copy(), self.is_first

    def set_state(self, deter, stoch, is_first):
        self.deter = deter.copy()
        self.stoch = stoch.copy()
        self.is_first = is_first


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


# ── Environment data collection ──────────────────────────────────────
def collect_raw_episodes(n_episodes, n_blobs, max_steps, seed):
    """Run environment collecting raw observations and counts."""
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
    """Find the first timestep where count changes from n_from to n_from+1."""
    for i in range(len(counts) - 1):
        if counts[i] == n_from and counts[i + 1] == n_from + 1:
            return i + 1  # the step where count changes
    return None


def replay_with_ablation(rssm, obs_seq, ablation_step=None, stop_step=None):
    """Replay RSSM through obs_seq, switching to prior at ablation_step.

    ablation_step: global step at which to switch to prior (None = full posterior)
    stop_step: stop replay at this step (None = full episode)

    Returns array of h_t states.
    """
    rssm.reset()
    end = stop_step if stop_step is not None else len(obs_seq)
    h_trajectory = np.zeros((end, DETER_DIM), dtype=np.float32)

    for t in range(end):
        use_post = (ablation_step is None) or (t < ablation_step)
        h_t = rssm.step(obs_seq[t], action=0, use_posterior=use_post)
        h_trajectory[t] = h_t

    return h_trajectory


# ── Bit probe assessment ─────────────────────────────────────────────
def assess_cascade(h_window, bit_probes, target_bits, check_steps=3):
    """Assess cascade completion from h_t trajectory.

    h_window: (T, 512) hidden states through the window
    bit_probes: list of 4 LogisticRegression classifiers
    target_bits: list of 4 expected bit values after transition
    check_steps: how many steps at the end of window to check

    Returns dict with completion metrics.
    """
    # Predict bits at each timestep
    bit_preds = np.zeros((len(h_window), N_BITS))
    for b in range(N_BITS):
        bit_preds[:, b] = bit_probes[b].predict(h_window)

    # Check final bits (average over last check_steps)
    final_preds = bit_preds[-check_steps:]
    bits_correct = [0] * N_BITS
    for b in range(N_BITS):
        # Majority vote over last check_steps
        majority = int(np.round(final_preds[:, b].mean()))
        bits_correct[b] = int(majority == target_bits[b])

    n_correct = sum(bits_correct)
    complete = (n_correct == N_BITS)

    # Continuous bit probe activations (dot products with probe weights)
    bit_activations = np.zeros((len(h_window), N_BITS))
    for b in range(N_BITS):
        w = bit_probes[b].coef_[0]
        bias = bit_probes[b].intercept_[0]
        bit_activations[:, b] = h_window @ w + bias

    return {
        "complete": complete,
        "n_correct": n_correct,
        "bits_correct": bits_correct,
        "bit_preds": bit_preds,
        "bit_activations": bit_activations,
    }


# ══════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════

print("=" * 72)
print("INPUT ABLATION DURING CARRY CASCADES")
print("=" * 72)
print()

t0 = time.time()

# 1. Load weights
print("[1] Loading weights...")
weights = load_weights()
rssm = AblationRSSM(weights)
print(f"  obs_size={rssm.obs_size}, num_actions={rssm.num_actions}")

# 2. Load battery data and train bit probes
print("\n[2] Training bit probes from battery data...")
battery = np.load(BATTERY_PATH)
h_battery = battery["h_t"]
bits_battery = battery["bits"]

bit_probes = []
bit_axes = np.zeros((N_BITS, DETER_DIM))
for b in range(N_BITS):
    clf = LogisticRegression(max_iter=2000, solver="lbfgs", C=1.0)
    clf.fit(h_battery, bits_battery[:, b])
    acc = clf.score(h_battery, bits_battery[:, b])
    bit_probes.append(clf)
    w = clf.coef_[0]
    bit_axes[b] = w / np.linalg.norm(w)
    print(f"  bit {b} ({BIT_SHORT[b]}): accuracy={acc:.4f}")

# 3. Compute probe-null PCs (same as Task 4)
print("\n[3] Computing probe-null PCs...")
# Orthogonalize bit axes (Gram-Schmidt)
bit_axes_ortho = np.zeros_like(bit_axes)
for i in range(N_BITS):
    v = bit_axes[i].copy()
    for j in range(i):
        v -= np.dot(v, bit_axes_ortho[j]) * bit_axes_ortho[j]
    norm = np.linalg.norm(v)
    if norm > 1e-10:
        bit_axes_ortho[i] = v / norm

E = bit_axes_ortho.T  # (512, 4)
P_bit = E @ E.T
P_null = np.eye(DETER_DIM) - P_bit

# PCA on null-space Δh from battery transitions (replicating Task 4)
counts_battery = battery["counts"]
episode_ids_battery = battery["episode_ids"]
null_deltas = []
for ep in np.unique(episode_ids_battery):
    mask = episode_ids_battery == ep
    idx = np.where(mask)[0]
    ec = counts_battery[idx]
    for n in [3, 7, 11]:
        for k in range(len(ec) - 1):
            if ec[k] == n and ec[k + 1] == n + 1:
                start = max(0, k + 1 - 3)
                end = min(len(ec), k + 1 + 11)
                if end - start < 10:
                    break
                h_win = h_battery[idx[start:end]]
                dh = np.diff(h_win, axis=0)
                dh_null = dh @ P_null.T
                for t in range(dh_null.shape[0]):
                    null_deltas.append(dh_null[t])
                break

null_deltas = np.array(null_deltas)
null_mean = null_deltas.mean(axis=0)
_, _, Vt_null = np.linalg.svd(null_deltas - null_mean, full_matrices=False)
null_pcs = Vt_null[:6]  # top 6 PCs
print(f"  Null-space PCs computed from {null_deltas.shape[0]} vectors")

# 4. Collect raw episodes
print(f"\n[4] Collecting {N_EPISODES} raw episodes...")
episodes = collect_raw_episodes(N_EPISODES, N_BLOBS, MAX_STEPS, ENV_SEED)

# 5. Find transition windows
print("\n[5] Finding transition windows...")
trans_episodes = {}  # {n_from: [(ep_idx, trans_step), ...]}
for n_from in KEY_TRANSITIONS:
    trans_episodes[n_from] = []
    for ep_idx, ep in enumerate(episodes):
        ts = find_transition_step(ep["counts"], n_from)
        if ts is not None:
            trans_episodes[n_from].append((ep_idx, ts))
    print(f"  {KEY_TRANSITIONS[n_from]['label']}: "
          f"{len(trans_episodes[n_from])} episodes")


# ══════════════════════════════════════════════════════════════════════
# 6. Run ablation experiments
# ══════════════════════════════════════════════════════════════════════

print("\n" + "=" * 72)
print("RUNNING ABLATION EXPERIMENTS")
print("=" * 72)

results = {}

for n_from, info in KEY_TRANSITIONS.items():
    label = info["label"]
    target_bits = info["bits_to"]
    ep_list = trans_episodes[n_from]

    print(f"\n{'─' * 72}")
    print(f"  {label} ({len(ep_list)} episodes)")
    print(f"{'─' * 72}")

    cond_results = {}

    for cond in CONDITIONS:
        completions = []
        n_correct_list = []
        all_bit_acts = []
        all_null_pc_scores = []

        for ep_idx, trans_step in ep_list:
            ep = episodes[ep_idx]
            obs_seq = ep["obs"]

            # Define ablation step based on condition
            if cond == "full":
                abl_step = None  # no ablation
            elif cond == "midpoint":
                abl_step = trans_step  # at the transition itself
            elif cond == "onset":
                abl_step = trans_step - 1  # last stable step
            elif cond == "early":
                abl_step = trans_step - 3  # before anticipatory
            elif cond == "settling":
                abl_step = trans_step + 3  # after cascade

            # Define window to analyze
            win_start = max(0, trans_step - WINDOW_BEFORE)
            win_end = min(len(obs_seq), trans_step + WINDOW_AFTER)

            # Replay RSSM
            h_traj = replay_with_ablation(rssm, obs_seq,
                                          ablation_step=abl_step,
                                          stop_step=win_end)

            # Extract window
            h_window = h_traj[win_start:win_end]

            # Assess cascade
            assessment = assess_cascade(h_window, bit_probes, target_bits)
            completions.append(assessment["complete"])
            n_correct_list.append(assessment["n_correct"])
            all_bit_acts.append(assessment["bit_activations"])

            # Null-PC projections
            dh = np.diff(h_window, axis=0)
            dh_null = dh @ P_null.T
            pc_scores = (dh_null - null_mean) @ null_pcs.T
            all_null_pc_scores.append(pc_scores)

        completion_rate = np.mean(completions)
        mean_correct = np.mean(n_correct_list)

        print(f"    {cond:12s}: completion={completion_rate:.1%} "
              f"({sum(completions)}/{len(completions)}), "
              f"mean_bits_correct={mean_correct:.2f}/4")

        # Pad bit_acts and pc_scores to same length for averaging
        min_len_ba = min(a.shape[0] for a in all_bit_acts)
        min_len_pc = min(a.shape[0] for a in all_null_pc_scores)

        stacked_ba = np.array([a[:min_len_ba] for a in all_bit_acts])
        stacked_pc = np.array([a[:min_len_pc] for a in all_null_pc_scores])

        cond_results[cond] = {
            "completion_rate": float(completion_rate),
            "n_episodes": len(completions),
            "completions": [int(c) for c in completions],
            "n_correct": [int(c) for c in n_correct_list],
            "mean_bits_correct": float(mean_correct),
            "bit_activations_mean": stacked_ba.mean(axis=0).tolist(),
            "bit_activations_std": stacked_ba.std(axis=0).tolist(),
            "null_pc_mean": stacked_pc.mean(axis=0).tolist(),
            "null_pc_std": stacked_pc.std(axis=0).tolist(),
        }

    results[f"{n_from}_to_{n_from+1}"] = cond_results


# ══════════════════════════════════════════════════════════════════════
# 7. Temporal sweep for 7→8
# ══════════════════════════════════════════════════════════════════════

print(f"\n{'=' * 72}")
print("TEMPORAL SWEEP: 7→8 (Mode B)")
print(f"{'=' * 72}")

n_from = 7
target_bits = KEY_TRANSITIONS[7]["bits_to"]
ep_list = trans_episodes[7]

sweep_results = {}

for offset in SWEEP_OFFSETS:
    completions = []
    n_correct_list = []

    for ep_idx, trans_step in ep_list:
        ep = episodes[ep_idx]
        obs_seq = ep["obs"]

        abl_step = trans_step + offset
        abl_step = max(0, abl_step)  # clamp

        win_start = max(0, trans_step - WINDOW_BEFORE)
        win_end = min(len(obs_seq), trans_step + WINDOW_AFTER)

        h_traj = replay_with_ablation(rssm, obs_seq,
                                      ablation_step=abl_step,
                                      stop_step=win_end)

        h_window = h_traj[win_start:win_end]
        assessment = assess_cascade(h_window, bit_probes, target_bits)
        completions.append(assessment["complete"])
        n_correct_list.append(assessment["n_correct"])

    rate = np.mean(completions)
    mean_c = np.mean(n_correct_list)
    print(f"  offset={offset:+3d}: completion={rate:.1%} "
          f"({sum(completions)}/{len(completions)}), "
          f"mean_correct={mean_c:.2f}/4")

    sweep_results[str(offset)] = {
        "offset": offset,
        "completion_rate": float(rate),
        "completions": [int(c) for c in completions],
        "n_correct": [int(c) for c in n_correct_list],
        "mean_bits_correct": float(mean_c),
    }


# ══════════════════════════════════════════════════════════════════════
# 8. PC survival analysis
# ══════════════════════════════════════════════════════════════════════

print(f"\n{'=' * 72}")
print("PC SURVIVAL ANALYSIS")
print(f"{'=' * 72}")
print()

pc_survival = {}

for n_from in KEY_TRANSITIONS:
    label = KEY_TRANSITIONS[n_from]["label"]
    target_bits = KEY_TRANSITIONS[n_from]["bits_to"]
    ep_list = trans_episodes[n_from]

    print(f"  {label}:")

    # Collect full-observation and midpoint-ablation PC trajectories
    full_pcs = []
    ablated_pcs = {}
    for cond in ["midpoint", "onset", "early"]:
        ablated_pcs[cond] = []

    for ep_idx, trans_step in ep_list:
        ep = episodes[ep_idx]
        obs_seq = ep["obs"]
        win_start = max(0, trans_step - WINDOW_BEFORE)
        win_end = min(len(obs_seq), trans_step + WINDOW_AFTER)

        # Full observation
        h_full = replay_with_ablation(rssm, obs_seq, ablation_step=None,
                                      stop_step=win_end)
        h_win_full = h_full[win_start:win_end]
        dh_full = np.diff(h_win_full, axis=0) @ P_null.T
        pc_full = (dh_full - null_mean) @ null_pcs.T
        full_pcs.append(pc_full)

        # Ablated conditions
        for cond in ["midpoint", "onset", "early"]:
            if cond == "midpoint":
                abl = trans_step
            elif cond == "onset":
                abl = trans_step - 1
            else:
                abl = trans_step - 3

            h_abl = replay_with_ablation(rssm, obs_seq, ablation_step=abl,
                                         stop_step=win_end)
            h_win_abl = h_abl[win_start:win_end]
            dh_abl = np.diff(h_win_abl, axis=0) @ P_null.T
            pc_abl = (dh_abl - null_mean) @ null_pcs.T
            ablated_pcs[cond].append(pc_abl)

    # Compute per-PC correlation between full and ablated
    key = f"{n_from}_to_{n_from+1}"
    pc_survival[key] = {}

    for cond in ["midpoint", "onset", "early"]:
        min_len = min(min(f.shape[0] for f in full_pcs),
                      min(a.shape[0] for a in ablated_pcs[cond]))

        correlations = []
        for pc_idx in range(6):
            # Correlation across all episodes and timesteps
            full_flat = np.concatenate([f[:min_len, pc_idx] for f in full_pcs])
            abl_flat = np.concatenate([a[:min_len, pc_idx]
                                       for a in ablated_pcs[cond]])
            if np.std(full_flat) > 1e-10 and np.std(abl_flat) > 1e-10:
                r = np.corrcoef(full_flat, abl_flat)[0, 1]
            else:
                r = 0.0
            correlations.append(float(r))

        pc_survival[key][cond] = correlations
        autonomous = [i for i, r in enumerate(correlations) if r > 0.7]
        input_driven = [i for i, r in enumerate(correlations) if r < 0.3]

        print(f"    {cond}: " + ", ".join(
            f"PC{i+1}={r:.3f}" for i, r in enumerate(correlations[:3])))
        if autonomous:
            print(f"      Autonomous (r>0.7): {['PC'+str(i+1) for i in autonomous]}")
        if input_driven:
            print(f"      Input-driven (r<0.3): {['PC'+str(i+1) for i in input_driven]}")

    print()


# ══════════════════════════════════════════════════════════════════════
# 9. Generate figures
# ══════════════════════════════════════════════════════════════════════

print("=" * 72)
print("GENERATING FIGURES")
print("=" * 72)
print()

FIG_DIR.mkdir(parents=True, exist_ok=True)

# ── Figure 1: Cascade completion rate by condition ────────────────────
fig, ax = plt.subplots(1, 1, figsize=(8, 4.5))

x = np.arange(len(CONDITIONS))
width = 0.25
colors = ["#1f77b4", "#d62728", "#9467bd"]

for i, n_from in enumerate(KEY_TRANSITIONS):
    key = f"{n_from}_to_{n_from+1}"
    rates = [results[key][c]["completion_rate"] * 100 for c in CONDITIONS]
    ax.bar(x + (i - 1) * width, rates, width,
           label=KEY_TRANSITIONS[n_from]["label"], color=colors[i], alpha=0.8)

ax.set_xlabel("Ablation Condition")
ax.set_ylabel("Cascade Completion Rate (%)")
ax.set_title("Carry Cascade Completion Under Input Ablation")
ax.set_xticks(x)
ax.set_xticklabels(["Full obs\n(control)", "Midpoint\n(at transition)",
                    "Onset\n(t-1)", "Early\n(t-3)", "Settling\n(t+3)"],
                   fontsize=8)
ax.legend(fontsize=8)
ax.set_ylim(0, 105)
ax.axhline(100, color="gray", linestyle="--", linewidth=0.5, alpha=0.5)

fig.tight_layout()
fig.savefig(FIG_DIR / "fig_ablation_cascade_completion.png",
            dpi=300, bbox_inches="tight")
print(f"  Saved: fig_ablation_cascade_completion.png")
plt.close(fig)


# ── Figure 2: Temporal causal map (7→8 sweep) ────────────────────────
fig, ax = plt.subplots(1, 1, figsize=(7, 4))

offsets = [int(k) for k in sorted(sweep_results.keys(), key=int)]
rates = [sweep_results[str(o)]["completion_rate"] * 100 for o in offsets]
mean_correct = [sweep_results[str(o)]["mean_bits_correct"] for o in offsets]

ax.plot(offsets, rates, "o-", color="#d62728", linewidth=2, markersize=6,
        label="Cascade completion (%)")
ax2 = ax.twinx()
ax2.plot(offsets, mean_correct, "s--", color="#2ca02c", linewidth=1.5,
         markersize=5, alpha=0.7, label="Mean bits correct")

ax.axvline(0, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
ax.set_xlabel("Ablation offset (relative to transition)")
ax.set_ylabel("Cascade completion rate (%)", color="#d62728")
ax2.set_ylabel("Mean bits correct (of 4)", color="#2ca02c")
ax.set_title("Temporal Causal Map: 7→8 (Mode B)")
ax.set_ylim(-5, 105)
ax2.set_ylim(0, 4.2)

# Combined legend
lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="center left")

fig.tight_layout()
fig.savefig(FIG_DIR / "fig_temporal_causal_map.png",
            dpi=300, bbox_inches="tight")
print(f"  Saved: fig_temporal_causal_map.png")
plt.close(fig)


# ── Figure 3: PC survival under ablation ─────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(12, 4))

for col, n_from in enumerate(KEY_TRANSITIONS):
    ax = axes[col]
    key = f"{n_from}_to_{n_from+1}"

    if key not in pc_survival:
        continue

    x_pcs = np.arange(1, 7)
    cond_colors = {"midpoint": "#1f77b4", "onset": "#ff7f0e", "early": "#d62728"}

    for cond, color in cond_colors.items():
        if cond in pc_survival[key]:
            corrs = pc_survival[key][cond]
            ax.bar(x_pcs + (list(cond_colors.keys()).index(cond) - 1) * 0.25,
                   corrs, 0.25, label=cond, color=color, alpha=0.7)

    ax.axhline(0.7, color="green", linestyle="--", linewidth=0.8,
               alpha=0.5, label="Autonomous threshold")
    ax.axhline(0.3, color="red", linestyle="--", linewidth=0.8,
               alpha=0.5, label="Input-driven threshold")
    ax.set_xlabel("Null-space PC")
    ax.set_ylabel("Correlation with full-obs")
    ax.set_title(KEY_TRANSITIONS[n_from]["label"], fontsize=10,
                 fontweight="bold")
    ax.set_xticks(x_pcs)
    ax.set_ylim(-0.3, 1.1)
    if col == 0:
        ax.legend(fontsize=6, loc="lower left")

fig.suptitle("PC Survival Under Input Ablation", fontsize=12, y=1.02)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig_ablation_pc_survival.png",
            dpi=300, bbox_inches="tight")
print(f"  Saved: fig_ablation_pc_survival.png")
plt.close(fig)


# ══════════════════════════════════════════════════════════════════════
# 10. Save JSON
# ══════════════════════════════════════════════════════════════════════

print("\nSaving JSON results...")

output = {
    "description": "Input ablation during carry cascades in 4-bit binary RSSM",
    "conditions": CONDITIONS,
    "n_episodes": N_EPISODES,
    "per_transition": results,
    "temporal_sweep_7_to_8": sweep_results,
    "pc_survival": pc_survival,
}

OUT_DIR.mkdir(parents=True, exist_ok=True)
json_path = OUT_DIR / "input_ablation.json"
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
    print(f"  {label}:")
    for cond in CONDITIONS:
        r = results[key][cond]
        print(f"    {cond:12s}: {r['completion_rate']:.1%} complete, "
              f"{r['mean_bits_correct']:.2f}/4 bits")
    print()

print("  Temporal sweep (7→8):")
for offset in SWEEP_OFFSETS:
    r = sweep_results[str(offset)]
    marker = " ← critical?" if abs(r["completion_rate"] - 0.5) < 0.15 else ""
    print(f"    t{offset:+3d}: {r['completion_rate']:.1%} complete, "
          f"{r['mean_bits_correct']:.2f}/4 bits{marker}")

print(f"\n  Figures: {FIG_DIR}/fig_ablation_*.png, fig_temporal_causal_map.png")
print(f"  Data:    {json_path}")
print()
print("=" * 72)
