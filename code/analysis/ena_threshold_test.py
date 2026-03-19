#!/usr/bin/env python3
"""
ENA Threshold Test — Excitable Network Attractor Analysis

Tests for excitable dynamics in the binary counting RSSM carry cascades.

Four experiments:
  1. Extended early-ablation sweep: switch to prior at offsets [-50, -40, ..., -3]
     to find when dynamics become "primed" for cascade completion.
  2. Hidden-state perturbation along transit direction: at a stable step (t-20),
     inject a perturbation alpha * d_hat along the count→count+1 transit direction.
     Find threshold alpha where cascade fires prematurely.
  3. Perpendicular control: same perturbation magnitude but in random orthogonal
     directions. Should NOT trigger cascades (directional selectivity).
  4. All-or-nothing statistics: check bimodality of outcomes (0/4 or 4/4 bits)
     across all perturbation magnitudes.

Key ENA signatures to look for:
  - Sharp threshold (sigmoidal completion curve)
  - All-or-nothing responses (bimodal: 0/4 or 4/4 bits correct)
  - Directional selectivity (transit direction only)
  - Mode B threshold ≠ Mode A threshold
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
    3: {"label": "3→4 (Mode A)", "bits_from": [1,1,0,0], "bits_to": [0,0,1,0], "depth": 2},
    7: {"label": "7→8 (Mode B)", "bits_from": [1,1,1,0], "bits_to": [0,0,0,1], "depth": 3},
    11: {"label": "11→12 (Mode A')", "bits_from": [1,1,0,1], "bits_to": [0,0,1,1], "depth": 2},
}

WINDOW_AFTER = 15  # steps to observe after perturbation


# ── RSSM with state save/restore ──────────────────────────────────────
class AblationRSSM:
    """RSSM with posterior/prior switching and state save/restore."""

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
        w = self.w
        x = np.sign(obs_raw) * np.log(np.abs(obs_raw) + 1)  # symlog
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

        if use_posterior:
            cat_post = np.concatenate([self.deter, embed])
            h_post = _silu(_ln(w["obs_out_w"] @ cat_post,
                                w["obs_out_norm_w"], w["obs_out_norm_b"]))
            post_logits = (w["obs_stat_w"] @ h_post + w["obs_stat_b"]).reshape(
                STOCH_DIM, STOCH_CLASSES)
            self.stoch = _argmax_one_hot(post_logits)
        else:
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


# ── Bit probes ────────────────────────────────────────────────────────
def train_bit_probes(battery_path):
    """Train per-bit logistic regression probes from battery data."""
    data = np.load(battery_path)
    H = data["h_t"]
    bits = data["bits"]
    probes = []
    for b in range(N_BITS):
        clf = LogisticRegression(max_iter=5000, C=1.0)
        clf.fit(H, bits[:, b])
        acc = clf.score(H, bits[:, b])
        probes.append(clf)
        print(f"  bit {b} ({BIT_SHORT[b]}): accuracy={acc:.4f}")
    return probes


def assess_cascade(h_window, probes, target_bits):
    """Assess cascade completion from hidden-state window."""
    if len(h_window) < 3:
        return {"complete": False, "n_correct": 0, "bit_preds": []}

    # Use last 3 steps, majority vote
    last_h = h_window[-3:]
    bit_preds = []
    for b in range(N_BITS):
        preds = [probes[b].predict(h.reshape(1, -1))[0] for h in last_h]
        bit_preds.append(int(np.median(preds)))

    n_correct = sum(1 for pred, tgt in zip(bit_preds, target_bits)
                    if pred == tgt)
    return {
        "complete": n_correct == N_BITS,
        "n_correct": n_correct,
        "bit_preds": bit_preds,
    }


# ── Replay with state save/restore ───────────────────────────────────
def replay_to_step(rssm, obs_seq, target_step):
    """Replay RSSM up to target_step, return hidden state trajectory."""
    rssm.reset()
    h_traj = []
    for t in range(min(target_step + 1, len(obs_seq))):
        h = rssm.step(obs_seq[t], action=0, use_posterior=True)
        h_traj.append(h)
    return h_traj


def continue_from_state(rssm, obs_seq, start_step, end_step, use_posterior=True):
    """Continue RSSM from current state, returning hidden states."""
    h_traj = []
    for t in range(start_step, min(end_step, len(obs_seq))):
        h = rssm.step(obs_seq[t], action=0, use_posterior=use_posterior)
        h_traj.append(h)
    return h_traj


t0 = time.time()

# ══════════════════════════════════════════════════════════════════════
# 1. Setup
# ══════════════════════════════════════════════════════════════════════

print("=" * 72)
print("ENA THRESHOLD TEST — EXCITABLE NETWORK ATTRACTOR ANALYSIS")
print("=" * 72)
print()

print("[1] Loading weights...")
w = load_weights()
rssm = AblationRSSM(w)
print(f"  obs_size={rssm.obs_size}, num_actions={rssm.num_actions}")
print()

print("[2] Training bit probes from battery data...")
bit_probes = train_bit_probes(BATTERY_PATH)
print()

print("[3] Collecting episodes...")
episodes = collect_raw_episodes(N_EPISODES, N_BLOBS, MAX_STEPS, ENV_SEED)
print()

# Find transition steps for each episode and transition
print("[4] Finding transition windows...")
trans_episodes = {}
for n_from in KEY_TRANSITIONS:
    ep_list = []
    for ep_idx, ep in enumerate(episodes):
        t = find_transition_step(ep["counts"], n_from)
        if t is not None:
            ep_list.append((ep_idx, t))
    trans_episodes[n_from] = ep_list
    print(f"  {KEY_TRANSITIONS[n_from]['label']}: {len(ep_list)} episodes")
print()


# ══════════════════════════════════════════════════════════════════════
# 2. Extended early-ablation sweep
# ══════════════════════════════════════════════════════════════════════
# The input ablation test showed 100% completion at offset -4.
# Here we push much earlier to find when completion drops.

print("=" * 72)
print("EXPERIMENT 1: EXTENDED EARLY-ABLATION SWEEP")
print("=" * 72)
print()

EARLY_OFFSETS = [-50, -40, -30, -25, -20, -15, -12, -10, -8, -6, -5, -4, -3, -2, -1, 0]

early_ablation_results = {}

for n_from in KEY_TRANSITIONS:
    label = KEY_TRANSITIONS[n_from]["label"]
    target_bits = KEY_TRANSITIONS[n_from]["bits_to"]
    ep_list = trans_episodes[n_from]
    print(f"  {label}:")

    trans_results = {}
    for offset in EARLY_OFFSETS:
        completions = []
        n_correct_list = []

        for ep_idx, trans_step in ep_list:
            ep = episodes[ep_idx]
            obs_seq = ep["obs"]

            abl_step = trans_step + offset
            abl_step = max(1, abl_step)  # can't ablate before step 1

            # Need enough post-transition steps
            end_step = min(len(obs_seq), trans_step + WINDOW_AFTER)

            # Replay with ablation
            rssm.reset()
            h_traj = []
            for t in range(end_step):
                use_post = (t < abl_step)
                h = rssm.step(obs_seq[t], action=0, use_posterior=use_post)
                h_traj.append(h)

            # Extract window around transition
            win_start = max(0, trans_step - 3)
            h_window = h_traj[win_start:end_step]
            assessment = assess_cascade(h_window, bit_probes, target_bits)
            completions.append(assessment["complete"])
            n_correct_list.append(assessment["n_correct"])

        rate = np.mean(completions)
        mean_c = np.mean(n_correct_list)
        print(f"    offset={offset:+4d}: completion={rate:.1%} "
              f"({sum(completions)}/{len(completions)}), "
              f"mean_bits={mean_c:.2f}/4")

        trans_results[str(offset)] = {
            "offset": offset,
            "completion_rate": float(rate),
            "completions": [int(c) for c in completions],
            "n_correct": [int(c) for c in n_correct_list],
            "mean_bits_correct": float(mean_c),
        }

    early_ablation_results[f"{n_from}_to_{n_from+1}"] = trans_results
    print()


# ══════════════════════════════════════════════════════════════════════
# 3. Compute transit directions for each transition
# ══════════════════════════════════════════════════════════════════════

print("=" * 72)
print("COMPUTING TRANSIT DIRECTIONS")
print("=" * 72)
print()

transit_directions = {}

for n_from in KEY_TRANSITIONS:
    label = KEY_TRANSITIONS[n_from]["label"]
    ep_list = trans_episodes[n_from]

    # Collect h states at (trans_step - 5) and (trans_step + 5)
    h_pre_all = []
    h_post_all = []

    for ep_idx, trans_step in ep_list:
        ep = episodes[ep_idx]
        obs_seq = ep["obs"]

        # Replay to get h states
        rssm.reset()
        h_traj = []
        end_step = min(len(obs_seq), trans_step + 10)
        for t in range(end_step):
            h = rssm.step(obs_seq[t], action=0, use_posterior=True)
            h_traj.append(h)

        # Pre-transition: average of h at [trans_step-7 : trans_step-3]
        pre_start = max(0, trans_step - 7)
        pre_end = max(1, trans_step - 3)
        h_pre = np.mean(h_traj[pre_start:pre_end], axis=0)
        h_pre_all.append(h_pre)

        # Post-transition: average of h at [trans_step+5 : trans_step+9]
        post_start = min(len(h_traj) - 1, trans_step + 5)
        post_end = min(len(h_traj), trans_step + 9)
        if post_end > post_start:
            h_post = np.mean(h_traj[post_start:post_end], axis=0)
            h_post_all.append(h_post)

    h_pre_mean = np.mean(h_pre_all, axis=0)
    h_post_mean = np.mean(h_post_all, axis=0)

    direction = h_post_mean - h_pre_mean
    magnitude = np.linalg.norm(direction)
    d_hat = direction / (magnitude + 1e-10)

    transit_directions[n_from] = {
        "d_hat": d_hat,
        "magnitude": float(magnitude),
        "h_pre_mean": h_pre_mean,
        "h_post_mean": h_post_mean,
    }

    print(f"  {label}: ||transit|| = {magnitude:.4f}")

print()


# ══════════════════════════════════════════════════════════════════════
# 4. Hidden-state perturbation along transit direction
# ══════════════════════════════════════════════════════════════════════

print("=" * 72)
print("EXPERIMENT 2: HIDDEN-STATE PERTURBATION (TRANSIT DIRECTION)")
print("=" * 72)
print()

# Perturbation magnitudes as fraction of full transit distance
ALPHA_VALUES = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45,
                0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0]

# Perturbation point: 20 steps before transition
PERTURB_OFFSET = -20

perturbation_results = {}

for n_from in KEY_TRANSITIONS:
    label = KEY_TRANSITIONS[n_from]["label"]
    target_bits = KEY_TRANSITIONS[n_from]["bits_to"]
    ep_list = trans_episodes[n_from]
    d_hat = transit_directions[n_from]["d_hat"]
    mag = transit_directions[n_from]["magnitude"]

    print(f"  {label} (perturb at t{PERTURB_OFFSET}):")

    trans_results = {}
    for alpha in ALPHA_VALUES:
        completions = []
        n_correct_list = []

        for ep_idx, trans_step in ep_list:
            ep = episodes[ep_idx]
            obs_seq = ep["obs"]

            perturb_step = max(5, trans_step + PERTURB_OFFSET)
            end_step = min(len(obs_seq), trans_step + WINDOW_AFTER)

            # Replay to perturbation point
            rssm.reset()
            for t in range(perturb_step):
                rssm.step(obs_seq[t], action=0, use_posterior=True)

            # Apply perturbation to deter state
            rssm.deter = rssm.deter + (alpha * mag * d_hat).astype(np.float32)

            # Continue with normal observations
            h_traj = []
            for t in range(perturb_step, end_step):
                h = rssm.step(obs_seq[t], action=0, use_posterior=True)
                h_traj.append(h)

            # Extract transition window
            win_start_idx = max(0, trans_step - perturb_step - 3)
            h_window = h_traj[win_start_idx:]
            assessment = assess_cascade(h_window, bit_probes, target_bits)
            completions.append(assessment["complete"])
            n_correct_list.append(assessment["n_correct"])

        rate = np.mean(completions)
        mean_c = np.mean(n_correct_list)
        all_or_nothing = sum(1 for c in n_correct_list if c in [0, 4]) / len(n_correct_list)

        if alpha in [0.0, 0.25, 0.5, 0.75, 1.0]:
            print(f"    α={alpha:.2f}: completion={rate:.1%} ({sum(completions)}/{len(completions)}), "
                  f"mean_bits={mean_c:.2f}/4, all-or-nothing={all_or_nothing:.1%}")

        trans_results[f"{alpha:.2f}"] = {
            "alpha": float(alpha),
            "completion_rate": float(rate),
            "completions": [int(c) for c in completions],
            "n_correct": [int(c) for c in n_correct_list],
            "mean_bits_correct": float(mean_c),
            "all_or_nothing_fraction": float(all_or_nothing),
        }

    perturbation_results[f"{n_from}_to_{n_from+1}"] = trans_results
    print()


# ══════════════════════════════════════════════════════════════════════
# 5. Perpendicular perturbation control
# ══════════════════════════════════════════════════════════════════════

print("=" * 72)
print("EXPERIMENT 3: PERPENDICULAR PERTURBATION CONTROL")
print("=" * 72)
print()

N_RANDOM_DIRS = 5  # 5 random perpendicular directions per transition
PERP_ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]

rng = np.random.RandomState(42)

perpendicular_results = {}

for n_from in KEY_TRANSITIONS:
    label = KEY_TRANSITIONS[n_from]["label"]
    target_bits = KEY_TRANSITIONS[n_from]["bits_to"]
    ep_list = trans_episodes[n_from]
    d_hat = transit_directions[n_from]["d_hat"]
    mag = transit_directions[n_from]["magnitude"]

    print(f"  {label}:")

    # Generate random orthogonal directions
    perp_dirs = []
    for _ in range(N_RANDOM_DIRS):
        v = rng.randn(len(d_hat)).astype(np.float32)
        # Gram-Schmidt: remove component along d_hat
        v = v - np.dot(v, d_hat) * d_hat
        v = v / (np.linalg.norm(v) + 1e-10)
        perp_dirs.append(v)

    trans_results = {}
    for alpha in PERP_ALPHAS:
        all_completions = []
        all_correct = []

        for dir_idx, p_hat in enumerate(perp_dirs):
            for ep_idx, trans_step in ep_list:
                ep = episodes[ep_idx]
                obs_seq = ep["obs"]

                perturb_step = max(5, trans_step + PERTURB_OFFSET)
                end_step = min(len(obs_seq), trans_step + WINDOW_AFTER)

                rssm.reset()
                for t in range(perturb_step):
                    rssm.step(obs_seq[t], action=0, use_posterior=True)

                # Perpendicular perturbation
                rssm.deter = rssm.deter + (alpha * mag * p_hat).astype(np.float32)

                h_traj = []
                for t in range(perturb_step, end_step):
                    h = rssm.step(obs_seq[t], action=0, use_posterior=True)
                    h_traj.append(h)

                win_start_idx = max(0, trans_step - perturb_step - 3)
                h_window = h_traj[win_start_idx:]
                assessment = assess_cascade(h_window, bit_probes, target_bits)
                all_completions.append(assessment["complete"])
                all_correct.append(assessment["n_correct"])

        rate = np.mean(all_completions)
        mean_c = np.mean(all_correct)
        print(f"    α={alpha:.2f}: completion={rate:.1%} "
              f"({sum(all_completions)}/{len(all_completions)}), "
              f"mean_bits={mean_c:.2f}/4")

        trans_results[f"{alpha:.2f}"] = {
            "alpha": float(alpha),
            "completion_rate": float(rate),
            "n_episodes_x_dirs": len(all_completions),
            "completions": [int(c) for c in all_completions],
            "n_correct": [int(c) for c in all_correct],
            "mean_bits_correct": float(mean_c),
        }

    perpendicular_results[f"{n_from}_to_{n_from+1}"] = trans_results
    print()


# ══════════════════════════════════════════════════════════════════════
# 6. Observation amplitude sweep
# ══════════════════════════════════════════════════════════════════════

print("=" * 72)
print("EXPERIMENT 4: OBSERVATION AMPLITUDE SWEEP")
print("=" * 72)
print()
print("  At transition step, blend: obs = α * obs_real + (1-α) * obs_pre")
print()

OBS_ALPHAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

obs_blend_results = {}

for n_from in KEY_TRANSITIONS:
    label = KEY_TRANSITIONS[n_from]["label"]
    target_bits = KEY_TRANSITIONS[n_from]["bits_to"]
    ep_list = trans_episodes[n_from]

    print(f"  {label}:")

    trans_results = {}
    for alpha in OBS_ALPHAS:
        completions = []
        n_correct_list = []

        for ep_idx, trans_step in ep_list:
            ep = episodes[ep_idx]
            obs_seq = ep["obs"]
            end_step = min(len(obs_seq), trans_step + WINDOW_AFTER)

            rssm.reset()
            h_traj = []
            for t in range(end_step):
                obs = obs_seq[t].copy()

                # At transition step, blend with pre-transition observation
                if t == trans_step:
                    obs_pre = obs_seq[trans_step - 1]
                    obs = alpha * obs_seq[t] + (1 - alpha) * obs_pre

                h = rssm.step(obs, action=0, use_posterior=True)
                h_traj.append(h)

            win_start = max(0, trans_step - 3)
            h_window = h_traj[win_start:end_step]
            assessment = assess_cascade(h_window, bit_probes, target_bits)
            completions.append(assessment["complete"])
            n_correct_list.append(assessment["n_correct"])

        rate = np.mean(completions)
        mean_c = np.mean(n_correct_list)
        all_or_nothing = sum(1 for c in n_correct_list if c in [0, 4]) / len(n_correct_list)

        print(f"    α={alpha:.1f}: completion={rate:.1%} ({sum(completions)}/{len(completions)}), "
              f"mean_bits={mean_c:.2f}/4, AoN={all_or_nothing:.1%}")

        trans_results[f"{alpha:.1f}"] = {
            "alpha": float(alpha),
            "completion_rate": float(rate),
            "completions": [int(c) for c in completions],
            "n_correct": [int(c) for c in n_correct_list],
            "mean_bits_correct": float(mean_c),
            "all_or_nothing_fraction": float(all_or_nothing),
        }

    obs_blend_results[f"{n_from}_to_{n_from+1}"] = trans_results
    print()


# ══════════════════════════════════════════════════════════════════════
# 7. Generate figures
# ══════════════════════════════════════════════════════════════════════

print("=" * 72)
print("GENERATING FIGURES")
print("=" * 72)
print()

FIG_DIR.mkdir(parents=True, exist_ok=True)

# ── Figure 1: Extended early-ablation sweep ───────────────────────────
fig, ax = plt.subplots(1, 1, figsize=(8, 4.5))

colors = {"3_to_4": "#1f77b4", "7_to_8": "#d62728", "11_to_12": "#9467bd"}
labels = {"3_to_4": "3→4 (Mode A, depth 2)",
          "7_to_8": "7→8 (Mode B, depth 3)",
          "11_to_12": "11→12 (Mode A', depth 2)"}

for key in early_ablation_results:
    offsets = sorted([int(k) for k in early_ablation_results[key].keys()])
    rates = [early_ablation_results[key][str(o)]["completion_rate"] * 100
             for o in offsets]
    ax.plot(offsets, rates, "o-", color=colors[key], linewidth=2,
            markersize=5, label=labels[key])

ax.axvline(0, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
ax.annotate("transition step", xy=(0, 50), fontsize=8, color="gray",
            rotation=90, va="center", ha="right")
ax.set_xlabel("Ablation offset (steps before/after transition)")
ax.set_ylabel("Cascade completion rate (%)")
ax.set_title("Extended Early-Ablation Sweep: When Does the Cascade Become Autonomous?")
ax.legend(fontsize=8)
ax.set_ylim(-5, 105)
ax.set_xlim(-55, 5)

fig.tight_layout()
fig.savefig(FIG_DIR / "fig_ena_early_ablation.png", dpi=300, bbox_inches="tight")
print(f"  Saved: fig_ena_early_ablation.png")
plt.close(fig)


# ── Figure 2: Hidden-state perturbation sigmoid ──────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

for col, n_from in enumerate(KEY_TRANSITIONS):
    ax = axes[col]
    key = f"{n_from}_to_{n_from+1}"
    label = KEY_TRANSITIONS[n_from]["label"]

    # Transit direction perturbation
    alphas_t = sorted([float(k) for k in perturbation_results[key].keys()])
    rates_t = [perturbation_results[key][f"{a:.2f}"]["completion_rate"] * 100
               for a in alphas_t]
    aon_t = [perturbation_results[key][f"{a:.2f}"]["all_or_nothing_fraction"] * 100
             for a in alphas_t]

    ax.plot(alphas_t, rates_t, "o-", color="#d62728", linewidth=2,
            markersize=5, label="Transit direction")

    # Perpendicular (only at matching alphas)
    alphas_p = sorted([float(k) for k in perpendicular_results[key].keys()])
    rates_p = [perpendicular_results[key][f"{a:.2f}"]["completion_rate"] * 100
               for a in alphas_p]
    ax.plot(alphas_p, rates_p, "s--", color="#2ca02c", linewidth=2,
            markersize=5, label="Perpendicular (5 dirs)")

    ax.set_xlabel("Perturbation magnitude (α × ||transit||)")
    ax.set_ylabel("Cascade completion (%)")
    ax.set_title(label, fontweight="bold")
    ax.set_ylim(-5, 105)
    ax.axhline(50, color="gray", linestyle=":", linewidth=0.5, alpha=0.5)
    ax.legend(fontsize=7)

fig.suptitle("Hidden-State Perturbation: Transit vs. Perpendicular", fontsize=12, y=1.02)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig_ena_perturbation.png", dpi=300, bbox_inches="tight")
print(f"  Saved: fig_ena_perturbation.png")
plt.close(fig)


# ── Figure 3: Observation amplitude sweep ─────────────────────────────
fig, ax = plt.subplots(1, 1, figsize=(8, 4.5))

for key in obs_blend_results:
    alphas = sorted([float(k) for k in obs_blend_results[key].keys()])
    rates = [obs_blend_results[key][f"{a:.1f}"]["completion_rate"] * 100
             for a in alphas]
    ax.plot(alphas, rates, "o-", color=colors[key], linewidth=2,
            markersize=5, label=labels[key])

ax.set_xlabel("Observation blend α (0 = pre-transition obs, 1 = real transition obs)")
ax.set_ylabel("Cascade completion rate (%)")
ax.set_title("Observation Amplitude Sweep at Transition Step")
ax.legend(fontsize=8)
ax.set_ylim(-5, 105)
ax.axhline(50, color="gray", linestyle=":", linewidth=0.5, alpha=0.5)

fig.tight_layout()
fig.savefig(FIG_DIR / "fig_ena_obs_amplitude.png", dpi=300, bbox_inches="tight")
print(f"  Saved: fig_ena_obs_amplitude.png")
plt.close(fig)


# ── Figure 4: All-or-nothing histogram ───────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

for col, n_from in enumerate(KEY_TRANSITIONS):
    ax = axes[col]
    key = f"{n_from}_to_{n_from+1}"
    label = KEY_TRANSITIONS[n_from]["label"]

    # Collect all n_correct values across perturbation alphas
    all_nc = []
    for alpha_key in perturbation_results[key]:
        nc = perturbation_results[key][alpha_key]["n_correct"]
        all_nc.extend(nc)

    bins = [-0.5, 0.5, 1.5, 2.5, 3.5, 4.5]
    counts_hist, _ = np.histogram(all_nc, bins=bins)
    total = sum(counts_hist)
    fracs = counts_hist / total * 100

    bar_colors = ["#e74c3c" if i in [1,2,3] else "#2ca02c" for i in range(5)]
    ax.bar(range(5), fracs, color=bar_colors, alpha=0.8, edgecolor="black",
           linewidth=0.5)
    ax.set_xlabel("Bits correct (of 4)")
    ax.set_ylabel("Frequency (%)")
    ax.set_title(label, fontweight="bold")
    ax.set_xticks(range(5))

    # Annotate all-or-nothing fraction
    aon = (counts_hist[0] + counts_hist[4]) / total * 100
    ax.text(0.95, 0.95, f"All-or-nothing: {aon:.0f}%",
            transform=ax.transAxes, fontsize=8, ha="right", va="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow",
                      edgecolor="gray", alpha=0.8))

fig.suptitle("All-or-Nothing Response Distribution (Hidden-State Perturbation)",
             fontsize=12, y=1.02)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig_ena_all_or_nothing.png", dpi=300, bbox_inches="tight")
print(f"  Saved: fig_ena_all_or_nothing.png")
plt.close(fig)


# ══════════════════════════════════════════════════════════════════════
# 8. Save JSON results
# ══════════════════════════════════════════════════════════════════════

print("\nSaving JSON results...")

# Convert transit directions to serializable form
transit_info = {}
for n_from in transit_directions:
    transit_info[f"{n_from}_to_{n_from+1}"] = {
        "magnitude": transit_directions[n_from]["magnitude"],
    }

output = {
    "description": "ENA threshold test — excitable network attractor analysis",
    "n_episodes": N_EPISODES,
    "perturb_offset": PERTURB_OFFSET,
    "transit_magnitudes": transit_info,
    "early_ablation_sweep": early_ablation_results,
    "h_state_perturbation_transit": perturbation_results,
    "h_state_perturbation_perpendicular": perpendicular_results,
    "observation_amplitude_sweep": obs_blend_results,
}

OUT_DIR.mkdir(parents=True, exist_ok=True)
json_path = OUT_DIR / "ena_threshold.json"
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

print("  1. Extended early-ablation:")
for key in early_ablation_results:
    label = labels[key]
    # Find earliest offset with <100% completion
    offsets_sorted = sorted([int(k) for k in early_ablation_results[key].keys()])
    threshold = "all 100%"
    for o in offsets_sorted:
        rate = early_ablation_results[key][str(o)]["completion_rate"]
        if rate < 1.0:
            threshold = f"drops at offset={o} ({rate:.0%})"
            break
    print(f"    {label}: {threshold}")

print()
print("  2. Transit-direction perturbation:")
for key in perturbation_results:
    label = labels[key]
    # Find threshold alpha
    alphas = sorted([float(k) for k in perturbation_results[key].keys()])
    threshold = "no threshold found"
    for a in alphas:
        rate = perturbation_results[key][f"{a:.2f}"]["completion_rate"]
        if rate > 0.5 and a > 0:
            threshold = f"threshold α ≈ {a:.2f}"
            break
    baseline_rate = perturbation_results[key]["0.00"]["completion_rate"]
    print(f"    {label}: baseline={baseline_rate:.0%}, {threshold}")

print()
print("  3. Perpendicular perturbation control:")
for key in perpendicular_results:
    label = labels[key]
    max_alpha = max([float(k) for k in perpendicular_results[key].keys()])
    max_rate = perpendicular_results[key][f"{max_alpha:.2f}"]["completion_rate"]
    print(f"    {label}: at α={max_alpha:.1f}, completion={max_rate:.0%}")

print()
print("  4. Observation amplitude sweep:")
for key in obs_blend_results:
    label = labels[key]
    alpha_0_rate = obs_blend_results[key]["0.0"]["completion_rate"]
    alpha_1_rate = obs_blend_results[key]["1.0"]["completion_rate"]
    print(f"    {label}: α=0.0→{alpha_0_rate:.0%}, α=1.0→{alpha_1_rate:.0%}")

print()
print(f"  Figures: {FIG_DIR}/fig_ena_*.png")
print(f"  Data:    {json_path}")
print()
print("=" * 72)
