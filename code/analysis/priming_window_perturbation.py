#!/usr/bin/env python3
"""
Task 6b: Priming Window Perturbation — Finding the Real ENA Threshold

Task 6 found 100% cascade completion across ALL perturbation conditions at the
transition step. This confirms the cascade is already locked in by t=0.
Combined with Task K's priming window (60% at t-50, 100% at t-15), we know the
commitment happens during t-50 to t-15, not at the transition itself.

This experiment perturbs during the PRIMING WINDOW to find the actual ENA
commitment boundary.

Experiments:
  1. Along-transit perturbation during priming window
  2. Perpendicular perturbation control
  3. Anti-cascade observation injection
  4. Fine-grained dose-response at critical offset

Output: priming_perturbation.json + figures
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

# ── Constants ─────────────────────────────────────────────────────────
STOCH_FLAT = STOCH_DIM * STOCH_CLASSES
LN_EPS = 1e-3
GRU_UPDATE_BIAS = -1.0
N_BITS = 4
BIT_SHORT = ["1s", "2s", "4s", "8s"]

WEIGHTS_DIR = Path(__file__).parent.parent / "artifacts" / "checkpoints" / "binary_baseline_s0" / "exported"
BATTERY_PATH = Path(__file__).parent.parent / "artifacts" / "battery" / "binary_baseline_s0" / "battery.npz"
OUT_DIR = Path(__file__).parent.parent / "artifacts" / "binary_successor"

N_EPISODES = 20
N_BLOBS = 15
MAX_STEPS = 1000
ENV_SEED = 0

# Focus on 3→4 (Mode A) primarily, 7→8 (Mode B) if time permits
KEY_TRANSITIONS = {
    3: {"label": "3->4 (Mode A)", "bits_from": [1,1,0,0], "bits_to": [0,0,1,0], "depth": 2},
    7: {"label": "7->8 (Mode B)", "bits_from": [1,1,1,0], "bits_to": [0,0,0,1], "depth": 3},
}

WINDOW_AFTER = 15

# Experiment 1 & 2: offsets spanning the priming window
PRIMING_OFFSETS = [-40, -35, -30, -25, -20, -18, -16, -15, -14, -12, -10]

# Experiment 1: along-transit alphas (positive = pro-cascade, negative = anti-cascade)
ALONG_ALPHAS = [-1.0, -0.7, -0.5, -0.3, -0.1, 0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]

# Experiment 2: perpendicular — same magnitudes, 5 random directions
PERP_MAGNITUDES = [0.3, 0.5, 0.7, 1.0]
N_PERP_DIRS = 5

# Experiment 3: observation injection
INJECT_OFFSETS = [-40, -35, -30, -25, -20, -15]
INJECT_DURATIONS = [5, 10, 15, 20]

# Experiment 4: fine-grained dose-response (offset determined after exp 1)
DOSE_ALPHAS = [-2.0, -1.5, -1.0, -0.8, -0.6, -0.4, -0.2, -0.1,
               0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0]


# ── RSSM ──────────────────────────────────────────────────────────────
class PrimingRSSM:
    """RSSM with support for hidden-state perturbation and observation injection."""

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

    def _encode(self, obs_raw):
        """Encode observation to embedding."""
        w = self.w
        x = np.sign(obs_raw) * np.log(np.abs(obs_raw) + 1)
        h = _silu(_ln(w["enc_linear0_w"] @ x, w["enc_norm0_w"], w["enc_norm0_b"]))
        h = _silu(_ln(w["enc_linear1_w"] @ h, w["enc_norm1_w"], w["enc_norm1_b"]))
        embed = _silu(_ln(w["enc_linear2_w"] @ h, w["enc_norm2_w"], w["enc_norm2_b"]))
        return embed

    def step(self, obs_raw, action=0, use_posterior=True, h_perturbation=None):
        """
        One RSSM step. Optionally perturb h_t AFTER the GRU update but BEFORE
        the posterior/prior computation.

        h_perturbation: if not None, added to self.deter after GRU update.
        """
        w = self.w
        embed = self._encode(obs_raw)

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

        # Apply perturbation to hidden state
        if h_perturbation is not None:
            self.deter = (self.deter + h_perturbation).astype(np.float32)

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
    for b in range(N_BITS):
        clf = LogisticRegression(max_iter=5000, C=1.0)
        clf.fit(H, bits[:, b])
        acc = clf.score(H, bits[:, b])
        probes.append(clf)
        print(f"  bit {b} ({BIT_SHORT[b]}): accuracy={acc:.4f}")
    return probes


def assess_cascade(h_window, probes, target_bits):
    """Assess cascade completion from last 3 h vectors in window."""
    if len(h_window) < 3:
        return {"complete": False, "n_correct": 0, "bit_preds": []}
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


def compute_centroids(episodes, rssm, n_from):
    """Compute count-conditional centroids by replaying episodes."""
    h_by_count = {n_from: [], n_from + 1: []}
    for ep in episodes:
        rssm.reset()
        for t in range(len(ep["obs"])):
            h = rssm.step(ep["obs"][t], action=0, use_posterior=True)
            c = ep["counts"][t]
            if c in h_by_count:
                h_by_count[c].append(h.copy())
    centroids = {}
    for c, hs in h_by_count.items():
        if len(hs) > 0:
            centroids[c] = np.mean(hs, axis=0)
    return centroids


def run_perturbed_replay(rssm, ep, trans_step, bit_probes, target_bits,
                         perturbation_step=None, h_perturbation=None,
                         obs_injection=None, inject_start=None, inject_end=None):
    """
    Replay an episode through the RSSM with optional perturbation.

    perturbation_step: step at which to apply h_perturbation
    h_perturbation: vector to add to h_t at perturbation_step
    obs_injection: if not None, (obs_array, start, end) — replace obs in range
    inject_start/inject_end: step range for observation injection
    """
    obs_seq = ep["obs"]
    end_step = min(len(obs_seq), trans_step + WINDOW_AFTER)

    rssm.reset()
    h_traj = []
    for t in range(end_step):
        obs = obs_seq[t].copy()

        # Observation injection: replace obs with injected obs in range
        if obs_injection is not None and inject_start is not None:
            if inject_start <= t < inject_end:
                obs = obs_injection.copy()

        # Hidden state perturbation at specific step
        perturb = None
        if h_perturbation is not None and t == perturbation_step:
            perturb = h_perturbation

        h = rssm.step(obs, action=0, use_posterior=True, h_perturbation=perturb)
        h_traj.append(h)

    win_start = max(0, trans_step - 3)
    h_window = h_traj[win_start:end_step]
    return assess_cascade(h_window, bit_probes, target_bits)


# ══════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════

t_start = time.time()

print("=" * 72)
print("TASK 6b: PRIMING WINDOW PERTURBATION")
print("=" * 72)
print()

# ── Setup ──────────────────────────────────────────────────────────
print("[1] Loading weights...")
weights = load_weights()
rssm = PrimingRSSM(weights)
print(f"  obs_size={rssm.obs_size}, num_actions={rssm.num_actions}")
print()

print("[2] Training bit probes from battery data...")
bit_probes = train_bit_probes(BATTERY_PATH)
print()

print("[3] Collecting episodes...")
episodes = collect_raw_episodes(N_EPISODES, N_BLOBS, MAX_STEPS, ENV_SEED)
print()

print("[4] Finding transition windows...")
trans_episodes = {}
for n_from in KEY_TRANSITIONS:
    label = KEY_TRANSITIONS[n_from]["label"]
    ep_list = []
    for ep_idx, ep in enumerate(episodes):
        step = find_transition_step(ep["counts"], n_from)
        if step is not None:
            # Ensure enough room before transition for priming offsets
            if step >= 50:  # need at least 50 steps before transition
                ep_list.append((ep_idx, step))
    trans_episodes[n_from] = ep_list
    print(f"  {label}: {len(ep_list)} episodes (with >=50 pre-transition steps)")
print()

# ── Compute transit directions ─────────────────────────────────────
print("[5] Computing centroids and transit directions...")
transit_dirs = {}
transit_norms = {}
for n_from in KEY_TRANSITIONS:
    label = KEY_TRANSITIONS[n_from]["label"]
    centroids = compute_centroids(episodes, rssm, n_from)
    d = centroids[n_from + 1] - centroids[n_from]
    norm = np.linalg.norm(d)
    d_hat = d / norm
    transit_dirs[n_from] = d_hat
    transit_norms[n_from] = float(norm)
    print(f"  {label}: ||transit|| = {norm:.4f}")
print()

all_results = {}

# ══════════════════════════════════════════════════════════════════════
# EXPERIMENT 1: ALONG-TRANSIT PERTURBATION DURING PRIMING WINDOW
# ══════════════════════════════════════════════════════════════════════

print("=" * 72)
print("EXPERIMENT 1: ALONG-TRANSIT PERTURBATION DURING PRIMING WINDOW")
print("=" * 72)
print()
print("  Perturb h_t = h_t + alpha * ||transit|| * d_hat")
print("  Positive alpha = pro-cascade, negative = anti-cascade")
print()

exp1_results = {}

for n_from in KEY_TRANSITIONS:
    label = KEY_TRANSITIONS[n_from]["label"]
    target_bits = KEY_TRANSITIONS[n_from]["bits_to"]
    ep_list = trans_episodes[n_from]
    d_hat = transit_dirs[n_from]
    t_norm = transit_norms[n_from]

    print(f"  {label}:")
    trans_data = {}

    for offset in PRIMING_OFFSETS:
        offset_data = {}
        for alpha in ALONG_ALPHAS:
            perturbation = alpha * t_norm * d_hat

            completions = []
            n_correct_list = []
            for ep_idx, trans_step in ep_list:
                perturb_step = trans_step + offset
                if perturb_step < 0:
                    continue
                ep = episodes[ep_idx]
                result = run_perturbed_replay(
                    rssm, ep, trans_step, bit_probes, target_bits,
                    perturbation_step=perturb_step,
                    h_perturbation=perturbation)
                completions.append(result["complete"])
                n_correct_list.append(result["n_correct"])

            if len(completions) == 0:
                continue
            rate = float(np.mean(completions))
            mean_c = float(np.mean(n_correct_list))
            offset_data[f"{alpha:.1f}"] = {
                "alpha": float(alpha),
                "completion_rate": rate,
                "mean_bits_correct": mean_c,
                "n_episodes": len(completions),
            }

        # Print summary for this offset
        rates = {a: d["completion_rate"] for a, d in offset_data.items()}
        anti = rates.get("-1.0", -1)
        zero = rates.get("0.0", -1)
        pro = rates.get("1.0", -1)
        print(f"    offset={offset:+3d}: anti(-1.0)={anti:.0%}  "
              f"baseline(0.0)={zero:.0%}  pro(+1.0)={pro:.0%}")

        trans_data[str(offset)] = offset_data

    exp1_results[f"{n_from}_to_{n_from+1}"] = trans_data
    print()

all_results["exp1_along_transit"] = exp1_results

# Save intermediate
elapsed = time.time() - t_start
print(f"  [Exp 1 complete — {elapsed:.0f}s ({elapsed/60:.1f} min)]")
print()

# ══════════════════════════════════════════════════════════════════════
# EXPERIMENT 2: PERPENDICULAR PERTURBATION CONTROL
# ══════════════════════════════════════════════════════════════════════

print("=" * 72)
print("EXPERIMENT 2: PERPENDICULAR PERTURBATION CONTROL")
print("=" * 72)
print()
print("  Same offsets, same magnitudes, 5 random orthogonal directions")
print()

exp2_results = {}
rng = np.random.RandomState(42)

for n_from in KEY_TRANSITIONS:
    label = KEY_TRANSITIONS[n_from]["label"]
    target_bits = KEY_TRANSITIONS[n_from]["bits_to"]
    ep_list = trans_episodes[n_from]
    d_hat = transit_dirs[n_from]
    t_norm = transit_norms[n_from]

    # Generate perpendicular directions
    perp_dirs = []
    for _ in range(N_PERP_DIRS):
        v = rng.randn(DETER_DIM).astype(np.float32)
        v = v - np.dot(v, d_hat) * d_hat  # project out transit component
        v = v / np.linalg.norm(v)
        perp_dirs.append(v)

    print(f"  {label}:")
    trans_data = {}

    for offset in PRIMING_OFFSETS:
        offset_data = {}
        for mag in PERP_MAGNITUDES:
            all_completions = []
            all_correct = []

            for d_idx, p_dir in enumerate(perp_dirs):
                perturbation = mag * t_norm * p_dir
                for ep_idx, trans_step in ep_list:
                    perturb_step = trans_step + offset
                    if perturb_step < 0:
                        continue
                    ep = episodes[ep_idx]
                    result = run_perturbed_replay(
                        rssm, ep, trans_step, bit_probes, target_bits,
                        perturbation_step=perturb_step,
                        h_perturbation=perturbation)
                    all_completions.append(result["complete"])
                    all_correct.append(result["n_correct"])

            if len(all_completions) == 0:
                continue
            rate = float(np.mean(all_completions))
            mean_c = float(np.mean(all_correct))
            offset_data[f"{mag:.1f}"] = {
                "magnitude": float(mag),
                "completion_rate": rate,
                "mean_bits_correct": mean_c,
                "n_trials": len(all_completions),
            }

        rates = {m: d["completion_rate"] for m, d in offset_data.items()}
        summary = "  ".join(f"|{m}|={r:.0%}" for m, r in sorted(rates.items()))
        print(f"    offset={offset:+3d}: {summary}")

        trans_data[str(offset)] = offset_data

    exp2_results[f"{n_from}_to_{n_from+1}"] = trans_data
    print()

all_results["exp2_perpendicular"] = exp2_results

elapsed = time.time() - t_start
print(f"  [Exp 2 complete — {elapsed:.0f}s ({elapsed/60:.1f} min)]")
print()

# ══════════════════════════════════════════════════════════════════════
# EXPERIMENT 3: ANTI-CASCADE OBSERVATION INJECTION
# ══════════════════════════════════════════════════════════════════════

print("=" * 72)
print("EXPERIMENT 3: ANTI-CASCADE OBSERVATION INJECTION")
print("=" * 72)
print()
print("  Inject 'stable count N' observation during priming window")
print("  Tests: is anticipatory preparation observation-driven or autonomous?")
print()

exp3_results = {}

for n_from in KEY_TRANSITIONS:
    label = KEY_TRANSITIONS[n_from]["label"]
    target_bits = KEY_TRANSITIONS[n_from]["bits_to"]
    ep_list = trans_episodes[n_from]

    # Use average pre-transition observation as "stable" injection
    # (average obs from count=n_from steps, well before transition)
    stable_obs_list = []
    for ep_idx, trans_step in ep_list:
        ep = episodes[ep_idx]
        # Use obs from 60-50 steps before transition (far from priming window)
        for t in range(max(0, trans_step - 60), max(0, trans_step - 50)):
            if ep["counts"][t] == n_from:
                stable_obs_list.append(ep["obs"][t])
    if len(stable_obs_list) > 0:
        stable_obs = np.mean(stable_obs_list, axis=0).astype(np.float32)
    else:
        # Fallback: use obs from 30 steps before
        stable_obs_list2 = []
        for ep_idx, trans_step in ep_list:
            ep = episodes[ep_idx]
            t = max(0, trans_step - 30)
            stable_obs_list2.append(ep["obs"][t])
        stable_obs = np.mean(stable_obs_list2, axis=0).astype(np.float32)

    print(f"  {label} (injecting avg stable count-{n_from} observation):")
    trans_data = {}

    for offset in INJECT_OFFSETS:
        offset_data = {}
        for duration in INJECT_DURATIONS:
            completions = []
            n_correct_list = []

            for ep_idx, trans_step in ep_list:
                ep = episodes[ep_idx]
                inject_start = trans_step + offset
                inject_end = inject_start + duration
                if inject_start < 0:
                    continue

                result = run_perturbed_replay(
                    rssm, ep, trans_step, bit_probes, target_bits,
                    obs_injection=stable_obs,
                    inject_start=inject_start,
                    inject_end=inject_end)
                completions.append(result["complete"])
                n_correct_list.append(result["n_correct"])

            if len(completions) == 0:
                continue
            rate = float(np.mean(completions))
            mean_c = float(np.mean(n_correct_list))
            offset_data[f"dur_{duration}"] = {
                "duration": duration,
                "completion_rate": rate,
                "mean_bits_correct": mean_c,
                "n_episodes": len(completions),
            }

        rates = {d: v["completion_rate"] for d, v in offset_data.items()}
        summary = "  ".join(f"d={d.split('_')[1]}:{r:.0%}" for d, r in sorted(rates.items()))
        print(f"    offset={offset:+3d}: {summary}")

        trans_data[str(offset)] = offset_data

    exp3_results[f"{n_from}_to_{n_from+1}"] = trans_data
    print()

all_results["exp3_observation_injection"] = exp3_results

elapsed = time.time() - t_start
print(f"  [Exp 3 complete — {elapsed:.0f}s ({elapsed/60:.1f} min)]")
print()

# ══════════════════════════════════════════════════════════════════════
# EXPERIMENT 4: DOSE-RESPONSE AT CRITICAL OFFSET
# ══════════════════════════════════════════════════════════════════════

print("=" * 72)
print("EXPERIMENT 4: DOSE-RESPONSE AT CRITICAL OFFSET")
print("=" * 72)
print()

# Determine critical offset from experiment 1
# Find earliest offset where anti-cascade perturbation reduces completion
exp4_results = {}

for n_from in KEY_TRANSITIONS:
    label = KEY_TRANSITIONS[n_from]["label"]
    target_bits = KEY_TRANSITIONS[n_from]["bits_to"]
    ep_list = trans_episodes[n_from]
    d_hat = transit_dirs[n_from]
    t_norm = transit_norms[n_from]

    key = f"{n_from}_to_{n_from+1}"
    exp1_data = exp1_results.get(key, {})

    # Find critical offset: last offset where alpha=-1.0 completion < 100%
    critical_offset = PRIMING_OFFSETS[0]  # default to earliest
    for offset in sorted(PRIMING_OFFSETS):
        offset_str = str(offset)
        if offset_str in exp1_data:
            anti_data = exp1_data[offset_str].get("-1.0", {})
            rate = anti_data.get("completion_rate", 1.0)
            if rate < 1.0:
                critical_offset = offset

    # If no offset showed < 100%, use t-25 (middle of priming window)
    if critical_offset == PRIMING_OFFSETS[0]:
        # Check if the earliest actually showed < 100%
        earliest_str = str(PRIMING_OFFSETS[0])
        if earliest_str in exp1_data:
            anti_data = exp1_data[earliest_str].get("-1.0", {})
            if anti_data.get("completion_rate", 1.0) >= 1.0:
                critical_offset = -25  # fallback
                print(f"  {label}: No offset showed <100% with anti-cascade. "
                      f"Using t-25 as fallback.")

    print(f"  {label}: critical_offset = {critical_offset}")
    print(f"    Fine-grained dose-response at offset={critical_offset}:")

    offset_data = {}
    for alpha in DOSE_ALPHAS:
        perturbation = alpha * t_norm * d_hat

        completions = []
        n_correct_list = []
        for ep_idx, trans_step in ep_list:
            perturb_step = trans_step + critical_offset
            if perturb_step < 0:
                continue
            ep = episodes[ep_idx]
            result = run_perturbed_replay(
                rssm, ep, trans_step, bit_probes, target_bits,
                perturbation_step=perturb_step,
                h_perturbation=perturbation)
            completions.append(result["complete"])
            n_correct_list.append(result["n_correct"])

        if len(completions) == 0:
            continue
        rate = float(np.mean(completions))
        mean_c = float(np.mean(n_correct_list))
        offset_data[f"{alpha:.1f}"] = {
            "alpha": float(alpha),
            "completion_rate": rate,
            "mean_bits_correct": mean_c,
            "n_episodes": len(completions),
        }
        print(f"      alpha={alpha:+5.1f}: completion={rate:.0%} "
              f"({sum(completions)}/{len(completions)}), "
              f"mean_bits={mean_c:.2f}/4")

    exp4_results[key] = {
        "critical_offset": critical_offset,
        "dose_response": offset_data,
    }
    print()

all_results["exp4_dose_response"] = exp4_results

# ══════════════════════════════════════════════════════════════════════
# SUMMARY
# ══════════════════════════════════════════════════════════════════════

elapsed = time.time() - t_start
print("=" * 72)
print("SUMMARY")
print("=" * 72)
print()

for n_from in KEY_TRANSITIONS:
    label = KEY_TRANSITIONS[n_from]["label"]
    key = f"{n_from}_to_{n_from+1}"
    print(f"  {label}:")

    # Exp 1 summary: find commitment boundary
    exp1_data = exp1_results.get(key, {})
    boundary = "not found"
    for offset in sorted(PRIMING_OFFSETS, reverse=True):  # from latest to earliest
        offset_str = str(offset)
        if offset_str in exp1_data:
            anti = exp1_data[offset_str].get("-1.0", {}).get("completion_rate", 1.0)
            if anti < 1.0:
                boundary = f"t{offset}"
                break
    print(f"    Commitment boundary (anti-cascade effective): {boundary}")

    # Exp 2 summary: directional selectivity
    exp2_data = exp2_results.get(key, {})
    perp_affected = False
    for offset in PRIMING_OFFSETS:
        offset_str = str(offset)
        if offset_str in exp2_data:
            for mag, data in exp2_data[offset_str].items():
                if data["completion_rate"] < 1.0:
                    perp_affected = True
    print(f"    Perpendicular perturbation affects cascade: {perp_affected}")

    # Exp 3 summary: autonomous vs observation-driven
    exp3_data = exp3_results.get(key, {})
    injection_prevents = False
    for offset in INJECT_OFFSETS:
        offset_str = str(offset)
        if offset_str in exp3_data:
            for dur, data in exp3_data[offset_str].items():
                if data["completion_rate"] < 1.0:
                    injection_prevents = True
    print(f"    Observation injection prevents commitment: {injection_prevents}")

    # Exp 4 summary
    exp4_data = exp4_results.get(key, {})
    if key in exp4_data:
        crit = exp4_data[key].get("critical_offset", "N/A")
        dose = exp4_data[key].get("dose_response", {})
        anti_rates = [d["completion_rate"] for a, d in dose.items()
                      if float(a) < 0]
        pro_rates = [d["completion_rate"] for a, d in dose.items()
                      if float(a) > 0]
        if anti_rates:
            print(f"    Dose-response at t{crit}: "
                  f"anti range [{min(anti_rates):.0%}-{max(anti_rates):.0%}], "
                  f"pro range [{min(pro_rates):.0%}-{max(pro_rates):.0%}]")

    print()

# ── Save ───────────────────────────────────────────────────────────

results = {
    "experiment": "priming_window_perturbation",
    "transitions": {str(k): v["label"] for k, v in KEY_TRANSITIONS.items()},
    "transit_norms": {str(k): v for k, v in transit_norms.items()},
    "priming_offsets": PRIMING_OFFSETS,
    "along_alphas": ALONG_ALPHAS,
    "perp_magnitudes": PERP_MAGNITUDES,
    "n_perp_dirs": N_PERP_DIRS,
    "inject_offsets": INJECT_OFFSETS,
    "inject_durations": INJECT_DURATIONS,
    "dose_alphas": DOSE_ALPHAS,
    "n_episodes": N_EPISODES,
    "results": all_results,
    "runtime_seconds": elapsed,
}

out_path = OUT_DIR / "priming_perturbation.json"
OUT_DIR.mkdir(parents=True, exist_ok=True)
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)
print(f"Saved: {out_path}")
print()
print("=" * 72)
print(f"COMPLETE — Runtime: {elapsed:.0f}s ({elapsed/60:.1f} min)")
print("=" * 72)
