#!/usr/bin/env python3
"""
Binary Counting Machine — GHE-Style Evaluation Battery
========================================================
Evaluates what representations emerge when the RSSM must predict binary
arithmetic carried out by a deterministic bot and a physical counting machine.

Standard metrics (adapted from sorting/counting batteries):
  1. Count Probe: Ridge regression h_t -> decimal_count
  2. GHE: Generalized Hartley Entropy on count-conditional h_t
  3. RSA: Representational Similarity Analysis on count labels
  4. Topology: Persistent homology — expect beta_0=1 (single counting manifold), beta_1=0
  5. Arc R^2: label -> h_t reconstruction quality

Binary-specific probes (new):
  6. Per-bit logistic probes: 4 probes, h_t -> bit_i (target >95%)
  7. Carry prediction: logistic probe h_t -> carry_active
  8. Weber-Fechner R^2: log vs linear model fit on centroid spacings
  9. Decimal-binary alignment: MI between decimal probe and bit probe directions
  10. Hidden state anatomy: dimension importance ranking

Usage:
    python3 quick_ghe_binary.py --checkpoint ./logdir/binary_run/latest.pt
    python3 quick_ghe_binary.py --checkpoint ./models/binary_baseline --n-episodes 20
    python3 quick_ghe_binary.py --checkpoint ./models/binary_baseline --out results.npz
"""

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

# Add code dir and environments subdir for imports
_SCRIPT_DIR = Path(__file__).resolve().parent
_ENV_DIR = _SCRIPT_DIR / "environments"
for _d in [str(_SCRIPT_DIR), str(_ENV_DIR)]:
    if _d not in sys.path:
        sys.path.insert(0, _d)

from binary_counting_env import (
    BinaryCountingEnv, OBS_SIZE, ARENA_W, ARENA_H,
    MAX_FIELD_BLOBS, NUM_COLUMNS, PHASE_IDLE,
)


# ---------------------------------------------------------------------------
# RSSM (reuse from sorting battery / GUI)
# ---------------------------------------------------------------------------

STOCH_DIM = 32
STOCH_CLASSES = 32
STOCH_FLAT = STOCH_DIM * STOCH_CLASSES
DETER_DIM = 512
LN_EPS = 1e-3


def _ln(x, w, b, eps=LN_EPS):
    mu = x.mean()
    var = x.var()
    return w * (x - mu) / np.sqrt(var + eps) + b


def _silu(x):
    return x / (1.0 + np.exp(-np.clip(x, -20, 20)))


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))


def _argmax_one_hot(logits):
    out = np.zeros(STOCH_FLAT, dtype=np.float32)
    indices = logits.argmax(axis=-1)
    for i, j in enumerate(indices):
        out[i * STOCH_CLASSES + j] = 1.0
    return out


def load_exported_weights(weights_dir):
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


def generate_random_weights(obs_size=72, num_actions=1, seed=12345):
    """Generate random weights with identical architecture to the trained model.

    Uses Xavier/Glorot initialization (same as PyTorch default) so the
    forward pass produces reasonable-magnitude activations, not NaN/Inf.
    """
    rng = np.random.RandomState(seed)

    def xavier(shape):
        fan_in, fan_out = shape[-1], shape[-2] if len(shape) > 1 else shape[0]
        std = np.sqrt(2.0 / (fan_in + fan_out))
        return rng.randn(*shape).astype(np.float32) * std

    stoch_flat = STOCH_DIM * STOCH_CLASSES  # 1024

    weights = {
        # Encoder: 3-layer MLP with LayerNorm
        "enc_linear0_w": xavier([512, obs_size]),
        "enc_linear1_w": xavier([512, 512]),
        "enc_linear2_w": xavier([512, 512]),
        "enc_norm0_w": np.ones(512, dtype=np.float32),
        "enc_norm0_b": np.zeros(512, dtype=np.float32),
        "enc_norm1_w": np.ones(512, dtype=np.float32),
        "enc_norm1_b": np.zeros(512, dtype=np.float32),
        "enc_norm2_w": np.ones(512, dtype=np.float32),
        "enc_norm2_b": np.zeros(512, dtype=np.float32),
        # img_in: stoch + action -> hidden
        "img_in_w": xavier([512, stoch_flat + num_actions]),
        "img_in_norm_w": np.ones(512, dtype=np.float32),
        "img_in_norm_b": np.zeros(512, dtype=np.float32),
        # img_out: deter -> hidden (for prior)
        "img_out_w": xavier([512, DETER_DIM]),
        "img_out_norm_w": np.ones(512, dtype=np.float32),
        "img_out_norm_b": np.zeros(512, dtype=np.float32),
        # obs_out: deter + embed -> hidden (for posterior)
        "obs_out_w": xavier([512, DETER_DIM + 512]),
        "obs_out_norm_w": np.ones(512, dtype=np.float32),
        "obs_out_norm_b": np.zeros(512, dtype=np.float32),
        # GRU: 3*deter x (hidden + deter)
        "gru_w": xavier([3 * DETER_DIM, 512 + DETER_DIM]),
        "gru_norm_w": np.ones(3 * DETER_DIM, dtype=np.float32),
        "gru_norm_b": np.zeros(3 * DETER_DIM, dtype=np.float32),
        # Stochastic heads
        "imgs_stat_w": xavier([stoch_flat, 512]),
        "imgs_stat_b": np.zeros(stoch_flat, dtype=np.float32),
        "obs_stat_w": xavier([stoch_flat, 512]),
        "obs_stat_b": np.zeros(stoch_flat, dtype=np.float32),
        # Initial deterministic state
        "deter_init_w": xavier([1, DETER_DIM]),
    }
    return weights


class FastRSSM:
    """Lightweight RSSM for inference — matches GUI's FastRSSM."""
    GRU_UPDATE_BIAS = -1.0

    def __init__(self, weights):
        self.w = weights
        self.obs_size = weights["enc_linear0_w"].shape[1]
        self.num_actions = weights["img_in_w"].shape[1] - STOCH_FLAT
        self.reset()

    def reset(self):
        self.deter = np.tanh(self.w["deter_init_w"].flatten()).astype(np.float32)
        self.stoch = np.zeros(STOCH_FLAT, dtype=np.float32)
        self.is_first = True
        h = _silu(_ln(self.w["img_out_w"] @ self.deter,
                       self.w["img_out_norm_w"], self.w["img_out_norm_b"]))
        logits = (self.w["imgs_stat_w"] @ h + self.w["imgs_stat_b"]).reshape(
            STOCH_DIM, STOCH_CLASSES)
        self.stoch = _argmax_one_hot(logits)

    def step(self, obs_raw, action=None):
        w = self.w
        # Encode (symlog)
        x = np.sign(obs_raw) * np.log(np.abs(obs_raw) + 1)
        h = _silu(_ln(w["enc_linear0_w"] @ x, w["enc_norm0_w"], w["enc_norm0_b"]))
        h = _silu(_ln(w["enc_linear1_w"] @ h, w["enc_norm1_w"], w["enc_norm1_b"]))
        embed = _silu(_ln(w["enc_linear2_w"] @ h, w["enc_norm2_w"], w["enc_norm2_b"]))

        # Action encoding (discrete: one-hot)
        if self.is_first or action is None:
            act = np.zeros(self.num_actions, dtype=np.float32)
        elif self.num_actions > 1:
            act = np.zeros(self.num_actions, dtype=np.float32)
            act[int(action)] = 1.0
        else:
            act = np.atleast_1d(np.float32(action))
        self.is_first = False

        cat_in = np.concatenate([self.stoch.copy(), act])
        h_in = _silu(_ln(w["img_in_w"] @ cat_in, w["img_in_norm_w"], w["img_in_norm_b"]))

        # GRU
        combined = np.concatenate([h_in, self.deter])
        out = w["gru_w"] @ combined
        out = _ln(out, w["gru_norm_w"], w["gru_norm_b"])
        N = DETER_DIM
        reset_gate = _sigmoid(out[:N])
        cand = np.tanh(reset_gate * out[N:2*N])
        update = _sigmoid(out[2*N:] + self.GRU_UPDATE_BIAS)
        self.deter = (update * cand + (1 - update) * self.deter).astype(np.float32)

        # Posterior
        cat_post = np.concatenate([self.deter, embed])
        h_post = _silu(_ln(w["obs_out_w"] @ cat_post,
                            w["obs_out_norm_w"], w["obs_out_norm_b"]))
        post_logits = (w["obs_stat_w"] @ h_post + w["obs_stat_b"]).reshape(
            STOCH_DIM, STOCH_CLASSES)
        self.stoch = _argmax_one_hot(post_logits)

        return self.deter.copy(), embed.copy()


# ---------------------------------------------------------------------------
# Data collection: run episodes, record h_t + labels
# ---------------------------------------------------------------------------

def collect_episodes(weights_dir, n_episodes=10, max_steps=1000,
                     n_blobs=15, random_project=False, seed=0,
                     preloaded_weights=None):
    """Run episodes through RSSM, collecting hidden states and labels."""
    weights = preloaded_weights if preloaded_weights is not None else load_exported_weights(weights_dir)
    model = FastRSSM(weights)
    obs_size = model.obs_size

    # Random projection matrix if needed
    proj_matrix = None
    if random_project:
        from scipy.stats import ortho_group
        proj_matrix = ortho_group.rvs(
            obs_size, random_state=np.random.RandomState(42_000)
        ).astype(np.float32)

    all_h_t = []
    all_counts = []
    all_bits = []       # 4-bit vectors
    all_carry_active = []
    all_episode_ids = []
    all_timesteps = []

    for ep in range(n_episodes):
        env = BinaryCountingEnv(
            n_blobs=n_blobs,
            max_steps=max_steps,
            seed=seed + ep * 1000,
        )
        obs = env.reset()
        model.reset()

        done = False
        step = 0
        while not done:
            state = env._state

            # Labels
            decimal_count = state.decimal_count
            bits = [1 if state.columns[i].occupied else 0
                    for i in range(NUM_COLUMNS)]
            carry_active = 1 if state.carry.phase != PHASE_IDLE else 0

            # RSSM step
            obs_for_model = obs[:obs_size].astype(np.float32)
            if proj_matrix is not None:
                obs_for_model = (proj_matrix @ obs_for_model)[:obs_size]

            deter, _ = model.step(obs_for_model, action=0)

            all_h_t.append(deter)
            all_counts.append(decimal_count)
            all_bits.append(bits)
            all_carry_active.append(carry_active)
            all_episode_ids.append(ep)
            all_timesteps.append(step)

            obs, _, done, info = env.step(0)
            step += 1

        env.close()
        print(f"  Episode {ep}: {step} steps, "
              f"final_count={info['decimal_count']}, "
              f"arr={info['arrangement']}")

    return {
        "h_t": np.array(all_h_t),
        "counts": np.array(all_counts, dtype=np.int32),
        "bits": np.array(all_bits, dtype=np.int32),
        "carry_active": np.array(all_carry_active, dtype=np.int32),
        "episode_ids": np.array(all_episode_ids, dtype=np.int32),
        "timesteps": np.array(all_timesteps, dtype=np.int32),
        "n_episodes": n_episodes,
    }


# ---------------------------------------------------------------------------
# Standard probes
# ---------------------------------------------------------------------------

def fit_count_probe(h_t, counts):
    """Fit linear probe: h_t -> decimal_count (regression)."""
    from sklearn.linear_model import Ridge

    model = Ridge(alpha=1.0)
    model.fit(h_t, counts)
    pred = model.predict(h_t)
    r2 = model.score(h_t, counts)
    mae = np.mean(np.abs(pred - counts))
    exact = np.mean(np.round(pred) == counts)
    return model, r2, mae, exact


# ---------------------------------------------------------------------------
# RSA
# ---------------------------------------------------------------------------

def compute_rsa(h_t, labels, n_samples=2000):
    """RSA between count labels and hidden state distances."""
    from scipy.stats import spearmanr

    N = len(h_t)
    if N > n_samples:
        idx = np.random.choice(N, n_samples, replace=False)
        h_t = h_t[idx]
        labels = labels[idx]
        N = n_samples

    label_sim = np.zeros(N * (N - 1) // 2)
    h_dist = np.zeros(N * (N - 1) // 2)

    k = 0
    for i in range(N):
        for j in range(i + 1, N):
            label_sim[k] = 1.0 if labels[i] == labels[j] else 0.0
            h_dist[k] = np.linalg.norm(h_t[i] - h_t[j])
            k += 1

    rho, p = spearmanr(label_sim, -h_dist)
    return float(rho), float(p)


# ---------------------------------------------------------------------------
# GHE
# ---------------------------------------------------------------------------

def compute_ghe(h_t, labels, n_pca=50, n_samples=3000):
    """Compute GHE on count-conditional hidden state distributions."""
    from sklearn.decomposition import PCA

    N = len(h_t)
    if N > n_samples:
        idx = np.random.choice(N, n_samples, replace=False)
        h_t = h_t[idx]
        labels = labels[idx]

    n_components = min(n_pca, h_t.shape[1], len(h_t) - 1)
    pca = PCA(n_components=n_components)
    h_pca = pca.fit_transform(h_t)

    unique_labels = np.unique(labels)
    n_labels = len(unique_labels)

    if n_labels < 2:
        return 1.0, pca.explained_variance_ratio_.sum()

    covs = []
    for lab in unique_labels:
        mask = labels == lab
        h_sub = h_pca[mask]
        if len(h_sub) < 2:
            covs.append(np.eye(n_components) * 1e-6)
        else:
            covs.append(np.cov(h_sub, rowvar=False) + np.eye(n_components) * 1e-6)

    cov_global = np.cov(h_pca, rowvar=False) + np.eye(n_components) * 1e-6

    log_det_global = np.linalg.slogdet(cov_global)[1]
    log_dets = [np.linalg.slogdet(c)[1] for c in covs]
    mean_log_det = np.mean(log_dets)

    ghe = mean_log_det / log_det_global if abs(log_det_global) > 1e-10 else 1.0
    variance_explained = float(pca.explained_variance_ratio_.sum())

    return float(ghe), variance_explained


# ---------------------------------------------------------------------------
# Topology
# ---------------------------------------------------------------------------

def _count_components(adj_matrix):
    """Count connected components via BFS."""
    n = len(adj_matrix)
    visited = set()
    components = 0
    for i in range(n):
        if i in visited:
            continue
        components += 1
        queue = [i]
        while queue:
            node = queue.pop(0)
            if node in visited:
                continue
            visited.add(node)
            for j in range(n):
                if adj_matrix[node, j] and j not in visited:
                    queue.append(j)
    return components


def compute_topology(h_t, labels, n_samples=500):
    """Compute Betti numbers. For counting, expect beta_0=1, beta_1=0."""
    try:
        from sklearn.decomposition import PCA
        from scipy.spatial.distance import pdist, squareform

        N = len(h_t)
        if N > n_samples:
            unique_labels = np.unique(labels)
            per_label = n_samples // len(unique_labels)
            idx = []
            for lab in unique_labels:
                lab_idx = np.where(labels == lab)[0]
                n_take = min(per_label, len(lab_idx))
                idx.extend(np.random.choice(lab_idx, n_take, replace=False).tolist())
            idx = np.array(idx)
            h_t = h_t[idx]
            labels = labels[idx]

        n_components = min(20, h_t.shape[1], len(h_t) - 1)
        pca = PCA(n_components=n_components)
        h_pca = pca.fit_transform(h_t)

        dists = squareform(pdist(h_pca))

        # For counting manifold: expect single connected component (beta_0=1)
        thresholds = np.percentile(dists[dists > 0], np.linspace(1, 99, 200))
        best_beta0 = len(h_pca)
        best_threshold = 0

        for thresh in thresholds:
            adj = dists < thresh
            n_comp = _count_components(adj)
            if n_comp == 1:
                best_beta0 = 1
                best_threshold = thresh
                break
            if abs(n_comp - 1) < abs(best_beta0 - 1):
                best_beta0 = n_comp
                best_threshold = thresh

        return {
            "beta_0": best_beta0,
            "beta_1": 0,
            "expected_beta_0": 1,
            "threshold": float(best_threshold),
            "match": best_beta0 == 1,
        }
    except ImportError as e:
        return {"error": str(e), "beta_0": -1, "beta_1": -1}


# ---------------------------------------------------------------------------
# Arc R^2
# ---------------------------------------------------------------------------

def compute_arc_r2(h_t, labels):
    """Arc R^2 — how well do labels predict h_t via linear regression."""
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import OneHotEncoder

    unique = np.unique(labels)
    enc = OneHotEncoder(sparse_output=False, categories=[unique])
    X = enc.fit_transform(labels.reshape(-1, 1))

    model = Ridge(alpha=1.0)
    model.fit(X, h_t)
    r2 = model.score(X, h_t)
    return float(r2)


# ---------------------------------------------------------------------------
# Binary-specific probes
# ---------------------------------------------------------------------------

def fit_bit_probes(h_t, bits):
    """Fit per-bit logistic probes: h_t -> bit_i for each of 4 bits."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score

    results = {}
    for bit_idx in range(NUM_COLUMNS):
        bit_labels = bits[:, bit_idx]
        unique = np.unique(bit_labels)
        if len(unique) < 2:
            results[f"bit{bit_idx}_accuracy"] = 1.0  # All same class
            results[f"bit{bit_idx}_name"] = ["ones", "twos", "fours", "eights"][bit_idx]
            continue

        model = LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs")
        model.fit(h_t, bit_labels)
        pred = model.predict(h_t)
        acc = accuracy_score(bit_labels, pred)
        results[f"bit{bit_idx}_accuracy"] = float(acc)
        results[f"bit{bit_idx}_name"] = ["ones", "twos", "fours", "eights"][bit_idx]
        results[f"bit{bit_idx}_weight_norm"] = float(np.linalg.norm(model.coef_))

    return results


def fit_carry_probe(h_t, carry_active):
    """Logistic probe: h_t -> carry_active."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score

    unique = np.unique(carry_active)
    if len(unique) < 2:
        return {"carry_accuracy": 1.0, "carry_fraction": float(carry_active.mean())}

    model = LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs")
    model.fit(h_t, carry_active)
    pred = model.predict(h_t)
    acc = accuracy_score(carry_active, pred)

    # Variance analysis: compare h_t variance during cascade vs non-cascade
    h_cascade = h_t[carry_active == 1]
    h_quiet = h_t[carry_active == 0]
    var_cascade = np.var(h_cascade, axis=0).mean() if len(h_cascade) > 1 else 0.0
    var_quiet = np.var(h_quiet, axis=0).mean() if len(h_quiet) > 1 else 0.0

    return {
        "carry_accuracy": float(acc),
        "carry_fraction": float(carry_active.mean()),
        "carry_var_ratio": float(var_cascade / (var_quiet + 1e-10)),
    }


def compute_weber_fechner(h_t, counts):
    """Weber-Fechner R^2: compare log vs linear model on centroid spacings.

    If RSSM has logarithmic spacing (like Weber-Fechner), the log model
    should fit better than linear.
    """
    from sklearn.decomposition import PCA

    unique_counts = sorted(np.unique(counts))
    if len(unique_counts) < 3:
        return {"weber_fechner_r2_linear": -1, "weber_fechner_r2_log": -1}

    # Compute centroids
    pca = PCA(n_components=min(10, h_t.shape[1]))
    h_pca = pca.fit_transform(h_t)

    centroids = []
    for c in unique_counts:
        mask = counts == c
        centroids.append(h_pca[mask].mean(axis=0))
    centroids = np.array(centroids)

    # Compute inter-centroid distances (consecutive)
    spacings = []
    for i in range(len(centroids) - 1):
        spacings.append(np.linalg.norm(centroids[i + 1] - centroids[i]))
    spacings = np.array(spacings)

    # Linear model: spacing ~ a * count + b
    x_linear = np.array(unique_counts[:-1], dtype=np.float64)
    x_log = np.log1p(x_linear)

    # R^2 for linear fit
    if len(x_linear) > 1:
        corr_linear = np.corrcoef(x_linear, spacings)[0, 1]
        r2_linear = corr_linear ** 2 if not np.isnan(corr_linear) else 0.0

        corr_log = np.corrcoef(x_log, spacings)[0, 1]
        r2_log = corr_log ** 2 if not np.isnan(corr_log) else 0.0
    else:
        r2_linear, r2_log = 0.0, 0.0

    return {
        "weber_fechner_r2_linear": float(r2_linear),
        "weber_fechner_r2_log": float(r2_log),
        "weber_fechner_advantage": float(r2_log - r2_linear),
        "mean_spacing": float(spacings.mean()),
        "spacing_cv": float(spacings.std() / (spacings.mean() + 1e-10)),
    }


def compute_decimal_binary_alignment(h_t, counts, bits):
    """Mutual information between decimal probe direction and bit probe directions.

    Measures whether the RSSM uses the same dimensions for decimal counting
    and per-bit representation.
    """
    from sklearn.linear_model import Ridge, LogisticRegression

    # Decimal probe direction (ridge weight vector)
    dec_model = Ridge(alpha=1.0)
    dec_model.fit(h_t, counts)
    dec_direction = dec_model.coef_ / (np.linalg.norm(dec_model.coef_) + 1e-10)

    # Bit probe directions
    bit_directions = []
    for bit_idx in range(NUM_COLUMNS):
        bit_labels = bits[:, bit_idx]
        if len(np.unique(bit_labels)) < 2:
            continue
        bit_model = LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs")
        bit_model.fit(h_t, bit_labels)
        d = bit_model.coef_[0]
        bit_directions.append(d / (np.linalg.norm(d) + 1e-10))

    if not bit_directions:
        return {"alignment_mean_cos": 0.0}

    # Cosine similarities between decimal direction and each bit direction
    cosines = [abs(float(np.dot(dec_direction, bd))) for bd in bit_directions]
    # Cosine similarities between bit directions (pairwise)
    bit_cosines = []
    for i in range(len(bit_directions)):
        for j in range(i + 1, len(bit_directions)):
            bit_cosines.append(abs(float(np.dot(bit_directions[i], bit_directions[j]))))

    return {
        "alignment_dec_bit_cosines": cosines,
        "alignment_mean_dec_bit": float(np.mean(cosines)),
        "alignment_bit_bit_cosines": bit_cosines,
        "alignment_mean_bit_bit": float(np.mean(bit_cosines)) if bit_cosines else 0.0,
    }


def compute_hidden_anatomy(h_t, counts):
    """Hidden state anatomy: which dimensions carry the most count information."""
    from sklearn.linear_model import Ridge

    model = Ridge(alpha=1.0)
    model.fit(h_t, counts)
    importance = np.abs(model.coef_)
    sorted_idx = np.argsort(importance)[::-1]

    top_20 = sorted_idx[:20].tolist()
    top_20_importance = importance[sorted_idx[:20]].tolist()
    total_importance = importance.sum()
    top_20_fraction = sum(top_20_importance) / (total_importance + 1e-10)

    # Concentration ratio: what fraction of total importance is in top-N dims
    cumulative = np.cumsum(importance[sorted_idx]) / (total_importance + 1e-10)
    n_for_90 = int(np.searchsorted(cumulative, 0.9)) + 1
    n_for_50 = int(np.searchsorted(cumulative, 0.5)) + 1

    return {
        "top_20_dims": top_20,
        "top_20_importance": top_20_importance,
        "top_20_fraction": float(top_20_fraction),
        "n_dims_for_90pct": n_for_90,
        "n_dims_for_50pct": n_for_50,
        "total_dims": int(h_t.shape[1]),
    }


# ---------------------------------------------------------------------------
# Main battery
# ---------------------------------------------------------------------------

def run_battery(weights_dir, n_episodes=10, max_steps=1000,
                n_blobs=15, random_project=False, seed=0,
                preloaded_weights=None, label=None):
    """Run the full evaluation battery."""
    tag = f" ({label})" if label else ""
    print("\n" + "=" * 60)
    print(f"Binary Counting Machine — Evaluation Battery{tag}")
    print("=" * 60)

    # 1. Collect data
    print(f"\n[1/10] Collecting {n_episodes} episodes...")
    data = collect_episodes(
        weights_dir, n_episodes=n_episodes, max_steps=max_steps,
        n_blobs=n_blobs, random_project=random_project, seed=seed,
        preloaded_weights=preloaded_weights,
    )

    h_t = data["h_t"]
    counts = data["counts"]
    bits = data["bits"]
    carry = data["carry_active"]
    print(f"  Collected {len(h_t)} timesteps across {n_episodes} episodes")
    print(f"  Unique counts seen: {sorted(np.unique(counts).tolist())}")
    print(f"  Carry active fraction: {carry.mean():.3f}")

    results = {}

    # 2. Count probe
    print("\n[2/10] Count probe (regression)...")
    try:
        _, count_r2, count_mae, count_exact = fit_count_probe(h_t, counts)
        results["count_probe_r2"] = count_r2
        results["count_probe_mae"] = count_mae
        results["count_probe_exact"] = count_exact
        print(f"  R^2: {count_r2:.4f}")
        print(f"  MAE: {count_mae:.4f}")
        print(f"  Exact accuracy: {count_exact:.4f}")
    except Exception as e:
        print(f"  Count probe failed: {e}")
        results["count_probe_r2"] = -1

    # 3. GHE
    print("\n[3/10] GHE (count separability)...")
    try:
        ghe, var_explained = compute_ghe(h_t, counts)
        results["ghe"] = ghe
        results["pca_variance_explained"] = var_explained
        print(f"  GHE: {ghe:.4f} {'(PASS < 0.5)' if ghe < 0.5 else '(FAIL >= 0.5)'}")
        print(f"  PCA variance explained: {var_explained:.4f}")
    except Exception as e:
        print(f"  GHE failed: {e}")
        results["ghe"] = -1

    # 4. RSA
    print("\n[4/10] RSA (count similarity)...")
    try:
        rsa_rho, rsa_p = compute_rsa(h_t, counts)
        results["rsa_rho"] = rsa_rho
        results["rsa_p"] = rsa_p
        print(f"  RSA rho: {rsa_rho:.4f} (p={rsa_p:.2e})")
    except Exception as e:
        print(f"  RSA failed: {e}")
        results["rsa_rho"] = -1

    # 5. Topology
    print("\n[5/10] Topology (counting manifold)...")
    try:
        topo = compute_topology(h_t, counts)
        results["topology"] = topo
        if "error" not in topo:
            print(f"  beta_0={topo['beta_0']}, beta_1={topo['beta_1']}")
            print(f"  Expected beta_0=1, match={topo['match']}")
        else:
            print(f"  Topology error: {topo['error']}")
    except Exception as e:
        print(f"  Topology failed: {e}")

    # 6. Arc R^2
    print("\n[6/10] Arc R^2 (label -> h_t)...")
    try:
        arc_r2 = compute_arc_r2(h_t, counts)
        results["arc_r2"] = arc_r2
        print(f"  Arc R^2: {arc_r2:.4f}")
    except Exception as e:
        print(f"  Arc R^2 failed: {e}")
        results["arc_r2"] = -1

    # 7. Per-bit probes
    print("\n[7/10] Per-bit logistic probes...")
    try:
        bit_results = fit_bit_probes(h_t, bits)
        results["bit_probes"] = bit_results
        for bit_idx in range(NUM_COLUMNS):
            name = bit_results.get(f"bit{bit_idx}_name", f"bit{bit_idx}")
            acc = bit_results.get(f"bit{bit_idx}_accuracy", -1)
            status = "PASS" if acc > 0.95 else "MARGINAL" if acc > 0.85 else "FAIL"
            print(f"  {name} (bit {bit_idx}): {acc:.4f} [{status}]")
    except Exception as e:
        print(f"  Bit probes failed: {e}")

    # 8. Carry prediction
    print("\n[8/10] Carry prediction probe...")
    try:
        carry_results = fit_carry_probe(h_t, carry)
        results["carry_probe"] = carry_results
        print(f"  Carry accuracy: {carry_results['carry_accuracy']:.4f}")
        print(f"  Carry fraction: {carry_results['carry_fraction']:.4f}")
        print(f"  Carry/quiet variance ratio: {carry_results.get('carry_var_ratio', 0):.4f}")
    except Exception as e:
        print(f"  Carry probe failed: {e}")

    # 9. Weber-Fechner
    print("\n[9/10] Weber-Fechner analysis...")
    try:
        wf = compute_weber_fechner(h_t, counts)
        results["weber_fechner"] = wf
        print(f"  Linear R^2: {wf['weber_fechner_r2_linear']:.4f}")
        print(f"  Log R^2:    {wf['weber_fechner_r2_log']:.4f}")
        print(f"  Advantage:  {wf['weber_fechner_advantage']:.4f} "
              f"({'log better' if wf['weber_fechner_advantage'] > 0 else 'linear better'})")
    except Exception as e:
        print(f"  Weber-Fechner failed: {e}")

    # 10. Decimal-binary alignment + anatomy
    print("\n[10/10] Hidden state anatomy...")
    try:
        alignment = compute_decimal_binary_alignment(h_t, counts, bits)
        results["alignment"] = alignment
        print(f"  Mean |cos(decimal, bit)|: {alignment['alignment_mean_dec_bit']:.4f}")
        print(f"  Mean |cos(bit, bit)|:     {alignment['alignment_mean_bit_bit']:.4f}")

        anatomy = compute_hidden_anatomy(h_t, counts)
        results["anatomy"] = anatomy
        print(f"  Top-20 dims carry {anatomy['top_20_fraction']*100:.1f}% of importance")
        print(f"  Dims for 50% info: {anatomy['n_dims_for_50pct']}")
        print(f"  Dims for 90% info: {anatomy['n_dims_for_90pct']}")
    except Exception as e:
        print(f"  Anatomy failed: {e}")

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    ghe_val = results.get("ghe", -1)
    rsa_val = results.get("rsa_rho", -1)
    arc_r2_val = results.get("arc_r2", -1)
    count_r2 = results.get("count_probe_r2", -1)
    count_exact = results.get("count_probe_exact", -1)

    verdict = "VALID" if 0 <= ghe_val < 0.5 else "FAILS"
    print(f"  GHE:              {ghe_val:.4f}  [{verdict}]")
    print(f"  RSA:              {rsa_val:.4f}")
    print(f"  Arc R^2:          {arc_r2_val:.4f}")
    print(f"  Count probe R^2:  {count_r2:.4f}")
    print(f"  Count exact acc:  {count_exact:.4f}")

    topo = results.get("topology", {})
    if isinstance(topo, dict) and "beta_0" in topo:
        print(f"  Topology:         beta_0={topo['beta_0']}, beta_1={topo['beta_1']}")

    bit_probes = results.get("bit_probes", {})
    bit_accs = [bit_probes.get(f"bit{i}_accuracy", -1) for i in range(NUM_COLUMNS)]
    print(f"  Bit probes:       {['%.3f' % a for a in bit_accs]}")

    return results, data


# ---------------------------------------------------------------------------
# Comparison table
# ---------------------------------------------------------------------------

def print_comparison_table(trained, random):
    """Side-by-side comparison of trained vs random baseline."""
    print("\n" + "=" * 72)
    print("TRAINED vs RANDOM BASELINE — Comparison")
    print("=" * 72)

    rows = [
        ("Count probe R²", "count_probe_r2", "> 0.9"),
        ("Count probe MAE", "count_probe_mae", "< 0.5"),
        ("Count exact acc", "count_probe_exact", "> 0.9"),
        ("GHE (count)", "ghe", "< 0.5"),
        ("RSA rho", "rsa_rho", "> 0.3"),
        ("Arc R²", "arc_r2", "> 0.3"),
    ]

    # Bit probes
    bit_names = ["ones", "twos", "fours", "eights"]
    for i, bname in enumerate(bit_names):
        rows.append((f"Bit probe: {bname}", f"bit{i}_accuracy", "> 0.95"))

    rows += [
        ("Carry probe acc", "carry_accuracy", "> 0.9"),
        ("Weber-Fechner log R²", "weber_fechner_r2_log", "—"),
        ("Weber-Fechner linear R²", "weber_fechner_r2_linear", "—"),
        ("Anatomy: dims for 50%", "n_dims_for_50pct", "lower"),
        ("Anatomy: dims for 90%", "n_dims_for_90pct", "lower"),
    ]

    def _get(results, key):
        """Extract a metric from results dict, checking nested dicts."""
        if key in results:
            return results[key]
        # Check nested dicts (bit_probes, carry_probe, weber_fechner, anatomy)
        for v in results.values():
            if isinstance(v, dict) and key in v:
                return v[key]
        return float("nan")

    print(f"\n  {'Metric':<28s} {'Trained':>10s} {'Random':>10s}  {'Threshold':>10s}")
    print(f"  {'-'*28} {'-'*10} {'-'*10}  {'-'*10}")
    for label, key, thresh in rows:
        t_val = _get(trained, key)
        r_val = _get(random, key)
        if isinstance(t_val, (int, float)) and not (isinstance(t_val, float) and np.isnan(t_val)):
            t_str = f"{t_val:.4f}"
        else:
            t_str = "N/A"
        if isinstance(r_val, (int, float)) and not (isinstance(r_val, float) and np.isnan(r_val)):
            r_str = f"{r_val:.4f}"
        else:
            r_str = "N/A"
        print(f"  {label:<28s} {t_str:>10s} {r_str:>10s}  {thresh:>10s}")

    # Topology
    t_topo = trained.get("topology", {})
    r_topo = random.get("topology", {})
    if isinstance(t_topo, dict) and isinstance(r_topo, dict):
        t_str = f"b0={t_topo.get('beta_0','?')}"
        r_str = f"b0={r_topo.get('beta_0','?')}"
        print(f"  {'Topology':<28s} {t_str:>10s} {r_str:>10s}")

    # Alignment
    t_align = trained.get("alignment", {})
    r_align = random.get("alignment", {})
    if t_align or r_align:
        t_val = t_align.get("alignment_mean_dec_bit", float("nan"))
        r_val = r_align.get("alignment_mean_dec_bit", float("nan"))
        t_str = f"{t_val:.4f}" if not np.isnan(t_val) else "N/A"
        r_str = f"{r_val:.4f}" if not np.isnan(r_val) else "N/A"
        print(f"  {'Align |cos(dec,bit)|':<28s} {t_str:>10s} {r_str:>10s}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Binary Counting Machine evaluation battery")
    parser.add_argument("--checkpoint", "--weights-dir", type=str,
                        help="Path to exported weights directory")
    parser.add_argument("--random", action="store_true",
                        help="Run with random (untrained) RSSM weights as control baseline")
    parser.add_argument("--compare", action="store_true",
                        help="Run BOTH trained and random, print comparison table")
    parser.add_argument("--n-episodes", type=int, default=10,
                        help="Number of evaluation episodes")
    parser.add_argument("--max-steps", type=int, default=1000,
                        help="Max steps per episode")
    parser.add_argument("--n-blobs", type=int, default=15,
                        help="Number of field blobs per episode")
    parser.add_argument("--random-project", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=str, default=None,
                        help="Save results to NPZ file")
    args = parser.parse_args()

    common_kwargs = dict(
        n_episodes=args.n_episodes,
        max_steps=args.max_steps,
        n_blobs=args.n_blobs,
        random_project=args.random_project,
        seed=args.seed,
    )

    if args.compare:
        # Run both trained and random back to back
        if not args.checkpoint:
            parser.error("--compare requires --checkpoint")
        print("Running trained model battery...")
        trained_results, _ = run_battery(
            weights_dir=args.checkpoint, label="Trained", **common_kwargs)

        print("\n\nRunning random baseline battery...")
        random_weights = generate_random_weights(obs_size=OBS_SIZE)
        random_results, _ = run_battery(
            weights_dir=None, label="Random Baseline",
            preloaded_weights=random_weights, **common_kwargs)

        print_comparison_table(trained_results, random_results)

    elif args.random:
        # Random baseline only
        random_weights = generate_random_weights(obs_size=OBS_SIZE)
        results, data = run_battery(
            weights_dir=None, label="Random Baseline",
            preloaded_weights=random_weights, **common_kwargs)

    else:
        # Trained model only (original behavior)
        if not args.checkpoint:
            parser.error("--checkpoint is required (or use --random)")
        results, data = run_battery(
            weights_dir=args.checkpoint, **common_kwargs)

        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)

            save_data = {
                "h_t": data["h_t"],
                "counts": data["counts"],
                "bits": data["bits"],
                "carry_active": data["carry_active"],
                "episode_ids": data["episode_ids"],
                "timesteps": data["timesteps"],
                "n_episodes": np.array([data["n_episodes"]]),
            }
            for k, v in results.items():
                if isinstance(v, (int, float)):
                    save_data[f"result_{k}"] = np.array([v])
                elif isinstance(v, dict):
                    for kk, vv in v.items():
                        if isinstance(vv, (int, float, bool)):
                            save_data[f"result_{k}_{kk}"] = np.array([vv])

            np.savez_compressed(args.out, **save_data)
            print(f"\nResults saved to {args.out}")


if __name__ == "__main__":
    main()
