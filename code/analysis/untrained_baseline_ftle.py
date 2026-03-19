#!/usr/bin/env python3
"""Untrained baseline FTLE comparison + 20-episode expansion.

Two experiments in one script:
1. Compare FTLE (σ/ρ ratio) between trained and untrained RSSMs at transitions
   vs non-transitions (2×2 design).
2. Expand trained FTLE to 20 episodes with bootstrap CIs and statistical tests.

Uses collect_episodes from quick_ghe_binary to replay the environment through
both trained and untrained models with identical observation sequences.
"""

import sys, os, time, json
import numpy as np
from pathlib import Path
import scipy.linalg

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from quick_ghe_binary import (
    generate_random_weights, FastRSSM as QGHEFastRSSM, collect_episodes,
    BinaryCountingEnv, NUM_COLUMNS, DETER_DIM, OBS_SIZE, STOCH_DIM, STOCH_CLASSES,
    _sigmoid, _ln, _silu, _argmax_one_hot,
)

STOCH_FLAT = STOCH_DIM * STOCH_CLASSES  # 1024
LN_EPS = 1e-3
GRU_UPDATE_BIAS = -1.0
JAC_EPS = 1e-4

WEIGHTS_DIR = Path(__file__).parent.parent / "artifacts" / "checkpoints" / "binary_baseline_s0" / "exported"
OUT_DIR = Path(__file__).parent.parent / "artifacts" / "binary_successor"
FIG_DIR = Path(__file__).parent.parent / "paper" / "figures"

KEY_TRANSITIONS = ['3_to_4', '7_to_8', '11_to_12']
N_EPISODES = 20
N_BLOBS = 15
MAX_STEPS = 1000
ENV_SEED = 0
RANDOM_SEEDS = [12345, 42, 7]

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 10, 'font.family': 'serif',
    'axes.spines.top': False, 'axes.spines.right': False,
    'figure.dpi': 300, 'savefig.dpi': 300, 'savefig.bbox': 'tight'})


# ── Jacobian and FTLE infrastructure ─────────────────────────────────────

def _ln_single(x, w, b):
    m, v = x.mean(), x.var()
    return (x - m) / np.sqrt(v + LN_EPS) * w + b


class JacobianRSSM:
    """Wrapper for computing Jacobians of a given weight set."""
    def __init__(self, w):
        self.w = w
        self.num_actions = w["img_in_w"].shape[1] - STOCH_FLAT

    def h_in(self, stoch, action=0):
        w = self.w
        act = np.zeros(self.num_actions, dtype=np.float32)
        act[int(action)] = 1.0
        return _silu(_ln_single(w["img_in_w"] @ np.concatenate([stoch, act]),
                                w["img_in_norm_w"], w["img_in_norm_b"]))

    def prior_stoch(self, deter):
        w = self.w
        h = _silu(_ln_single(w["img_out_w"] @ deter, w["img_out_norm_w"], w["img_out_norm_b"]))
        logits = (w["imgs_stat_w"] @ h + w["imgs_stat_b"]).reshape(STOCH_DIM, STOCH_CLASSES)
        oh = np.zeros(STOCH_FLAT, dtype=np.float32)
        for i in range(STOCH_DIM):
            oh[i * STOCH_CLASSES + np.argmax(logits[i])] = 1.0
        return oh

    def gru(self, h_in, deter):
        w = self.w
        out = _ln_single(w["gru_w"] @ np.concatenate([h_in, deter]), w["gru_norm_w"], w["gru_norm_b"])
        N = DETER_DIM
        reset = _sigmoid(out[:N])
        cand = np.tanh(reset * out[N:2*N])
        update = _sigmoid(out[2*N:] + GRU_UPDATE_BIAS)
        return (update * cand + (1 - update) * deter).astype(np.float32)


def _ln_batch(x, w, b):
    """Layer norm applied per-column (sample) of a (D, N) matrix."""
    m = x.mean(axis=0, keepdims=True)
    v = x.var(axis=0, keepdims=True)
    return (x - m) / np.sqrt(v + LN_EPS) * w[:, None] + b[:, None]


def compute_jacobian_batched(rssm, deter, stoch):
    """Batched 512×512 Jacobian via single BLAS call (much faster than col-by-col)."""
    N = DETER_DIM
    w = rssm.w
    hin = rssm.h_in(stoch)
    h_base = rssm.gru(hin, deter)
    db = np.tile(deter, (N, 1))  # (512, 512)
    db[np.arange(N), np.arange(N)] += JAC_EPS
    combined = np.concatenate([np.tile(hin, (N, 1)), db], axis=1)  # (512, 1024)
    out = w["gru_w"] @ combined.T  # (1536, 512)
    out = _ln_batch(out, w["gru_norm_w"], w["gru_norm_b"])
    reset = _sigmoid(out[:N])
    cand = np.tanh(reset * out[N:2*N])
    update = _sigmoid(out[2*N:] + GRU_UPDATE_BIAS)
    h_out = update * cand + (1 - update) * db.T
    return ((h_out - h_base[:, None]) / JAC_EPS).astype(np.float32)


def ftle_metrics(rssm, h_states, n_steps=7):
    """Compute FTLE metrics over a window of h_t states.

    Returns dict with rho_max, sigma_max, sigma_rho_ratio, henrici, n_pos_ftle.
    """
    jacobians = []
    per_step_rho = []
    per_step_sigma = []

    for i in range(min(n_steps, len(h_states))):
        s = rssm.prior_stoch(h_states[i])
        J = compute_jacobian_batched(rssm, h_states[i], s)
        jacobians.append(J)

        Jd = J.astype(np.float64)
        evals = np.linalg.eigvals(Jd)
        rho = float(np.max(np.abs(evals)))
        sv = np.linalg.svd(Jd, compute_uv=False)
        sigma = float(sv[0])
        per_step_rho.append(rho)
        per_step_sigma.append(sigma)

    if not jacobians:
        return None

    # FTLE from composed Jacobians
    M = np.eye(DETER_DIM, dtype=np.float64)
    for J in jacobians:
        M = J.astype(np.float64) @ M
    S_vals = np.linalg.svd(M, compute_uv=False)
    sigma_max_cum = float(S_vals[0])

    C = M.T @ M
    eigCG = np.maximum(np.linalg.eigvalsh(C), 1e-30)
    ftle = np.sort(np.log(eigCG) / (2 * len(jacobians)))[::-1]
    n_pos = int((ftle > 0).sum())

    rho_max = max(per_step_rho)

    return dict(
        rho_max=rho_max,
        sigma_max=sigma_max_cum,
        sigma_rho_ratio=sigma_max_cum / max(rho_max, 1e-10),
        n_pos_ftle=n_pos,
        max_ftle=float(ftle[0]),
        mean_henrici=float('nan'),  # skipped for speed
        per_step_rho=per_step_rho,
        per_step_sigma=per_step_sigma,
    )


def carry_depth(n):
    d = 0
    while n & 1:
        d += 1
        n >>= 1
    return d


def find_windows(counts, episodes, target_transitions, window_pre=3, window_post=4):
    """Find transition and non-transition windows."""
    transitions = {}
    for tname in target_transitions:
        parts = tname.split('_to_')
        n_from = int(parts[0])
        instances = []
        for ep in sorted(np.unique(episodes)):
            mask = episodes == ep
            ec = counts[mask]
            ei = np.where(mask)[0]
            for i in range(len(ec) - 1):
                if ec[i] == n_from and ec[i + 1] == n_from + 1:
                    s = max(0, i - window_pre)
                    e = min(len(ec), i + window_post + 1)
                    instances.append(dict(ep=int(ep), gstart=int(ei[s]),
                                         gend=int(ei[min(e - 1, len(ei) - 1)]),
                                         tlocal=i - s, wlen=e - s))
                    break
        transitions[tname] = instances

    # Non-transition windows (stable count periods)
    non_transitions = []
    for ep in sorted(np.unique(episodes)):
        mask = episodes == ep
        ec = counts[mask]
        ei = np.where(mask)[0]
        # Find runs of 8+ consecutive same-count timesteps
        run_start = 0
        for i in range(1, len(ec)):
            if ec[i] != ec[run_start]:
                if i - run_start >= 10:
                    mid = (run_start + i) // 2
                    s = mid - 3
                    e = mid + 4
                    if s >= 0 and e < len(ec):
                        non_transitions.append(dict(
                            ep=int(ep), count=int(ec[mid]),
                            gstart=int(ei[s]), gend=int(ei[e]),
                            wlen=e - s))
                run_start = i
    return transitions, non_transitions


def load_trained_weights():
    p = WEIGHTS_DIR
    with open(p / "dreamer_manifest.json") as f:
        manifest = json.load(f)
    with open(p / "dreamer_weights.bin", "rb") as f:
        raw = f.read()
    w = {}
    for name, e in manifest["tensors"].items():
        w[name] = np.frombuffer(raw, dtype="<f4", count=e["length"],
                                offset=e["offset"]).copy().reshape(e["shape"])
    return w


def bootstrap_ci(data, n_boot=10000, ci=0.95, seed=42):
    """Bootstrap confidence interval."""
    rng = np.random.RandomState(seed)
    data = np.array(data)
    means = []
    for _ in range(n_boot):
        sample = data[rng.randint(0, len(data), len(data))]
        means.append(np.mean(sample))
    means = np.sort(means)
    lo = means[int((1 - ci) / 2 * n_boot)]
    hi = means[int((1 + ci) / 2 * n_boot)]
    return float(lo), float(hi)


def cohens_d(group1, group2):
    """Cohen's d effect size."""
    n1, n2 = len(group1), len(group2)
    m1, m2 = np.mean(group1), np.mean(group2)
    s1, s2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
    pooled = np.sqrt(((n1 - 1) * s1 + (n2 - 1) * s2) / (n1 + n2 - 2))
    return float((m1 - m2) / max(pooled, 1e-10))


def main():
    t0 = time.time()

    print("=" * 72)
    print("UNTRAINED BASELINE FTLE + 20-EPISODE EXPANSION")
    print("=" * 72)

    # ── Step 1: Collect episodes (trained + untrained) ────────────────
    print(f"\n[Step 1] Collecting {N_EPISODES} episodes through trained RSSM...")
    trained_data = collect_episodes(
        str(WEIGHTS_DIR), n_episodes=N_EPISODES, max_steps=MAX_STEPS,
        n_blobs=N_BLOBS, seed=ENV_SEED
    )
    trained_h = np.array(trained_data["h_t"])
    trained_counts = np.array(trained_data["counts"])
    trained_eps = np.array(trained_data["episode_ids"])
    print(f"  Trained: {trained_h.shape[0]} timesteps, "
          f"{len(np.unique(trained_eps))} episodes")

    # Collect through untrained RSSMs (3 seeds)
    untrained_data_all = []
    for seed in RANDOM_SEEDS:
        print(f"\n  Collecting untrained RSSM (seed={seed})...")
        rw = generate_random_weights(obs_size=OBS_SIZE, seed=seed)
        ud = collect_episodes(
            weights_dir=None, n_episodes=N_EPISODES, max_steps=MAX_STEPS,
            n_blobs=N_BLOBS, seed=ENV_SEED, preloaded_weights=rw
        )
        untrained_data_all.append(dict(
            h_t=np.array(ud["h_t"]),
            counts=np.array(ud["counts"]),
            episodes=np.array(ud["episode_ids"]),
            weights=rw, seed=seed
        ))
        print(f"    {len(ud['h_t'])} timesteps")

    # ── Step 2: Find transition + non-transition windows ──────────────
    print(f"\n[Step 2] Finding windows...")
    t_windows, nt_windows = find_windows(
        trained_counts, trained_eps, KEY_TRANSITIONS)
    for k, v in t_windows.items():
        print(f"  {k}: {len(v)} transition instances")
    print(f"  Non-transitions: {len(nt_windows)} stable windows")

    # For untrained, find windows using environment counts (same episodes)
    # Counts are identical because same env seed
    ut_windows_all = []
    for ud in untrained_data_all:
        tw, ntw = find_windows(ud["counts"], ud["episodes"], KEY_TRANSITIONS)
        ut_windows_all.append((tw, ntw))

    # ── Step 3: Compute FTLE ──────────────────────────────────────────
    print(f"\n[Step 3] Computing FTLE...")

    trained_weights = load_trained_weights()
    trained_jrssm = JacobianRSSM(trained_weights)

    # Helper: compute FTLE for a set of windows
    def compute_ftle_for_windows(jrssm, h_t, windows, label="", max_windows=20):
        results = []
        for i, w in enumerate(windows[:max_windows]):
            sl = slice(w['gstart'], w['gend'] + 1)
            wh = h_t[sl]
            t1 = time.time()
            m = ftle_metrics(jrssm, wh, n_steps=7)
            if m is None:
                continue
            m['ep'] = w.get('ep', -1)
            results.append(m)
            dt = time.time() - t1
            if i % 5 == 0 or i == min(max_windows, len(windows)) - 1:
                print(f"  {label} {i+1}/{min(max_windows, len(windows))}: "
                      f"σ={m['sigma_max']:.4f} ρ={m['rho_max']:.4f} "
                      f"σ/ρ={m['sigma_rho_ratio']:.3f} ({dt:.1f}s)")
        return results

    # Trained at transitions
    trained_trans_results = {}
    for tname, wins in t_windows.items():
        print(f"\n  Trained @ {tname} ({len(wins)} episodes):")
        trained_trans_results[tname] = compute_ftle_for_windows(
            trained_jrssm, trained_h, wins, label=tname, max_windows=20)

    # Trained at non-transitions (sample 15)
    print(f"\n  Trained @ non-transitions ({min(15, len(nt_windows))} windows):")
    rng = np.random.RandomState(42)
    nt_sample = [nt_windows[i] for i in rng.choice(len(nt_windows),
                 min(15, len(nt_windows)), replace=False)]
    trained_nontrans = compute_ftle_for_windows(
        trained_jrssm, trained_h, nt_sample, label="non-trans", max_windows=15)

    # Untrained at transitions + non-transitions (3 seeds)
    untrained_trans_results = {t: [] for t in KEY_TRANSITIONS}
    untrained_nontrans = []

    for si, (ud, (tw, ntw)) in enumerate(zip(untrained_data_all, ut_windows_all)):
        seed = ud['seed']
        jrssm = JacobianRSSM(ud['weights'])
        for tname, wins in tw.items():
            print(f"\n  Untrained (seed={seed}) @ {tname} ({min(5, len(wins))} eps):")
            res = compute_ftle_for_windows(
                jrssm, ud['h_t'], wins, label=f"s{seed}", max_windows=4)
            untrained_trans_results[tname].extend(res)

        print(f"\n  Untrained (seed={seed}) @ non-transitions (5 windows):")
        nt_s = [ntw[i] for i in rng.choice(len(ntw), min(5, len(ntw)), replace=False)]
        res = compute_ftle_for_windows(
            jrssm, ud['h_t'], nt_s, label=f"nt-s{seed}", max_windows=5)
        untrained_nontrans.extend(res)

    # ── Step 4: Analysis ──────────────────────────────────────────────
    print("\n" + "=" * 72)
    print("RESULTS")
    print("=" * 72)

    def extract_ratios(results):
        return [r['sigma_rho_ratio'] for r in results]

    def extract_sigmas(results):
        return [r['sigma_max'] for r in results]

    def extract_rhos(results):
        return [r['rho_max'] for r in results]

    # 2×2 table
    trained_trans_all_ratios = []
    for tname in KEY_TRANSITIONS:
        trained_trans_all_ratios.extend(extract_ratios(trained_trans_results[tname]))

    untrained_trans_all_ratios = []
    for tname in KEY_TRANSITIONS:
        untrained_trans_all_ratios.extend(extract_ratios(untrained_trans_results[tname]))

    trained_nt_ratios = extract_ratios(trained_nontrans)
    untrained_nt_ratios = extract_ratios(untrained_nontrans)

    print(f"\n{'':20s} {'Transition':>20s}  {'Non-transition':>20s}")
    print(f"{'':20s} {'─'*20}  {'─'*20}")
    for label, t_rats, nt_rats in [
        ("Trained", trained_trans_all_ratios, trained_nt_ratios),
        ("Untrained", untrained_trans_all_ratios, untrained_nt_ratios)
    ]:
        tm = np.mean(t_rats) if t_rats else float('nan')
        ts = np.std(t_rats) if t_rats else float('nan')
        nm = np.mean(nt_rats) if nt_rats else float('nan')
        ns = np.std(nt_rats) if nt_rats else float('nan')
        print(f"  {label:18s} {tm:.4f} ± {ts:.4f}       {nm:.4f} ± {ns:.4f}")

    # Per-transition trained results (20 episodes)
    print(f"\n{'─'*72}")
    print("Per-transition results (trained, 20 episodes):")
    print(f"{'Trans':>12} {'N':>4} {'ρ_max':>16} {'σ_max':>16} {'σ/ρ':>16} "
          f"{'Henrici':>12} {'95% CI σ/ρ':>20}")

    output = {"trained": {}, "untrained": {}, "comparison": {}}

    for tname in KEY_TRANSITIONS:
        res = trained_trans_results[tname]
        rhos = extract_rhos(res)
        sigmas = extract_sigmas(res)
        ratios = extract_ratios(res)
        hen = [r['mean_henrici'] for r in res]
        ci = bootstrap_ci(ratios) if len(ratios) >= 3 else (float('nan'), float('nan'))

        print(f"  {tname:>10} {len(res):>4} "
              f"{np.mean(rhos):.4f}±{np.std(rhos):.4f} "
              f"{np.mean(sigmas):.4f}±{np.std(sigmas):.4f} "
              f"{np.mean(ratios):.4f}±{np.std(ratios):.4f} "
              f"{np.mean(hen):.4f}±{np.std(hen):.4f} "
              f"[{ci[0]:.4f}, {ci[1]:.4f}]")

        output["trained"][tname] = dict(
            n=len(res), depth=carry_depth(int(tname.split('_')[0])),
            rho_max=dict(mean=float(np.mean(rhos)), std=float(np.std(rhos)),
                         values=rhos),
            sigma_max=dict(mean=float(np.mean(sigmas)), std=float(np.std(sigmas)),
                           values=sigmas),
            sigma_rho=dict(mean=float(np.mean(ratios)), std=float(np.std(ratios)),
                           ci95=list(ci), values=ratios),
            henrici=dict(mean=float(np.mean(hen)), std=float(np.std(hen))),
        )

    # Untrained per-transition
    print(f"\n{'─'*72}")
    print("Per-transition results (untrained, 3 seeds × 5 eps):")
    for tname in KEY_TRANSITIONS:
        res = untrained_trans_results[tname]
        rhos = extract_rhos(res)
        sigmas = extract_sigmas(res)
        ratios = extract_ratios(res)
        hen = [r['mean_henrici'] for r in res]
        ci = bootstrap_ci(ratios) if len(ratios) >= 3 else (float('nan'), float('nan'))
        print(f"  {tname:>10} {len(res):>4} "
              f"{np.mean(rhos):.4f}±{np.std(rhos):.4f} "
              f"{np.mean(sigmas):.4f}±{np.std(sigmas):.4f} "
              f"{np.mean(ratios):.4f}±{np.std(ratios):.4f} "
              f"{np.mean(hen):.4f}±{np.std(hen):.4f} "
              f"[{ci[0]:.4f}, {ci[1]:.4f}]")

        output["untrained"][tname] = dict(
            n=len(res),
            sigma_rho=dict(mean=float(np.mean(ratios)), std=float(np.std(ratios)),
                           ci95=list(ci), values=ratios),
            rho_max=dict(mean=float(np.mean(rhos)), std=float(np.std(rhos))),
            sigma_max=dict(mean=float(np.mean(sigmas)), std=float(np.std(sigmas))),
            henrici=dict(mean=float(np.mean(hen)), std=float(np.std(hen))),
        )

    # Non-transition summaries
    output["trained"]["non_transition"] = dict(
        n=len(trained_nontrans),
        sigma_rho=dict(mean=float(np.mean(trained_nt_ratios)),
                       std=float(np.std(trained_nt_ratios)),
                       values=trained_nt_ratios),
    )
    output["untrained"]["non_transition"] = dict(
        n=len(untrained_nontrans),
        sigma_rho=dict(mean=float(np.mean(untrained_nt_ratios)),
                       std=float(np.std(untrained_nt_ratios)),
                       values=untrained_nt_ratios),
    )

    # ── Statistical tests ─────────────────────────────────────────────
    print(f"\n{'─'*72}")
    print("Statistical tests:")

    from scipy.stats import mannwhitneyu, ttest_1samp, ttest_ind

    # Test 1: Mode B ρ < 1.0 (one-sample t-test)
    mb_rhos = extract_rhos(trained_trans_results['7_to_8'])
    t_stat, p_val = ttest_1samp(mb_rhos, 1.0)
    p_one = p_val / 2 if t_stat < 0 else 1 - p_val / 2
    print(f"  Mode B ρ < 1.0: t={t_stat:.3f}, p={p_one:.6f} (one-tailed), "
          f"mean={np.mean(mb_rhos):.4f}")
    output["comparison"]["modeB_rho_less_1"] = dict(
        t=float(t_stat), p_one_tailed=float(p_one), mean=float(np.mean(mb_rhos)))

    # Test 2: Mode A vs Mode B σ/ρ
    ma_ratios = extract_ratios(trained_trans_results['3_to_4']) + \
                extract_ratios(trained_trans_results['11_to_12'])
    mb_ratios = extract_ratios(trained_trans_results['7_to_8'])
    U, p_u = mannwhitneyu(mb_ratios, ma_ratios, alternative='greater')
    d = cohens_d(mb_ratios, ma_ratios)
    print(f"  Mode B σ/ρ > Mode A σ/ρ: U={U:.0f}, p={p_u:.6f}, Cohen's d={d:.3f}")
    output["comparison"]["modeB_vs_modeA_ratio"] = dict(
        U=float(U), p=float(p_u), cohens_d=d,
        modeA_mean=float(np.mean(ma_ratios)), modeB_mean=float(np.mean(mb_ratios)))

    # Test 3: Trained transitions vs untrained transitions (σ/ρ)
    U2, p_u2 = mannwhitneyu(trained_trans_all_ratios, untrained_trans_all_ratios,
                             alternative='greater')
    d2 = cohens_d(trained_trans_all_ratios, untrained_trans_all_ratios)
    print(f"  Trained > Untrained at transitions: U={U2:.0f}, p={p_u2:.6f}, "
          f"Cohen's d={d2:.3f}")
    output["comparison"]["trained_vs_untrained_transitions"] = dict(
        U=float(U2), p=float(p_u2), cohens_d=d2,
        trained_mean=float(np.mean(trained_trans_all_ratios)),
        untrained_mean=float(np.mean(untrained_trans_all_ratios)))

    # Test 4: Interaction effect (trained × transition)
    # Compare (trained_trans - trained_nontrans) vs (untrained_trans - untrained_nontrans)
    trained_diff = np.mean(trained_trans_all_ratios) - np.mean(trained_nt_ratios)
    untrained_diff = np.mean(untrained_trans_all_ratios) - np.mean(untrained_nt_ratios)
    interaction = trained_diff - untrained_diff
    print(f"  Interaction (trained×transition): {interaction:.4f}")
    print(f"    Trained:   trans={np.mean(trained_trans_all_ratios):.4f}, "
          f"nontrans={np.mean(trained_nt_ratios):.4f}, diff={trained_diff:.4f}")
    print(f"    Untrained: trans={np.mean(untrained_trans_all_ratios):.4f}, "
          f"nontrans={np.mean(untrained_nt_ratios):.4f}, diff={untrained_diff:.4f}")
    output["comparison"]["interaction"] = dict(
        value=float(interaction),
        trained_diff=float(trained_diff), untrained_diff=float(untrained_diff))

    # Test 5: per-transition trained vs untrained
    for tname in KEY_TRANSITIONS:
        tr = extract_ratios(trained_trans_results[tname])
        ur = extract_ratios(untrained_trans_results[tname])
        if len(tr) >= 3 and len(ur) >= 3:
            U3, p3 = mannwhitneyu(tr, ur, alternative='greater')
            d3 = cohens_d(tr, ur)
            print(f"  {tname} trained > untrained: U={U3:.0f}, p={p3:.6f}, d={d3:.3f}")
            output["comparison"][f"{tname}_trained_vs_untrained"] = dict(
                U=float(U3), p=float(p3), cohens_d=d3)

    # ── Step 5: Figures ───────────────────────────────────────────────
    print(f"\n[Step 5] Generating figures...")

    # Figure 1: 2×2 bar chart
    fig, ax = plt.subplots(figsize=(6, 4.5))
    x = np.array([0, 1])
    width = 0.35

    vals = [
        [np.mean(trained_trans_all_ratios), np.mean(trained_nt_ratios)],
        [np.mean(untrained_trans_all_ratios), np.mean(untrained_nt_ratios)]
    ]
    errs = [
        [np.std(trained_trans_all_ratios) / np.sqrt(len(trained_trans_all_ratios)),
         np.std(trained_nt_ratios) / np.sqrt(max(len(trained_nt_ratios), 1))],
        [np.std(untrained_trans_all_ratios) / np.sqrt(max(len(untrained_trans_all_ratios), 1)),
         np.std(untrained_nt_ratios) / np.sqrt(max(len(untrained_nt_ratios), 1))]
    ]

    bars1 = ax.bar(x - width / 2, vals[0], width, yerr=errs[0], capsize=4,
                   label='Trained', color='#2c3e50', edgecolor='black', linewidth=0.5)
    bars2 = ax.bar(x + width / 2, vals[1], width, yerr=errs[1], capsize=4,
                   label='Untrained', color='#bdc3c7', edgecolor='black', linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels(['Carry Transitions', 'Non-transitions'])
    ax.set_ylabel('$\\sigma_{\\max} / \\rho_{\\max}$ ratio')
    ax.set_title('Non-Normal Amplification: Trained vs Untrained', fontweight='bold')
    ax.legend()
    ax.axhline(1.0, color='red', ls='--', alpha=0.3, label='No amplification')

    # Add significance annotation if trained > untrained at transitions
    if p_u2 < 0.05:
        y_max = max(vals[0][0] + errs[0][0], vals[1][0] + errs[1][0])
        ax.annotate('*' * (1 + (p_u2 < 0.01) + (p_u2 < 0.001)),
                    xy=(0, y_max + 0.02), ha='center', fontsize=14, fontweight='bold')

    fig.tight_layout()
    fig.savefig(FIG_DIR / 'fig_untrained_baseline.png')
    plt.close(fig)
    print(f"  Saved: fig_untrained_baseline.png")

    # Figure 2: Per-transition comparison (trained 20ep with CIs)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))

    # Panel A: ρ_max comparison
    for i, tname in enumerate(KEY_TRANSITIONS):
        label = tname.replace('_to_', '→')
        tr = extract_rhos(trained_trans_results[tname])
        ur = extract_rhos(untrained_trans_results[tname])
        ax1.bar(i - 0.15, np.mean(tr), 0.3, yerr=np.std(tr),
                color='#2c3e50', edgecolor='black', linewidth=0.5, capsize=3)
        ax1.bar(i + 0.15, np.mean(ur), 0.3, yerr=np.std(ur),
                color='#bdc3c7', edgecolor='black', linewidth=0.5, capsize=3)
        ax1.text(i, -0.03, label, ha='center', fontsize=9, transform=ax1.get_xaxis_transform())

    ax1.axhline(1.0, color='red', ls='--', alpha=0.3)
    ax1.set_ylabel('Per-step $\\rho_{\\max}$')
    ax1.set_title('Spectral Radius')
    ax1.set_xticks([])
    ax1.legend(['', 'Trained', 'Untrained'], loc='upper left', fontsize=8)

    # Panel B: σ/ρ comparison
    for i, tname in enumerate(KEY_TRANSITIONS):
        label = tname.replace('_to_', '→')
        tr = extract_ratios(trained_trans_results[tname])
        ur = extract_ratios(untrained_trans_results[tname])
        ax2.bar(i - 0.15, np.mean(tr), 0.3, yerr=np.std(tr),
                color='#2c3e50', edgecolor='black', linewidth=0.5, capsize=3)
        ax2.bar(i + 0.15, np.mean(ur), 0.3, yerr=np.std(ur),
                color='#bdc3c7', edgecolor='black', linewidth=0.5, capsize=3)
        ax2.text(i, -0.03, label, ha='center', fontsize=9, transform=ax2.get_xaxis_transform())

    ax2.axhline(1.0, color='red', ls='--', alpha=0.3)
    ax2.set_ylabel('$\\sigma_{\\max} / \\rho_{\\max}$')
    ax2.set_title('Non-Normal Amplification Factor')
    ax2.set_xticks([])

    fig.suptitle('Trained vs Untrained RSSM: FTLE Analysis', fontweight='bold')
    fig.tight_layout()
    fig.savefig(FIG_DIR / 'fig_untrained_per_transition.png')
    plt.close(fig)
    print(f"  Saved: fig_untrained_per_transition.png")

    # ── Step 6: Save ──────────────────────────────────────────────────
    # Clean up non-serializable values
    def clean_for_json(d):
        if isinstance(d, dict):
            return {k: clean_for_json(v) for k, v in d.items()}
        if isinstance(d, list):
            return [clean_for_json(v) for v in d]
        if isinstance(d, (np.floating, np.integer)):
            return float(d)
        return d

    output = clean_for_json(output)
    with open(OUT_DIR / 'untrained_baseline_ftle.json', 'w') as f:
        json.dump(output, f, indent=2)
    print(f"\n  Saved: {OUT_DIR / 'untrained_baseline_ftle.json'}")

    total_time = time.time() - t0
    print(f"\nDONE. Total time: {total_time:.0f}s ({total_time/60:.1f} min)")

    # ── Summary verdict ───────────────────────────────────────────────
    print(f"\n{'='*72}")
    print("VERDICT")
    print(f"{'='*72}")
    t_mean = np.mean(trained_trans_all_ratios)
    u_mean = np.mean(untrained_trans_all_ratios)
    if t_mean > u_mean * 1.1 and p_u2 < 0.05:
        print(f"  CONFIRMED: Trained σ/ρ ({t_mean:.3f}) > Untrained σ/ρ ({u_mean:.3f})")
        print(f"  Non-normal amplification is a LEARNED strategy, not architectural artifact.")
    elif abs(t_mean - u_mean) / max(u_mean, 0.01) < 0.1:
        print(f"  WARNING: Trained σ/ρ ({t_mean:.3f}) ≈ Untrained σ/ρ ({u_mean:.3f})")
        print(f"  Non-normal amplification may be an ARCHITECTURAL artifact.")
    else:
        print(f"  INTERMEDIATE: Trained σ/ρ ({t_mean:.3f}) vs Untrained σ/ρ ({u_mean:.3f})")
        print(f"  Training amplifies non-normal dynamics but doesn't create them from scratch.")


if __name__ == "__main__":
    main()
