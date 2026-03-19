#!/usr/bin/env python3
"""Comprehensive verification of dual-mode computation claims (Tasks 1-4)."""

import json, time, numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
import scipy.linalg
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DETER_DIM = 512
STOCH_DIM, STOCH_CLASSES, STOCH_FLAT = 32, 32, 1024
LN_EPS = 1e-3
GRU_UPDATE_BIAS = -1.0
JAC_EPS = 1e-4

# Update these paths to match your local setup (see code/README.md)
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
WEIGHTS_DIR = REPO_ROOT / "checkpoints" / "exported"
BATTERY_PATH = REPO_ROOT / "data" / "battery.npz"
OUT_DIR = REPO_ROOT / "artifacts"
FIG_DIR = REPO_ROOT / "figures"

BIT_SHORT = ['1s', '2s', '4s', '8s']
BIT_COLORS = ['#e74c3c', '#2ecc71', '#3498db', '#f39c12']

# Episodes for Jacobian computation per transition
JAC_EPISODES = {'3_to_4': 8, '7_to_8': 8, '11_to_12': 8,
                '1_to_2': 3, '5_to_6': 3, '9_to_10': 3, '13_to_14': 3}
DEFAULT_JAC_EPS = 1
KEY_TRANSITIONS = {'3_to_4', '7_to_8', '11_to_12'}  # Full nonnormality only for these

def _sigmoid(x): return 1 / (1 + np.exp(-np.clip(x, -20, 20)))
def _ln(x, w, b):
    m, v = x.mean(), x.var()
    return (x - m) / np.sqrt(v + LN_EPS) * w + b
def _ln_batch(x, w, b):
    m = x.mean(axis=0, keepdims=True)
    v = x.var(axis=0, keepdims=True)
    return (x - m) / np.sqrt(v + LN_EPS) * w[:, None] + b[:, None]
def _silu(x): return x * _sigmoid(x)
def _argmax_oh(logits):
    oh = np.zeros(STOCH_FLAT, dtype=np.float32)
    for i in range(STOCH_DIM):
        oh[i * STOCH_CLASSES + np.argmax(logits[i])] = 1.0
    return oh
def carry_depth(n):
    d = 0
    while n & 1: d += 1; n >>= 1
    return d

class FastRSSM:
    def __init__(self, w):
        self.w = w
        self.num_actions = w["img_in_w"].shape[1] - STOCH_FLAT
    def h_in(self, stoch, action=0):
        w = self.w
        act = np.zeros(self.num_actions, dtype=np.float32)
        act[int(action)] = 1.0
        return _silu(_ln(w["img_in_w"] @ np.concatenate([stoch, act]),
                         w["img_in_norm_w"], w["img_in_norm_b"]))
    def prior_stoch(self, deter):
        w = self.w
        h = _silu(_ln(w["img_out_w"] @ deter, w["img_out_norm_w"], w["img_out_norm_b"]))
        logits = (w["imgs_stat_w"] @ h + w["imgs_stat_b"]).reshape(STOCH_DIM, STOCH_CLASSES)
        return _argmax_oh(logits)
    def gru_gates(self, h_in, deter):
        w = self.w
        out = _ln(w["gru_w"] @ np.concatenate([h_in, deter]), w["gru_norm_w"], w["gru_norm_b"])
        N = DETER_DIM
        reset = _sigmoid(out[:N])
        cand = np.tanh(reset * out[N:2*N])
        update = _sigmoid(out[2*N:] + GRU_UPDATE_BIAS)
        new = (update * cand + (1 - update) * deter).astype(np.float32)
        return new, update, reset, cand
    def gru(self, h_in, deter):
        w = self.w
        out = _ln(w["gru_w"] @ np.concatenate([h_in, deter]), w["gru_norm_w"], w["gru_norm_b"])
        N = DETER_DIM
        reset = _sigmoid(out[:N])
        cand = np.tanh(reset * out[N:2*N])
        update = _sigmoid(out[2*N:] + GRU_UPDATE_BIAS)
        return (update * cand + (1 - update) * deter).astype(np.float32)

def load_weights():
    p = WEIGHTS_DIR
    with open(p / "dreamer_manifest.json") as f: manifest = json.load(f)
    with open(p / "dreamer_weights.bin", "rb") as f: raw = f.read()
    w = {}
    for name, e in manifest["tensors"].items():
        w[name] = np.frombuffer(raw, dtype="<f4", count=e["length"],
                                offset=e["offset"]).copy().reshape(e["shape"])
    return w

def fit_probes(h_t, bits):
    coefs, accs = [], []
    for b in range(4):
        m = LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs")
        m.fit(h_t, bits[:, b].astype(int))
        accs.append(float((m.predict(h_t) == bits[:, b].astype(int)).mean()))
        c = m.coef_[0].astype(np.float32)
        coefs.append(c / (np.linalg.norm(c) + 1e-30))
    return coefs, accs

def compute_jacobian(rssm, deter, stoch):
    """Vectorized 512x512 Jacobian via batched forward finite differences."""
    N = DETER_DIM
    w = rssm.w
    hin = rssm.h_in(stoch)
    h_base = rssm.gru(hin, deter)
    # Batch perturbations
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

def nonnormality(J, full=False):
    """Non-normality metrics for a single Jacobian.
    full=True: compute all 5 metrics (expensive). full=False: just rho + sigma_max."""
    Jd = J.astype(np.float64)
    sv = np.linalg.svd(Jd, compute_uv=False)
    sigma_max = float(sv[0])
    if not full:
        evals = np.linalg.eigvals(Jd)
        rho = float(np.max(np.abs(evals)))
        return dict(rho=rho, sigma_max=sigma_max, gap=sigma_max - rho,
                    kappa_V=float('nan'), num_abs=float('nan'), henrici=float('nan'))
    # Full: single eig call gives eigenvalues + eigenvectors
    evals, V = np.linalg.eig(Jd)
    rho = float(np.max(np.abs(evals)))
    try: kappa = float(np.linalg.cond(V))
    except: kappa = float('nan')
    num_abs = float(np.max(np.linalg.eigvalsh((Jd + Jd.T) / 2)))
    T, _ = scipy.linalg.schur(Jd)
    T_up = np.triu(T, k=1)
    henrici = float(np.linalg.norm(T_up, 'fro') / (np.linalg.norm(Jd, 'fro') + 1e-30))
    return dict(rho=rho, sigma_max=sigma_max, gap=sigma_max - rho,
                kappa_V=min(kappa, 1e15), num_abs=num_abs, henrici=henrici)

def find_transitions(counts, episodes):
    """Find first instance of each n→n+1 transition in each episode."""
    result = {}
    for n in range(14):
        key = f"{n}_to_{n+1}"
        instances = []
        for ep in sorted(np.unique(episodes)):
            mask = episodes == ep
            ec = counts[mask]
            ei = np.where(mask)[0]
            for i in range(len(ec) - 1):
                if ec[i] == n and ec[i+1] == n + 1:
                    pre, post = 3, 10
                    s = max(0, i - pre)
                    e = min(len(ec), i + post)
                    instances.append(dict(ep=int(ep), gstart=int(ei[s]),
                                         gend=int(ei[min(e, len(ei)-1)]),
                                         tlocal=i - s, wlen=e - s))
                    break
        result[key] = dict(depth=carry_depth(n), from_b=format(n, '04b'),
                           to_b=format(n+1, '04b'), instances=instances)
    return result

def main():
    t0 = time.time()
    print("Loading data...")
    w = load_weights()
    rssm = FastRSSM(w)
    bat = np.load(BATTERY_PATH)
    h_t, counts, bits, episodes = bat['h_t'], bat['counts'], bat['bits'], bat['episode_ids']
    print(f"  h_t: {h_t.shape}, {len(np.unique(episodes))} episodes")

    print("Fitting probes...")
    probes, accs = fit_probes(h_t, bits)
    dim_assign = np.argmax(np.abs(np.array(probes)), axis=0)
    print(f"  Accuracies: {[f'{a:.4f}' for a in accs]}")

    # Baseline gates
    print("Computing baseline gates...")
    idle = np.array([i for i in range(1, len(counts)-1)
                     if counts[i] == counts[i-1] == counts[i+1]])
    rng = np.random.RandomState(42)
    idle = idle[rng.choice(len(idle), min(500, len(idle)), replace=False)]
    bl_updates = []
    for idx in idle:
        s = rssm.prior_stoch(h_t[idx])
        hi = rssm.h_in(s)
        _, u, _, _ = rssm.gru_gates(hi, h_t[idx])
        bl_updates.append(u)
    bl_mean = np.mean(bl_updates, axis=0)
    bl_per_bit = [float(bl_mean[dim_assign == b].mean()) for b in range(4)]
    print(f"  Baseline gate: {bl_mean.mean():.4f}")

    # Verify vectorized Jacobian
    print("Verifying vectorized Jacobian...")
    th = h_t[100]
    ts = rssm.prior_stoch(th)
    J_fast = compute_jacobian(rssm, th, ts)
    hi = rssm.h_in(ts)
    hb = rssm.gru(hi, th)
    thp = th.copy(); thp[0] += JAC_EPS
    hp = rssm.gru(hi, thp)
    diff = np.max(np.abs((hp - hb) / JAC_EPS - J_fast[:, 0]))
    print(f"  Max diff col 0: {diff:.2e} {'OK' if diff < 1e-3 else 'WARNING'}")

    # Find all transitions
    print("\nFinding transitions...")
    trans = find_transitions(counts, episodes)
    for k, v in trans.items():
        print(f"  {k}: depth={v['depth']}, {len(v['instances'])} episodes")

    # Main analysis loop
    results = {}
    total_jacs = 0

    for tkey in sorted(trans.keys()):
        info = trans[tkey]
        depth = info['depth']
        n_jac = JAC_EPISODES.get(tkey, DEFAULT_JAC_EPS)
        n_jac = min(n_jac, len(info['instances']))

        print(f"\n{'='*60}")
        print(f"{tkey} (depth={depth}, {info['from_b']}→{info['to_b']}, "
              f"gate={len(info['instances'])}ep, jac={n_jac}ep)")

        ep_results = []
        # Store per-step NN data for first jac episode (for figures)
        first_nn_steps = None

        for ei, inst in enumerate(info['instances']):
            do_jac = ei < n_jac
            sl = slice(inst['gstart'], inst['gend'] + 1)
            wh = h_t[sl]
            wc = counts[sl].tolist()
            tl = inst['tlocal']

            # Gate tracking
            per_bit_devs = []
            for idx in range(len(wh)):
                s = rssm.prior_stoch(wh[idx])
                hi = rssm.h_in(s)
                _, u, _, _ = rssm.gru_gates(hi, wh[idx])
                dev = u - bl_mean
                per_bit_devs.append([float(dev[dim_assign == b].mean()) for b in range(4)])

            # Sequentiality over carry window
            cs, ce = max(0, tl - 3), min(len(wh), tl + 4)
            cw_devs = per_bit_devs[cs:ce]
            n_part = min(depth + 1, 4)
            peak_steps = []
            for b in range(n_part):
                peak_steps.append(int(np.argmax([d[b] for d in cw_devs])))
            seq_range = max(peak_steps) - min(peak_steps) if len(peak_steps) > 1 else 0
            seq_std = float(np.std(peak_steps)) if len(peak_steps) > 1 else 0.0

            ep_data = dict(ep=inst['ep'],
                           seq_range=seq_range, seq_std=seq_std,
                           peak_steps=peak_steps)

            if do_jac:
                t1 = time.time()
                jacobians = []
                nn_steps = []
                do_full_nn = (tkey in KEY_TRANSITIONS) and (ei < 3)
                for idx in range(cs, ce):
                    s = rssm.prior_stoch(wh[idx])
                    J = compute_jacobian(rssm, wh[idx], s)
                    jacobians.append(J)
                    nn = nonnormality(J, full=do_full_nn)
                    nn_steps.append(nn)
                    total_jacs += 1

                if first_nn_steps is None:
                    first_nn_steps = nn_steps

                rho_max = max(nn['rho'] for nn in nn_steps)

                # FTLE
                M = np.eye(DETER_DIM, dtype=np.float64)
                for J in jacobians:
                    M = J.astype(np.float64) @ M
                S_vals = np.linalg.svd(M, compute_uv=False)
                sigma_max = float(S_vals[0])

                C = M.T @ M
                eigCG = np.maximum(np.linalg.eigvalsh(C), 1e-30)
                ftle = np.sort(np.log(eigCG) / (2 * len(jacobians)))[::-1]
                n_pos = int((ftle > 0).sum())

                # Aggregate NN
                mean_gap = float(np.mean([nn['gap'] for nn in nn_steps]))
                mean_kappa = float(np.mean([min(nn['kappa_V'], 1e10) for nn in nn_steps]))
                mean_nabs = float(np.mean([nn['num_abs'] for nn in nn_steps]))
                mean_hen = float(np.mean([nn['henrici'] for nn in nn_steps]))

                ep_data.update(dict(
                    rho_max=rho_max, sigma_max=sigma_max,
                    sigma_rho_ratio=sigma_max / max(rho_max, 1e-10),
                    n_pos_ftle=n_pos, max_ftle=float(ftle[0]),
                    top20_sv=S_vals[:20].tolist(),
                    top20_ftle=ftle[:20].tolist(),
                    mean_gap=mean_gap, mean_kappa=mean_kappa,
                    mean_nabs=mean_nabs, mean_henrici=mean_hen,
                    per_step_rho=[nn['rho'] for nn in nn_steps],
                    per_step_sigma=[nn['sigma_max'] for nn in nn_steps],
                    per_step_gap=[nn['gap'] for nn in nn_steps],
                    per_step_henrici=[nn['henrici'] for nn in nn_steps],
                ))

                dt = time.time() - t1
                if ei % 5 == 0 or ei == n_jac - 1:
                    print(f"  ep{inst['ep']:2d}: σ={sigma_max:.4f} ρ={rho_max:.4f} "
                          f"σ/ρ={sigma_max/max(rho_max,1e-10):.3f} "
                          f"npos={n_pos} seq={seq_range} ({dt:.1f}s)")

            ep_results.append(ep_data)

        # Aggregate
        jac_eps = [e for e in ep_results if 'sigma_max' in e]
        agg = dict(
            seq_range=f"{np.mean([e['seq_range'] for e in ep_results]):.2f}±"
                      f"{np.std([e['seq_range'] for e in ep_results]):.2f}",
            seq_std_mean=float(np.mean([e['seq_std'] for e in ep_results])),
        )
        if jac_eps:
            for k in ['sigma_max', 'rho_max', 'sigma_rho_ratio', 'n_pos_ftle',
                       'mean_gap', 'mean_kappa', 'mean_nabs', 'mean_henrici']:
                vals = [e[k] for e in jac_eps]
                agg[k] = f"{np.mean(vals):.4f}±{np.std(vals):.4f}"
                agg[f'{k}_mean'] = float(np.mean(vals))
                agg[f'{k}_std'] = float(np.std(vals))

        results[tkey] = dict(depth=depth, from_b=info['from_b'], to_b=info['to_b'],
                             n_gate=len(ep_results), n_jac=len(jac_eps),
                             agg=agg, episodes=ep_results,
                             first_nn_steps=first_nn_steps)

    # Summary table
    print("\n" + "="*110)
    print(f"{'Trans':>12} {'D':>2} {'ρ_max':>16} {'σ_max':>16} {'σ/ρ':>12} "
          f"{'N+':>8} {'Seq':>8} {'Henrici':>10} {'κ(V)':>12}")
    print("-"*110)
    summary = []
    for tkey in sorted(results.keys()):
        r = results[tkey]
        a = r['agg']
        if 'sigma_max' in a:
            row = dict(t=tkey, d=r['depth'], rho=a['rho_max'], sigma=a['sigma_max'],
                       ratio=a['sigma_rho_ratio'], npos=a['n_pos_ftle'],
                       seq=a['seq_range'], hen=a['mean_henrici'], kappa=a['mean_kappa'])
            summary.append(row)
            print(f"{tkey:>12} {r['depth']:>2} {a['rho_max']:>16} {a['sigma_max']:>16} "
                  f"{a['sigma_rho_ratio']:>12} {a['n_pos_ftle']:>8} "
                  f"{a['seq_range']:>8} {a['mean_henrici']:>10} {a['mean_kappa']:>12}")

    print(f"\nTotal Jacobians: {total_jacs}, Time: {time.time()-t0:.0f}s")

    # ─── FIGURES ───
    plt.rcParams.update({'font.size': 10, 'font.family': 'serif',
        'axes.spines.top': False, 'axes.spines.right': False,
        'figure.dpi': 300, 'savefig.dpi': 300, 'savefig.bbox': 'tight'})

    # Fig A: FTLE Resolution (ρ vs σ bar chart)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4))
    rows_sorted = sorted(summary, key=lambda r: (r['d'], int(r['t'].split('_')[0])))
    labels = [r['t'].replace('_to_', '→') for r in rows_sorted]
    rhos = [float(r['rho'].split('±')[0]) for r in rows_sorted]
    sigmas = [float(r['sigma'].split('±')[0]) for r in rows_sorted]
    rho_errs = [float(r['rho'].split('±')[1]) for r in rows_sorted]
    sigma_errs = [float(r['sigma'].split('±')[1]) for r in rows_sorted]
    colors = ['#c0392b' if '3_to_4' in r['t'] else '#2c3e50' if '7_to_8' in r['t']
              else '#7f8c8d' if '11_to_12' in r['t'] else '#bdc3c7' for r in rows_sorted]
    x = np.arange(len(labels))
    ax1.bar(x, rhos, yerr=rho_errs, color=colors, edgecolor='black', linewidth=0.5, capsize=2)
    ax1.axhline(1.0, color='red', ls='--', alpha=0.4)
    ax1.set_xticks(x); ax1.set_xticklabels(labels, rotation=45, ha='right', fontsize=7)
    ax1.set_ylabel('Per-step $\\rho_{max}$'); ax1.set_title('Per-Step Spectral Radius')
    ax2.bar(x, sigmas, yerr=sigma_errs, color=colors, edgecolor='black', linewidth=0.5, capsize=2)
    ax2.axhline(1.0, color='red', ls='--', alpha=0.4)
    ax2.set_xticks(x); ax2.set_xticklabels(labels, rotation=45, ha='right', fontsize=7)
    ax2.set_ylabel('FTLE $\\sigma_{max}$'); ax2.set_title('Cumulative Amplification (FTLE)')
    fig.suptitle('Per-Step Eigenvalues Miss Mode B', fontsize=13, fontweight='bold')
    fig.tight_layout()
    fig.savefig(FIG_DIR / 'fig_ftle_resolution.png')
    plt.close(fig)
    print(f"Saved: fig_ftle_resolution.png")

    # Fig D: σ_max vs carry depth scatter
    fig, ax = plt.subplots(figsize=(6, 4))
    jit = np.random.RandomState(42).uniform(-0.15, 0.15, len(summary))
    for i, r in enumerate(summary):
        sm = float(r['sigma'].split('±')[0])
        rm = float(r['rho'].split('±')[0])
        c = '#c0392b' if '3_to_4' in r['t'] else '#2c3e50' if '7_to_8' in r['t'] else '#7f8c8d'
        ax.scatter(r['d'] + jit[i], sm, c=c, s=60, zorder=5, edgecolor='black', linewidth=0.5)
        ax.scatter(r['d'] + jit[i], rm, c=c, s=40, marker='s', zorder=4, alpha=0.5)
        if any(k in r['t'] for k in ['3_to_4', '7_to_8', '11_to_12']):
            ax.annotate(r['t'].replace('_to_','→'), (r['d']+jit[i], sm),
                       textcoords='offset points', xytext=(5,5), fontsize=7)
    ax.axhline(1.0, color='gray', ls='--', alpha=0.4)
    ax.set_xlabel('Carry Depth'); ax.set_ylabel('Maximum Amplification')
    ax.set_xticks([0,1,2,3])
    ax.set_title('FTLE $\\sigma_{max}$ (circles) vs $\\rho_{max}$ (squares)', fontweight='bold')
    fig.tight_layout()
    fig.savefig(FIG_DIR / 'fig_ftle_all_transitions.png')
    plt.close(fig)
    print(f"Saved: fig_ftle_all_transitions.png")

    # Fig C: Non-normality per step for 3→4 vs 7→8
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4))
    for tkey, color, label in [('3_to_4','#c0392b','3→4'), ('7_to_8','#2c3e50','7→8')]:
        if tkey not in results or results[tkey]['first_nn_steps'] is None:
            continue
        nn = results[tkey]['first_nn_steps']
        steps = range(len(nn))
        ax1.plot(steps, [n['sigma_max'] for n in nn], 'o-', color=color,
                label=f'{label} $\\sigma_{{max}}$', markersize=4)
        ax1.plot(steps, [n['rho'] for n in nn], 's--', color=color,
                label=f'{label} $\\rho$', markersize=3, alpha=0.5)
        ax2.plot(steps, [n['henrici'] for n in nn], 'o-', color=color,
                label=label, markersize=4)
    ax1.axhline(1.0, color='gray', ls=':', alpha=0.4)
    ax1.set_xlabel('Step'); ax1.set_ylabel('Value')
    ax1.set_title('$\\sigma_{max}$ vs $\\rho$ Per Step'); ax1.legend(fontsize=7)
    ax2.set_xlabel('Step'); ax2.set_ylabel('Henrici Ratio')
    ax2.set_title('Non-Normality Over Time'); ax2.legend()
    fig.suptitle('Non-Normality Diagnostics', fontsize=13, fontweight='bold')
    fig.tight_layout()
    fig.savefig(FIG_DIR / 'fig_nonnormality.png')
    plt.close(fig)
    print(f"Saved: fig_nonnormality.png")

    # ─── SAVE ───
    # Strip large per-step arrays for JSON
    save = {}
    for tkey, r in results.items():
        save_eps = []
        for e in r['episodes']:
            se = {k: v for k, v in e.items()
                  if k not in ('per_step_rho', 'per_step_sigma', 'per_step_gap',
                               'per_step_henrici', 'top20_sv', 'top20_ftle')}
            save_eps.append(se)
        save[tkey] = dict(depth=r['depth'], from_b=r['from_b'], to_b=r['to_b'],
                          n_gate=r['n_gate'], n_jac=r['n_jac'],
                          agg=r['agg'], episodes=save_eps)

    with open(OUT_DIR / 'ftle_all_transitions.json', 'w') as f:
        json.dump(save, f, indent=2, default=str)
    print(f"\nSaved: {OUT_DIR / 'ftle_all_transitions.json'}")

    # Also save detailed non-normality for 3→4 and 7→8
    nn_detail = {}
    for tkey in ['3_to_4', '7_to_8']:
        if tkey in results and results[tkey]['first_nn_steps']:
            nn_detail[tkey] = results[tkey]['first_nn_steps']
        jac_eps = [e for e in results[tkey]['episodes'] if 'per_step_rho' in e]
        if jac_eps:
            nn_detail[f'{tkey}_all_per_step_rho'] = [e['per_step_rho'] for e in jac_eps]
            nn_detail[f'{tkey}_all_per_step_henrici'] = [e['per_step_henrici'] for e in jac_eps]
    with open(OUT_DIR / 'non_normality_analysis.json', 'w') as f:
        json.dump(nn_detail, f, indent=2, default=str)
    print(f"Saved: {OUT_DIR / 'non_normality_analysis.json'}")

    # Save extended gate tracking
    gate_ext = {}
    for tkey, r in results.items():
        gate_ext[tkey] = dict(
            depth=r['depth'],
            episodes=[dict(ep=e['ep'], seq_range=e['seq_range'],
                          seq_std=e['seq_std'], peak_steps=e['peak_steps'])
                     for e in r['episodes']]
        )
    with open(OUT_DIR / 'gate_tracking_extended.json', 'w') as f:
        json.dump(gate_ext, f, indent=2)
    print(f"Saved: {OUT_DIR / 'gate_tracking_extended.json'}")

    print(f"\nDONE. Total: {time.time()-t0:.0f}s, {total_jacs} Jacobians")

if __name__ == "__main__":
    main()
