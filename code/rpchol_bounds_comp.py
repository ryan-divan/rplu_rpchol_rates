"""Reproduce the individual RPCholesky bounds-comparison plot assets.

Adapted from https://github.com/ma-gilles/rplu (``rpchol_bounds_comparison.py``
and ``rplu_bounds_comparison.py``, which produce Figure 3 of the RPLU paper).

Elementary symmetric polynomials are evaluated in log space because the
coefficients can underflow before the largest plotted rank.
"""

import argparse
import json
import math
import os
from pathlib import Path
import platform

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = REPOSITORY_ROOT / 'generated_figs'

# ----------------------------------------------------------------------------
# Style
# ----------------------------------------------------------------------------

COLORS = {
    'optimal': '#212121',
    'observed': '#009E73',
    'chen_double': '#D55E00',
    'new_rate': '#7B3294',
    'epperly_re': '#CC79A7',
}

PUB_RC = {
    'font.family': 'serif',
    'font.serif': ['Times', 'Times New Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'cm',
    'font.size': 15,
    'axes.titlesize': 16,
    'axes.labelsize': 15,
    'xtick.labelsize': 14,
    'ytick.labelsize': 14,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.top': True,
    'ytick.right': True,
    'lines.linewidth': 2.0,
    'lines.markersize': 6,
    'figure.dpi': 150,
    'savefig.dpi': 600,
    'axes.linewidth': 1.2,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linewidth': 0.8,
    'grid.linestyle': '-',
}


def sci(value, digits=1):
    """LaTeX scientific notation, e.g. 1.6 \\times 10^{-1}."""
    if value == 0:
        return '0'
    exp = int(np.floor(np.log10(abs(value))))
    mant = value / 10.0 ** exp
    if abs(mant - 1.0) < 10.0 ** -digits:
        return rf'10^{{{exp}}}'
    return rf'{mant:.{digits}f}\times 10^{{{exp}}}'


def use_pub_style():
    plt.rcParams.update(PUB_RC)


def finish_axes(ax):
    """Spine / tick cosmetics shared by every panel."""
    for spine in ax.spines.values():
        spine.set_linewidth(1.2)
        spine.set_color('#333333')
    ax.tick_params(width=1.2, length=6, direction='in', top=True, right=True)
    ax.tick_params(which='minor', width=0.8, length=3, direction='in',
                   top=True, right=True)


# ----------------------------------------------------------------------------
# Elementary symmetric polynomials in log space
# ----------------------------------------------------------------------------

def log_esp(values, s_max):
    """log e_s(values) for s = 0, ..., s_max, computed with the recursion

        e_s^{(j)} = e_s^{(j-1)} + v_j e_{s-1}^{(j-1)},

    carried out on logs so that the (extremely small) e_s do not underflow.
    Returns -inf where e_s = 0.
    """
    values = np.asarray(values, dtype=float)
    values = values[values > 0]
    s_max = int(min(s_max, len(values)))

    log_e = np.full(s_max + 1, -np.inf)
    log_e[0] = 0.0
    for j, v in enumerate(np.log(values), start=1):
        top = min(j, s_max)
        # descending update so that e_{s-1} is still the previous iterate
        log_e[1:top + 1] = np.logaddexp(log_e[1:top + 1], v + log_e[0:top])
    return log_e


def log_esp_moment_bound(log_e, s):
    """log of (s! e_s)^{1/s}, the right-hand side of Lemma 3.2 with s = k+1."""
    if s >= len(log_e) or not np.isfinite(log_e[s]):
        return -np.inf
    return (math.lgamma(s + 1.0) + log_e[s]) / s


# ----------------------------------------------------------------------------
# Bounds of Chen, Epperly, Tropp & Webber (RPCholesky)
# ----------------------------------------------------------------------------

def chen_doubling_bound(eigs, k):
    """Error doubling, [ChenEtAl2025, Lemma 5.5 / Thm 2.3]:

        E tr A^(k) <= 2^k tr(A - [[A]]_k).
    """
    if k >= len(eigs):
        return 0.0
    return float(2.0 ** k) * float(np.sum(eigs[k:]))


def _tails(eigs):
    """tail[r] = tr(A - [[A]]_r) = sum_{j>r} lambda_j, for r = 0..n."""
    tail = np.zeros(len(eigs) + 1)
    tail[:-1] = np.cumsum(eigs[::-1])[::-1]
    return tail


# Hyperparameter grid used by the original RPLU Figure 3 implementation for
# its (r, eps) theorem curves. Corollary 1.3 of Epperly (2026) assumes
# eps in (0, 1), so only that admissible portion is used below.
EPS_GRID = np.logspace(-3, 3, 241)


def _required_k_epperly_2026(r, eps):
    """Corollary 1.3 of arXiv:2608.20633v1, equation (1.4a)."""
    return (r / eps + 2.0 * r * np.sqrt(np.log(r))
            + r * np.log(1.0 / eps) + 2.3 * r)


def epperly_re_curve(eigs, ks):
    """Best Corollary 1.3 bound after the RPLU-style (r, eps) search.

    At every pivot count k, search all target ranks and admissible epsilon
    grid points, retaining the smallest certified value
    (1+eps) tr(A - [[A]]_r). Before any pair is feasible, residual
    monotonicity supplies the baseline tr(A).
    """
    eigs = np.asarray(eigs, dtype=float)
    ks = np.asarray(ks)
    tail = _tails(eigs)
    eps_grid = EPS_GRID[EPS_GRID < 1.0]
    rs = np.arange(1, len(eigs))

    req = np.empty((len(rs), len(eps_grid)))
    values = np.empty_like(req)
    for i, r in enumerate(rs):
        req[i, :] = [_required_k_epperly_2026(r, eps)
                     for eps in eps_grid]
        values[i, :] = (1.0 + eps_grid) * tail[r]

    bounds = np.full(len(ks), tail[0])
    best_r = np.zeros(len(ks), dtype=int)
    for t, k in enumerate(ks):
        feasible = req <= k
        if not feasible.any():
            continue
        masked = np.where(feasible, values, np.inf)
        flat = int(np.argmin(masked))
        candidate = float(masked.flat[flat])
        if candidate < bounds[t]:
            bounds[t] = candidate
            best_r[t] = rs[flat // len(eps_grid)]
    return bounds, best_r


# ----------------------------------------------------------------------------
# New bounds: symmetric-polynomial moment bound and its rate corollaries
# ----------------------------------------------------------------------------

def new_esp_curve(eigs, ks):
    """Lemma 3.2: E tr A^(k) <= ((k+1)! e_{k+1}(A))^{1/(k+1)}.

    This is the master bound; the rate corollaries below are relaxations of it.
    """
    ks = np.asarray(ks)
    log_e = log_esp(eigs, int(ks.max()) + 1)
    out = np.empty(len(ks))
    for t, k in enumerate(ks):
        out[t] = np.exp(log_esp_moment_bound(log_e, int(k) + 1))
    return out


A_GRID = np.concatenate([np.linspace(1.02, 3.0, 100), np.linspace(3.05, 12.0, 60)])
RHO_GRID = 1.0 - np.logspace(-3, np.log10(0.999), 240)


def new_rate_curve(eigs, ks):
    """Corollary 3.6, optimized over every admissible decay fit.

    Algebraic branch: if lambda_j <= C j^{-a} with a > 1 then
        E tr A^(k) <= C (pi e / (a sin(pi/a)))^a (k+1)^{1-a}.
    Geometric branch: if lambda_j <= C rho^{j-1} with 0 < rho < 1 then
        E tr A^(k) <= C (k+1) rho^{k/2} / (1 - rho).

    For a given spectrum both hypotheses hold for a whole family of (C, a) and
    (C, rho); we take the smallest resulting bound, i.e. the best statement the
    corollary can make about this matrix.  Returns (bound, branch label).
    """
    eigs = np.asarray(eigs, dtype=float)
    pos = eigs > 0
    j = np.arange(1, len(eigs) + 1)[pos]
    log_lam = np.log(eigs[pos])
    ks = np.asarray(ks, dtype=float)

    # --- algebraic: log C_a = max_j (log lambda_j + a log j)
    log_Ca = np.array([np.max(log_lam + a * np.log(j)) for a in A_GRID])
    pref = A_GRID * np.log(np.pi * np.e / (A_GRID * np.sin(np.pi / A_GRID)))
    alg = (log_Ca[:, None] + pref[:, None]
           + (1.0 - A_GRID)[:, None] * np.log(ks[None, :] + 1.0))

    # --- geometric: log C_rho = max_j (log lambda_j - (j-1) log rho)
    log_rho = np.log(RHO_GRID)
    log_Cr = np.array([np.max(log_lam - (j - 1) * lr) for lr in log_rho])
    geo = (log_Cr[:, None] + np.log(ks[None, :] + 1.0)
           + 0.5 * ks[None, :] * log_rho[:, None]
           - np.log1p(-RHO_GRID)[:, None])

    best_alg = alg.min(axis=0)
    best_geo = geo.min(axis=0)
    branch = np.where(best_alg <= best_geo, 'algebraic', 'geometric')
    return np.exp(np.minimum(best_alg, best_geo)), branch


def optimal_error(eigs, k):
    """tr(A - [[A]]_k)."""
    return 0.0 if k >= len(eigs) else float(np.sum(eigs[k:]))


# ----------------------------------------------------------------------------
# Sampling
# ----------------------------------------------------------------------------

def psd_from_eigenvalues(eigs, rng):
    """Random PSD matrix with the prescribed spectrum."""
    n = len(eigs)
    U, _ = np.linalg.qr(rng.standard_normal((n, n)))
    return (U * eigs) @ U.T


def run_rpchol(A, max_rank, rng):
    """One RPCholesky trajectory; returns tr A^(k) for k = 0, ..., max_rank."""
    n = A.shape[0]
    residual = A.copy()
    traces = [float(np.trace(residual))]

    for step in range(max_rank):
        diag = np.clip(np.diag(residual), 0.0, None)
        total = diag.sum()
        if total <= 1e-300:
            traces.extend([traces[-1]] * (max_rank - step))
            break
        pivot = rng.choice(n, p=diag / total)
        p = residual[pivot, pivot]
        if p <= 0:
            traces.extend([traces[-1]] * (max_rank - step))
            break
        col = residual[:, pivot].copy()
        residual -= np.outer(col, col) / p
        traces.append(max(float(np.trace(residual)), 0.0))

    return np.array(traces)


# ----------------------------------------------------------------------------
# Experiment and plotting
# ----------------------------------------------------------------------------

N = 200
N_RUNS = 30
SEED = 0
SUBDIR = 'rpchol_bounds_comp'


def decay_profiles(n=N):
    """Return (key, label, eigenvalues, maximum rank, y-floor) profiles."""
    j = np.arange(1, n + 1)
    out = []
    for rho, kmax, floor in [(0.90, 199, 1e-14), (0.40, 199, 1e-14),
                             (0.30, 160, 1e-14), (0.25, 175, 1e-14),
                             (0.20, 199, 1e-14)]:
        out.append((f'geom{rho:g}'.replace('.', ''),
                    rf'$\lambda_j = {rho}^{{\,j-1}}$',
                    rho ** (j - 1.0), kmax, floor))
    out.append(('alg2', r'$\lambda_j = j^{-2}$', j ** -2.0, 175, 1e-3))
    out.append(('alg4', r'$\lambda_j = j^{-4}$', j ** -4.0, 180, 1e-7))
    out.append(('alg8', r'$\lambda_j = j^{-8}$', j ** -8.0, 190, 1e-14))
    out.append(('alg3', r'$\lambda_j = j^{-3}$', j ** -3.0, 175, 1e-5))
    out.append(('alg5', r'$\lambda_j = j^{-5}$', j ** -5.0, 180, 1e-9))
    out.append(('alg1', r'$\lambda_j = j^{-1}$', j ** -1.0, 120, 1e-1))
    return out


def direct_rate_curve(key, ks):
    """Corollary bound using the exact decay profile displayed in the panel."""
    ks = np.asarray(ks, dtype=float)
    if key.startswith('alg'):
        alpha = float(key.removeprefix('alg'))
        return ((np.pi * np.e / (alpha * np.sin(np.pi / alpha))) ** alpha
                * (ks + 1.0) ** (1.0 - alpha))

    rho = {
        'geom09': 0.90,
        'geom04': 0.40,
        'geom02': 0.20,
    }[key]
    return (ks + 1.0) * rho ** (ks / 2.0) / (1.0 - rho)


def all_bounds(key, eigs, ks):
    bounds = {
        'optimal': np.array([optimal_error(eigs, k) for k in ks]),
        'chen_double': np.array([chen_doubling_bound(eigs, k) for k in ks]),
    }
    bounds['new_rate'] = direct_rate_curve(key, ks)
    bounds['epperly_re'], bounds['epperly_best_r'] = epperly_re_curve(eigs, ks)
    return bounds


def simulate(eigs, kmax, n_runs, rng):
    runs = np.array([
        run_rpchol(psd_from_eigenvalues(eigs, rng), kmax, rng)
        for _ in range(n_runs)
    ])
    return {
        'mean': runs.mean(axis=0).tolist(),
        'min': runs.min(axis=0).tolist(),
        'max': runs.max(axis=0).tolist(),
        'all': runs.tolist(),
    }


SERIES = [
    ('optimal', '-', None, None),
    ('observed', '-', 'o', 6),
    ('chen_double', '--', '^', 8),
    ('new_rate', '--', 'D', 9),
    ('epperly_re', '-.', 'P', 10),
]
ZORDER = {'optimal': 6, 'observed': 7, 'chen_double': 3,
          'new_rate': 5, 'epperly_re': 4}


def plot_panel(ax, ks, curves, band, floor, scale='semilogy', ceiling=1e3):
    """Draw one decay profile."""
    for key, linestyle, marker, every in SERIES:
        values = np.asarray(curves[key], dtype=float)
        visible = np.isfinite(values) & (values > 0)
        if scale == 'loglog':
            visible &= ks > 0
        if not visible.any():
            continue
        plot = ax.loglog if scale == 'loglog' else ax.semilogy
        plot(ks[visible], values[visible], linestyle,
             color=COLORS[key], marker=marker, markevery=every,
             markersize=7.5, markeredgecolor='white', markeredgewidth=0.9,
             linewidth=3.0 if key == 'optimal' else 2.7,
             zorder=ZORDER[key])

    lo, hi = band
    ax.fill_between(ks, np.maximum(lo, floor * 1e-2), hi,
                    color=COLORS['observed'], alpha=0.18, zorder=1, lw=0)
    ax.set_xlim(1 if scale == 'loglog' else ks[0], ks[-1])
    ax.set_ylim(floor, ceiling)
    finish_axes(ax)


def legend_handles():
    handles = {}
    for key, linestyle, marker, _ in SERIES:
        handles[key] = Line2D(
            [], [], color=COLORS[key], linestyle=linestyle,
            marker=marker, markersize=7.5, markeredgecolor='white',
            markeredgewidth=0.9,
            linewidth=3.0 if key == 'optimal' else 2.7,
        )
    labels = [
        ('observed', 'Observed'),
        ('new_rate', 'Corollary 3.3'),
        ('chen_double', 'Chen et al. Lemma 5.5'),
        ('epperly_re', 'Epperly Corollary 1.3'),
        ('optimal', 'Optimal (SVD)'),
    ]
    ordered = []
    for key, label in labels:
        handles[key].set_label(label)
        ordered.append(handles[key])
    return ordered


def save_png(fig, filename, output_dir):
    """Replace one named PNG without cleaning other output-directory files."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / filename
    fig.savefig(path, dpi=200, bbox_inches='tight', facecolor='white',
                edgecolor='none')
    plt.close(fig)
    print(f'  saved {os.path.relpath(path, REPOSITORY_ROOT)}')


def plot_results(payload, output_dir):
    use_pub_style()
    for key, profile in payload['profiles'].items():
        ks = np.asarray(profile['ranks'])
        curves = dict(profile['bounds'], observed=profile['observed']['mean'])
        fig, ax = plt.subplots(figsize=(6.0, 4.6))
        plot_panel(ax, ks, curves,
                   (profile['observed']['min'], profile['observed']['max']),
                   profile['floor'], scale=profile['scale'])
        ax.tick_params(axis='both', which='major', labelsize=18)
        fig.tight_layout(pad=0.4)
        save_png(fig, f'{key}.png', output_dir)

    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    ax.axis('off')
    ax.legend(handles=legend_handles(), loc='center left', ncol=1,
              frameon=False, prop={'size': 17, 'weight': 'semibold'},
              handlelength=2.6, handletextpad=0.65, labelspacing=0.55,
              borderaxespad=0)
    fig.tight_layout(pad=0.02)
    save_png(fig, 'legend.png', output_dir)


def main(quick=False, output_dir=FIG_DIR / SUBDIR,
         results=None, plot_only=False):
    output_dir = Path(output_dir)
    results = Path(results) if results is not None else output_dir / f'{SUBDIR}.json'
    if plot_only:
        with results.open() as handle:
            payload = json.load(handle)
        plot_results(payload, output_dir)
        return

    rng = np.random.default_rng(SEED)
    n_runs = 5 if quick else N_RUNS
    selected = {'alg2', 'alg4', 'alg8', 'geom09', 'geom04', 'geom02'}
    profiles = [profile for profile in decay_profiles()
                if profile[0] in selected]
    payload = {
        'parameters': {
            'seed': SEED, 'n': N, 'n_runs': n_runs, 'quick': quick,
            'cases': [profile[0] for profile in profiles],
            'python': platform.python_version(),
            'numpy': np.__version__,
            'matplotlib': plt.matplotlib.__version__,
            'rng': type(rng.bit_generator).__name__,
        },
        'profiles': {},
    }
    for key, label, eigs, kmax, floor in profiles:
        print(f'[{key}] {label}', flush=True)
        ks = np.arange(0, kmax + 1)
        curves = all_bounds(key, eigs, ks)
        observed = simulate(eigs, kmax, n_runs, rng)
        payload['profiles'][key] = {
            'label': label, 'eigenvalues': eigs.tolist(),
            'ranks': ks.tolist(), 'kmax': kmax, 'floor': floor,
            'scale': 'loglog' if key.startswith('alg') else 'semilogy',
            'bounds': {name: values.tolist() for name, values in curves.items()},
            'observed': observed,
        }
        # Checkpoint every completed profile, including every trial trajectory.
        results.parent.mkdir(parents=True, exist_ok=True)
        temporary = results.with_suffix(results.suffix + '.tmp')
        with temporary.open('w') as handle:
            json.dump(payload, handle, allow_nan=False)
            handle.write('\n')
        temporary.replace(results)
        k_probe = min(kmax, 50)
        print(f'   at k={k_probe}:  optimal {curves["optimal"][k_probe]:.3e}'
              f' | observed {observed["mean"][k_probe]:.3e}'
              f' | Chen doubling {curves["chen_double"][k_probe]:.3e}'
              f' | new rate {curves["new_rate"][k_probe]:.3e}')
    print(f'  saved {results}')
    plot_results(payload, output_dir)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--quick', action='store_true', help='fewer trials')
    parser.add_argument('--output-dir', type=Path,
                        default=FIG_DIR / SUBDIR,
                        help='directory for PNG assets and the default JSON file')
    parser.add_argument('--results', type=Path,
                        help='JSON path to write, or read with --plot-only')
    parser.add_argument('--plot-only', action='store_true',
                        help='regenerate PNG assets from JSON without rerunning trials')
    main(**vars(parser.parse_args()))
