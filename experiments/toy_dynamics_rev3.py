"""Revision 3: toy validation of the fixed-basis surrogate A = I_d - Q B Q^T (Section 6.2, Table 4,
Fig. 1 and Fig. A2). Replaces the analytical curves of figures/scripts/make_fig1_* and make_figA2_*
by simulated trajectories of the actual operator.

Protocol (exactly what the manuscript describes):
  d = 16, r = 4, K = 10 iterations, beta in {0.5, 1.0, 1.5, 2.0}, B = beta * I_r,
  N_TRIALS = 20 independent draws of (Q, c_0, x_perp_0) with numpy seed 2026.
  Experiment A (active subspace, noise-free): x_0 = Q c_0, c_k = Q^T x_k.
    * signed estimator lambda_hat = sum c_{k+1} c_k / sum c_k^2 (over the r coordinates)
    * magnitude |lambda_hat| = exp(slope) of the least-squares fit of log ||c_k|| on k, with R^2
      (beta = 1: one-step ratio ||c_1|| / ||c_0||, no regression; beta = 2: constant norm, R^2 undefined).
  Experiment B (full space, perturbed): x_0 = Q c_0 + x_perp_0 and x_{k+1} = A x_k + eps_k,
    eps_k ~ N(0, 1e-4 I_d); records ||x_par||, ||x_perp||, ||x||, the relative drift of the
    orthogonal norm, and the signed estimator on the perturbed active coordinates.

Usage: python experiments/toy_dynamics_rev3.py --output-dir outputs/toy_dynamics_rev3 \
           --fig-dir Revision3/Article_Rev3_Claude/figures/generated
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "figures"))
import style  # noqa: E402

D, R, K, N_TRIALS, SEED = 16, 4, 10, 20, 2026
NOISE_STD = 1e-2  # variance 1e-4
BETAS = [0.5, 1.0, 1.5, 2.0]


def random_basis(rng):
    Q, _ = np.linalg.qr(rng.standard_normal((D, R)))
    return Q


def signed_estimator(c):  # c: [K+1, r]
    return float(np.sum(c[1:] * c[:-1]) / np.sum(c[:-1] ** 2))


def magnitude_fit(norms, beta):
    if beta == 1.0:
        return float(norms[1] / norms[0]), None
    y = np.log(norms)
    k = np.arange(len(norms))
    slope, intercept = np.polyfit(k, y, 1)
    ss_res = np.sum((y - (slope * k + intercept)) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = None if ss_tot < 1e-20 else float(1 - ss_res / ss_tot)
    return float(np.exp(slope)), r2


def run(output_dir, fig_dir):
    os.makedirs(output_dir, exist_ok=True)
    rng = np.random.default_rng(SEED)
    summary = {"protocol": {"d": D, "r": R, "K": K, "n_trials": N_TRIALS, "seed": SEED,
                            "noise": "eps_k ~ N(0, 1e-4 I_d) per step (experiment B only)"},
               "per_beta": {}}
    example = {}
    for beta in BETAS:
        mags, r2s, signed, signed_noisy, perp_drift = [], [], [], [], []
        for t in range(N_TRIALS):
            Q = random_basis(rng)
            A = np.eye(D) - beta * Q @ Q.T
            # Experiment A
            c0 = rng.standard_normal(R)
            x = Q @ c0
            cs = [Q.T @ x]
            for _ in range(K):
                x = A @ x
                cs.append(Q.T @ x)
            cs = np.array(cs)
            signed.append(signed_estimator(cs))
            m, r2 = magnitude_fit(np.linalg.norm(cs, axis=1), beta)
            mags.append(m)
            if r2 is not None:
                r2s.append(r2)
            # Experiment B
            P = np.eye(D) - Q @ Q.T
            xp0 = P @ rng.standard_normal(D)
            x = Q @ rng.standard_normal(R) + xp0
            par, perp, full, cB = [], [], [], []
            for k in range(K + 1):
                par.append(np.linalg.norm(Q.T @ x)); perp.append(np.linalg.norm(P @ x))
                full.append(np.linalg.norm(x)); cB.append(Q.T @ x)
                if k < K:
                    x = A @ x + NOISE_STD * rng.standard_normal(D)
            perp = np.array(perp)
            perp_drift.append(float(np.max(np.abs(perp - perp[0])) / perp[0]))
            signed_noisy.append(signed_estimator(np.array(cB)))
            if t == 0:
                example[beta] = {"c": cs[:, 0] / cs[0, 0], "par": par, "perp": perp.tolist(), "full": full}
        summary["per_beta"][str(beta)] = {
            "theory_lambda": 1 - beta,
            "abs_lambda_hat_mean": float(np.mean(mags)), "abs_lambda_hat_sd": float(np.std(mags, ddof=1)),
            "magnitude_method": "one-step ratio" if beta == 1.0 else "log-linear regression",
            "r2_mean": float(np.mean(r2s)) if r2s else None, "r2_min": float(np.min(r2s)) if r2s else None,
            "signed_lambda_hat_mean": float(np.mean(signed)), "signed_lambda_hat_sd": float(np.std(signed, ddof=1)),
            "signed_lambda_hat_noisy_mean": float(np.mean(signed_noisy)),
            "signed_lambda_hat_noisy_sd": float(np.std(signed_noisy, ddof=1)),
            "orth_norm_rel_drift_max_noisy": float(np.max(perp_drift)),
        }
    with open(os.path.join(output_dir, "toy_summary_rev3.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # ---------- figures ----------
    style.set_springer_style()
    colors = [style.COLORS["contractive"], style.COLORS["active"], style.COLORS["full_stable"], style.COLORS["reference"]]
    kv = np.arange(K + 1)
    fig, axes = plt.subplots(1, 2, figsize=style.DOUBLE_COL)
    for beta, col in zip(BETAS, colors):
        axes[0].plot(kv, example[beta]["c"], color=col, marker="o", markersize=3,
                     ls="--" if beta == 2.0 else "-", lw=0.9 if beta == 2.0 else 1.4,
                     label=f"$\\beta={beta}$, $\\lambda={1 - beta:g}$")
    axes[0].axhline(0, color="black", lw=0.8, ls="--")
    axes[0].set_xlabel("Iteration $k$"); axes[0].set_ylabel("Signed active coordinate $c_k/c_0$")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2); style.add_panel_label(axes[0], "(a)")
    e = example[1.5]
    axes[1].plot(kv, e["par"], color=style.COLORS["active"], label="Active norm $\\|x_{k,\\parallel}\\|$")
    axes[1].plot(kv, e["perp"], color=style.COLORS["orthogonal"], ls="--", label="Orthogonal norm $\\|x_{k,\\perp}\\|$")
    axes[1].plot(kv, e["full"], color="black", label="Full norm $\\|x_k\\|$")
    axes[1].set_xlabel("Iteration $k$"); axes[1].set_ylabel("Norm")
    axes[1].set_title("$\\beta=1.5$, $d=16$, $r=4$, noise $\\mathcal{N}(0,10^{-4}I_d)$", fontsize=7)
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2); style.add_panel_label(axes[1], "(b)")
    fig.tight_layout()
    os.makedirs(fig_dir, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(fig_dir, f"fig1_fixed_basis_dynamics.{ext}"), bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=style.DOUBLE_COL)
    xp = np.arange(len(BETAS)); w = 0.35
    pb = summary["per_beta"]
    axes[0].bar(xp - w / 2, [1 - b for b in BETAS], w, label="Theory $\\lambda=1-\\beta$", color=style.COLORS["reference"], alpha=0.7)
    axes[0].bar(xp + w / 2, [pb[str(b)]["signed_lambda_hat_mean"] for b in BETAS], w,
                yerr=[pb[str(b)]["signed_lambda_hat_sd"] for b in BETAS],
                label=f"Signed estimate $\\hat\\lambda$ ({N_TRIALS} trials)", color=style.COLORS["active"], alpha=0.9)
    axes[0].axhline(0, color="black", lw=0.8)
    axes[0].set_xticks(xp); axes[0].set_xticklabels([f"$\\beta={b}$" for b in BETAS])
    axes[0].set_ylabel("Eigenvalue $\\lambda$"); axes[0].legend(); style.add_panel_label(axes[0], "(a)")
    axes[1].plot(kv, example[1.5]["c"], color=style.COLORS["hyper"], marker="s", label="$\\beta=1.5$ (over-relaxed)")
    axes[1].axhline(0, color="black", lw=0.8, ls="--")
    axes[1].set_xlabel("Iteration $k$"); axes[1].set_ylabel("Signed active coordinate $c_k/c_0$")
    axes[1].legend(); style.add_panel_label(axes[1], "(b)")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(fig_dir, f"figA2_signed_eigenvalue_validation.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print(json.dumps(summary["per_beta"], indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--fig-dir", required=True)
    a = ap.parse_args()
    run(a.output_dir, a.fig_dir)
