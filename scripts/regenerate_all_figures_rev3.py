"""Regenerate all Revision 3 figures directly from canonical_truth.json and real checkpoints.

Zero hardcoded arrays, zero synthetic normal distributions.
Outputs are written to Revision3/Article_Rev3/figures/ (and figures/ at repo root).
"""

import json
import os
import sys
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.abspath("."))
from utils.config import load_config
from scripts.build_canonical_truth import build_model_from_config, resolve_seed_dir, CANONICAL_SEEDS
from models.hrg_delta import HRGDeltaLayer

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.labelsize": 8.5,
    "axes.titlesize": 9.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.2,
    "figure.titlesize": 10.5,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.4,
    "lines.markersize": 5.0,
    "grid.linewidth": 0.4,
    "grid.alpha": 0.35,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

TARGET_DIRS = [
    Path("figures"),
]


def save_fig_all(fig, rel_path: str) -> None:
    for base in TARGET_DIRS:
        out_p = base / rel_path
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p.with_suffix(".pdf"), bbox_inches="tight")
        fig.savefig(out_p.with_suffix(".png"), dpi=300, bbox_inches="tight")
        print(f"Saved: {out_p.with_suffix('.pdf')}")


def make_fig_baseline_comparison(truth: dict) -> None:
    exps = truth["experiments"]
    specs = [
        ("cifar10_vanilla", "Vanilla\nResNet", "#9E9E9E"),
        ("cifar10_residual_adapter_parameter_matched", "Param-matched\nAdapter", "#546E7A"),
        ("cifar10_senet", "SE-Net\n(Attn)", "#757575"),
        ("cifar10_canet", "CA-Net\n(Coord)", "#616161"),
        ("cifar10_ddl", "DDL\n(r=1, G=1)", "#455A64"),
        ("cifar10_rank_1", "Rank-1 Grouped\n(r=1, G=4)", "#0288D1"),
        ("cifar10_beta_01", "HRG-Delta\n(β ∈ [0,1])", "#0072B2"),
        ("cifar10_beta_02", "HRG-Delta\n(β ∈ [0,2])", "#D55E00"),
        ("cifar10_beta_03", "HRG-Delta\n(β ∈ [0,3])", "#CC79A7"),
    ]
    labels, accs, errs, colors = [], [], [], []
    for key, lbl, col in specs:
        rec = exps.get(key, {})
        if not rec.get("complete_5_seeds"):
            continue
        labels.append(lbl)
        accs.append(rec["accuracy_mean"])
        errs.append(rec["accuracy_sd"])
        colors.append(col)

    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    x = np.arange(len(labels))
    bars = ax.bar(x, accs, yerr=errs, capsize=3.2, color=colors, edgecolor="black", linewidth=0.7, alpha=0.92, zorder=3)
    ax.set_ylabel("CIFAR-10 Test Accuracy (%)", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.6)
    ax.set_ylim(92.0, max(a + e for a, e in zip(accs, errs)) + 0.42)
    ax.grid(True, axis="y", alpha=0.3, zorder=0)

    for bar, acc, err in zip(bars, accs, errs):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + err + 0.05,
            f"{acc:.2f}%",
            ha="center",
            va="bottom",
            fontsize=6.8,
            fontweight="normal",
            color="black",
        )

    pm_acc = exps["cifar10_residual_adapter_parameter_matched"]["accuracy_mean"]
    ax.axhline(pm_acc, color="#546E7A", linestyle="--", linewidth=1.0, alpha=0.7, zorder=2,
               label=f"Param-matched Adapter ({pm_acc:.2f}%)")
    ax.legend(loc="upper left", framealpha=0.9)
    fig.tight_layout()
    save_fig_all(fig, "fig3_baseline_comparison")
    plt.close(fig)


def make_fig_gate_domain_comparison(truth: dict) -> None:
    b01 = truth["experiments"]["cifar10_beta_01"]
    b02 = truth["experiments"]["cifar10_beta_02"]
    seeds = [str(s) for s in CANONICAL_SEEDS]

    acc_01 = np.array([b01["per_seed"][s]["test_accuracy"] for s in seeds])
    acc_02 = np.array([b02["per_seed"][s]["test_accuracy"] for s in seeds])
    hp_01 = np.array([b01["per_seed"][s]["pr_beta_gt_1_pct"] for s in seeds])
    hp_02 = np.array([b02["per_seed"][s]["pr_beta_gt_1_pct"] for s in seeds])
    mb_01 = np.array([b01["per_seed"][s]["mean_beta"] for s in seeds])
    mb_02 = np.array([b02["per_seed"][s]["mean_beta"] for s in seeds])

    c_01, c_02 = "#0072B2", "#D55E00"
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.4, 2.7))

    # (a) Accuracy
    ax1.set_title("(a) Test Accuracy", fontweight="bold", pad=8)
    for i in range(len(seeds)):
        ax1.plot([1, 2], [acc_01[i], acc_02[i]], color="gray", alpha=0.4, linewidth=0.8)
    ax1.scatter(np.ones(len(seeds)), acc_01, color=c_01, s=25, alpha=0.7, zorder=3)
    ax1.scatter(np.ones(len(seeds)) * 2, acc_02, color=c_02, s=25, alpha=0.7, zorder=3)
    ax1.errorbar([1], [acc_01.mean()], yerr=[acc_01.std(ddof=1)], fmt="D", color=c_01, markersize=6, capsize=3.5,
                 label=f"Mean: {acc_01.mean():.2f}%")
    ax1.errorbar([2], [acc_02.mean()], yerr=[acc_02.std(ddof=1)], fmt="D", color=c_02, markersize=6, capsize=3.5,
                 label=f"Mean: {acc_02.mean():.2f}%")
    ax1.set_xticks([1, 2])
    ax1.set_xticklabels(["β ∈ [0,1]", "β ∈ [0,2]"])
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_ylim(min(acc_01.min(), acc_02.min()) - 0.25, max(acc_01.max(), acc_02.max()) + 0.25)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="lower left", fontsize=6.5)

    # (b) Pr(beta > 1)
    ax2.set_title(r"(b) Over-relaxed Fraction $\Pr(\beta > 1)$", fontweight="bold", pad=8)
    for i in range(len(seeds)):
        ax2.plot([1, 2], [hp_01[i], hp_02[i]], color="gray", alpha=0.4, linewidth=0.8)
    ax2.scatter(np.ones(len(seeds)), hp_01, color=c_01, s=25, alpha=0.7, zorder=3)
    ax2.scatter(np.ones(len(seeds)) * 2, hp_02, color=c_02, s=25, alpha=0.7, zorder=3)
    ax2.errorbar([1], [hp_01.mean()], yerr=[hp_01.std(ddof=1)], fmt="D", color=c_01, markersize=6, capsize=3.5)
    ax2.errorbar([2], [hp_02.mean()], yerr=[hp_02.std(ddof=1)], fmt="D", color=c_02, markersize=6, capsize=3.5)
    ax2.set_xticks([1, 2])
    ax2.set_xticklabels(["β ∈ [0,1]", "β ∈ [0,2]"])
    ax2.set_ylabel(r"$\Pr(\beta > 1)$ (%)")
    ax2.set_ylim(-5, max(hp_02.max() + 10, 75))
    ax2.grid(True, alpha=0.3)

    # (c) Mean beta
    ax3.set_title(r"(c) Global Mean Gate $\bar{\beta}$", fontweight="bold", pad=8)
    for i in range(len(seeds)):
        ax3.plot([1, 2], [mb_01[i], mb_02[i]], color="gray", alpha=0.4, linewidth=0.8)
    ax3.scatter(np.ones(len(seeds)), mb_01, color=c_01, s=25, alpha=0.7, zorder=3)
    ax3.scatter(np.ones(len(seeds)) * 2, mb_02, color=c_02, s=25, alpha=0.7, zorder=3)
    ax3.errorbar([1], [mb_01.mean()], yerr=[mb_01.std(ddof=1)], fmt="D", color=c_01, markersize=6, capsize=3.5)
    ax3.errorbar([2], [mb_02.mean()], yerr=[mb_02.std(ddof=1)], fmt="D", color=c_02, markersize=6, capsize=3.5)
    ax3.axhline(1.0, color="red", linestyle="--", linewidth=1.0, label="Projective (β = 1)")
    ax3.set_xticks([1, 2])
    ax3.set_xticklabels(["β ∈ [0,1]", "β ∈ [0,2]"])
    ax3.set_ylabel(r"Mean Gate $\bar{\beta}$")
    ax3.set_ylim(0.4, 1.3)
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc="lower right", fontsize=6.5)

    fig.tight_layout()
    save_fig_all(fig, "generated/fig2_gate_domain_comparison")
    plt.close(fig)


def make_fig4_rank_ablation(truth: dict) -> None:
    exps = truth["experiments"]
    keys = ["cifar10_rank_1", "cifar10_rank_2", "cifar10_beta_02", "cifar10_rank_8", "cifar10_rank_16"]
    ranks = [1, 2, 4, 8, 16]
    accs = [exps[k]["accuracy_mean"] for k in keys]
    errs = [exps[k]["accuracy_sd"] for k in keys]
    betas = [exps[k]["mean_beta_mean"] for k in keys]
    pm_acc = exps["cifar10_residual_adapter_parameter_matched"]["accuracy_mean"]

    x = np.arange(len(ranks))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.8))

    ax1.set_title("(a) Performance vs. Rank", fontweight="bold", pad=8)
    ax1.errorbar(x, accs, yerr=errs, fmt="o-", color="#0072B2", linewidth=1.6, markersize=5.5, capsize=3.5, label="HRG-Delta (G=4)")
    ax1.axhline(pm_acc, color="#9E9E9E", linestyle="--", linewidth=1.0, label="Param-matched Adapter")
    ax1.scatter([2], [accs[2]], s=80, facecolors="none", edgecolors="#D55E00", linewidth=1.8, zorder=5, label="Default ($r=4$)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([str(r) for r in ranks])
    ax1.set_xlabel("Subspace Rank $r$")
    ax1.set_ylabel("Test Accuracy (%)")
    ax1.set_ylim(min(accs) - 0.35, max(accs) + 0.3)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="lower right", fontsize=7.0)

    ax2.set_title(r"(b) Test-Time Gate $\bar{\beta}$ vs. Rank", fontweight="bold", pad=8)
    ax2.plot(x, betas, "s-", color="#D55E00", linewidth=1.6, markersize=5.5, label=r"Mean $\bar{\beta}$")
    ax2.axhline(1.0, color="red", linestyle="--", linewidth=1.0, label="Over-relaxed threshold (β=1)")
    ax2.axhspan(1.0, max(betas) + 0.15, color="#E8F5E9", alpha=0.8, zorder=0)
    ax2.axhspan(min(betas) - 0.1, 1.0, color="#E3F2FD", alpha=0.8, zorder=0)
    ax2.set_xticks(x)
    ax2.set_xticklabels([str(r) for r in ranks])
    ax2.set_xlabel("Subspace Rank $r$")
    ax2.set_ylabel(r"Mean Gate $\bar{\beta}$")
    ax2.set_ylim(min(betas) - 0.08, max(betas) + 0.12)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper right", fontsize=7.0)

    fig.tight_layout()
    save_fig_all(fig, "fig4_ablation_rank")
    plt.close(fig)


def make_fig5_groups_ablation(truth: dict) -> None:
    exps = truth["experiments"]
    g_keys = ["cifar10_group_1", "cifar10_group_2", "cifar10_beta_02", "cifar10_group_8"]
    groups = [1, 2, 4, 8]
    acc_r4 = [exps[k]["accuracy_mean"] for k in g_keys]
    err_r4 = [exps[k]["accuracy_sd"] for k in g_keys]
    pm_acc = exps["cifar10_residual_adapter_parameter_matched"]["accuracy_mean"]

    gr_keys = ["cifar10_g1_r16", "cifar10_beta_02", "cifar10_g8_r2"]
    gr_labels = [
        f"G=1, r=16\n({exps['cifar10_g1_r16']['params_k']}K)",
        f"G=4, r=4\n({exps['cifar10_beta_02']['params_k']}K)",
        f"G=8, r=2\n({exps['cifar10_g8_r2']['params_k']}K)",
    ]
    gr_accs = [exps[k]["accuracy_mean"] for k in gr_keys]
    gr_errs = [exps[k]["accuracy_sd"] for k in gr_keys]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.8))

    ax1.set_title("(a) Performance vs. Groups ($r=4$)", fontweight="bold", pad=8)
    ax1.errorbar(np.arange(len(groups)), acc_r4, yerr=err_r4, fmt="s-", color="#4A148C", linewidth=1.6, markersize=5.5, capsize=3.5, label="Varying $G$ ($r=4$)")
    ax1.axhline(pm_acc, color="#9E9E9E", linestyle="--", linewidth=1.0, label="Param-matched Adapter")
    ax1.scatter([2], [acc_r4[2]], s=80, facecolors="none", edgecolors="#D55E00", linewidth=1.8, zorder=5, label="Default ($G=4$)")
    ax1.set_xticks(np.arange(len(groups)))
    ax1.set_xticklabels([str(g) for g in groups])
    ax1.set_xlabel("Number of Groups $G$")
    ax1.set_ylabel("Test Accuracy (%)")
    ax1.set_ylim(min(acc_r4) - 0.35, max(acc_r4) + 0.35)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, fontsize=6.5, frameon=False)

    ax2.set_title(r"(b) Fixed Total Rank ($G \cdot r = 16$)", fontweight="bold", pad=8)
    bars = ax2.bar(np.arange(3), gr_accs, yerr=gr_errs, capsize=3.5, color=["#00897B", "#D55E00", "#7E57C2"], edgecolor="black", linewidth=0.7, width=0.45, zorder=3)
    ax2.set_xticks(np.arange(3))
    ax2.set_xticklabels(gr_labels, fontsize=7.0)
    ax2.set_ylabel("Test Accuracy (%)")
    ax2.set_ylim(min(gr_accs) - 0.45, max(gr_accs) + max(gr_errs) + 0.35)
    ax2.grid(True, axis="y", alpha=0.3, zorder=0)

    for bar, acc, err in zip(bars, gr_accs, gr_errs):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + err + 0.04, f"{acc:.2f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    fig.tight_layout()
    save_fig_all(fig, "fig5_ablation_groups")
    plt.close(fig)


def make_figA1_heatmaps(truth: dict) -> None:
    mat_01 = np.array(truth["experiments"]["cifar10_beta_01"]["layer_group_matrix_mean"])
    mat_02 = np.array(truth["experiments"]["cifar10_beta_02"]["layer_group_matrix_mean"])

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
    for idx, (ax, mat, title, plabel) in enumerate([
        (axes[0], mat_01, r"$\beta \in [0,1]$", "(a)"),
        (axes[1], mat_02, r"$\beta \in [0,2]$", "(b)"),
    ]):
        im = ax.imshow(mat, cmap="viridis", vmin=0.0, vmax=2.0, aspect="auto")
        ax.set_title(f"{plabel} {title}", fontweight="bold")
        ax.set_xlabel("Group index $g$")
        ax.set_ylabel("Layer index $\\ell$")
        ax.set_xticks(np.arange(mat.shape[1]))
        ax.set_yticks(np.arange(mat.shape[0]))
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                color = "white" if val < 1.0 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=color, fontsize=6.5)

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.046, pad=0.04)
    cbar.set_label(r"Mean gate value $\bar{\beta}$")
    save_fig_all(fig, "generated/figA1_gate_heatmaps")
    plt.close(fig)


def collect_real_beta_samples(exp_name: str, device: torch.device, testloader: DataLoader) -> np.ndarray:
    cfg = load_config(f"configs/{exp_name}.yaml")
    all_samples = []
    for seed in CANONICAL_SEEDS:
        sdir = resolve_seed_dir(exp_name, seed)
        ckpt_path = sdir / "checkpoint_best.pt"
        model = build_model_from_config(cfg).to(device)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        sd = ckpt["model_state"] if "model_state" in ckpt else ckpt
        model.load_state_dict(sd, strict=True)
        model.eval()

        betas_seed = []
        hooks = []
        for mod in model.modules():
            if isinstance(mod, HRGDeltaLayer):
                hooks.append(mod.register_forward_hook(lambda m, inp, out, buf=betas_seed: buf.append(m.last_beta.detach().cpu().flatten())))
        with torch.no_grad():
            for inputs, _ in testloader:
                model(inputs.to(device))
        for h in hooks:
            h.remove()
        all_samples.append(torch.cat(betas_seed).numpy())
    return np.concatenate(all_samples)


def make_fig8_beta_distributions(truth: dict) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform_val = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    testset = torchvision.datasets.CIFAR10(root="data", train=False, download=False, transform=transform_val)
    testloader = DataLoader(testset, batch_size=256, shuffle=False, num_workers=4)

    b01 = collect_real_beta_samples("cifar10_beta_01", device, testloader)
    b02 = collect_real_beta_samples("cifar10_beta_02", device, testloader)
    b03 = collect_real_beta_samples("cifar10_beta_03", device, testloader)

    fig, (ax, axr) = plt.subplots(2, 1, figsize=(6.4, 5.6))
    domains = [(b01, 1.0, "#0072B2", 0.55, "Contractive: β ∈ [0,1]"),
               (b02, 2.0, "#D55E00", 0.55, "Full stable: β ∈ [0,2]"),
               (b03, 3.0, "#CC3311", 0.45, "Relaxed: β ∈ [0,3]")]
    bins = np.linspace(0.0, 3.0, 90)
    for vals, bmax, col, alp, lab in domains:
        ax.hist(vals, bins=bins, density=True, alpha=alp, color=col,
                label=f"{lab} (mean = {vals.mean():.2f}, Pr(β>1) = {(vals > 1.0).mean()*100:.1f}%)")
    ax.axvline(1.0, color="#555555", linestyle="--", linewidth=1.2, label="Over-relaxed boundary (β = 1.0)")
    ax.axvline(2.0, color="#000000", linestyle=":", linewidth=1.2, label="Schur stability boundary (β = 2.0)")
    ax.set_title("(a) Gate values β", fontweight="bold", pad=6)
    ax.set_xlabel("Gate Value (β)", fontweight="bold")
    ax.set_ylabel("Density", fontweight="bold")
    ax.set_xlim(0.0, 3.0)
    ax.grid(True, alpha=0.3)

    rbins = np.linspace(0.0, 1.0, 81)
    for vals, bmax, col, alp, lab in domains:
        axr.hist(vals / bmax, bins=rbins, density=True, alpha=alp, color=col)
    axr.axvline(0.5, color="#555555", linestyle="-.", linewidth=1.2, label="Sigmoid midpoint (logit z = 0)")
    axr.set_title(r"(b) Normalized gate values $\beta/\beta_{\max}$", fontweight="bold", pad=6)
    axr.set_xlabel(r"$\beta/\beta_{\max}$ = sigmoid(z)", fontweight="bold")
    axr.set_ylabel("Density", fontweight="bold")
    axr.set_xlim(0.0, 1.0)
    axr.grid(True, alpha=0.3)

    handles, labels = ax.get_legend_handles_labels()
    h2, l2 = axr.get_legend_handles_labels()
    fig.legend(handles + h2, labels + l2, loc="lower center", ncol=2, fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Empirical gate distributions on the CIFAR-10 test set (5 seeds)", fontweight="bold")
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    save_fig_all(fig, "beta_distributions")
    plt.close(fig)


def main():
    truth_path = Path("results/canonical_truth.json")
    if not truth_path.exists():
        raise FileNotFoundError("Run scripts/build_canonical_truth.py first.")
    truth = json.load(open(truth_path))

    make_fig_baseline_comparison(truth)
    make_fig_gate_domain_comparison(truth)
    make_fig4_rank_ablation(truth)
    make_fig5_groups_ablation(truth)
    make_figA1_heatmaps(truth)
    make_fig8_beta_distributions(truth)
    print("All Revision 3 figures regenerated from real canonical data.")


if __name__ == "__main__":
    main()
