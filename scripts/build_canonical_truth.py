import argparse
import json
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import torch

sys.path.insert(0, os.path.abspath("."))
from utils.config import load_config
from models.resnet import ResNetBackbone
from models.baselines import (
    ParameterMatchedResNet,
    ResidualAdapterParameterMatchedResNet,
    SENetBackbone,
    CANetBackbone,
)
import evaluate_checkpoint


CANONICAL_SEEDS = [2026, 42, 123, 456, 789]

EXPERIMENTS = [
    ("cifar10_vanilla", "Vanilla ResNet", False),
    ("cifar10_residual_adapter_parameter_matched", "Param-matched Adapter", False),
    ("cifar10_senet", "SE-Net", False),
    ("cifar10_canet", "CA-Net", False),
    ("cifar10_ddl", "DDL (r=1, G=1)", True),
    ("cifar10_rank_1", "Rank-1 Grouped (r=1, G=4)", True),
    ("cifar10_rank_2", "HRG-Delta (r=2, G=4)", True),
    ("cifar10_beta_01", "HRG-Delta (beta in [0,1])", True),
    ("cifar10_beta_02", "HRG-Delta (beta in [0,2])", True),
    ("cifar10_beta_03", "HRG-Delta (beta in [0,3])", True),
    ("cifar10_full_dynamic", "Full Dynamic (r=4, G=4)", True),
    ("cifar10_static", "Static (r=4, G=4)", True),
    ("cifar10_dynamic_q", "Dynamic-Q (r=4, G=4)", True),
    ("cifar10_dynamic_beta", "Dynamic-beta (r=4, G=4)", True),
    ("cifar10_rank_8", "HRG-Delta (r=8, G=4)", True),
    ("cifar10_rank_16", "HRG-Delta (r=16, G=4)", True),
    ("cifar10_group_1", "HRG-Delta (r=4, G=1)", True),
    ("cifar10_group_2", "HRG-Delta (r=4, G=2)", True),
    ("cifar10_group_8", "HRG-Delta (r=4, G=8)", True),
    ("cifar10_g1_r16", "HRG-Delta (r=16, G=1)", True),
    ("cifar10_g8_r2", "HRG-Delta (r=2, G=8)", True),
]


def build_model_from_config(cfg):
    backbone_name = cfg.get("model", {}).get("backbone", "ResNet8")
    hrg_after = cfg.get("model", {}).get("hrg_after_each_block", False)
    kwargs = {
        "stem_channels": cfg["model"]["stem_channels"],
        "stage_channels": cfg["model"]["stage_channels"],
        "blocks_per_stage": cfg["model"]["blocks_per_stage"],
        "num_classes": cfg["dataset"]["num_classes"],
        "hrg_after_each_block": hrg_after,
    }
    if "adapter_kwargs" in cfg["model"]:
        kwargs["adapter_kwargs"] = cfg["model"]["adapter_kwargs"]
    if hrg_after and backbone_name not in [
        "ParameterMatchedResNet",
        "SENet",
        "CANet",
        "ResidualAdapterParameterMatchedResNet",
    ]:
        kwargs["hrg_kwargs"] = {
            "rank": cfg["model"]["rank"],
            "groups": cfg["model"]["groups"],
            "dynamic_q": cfg["model"]["dynamic_q"],
            "dynamic_beta": cfg["model"]["dynamic_beta"],
            "beta_max": cfg["model"]["beta_max"],
        }
    if backbone_name == "VanillaResNet" or (backbone_name == "ResNet8" and not hrg_after):
        kwargs["hrg_after_each_block"] = False
        kwargs.pop("hrg_kwargs", None)
        return ResNetBackbone(**kwargs)
    if backbone_name == "ParameterMatchedResNet":
        return ParameterMatchedResNet(**kwargs)
    if backbone_name == "ResidualAdapterParameterMatchedResNet":
        return ResidualAdapterParameterMatchedResNet(**kwargs)
    if backbone_name == "SENet":
        return SENetBackbone(**kwargs)
    if backbone_name == "CANet":
        return CANetBackbone(**kwargs)
    return ResNetBackbone(**kwargs)


def resolve_seed_dir(exp_name: str, seed: int) -> Path:
    """Resolve seed directory, explicitly excluding aborted cifar10_beta_02/seed_2026."""
    if exp_name == "cifar10_beta_02" and seed == 2026:
        return Path("outputs/cifar10_beta_02_rerun_seed2026/seed_2026")
    return Path("outputs") / exp_name / f"seed_{seed}"


def holm_bonferroni(p_values):
    p_values = np.asarray(p_values, dtype=float)
    n = len(p_values)
    order = np.argsort(p_values)
    sorted_p = p_values[order]
    adj_sorted = np.minimum(1.0, sorted_p * (n - np.arange(n)))
    for i in range(1, n):
        adj_sorted[i] = max(adj_sorted[i], adj_sorted[i - 1])
    adj = np.empty(n, dtype=float)
    adj[order] = adj_sorted
    return adj


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-missing-post-eval", action="store_true", help="Run post_evaluation on test set if missing.")
    parser.add_argument("--force-post-eval", action="store_true", help="Re-run post_evaluation even if present.")
    args = parser.parse_args()

    truth = {"seeds": CANONICAL_SEEDS, "excluded_runs": ["outputs/cifar10_beta_02/seed_2026"], "experiments": {}}
    summary_rows = []

    for exp_name, label, has_hrg in EXPERIMENTS:
        cfg_path = Path("configs") / f"{exp_name}.yaml"
        if not cfg_path.exists():
            print(f"[SKIP] Config missing: {cfg_path}")
            continue
        cfg = load_config(str(cfg_path))
        model = build_model_from_config(cfg)
        n_params = sum(p.numel() for p in model.parameters())

        per_seed = {}
        accs = []
        mean_betas = []
        pr_gt1s = []
        proxies = []
        noise_sens = []
        layer_means_list = []
        group_matrices = []

        complete = True
        for seed in CANONICAL_SEEDS:
            sdir = resolve_seed_dir(exp_name, seed)
            res_json = sdir / "result.json"
            ckpt_path = sdir / "checkpoint_best.pt"
            if not res_json.exists() or not ckpt_path.exists():
                complete = False
                continue

            with open(res_json) as f:
                acc = float(json.load(f)["test_accuracy"])

            seed_rec = {"test_accuracy": acc, "seed_dir": str(sdir)}

            if has_hrg:
                pe_dir = sdir / "post_evaluation"
                gs_json = pe_dir / "gating_summary.json"
                gs_csv = pe_dir / "gating_statistics.csv"
                sp_json = pe_dir / "spectral_proxy.json"
                rm_json = pe_dir / "representation_metrics.json"

                need_eval = args.force_post_eval or not (gs_json.exists() and gs_csv.exists() and sp_json.exists() and rm_json.exists())
                if need_eval and args.run_missing_post_eval:
                    print(f"[POST-EVAL] {exp_name} seed={seed}...")
                    evaluate_checkpoint.run_evaluation(cfg, seed, str(ckpt_path), str(pe_dir))

                if gs_json.exists() and gs_csv.exists():
                    gs = json.load(open(gs_json))
                    df_gs = pd.read_csv(gs_csv)
                    df_gs = df_gs.sort_values("layer")
                    l_means = df_gs["beta_mean"].tolist()
                    g_mat = [json.loads(r["group_means"]) for _, r in df_gs.iterrows()]

                    sp = json.load(open(sp_json)) if sp_json.exists() else {}
                    rm = json.load(open(rm_json)) if rm_json.exists() else {}

                    seed_rec.update({
                        "mean_beta": float(gs["network_mean_beta"]),
                        "pr_beta_gt_1_pct": float(gs["hyper_projective_fraction"]) * 100.0,
                        "layer_means": l_means,
                        "group_matrix": g_mat,
                        "spectral_proxy": float(sp.get("active_fixed_basis_spectral_proxy", np.nan)),
                        "noise_sensitivity": float(rm.get("noise_sensitivity", np.nan)),
                    })
                    mean_betas.append(seed_rec["mean_beta"])
                    pr_gt1s.append(seed_rec["pr_beta_gt_1_pct"])
                    proxies.append(seed_rec["spectral_proxy"])
                    noise_sens.append(seed_rec["noise_sensitivity"])
                    layer_means_list.append(l_means)
                    group_matrices.append(g_mat)

            accs.append(acc)
            per_seed[str(seed)] = seed_rec

        exp_rec = {
            "label": label,
            "config_path": str(cfg_path),
            "params": int(n_params),
            "params_k": int(round(n_params / 1000.0)),
            "groups": cfg["model"].get("groups") if has_hrg else None,
            "rank": cfg["model"].get("rank") if has_hrg else None,
            "beta_max": cfg["model"].get("beta_max") if has_hrg else None,
            "complete_5_seeds": complete and len(accs) == 5,
            "n_seeds_found": len(accs),
            "per_seed": per_seed,
        }

        if len(accs) > 0:
            exp_rec["accuracy_mean"] = float(np.mean(accs))
            exp_rec["accuracy_sd"] = float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0
        if len(mean_betas) > 0:
            exp_rec["mean_beta_mean"] = float(np.mean(mean_betas))
            exp_rec["mean_beta_sd"] = float(np.std(mean_betas, ddof=1)) if len(mean_betas) > 1 else 0.0
            exp_rec["pr_beta_gt_1_mean"] = float(np.mean(pr_gt1s))
            exp_rec["pr_beta_gt_1_sd"] = float(np.std(pr_gt1s, ddof=1)) if len(pr_gt1s) > 1 else 0.0
            exp_rec["spectral_proxy_mean"] = float(np.nanmean(proxies))
            exp_rec["spectral_proxy_sd"] = float(np.nanstd(proxies, ddof=1)) if len(proxies) > 1 else 0.0
            exp_rec["noise_sensitivity_mean"] = float(np.nanmean(noise_sens))
            exp_rec["noise_sensitivity_sd"] = float(np.nanstd(noise_sens, ddof=1)) if len(noise_sens) > 1 else 0.0
            exp_rec["layer_means_mean"] = np.mean(layer_means_list, axis=0).tolist()
            exp_rec["layer_means_sd"] = np.std(layer_means_list, axis=0, ddof=1).tolist() if len(layer_means_list) > 1 else [0.0] * len(layer_means_list[0])
            exp_rec["layer_group_matrix_mean"] = np.mean(group_matrices, axis=0).tolist()

        truth["experiments"][exp_name] = exp_rec
        summary_rows.append({
            "experiment": exp_name,
            "label": label,
            "complete": exp_rec["complete_5_seeds"],
            "n_seeds": exp_rec["n_seeds_found"],
            "params": n_params,
            "params_k": exp_rec["params_k"],
            "acc_mean": exp_rec.get("accuracy_mean"),
            "acc_sd": exp_rec.get("accuracy_sd"),
            "beta_mean": exp_rec.get("mean_beta_mean"),
            "beta_sd": exp_rec.get("mean_beta_sd"),
            "pr_gt1_mean": exp_rec.get("pr_beta_gt_1_mean"),
            "pr_gt1_sd": exp_rec.get("pr_beta_gt_1_sd"),
            "proxy_mean": exp_rec.get("spectral_proxy_mean"),
            "noise_sens_mean": exp_rec.get("noise_sensitivity_mean"),
        })

    # Statistical tests vs cifar10_beta_02
    ref = truth["experiments"].get("cifar10_beta_02", {})
    if ref.get("complete_5_seeds"):
        ref_accs = np.array([ref["per_seed"][str(s)]["test_accuracy"] for s in CANONICAL_SEEDS])
        cmp_targets = [
            "cifar10_vanilla",
            "cifar10_senet",
            "cifar10_canet",
            "cifar10_residual_adapter_parameter_matched",
            "cifar10_ddl",
            "cifar10_rank_1",
            "cifar10_beta_01",
            "cifar10_beta_03",
        ]
        tests = []
        raw_ps = []
        for t_exp in cmp_targets:
            tgt = truth["experiments"].get(t_exp, {})
            if not tgt.get("complete_5_seeds"):
                continue
            tgt_accs = np.array([tgt["per_seed"][str(s)]["test_accuracy"] for s in CANONICAL_SEEDS])
            diff = ref_accs - tgt_accs
            t_stat, p_val = stats.ttest_rel(ref_accs, tgt_accs)
            raw_ps.append(float(p_val))
            tests.append({
                "comparison": f"cifar10_beta_02 vs {t_exp}",
                "mean_diff_pp": float(np.mean(diff)),
                "t_stat": float(t_stat),
                "df": 4,
                "p_raw": float(p_val),
            })
        if tests:
            adj = holm_bonferroni(raw_ps)
            for rec, ph in zip(tests, adj):
                rec["p_holm"] = float(ph)
        truth["paired_accuracy_tests"] = tests

        # Gate domain comparison (beta_02 vs beta_01)
        b01 = truth["experiments"].get("cifar10_beta_01", {})
        if b01.get("complete_5_seeds") and "mean_beta_mean" in ref and "mean_beta_mean" in b01:
            gate_tests = {}
            for metric in ["mean_beta", "pr_beta_gt_1_pct", "spectral_proxy", "noise_sensitivity"]:
                v2 = np.array([ref["per_seed"][str(s)][metric] for s in CANONICAL_SEEDS])
                v1 = np.array([b01["per_seed"][str(s)][metric] for s in CANONICAL_SEEDS])
                t_s, p_v = stats.ttest_rel(v2, v1)
                gate_tests[metric] = {
                    "beta02_mean": float(np.mean(v2)),
                    "beta02_sd": float(np.std(v2, ddof=1)),
                    "beta01_mean": float(np.mean(v1)),
                    "beta01_sd": float(np.std(v1, ddof=1)),
                    "t_stat": float(t_s),
                    "p_raw": float(p_v),
                }
            truth["gate_domain_tests"] = gate_tests

    os.makedirs("results", exist_ok=True)
    with open("results/canonical_truth.json", "w") as f:
        json.dump(truth, f, indent=2)
    pd.DataFrame(summary_rows).to_csv("results/canonical_summary.csv", index=False)
    print("Saved results/canonical_truth.json and results/canonical_summary.csv")
    print(pd.DataFrame(summary_rows).to_string(index=False))


if __name__ == "__main__":
    main()
