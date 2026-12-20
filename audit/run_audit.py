"""Automated consistency audit for Revision 3 manuscript against canonical_truth.json."""

import json
import re
from pathlib import Path


FORBIDDEN_LEGACY_TOKENS = [
    "46.17",
    "3.60",
    "1.591",
    "0.941",
    "0.889",
    "0.986",
    "0.000078",
    "825K",
    "830K",
    "48.2",
    "47.5",
    "44.1",
    "49.3",
    "41.7",
    "897",
    "919",
    "963",
    "885",
    "38.2",
    "85.9",
]


def main():
    tex_path = Path(__file__).parent / "main_springer.tex"
    tex = tex_path.read_text(encoding="utf-8")

    root = Path(__file__).resolve().parent.parent.parent
    truth_path = root / "results" / "canonical_truth.json"
    # Article_Rev3_Claude: idle-GPU measurements (results/complexity_canonical.json was measured under GPU contention)
    comp_path = Path(__file__).parent / "complexity_measurements" / "complexity_idle_gpu.json"

    if not truth_path.exists():
        raise FileNotFoundError(f"Missing {truth_path}. Run scripts/build_canonical_truth.py first.")
    truth = json.load(open(truth_path))

    failures = []
    passes = []

    def check(cond: bool, msg: str):
        if cond:
            passes.append(msg)
        else:
            failures.append(msg)

    # 1. No pending markers
    check("REV3_PENDING" not in tex, "Zero REV3_PENDING placeholders remain")

    # 2. Forbidden legacy values check (§7.1)
    for tok in FORBIDDEN_LEGACY_TOKENS:
        # numeric boundaries: '3.60' must not match inside '93.60', '0.889' not inside '0.8894'
        pat = re.escape(tok)
        if re.fullmatch(r"[\d.]+", tok):
            pat = r"(?<![\d.])" + pat + r"(?![\d])"
        check(re.search(pat, tex) is None, f"Forbidden legacy token '{tok}' absent from main_springer.tex")
    check("G=1, r=16 ($93.88" not in tex and "1,456K" not in tex.split("Number of Groups")[1] if "Number of Groups" in tex else True,
          "G=1, r=16 does not reuse G=4, r=16 (1,456K)")

    # 3. Reviewer 3 structural checks
    kw_match = re.search(r"\\keywords\{([^}]*)\}", tex)
    check(kw_match is not None, "Keywords macro present")
    if kw_match:
        kws = [k.strip() for k in re.split(r"[;,]", kw_match.group(1)) if k.strip()]
        check(len(kws) <= 5, f"Keywords count <= 5 (found {len(kws)}: {kws})")

    check("sec:appendix_code" not in tex, "Appendix C removed and unreferenced")
    check("subsec:geometric_advantage" not in tex, "Removed §6.6 geometric benchmark")
    check("fig:geometric_advantage" not in tex, "Removed Fig. 6 geometric benchmark")
    check("fig:sensitivity" not in tex, "Removed Fig. 10 stress test")
    check("Unconstrained Stress Test" not in tex, "Removed §6.4.4 stress test")
    check("sparse (zero-centered)" not in tex, "Removed mismatched Fig. 8 caption phrasing")
    check("Param-matched ResNet-8" not in tex and "stem 76" not in tex, "Harmonized Param-matched Adapter naming")

    # 4. Verify complete 5-seed experiments and canonical numbers in tex
    exps = truth["experiments"]
    for key in [
        "cifar10_vanilla",
        "cifar10_residual_adapter_parameter_matched",
        "cifar10_senet",
        "cifar10_canet",
        "cifar10_ddl",
        "cifar10_rank_1",
        "cifar10_rank_2",
        "cifar10_beta_01",
        "cifar10_beta_02",
        "cifar10_beta_03",
        "cifar10_rank_8",
        "cifar10_rank_16",
        "cifar10_group_1",
        "cifar10_group_2",
        "cifar10_group_8",
        "cifar10_g1_r16",
        "cifar10_g8_r2",
        "cifar10_static",
        "cifar10_dynamic_q",
        "cifar10_dynamic_beta",
    ]:
        rec = exps.get(key, {})
        check(rec.get("complete_5_seeds", False), f"{key} has 5 canonical seeds")
        if rec.get("complete_5_seeds"):
            acc_str = f"{rec['accuracy_mean']:.2f} \\pm {rec['accuracy_sd']:.2f}"
            check(acc_str in tex, f"{key} accuracy '{acc_str}' in tex")
            pk_str = f"{rec['params_k']:,}"
            check(pk_str in tex, f"{key} params '{pk_str}' in tex")
            if rec.get("mean_beta_mean") is not None:
                b_str = f"{rec['mean_beta_mean']:.2f}"
                check(b_str in tex, f"{key} mean_beta '{b_str}' in tex")

    # 5. Verify Table 6 post-eval consistency
    b02 = exps["cifar10_beta_02"]
    if b02.get("complete_5_seeds"):
        pr_str = f"{b02['pr_beta_gt_1_mean']:.2f} \\pm {b02['pr_beta_gt_1_sd']:.2f}"
        check(pr_str in tex, f"beta_02 Pr(beta>1) '{pr_str}' in tex")
        for l_mean in b02.get("layer_means_mean", []):
            check(f"{l_mean:.3f}" in tex, f"beta_02 layer mean '{l_mean:.3f}' in tex")

    # 6. Verify complexity metrics if present
    if comp_path.exists():
        comp = json.load(open(comp_path))
        comp = [m for m in comp.get("models", comp) if m.get("in_manuscript_tables", True)] if isinstance(comp, dict) else comp
        for item in comp:
            check(f"{item['params_k']:,}K" in tex, f"Complexity params {item['params_k']:,}K in tex")
            check(f"{item['latency_b1_ms']:.2f} ms" in tex, f"Complexity lat b=1 {item['latency_b1_ms']:.2f} ms in tex")


    # 7. MNIST column (results/mnist_summary.json)
    mn_path = root / "results" / "mnist_summary.json"
    if mn_path.exists():
        mn = json.load(open(mn_path))["experiments"]
        for key, rec in mn.items():
            check(rec.get("complete_5_seeds", False), f"{key} has 5 MNIST seeds")
            a = f"{rec['accuracy_mean']:.2f} \\pm {rec['accuracy_sd']:.2f}"
            check(a in tex, f"{key} MNIST accuracy '{a}' in tex")

    # 8. Section 6.5 representation metrics and paired tests
    import csv
    stats_csv = root / "representation_diagnostics_statistics.csv"
    if stats_csv.exists():
        for row in csv.DictReader(open(stats_csv)):
            check(f"{float(row['S_w_mean']):.2f} \\pm {float(row['S_w_sd']):.2f}" in tex, f"S_w {row['Model']} in Table 10")
            check(f"{float(row['S_b_mean']):.2f} \\pm {float(row['S_b_sd']):.2f}" in tex, f"S_b {row['Model']} in Table 10")
            check(f"{float(row['Linear_Probe_Acc_mean']):.2f} \\pm {float(row['Linear_Probe_Acc_sd']):.2f}" in tex, f"Probe {row['Model']} in Table 10")
    check(r"S_w = \frac{1}{N}" in tex and r"S_b = \frac{1}{N}" in tex, "Scatter definitions carry the 1/N normalization of recalc_representations.py")
    check("t(4) = 5.30, p = 0.006" in tex and "t(4) = 7.07, p = 0.002" in tex, "Section 6.5 corrected paired tests")

    # 9. Toy protocol (outputs/toy_dynamics_rev3/toy_summary_rev3.json)
    toy_path = root / "outputs" / "toy_dynamics_rev3" / "toy_summary_rev3.json"
    check(toy_path.exists(), "Toy summary from experiments/toy_dynamics_rev3.py exists")
    if toy_path.exists():
        toy = json.load(open(toy_path))
        pr = toy["protocol"]
        check(f"$d={pr['d']}, r={pr['r']}$" in tex and f"$K={pr['K']}$" in tex, "Toy d, r, K match the script")
        check(f"{pr['n_trials']} independent random draws" in tex, "Toy number of trials matches")
        for b, v in toy["per_beta"].items():
            sn = f"{v['signed_lambda_hat_noisy_mean']:+.3f} \\pm {v['signed_lambda_hat_noisy_sd']:.3f}".replace("+0.000", "0.000")
            check(sn.lstrip("+") in tex or sn in tex, f"Toy noisy signed estimate beta={b}: '{sn}'")
            check(f"{v['abs_lambda_hat_mean']:.3f} \\pm {v['abs_lambda_hat_sd']:.3f}" in tex, f"Toy magnitude beta={b}")

    # 10. QR conditioning (results/qr_conditioning.json)
    qr_path = root / "results" / "qr_conditioning.json"
    check(qr_path.exists(), "QR conditioning measurement exists")
    if qr_path.exists():
        ov = json.load(open(qr_path))["overall"]
        check(f"[{ov['kappa_min']:.2f}, {ov['kappa_max']:.2f}]" in tex, "kappa_2 range matches measurement")
        check(re.search(r"median(\s|\\text\{median \}|\} )*" + re.escape(f"{ov['kappa_median']:.2f}"), tex) is not None, "kappa_2 median matches")
        check(f"{ov['n_matrices']:,}" in tex, "Number of matrices matches")
    for tok in ["2.1, 7.8", "Gram-Schmidt", "94.15", "Nesterov", "stratified validation", "77.29", "checkpoint\\_diagnostic"]:
        check(tok not in tex, f"Withdrawn/incorrect statement '{tok}' absent")

    # 11. Response letter
    letter = Path(__file__).resolve().parent.parent / "Response_R3_Claude" / "review_response.tex"
    if letter.exists():
        L = letter.read_text(encoding="utf-8")
        for tok in ["4.63", "5.05", "5.49", "monotonically", "complexity_canonical.json", "Table~13", "37-page"]:
            check(tok not in L, f"Letter: stale token '{tok}' absent")
        for tok in ["4.76 \\to 5.11 \\to 5.72", "1.12, 10.54", "5.30", "7.07", "77.27"]:
            check(tok in L, f"Letter: '{tok}' present")

    for p in passes:
        print(f"PASS: {p}")
    for fl in failures:
        print(f"FAIL: {fl}")
    print(f"\nSummary: {len(passes)} PASSED, {len(failures)} FAILED")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
