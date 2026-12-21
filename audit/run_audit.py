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
    # 20/12/2026: delta layers timed without per-forward diagnostic host syncs (remeasure_no_diag.py)
    comp_path = Path(__file__).parent / "complexity_measurements" / "complexity_final_no_diag.json"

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
            if item["experiment"] not in ("cifar10_g1_r16", "cifar10_g8_r2"):  # not in Table 5
                check(f"{item['latency_b1_ms']:.2f} ms" in tex, f"Complexity lat b=1 {item['latency_b1_ms']:.2f} ms in Table 5")
            row = f"& {item['params_k']:,}K & {item['train_step_b128_ms']:.1f} & {item['peak_train_mem_mib']} & "
            row2 = f"& {item['latency_b1_ms']:.2f} & {item['latency_b128_ms']:.2f} \\\\"
            check(row in tex and row2 in tex, f"Table 11 row {item['experiment']} (step, mem, latencies)")
        for tok in ["5.11 ms", "2.6\\times", "104.7", "75.27"]:
            check(tok not in tex, f"Latency with diagnostics '{tok}' absent")

    # 6b. Gate exceedance (scripts/gate_exceedance_rev3.py)
    ge_path = root / "results" / "gate_exceedance_rev3.json"
    if ge_path.exists():
        ge = json.load(open(ge_path))["cifar10_beta_03"]["aggregate"]
        check(f"{ge['pr_gt2_pct']['mean']:.1f} \\pm {ge['pr_gt2_pct']['sd']:.1f}" in tex, "beta_03 Pr(beta>2) in tex")
        check(f"{ge['layer3_pr_gt2_pct']['mean']:.1f}" in tex, "beta_03 layer-3 Pr(beta>2) in tex")
        check(f"{ge['layer3_max']:.2f}" in tex, "beta_03 layer-3 max gate in tex")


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
            check(f"{float(row['Fisher_Ratio_mean']):.2f} \\pm {float(row['Fisher_Ratio_sd']):.2f}" in tex if 'Fisher_Ratio_mean' in row else True, f"Fisher {row['Model']} in Table 10")
            check(f"{float(row['Linear_Probe_Acc_mean']):.2f} \\pm {float(row['Linear_Probe_Acc_sd']):.2f}" in tex, f"Probe {row['Model']} in Table 10")
    check(r"S_w = \frac{1}{N}" in tex and r"S_b = \frac{1}{N}" in tex, "Scatter definitions carry the 1/N normalization of recalc_representations.py")
    check("$t(4) = 5.30$, $p = 0.006$" in tex and "$t(4) = 7.07$, $p = 0.002$" in tex, "Section 6.5 corrected paired tests")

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
    for tok in ["2.1, 7.8", "Gram-Schmidt", "94.15", "Nesterov", "stratified validation", "77.29", "checkpoint\\_diagnostic", "checkpoint\\_best", "Phase Transition", "run\\_25", "gradient\\_clip\\_norm", "consistent with its stronger over-relaxation", "comes from the per-group rank"]:
        check(tok not in tex, f"Withdrawn/incorrect statement '{tok}' absent")

    # 10b. Corrections of 21/12/2026 (gate logits, r=8 seed 456 retrained, math/code consistency)
    r8 = truth["experiments"]["cifar10_rank_8"]
    check(f"{r8['mean_beta_mean']:.2f} \\pm {r8['mean_beta_sd']:.2f}" in tex, "r=8 mean gate matches canonical truth (retrained seed 456)")
    check(f"8 & $93.75 \\pm 0.18$ & 1,113 & {r8['mean_beta_mean']:.2f}" in tex, "Table 8 r=8 row matches canonical truth")
    check(r8["per_seed"]["456"]["mean_beta"] > 1.0, "r=8 seed 456 gate statistics come from a trained checkpoint")
    for tok in ["near-projective", "projection boundary", "0.97 \\pm 0.21", "outlier seed", "flat or affine", "\\text{MLP}_\\theta", "trains equally well", "train equally well", "matches the parameter-matched adapter", "accounts for the accuracy gain", "within the residual branch"]:
        check(tok not in tex, f"Corrected statement '{tok}' absent")
    for tok in ["\\beta_{\\max}/2", "sigmoid midpoint", "stewart1977qr", "Use of AI tools", "[-0.10, 0.43]", "r=d.\\end{cases}"]:
        check(tok in tex, f"Correction '{tok}' present")

    # 11. Response letter
    letter = Path(__file__).resolve().parent.parent / "Response_R3_Claude" / "review_response.tex"
    if letter.exists():
        L = letter.read_text(encoding="utf-8")
        for tok in ["4.63", "5.05", "5.49", "4.76", "5.72", "2.6\\times", "complexity_idle_gpu.json", "monotonically", "complexity_canonical.json", "Table~13", "37-page", "35-page", "Appendix~A.2, Figure~8", "Section~6.3.3"]:
            check(tok not in L, f"Letter: stale token '{tok}' absent")
        check(re.search(r"(?<![\d.])5\.11(?!\d)", L) is None, "Letter: stale latency '5.11' absent")
        check(re.search(r"(?<!former )(?<!unsourced )Appendix~A\.3", L) is None, "Letter: current reference to 'Appendix~A.3' absent")
        for tok in ["3.34 \\to 3.76 \\to 4.31", "1.12, 10.54", "5.30", "7.07", "19.2 \\pm 1.2", "36-page", "Provenance", "Final Consistency Checks", "1.06 \\pm 0.01"]:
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
