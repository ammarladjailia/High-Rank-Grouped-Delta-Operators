import json
import os
import sys
import yaml

sys.path.append(os.path.abspath("."))
from utils.config import load_config


def main():
    print("=== Comparaison des groupes à rang total (G x r = 16) ===")

    configs_to_check = [
        "cifar10_g1_r16",
        "cifar10_full_dynamic",
        "cifar10_g8_r2",
    ]

    print(f"{'Configuration':<25} | {'G':<3} | {'r':<3} | {'G x r':<5} | {'Test Acc (Mean ± SD)'}")
    print("-" * 75)

    truth_path = "results/canonical_truth.json"
    truth = json.load(open(truth_path)) if os.path.exists(truth_path) else {"experiments": {}}

    for conf in configs_to_check:
        config_path = f"configs/{conf}.yaml"
        res_path = f"outputs/{conf}/aggregate_results.json"

        c = load_config(config_path)
        G = c["model"]["groups"]
        r = c["model"]["rank"]

        rec = truth.get("experiments", {}).get(conf, {})
        if rec.get("complete_5_seeds"):
            acc = rec["accuracy_mean"]
            std = rec["accuracy_sd"]
        elif os.path.exists(res_path):
            with open(res_path, "r") as f:
                res = json.load(f)
                acc = res.get("test_accuracy_mean", 0.0)
                std = res.get("test_accuracy_std", 0.0)
        else:
            print(f"{conf:<25} | Résultats non trouvés")
            continue

        print(f"{conf:<25} | {G:<3} | {r:<3} | {G*r:<5} | {acc:.2f}% ± {std:.2f}%")


if __name__ == "__main__":
    main()
