"""Aggregate Revision 3 MNIST runs (train_mnist.py) into results/mnist_summary.{json,csv}.

Accuracy = test accuracy of the validation-selected checkpoint_best.pt (result.json).
Mean +- sample SD (ddof=1) over the 5 canonical seeds. canonical_truth.json is not modified.
"""
import csv, json, statistics
from pathlib import Path

SEEDS = [2026, 42, 123, 456, 789]
EXPS = [("mnist_vanilla", "Vanilla ResNet"), ("mnist_residual_adapter_parameter_matched", "Param-matched Adapter"),
        ("mnist_senet", "SE-Net"), ("mnist_canet", "CA-Net"), ("mnist_ddl", "DDL (r=1, G=1)"),
        ("mnist_rank_1", "Rank-1 Grouped (r=1, G=4)"), ("mnist_beta_01", "HRG-Delta (beta in [0,1])"),
        ("mnist_beta_02", "HRG-Delta (beta in [0,2])"), ("mnist_beta_03", "HRG-Delta (beta in [0,3])")]

out, rows = {}, []
for exp, label in EXPS:
    per_seed = {}
    for s in SEEDS:
        p = Path("outputs") / exp / f"seed_{s}" / "result.json"
        if p.exists():
            per_seed[str(s)] = json.load(open(p))["test_accuracy"]
    accs = list(per_seed.values())
    rec = {"label": label, "n_seeds_found": len(accs), "complete_5_seeds": len(accs) == 5, "per_seed_test_accuracy": per_seed,
           "accuracy_mean": statistics.mean(accs) if accs else None,
           "accuracy_sd": statistics.stdev(accs) if len(accs) > 1 else None}
    out[exp] = rec
    rows.append([exp, label, len(accs), rec["accuracy_mean"], rec["accuracy_sd"]])
    m = f"{rec['accuracy_mean']:.2f} +- {rec['accuracy_sd']:.2f}" if len(accs) > 1 else "incomplete"
    print(f"{label:30s} n={len(accs)}  {m}")

Path("results").mkdir(exist_ok=True)
json.dump({"protocol": "train_mnist.py: same models as CIFAR-10 (grey image repeated on 3 channels, 28x28), no augmentation, "
           "10% validation split, SGD lr 0.1 cosine, wd 5e-4, clip 1.0, batch 128, 20 epochs, checkpoint_best on validation, "
           "evaluated once on the 10,000-image MNIST test set; mean +- SD (ddof=1) over 5 seeds",
           "seeds": SEEDS, "experiments": out}, open("results/mnist_summary.json", "w"), indent=2)
with open("results/mnist_summary.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["experiment", "label", "n_seeds", "acc_mean", "acc_sd"]); w.writerows(rows)
