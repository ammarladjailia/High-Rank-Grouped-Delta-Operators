"""Per-layer gate exceedance over the full CIFAR-10 test set, 5 canonical seeds.

For beta in [0,2] and [0,3]: Pr(beta > 1), Pr(beta > 2) (i.e. |1 - beta| > 1, expansive
active direction of the frozen surrogate), per layer and overall, plus per-layer min/max.
Output: results/gate_exceedance_rev3.json
"""
import json, os, sys
import numpy as np
import torch, torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.abspath("."))
from utils.config import load_config
from scripts.build_canonical_truth import build_model_from_config
from models.hrg_delta import HRGDeltaLayer

SEEDS = [2026, 42, 123, 456, 789]
EXPS = ["cifar10_beta_02", "cifar10_beta_03"]


def seed_dir(exp, seed):
    if exp == "cifar10_beta_02" and seed == 2026:
        return "outputs/cifar10_beta_02_rerun_seed2026/seed_2026"
    return f"outputs/{exp}/seed_{seed}"


def main():
    dev = torch.device("cuda")
    tf = T.Compose([T.ToTensor(), T.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))])
    loader = DataLoader(torchvision.datasets.CIFAR10("./data", train=False, download=False, transform=tf),
                        batch_size=500, shuffle=False, num_workers=2)
    out = {}
    for exp in EXPS:
        cfg = load_config(f"configs/{exp}.yaml")
        per_seed = {}
        for s in SEEDS:
            m = build_model_from_config(cfg).to(dev)
            ck = torch.load(os.path.join(seed_dir(exp, s), "checkpoint_best.pt"), map_location=dev)
            m.load_state_dict(ck["model_state"]); m.eval()
            layers = [mod for mod in m.modules() if isinstance(mod, HRGDeltaLayer)]
            acc = [[] for _ in layers]
            with torch.no_grad():
                for x, _ in loader:
                    m(x.to(dev))
                    for i, l in enumerate(layers):
                        acc[i].append(l.last_beta.flatten().cpu())
            rec = {"layers": []}
            allb = []
            for i, a in enumerate(acc):
                b = torch.cat(a).numpy(); allb.append(b)
                rec["layers"].append({"mean": float(b.mean()), "min": float(b.min()), "max": float(b.max()),
                                      "pr_gt1_pct": float(100 * (b > 1).mean()),
                                      "pr_gt2_pct": float(100 * (b > 2).mean())})
            # overall = mean over layers (same convention as canonical_truth Pr(beta>1))
            rec["pr_gt1_pct"] = float(np.mean([l["pr_gt1_pct"] for l in rec["layers"]]))
            rec["pr_gt2_pct"] = float(np.mean([l["pr_gt2_pct"] for l in rec["layers"]]))
            per_seed[str(s)] = rec
            print(exp, s, round(rec["pr_gt1_pct"], 2), round(rec["pr_gt2_pct"], 2),
                  [round(l["pr_gt2_pct"], 2) for l in rec["layers"]], flush=True)
        agg = {}
        for k in ["pr_gt1_pct", "pr_gt2_pct"]:
            v = [per_seed[str(s)][k] for s in SEEDS]
            agg[k] = {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1))}
        for li in range(4):
            for k in ["pr_gt2_pct", "pr_gt1_pct"]:
                v = [per_seed[str(s)]["layers"][li][k] for s in SEEDS]
                agg[f"layer{li}_{k}"] = {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1))}
            agg[f"layer{li}_min"] = float(min(per_seed[str(s)]["layers"][li]["min"] for s in SEEDS))
            agg[f"layer{li}_max"] = float(max(per_seed[str(s)]["layers"][li]["max"] for s in SEEDS))
        out[exp] = {"aggregate": agg, "per_seed": per_seed}
    json.dump(out, open("results/gate_exceedance_rev3.json", "w"), indent=1)
    print(json.dumps({e: out[e]["aggregate"] for e in out}, indent=1))


if __name__ == "__main__":
    main()
