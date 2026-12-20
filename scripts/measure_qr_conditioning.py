"""Revision 3: numerical conditioning of the batched QR factorization (manuscript Section 6.6).

For the canonical HRG-Delta run (cifar10_beta_02, r=4, G=4, beta in [0,2]), loads the
validation-selected checkpoint_best.pt of each canonical seed (paths from
results/canonical_truth.json), runs the 10,000-image CIFAR-10 test set and, for every
HRG-Delta layer, sample and group, records:
  * kappa_2 = sigma_max / sigma_min of the raw generator output G(x) in R^{d_g x r}
    (output of q_gen, before QR), computed in float64;
  * the orthogonality error ||Q^T Q - I_r||_2 of the float32 QR factor used by the model.
Writes results/qr_conditioning.json.
"""
import json
from pathlib import Path

import numpy as np
import torch
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.config import load_config
from models.resnet import ResNetBackbone
from models.hrg_delta import HRGDeltaLayer

EXP = "cifar10_beta_02"
truth = json.load(open("results/canonical_truth.json"))
seed_dirs = {s: v["seed_dir"] for s, v in truth["experiments"][EXP]["per_seed"].items()}
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tf = T.Compose([T.ToTensor(), T.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))])
testset = torchvision.datasets.CIFAR10(root="data", train=False, download=True, transform=tf)
loader = DataLoader(testset, batch_size=500, shuffle=False, num_workers=2)

out = {"experiment": EXP, "split": "CIFAR-10 test (10,000 images)", "checkpoint": "checkpoint_best.pt", "per_seed": {}}
all_kappa, all_orth = [], []
for seed, sdir in seed_dirs.items():
    cfg = load_config(str(Path(sdir) / "config_resolved.yaml"))
    m = cfg["model"]
    model = ResNetBackbone(stem_channels=m["stem_channels"], stage_channels=m["stage_channels"],
                           blocks_per_stage=m["blocks_per_stage"], num_classes=cfg["dataset"]["num_classes"],
                           hrg_after_each_block=True,
                           hrg_kwargs={"rank": m["rank"], "groups": m["groups"], "dynamic_q": m["dynamic_q"],
                                       "dynamic_beta": m["dynamic_beta"], "beta_max": m["beta_max"]}).to(device)
    ck = torch.load(Path(sdir) / "checkpoint_best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ck["model_state"], strict=True)
    model.eval()
    layers = [mod for mod in model.modules() if isinstance(mod, HRGDeltaLayer)]
    kap = {i: [] for i in range(len(layers))}
    orth = {i: [] for i in range(len(layers))}
    hooks = []
    for i, lay in enumerate(layers):
        def hook(mod, inp, outp, i=i, lay=lay):
            raw = outp.view(outp.size(0), lay.groups, lay.group_dim, lay.rank)
            s = torch.linalg.svdvals(raw.double())
            kap[i].append((s[..., 0] / s[..., -1]).flatten().cpu())
            q, _ = torch.linalg.qr(raw, mode="reduced")
            e = torch.linalg.matrix_norm(q.transpose(-1, -2) @ q - torch.eye(lay.rank, device=q.device), ord=2)
            orth[i].append(e.flatten().cpu())
        hooks.append(lay.q_gen.register_forward_hook(hook))
    correct = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            correct += (model(x).argmax(1) == y).sum().item()
    for h in hooks:
        h.remove()
    rec = {"seed_dir": sdir, "test_accuracy_check": 100.0 * correct / len(testset), "layers": {}}
    for i in kap:
        k = torch.cat(kap[i]).numpy(); o = torch.cat(orth[i]).numpy()
        all_kappa.append(k); all_orth.append(o)
        rec["layers"][str(i)] = {"kappa_min": float(k.min()), "kappa_median": float(np.median(k)),
                                 "kappa_p99": float(np.percentile(k, 99)), "kappa_max": float(k.max()),
                                 "orth_err_max": float(o.max())}
    out["per_seed"][seed] = rec
    print(seed, rec["test_accuracy_check"], {l: (round(v["kappa_min"], 2), round(v["kappa_median"], 2), round(v["kappa_max"], 2), f'{v["orth_err_max"]:.1e}') for l, v in rec["layers"].items()})

K = np.concatenate(all_kappa); O = np.concatenate(all_orth)
out["overall"] = {"n_matrices": int(K.size), "kappa_min": float(K.min()), "kappa_p1": float(np.percentile(K, 1)),
                  "kappa_median": float(np.median(K)), "kappa_p99": float(np.percentile(K, 99)),
                  "kappa_max": float(K.max()), "orth_err_median": float(np.median(O)), "orth_err_max": float(O.max())}
print(out["overall"])
json.dump(out, open("results/qr_conditioning.json", "w"), indent=2)
