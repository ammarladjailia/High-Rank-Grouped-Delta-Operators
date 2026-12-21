"""Gate logits of the delta layers for beta_max in {1, 2, 3} (manuscript Section 6.3.2, Figure 7b).

beta = beta_max * sigmoid(z). For the validation-selected checkpoints of the five canonical
seeds and the first 1,000 CIFAR-10 test images, records per layer the mean logit z, its SD,
the mean |z|, the bias of the gate hypernetwork (initialized at -1) and the norm of its weights.
Writes results/gate_logits.json.  Run: bash scripts/py312.sh scripts/analyze_gate_logits.py
"""
import json, torch, numpy as np, torchvision, torchvision.transforms as T
from utils.config import load_config
from models.resnet import ResNetBackbone
from models.hrg_delta import HRGDeltaLayer

SEEDS = [2026, 42, 123, 456, 789]
RUNS = {"beta_01": "cifar10_beta_01", "beta_02": "cifar10_beta_02", "beta_03": "cifar10_beta_03"}


def seed_dir(exp, s):
    if exp == "cifar10_beta_02" and s == 2026:
        return "outputs/cifar10_beta_02_rerun_seed2026/seed_2026"
    return f"outputs/{exp}/seed_{s}"


def main():
    torch.set_num_threads(4)
    tf = T.Compose([T.ToTensor(), T.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))])
    ds = torchvision.datasets.CIFAR10("data", train=False, download=False, transform=tf)
    x = torch.stack([ds[i][0] for i in range(1000)])
    out = {}
    for tag, exp in RUNS.items():
        m = load_config(f"configs/{exp}.yaml")["model"]
        rows = []
        for s in SEEDS:
            net = ResNetBackbone(stem_channels=m["stem_channels"], stage_channels=m["stage_channels"],
                                 blocks_per_stage=m["blocks_per_stage"], num_classes=10, hrg_after_each_block=True,
                                 hrg_kwargs=dict(rank=m["rank"], groups=m["groups"], dynamic_q=m["dynamic_q"],
                                                 dynamic_beta=m["dynamic_beta"], beta_max=m["beta_max"]))
            ck = torch.load(f"{seed_dir(exp, s)}/checkpoint_best.pt", map_location="cpu", weights_only=False)
            net.load_state_dict(ck.get("model_state", ck.get("model", ck)))
            net.eval()
            layers = [mod for mod in net.modules() if isinstance(mod, HRGDeltaLayer)]
            Z = {}
            for i, L in enumerate(layers):
                L.beta_gen.register_forward_hook(lambda mod, inp, o, i=i: Z.__setitem__(i, o.detach()))
            with torch.no_grad():
                net(x)
            for i, L in enumerate(layers):
                z, b = Z[i], L.beta_gen.bias
                rows.append((i, z.mean().item(), z.std().item(), z.abs().mean().item(), b.mean().item(),
                             b.abs().max().item(), L.beta_gen.weight.norm().item()))
        keys = ["z_mean", "z_std", "abs_z_mean", "bias_mean", "abs_bias_max", "weight_norm"]
        out[tag] = {"beta_max": m["beta_max"], "layers": {
            str(i): dict(zip(keys, np.array([r[1:] for r in rows if r[0] == i]).mean(0).round(4).tolist())) for i in range(4)}}
    json.dump(out, open("results/gate_logits.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
