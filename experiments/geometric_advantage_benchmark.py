import json
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def create_spiked_task(G: int = 4, dg: int = 16, r: int = 4, num_classes: int = 10, ctx_dim: int = 8, seed: int = 42):
    """Create shared class prototypes and subspace-orientation map for one seed."""
    gen = torch.Generator().manual_seed(seed)
    prototypes = F.normalize(torch.randn(num_classes, G, r, generator=gen), dim=-1)
    w_orient = torch.randn(ctx_dim, G * dg * r, generator=gen) / np.sqrt(ctx_dim)
    return prototypes, w_orient


def sample_spiked_dataset(
    prototypes: torch.Tensor,
    w_orient: torch.Tensor,
    num_samples: int,
    noise_scale: float,
    G: int = 4,
    dg: int = 16,
    r: int = 4,
    ctx_dim: int = 8,
    sample_seed: int = 0,
):
    """Sample inputs [z, x_feat] where signal lies in Q*(z) and noise lies in S^perp(z)."""
    gen = torch.Generator().manual_seed(sample_seed)
    num_classes = prototypes.size(0)
    labels = torch.randint(0, num_classes, (num_samples,), generator=gen)

    z = torch.randn(num_samples, ctx_dim, generator=gen)
    raw_u = (z @ w_orient).view(num_samples, G, dg, r)
    q_true, _ = torch.linalg.qr(raw_u, mode="reduced")  # [N, G, dg, r]

    proto_y = prototypes[labels]  # [N, G, r]
    eps_sig = 0.05 * torch.randn(num_samples, G, r, generator=gen)
    sig = torch.einsum("ngdr,ngr->ngd", q_true, proto_y + eps_sig)

    xi = torch.randn(num_samples, G, dg, generator=gen)
    proj_xi = torch.einsum("ngdr,ngd->ngr", q_true, xi)
    eta_perp = xi - torch.einsum("ngdr,ngr->ngd", q_true, proj_xi)
    distractor = noise_scale * eta_perp

    x_feats = (sig + distractor).reshape(num_samples, G * dg)
    x_full = torch.cat([z, x_feats], dim=-1)  # [N, ctx_dim + G*dg]
    return x_full, labels


class ClassifierHead(nn.Module):
    def __init__(self, in_dim: int = 72, hidden_dim: int = 128, num_classes: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class VanillaResidualModel(nn.Module):
    """Parameter-matched standard residual MLP block + shared classifier."""

    def __init__(self, ctx_dim: int = 8, feat_dim: int = 64, hidden_res: int = 148, num_classes: int = 10):
        super().__init__()
        self.ctx_dim = ctx_dim
        self.res_block = nn.Sequential(
            nn.Linear(ctx_dim + feat_dim, hidden_res, bias=False),
            nn.BatchNorm1d(hidden_res),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_res, feat_dim, bias=False),
            nn.BatchNorm1d(feat_dim),
        )
        self.head = ClassifierHead(ctx_dim + feat_dim, 128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = x[:, : self.ctx_dim]
        feat = x[:, self.ctx_dim :]
        h = F.relu(feat + self.res_block(x), inplace=True)
        return self.head(torch.cat([z, h], dim=-1))


class SENetResidualModel(nn.Module):
    """Parameter-matched residual block + Squeeze-and-Excitation channel gating."""

    def __init__(self, ctx_dim: int = 8, feat_dim: int = 64, hidden_res: int = 144, num_classes: int = 10):
        super().__init__()
        self.ctx_dim = ctx_dim
        self.res_block = nn.Sequential(
            nn.Linear(ctx_dim + feat_dim, hidden_res, bias=False),
            nn.BatchNorm1d(hidden_res),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_res, feat_dim, bias=False),
            nn.BatchNorm1d(feat_dim),
        )
        self.se = nn.Sequential(
            nn.Linear(ctx_dim + feat_dim, 16),
            nn.ReLU(inplace=True),
            nn.Linear(16, feat_dim),
            nn.Sigmoid(),
        )
        self.head = ClassifierHead(ctx_dim + feat_dim, 128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = x[:, : self.ctx_dim]
        feat = x[:, self.ctx_dim :]
        h = F.relu(feat + self.res_block(x), inplace=True)
        w = self.se(torch.cat([z, h], dim=-1))
        h = h * w
        return self.head(torch.cat([z, h], dim=-1))


class CANetResidualModel(nn.Module):
    """Parameter-matched residual block + two-branch coordinate/grouped channel attention."""

    def __init__(self, ctx_dim: int = 8, feat_dim: int = 64, hidden_res: int = 140, num_classes: int = 10):
        super().__init__()
        self.ctx_dim = ctx_dim
        self.res_block = nn.Sequential(
            nn.Linear(ctx_dim + feat_dim, hidden_res, bias=False),
            nn.BatchNorm1d(hidden_res),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_res, feat_dim, bias=False),
            nn.BatchNorm1d(feat_dim),
        )
        self.ca_shared = nn.Sequential(
            nn.Linear(ctx_dim + feat_dim, 16),
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True),
        )
        self.ca_branch1 = nn.Linear(16, feat_dim)
        self.ca_branch2 = nn.Linear(16, feat_dim)
        self.head = ClassifierHead(ctx_dim + feat_dim, 128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = x[:, : self.ctx_dim]
        feat = x[:, self.ctx_dim :]
        h = F.relu(feat + self.res_block(x), inplace=True)
        s = self.ca_shared(torch.cat([z, h], dim=-1))
        w = torch.sigmoid(self.ca_branch1(s)) * torch.sigmoid(self.ca_branch2(s))
        h = h * w
        return self.head(torch.cat([z, h], dim=-1))


class DDLResidualModel(nn.Module):
    """Parameter-matched true rank-1 residual Deep Delta Learning layer: x + beta * q q^T (V(x) - x)."""

    def __init__(self, ctx_dim: int = 8, feat_dim: int = 64, value_hidden: int = 128, num_classes: int = 10):
        super().__init__()
        self.ctx_dim = ctx_dim
        self.feat_dim = feat_dim
        self.q_gen = nn.Linear(ctx_dim + feat_dim, feat_dim)
        self.beta_gen = nn.Linear(ctx_dim + feat_dim, 1)
        nn.init.constant_(self.beta_gen.bias, -1.0)
        self.value_map = nn.Sequential(
            nn.Linear(feat_dim, value_hidden, bias=False),
            nn.BatchNorm1d(value_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(value_hidden, feat_dim, bias=False),
            nn.BatchNorm1d(feat_dim),
            nn.ReLU(inplace=True),
        )
        self.head = ClassifierHead(ctx_dim + feat_dim, 128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = x[:, : self.ctx_dim]
        feat = x[:, self.ctx_dim :]
        q = F.normalize(self.q_gen(x), dim=-1, eps=1e-8)
        beta = 2.0 * torch.sigmoid(self.beta_gen(x))
        v = self.value_map(feat)
        residual = v - feat
        proj = (residual * q).sum(dim=-1, keepdim=True)
        h = feat + beta * proj * q
        return self.head(torch.cat([z, h], dim=-1))


class HRGDeltaResidualModel(nn.Module):
    """True residual HRG-Delta layer: x + Q B Q^T (V(x) - x) per channel group."""

    def __init__(self, ctx_dim: int = 8, G: int = 4, dg: int = 16, r: int = 4, num_classes: int = 10):
        super().__init__()
        self.ctx_dim = ctx_dim
        self.G = G
        self.dg = dg
        self.r = r
        feat_dim = G * dg

        self.q_gen = nn.Linear(ctx_dim + feat_dim, G * dg * r)
        self.beta_gen = nn.Linear(ctx_dim + feat_dim, G * r)
        nn.init.constant_(self.beta_gen.bias, -1.0)
        self.value_map = nn.Sequential(
            nn.Conv1d(feat_dim, feat_dim, kernel_size=1, groups=G, bias=False),
            nn.BatchNorm1d(feat_dim),
            nn.ReLU(inplace=True),
        )
        self.head = ClassifierHead(ctx_dim + feat_dim, 128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.size(0)
        z = x[:, : self.ctx_dim]
        feat = x[:, self.ctx_dim :]

        raw_q = self.q_gen(x).view(b, self.G, self.dg, self.r)
        q, _ = torch.linalg.qr(raw_q, mode="reduced")  # [B, G, dg, r]
        beta = 2.0 * torch.sigmoid(self.beta_gen(x)).view(b, self.G, self.r)  # [B, G, r]

        v = self.value_map(feat.unsqueeze(-1)).squeeze(-1)  # [B, G*dg]
        res_grouped = (v - feat).view(b, self.G, self.dg)
        proj = torch.einsum("bgdr,bgd->bgr", q, res_grouped)
        gated = beta * proj
        update = torch.einsum("bgdr,bgr->bgd", q, gated).reshape(b, self.G * self.dg)

        h = feat + update
        return self.head(torch.cat([z, h], dim=-1))


def train_and_eval(model, train_x, train_y, test_x, test_y, device, epochs: int = 50) -> float:
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    n_train = train_x.size(0)
    batch_size = 64

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n_train)
        for i in range(0, n_train, batch_size):
            idx = perm[i : i + batch_size]
            xb, yb = train_x[idx].to(device), train_y[idx].to(device)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

    model.eval()
    with torch.no_grad():
        preds = model(test_x.to(device)).argmax(dim=-1)
        acc = (preds == test_y.to(device)).float().mean().item() * 100.0
    return acc


def run_benchmark():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu", action="store_true", help="Run on CPU to avoid GPU contention.")
    args = parser.parse_args()

    if args.cpu:
        torch.set_num_threads(4)
        device = torch.device("cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Spiked Multi-Subspace Covariance Benchmark Sweep (Device: {device}) ===", flush=True)

    seeds = [42, 123, 456, 789, 2026]
    sigmas = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    models = {
        "Vanilla ResNet": lambda: VanillaResidualModel(),
        "SE-Net": lambda: SENetResidualModel(),
        "CA-Net": lambda: CANetResidualModel(),
        "DDL (r=1, G=1)": lambda: DDLResidualModel(),
        "HRG-Delta (r=4, G=4)": lambda: HRGDeltaResidualModel(),
    }

    param_counts = {name: sum(p.numel() for p in ctor().parameters()) for name, ctor in models.items()}
    print("Model parameter counts:", param_counts, flush=True)

    per_seed_records = []
    summary_records = []

    for sigma in sigmas:
        print(f"\n--- sigma_distractor = {sigma} ---", flush=True)
        sigma_res = {m: [] for m in models}
        for s in seeds:
            prototypes, w_orient = create_spiked_task(seed=s)
            train_x, train_y = sample_spiked_dataset(prototypes, w_orient, 4000, sigma, sample_seed=s * 100 + 1)
            test_x, test_y = sample_spiked_dataset(prototypes, w_orient, 1000, sigma, sample_seed=s * 100 + 2)

            for name, ctor in models.items():
                set_seed(s)
                acc = train_and_eval(ctor(), train_x, train_y, test_x, test_y, device, epochs=50)
                sigma_res[name].append(acc)
                per_seed_records.append({
                    "sigma_distractor": sigma,
                    "model": name,
                    "seed": s,
                    "test_accuracy": acc,
                    "params": param_counts[name],
                })

        for name, accs in sigma_res.items():
            mean_acc = float(np.mean(accs))
            sd_acc = float(np.std(accs, ddof=1))
            print(f"  {name:<22} ({param_counts[name]:,} params): {mean_acc:.2f}% ± {sd_acc:.2f}%")
            summary_records.append({
                "sigma_distractor": sigma,
                "model": name,
                "params": param_counts[name],
                "accuracy_mean": mean_acc,
                "accuracy_sd": sd_acc,
                "seeds": accs,
            })

    out_dir = "outputs/geometric_benchmark"
    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame(per_seed_records).to_csv(os.path.join(out_dir, "geometric_advantage_per_seed.csv"), index=False)
    pd.DataFrame(summary_records).to_csv(os.path.join(out_dir, "geometric_advantage_5seeds.csv"), index=False)
    with open(os.path.join(out_dir, "geometric_advantage_summary.json"), "w") as f:
        json.dump({"param_counts": param_counts, "sigmas": sigmas, "seeds": seeds, "summary": summary_records}, f, indent=2)
    print(f"\nSaved benchmark results to {out_dir}/")


if __name__ == "__main__":
    run_benchmark()
