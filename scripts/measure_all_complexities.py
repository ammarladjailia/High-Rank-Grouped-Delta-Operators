"""Measure exact trainable params, MACs, and latency (b=1 and b=128) on GPU for all models."""

import csv
import json
import os
import sys
import torch
import thop

sys.path.insert(0, os.path.abspath("."))
from utils.config import load_config
from scripts.build_canonical_truth import build_model_from_config


def measure_one(model: torch.nn.Module, device: torch.device, batch_size: int, warmup: int = 100, iters: int = 1000) -> float:
    model.eval()
    x = torch.randn(batch_size, 3, 32, 32, device=device)
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x)
        torch.cuda.synchronize(device)
        times = []
        for _ in range(iters):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            _ = model(x)
            end.record()
            torch.cuda.synchronize(device)
            times.append(start.elapsed_time(end))
    return float(sum(times) / len(times))


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    configs = [
        ("Vanilla ResNet", "cifar10_vanilla"),
        ("Param-matched Adapter", "cifar10_residual_adapter_parameter_matched"),
        ("SE-Net", "cifar10_senet"),
        ("CA-Net", "cifar10_canet"),
        ("DDL (r=1, G=1)", "cifar10_ddl"),
        ("Rank-1 Grouped (r=1, G=4)", "cifar10_rank_1"),
        ("HRG-Delta (r=4, G=4)", "cifar10_beta_02"),
        ("HRG-Delta (r=16, G=1)", "cifar10_g1_r16"),
        ("HRG-Delta (r=2, G=8)", "cifar10_g8_r2"),
    ]

    rows = []
    for label, conf in configs:
        cfg = load_config(f"configs/{conf}.yaml")
        model = build_model_from_config(cfg).to(device)
        params = sum(p.numel() for p in model.parameters())
        dummy = torch.randn(1, 3, 32, 32, device=device)
        macs, _ = thop.profile(model, inputs=(dummy,), verbose=False)
        lat1 = measure_one(model, device, batch_size=1)
        lat128 = measure_one(model, device, batch_size=128)
        rec = {
            "label": label,
            "experiment": conf,
            "params": int(params),
            "params_k": int(round(params / 1000.0)),
            "macs_m": round(macs / 1e6, 2),
            "latency_b1_ms": round(lat1, 2),
            "latency_b128_ms": round(lat128, 2),
        }
        rows.append(rec)
        print(rec)

    os.makedirs("results", exist_ok=True)
    with open("results/complexity_canonical.json", "w") as f:
        json.dump(rows, f, indent=2)
    with open("results/complexity_canonical.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("Saved results/complexity_canonical.json and results/complexity_canonical.csv")


if __name__ == "__main__":
    main()
