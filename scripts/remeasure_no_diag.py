"""Remeasure latency / train step / peak memory with and without the per-forward
diagnostic host syncs (.item()) of HRGDeltaLayer, plus the share of time spent in QR.

Usage (from repository root):
    python scripts/remeasure_no_diag.py time     -> results/complexity_no_diag.json
    python scripts/remeasure_no_diag.py profile  -> results/qr_share_no_diag.json
        (run in a separate process: the profiler leaves CUPTI instrumentation active
        and slows subsequent timings)
"""
import json
import os
import statistics
import sys
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.chdir(ROOT)

from utils.config import load_config
from scripts.build_canonical_truth import build_model_from_config
from scripts.measure_all_complexities import measure_one
from models.hrg_delta import HRGDeltaLayer


def build(conf):
    return build_model_from_config(load_config(f"configs/{conf}.yaml"))


def set_diag(model, on):
    for mod in model.modules():
        if isinstance(mod, HRGDeltaLayer):
            mod.enable_diagnostics = on


def train_step(m, dev, warm=20, iters=100):
    m.train()
    opt = torch.optim.SGD(m.parameters(), lr=0.01, momentum=0.9)
    x = torch.randn(128, 3, 32, 32, device=dev)
    y = torch.randint(0, 10, (128,), device=dev)
    lossf = torch.nn.CrossEntropyLoss()

    def step():
        opt.zero_grad(set_to_none=True)
        lossf(m(x), y).backward()
        opt.step()

    for _ in range(warm):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(dev)
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        step()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters, torch.cuda.max_memory_allocated(dev) / 2**20


def qr_share(m, dev, bs):
    m.eval()
    x = torch.randn(bs, 3, 32, 32, device=dev)
    from torch.profiler import profile, ProfilerActivity

    with torch.no_grad():
        for _ in range(20):
            m(x)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(50):
                m(x)
            torch.cuda.synchronize()
    ev = prof.key_averages()
    tot = sum(e.self_device_time_total for e in ev)
    qr = sum(
        e.self_device_time_total
        for e in ev
        if any(k in e.key.lower() for k in ("qr", "geqrf", "orgqr", "householder", "magma", "cusolver", "larf"))
    )
    return round(100.0 * qr / tot, 1) if tot else None


def main():
    confs = [
        "cifar10_vanilla",
        "cifar10_residual_adapter_parameter_matched",
        "cifar10_senet",
        "cifar10_canet",
        "cifar10_ddl",
        "cifar10_rank_1",
        "cifar10_beta_02",
        "cifar10_g1_r16",
        "cifar10_g8_r2",
    ]
    delta = set(confs[4:])
    only = os.environ.get("ONLY")
    reps = int(os.environ.get("REPS", "2"))
    outname = os.environ.get("OUTNAME", "complexity_no_diag.json")
    if only:
        allowed = set(only.split(","))
        confs = [c for c in confs if c in allowed]

    dev = torch.device("cuda")
    mode = sys.argv[1] if len(sys.argv) > 1 else "time"
    out_dir = os.path.join(ROOT, "results")
    os.makedirs(out_dir, exist_ok=True)

    if mode == "profile":
        res = {}
        for conf in confs:
            if conf not in delta:
                continue
            m = build(conf).to(dev)
            set_diag(m, False)
            res[conf] = {"qr_share_b1_pct": qr_share(m, dev, 1), "qr_share_b128_pct": qr_share(m, dev, 128)}
            print(conf, res[conf], flush=True)
        with open(os.path.join(out_dir, "qr_share_no_diag.json"), "w") as f:
            json.dump(res, f, indent=1)
        return

    out = {}
    for rep in range(reps):
        for conf in confs:
            for diag in ([True, False] if conf in delta else [True]):
                key = f"{conf}|{'diag' if diag else 'nodiag'}"
                torch.manual_seed(0)
                m = build(conf).to(dev)
                set_diag(m, diag)
                r = out.setdefault(key, {"b1": [], "b128": [], "step": [], "mem": []})
                m.eval()
                r["b1"].append(round(measure_one(m, dev, 1), 3))
                r["b128"].append(round(measure_one(m, dev, 128), 3))
                st, mem = train_step(m, dev)
                r["step"].append(round(st, 2))
                r["mem"].append(round(mem))
                print(rep, key, r, flush=True)
                del m
                torch.cuda.empty_cache()

    summary = {
        k: {
            "b1": round(statistics.mean(v["b1"]), 2),
            "b128": round(statistics.mean(v["b128"]), 2),
            "step": round(statistics.mean(v["step"]), 1),
            "mem": int(statistics.mean(v["mem"])),
            "raw": v,
        }
        for k, v in out.items()
    }
    payload = {
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "protocol": (
            f"measure_one (100 warm-up, 1000 timed, CUDA events); "
            f"train step: 100 SGD steps at b=128 after 20 warm-up; {reps} repetitions"
        ),
        "results": summary,
    }
    with open(os.path.join(out_dir, outname), "w") as f:
        json.dump(payload, f, indent=1)
    print(f"saved to results/{outname}")


if __name__ == "__main__":
    main()
