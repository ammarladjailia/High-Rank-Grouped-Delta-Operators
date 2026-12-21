"""Linear probe and Fisher ratio of the last-stage features (manuscript Section 6.5, Table 10).

This is the script that produced results/representation_diagnostics_per_seed.csv,
representation_diagnostics_statistics.csv and representation_paired_comparisons.csv:
features of the last residual stage before global pooling (128 x 16 x 16), flattened;
scatter/Fisher ratio on the test set (normalized by 1/N); standardized logistic-regression
probe trained on the training set; five canonical seeds; paired t-tests vs. the adapter.
Run from the repository root:  bash scripts/py312.sh scripts/recalc_representations.py
(outputs are written to the current directory, then copied to results/).
"""
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from models.resnet import ResNetBackbone
from models.baselines import ParameterMatchedResNet, ResidualAdapterParameterMatchedResNet, SENetBackbone, CANetBackbone
import os
import json
import scipy.stats as stats

# Config map for the 5 models
models_info = {
    "Vanilla ResNet": {
        "dir": "cifar10_vanilla",
        "cfg": "configs/cifar10_vanilla.yaml"
    },
    "SE-Net": {
        "dir": "cifar10_senet",
        "cfg": "configs/cifar10_senet.yaml"
    },
    "CA-Net": {
        "dir": "cifar10_canet",
        "cfg": "configs/cifar10_canet.yaml"
    },
    "Residual adapter parameter-matched": {
        "dir": "cifar10_residual_adapter_parameter_matched",
        "cfg": "configs/cifar10_residual_adapter_parameter_matched.yaml"
    },
    "HRG-Delta full dynamic": {
        "dir": "cifar10_full_dynamic",
        "cfg": "configs/cifar10_full_dynamic.yaml"
    }
}

seeds = [42, 123, 456, 789, 2026]

def load_config(cfg_path):
    from utils.config import load_config as _lc
    return _lc(cfg_path)

def build_model(config_path):
    cfg = load_config(config_path)
    backbone_name = cfg.get("model", {}).get("backbone", "ResNet8")
    hrg_after = cfg.get("model", {}).get("hrg_after_each_block", False)
    
    kwargs = {
        "stem_channels": cfg["model"]["stem_channels"],
        "stage_channels": cfg["model"]["stage_channels"],
        "blocks_per_stage": cfg["model"]["blocks_per_stage"],
        "num_classes": cfg["dataset"]["num_classes"],
        "hrg_after_each_block": hrg_after
    }
    
    if "adapter_kwargs" in cfg["model"]:
        kwargs["adapter_kwargs"] = cfg["model"]["adapter_kwargs"]
    
    if hrg_after and backbone_name not in ["ParameterMatchedResNet", "SENet", "CANet", "ResidualAdapterParameterMatchedResNet"]:
        kwargs["hrg_kwargs"] = {
            "rank": cfg["model"]["rank"],
            "groups": cfg["model"]["groups"],
            "dynamic_q": cfg["model"]["dynamic_q"],
            "dynamic_beta": cfg["model"]["dynamic_beta"],
            "beta_max": cfg["model"]["beta_max"]
        }
    
    if backbone_name == "VanillaResNet" or (backbone_name == "ResNet8" and not hrg_after):
        kwargs["hrg_after_each_block"] = False
        kwargs.pop("hrg_kwargs", None)
        model = ResNetBackbone(**kwargs)
    elif backbone_name == "ResidualAdapterParameterMatchedResNet":
        model = ResidualAdapterParameterMatchedResNet(**kwargs)
    elif backbone_name == "SENet":
        model = SENetBackbone(**kwargs)
    elif backbone_name == "CANet":
        model = CANetBackbone(**kwargs)
    else:
        model = ResNetBackbone(**kwargs)
    
    return model

def extract_features(model, dataloader, device):
    model.eval()
    all_features = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs = inputs.to(device)
            features = model.forward_features(inputs)
            features = features.view(features.size(0), -1) # Flatten
            all_features.append(features.cpu())
            all_labels.append(targets.cpu())
            
    return torch.cat(all_features, dim=0), torch.cat(all_labels, dim=0)

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    
    trainset = torchvision.datasets.CIFAR10(root="./data", train=True, download=True, transform=transform_test)
    testset = torchvision.datasets.CIFAR10(root="./data", train=False, download=True, transform=transform_test)
    
    trainloader = DataLoader(trainset, batch_size=256, shuffle=False, num_workers=2)
    testloader = DataLoader(testset, batch_size=256, shuffle=False, num_workers=2)
    
    csv_file = "representation_diagnostics_per_seed.csv"
    if os.path.exists(csv_file):
        df_existing = pd.read_csv(csv_file)
        completed = set(zip(df_existing["Model"], df_existing["Seed"]))
    else:
        completed = set()
        with open(csv_file, "w") as f:
            f.write("Model,Seed,S_w,S_b,Fisher_Ratio,Linear_Probe_Acc,Norm_Mean,Norm_SD,Checkpoint\n")
    
    for model_name, info in models_info.items():
        print(f"Processing {model_name}...")
        for seed in seeds:
            if (model_name, seed) in completed:
                print(f"  Seed {seed} already processed.")
                continue
                
            ckpt_path = f"outputs/{info['dir']}/seed_{seed}/checkpoint_best.pt"
            
            if not os.path.exists(ckpt_path):
                print(f"Missing checkpoint for {model_name} seed {seed}")
                continue
                
            model = build_model(info['cfg'])
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            if 'model_state' in ckpt:
                model.load_state_dict(ckpt['model_state'], strict=True)
            elif 'model' in ckpt:
                model.load_state_dict(ckpt['model'], strict=True)
            else:
                model.load_state_dict(ckpt, strict=True)
            
            model = model.to(device)
            
            test_feat, test_labels = extract_features(model, testloader, device)
            train_feat, train_labels = extract_features(model, trainloader, device)
            
            N = test_feat.size(0)
            classes = torch.unique(test_labels)
            C = len(classes)
            mu = test_feat.mean(dim=0)
            
            S_w = 0.0
            S_b = 0.0
            
            for c in classes:
                mask = (test_labels == c)
                z_c = test_feat[mask]
                n_c = z_c.size(0)
                
                mu_c = z_c.mean(dim=0)
                S_w += (z_c - mu_c).norm(dim=1).pow(2).sum()
                S_b += n_c * (mu_c - mu).norm().pow(2)
                
            S_w = (S_w / N).item()
            S_b = (S_b / N).item()
            fisher_ratio = S_b / (S_w + 1e-8)
            
            X_train = train_feat.numpy()
            y_train = train_labels.numpy()
            X_test = test_feat.numpy()
            y_test = test_labels.numpy()
            
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            clf = LogisticRegression(max_iter=1000, random_state=42, n_jobs=-1)
            clf.fit(X_train_scaled, y_train)
            
            linear_probe_acc = clf.score(X_test_scaled, y_test) * 100.0
            
            norms = test_feat.norm(dim=1)
            norm_mean = norms.mean().item()
            norm_sd = norms.std(unbiased=True).item()
            
            row_str = f'"{model_name}",{seed},{S_w},{S_b},{fisher_ratio},{linear_probe_acc},{norm_mean},{norm_sd},"{ckpt_path}"\n'
            with open(csv_file, "a") as f:
                f.write(row_str)
            
            print(f"  Seed {seed} -> Lp: {linear_probe_acc:.2f}%, F: {fisher_ratio:.2f}")

    df = pd.read_csv(csv_file)
    stats_rows = []
    for model_name in df['Model'].unique():
        sub_df = df[df['Model'] == model_name]
        row = {"Model": model_name}
        for metric in ["S_w", "S_b", "Fisher_Ratio", "Linear_Probe_Acc"]:
            vals = sub_df[metric].values
            mean_val = np.mean(vals)
            sd_val = np.std(vals, ddof=1)
            ci = stats.t.ppf(0.975, 4) * (sd_val / np.sqrt(5))
            row[f"{metric}_mean"] = mean_val
            row[f"{metric}_sd"] = sd_val
            row[f"{metric}_ci95"] = ci
        stats_rows.append(row)
        
    df_stats = pd.DataFrame(stats_rows)
    
    hrg_df = df[df['Model'] == 'HRG-Delta full dynamic']
    comparisons = []
    
    for metric in ["S_w", "S_b", "Fisher_Ratio", "Linear_Probe_Acc"]:
        hrg_vals = hrg_df.sort_values("Seed")[metric].values
        
        for base_model in ["Vanilla ResNet", "SE-Net", "CA-Net", "Residual adapter parameter-matched"]:
            base_df = df[df['Model'] == base_model].sort_values("Seed")
            base_vals = base_df[metric].values
            
            diff = hrg_vals - base_vals
            diff_mean = np.mean(diff)
            diff_sd = np.std(diff, ddof=1)
            t_stat, p_val = stats.ttest_rel(hrg_vals, base_vals)
            dz = diff_mean / diff_sd
            ci = stats.t.ppf(0.975, 4) * (diff_sd / np.sqrt(5))
            
            comparisons.append({
                "Metric": metric,
                "Baseline": base_model,
                "Diff_Mean": diff_mean,
                "Diff_SD": diff_sd,
                "Diff_CI95": ci,
                "t_stat": t_stat,
                "p_value": p_val,
                "d_z": dz,
                "signs": str(list(np.sign(diff)))
            })
            
    df_comps = pd.DataFrame(comparisons)
    df_stats.to_csv("representation_diagnostics_statistics.csv", index=False)
    df_comps.to_csv("representation_paired_comparisons.csv", index=False)
    
if __name__ == "__main__":
    main()
