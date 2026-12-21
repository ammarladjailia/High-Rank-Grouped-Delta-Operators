# High-Rank Grouped Delta Operators (HRG-Delta)

[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25460150-blue.svg)](https://doi.org/10.5281/zenodo.25460150)

Official PyTorch implementation and empirical replication package for the research paper:  
**"High-Rank Grouped Delta Operators for Structured Subspace Parameterization and Spectral Analysis in Residual Networks"**, manuscript submitted to *Scientific Reports* (Springer Nature) and currently under review.

---

## Table of Contents
1. [Overview & Theoretical Background](#overview--theoretical-background)
2. [Authors & Affiliations](#authors--affiliations)
3. [Repository Structure](#repository-structure)
4. [System Requirements & Prerequisites](#system-requirements--prerequisites)
5. [Installation Guide](#installation-guide)
6. [Quick Start Demo (< 2 seconds)](#quick-start-demo--2-seconds)
7. [Unit Testing](#unit-testing)
8. [Reproduction Guide](#reproduction-guide)
   - [Synthetic Dynamical Systems (Table 4 & Figure 1)](#synthetic-dynamical-systems-table-4--figure-1)
   - [CIFAR-10 Baselines (Table 5 & Figure 2)](#cifar-10-baselines-table-5--figure-2)
   - [Gating Domain Analysis (Table 6 & Figure 3)](#gating-domain-analysis-table-6--figure-3)
   - [Component Disentanglement (Table 7)](#component-disentanglement-table-7)
   - [Subspace Rank Sweep (Table 8 & Figure 4)](#subspace-rank-sweep-table-8--figure-4)
   - [Group Partitioning at Fixed Total Rank (Table 9 & Figure 5)](#group-partitioning-at-fixed-total-rank-table-9--figure-5)
   - [Feature Representations & Linear Probes (Table 10)](#feature-representations--linear-probes-table-10)
   - [QR Conditioning of the Basis Generator (Section 6.6)](#qr-conditioning-of-the-basis-generator-section-66)
   - [Complexity, FLOPs & Inference Latency (Tables 5 & 11)](#complexity-flops--inference-latency-tables-5--11)
   - [MNIST (Table 5)](#mnist-table-5)
   - [Unified Figure Reproduction](#unified-figure-reproduction)
   - [Statistical Significance Testing](#statistical-significance-testing)
   - [Source-Level Audit](#source-level-audit)
9. [Instant Replication via Pre-Computed Metrics](#instant-replication-via-pre-computed-metrics)
10. [Citation](#citation)
11. [License](#license)

---

## Overview & Theoretical Background

Standard residual connections compute translations of the form $x_{l+1} = x_l + F(x_l)$, which act along rank-1 unconstrained directions. **High-Rank Grouped Delta (HRG-Delta)** operators generalize residual learning by partitioning feature channels into $G$ disjoint groups and projecting the residual update onto dynamically generated $r$-dimensional orthonormal subspaces:

$$\mathbf{x}_{l+1} = \mathbf{x}_l + \sum_{g=1}^G \mathbf{Q}^{(g)}(\mathbf{x}_l) \, \mathbf{B}^{(g)}(\mathbf{x}_l) \, {\mathbf{Q}^{(g)}(\mathbf{x}_l)}^\top \Big( \mathcal{V}^{(g)}(\mathbf{x}_l) - \mathbf{x}_l \Big)$$

### Key Mathematical Properties
1. **Dynamic Orthonormal Basis $\mathbf{Q}^{(g)}(\mathbf{x}) \in \mathbb{R}^{d_g \times r}$**: Generated on the fly from input channel descriptors via hypernetworks and reduced QR decomposition, guaranteeing ${\mathbf{Q}^{(g)}}^\top \mathbf{Q}^{(g)} = \mathbf{I}_r$.
2. **Bounded Directional Gating $\mathbf{B}^{(g)}(\mathbf{x}) = \operatorname{diag}(\beta_1, \dots, \beta_r)$**: Gates are bounded within controlled intervals (e.g. $[0, 2]$) via scaled sigmoidal activations.
3. **Active Subspace vs. Orthogonal Complement**:
   - On the active subspace $\mathcal{S} = \operatorname{span}(\mathbf{Q})$, the fixed-basis surrogate operator $A = I - \mathbf{Q}\mathbf{B}\mathbf{Q}^\top$ has eigenvalues $\lambda_i = 1 - \beta_i$.
   - Strict Schur stability ($|\lambda_i| < 1$) holds if and only if $\beta_i \in (0, 2)$.
   - When $\beta_i \in (1, 2)$ (the **over-relaxed / hyper-projective regime**), $\lambda_i \in (-1, 0)$, producing controlled discrete directional sign inversions.
   - On the orthogonal complement $\mathcal{S}^\perp$, eigenvalues are identically $1$, preserving feature components outside the active subspace.
4. **Post-Block Architectural Placement**: Positioned directly following the residual block addition and its ReLU activation ($\mathbf{x}_{l+1} = T_{\text{HRG}}(\operatorname{ReLU}(F(\mathbf{x}_l) + \mathbf{x}_l))$), applying subspace corrections to non-negative activated representations without intervening second ReLUs.

---

## Authors & Affiliations

- **Ammar Ladjailia**$^1$ (Software, Methodology, Validation) — `a.ladjailia@univ-soukahras.dz`
- **Aida Bouzid**$^1$ (Formal Analysis, Investigation) — `a.bouzid@univ-soukahras.dz`
- **Hafed Zarzour**$^1$* (Conceptualization, Supervision, Project Administration) — `hafed.zarzour@univ-soukahras.dz`
- **Yonis Gulzar**$^2$* (Conceptualization, Funding Acquisition, Supervision) — `ygulzar@kfu.edu.sa`
- **Mohannad Alkanan**$^2$ (Software, Validation, Visualization) — `malkanaan@kfu.edu.sa`
- **Musrrat Ali**$^3$ (Formal Analysis, Validation) — `mkasim@kfu.edu.sa`

$^1$ Laboratory of Computer Science and Mathematics, University of Souk Ahras, Souk Ahras 41000, Algeria  
$^2$ Department of Management Information Systems, College of Business Administration, King Faisal University, Al-Ahsa 31982, Saudi Arabia  
$^3$ Department of Basic Sciences, General Administration of Preparatory Year, King Faisal University, Al-Ahsa 31982, Saudi Arabia  
*\*Corresponding authors*

---

## Repository Structure

```
├── configs/               # YAML configurations (CIFAR-10 and MNIST; seeds listed in each file)
│   ├── cifar10_vanilla.yaml
│   ├── cifar10_senet.yaml
│   ├── cifar10_canet.yaml
│   ├── cifar10_residual_adapter_parameter_matched.yaml
│   ├── cifar10_full_dynamic.yaml          # Canonical HRG-Delta (r=4, G=4, beta in [0,2])
│   ├── cifar10_beta_01.yaml               # HRG-Delta (beta in [0,1])
│   ├── cifar10_beta_03.yaml               # HRG-Delta (beta in [0,3])
│   ├── cifar10_rank_*.yaml                # Rank sweep configs (r=1, 2, 4, 8, 16)
│   ├── cifar10_group_*.yaml               # Group sweep configs (G=1, 2, 4, 8)
│   ├── cifar10_ddl.yaml                   # DDL baseline (r=1, G=1)
│   ├── cifar10_g1_r16.yaml, cifar10_g8_r2.yaml # Fixed total rank Gr=16
│   └── mnist_*.yaml                       # MNIST column of Table 5 (9 models)
├── models/                # PyTorch neural network modules
│   ├── hrg_delta.py       # Core HRGDeltaLayer implementation
│   ├── resnet.py          # ResNet-8 backbone and post-block integration
│   ├── baselines.py       # Parameter-matched adapter baseline
│   ├── se_net.py          # Squeeze-and-Excitation attention baseline
│   └── coordinate_attention.py # Coordinate Attention baseline
├── metrics/               # Evaluation and diagnostic tools
│   ├── spectral.py        # Active fixed-basis spectral proxy computation
│   ├── gating.py          # Gate distribution tracking and GateCollector
│   ├── representation.py  # Fisher ratio, Sw/Sb scatter, linear probe
│   └── complexity.py      # FLOPs, MACs, parameter counting, and latency
├── experiments/           # Benchmark and simulation experiments
│   ├── toy_dynamics_rev3.py # Toy systems of Table 4 and Figure 1 (Revision 3 protocol)
│   ├── toy_dynamics.py    # Earlier analytical version, kept for reference
│   └── geometric_advantage_benchmark.py # Representation margin benchmarking
├── scripts/               # Aggregation, measurement, figure and statistics scripts
│   ├── build_canonical_truth.py            # Builds results/canonical_truth.json from all runs
│   ├── regenerate_all_figures_rev3.py      # Figures from canonical_truth.json (Revision 3)
│   ├── measure_all_complexities.py         # Params, MACs, latency (Tables 5 & 11)
│   ├── remeasure_no_diag.py                # Idle-GPU latency without .item() syncs + QR share
│   ├── gate_exceedance_rev3.py             # Per-layer Pr(beta>1), Pr(beta>2) (Sections 6.3.2 & 6.4.4)
│   ├── measure_baseline_complexity.py      # Earlier single-model profiler
│   ├── measure_qr_conditioning.py          # kappa_2 of the basis generator (Section 6.6)
│   ├── recalc_representations.py           # Linear probe and Fisher ratio, 5 seeds (Table 10)
│   ├── compute_linear_probe.py             # SUPERSEDED earlier probe (pooled features, seed 42); not used
│   ├── analyze_gate_logits.py              # Gate logits for beta_max in {1,2,3} (Section 6.3.2, Fig. 7b)
│   ├── measure_qr_sigma_min.py             # sigma_min of the pre-QR generator (Assumption 4)
│   ├── compare_groups_fixed_rank.py        # Fixed total rank comparison (Table 9, Fig 5)
│   ├── statistical_tests_canonical.py      # Statistical tests with Holm-Bonferroni
│   ├── run_rev3_trainings.sh               # Revision 3 CIFAR-10 training queue
│   ├── run_mnist_rev3.sh, aggregate_mnist.py # MNIST runs and aggregation
│   ├── make_fig4_fig5_canonical.py         # Earlier rank & group figures
│   ├── plot_beta_distributions.py          # Gate histograms
│   ├── py312.sh                            # Runs a script with the repository root on PYTHONPATH
│   └── regenerate_all_figures_revision2.py, regenerate_fig10_sensitivity.py
│                                           # Revision 2 scripts, superseded (see below)
├── tests/                 # Unit test suite (pytest)
│   ├── test_hrg.py        # Forward/backward, QR orthogonality, gate bounds
│   ├── test_toy_dynamics.py # Eigenvalue recovery and stability boundaries
│   ├── test_parameter_matched_adapter.py # Baseline dimension matching
│   └── test_config.py     # Configuration loader validation
├── results/               # Audited result files (see "Instant Replication")
├── outputs/               # Toy-system summary and geometric benchmark outputs
├── figures/               # Shared plotting style (style.py); generated figures go here
├── audit/                 # run_audit.py: source-level audit of the manuscript
├── demo.py                # Minimal Working Example (< 2s execution)
├── train.py               # Main training pipeline (CIFAR-10)
├── train_mnist.py         # MNIST entry point (reuses train.py)
├── evaluate.py            # Model evaluation on test split
├── evaluate_checkpoint.py # Comprehensive diagnostic checkpoint evaluator
├── requirements.txt       # Dependencies
├── LICENSE                # MIT License
└── README.md              # This documentation
```

---

## System Requirements & Prerequisites

- **Operating System:** Linux (Ubuntu 20.04/22.04 LTS tested), macOS, or Windows 10/11 with WSL2.
- **Python:** Version 3.9 to 3.12 (experiments run with Python 3.12, CUDA 12.8 and PyTorch 2.10).
- **Hardware:**
  - *Standard replication:* Any CUDA-capable NVIDIA GPU with >= 6 GB VRAM (tested on NVIDIA RTX 4500 Ada 24GB).
  - *CPU fallback:* The code executes in CPU mode without modification for demos and small-scale testing.
- **Software Dependencies:** PyTorch, torchvision, NumPy, SciPy, Pandas, PyYAML, Matplotlib, scikit-learn, tqdm, thop, pytest (see `requirements.txt`).

---

## Installation Guide

### Option A: Standard Virtual Environment (Recommended, ~2 minutes)
```bash
# Clone the repository
git clone https://github.com/ammarladjailia/High-Rank-Grouped-Delta-Operators.git
cd High-Rank-Grouped-Delta-Operators

# Create and activate a clean virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies (PyTorch 2.10 with CUDA 12.8, as in the paper)
pip install --upgrade pip
pip install torch==2.10.0 torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

---

## Quick Start Demo (< 2 seconds)

To verify the installation and test the HRG-Delta layer mechanics immediately, execute:
```bash
python demo.py
```

**Expected Output:**
```
Testing HRG-Delta layer initialization and forward pass...
Input shape:  [2, 64, 8, 8]
Output shape: [2, 64, 8, 8]
Gate mean:    0.53xx
Orthogonality error: ~4e-07
Backward pass successful: gradients verified.
HRG-Delta verification complete.
```
The input is random, so the gate mean and the orthogonality error vary slightly between runs.

This minimal working example validates:
1. Dynamic generation of orthonormal bases $\mathbf{Q}$ via QR decomposition.
2. Orthogonality precision ($\|\mathbf{Q}^\top \mathbf{Q} - \mathbf{I}\|_F < 10^{-6}$).
3. Bounded directional gating ($\beta_i \in (0, 2)$).
4. Gradient propagation through basis generator, gating network, and value map.

---

## Unit Testing

Run the automated test suite using `pytest`:
```bash
python -m pytest tests/
```
All 8 test suites should pass in under 5 seconds:
- `test_config.py`: YAML schema validation.
- `test_hrg.py`: Output shapes, orthogonality, gate clamping, and stability.
- `test_parameter_matched_adapter.py`: Parameter equivalence with baseline models.
- `test_toy_dynamics.py`: Active-subspace eigenvalue matching and stability limits.

---

## Reproduction Guide

All experimental results reported in the paper can be trained from scratch or verified from the result files in `results/`. Each configuration lists its five seeds (`2026, 42, 123, 456, 789`); `train.py --config <file>` runs all of them, and `--seeds` selects a subset. Table numbers refer to the Revision 3 manuscript.

### Synthetic Dynamical Systems (Table 4 & Figure 1)
To simulate the discrete linear dynamical systems $\mathbf{x}_{k+1} = (I - \mathbf{Q}\mathbf{B}\mathbf{Q}^\top)\mathbf{x}_k$ across gating regimes $\beta \in \{0.5, 1.0, 1.5, 2.0\}$:
```bash
python experiments/toy_dynamics_rev3.py --output-dir outputs/toy_dynamics_rev3 --fig-dir figures
```
Protocol: $d=16$, $r=4$, $K=10$ steps, 20 random draws, optional per-step perturbation $\mathcal{N}(0, 10^{-4} I_d)$. Without noise the formula $\lambda = 1-\beta$ is recovered to machine precision; with noise, within 0.007. The summary is written to `outputs/toy_dynamics_rev3/toy_summary_rev3.json`.

Outputs:
- Active-coordinate trajectories ($c_k = \mathbf{Q}^\top \mathbf{x}_k$) demonstrating contraction, deadbeat nullification, and sign-alternating dynamics.
- Full-space decomposition confirming strict preservation of the invariant orthogonal component $\|\mathbf{x}_{\perp}\|$.

### CIFAR-10 Baselines (Table 5 & Figure 2)
Test accuracy (mean ± SD over 5 seeds) of the canonical models:

1. **Vanilla ResNet-8** ($92.47 \pm 0.17\%$):
   ```bash
   python train.py --config configs/cifar10_vanilla.yaml
   ```
2. **Parameter-Matched ConvNet Adapter** ($93.49 \pm 0.15\%$):
   ```bash
   python train.py --config configs/cifar10_residual_adapter_parameter_matched.yaml
   ```
3. **Squeeze-and-Excitation ResNet** ($92.90 \pm 0.19\%$):
   ```bash
   python train.py --config configs/cifar10_senet.yaml
   ```
4. **Coordinate Attention ResNet** ($93.40 \pm 0.15\%$):
   ```bash
   python train.py --config configs/cifar10_canet.yaml
   ```
5. **DDL** ($r=1$, $G=1$; $93.47 \pm 0.18\%$):
   ```bash
   python train.py --config configs/cifar10_ddl.yaml
   ```
6. **HRG-Delta (Ours, $r=4$, $G=4$, $\beta \in [0,2]$)** ($93.65 \pm 0.11\%$):
   ```bash
   python train.py --config configs/cifar10_full_dynamic.yaml
   ```

### Gating Domain Analysis (Table 6 & Figure 3)
Evaluate the impact of gating bounds on accuracy and spectral proxy:
```bash
# Contractive regime [0, 1]
python train.py --config configs/cifar10_beta_01.yaml

# Over-relaxed regime [0, 2] (Canonical)
python train.py --config configs/cifar10_full_dynamic.yaml

# Extended regime [0, 3]
python train.py --config configs/cifar10_beta_03.yaml
```

### Component Disentanglement (Table 7)
Isolate the contribution of dynamic orthonormal bases versus dynamic gating:
```bash
# Static Q, Dynamic Beta
python train.py --config configs/cifar10_dynamic_beta.yaml

# Dynamic Q, Static Beta
python train.py --config configs/cifar10_dynamic_q.yaml

# Static Q, Static Beta
python train.py --config configs/cifar10_static.yaml
```

### Subspace Rank Sweep (Table 8 & Figure 4)
Evaluate subspace capacity with $r \in \{1, 2, 4, 8, 16\}$:
```bash
for r in 1 2 4 8 16; do
    python train.py --config configs/cifar10_rank_${r}.yaml
done
```

### Group Partitioning (Table 9 & Figure 5)
Effect of the group count $G \in \{1, 2, 4, 8\}$ with $r=4$, and comparison at fixed total rank $Gr = 16$, i.e. $(G, r) \in \{(1, 16), (4, 4), (8, 2)\}$:
```bash
for g in 1 2 8; do python train.py --config configs/cifar10_group_${g}.yaml; done
python train.py --config configs/cifar10_g1_r16.yaml
python train.py --config configs/cifar10_g8_r2.yaml
python scripts/compare_groups_fixed_rank.py
```

### Feature Representations & Linear Probes (Table 10)
Linear probe and Fisher discriminant ratio ($S_b / S_w$) of the last-stage features (128 x 16 x 16, before global pooling, flattened), with a standardized logistic-regression probe, over the five canonical seeds:
```bash
bash scripts/py312.sh scripts/recalc_representations.py   # writes the three representation_*.csv files to the current directory
```
(`scripts/compute_linear_probe.py` is an earlier exploratory version with pooled features and a single seed; it was not used for the manuscript.)
Per-seed values: `results/representation_diagnostics_per_seed.csv`; paired tests: `results/representation_paired_comparisons.csv`.

### Gate Logits (Section 6.3.2, Figure 7b)
The gates are $\beta = \beta_{\max}\,\sigma(z)$. This script records the logits $z$ of every delta layer for $\beta_{\max} \in \{1, 2, 3\}$ (five seeds, 1,000 test images). In Layers 0–2 they stay near zero, so that $\beta \approx \beta_{\max}/2$ whatever the bound; only the last layer learns larger gates:
```bash
bash scripts/py312.sh scripts/analyze_gate_logits.py    # -> results/gate_logits.json
```

### QR Conditioning of the Basis Generator (Section 6.6)
Measures $\kappa_2$ of the raw generator output before QR, on the validation-selected checkpoints of the five canonical runs and the full CIFAR-10 test set (800,000 matrices):
```bash
python scripts/measure_qr_conditioning.py
```
Result: `results/qr_conditioning.json` ($\kappa_2 \in [1.12, 10.54]$, median 1.95).
The smallest singular value of the same matrices (the margin of Assumption 4) is measured by `bash scripts/py312.sh scripts/measure_qr_sigma_min.py` -> `results/qr_sigma_min.json` ($\sigma_{\min} \ge 0.035$).

### Complexity, FLOPs & Inference Latency (Tables 5 & 11)
Profile parameter counts, MACs, peak GPU memory, and inference latency:
```bash
python scripts/measure_all_complexities.py
```
The values reported in the paper were measured on an idle GPU with per-forward diagnostic host synchronizations (`.item()`) disabled via `HRGDeltaLayer(..., enable_diagnostics=False)`: `results/complexity_final_no_diag.json` (and `results/qr_share_no_diag.json` for QR kernel device-time shares). MACs are counted with `thop` and exclude the batched QR factorizations and matrix products inside the delta layers, so they understate the cost of HRG-Delta; measured latency is the relevant cost comparison (Table 5 caption). To reproduce these timings and profiler shares in separate processes:
```bash
python scripts/remeasure_no_diag.py time
python scripts/remeasure_no_diag.py profile
```
Per-layer gate exceedance statistics for $\beta \in [0,2]$ and $\beta \in [0,3]$ (Sections 6.3.2 and 6.4.4):
```bash
python scripts/gate_exceedance_rev3.py
```
`results/complexity_idle_gpu.json` retains the earlier idle-GPU measurement with per-forward diagnostic syncs enabled.

### MNIST (Table 5)
Trains the nine models of the MNIST column (5 seeds, 20 epochs) and aggregates them into `results/mnist_summary.json`:
```bash
bash scripts/run_mnist_rev3.sh
```

### Unified Figure Reproduction
First build the canonical truth file from all runs, then generate the figures into `./figures/`:
```bash
python scripts/build_canonical_truth.py --run-missing-post-eval
python scripts/regenerate_all_figures_rev3.py
```
`scripts/regenerate_all_figures_revision2.py` and `scripts/regenerate_fig10_sensitivity.py` are kept for transparency only: they plotted synthetic arrays and were replaced in Revision 3.

### Statistical Significance Testing
Compute paired $t$-tests, Wilcoxon signed-rank tests, Holm-Bonferroni adjusted $p$-values, and Cohen's $d$ effect sizes:
```bash
python scripts/statistical_tests_canonical.py
```

### Source-Level Audit
`audit/run_audit.py` checks every number reported in the manuscript and the response letter against the files in `results/`. It expects the manuscript (`main_springer.tex`) in its own folder and the repository results two levels up, as in the authors' working tree.

---

## Instant Replication via Pre-Computed Metrics

To enable verification without re-training all models across 5 seeds, the `results/` directory provides the audited evaluation records (it replaces the `replication_data/` folder of earlier versions):

- **`canonical_truth.json`**, **`canonical_summary.csv`**: all CIFAR-10 runs, per seed and aggregated (accuracy, parameters, spectral proxy, gate statistics), with paired tests. The checkpoint of `cifar10_rank_8/seed_456` had been overwritten by an interrupted run (test accuracy 46.5%, wrong gate statistics); this seed was retrained with the same configuration (test accuracy 93.61%, as reported) and `evaluate_checkpoint.py` now refuses a checkpoint whose test accuracy differs from its `result.json`.
- **`representation_diagnostics_per_seed.csv`**, **`representation_diagnostics_statistics.csv`**, **`representation_paired_comparisons.csv`**, **`hrg_vs_parameter_matched_per_seed.csv`**: $S_w$, $S_b$, Fisher ratios and linear probe scores (Table 10).
- **`complexity_final_no_diag.json`**, **`complexity_no_diag.json`**, **`complexity_no_diag_rerun.json`**, **`qr_share_no_diag.json`**: idle-GPU parameters, MACs, training-step times, peak memory, latencies without per-forward `.item()` syncs, and QR kernel shares (Tables 5 & 11, Appendix A.2).
- **`complexity_idle_gpu.json`**, **`complexity_canonical.json/.csv`**: earlier complexity logs kept for reference.
- **`gate_logits.json`**: per-layer gate logits $z$ ($\beta=\beta_{\max}\sigma(z)$) for $\beta_{\max}\in\{1,2,3\}$ (Section 6.3.2).
- **`qr_sigma_min.json`**: smallest singular value of the pre-QR generator outputs (Assumption 4).
- **`gate_exceedance_rev3.json`**: per-layer $\Pr(\beta>1)$, $\Pr(\beta>2)$, and min/max gate values for $\beta\in[0,2]$ and $\beta\in[0,3]$ (Sections 6.3.2 & 6.4.4).
- **`mnist_summary.json/.csv`**: MNIST column of Table 5.
- **`qr_conditioning.json`**: QR conditioning (Section 6.6).
- `outputs/toy_dynamics_rev3/toy_summary_rev3.json`: toy systems (Table 4).

---

## Citation

If you find this code or our methodology useful in your research, please cite:

```bibtex
@misc{ladjailia2026highrank,
  title={High-Rank Grouped Delta Operators for Structured Subspace Parameterization and Spectral Analysis in Residual Networks},
  author={Ladjailia, Ammar and Bouzid, Aida and Zarzour, Hafed and Gulzar, Yonis and Alkanan, Mohannad and Ali, Musrrat},
  note={Manuscript under review at Scientific Reports},
  publisher={Zenodo},
  year={2026},
  doi={10.5281/zenodo.25460150},
  url={https://github.com/ammarladjailia/High-Rank-Grouped-Delta-Operators}
}
```

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.
