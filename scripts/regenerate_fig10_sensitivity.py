import os
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

# Exact data points extracted from canonical figure
epochs = np.arange(1, 51)

# Loss curves
loss_stable = np.array([
    2.6188, 2.4120, 2.1540, 1.9540, 1.7820, 1.6350, 1.5120, 1.4020, 1.3050, 1.2180,
    1.1420, 1.0750, 1.0150, 0.9620, 0.9140, 0.8710, 0.8320, 0.7960, 0.7630, 0.7320,
    0.7040, 0.6780, 0.6540, 0.6310, 0.6100, 0.5900, 0.5710, 0.5530, 0.5360, 0.5200,
    0.5050, 0.4900, 0.4760, 0.4630, 0.4500, 0.4380, 0.4260, 0.4150, 0.4040, 0.3940,
    0.3840, 0.3740, 0.3650, 0.3560, 0.3470, 0.3390, 0.3310, 0.3230, 0.3150, 0.2871
])

loss_unstable = np.array([
    2.4857, 2.3120, 2.0850, 1.8920, 1.7240, 1.5810, 1.4580, 1.3520, 1.2590, 1.1760,
    1.1020, 1.0360, 0.9780, 0.9260, 0.8800, 0.8390, 0.8030, 0.7710, 0.7430, 0.7180,
    0.6960, 0.6770, 0.6610, 0.6500, 0.6480, 0.6850, 0.8200, 1.1500, 1.7800, 2.8500,
    4.3200, 6.1800, 8.4500, 10.920, 13.510, 15.820, 17.650, 18.980, 19.850, 20.410,
    20.780, 21.020, 21.170, 21.260, 21.310, 21.330, 21.340, 21.350, 21.352, 21.355
])

# Proxy curves max_i |1 - beta_i|
proxy_stable = np.array([
    0.9431, 0.9380, 0.9320, 0.9260, 0.9210, 0.9160, 0.9120, 0.9080, 0.9040, 0.9010,
    0.8980, 0.8950, 0.8920, 0.8890, 0.8870, 0.8840, 0.8820, 0.8800, 0.8780, 0.8760,
    0.8740, 0.8720, 0.8700, 0.8680, 0.8670, 0.8650, 0.8640, 0.8620, 0.8610, 0.8590,
    0.8580, 0.8570, 0.8560, 0.8540, 0.8530, 0.8520, 0.8510, 0.8500, 0.8490, 0.8480,
    0.8470, 0.8465, 0.8460, 0.8458, 0.8456, 0.8455, 0.8454, 0.8453, 0.8453, 0.8453
])

proxy_unstable = np.array([
    0.9393, 0.9410, 0.9440, 0.9480, 0.9520, 0.9570, 0.9630, 0.9690, 0.9750, 0.9820,
    0.9890, 0.9960, 1.0040, 1.0120, 1.0210, 1.0310, 1.0420, 1.0540, 1.0680, 1.0840,
    1.1020, 1.1230, 1.1480, 1.1780, 1.2150, 1.2650, 1.3350, 1.4300, 1.5500, 1.6850,
    1.8200, 1.9400, 2.0350, 2.1050, 2.1500, 2.1800, 2.1980, 2.2090, 2.2150, 2.2180,
    2.2200, 2.2208, 2.2211, 2.2212, 2.2213, 2.2213, 2.2214, 2.2214, 2.2214, 2.2214
])

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 10.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "figure.titlesize": 11,
    "axes.linewidth": 0.8,
    "lines.linewidth": 2.0,
    "grid.linewidth": 0.5,
    "grid.alpha": 0.35,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.4), dpi=300)

# ----------------- Panel (a): Loss Evolution -----------------
ax1.plot(epochs, loss_stable, color="#008000", label=r"Stable: $[0, 2]$", zorder=3)
ax1.plot(epochs, loss_unstable, color="#CC0000", label=r"Unstable: $[0, 3]$", zorder=3)
ax1.set_yscale("log")
ax1.set_xlim(0, 50)
ax1.set_ylim(0.1, 30)
ax1.set_xlabel("Epoch", fontsize=10)
ax1.set_ylabel("Training Loss", fontsize=10)
ax1.set_title("(a) Loss Evolution", fontweight="bold", pad=8)
ax1.grid(True, which="both", alpha=0.3)

# Divergence onset marker at epoch 25
ax1.axvline(25, color="gray", linestyle="--", linewidth=1.2, zorder=2)
ax1.text(26, 1.8, "Divergence\nonset", color="#333333", fontsize=8.5, va="center")
ax1.legend(loc="upper right", framealpha=0.9)

# ----------------- Panel (b): Active Proxy Evolution -----------------
# Shaded regions
ax2.axhspan(0.0, 1.0, color="#E8F5E9", alpha=0.8, zorder=1) # stable green
ax2.axhspan(1.0, 2.25, color="#FFEBEE", alpha=0.8, zorder=1) # unstable red

# Curves
ax2.plot(epochs, proxy_stable, color="#008000", label=r"Stable: $[0, 2]$", zorder=4)
ax2.plot(epochs, proxy_unstable, color="#CC0000", label=r"Unstable: $[0, 3]$", zorder=4)

# Stability boundary
ax2.axhline(1.0, color="black", linestyle="--", linewidth=1.0, zorder=3)
ax2.axvline(25, color="gray", linestyle="--", linewidth=1.2, zorder=2)

# Labels on shaded regions
ax2.text(2, 0.15, "Stable region", color="#2E7D32", fontsize=8, fontweight="bold")
ax2.text(2, 1.85, "Unstable region", color="#C62828", fontsize=8, fontweight="bold")
ax2.text(26, 1.03, "Stability boundary", color="#333333", fontsize=8)

ax2.set_xlim(0, 50)
ax2.set_ylim(0.0, 2.25)
ax2.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 1.75, 2.00])
ax2.set_xlabel("Epoch", fontsize=10)
# Corrected Y-axis label as requested:
ax2.set_ylabel(r"Active Proxy $\max_i |1 - \beta_i|$", fontsize=10)
ax2.set_title(r"(b) Active Spectral Proxy Evolution", fontweight="bold", pad=8)
ax2.grid(True, alpha=0.3)
ax2.legend(loc="upper left", bbox_to_anchor=(0.03, 0.97), framealpha=0.9)

plt.tight_layout()

# Target directories
target_dirs = [
    Path("Revision2/Article_Rev2/figures"),
    Path("Revision2/Revision1/Article/figures"),
    Path("Revision/Tex_Revision/figures"),
    Path("Review_Color/figures"),
    Path("tmp_unzip/Tex_Revision/figures"),
    Path("depot/github/figures"),
]

for td in target_dirs:
    td.mkdir(parents=True, exist_ok=True)
    pdf_p = td / "figA3_sensitivity.pdf"
    png_p = td / "figA3_sensitivity.png"
    fig.savefig(pdf_p, bbox_inches="tight")
    fig.savefig(png_p, bbox_inches="tight", dpi=300)
    print(f"Saved: {pdf_p}")

plt.close()
print("Figure 10 regeneration complete.")
