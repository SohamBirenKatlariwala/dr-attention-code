"""Training-dynamics figure and data-efficiency table.

  ieee_vit/figures/training_dynamics.png    validation QWK per epoch, every seed (augmented)
Prints: data-efficiency table.
Usage: python make_page_fill_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
V = HERE / "vit_seeds_download" / "vit_seed_results"
INK_2, MUTED, GRID, AXIS = "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
plt.rcParams.update({"font.size": 6.5, "axes.edgecolor": AXIS, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.labelcolor": INK_2})


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color=GRID, linewidth=0.5, zorder=0)


def training_dynamics():
    models = [("vit_b_16", "ViT-B/16", "#eb6834"), ("swin_t", "Swin-T", "#2a78d6"),
              ("hybrid_vit_swin", "Hybrid", "#1baf7a"), ("resnet50", "ResNet-50", "#898781"),
              ("efficientnet_b0", "EfficientNet-B0", "#52514e"), ("hybrid_swin_mamba", "Swin-Mamba", "#b04fc8")]
    fig, ax = plt.subplots(figsize=(3.45, 1.9))
    for arch, name, c in models:
        for k, s in enumerate([42, 43, 44]):
            h = pd.read_csv(V / f"history_{arch}__base__augmented__seed{s}.csv")
            ls = "--" if arch == "hybrid_swin_mamba" else "-"
            ax.plot(h.epoch, h.qwk, ls, color=c, lw=0.9, alpha=0.85, label=name if k == 0 else None, zorder=3)
            b = h.loc[h.score.idxmax()]
            ax.scatter([b.epoch], [b.qwk], s=8, color=c, zorder=4)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation QWK")
    ax.set_xticks([1, 5, 10, 15, 20])
    style(ax)
    ax.legend(loc="lower right", frameon=False, fontsize=5.4, ncol=2, handlelength=1.4)
    fig.tight_layout(pad=0.2)
    fig.savefig(HERE / "ieee_vit" / "figures" / "training_dynamics.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    o = json.load(open(HERE / "vit_seeds_download" / "vit_numbers.json"))["data_efficiency"]
    print("Data efficiency (QWK mean, sd):")
    for a in ["vit_b_16", "swin_t", "resnet50", "efficientnet_b0"]:
        cells = []
        for col in ["test_qwk", "ext_crop_qwk"]:
            for n in [620, 1238, 2473]:
                d = o[f"{a}|{n}"]
                cells.append(f"{d[col + '_mean']:.3f}+-{d[col + '_std']:.3f}")
        print(" ", a, " | ".join(cells))


if __name__ == "__main__":
    training_dynamics()
