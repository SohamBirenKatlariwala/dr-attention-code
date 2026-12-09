"""Page-6 additions, computed from saved predictions of the Transformer_Seeds_DR run
(vit_seeds_download/vit_seed_results); transformers only, IDRiD retina-cropped view only (scope rules).

1. Reliability diagrams (top-label confidence, 15 equal-width bins, the run's ECE definition) for the APTOS
   test set and IDRiD, pooled over seeds 42-44 (augmented, base variant).
2. IDRiD confusion matrices (row-normalized, seeds pooled).
3. Local recalibration: one temperature per model and seed, fitted by minimizing negative log-likelihood on
   the 413 images of IDRiD's official training folder, evaluated on the 103 images of its official test
   folder. Temperature scaling leaves the predicted grade unchanged, so only calibration can move.

Outputs: ieee_vit/figures/reliability_idrid.png, ieee_vit/figures/idrid_cm.png,
vit_seeds_download/vit_calibration.json
Usage: python make_vit_calibration.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import confusion_matrix

HERE = Path(__file__).resolve().parent
RES = HERE / "vit_seeds_download" / "vit_seed_results"
FIG = HERE / "ieee_vit" / "figures"
CL = ["No_DR", "Mild", "Moderate", "Severe", "Proliferate_DR"]
SHORT = ["No DR", "Mild", "Mod.", "Sev.", "PDR"]
ARCHS = ["vit_b_16", "swin_t", "hybrid_vit_swin"]
NAME = {"vit_b_16": "ViT-B/16", "swin_t": "Swin-T", "hybrid_vit_swin": "Hybrid"}
SEEDS = [42, 43, 44]
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK_2, MUTED, GRID, AXIS = "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
plt.rcParams.update({"font.size": 6.5, "axes.edgecolor": AXIS, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.labelcolor": INK_2})


def ece(y, p, nb=15):
    conf, correct = p.max(1), p.argmax(1) == y
    bins = np.minimum((conf * nb).astype(int), nb - 1)
    return float(sum(abs(correct[bins == b].mean() - conf[bins == b].mean()) * (bins == b).mean()
                     for b in range(nb) if (bins == b).any()))


def nll(y, p):
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, None)).mean())


def scale(p, t):
    z = np.log(np.clip(p, 1e-12, None)) / t
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def aptos(arch, seed):
    d = pd.read_csv(RES / "predictions" / f"{arch}__base__augmented__seed{seed}.csv")
    return d.label.map(CL.index).values, d[[f"p_{c}" for c in CL]].values


def idrid(arch, seed):
    d = pd.read_csv(RES / "external" / f"{arch}__base__augmented__seed{seed}.csv")
    return (d.grade.values, d[[f"p_{c}_crop" for c in CL]].values, d.image.str.startswith("train/").values)


def curve(y, p, nb=15):
    conf, correct = p.max(1), p.argmax(1) == y
    bins = np.minimum((conf * nb).astype(int), nb - 1)
    keep = [b for b in range(nb) if (bins == b).sum() >= 10]
    return ([conf[bins == b].mean() for b in keep], [correct[bins == b].mean() for b in keep])


def main():
    out = {"recalibration": {}, "check_ece": {}}
    fig, axes = plt.subplots(1, 3, figsize=(3.45, 1.32), sharey=True)
    for ax, a in zip(axes, ARCHS):
        ya, pa = map(np.concatenate, zip(*[aptos(a, s) for s in SEEDS]))
        yi, pi_, _ = map(np.concatenate, zip(*[idrid(a, s) for s in SEEDS]))
        ax.plot([0, 1], [0, 1], color=AXIS, lw=0.6, ls="--", zorder=1)
        for (y, p), c, lab in [((ya, pa), BLUE, "APTOS test"), ((yi, pi_), ORANGE, "IDRiD")]:
            x, acc = curve(y, p)
            ax.plot(x, acc, "-o", color=c, ms=2.2, lw=0.9, label=lab, zorder=3)
        ax.set_title(NAME[a], fontsize=6.8, color=INK_2, pad=2)
        ax.set_xlim(0.2, 1.0); ax.set_ylim(0, 1.0)
        ax.set_xlabel("Confidence")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(color=GRID, linewidth=0.5, zorder=0)
        out["check_ece"][a] = {"aptos": [round(ece(*aptos(a, s)), 4) for s in SEEDS],
                               "idrid": [round(ece(*idrid(a, s)[:2]), 4) for s in SEEDS]}
    axes[0].set_ylabel("Accuracy")
    axes[0].legend(frameon=False, fontsize=5.6, loc="upper left", handlelength=1.2)
    fig.tight_layout(pad=0.2, w_pad=0.5)
    fig.savefig(FIG / "reliability_idrid.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(3.45, 1.38))
    for ax, a in zip(axes, ARCHS):
        cm = sum(confusion_matrix(*(lambda y, p: (y, p.argmax(1)))(*idrid(a, s)[:2]), labels=range(5))
                 for s in SEEDS)
        cmn = cm / cm.sum(1, keepdims=True)
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f"{cmn[i, j]:.2f}".lstrip("0") if cmn[i, j] < 1 else "1", ha="center",
                        va="center", fontsize=4.6, color="white" if cmn[i, j] > 0.55 else INK_2)
        ax.set_xticks(range(5)); ax.set_xticklabels(SHORT, fontsize=4.8, rotation=90)
        ax.set_yticks(range(5)); ax.set_yticklabels(SHORT if a == ARCHS[0] else [], fontsize=4.8)
        ax.set_title(NAME[a], fontsize=6.8, color=INK_2, pad=2)
        ax.tick_params(length=0)
        out.setdefault("idrid_recall", {})[a] = [round(float(v), 3) for v in np.diag(cmn)]
        out.setdefault("idrid_pred_share", {})[a] = [round(float(v), 3) for v in cm.sum(0) / cm.sum()]
    axes[0].set_ylabel("True grade"); axes[1].set_xlabel("Predicted grade")
    fig.tight_layout(pad=0.2, w_pad=0.3)
    fig.savefig(FIG / "idrid_cm.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    for a in ARCHS:
        rows = []
        for s in SEEDS:
            y, p, tr = idrid(a, s)
            t = minimize_scalar(lambda t: nll(y[tr], scale(p[tr], t)), bounds=(0.05, 20), method="bounded").x
            q = scale(p[~tr], t)
            assert (q.argmax(1) == p[~tr].argmax(1)).all()
            rows.append({"seed": s, "T": t, "ece_before": ece(y[~tr], p[~tr]), "ece_after": ece(y[~tr], q),
                         "nll_before": nll(y[~tr], p[~tr]), "nll_after": nll(y[~tr], q),
                         "conf_before": float(p[~tr].max(1).mean()), "conf_after": float(q.max(1).mean()),
                         "acc": float((p[~tr].argmax(1) == y[~tr]).mean())})
        df = pd.DataFrame(rows)
        out["recalibration"][a] = {"per_seed": df.round(4).to_dict("records"),
                                   "mean": df.drop(columns="seed").mean().round(4).to_dict(),
                                   "sd": df.drop(columns="seed").std().round(4).to_dict()}
    (HERE / "vit_seeds_download" / "vit_calibration.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "recalibration"}, indent=0))
    for a in ARCHS:
        print(a, out["recalibration"][a]["mean"], out["recalibration"][a]["sd"])


if __name__ == "__main__":
    main()
