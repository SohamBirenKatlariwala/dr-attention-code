"""Numbers and figures, multi-seed version, from the Transformer_Seeds_DR run
(vit_seeds_download/vit_seed_results). IDRiD cropped view only; no geometry interventions, no squashed IDRiD view.

Outputs: ieee_vit/figures/{params_vs_qwk,data_efficiency,transformer_cm_seeds}.png and
vit_seeds_download/vit_numbers.json (every number quoted in the paper).
Usage: python make_vit_paper_v2.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score

HERE = Path(__file__).resolve().parent
RES = HERE / "vit_seeds_download" / "vit_seed_results"
FIG = HERE / "ieee_vit" / "figures"
CL = ["No_DR", "Mild", "Moderate", "Severe", "Proliferate_DR"]
MAIN = ["vit_b_16", "swin_t", "hybrid_vit_swin", "resnet50", "efficientnet_b0"]
NAME = {"vit_b_16": "ViT-B/16", "swin_t": "Swin-T", "hybrid_vit_swin": "Hybrid", "resnet50": "ResNet-50",
        "efficientnet_b0": "EfficientNet-B0", "hybrid_swin_mamba": "Swin-Mamba"}
COL = {"vit_b_16": "#eb6834", "swin_t": "#2a78d6", "hybrid_vit_swin": "#1baf7a", "resnet50": "#898781",
       "efficientnet_b0": "#52514e"}
INK_2, MUTED, GRID, AXIS = "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SEEDS = [42, 43, 44]
plt.rcParams.update({"font.size": 6.5, "axes.edgecolor": AXIS, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.labelcolor": INK_2})


def preds(arch, variant="base", regime="augmented", seed=42):
    d = pd.read_csv(RES / "predictions" / f"{arch}__{variant}__{regime}__seed{seed}.csv")
    return d.label.map(CL.index).values, d.pred.map(CL.index).values


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color=GRID, linewidth=0.5, zorder=0)


def main():
    r = pd.read_csv(RES / "vit_seed_results.csv")
    out = {}
    base = r[r.variant.eq("base") & r.seed.isin(SEEDS) & r.arch.isin(MAIN)]
    cols = ["test_acc", "test_macro_f1", "test_qwk", "test_bal_acc", "test_mcc", "ext_crop_qwk", "ext_crop_macro_f1",
            "ext_crop_ref_auc", "test_ref_sens", "test_ref_spec", "test_ref_auc", "test_ece", "ext_crop_ece",
            "best_epoch", "first_epoch_val_qwk", "test_nonfam_qwk", "params"]
    g = base.groupby(["regime", "arch"])[cols]
    out["main_mean"] = g.mean().round(4).reset_index().to_dict("records")
    out["main_sd"] = g.std().round(4).reset_index().to_dict("records")
    m = g.mean()
    out["aug_gain_points"] = {a: {k: round(100 * (m.loc[("augmented", a), k] - m.loc[("original", a), k]), 1)
                                  for k in ["test_acc", "test_macro_f1", "test_qwk"]} for a in MAIN}

    # Paired image-level bootstrap of seed-averaged QWK differences (augmented)
    rng = np.random.default_rng(0)
    P = {a: [preds(a, seed=s) for s in SEEDS] for a in MAIN}
    y = P["swin_t"][0][0]
    idx = [rng.integers(0, len(y), len(y)) for _ in range(1000)]

    def qwk_avg(a, ii):
        return np.mean([cohen_kappa_score(y[ii], p[ii], weights="quadratic", labels=range(5)) for _, p in P[a]])

    def f1_avg(a, ii):
        return np.mean([f1_score(y[ii], p[ii], average="macro", labels=range(5), zero_division=0) for _, p in P[a]])

    out["paired"] = {}
    for a, b in [("swin_t", "resnet50"), ("swin_t", "efficientnet_b0"), ("swin_t", "hybrid_vit_swin"),
                 ("swin_t", "vit_b_16"), ("resnet50", "swin_t")]:
        for metric, fn in [("qwk", qwk_avg), ("macro_f1", f1_avg)]:
            full = np.arange(len(y))
            d = fn(a, full) - fn(b, full)
            bs = np.array([fn(a, ii) - fn(b, ii) for ii in idx])
            out["paired"][f"{a}-{b}:{metric}"] = [round(float(d), 4), round(float(np.percentile(bs, 2.5)), 4),
                                                   round(float(np.percentile(bs, 97.5)), 4)]

    # Per-grade recall and distant errors, mean over seeds (augmented)
    cw = {}
    for a in MAIN:
        rec, errs, far = [], [], []
        for yy, p in P[a]:
            c = confusion_matrix(yy, p, labels=range(5))
            rec.append(np.diag(c) / c.sum(1))
            errs.append((yy != p).sum())
            far.append((np.abs(yy - p) >= 2).sum())
        cw[a] = {"recall": np.round(np.mean(rec, 0), 2).tolist(), "errors": round(float(np.mean(errs)), 1),
                 "far_errors": round(float(np.mean(far)), 1), "far_share": round(float(np.sum(far) / np.sum(errs)), 2)}
    out["classwise"] = cw

    # Stability: hybrid variants (5 seeds) and Swin-Mamba (3 seeds), augmented
    h = r[r.arch.str.startswith("hybrid") & r.regime.eq("augmented")]
    out["stability"] = h.groupby(["arch", "variant"]).agg(
        trials=("seed", "count"), collapsed=("collapsed", "sum"), degraded=("degraded", "sum"),
        qwk_mean=("test_qwk", "mean"), qwk_sd=("test_qwk", "std"), qwk_min=("test_qwk", "min"),
        f1_mean=("test_macro_f1", "mean"), f1_min=("test_macro_f1", "min")).round(4).reset_index().to_dict("records")

    # Data efficiency
    eff = r[r.variant.isin(["frac25", "frac50"]) | (r.variant.eq("base") & r.regime.eq("augmented") & r.seed.isin(SEEDS)
                                                    & r.arch.isin(["vit_b_16", "swin_t", "resnet50", "efficientnet_b0"]))]
    e = eff.groupby(["arch", "train_images"])[["test_qwk", "test_macro_f1", "ext_crop_qwk"]].agg(["mean", "std"]).round(4)
    out["data_efficiency"] = {f"{a}|{n}": {f"{c}_{s}": float(v) for (c, s), v in e.loc[(a, n)].items()}
                              for a, n in e.index}
    (HERE / "vit_seeds_download" / "vit_numbers.json").write_text(json.dumps(out, indent=1, default=str))

    # Figure: parameters vs QWK (augmented), mean +/- s.d. over seeds
    fig, ax = plt.subplots(figsize=(3.45, 1.9))
    ma = base[base.regime.eq("augmented")].groupby("arch").agg(p=("params", "first"), q=("test_qwk", "mean"),
                                                               s=("test_qwk", "std"), x=("ext_crop_qwk", "mean"))
    for a, row in ma.iterrows():
        ax.errorbar(row.p / 1e6, row.q, yerr=row.s, fmt="o", ms=4, color=COL[a], ecolor=COL[a], elinewidth=0.8,
                    zorder=3)
        ax.scatter(row.p / 1e6, row.x, marker="s", s=14, facecolor="white", edgecolor=COL[a], linewidth=0.9, zorder=3)
        ax.plot([row.p / 1e6] * 2, [row.x, row.q], color=COL[a], lw=0.5, ls=":", zorder=2)
        off, ha = {"resnet50": ((-5, -9), "right"), "swin_t": ((4, 4), "left")}.get(a, ((4, 2), "left"))
        ax.annotate(NAME[a], (row.p / 1e6, row.q), xytext=off, textcoords="offset points", fontsize=5.8,
                    color=INK_2, ha=ha)
    ax.set_xscale("log")
    ax.set_xticks([4, 10, 25, 50, 85], ["4", "10", "25", "50", "85"])
    ax.set_xlabel("Parameters (millions, log scale)")
    ax.set_ylabel("QWK")
    ax.scatter([], [], marker="o", color=INK_2, s=10, label="APTOS test")
    ax.scatter([], [], marker="s", facecolor="white", edgecolor=INK_2, s=10, label="IDRiD (external)")
    ax.legend(loc="lower left", frameon=False, fontsize=5.8)
    style(ax)
    fig.tight_layout(pad=0.2)
    fig.savefig(FIG / "params_vs_qwk.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    # Figure: data efficiency
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.6), sharex=True)
    for a in ["vit_b_16", "swin_t", "resnet50", "efficientnet_b0"]:
        d = eff[eff.arch.eq(a)].groupby("train_images")
        for ax, col in zip(axes, ["test_qwk", "ext_crop_qwk"]):
            mu, sd = d[col].mean(), d[col].std()
            ax.errorbar(mu.index, mu.values, yerr=sd.values, marker="o", ms=2.5, lw=1, color=COL[a], label=NAME[a],
                        elinewidth=0.6)
    for ax, t in zip(axes, ["APTOS test", "IDRiD (external)"]):
        ax.set_title(t, fontsize=6.5, color=INK_2)
        ax.set_xticks([620, 1238, 2473], ["25%", "50%", "100%"])
        style(ax)
    axes[0].set_ylabel("QWK")
    axes[0].legend(loc="lower right", frameon=False, fontsize=5.2, handlelength=1)
    fig.supxlabel("Share of the training split (620 / 1,238 / 2,473 images)", fontsize=6.5, color=INK_2)
    fig.tight_layout(pad=0.2)
    fig.savefig(FIG / "data_efficiency.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    # Figure: seed-pooled confusion matrices of the three transformers (augmented)
    fig, axes = plt.subplots(1, 3, figsize=(3.45, 1.35))
    ticks = ["No", "Mi", "Mo", "Se", "PDR"]
    for ax, a in zip(axes, ["vit_b_16", "swin_t", "hybrid_vit_swin"]):
        c = sum(confusion_matrix(yy, p, labels=range(5)) for yy, p in P[a])
        cn = c / c.sum(1, keepdims=True)
        ax.imshow(cn, cmap="Blues", vmin=0, vmax=1)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f"{cn[i, j]:.2f}".lstrip("0") if cn[i, j] < 1 else "1", ha="center", va="center",
                        fontsize=4.3, color="white" if cn[i, j] > 0.55 else "#0b0b0b")
        ax.set_title(NAME[a], fontsize=6, color=INK_2, pad=2)
        ax.set_xticks(range(5), ticks, fontsize=4.6)
        ax.set_yticks(range(5), ticks if a == "vit_b_16" else [""] * 5, fontsize=4.6)
        ax.tick_params(length=0)
    axes[0].set_ylabel("True grade", fontsize=5.5)
    axes[1].set_xlabel("Predicted grade", fontsize=5.5)
    fig.tight_layout(pad=0.15, w_pad=0.3)
    fig.savefig(FIG / "transformer_cm_seeds.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(json.dumps({k: out[k] for k in ["aug_gain_points", "paired", "classwise"]}, indent=1))
    print(pd.DataFrame(out["stability"]).to_string(index=False))


if __name__ == "__main__":
    main()
