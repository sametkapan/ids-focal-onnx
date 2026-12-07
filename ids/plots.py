"""README için statik grafikler (results/figures/*.png)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES, FIG = ROOT / "results", ROOT / "results" / "figures"

# Sabit kategorik sıra (renk her zaman aynı kayıp fonksiyonunu temsil eder).
SERIES = {"ce": "#257de0", "wce": "#f47230", "focal_noalpha": "#00b894", "focal": "#f2a600"}
LABEL = {"ce": "Cross-Entropy", "wce": "Ağırlıklı CE (CB)",
         "focal_noalpha": "Focal (γ=2)", "focal": "Focal (γ=2, α=CB)"}
TEXT, TEXT2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#c8c8c8"
DS_TITLE = {"nslkdd": "NSL-KDD", "unsw": "UNSW-NB15"}


def _style(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(NEUTRAL)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def per_class_recall(datasets):
    pc = pd.read_csv(RES / "per_class_mean.csv")
    fig, axes = plt.subplots(len(datasets), 1, figsize=(11, 4.2 * len(datasets)))
    axes = np.atleast_1d(axes)
    losses = list(SERIES)
    for ax, ds in zip(axes, datasets):
        sub = pc[pc.dataset == ds]
        order = sub[sub.loss == "ce"].sort_values("support", ascending=False)
        classes = order["class"].tolist()
        x = np.arange(len(classes))
        w = 0.8 / len(losses)
        for k, l in enumerate(losses):
            vals = [sub[(sub.loss == l) & (sub["class"] == c)].recall.iloc[0] for c in classes]
            ax.bar(x + (k - 1.5) * w, vals, w * 0.88, color=SERIES[l], label=LABEL[l])
        ticks = []
        for _, r in order.iterrows():
            t = f"{r['class']}\n(n={int(r.support)})"
            ticks.append(("★ " if r.rare else "") + t)
        ax.set_xticks(x, ticks)
        for lbl, (_, r) in zip(ax.get_xticklabels(), order.iterrows()):
            if r.rare:
                lbl.set_fontweight("bold")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Test recall", color=TEXT2)
        ax.set_title(f"{DS_TITLE[ds]} — sınıf bazında recall (★ = nadir sınıf, 3 tohum ort.)",
                     loc="left", color=TEXT, fontsize=11)
        _style(ax)
    axes[0].legend(ncol=4, frameon=False, loc="upper center",
                   bbox_to_anchor=(0.5, 1.22), fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "per_class_recall.png", dpi=150)
    plt.close(fig)


def monitor_timeline(datasets):
    MON_LABEL = {}
    if (RES / "gamma_selection.json").exists():
        sel = json.loads((RES / "gamma_selection.json").read_text())
        MON_LABEL = {(d, "focal"): f"Focal (γ={v['gamma']:g}, α=CB)" for d, v in sel.items()}
    fig, axes = plt.subplots(len(datasets), 1, figsize=(11, 3.6 * len(datasets)))
    axes = np.atleast_1d(axes)
    for ax, ds in zip(axes, datasets):
        data = {}
        for l in ["ce", "focal"]:
            p = RES / "monitor" / f"{ds}_{l}" / "windows.jsonl"
            data[l] = [json.loads(s) for s in p.read_text().splitlines()]
        w = np.array([r["window"] for r in data["ce"]])
        ax.bar(w, [r["true_rare"] for r in data["ce"]], 0.8, color=NEUTRAL,
               label="Penceredeki gerçek nadir saldırı")
        for l in ["ce", "focal"]:
            name = MON_LABEL.get((ds, l), LABEL[l])
            ax.plot(w, [r["rare_alerts"] for r in data[l]], color=SERIES[l], lw=2,
                    marker="o", ms=4, label=f"Nadir-sınıf alarmı — {name}")
            thr = json.loads((RES / "monitor" / f"{ds}_{l}" / "summary.json").read_text())
            ax.axhline(thr["adaptive_threshold"], color=SERIES[l], lw=1, ls="--",
                       label=f"Uyarlamalı eşik — {name} ({thr['adaptive_threshold']:.1f})")
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.set_xlabel("Akış penceresi (1000 kayıt)", color=TEXT2)
        ax.set_ylabel("Kayıt sayısı", color=TEXT2)
        ax.set_title(f"{DS_TITLE[ds]} — ONNX Runtime akış simülasyonu: 3 nadir saldırı kampanyası",
                     loc="left", color=TEXT, fontsize=11)
        ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
        ax.set_ylim(0, max(r["true_rare"] for r in data["ce"]) * 1.35)
        _style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "monitor_timeline.png", dpi=150)
    plt.close(fig)


def confusion(datasets, loss="focal", seed=0):
    fig, axes = plt.subplots(1, len(datasets), figsize=(6.2 * len(datasets), 5.4))
    axes = np.atleast_1d(axes)
    for ax, ds in zip(axes, datasets):
        tag = loss
        if loss == "focal" and (RES / "gamma_selection.json").exists():
            tag = json.loads((RES / "gamma_selection.json").read_text())[ds]["tag"]
        m = json.loads((ROOT / "runs" / ds / f"{tag}_seed{seed}" / "metrics.json").read_text())
        g = m["config"]["gamma"] if loss == "focal" else None
        cm = np.array(m["test"]["confusion"], dtype=float)
        norm = cm / np.clip(cm.sum(1, keepdims=True), 1, None)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        cls = m["classes"]
        ax.set_xticks(range(len(cls)), cls, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(cls)), cls, fontsize=8)
        for i in range(len(cls)):
            for j in range(len(cls)):
                if norm[i, j] >= 0.05:
                    ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                            color="white" if norm[i, j] > 0.55 else TEXT)
        ax.set_xlabel("Tahmin", color=TEXT2)
        ax.set_ylabel("Gerçek", color=TEXT2)
        name = f"Focal (γ={g:g}, α=CB)" if g is not None else LABEL[loss]
        ax.set_title(f"{DS_TITLE[ds]} — {name} (satır normalize)",
                     loc="left", color=TEXT, fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / f"confusion_{loss}.png", dpi=150)
    plt.close(fig)


def make_all(datasets):
    FIG.mkdir(parents=True, exist_ok=True)
    per_class_recall(datasets)
    monitor_timeline(datasets)
    confusion(datasets, "focal")
    confusion(datasets, "ce")
    print("Grafikler:", sorted(p.name for p in FIG.glob("*.png")))
