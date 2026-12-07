"""Tüm deney hattını uçtan uca çalıştırır.

    python scripts/run_experiments.py                 # her şey
    python scripts/run_experiments.py --stage train   # sadece eğitim
    python scripts/run_experiments.py --seeds 0 --datasets nslkdd   # hızlı deneme

Aşamalar: train -> ablation -> aggregate -> export -> monitor -> novel -> figures
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ids import train as train_mod  # noqa: E402
from ids.data import NSL_ATTACK_MAP, load_raw  # noqa: E402
from ids.export_onnx import export  # noqa: E402
from ids.infer import OnnxIDS  # noqa: E402
from ids.monitor import run_monitor  # noqa: E402

LOSSES = ["ce", "wce", "focal_noalpha", "focal"]
LOSS_LABEL = {"ce": "Cross-Entropy", "wce": "Ağırlıklı CE (CB)",
              "focal_noalpha": "Focal (γ=2)", "focal": "Focal (γ=2, α=CB)"}
RUNS, RES, ART = ROOT / "runs", ROOT / "results", ROOT / "artifacts"


def stage_train(datasets, seeds, threads):
    for ds in datasets:
        for loss in LOSSES:
            for s in seeds:
                if (RUNS / ds / f"{loss}_seed{s}" / "metrics.json").exists():
                    continue
                args = train_mod.build_parser().parse_args(
                    ["--dataset", ds, "--loss", loss, "--seed", str(s),
                     "--threads", str(threads), "--quiet"])
                train_mod.run(args)


GAMMAS = [0.5, 1.0, 2.0, 5.0]


def stage_ablation(datasets, seeds, threads):
    """Focal (α=CB) için γ duyarlılığı. γ=2 ana deneyden alınır."""
    rows = []
    for ds in datasets:
        for g in GAMMAS:
            for s in seeds:
                tag = "focal" if g == 2.0 else f"focal_g{g}"
                p = RUNS / ds / f"{tag}_seed{s}" / "metrics.json"
                if not p.exists():
                    args = train_mod.build_parser().parse_args(
                        ["--dataset", ds, "--loss", "focal", "--gamma", str(g),
                         "--seed", str(s), "--tag", tag, "--threads", str(threads), "--quiet"])
                    train_mod.run(args)
                m = json.loads(p.read_text())["test"]
                rows.append({"dataset": ds, "gamma": g, "seed": s,
                             **{k: m[k] for k in ["macro_f1", "rare_recall", "rare_f1", "rare_ap"]}})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "gamma_ablation_runs.csv", index=False)
    agg = df.groupby(["dataset", "gamma"]).agg(["mean", "std"]).drop(columns="seed")
    lines = ["| Veri seti | γ | Macro-F1 | Nadir Recall | Nadir F1 | Nadir PR-AUC |",
             "|---|---|---|---|---|---|"]
    for (ds, g), r in agg.iterrows():
        f = lambda k: f"{r[(k, 'mean')]:.3f} ± {r[(k, 'std')]:.3f}"  # noqa: E731
        lines.append(f"| {ds} | {g} | {f('macro_f1')} | {f('rare_recall')} | {f('rare_f1')} | {f('rare_ap')} |")
    (RES / "gamma_ablation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def stage_aggregate(datasets, seeds):
    RES.mkdir(exist_ok=True)
    keys = ["macro_f1", "balanced_acc", "rare_recall", "rare_f1", "rare_ap",
            "detection_rate", "false_alarm_rate", "accuracy"]
    rows, per_class = [], []
    for ds in datasets:
        for loss in LOSSES:
            for s in seeds:
                m = json.loads((RUNS / ds / f"{loss}_seed{s}" / "metrics.json").read_text())
                rows.append({"dataset": ds, "loss": loss, "seed": s,
                             "epochs": m["epochs_run"], **{k: m["test"][k] for k in keys}})
                for c, v in m["test"]["per_class"].items():
                    per_class.append({"dataset": ds, "loss": loss, "seed": s, "class": c,
                                      "rare": c in m["rare_classes"], **v})
    df = pd.DataFrame(rows)
    pc = pd.DataFrame(per_class)
    df.to_csv(RES / "all_runs.csv", index=False)
    pc.to_csv(RES / "per_class_all_runs.csv", index=False)

    agg = df.groupby(["dataset", "loss"])[keys].agg(["mean", "std"])
    pc_agg = pc.groupby(["dataset", "loss", "class", "rare"])[["recall", "f1", "ap", "support"]] \
        .mean().reset_index()
    pc_agg.to_csv(RES / "per_class_mean.csv", index=False)

    lines = ["# Test sonuçları (ortalama ± std, %d tohum)\n" % len(seeds)]
    for ds in datasets:
        lines.append(f"\n## {ds}\n")
        lines.append("| Kayıp | Macro-F1 | Nadir Recall | Nadir F1 | Nadir PR-AUC | DR | FAR |")
        lines.append("|---|---|---|---|---|---|---|")
        for loss in LOSSES:
            r = agg.loc[(ds, loss)]
            f = lambda k: f"{r[(k, 'mean')]:.3f} ± {r[(k, 'std')]:.3f}"  # noqa: E731
            lines.append(f"| {LOSS_LABEL[loss]} | {f('macro_f1')} | {f('rare_recall')} | "
                         f"{f('rare_f1')} | {f('rare_ap')} | {f('detection_rate')} | "
                         f"{f('false_alarm_rate')} |")
        lines.append("\nSınıf bazında recall (ortalama):\n")
        sub = pc_agg[pc_agg.dataset == ds]
        classes = sub[sub.loss == "ce"].sort_values("support", ascending=False)["class"].tolist()
        lines.append("| Sınıf | Test örneği | " + " | ".join(LOSS_LABEL[l] for l in LOSSES) + " |")
        lines.append("|---|---|" + "---|" * len(LOSSES))
        for c in classes:
            cells = []
            for l in LOSSES:
                v = sub[(sub.loss == l) & (sub["class"] == c)].iloc[0]
                cells.append(f"{v.recall:.3f}")
            rare = sub[sub["class"] == c].iloc[0].rare
            sup = int(sub[sub["class"] == c].iloc[0].support)
            lines.append(f"| {'**' + c + '** (nadir)' if rare else c} | {sup} | " + " | ".join(cells) + " |")
    (RES / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def select_gamma(datasets) -> dict:
    """Focal γ'yı TEST setine bakmadan, doğrulama macro-F1 ortalamasıyla seçer."""
    sel = {}
    for ds in datasets:
        scores = {}
        for g in GAMMAS:
            tag = "focal" if g == 2.0 else f"focal_g{g}"
            vals = [json.loads(p.read_text())["val"]["macro_f1"]
                    for p in (RUNS / ds).glob(f"{tag}_seed*/metrics.json")]
            if vals:
                scores[tag] = float(np.mean(vals))
        best = max(scores, key=scores.get)
        sel[ds] = {"tag": best, "gamma": 2.0 if best == "focal" else float(best.split("_g")[1]),
                   "val_macro_f1": scores}
    (RES / "gamma_selection.json").write_text(json.dumps(sel, indent=1), encoding="utf-8")
    return sel


def stage_export(datasets, export_seed=0):
    ART.mkdir(exist_ok=True)
    sel = select_gamma(datasets)
    reports = []
    for ds in datasets:
        for name, tag in [("ce", "ce"), ("focal", sel[ds]["tag"])]:
            r = export(RUNS / ds / f"{tag}_seed{export_seed}", ART / f"{ds}_{name}.onnx")
            r["run"] = f"{tag}_seed{export_seed}"
            reports.append(r)
    (RES / "onnx_export.json").write_text(json.dumps(reports, indent=1), encoding="utf-8")


def stage_monitor(datasets):
    out = []
    for ds in datasets:
        for loss in ["ce", "focal"]:
            res = run_monitor(str(ART / f"{ds}_{loss}.onnx"), "burst", window=1000,
                              out_dir=str(RES / "monitor" / f"{ds}_{loss}"))
            s = res["summary"]
            s["loss"] = loss
            out.append(s)
    (RES / "monitor_summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for s in out:
        print(f"{s['dataset']:7s} {s['loss']:6s} rareRecall={s['stream_rare_recall']:.3f} "
              f"alarmPrec={s['rare_alert_precision']:.3f} "
              f"kampanyaYakalama={s['campaign_windows_alerted']:.2f} "
              f"sessizYanlışAlarm={s['quiet_windows_false_alert']:.2f} | uyarlamalı(eşik={s['adaptive_threshold']}): "
              f"yakalama={s['campaign_windows_alerted_adaptive']:.2f} "
              f"yanlış={s['quiet_windows_false_alert_adaptive']:.2f} "
              f"p99={s['latency_ms_p99']:.2f}ms")


def stage_novel():
    """NSL-KDD: test setindeki nadir saldırıların eğitimde görülen/görülmeyen
    alt türlerine göre recall (ONNX modelleri üzerinden)."""
    train_types = set(load_raw("nslkdd", "train")["attack"])
    test = load_raw("nslkdd", "test").reset_index(drop=True)
    rows = []
    for loss in ["ce", "focal"]:
        ids = OnnxIDS(str(ART / f"nslkdd_{loss}.onnx"))
        _, label = ids.predict(test)
        pred = np.array(ids.classes)[label]
        for cat in ["R2L", "U2R"]:
            for seen in [True, False]:
                m = (test["target"] == cat) & (test["attack"].isin(train_types) == seen)
                if m.sum() == 0:
                    continue
                rows.append({"loss": loss, "class": cat,
                             "subset": "eğitimde görülen" if seen else "yeni (eğitimde yok)",
                             "n": int(m.sum()),
                             "recall": float((pred[m] == cat).mean()),
                             "flagged_as_attack": float((pred[m] != "normal").mean())})
        # alt tür bazında
    df = pd.DataFrame(rows)
    df.to_csv(RES / "nslkdd_novel_attacks.csv", index=False)
    print(df.to_string(index=False))
    # Yeni türlerin listesi
    novel = sorted(set(test["attack"]) - train_types)
    (RES / "nslkdd_novel_types.json").write_text(json.dumps(
        {t: NSL_ATTACK_MAP[t] for t in novel}, indent=1), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["all", "train", "ablation", "aggregate", "export", "monitor", "novel", "figures"])
    ap.add_argument("--datasets", nargs="+", default=["nslkdd", "unsw"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    st = a.stage
    if st in ("all", "train"):
        stage_train(a.datasets, a.seeds, a.threads)
    if st in ("all", "ablation"):
        stage_ablation(a.datasets, a.seeds, a.threads)
    if st in ("all", "aggregate"):
        stage_aggregate(a.datasets, a.seeds)
    if st in ("all", "export"):
        stage_export(a.datasets)
    if st in ("all", "monitor"):
        stage_monitor(a.datasets)
    if st in ("all", "novel") and "nslkdd" in a.datasets:
        stage_novel()
    if st in ("all", "figures"):
        from ids.plots import make_all
        make_all(a.datasets)


if __name__ == "__main__":
    main()
