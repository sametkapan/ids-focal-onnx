"""ONNX hattında nadir saldırı izleme (stream simülasyonu).

Test seti, sabit büyüklükte pencerelere (ör. 1000 akış kaydı) bölünmüş bir trafik
akışı gibi oynatılır. Her pencere ONNX Runtime ile skorlanır ve şunlar kaydedilir:

* nadir sınıf alarmları: nadir sınıfa güven >= tau ile atanan kayıt sayısı
* (etiket varsa) pencere içi nadir saldırı recall'u
* tahmin dağılımı kayması: PSI(pencere tahmin dağılımı || eğitim sınıf dağılımı)
* gecikme: pencere başına çıkarım süresi (ms)

Alarm kuralları:
* sabit     : pencerede >= min_alerts nadir-sınıf tahmini varsa alarm
* uyarlamalı: ilk `calib` pencereden (etiket KULLANMADAN) nadir-alarm sayısının
              taban çizgisi öğrenilir; alarm için  sayı > ortalama + k·std  gerekir.
              Modelin "normal gürültüsü" yüksek olan veri setlerinde (UNSW-NB15)
              alarm yorgunluğunu önler.

Senaryolar:
* shuffle : test seti rastgele karıştırılır (nadir saldırılar seyrek dağılır)
* burst   : nadir saldırılar akışın %20/%50/%80'inde üç "kampanya" halinde yoğunlaşır,
            geri kalan pencerelerde hiç nadir saldırı yoktur. Böylece pencere
            düzeyinde "alarm tutarlılığı" (kampanyayı yakalama / sessiz pencerede
            yanlış alarm) ölçülebilir.

Örnek:
    python -m ids.monitor --onnx artifacts/nslkdd_focal.onnx --scenario burst
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .data import load_raw
from .infer import OnnxIDS


def psi(p: np.ndarray, q: np.ndarray, eps: float = 1e-4) -> float:
    """Population Stability Index. >0.1 orta, >0.25 belirgin kayma."""
    p = np.clip(p, eps, None); p = p / p.sum()
    q = np.clip(q, eps, None); q = q / q.sum()
    return float(np.sum((p - q) * np.log(p / q)))


def build_stream(y: np.ndarray, rare_idx: list[int], window: int,
                 scenario: str, seed: int = 0, bursts=(0.2, 0.5, 0.8),
                 burst_len: int = 3) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    if scenario == "shuffle":
        order = rng.permutation(len(y))
        return [order[i:i + window] for i in range(0, len(order), window)]

    is_rare = np.isin(y, rare_idx)
    common = rng.permutation(np.where(~is_rare)[0])
    rare = rng.permutation(np.where(is_rare)[0])
    n_win = int(np.ceil(len(common) / window))
    windows = [list(common[i * window:(i + 1) * window]) for i in range(n_win)]
    # Nadir kayıtları kampanya pencerelerine dağıt.
    groups = np.array_split(rare, len(bursts))
    for frac, g in zip(bursts, groups):
        start = int(frac * n_win)
        for k, chunk in enumerate(np.array_split(g, burst_len)):
            windows[min(start + k, n_win - 1)].extend(chunk.tolist())
    return [rng.permutation(np.array(w, dtype=np.int64)) for w in windows]


def run_monitor(onnx_path: str, scenario: str = "burst", window: int = 1000,
                tau: float = 0.5, min_alerts: int = 3, psi_alarm: float = 0.25,
                seed: int = 0, calib_frac: float = 0.1, k_sigma: float = 3.0,
                out_dir: str | None = None) -> dict:
    ids = OnnxIDS(onnx_path)
    pre = ids.pre
    df = load_raw(pre.dataset, "test").reset_index(drop=True)
    num, cat = pre.transform(df)
    y = pre.encode_target(df)
    rare = np.array(pre.rare_idx)
    normal = pre.classes.index(pre.normal_label)
    ref = np.array(pre.class_counts, dtype=np.float64)
    ref /= ref.sum()

    ids.predict_arrays(num[:window], cat[:window])  # ısınma (warm-up)
    rows = []
    for w, idx in enumerate(build_stream(y, rare.tolist(), window, scenario, seed)):
        t0 = time.perf_counter()
        probs, label = ids.predict_arrays(num[idx], cat[idx])
        ms = (time.perf_counter() - t0) * 1000
        yt = y[idx]
        conf = probs[np.arange(len(idx)), label]
        rare_alert = np.isin(label, rare) & (conf >= tau)
        true_rare = np.isin(yt, rare)
        dist = np.bincount(label, minlength=len(pre.classes)) / len(idx)
        rows.append({
            "window": w, "n": int(len(idx)), "latency_ms": round(ms, 3),
            "true_rare": int(true_rare.sum()),
            "rare_alerts": int(rare_alert.sum()),
            # nadir saldırıyı tam doğru sınıfla yakalama
            "rare_tp": int((true_rare & (label == yt)).sum()),
            # nadir saldırıyı en azından "saldırı" olarak işaretleme
            "rare_flagged": int((true_rare & (label != normal)).sum()),
            "psi": round(psi(dist, ref), 4),
            "alert": bool(rare_alert.sum() >= min_alerts),
            "pred_dist": [round(float(d), 4) for d in dist],
        })

    # Uyarlamalı eşik: ilk pencerelerden etiketsiz taban çizgisi.
    n_cal = max(2, int(round(calib_frac * len(rows))))
    base = np.array([r["rare_alerts"] for r in rows[:n_cal]], dtype=float)
    adapt_thr = float(max(min_alerts, base.mean() + k_sigma * base.std()))
    for r in rows:
        r["alert_adaptive"] = bool(r["rare_alerts"] > adapt_thr)

    tr = np.array([r["true_rare"] for r in rows])
    al = np.array([r["alert"] for r in rows])
    ala = np.array([r["alert_adaptive"] for r in rows])
    after = np.arange(len(rows)) >= n_cal  # kalibrasyon sonrası pencereler
    lat = np.array([r["latency_ms"] for r in rows])
    camp = tr > 0
    summary = {
        "onnx": Path(onnx_path).name, "dataset": pre.dataset, "scenario": scenario,
        "window": window, "tau": tau, "min_alerts": min_alerts,
        "rare_classes": pre.rare_classes, "n_windows": len(rows),
        "stream_rare_recall": float(sum(r["rare_tp"] for r in rows) / max(tr.sum(), 1)),
        "stream_rare_flagged": float(sum(r["rare_flagged"] for r in rows) / max(tr.sum(), 1)),
        "rare_alert_precision": float(sum(r["rare_tp"] for r in rows)
                                      / max(sum(r["rare_alerts"] for r in rows), 1)),
        "campaign_windows": int(camp.sum()),
        "campaign_windows_alerted": float(al[camp].mean()) if camp.any() else None,
        "quiet_windows_false_alert": float(al[~camp].mean()) if (~camp).any() else None,
        "calib_windows": n_cal,
        "adaptive_threshold": round(adapt_thr, 2),
        "campaign_windows_alerted_adaptive": float(ala[camp & after].mean())
        if (camp & after).any() else None,
        "quiet_windows_false_alert_adaptive": float(ala[~camp & after].mean())
        if (~camp & after).any() else None,
        "psi_drift_windows": int(sum(r["psi"] > psi_alarm for r in rows)),
        "latency_ms_p50": float(np.percentile(lat, 50)),
        "latency_ms_p95": float(np.percentile(lat, 95)),
        "latency_ms_p99": float(np.percentile(lat, 99)),
        "throughput_rows_per_s": float(sum(r["n"] for r in rows) / (lat.sum() / 1000)),
    }
    if out_dir:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "windows.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return {"summary": summary, "windows": rows}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="ONNX nadir saldırı izleme simülasyonu")
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--scenario", choices=["burst", "shuffle"], default="burst")
    ap.add_argument("--window", type=int, default=1000)
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--min-alerts", type=int, default=3)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = run_monitor(a.onnx, a.scenario, a.window, a.tau, a.min_alerts, out_dir=a.out)
    for r in res["windows"]:
        flag = "ALARM" if r["alert_adaptive"] else "     "
        print(f"pencere {r['window']:3d} {flag} gerçek_nadir={r['true_rare']:4d} "
              f"alarm={r['rare_alerts']:4d} doğru={r['rare_tp']:4d} "
              f"PSI={r['psi']:.3f} {r['latency_ms']:.1f}ms")
    print(json.dumps(res["summary"], indent=1))
