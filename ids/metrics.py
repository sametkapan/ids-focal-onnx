"""Dengesiz IDS için metrikler: doğruluk tek başına yanıltıcıdır.

Raporlanan ana ölçütler:
* macro-F1 ve balanced accuracy (her sınıf eşit ağırlıklı)
* nadir sınıfların recall / F1 / PR-AUC (average precision) ortalaması
* saldırı tespit oranı (DR) ve normal trafikte yanlış alarm oranı (FAR)
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_fscore_support)


def compute_metrics(y_true, y_pred, probs, classes, rare_idx, normal_idx=0) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = list(range(len(classes)))
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0)
    per_class = {}
    for i, c in enumerate(classes):
        ap = (float(average_precision_score(y_true == i, probs[:, i]))
              if s[i] > 0 else float("nan"))
        per_class[c] = {"precision": float(p[i]), "recall": float(r[i]),
                        "f1": float(f[i]), "support": int(s[i]), "ap": ap}

    present = [i for i in labels if s[i] > 0]
    rare_present = [i for i in rare_idx if s[i] > 0]
    is_attack = y_true != normal_idx
    pred_attack = y_pred != normal_idx
    return {
        "accuracy": float((y_true == y_pred).mean()),
        "macro_f1": float(np.mean(f[present])),
        "balanced_acc": float(np.mean(r[present])),
        "rare_recall": float(np.mean(r[rare_present])) if rare_present else float("nan"),
        "rare_f1": float(np.mean(f[rare_present])) if rare_present else float("nan"),
        "rare_ap": float(np.nanmean([per_class[classes[i]]["ap"] for i in rare_present]))
        if rare_present else float("nan"),
        "detection_rate": float(pred_attack[is_attack].mean()),
        "false_alarm_rate": float(pred_attack[~is_attack].mean()),
        "per_class": per_class,
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
