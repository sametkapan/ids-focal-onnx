"""Sınıf dengesizliği için kayıp fonksiyonları.

Focal Loss (Lin ve ark., 2017):
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

* gamma > 0 iken model zaten doğru ve emin olduğu (kolay) örneklerin kaybını
  bastırır; gradyanın büyük kısmı zor/nadir örneklere gider.
* alpha_t sınıf ağırlığıdır. Burada "class-balanced" ağırlık (Cui ve ark., 2019)
  kullanıyoruz: w_c = (1 - beta) / (1 - beta^n_c). Ters frekansa göre daha
  yumuşaktır; 52 örnekli U2R sınıfına 67.000 kat ağırlık vermez.
* gamma = 0 ve alpha = None iken kayıp birebir standart Cross-Entropy olur
  (tests/test_losses.py bunu doğrular).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def class_balanced_weights(counts, beta: float = 0.999) -> torch.Tensor:
    counts = np.asarray(counts, dtype=np.float64)
    eff_num = (1.0 - np.power(beta, counts)) / (1.0 - beta)
    w = 1.0 / eff_num
    w = w / w.sum() * len(counts)  # ortalama ağırlık = 1
    return torch.tensor(w, dtype=torch.float32)


def inverse_freq_weights(counts) -> torch.Tensor:
    counts = np.asarray(counts, dtype=np.float64)
    w = counts.sum() / (len(counts) * counts)
    return torch.tensor(w / w.mean(), dtype=torch.float32)


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, alpha: torch.Tensor | None = None):
        super().__init__()
        self.gamma = gamma
        if alpha is not None:
            self.register_buffer("alpha", alpha.float())
        else:
            self.alpha = None

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logp = F.log_softmax(logits, dim=1)
        logp_t = logp.gather(1, target.unsqueeze(1)).squeeze(1)
        p_t = logp_t.exp()
        loss = -torch.pow((1.0 - p_t).clamp(min=0.0), self.gamma) * logp_t
        if self.alpha is not None:
            loss = loss * self.alpha[target]
        return loss.mean()


def build_loss(name: str, class_counts, gamma: float = 2.0,
               beta: float = 0.999) -> nn.Module:
    """name: ce | wce | focal | focal_noalpha"""
    if name == "ce":
        return nn.CrossEntropyLoss()
    if name == "wce":
        return nn.CrossEntropyLoss(weight=class_balanced_weights(class_counts, beta))
    if name == "focal":
        return FocalLoss(gamma, class_balanced_weights(class_counts, beta))
    if name == "focal_noalpha":
        return FocalLoss(gamma, None)
    raise ValueError(f"Bilinmeyen kayıp: {name}")
