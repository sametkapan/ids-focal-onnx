"""Ön işlemeyi grafiğin içine gömen MLP.

Girdi:  num  float32 [N, n_num]   (ham sayısal öznitelikler)
        cat  int64   [N, n_cat]   (kategorik indeksler, 0 = bilinmeyen)
Çıktı:  logits [N, C]

Böylece ONNX dosyası tek başına çalışır: dağıtımda ölçekleyici (scaler)
taşımaya gerek kalmaz ve eğitim/çıkarım arasında ön işleme kayması olmaz.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class IDSMLP(nn.Module):
    def __init__(self, n_num: int, cat_cards: list[int], n_classes: int,
                 num_mean, num_std, hidden=(256, 128), dropout: float = 0.2,
                 class_prior=None):
        super().__init__()
        self.register_buffer("mu", torch.tensor(num_mean, dtype=torch.float32))
        self.register_buffer("sd", torch.tensor(num_std, dtype=torch.float32))
        self.embs = nn.ModuleList(
            nn.Embedding(card, min(16, max(2, (card + 1) // 2))) for card in cat_cards
        )
        in_dim = n_num + sum(e.embedding_dim for e in self.embs)
        layers: list[nn.Module] = []
        for h in hidden:
            layers += [nn.Linear(in_dim, h), nn.BatchNorm1d(h), nn.ReLU(),
                       nn.Dropout(dropout)]
            in_dim = h
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(in_dim, n_classes)
        if class_prior is not None:
            # Focal Loss makalesindeki "prior" başlatma: çıkış biası = log(sınıf payı).
            # İlk adımlarda çoğunluk sınıfının kaybı patlamaz, eğitim kararlı başlar.
            p = np.asarray(class_prior, dtype=np.float64)
            p = p / p.sum()
            with torch.no_grad():
                self.head.bias.copy_(torch.tensor(np.log(p), dtype=torch.float32))

    def forward(self, num: torch.Tensor, cat: torch.Tensor) -> torch.Tensor:
        x = torch.sign(num) * torch.log1p(torch.abs(num))
        x = (x - self.mu) / self.sd
        parts = [x] + [emb(cat[:, i]) for i, emb in enumerate(self.embs)]
        return self.head(self.body(torch.cat(parts, dim=1)))


class ExportWrapper(nn.Module):
    """ONNX'e aktarılan sarmalayıcı: olasılık + sınıf indeksi döndürür."""

    def __init__(self, model: IDSMLP):
        super().__init__()
        self.model = model

    def forward(self, num: torch.Tensor, cat: torch.Tensor):
        probs = torch.softmax(self.model(num, cat), dim=1)
        return probs, torch.argmax(probs, dim=1)
