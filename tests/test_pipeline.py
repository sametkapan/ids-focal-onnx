"""Veri seti gerektirmeyen birim testleri (CI'da çalışır)."""
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ids.losses import FocalLoss, class_balanced_weights  # noqa: E402
from ids.model import ExportWrapper, IDSMLP  # noqa: E402
from ids.monitor import build_stream, psi  # noqa: E402


def test_focal_gamma0_equals_ce():
    torch.manual_seed(0)
    logits, y = torch.randn(64, 5), torch.randint(0, 5, (64,))
    assert torch.allclose(FocalLoss(gamma=0.0)(logits, y), F.cross_entropy(logits, y), atol=1e-6)


def test_focal_downweights_easy_examples():
    y = torch.tensor([0])
    easy, hard = torch.tensor([[5.0, 0, 0]]), torch.tensor([[0.0, 0, 0]])
    fl, ce = FocalLoss(gamma=2.0), F.cross_entropy
    # Kolay örnekte kayıp CE'ye göre çok daha fazla bastırılmalı.
    assert fl(easy, y) / ce(easy, y) < fl(hard, y) / ce(hard, y)


def test_class_balanced_weights_favor_rare():
    w = class_balanced_weights([5000, 2000, 300, 50])
    assert w[3] > w[2] > w[1] > w[0]
    assert abs(float(w.mean()) - 1.0) < 1e-5


def _toy_model():
    torch.manual_seed(0)
    m = IDSMLP(n_num=6, cat_cards=[4, 10], n_classes=5,
               num_mean=[0.0] * 6, num_std=[1.0] * 6, hidden=(16, 8),
               class_prior=[100, 50, 20, 5, 1])
    return m.eval()


def test_prior_bias_init():
    m = _toy_model()
    p = torch.softmax(m.head.bias, 0).detach().numpy()
    np.testing.assert_allclose(p, np.array([100, 50, 20, 5, 1]) / 176, rtol=1e-4)


def test_onnx_parity(tmp_path):
    m = _toy_model()
    num = np.abs(np.random.default_rng(0).normal(size=(32, 6)) * 1000).astype(np.float32)
    cat = np.random.default_rng(1).integers(0, 4, size=(32, 2)).astype(np.int64)
    path = tmp_path / "toy.onnx"
    torch.onnx.export(ExportWrapper(m).eval(), (torch.from_numpy(num[:2]), torch.from_numpy(cat[:2])),
                      str(path), input_names=["num", "cat"], output_names=["probs", "label"],
                      dynamic_axes={"num": {0: "b"}, "cat": {0: "b"},
                                    "probs": {0: "b"}, "label": {0: "b"}},
                      opset_version=17, dynamo=False)
    onnx.checker.check_model(onnx.load(str(path)))
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    probs, label = sess.run(None, {"num": num, "cat": cat})
    with torch.no_grad():
        ref = torch.softmax(m(torch.from_numpy(num), torch.from_numpy(cat)), 1).numpy()
    assert np.abs(ref - probs).max() < 1e-5
    assert (ref.argmax(1) == label).all()


def test_burst_stream_keeps_all_rows_and_concentrates_rare():
    y = np.array([0] * 9000 + [1] * 800 + [2] * 200)
    wins = build_stream(y, rare_idx=[2], window=1000, scenario="burst")
    allidx = np.concatenate(wins)
    assert sorted(allidx.tolist()) == list(range(len(y)))
    rare_per_win = [int((y[w] == 2).sum()) for w in wins]
    assert sum(r > 0 for r in rare_per_win) <= 9  # 3 kampanya x 3 pencere
    assert sum(rare_per_win) == 200


def test_psi_zero_for_identical():
    p = np.array([0.5, 0.3, 0.2])
    assert abs(psi(p, p)) < 1e-9
    assert psi(np.array([0.1, 0.1, 0.8]), p) > 0.25
