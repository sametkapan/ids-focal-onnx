"""ONNX Runtime çıkarım sarmalayıcısı: ham DataFrame -> olasılık + etiket."""
from __future__ import annotations

import json

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd

from .data import Preprocessor


class OnnxIDS:
    def __init__(self, onnx_path: str, threads: int = 1):
        meta = {p.key: p.value for p in onnx.load(onnx_path).metadata_props}
        self.pre = Preprocessor(**json.loads(meta["preprocess"]))
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(onnx_path, so,
                                         providers=["CPUExecutionProvider"])

    @property
    def classes(self) -> list[str]:
        return self.pre.classes

    def predict_arrays(self, num: np.ndarray, cat: np.ndarray):
        probs, label = self.sess.run(None, {"num": num, "cat": cat})
        return probs, label

    def predict(self, df: pd.DataFrame):
        num, cat = self.pre.transform(df)
        return self.predict_arrays(num, cat)


if __name__ == "__main__":
    import argparse

    from .data import load_raw

    ap = argparse.ArgumentParser(description="ONNX modeli ile örnek tahmin")
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--n", type=int, default=10)
    a = ap.parse_args()
    ids = OnnxIDS(a.onnx)
    df = load_raw(ids.pre.dataset, "test").sample(a.n, random_state=1)
    probs, label = ids.predict(df)
    for t, l, p in zip(df["target"], label, probs):
        print(f"gerçek={t:<15} tahmin={ids.classes[l]:<15} güven={p[l]:.3f}")
