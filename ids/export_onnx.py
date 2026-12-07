"""Eğitilmiş modeli ONNX'e aktarır ve PyTorch ile çıktı eşliğini doğrular.

Ön işleme meta verisi (sınıflar, kategorik sözlükler, nadir sınıflar) ONNX
dosyasının `metadata_props` alanına gömülür; dağıtımda tek dosya yeterlidir.

Örnek:
    python -m ids.export_onnx --run runs/nslkdd/focal_seed0 --out artifacts/nslkdd_focal.onnx
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from .data import Preprocessor, load_raw
from .model import ExportWrapper, IDSMLP

OPSET = 17


def load_torch_model(run_dir: Path):
    pre = Preprocessor.load(run_dir / "preprocess.json")
    ckpt = torch.load(run_dir / "model.pt", map_location="cpu")
    model = IDSMLP(len(pre.num_cols), pre.cat_cardinalities, len(pre.classes),
                   pre.num_mean, pre.num_std, hidden=tuple(ckpt["hidden"]),
                   dropout=ckpt["dropout"])
    model.load_state_dict(ckpt["state_dict"])
    return model.eval(), pre


def export(run_dir: str | Path, out_path: str | Path, check_rows: int = 5000) -> dict:
    run_dir, out_path = Path(run_dir), Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model, pre = load_torch_model(run_dir)
    wrapper = ExportWrapper(model).eval()

    num = torch.zeros(4, len(pre.num_cols))
    cat = torch.zeros(4, len(pre.cat_cols), dtype=torch.int64)
    torch.onnx.export(
        wrapper, (num, cat), str(out_path),
        input_names=["num", "cat"], output_names=["probs", "label"],
        dynamic_axes={"num": {0: "batch"}, "cat": {0: "batch"},
                      "probs": {0: "batch"}, "label": {0: "batch"}},
        opset_version=OPSET, dynamo=False,
    )

    # Meta veriyi gömerek tek dosyalık dağıtım paketi oluştur.
    m = onnx.load(str(out_path))
    meta = {"preprocess": json.dumps(pre.__dict__, ensure_ascii=False),
            "source_run": "/".join(run_dir.parts[-2:])}
    for k, v in meta.items():
        p = m.metadata_props.add()
        p.key, p.value = k, v
    m.producer_name = "ids-focal-onnx"
    onnx.checker.check_model(m)
    onnx.save(m, str(out_path))

    # Eşlik kontrolü: aynı test satırlarında PyTorch ve ONNX Runtime.
    df = load_raw(pre.dataset, "test").sample(
        n=check_rows, random_state=0).reset_index(drop=True)
    n_np, c_np = pre.transform(df)
    with torch.no_grad():
        t_probs = torch.softmax(model(torch.from_numpy(n_np), torch.from_numpy(c_np)), 1).numpy()
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    o_probs, o_label = sess.run(None, {"num": n_np, "cat": c_np})
    report = {
        "onnx": out_path.name,
        "size_kb": round(out_path.stat().st_size / 1024, 1),
        "max_abs_diff": float(np.abs(t_probs - o_probs).max()),
        "argmax_agreement": float((t_probs.argmax(1) == o_label).mean()),
        "rows_checked": check_rows,
    }
    print(json.dumps(report, indent=1))
    assert report["max_abs_diff"] < 1e-4, "ONNX çıktısı PyTorch ile uyuşmuyor!"
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="runs/<dataset>/<loss>_seed<k>")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    export(a.run, a.out)
