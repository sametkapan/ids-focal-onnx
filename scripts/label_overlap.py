"""Etiket çakışması analizi: bir sınıfın örneklerinin ne kadarı, öznitelik vektörü
BİREBİR aynı olup eğitim setinde başka bir sınıfla etiketlenmiş kayıtlarla eşleşiyor?

Bu oran yüksekse, hiçbir model (kayıp fonksiyonundan bağımsız olarak) o sınıfı
güvenilir biçimde ayıramaz: sorun modelde değil, öznitelik uzayındadır.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ids.data import load_dataset  # noqa: E402

rows = []
for ds in ["nslkdd", "unsw"]:
    train, test, spec = load_dataset(ds)
    feats = spec.num_cols + spec.cat_cols
    key = lambda d: pd.util.hash_pandas_object(d[feats], index=False)  # noqa: E731
    train = train.assign(_k=key(train))
    test = test.assign(_k=key(test))
    labels_per_key = train.groupby("_k")["target"].agg(set)
    for split, df in [("train", train), ("test", test)]:
        for c, g in df.groupby("target"):
            other = g["_k"].map(labels_per_key).apply(
                lambda s: isinstance(s, set) and len(s - {c}) > 0)
            rows.append({"dataset": ds, "split": split, "class": c, "n": len(g),
                         "conflict_share": round(float(other.mean()), 3)})
out = pd.DataFrame(rows)
out.to_csv(ROOT / "results" / "label_overlap.csv", index=False)
print(out.to_string(index=False))
