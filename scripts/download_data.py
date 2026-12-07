"""NSL-KDD ve UNSW-NB15 (resmi train/test bölümlemesi) dosyalarını data/raw/ altına indirir.

Kaynaklar GitHub üzerindeki herkese açık kopyalardır. Erişilemezse dosyaları
resmi kaynaklardan elle indirip data/raw/ klasörüne aynı adlarla koyun:
  * NSL-KDD   : https://www.unb.ca/cic/datasets/nsl.html  (KDDTrain+.txt, KDDTest+.txt)
  * UNSW-NB15 : https://research.unsw.edu.au/projects/unsw-nb15-dataset
                (UNSW_NB15_training-set.csv, UNSW_NB15_testing-set.csv)
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"

FILES = {
    "KDDTrain+.txt":
        "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B.txt",
    "KDDTest+.txt":
        "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest%2B.txt",
    "UNSW_NB15_training-set.csv":
        "https://raw.githubusercontent.com/Nir-J/ML-Projects/master/"
        "UNSW-Network_Packet_Classification/UNSW_NB15_training-set.csv",
    "UNSW_NB15_testing-set.csv":
        "https://raw.githubusercontent.com/Nir-J/ML-Projects/master/"
        "UNSW-Network_Packet_Classification/UNSW_NB15_testing-set.csv",
}

# Beklenen satır sayıları (başlık hariç) — indirilen dosyayı doğrulamak için.
EXPECTED_ROWS = {"KDDTrain+.txt": 125973, "KDDTest+.txt": 22544,
                 "UNSW_NB15_training-set.csv": 175341, "UNSW_NB15_testing-set.csv": 82332}


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        dst = RAW / name
        if not dst.exists():
            print(f"İndiriliyor: {name}")
            urllib.request.urlretrieve(url, dst)
        with open(dst, encoding="utf-8-sig") as f:
            n = sum(1 for _ in f) - (0 if name.endswith(".txt") else 1)
        status = "OK" if n == EXPECTED_ROWS[name] else f"UYARI: beklenen {EXPECTED_ROWS[name]}"
        print(f"  {name:32s} {n:7d} satır  {status}")


if __name__ == "__main__":
    main()
