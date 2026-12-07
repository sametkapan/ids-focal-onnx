"""Veri yükleme ve ön işleme: NSL-KDD ve UNSW-NB15.

Tasarım kararı: sayısal dönüşümler (signed log1p + standardizasyon) modelin
İÇİNDE yapılır, böylece ONNX grafiği ham sayısal değerleri kabul eder.
Python tarafında kalan tek iş, kategorik metinleri (protokol, servis, bayrak)
tamsayı indekslere çevirmektir. Bu eşleme `preprocess.json` dosyasına yazılır
ve ONNX çıkarım hattı aynı dosyayı kullanır.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

# --------------------------------------------------------------------------- #
# NSL-KDD
# --------------------------------------------------------------------------- #
NSL_FEATURES = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
]
NSL_CAT = ["protocol_type", "service", "flag"]

# Test setinde eğitimde hiç görülmeyen 17 saldırı türü de dahil tam eşleme.
NSL_ATTACK_MAP = {
    "normal": "normal",
    # DoS
    **{a: "DoS" for a in ["back", "land", "neptune", "pod", "smurf", "teardrop",
                          "apache2", "udpstorm", "processtable", "mailbomb"]},
    # Probe
    **{a: "Probe" for a in ["satan", "ipsweep", "nmap", "portsweep", "mscan", "saint"]},
    # R2L (Remote-to-Local)
    **{a: "R2L" for a in ["guess_passwd", "ftp_write", "imap", "phf", "multihop",
                          "warezmaster", "warezclient", "spy", "xlock", "xsnoop",
                          "snmpguess", "snmpgetattack", "httptunnel", "sendmail",
                          "named", "worm"]},
    # U2R (User-to-Root)
    **{a: "U2R" for a in ["buffer_overflow", "loadmodule", "rootkit", "perl",
                          "sqlattack", "xterm", "ps"]},
}


def _load_nslkdd(split: str) -> pd.DataFrame:
    fname = {"train": "KDDTrain+.txt", "test": "KDDTest+.txt"}[split]
    df = pd.read_csv(DATA_DIR / fname, header=None,
                     names=NSL_FEATURES + ["attack", "difficulty"])
    unknown = set(df["attack"]) - set(NSL_ATTACK_MAP)
    if unknown:
        raise ValueError(f"Eşlenmemiş NSL-KDD saldırı türleri: {unknown}")
    df["target"] = df["attack"].map(NSL_ATTACK_MAP)
    return df


# --------------------------------------------------------------------------- #
# UNSW-NB15 (resmi train/test bölümlemesi)
# --------------------------------------------------------------------------- #
UNSW_CAT = ["proto", "service", "state"]
UNSW_DROP = ["id", "label", "attack_cat"]


def _load_unsw(split: str) -> pd.DataFrame:
    fname = {"train": "UNSW_NB15_training-set.csv",
             "test": "UNSW_NB15_testing-set.csv"}[split]
    df = pd.read_csv(DATA_DIR / fname, encoding="utf-8-sig")
    df["target"] = df["attack_cat"].astype(str).str.strip()
    # Bazı kopyalarda "Backdoors" yazımı geçiyor; tek isimde birleştir.
    df["target"] = df["target"].replace({"Backdoors": "Backdoor"})
    return df


# --------------------------------------------------------------------------- #
@dataclass
class DatasetSpec:
    name: str
    cat_cols: list[str]
    num_cols: list[str]
    normal_label: str


def get_spec(name: str, df: pd.DataFrame) -> DatasetSpec:
    if name == "nslkdd":
        num = [c for c in NSL_FEATURES if c not in NSL_CAT]
        return DatasetSpec(name, NSL_CAT, num, "normal")
    if name == "unsw":
        num = [c for c in df.columns
               if c not in UNSW_CAT + UNSW_DROP + ["target"]]
        return DatasetSpec(name, UNSW_CAT, num, "Normal")
    raise ValueError(name)


def load_raw(name: str, split: str) -> pd.DataFrame:
    if name == "nslkdd":
        return _load_nslkdd(split)
    if name == "unsw":
        return _load_unsw(split)
    raise ValueError(f"Bilinmeyen veri seti: {name}")


# --------------------------------------------------------------------------- #
@dataclass
class Preprocessor:
    """Eğitim verisine fit edilir; JSON olarak kaydedilip ONNX hattında kullanılır."""
    dataset: str
    cat_cols: list[str]
    num_cols: list[str]
    classes: list[str]
    normal_label: str
    vocab: dict[str, list[str]] = field(default_factory=dict)
    num_mean: list[float] = field(default_factory=list)
    num_std: list[float] = field(default_factory=list)
    class_counts: list[int] = field(default_factory=list)
    rare_classes: list[str] = field(default_factory=list)

    # ---------------- fit ---------------- #
    @classmethod
    def fit(cls, df: pd.DataFrame, spec: DatasetSpec,
            rare_share: float = 0.02) -> "Preprocessor":
        counts = df["target"].value_counts()
        # Sıra: normal sınıf önce, sonra frekansa göre azalan.
        classes = [spec.normal_label] + [c for c in counts.index
                                         if c != spec.normal_label]
        vocab = {c: ["<UNK>"] + sorted(df[c].astype(str).unique().tolist())
                 for c in spec.cat_cols}
        x = signed_log1p(df[spec.num_cols].to_numpy(np.float64))
        mean, std = x.mean(0), x.std(0)
        std[std < 1e-6] = 1.0  # sabit sütunlar (ör. num_outbound_cmds)
        share = counts / counts.sum()
        rare = [c for c in classes if share[c] < rare_share]
        return cls(spec.name, spec.cat_cols, spec.num_cols, classes,
                   spec.normal_label, vocab, mean.tolist(), std.tolist(),
                   [int(counts[c]) for c in classes], rare)

    # ---------------- transform ---------------- #
    def transform(self, df: pd.DataFrame):
        num = df[self.num_cols].to_numpy(np.float32)
        num = np.nan_to_num(num, nan=0.0, posinf=0.0, neginf=0.0)
        cat = np.zeros((len(df), len(self.cat_cols)), dtype=np.int64)
        for j, c in enumerate(self.cat_cols):
            lut = {v: i for i, v in enumerate(self.vocab[c])}
            cat[:, j] = df[c].astype(str).map(lut).fillna(0).to_numpy(np.int64)
        return num, cat

    def encode_target(self, df: pd.DataFrame) -> np.ndarray:
        lut = {c: i for i, c in enumerate(self.classes)}
        return np.array(df["target"].map(lut).to_numpy(np.int64), copy=True)

    # ---------------- helpers ---------------- #
    @property
    def cat_cardinalities(self) -> list[int]:
        return [len(self.vocab[c]) for c in self.cat_cols]

    @property
    def rare_idx(self) -> list[int]:
        return [self.classes.index(c) for c in self.rare_classes]

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.__dict__, indent=1, ensure_ascii=False),
                              encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Preprocessor":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


def signed_log1p(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x))


def load_dataset(name: str):
    """(train_df, test_df, spec) döndürür."""
    train = load_raw(name, "train")
    test = load_raw(name, "test")
    return train, test, get_spec(name, train)
