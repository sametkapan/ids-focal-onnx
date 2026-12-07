"""Eğitim CLI.

Örnek:
    python -m ids.train --dataset nslkdd --loss focal --seed 0
    python -m ids.train --dataset unsw   --loss ce    --seed 1
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split

from .data import Preprocessor, load_dataset
from .losses import build_loss
from .metrics import compute_metrics
from .model import IDSMLP

ROOT = Path(__file__).resolve().parent.parent


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def predict(model, num, cat, batch=8192):
    model.eval()
    out = []
    for i in range(0, len(num), batch):
        out.append(torch.softmax(model(num[i:i + batch], cat[i:i + batch]), 1))
    return torch.cat(out).numpy()


def run(args) -> dict:
    set_seed(args.seed)
    torch.set_num_threads(args.threads)
    name = f"{args.tag}_seed{args.seed}" if args.tag else f"{args.loss}_seed{args.seed}"
    out_dir = Path(args.out) / args.dataset / name
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df, test_df, spec = load_dataset(args.dataset)
    tr_df, va_df = train_test_split(train_df, test_size=args.val_size,
                                    stratify=train_df["target"],
                                    random_state=args.seed)
    pre = Preprocessor.fit(tr_df, spec)
    pre.save(out_dir / "preprocess.json")

    def tensors(df):
        num, cat = pre.transform(df)
        return (torch.from_numpy(num), torch.from_numpy(cat),
                torch.from_numpy(pre.encode_target(df)))

    Xn, Xc, y = tensors(tr_df)
    Vn, Vc, vy = tensors(va_df)
    Tn, Tc, ty = tensors(test_df)

    model = IDSMLP(len(pre.num_cols), pre.cat_cardinalities, len(pre.classes),
                   pre.num_mean, pre.num_std, hidden=tuple(args.hidden),
                   dropout=args.dropout, class_prior=pre.class_counts)
    criterion = build_loss(args.loss, pre.class_counts, gamma=args.gamma,
                           beta=args.beta)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    n = len(y)
    best, best_state, bad, history = -1.0, None, 0, []
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n)
        total = 0.0
        for i in range(0, n, args.batch_size):
            idx = perm[i:i + args.batch_size]
            if len(idx) < 2:  # BatchNorm tek örnekle çalışmaz
                continue
            loss = criterion(model(Xn[idx], Xc[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        sched.step()

        vp = predict(model, Vn, Vc)
        vm = compute_metrics(vy.numpy(), vp.argmax(1), vp, pre.classes, pre.rare_idx)
        history.append({"epoch": epoch, "loss": total / n, "val_macro_f1": vm["macro_f1"],
                        "val_rare_recall": vm["rare_recall"]})
        if not args.quiet:
            print(f"[{args.dataset}/{args.loss}/s{args.seed}] ep {epoch:02d} "
                  f"loss {total / n:.4f}  val macroF1 {vm['macro_f1']:.4f}  "
                  f"val rareRecall {vm['rare_recall']:.4f}")
        if vm["macro_f1"] > best + 1e-4:
            best, bad = vm["macro_f1"], 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break

    model.load_state_dict(best_state)
    vp = predict(model, Vn, Vc)
    tp = predict(model, Tn, Tc)
    result = {
        "dataset": args.dataset, "loss": args.loss, "seed": args.seed,
        "epochs_run": len(history), "train_seconds": round(time.time() - t0, 1),
        "classes": pre.classes, "rare_classes": pre.rare_classes,
        "config": {k: v for k, v in vars(args).items() if k not in ("out",)},
        "val": compute_metrics(vy.numpy(), vp.argmax(1), vp, pre.classes, pre.rare_idx),
        "test": compute_metrics(ty.numpy(), tp.argmax(1), tp, pre.classes, pre.rare_idx),
        "history": history,
    }
    torch.save({"state_dict": model.state_dict(),
                "hidden": list(args.hidden), "dropout": args.dropout},
               out_dir / "model.pt")
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"==> {out_dir}  test macroF1 {result['test']['macro_f1']:.4f}  "
          f"rareRecall {result['test']['rare_recall']:.4f}  "
          f"({result['train_seconds']} sn)")
    return result


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Focal-loss MLP IDS eğitimi")
    ap.add_argument("--dataset", choices=["nslkdd", "unsw"], required=True)
    ap.add_argument("--loss", choices=["ce", "wce", "focal", "focal_noalpha"],
                    default="focal")
    ap.add_argument("--gamma", type=float, default=2.0)
    ap.add_argument("--beta", type=float, default=0.999,
                    help="class-balanced ağırlık parametresi")
    ap.add_argument("--hidden", type=int, nargs="+", default=[256, 128])
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--val-size", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default=str(ROOT / "runs"))
    ap.add_argument("--tag", default=None, help="çalıştırma klasör adı (varsayılan: kayıp adı)")
    ap.add_argument("--quiet", action="store_true")
    return ap


if __name__ == "__main__":
    run(build_parser().parse_args())
