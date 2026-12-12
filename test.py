"""Inference / evaluation: load a checkpoint, print L1 / MSE / weighted loss / Pearson / RMSE, write preds.csv
(sample_id, true_score, pred_score) in the original metadata file order.

The model, data pipeline and metrics are imported from train.py so inference uses exactly the same code as training
(no augmentation: datasets are built with train=False).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from train import (Collator, GrammarDataset, GrammarScorer, build_encoders, evaluate, load_metadata, make_loader,
                   make_split, set_seed)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/exp/best.pt")
    ap.add_argument("--data_dir", default=None, help="defaults to the data_dir stored in the checkpoint")
    ap.add_argument("--metadata", default=None, help="e.g. data/dataset/csvs/test.csv (use with --split all)")
    ap.add_argument("--audio_dir", default=None, help="e.g. data/dataset/audios/test")
    ap.add_argument("--split", default="val", choices=["val", "train", "all"],
                    help="val/train = the split used in training (same seed); all = every row in the metadata")
    ap.add_argument("--out", default="preds.csv")
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args(argv)

    ckpt = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    targs = argparse.Namespace(**ckpt["args"])
    custom_data = bool(a.data_dir or a.metadata or a.audio_dir)
    for k in ("data_dir", "metadata", "audio_dir"):
        if getattr(a, k):
            setattr(targs, k, getattr(a, k))
    if custom_data:  # a different csv: its own columns must be auto-detected again
        targs.id_col = targs.audio_col = targs.score_col = targs.text_col = targs.split_col = None
    set_seed(targs.seed)
    device = torch.device("cuda" if a.device == "auto" and torch.cuda.is_available()
                          else ("cpu" if a.device == "auto" else a.device))
    print(f"[ckpt] {a.ckpt} (epoch {ckpt['epoch']}, stored val {ckpt['val']})")

    df = load_metadata(targs)
    if a.split == "all":
        sub = df
    else:
        tr, va = make_split(df, targs.val_frac, targs.seed)
        sub = va if a.split == "val" else tr
        expected = ckpt["val_ids"] if a.split == "val" else ckpt["train_ids"]
        if not custom_data and sorted(sub.sample_id) != sorted(expected):
            raise RuntimeError("re-created split differs from the one stored in the checkpoint")
    sub = sub.sort_values("orig_idx").reset_index(drop=True)  # original file order

    audio_enc, text_enc, tok = build_encoders(targs.audio_model, targs.text_model, targs.tiny_debug)
    model = GrammarScorer(audio_enc, text_enc, d=targs.d_model, dropout=targs.dropout)
    missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
    bad_missing = [k for k in missing if not k.startswith(("audio_encoder.", "text_encoder."))]
    if bad_missing or unexpected:
        raise RuntimeError(f"checkpoint mismatch: missing={bad_missing} unexpected={unexpected}")
    model.to(device).eval()

    ds = GrammarDataset(sub, targs.max_audio_sec, train=False, seed=targs.seed, normalize=not targs.no_normalize)
    dl = make_loader(ds, Collator(tok, targs.max_text_tokens), a.batch_size, False, a.num_workers, targs.seed)
    r = evaluate(model, dl, device, targs.w_l1, targs.w_mse)

    if a.split == "val" and not custom_data and ckpt.get("val_pred_by_id"):
        ref = np.array([ckpt["val_pred_by_id"][i] for i in r["ids"]])
        d = float(np.abs(ref - r["preds"]).max())
        print(f"[check] reloaded checkpoint vs predictions saved at training time: max |diff| = {d:.2e} "
              f"-> {'OK' if d < 1e-4 else 'MISMATCH'}")
        if d >= 1e-4:
            raise RuntimeError("checkpoint does not reproduce training-time validation predictions")
    out = pd.DataFrame({"sample_id": r["ids"], "true_score": r["trues"], "pred_score": r["preds"],  # full precision
                        "_o": r["orig_idx"]}).sort_values("_o").drop(columns="_o")
    assert out.sample_id.tolist() == sub.sample_id.tolist(), "output order != original file order"
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    if np.isnan(r["trues"]).all():
        print(f"[{a.split}] n={len(out)} unlabeled -> no metrics | pred range [{r['preds'].min():.2f}, "
              f"{r['preds'].max():.2f}] mean {r['preds'].mean():.2f}")
    else:
        print(f"[{a.split}] n={len(out)} loss={r['loss']:.4f} L1={r['l1']:.4f} MSE={r['mse']:.4f} "
              f"Pearson={r['pearson']:.4f} RMSE={r['rmse']:.4f} | pred range [{r['preds'].min():.2f}, "
              f"{r['preds'].max():.2f}]")
    print(f"[out] wrote {a.out}")


if __name__ == "__main__":
    main()
