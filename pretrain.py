"""
Self-supervised masked-patch pretraining on the leak-free sequential LOBSTER parquet.

Uses feature windows from the TRAIN split only (no labels, no val/test rows in
training). Validation reconstruction loss on the val split selects the
checkpoint; it uses features only.

Usage:
    .venv/bin/python -u pretrain.py --stocks AAPL,AMZN,GOOG,MSFT,INTC --epochs 10
Then fine-tune:
    .venv/bin/python train.py --model_type patch_transformer ... --init_encoder checkpoints/pretrain-....ckpt
"""

import argparse
from pathlib import Path

import polars as pl
import pytorch_lightning as pl_trainer
import torch
from pytorch_lightning import seed_everything
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from torch.utils.data import DataLoader

from src.data.dataset import LOBWindowDataset, get_model_feature_cols, segment_end_indices
from src.models.pretrain import MaskedLOBPretrainer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", default="src/data/LOBSTER_sequential.parquet")
    parser.add_argument("--stocks", default="AAPL,AMZN,GOOG,MSFT,INTC")
    parser.add_argument("--seq_len", type=int, default=100)
    parser.add_argument("--patch_len", type=int, default=5)
    parser.add_argument("--d_model", type=int, default=64)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--mask_ratio", type=float, default=0.4)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--val_stride", type=int, default=10, help="Use every n-th val window (they overlap heavily).")
    parser.add_argument("--limit_train_batches", type=float, default=1.0, help="Lightning limit (smoke tests).")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint_dir", default="checkpoints")
    args = parser.parse_args()
    seed_everything(args.seed, workers=True)

    df = pl.read_parquet(args.parquet).filter(pl.col("stock").is_in(args.stocks.split(",")))
    feature_cols = get_model_feature_cols(df)
    features = torch.tensor(df.select(feature_cols).to_numpy(), dtype=torch.float32)
    dummy = torch.zeros(len(df), dtype=torch.long)  # labels are never used
    ends = segment_end_indices(df, args.seq_len)
    print(f"-> Pretraining on {args.stocks}: {len(ends['train']):,} train windows, "
          f"{len(ends['val'][::args.val_stride]):,} val windows, {len(feature_cols)} features")

    train_loader = DataLoader(LOBWindowDataset(features, dummy, ends["train"], args.seq_len),
                              batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(LOBWindowDataset(features, dummy, ends["val"][:: args.val_stride], args.seq_len),
                            batch_size=1024)

    module = MaskedLOBPretrainer(
        in_features=len(feature_cols), seq_len=args.seq_len, patch_len=args.patch_len,
        d_model=args.d_model, nhead=args.nhead, num_layers=args.num_layers, dropout=args.dropout,
        mask_ratio=args.mask_ratio, learning_rate=args.lr, weight_decay=args.weight_decay,
        max_epochs=args.epochs, feature_cols=feature_cols,
    )

    tag = f"pretrain-p{args.patch_len}-m{args.mask_ratio}-{args.stocks.replace(',', '')}-s{args.seed}"
    Path(args.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    trainer = pl_trainer.Trainer(
        max_epochs=args.epochs,
        accelerator="auto",
        devices=1,
        limit_train_batches=args.limit_train_batches,
        callbacks=[
            ModelCheckpoint(dirpath=args.checkpoint_dir, filename=tag + "-{epoch:02d}-{val_loss:.4f}",
                            monitor="val_loss", mode="min", save_top_k=1),
            EarlyStopping(monitor="val_loss", mode="min", patience=3),
        ],
    )
    trainer.fit(module, train_dataloaders=train_loader, val_dataloaders=val_loader)
    print(f"-> Best pretraining checkpoint: {trainer.checkpoint_callback.best_model_path}")


if __name__ == "__main__":
    main()
