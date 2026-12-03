"""
PyTorch Lightning Training Script for DeepLOB & Spatial-Temporal Transformer Models.

Supports training on:
1. Enriched Microstructure Features (--use_micro_features)
2. NSE Stock LOB Data (--dataset_type nse --file_path data/RELIANCE_LOB.csv)
3. Real FI-2010 Benchmark Datasets (--dataset_type fi2010 --file_path data/Train_Dst.txt)
4. Real LOBSTER L2/L3 Datasets (--dataset_type lobster --file_path data/orderbook.csv --message_path data/message.csv)
"""

import argparse
from pathlib import Path
import numpy as np
import polars as pl
import pytorch_lightning as pl_trainer
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint

from src.data.dataset import create_chronological_dataloaders, create_segmented_dataloaders, get_model_feature_cols
from src.data.loader import LOBLoader
from src.data.targets import assign_directional_labels, compute_mid_price, compute_smoothed_returns
from src.features.microstructure import extract_all_microstructure_features
from src.data.augmentation import get_training_augmentation   # LOB-specific augmentation
from src.models.lightning_module import DeepLOBModule
from src.models.pretrain import load_pretrained_encoder
from pytorch_lightning import seed_everything
import torch


def generate_synthetic_training_data(n_ticks: int = 1000, num_levels: int = 10) -> pl.DataFrame:
    dict_data = {"timestamp": list(range(n_ticks))}
    np.random.seed(42)
    base_mid = 100.0 + np.cumsum(np.random.normal(0, 0.05, n_ticks))

    for i in range(1, num_levels + 1):
        dict_data[f"ask_price_{i}"] = base_mid + (i * 0.05)
        dict_data[f"ask_size_{i}"] = np.random.randint(10, 100, n_ticks).astype(float)
        dict_data[f"bid_price_{i}"] = base_mid - (i * 0.05)
        dict_data[f"bid_size_{i}"] = np.random.randint(10, 100, n_ticks).astype(float)

    return pl.DataFrame(dict_data)


def load_dataset(
    dataset_type: str,
    file_path: str = None,
    message_path: str = None,
    num_levels: int = 10,
) -> pl.DataFrame:
    if dataset_type == "nse":
        if not file_path or not Path(file_path).exists():
            raise FileNotFoundError(f"NSE dataset file not found at: {file_path}")
        print(f"-> Ingesting NSE Stock LOB Dataset from: {file_path}")
        return LOBLoader.load_nse(file_path, num_levels=min(num_levels, 5))

    elif dataset_type == "fi2010":
        if not file_path or not Path(file_path).exists():
            raise FileNotFoundError(f"FI-2010 file not found at: {file_path}")
        print(f"-> Ingesting FI-2010 Benchmark Dataset from: {file_path}")
        return LOBLoader.load_fi2010(file_path, num_levels=num_levels)

    elif dataset_type == "parquet":
        if not file_path or not Path(file_path).exists():
            raise FileNotFoundError(f"Parquet file not found at: {file_path}")
        print(f"-> Ingesting Parquet Dataset from: {file_path}")
        return pl.read_parquet(file_path)

    elif dataset_type == "lobster":
        if not file_path or not Path(file_path).exists():
            raise FileNotFoundError(f"LOBSTER orderbook file not found at: {file_path}")
        print(f"-> Ingesting LOBSTER L2/L3 Dataset from: {file_path}")
        return LOBLoader.load_lobster(
            orderbook_path=file_path,
            message_path=message_path,
            num_levels=num_levels,
        )

    else:
        print("-> Generating Synthetic Demonstration LOB Dataset (1,000 ticks)...")
        return generate_synthetic_training_data(n_ticks=1000, num_levels=num_levels)


def main():
    parser = argparse.ArgumentParser(description="Train DeepLOB / Transformer models with performance optimizations.")
    parser.add_argument("--dataset_type", type=str, default="synthetic", choices=["synthetic", "nse", "fi2010", "lobster", "parquet"])
    parser.add_argument("--file_path", type=str, default=None)
    parser.add_argument("--message_path", type=str, default=None)
    parser.add_argument(
        "--model_type",
        type=str,
        default="deeplob",
        choices=["deeplob", "transformer", "translob", "patch_transformer"],
        help="Model architecture to train",
    )
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs.")
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size.")
    parser.add_argument("--seq_len", type=int, default=100, help="Sequence length T.")
    parser.add_argument("--lr", type=float, default=5e-4, help="Learning rate.")
    parser.add_argument("--k", type=int, default=5, help="Lookahead return window k ticks.")
    parser.add_argument("--loss_type", type=str, default="focal", choices=["focal", "weighted_ce", "ce"])
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="L2 regularization weight decay.")
    parser.add_argument("--dropout", type=float, default=0.2, help="Dropout rate for regularization.")
    parser.add_argument("--use_micro_features", action="store_true", help="Include engineered microstructure features (OFI, Micro-price, VWAP).")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    parser.add_argument("--resume_checkpoint", type=str, default=None, help="Path to checkpoint to resume training from.")
    parser.add_argument("--augment", action="store_true", help="Enable LOB-specific data augmentation during training.")
    parser.add_argument("--aug_strength", type=str, default="medium", choices=["light", "medium", "heavy"],
                        help="Augmentation strength preset: light / medium / heavy.")
    parser.add_argument("--stocks", type=str, default=None,
                        help="Comma-separated stock filter for the sequential parquet, e.g. AAPL,AMZN,GOOG.")
    parser.add_argument("--seed", type=int, default=None, help="Global random seed (weights, shuffling, dropout).")
    parser.add_argument("--pooling", type=str, default="last", choices=["last", "mean"],
                        help="Sequence pooling for transformer models (last token or mean over time).")
    parser.add_argument("--patch_len", type=int, default=5, help="Ticks per token for patch_transformer.")
    parser.add_argument("--init_encoder", type=str, default=None,
                        help="MaskedLOBPretrainer checkpoint to initialise the patch_transformer encoder from.")
    parser.add_argument("--freeze_encoder", action="store_true", help="Train only the classifier (linear probe).")
    parser.add_argument("--label_fraction", type=float, default=1.0,
                        help="Random fraction of train windows to use (label-efficiency runs; seeded by --seed).")
    parser.add_argument("--patience", type=int, default=5, help="Early-stopping patience (epochs).")
    parser.add_argument("--run_tag", type=str, default="",
                        help="Extra checkpoint-name tag, e.g. -ps1 for runs from pretraining seed 1.")
    parser.add_argument("--leak_protocol", type=str, default="none",
                        choices=["none", "shuffle_rows", "random_window_split"],
                        help="Ablation only: deliberately leak between train and val (test stays leak-free).")
    args = parser.parse_args()
    if (args.init_encoder or args.freeze_encoder) and args.model_type != "patch_transformer":
        parser.error("--init_encoder/--freeze_encoder require --model_type patch_transformer")
    if args.freeze_encoder and not args.init_encoder:
        parser.error("--freeze_encoder requires --init_encoder")
    if args.seed is not None:
        seed_everything(args.seed, workers=True)

    print("=========================================================")
    print(f"   Enhanced Training ({args.model_type.upper()} on {args.dataset_type.upper()})   ")
    print("=========================================================\n")

    # 1. Prepare Data
    print("[1/4] Ingesting LOB dataset & computing target labels...")
    df_raw = load_dataset(
        dataset_type=args.dataset_type,
        file_path=args.file_path,
        message_path=args.message_path,
        num_levels=10,
    )

    if args.dataset_type == "parquet":
        print("-> Dataset is Parquet format. Skipping redundant feature extraction and labeling.")
        df_features = df_raw
        if "label" not in df_features.columns:
            raise ValueError("Parquet file must contain 'label' column.")
        if args.stocks and "stock" in df_features.columns:
            df_features = df_features.filter(pl.col("stock").is_in(args.stocks.split(",")))
            print(f"-> Stock filter: {args.stocks} ({len(df_features):,} rows)")
    else:
        # 1. Feature Engineering & Target Labeling
        print("[1/4] Computing Labels and Microstructure Features...")
        num_levels_raw = 10 if args.dataset_type in ["fi2010", "lobster"] else 5
        df_mid = compute_mid_price(df_raw, ask_col="ask_price_1", bid_col="bid_price_1")
        df_ret = compute_smoothed_returns(df_mid, k=args.k)
        df_labeled = assign_directional_labels(
            df_ret,
            return_col=f"return_{args.k}",
            use_dynamic_volatility=True,
            volatility_multiplier=0.5,
        )
        
        if args.use_micro_features:
            df_features = extract_all_microstructure_features(df_labeled, num_levels=num_levels_raw)
        else:
            df_features = df_labeled

    if args.use_micro_features or args.dataset_type == "parquet":
        canonical_cols = get_model_feature_cols(df_features, k=args.k)
        print(f"-> Using Enriched Feature Set: {len(canonical_cols)} features.")
    else:
        canonical_cols = LOBLoader.get_canonical_column_names(num_levels=num_levels_feat)
        print(f"-> Using Standard LOB Feature Set: {len(canonical_cols)} raw features.")
    
    # 3. Create PyTorch DataLoaders
    print(f"[3/4] Creating DataLoaders (Sequence Length T={args.seq_len}, Batch Size={args.batch_size})...")

    # Build augmentation pipeline for training (None = disabled for val/test)
    aug_pipeline = None
    if args.augment:
        aug_pipeline = get_training_augmentation(strength=args.aug_strength)
        print(f"-> Augmentation ENABLED ({args.aug_strength}): {aug_pipeline}")
    else:
        print("-> Augmentation DISABLED (pass --augment to enable)")

    if "split" in df_features.columns:
        # Leak-free sequential parquet: windows built inside (stock, split) segments
        label_col = f"label_k{args.k}"
        print(f"-> Sequential dataset: segmented windows, label column '{label_col}'")
        train_loader, val_loader, test_loader, class_weights = create_segmented_dataloaders(
            df_features,
            feature_cols=canonical_cols,
            label_col=label_col,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            augmentation=aug_pipeline,
            train_fraction=args.label_fraction,
            fraction_seed=args.seed if args.seed is not None else 0,
            leak_protocol=args.leak_protocol,
        )
        if args.leak_protocol != "none":
            print(f"-> LEAKAGE ABLATION '{args.leak_protocol}': train/val are leaky, test is leak-free")
        if args.label_fraction < 1.0:
            print(f"-> Label fraction {args.label_fraction}: {len(train_loader.dataset):,} train windows")
    else:
        if args.label_fraction < 1.0:
            raise ValueError("--label_fraction is only supported on the sequential parquet")
        if args.leak_protocol != "none":
            raise ValueError("--leak_protocol is only supported on the sequential parquet")
        train_loader, val_loader, test_loader, class_weights = create_chronological_dataloaders(
            df_features,
            feature_cols=canonical_cols,
            label_col="label",
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            augmentation=aug_pipeline,
        )
    print(f"-> Train batches: {len(train_loader)} | Val batches: {len(val_loader)} | Class Weights: {class_weights.numpy()}\n")

    # 4. Instantiate Lightning Module
    model_module = DeepLOBModule(
        model_type=args.model_type,
        in_features=len(canonical_cols),
        seq_len=args.seq_len,
        num_classes=3,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        loss_type=args.loss_type,
        class_weights=class_weights,
        pooling=args.pooling,
        patch_len=args.patch_len,
        freeze_encoder=args.freeze_encoder,
    )

    run_tag = ""
    if args.init_encoder:
        pre_hp = torch.load(args.init_encoder, map_location="cpu", weights_only=False)["hyper_parameters"]
        if pre_hp.get("feature_cols") and list(pre_hp["feature_cols"]) != list(canonical_cols):
            raise ValueError("Pretrained encoder was trained on different feature columns.")
        load_pretrained_encoder(model_module.model, args.init_encoder)
        print(f"-> Encoder initialised from {args.init_encoder}")
        run_tag += "-pt"
    if args.freeze_encoder:
        print("-> Encoder frozen (linear probe)")
        run_tag += "-frz"
    if args.label_fraction < 1.0:
        run_tag += f"-f{args.label_fraction:g}"
    if args.leak_protocol != "none":
        run_tag += {"shuffle_rows": "-leakshuf", "random_window_split": "-leakrws"}[args.leak_protocol]
    if args.model_type in ("transformer", "translob") and args.pooling == "mean":
        run_tag += "-mean"
    run_tag += args.run_tag

    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_callback = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename=f"enhanced-{args.dataset_type}-{args.model_type}-k{args.k}-{(args.stocks or 'all').replace(',', '')}{run_tag}{f'-s{args.seed}' if args.seed is not None else ''}-best-{{epoch:02d}}-{{val_f1_macro:.4f}}",
        monitor="val_f1_macro",
        mode="max",
        save_top_k=1,
    )

    early_stop_callback = EarlyStopping(
        monitor="val_f1_macro",
        patience=args.patience,
        mode="max",
        verbose=True,
    )

    # 5. Trainer Execution
    print(f"[4/4] Starting PyTorch Lightning Training for {args.epochs} epochs...")
    trainer = pl_trainer.Trainer(
        max_epochs=args.epochs,
        accelerator="auto",
        devices=1,
        callbacks=[checkpoint_callback, early_stop_callback],
        enable_progress_bar=True,
    )

    print(f"\n[4/4] Commencing Training Phase (Max Epochs: {args.epochs})...")
    
    if args.resume_checkpoint:
        print(f"-> Resuming from checkpoint: {args.resume_checkpoint}")
        trainer.fit(model_module, train_dataloaders=train_loader, val_dataloaders=val_loader, ckpt_path=args.resume_checkpoint)
    else:
        trainer.fit(model_module, train_dataloaders=train_loader, val_dataloaders=val_loader)
        
    print(f"\n-> Training Complete! Best model checkpoint saved to: {checkpoint_dir}")


if __name__ == "__main__":
    main()
