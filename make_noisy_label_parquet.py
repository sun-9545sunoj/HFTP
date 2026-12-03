"""
Leakage ablation helper (records/2026-12-02_leakage_ablation.md §5.3): copy the
sequential parquet and replace label_k{K} with the legacy float-noise labels, i.e.
returns from global-cumsum differencing (commit 25cec26) labelled with per-stock
train-fit 33/66% quantiles. Everything else (rows, features, splits) is unchanged,
so runs on this file differ from the clean parquet only in the labels.

Returns are recomputed from the unnormalized `mid_price` within each stock's rows of
the parquet (forward windows cross the two 100-row purge gaps; the last K rows of
each stock keep their clean label). Both effects touch < 0.01% of rows.

Usage: .venv/bin/python make_noisy_label_parquet.py [--k 5]
"""

import argparse

import numpy as np
import polars as pl

from label_noise_analysis import cumsum_returns

SRC = "src/data/LOBSTER_sequential.parquet"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    k, col = args.k, f"label_k{args.k}"
    out = args.out or f"src/data/LOBSTER_sequential_noisyk{k}.parquet"

    df = pl.read_parquet(SRC)
    stock_arr = df["stock"].to_numpy()
    split_arr = df["split"].to_numpy()
    mids = df["mid_price"].to_numpy().astype(np.float64)
    labels = df[col].to_numpy().copy()

    for stock in dict.fromkeys(stock_arr):
        idx = np.flatnonzero(stock_arr == stock)
        r = cumsum_returns(mids[idx], k)
        rows = idx[: len(r)]
        train_r = r[split_arr[rows] == "train"]
        q_down, q_up = pl.Series(train_r).quantile(0.33), pl.Series(train_r).quantile(0.66)
        noisy = np.where(r > q_up, 1, np.where(r < q_down, -1, 0))
        changed = (noisy != labels[rows]).mean()
        labels[rows] = noisy
        dist = "/".join(f"{100 * (noisy == c).mean():.0f}" for c in (-1, 0, 1))
        print(f"{stock}: q=({q_down:.2e}, {q_up:.2e}) noisy D/S/U={dist}% | labels changed {100 * changed:.1f}%")

    df = df.with_columns(pl.Series(col, labels, dtype=df[col].dtype))
    df.write_parquet(out)
    print(f"-> wrote {out}")


if __name__ == "__main__":
    main()
