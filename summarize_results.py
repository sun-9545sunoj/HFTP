"""
Aggregate reports/results.jsonl into mean ± std test macro F1 per configuration.

A configuration is the checkpoint name with the seed and epoch/score suffix
removed, so seeds of the same run are grouped (unseeded runs count as one seed).

Usage:
    .venv/bin/python summarize_results.py [--filter patch_transformer] [--k 20]
"""

import argparse
import json
import re
from collections import defaultdict

import numpy as np


def config_key(rec: dict) -> str:
    ckpt = rec.get("checkpoint")
    if not ckpt:
        return rec["model"]  # baselines
    key = re.sub(r"-best-.*$", "", ckpt)
    return re.sub(r"-s\d+$", "", key).removeprefix("enhanced-parquet-")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", default="reports/results.jsonl")
    parser.add_argument("--filter", default=None, help="Substring the configuration must contain.")
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--split", default="test")
    parser.add_argument("--show_val", action="store_true",
                        help="Add the best validation macro F1 (parsed from the checkpoint name) and the val-test gap.")
    args = parser.parse_args()

    groups = defaultdict(list)
    with open(args.path) as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("split") != args.split or rec.get("k") != args.k:
                continue
            key = config_key(rec)
            if args.filter and args.filter not in key:
                continue
            groups[key].append(rec)

    stocks = sorted({s for recs in groups.values() for r in recs for s in r.get("per_stock", {})})
    fmt = lambda v: f"{np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}" if len(v) > 1 else f"{v[0]:.3f}"
    val_hdr = "Val (best) | Gap | " if args.show_val else ""
    print(f"| Configuration | n | {val_hdr}Overall | " + " | ".join(stocks) + " |")
    print("|---|---|---|" + "---|" * (len(stocks) + (2 if args.show_val else 0)))
    for key, recs in sorted(groups.items(), key=lambda kv: -np.mean([r["overall"]["f1_macro"] for r in kv[1]])):
        overall = [r["overall"]["f1_macro"] for r in recs]
        per = [fmt([r["per_stock"][s]["f1_macro"] for r in recs if s in r.get("per_stock", {})] or [np.nan])
               for s in stocks]
        val_cols = ""
        if args.show_val:
            vals = [float(m.group(1)) for r in recs
                    if (m := re.search(r"val_f1_macro=([0-9.]+?)\.ckpt", r.get("checkpoint") or ""))]
            val_cols = (f"{fmt(vals)} | {np.mean(vals) - np.mean(overall):+.3f} | " if len(vals) == len(recs)
                        else "– | – | ")
        print(f"| {key} | {len(recs)} | {val_cols}{fmt(overall)} | " + " | ".join(per) + " |")


if __name__ == "__main__":
    main()
