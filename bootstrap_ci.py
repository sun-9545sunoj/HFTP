"""
Moving-block bootstrap confidence intervals for test macro F1
(records/2026-11-20_qrd2027_paper_plan.md, "Bootstrap CI approach").

Input: per-window test predictions in reports/preds/*.npz, written by
`evaluate_sequential.py --save_preds` (see export_predictions.sh).

Neighbouring test windows share 99 of 100 input rows and overlapping label
horizons, so windows are resampled in contiguous blocks of `--block` windows
within each stock's test segment (moving-block bootstrap). All configurations
are evaluated on the SAME resampled windows, so differences are paired.

For a configuration with several seeds, the statistic is the macro F1 averaged
over its seeds. The intervals cover test-sample uncertainty only; seed spread
is reported separately (± std across seeds).

Usage:
    .venv/bin/python bootstrap_ci.py [--k 20] [--block 1000] [--B 2000] [--out reports/bootstrap_ci.md]
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

# Pooled configurations: name -> configuration keys whose seeds are pooled.
POOLS = {
    "patch_transformer-pt (3 pretrain seeds)": ["-pt", "-pt-ps1", "-pt-ps2"],
    "patch_transformer-pt-f0.05 (3 pretrain seeds)": ["-pt-f0.05", "-pt-f0.05-ps1", "-pt-f0.05-ps2"],
    "patch_transformer-pt-frz (3 pretrain seeds)": ["-pt-frz", "-pt-frz-ps1", "-pt-frz-ps2"],
}
PATCH = "patch_transformer-k{k}-AAPLAMZNGOOG"

# Paired comparisons (A, B): report F1(A) - F1(B).
def comparisons(k: int):
    p = PATCH.format(k=k)
    return [
        ("Pretrained vs scratch, 100% labels (pretrain seed 0)", f"{p}-pt", p),
        ("Pretrained (3 pretrain seeds) vs scratch, 100%", "patch_transformer-pt (3 pretrain seeds)", p),
        ("Pretrained vs scratch, 25% labels", f"{p}-pt-f0.25", f"{p}-f0.25"),
        ("Pretrained vs scratch, 5% labels", f"{p}-pt-f0.05", f"{p}-f0.05"),
        ("Pretrained vs scratch, 1% labels", f"{p}-pt-f0.01", f"{p}-f0.01"),
        ("Pretrained 5% (3 pretrain seeds) vs scratch 100%", "patch_transformer-pt-f0.05 (3 pretrain seeds)", p),
        ("Linear probe (3 pretrain seeds) vs scratch, 100%", "patch_transformer-pt-frz (3 pretrain seeds)", p),
        ("Pretrained on 3 stocks vs scratch, 100% (RQ5)", f"{p}-pt-pt3", p),
        ("Pretrained on 3 stocks vs 5 stocks, 100% (RQ5)", f"{p}-pt-pt3", f"{p}-pt"),
        ("Pretrained on 3 stocks vs 5 stocks, 5% (RQ5)", f"{p}-pt-f0.05-pt3", f"{p}-pt-f0.05"),
        ("Transformer vs DeepLOB", f"transformer-k{k}-AAPLAMZNGOOG", f"deeplob-k{k}-AAPLAMZNGOOG"),
        ("Transformer vs TransLOB", f"transformer-k{k}-AAPLAMZNGOOG", f"translob-k{k}-AAPLAMZNGOOG"),
        ("Patch Transformer (scratch) vs DeepLOB", p, f"deeplob-k{k}-AAPLAMZNGOOG"),
        ("Pretrained (3 pretrain seeds) vs Transformer", "patch_transformer-pt (3 pretrain seeds)",
         f"transformer-k{k}-AAPLAMZNGOOG"),
        ("Last-token (3 seeds) vs mean pooling (1 seed), Transformer", f"transformer-k{k}-AAPLAMZNGOOG",
         f"transformer-k{k}-AAPLAMZNGOOG-mean"),
    ]


def config_key(stem: str) -> str:
    key = re.sub(r"-best-.*$", "", stem)
    return re.sub(r"-s\d+$", "", key).removeprefix("enhanced-parquet-")


def seed_of(stem: str) -> int:
    m = re.search(r"-s(\d+)-best-", stem)
    return int(m.group(1)) if m else 0  # unseeded first runs count as seed 0


def macro_f1(counts: np.ndarray) -> np.ndarray:
    """counts (..., 9) confusion cells (row = true) -> macro F1 (...)."""
    cm = counts.reshape(*counts.shape[:-1], 3, 3).astype(np.float64)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    prec = tp / np.maximum(cm.sum(axis=-2), 1)
    rec = tp / np.maximum(cm.sum(axis=-1), 1)
    return (2 * prec * rec / np.maximum(prec + rec, 1e-12)).mean(axis=-1)


def load(pred_dir: Path, k_filter: str):
    runs = defaultdict(dict)  # config -> seed -> arrays
    ref = None
    for f in sorted(pred_dir.glob("*-test.npz")):
        stem = f.name.removesuffix("-test.npz")
        if f"-k{k_filter}-" not in stem:
            continue
        d = np.load(f)
        if ref is None:
            ref = d
        elif not (np.array_equal(d["end"], ref["end"]) and np.array_equal(d["y_true"], ref["y_true"])):
            raise ValueError(f"{f.name}: test windows/labels differ from {pred_dir}/first file")
        cfg, sd = config_key(stem), seed_of(stem)
        if sd in runs[cfg]:
            raise ValueError(f"Two prediction files for {cfg} seed {sd} (latest: {f.name}); remove the stale one.")
        runs[cfg][sd] = d["y_pred"].astype(np.int64)
    if ref is None:
        raise SystemExit(f"No predictions for k={k_filter} in {pred_dir}")
    return runs, ref["y_true"].astype(np.int64), ref["stock"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="reports/preds")
    ap.add_argument("--k", default="20")
    ap.add_argument("--block", type=int, default=1000)
    ap.add_argument("--sensitivity", default="200,5000", help="Extra block lengths for the comparison table.")
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="reports/bootstrap_ci.md")
    args = ap.parse_args()

    runs, y_true, stock = load(Path(args.preds), args.k)
    for name, suffixes in POOLS.items():
        members = [PATCH.format(k=args.k) + s for s in suffixes]
        if all(m in runs for m in members):
            runs[name] = {(i, s): p for i, m in enumerate(members) for s, p in runs[m].items()}

    stocks = list(dict.fromkeys(stock))
    seg = {s: np.flatnonzero(stock == s) for s in stocks}
    for s, idx in seg.items():  # each stock's windows must be one contiguous run
        assert np.array_equal(idx, np.arange(idx[0], idx[0] + len(idx))), s

    # Cumulative confusion counts per run: cum[i] = counts over windows [0, i)
    cums = {cfg: {sd: np.vstack([np.zeros(9, np.int64), np.cumsum(np.eye(9, dtype=np.int64)[3 * y_true + p], 0)])
                  for sd, p in seeds.items()} for cfg, seeds in runs.items()}

    def draw_starts(block: int, rng):
        """Block start indices (B, n_blocks) covering each stock's segment once on average."""
        parts = []
        for s in stocks:
            idx = seg[s]
            n_blocks = max(1, round(len(idx) / block))
            parts.append(idx[0] + rng.integers(0, len(idx) - block + 1, size=(args.B, n_blocks)))
        return np.concatenate(parts, axis=1)

    def boot_f1(cfg: str, starts: np.ndarray, block: int) -> np.ndarray:
        """(B,) macro F1 averaged over seeds on each resample."""
        return np.mean([macro_f1((c[starts + block] - c[starts]).sum(axis=1)) for c in cums[cfg].values()], axis=0)

    def point(cfg: str) -> tuple[float, float]:
        f1s = [macro_f1(c[-1]) for c in cums[cfg].values()]
        return float(np.mean(f1s)), float(np.std(f1s, ddof=1)) if len(f1s) > 1 else float("nan")

    rng = np.random.default_rng(args.seed)
    starts = draw_starts(args.block, rng)
    lines = [
        f"# Bootstrap confidence intervals (test macro F1, k={args.k})",
        "",
        f"*Generated by `bootstrap_ci.py`: moving-block bootstrap, block = {args.block} windows within each stock's "
        f"test segment, B = {args.B}, 95% percentile intervals. Seeds of a configuration are averaged on each "
        "resample; CIs cover test-sample uncertainty only (seed spread = ± std).*",
        "",
        "## Configurations",
        "",
        "| Configuration | Seeds | Test F1 | ± std (seeds) | 95% CI |",
        "|---|---|---|---|---|",
    ]
    boots, summary = {}, {"block": args.block, "B": args.B, "configs": {}, "comparisons": []}
    for cfg in sorted(runs, key=lambda c: -point(c)[0]):
        boots[cfg] = boot_f1(cfg, starts, args.block)
        m, sd = point(cfg)
        lo, hi = np.percentile(boots[cfg], [2.5, 97.5])
        summary["configs"][cfg] = {"n": len(runs[cfg]), "f1": m, "std": None if np.isnan(sd) else sd,
                                   "lo": float(lo), "hi": float(hi)}
        sd_txt = "–" if np.isnan(sd) else f"{sd:.3f}"
        lines.append(f"| {cfg} | {len(runs[cfg])} | {m:.3f} | {sd_txt} | [{lo:.3f}, {hi:.3f}] |")

    blocks = [args.block] + [int(b) for b in args.sensitivity.split(",") if b]
    hdr = " | ".join(f"95% CI (block {b})" for b in blocks)
    lines += ["", "## Paired differences (A − B)", "",
              f"| Comparison | Δ F1 | {hdr} | P(Δ ≤ 0) |", "|---|---|" + "---|" * len(blocks) + "---|"]
    extra_starts = {b: draw_starts(b, np.random.default_rng(args.seed + b)) for b in blocks[1:]}
    for label, a, b in comparisons(int(args.k)):
        if a not in runs or b not in runs:
            lines.append(f"| {label} | *(missing: {a if a not in runs else b})* |" + " |" * (len(blocks) + 1))
            continue
        delta = point(a)[0] - point(b)[0]
        cis, p_le0, ci_main = [], None, None
        for blk in blocks:
            st = starts if blk == args.block else extra_starts[blk]
            d = boot_f1(a, st, blk) - boot_f1(b, st, blk)
            lo, hi = np.percentile(d, [2.5, 97.5])
            cis.append(f"[{lo:+.3f}, {hi:+.3f}]")
            if p_le0 is None:
                p_le0, ci_main = float((d <= 0).mean()), (float(lo), float(hi))
        lines.append(f"| {label} | {delta:+.3f} | " + " | ".join(cis) + f" | {'< 0.001' if p_le0 == 0 else f'{p_le0:.3f}'} |")

        summary["comparisons"].append({"label": label, "a": a, "b": b, "delta": delta,
                                       "lo": ci_main[0], "hi": ci_main[1], "p_le0": p_le0})

    Path(args.out).with_suffix(".json").write_text(json.dumps(summary, indent=1))
    text = "\n".join(lines) + "\n"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
