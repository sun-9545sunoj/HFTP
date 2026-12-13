"""
Generate every table, figure and in-text number of the QRD 2027 paper from logged results.
Nothing in paper/ that reports a result may be typed by hand (plan: freeze numbers, D9).

Inputs:  reports/results.jsonl, reports/bootstrap_ci.json (bootstrap_ci.py),
         reports/label_noise.json (label_noise_analysis.py), checkpoints/ (parameter counts)
Outputs: paper/tables/*.tex, paper/figures/*.pdf, paper/numbers.tex

Usage: .venv/bin/python make_paper_assets.py
"""

import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

K = 20
STOCKS = ["AAPL", "AMZN", "GOOG"]
TAG = "AAPLAMZNGOOG"
PAPER = Path("paper")
TABLES, FIGS = PAPER / "tables", PAPER / "figures"

# Validated categorical palette (dataviz reference slots 1-3, light surface): scratch, fine-tune, probe
C_SCRATCH, C_FT, C_PROBE = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "pdf.fonttype": 42,
})


# ---------------------------------------------------------------- data loading
def config_key(ckpt: str) -> str:
    key = re.sub(r"-best-.*$", "", ckpt)
    return re.sub(r"-s\d+$", "", key).removeprefix("enhanced-parquet-")


def load_results(k: int = K):
    groups, baselines = defaultdict(list), {}
    for line in open("reports/results.jsonl"):
        r = json.loads(line)
        if r.get("split") != "test" or r.get("k") != k or r.get("stocks") != ",".join(STOCKS):
            continue
        if r.get("checkpoint"):
            groups[config_key(r["checkpoint"])].append(r)
        else:
            baselines[r["model"]] = r
    return groups, baselines


GROUPS, BASELINES = load_results()
GROUPS_K5, _ = load_results(5)
CI = json.load(open("reports/bootstrap_ci.json"))
NOISE = json.load(open("reports/label_noise.json"))


def pooled(*keys):
    return [r for k in keys for r in GROUPS.get(k, [])]


def f1s(recs, stock=None):
    return np.array([(r["per_stock"][stock] if stock else r["overall"])["f1_macro"] for r in recs])


def val_f1(rec) -> float:
    return float(re.search(r"val_f1_macro=([0-9.]+?)\.ckpt", rec["checkpoint"]).group(1))


def ms(v, digits=3) -> str:
    """mean ± std (std omitted for a single run)."""
    return f"{v.mean():.{digits}f}" if len(v) == 1 else f"{v.mean():.{digits}f} $\\pm$ {v.std(ddof=1):.{digits}f}"


def ci_txt(cfg) -> str:
    c = CI["configs"].get(cfg)
    return f"[{c['lo']:.3f}, {c['hi']:.3f}]" if c else "--"


def n_params(model_key: str) -> str:
    """Learnable parameters (excludes buffers such as BatchNorm statistics and fixed positional encodings)."""
    from src.models.lightning_module import DeepLOBModule
    ck = sorted(Path("checkpoints").glob(f"enhanced-parquet-{model_key}-s*-best-*.ckpt")) or \
        sorted(Path("checkpoints").glob(f"enhanced-parquet-{model_key}-best-*.ckpt"))
    model = DeepLOBModule.load_from_checkpoint(ck[0], map_location="cpu").model
    return f"{sum(p.numel() for p in model.parameters()) / 1000:.0f}K"


# ---------------------------------------------------------------- tables
def write(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    print(f"-> {path}")


def table_benchmark():
    p = f"patch_transformer-k{K}-{TAG}"
    rows = [
        ("Majority class", "--", [BASELINES["majority"]], None),
        ("Logistic regression (last tick)", "183", [BASELINES["logreg_last_tick"]], None),
        ("DeepLOB", n_params(f"deeplob-k{K}-{TAG}"), GROUPS[f"deeplob-k{K}-{TAG}"], f"deeplob-k{K}-{TAG}"),
        ("TransLOB", n_params(f"translob-k{K}-{TAG}"), GROUPS[f"translob-k{K}-{TAG}"], f"translob-k{K}-{TAG}"),
        ("Transformer", n_params(f"transformer-k{K}-{TAG}"), GROUPS[f"transformer-k{K}-{TAG}"],
         f"transformer-k{K}-{TAG}"),
        ("Patch Transformer (scratch)", n_params(p), GROUPS[p], p),
        ("Patch Transformer (pretrained)$^\\dagger$", n_params(p), pooled(f"{p}-pt", f"{p}-pt-ps1", f"{p}-pt-ps2"),
         "patch_transformer-pt (3 pretrain seeds)"),
    ]
    out = ["\\begin{tabular}{lrcc" + "c" * len(STOCKS) + "}", "\\toprule",
           "Model & Params & Test macro-F1 & 95\\% CI & " + " & ".join(STOCKS) + " \\\\", "\\midrule"]
    for name, params, recs, cfg in rows:
        per = " & ".join(f"{f1s(recs, s).mean():.3f}" for s in STOCKS)
        out.append(f"{name} & {params} & {ms(f1s(recs))} & {ci_txt(cfg) if cfg else '--'} & {per} \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    write(TABLES / "benchmark.tex", "\n".join(out) + "\n")


def table_label_efficiency():
    p = f"patch_transformer-k{K}-{TAG}"
    fracs = [("1", "100\\%"), ("0.25", "25\\%"), ("0.05", "5\\%"), ("0.01", "1\\%")]
    sfx = lambda f: "" if f == "1" else f"-f{f}"
    out = ["\\begin{tabular}{lccc}", "\\toprule",
           "Labelled windows & Scratch & Pretrained + fine-tune & Linear probe \\\\", "\\midrule"]
    for f, lab in fracs:
        sc = GROUPS[p + sfx(f)]
        ft = GROUPS[f"{p}-pt{sfx(f)}"]
        pr = GROUPS[f"{p}-pt-frz{sfx(f)}"]
        out.append(f"{lab} & {ms(f1s(sc))} & \\textbf{{{ms(f1s(ft))}}} & {ms(f1s(pr))} \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    write(TABLES / "label_efficiency.tex", "\n".join(out) + "\n")


def leak_rows():
    models = [("DeepLOB", "deeplob", ""), ("Transformer (last token)", "transformer", ""),
              ("Transformer (mean pooling)", "transformer", "-mean"), ("Patch Transformer", "patch_transformer", "")]
    protos = [("L0", ""), ("L1", "-leakshuf"), ("L2", "-leakrws")]
    rows = []
    for name, m, pool in models:
        cells = {}
        for pname, ltag in protos:
            recs = GROUPS.get(f"{m}-k{K}-{TAG}{ltag}{pool}", [])
            cells[pname] = (np.array([val_f1(r) for r in recs]), f1s(recs)) if recs else None
        rows.append((name, cells))
    return rows, [p for p, _ in protos]


def table_leakage():
    rows, protos = leak_rows()
    out = ["\\begin{tabular}{l" + "cc" * len(protos) + "}", "\\toprule",
           " & \\multicolumn{2}{c}{L0: leak-free} & \\multicolumn{2}{c}{L1: shuffled rows} & "
           "\\multicolumn{2}{c}{L2: random window split} \\\\",
           "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}",
           "Model & Val & Test & Val & Test & Val & Test \\\\", "\\midrule"]
    for name, cells in rows:
        parts = []
        for p in protos:
            c = cells[p]
            parts += [f"{c[0].mean():.3f}", f"{c[1].mean():.3f}"] if c else ["--", "--"]
        out.append(f"{name} & " + " & ".join(parts) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    write(TABLES / "leakage.tex", "\n".join(out) + "\n")


def table_noise():
    out = ["\\begin{tabular}{lrrrrc}", "\\toprule",
           "Stock & $k$ & True no-move & Noise labelled UP/DOWN & Labels changed & True D/S/U (\\%) \\\\", "\\midrule"]
    for r in NOISE:
        d = "/".join(f"{100 * x:.0f}" for x in r["dist_new"])
        out.append(f"{r['stock']} & {r['k']} & {100 * r['true_zero']:.1f}\\% & "
                   f"{100 * r['zero_labelled_updown_old']:.1f}\\% & {100 * r['labels_changed']:.1f}\\% & {d} \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    write(TABLES / "label_noise.tex", "\n".join(out) + "\n")


def table_comparisons():
    out = ["\\begin{tabular}{lrcc}", "\\toprule",
           "Comparison (A $-$ B) & $\\Delta$ F1 & 95\\% CI & $P(\\Delta \\le 0)$ \\\\", "\\midrule"]
    for c in CI["comparisons"]:
        p = "$<$0.001" if c["p_le0"] == 0 else f"{c['p_le0']:.3f}"
        out.append(f"{c['label']} & {c['delta']:+.3f} & [{c['lo']:+.3f}, {c['hi']:+.3f}] & {p} \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    write(TABLES / "comparisons.tex", "\n".join(out) + "\n")


# ---------------------------------------------------------------- figures
def fig_label_efficiency():
    p = f"patch_transformer-k{K}-{TAG}"
    fr = [1, 0.25, 0.05, 0.01]
    sfx = lambda f: "" if f == 1 else f"-f{f:g}"
    series = [("Scratch", "", C_SCRATCH, "o", "-"), ("Pretrained + fine-tune", "-pt", C_FT, "s", "-"),
              ("Linear probe", "-pt-frz", C_PROBE, "^", "--")]
    fig, ax = plt.subplots(figsize=(3.6, 2.5))
    for name, tag, col, mk, ls in series:
        cfgs = [f"{p}{tag}{sfx(f)}" for f in fr]
        m = np.array([f1s(GROUPS[c]).mean() for c in cfgs])
        lo = np.array([CI["configs"][c]["lo"] for c in cfgs])
        hi = np.array([CI["configs"][c]["hi"] for c in cfgs])
        x = np.array(fr) * 100
        ax.fill_between(x, lo, hi, color=col, alpha=0.12, linewidth=0)
        ax.plot(x, m, color=col, marker=mk, markersize=4.5, linewidth=1.6, linestyle=ls,
                markeredgecolor="white", markeredgewidth=0.8)
        ax.annotate(name, (x[0], m[0]), xytext=(4, 0), textcoords="offset points", va="center",
                    fontsize=7.5, color=INK)
    lr = BASELINES["logreg_last_tick"]["overall"]["f1_macro"]
    ax.axhline(lr, color=INK2, linewidth=0.8, linestyle=":")
    ax.annotate("Logistic regression", (100, lr), xytext=(4, -6), textcoords="offset points", fontsize=7,
                color=INK2)
    ax.set_xscale("log")
    ax.set_xticks([1, 5, 25, 100], ["1%", "5%", "25%", "100%"])
    ax.set_xlim(0.8, 1500)
    ax.spines["bottom"].set_bounds(1, 100)
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("Labelled training windows")
    ax.set_ylabel("Test macro-F1")
    fig.tight_layout()
    fig.savefig(FIGS / "label_efficiency.pdf")
    plt.close(fig)
    print(f"-> {FIGS / 'label_efficiency.pdf'}")


def fig_leakage():
    rows, protos = leak_rows()
    names = {"L0": "L0 leak-free", "L1": "L1 shuffled rows", "L2": "L2 random split"}
    fig, axes = plt.subplots(1, len(protos), figsize=(6.8, 2.3), sharey=True)
    for ax, proto in zip(axes, protos):
        for i, (name, cells) in enumerate(rows):
            c = cells[proto]
            if not c:
                continue
            v, t = c[0].mean(), c[1].mean()
            ax.plot([v, t], [i, i], color=GRID, linewidth=2.5, solid_capstyle="round", zorder=1)
            ax.scatter([t], [i], s=34, color=C_SCRATCH, zorder=3, edgecolor="white", linewidth=0.8,
                       label="Test (leak-free)" if i == 0 else None)
            ax.scatter([v], [i], s=34, facecolor="white", edgecolor=C_FT, linewidth=1.4, zorder=3,
                       label="Validation" if i == 0 else None)
        ax.set_title(names[proto], fontsize=8.5, color=INK)
        ax.set_xlim(0.37, 0.59)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Macro-F1")
    axes[0].set_yticks(range(len(rows)), [r[0] for r in rows])
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, fontsize=7.5, handletextpad=0.3,
               bbox_to_anchor=(0.6, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(FIGS / "leakage.pdf")
    plt.close(fig)
    print(f"-> {FIGS / 'leakage.pdf'}")


# ---------------------------------------------------------------- in-text numbers
def numbers():
    p = f"patch_transformer-k{K}-{TAG}"
    comp = {c["label"]: c for c in CI["comparisons"]}
    pt9 = pooled(f"{p}-pt", f"{p}-pt-ps1", f"{p}-pt-ps2")
    ft5 = pooled(f"{p}-pt-f0.05", f"{p}-pt-f0.05-ps1", f"{p}-pt-f0.05-ps2")
    rows, _ = leak_rows()
    l2_gaps = [c["L2"][0].mean() - c["L2"][1].mean() for _, c in rows if c["L2"]]
    l1_gaps = [c["L1"][0].mean() - c["L1"][1].mean() for _, c in rows if c["L1"]]
    small5 = [r for r in NOISE if r["k"] == 5 and r["stock"] in STOCKS]
    large5 = [r for r in NOISE if r["k"] == 5 and r["stock"] not in STOCKS]
    k5 = lambda key: f1s(GROUPS_K5[key]).mean() if key in GROUPS_K5 else float("nan")
    c = lambda label: comp[label]
    vals = {
        "LogRegFone": BASELINES["logreg_last_tick"]["overall"]["f1_macro"],
        "DeepLOBFone": f1s(GROUPS[f"deeplob-k{K}-{TAG}"]).mean(),
        "TransLOBFone": f1s(GROUPS[f"translob-k{K}-{TAG}"]).mean(),
        "TransformerFone": f1s(GROUPS[f"transformer-k{K}-{TAG}"]).mean(),
        "PatchScratchFone": f1s(GROUPS[p]).mean(),
        "PatchPTFone": f1s(pt9).mean(), "PatchPTStd": f1s(pt9).std(ddof=1), "PatchPTMin": f1s(pt9).min(),
        "PatchPTFiveFone": f1s(ft5).mean(),
        "ProbeFone": f1s(pooled(f"{p}-pt-frz", f"{p}-pt-frz-ps1", f"{p}-pt-frz-ps2")).mean(),
        "PTThreeFone": f1s(GROUPS[f"{p}-pt-pt3"]).mean(),
        "PTThreeFiveFone": f1s(GROUPS[f"{p}-pt-f0.05-pt3"]).mean(),
        "PTThreeVsFive": c("Pretrained on 3 stocks vs 5 stocks, 100% (RQ5)")["delta"],
        "PTThreeVsFiveLo": c("Pretrained on 3 stocks vs 5 stocks, 100% (RQ5)")["lo"],
        "PTThreeVsFiveHi": c("Pretrained on 3 stocks vs 5 stocks, 100% (RQ5)")["hi"],
        "PTThreeGain": c("Pretrained on 3 stocks vs scratch, 100% (RQ5)")["delta"],
        "PTGain": c("Pretrained (3 pretrain seeds) vs scratch, 100%")["delta"],
        "PTGainLo": c("Pretrained (3 pretrain seeds) vs scratch, 100%")["lo"],
        "PTGainHi": c("Pretrained (3 pretrain seeds) vs scratch, 100%")["hi"],
        "FiveVsFullLo": c("Pretrained 5% (3 pretrain seeds) vs scratch 100%")["lo"],
        "FiveVsFullHi": c("Pretrained 5% (3 pretrain seeds) vs scratch 100%")["hi"],
        "TfVsDeepLOB": c("Transformer vs DeepLOB")["delta"],
        "TfVsDeepLOBLo": c("Transformer vs DeepLOB")["lo"], "TfVsDeepLOBHi": c("Transformer vs DeepLOB")["hi"],
        "LTwoGapMin": min(l2_gaps), "LTwoGapMax": max(l2_gaps),
        "LOneGapMax": max(l1_gaps),
        "LTwoDeepLOBVal": next(cl["L2"][0].mean() for n, cl in rows if n == "DeepLOB"),
        "NoiseSmallMin": 100 * min(r["labels_noise_updown_all"] for r in small5),
        "NoiseSmallMax": 100 * max(r["labels_noise_updown_all"] for r in small5),
        "NoiseLargeMin": 100 * min(r["labels_noise_updown_all"] for r in large5),
        "NoiseLargeMax": 100 * max(r["labels_noise_updown_all"] for r in large5),
        "KfiveClean": k5(f"deeplob-k5-{TAG}"), "KfiveNoisy": k5(f"deeplob-k5-{TAG}-noisy"),
        "CIBlock": CI["block"], "CIB": CI["B"],
        "NTestWindows": next(iter(GROUPS.values()))[0]["overall"]["n"],
    }
    SIGNED = {"PTGain", "PTGainLo", "PTGainHi", "FiveVsFullLo", "FiveVsFullHi", "TfVsDeepLOB",
              "TfVsDeepLOBLo", "TfVsDeepLOBHi", "LTwoGapMin", "LTwoGapMax", "LOneGapMax",
              "PTThreeVsFive", "PTThreeVsFiveLo", "PTThreeVsFiveHi", "PTThreeGain"}
    out = ["% Generated by make_paper_assets.py -- do not edit by hand."]
    for name, v in vals.items():
        if isinstance(v, (int, np.integer)) or (isinstance(v, float) and v.is_integer() and v > 100):
            txt = f"{int(v):,}".replace(",", "{,}")
        elif name.startswith("Noise"):
            txt = f"{v:.0f}"
        elif name in SIGNED:
            txt = f"{v:+.3f}"
        else:
            txt = f"{v:.3f}"
        out.append(f"\\newcommand{{\\num{name}}}{{{txt}}}")
    write(PAPER / "numbers.tex", "\n".join(out) + "\n")


if __name__ == "__main__":
    FIGS.mkdir(parents=True, exist_ok=True)
    table_benchmark()
    table_label_efficiency()
    table_leakage()
    table_noise()
    table_comparisons()
    fig_label_efficiency()
    fig_leakage()
    numbers()
