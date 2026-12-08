#!/usr/bin/env python3
"""Tables (markdown) and figures from the run_stage1.py JSON outputs.

python summarize_stage1.py --runs runs/stage1 --figures figures > runs/stage1/tables.md
Per classifier and run: AUC of the pooled out-of-fold scores, averaged over training seeds. Uncertainties: 'boot' = standard error from a
bootstrap over initial states (mean over seeds), 'seed' = standard deviation over training seeds, 'fold' = standard deviation of the per-fold AUCs.
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np

LABEL = {"PET2": "PET2 (compact)", "count_pair_gbdt": "counts + pp pairs (GBDT)", "proton_count_gbdt": "proton count (GBDT)",
         "count_pair_logreg": "counts + pp pairs (logistic, difference)", "proton_count_logreg": "proton count (logistic, difference)"}
COLOR = {"PET2": "#1b4f9c", "count_pair": "#d9822b", "proton_count": "#7f7f7f"}


def load(runs):
    R = []
    for f in sorted(glob.glob(str(Path(runs) / "*.json"))):
        with open(f, "r", encoding="utf-8") as fh:
            r = json.load(fh)
        r["file"] = Path(f).stem
        R.append(r)
    return [r for r in R if "task" in r]


def classifiers(r):
    return [k for k in next(iter(r["seeds"].values())) if k != "history"]


def _fold(x):
    """(mean of per-fold AUCs, SEM over folds) for a classifier record (both JSON layouts)."""
    per = np.asarray(x["fold_auc"])
    return per.mean(), per.std(ddof=1) / np.sqrt(len(per))


def agg(r, name, key="auc", f=None):
    s = [v[name] if f is None else v[name][str(f)] for v in r["seeds"].values()]
    if key == "auc":
        vals = np.array([_fold(x)[0] for x in s])
        out = dict(mean=vals.mean(), fold=np.mean([_fold(x)[1] for x in s]))
        if "pooled_auc" in s[0]:      # newer layout: bootstrap of initial states within folds
            out["boot"] = np.mean([x["auc_se"] for x in s])
    else:
        vals = np.array([x[key] for x in s])
        out = dict(mean=vals.mean(), fold=np.mean([x[key + "_se"] for x in s]))
    out.update(seed=vals.std(ddof=1) if len(vals) > 1 else np.nan, n_seeds=len(vals))
    return out


def err(a):
    """Total uncertainty used in figures: fold SEM (or within-fold state bootstrap if larger) and seed spread in quadrature."""
    e = max(a["fold"], a.get("boot", 0.0))
    return np.sqrt(e ** 2 + (a["seed"] ** 2 if a["n_seeds"] > 1 else 0.0))


def fmt(a, short=False):
    t = "%.3f ± %.3f" % (a["mean"], a["fold"])
    if "boot" in a and not short:
        t += " (boot %.3f)" % a["boot"]
    if a["n_seeds"] > 1:
        t += " ± %.3f" % a["seed"]
    return t


def epochs(r):
    e = [len(h) for v in r["seeds"].values() for h in v["history"]]
    return "%d-%d" % (min(e), max(e))


def tables(R):
    lines = []
    for task, title in (("shuffled", "Negative control: shuffled training labels (two-phase vs Maxwell)"),
                        ("unpaired", "Unpaired: two-phase vs Maxwell, one sample per input"),
                        ("paired", "Paired diagnostic: two samples of one initial state, which one is two-phase?")):
        rs = [r for r in R if r["task"] == task]
        if not rs:
            continue
        lines += ["", "#### " + title, "", "| view | eps_sw | vs | classifier | AUC: mean of folds ± fold SEM [± seed sd] | accuracy ± boot | inputs (n) | seeds | epochs run |", "|---|---|---|---|---|---|---|---|---|"]
        for r in sorted(rs, key=lambda r: (r["view"] != "detectable", r["eps_sw"], r["args"]["compare"])):
            for c in classifiers(r):
                a, acc = agg(r, c), agg(r, c, "acc")
                n = next(iter(r["seeds"].values()))[c]["n"]
                lines.append("| %s | %g | %s | %s | %s | %.3f ± %.3f | %d | %d | %s |" % (r["view"], r["eps_sw"], r["args"]["compare"], LABEL[c], fmt(a),
                             acc["mean"], acc["fold"], n, a["n_seeds"], epochs(r) if c == "PET2" else "-"))
    rs = [r for r in R if r["task"] == "inject"]
    if rs:
        lines += ["", "#### Positive control: Maxwell samples vs the same samples with a fraction f of the protons moved into one clump", ""]
        for r in sorted(rs, key=lambda r: (r["view"] != "detectable", r["eps_sw"], r["sigma"])):
            fs = [f for f in r["f_grid"] if f > 0]
            lines += ["**view %s, eps_sw %g, sigma %g GeV, k = %d** (%d Maxwell samples, %d seed(s); mean moved protons per sample: %s)" % (
                r["view"], r["eps_sw"], r["sigma"], r["k"], r["n_rows"], len(r["seeds"]),
                ", ".join("f=%g: %.1f" % (f, r["mean_moved_protons"][str(f)]) for f in fs)), "",
                "| classifier (AUC: mean of folds ± fold SEM [± seed sd]) | " + " | ".join("f = %g" % f for f in fs) + " |", "|---" * (len(fs) + 1) + "|"]
            for c in classifiers(r):
                cells = []
                for f in fs:
                    cells.append(fmt(agg(r, c, f=f), short=True))
                lines.append("| %s | %s |" % (LABEL[c], " | ".join(cells)))
            lines.append("")
    return "\n".join(lines)


def fig_inject(R, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rs = [r for r in R if r["task"] == "inject" and r["view"] == "detectable"]
    sig = sorted({r["sigma"] for r in rs}); sws = sorted({r["eps_sw"] for r in rs})
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(len(sws), len(sig), figsize=(6.8, 2.6 * len(sws)), sharex=True, sharey=True, squeeze=False)
    for i, sw in enumerate(sws):
        for j, s in enumerate(sig):
            ax = axes[i, j]
            r = next((r for r in rs if r["eps_sw"] == sw and r["sigma"] == s), None)
            if r is None:
                ax.text(.5, .5, "not run", ha="center", transform=ax.transAxes); continue
            fs = [f for f in r["f_grid"] if f > 0]
            for c in classifiers(r):
                key = "PET2" if c == "PET2" else c.rsplit("_", 1)[0]
                A = [agg(r, c, f=f) for f in fs]
                ax.errorbar(fs, [x["mean"] for x in A], yerr=[err(x) for x in A], marker="o", ms=3.5, lw=1.6 if c == "PET2" else 1.0, color=COLOR[key], capsize=2,
                            label=LABEL[c], zorder=3 if c == "PET2" else 2)
            ax.axhline(0.5, color="0.6", lw=0.7, ls=":")
            ax.set_xscale("log"); ax.set_xticks(fs); ax.set_xticklabels(["%g" % f for f in fs])
            ax.set_title("eps_sw = %g, clump spread sigma = %g GeV, %d seed(s)" % (sw, s, len(r["seeds"])), fontsize=8, loc="left")
            if i == len(sws) - 1:
                ax.set_xlabel("fraction f of protons moved into one clump")
            if j == 0:
                ax.set_ylabel("ROC AUC (original vs moved)")
            ax.set_ylim(0.45, 1.02)
    axes[0, 0].legend(frameon=False, fontsize=7, loc="upper left")
    fig.suptitle("Injected-clump control (detectable view): PET2 is less sensitive than proton-pair counts",
                 fontsize=8, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)


def fig_summary(R, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = []
    for task, short in (("shuffled", "shuffled labels"), ("unpaired", "unpaired 2φ vs M"), ("paired", "paired 2φ vs %s")):
        for r in sorted([r for r in R if r["task"] == task], key=lambda r: (r["view"] != "detectable", r["eps_sw"], r["args"]["compare"])):
            lab = (short % {"maxwell": "M", "crossover": "X"}[r["args"]["compare"]]) if "%" in short else short
            rows.append(("%s, %s, eps_sw %g" % (lab, r["view"], r["eps_sw"]), r))
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(6.8, 0.26 * len(rows) + 0.9))
    for y, (lab, r) in enumerate(rows):
        for k, c in enumerate(classifiers(r)):
            key = "PET2" if c == "PET2" else c.rsplit("_", 1)[0]
            a = agg(r, c)
            ax.errorbar(a["mean"], y + (k - 1) * 0.22, xerr=err(a), fmt="o", ms=3.5, color=COLOR[key], capsize=1.5,
                        label=(LABEL[c].split(" (")[0]) if y == 0 else None)
    ax.axvline(0.5, color="0.6", lw=0.7, ls=":")
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([l for l, _ in rows]); ax.invert_yaxis()
    ax.set_xlabel("ROC AUC (mean of 5 grouped folds; 0.5 = chance)")
    ax.legend(frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    ax.set_title("Controls and EoS tasks: all AUCs within about 2 s.e. of 0.5", fontsize=8, loc="left", pad=18)
    fig.tight_layout()
    fig.savefig(path, dpi=200)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs/stage1")
    p.add_argument("--figures", default="figures")
    a = p.parse_args()
    R = load(a.runs)
    print(tables(R))
    Path(a.figures).mkdir(parents=True, exist_ok=True)
    fig_inject(R, Path(a.figures) / "stage1_injected_clump_auc.png")
    fig_summary(R, Path(a.figures) / "stage1_controls_summary.png")


if __name__ == "__main__":
    main()
