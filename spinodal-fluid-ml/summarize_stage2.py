#!/usr/bin/env python3
"""Tables and the AUC-vs-f figure of the stage-2 gate runs (JSON files written by ``run_stage2.py gate``).

  python summarize_stage2.py runs/stage2 --out figures/stage2_gate     # writes <out>.png and <out>.md
  python summarize_stage2.py runs/stage2 --bench                       # s/epoch, parameters, peak memory per variant

Per variant and f the AUC is the mean over test folds of the per-fold AUCs (each fold scored by its own model), averaged over seeds fold by fold;
the error bar is the standard error of the mean over folds. The pair-count GBDT of the same runs is the reference (the first run found for a
sigma; GBDT results of different variants are identical up to the seeds used, since they share rows and folds).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np


def load(d):
    runs = []
    for p in sorted(Path(d).glob("*.json")):
        r = json.loads(p.read_text())
        if r.get("task") == "gate":
            r["_file"] = p.name
            runs.append(r)
    return runs


def curve(run, model):
    """{f: (mean over folds, SEM over folds, n_folds)} with per-fold AUCs averaged over seeds."""
    out = {}
    for f in map(str, run["f_grid"]):
        per = [s[model][f]["fold_auc"] for s in run["seeds"].values() if model in s and f in s[model]]
        if not per:
            continue
        v = np.mean(np.array(per), axis=0)
        out[float(f)] = (float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan"), len(v))
    return out


def gather(runs):
    """{(control, sigma): {label: curve}} with the GBDT reference as 'pair-count GBDT'."""
    G = {}
    for r in runs:
        key = (r["control"], r["sigma"])
        g = G.setdefault(key, {})
        label = r["variant"]
        if label in g:   # several runs with the same (control, sigma, variant): keep all, labelled by run name, and say so
            label = "%s [%s]" % (r["variant"], r.get("name", "run %d" % len(g)))
            print("warning: more than one run for control=%s sigma=%g variant=%s; listed separately as %r"
                  % (r["control"], r["sigma"], r["variant"], label), file=sys.stderr)
        g[label] = dict(curve=curve(r, "PET2"), run=r)
        if "count_pair_gbdt" in r["seeds"][next(iter(r["seeds"]))] and "pair-count GBDT" not in g:
            g["pair-count GBDT"] = dict(curve=curve(r, "count_pair_gbdt"), run=r)
    return G


def table(G):
    lines = []
    for (control, sigma), g in sorted(G.items()):
        fs = sorted({f for v in g.values() for f in v["curve"]})
        lines += ["", "### %s, sigma = %g GeV" % ("injected clump" if control == "signal" else "SHUFFLED LABELS (negative control)", sigma), "",
                  "| model | params | s/epoch | " + " | ".join("f=%g" % f for f in fs) + " | gate |", "|---|---|---|" + "---|" * (len(fs) + 1)]
        ref = g.get("pair-count GBDT", {}).get("curve", {}).get(0.05)
        for name, v in sorted(g.items(), key=lambda kv: (kv[0] != "pair-count GBDT", kv[0])):
            r = v["run"]
            cells = ["%.3f ± %.3f" % v["curve"][f][:2] if f in v["curve"] else "" for f in fs]
            gate = ""
            if name != "pair-count GBDT" and control == "signal" and sigma == 0.05 and ref and 0.05 in v["curve"]:
                gate = "PASS" if v["curve"][0.05][0] >= ref[0] - 0.03 else "fail"
            info = ("%d | %.1f" % (r["params"], r["epoch_seconds"])) if name != "pair-count GBDT" else " | "
            lines.append("| %s | %s | %s | %s |" % (name, info, " | ".join(cells), gate))
        n = next(iter(g.values()))["run"]
        lines.append("")
        lines.append("rows = %d Maxwell samples from %d initial states, %d test folds x seeds %s; gate: variant AUC(f=0.05) >= GBDT AUC - 0.03 at sigma = 0.05."
                     % (n["n_rows"], n["n_states"], len(n["seeds"][next(iter(n["seeds"]))]["PET2"][str(n["f_grid"][0])]["fold_auc"]), list(n["seeds"])))
    return "\n".join(lines)


def figure(G, path, title=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sig = sorted(k for k in G if k[0] == "signal")
    fig, axes = plt.subplots(1, max(1, len(sig)), figsize=(5.2 * max(1, len(sig)) + 1.5, 4.4), squeeze=False, sharey=True)
    names = sorted({n for k in sig for n in G[k]} - {"pair-count GBDT"})
    colors = dict(zip(names, plt.cm.tab10(np.arange(len(names)) % 10)))
    for ax, key in zip(axes[0], sig):
        for name, v in sorted(G[key].items()):
            fs = sorted(v["curve"])
            m = [v["curve"][f][0] for f in fs]
            e = [v["curve"][f][1] for f in fs]
            if name == "pair-count GBDT":
                ax.errorbar(fs, m, yerr=e, color="k", ls="--", marker="s", ms=4, capsize=2, label=name)
            else:
                ax.errorbar(fs, m, yerr=e, color=colors[name], marker="o", ms=4, capsize=2, label=name)
        ref = G[key].get("pair-count GBDT", {}).get("curve", {}).get(0.05)
        if ref and key[1] == 0.05:
            ax.axhline(ref[0] - 0.03, color="gray", lw=0.8, ls=":")
            ax.annotate("gate: GBDT(0.05) - 0.03", (0.0105, ref[0] - 0.03), fontsize=7, color="gray", va="top")
        ax.axhline(0.5, color="gray", lw=0.5)
        ax.set_xscale("log")
        ax.set_xlabel("fraction f of protons moved into the clump")
        ax.set_title("clump sigma = %g GeV" % key[1])
    axes[0][0].set_ylabel("AUC (mean of per-fold AUCs)")
    axes[0][-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8, frameon=False)
    if title:
        fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def bench(runs):
    rows = ["| run | variant | device | batch | amp | params | s/epoch | peak GPU MB | mean cloud |", "|---|---|---|---|---|---|---|---|---|"]
    for r in runs:
        rows.append("| %s | %s | %s | %d | %s | %d | %.1f | %s | %.0f |" % (r["_file"][:-5], r["variant"], r["device"], r["batch"], r["amp"], r["params"],
                    r["epoch_seconds"], "-" if r["peak_gpu_mb"] is None else "%.0f" % r["peak_gpu_mb"], r["mean_cloud"]))
    return "\n".join(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs")
    p.add_argument("--out", default=None, help="output stem (writes .png and .md)")
    p.add_argument("--bench", action="store_true")
    p.add_argument("--title", default=None)
    a = p.parse_args()
    runs = load(a.runs)
    if not runs:
        raise SystemExit("no gate JSON files in %s" % a.runs)
    if a.bench:
        print(bench(runs))
        return
    G = gather(runs)
    md = table(G)
    print(md)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out + ".md").write_text(md + "\n")
        figure(G, a.out + ".png", a.title)
        print("wrote", a.out + ".png", a.out + ".md")


if __name__ == "__main__":
    main()
