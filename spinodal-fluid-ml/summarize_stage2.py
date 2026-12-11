#!/usr/bin/env python3
"""Tables and the AUC-vs-f figure of the stage-2 gate runs (JSON files written by ``run_stage2.py gate``).

  python summarize_stage2.py runs/stage2 --out figures/stage2_gate     # writes <out>.png and <out>.md
  python summarize_stage2.py runs/stage2 --bench                       # s/epoch, parameters, peak memory per variant
  python summarize_stage2.py runs/stage2b --out figures/stage2b_physics   # physics runs: tables and three figures (auto-detected, or --task physics)

Per variant and f the AUC is the mean over test folds of the per-fold AUCs (each fold scored by its own model), averaged over seeds fold by fold;
the error bar is the standard error of the mean over folds. The pair-count GBDT of the same runs is the reference (the first run found for a
sigma; GBDT results of different variants are identical up to the seeds used, since they share rows and folds).
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np


def load(d):
    runs = []
    for p in sorted(Path(d).glob("*.json")):
        r = json.loads(p.read_text())
        if r.get("task") in ("gate", "physics"):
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
        if r.get("task") != "gate":
            continue
        key = (r["control"], r["sigma"])
        g = G.setdefault(key, {})
        label = r["variant"]
        if label in g:   # several runs with the same (control, sigma, variant): keep all, labelled by run name, and say so
            run_name = (r.get("args") or {}).get("name") or Path(r.get("_file", "")).stem or "run %d" % len(g)
            label = "%s [%s]" % (r["variant"], run_name)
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


def _is_baseline(label):
    return "GBDT" in label or "logreg" in label


def _baseline_style(label):
    """Distinct style per baseline kind (pair count / proton count / summary features), so every baseline curve can be told apart."""
    if label.startswith("pair-count"):
        return dict(color="k", ls="--", marker="s")
    if label.startswith("proton-count"):
        return dict(color="0.45", ls="-.", marker="^")
    return dict(color="tab:brown", ls=":", marker="D")


def union_legend(fig, axes):
    """One legend with the curves of EVERY panel (a curve drawn in one panel only is still listed; known bug of the first gate figure)."""
    handles = {}
    for ax in np.ravel(axes):
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    fig.legend(list(handles.values()), list(handles), loc="center left", bbox_to_anchor=(0.76, 0.5), fontsize=7.5, frameon=False)   # inside the canvas; callers reserve x > 0.75 with tight_layout(rect=...)
    return list(handles)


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
                ax.errorbar(fs, m, yerr=e, ms=4, capsize=2, label=name, **_baseline_style(name))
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
    union_legend(fig, axes)
    if title:
        fig.suptitle(title, fontsize=9)
    fig.tight_layout(rect=(0, 0, 0.75, 1))
    fig.savefig(path, dpi=150)
    return fig


# ------------------------------------------------------------------------------------------------ stage 2b: physics runs
def _fold_vals(run, model, getter):
    """per-fold values averaged over seeds -> (mean over folds, SEM over folds, n folds). ``getter(seed_model_dict)`` returns a per-fold list."""
    per = [getter(s[model]) for s in run["seeds"].values() if model in s]
    if not per:
        return float("nan"), float("nan"), 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        v = np.nanmean(np.array(per, float), axis=0)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return float("nan"), float("nan"), 0
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan"), len(v)


def phys_key(r):
    return (r["eos_a"] if r["control"] == "parity" else "%s vs %s" % (r["eos_a"], r["eos_b"]), r["eps_sw"], r["mode"])


def physics_gather(runs):
    """{(pair, eps_sw, mode): {'signal': {variant: run}, 'controls': [runs]}}; the baselines come from the first signal run of a key."""
    G = {}
    for r in runs:
        if r.get("task") != "physics":
            continue
        g = G.setdefault(phys_key(r), dict(signal={}, controls=[]))
        if r["control"] == "signal":
            label = r["variant"]
            if label in g["signal"]:
                label = "%s [%s]" % (label, r.get("name", "run"))
                print("warning: duplicate physics run for %s %s; listed as %r" % (phys_key(r), r["variant"], label), file=sys.stderr)
            g["signal"][label] = r
        else:
            g["controls"].append(r)
    return G


def _series(g, mode):
    """[(label, run, model)] for the PET2 variants and, once, the baselines of a key."""
    out = [(v, r, "PET2") for v, r in sorted(g["signal"].items())]
    if g["signal"]:
        r0 = next(iter(g["signal"].values()))
        for m in r0["models"][1:]:
            out.append((BASE_LABEL.get(m, m), r0, m))
    return out


BASE_LABEL = {"count_pair_gbdt": "pair-count GBDT", "proton_count_gbdt": "proton-count GBDT", "summary_gbdt": "summary GBDT (25 features)",
              "count_pair_logreg": "pair-count logreg (paired)", "proton_count_logreg": "proton-count logreg (paired)",
              "summary_logreg": "summary logreg (paired, 25 features)"}


def pm(t, d=3):
    return "n/a" if np.isnan(t[0]) else ("%." + str(d) + "f ± %." + str(d) + "f") % (t[0], t[1])


def physics_tables(G):
    L = []
    for mode in ("unpaired", "paired"):
        keys = sorted(k for k in G if k[2] == mode and G[k]["signal"])
        if not keys:
            continue
        labels = []
        for k in keys:
            for lab, _, _ in _series(G[k], mode):
                if lab not in labels:
                    labels.append(lab)
        L += ["", "### AUC, %s (mean of per-fold AUCs ± SEM over folds, per-fold values averaged over seeds)" % mode, "",
              "| EoS pair | eps_sw | " + " | ".join(labels) + " |", "|---|---|" + "---|" * len(labels)]
        for k in keys:
            d = {lab: pm(_fold_vals(r, m, lambda x: x["fold_auc"])) for lab, r, m in _series(G[k], mode)}
            r0 = next(iter(G[k]["signal"].values()))
            L.append("| %s | %g | %s |" % (k[0], k[1], " | ".join(d.get(l, "") for l in labels)))
        r0 = G[keys[0]]["signal"]
        r0 = next(iter(r0.values()))
        L += ["", "rows per run: %d samples, %d initial states; folds x seeds: 5 x %s; all models on the same rows and folds. A value of 0.5 is chance." %
              (r0["n_rows"], r0["n_states"], sorted(r0["seeds"]))]
    # controls
    ctl = [(k, r) for k, g in sorted(G.items()) for r in g["controls"]]
    if ctl:
        L += ["", "### Controls (label-null: AUC must be 0.5 on average over seeds; per-seed values are not expected to be 0.5 for an untrained-like network)", "",
              "| control | EoS / pair | eps_sw | mode | variant | AUC seed-mean ± fold SEM | per-seed AUC | pair-count GBDT/logreg |", "|---|---|---|---|---|---|---|---|"]
        for k, r in ctl:
            per_seed = ["%.3f" % s["PET2"]["auc"] for s in r["seeds"].values()]
            bm = r["models"][1]
            L.append("| %s | %s | %g | %s | %s | %s | %s | %s |" % (r["control"], k[0], k[1], k[2], r["variant"], pm(_fold_vals(r, "PET2", lambda x: x["fold_auc"])),
                                                                 ", ".join(per_seed), pm(_fold_vals(r, bm, lambda x: x["fold_auc"]))))
        L += ["", "`shuffled`: training/validation labels permuted. `parity`: one EoS (the fluid run and initial states are those of the other samples of the unit); label = parity "
              "of the sample index, so it tests the pipeline against the same-fluid resampling noise only, NOT run-to-run fluctuations of the fluid."]
    # accuracy vs N
    keys = sorted(k for k in G if k[2] == "unpaired" and G[k]["signal"])
    if keys:
        ns = sorted({int(n) for k in keys for r in G[k]["signal"].values() for n in next(iter(r["seeds"].values()))["PET2"]["nevents"]})
        L += ["", "### Combining N events of the same class from different initial states (sum of logits; independent events assumed; AUC ± SEM (balanced accuracy))", "",
              "| EoS pair | eps_sw | model | " + " | ".join("N=%d" % n for n in ns) + " |", "|---|---|---|" + "---|" * len(ns)]
        for k in keys:
            for lab, r, m in _series(G[k], "unpaired"):
                cells = []
                for n in ns:
                    a = _fold_vals(r, m, lambda x: x["nevents"][str(n)]["auc_folds"])
                    c = _fold_vals(r, m, lambda x: x["nevents"][str(n)]["acc_folds"])
                    cells.append("n/a" if np.isnan(a[0]) else "%.3f ± %.3f (acc %.3f)" % (a[0], a[1], c[0]))
                L.append("| %s | %g | %s | %s |" % (k[0], k[1], lab, " | ".join(cells)))
        L += ["", "N-event values are n/a where a test fold has fewer than N initial states. Tuples: %d random draws per class and test fold, one random sample per distinct state."
              % next(iter(G[keys[0]]["signal"].values()))["args"]["n_draws"]]
        # truth
        L += ["", "### Score vs fluid truth `truth_enh7` (evaluation only; never an input). Spearman within each class; AUC of the class-a samples in quantile bins of their truth "
              "against all class-b samples (and the reverse), mean ± SEM over folds", "",
              "| EoS pair | eps_sw | model | Spearman, class a | Spearman, class b | AUC a-bins (low → high truth) | AUC b-bins (low → high truth) |", "|---|---|---|---|---|---|---|"]
        for k in keys:
            for lab, r, m in _series(G[k], "unpaired"):
                nb = next(iter(r["seeds"].values()))[m]["truth"]["n_bins"]
                bins = {c: [pm(_fold_vals(r, m, lambda x, q=q, c=c: [row[q]["auc"] for row in x["truth"]["bins_%d" % c]]), 2) for q in range(nb)] for c in (1, 0)}
                L.append("| %s | %g | %s | %s | %s | %s | %s |" % (
                    k[0], k[1], lab, pm(_fold_vals(r, m, lambda x: x["truth"]["spearman_1"])), pm(_fold_vals(r, m, lambda x: x["truth"]["spearman_0"])),
                    ", ".join(bins[1]), ", ".join(bins[0])))
    return "\n".join(L)


def physics_figures(G, stem):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figs = {}
    cmap = plt.cm.tab10
    labels_all = sorted({lab for k, g in G.items() for lab, _, _ in _series(g, k[2])})
    nets = [l for l in labels_all if not _is_baseline(l)]
    style = {l: dict(color=cmap(i % 10), ls="-", marker="o", ms=4, capsize=2) for i, l in enumerate(nets)}
    style.update({l: dict(_baseline_style(l), ms=4, capsize=2) for l in labels_all if _is_baseline(l)})
    # 1. AUC per EoS pair / eps_sw / variant, one panel per mode
    modes = [m for m in ("unpaired", "paired") if any(k[2] == m and G[k]["signal"] for k in G)]
    if modes:
        fig, axes = plt.subplots(1, len(modes), figsize=(5.4 * len(modes) + 2, 4.2), squeeze=False, sharey=True)
        for ax, mode in zip(axes[0], modes):
            keys = sorted(k for k in G if k[2] == mode and G[k]["signal"])
            labs = []
            for k in keys:
                for lab, _, _ in _series(G[k], mode):
                    if lab not in labs:
                        labs.append(lab)
            for i, lab in enumerate(labs):
                xs, ms, es = [], [], []
                for x, k in enumerate(keys):
                    for l2, r, m in _series(G[k], mode):
                        if l2 == lab:
                            t = _fold_vals(r, m, lambda z: z["fold_auc"])
                            xs.append(x + (i - (len(labs) - 1) / 2) * 0.09); ms.append(t[0]); es.append(0 if np.isnan(t[1]) else t[1])
                ax.errorbar(xs, ms, yerr=es, label=lab, lw=0, elinewidth=1.2, **{k_: v for k_, v in style[lab].items() if k_ != "ls"})
            ax.set_xticks(range(len(keys)))
            ax.set_xticklabels(["%s\neps_sw=%g" % (k[0].replace(" vs ", "\nvs "), k[1]) for k in keys], fontsize=7)
            ax.axhline(0.5, color="gray", lw=0.5)
            ax.set_title(mode)
        axes[0][0].set_ylabel("AUC (mean of per-fold AUCs ± fold SEM)")
        union_legend(fig, axes)
        fig.tight_layout(rect=(0, 0, 0.75, 1)); fig.savefig(stem + "_auc.png", dpi=150); figs["auc"] = fig
    # 2. accuracy vs N and 3. AUC vs truth quantile, unpaired
    keys = sorted(k for k in G if k[2] == "unpaired" and G[k]["signal"])
    if keys:
        nc = min(3, len(keys)); nr = int(np.ceil(len(keys) / nc))
        fig, axes = plt.subplots(nr, nc, figsize=(4.6 * nc + 2, 3.6 * nr), squeeze=False, sharey=True)
        fig3, axes3 = plt.subplots(nr, nc, figsize=(4.6 * nc + 2, 3.6 * nr), squeeze=False, sharey=True)
        for i, k in enumerate(keys):
            ax, ax3 = axes[i // nc][i % nc], axes3[i // nc][i % nc]
            for lab, r, m in _series(G[k], "unpaired"):
                ns = sorted(int(n) for n in next(iter(r["seeds"].values()))[m]["nevents"])
                t = [_fold_vals(r, m, lambda z, n=n: z["nevents"][str(n)]["auc_folds"]) for n in ns]
                ok = [j for j, v in enumerate(t) if not np.isnan(v[0])]
                ax.errorbar([ns[j] for j in ok], [t[j][0] for j in ok], yerr=[0 if np.isnan(t[j][1]) else t[j][1] for j in ok], label=lab, **style[lab])
                nb = next(iter(r["seeds"].values()))[m]["truth"]["n_bins"]
                tb = [_fold_vals(r, m, lambda z, q=q: [row[q]["auc"] for row in z["truth"]["bins_1"]]) for q in range(nb)]
                ax3.errorbar(np.arange(nb) + 1, [v[0] for v in tb], yerr=[0 if np.isnan(v[1]) else v[1] for v in tb], label=lab, **style[lab])
            ax.set_xscale("log"); ax.axhline(0.5, color="gray", lw=0.5); ax.set_title("%s, eps_sw=%g" % (k[0], k[1]), fontsize=8); ax.set_xlabel("N combined events")
            ax3.axhline(0.5, color="gray", lw=0.5); ax3.set_title("%s, eps_sw=%g" % (k[0], k[1]), fontsize=8)
            ax3.set_xlabel("truth_enh7 quantile bin, class a (1 = low)")
            ax3.set_xticks(np.arange(nb) + 1)
        for j in range(len(keys), nr * nc):
            axes[j // nc][j % nc].axis("off"); axes3[j // nc][j % nc].axis("off")
        for a_ in axes[:, 0]:
            a_.set_ylabel("AUC of N-event sums")
        for a_ in axes3[:, 0]:
            a_.set_ylabel("AUC: class-a samples of the bin vs all class b")
        union_legend(fig, axes); union_legend(fig3, axes3)
        fig.tight_layout(rect=(0, 0, 0.75, 1)); fig.savefig(stem + "_nevents.png", dpi=150); figs["nevents"] = fig
        fig3.tight_layout(rect=(0, 0, 0.75, 1)); fig3.savefig(stem + "_truth.png", dpi=150); figs["truth"] = fig3
    return figs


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
    p.add_argument("--task", default="auto", choices=["auto", "gate", "physics"])
    p.add_argument("--title", default=None)
    a = p.parse_args()
    runs = load(a.runs)
    if not runs:
        raise SystemExit("no gate JSON files in %s" % a.runs)
    if a.bench:
        print(bench(runs))
        return
    task = a.task if a.task != "auto" else ("gate" if any(r["task"] == "gate" for r in runs) else "physics")
    if task == "physics":
        PG = physics_gather(runs)
        md = physics_tables(PG)
        print(md)
        if a.out:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out + ".md").write_text(md + "\n")
            physics_figures(PG, a.out)
            print("wrote", a.out + ".md and", a.out + "_auc.png, _nevents.png, _truth.png")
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
