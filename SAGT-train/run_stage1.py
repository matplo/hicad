#!/usr/bin/env python3
"""Stage-1 controls and diagnostics for the momentum-graph transformer.

Tasks (grouped k-fold by initial state; test fold j, validation fold j+1, training the rest):
  unpaired  two-phase vs --compare (maxwell|crossover), one sample per input
  shuffled  as unpaired, training/validation labels permuted (negative control; evaluated against the true labels)
  paired    two samples of the same initial state (two-phase and --compare), random order: which one is two-phase?
  inject    Maxwell samples vs the same samples with a fraction f of their protons moved into clumps (positive control)

Example:  python run_stage1.py unpaired --view detectable --eps-sw 2 --seeds 1 2 3 --out runs/stage1
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from sfml import baselines, controls, convert, folds, io, learn, metrics

HERE = Path(__file__).resolve().parent
DATA_SEED = 20261206
SCORES = {}   # out-of-fold scores per seed, written next to the JSON (.npz)


def gbdt(seed):
    return HistGradientBoostingClassifier(max_iter=60, max_leaf_nodes=7, l2_regularization=1.0, random_state=seed)


def oof_metrics(y, s, states, fold_of_row, n_boot):
    r = metrics.fold_auc(y, s, states, fold_of_row, n_boot)
    r["pooled_auc"] = float(roc_auc_score(y, s))   # scores of different fold models compared: diluted toward 0.5, for reference only
    return r


def run_unpaired(a, S, cfg):
    rows = S.select(eos=["two_phase", a.compare], eps_sw=a.eps_sw)
    y = (S.meta["eos_label"][rows] == io.EOS["two_phase"]).astype(int)
    st = S.meta["state_id"][rows]
    rng = np.random.default_rng(DATA_SEED)
    X = [convert.to_graph_features(S.event(i), rng) for i in rows]
    B = np.stack([baselines.features(S.event(i)) for i in rows])
    out = dict(n_rows=int(len(rows)), seeds={})
    model_key = "SAGT"
    for seed in a.seeds:
        s_model, s_cnt, s_np, fold_of = np.zeros(len(rows)), np.zeros(len(rows)), np.zeros(len(rows)), np.zeros(len(rows), int)
        hists = []
        for j, tr, va, te in folds.splits(st, a.folds, a.fold_seed):
            assert folds.check_disjoint(st, tr, va, te)
            ytr, yva = y[tr].copy(), y[va].copy()
            if a.task == "shuffled":
                r = np.random.default_rng([seed, j])
                ytr, yva = controls.permuted_labels(ytr, r), controls.permuted_labels(yva, r)
            model, h = learn.fit(X, (tr, ytr), (va, yva), cfg, seed)
            s_model[te] = learn.predict(model, X, te, cfg)
            s_cnt[te] = gbdt(seed).fit(B[tr][:, baselines.COUNT_PAIR], ytr).decision_function(B[te][:, baselines.COUNT_PAIR])
            s_np[te] = gbdt(seed).fit(B[tr][:, baselines.PROTON_COUNT], ytr).decision_function(B[te][:, baselines.PROTON_COUNT])
            fold_of[te] = j
            hists.append(h)
        out["seeds"][seed] = {name: oof_metrics(y, s, st, fold_of, a.n_boot) for name, s in
                              ((model_key, s_model), ("count_pair_gbdt", s_cnt), ("proton_count_gbdt", s_np))}
        SCORES["seed%d" % seed] = dict(y=y, state=st, fold=fold_of, **{model_key: s_model},
                                       count_pair_gbdt=s_cnt, proton_count_gbdt=s_np)
        out["seeds"][seed]["history"] = hists
        print(seed, {k: round(v["auc"], 3) for k, v in out["seeds"][seed].items() if k != "history"}, flush=True)
    return out


def make_pairs(st_rows, y, idx, rng, cap=None):
    """(two-phase, other) combinations within each initial state of ``idx`` (all K*K, or ``cap`` random ones per state); random order;
    label 1 if the first is two-phase."""
    pairs, lab, st = [], [], []
    for s in np.unique(st_rows[idx]):
        m = idx[st_rows[idx] == s]
        combos = [(p, q) for p in m[y[m] == 1] for q in m[y[m] == 0]]
        if cap is not None and cap < len(combos):
            combos = [combos[c] for c in rng.choice(len(combos), cap, replace=False)]
        for p, q in combos:
            flip = rng.random() < 0.5
            pairs.append((q, p) if flip else (p, q))
            lab.append(0 if flip else 1)
            st.append(s)
    return np.array(pairs), np.array(lab), np.array(st)


def run_paired(a, S, cfg):
    rows = S.select(eos=["two_phase", a.compare], eps_sw=a.eps_sw)
    y = (S.meta["eos_label"][rows] == io.EOS["two_phase"]).astype(int)
    st = S.meta["state_id"][rows]
    rng = np.random.default_rng(DATA_SEED)
    X = [convert.to_graph_features(S.event(i), rng) for i in rows]   # X indexed by position in rows
    B = np.stack([baselines.features(S.event(i)) for i in rows])
    out = dict(n_rows=int(len(rows)), seeds={})
    model_key = "SAGT"
    for seed in a.seeds:
        res = {k: [] for k in ("y", model_key, "count_pair_logreg", "proton_count_logreg", "state", "fold")}
        hists = []
        for j, tr, va, te in folds.splits(st, a.folds, a.fold_seed):
            r = np.random.default_rng([DATA_SEED, seed, j])
            P = {k: make_pairs(st, y, idx, r, None if k == "te" else a.pairs_per_state) for k, idx in (("tr", tr), ("va", va), ("te", te))}
            model, h = learn.fit(X, P["tr"][:2], P["va"][:2], cfg, seed, pairs=True)
            res[model_key].append(learn.predict(model, X, P["te"][0], cfg, pairs=True))
            for name, cols in (("count_pair_logreg", baselines.COUNT_PAIR), ("proton_count_logreg", baselines.PROTON_COUNT)):
                d = lambda p: B[p[:, 0]][:, cols] - B[p[:, 1]][:, cols]
                scale = d(P["tr"][0]).std(0) + 1e-9
                lr = LogisticRegression(fit_intercept=False, C=1.0).fit(d(P["tr"][0]) / scale, P["tr"][1])
                res[name].append(lr.decision_function(d(P["te"][0]) / scale))
            res["y"].append(P["te"][1]); res["state"].append(P["te"][2]); res["fold"].append(np.full(len(P["te"][1]), j))
            hists.append(h)
        res = {k: np.concatenate(v) for k, v in res.items()}
        SCORES["seed%d" % seed] = res
        out["seeds"][seed] = {name: oof_metrics(res["y"], res[name], res["state"], res["fold"], a.n_boot)
                              for name in (model_key, "count_pair_logreg", "proton_count_logreg")}
        out["seeds"][seed]["history"] = hists
        print(seed, {k: round(v["auc"], 3) for k, v in out["seeds"][seed].items() if k != "history"}, flush=True)
    return out


def view_of(ev_all, view, acc):
    if view == "all":
        return ev_all
    m = io.detectable_mask(ev_all, acc)
    return {k: v[m] for k, v in ev_all.items()}


def run_inject(a, S, cfg):
    A = S if a.view == "all" else io.load(io.files(a.data), "all", cache=HERE / "data/cache" / ("%s_all.npz" % a.tag))
    rows = A.select(eos="maxwell", eps_sw=a.eps_sw)
    st = A.meta["state_id"][rows]
    rng = np.random.default_rng(DATA_SEED)
    f_grid = sorted(set(a.f_grid) | set(a.f_train))

    def twin(i, f):
        r = np.random.default_rng([DATA_SEED, int(i), int(round(f * 1e4)), int(round(a.sigma * 1e4)), a.k])
        return view_of(controls.move_protons(A.event(i), f, a.sigma, a.k, r), a.view, A.acceptance)

    base = [view_of(A.event(i), a.view, A.acceptance) for i in rows]
    ev = {0.0: base}
    for f in f_grid:
        if f > 0:
            ev[f] = [twin(i, f) for i in rows]
    # Closure: B and Q of the twins equal those of the originals (all view).
    if a.view == "all":
        assert all(ev[f][n]["baryon"].sum() == base[n]["baryon"].sum() and len(ev[f][n]["px"]) == len(base[n]["px"])
                   for f in ev for n in range(0, len(rows), 25))
    feats = {f: [convert.to_graph_features(e, rng) for e in ev[f]] for f in ev}
    bfeat = {f: np.stack([baselines.features(e) for e in ev[f]]) for f in ev}
    n = len(rows)
    model_key = "SAGT"
    out = dict(n_rows=int(n), f_grid=f_grid, f_train=a.f_train, sigma=a.sigma, k=a.k, seeds={},
               mean_moved_protons={f: float(np.mean([round(f * (A.event(i)["pdg"] == 2212).sum()) for i in rows])) for f in f_grid})
    fold_of = np.zeros(n, int)
    for seed in a.seeds:
        scores = {name: {f: np.zeros(n) for f in ev} for name in (model_key, "count_pair_gbdt", "proton_count_gbdt")}
        hists = []
        for j, tr, va, te in folds.splits(st, a.folds, a.fold_seed):
            r = np.random.default_rng([DATA_SEED, seed, j])
            X, lab, Bt = [], [], []

            def add(idx):
                pos = []
                for i in idx:
                    for f in r.choice(a.f_train, a.twins_per_row, replace=False):
                        for label, ff in ((0, 0.0), (1, f)):
                            X.append(feats[ff][i]); Bt.append(bfeat[ff][i]); lab.append(label); pos.append(len(X) - 1)
                return np.array(pos)
            ptr, pva = add(tr), add(va)
            lab = np.array(lab); Bt = np.stack(Bt)
            model, h = learn.fit(X, (ptr, lab[ptr]), (pva, lab[pva]), cfg, seed)
            hists.append(h)
            g = {name: gbdt(seed).fit(Bt[ptr][:, cols], lab[ptr]) for name, cols in
                 (("count_pair_gbdt", baselines.COUNT_PAIR), ("proton_count_gbdt", baselines.PROTON_COUNT))}
            fold_of[te] = j
            for f in ev:
                scores[model_key][f][te] = learn.predict(model, feats[f], te, cfg)
                for name, cols in (("count_pair_gbdt", baselines.COUNT_PAIR), ("proton_count_gbdt", baselines.PROTON_COUNT)):
                    scores[name][f][te] = g[name].decision_function(bfeat[f][te][:, cols])
        res = {}
        for name, sc in scores.items():
            res[name] = {}
            for f in f_grid:
                if f == 0:
                    continue
                res[name][str(f)] = metrics.fold_auc(np.r_[np.zeros(n), np.ones(n)], np.r_[sc[0.0], sc[f]], np.r_[st, st],
                                                     np.r_[fold_of, fold_of], a.n_boot)
                res[name][str(f)]["pooled_auc"] = float(roc_auc_score(np.r_[np.zeros(n), np.ones(n)], np.r_[sc[0.0], sc[f]]))
        res["history"] = hists
        out["seeds"][seed] = res
        SCORES["seed%d" % seed] = dict(state=st, fold=fold_of, **{"%s_f%g" % (nm, f): v for nm, sc in scores.items() for f, v in sc.items()})
        print(seed, {name: {f: round(v["auc"], 3) for f, v in res[name].items()} for name in scores}, flush=True)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("task", choices=["unpaired", "shuffled", "paired", "inject"])
    p.add_argument("--data", default=str(HERE / "data/pilot_s1"))
    p.add_argument("--tag", default="pilot_s1", help="cache name of the dataset")
    p.add_argument("--view", default="detectable", choices=["detectable", "all"])
    p.add_argument("--eps-sw", type=float, default=2.0)
    p.add_argument("--compare", default="maxwell", choices=["maxwell", "crossover"])
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--fold-seed", type=int, default=0)
    p.add_argument("--sigma", type=float, default=0.05, help="inject: clump momentum spread per component [GeV]")
    p.add_argument("--k", type=int, default=1, help="inject: number of clumps")
    p.add_argument("--f-grid", type=float, nargs="+", default=[0.01, 0.02, 0.05, 0.1, 0.2, 0.4])
    p.add_argument("--f-train", type=float, nargs="+", default=[0.02, 0.05, 0.1, 0.2, 0.4])
    p.add_argument("--pairs-per-state", type=int, default=10, help="paired: training/validation pairs per initial state (test: all K*K)")
    p.add_argument("--twins-per-row", type=int, default=2, help="inject: (original, injected) training pairs per sample, distinct f")
    p.add_argument("--epochs", type=int, default=learn.DEFAULT["epochs"])
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default=learn.DEFAULT["device"])
    p.add_argument("--n-boot", type=int, default=500)
    p.add_argument("--out", default=str(HERE / "runs/stage1"))
    a = p.parse_args()
    if a.task == "inject" and a.twins_per_row > len(a.f_train):
        p.error("--twins-per-row must be <= len(--f-train) when task=inject")
    cfg = dict(learn.DEFAULT, epochs=a.epochs, threads=a.threads, device=a.device)
    t0 = time.perf_counter()
    S = io.load(io.files(a.data), a.view, cache=HERE / "data/cache" / ("%s_%s.npz" % (a.tag, a.view)))
    out = {"run_unpaired": run_unpaired, "run_paired": run_paired, "run_inject": run_inject}[
        "run_" + ("unpaired" if a.task == "shuffled" else a.task)](a, S, cfg)
    name = "%s_%s_sw%g" % (a.task, a.view, a.eps_sw)
    if a.task in ("unpaired", "shuffled", "paired"):
        name += "_" + a.compare
    if a.task == "inject":
        name += "_sigma%g_k%d" % (a.sigma, a.k)
    out.update(task=a.task, view=a.view, eps_sw=a.eps_sw, args={k: v for k, v in vars(a).items() if k not in ("data", "out")}, model=cfg,
               seconds=time.perf_counter() - t0)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / (name + ".json")).write_text(json.dumps(out, indent=1, default=float))
    np.savez_compressed(Path(a.out) / (name + "_scores.npz"), **{"%s__%s" % (sd, k): v for sd, d in SCORES.items() for k, v in d.items()})
    print("wrote", Path(a.out) / (name + ".json"), "in %.0f s" % out["seconds"], flush=True)


if __name__ == "__main__":
    main()
