#!/usr/bin/env python3
"""Stage-2 sensitivity gate: can a PET2 configuration match the proton-pair-count baseline on the injected-clump control?

  python run_stage2.py gate --variant V2 --sigma 0.05 --data <dataset dir> --out runs/stage2 --device auto
  python run_stage2.py prep --data <dataset dir> --tag <name>          # build the event cache once before parallel jobs
  python run_stage2.py physics --variant V3 --eos-a two_phase --eos-b maxwell --eps-sw 2 --mode unpaired --data <dir>   # stage 2b, see STAGE2.md

The control is the one of stage 1: Maxwell samples (label 0) against the same samples with a fraction f of their protons moved into one clump of
momentum spread sigma (label 1; controls.move_protons). Training pools f in --f-train (``--twins-per-row`` (original, injected) pairs per sample);
every f in --f-grid is scored on the held-out fold. Grouped k-fold by initial state (test fold j, validation fold j+1, training the rest); the
reported AUC is the MEAN OF THE PER-FOLD AUCs (scores of different fold models are never pooled). The pair-count GBDT (and the proton-count
GBDT) of stage 1 are fitted on exactly the same rows and folds. ``--control shuffled`` permutes the training and validation labels (negative
control: AUC must be 0.5).

Gate criterion: a variant passes if its per-fold mean AUC at f = 0.05, sigma = 0.05 is >= (pair-count GBDT AUC at the same point) - 0.03.
Variants: see sfml/variants.py (V0 = stage 1; V1 species; V2 + pair interaction; V3 proton cloud; V4 small model; V5 pair-feature bias).
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))   # also when python runs in safe-path mode
from sklearn.linear_model import LogisticRegression

from run_stage1 import DATA_SEED, HERE, gbdt, make_pairs, view_of
from sfml import baselines, controls, convert, folds, io, learn2, metrics, physics, variants

GATE_POINT = dict(f=0.05, sigma=0.05, margin=0.03)


def load_all(a):
    cache = Path(a.cache_dir) / ("%s_all.npz" % a.tag)
    return io.load(io.files(a.data), "all", cache=cache)


def select_rows(A, a):
    rows = A.select(eos="maxwell", eps_sw=a.eps_sw)
    st = A.meta["state_id"][rows]
    if a.states:
        u = np.unique(st)
        keep = u[np.random.default_rng(DATA_SEED).permutation(len(u))[:a.states]]
        rows = rows[np.isin(st, keep)]
    if a.max_samples:
        rows = rows[:a.max_samples]
    return rows


def build_levels(A, rows, f_levels, a, flags):
    """Events at every injection level (0 = original). Returns model-input feature lists and baseline features per level."""
    rng = np.random.default_rng(DATA_SEED)
    feats, bfeat = {}, {}
    for f in f_levels:
        fl, bl = [], []
        for n, i in enumerate(rows):
            ev = A.event(i)
            if f > 0:
                r = np.random.default_rng([DATA_SEED, int(i), int(round(f * 1e4)), int(round(a.sigma * 1e4)), a.k])
                moved = controls.move_protons(ev, f, a.sigma, a.k, r)
                if n % 25 == 0:   # closure: baryon number and multiplicity unchanged by the injection
                    assert moved["baryon"].sum() == ev["baryon"].sum() and len(moved["px"]) == len(ev["px"])
            else:
                moved = ev
            e = view_of(moved, a.view, A.acceptance)
            fl.append(convert.to_features_pid(e, rng, flags["cloud"], flags["pid"]))
            bl.append(baselines.features(e))
        feats[f], bfeat[f] = fl, np.stack(bl)
    return feats, bfeat


def run_gate(a):
    label, flags = variants.resolve(a.variant, a.base, a.set)
    cfg = dict(learn2.DEFAULT, epochs=a.epochs, threads=a.threads, batch=a.batch, amp=a.amp, device=a.device,
               eval_batch=a.eval_batch or max(64, a.batch * 2), model_size=flags["model_size"])
    dev = learn2.resolve_device(a.device)
    A = load_all(a)
    rows = select_rows(A, a)
    st = A.meta["state_id"][rows]
    n = len(rows)
    f_levels = [0.0] + sorted(set(a.f_grid) | set(a.f_train))
    lev = {f: k for k, f in enumerate(f_levels)}
    t_build = time.perf_counter()
    feats, bfeat = build_levels(A, rows, f_levels, a, flags)
    store = learn2.CloudStore([feats[f][i] for f in f_levels for i in range(n)], dev)   # store index = level * n + row
    B = {f: bfeat[f] for f in f_levels}
    t_build = time.perf_counter() - t_build
    del feats
    models = ("PET2", "count_pair_gbdt", "proton_count_gbdt") if a.gbdt else ("PET2",)
    print("%s rows=%d states=%d levels=%s device=%s build=%.0fs mean_cloud=%.0f" %
          (label, n, len(np.unique(st)), f_levels, dev, t_build, float(store.L_cpu.mean())), flush=True)
    out = dict(variant=label, flags=flags, n_rows=int(n), n_states=int(len(np.unique(st))), f_grid=a.f_grid, f_train=a.f_train, sigma=a.sigma, k=a.k,
               control=a.control, cfg=cfg, seeds={}, mean_cloud=float(store.L_cpu.mean()))
    fold_of = np.full(n, -1)
    infos = []
    for seed in a.seeds:
        scores = {m: {f: np.zeros(n) for f in f_levels} for m in models}
        hists = []
        for j, tr, va, te in folds.splits(st, a.folds, a.fold_seed):
            if a.only_folds is not None and j not in a.only_folds:
                continue
            assert folds.check_disjoint(st, tr, va, te)
            r = np.random.default_rng([DATA_SEED, seed, j])
            pos, lab = [], []
            for idx in (tr, va):
                pp, ll = [], []
                for i in idx:
                    for f in r.choice(a.f_train, a.twins_per_row, replace=False):
                        for label_, ff in ((0, 0.0), (1, f)):
                            pp.append(lev[ff] * n + i)
                            ll.append(label_)
                pos.append((np.array(pp), np.array(ll)))
            (ptr, ltr), (pva, lva) = pos
            if a.control == "shuffled":
                rs = np.random.default_rng([seed, j])
                ltr, lva = controls.permuted_labels(ltr, rs), controls.permuted_labels(lva, rs)
            model, h, info = learn2.fit(store, (ptr, ltr), (pva, lva), cfg, flags, seed)
            hists.append(h)
            infos.append(info)
            fold_of[te] = j
            for f in f_levels:
                scores["PET2"][f][te] = learn2.predict(model, store, lev[f] * n + te, cfg)
            if a.gbdt:
                def rowsB(p):   # baseline features of store positions
                    return np.stack([B[f_levels[q // n]][q % n] for q in p])
                Btr = rowsB(ptr)
                for name, cols in (("count_pair_gbdt", baselines.COUNT_PAIR), ("proton_count_gbdt", baselines.PROTON_COUNT)):
                    g = gbdt(seed).fit(Btr[:, cols], ltr)
                    for f in f_levels:
                        scores[name][f][te] = g.decision_function(B[f][te][:, cols])
            print("seed %d fold %d: %.1f s/epoch, %d epochs" % (seed, j, info["epoch_seconds"], len(h)), flush=True)
        done = fold_of >= 0
        res = {}
        for name, sc in scores.items():
            res[name] = {}
            for f in a.f_grid:
                y = np.r_[np.zeros(done.sum()), np.ones(done.sum())]
                s = np.r_[sc[0.0][done], sc[f][done]]
                res[name][str(f)] = metrics.fold_auc(y, s, np.r_[st[done], st[done]], np.r_[fold_of[done], fold_of[done]], a.n_boot)
        res["history"] = hists
        out["seeds"][seed] = res
        print(seed, {m: {f: round(v["auc"], 3) for f, v in res[m].items()} for m in models}, flush=True)
    out.update(params=infos[0]["params"], epoch_seconds=float(np.mean([i["epoch_seconds"] for i in infos])),
               epoch_seconds_list=[i["epoch_seconds"] for i in infos], peak_gpu_mb=infos[0]["peak_gpu_mb"], device=str(dev),
               amp=bool(a.amp), batch=a.batch, torch=torch.__version__, build_seconds=t_build)
    return out


# ------------------------------------------------------------------------------------------------ stage 2b: physics tasks
def physics_rows(A, a):
    """(rows, y, state, sample, truth): label 1 = EoS a. ``--control parity``: one EoS (a), label = parity of the sample index."""
    present = set(np.unique(A.meta["eos_label"]).tolist())
    lab_a, lab_b = io.EOS.get(a.eos_a, a.eos_a), io.EOS.get(a.eos_b, a.eos_b)   # resolved dataset labels (short names are aliases)
    for e in (a.eos_a, a.eos_b):   # short names (two_phase | maxwell | crossover) or any full dataset label, e.g. two_phase_Tcrossover
        if io.EOS.get(e, e) not in present and not (a.control == "parity" and e == a.eos_b):
            raise ValueError("unknown EoS %r (dataset labels: %s; short names: %s)" % (e, sorted(present), sorted(io.EOS)))
    if a.control == "parity":
        rows = A.select(eos=a.eos_a, eps_sw=a.eps_sw)
        y = physics.parity_labels(A.meta["sample"][rows])
    else:
        if lab_a == lab_b:
            raise ValueError("--eos-a and --eos-b resolve to the same dataset label %r (use --control parity for the same-EoS label-null control)" % lab_a)
        rows = A.select(eos=[lab_a, lab_b], eps_sw=a.eps_sw)
        y = (A.meta["eos_label"][rows] == lab_a).astype(int)
    st = A.meta["state_id"][rows]
    if a.states:
        u = np.unique(st)
        keep = np.isin(st, u[np.random.default_rng(DATA_SEED).permutation(len(u))[:a.states]])
        rows, y, st = rows[keep], y[keep], st[keep]
    if len(rows) == 0:
        raise ValueError("no rows for eps_sw=%g and EoS %s/%s" % (a.eps_sw, a.eos_a, a.eos_b))
    return rows, y, st, A.meta["sample"][rows], A.meta["truth_enh7"][rows].astype(float)


def physics_models(mode):
    return ("PET2",) + (("count_pair_gbdt", "proton_count_gbdt", "summary_gbdt") if mode == "unpaired" else
                        ("count_pair_logreg", "proton_count_logreg", "summary_logreg"))


def run_physics(a):
    label, flags = variants.resolve(a.variant, a.base, a.set)
    cfg = dict(learn2.DEFAULT, epochs=a.epochs, threads=a.threads, batch=a.batch, amp=a.amp, device=a.device,
               eval_batch=a.eval_batch or max(64, a.batch * 2), model_size=flags["model_size"])
    dev = learn2.resolve_device(a.device)
    A = load_all(a)
    rows, y, st, sample, truth = physics_rows(A, a)
    n = len(rows)
    t_build = time.perf_counter()
    rng = np.random.default_rng(DATA_SEED)
    feats, Bc, Be = [], [], []
    for i in rows:
        e = view_of(A.event(i), a.view, A.acceptance)
        feats.append(convert.to_features_pid(e, rng, flags["cloud"], flags["pid"]))
        Bc.append(baselines.features(e))
        Be.append(baselines.features_ext(e))
    store = learn2.CloudStore(feats, dev)
    del feats
    Bc, Be = np.stack(Bc), np.stack(Be)
    t_build = time.perf_counter() - t_build
    names = physics_models(a.mode)
    base_cols = dict(zip(names[1:], (Bc[:, baselines.COUNT_PAIR], Bc[:, baselines.PROTON_COUNT], Be)))
    print("%s %s %s vs %s eps_sw=%g control=%s rows=%d states=%d (class 1: %d) device=%s build=%.0fs mean_cloud=%.0f" %
          (label, a.mode, a.eos_a, a.eos_b if a.control != "parity" else "(parity)", a.eps_sw, a.control, n, len(np.unique(st)), int(y.sum()),
           dev, t_build, float(store.L_cpu.mean())), flush=True)
    out = dict(variant=label, flags=flags, mode=a.mode, eos_a=a.eos_a, eos_b=a.eos_b, eps_sw=a.eps_sw, control=a.control, n_rows=int(n),
               n_states=int(len(np.unique(st))), n_class1=int(y.sum()), cfg=cfg, seeds={}, mean_cloud=float(store.L_cpu.mean()),
               baseline_features=dict(count_pair=list(baselines.NAMES), proton_count=["n_p"], summary=list(baselines.EXT_NAMES)))
    SC = {}
    infos = []
    for seed in a.seeds:
        sc = {m: np.zeros(n) for m in names}
        fold_of = np.full(n, -1)
        hists, P_all = [], dict(y=[], state=[], fold=[], first=[], second=[], **{m: [] for m in names})
        for j, tr, va, te in folds.splits(st, a.folds, a.fold_seed):
            if a.only_folds is not None and j not in a.only_folds:
                continue
            assert folds.check_disjoint(st, tr, va, te)
            if a.mode == "unpaired":
                ytr, yva = y[tr], y[va]
                if a.control == "shuffled":
                    rs = np.random.default_rng([seed, j])
                    ytr, yva = controls.permuted_labels(ytr, rs), controls.permuted_labels(yva, rs)
                model, h, info = learn2.fit(store, (tr, ytr), (va, yva), cfg, flags, seed)
                sc["PET2"][te] = learn2.predict(model, store, te, cfg)
                for m, X in base_cols.items():
                    sc[m][te] = gbdt(seed).fit(X[tr], ytr).decision_function(X[te])
                fold_of[te] = j
            else:
                r = np.random.default_rng([DATA_SEED, seed, j])
                P = {k: make_pairs(st, y, idx, r, None if k == "te" else a.pairs_per_state) for k, idx in (("tr", tr), ("va", va), ("te", te))}
                ptr, pva = P["tr"], P["va"]
                ltr, lva = ptr[1], pva[1]
                if a.control == "shuffled":
                    rs = np.random.default_rng([seed, j])
                    ltr, lva = controls.permuted_labels(ltr, rs), controls.permuted_labels(lva, rs)
                model, h, info = learn2.fit(store, (ptr[0], ltr), (pva[0], lva), cfg, flags, seed, pairs=True)
                pe, ye, se = P["te"]
                P_all["PET2"].append(learn2.predict_pairs(model, store, pe, cfg))
                for m, X in base_cols.items():
                    d = lambda p: X[p[:, 0]] - X[p[:, 1]]
                    scale = d(ptr[0]).std(0) + 1e-9
                    lr = LogisticRegression(fit_intercept=False, C=1.0).fit(d(ptr[0]) / scale, ltr)
                    P_all[m].append(lr.decision_function(d(pe) / scale))
                P_all["y"].append(ye); P_all["state"].append(se); P_all["fold"].append(np.full(len(ye), j))
                P_all["first"].append(pe[:, 0]); P_all["second"].append(pe[:, 1])
            hists.append(h)
            infos.append(info)
            print("seed %d fold %d: %.1f s/epoch, %d epochs" % (seed, j, info["epoch_seconds"], len(h)), flush=True)
        res = {}
        if a.mode == "unpaired":
            done = fold_of >= 0
            args = dict(y=y[done], states=st[done], fold=fold_of[done])
            for m in names:
                res[m] = metrics.fold_auc(args["y"], sc[m][done], args["states"], args["fold"], a.n_boot)
                res[m]["nevents"] = physics.accuracy_vs_n(args["y"], sc[m][done], args["states"], args["fold"], a.n_events, a.n_draws, seed)
                res[m]["truth"] = physics.truth_analysis(args["y"], sc[m][done], truth[done], args["fold"], a.truth_bins)
            SC["seed%d" % seed] = dict(y=y, state=st, fold=fold_of, sample=sample, truth_enh7=truth, **sc)
        else:
            Pc = {k: np.concatenate(v) for k, v in P_all.items()}
            for m in names:
                res[m] = metrics.fold_auc(Pc["y"], Pc[m], Pc["state"], Pc["fold"], a.n_boot)
                res[m]["spearman_logit_vs_truth_diff"] = physics.pair_truth_spearman(Pc[m], truth[Pc["first"]], truth[Pc["second"]], Pc["fold"])
            SC["seed%d" % seed] = {k: v for k, v in Pc.items()}
        res["history"] = hists
        out["seeds"][seed] = res
        print(seed, {m: round(res[m]["auc"], 3) for m in names}, flush=True)
    out.update(params=infos[0]["params"], epoch_seconds=float(np.mean([i["epoch_seconds"] for i in infos])),
               epoch_seconds_list=[i["epoch_seconds"] for i in infos], peak_gpu_mb=infos[0]["peak_gpu_mb"], device=str(dev),
               amp=bool(a.amp), batch=a.batch, torch=torch.__version__, build_seconds=t_build, models=list(names))
    return out, SC


def physics_name(a):
    label, _ = variants.resolve(a.variant, a.base, a.set)
    if a.name:
        return a.name
    eos = a.eos_a if a.control == "parity" else "%s_vs_%s" % (a.eos_a, a.eos_b)
    return "physics_%s_%s_sw%g_%s%s" % (label.replace("+", "_").replace("=", ""), eos, a.eps_sw, a.mode, "" if a.control == "signal" else "_" + a.control)


def out_name(a):
    label, _ = variants.resolve(a.variant, a.base, a.set)
    nm = a.name or "gate_%s_sigma%g" % (label.replace("+", "_").replace("=", ""), a.sigma)
    return nm + ("_shuffled" if a.control == "shuffled" and not a.name else "")


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("task", choices=["gate", "prep", "physics"])
    p.add_argument("--variant", default="V0", choices=sorted(variants.VARIANTS))
    p.add_argument("--base", default=None, help="V4: features of this variant (V1, V2, V3, V5); default V2")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override variant flags, e.g. cloud=baryon neighbors=10")
    p.add_argument("--data", default=os.environ.get("SFML_DATA", str(HERE / "data/pilot_s1")))
    p.add_argument("--tag", default=os.environ.get("SFML_TAG", "pilot_s1"), help="cache name of the dataset")
    p.add_argument("--cache-dir", default=os.environ.get("SFML_CACHE", str(HERE / "data/cache")))
    p.add_argument("--view", default="detectable", choices=["detectable", "all"])
    p.add_argument("--eps-sw", type=float, default=2.0)
    p.add_argument("--sigma", type=float, default=0.05, help="clump momentum spread per component [GeV]")
    p.add_argument("--k", type=int, default=1, help="number of clumps")
    p.add_argument("--f-grid", type=float, nargs="+", default=[0.01, 0.02, 0.05, 0.1, 0.2])
    p.add_argument("--f-train", type=float, nargs="+", default=[0.02, 0.05, 0.1, 0.2, 0.4])
    p.add_argument("--twins-per-row", type=int, default=2)
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--fold-seed", type=int, default=0)
    p.add_argument("--only-folds", type=int, nargs="+", default=None, help="run only these test folds (cheap runs, benchmarks)")
    p.add_argument("--states", type=int, default=0, help="use only this many initial states (0 = all)")
    p.add_argument("--max-samples", type=int, default=0, help="cap the number of Maxwell samples after state selection (0 = no cap)")
    p.add_argument("--control", default="signal", choices=["signal", "shuffled", "parity"],
                   help="shuffled: permuted training/validation labels; parity (physics): one EoS, label = parity of the sample index")
    p.add_argument("--eos-a", default="two_phase", help="physics: class 1 (two_phase | maxwell | crossover, or any eos_label of the dataset)")
    p.add_argument("--eos-b", default="maxwell", help="physics: class 0")
    p.add_argument("--mode", default="unpaired", choices=["unpaired", "paired"], help="physics: per-sample classification or the Siamese pair diagnostic")
    p.add_argument("--pairs-per-state", type=int, default=10, help="physics paired: training/validation pairs per initial state (test: all K*K)")
    p.add_argument("--n-events", type=int, nargs="+", default=list(physics.N_EVENTS), help="physics unpaired: numbers of combined events")
    p.add_argument("--n-draws", type=int, default=2000, help="physics unpaired: random N-event tuples per class and test fold")
    p.add_argument("--truth-bins", type=int, default=4, help="physics unpaired: quantile bins of truth_enh7")
    p.add_argument("--no-gbdt", dest="gbdt", action="store_false")
    p.add_argument("--epochs", type=int, default=learn2.DEFAULT["epochs"])
    p.add_argument("--batch", type=int, default=learn2.DEFAULT["batch"])
    p.add_argument("--eval-batch", type=int, default=0)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--amp", action="store_true", help="bf16 autocast (CUDA)")
    p.add_argument("--threads", type=int, default=int(os.environ.get("SFML_THREADS", 4)))
    p.add_argument("--n-boot", type=int, default=0, help="bootstrap replicates over states (0 = none; per-fold SEM is always reported)")
    p.add_argument("--name", default=None, help="output file stem (default derived from variant, sigma, control)")
    p.add_argument("--out", default=str(HERE / "runs/stage2"))
    return p


def main():
    p = build_parser()
    a = p.parse_args()
    if a.task == "physics" and not a.gbdt:
        p.error("--no-gbdt applies to the gate task only; physics always fits the baselines on the same rows")
    if a.task == "prep":
        S = load_all(a)
        print("cached %d samples" % len(S))
        return
    t0 = time.perf_counter()
    if a.task == "physics":
        out, SC = run_physics(a)
        out.update(task="physics", args={k: v for k, v in vars(a).items() if k not in ("data", "out", "cache_dir")}, seconds=time.perf_counter() - t0,
                   name=physics_name(a), truth_note="truth_enh7 is used for evaluation only, never as an input")
        Path(a.out).mkdir(parents=True, exist_ok=True)
        path = Path(a.out) / (physics_name(a) + ".json")
        npz = Path(a.out) / (physics_name(a) + "_scores.npz")
        np.savez_compressed(str(npz) + ".tmp.npz", **{"%s__%s" % (sd, k): v for sd, d in SC.items() for k, v in d.items()})
        os.replace(str(npz) + ".tmp.npz", npz)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(out, indent=1, default=float))
        os.replace(tmp, path)   # the JSON is written last: the launcher counts a job as finished when it exists
        print("wrote", path, "in %.0f s" % out["seconds"], flush=True)
        return
    if a.control == "parity":
        p.error("--control parity is for the physics task")
    if a.twins_per_row > len(a.f_train):
        p.error("--twins-per-row must be <= len(--f-train)")
    out = run_gate(a)
    out.update(task="gate", args={k: v for k, v in vars(a).items() if k not in ("data", "out", "cache_dir")}, seconds=time.perf_counter() - t0,
               gate_rule=GATE_POINT)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    path = Path(a.out) / (out_name(a) + ".json")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=1, default=float))
    os.replace(tmp, path)
    print("wrote", path, "in %.0f s" % out["seconds"], flush=True)


if __name__ == "__main__":
    main()
