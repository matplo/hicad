#!/usr/bin/env python3
"""Stage-2 sensitivity gate: can a PET2 configuration match the proton-pair-count baseline on the injected-clump control?

  python run_stage2.py gate --variant V2 --sigma 0.05 --data <dataset dir> --out runs/stage2 --device auto
  python run_stage2.py prep --data <dataset dir> --tag <name>          # build the event cache once before parallel jobs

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
from run_stage1 import DATA_SEED, HERE, gbdt, view_of
from sfml import baselines, controls, convert, folds, io, learn2, metrics, variants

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


def out_name(a):
    label, _ = variants.resolve(a.variant, a.base, a.set)
    nm = a.name or "gate_%s_sigma%g" % (label.replace("+", "_").replace("=", ""), a.sigma)
    return nm + ("_shuffled" if a.control == "shuffled" and not a.name else "")


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("task", choices=["gate", "prep"])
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
    p.add_argument("--control", default="signal", choices=["signal", "shuffled"])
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
    if a.task == "prep":
        S = load_all(a)
        print("cached %d samples" % len(S))
        return
    if a.twins_per_row > len(a.f_train):
        p.error("--twins-per-row must be <= len(--f-train)")
    t0 = time.perf_counter()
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
