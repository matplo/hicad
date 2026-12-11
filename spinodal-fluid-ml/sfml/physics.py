"""Stage-2b analysis helpers: N-event combination of per-sample scores, score-vs-truth statistics, pair construction, label-null controls.

Per-sample score s = logit_1 - logit_0 of a classifier trained with balanced cross entropy, i.e. an estimate of the log-likelihood ratio
log p(x | a) / p(x | b). For N events of the same class from DIFFERENT initial states, and assuming independent events, the LLR of the set is the
sum of the per-event LLRs, so the combined score is the sum of the logits. Calibration of the score is assumed, not tested.
"""
import warnings

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

N_EVENTS = (1, 2, 5, 10, 20, 50)


def draw_tuples(scores, states, n, n_draws, rng):
    """Sums of ``n`` scores from ``n`` distinct initial states (one random sample per state), ``n_draws`` tuples. n = 1: every sample once.
    Returns None when fewer than ``n`` states are available."""
    scores, states = np.asarray(scores, float), np.asarray(states)
    if n == 1:
        return scores.copy()
    u, inv = np.unique(states, return_inverse=True)
    if len(u) < n:
        return None
    members = [np.nonzero(inv == k)[0] for k in range(len(u))]
    out = np.empty(n_draws)
    for d in range(n_draws):
        pick = rng.choice(len(u), n, replace=False)
        out[d] = sum(scores[members[k][rng.integers(len(members[k]))]] for k in pick)
    return out


def accuracy_vs_n(y, s, states, fold, ns=N_EVENTS, n_draws=2000, seed=0):
    """Per N and per test fold: AUC and accuracy (sign of the summed logit) of tuples of N events of class 1 vs tuples of class 0.
    Returns {N: {auc_folds, acc_folds}} (NaN where a fold has fewer than N initial states in a class)."""
    y, s, states, fold = map(np.asarray, (y, s, states, fold))
    out = {}
    for n in ns:
        rng = np.random.default_rng([seed, n])
        auc, acc = [], []
        for j in np.unique(fold):
            m = fold == j
            pos = draw_tuples(s[m & (y == 1)], states[m & (y == 1)], n, n_draws, rng)
            neg = draw_tuples(s[m & (y == 0)], states[m & (y == 0)], n, n_draws, rng)
            if pos is None or neg is None:
                auc.append(float("nan")); acc.append(float("nan"))
                continue
            auc.append(float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg])))
            acc.append(float(0.5 * ((pos > 0).mean() + (neg <= 0).mean())))   # balanced accuracy
        out[int(n)] = dict(auc_folds=auc, acc_folds=acc)
    return out


def truth_analysis(y, s, truth, fold, n_bins=4):
    """Score vs fluid truth (evaluation only). Per test fold: Spearman(score, truth) within class 1 and within class 0, and AUC of class 1 vs 0
    in ``n_bins`` quantile bins of truth (edges from the truth of that fold, both classes pooled) with the class counts and mean scores per bin."""
    y, s, truth, fold = map(np.asarray, (y, s, truth, fold))
    res = dict(spearman_1=[], spearman_0=[], bins=[], bins_1=[], bins_0=[], n_bins=n_bins)
    for j in np.unique(fold):
        m = fold == j
        for cls, key in ((1, "spearman_1"), (0, "spearman_0")):
            k = m & (y == cls)
            res[key].append(float(spearmanr(s[k], truth[k])[0]) if k.sum() > 2 and np.ptp(truth[k]) > 0 else float("nan"))
        edges = np.quantile(truth[m], np.linspace(0, 1, n_bins + 1))
        b = np.clip(np.searchsorted(edges, truth[m], side="right") - 1, 0, n_bins - 1)
        ym, sm, tm = y[m], s[m], truth[m]
        row = []
        for q in range(n_bins):
            k = b == q
            n1, n0 = int((ym[k] == 1).sum()), int((ym[k] == 0).sum())
            row.append(dict(n1=n1, n0=n0, truth_mean=float(tm[k].mean()) if k.any() else float("nan"),
                            auc=float(roc_auc_score(ym[k], sm[k])) if min(n1, n0) >= 3 else float("nan"),
                            mean_s1=float(sm[k][ym[k] == 1].mean()) if n1 else float("nan"),
                            mean_s0=float(sm[k][ym[k] == 0].mean()) if n0 else float("nan")))
        res["bins"].append(row)
        # per-class bins: samples of class c in quantile bin q of the truth of class c (edges from that fold), against ALL samples of the other
        # class: if the score picks up the clumping, the AUC rises with q (the pooled bins above are mostly single-class because the truth
        # distributions of the two EoS barely overlap)
        for cls in (1, 0):
            kc, ko = m & (y == cls), m & (y != cls)
            tc = truth[kc]
            ed = np.quantile(tc, np.linspace(0, 1, n_bins + 1)) if kc.sum() else np.zeros(n_bins + 1)
            bc = np.clip(np.searchsorted(ed, tc, side="right") - 1, 0, n_bins - 1)
            rowc = []
            for q in range(n_bins):
                k = bc == q
                if k.sum() >= 3 and ko.sum() >= 3:
                    yy = np.r_[np.full(int(k.sum()), cls), np.full(int(ko.sum()), 1 - cls)]
                    auc = float(roc_auc_score(yy, np.r_[s[kc][k], s[ko]]))
                else:
                    auc = float("nan")
                rowc.append(dict(n=int(k.sum()), truth_mean=float(tc[k].mean()) if k.any() else float("nan"), auc=auc,
                                 mean_s=float(s[kc][k].mean()) if k.any() else float("nan")))
            res["bins_%d" % cls].append(rowc)
    return res


def pair_truth_spearman(logit, truth_first, truth_second, fold):
    """Paired mode: Spearman between the pair logit and truth(first) - truth(second), per test fold."""
    logit, d, fold = np.asarray(logit), np.asarray(truth_first) - np.asarray(truth_second), np.asarray(fold)
    return [float(spearmanr(logit[fold == j], d[fold == j])[0]) for j in np.unique(fold)]


def parity_labels(sample):
    """Label-null control on one EoS: label = parity of the sample index (the fluid run and the initial state are the same for all samples of a unit)."""
    return (np.asarray(sample) % 2).astype(int)


def mean_sem(per_fold_by_seed):
    """per_fold_by_seed: list over seeds of per-fold lists -> (mean over folds, SEM over folds) with per-fold values averaged over seeds first."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN folds (fewer than N states) give NaN, reported as such
        v = np.nanmean(np.array(per_fold_by_seed, float), axis=0)
    ok = ~np.isnan(v)
    if not ok.any():
        return float("nan"), float("nan"), 0
    v = v[ok]
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan"), int(len(v))
