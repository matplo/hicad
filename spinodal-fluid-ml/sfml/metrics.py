"""AUC and accuracy with bootstrap over initial states (rows of one state are resampled together)."""
import numpy as np
from sklearn.metrics import roc_auc_score


def state_weights(states, n_boot, seed=0):
    """(n_boot, n_rows) weights: each bootstrap replicate draws initial states with replacement; a row gets its state's multiplicity."""
    u, inv = np.unique(states, return_inverse=True)
    w = np.random.default_rng(seed).multinomial(len(u), np.full(len(u), 1 / len(u)), size=n_boot)
    return w[:, inv]


def auc_boot(y, s, states, n_boot=500, seed=0):
    y, s = np.asarray(y), np.asarray(s)
    auc = float(roc_auc_score(y, s))
    acc = float(np.mean((s > 0) == (y == 1)))
    W = state_weights(states, n_boot, seed)
    aucs, accs = [], []
    for w in W:
        m = w > 0
        if len(np.unique(y[m])) < 2:
            continue
        aucs.append(roc_auc_score(y[m], s[m], sample_weight=w[m]))
        accs.append(np.average((s[m] > 0) == (y[m] == 1), weights=w[m]))

    aucs = np.asarray(aucs, dtype=float)
    accs = np.asarray(accs, dtype=float)

    return dict(
        auc=auc,
        auc_se=float(aucs.std(ddof=1)) if len(aucs) > 1 else float("nan"),
        auc_lo95=float(np.quantile(aucs, 0.025)) if len(aucs) else float("nan"),
        auc_hi95=float(np.quantile(aucs, 0.975)) if len(aucs) else float("nan"),
        acc=acc,
        acc_se=float(accs.std(ddof=1)) if len(accs) > 1 else float("nan"),
        n=int(len(y)),
        n_states=int(len(np.unique(states))),
    )


def summarize(values):
    """Mean and standard error of a list of per-fold or per-seed values."""
    v = np.asarray(values, dtype=float)
    return dict(mean=float(v.mean()), sem=float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan"), std=float(v.std(ddof=1)) if len(v) > 1 else float("nan"), n=int(len(v)))


def fold_auc(y, s, states, fold, n_boot=500, seed=0):
    """Mean of the per-fold AUCs (each fold is scored by its own model, so scores of different folds are not compared) with
    its uncertainty: standard error over folds, and a bootstrap that resamples initial states within each fold."""
    y, s, states, fold = map(np.asarray, (y, s, states, fold))
    folds_ = np.unique(fold)
    per = []
    for j in folds_:
        m = fold == j
        if len(np.unique(y[m])) < 2:
            raise ValueError(f"fold_auc: fold {int(j)} has only one class in y; cannot compute ROC AUC")
        per.append(float(roc_auc_score(y[m], s[m])))

    acc = float(np.mean((s > 0) == (y == 1)))
    rng = np.random.default_rng(seed)
    W = {j: state_weights(states[fold == j], n_boot, int(rng.integers(2**31))) for j in folds_}
    boots, accs = [], []
    for b in range(n_boot):
        a, num, den = [], 0.0, 0.0
        for j in folds_:
            m = fold == j
            w = W[j][b]
            k = w > 0
            if len(np.unique(y[m][k])) < 2:
                continue
            a.append(roc_auc_score(y[m][k], s[m][k], sample_weight=w[k]))
            num += np.sum(w[k] * ((s[m][k] > 0) == (y[m][k] == 1)))
            den += w[k].sum()
        if not a or den == 0.0:
            continue
        boots.append(float(np.mean(a)))
        accs.append(float(num / den))

    boots = np.asarray(boots, dtype=float)
    accs = np.asarray(accs, dtype=float)

    return dict(
        auc=float(np.mean(per)),
        auc_se=float(boots.std(ddof=1)) if len(boots) > 1 else float("nan"),
        auc_lo95=float(np.quantile(boots, 0.025)) if len(boots) else float("nan"),
        auc_hi95=float(np.quantile(boots, 0.975)) if len(boots) else float("nan"),
        fold_auc=per,
        fold_sem=float(np.std(per, ddof=1) / np.sqrt(len(per))) if len(per) > 1 else float("nan"),
        acc=acc,
        acc_se=float(accs.std(ddof=1)) if len(accs) > 1 else float("nan"),
        score_sd=float(np.std(s)),
        n=int(len(y)),
        n_states=int(len(np.unique(states))),
    )
