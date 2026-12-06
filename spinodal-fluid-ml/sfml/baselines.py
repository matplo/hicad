"""Proton-count and proton-pair-count baseline features (ideal PID) for the sample in the chosen view."""
import numpy as np

Q_CUTS = (0.05, 0.1, 0.2, 0.4)  # GeV, proton-proton q_inv
NAMES = ("n_particles", "n_p", "n_pbar", "n_pip", "n_pim") + tuple("n_pp_q<%g" % q for q in Q_CUTS)


def pair_counts(ev, pdg=2212, cuts=Q_CUTS):
    m = ev["pdg"] == pdg
    E = ev["E"][m].astype(np.float64)
    P = np.column_stack([ev["px"][m], ev["py"][m], ev["pz"][m]]).astype(np.float64)
    if len(E) < 2:
        return np.zeros(len(cuts))
    dE = E[:, None] - E[None, :]
    dp2 = ((P[:, None, :] - P[None, :, :]) ** 2).sum(-1)
    q = np.sqrt(np.maximum(dp2 - dE * dE, 0.0))[np.triu_indices(len(E), 1)]
    return np.array([(q < c).sum() for c in cuts], dtype=np.float64)


def features(ev):
    pdg = ev["pdg"]
    counts = [len(pdg), (pdg == 2212).sum(), (pdg == -2212).sum(), (pdg == 211).sum(), (pdg == -211).sum()]
    return np.r_[np.asarray(counts, dtype=np.float64), pair_counts(ev)]


PROTON_COUNT = [1]               # n_p only
COUNT_PAIR = list(range(len(NAMES)))  # all counts and pp pair counts
