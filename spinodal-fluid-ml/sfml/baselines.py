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


# ---- extended summary features ("summary" baseline, 25 features): species counts, net B and Q, spectra, proton and same-sign pion pair counts.
# This is a 25-feature set built here; it is NOT the 31-feature set of the production campaign (whose definition is not in this repository).
EXT_NAMES = (("n_particles",) + tuple("n_" + s for s in ("p", "pbar", "n", "nbar", "pip", "pim", "pi0", "Kp", "Km")) + ("B_net", "Q_net")
             + ("mean_pT_p", "mean_pT_pi", "mean_pT_K", "sd_y_p", "sd_y_pi") + tuple("n_pp_q<%g" % q for q in Q_CUTS)
             + ("n_pipi_same_q<0.05", "n_pipi_same_q<0.1", "n_pipi_same_q<0.2", "n_pipi_same_q<0.4"))


def _mean_pt(ev, m):
    return float(np.hypot(ev["px"][m], ev["py"][m]).mean()) if m.any() else 0.0


def _sd_y(ev, m):
    if m.sum() < 2:
        return 0.0
    E, pz = ev["E"][m].astype(np.float64), ev["pz"][m].astype(np.float64)
    return float(np.std(0.5 * np.log(np.maximum(E + pz, 1e-12) / np.maximum(E - pz, 1e-12))))


def features_ext(ev):
    pdg = ev["pdg"]
    n = lambda c: float((pdg == c).sum())
    pions = (np.abs(pdg) == 211)
    same = np.zeros(4)
    for c in (211, -211):
        same += pair_counts(ev, c, Q_CUTS)
    return np.r_[[len(pdg), n(2212), n(-2212), n(2112), n(-2112), n(211), n(-211), n(111), n(321), n(-321)],
                 float(ev["baryon"].sum()), float(ev["charge"].sum()),
                 _mean_pt(ev, pdg == 2212), _mean_pt(ev, pions), _mean_pt(ev, np.abs(pdg) == 321), _sd_y(ev, pdg == 2212), _sd_y(ev, pions),
                 pair_counts(ev), same]


ALL_EXT = list(range(len(EXT_NAMES)))
