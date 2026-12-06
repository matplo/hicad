"""Controls: label permutation and an injected-clump positive control that moves existing protons.

``move_protons`` changes only the momenta (and energies) of a fraction f of the protons of a sample: no particle is added or removed, so the
particle content, baryon number and charge are unchanged. The moved protons are split into ``k`` groups; each group gets the velocity of one
of its members (so group velocities follow the event's own proton spectrum), and the group members are re-sampled in the group rest frame with
an isotropic Gaussian momentum spread ``sigma`` (GeV per Cartesian component) and boosted back. Energy and momentum of the event are not
conserved exactly by this operation (they change by the momentum difference of the moved protons).
"""
import numpy as np

PROTON = 2212


def permuted_labels(y, rng):
    return np.asarray(y)[rng.permutation(len(y))]


def _boost(p, E, beta):
    """Boost four-momenta (E, p) from the frame moving with velocity beta (3-vector) to the lab."""
    b2 = float(beta @ beta)
    if b2 < 1e-12:
        return E, p
    g = 1.0 / np.sqrt(1.0 - b2)
    bp = p @ beta
    E2 = g * (E + bp)
    p2 = p + ((g - 1.0) * bp / b2 + g * E)[:, None] * beta[None, :]
    return E2, p2


def move_protons(ev, f, sigma, k=1, rng=None):
    """Copy of the particle dict ``ev`` with round(f * N_p) protons moved into ``k`` clumps (see module docstring)."""
    rng = np.random.default_rng() if rng is None else rng
    out = {key: np.array(v, copy=True) for key, v in ev.items()}
    prot = np.nonzero(ev["pdg"] == PROTON)[0]
    n_move = int(round(f * len(prot)))
    if n_move == 0:
        return out
    chosen = rng.choice(prot, n_move, replace=False)
    for group in np.array_split(chosen, min(k, n_move)):
        seed = group[0]
        beta = np.array([ev["px"][seed], ev["py"][seed], ev["pz"][seed]], dtype=np.float64) / float(ev["E"][seed])
        m = out["mass"][group].astype(np.float64)
        pr = rng.normal(0.0, sigma, size=(len(group), 3))
        Er = np.sqrt(m * m + (pr * pr).sum(1))
        E2, p2 = _boost(pr, Er, beta)
        out["E"][group] = E2
        out["px"][group], out["py"][group], out["pz"][group] = p2[:, 0], p2[:, 1], p2[:, 2]
    return out
