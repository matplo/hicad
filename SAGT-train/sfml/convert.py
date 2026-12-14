"""Convert spinodal-fluid samples to momentum-graph transformer nodes."""

import numpy as np


def to_graph_features(ev, rng=None):
    """Return shuffled nodes with y, phi, log(pT), log(E), charge, baryon, and species id."""
    pt = np.hypot(ev["px"], ev["py"]).astype(np.float64)
    keep = pt > 0
    energy = ev["E"][keep].astype(np.float64)
    pz = ev["pz"][keep].astype(np.float64)
    y = 0.5 * np.log((energy + pz) / (energy - pz))
    pdg = ev["pdg"][keep]
    species = np.full(len(pdg), 10, dtype=np.int64)
    for code, particle in enumerate((2212, -2212, 2112, -2112, 211, -211, 111, 321, -321), start=1):
        species[pdg == particle] = code
    x = np.column_stack((
        y,
        np.arctan2(ev["py"][keep], ev["px"][keep]),
        np.log(pt[keep]),
        np.log(energy),
        ev["charge"][keep],
        ev["baryon"][keep],
        species,
    )).astype(np.float32)
    rng = np.random.default_rng() if rng is None else rng
    return x[rng.permutation(len(x))]


def augment(x, rng):
    """Rotate azimuth, randomly reflect rapidity, and permute particle order."""
    x = x.copy()
    angle = rng.uniform(-np.pi, np.pi)
    x[:, 1] = np.arctan2(np.sin(x[:, 1] + angle), np.cos(x[:, 1] + angle))
    if rng.random() < 0.5:
        x[:, 0] = -x[:, 0]
    return x[rng.permutation(len(x))]


def rotate(x, angle):
    """Apply a common azimuthal rotation."""
    x = x.copy()
    x[:, 1] = np.arctan2(np.sin(x[:, 1] + angle), np.cos(x[:, 1] + angle))
    return x
