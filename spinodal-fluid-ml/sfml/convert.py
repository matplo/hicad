"""Convert spinodal-fluid samples to the input of omni-wflow's whole-event PET2 adapter.

omni-wflow's ``features(p4, species, representation)`` takes four-vectors (E, px, py, pz) and returns the native PET2 channels
[eta, phi, log pT, log E] ('ideal' representation: true energy, so the particle mass is implicitly available). The stored particle order
is never used: ``to_features`` returns particles in a random order, and the training augmentation re-shuffles every time.
"""
import sys
from pathlib import Path

import numpy as np

OMNI = Path(__file__).resolve().parents[2] / "omni-wflow"
sys.path.insert(0, str(OMNI))
from omni_wflow.data import features as omni_features  # noqa: E402


def p4(ev):
    """(n, 4) float32 array [E, px, py, pz] in GeV, collision frame."""
    return np.column_stack([ev["E"], ev["px"], ev["py"], ev["pz"]]).astype(np.float32)


def to_features(ev, rng=None, representation="ideal"):
    """PET2 input (n, 4) for one sample, particle order shuffled. Particles with pT = 0 (undefined eta, phi) are dropped."""
    keep = np.hypot(ev["px"], ev["py"]) > 0
    v = p4(ev)[keep]
    x = omni_features(v, np.zeros(len(v), dtype=np.int8), representation)
    rng = np.random.default_rng() if rng is None else rng
    return x[rng.permutation(len(x))]


def augment(x, rng):
    """Symmetries of central collisions applied to a feature array: common azimuthal rotation, eta -> -eta with probability 1/2,
    and a new random particle order."""
    x = x.copy()
    a = rng.uniform(-np.pi, np.pi)
    x[:, 1] = np.arctan2(np.sin(x[:, 1] + a), np.cos(x[:, 1] + a))
    if rng.random() < 0.5:
        x[:, 0] = -x[:, 0]
    return x[rng.permutation(len(x))]


def rotate(x, angle):
    x = x.copy()
    x[:, 1] = np.arctan2(np.sin(x[:, 1] + angle), np.cos(x[:, 1] + angle))
    return x


# ------------------------------------------------------------------ stage 2: species (PID) channels and cloud selection
PID_CLASSES = ("p", "pbar", "pi+", "pi-", "K+", "K-", "other")
_PID_CODE = {2212: 0, -2212: 1, 211: 2, -211: 3, 321: 4, -321: 5}
PID_START, N_PID = 4, len(PID_CLASSES)
CLOUDS = ("all", "proton", "baryon")


def cloud_mask(ev, cloud="all"):
    """Particles that enter the cloud: every particle, protons only, or all baryons (|B| > 0, anti-baryons included)."""
    if cloud == "all":
        return np.ones(len(ev["pdg"]), dtype=bool)
    if cloud == "proton":
        return ev["pdg"] == 2212
    if cloud == "baryon":
        return ev["baryon"] != 0
    raise ValueError("cloud must be one of %s" % (CLOUDS,))


def pid_columns(ev):
    """(n, 8) float32: one-hot species [p, pbar, pi+, pi-, K+, K-, other] and the electric charge (ideal PID)."""
    code = np.array([_PID_CODE.get(int(c), N_PID - 1) for c in ev["pdg"]], dtype=np.int64)
    oh = np.zeros((len(code), N_PID + 1), dtype=np.float32)
    oh[np.arange(len(code)), code] = 1.0
    oh[:, N_PID] = ev["charge"]
    return oh


def to_features_pid(ev, rng=None, cloud="all", pid=False, representation="ideal"):
    """Stage-2 PET2 input for one sample. ``pid=False, cloud='all'`` is identical to ``to_features`` (same RNG use). With ``pid=True`` the
    four kinematic channels are followed by the 7 species indicators and the charge (12 channels); ``cloud`` restricts the particles."""
    keep = (np.hypot(ev["px"], ev["py"]) > 0) & cloud_mask(ev, cloud)
    v = p4(ev)[keep]
    x = omni_features(v, np.zeros(len(v), dtype=np.int8), representation)
    if pid:
        x = np.concatenate([x, pid_columns(ev)[keep]], axis=1)
    rng = np.random.default_rng() if rng is None else rng
    return x[rng.permutation(len(x))]
