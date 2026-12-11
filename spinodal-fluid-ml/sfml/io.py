"""Load spinodal-fluid samples through ``sfdata.SFDataset`` into flat in-memory arrays.

Only physical particle columns are kept as possible model inputs (px, py, pz, E, mass, pdg, charge, baryon).
``origin`` is never loaded. The event-table columns kept in ``meta`` are for labels, grouping and checks only.
"""
import glob
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # spinodal-fluid-ml/ (sfdata.py)
from sfdata import SFDataset, rapidity  # noqa: E402

PARTICLE_COLUMNS = ("px", "py", "pz", "E", "mass", "pdg", "charge", "baryon")
META_COLUMNS = ("state_id", "eos_label", "eps_sw", "sample", "n_particles", "n_p", "n_pbar", "B_net", "Q_net", "truth_enh7")
# truth_enh7 (fluid-level clumping) is for evaluation only (score-vs-truth analysis); no model input is built from ``meta``.
EOS = {"two_phase": "table_two_phase", "maxwell": "table_maxwell", "crossover": "table_crossover"}


class Samples:
    """All samples of a list of dataset files in one view ('all' or 'detectable').

    ``event(i)`` returns a dict of particle arrays; ``meta[name][i]`` holds the event-table value of row i."""

    def __init__(self, columns, offsets, meta, view, acceptance):
        self.columns, self.offsets, self.meta, self.view, self.acceptance = columns, offsets, meta, view, acceptance

    def __len__(self):
        return len(self.offsets) - 1

    def event(self, i):
        a, b = self.offsets[i], self.offsets[i + 1]
        return {k: v[a:b] for k, v in self.columns.items()}

    def n_view(self):
        return np.diff(self.offsets)

    def select(self, eos=None, eps_sw=None):
        m = np.ones(len(self), dtype=bool)
        if eos is not None:
            eos = [EOS.get(e, e) for e in np.atleast_1d(eos)]
            m &= np.isin(self.meta["eos_label"], eos)
        if eps_sw is not None:
            m &= np.isclose(self.meta["eps_sw"], eps_sw)
        return np.nonzero(m)[0]


def files(data_dir):
    out = sorted(glob.glob(os.path.join(data_dir, "**", "*.h5"), recursive=True))
    if not out:
        raise FileNotFoundError("no .h5 files under %s" % data_dir)
    return out


def load(paths, view="detectable", cache=None):
    """Read every sample of ``paths`` with ``SFDataset.event(i, view)``; optional ``.npz`` cache."""
    z = np.load(cache, allow_pickle=False) if cache is not None and Path(cache).exists() else None
    if z is not None and not all("m_" + k in z.files for k in META_COLUMNS):
        z = None   # cache written before a meta column was added: rebuild it from the files
    if z is not None:
        cols = {k: z["p_" + k] for k in PARTICLE_COLUMNS}
        meta = {k: z["m_" + k] for k in META_COLUMNS}
        acc = {k[2:]: z[k].tolist() for k in z.files if k.startswith("a_")}
        return Samples(cols, z["offsets"], meta, str(z["view"]), acc)
    chunks = {k: [] for k in PARTICLE_COLUMNS}
    meta = {k: [] for k in META_COLUMNS}
    counts = []
    acc = None
    for path in paths:
        with SFDataset(path) as d:
            acc = d.acceptance()
            for i in range(len(d)):
                p = d.event(i, view=view)
                for k in PARTICLE_COLUMNS:
                    chunks[k].append(p[k])
                counts.append(len(p["px"]))
                for k in META_COLUMNS:
                    meta[k].append(d.table[k][i])
    cols = {k: np.concatenate(v) for k, v in chunks.items()}
    meta = {k: np.asarray(v) for k, v in meta.items()}
    offsets = np.r_[0, np.cumsum(counts)].astype(np.int64)
    s = Samples(cols, offsets, meta, view, acc)
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        tmp = str(cache) + ".%d.tmp.npz" % os.getpid()   # atomic: concurrent jobs never read a half-written cache
        np.savez(tmp, offsets=offsets, view=view, **{"p_" + k: v for k, v in cols.items()},
                 **{"m_" + k: v for k, v in meta.items()}, **{"a_" + k: np.asarray(v) for k, v in acc.items()})
        os.replace(tmp, cache)
    return s


def detectable_mask(p, acceptance):
    """Same selection as ``SFDataset.event(view='detectable')``, for particle dicts modified in memory (injected controls)."""
    pt = np.hypot(p["px"].astype(np.float64), p["py"].astype(np.float64))
    y = rapidity(p["E"], p["pz"])
    a = acceptance
    return (~np.isin(p["pdg"], a["drop_pdg"]) & (np.abs(y) <= a["y_max"]) & (pt >= a["pt_min"]) & (pt <= a["pt_max"]))
