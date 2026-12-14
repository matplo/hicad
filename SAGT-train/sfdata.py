#!/usr/bin/env python3
"""Minimal, standalone reader for spinodal-fluid datasets (HDF5, schema "spf_pipeline_dataset", version 1).

Needs only numpy and h5py. One file = one chunk of initial states; every row of the event table is one *sample*
(one Cooper-Frye particle sample of one fluid event, after the SMASH afterburner).

    from sfdata import SFDataset
    with SFDataset("e3_central_1000x3_sw2_4_chunk0000.h5") as d:
        idx = d.select(eos="table_two_phase", eps_sw=2, split="train")
        p = d.event(idx[0], view="detectable")      # dict of numpy arrays: px py pz E mass pdg charge baryon origin
        X, mask = d.point_cloud(idx[:64], view="detectable", max_particles=512)   # (64, 512, 4) [px, py, pz, pdg], mask (64, 512)

Command line: python sfdata.py FILE.h5 [FILE2.h5 ...]   -> prints a summary of each file.
"""
import json
import sys

import h5py
import numpy as np

SPLIT_NAMES = ["train", "val", "test"]
PARTICLE_FLOATS = ["px", "py", "pz", "E", "mass"]
PARTICLE_INTS = ["pdg", "charge", "baryon", "origin"]
ORIGIN_NAMES = {0: "thermal", 1: "corona", 2: "afterburner (mixed ancestry or produced)", 3: "unknown"}
DEFAULT_ACCEPTANCE = {"y_max": 1.0, "pt_min": 0.05, "pt_max": 3.0, "drop_pdg": [2112, -2112, 111]}


def rapidity(E, pz):
    E = np.asarray(E, dtype=np.float64)
    pz = np.asarray(pz, dtype=np.float64)
    return 0.5 * np.log(np.maximum(E + pz, 1e-30) / np.maximum(E - pz, 1e-30))


class SFDataset:
    """Read one dataset file. The event table is loaded into memory; particles are read per event on demand."""

    def __init__(self, path):
        self.path = path
        self.f = h5py.File(path, "r")
        if self.f.attrs.get("schema") != "spf_pipeline_dataset" or int(self.f.attrs["schema_version"]) != 1:
            raise ValueError("%s: not a spinodal-fluid dataset of schema version 1" % path)
        ev = self.f["events"]
        self.table = {k: ev[k][()] for k in ev}
        for k in ("eos_label", "unit"):
            if k in self.table:
                self.table[k] = np.array([s.decode() if isinstance(s, bytes) else s for s in self.table[k]])
        self.attrs = {k: _maybe_json(v) for k, v in self.f.attrs.items()}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def close(self):
        self.f.close()

    def __len__(self):
        return len(self.table["offset"])

    def select(self, split=None, eos=None, eps_sw=None, state_ids=None):
        """Row indices with the given split ('train'/'val'/'test'), EoS label, switching density [eps_s] and/or initial-state ids."""
        m = np.ones(len(self), dtype=bool)
        if split is not None:
            m &= self.table["split"] == SPLIT_NAMES.index(split)
        if eos is not None:
            m &= self.table["eos_label"] == eos
        if eps_sw is not None:
            m &= np.isclose(self.table["eps_sw"], eps_sw)
        if state_ids is not None:
            m &= np.isin(self.table["state_id"], list(state_ids))
        return np.nonzero(m)[0]

    def acceptance(self, **override):
        a = dict(DEFAULT_ACCEPTANCE)
        a.update(self.attrs.get("acceptance") or {})
        a.update(override)
        return a

    def event(self, i, view="all", **acceptance):
        """Particles of row i: dict of arrays px py pz E mass (GeV, collision frame) and pdg charge baryon origin.
        view='all': every final particle; view='detectable': drops acceptance['drop_pdg'] (n, nbar, pi0) and keeps
        |y| <= y_max and pt_min <= pT <= pt_max (defaults 1.0, 0.05, 3.0 GeV; override with keyword arguments)."""
        a, n = int(self.table["offset"][i]), int(self.table["n_particles"][i])
        p = {k: self.f["particles"][k][a:a + n] for k in PARTICLE_FLOATS + PARTICLE_INTS}
        if view == "all":
            return p
        if view != "detectable":
            raise ValueError("view must be 'all' or 'detectable'")
        acc = self.acceptance(**acceptance)
        pt = np.hypot(p["px"].astype(np.float64), p["py"].astype(np.float64))
        y = rapidity(p["E"], p["pz"])
        m = ~np.isin(p["pdg"], acc["drop_pdg"]) & (np.abs(y) <= acc["y_max"]) & (pt >= acc["pt_min"]) & (pt <= acc["pt_max"])
        return {k: v[m] for k, v in p.items()}

    def point_cloud(self, rows, view="detectable", max_particles=512, features=("px", "py", "pz", "pdg"), shuffle_seed=0, **acceptance):
        """Zero-padded array (len(rows), max_particles, len(features)) and a boolean mask of real particles.
        Particles are shuffled inside each event (the stored order is thermal first, corona appended: never use it as a feature)."""
        rng = np.random.default_rng(shuffle_seed)
        X = np.zeros((len(rows), max_particles, len(features)), dtype=np.float32)
        M = np.zeros((len(rows), max_particles), dtype=bool)
        for j, i in enumerate(rows):
            p = self.event(int(i), view, **acceptance)
            order = rng.permutation(len(p["px"]))[:max_particles]
            for c, k in enumerate(features):
                X[j, :len(order), c] = p[k][order]
            M[j, :len(order)] = True
        return X, M

    def labels(self, rows, classes=("table_two_phase", "table_maxwell", "table_crossover")):
        """Integer class label per row from the EoS label (order of `classes`)."""
        lab = self.table["eos_label"][np.asarray(rows)]
        return np.array([classes.index(s) for s in lab], dtype=np.int64)

    def summary(self):
        t = self.table
        lines = ["%s: %d samples, %d initial states, schema v%s" % (self.path, len(self), len(np.unique(t["state_id"])), self.attrs.get("schema_version"))]
        for e in np.unique(t["eos_label"]):
            for sw in np.unique(t["eps_sw"]):
                m = (t["eos_label"] == e) & np.isclose(t["eps_sw"], sw)
                if m.any():
                    lines.append("  %-16s eps_sw=%g: %5d samples, <N_particles>=%.1f, <truth_enh7>=%.2f"
                                 % (e, sw, m.sum(), t["n_particles"][m].mean(), t["truth_enh7"][m].mean()))
        lines.append("  splits: " + ", ".join("%s %d" % (s, (t["split"] == k).sum()) for k, s in enumerate(SPLIT_NAMES)))
        return "\n".join(lines)


def _maybe_json(v):
    if isinstance(v, bytes):
        v = v.decode()
    if isinstance(v, str) and v[:1] in "[{":
        try:
            return json.loads(v)
        except ValueError:
            return v
    return v


if __name__ == "__main__":
    for path in sys.argv[1:]:
        with SFDataset(path) as d:
            print(d.summary())
