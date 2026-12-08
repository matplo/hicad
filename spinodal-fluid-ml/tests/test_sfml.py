"""Unit tests for sfml. Tests that need the pilot dataset are skipped when data/pilot_s1 is absent."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sfml import baselines, controls, convert, folds, io  # noqa: E402
from sfdata import SFDataset  # noqa: E402

DATA = ROOT / "data" / "pilot_s1"
needs_data = pytest.mark.skipif(not any(DATA.rglob("*.h5")) if DATA.exists() else True, reason="pilot dataset not present")


def toy_event(n=300, n_p=80, seed=0):
    r = np.random.default_rng(seed)
    pdg = np.r_[np.full(n_p, 2212), r.choice([211, -211, 321, 2112, 111], n - n_p)].astype(np.int32)
    mass = np.where(np.abs(pdg) == 2212, 0.938, np.where(np.abs(pdg) == 321, 0.494, 0.14)).astype(np.float32)
    p = r.normal(0, 0.4, size=(n, 3)).astype(np.float32)
    E = np.sqrt(mass ** 2 + (p ** 2).sum(1)).astype(np.float32)
    charge = np.select([pdg == 2212, pdg == 211, pdg == -211, pdg == 321], [1, 1, -1, 1], 0).astype(np.int32)
    baryon = (np.abs(pdg) == 2212).astype(np.int32) + (pdg == 2112)
    return dict(px=p[:, 0], py=p[:, 1], pz=p[:, 2], E=E, mass=mass, pdg=pdg, charge=charge, baryon=baryon.astype(np.int32))


# ---------------------------------------------------------------- grouped folds
def test_grouped_folds_never_share_state():
    r = np.random.default_rng(1)
    states = np.repeat(np.arange(100), 30)[r.permutation(3000)]
    seen_test = []
    for j, tr, va, te in folds.splits(states, k=5, seed=3):
        assert folds.check_disjoint(states, tr, va, te)
        assert len(tr) + len(va) + len(te) == len(states)
        seen_test.append(set(states[te].tolist()))
    assert set().union(*seen_test) == set(range(100))
    assert all(len(seen_test[a] & seen_test[b]) == 0 for a in range(5) for b in range(a + 1, 5))


def test_fold_sizes_balanced():
    f = folds.state_folds(np.repeat(np.arange(103), 2), k=5)
    sizes = np.bincount(f) // 2
    assert sizes.max() - sizes.min() <= 1


# ---------------------------------------------------------------- permutation invariance of the model input
def _sorted_rows(x):
    return x[np.lexsort(x.T[::-1])]


def test_permutation_does_not_change_input_statistics():
    ev = toy_event()
    perm = np.random.default_rng(5).permutation(len(ev["px"]))
    ev2 = {k: v[perm] for k, v in ev.items()}
    x1 = convert.to_features(ev, np.random.default_rng(0))
    x2 = convert.to_features(ev2, np.random.default_rng(1))
    np.testing.assert_array_equal(_sorted_rows(x1), _sorted_rows(x2))
    np.testing.assert_allclose(x1.mean(0), x2.mean(0), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(x1.std(0), x2.std(0), rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(baselines.features(ev), baselines.features(ev2))


def test_to_features_shuffles_stored_order():
    ev = toy_event()
    x = convert.to_features(ev, np.random.default_rng(0))
    x_stored = convert.omni_features(convert.p4(ev), np.zeros(len(ev["px"]), np.int8), "ideal")
    assert not np.array_equal(x, x_stored)          # order differs from the stored one ...
    np.testing.assert_array_equal(_sorted_rows(x), _sorted_rows(x_stored))   # ... content does not


def test_model_output_permutation_invariant():
    torch = pytest.importorskip("torch")
    from sfml import learn
    model = learn.make_model(dict(learn.DEFAULT), 0).eval()
    ev = toy_event(n=120, n_p=30)
    x = convert.to_features(ev, np.random.default_rng(0))
    xp = x[np.random.default_rng(2).permutation(len(x))]
    s1 = learn._score(model, [x], torch.device("cpu"))
    s2 = learn._score(model, [xp], torch.device("cpu"))
    assert abs(float((s1 - s2).detach())) < 1e-4


# ---------------------------------------------------------------- injected-clump control
def test_move_protons_conserves_content():
    ev = toy_event()
    out = controls.move_protons(ev, 0.25, 0.05, k=2, rng=np.random.default_rng(0))
    for key in ("pdg", "charge", "baryon", "mass"):
        np.testing.assert_array_equal(out[key], ev[key])
    moved = np.nonzero(out["px"] != ev["px"])[0]
    assert len(moved) == 20 and np.all(ev["pdg"][moved] == 2212)
    m2 = out["E"] ** 2 - out["px"] ** 2 - out["py"] ** 2 - out["pz"] ** 2
    np.testing.assert_allclose(np.sqrt(m2[moved]), 0.938, rtol=1e-3)
    assert baselines.pair_counts(out)[0] > baselines.pair_counts(ev)[0]   # clumping raises small-q pair counts


def test_move_protons_f0_is_identity():
    ev = toy_event()
    out = controls.move_protons(ev, 0.0, 0.05, rng=np.random.default_rng(0))
    for key in ev:
        np.testing.assert_array_equal(out[key], ev[key])


# ---------------------------------------------------------------- dataset checks (need the pilot files)
@needs_data
def test_particle_counts_match_event_table():
    paths = io.files(DATA)[:2]
    S = io.load(paths, "all")
    assert np.array_equal(S.n_view(), S.meta["n_particles"])
    for i in range(0, len(S), 37):
        ev = S.event(i)
        assert (ev["pdg"] == 2212).sum() == S.meta["n_p"][i]
        assert (ev["pdg"] == -2212).sum() == S.meta["n_pbar"][i]
        assert ev["baryon"].sum() == S.meta["B_net"][i] and ev["charge"].sum() == S.meta["Q_net"][i]


@needs_data
def test_detectable_mask_matches_sfdata():
    path = io.files(DATA)[0]
    A = io.load([path], "all")
    with SFDataset(path) as d:
        for i in range(0, len(d), 41):
            q = d.event(i, view="detectable")
            ev = A.event(i)
            m = io.detectable_mask(ev, A.acceptance)
            np.testing.assert_array_equal(ev["px"][m], q["px"])
            np.testing.assert_array_equal(ev["pdg"][m], q["pdg"])


@needs_data
def test_no_forbidden_columns_in_inputs():
    S = io.load(io.files(DATA)[:1], "detectable")
    assert "origin" not in S.columns
    assert set(S.columns) == set(io.PARTICLE_COLUMNS)


def test_fit_runs_one_epoch():
    """fit() must build its optimiser and complete a training epoch on synthetic (n, 4) feature arrays (no dataset needed)."""
    torch = pytest.importorskip("torch")  # noqa: F841
    from sfml import learn
    r = np.random.default_rng(0)
    X = [np.c_[r.normal(0, 1, (n, 1)), r.uniform(-np.pi, np.pi, (n, 1)), r.normal(0, 1, (n, 2))].astype(np.float32)
         for n in r.integers(20, 40, 16)]
    rows, labels = np.arange(16), np.tile([0, 1], 8).astype(np.int64)  # alternating, so train and val both contain both classes
    cfg = dict(learn.DEFAULT, epochs=1, threads=1, batch=8)
    model, hist = learn.fit(X, (rows[:12], labels[:12]), (rows[12:], labels[12:]), cfg, seed=0)
    assert len(hist) == 1
