"""Tests of stage 2b: N-event combination, truth statistics, Siamese training, physics runs, summarizer, launcher lock, job list."""
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "scripts"))
from sfml import baselines, convert, io, learn2, models, physics, variants  # noqa: E402
from test_sfml import toy_event, needs_data  # noqa: E402
from test_stage2 import FAKE  # noqa: E402

CPU = torch.device("cpu")


# ---------------------------------------------------------------- N-event combination
def test_draw_tuples_use_distinct_states():
    states = np.repeat(np.arange(8), 3)
    s = (2.0 ** states)                                   # a sum of values of distinct states has popcount N
    out = physics.draw_tuples(s, states, 3, 200, np.random.default_rng(0))
    assert len(out) == 200 and all(bin(int(v)).count("1") == 3 for v in out)
    assert physics.draw_tuples(s, states, 9, 10, np.random.default_rng(0)) is None
    np.testing.assert_array_equal(physics.draw_tuples(s, states, 1, 10, np.random.default_rng(0)), s)


def test_accuracy_vs_n_grows_with_n_and_nan_when_too_few_states():
    r = np.random.default_rng(1)
    n = 600
    y = np.tile([0, 1], n // 2)
    states = np.repeat(np.arange(n // 6), 6)
    fold = states % 3
    s = r.normal(0, 1, n) + 0.4 * (2 * y - 1)               # weak per-event LLR-like score
    res = physics.accuracy_vs_n(y, s, states, fold, ns=(1, 2, 5, 20, 500), n_draws=400, seed=3)
    m = {k: physics.mean_sem([v["auc_folds"]])[0] for k, v in res.items()}
    assert m[1] < m[2] < m[5] < m[20] and m[20] > 0.9
    assert 0.5 < np.mean(res[20]["acc_folds"]) <= 1
    assert all(np.isnan(res[500]["auc_folds"]))             # no fold has 500 states
    assert abs(m[1] - physics.mean_sem([[float(__import__("sklearn.metrics").metrics.roc_auc_score(y[fold == j], s[fold == j])) for j in range(3)]])[0]) < 1e-12


def test_mean_sem():
    m, e, n = physics.mean_sem([[0.5, 0.7], [0.7, 0.9]])
    assert np.isclose(m, 0.7) and np.isclose(e, np.std([0.6, 0.8], ddof=1) / np.sqrt(2)) and n == 2


# ---------------------------------------------------------------- score vs truth
def test_truth_analysis_detects_tracking_and_handles_single_class_bins():
    r = np.random.default_rng(2)
    n = 2000
    y = r.integers(0, 2, n)
    truth = np.where(y == 1, r.gamma(6, 1.0, n), r.gamma(2, 1.0, n))
    fold = r.integers(0, 4, n)
    tracking = truth + r.normal(0, 1, n)
    res = physics.truth_analysis(y, tracking, truth, fold, n_bins=4)
    assert np.nanmean(res["spearman_1"]) > 0.4 and np.nanmean(res["spearman_0"]) > 0.4
    auc1 = np.nanmean([[b["auc"] for b in row] for row in res["bins_1"]], axis=0)
    assert auc1[-1] > auc1[0] and len(res["bins_1"]) == 4 and len(res["bins_0"]) == 4
    blind = physics.truth_analysis(y, r.normal(0, 1, n), truth, fold, n_bins=4)
    assert abs(np.nanmean(blind["spearman_1"])) < 0.15
    assert all(set(b) >= {"n1", "n0", "auc"} for row in res["bins"] for b in row)         # pooled bins may be single-class: AUC NaN, not an error
    one = physics.truth_analysis(np.ones(20, int), r.normal(0, 1, 20), r.normal(0, 1, 20), np.zeros(20, int), 4)
    assert all(np.isnan(b["auc"]) for b in one["bins"][0])


def test_pair_truth_spearman():
    f = np.repeat([0, 1], 50)
    d = np.random.default_rng(0).normal(0, 1, 100)
    assert physics.pair_truth_spearman(d * 3, d + 5, np.full(100, 5.0), f) == pytest.approx([1.0, 1.0])


def test_parity_labels():
    np.testing.assert_array_equal(physics.parity_labels([0, 1, 2, 3, 4]), [0, 1, 0, 1, 0])


# ---------------------------------------------------------------- baselines on the extended summary features
def test_extended_features():
    ev = toy_event(n=120, n_p=30)
    f = baselines.features_ext(ev)
    assert f.shape == (len(baselines.EXT_NAMES),) == (25,) and np.all(np.isfinite(f))
    names = baselines.EXT_NAMES
    assert f[names.index("n_particles")] == 120 and f[names.index("n_p")] == 30
    assert f[names.index("B_net")] == ev["baryon"].sum() and f[names.index("Q_net")] == ev["charge"].sum()
    empty = {k: v[:0] for k, v in ev.items()}
    assert np.all(np.isfinite(baselines.features_ext(empty)))


# ---------------------------------------------------------------- Siamese training in the device-resident loop
def _pair_store(n=40, seed=0):
    r = np.random.default_rng(seed)
    feats = []
    for i in range(n):
        ev = toy_event(n=30, n_p=12 + 8 * (i % 2), seed=seed + i)     # class 1 = more protons
        feats.append(convert.to_features_pid(ev, r, "all", True))
    return learn2.CloudStore(feats, CPU), np.arange(n) % 2


def test_pair_logit_is_antisymmetric_and_trains():
    store, y = _pair_store()
    flags = variants.resolve("V1")[1]
    cfg = dict(learn2.DEFAULT, epochs=2, threads=2, batch=8, eval_batch=16)
    pos, neg = np.nonzero(y == 1)[0], np.nonzero(y == 0)[0]
    pairs = np.array([(p, q) for p, q in zip(pos, neg)])
    lab = np.ones(len(pairs), dtype=int)
    model, hist, info = learn2.fit(store, (pairs, lab), (pairs, lab), cfg, flags, 0, pairs=True)
    assert len(hist) == 2 and np.isfinite(hist[0]["train_loss"]) and info["params"] > 0
    a = learn2.predict_pairs(model, store, pairs, cfg)
    b = learn2.predict_pairs(model, store, pairs[:, ::-1], cfg)
    np.testing.assert_allclose(a, -b, atol=1e-5)
    s = learn2.predict(model, store, np.arange(len(store)), cfg)
    np.testing.assert_allclose(a, s[pairs[:, 0]] - s[pairs[:, 1]], atol=1e-5)


# ---------------------------------------------------------------- io: truth column and old caches
@needs_data
def test_truth_column_loaded_and_old_cache_rebuilt(tmp_path):
    files = io.files(str(ROOT / "data" / "pilot_s1"))[:1]
    cache = tmp_path / "c.npz"
    S = io.load(files, "all", cache=cache)
    assert "truth_enh7" in S.meta and np.all(S.meta["truth_enh7"] > 0)
    z = dict(np.load(cache))
    del z["m_truth_enh7"]
    np.savez(cache, **z)                                           # a cache written before the column existed
    S2 = io.load(files, "all", cache=cache)
    np.testing.assert_array_equal(S.meta["truth_enh7"], S2.meta["truth_enh7"])
    assert "m_truth_enh7" in np.load(cache).files


# ---------------------------------------------------------------- physics task end to end (pilot subset, CPU)
def run_physics(out, *extra, cache=None):
    cmd = [sys.executable, str(ROOT / "run_stage2.py"), "physics", "--states", "30", "--epochs", "1", "--seeds", "1", "--threads", "2", "--out", str(out),
           "--cache-dir", str(cache or out / "cache"), "--device", "cpu", "--eps-sw", "4", "--n-events", "1", "2", "3", *extra]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-2500:]
    return r


@needs_data
def test_physics_unpaired_end_to_end_and_fold_grouping(tmp_path):
    run_physics(tmp_path, "--variant", "V3", "--eos-a", "two_phase", "--eos-b", "maxwell", "--mode", "unpaired")
    res = json.loads((tmp_path / "physics_V3_two_phase_vs_maxwell_sw4_unpaired.json").read_text())
    assert res["task"] == "physics" and res["mode"] == "unpaired" and res["n_rows"] == 30 * 5 * 2 and res["n_class1"] == 150
    s = res["seeds"]["1"]
    for m in ("PET2", "count_pair_gbdt", "proton_count_gbdt", "summary_gbdt"):
        r = s[m]
        assert len(r["fold_auc"]) == 5 and np.isclose(r["auc"], np.mean(r["fold_auc"]))
        assert set(r["nevents"]) == {"1", "2", "3"} and len(r["truth"]["bins_1"]) == 5 and len(r["truth"]["spearman_1"]) == 5
        assert np.isclose(np.mean(r["nevents"]["1"]["auc_folds"]), r["auc"])        # N = 1 is the per-sample per-fold AUC
    z = np.load(tmp_path / "physics_V3_two_phase_vs_maxwell_sw4_unpaired_scores.npz")
    st, fo, y = z["seed1__state"], z["seed1__fold"], z["seed1__y"]
    for u in np.unique(st):                                                       # grouped by initial state: one fold, both EoS, all samples
        m = st == u
        assert len(np.unique(fo[m])) == 1 and m.sum() == 10 and y[m].sum() == 5
    assert "seed1__truth_enh7" in z.files


@needs_data
def test_physics_paired_parity_shuffled(tmp_path):
    run_physics(tmp_path, "--variant", "V0", "--mode", "paired", "--eos-a", "two_phase", "--eos-b", "crossover", "--pairs-per-state", "3")
    r = json.loads((tmp_path / "physics_V0_two_phase_vs_crossover_sw4_paired.json").read_text())["seeds"]["1"]
    assert set(r) >= {"PET2", "count_pair_logreg", "proton_count_logreg", "summary_logreg", "history"} and len(r["PET2"]["fold_auc"]) == 5
    assert len(r["PET2"]["spearman_logit_vs_truth_diff"]) == 5
    z = np.load(tmp_path / "physics_V0_two_phase_vs_crossover_sw4_paired_scores.npz")
    assert len(z["seed1__PET2"]) == 30 * 25                                        # all K x K pairs of every state are tested exactly once
    run_physics(tmp_path, "--variant", "V1", "--mode", "unpaired", "--control", "parity", "--eos-a", "maxwell", "--eos-b", "maxwell")
    p = json.loads((tmp_path / "physics_V1_maxwell_sw4_unpaired_parity.json").read_text())
    assert p["control"] == "parity" and p["n_rows"] == 150 and p["n_class1"] == 2 * 30    # samples 1 and 3 of 0..4
    run_physics(tmp_path, "--variant", "V1", "--mode", "unpaired", "--control", "shuffled", "--eos-a", "two_phase", "--eos-b", "maxwell")
    assert (tmp_path / "physics_V1_two_phase_vs_maxwell_sw4_unpaired_shuffled.json").exists()


@needs_data
def test_physics_rejects_same_eos_without_parity(tmp_path):
    cmd = [sys.executable, str(ROOT / "run_stage2.py"), "physics", "--eos-a", "maxwell", "--eos-b", "maxwell", "--out", str(tmp_path), "--cache-dir", str(tmp_path),
           "--device", "cpu", "--epochs", "1"]
    assert subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT).returncode != 0


@needs_data
def test_physics_rows_identical_for_every_variant_and_truth_is_never_an_input(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(); b.mkdir()
    args = ("--eos-a", "two_phase", "--eos-b", "maxwell", "--mode", "unpaired", "--only-folds", "0")
    run_physics(a, "--variant", "V0", *args)
    run_physics(a, "--variant", "V3", *args)
    f0 = json.loads((a / "physics_V0_two_phase_vs_maxwell_sw4_unpaired.json").read_text())["seeds"]["1"]["count_pair_gbdt"]["fold_auc"]
    f3 = json.loads((a / "physics_V3_two_phase_vs_maxwell_sw4_unpaired.json").read_text())["seeds"]["1"]["count_pair_gbdt"]["fold_auc"]
    assert len(f0) == 1 and f0 == f3
    # permute the truth column of the event cache: every score must stay identical (truth only enters the evaluation statistics)
    cache = a / "cache"
    name = next(cache.glob("*_all.npz")).name
    z = dict(np.load(cache / name))
    z["m_truth_enh7"] = np.random.default_rng(0).permutation(z["m_truth_enh7"])
    (b / "cache").mkdir()
    np.savez(b / "cache" / name, **z)
    run_physics(b, "--variant", "V3", *args, cache=b / "cache")
    za = np.load(a / "physics_V3_two_phase_vs_maxwell_sw4_unpaired_scores.npz")
    zb = np.load(b / "physics_V3_two_phase_vs_maxwell_sw4_unpaired_scores.npz")
    for key in ("seed1__PET2", "seed1__summary_gbdt", "seed1__count_pair_gbdt"):
        np.testing.assert_allclose(za[key], zb[key], atol=1e-5)
    assert not np.allclose(za["seed1__truth_enh7"], zb["seed1__truth_enh7"])


# ---------------------------------------------------------------- summarizer
@needs_data
def test_physics_summary_tables_and_figures(tmp_path):
    for v in ("V0", "V3"):
        run_physics(tmp_path, "--variant", v, "--mode", "unpaired", "--eos-a", "two_phase", "--eos-b", "maxwell")
    run_physics(tmp_path, "--variant", "V3", "--mode", "paired", "--eos-a", "two_phase", "--eos-b", "maxwell", "--pairs-per-state", "3")
    run_physics(tmp_path, "--variant", "V3", "--mode", "unpaired", "--control", "shuffled", "--eos-a", "two_phase", "--eos-b", "maxwell")
    out = subprocess.run([sys.executable, str(ROOT / "summarize_stage2.py"), str(tmp_path), "--out", str(tmp_path / "phys")], capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr[-2000:]
    for needle in ("AUC, unpaired", "AUC, paired", "Controls", "Combining N events", "truth_enh7", "summary GBDT", "two_phase vs maxwell"):
        assert needle in out.stdout, needle
    for suffix in ("_auc.png", "_nevents.png", "_truth.png"):
        assert (tmp_path / ("phys" + suffix)).stat().st_size > 5000
    assert (tmp_path / "phys.md").exists()


def _fake_physics_run(variant, pair, sw, mode, n_models=("count_pair_gbdt",)):
    f = lambda a: dict(fold_auc=[a, a + 0.02, a - 0.02], auc=a, nevents={str(n): dict(auc_folds=[a] * 3, acc_folds=[a] * 3) for n in (1, 2)},
                       truth=dict(n_bins=2, spearman_1=[0.1] * 3, spearman_0=[0.0] * 3, bins_1=[[dict(auc=a)] * 2] * 3, bins_0=[[dict(auc=a)] * 2] * 3))
    return dict(task="physics", variant=variant, eos_a=pair[0], eos_b=pair[1], eps_sw=sw, mode=mode, control="signal", models=["PET2", *n_models], n_rows=10,
                n_states=2, args=dict(n_draws=10), seeds={"1": {"PET2": f(0.7), **{m: f(0.6) for m in n_models}}})


def test_physics_figure_legend_lists_curves_missing_from_the_first_panel():
    import summarize_stage2 as S
    runs = [_fake_physics_run("V3", ("two_phase", "maxwell"), 2, "unpaired"), _fake_physics_run("V5", ("two_phase", "maxwell"), 4, "unpaired")]
    G = S.physics_gather(runs)
    figs = S.physics_figures(G, str(Path(__import__("tempfile").mkdtemp()) / "x"))
    for name, fig in figs.items():
        texts = [t.get_text() for t in fig.legends[0].get_texts()]
        assert "V3" in texts and "V5" in texts and "pair-count GBDT" in texts, (name, texts)


def test_gate_figure_legend_is_the_union_of_all_panels(tmp_path):
    import summarize_stage2 as S

    def run(variant, sigma):
        c = dict(fold_auc=[0.9, 0.9, 0.9], auc=0.9)
        return dict(task="gate", variant=variant, sigma=sigma, control="signal", f_grid=[0.05], seeds={"1": {"PET2": {"0.05": c}, "count_pair_gbdt": {"0.05": c}}},
                    params=1, epoch_seconds=1.0, n_rows=1, n_states=1, name=variant)
    G = S.gather([run("V1", 0.05), run("V1", 0.2), run("V5", 0.2)])      # V5 exists in the second panel only
    fig = S.figure(G, str(tmp_path / "g.png"))
    texts = [t.get_text() for t in fig.legends[0].get_texts()]
    assert "V5" in texts and "V1" in texts and "pair-count GBDT" in texts


# ---------------------------------------------------------------- launcher: lock and task word
def write_runner(tmp_path):
    fake = tmp_path / "fake.py"
    fake.write_text(FAKE)
    return fake


def start(tmp_path, jobs, out="out", wait=True, **env):
    fake = write_runner(tmp_path)
    jl = tmp_path / ("jobs_%s.txt" % out)
    jl.write_text(jobs)
    e = dict(os.environ, RUNNER="%s %s" % (sys.executable, fake), GPUS="1", JOBS_PER_GPU="2", CORES="2", SFML_DATA=str(tmp_path / "data"), **env)
    cmd = ["bash", str(ROOT / "scripts" / "stage2_node.sh"), str(jl), str(tmp_path / out)]
    if wait:
        return subprocess.run(cmd, capture_output=True, text=True, env=e)
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=e)


def test_launcher_refuses_second_launch_on_the_same_outdir_and_keeps_outputs(tmp_path):
    jobs = "".join("--variant V0 --sleep 2.5 --name slow%d\n" % k for k in range(2))
    first = start(tmp_path, jobs, wait=False)
    lock = tmp_path / "out" / ".lock"
    for _ in range(100):
        if lock.exists() and (tmp_path / "out" / ".claims").exists():
            break
        time.sleep(0.1)
    assert lock.exists() and lock.read_text().split()[0] == str(first.pid)
    time.sleep(0.5)
    second = start(tmp_path, jobs + "--name other\n")
    assert second.returncode == 3 and "refusing to start" in second.stderr
    assert (tmp_path / "out" / ".claims").exists() and (tmp_path / "out" / "logs").exists()       # nothing of the first launch was touched
    assert lock.exists() and lock.read_text().split()[0] == str(first.pid)
    out, err = first.communicate(timeout=60)
    assert first.returncode == 0, err
    assert sorted(p.stem for p in (tmp_path / "out").glob("slow*.json")) == ["slow0", "slow1"] and not (tmp_path / "out" / "other.json").exists()
    assert not lock.exists()                                                                       # removed on exit


def test_launcher_replaces_a_stale_lock_and_refuses_a_foreign_host_lock(tmp_path):
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    (tmp_path / "out").mkdir()
    host = subprocess.run(["hostname"], capture_output=True, text=True).stdout.strip() or "host"
    (tmp_path / "out" / ".lock").write_text("%d %s\n" % (dead.pid, host))
    r = start(tmp_path, "--variant V0 --name a\n")
    assert r.returncode == 0 and "stale lock" in r.stderr and (tmp_path / "out" / "a.json").exists() and not (tmp_path / "out" / ".lock").exists()
    (tmp_path / "out" / ".lock").write_text("1 some-other-node\n")
    r = start(tmp_path, "--variant V0 --name b\n")
    assert r.returncode == 3 and "another host" in r.stderr and not (tmp_path / "out" / "b.json").exists()
    assert (tmp_path / "out" / ".lock").exists()                                                   # not ours: left alone


def test_launcher_removes_lock_when_a_job_fails_and_on_term(tmp_path):
    r = start(tmp_path, "--name bad --fail\n")
    assert r.returncode == 0 and not (tmp_path / "out" / ".lock").exists()
    p = start(tmp_path, "--variant V0 --sleep 20 --name long\n", out="out2", wait=False)
    lock = tmp_path / "out2" / ".lock"
    for _ in range(100):
        if lock.exists():
            break
        time.sleep(0.1)
    assert lock.exists()
    p.terminate()
    p.wait(timeout=30)
    assert not lock.exists()


def test_launcher_passes_the_task_word_of_a_job_line(tmp_path):
    r = start(tmp_path, "physics --variant V3 --name ph\n--variant V0 --name ga\ngate --variant V1 --name gb\n")
    assert r.returncode == 0, r.stderr
    got = {p.stem: json.loads(p.read_text())["task"] for p in (tmp_path / "out").glob("*.json")}
    assert got == {"ph": "physics", "ga": "gate", "gb": "gate"}


@needs_data
def test_launcher_with_the_real_runner_on_one_physics_line(tmp_path):
    line = ("physics --variant V3 --eos-a two_phase --eos-b maxwell --eps-sw 4 --mode unpaired --data $SFML_DATA --states 20 --epochs 1 --seeds 1 "
            "--n-events 1 2 --device cpu --name real_phys\n")
    jl = tmp_path / "jobs.txt"
    jl.write_text(line)
    e = dict(os.environ, PYTHON=sys.executable, GPUS="1", JOBS_PER_GPU="1", CORES="2", SFML_DATA=str(ROOT / "data" / "pilot_s1"), SFML_TAG="pilot_s1")
    r = subprocess.run(["bash", str(ROOT / "scripts" / "stage2_node.sh"), str(jl), str(tmp_path / "out")], capture_output=True, text=True, env=e)
    status = (tmp_path / "out" / "status.txt").read_text()
    assert r.returncode == 0 and "DONE real_phys" in status, status + (tmp_path / "out" / "logs" / "real_phys.log").read_text()[-2000:]
    res = json.loads((tmp_path / "out" / "real_phys.json").read_text())
    assert res["task"] == "physics" and res["variant"] == "V3" and not (tmp_path / "out" / ".lock").exists()


# ---------------------------------------------------------------- shipped job list
def test_physics_job_list_is_consistent_and_ordered():
    import estimate_node_hours as E
    from run_stage2 import build_parser
    path = ROOT / "configs" / "stage2b_physics_jobs.txt"
    lines = [ln for ln in path.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    names = [re.search(r"--name (\S+)", ln).group(1) for ln in lines]
    assert len(lines) == 29 and len(set(names)) == 29 and all("--out" not in ln and ln.startswith("physics ") for ln in lines)
    parsed = [build_parser().parse_args(shlex.split(ln.replace("$SFML_DATA", "/data") + " --out /tmp/x")) for ln in lines]
    for a in parsed:
        variants.resolve(a.variant, a.base, a.set)
    sig = [a for a in parsed if a.control == "signal"]
    assert len(sig) == 25                                              # 24 signal jobs + the V0 reference
    combos = {(a.eos_a, a.eos_b, a.eps_sw, a.variant, a.mode) for a in sig if a.variant != "V0"}
    want = {(p[0], p[1], sw, v, m) for p in (("two_phase", "maxwell"), ("two_phase", "crossover"), ("maxwell", "crossover")) for sw in (2.0, 4.0)
            for v in ("V3", "V5") for m in ("unpaired", "paired")}
    assert combos == want
    assert [(a.variant, a.eos_a, a.eos_b, a.eps_sw) for a in parsed[:2]] == [("V3", "two_phase", "maxwell", 4.0), ("V3", "two_phase", "maxwell", 2.0)]
    assert all(a.variant == "V3" and a.eos_a == "two_phase" and a.eos_b == "maxwell" for a in parsed[:4])
    assert [a.variant for a in parsed if a.variant == "V0" and a.control == "signal"] == ["V0"]
    shuf = [a for a in parsed if a.control == "shuffled"]
    assert len(shuf) == 3 and all(a.variant == "V3" and a.mode == "unpaired" and a.eps_sw == 2.0 and len(a.seeds) == 5 for a in shuf)
    assert len([a for a in parsed if a.control == "parity"]) == 1
    n, nodeh, _ = E.estimate(path)
    assert n == 29 and re.search(r"Estimated cost: %.1f node-hours" % nodeh, path.read_text())


def test_physics_rows_accept_full_dataset_labels():
    """The 2x2 sampling-table test uses labels such as two_phase_Tcrossover: they must be selectable next to the short names."""
    import types
    import run_stage2
    lab = np.array(["table_two_phase"] * 4 + ["two_phase_Tcrossover"] * 4)
    meta = dict(eos_label=lab, eps_sw=np.full(8, 4.0), state_id=np.repeat([0, 1], 4) % 2, sample=np.tile([0, 1], 4), truth_enh7=np.ones(8))

    class A:
        pass
    A.meta = meta
    A.select = lambda self=None, eos=None, eps_sw=None: np.nonzero(np.isin(lab, [run_stage2.io.EOS.get(e, e) for e in np.atleast_1d(eos)]))[0]
    a = types.SimpleNamespace(eos_a="two_phase_Tcrossover", eos_b="two_phase", control="signal", eps_sw=4.0, states=0)
    rows, y = run_stage2.physics_rows(A, a)[:2]
    assert len(rows) == 8 and y.sum() == 4 and (y == (lab[rows] == "two_phase_Tcrossover")).all()
    a.eos_a = "no_such_label"
    with pytest.raises(ValueError, match="unknown EoS"):
        run_stage2.physics_rows(A, a)
    a.eos_a, a.eos_b = "two_phase", "table_two_phase"   # aliases of one dataset label must be rejected, not run as a one-class task
    with pytest.raises(ValueError, match="resolve to the same dataset label"):
        run_stage2.physics_rows(A, a)
