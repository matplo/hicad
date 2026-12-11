"""Unit tests for the stage-2 code: species features, azimuth wrapping, model variants, device-resident training, gate script, summarizer."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from sfml import baselines, convert, learn, learn2, models, variants  # noqa: E402
from test_sfml import toy_event, needs_data  # noqa: E402

CPU = torch.device("cpu")


def batch_of(n_events=3, n=40, seed=0, pid=True, n_p=10):
    feats = [convert.to_features_pid(toy_event(n=n, n_p=n_p, seed=seed + i), np.random.default_rng(i), pid=pid) for i in range(n_events)]
    store = learn2.CloudStore(feats, CPU)
    return store.batch(np.arange(n_events))


# ---------------------------------------------------------------- species features and clouds
def test_pid_columns_one_hot_and_charge():
    ev = toy_event(n=100, n_p=20)
    oh = convert.pid_columns(ev)
    assert oh.shape == (100, 8)
    np.testing.assert_array_equal(oh[:, :7].sum(1), 1)
    assert np.all(oh[ev["pdg"] == 2212, 0] == 1) and np.all(oh[ev["pdg"] == 211, 2] == 1) and np.all(oh[ev["pdg"] == 321, 4] == 1)
    assert np.all(oh[ev["pdg"] == 111, 6] == 1) and np.all(oh[ev["pdg"] == 2112, 6] == 1)       # pi0, neutron -> other
    np.testing.assert_array_equal(oh[:, 7], ev["charge"])
    anti = dict(ev, pdg=-ev["pdg"], charge=-ev["charge"])
    assert np.all(convert.pid_columns(anti)[ev["pdg"] == 2212, 1] == 1)                          # pbar


def test_features_without_pid_identical_to_stage1():
    ev = toy_event()
    a = convert.to_features(ev, np.random.default_rng(3))
    b = convert.to_features_pid(ev, np.random.default_rng(3))
    np.testing.assert_array_equal(a, b)
    c = convert.to_features_pid(ev, np.random.default_rng(3), pid=True)
    assert c.shape == (len(a), 12)
    np.testing.assert_array_equal(c[:, :4], a)                      # same permutation, same kinematics; species travel with the particle
    assert np.all(c[:, 4:11].sum(1) == 1)


def test_cloud_selection():
    ev = toy_event(n=200, n_p=50)
    assert len(convert.to_features_pid(ev, np.random.default_rng(0), cloud="proton")) == 50
    ev2 = dict(ev, baryon=np.where(ev["pdg"] == 211, -1, ev["baryon"]).astype(np.int32))
    assert len(convert.to_features_pid(ev2, np.random.default_rng(0), cloud="baryon")) == int((ev2["baryon"] != 0).sum())
    with pytest.raises(ValueError):
        convert.cloud_mask(ev, "kaon")


# ---------------------------------------------------------------- azimuthal wrap
def rotate_all(x, angle):
    y = x.clone()
    y[..., 1] = models.wrap(y[..., 1] + angle)
    return y


def test_wrap_range():
    d = torch.linspace(-20, 20, 1001)
    w = models.wrap(d)
    assert float(w.abs().max()) <= np.pi + 1e-6
    torch.testing.assert_close(torch.cos(w), torch.cos(d), atol=1e-5, rtol=0)


def test_pair_features_invariant_under_common_rotation():
    x, mask = batch_of()
    for angle in (0.7, 2.9, -3.0):
        xr = rotate_all(x, angle) * mask
        ones = (mask[:, :, None, :] & mask[:, None, :, :]).float()
        f0 = models.lhc_pair_features(x[:, :, None], x[:, None, :], ones)
        f1 = models.lhc_pair_features(xr[:, :, None], xr[:, None, :], ones)
        torch.testing.assert_close(f0, f1, atol=2e-4, rtol=1e-4)
        g0, g1 = models.pair_geometry(x, mask), models.pair_geometry(xr, mask)
        torch.testing.assert_close(g0["feat"], g1["feat"], atol=2e-4, rtol=1e-4)
        torch.testing.assert_close(g0["kstar"], g1["kstar"], atol=2e-4, rtol=1e-4)


def test_library_pair_features_are_not_rotation_invariant_but_ours_agree_without_wrap():
    """Documents the pitfall: OmniLearned 0.2.0 get_dr uses the raw phi difference. Away from the wrap point the two agree."""
    from omnilearned.layers import get_dr, get_kt, get_mass
    x, mask = batch_of(n_events=1, n=30)
    ones = (mask[:, :, None, :] & mask[:, None, :, :]).float()
    xi, xj = x[:, :, None].expand(-1, -1, x.shape[1], -1), x[:, None, :].expand(-1, x.shape[1], -1, -1)
    # library vs ours for pairs with |dphi| < pi (no wrap needed)
    close = (xi[..., 1] - xj[..., 1]).abs() < np.pi
    lib = torch.cat([get_mass(xi, xj, ones, True), get_dr(xi, xj, ones, True), get_kt(xi, xj, ones, True)], -1)
    ours = models.lhc_pair_features(xi, xj, ones)
    torch.testing.assert_close(lib[close], ours[close], atol=1e-4, rtol=1e-4)
    # library features change under a common rotation (dphi crosses +-pi), ours do not
    xr = rotate_all(x, 2.0) * mask
    xi2, xj2 = xr[:, :, None].expand(-1, -1, x.shape[1], -1), xr[:, None, :].expand(-1, x.shape[1], -1, -1)
    lib2 = torch.cat([get_mass(xi2, xj2, ones, True), get_dr(xi2, xj2, ones, True), get_kt(xi2, xj2, ones, True)], -1)
    assert float((lib - lib2).abs().max()) > 0.1


def test_kstar_matches_qinv_for_equal_masses():
    ev = toy_event(n=60, n_p=60)                       # only protons
    ev["pz"] = ev["pz"] * 0.3
    ev["E"] = np.sqrt(ev["mass"] ** 2 + ev["px"] ** 2 + ev["py"] ** 2 + ev["pz"] ** 2).astype(np.float32)
    x = torch.from_numpy(convert.to_features_pid(ev, np.random.default_rng(0), pid=True))[None]
    mask = torch.ones(1, x.shape[1], 1, dtype=torch.bool)
    kstar = models.pair_geometry(x, mask)["kstar"][0].double().numpy()
    p4 = np.exp(x[0, :, 3].numpy().astype(np.float64))
    pt = np.exp(x[0, :, 2].numpy().astype(np.float64))
    ph, et = x[0, :, 1].numpy().astype(np.float64), x[0, :, 0].numpy().astype(np.float64)
    P = np.stack([pt * np.cos(ph), pt * np.sin(ph), pt * np.sinh(et)], 1)
    dE, dP = p4[:, None] - p4[None], P[:, None] - P[None]
    qinv = np.sqrt(np.maximum((dP ** 2).sum(-1) - dE ** 2, 0))
    off = ~np.eye(len(p4), dtype=bool)
    np.testing.assert_allclose(kstar[off], 0.5 * qinv[off], atol=2e-3)


# ---------------------------------------------------------------- model variants
def make(name, base=None, overrides=(), seed=0, **cfg_over):
    label, flags = variants.resolve(name, base, overrides)
    cfg = dict(learn2.DEFAULT, model_size=flags["model_size"], **cfg_over)
    return models.make_model(cfg, flags, seed).eval(), flags


def test_v0_is_the_stage1_model():
    ref = learn.make_model(dict(learn.DEFAULT), 7).eval()
    m, flags = make("V0", seed=7)
    assert flags["pid"] is False and flags["cloud"] == "all" and flags["model_size"] == "compact"
    assert list(ref.state_dict()) == list(m.state_dict())
    for (k, a), (_, b) in zip(ref.state_dict().items(), m.state_dict().items()):
        torch.testing.assert_close(a, b, msg=k)
    x, mask = batch_of(pid=False)
    torch.testing.assert_close(ref(x, mask), m(x, mask), atol=1e-6, rtol=1e-5)
    assert models.count_params(ref) == models.count_params(m)


def test_local_embedding_reproduces_library_when_switches_off():
    from omni_wflow.model import periodic_local
    m, _ = make("V0")
    x, mask = batch_of(pid=False)
    block = m.pet.body.local_physics
    a = periodic_local(block, x, mask)
    b = models.local_embedding(block, x, mask, local_int=False, dist=None)
    dphi = models.wrap(x[:, :, None, 1] - x[:, None, :, 1])
    dist = (x[:, :, None, 0] - x[:, None, :, 0]).square() + dphi.square()
    c = models.local_embedding(block, x, mask, local_int=False, dist=dist)
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(a, c, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("name,base", [("V0", None), ("V1", None), ("V2", None), ("V3", None), ("V4", None), ("V4", "V3"), ("V5", None)])
def test_variant_forward_on_cpu(name, base):
    m, flags = make(name, base)
    pid = flags["pid"]
    x, mask = batch_of(pid=pid)
    out = m(x, mask)
    assert out.shape == (3, 2) and torch.isfinite(out).all()
    if name == "V4":
        assert m.spec["dim"] == 128 and m.spec["depth"] == 8
    # permutation invariance of the whole model
    perm = torch.randperm(x.shape[1])
    x2, mask2 = x[:, perm], mask[:, perm]
    torch.testing.assert_close(out, m(x2, mask2), atol=2e-4, rtol=1e-3)


def test_variant_input_widths_and_parameters_differ():
    counts = {n: models.count_params(make(n)[0]) for n in ("V0", "V1", "V2", "V5")}
    assert counts["V0"] < counts["V1"] < counts["V2"]
    assert make("V1")[0].spec["features"] == 12 and make("V0")[0].spec["features"] == 4
    assert make("V2")[0].use_int and make("V2")[0].local_int and not make("V1")[0].use_int
    assert make("V5")[0].pair_bias is not None and make("V5")[0].knn == "kstar"


@pytest.mark.parametrize("name", ["V2", "V3", "V5"])
def test_interaction_variants_are_rotation_invariant(name):
    """The pair interaction must not see the absolute azimuth: with the absolute-phi embedding switched off (phi_input=none) the logits are invariant
    under a common rotation, including rotations that move pairs across the +-pi wrap point."""
    m, _ = make(name, overrides=["phi_input=none"])
    x, mask = batch_of(n_events=2, n=60, n_p=25)
    out = m(x, mask)
    for angle in (0.4, 2.5, -2.2):
        torch.testing.assert_close(out, m(rotate_all(x, angle) * mask, mask), atol=3e-4, rtol=1e-3)


def test_unwrapped_stage1_style_neighbourhood_would_not_be_invariant():
    """Sanity check of the test above: a model whose pair features used the raw azimuth difference would fail it."""
    from omnilearned.layers import get_dr
    x, mask = batch_of(n_events=1, n=40)
    ones = (mask[:, :, None, :] & mask[:, None, :, :]).float()
    d0 = get_dr(x[:, :, None].expand(-1, -1, 40, -1), x[:, None, :].expand(-1, 40, -1, -1), ones)
    xr = rotate_all(x, 2.5) * mask
    d1 = get_dr(xr[:, :, None].expand(-1, -1, 40, -1), xr[:, None, :].expand(-1, 40, -1, -1), ones)
    assert float((d0 - d1).abs().max()) > 0.1


def test_degenerate_clouds_do_not_break_variants():
    for name in ("V2", "V3", "V5"):
        m, _ = make(name)
        feats = [np.zeros((0, 12), np.float32), convert.to_features_pid(toy_event(n=30, n_p=1), np.random.default_rng(0), cloud="proton", pid=True),
                 convert.to_features_pid(toy_event(n=30, n_p=6), np.random.default_rng(0), pid=True)]
        x, mask = learn2.CloudStore(feats, CPU).batch(np.arange(3))
        assert torch.isfinite(m(x, mask)).all()


# ---------------------------------------------------------------- device-resident training
def synthetic_store(n=24, width=12, seed=0):
    r = np.random.default_rng(seed)
    feats = []
    for i in range(n):
        ev = toy_event(n=int(r.integers(20, 40)), n_p=int(r.integers(5, 12)), seed=seed * 1000 + i)
        feats.append(convert.to_features_pid(ev, r, pid=width == 12))
    return learn2.CloudStore(feats, CPU)


def test_store_batch_trims_padding_and_augment_keeps_it_zero():
    store = synthetic_store()
    x, mask = store.batch(np.array([0, 1, 2]))
    assert x.shape[1] == int(store.L_cpu[:3].max()) and mask.sum(1).flatten().tolist() == store.L_cpu[:3].tolist()
    gen = torch.Generator().manual_seed(0)
    xa = learn2.augment(x, mask, gen)
    assert float(xa[~mask.expand_as(xa)].abs().sum()) == 0.0
    np.testing.assert_allclose(xa[:, :, 2:].numpy(), x[:, :, 2:].numpy())          # only eta and phi change
    # |eta| and the phi differences between particles are preserved
    np.testing.assert_allclose(xa[:, :, 0].abs().numpy(), x[:, :, 0].abs().numpy(), atol=1e-6)
    d0 = models.wrap(x[0, 0, 1] - x[0, 1, 1]); d1 = models.wrap(xa[0, 0, 1] - xa[0, 1, 1])
    assert abs(float(d0 - d1)) < 1e-5


@pytest.mark.parametrize("name", ["V0", "V2", "V5"])
def test_fit_one_epoch_reports_timing_and_parameters(name):
    label, flags = variants.resolve(name)
    store = synthetic_store(width=12 if flags["pid"] else 4)
    rows, labels = np.arange(24), np.tile([0, 1], 12).astype(np.int64)
    cfg = dict(learn2.DEFAULT, epochs=1, threads=1, batch=8, model_size=flags["model_size"])
    model, hist, info = learn2.fit(store, (rows[:16], labels[:16]), (rows[16:], labels[16:]), cfg, flags, seed=0)
    assert len(hist) == 1 and info["params"] == models.count_params(model) and info["epoch_seconds"] > 0
    s = learn2.predict(model, store, rows[16:], cfg)
    assert s.shape == (8,) and np.isfinite(s).all()


def test_fit_with_bf16_autocast_runs_on_cpu():
    """The --amp path (bf16 autocast) runs end to end, including the interaction bias; on CUDA the same code path is used."""
    label, flags = variants.resolve("V2")
    store = synthetic_store()
    rows, labels = np.arange(24), np.tile([0, 1], 12).astype(np.int64)
    cfg = dict(learn2.DEFAULT, epochs=1, threads=1, batch=8, amp=True)
    model, hist, info = learn2.fit(store, (rows[:16], labels[:16]), (rows[16:], labels[16:]), cfg, flags, seed=0)
    assert np.isfinite(hist[0]["val_loss"])
    assert np.isfinite(learn2.predict(model, store, rows[16:], cfg)).all()


def test_device_option():
    assert learn2.resolve_device("cpu").type == "cpu"
    assert learn2.resolve_device("auto").type in ("cpu", "cuda")
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError):
            learn2.resolve_device("cuda")


def test_variant_resolution():
    assert variants.resolve("V4")[1]["model_size"] == "small" and variants.resolve("V4")[1]["use_int"]
    label, flags = variants.resolve("V4", "V3")
    assert label == "V4-V3" and flags["cloud"] == "proton" and flags["model_size"] == "small"
    label, flags = variants.resolve("V2", overrides=["neighbors=9", "knn=kstar", "pid=false"])
    assert flags["neighbors"] == 9 and flags["knn"] == "kstar" and flags["pid"] is False and "neighbors=9" in label
    with pytest.raises(ValueError):
        variants.resolve("V9")


# ---------------------------------------------------------------- gate script end to end (pilot subset)
def run_gate(tmp_path, *extra):
    cmd = [sys.executable, str(ROOT / "run_stage2.py"), "gate", "--states", "10", "--max-samples", "40", "--epochs", "1", "--seeds", "1",
           "--f-grid", "0.05", "0.2", "--f-train", "0.2", "0.4", "--twins-per-row", "1", "--threads", "2", "--out", str(tmp_path),
           "--cache-dir", str(tmp_path / "cache"), "--device", "cpu", *extra]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-2000:]
    return r


@needs_data
@pytest.mark.parametrize("variant", ["V0", "V2"])
def test_gate_end_to_end_on_pilot_subset(tmp_path, variant):
    run_gate(tmp_path, "--variant", variant)
    p = tmp_path / ("gate_%s_sigma0.05.json" % variant)
    res = json.loads(p.read_text())
    assert res["variant"] == variant and res["params"] > 0 and res["epoch_seconds"] > 0 and res["device"] == "cpu"
    s = res["seeds"]["1"]
    for model in ("PET2", "count_pair_gbdt", "proton_count_gbdt"):
        for f in ("0.05", "0.2"):
            r = s[model][f]
            assert len(r["fold_auc"]) == 5 and 0 <= r["auc"] <= 1 and np.isclose(r["auc"], np.mean(r["fold_auc"]))
    assert s["count_pair_gbdt"]["0.2"]["auc"] > 0.8                  # the injected clump is visible in proton-pair counts
    assert res["gate_rule"] == dict(f=0.05, sigma=0.05, margin=0.03)


@needs_data
def test_gate_shuffled_control_and_summary(tmp_path):
    run_gate(tmp_path, "--variant", "V1")
    run_gate(tmp_path, "--variant", "V3", "--control", "shuffled")
    assert (tmp_path / "gate_V3_sigma0.05_shuffled.json").exists()
    shuf = json.loads((tmp_path / "gate_V3_sigma0.05_shuffled.json").read_text())
    assert shuf["control"] == "shuffled"
    out = subprocess.run([sys.executable, str(ROOT / "summarize_stage2.py"), str(tmp_path), "--out", str(tmp_path / "sum")], capture_output=True,
                         text=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr[-1500:]
    assert "V1" in out.stdout and "pair-count GBDT" in out.stdout and "SHUFFLED" in out.stdout
    assert (tmp_path / "sum.png").stat().st_size > 5000
    bench = subprocess.run([sys.executable, str(ROOT / "summarize_stage2.py"), str(tmp_path), "--bench"], capture_output=True, text=True, cwd=ROOT)
    assert "s/epoch" in bench.stdout


@needs_data
def test_gate_uses_the_same_rows_for_every_variant(tmp_path):
    """The reference GBDT must see identical rows whatever the variant: same injected events, same folds."""
    run_gate(tmp_path, "--variant", "V0", "--only-folds", "0")
    run_gate(tmp_path, "--variant", "V3", "--only-folds", "0")
    a = json.loads((tmp_path / "gate_V0_sigma0.05.json").read_text())["seeds"]["1"]["count_pair_gbdt"]["0.2"]["fold_auc"]
    b = json.loads((tmp_path / "gate_V3_sigma0.05.json").read_text())["seeds"]["1"]["count_pair_gbdt"]["0.2"]["fold_auc"]
    assert len(a) == 1 and a == b


# ---------------------------------------------------------------- node launcher (with a fake job runner)
FAKE = '''
import argparse, json, os, sys, time
p = argparse.ArgumentParser()
p.add_argument("task"); p.add_argument("--name"); p.add_argument("--out"); p.add_argument("--data", default=None)
p.add_argument("--tag", default=None); p.add_argument("--cache-dir", default=None); p.add_argument("--fail", action="store_true"); p.add_argument("--sleep", type=float, default=0.3)
a, rest = p.parse_known_args()
if a.task not in ("prep", "gate", "physics"):
    sys.exit(2)   # like argparse in run_stage2.py: the first positional must be the task
if a.task == "prep":
    open(os.path.join(a.cache_dir, a.tag + "_all.npz"), "w").write("x"); sys.exit(0)
time.sleep(a.sleep)
if a.fail:
    sys.exit(1)
os.makedirs(a.out, exist_ok=True)
json.dump(dict(gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), threads=os.environ.get("SFML_THREADS"), data=a.data, task=a.task), open(os.path.join(a.out, a.name + ".json"), "w"))
'''


def launch(tmp_path, jobs, **env):
    import os
    fake = tmp_path / "fake.py"
    fake.write_text(FAKE)
    jl = tmp_path / "jobs.txt"
    jl.write_text(jobs)
    e = dict(os.environ, RUNNER="%s %s" % (sys.executable, fake), GPUS="2", JOBS_PER_GPU="2", CORES="8", SFML_DATA=str(tmp_path / "data"), **env)
    return subprocess.run(["bash", str(ROOT / "scripts" / "stage2_node.sh"), str(jl), str(tmp_path / "out")], capture_output=True, text=True, env=e)


def test_launcher_runs_resumes_and_assigns_gpus(tmp_path):
    jobs = "# comment\n\n" + "".join("--variant V%d --data $SFML_DATA --name job%d\n" % (k, k) for k in range(6)) + "--name badjob --fail\n"
    r = launch(tmp_path, jobs)
    assert r.returncode == 0, r.stderr
    out = tmp_path / "out"
    done = {p.stem: json.loads(p.read_text()) for p in out.glob("job*.json")}
    assert sorted(done) == ["job%d" % k for k in range(6)]
    assert {d["gpu"] for d in done.values()} <= {"0", "1"} and len({d["gpu"] for d in done.values()}) == 2
    assert all(d["threads"] == "2" and d["data"] == str(tmp_path / "data") for d in done.values())       # 8 cores / 4 slots; env var expanded
    status = (out / "status.txt").read_text()
    assert status.count("DONE") == 6 and "FAIL badjob" in status and not (out / "badjob.json").exists()
    assert (out / "logs" / "job0.log").exists() and (out / "cache" / "dataset_all.npz").exists()
    # resume: finished jobs are skipped, the failed one is retried
    (out / "status.txt").unlink()
    (out / "job3.json").unlink()
    r2 = launch(tmp_path, jobs)
    assert r2.returncode == 0
    status2 = (out / "status.txt").read_text()
    assert status2.count("DONE") == 1 and "DONE job3" in status2 and "FAIL badjob" in status2


def test_launcher_requires_names(tmp_path):
    r = launch(tmp_path, "--variant V0\n")
    assert r.returncode == 2 and "without --name" in r.stderr


def test_shipped_job_lists_are_consistent():
    import re
    for name, n_jobs in (("stage2_gate_jobs.txt", 14), ("stage2_bench_jobs.txt", 7)):
        lines = [ln for ln in (ROOT / "configs" / name).read_text().splitlines() if ln.strip() and not ln.startswith("#")]
        assert len(lines) == n_jobs
        names = [re.search(r"--name (\S+)", ln).group(1) for ln in lines]
        assert len(set(names)) == len(names) and all("--out" not in ln for ln in lines)
        sys.path.insert(0, str(ROOT))
        import shlex
        from run_stage2 import build_parser
        for ln in lines:   # every shipped line is accepted by the real argument parser
            a = build_parser().parse_args(shlex.split("gate " + ln.replace("$SFML_DATA", "/data") + " --out /tmp/x"))
            variants.resolve(a.variant, a.base, a.set)
    gate = [ln for ln in (ROOT / "configs" / "stage2_gate_jobs.txt").read_text().splitlines() if ln.startswith("--variant")]
    assert {re.search(r"--variant (\S+)", ln).group(1) for ln in gate} == {"V0", "V1", "V2", "V3", "V4", "V5"}
    assert {re.search(r"--sigma (\S+)", ln).group(1) for ln in gate} == {"0.05", "0.2"}


@needs_data
def test_launcher_with_real_runner_on_pilot_subset(tmp_path):
    """The launcher must produce a valid run_stage2.py command line: one shipped-style job line (no task) through the real script, CPU, tiny."""
    import os
    line = ("--variant V0 --sigma 0.05 --data $SFML_DATA --states 10 --max-samples 40 --epochs 1 --seeds 1 --f-grid 0.05 0.2 "
            "--f-train 0.2 0.4 --twins-per-row 1 --device cpu --name real_V0\n")
    jl = tmp_path / "jobs.txt"
    jl.write_text(line)
    e = dict(os.environ, PYTHON=sys.executable, GPUS="1", JOBS_PER_GPU="1", CORES="2", SFML_DATA=str(ROOT / "data" / "pilot_s1"), SFML_TAG="pilot_s1")
    r = subprocess.run(["bash", str(ROOT / "scripts" / "stage2_node.sh"), str(jl), str(tmp_path / "out")], capture_output=True, text=True, env=e)
    status = (tmp_path / "out" / "status.txt").read_text()
    assert r.returncode == 0 and "DONE real_V0" in status, status + (tmp_path / "out" / "logs" / "real_V0.log").read_text()[-2000:]
    assert (tmp_path / "out" / "real_V0.json").exists()


# ---------------------------------------------------------------- review follow-ups (PR 8/9)
def test_physics_rejects_no_gbdt():
    r = subprocess.run([sys.executable, str(ROOT / "run_stage2.py"), "physics", "--variant", "V3", "--eos-a", "two_phase", "--eos-b", "maxwell",
                        "--no-gbdt", "--out", "/tmp/x"], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 2 and "--no-gbdt applies to the gate task only" in r.stderr


def test_gather_labels_duplicate_runs_by_cli_name(monkeypatch):
    sys.path.insert(0, str(ROOT))
    import summarize_stage2 as S
    seeds = {"1": {"PET2": {"folds": []}}}
    runs = [dict(task="gate", control="signal", sigma=0.05, variant="V3", seeds=seeds, args=dict(name=n), _file="/x/%s.json" % n) for n in ("runA", "runB")]
    monkeypatch.setattr(S, "curve", lambda r, m: {})
    G = S.gather(runs)
    assert set(G[("signal", 0.05)]) == {"V3", "V3 [runB]"}


def test_union_legend_is_inside_the_saved_canvas(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(ROOT))
    import summarize_stage2 as S
    fig, axes = plt.subplots(1, 2, squeeze=False)
    axes[0, 0].plot([0, 1], label="only-left")
    axes[0, 1].plot([0, 1], label="only-right")
    names = S.union_legend(fig, axes)
    fig.tight_layout(rect=(0, 0, 0.75, 1))
    fig.savefig(tmp_path / "f.png")
    leg = fig.legends[0].get_window_extent()
    W, H = fig.canvas.get_width_height()
    assert names == ["only-left", "only-right"] and leg.x0 >= 0 and leg.x1 <= W and leg.y0 >= 0 and leg.y1 <= H


def test_launcher_signal_stops_running_jobs_and_releases_lock(tmp_path):
    import os, signal, time
    fake = tmp_path / "fake.py"
    fake.write_text(FAKE)
    (tmp_path / "jobs.txt").write_text("".join("--sleep 60 --name slow%d\n" % k for k in range(2)))
    e = dict(os.environ, RUNNER="%s %s" % (sys.executable, fake), GPUS="1", JOBS_PER_GPU="2", CORES="2")
    out = tmp_path / "out"
    p = subprocess.Popen(["bash", str(ROOT / "scripts" / "stage2_node.sh"), str(tmp_path / "jobs.txt"), str(out)], env=e,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
    for _ in range(100):   # wait until both jobs run
        time.sleep(0.1)
        if out.exists() and len(list((out / ".claims").glob("*"))) == 2:
            break
    time.sleep(0.5)
    p.send_signal(signal.SIGTERM)
    p.wait(timeout=20)
    assert p.returncode == 143 and not (out / ".lock").exists()
    left = subprocess.run(["pgrep", "-f", str(fake)], capture_output=True, text=True).stdout.split()
    assert left == [], "jobs still running after the launcher was stopped: %s" % left
