"""Unit tests for the v8 table gate in scripts/g1_eval.py and the log-seeding numbers in
scripts/g1_eval_run.py (route doc .scratch/g1fix-route-2026-11-26.md section G, R1/R2).

3046 numbers are the measured ones of route doc A-①: logged ego speed 6.39 m/s, v7 first step
0.038 m at dt=0.1 -> d1/(v_log*dt) = 0.038/0.64 = 0.06 (rejected); seeded, one dt of the logged
speed is 0.64 m (0.60 m passes).
"""
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import g1_eval as g1e  # noqa: E402

V_LOG_3046 = 6.39
DT = 0.1
STAMP_OK = {"hook_version": 1, "valid": 1}


def resolved(**env_override):
    env = {"dt": DT, "collision_behavior": "ignore", "offroad_behavior": "ignore", **env_override}
    return {"args": {"env": env, "eval": {"action_selection": "mean"}}}


def ego_xy(d1):
    return np.array([[10.0, 20.0], [10.0 + d1, 20.0]])


# ---------------------------------------------------------------- first-step displacement
def test_first_step_disp_is_frame0_to_frame1_euclidean_distance():
    assert g1e.first_step_disp(ego_xy(0.038)) == pytest.approx(0.038, abs=1e-9)
    assert g1e.first_step_disp([[0.0, 0.0], [0.3, 0.4]]) == pytest.approx(0.5)
    assert g1e.first_step_disp([[0.0, 0.0]]) is None  # fewer than two frames
    assert g1e.first_step_disp([[0.0, 0.0], [0.0, 0.0], [5.0, 0.0]]) == 0.0  # frame 2 is not d1


def test_first_step_ratio_3046_measured_vs_seeded():
    assert g1e.first_step_ratio(0.038, V_LOG_3046, DT) == pytest.approx(0.0595, abs=5e-4)
    assert g1e.first_step_ratio(0.60, V_LOG_3046, DT) == pytest.approx(0.939, abs=5e-4)
    # exact one-dt displacement is v_log*dt = 0.639 m (the route doc's "0.64 m" is rounded)
    assert g1e.first_step_ratio(0.64, V_LOG_3046, DT) == pytest.approx(1.0016, abs=1e-4)
    assert g1e.first_step_ratio(V_LOG_3046 * DT, V_LOG_3046, DT) == pytest.approx(1.0, abs=1e-12)


# ---------------------------------------------------------------- gate: pass path
def test_gate_passes_seeded_ego():
    g = g1e.gate_scenario(resolved(), STAMP_OK, ego_xy(0.60), V_LOG_3046)
    assert g["ok"] is True and g["failures"] == []
    assert g["first_step_ratio"] == pytest.approx(0.60 / (V_LOG_3046 * DT), abs=1e-4)
    assert g["first_step_disp_m"] == pytest.approx(0.60, abs=1e-4)
    assert (g["resolved_dt"], g["collision_behavior"], g["offroad_behavior"]) == (0.1, "ignore", "ignore")
    assert (g["hook_version"], g["stamp_valid"], g["v_log"]) == (1, 1, V_LOG_3046)


# ---------------------------------------------------------------- gate: rejections
def test_gate_rejects_v7_first_step_displacement_3046():
    g = g1e.gate_scenario(resolved(), STAMP_OK, ego_xy(0.038), V_LOG_3046)
    assert g["ok"] is False
    assert g["first_step_ratio"] == pytest.approx(0.0595, abs=5e-4)
    assert any("d1=0.038m" in f and "d1/(v_log*dt)=0.059 outside [0.5, 1.5]" in f for f in g["failures"])


def test_gate_rejects_first_step_teleport():
    g = g1e.gate_scenario(resolved(), STAMP_OK, ego_xy(200.0), V_LOG_3046)
    assert g["ok"] is False
    assert any("d1=200.000m" in f for f in g["failures"])


def test_gate_rejects_replay_without_two_frames():
    g = g1e.gate_scenario(resolved(), STAMP_OK, ego_xy(0.0)[:1], V_LOG_3046)
    assert g["ok"] is False and g["first_step_disp_m"] is None
    assert g["failures"] == ["replay has no frames 0-1 for the first-step displacement"]


@pytest.mark.parametrize("d1", [0.5 * V_LOG_3046 * DT, 1.5 * V_LOG_3046 * DT])
def test_gate_first_step_bounds_are_inclusive(d1):
    assert g1e.gate_scenario(resolved(), STAMP_OK, ego_xy(d1), V_LOG_3046)["ok"] is True


@pytest.mark.parametrize("d1", [0.49 * V_LOG_3046 * DT, 1.51 * V_LOG_3046 * DT])
def test_gate_first_step_just_outside_bounds_is_rejected(d1):
    assert g1e.gate_scenario(resolved(), STAMP_OK, ego_xy(d1), V_LOG_3046)["ok"] is False


@pytest.mark.parametrize("v_log", [0.0, 0.8, 1.0])
def test_gate_skips_first_step_check_at_or_below_1_mps(v_log):
    g = g1e.gate_scenario(resolved(), STAMP_OK, ego_xy(0.038), v_log)
    assert g["first_step_checked"] is False and g["first_step_ratio"] is None
    assert g["ok"] is True, g["failures"]


def test_gate_rejects_missing_logged_speed():
    g = g1e.gate_scenario(resolved(), STAMP_OK, ego_xy(0.60), None)
    assert g["ok"] is False and g["failures"] == ["v_log unavailable: no logged ego speed at init_step"]


@pytest.mark.parametrize(
    "resolved_cfg, expected",
    [
        (resolved(dt=0.0667), "resolved env.dt=0.0667, expected 0.1"),
        (resolved(dt=0.3), "resolved env.dt=0.3, expected 0.1"),
        (resolved(dt="0.1"), "resolved env.dt='0.1', expected 0.1"),
        (resolved(dt=None), "resolved env.dt=None, expected 0.1"),
        (resolved(collision_behavior="stop"), "resolved env.collision_behavior='stop', expected 'ignore'"),
        (resolved(offroad_behavior="stop"), "resolved env.offroad_behavior='stop', expected 'ignore'"),
        (None, "resolved_benchmark.yaml missing or has no args.env"),
        ({"args": {"eval": {}}}, "resolved_benchmark.yaml missing or has no args.env"),
    ],
)
def test_gate_rejects_resolved_config_that_is_not_v8(resolved_cfg, expected):
    g = g1e.gate_scenario(resolved_cfg, STAMP_OK, ego_xy(0.60), V_LOG_3046)
    assert g["ok"] is False and expected in g["failures"], g["failures"]


@pytest.mark.parametrize(
    "stamp, expected",
    [
        (None, "hook stamp g1_hook_stamp.json missing"),
        ({"hook_version": 2, "valid": 1}, "hook_version=2, expected 1"),
        ({"valid": 1}, "hook_version=None, expected 1"),
        ({"hook_version": 1, "valid": 0}, "hook stamp valid=0: the ego was not seeded from the log"),
    ],
)
def test_gate_rejects_missing_or_foreign_hook_stamp(stamp, expected):
    g = g1e.gate_scenario(resolved(), stamp, ego_xy(0.60), V_LOG_3046)
    assert g["ok"] is False and g["failures"] == [expected], g["failures"]


def test_gate_lists_every_failed_check():
    g = g1e.gate_scenario(resolved(dt=0.0667, collision_behavior="stop", offroad_behavior="stop"),
                          None, ego_xy(0.038), V_LOG_3046)
    assert g["ok"] is False and len(g["failures"]) == 5, g["failures"]


# ---------------------------------------------------------------- replay reuse
def make_old_replay_dir(root, label="E3", stem="apollo__x.bag"):
    old = root / "eval_v8" / label / stem / "carla" / "g1" / "replays_zlib"
    old.mkdir(parents=True)
    (old / "episode_0.replay.zlib").write_bytes(b"old replay")
    return root / "eval_v8" / label / stem


def test_old_replay_dir_is_refused_without_force(tmp_path):
    old = make_old_replay_dir(tmp_path)
    with pytest.raises(SystemExit, match="refusing to reuse existing replays"):
        g1e.check_replay_reuse([old], force=False)
    assert g1e.find_replays(old), "the refusal must not delete the old replay"


def test_old_replay_dir_is_cleared_only_with_force(tmp_path):
    old = make_old_replay_dir(tmp_path)
    assert g1e.check_replay_reuse([old], force=True) == [old]


def test_dir_without_replay_is_not_stale(tmp_path):
    empty = tmp_path / "eval_v8" / "E3" / "apollo__y.bag"
    empty.mkdir(parents=True)
    (empty / "g1_hook_stamp.json").write_text("{}")
    assert g1e.check_replay_reuse([empty, tmp_path / "eval_v8" / "E3" / "apollo__z.bag"], force=False) == []


# ---------------------------------------------------------------- eval command / metrics dependency
def test_run_eval_uses_wrapper_and_v8_overrides(tmp_path):
    cmd = g1e.run_eval("carla", tmp_path / "apollo__x.bag.bin", tmp_path / "m.pt", tmp_path / "out", 199, 12)
    assert cmd[:3] == [g1e.PY, str(g1e.REPO / "scripts" / "g1_eval_run.py"), "carla"]
    for override in ("env.dt=0.1", "env.collision_behavior=ignore", "env.offroad_behavior=ignore",
                     "env.simulation_mode=replay", "env.init_step=0", "eval.num_scenarios=1",
                     "eval.keep_zlib_replays=true", "eval.render_scenarios=true", "wandb=False"):
        assert override in cmd, override
    assert not any(o.startswith("eval.action_selection") for o in cmd), "v8 keeps the pufferl default"
    env = g1e.eval_env(tmp_path / "out")
    assert env["G1_EGO_LOG_INIT"] == "1"
    assert env["G1_HOOK_STAMP"] == str(tmp_path / "out" / "g1_hook_stamp.json")


def test_missing_metrics_module_is_an_error_not_a_fallback(monkeypatch):
    def missing(name):
        raise ModuleNotFoundError(f"No module named {name!r}")
    monkeypatch.setattr(g1e.importlib, "import_module", missing)
    with pytest.raises(SystemExit, match="no fallback"):
        g1e.load_metrics_module()


# ---------------------------------------------------------------- ego seeding from the log
def load_runner():
    """scripts/g1_eval_run.py: installing its hook on import is by design (inert without the env vars)."""
    return pytest.importorskip("g1_eval_run")  # needs the compiled pufferlib.ocean.drive binding


def log_cols(v, h, valid=None, dt=0.1):
    v, h = np.asarray(v, dtype=np.float64), np.asarray(h, dtype=np.float64)
    x = np.concatenate([[0.0], np.cumsum(v[:-1] * dt * np.cos(h[:-1]))])
    y = np.concatenate([[0.0], np.cumsum(v[:-1] * dt * np.sin(h[:-1]))])
    return {"x": x, "y": y, "z": np.zeros(len(v)), "h": h,
            "vx": v * np.cos(h), "vy": v * np.sin(h),
            "valid": np.ones(len(v), dtype=np.int32) if valid is None else np.asarray(valid, dtype=np.int32)}


def test_ego_seed_matches_kernel_forward_difference_at_init_step_0():
    g1r = load_runner()
    s = g1r.ego_seed_from_log(log_cols([6.39, 6.89], [0.3, 0.31]), 0, 0.1)
    assert s["valid"] == 1 and s["init_step"] == 0
    assert s["log_v"] == pytest.approx(6.39) and (s["x"], s["y"]) == (0.0, 0.0)
    # speed projected on the log heading, differenced over log_dt, clipped to ACCEL_LONG_LIMIT (drive.h:716-724)
    assert s["accel_long"] == pytest.approx(2.5)  # raw (6.89*cos(0.01) - 6.39)/0.1 = +5.0 -> upper limit
    assert s["yaw_rate"] == pytest.approx(0.01 / 0.1)  # (h[1] - h[0]) / log_dt
    assert g1r.ACCEL_LONG_LIMIT == (-5.0, 2.5)  # constants.h:140


def test_ego_seed_accel_is_clipped_to_the_lower_limit():
    g1r = load_runner()
    s = g1r.ego_seed_from_log(log_cols([6.39, 5.39], [0.0, 0.0]), 0, 0.1)
    assert s["accel_long"] == pytest.approx(-5.0)  # raw -10.0 -> lower limit


def test_ego_seed_uses_centred_yaw_rate_when_both_neighbours_exist():
    g1r = load_runner()
    s = g1r.ego_seed_from_log(log_cols([5.0, 5.0, 5.0], [0.10, 0.12, 0.16]), 1, 0.1)
    assert s["init_step"] == 1
    assert s["yaw_rate"] == pytest.approx(0.06 / 0.2)  # (h[2] - h[0]) / (2 * log_dt), drive.h:693-696
    assert s["x"] == pytest.approx(0.5 * np.cos(0.10))  # bin world coordinates of frame 1


def test_ego_seed_is_not_valid_when_the_log_frame_is_invalid():
    g1r = load_runner()
    s = g1r.ego_seed_from_log(log_cols([6.39, 6.89], [0.3, 0.31], valid=[0, 1]), 0, 0.1)
    assert s == {"valid": 0, "init_step": 0, "log_dt": 0.1}


def test_ego_seed_clamps_init_step_to_the_log():
    g1r = load_runner()
    cols = log_cols([6.39, 6.89], [0.3, 0.31])
    assert g1r.ego_seed_from_log(cols, -3, 0.1)["init_step"] == 0
    assert g1r.ego_seed_from_log(cols, 99, 0.1)["init_step"] == 1


# ---------------------------------------------------------------- VOID manifest
def test_void_manifest_reads_old_result_files_without_touching_them(tmp_path):
    old = tmp_path / "g1_results_v7.json"
    payload = b'{"n": 1}\n'
    old.write_bytes(payload)
    before = old.stat().st_mtime_ns
    (tmp_path / "g1_results_v99.json").write_text("{}")
    (tmp_path / "g1_results_v8_E3.json").write_text("{}")
    manifest = g1e.build_void_manifest(tmp_path)
    by_name = {e["file"]: e for e in manifest["files"]}
    assert list(by_name) == list(g1e.VOID_RESULTS) and len(by_name) == 8
    void = by_name["g1_results_v7.json"]
    assert void["status"] == "void" and void["size"] == len(payload)
    assert void["sha256"] == hashlib.sha256(payload).hexdigest()
    assert void["reason"] == g1e.VOID_REASON
    assert void["mtime"] == time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(before / 1e9))
    assert by_name["g1_results_10.json"]["status"] == "missing"
    assert manifest["unlisted_result_files"] == ["g1_results_v99.json"]
    assert old.read_bytes() == payload and old.stat().st_mtime_ns == before
    assert not (tmp_path / "VOID.json").exists(), "build_void_manifest only reads"


def test_write_void_cli_needs_no_scenarios_or_models(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["g1_eval.py", "--write-void", str(tmp_path)])
    assert g1e.main() == 0
    assert (tmp_path / "VOID.json").is_file()


def test_write_void_cli_never_overwrites(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["g1_eval.py", "--write-void", str(tmp_path)])
    assert g1e.main() == 0
    with pytest.raises(SystemExit, match="already exists"):
        g1e.main()


def test_eval_cli_requires_scenarios_and_models(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["g1_eval.py", "--scenarios", str(tmp_path)])
    with pytest.raises(SystemExit) as exc:
        g1e.main()
    assert exc.value.code == 2  # argparse usage error


def test_void_manifest_is_written_once(tmp_path):
    (tmp_path / "g1_results_v7.json").write_text("{}")
    assert g1e.write_void_manifest(tmp_path) == 0
    written = (tmp_path / "VOID.json").read_text()
    assert '"status": "void"' in written
    with pytest.raises(SystemExit, match="already exists"):
        g1e.write_void_manifest(tmp_path)
    assert (tmp_path / "VOID.json").read_text() == written
