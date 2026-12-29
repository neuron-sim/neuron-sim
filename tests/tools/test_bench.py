"""The benchmark scripts in tools/bench: timing protocol, report output, scene table and command lines.

Nothing here steps the engine. The CPU baseline tests run MuJoCo on a few environments for a few steps.
"""

import argparse
import dataclasses
import inspect
import json
import math
import os
import time
from pathlib import Path
from types import MappingProxyType

import mujoco
import numpy as np
import pytest

from neuron_sim import assets
from neuron_sim.runtime import launcher, plan
from tools.bench import bench, harness, mujoco_baseline, scenes

ISLAND = mujoco.mjtDisableBit.mjDSBL_ISLAND.value
FREE = mujoco.mjtJoint.mjJNT_FREE.value
FULLPHYSICS = mujoco.mjtState.mjSTATE_FULLPHYSICS.value
QFRC_APPLIED = mujoco.mjtState.mjSTATE_QFRC_APPLIED.value
CTRL = mujoco.mjtState.mjSTATE_CTRL.value

# The published scene table: asset, action, option overrides, island flag.
EXPECTED_SCENES = {
    "humanoid_training": ("humanoid", "joint_force",
                          dict(solver="newton", iterations=8, ls_iterations=4, tolerance=0.0), False),
    "humanoid_fall": ("humanoid", "joint_force",
                      dict(solver="newton", iterations=10, ls_iterations=20, tolerance=1e-5), False),
    "humanoid_native": ("humanoid", "joint_force", {}, None),
    "quadruped": ("quadruped", "ctrl", {}, None),
    "arm": ("arm", "ctrl", {}, None),
    "boxstack": ("boxstack", "joint_force", {}, False),
}

BENCH_FLAGS = ("--device", "--scenes", "--nenv", "--warmup-s", "--record-s", "--steps-per-call", "--fused",
               "--substeps", "--cores", "--envs-per-partition", "--convergence-exit", "--balance-engines",
               "--dense-inertia", "--matrix-engine-hessian", "--check-steps", "--price-per-hour", "--seed", "--output")
BASELINE_FLAGS = ("--scenes", "--nenv", "--threads", "--warmup-s", "--record-s", "--chunk-steps", "--hold-steps",
                  "--seed", "--price-per-hour", "--output")

# A free base, a ball joint and a hinge: nq 12 (7 + 4 + 1), nv 10 (6 + 3 + 1).
CHAIN_XML = """
<mujoco>
  <worldbody>
    <body name="base" pos="0 0 1">
      <freejoint/>
      <geom type="sphere" size="0.1"/>
      <body name="link" pos="0 0 0.2">
        <joint name="ball" type="ball"/>
        <geom type="capsule" size="0.05" fromto="0 0 0 0 0 0.2"/>
        <body name="tip" pos="0 0 0.2">
          <joint name="hinge" type="hinge" axis="0 1 0"/>
          <geom type="sphere" size="0.05"/>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""

# Two hinges: one actuator with a control range, one without.
MOTORS_XML = """
<mujoco>
  <worldbody>
    <body>
      <joint name="a" type="hinge"/>
      <geom type="sphere" size="0.1"/>
      <body pos="0 0 0.2">
        <joint name="b" type="hinge"/>
        <geom type="sphere" size="0.1"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor joint="a" ctrllimited="true" ctrlrange="2 6"/>
    <motor joint="b" ctrllimited="false"/>
  </actuator>
</mujoco>
"""


@pytest.fixture(scope="module")
def models():
    """Every benchmark scene loaded once, by name."""
    return {name: scenes.load(name) for name in scenes.SCENES}


def raw_model(scene):
    """The scene's model file loaded without the scene's overrides."""
    return mujoco.MjModel.from_xml_path(str(assets.path(scene.asset)))


def free_dofs(model):
    """Indices of the degrees of freedom of every free joint."""
    dofs = []
    for joint in range(model.njnt):
        if int(model.jnt_type[joint]) == FREE:
            address = int(model.jnt_dofadr[joint])
            dofs.extend(range(address, address + 6))
    return dofs


def free_quaternions(model):
    """Start indices in qpos of the orientation quaternion of every free joint."""
    return [int(model.jnt_qposadr[joint]) + 3 for joint in range(model.njnt) if int(model.jnt_type[joint]) == FREE]


# ---------------------------------------------------------------------------------------------------------
# harness.parse_counts


@pytest.mark.parametrize("text, expected", [
    ("1,128,1024", [1, 128, 1024]),
    ("4", [4]),
    (" 1 , 8 ", [1, 8]),
    ("007", [7]),
    (harness.DEFAULT_NENV, [1, 8, 64, 128, 512, 1024, 2048, 4096, 8192]),
])
def test_parse_counts_reads_positive_integers(text, expected):
    counts = harness.parse_counts(text)
    assert counts == expected
    assert all(type(count) is int for count in counts)


@pytest.mark.parametrize("text", ["0", "1,0", "0,0"])
def test_parse_counts_refuses_zero(text):
    with pytest.raises(ValueError, match="positive integer"):
        harness.parse_counts(text)


@pytest.mark.parametrize("text", ["-1", "4,-8", "+3"])
def test_parse_counts_refuses_signs(text):
    with pytest.raises(ValueError, match="positive integer"):
        harness.parse_counts(text)


@pytest.mark.parametrize("text", ["", " ", "1,,2", "1,", ",1", "a", "1.5", "1e3", "1;2", "eight"])
def test_parse_counts_refuses_junk(text):
    with pytest.raises(ValueError):
        harness.parse_counts(text)


# ---------------------------------------------------------------------------------------------------------
# harness.rates


def test_rates_arithmetic_without_price():
    out = harness.rates(calls=10, steps_per_call=2, nenv=4, seconds=2.0, dt=0.01)
    assert out["env_steps"] == 80
    assert out["env_steps_per_s"] == pytest.approx(40.0)
    assert out["realtime_factor"] == pytest.approx(0.4)
    assert out["env_steps_per_dollar"] is None


def test_rates_arithmetic_with_price():
    out = harness.rates(calls=10, steps_per_call=2, nenv=4, seconds=2.0, dt=0.01, price_per_hour=3.6)
    assert out["env_steps_per_s"] == pytest.approx(40.0)
    assert out["env_steps_per_dollar"] == pytest.approx(40.0 * 3600.0 / 3.6)


def test_rates_accepts_numpy_integers():
    out = harness.rates(np.int64(3), np.int32(5), np.int64(7), 1.5, 0.002)
    assert out["env_steps"] == 105
    assert type(out["env_steps"]) is int
    assert out["env_steps_per_s"] == pytest.approx(70.0)
    assert out["realtime_factor"] == pytest.approx(0.14)


@pytest.mark.parametrize("seconds", [0.0, -1.0])
def test_rates_are_none_without_positive_seconds(seconds):
    out = harness.rates(3, 1, 2, seconds, 0.01, price_per_hour=1.0)
    assert out == dict(env_steps=6, env_steps_per_s=None, realtime_factor=None, env_steps_per_dollar=None)


@pytest.mark.parametrize("calls, steps_per_call, nenv", [
    (-1, 1, 1), (1, -1, 1), (1, 1, -1), (True, 1, 1), (1, False, 1), (2.0, 1, 1), (1, 1, "4"),
])
def test_rates_refuses_counts_that_are_not_nonnegative_integers(calls, steps_per_call, nenv):
    with pytest.raises(ValueError, match="nonnegative integer"):
        harness.rates(calls, steps_per_call, nenv, 1.0, 0.01)


@pytest.mark.parametrize("price", [0.0, -2.0, math.nan, math.inf])
def test_rates_refuses_a_price_that_is_not_positive(price):
    with pytest.raises(ValueError, match="price_per_hour"):
        harness.rates(1, 1, 1, 1.0, 0.01, price_per_hour=price)


# ---------------------------------------------------------------------------------------------------------
# harness.timed_window


class FakeClock:
    """A clock that moves only when the fake step or the fake sync runs, so a window is exact."""

    def __init__(self, step_cost=1.0, sync_cost=0.5):
        self.now = 0.0
        self.step_cost = step_cost
        self.sync_cost = sync_cost
        self.events = []

    def __call__(self):
        return self.now

    def step(self):
        self.events.append("step")
        self.now += self.step_cost

    def sync(self):
        self.events.append("sync")
        self.now += self.sync_cost


def test_timed_window_protocol_and_counts():
    clock = FakeClock(step_cost=1.0, sync_cost=0.5)
    out = harness.timed_window(clock.step, 3.0, 2.0, clock.sync, clock=clock)
    # First call: step and sync (1.5 s). Warm-up from 1.5: steps until 3 s have passed (3 steps, at 4.5),
    # sync (5.0). Recorded window from 5.0: steps until 2 s have passed (2 steps, at 7.0), sync (7.5).
    assert clock.events == ["step", "sync"] + ["step"] * 3 + ["sync"] + ["step"] * 2 + ["sync"]
    assert out == dict(first_call_s=1.5, warmup_calls=3, warmup_s=3.5, calls=2, seconds=2.5)


def test_timed_window_counts_every_step_and_syncs_three_times():
    clock = FakeClock(step_cost=0.25, sync_cost=0.125)
    out = harness.timed_window(clock.step, 1.0, 2.0, clock.sync, clock=clock)
    assert clock.events.count("sync") == 3
    assert clock.events.count("step") == 1 + out["warmup_calls"] + out["calls"]
    assert out["warmup_calls"] == 4
    assert out["calls"] == 8
    assert out["seconds"] == pytest.approx(8 * 0.25 + 0.125)
    assert out["calls"] * 0.25 >= 2.0


def test_timed_window_with_empty_windows_records_one_call():
    clock = FakeClock()
    out = harness.timed_window(clock.step, 0, 0, clock.sync, clock=clock)
    assert clock.events == ["step", "sync", "sync", "step", "sync"]
    assert out["warmup_calls"] == 0
    assert out["warmup_s"] == 0.5
    assert out["calls"] == 1
    assert out["seconds"] == 1.5


def test_timed_window_records_at_least_one_slow_call():
    clock = FakeClock(step_cost=10.0, sync_cost=0.0)
    out = harness.timed_window(clock.step, 0.0, 2.0, clock.sync, clock=clock)
    assert out["calls"] == 1
    assert out["seconds"] == 10.0
    assert out["first_call_s"] == 10.0


@pytest.mark.parametrize("warmup_s, record_s", [
    (-1.0, 1.0), (1.0, -0.5), (math.nan, 1.0), (1.0, math.inf), (True, 1.0), ("1", 1.0), (None, 1.0),
])
def test_timed_window_refuses_bad_durations_before_any_call(warmup_s, record_s):
    clock = FakeClock()
    with pytest.raises(ValueError, match="seconds"):
        harness.timed_window(clock.step, warmup_s, record_s, clock.sync, clock=clock)
    assert clock.events == []


def test_timed_window_uses_the_wall_clock_by_default():
    assert inspect.signature(harness.timed_window).parameters["clock"].default is time.perf_counter


# ---------------------------------------------------------------------------------------------------------
# harness.write_report, jsonable, environment and the argument types


def test_write_report_writes_indented_json_and_creates_folders(tmp_path):
    target = tmp_path / "a" / "b" / "report.json"
    report = {"schema": 1, "runs": [{"scene": "arm", "nenv": 8, "env_steps_per_s": 12.5}]}
    written = harness.write_report(target, report)
    assert written == target
    text = target.read_text(encoding="utf-8")
    assert text.endswith("\n")
    assert text.splitlines()[1].startswith('  "schema"')
    assert json.loads(text) == report


def test_write_report_turns_numpy_values_nan_and_infinity_into_json(tmp_path):
    target = tmp_path / "report.json"
    report = {
        "nan": math.nan,
        "values": [np.float32(1.5), np.inf, -np.inf, np.float64("nan")],
        "array": np.arange(3),
        "matrix": np.array([[1.0, np.nan]]),
        "integer": np.int64(7),
        "flag": np.bool_(True),
        "tuple": (1, 2),
        "path": Path("results") / "cpu.json",
        1: "integer key",
    }
    harness.write_report(str(target), report)
    text = target.read_text(encoding="utf-8")
    assert "NaN" not in text and "Infinity" not in text
    assert json.loads(text) == {
        "nan": None,
        "values": [1.5, None, None, None],
        "array": [0, 1, 2],
        "matrix": [[1.0, None]],
        "integer": 7,
        "flag": True,
        "tuple": [1, 2],
        "path": str(Path("results") / "cpu.json"),
        "1": "integer key",
    }


def test_write_report_refuses_values_json_cannot_hold(tmp_path):
    with pytest.raises(TypeError):
        harness.write_report(tmp_path / "report.json", {"value": object()})


def test_environment_lists_host_and_package_versions():
    env = harness.environment()
    for key in ("utc", "host", "cpu_count", "usable_cpus", "load_average", "processor", "python", "platform",
                "packages"):
        assert key in env
    assert set(env["packages"]) == set(harness.PACKAGES)
    assert all(value is None or isinstance(value, str) for value in env["packages"].values())
    assert env["packages"]["mujoco"] is not None
    json.dumps(harness.jsonable(env), allow_nan=False)


def test_failure_names_the_error_type():
    assert harness.failure(ValueError("bad count")) == "ValueError: bad count"


def test_integer_type():
    convert = harness.integer_type(1)
    assert convert("3") == 3
    for text in ("0", "-2", "x", "1.5"):
        with pytest.raises(argparse.ArgumentTypeError):
            convert(text)
    assert harness.integer_type(0)("0") == 0


def test_number_type():
    positive, nonnegative = harness.number_type(True), harness.number_type(False)
    assert positive("1.5") == 1.5
    assert nonnegative("0") == 0.0
    for text in ("0", "-1", "nan", "inf", "x"):
        with pytest.raises(argparse.ArgumentTypeError):
            positive(text)
    for text in ("-0.5", "nan", "-inf", "x"):
        with pytest.raises(argparse.ArgumentTypeError):
            nonnegative(text)


# ---------------------------------------------------------------------------------------------------------
# scenes: the table


def test_scene_table_is_the_published_one():
    assert set(scenes.SCENES) == set(EXPECTED_SCENES)
    assert scenes.names() == tuple(scenes.SCENES)
    for name, (asset, action, options, islands) in EXPECTED_SCENES.items():
        scene = scenes.SCENES[name]
        assert (scene.name, scene.asset, scene.action, dict(scene.options), scene.islands) == (
            name, asset, action, options, islands)


@pytest.mark.parametrize("name", list(scenes.SCENES))
def test_scene_invariants(name):
    scene = scenes.SCENES[name]
    assert scene.name == name
    assert scene.asset in assets.names()
    assert scene.action in ("joint_force", "ctrl")
    assert scenes.action_field(scene) == {"joint_force": "qfrc_applied", "ctrl": "ctrl"}[scene.action]
    assert scenes.action_field(name) == scenes.action_field(scene)
    assert scene.scale > 0
    assert scene.summary.strip()
    assert scene.islands in (None, False, True)
    opt = mujoco.MjModel.from_xml_string("<mujoco/>").opt
    for key, value in scene.options.items():
        assert hasattr(opt, key), key
        if key == "solver":
            assert value in ("newton", "cg", "pgs")


@pytest.mark.parametrize("name", [name for name, scene in scenes.SCENES.items() if scene.action == "ctrl"])
def test_ctrl_scenes_have_actuators(models, name):
    assert models[name].nu > 0
    assert scenes.action_width(name, models[name]) == models[name].nu


def test_scene_table_cannot_be_changed():
    with pytest.raises(TypeError):
        scenes.SCENES["extra"] = scenes.SCENES["arm"]
    with pytest.raises(TypeError):
        scenes.SCENES["arm"].options["iterations"] = 3
    with pytest.raises(dataclasses.FrozenInstanceError):
        scenes.SCENES["arm"].scale = 2.0


def test_parse_names():
    assert scenes.parse_names("all") == list(scenes.SCENES)
    assert scenes.parse_names(" all ") == list(scenes.SCENES)
    assert scenes.parse_names("arm, quadruped") == ["arm", "quadruped"]
    with pytest.raises(ValueError, match="unknown scene"):
        scenes.parse_names("arm,ant")
    with pytest.raises(ValueError):
        scenes.parse_names("arm,,quadruped")
    with pytest.raises(ValueError):
        scenes.parse_names("")


# ---------------------------------------------------------------------------------------------------------
# scenes.load and used_options


@pytest.mark.parametrize("name", list(scenes.SCENES))
def test_load_applies_options_and_island_flag(models, name):
    scene = scenes.SCENES[name]
    model, raw = models[name], raw_model(scene)
    for key, value in scene.options.items():
        if key == "solver":
            assert int(model.opt.solver) == getattr(mujoco.mjtSolver, f"mjSOL_{value.upper()}").value
        else:
            assert getattr(model.opt, key) == pytest.approx(value)
    for key in ("timestep", "iterations", "ls_iterations", "tolerance", "solver"):
        if key not in scene.options:
            assert getattr(model.opt, key) == getattr(raw.opt, key)
    island_off = bool(int(model.opt.disableflags) & ISLAND)
    if scene.islands is None:
        assert island_off == bool(int(raw.opt.disableflags) & ISLAND)
    else:
        assert island_off == (not scene.islands)
    assert int(model.opt.disableflags) & ~ISLAND == int(raw.opt.disableflags) & ~ISLAND


def test_load_accepts_a_name_or_a_scene():
    by_name = scenes.load("humanoid_training")
    by_scene = scenes.load(scenes.SCENES["humanoid_training"])
    assert by_name.opt.iterations == by_scene.opt.iterations == 8
    assert (by_name.nq, by_name.nv, by_name.nu) == (by_scene.nq, by_scene.nv, by_scene.nu)


def test_load_islands_true_clears_the_flag():
    scene = dataclasses.replace(scenes.SCENES["boxstack"], islands=True)
    assert not int(scenes.load(scene).opt.disableflags) & ISLAND


@pytest.mark.parametrize("changes, message", [
    (dict(options=MappingProxyType({"no_such_option": 1})), "not a MuJoCo option"),
    (dict(options=MappingProxyType({"solver": "fast"})), "unknown solver"),
    (dict(action="ctrl"), "no actuators"),
    (dict(keyframe=99), "keyframe"),
])
def test_load_refuses_bad_scenes(changes, message):
    scene = dataclasses.replace(scenes.SCENES["boxstack"], **changes)
    with pytest.raises(ValueError, match=message):
        scenes.load(scene)


def test_load_refuses_an_unknown_name():
    with pytest.raises(ValueError, match="unknown scene"):
        scenes.load("ant")


def test_used_options(models):
    training = scenes.used_options(models["humanoid_training"])
    assert training == dict(timestep=pytest.approx(models["humanoid_training"].opt.timestep), solver="newton",
                            iterations=8, ls_iterations=4, tolerance=0.0, islands=False)
    fall = scenes.used_options(models["humanoid_fall"])
    assert (fall["iterations"], fall["ls_iterations"], fall["tolerance"], fall["islands"]) == (10, 20, 1e-5, False)
    native = scenes.used_options(models["humanoid_native"])
    assert (native["iterations"], native["ls_iterations"]) == (1, 4)
    boxstack = scenes.used_options(models["boxstack"])
    assert (boxstack["solver"], boxstack["iterations"], boxstack["islands"]) == ("newton", 50, False)
    assert boxstack["tolerance"] == pytest.approx(1e-10)
    for name, model in models.items():
        used = scenes.used_options(model)
        assert used["timestep"] == pytest.approx(model.opt.timestep) and used["timestep"] > 0, name
        json.dumps(used, allow_nan=False)


# ---------------------------------------------------------------------------------------------------------
# scenes.actions and sampler


@pytest.mark.parametrize("name", list(scenes.SCENES))
def test_actions_shape_and_zero_free_dofs(models, name):
    scene, model = scenes.SCENES[name], models[name]
    values = scenes.actions(scene, model, 5, np.random.default_rng(0))
    width = model.nv if scene.action == "joint_force" else model.nu
    assert values.shape == (5, width)
    assert values.dtype == np.float64
    assert np.all(np.isfinite(values))
    if scene.action == "joint_force":
        assert np.all(np.abs(values) <= scene.scale)
        for joint in range(model.njnt):
            if int(model.jnt_type[joint]) != FREE:
                continue
            address = int(model.jnt_dofadr[joint])
            assert np.all(values[:, address + 3:address + 6] == 0.0)
            if not scene.push_free:
                assert np.all(values[:, address:address + 3] == 0.0)
        free = set(free_dofs(model))
        forced = [dof for dof in range(model.nv) if dof not in free]
        assert np.all(values[:, forced] != 0.0)


def test_humanoid_actions_skip_the_root(models):
    model = models["humanoid_native"]
    values = scenes.actions("humanoid_native", model, 8, np.random.default_rng(1))
    assert len(free_dofs(model)) == 6
    assert np.all(values[:, free_dofs(model)] == 0.0)
    assert np.count_nonzero(values[0]) == model.nv - 6


def test_boxstack_pushes_free_bodies_by_translation_only(models):
    model = models["boxstack"]
    values = scenes.actions("boxstack", model, 6, np.random.default_rng(2))
    joints = [joint for joint in range(model.njnt) if int(model.jnt_type[joint]) == FREE]
    assert len(joints) == 4
    for joint in joints:
        address = int(model.jnt_dofadr[joint])
        assert np.all(values[:, address:address + 3] != 0.0)
        assert np.all(values[:, address + 3:address + 6] == 0.0)


def test_joint_force_on_ball_hinge_and_free_joints():
    model = mujoco.MjModel.from_xml_string(CHAIN_XML)
    assert (model.nq, model.nv) == (12, 10)
    scene = dataclasses.replace(scenes.SCENES["humanoid_native"], name="chain", push_free=False)
    values = scenes.actions(scene, model, 7, np.random.default_rng(3))
    assert values.shape == (7, 10)
    assert np.all(values[:, :6] == 0.0)
    assert np.all(values[:, 6:] != 0.0)
    pushed = scenes.actions(dataclasses.replace(scene, push_free=True), model, 7, np.random.default_rng(3))
    assert np.all(pushed[:, :3] != 0.0)
    assert np.all(pushed[:, 3:6] == 0.0)


@pytest.mark.parametrize("name", [name for name, scene in scenes.SCENES.items() if scene.action == "ctrl"])
def test_ctrl_actions_stay_in_the_control_range(models, name):
    model = models[name]
    values = scenes.actions(name, model, 64, np.random.default_rng(4))
    assert values.shape == (64, model.nu)
    limited = np.asarray(model.actuator_ctrllimited).astype(bool)
    low, high = model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1]
    assert np.all(values[:, limited] >= low[limited])
    assert np.all(values[:, limited] <= high[limited])
    assert np.all(np.abs(values[:, ~limited]) <= 1.0)


def test_ctrl_actions_scale_around_the_range_centre():
    model = mujoco.MjModel.from_xml_string(MOTORS_XML)
    scene = dataclasses.replace(scenes.SCENES["arm"], name="motors", scale=0.5)
    values = scenes.actions(scene, model, 200, np.random.default_rng(5))
    # Limited actuator: range [2, 6], centre 4, half width 0.5 * 2 = 1. Unlimited: [-1, 1] scaled to [-0.5, 0.5].
    assert np.all((values[:, 0] >= 3.0) & (values[:, 0] <= 5.0))
    assert np.all(np.abs(values[:, 1]) <= 0.5)
    assert np.ptp(values[:, 0]) > 1.0


def test_actions_repeat_with_the_seed(models):
    model = models["humanoid_fall"]
    first = scenes.actions("humanoid_fall", model, 4, np.random.default_rng(9))
    again = scenes.actions("humanoid_fall", model, 4, np.random.default_rng(9))
    other = scenes.actions("humanoid_fall", model, 4, np.random.default_rng(10))
    np.testing.assert_array_equal(first, again)
    assert not np.array_equal(first, other)


@pytest.mark.parametrize("name", ["humanoid_native", "arm"])
def test_sampler_draws_any_leading_shape(models, name):
    model = models[name]
    draw = scenes.sampler(name, model)
    width = scenes.action_width(name, model)
    assert draw(np.random.default_rng(0), 3).shape == (3, width)
    assert draw(np.random.default_rng(0), 3, 5).shape == (3, 5, width)
    np.testing.assert_array_equal(draw(np.random.default_rng(6), 2), scenes.actions(name, model, 2,
                                                                                    np.random.default_rng(6)))


# ---------------------------------------------------------------------------------------------------------
# scenes.initial_states


@pytest.mark.parametrize("name", list(scenes.SCENES))
def test_initial_states_shape_and_unit_quaternions(models, name):
    scene, model = scenes.SCENES[name], models[name]
    states = scenes.initial_states(model, 6, 0, scene)
    assert states.shape == (6, model.nq + model.nv)
    assert states.dtype == np.float64
    assert np.all(np.isfinite(states))
    qpos = states[:, :model.nq]
    pose = model.qpos0 if scene.keyframe is None else model.key_qpos[scene.keyframe]
    for joint in range(model.njnt):
        address = int(model.jnt_qposadr[joint])
        kind = int(model.jnt_type[joint])
        if kind == FREE:
            np.testing.assert_array_equal(qpos[:, address:address + 7], np.tile(pose[address:address + 7], (6, 1)))
        if kind in (FREE, mujoco.mjtJoint.mjJNT_BALL.value):
            start = address + 3 if kind == FREE else address
            np.testing.assert_allclose(np.linalg.norm(qpos[:, start:start + 4], axis=1), 1.0, atol=1e-12)


def test_initial_states_spread_and_normalise_a_ball_joint():
    model = mujoco.MjModel.from_xml_string(CHAIN_XML)
    states = scenes.initial_states(model, 32, 1)
    qpos, qvel = states[:, :model.nq], states[:, model.nq:]
    np.testing.assert_array_equal(qpos[:, :7], np.tile(model.qpos0[:7], (32, 1)))
    np.testing.assert_allclose(np.linalg.norm(qpos[:, 7:11], axis=1), 1.0, atol=1e-12)
    assert not np.allclose(qpos[:, 7:11], model.qpos0[7:11])
    assert np.all(qpos[:, 11] != model.qpos0[11])
    assert qvel.shape == (32, model.nv)
    assert 0.0 < np.std(qvel) < 4 * scenes.SPREAD


def test_initial_states_use_the_scene_keyframe(models):
    model = models["quadruped"]
    states = scenes.initial_states(model, 4, 0, "quadruped")
    for address in free_quaternions(model):
        np.testing.assert_array_equal(states[:, address - 3:address + 4],
                                      np.tile(model.key_qpos[0][address - 3:address + 4], (4, 1)))
    without = scenes.initial_states(model, 4, 0)
    for address in free_quaternions(model):
        np.testing.assert_array_equal(without[:, address - 3:address + 4],
                                      np.tile(model.qpos0[address - 3:address + 4], (4, 1)))


def test_initial_states_repeat_with_the_seed(models):
    model = models["humanoid_native"]
    np.testing.assert_array_equal(scenes.initial_states(model, 3, 5), scenes.initial_states(model, 3, 5))
    assert not np.array_equal(scenes.initial_states(model, 3, 5), scenes.initial_states(model, 3, 6))


@pytest.mark.parametrize("count", [0, -1, True, 2.0, "3", None])
def test_initial_states_refuse_a_bad_count(models, count):
    with pytest.raises(ValueError, match="count"):
        scenes.initial_states(models["humanoid_native"], count, 0)


# ---------------------------------------------------------------------------------------------------------
# bench: command line and helpers


def test_bench_help_exits_zero(capsys):
    with pytest.raises(SystemExit) as exit_info:
        bench.main(["--help"])
    assert exit_info.value.code == 0
    out = capsys.readouterr().out
    for flag in BENCH_FLAGS:
        assert flag in out
    for name in scenes.SCENES:
        assert name in out


def test_bench_defaults():
    args = bench.parse_args(["--output", "out.json"])
    assert args.device == "reference"
    assert args.scenes == list(scenes.SCENES)
    assert args.nenv == [1, 8, 64, 128, 512, 1024, 2048, 4096, 8192]
    assert (args.warmup_s, args.record_s) == (10.0, 5.0)
    assert (args.steps_per_call, args.substeps, args.cores, args.envs_per_partition) == (1, 1, None, 1)
    assert (args.fused, args.convergence_exit, args.balance_engines) == (False, False, False)
    assert (args.dense_inertia, args.matrix_engine_hessian) == (False, False)
    assert (args.check_steps, args.price_per_hour, args.seed, args.output) == (0, None, 0, "out.json")


def test_bench_parses_every_flag(tmp_path):
    output = str(tmp_path / "trainium.json")
    args = bench.parse_args([
        "--device", "trainium", "--scenes", "arm,boxstack", "--nenv", "2,16", "--warmup-s", "0",
        "--record-s", "1.5", "--steps-per-call", "4", "--fused", "--substeps", "2", "--cores", "8",
        "--envs-per-partition", "2", "--convergence-exit", "--balance-engines", "--dense-inertia",
        "--matrix-engine-hessian", "--check-steps", "3",
        "--price-per-hour", "1.25", "--seed", "7", "--output", output,
    ])
    assert vars(args) == dict(
        device="trainium", scenes=["arm", "boxstack"], nenv=[2, 16], warmup_s=0.0, record_s=1.5, steps_per_call=4,
        fused=True, substeps=2, cores=8, envs_per_partition=2, convergence_exit=True, balance_engines=True,
        dense_inertia=True, matrix_engine_hessian=True, check_steps=3, price_per_hour=1.25, seed=7, output=output,
    )
    assert bench.settings_record(args) == dict(fused=True, substeps=2, steps_per_call=4, cores=8,
                                               envs_per_partition=2, convergence_exit=True, balance_engines=True,
                                               dense_inertia=True, matrix_engine_hessian=True)


@pytest.mark.parametrize("device", bench.DEVICES)
def test_bench_accepts_every_device(device):
    assert bench.parse_args(["--device", device, "--output", "x.json"]).device == device


@pytest.mark.parametrize("argv", [
    [],
    ["--device", "gpu"],
    ["--scenes", "ant"],
    ["--scenes", "arm,"],
    ["--nenv", "0"],
    ["--nenv", "1,x"],
    ["--warmup-s", "-1"],
    ["--record-s", "nan"],
    ["--steps-per-call", "0"],
    ["--substeps", "0"],
    ["--cores", "0"],
    ["--envs-per-partition", "0"],
    ["--check-steps", "-1"],
    ["--price-per-hour", "0"],
    ["--seed", "-1"],
    ["--seed", "one"],
])
def test_bench_refuses_bad_arguments(argv, capsys):
    if argv:
        argv = [*argv, "--output", "x.json"]
    with pytest.raises(SystemExit) as exit_info:
        bench.parse_args(argv)
    assert exit_info.value.code == 2
    assert "error" in capsys.readouterr().err


def test_bench_default_settings_leave_the_default_path():
    args = bench.parse_args(["--output", "x.json"])
    with bench.settings(args):
        assert plan.fusion_enabled() is False
        assert plan.SUBSTEPS.get() == (1, False)
        assert launcher.step_settings().is_default()


def test_bench_settings_enter_every_requested_context():
    args = bench.parse_args(["--fused", "--substeps", "2", "--cores", "8", "--envs-per-partition", "2",
                             "--convergence-exit", "--balance-engines", "--dense-inertia", "--matrix-engine-hessian",
                             "--output", "x.json"])
    with bench.settings(args):
        assert plan.fusion_enabled() is True
        assert plan.SUBSTEPS.get() == (2, False)
        assert launcher.step_settings() == launcher.StepSettings(envs_per_partition=2, convergence_exit=True,
                                                                 balance_engines=True, dense_inertia=True,
                                                                 matrix_engine_hessian=True)
    assert plan.fusion_enabled() is False
    assert plan.SUBSTEPS.get() == (1, False)
    assert launcher.step_settings().is_default()


def test_bench_start_state_tiles_float32_states(models):
    model = models["humanoid_native"]
    qpos, qvel = bench.start_state(model, "humanoid_native", 20, 3)
    assert qpos.shape == (20, model.nq) and qvel.shape == (20, model.nv)
    assert qpos.dtype == qvel.dtype == np.float32
    assert qpos.flags.c_contiguous and qvel.flags.c_contiguous
    np.testing.assert_array_equal(qpos[16:], qpos[:4])
    np.testing.assert_array_equal(qvel[16:], qvel[:4])
    states = scenes.initial_states(model, scenes.START_STATES, 3, "humanoid_native")
    np.testing.assert_array_equal(qpos[:16], states[:, :model.nq].astype(np.float32))
    np.testing.assert_array_equal(qvel[:16], states[:, model.nq:].astype(np.float32))


def test_bench_route_keeps_only_route_keys():
    assert bench.route(None) is None
    assert bench.route({}) is None
    record = {"path": "fused", "substeps": 2, "envs_per_partition": 1, "segment": "step", "kernel": "k"}
    assert bench.route(record) == {"path": "fused", "substeps": 2, "envs_per_partition": 1}
    dropped = {"path": "segments", "settings_ignored": "why", "nstep": 1}
    assert bench.route(dropped) == {"path": "segments", "settings_ignored": "why"}


class FakeSim:
    """The read, flags and accounting calls of a simulation, with fixed answers."""

    def read(self, *fields, env_ids=None):
        values = {"ncon": np.array([2, 4]), "solver_niter": np.array([3, 5]), "time": np.array([0.0]),
                  "qpos": np.array([[0.0, 1.0], [np.nan, 0.0]], dtype=np.float32),
                  "qvel": np.array([[0.0], [0.0]], dtype=np.float32)}
        return {name: values[name] for name in fields}

    def flags(self):
        return {"flags": np.array([0, 3]), "decoded": {"nan": np.array([False, True]), "slow": np.array([0, 0])},
                "counters": {"contact": np.array([1, 2]), "constraint": np.array([0, 0])}}

    def accounting(self):
        return {"totals": {"sbuf_peak": 4096}}


class BrokenSim:
    """A simulation whose every observation fails."""

    def read(self, *fields, env_ids=None):
        raise KeyError("ncon")

    def flags(self):
        raise RuntimeError("no flags")

    def accounting(self):
        raise RuntimeError("no accounting")


def test_bench_observe_reads_contacts_iterations_flags_and_peak():
    notes = []
    out = bench.observe(FakeSim(), notes)
    assert notes == []
    assert out == dict(mean_ncon=3.0, mean_solver_niter=4.0, flags_nonzero=1, flags_set={"nan": 1},
                       overflow={"contact": 3, "constraint": 0}, nonfinite_envs=1, sbuf_peak=4096)
    json.dumps(harness.jsonable(out), allow_nan=False)


def test_bench_observe_records_what_it_could_not_read():
    notes = []
    out = bench.observe(BrokenSim(), notes)
    assert out == dict(mean_ncon=None, mean_solver_niter=None, flags_nonzero=None, flags_set=None, overflow=None,
                       nonfinite_envs=None, sbuf_peak=None)
    assert len(notes) == 5
    assert notes[2] == "flags: RuntimeError: no flags"


def fake_record(name, nenv, args):
    """A minimal successful run record."""
    return {"scene": name, "nenv": nenv, "env_steps_per_s": 100.0 * nenv, "first_step_s": 0.5}


def fake_check(name, nenv, args):
    """A minimal successful check record."""
    return {"scene": name, "nenv": min(nenv, bench.CHECK_ENVS), "device": args.device, "steps": args.check_steps,
            "finite": True, "qpos_max_abs_error": 0.0, "qvel_max_abs_error": 0.0, "qpos_final_abs_error": 0.0,
            "qvel_final_abs_error": 0.0}


def test_bench_main_writes_every_run(tmp_path, monkeypatch, capsys):
    output = tmp_path / "out" / "report.json"
    monkeypatch.setattr(bench, "run", fake_record)
    monkeypatch.setattr(bench, "check", lambda *a: pytest.fail("check runs only with --check-steps"))
    status = bench.main(["--scenes", "arm,boxstack", "--nenv", "1,8", "--output", str(output)])
    assert status == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert (report["schema"], report["kind"]) == (1, "neuron_sim")
    assert report["arguments"]["nenv"] == [1, 8]
    assert [(run["scene"], run["nenv"]) for run in report["runs"]] == [("arm", 1), ("arm", 8), ("boxstack", 1),
                                                                       ("boxstack", 8)]
    assert report["checks"] == []
    assert set(report["environment"]["packages"]) == set(harness.PACKAGES)
    assert len(capsys.readouterr().out.splitlines()) == 4


def test_bench_main_records_a_failed_run_and_goes_on(tmp_path, monkeypatch):
    output = tmp_path / "report.json"
    checked = []

    def run(name, nenv, args):
        if nenv == 1:
            raise RuntimeError("boom")
        return fake_record(name, nenv, args)

    def check(name, nenv, args):
        checked.append((name, nenv))
        return fake_check(name, nenv, args)

    monkeypatch.setattr(bench, "run", run)
    monkeypatch.setattr(bench, "check", check)
    status = bench.main(["--scenes", "arm,boxstack", "--nenv", "1,2,8", "--check-steps", "3",
                         "--output", str(output)])
    assert status == 1
    report = json.loads(output.read_text(encoding="utf-8"))
    assert len(report["runs"]) == 6
    assert report["runs"][0] == {"scene": "arm", "nenv": 1, "error": "RuntimeError: boom"}
    assert "error" not in report["runs"][1]
    # Each scene is checked once, at its first environment count that ran.
    assert checked == [("arm", 2), ("boxstack", 2)]
    assert [entry["scene"] for entry in report["checks"]] == ["arm", "boxstack"]


def test_bench_main_records_a_failed_check(tmp_path, monkeypatch):
    output = tmp_path / "report.json"

    def check(name, nenv, args):
        raise FloatingPointError("diverged")

    monkeypatch.setattr(bench, "run", fake_record)
    monkeypatch.setattr(bench, "check", check)
    status = bench.main(["--scenes", "arm", "--nenv", "8", "--check-steps", "2", "--output", str(output)])
    assert status == 1
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["checks"] == [{"scene": "arm", "nenv": bench.CHECK_ENVS, "error": "FloatingPointError: diverged"}]


def test_bench_main_fails_on_a_check_that_did_not_stay_finite(tmp_path, monkeypatch):
    # A check can return normally with finite=False (no exception): that is a failed check, exit status 1, and
    # the report still holds it and the later scenes.
    output = tmp_path / "report.json"

    def check(name, nenv, args):
        return {**fake_check(name, nenv, args), "finite": name != "arm", "qpos_max_abs_error": float("nan")}

    monkeypatch.setattr(bench, "run", fake_record)
    monkeypatch.setattr(bench, "check", check)
    status = bench.main(["--scenes", "arm,boxstack", "--nenv", "8", "--check-steps", "2", "--output", str(output)])
    assert status == 1
    report = json.loads(output.read_text(encoding="utf-8"))
    assert [(entry["scene"], entry["finite"]) for entry in report["checks"]] == [("arm", False), ("boxstack", True)]
    assert len(report["runs"]) == 2


# ---------------------------------------------------------------------------------------------------------
# The same actions on both sides


class RecordingSim:
    """The calls bench.run makes on a simulation: every action written and every step, nothing stepped."""

    instances = []

    def __init__(self, model, nenv, device):
        self.nenv, self.writes = nenv, []
        RecordingSim.instances.append(self)

    def write(self, **fields):
        for name, value in fields.items():
            if name not in ("qpos", "qvel"):
                self.writes.append((name, np.array(value)))

    def step(self, n):
        self.writes.append(("step", n))

    def read(self, *fields, env_ids=None):
        count = 1 if env_ids is not None else self.nenv
        return {name: np.zeros((count, 1), dtype=np.float32) for name in fields}

    def flags(self):
        return {"flags": np.zeros(self.nenv), "decoded": {}, "counters": {}}

    def accounting(self):
        return {}


class RecordingPool:
    """mujoco.rollout.Rollout without MuJoCo: records the controls of every call and keeps the state."""

    controls = []

    def __init__(self, nthread):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def rollout(self, model, datas, current, control, control_spec, state, sensordata):
        RecordingPool.controls.append(np.array(control))
        state[:] = current[:, None, :]


def _fixed_calls(calls):
    """A timed_window that makes exactly ``calls`` calls."""
    def window(step, warmup_s, record_s, sync, clock=None):
        for _ in range(calls):
            step()
        return dict(first_call_s=1.0, warmup_calls=0, warmup_s=0.0, calls=calls - 1, seconds=1.0)
    return window


@pytest.mark.parametrize("name, hold", [("humanoid_native", 1), ("arm", 1), ("arm", 2), ("boxstack", 3)])
def test_engine_and_baseline_get_the_same_actions_step_by_step(tmp_path, monkeypatch, name, hold):
    # For the same seed, every environment gets the same float32 action at the same step on both sides: the engine
    # draws one time step per call and holds it for --steps-per-call steps, the baseline draws whole chunks
    # time-major and holds each action for --hold-steps steps.
    nenv, chunk, steps = 3, 6, 12
    RecordingSim.instances.clear()
    RecordingPool.controls.clear()
    monkeypatch.setattr(bench.ns, "Sim", RecordingSim)
    monkeypatch.setattr(mujoco_baseline.rollout, "Rollout", RecordingPool)

    monkeypatch.setattr(harness, "timed_window", _fixed_calls(steps // hold))
    args = bench.parse_args(["--scenes", name, "--steps-per-call", str(hold), "--seed", "5", "--output", "x.json"])
    bench.run(name, nenv, args)
    engine, written = [], None
    for kind, value in RecordingSim.instances[0].writes:
        if kind == "step":
            engine.extend([written] * value)
        else:
            assert kind == scenes.action_field(name) and value.dtype == np.float32
            written = value
    engine = np.stack(engine, axis=1)                                        # (nenv, steps, width)

    monkeypatch.setattr(harness, "timed_window", _fixed_calls(steps // chunk))
    args = mujoco_baseline.parse_args(["--scenes", name, "--chunk-steps", str(chunk), "--hold-steps", str(hold),
                                       "--threads", "1", "--seed", "5", "--output", "x.json"])
    record = mujoco_baseline.run(name, nenv, args)
    assert record["hold_steps"] == hold
    baseline = np.concatenate(RecordingPool.controls, axis=1)               # (nenv, steps, width)
    assert baseline.dtype == np.float64 and baseline.shape == engine.shape
    np.testing.assert_array_equal(baseline, engine.astype(np.float64))
    assert not np.array_equal(engine[0], engine[1])                         # environments differ


def test_action_rows_are_time_major_float32(models):
    model = models["arm"]
    draw = scenes.sampler("arm", model)
    rows = scenes.action_rows(draw, np.random.default_rng([0, 2]), 3, 2)
    assert rows.shape == (3, 2, scenes.action_width("arm", model)) and rows.dtype == np.float32
    rng = np.random.default_rng([0, 2])
    one_at_a_time = np.stack([scenes.action_rows(draw, rng, 1, 2)[0] for _ in range(3)])
    np.testing.assert_array_equal(rows, one_at_a_time)


# ---------------------------------------------------------------------------------------------------------
# mujoco_baseline


def test_baseline_help_exits_zero(capsys):
    with pytest.raises(SystemExit) as exit_info:
        mujoco_baseline.main(["--help"])
    assert exit_info.value.code == 0
    out = capsys.readouterr().out
    for flag in BASELINE_FLAGS:
        assert flag in out


def test_baseline_defaults_and_flags(tmp_path):
    args = mujoco_baseline.parse_args(["--output", "cpu.json"])
    assert args.threads == (os.cpu_count() or 1)
    assert (args.chunk_steps, args.warmup_s, args.record_s, args.seed, args.price_per_hour) == (50, 10.0, 5.0, 0, None)
    assert args.scenes == list(scenes.SCENES)
    assert args.nenv == harness.parse_counts(harness.DEFAULT_NENV)
    output = str(tmp_path / "cpu.json")
    args = mujoco_baseline.parse_args(["--scenes", "quadruped", "--nenv", "4,32", "--threads", "3", "--warmup-s", "1",
                                       "--record-s", "2", "--chunk-steps", "10", "--seed", "4",
                                       "--price-per-hour", "0.5", "--output", output])
    assert vars(args) == dict(scenes=["quadruped"], nenv=[4, 32], threads=3, warmup_s=1.0, record_s=2.0,
                              chunk_steps=10, hold_steps=1, seed=4, price_per_hour=0.5, output=output)
    assert mujoco_baseline.parse_args(["--chunk-steps", "10", "--hold-steps", "5", "--output", output]).hold_steps == 5


@pytest.mark.parametrize("argv", [["--threads", "0"], ["--chunk-steps", "0"], ["--nenv", "-4"], ["--scenes", "x"],
                                  ["--hold-steps", "0"], ["--chunk-steps", "10", "--hold-steps", "3"]])
def test_baseline_refuses_bad_arguments(argv):
    with pytest.raises(SystemExit) as exit_info:
        mujoco_baseline.parse_args([*argv, "--output", "x.json"])
    assert exit_info.value.code == 2


@pytest.mark.parametrize("name", list(scenes.SCENES))
def test_baseline_control_spec_matches_the_action(name):
    expected = QFRC_APPLIED if scenes.SCENES[name].action == "joint_force" else CTRL
    assert mujoco_baseline.control_spec(name) == expected


@pytest.mark.parametrize("name", ["humanoid_native", "arm"])
def test_baseline_control_shapes(models, name):
    model = models[name]
    spec = mujoco_baseline.control_spec(name)
    values = mujoco_baseline.controls(name, model, 3, 5, np.random.default_rng(0))
    assert values.shape == (3, 5, mujoco.mj_stateSize(model, spec))
    assert values.shape[-1] == scenes.action_width(name, model)
    assert values.dtype == np.float64 and values.flags.c_contiguous
    np.testing.assert_array_equal(values, values.astype(np.float32))          # float32 values
    assert not np.array_equal(values[:, 0], values[:, 1])
    held = mujoco_baseline.controls(name, model, 3, 6, np.random.default_rng(0), hold=2)
    np.testing.assert_array_equal(held[:, 0::2], held[:, 1::2])
    np.testing.assert_array_equal(held[:, 0::2], values[:, :3])


def test_baseline_start_states_tile_float32_states(models):
    model = models["humanoid_native"]
    states = mujoco_baseline.start_states(model, "humanoid_native", 20, 2)
    assert states.shape == (20, mujoco.mj_stateSize(model, FULLPHYSICS))
    assert states.dtype == np.float64 and states.flags.c_contiguous
    np.testing.assert_array_equal(states[16:], states[:4])
    expected = scenes.initial_states(model, scenes.START_STATES, 2, "humanoid_native").astype(np.float32)
    data = mujoco.MjData(model)
    for row in (0, 5, 15):
        mujoco.mj_setState(model, data, states[row], FULLPHYSICS)
        np.testing.assert_array_equal(data.qpos, expected[row, :model.nq].astype(np.float64))
        np.testing.assert_array_equal(data.qvel, expected[row, model.nq:].astype(np.float64))
        assert data.time == 0.0


def test_baseline_start_states_match_the_engine_benchmark(models):
    model = models["quadruped"]
    states = mujoco_baseline.start_states(model, "quadruped", 3, 0)
    qpos, qvel = bench.start_state(model, "quadruped", 3, 0)
    data = mujoco.MjData(model)
    for row in range(3):
        mujoco.mj_setState(model, data, states[row], FULLPHYSICS)
        np.testing.assert_array_equal(data.qpos, qpos[row].astype(np.float64))
        np.testing.assert_array_equal(data.qvel, qvel[row].astype(np.float64))


@pytest.mark.parametrize("name, threads", [("humanoid_native", 1), ("arm", 1), ("humanoid_native", 2)])
def test_baseline_run_on_a_tiny_count(tmp_path, name, threads):
    args = mujoco_baseline.parse_args(["--scenes", name, "--nenv", "2", "--threads", str(threads), "--warmup-s", "0",
                                       "--record-s", "0", "--chunk-steps", "3", "--output",
                                       str(tmp_path / "cpu.json")])
    record = mujoco_baseline.run(name, 2, args)
    model = scenes.load(name)
    assert (record["scene"], record["nenv"], record["device"], record["threads"]) == (name, 2, "cpu", threads)
    assert record["options"] == scenes.used_options(model)
    assert record["action"]["field"] == scenes.action_field(name)
    assert record["chunk_steps"] == 3
    assert record["calls"] == 1 and record["warmup_calls"] == 0
    assert record["env_steps"] == record["calls"] * 3 * 2
    assert record["seconds"] > 0 and record["env_steps_per_s"] > 0
    assert record["env_steps_per_dollar"] is None
    assert record["nonfinite_envs"] == 0
    assert record["mean_ncon"] >= 0 and record["mean_solver_niter"] >= 0
    json.dumps(harness.jsonable(record), allow_nan=False)


def test_baseline_main_writes_a_report(tmp_path, capsys):
    output = tmp_path / "cpu" / "report.json"
    status = mujoco_baseline.main(["--scenes", "humanoid_native", "--nenv", "2", "--threads", "1", "--warmup-s", "0",
                                   "--record-s", "0", "--chunk-steps", "2", "--price-per-hour", "2.0",
                                   "--output", str(output)])
    assert status == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert (report["schema"], report["kind"], report["mujoco"], report["threads"]) == (1, "mujoco_cpu",
                                                                                       mujoco.__version__, 1)
    assert len(report["runs"]) == 1
    run = report["runs"][0]
    assert "error" not in run
    assert run["env_steps_per_dollar"] == pytest.approx(run["env_steps_per_s"] * 3600.0 / 2.0)
    assert "humanoid_native" in capsys.readouterr().out


def test_baseline_main_records_a_failed_run(tmp_path, monkeypatch):
    output = tmp_path / "report.json"

    def run(name, nenv, args):
        raise MemoryError("too many environments")

    monkeypatch.setattr(mujoco_baseline, "run", run)
    status = mujoco_baseline.main(["--scenes", "arm", "--nenv", "4", "--output", str(output)])
    assert status == 1
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["runs"] == [{"scene": "arm", "nenv": 4, "error": "MemoryError: too many environments"}]


def test_bench_records_the_matrix_settings():
    """--dense-inertia and --matrix-engine-hessian each enter their own setting, and the route keeps both keys."""
    assert {"dense_inertia", "matrix_engine_hessian"} <= set(bench.ROUTE_KEYS)
    for flag, expected in (("--dense-inertia", launcher.StepSettings(dense_inertia=True)),
                           ("--matrix-engine-hessian", launcher.StepSettings(matrix_engine_hessian=True))):
        args = bench.parse_args([flag, "--output", "x.json"])
        with bench.settings(args):
            assert launcher.step_settings() == expected
        assert launcher.step_settings().is_default()
