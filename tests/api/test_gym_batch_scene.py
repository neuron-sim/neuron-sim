"""GymBatch built from a Scene or a Sim: spaces, autoreset, seeded reset noise, action callbacks, closing."""

import inspect

import mujoco
import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim import errors, render
from neuron_sim.envs import scene as envs_scene
from neuron_sim.envs.gym_batch import GymBatch, Space
from neuron_sim.envs.joint_backend import JointBackend
from neuron_sim.scene import Scene

XML = """
<mujoco>
  <option timestep="0.01"/>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="2 2 .1"/>
    <body name="arm" pos="0 0 1">
      <joint name="shoulder" type="hinge" axis="0 1 0" range="-1.5 1.5"/>
      <geom type="capsule" fromto="0 0 0 .3 0 0" size=".04"/>
      <body name="forearm" pos=".3 0 0">
        <joint name="elbow" type="hinge" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 .3 0 0" size=".03"/>
      </body>
    </body>
    <body name="slider" pos="1 0 .5">
      <joint name="rail" type="slide" axis="1 0 0"/>
      <geom type="box" size=".05 .05 .05"/>
    </body>
    <body name="ball" pos="-1 0 .5">
      <freejoint name="ball"/>
      <geom type="sphere" size=".1"/>
    </body>
  </worldbody>
  <actuator>
    <position name="shoulder" joint="shoulder" kp="20" ctrlrange="-1 1"/>
    <position name="elbow" joint="elbow" kp="20"/>
    <motor name="rail" joint="rail" ctrlrange="-2 3"/>
  </actuator>
</mujoco>"""

RENDER_XML = """
<mujoco>
  <option gravity="0 0 0"/>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1"/>
    <geom type="plane" size="2 2 .1" rgba=".3 .6 .3 1"/>
    <body name="block" pos="0 0 .2">
      <joint name="push" type="slide" axis="1 0 0"/>
      <geom type="box" size=".2 .2 .2" rgba=".9 .2 .1 1"/>
    </body>
  </worldbody>
  <actuator><motor joint="push"/></actuator>
</mujoco>"""


@pytest.fixture(scope="module")
def mjm():
    return mujoco.MjModel.from_xml_string(XML)


def _drive(nenv, nu):
    action = np.zeros((nenv, nu), np.float32)
    action[:, 0] = 0.5
    action[:, 2] = 1.0
    return action


# ------------------------------------------------------------------------------------------------ sources


def test_unbuilt_scene_receives_options_and_is_built():
    scene = Scene(RENDER_XML)
    scene.add_camera("front", pos=(2.0, 0.0, 1.0), lookat=(0.0, 0.0, 0.2), resolution=(8, 6))
    env = GymBatch(scene, nenv=4, options=(render.Options(lighting=True),))
    assert env.scene is scene
    assert scene.built and env.sim is scene.sim
    assert env.nenv == env.sim.nenv == 4
    assert env.sim.device == "cpu"
    assert env.sim.solver("render") is not None
    env.reset()
    env.step(np.zeros((4, env.action_width), np.float32))
    assert env.sim.read("raster_rgb")["raster_rgb"].shape == (4, 1, 6, 8, 3)


def test_unbuilt_scene_defaults_to_one_environment():
    env = GymBatch(Scene(RENDER_XML))
    assert env.nenv == 1 and env.sim.device == "cpu"


def test_built_scene_with_other_nenv_is_refused():
    scene = Scene(RENDER_XML)
    sim = scene.build(4, "cpu")
    with pytest.raises(errors.InvalidArgumentError, match="nenv"):
        GymBatch(scene, nenv=8)
    with pytest.raises(ValueError, match="device"):
        GymBatch(scene, device="simulator")
    with pytest.raises(errors.InvalidArgumentError, match="options"):
        GymBatch(scene, options=(render.Options(lighting=True),))
    env = GymBatch(scene, nenv=4, device="cpu")
    assert env.sim is sim and env.scene is scene
    assert GymBatch(scene, device="reference").sim is sim


def test_from_sim():
    sim = ns.Sim(XML, nenv=3, device="cpu")
    env = GymBatch(sim)
    assert env.sim is sim and env.scene is None
    assert env.nenv == 3 and env.action_width == sim.mjmodel.nu
    obs, info = env.reset()
    np.testing.assert_array_equal(info["elapsed_steps"], np.zeros(3, np.int64), strict=True)
    obs, reward, terminated, truncated, info = env.step(_drive(3, env.action_width))
    assert obs.shape == (3, sim.mjmodel.nq + sim.mjmodel.nv)
    np.testing.assert_array_equal(info["elapsed_steps"], np.ones(3, np.int64), strict=True)
    with pytest.raises(errors.InvalidArgumentError, match="nenv"):
        GymBatch(sim, nenv=2)


def test_step_casts_lists_and_float64():
    env = GymBatch(XML, 2)
    env.reset()
    env.step(_drive(2, env.action_width).astype(np.float64))
    env.step(_drive(2, env.action_width).tolist())
    np.testing.assert_array_equal(env.sim.read("ctrl")["ctrl"], _drive(2, env.action_width), strict=True)


# ------------------------------------------------------------------------------------------------ spaces


def test_spaces_from_control_ranges(mjm):
    env = GymBatch(XML, 5)
    single, batch = env.single_action_space, env.action_space
    assert isinstance(single, Space)
    assert single.shape == (mjm.nu,) and single.dtype == np.float32
    assert batch.shape == (5, mjm.nu) and batch.dtype == np.float32
    np.testing.assert_array_equal(mjm.actuator_ctrllimited.astype(bool), [True, False, True])
    np.testing.assert_array_equal(single.low, np.array([-1, -np.inf, -2], np.float32), strict=True)
    np.testing.assert_array_equal(single.high, np.array([1, np.inf, 3], np.float32), strict=True)
    np.testing.assert_array_equal(batch.low, np.tile(single.low, (5, 1)), strict=True)
    np.testing.assert_array_equal(batch.high, np.tile(single.high, (5, 1)), strict=True)
    assert not single.low.flags.writeable

    width = mjm.nq + mjm.nv
    assert env.single_observation_space.shape == (width,)
    assert env.observation_space.shape == (5, width)
    assert env.observation_space.dtype == np.float32
    assert np.all(np.isneginf(env.observation_space.low)) and np.all(np.isposinf(env.observation_space.high))


def test_callback_spaces_are_unbounded():
    sim = ns.Sim(XML, nenv=2)
    arm = sim.entity("arm")
    env = GymBatch(sim, action=arm.control_dofs_position, action_width=2,
                   observation=lambda state: state["qpos"][:, :2].astype(np.float64))
    assert env.single_action_space.shape == (2,) and env.action_space.shape == (2, 2)
    assert np.all(np.isinf(env.action_space.low)) and np.all(np.isinf(env.action_space.high))
    single = env.single_observation_space
    assert (single.shape, single.dtype) == ((2,), np.dtype(np.float64))
    assert np.all(np.isneginf(single.low)) and np.all(np.isposinf(single.high))
    assert env.observation_space.shape == (2, 2)


def test_bad_observation_fails_at_step_not_construction():
    calls = []

    def observation(state):
        calls.append(1)
        return np.ones((3, 2))

    env = GymBatch(XML, 4, observation=observation)
    assert not calls
    with pytest.raises(ValueError, match="observation"):
        env.step(np.zeros((4, env.action_width), np.float32))
    with pytest.raises(errors.ShapeError, match="observation"):
        _ = env.observation_space


# --------------------------------------------------------------------------------------------- autoreset


def test_autoreset_one_terminated_row(mjm):
    nenv = 4
    schedule = iter([np.zeros(nenv, bool), np.array([False, True, False, False]), np.zeros(nenv, bool)])
    env = GymBatch(XML, nenv, autoreset=True, terminated=lambda state: next(schedule))
    plain = GymBatch(XML, nenv)
    start, _ = env.reset()
    plain.reset()
    action = _drive(nenv, env.action_width)

    obs, _, terminated, truncated, info = env.step(action)
    expected, *_ = plain.step(action)
    np.testing.assert_array_equal(obs, expected, strict=True)
    np.testing.assert_array_equal(info["final_observation"], expected, strict=True)
    np.testing.assert_array_equal(info["autoreset"], np.zeros(nenv, bool), strict=True)
    np.testing.assert_array_equal(info["elapsed_steps"], np.ones(nenv, np.int64), strict=True)
    np.testing.assert_array_equal(info["final_elapsed_steps"], np.ones(nenv, np.int64), strict=True)

    obs, _, terminated, truncated, info = env.step(action)
    expected, *_ = plain.step(action)
    np.testing.assert_array_equal(terminated, [False, True, False, False], strict=True)
    assert not truncated.any()
    np.testing.assert_array_equal(info["autoreset"], [False, True, False, False], strict=True)
    np.testing.assert_array_equal(info["final_observation"], expected, strict=True)
    np.testing.assert_array_equal(info["final_elapsed_steps"], np.full(nenv, 2, np.int64), strict=True)
    np.testing.assert_array_equal(info["elapsed_steps"], np.array([2, 0, 2, 2], np.int64), strict=True)
    np.testing.assert_array_equal(obs[[0, 2, 3]], expected[[0, 2, 3]], strict=True)
    np.testing.assert_array_equal(obs[1], start[1], strict=True)
    assert not np.array_equal(info["final_observation"][1], obs[1])
    np.testing.assert_array_equal(env.sim.read("qpos")["qpos"][1], mjm.qpos0.astype(np.float32))

    _, _, _, _, info = env.step(action)
    np.testing.assert_array_equal(info["elapsed_steps"], np.array([3, 1, 3, 3], np.int64), strict=True)
    np.testing.assert_array_equal(info["autoreset"], np.zeros(nenv, bool), strict=True)


def test_autoreset_on_truncation():
    env = GymBatch(XML, 3, max_episode_steps=2, autoreset=True)
    start, _ = env.reset()
    action = _drive(3, env.action_width)
    env.step(action)
    env.reset([0])
    obs, _, terminated, truncated, info = env.step(action)
    assert not terminated.any()
    np.testing.assert_array_equal(truncated, [False, True, True], strict=True)
    np.testing.assert_array_equal(info["autoreset"], [False, True, True], strict=True)
    np.testing.assert_array_equal(info["final_elapsed_steps"], np.array([1, 2, 2], np.int64), strict=True)
    np.testing.assert_array_equal(info["elapsed_steps"], np.array([1, 0, 0], np.int64), strict=True)
    np.testing.assert_array_equal(obs[1:], start[1:], strict=True)
    np.testing.assert_array_equal(obs[0], info["final_observation"][0], strict=True)
    assert not np.array_equal(info["final_observation"][1:], obs[1:])
    _, _, _, truncated, info = env.step(action)
    np.testing.assert_array_equal(truncated, [True, False, False], strict=True)
    np.testing.assert_array_equal(info["elapsed_steps"], np.array([0, 1, 1], np.int64), strict=True)


def test_no_autoreset_keeps_info_unchanged():
    env = GymBatch(XML, 2, max_episode_steps=1)
    env.reset()
    _, _, _, truncated, info = env.step(_drive(2, env.action_width))
    assert truncated.all()
    assert set(info) == {"elapsed_steps", "bad_state", "bad_ctrl"}
    assert not info["bad_state"].any() and not info["bad_ctrl"].any()


# ----------------------------------------------------------------------------------------------- seeding


def test_seeded_reset_noise(mjm):
    def start(seed, **kwargs):
        env = GymBatch(XML, 6, seed=seed, reset_noise=0.1)
        env.reset(**kwargs)
        return env, env.sim.read("qpos", "qvel")

    first, a = start(3)
    _, b = start(3)
    _, c = start(4)
    for name in ("qpos", "qvel"):
        np.testing.assert_array_equal(a[name], b[name], strict=True)
    assert not np.array_equal(a["qpos"], c["qpos"])
    assert isinstance(first.rng, np.random.Generator)

    noisy = [int(mjm.jnt_qposadr[mjm.joint(name).id]) for name in ("shoulder", "elbow", "rail")]
    ball = int(mjm.jnt_qposadr[mjm.joint("ball").id])
    qpos0 = mjm.qpos0.astype(np.float32)
    offsets = a["qpos"][:, noisy] - qpos0[noisy]
    assert np.all(np.abs(offsets) <= 0.1 + 1e-6) and np.any(offsets != 0)
    np.testing.assert_array_equal(a["qpos"][:, ball:ball + 7], np.tile(qpos0[ball:ball + 7], (6, 1)), strict=True)
    assert np.all(np.abs(a["qvel"]) <= 0.1 + 1e-6) and np.any(a["qvel"] != 0)
    assert len({row.tobytes() for row in a["qpos"]}) == 6

    first.step(_drive(6, first.action_width))
    first.reset(seed=3)
    again = first.sim.read("qpos", "qvel")
    for name in ("qpos", "qvel"):
        np.testing.assert_array_equal(again[name], a[name], strict=True)


def test_reset_overrides_are_not_noised(mjm):
    env = GymBatch(XML, 2, seed=0, reset_noise=0.5)
    qpos = np.tile(mjm.qpos0.astype(np.float32), (2, 1))
    qpos[:, 0] = 0.25
    env.reset(qpos=qpos)
    np.testing.assert_array_equal(env.sim.read("qpos")["qpos"], qpos, strict=True)
    assert np.any(env.sim.read("qvel")["qvel"] != 0)


@pytest.mark.parametrize(("noise", "error"), [(-0.1, errors.InvalidArgumentError), (float("nan"), ValueError),
                                              ("0.1", TypeError), (True, errors.InvalidTypeError)])
def test_invalid_reset_noise(noise, error):
    with pytest.raises(error, match="reset_noise"):
        GymBatch(XML, reset_noise=noise)


# ------------------------------------------------------------------------------------------------ action


def test_action_callback_drives_position_servos():
    sim = ns.Sim(XML, nenv=4, device="cpu")
    arm = sim.entity("arm")
    env = GymBatch(sim, action=lambda targets: arm.control_dofs_position(targets), action_width=2)
    assert env.action_width == 2
    env.reset()
    targets = np.array([[0.1, -0.2], [0.3, 0.4], [-0.5, 0.6], [0.7, -0.8]], np.float32)
    env.step(targets.tolist())
    ctrl = env.sim.read("ctrl")["ctrl"]
    np.testing.assert_allclose(ctrl[:, :2], targets, rtol=0, atol=1e-6)
    np.testing.assert_array_equal(ctrl[:, 2], np.zeros(4, np.float32), strict=True)
    with pytest.raises(errors.ShapeError, match="action"):
        env.step(np.zeros((4, 3), np.float32))


def test_action_arguments_checked():
    with pytest.raises(errors.InvalidArgumentError, match="action_width"):
        GymBatch(XML, action=lambda a: None)
    with pytest.raises(TypeError, match="action"):
        GymBatch(XML, action=3, action_width=1)
    with pytest.raises(ValueError, match="action_width"):
        GymBatch(XML, action=lambda a: None, action_width=0)
    with pytest.raises(errors.InvalidArgumentError, match="action_width"):
        GymBatch(XML, action_width=2)
    assert GymBatch(XML, action_width=3).action_width == 3


def test_action_width_can_be_read_after_the_build():
    scene = Scene(XML)
    arm = scene.entity("arm")
    env = GymBatch(scene, nenv=3, device="cpu", action=arm.control_dofs_position,
                   action_width=lambda: arm.n_dofs)
    assert scene.built and env.action_width == 2
    assert env.action_space.shape == (3, 2)
    env.reset()
    env.step(np.full((3, 2), 0.2, np.float32))
    np.testing.assert_allclose(env.sim.read("ctrl")["ctrl"][:, :2], 0.2, rtol=0, atol=1e-6)


def test_documented_example_builds_first():
    scene = Scene()
    scene.add_plane()
    arm = scene.add_robot(ns.asset("arm"), pos=(0, 0, 0.15), world=False, fixed_base=True, kp=50.0, kv=5.0)
    sim = scene.build(nenv=4, device="cpu")
    env = GymBatch(sim, action=arm.control_dofs_position, action_width=arm.n_dofs, max_episode_steps=3,
                   autoreset=True, seed=0, reset_noise=0.05)
    obs, _ = env.reset()
    obs, *_ = env.step(np.zeros((4, arm.n_dofs), np.float32))
    assert obs.shape[0] == 4


# ------------------------------------------------------------------------------------------------ GymStep


@pytest.mark.parametrize("name,value", [("autoreset", True), ("seed", 0), ("reset_noise", 0.1),
                                        ("action", lambda a: None), ("action_width", 2)])
def test_gym_step_refuses_the_gym_batch_only_arguments(name, value):
    from neuron_sim.envs.gym_step_extension import GymStep

    with pytest.raises(errors.InvalidArgumentError, match=name):
        GymStep(XML, 2, **{name: value})


def test_gym_step_device_default_is_left_to_gym_batch():
    from neuron_sim.envs.gym_step_extension import GymStep

    parameters = inspect.signature(GymStep).parameters
    assert parameters["nenv"].default is None
    assert parameters["device"].default is None


# ------------------------------------------------------------------------------------------------ closing


def test_close_then_step_raises():
    env = GymBatch(XML, 2)
    env.reset()
    env.close()
    assert env.closed and env.sim is None and env.scene is None
    with pytest.raises(errors.InvalidArgumentError, match="closed"):
        env.step(np.zeros((2, 3), np.float32))
    with pytest.raises(ValueError, match="closed"):
        env.reset()
    assert env.action_space.shape == (2, 3)


def test_context_manager_closes():
    with GymBatch(XML, 2) as env:
        env.reset()
        assert not env.closed
    assert env.closed


# ---------------------------------------------------------------------------------------- device defaults


def test_default_devices_are_public_names():
    assert inspect.signature(JointBackend).parameters["device"].default == "cpu"
    assert inspect.signature(envs_scene.Scene).parameters["device"].default == "cpu"
    assert inspect.signature(GymBatch).parameters["device"].default is None
    assert JointBackend(XML, 2, "cpu").sim.device == "cpu"
    assert JointBackend(XML).sim.device == "cpu"
    view = envs_scene.Scene(XML, 2, "cpu")
    assert view.sim.device == "cpu"
    assert envs_scene.Scene(XML).sim.device == "cpu"
    assert envs_scene.Scene(XML, 1, "reference").sim.device == "cpu"
    with pytest.raises(errors.DeviceError, match="Unknown device"):
        envs_scene.Scene(XML, 1, "gpu")
    with pytest.raises(ValueError, match="Unknown device"):
        GymBatch(XML, 1, "gpu")
