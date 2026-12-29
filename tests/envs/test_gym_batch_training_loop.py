"""GymBatch as a training loop: a diverged row, a bad action, reset starts and the action rate.

Four findings of a review of ``GymBatch`` (each case below failed before the fix):

1. A diverged row (the engine's BAD_STATE flag) was not reported in ``info`` and never restarted: NaN observation
   and reward on every step. Now ``info["bad_state"]`` reports it, its reward is 0.0, it is terminated and
   autoreset restarts it; the other rows step bit for bit as in a batch where nothing diverged.
2. A NaN action became zero control with no signal. Now ``info["bad_ctrl"]`` reports the rows whose controls the
   step set to zero (the actuation guard, MuJoCo's ``mjWARN_BADCTRL``).
3. ``reset_noise`` ignored joint limits (a start on a limit began outside the range in about half the rows), and an
   autoreset always started from ``qpos0``. Now the noise interval is cut to the range, ``reset_policy=`` is used on
   every reset, and an autoreset starts from the row's last explicit keyframe.
4. One action was always one physics step. Now ``decimation=K`` holds an action for ``sim.step(K)``; rewards and
   ``elapsed_steps`` count decisions; ``ns.substeps`` groups the K steps on the device.

The device cases run on cpu, on the simulator and on trainium code whose launches run in the NKI simulator
(tests/support/simulated_trainium.py); tests/chip/envs/test_gym_batch_training_loop.py runs them on a NeuronCore.
"""

from contextlib import contextmanager

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import errors
from neuron_sim.envs.gym_batch import GymBatch
from neuron_sim.envs.gym_step_extension import GymStep

# A pendulum hinge whose start (0) is on the lower end of its range [0, 1], and a free slide; two motors.
XML = """<mujoco>
  <compiler angle="radian"/>
  <option timestep="0.002"/>
  <worldbody>
    <body><joint name="h" type="hinge" axis="0 1 0" range="0 1" limited="true"/>
      <geom type="capsule" fromto="0 0 0 .3 0 -.3" size=".03" mass="1"/></body>
    <body pos=".8 0 0"><joint name="s" type="slide" axis="1 0 0"/>
      <geom type="box" size=".05 .05 .05" mass="1"/></body>
  </worldbody>
  <actuator><motor joint="h" gear="5"/><motor joint="s"/></actuator>
  <keyframe><key qpos="1 0.2"/></keyframe>
</mujoco>"""
DT = 0.002

DEVICES = ("cpu", pytest.param("simulator", marks=pytest.mark.simulator),
           pytest.param("trn", marks=pytest.mark.simulator))


@contextmanager
def on(device):
    """The device name for GymBatch: ``"trn"`` is trainium with every launch in the NKI simulator, ``"chip"`` a
    NeuronCore."""
    if device == "trn":
        from tests.support.simulated_trainium import trainium

        with trainium():
            yield "trainium"
    else:
        yield "trainium" if device == "chip" else device


def same(actual, expected):
    assert_array_equal(actual, expected, strict=True)


def drive(nenv, t):
    """A distinct finite action for every row and step."""
    rows = np.arange(nenv, dtype=np.float32)[:, None]
    return (np.array([[0.4, -0.3]], np.float32) * (1 + rows) * np.float32(1 + t)).astype(np.float32)


def _reward(state):
    return -np.square(state["qvel"]).sum(axis=1)


# ----------------------------------------------------------------------------------- 1. a diverged row


def diverged_run(device, autoreset=True):
    """Three rows; row 1 diverges in step 1 (qvel 1e30 written before it). Returns the steps of that batch and of a
    batch where nothing diverged and row 1 is reset after step 1 instead (with autoreset; untouched without)."""
    with on(device) as name:
        runs = []
        for diverge in (True, False):
            env = GymBatch(XML, nenv=3, device=name, autoreset=autoreset, reward=_reward,
                           terminated=lambda state: state["qpos"][:, 0] > 2.0)
            assert env.sim.device == name
            env.reset()
            steps = [env.step(drive(3, 0))]
            if diverge:
                env.sim.write([1], qvel=np.array([[1e30, 0.0]], np.float32))
            steps.append(env.step(drive(3, 1)))
            if not diverge and autoreset:
                env.reset([1])
            steps.append(env.step(drive(3, 2)))
            runs.append(steps)
        return runs


def check_diverged_autoreset(runs):
    bad, clean = runs
    obs, reward, terminated, truncated, info = bad[1]
    same(info["bad_state"], np.array([False, True, False]))
    same(info["autoreset"], np.array([False, True, False]))
    same(terminated, np.array([False, True, False]))
    assert reward[1] == 0.0 and np.isfinite(reward).all()
    assert np.isfinite(obs).all()                                       # row 1 restarted
    assert not np.isfinite(info["final_observation"][1]).all()          # kept for debugging
    same(info["final_elapsed_steps"], np.array([2, 2, 2], np.int64))
    same(info["elapsed_steps"], np.array([2, 0, 2], np.int64))
    # the other rows step bit for bit as in the batch where nothing diverged
    for index in (0, 2):
        same(obs[index], clean[1][0][index])
        same(reward[index], clean[1][1][index])
    # the restarted row is a reset row like any other: the next step is bit for bit the clean batch's
    later, later_clean = bad[2], clean[2]
    same(later[0], later_clean[0])
    same(later[1], later_clean[1])
    same(later[4]["bad_state"], np.zeros(3, bool))
    same(later[4]["elapsed_steps"], later_clean[4]["elapsed_steps"])
    assert not bad[0][4]["bad_state"].any()


@pytest.mark.parametrize("device", DEVICES)
def test_a_diverged_row_is_reported_restarted_and_the_others_keep_their_bits(device):
    check_diverged_autoreset(diverged_run(device))


def check_diverged_without_autoreset(runs):
    bad, clean = runs
    for obs, reward, terminated, _, info in bad[1:]:
        same(info["bad_state"], np.array([False, True, False]))         # reported on every step
        same(terminated, np.array([False, True, False]))
        assert reward[1] == 0.0 and np.isfinite(reward).all()
        assert not np.isfinite(obs[1]).all()                            # nothing restarts it
    for step, reference in zip(bad, clean, strict=True):
        for index in (0, 2):
            same(step[0][index], reference[0][index])


def test_a_diverged_row_without_autoreset_is_reported_until_it_is_reset():
    check_diverged_without_autoreset(diverged_run("cpu", autoreset=False))


@pytest.mark.parametrize("callable_action", [False, True])
def test_the_flags_come_in_the_one_read_of_a_step(callable_action):
    """One ``sim.read`` a step, holding ``fields``, ``flags`` and (an action callable without ``ctrl`` in ``fields``)
    ``ctrl``: on trainium the flags cost no read of their own. The callbacks see ``fields`` only."""
    seen = []
    kwargs = dict(action=_writer(), action_width=2) if callable_action else {}
    env = GymBatch(XML, nenv=2, fields=("qpos", "qvel"), reward=lambda state: seen.append(set(state)) or
                   np.zeros(2), **kwargs)
    if callable_action:
        kwargs["action"].env = env
    env.reset()
    reads = []
    read = env.sim.read
    env.sim.read = lambda *names, **options: reads.append(names) or read(*names, **options)
    env.step(np.zeros((2, 2), np.float32))
    assert reads == [("qpos", "qvel", "flags", "ctrl") if callable_action else ("qpos", "qvel", "flags")]
    assert seen == [{"qpos", "qvel"}]


# ------------------------------------------------------------------------------------- 2. a bad action


class _writer:
    """An action callable that writes the action to ``ctrl`` of the GymBatch given to it after construction."""

    env = None

    def __call__(self, action):
        self.env.sim.write(ctrl=action)


def bad_action_run(device, callable_action):
    """Row 1's first action has NaN in channel 0. Returns the steps, and those of a batch where that action is
    zero instead."""
    with on(device) as name:
        runs = []
        for poisoned in (True, False):
            kwargs = {}
            if callable_action:
                kwargs = dict(action=_writer(), action_width=2, fields=("qpos", "qvel"))
            env = GymBatch(XML, nenv=2, device=name, **kwargs)
            assert env.sim.device == name
            if callable_action:
                kwargs["action"].env = env
            env.reset()
            first = drive(2, 0)
            first[1] = [np.nan, 1.0] if poisoned else [0.0, 0.0]
            runs.append([env.step(first), env.step(drive(2, 1))])
        return runs


def check_bad_action(runs):
    bad, zero = runs
    same(bad[0][4]["bad_ctrl"], np.array([False, True]))
    same(zero[0][4]["bad_ctrl"], np.zeros(2, bool))
    same(bad[1][4]["bad_ctrl"], np.zeros(2, bool))                      # clears with the next finite action
    for step, reference in zip(bad, zero, strict=True):
        same(step[0], reference[0])                                     # the NaN row acted as zero control
        assert not step[4]["bad_state"].any()


@pytest.mark.parametrize("device", DEVICES)
def test_a_nan_action_is_flagged_and_acts_as_zero(device):
    check_bad_action(bad_action_run(device, callable_action=False))


def test_a_nan_action_through_an_action_callable_is_flagged():
    check_bad_action(bad_action_run("cpu", callable_action=True))


def test_bad_ctrl_follows_the_guard_after_clamping():
    """An infinity on a ctrl-limited channel is clamped, not zeroed (no flag); above 1e10 unclamped is zeroed."""
    limited = XML.replace('<motor joint="h" gear="5"/>', '<motor joint="h" gear="5" ctrlrange="-1 1"/>')
    env = GymBatch(limited, nenv=3)
    env.reset()
    action = np.array([[np.inf, 0.0], [0.0, 2e10], [0.0, 1e10]], np.float32)
    *_, info = env.step(action)
    same(info["bad_ctrl"], np.array([False, True, False]))


# -------------------------------------------------------------------------------- 3. reset starts


def test_reset_noise_starts_every_row_inside_the_joint_range():
    nenv, noise = 1000, 0.05
    env = GymBatch(XML, nenv=nenv, seed=0, reset_noise=noise, max_episode_steps=1, autoreset=True)
    obs, _ = env.reset()
    hinge = obs[:, 0]
    assert np.all((hinge >= 0) & (hinge <= np.float32(noise)))          # 473 of 1000 were below 0 before
    # the draw: the slide (no limit) gets qpos0 + offset bit for bit as before; the hinge the same offset's place in
    # [-noise, noise] mapped onto the interval cut to the range, [0, noise]
    offsets = np.random.default_rng(0).uniform(-noise, noise, (nenv, 2))
    same(obs[:, 1], (0.0 + offsets[:, 1]).astype(np.float32))
    unit = (offsets[:, 0] + noise) / (2 * noise)
    same(hinge, np.clip(unit * noise, 0.0, noise).astype(np.float32))
    *_, info = env.step(np.zeros((nenv, 2), np.float32))                # every row truncated and restarted
    assert info["autoreset"].all()
    restarted = env.sim.read("qpos")["qpos"][:, 0]
    assert np.all((restarted >= 0) & (restarted <= np.float32(noise)))
    again = GymBatch(XML, nenv=nenv, seed=0, reset_noise=noise).reset()[0]
    same(again, obs)                                                    # equal seeds, equal starts


def test_reset_noise_around_a_keyframe_on_the_upper_limit_and_its_autoreset():
    env = GymBatch(XML, nenv=200, seed=1, reset_noise=0.05, max_episode_steps=1, autoreset=True)
    obs, _ = env.reset(keyframe=0)
    assert np.all((obs[:, 0] >= np.float32(0.95)) & (obs[:, 0] <= 1.0))
    env.step(np.zeros((200, 2), np.float32))
    qpos = env.sim.read("qpos")["qpos"]
    assert np.all((qpos[:, 0] >= np.float32(0.95)) & (qpos[:, 0] <= 1.0))  # the autoreset starts from the keyframe
    assert np.all(np.abs(qpos[:, 1] - 0.2) <= 0.05 + 1e-6)


def test_an_autoreset_starts_from_the_rows_last_keyframe():
    env = GymBatch(XML, nenv=3, max_episode_steps=1, autoreset=True)
    env.reset([0, 2], keyframe=0)
    env.step(np.zeros((3, 2), np.float32))
    key = np.array([1.0, 0.2], np.float32)
    qpos = env.sim.read("qpos")["qpos"]
    same(qpos[0], key)
    same(qpos[2], key)
    same(qpos[1], np.zeros(2, np.float32))                              # never given a keyframe: the model start
    env.reset([0])                                                      # an explicit reset without one forgets it
    env.step(np.zeros((3, 2), np.float32))
    qpos = env.sim.read("qpos")["qpos"]
    same(qpos[0], np.zeros(2, np.float32))
    same(qpos[2], key)


def test_reset_noise_refuses_a_start_too_far_outside_the_range():
    outside = XML.replace('range="0 1"', 'range="0.5 1"')
    env = GymBatch(outside, nenv=2, reset_noise=0.1)
    with pytest.raises(errors.InvalidArgumentError, match="reset_noise: joint 0 starts at 0"):
        env.reset()
    env = GymBatch(outside, nenv=2, reset_noise=0.6)                    # the cut interval is [0.5, 0.6]
    qpos = env.reset()[0][:, 0]
    assert np.all((qpos >= np.float32(0.5)) & (qpos <= np.float32(0.6)))


def policy_run(device):
    """A JointUniform reset policy given to GymBatch, against the same policy given to Sim.reset."""
    policy = ns.reset.JointUniform(pos=0.3, vel=0.2, seed=3)
    with on(device) as name:
        env = GymBatch(XML, nenv=3, device=name, reset_policy=policy, max_episode_steps=1, autoreset=True)
        plain = ns.Sim(XML, nenv=3, device=name)
        assert env.sim.device == plain.device == name
        env.reset()
        plain.reset(policy=policy)
        first = env.sim.read("qpos", "qvel"), plain.read("qpos", "qvel")
        *_, info = env.step(np.zeros((3, 2), np.float32))
        assert info["autoreset"].all()
        plain.reset(policy=policy)
        second = env.sim.read("qpos", "qvel"), plain.read("qpos", "qvel")
        return first, second


@pytest.mark.parametrize("device", DEVICES)
def test_a_reset_policy_is_used_on_explicit_and_automatic_resets(device):
    first, second = policy_run(device)
    for actual, expected in (first, second):
        for name in ("qpos", "qvel"):
            same(actual[name], expected[name])
        assert np.all((actual["qpos"][:, 0] >= 0) & (actual["qpos"][:, 0] <= np.float32(0.3)))
    assert not np.array_equal(first[0]["qpos"], second[0]["qpos"])      # the next episode draws anew


@pytest.mark.parametrize(("kwargs", "error", "match"), [
    (dict(reset_policy=5), errors.InvalidTypeError, "reset_policy"),
    (dict(reset_policy=ns.reset.JointUniform(pos=0.1), reset_noise=0.1), errors.InvalidArgumentError,
     "reset_noise or reset_policy"),
    (dict(decimation=0), errors.InvalidArgumentError, "decimation"),
    (dict(decimation=-2), errors.InvalidArgumentError, "decimation"),
    (dict(decimation=True), errors.InvalidTypeError, "decimation"),
    (dict(decimation=2.0), errors.InvalidTypeError, "decimation"),
])
def test_bad_reset_policy_and_decimation_are_refused(kwargs, error, match):
    with pytest.raises(error, match=match):
        GymBatch(XML, nenv=2, **kwargs)


@pytest.mark.parametrize("name", ["reset_policy", "decimation"])
def test_gym_step_refuses_the_new_arguments(name):
    with pytest.raises(errors.InvalidArgumentError, match=name):
        GymStep(XML, nenv=2, **{name: 2})


# ----------------------------------------------------------------------------------- 4. decimation


def decimation_run(device, decimation, calls):
    """GymBatch with ``decimation`` for ``calls`` steps, against a Sim stepped once per physics step."""
    with on(device) as name:
        env = GymBatch(XML, nenv=2, device=name, decimation=decimation, max_episode_steps=calls)
        plain = ns.Sim(XML, nenv=2, device=name)
        assert env.sim.device == plain.device == name
        env.reset()
        plain.reset()
        results = []
        for t in range(calls):
            action = drive(2, t)
            step = env.step(action)
            plain.write(ctrl=action)
            for _ in range(decimation):
                plain.step()
            results.append((step, env.sim.read("qpos", "qvel", "time"), plain.read("qpos", "qvel", "time")))
        return results


def check_decimation(results, decimation):
    for t, (step, actual, expected) in enumerate(results):
        for name in ("qpos", "qvel", "time"):
            same(actual[name], expected[name])
        np.testing.assert_allclose(actual["time"], (t + 1) * decimation * DT, rtol=1e-5)
        same(step[4]["elapsed_steps"], np.full(2, t + 1, np.int64))
        same(step[3], np.full(2, t + 1 == len(results)))                # max_episode_steps counts decisions


def test_decimation_holds_the_action_for_ten_physics_steps():
    check_decimation(decimation_run("cpu", 10, 2), 10)


@pytest.mark.parametrize("device", DEVICES[1:])
def test_decimation_on_the_devices(device):
    check_decimation(decimation_run(device, 2, 2), 2)


@pytest.mark.simulator
def test_substeps_group_the_steps_of_one_decision():
    """``ns.substeps(K)`` around a step with ``decimation=K`` runs the K steps as one device program; with one
    physics step a call (the old behaviour) it changed nothing."""
    env = GymBatch(XML, nenv=2, device="simulator", decimation=2)
    env.reset()
    with ns.substeps(2):
        *_, info = env.step(drive(2, 0))
    run = env.sim.last_run()
    assert run["nstep"] == 2 and run["substeps"] == 2 and run["settings_ignored"] is None
    np.testing.assert_allclose(env.sim.read("time")["time"], 2 * DT, rtol=1e-5)
    same(info["elapsed_steps"], np.ones(2, np.int64))


@pytest.mark.simulator
def test_decimation_steps_a_free_cable_one_physics_step_at_a_time():
    """A free cable binds its next frame after every physics step: three decisions of three steps give the cable
    of nine single steps, bit for bit."""
    from tests.envs.test_gym_scene_deformables import _cable_scene

    positions = []
    for decimation, calls in ((3, 3), (1, 9)):
        scene, rope = _cable_scene()
        env = GymBatch(scene, nenv=2, device="simulator", decimation=decimation)
        for _ in range(calls):
            env.step(np.zeros((2, env.action_width), np.float32))
        positions.append((rope.get_positions(), env.sim.read("time")["time"]))
    same(positions[0][0], positions[1][0])
    same(positions[0][1], positions[1][1])
