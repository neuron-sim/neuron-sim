"""``launcher.kinematics``: the body poses and velocities the current state gives, with the state left unchanged.

The rigid load terms and the joined-link terms that act on the bodies (rigid_fem_cable_joint,
rigid_cloth_cable_joint) take the bodies as the coming step starts from it. It runs the kinematics, centre-of-mass
and com_vel passes of the step: on cpu and the simulator on a copy of the state, on trainium on the resident batch
with every field they write in scratch storage of the batch. The values are those of a forward pass of the same
state, on every device; on trainium no tensor of the batch is written.

The trainium cases run on ``tests.support.simulated_trainium`` (the trainium code with its launches in the NKI
simulator); ``tests/chip/runtime/test_resident_kinematics.py`` runs them on a NeuronCore.
"""

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim.runtime import launcher
from neuron_sim.sim import Sim

XML = """
<mujoco>
  <worldbody>
    <body name="mocap" mocap="true" pos="0 1 0"><geom size=".05"/></body>
    <body pos="0 0 1">
      <freejoint/>
      <geom type="box" size=".1 .2 .3"/>
      <body pos=".3 0 0">
        <joint type="hinge" axis="0 1 0"/>
        <geom size=".1" pos=".1 0 0"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""
# every field the passes write that the terms take, and more
NAMES = ('xpos', 'xquat', 'xmat', 'xipos', 'ximat', 'subtree_com', 'cdof', 'cvel')
NENV = 130  # two stored batches on trainium, the second one partly filled


def state(nenv, seed):
    """Positions, velocities and mocap poses that differ in every environment."""
    rng = np.random.default_rng(seed)
    qpos = np.zeros((nenv, 8), np.float32)
    qpos[:, :3] = rng.normal(scale=.5, size=(nenv, 3))
    quat = rng.normal(size=(nenv, 4))
    qpos[:, 3:7] = quat / np.linalg.norm(quat, axis=1, keepdims=True)
    qpos[:, 7] = rng.uniform(-1, 1, nenv)
    qvel = rng.normal(size=(nenv, 7)).astype(np.float32)
    mocap = rng.normal(size=(nenv, 1, 3)).astype(np.float32)
    return dict(qpos=qpos, qvel=qvel, mocap_pos=mocap)


def records(nenv):
    """Body records whose centres of mass are off the model's (the centre-of-mass pass moves ``xipos``)."""
    ipos = np.zeros((nenv, 4, 3), np.float32)  # world, mocap, free body, hinged body
    ipos[:, 2] = [.05, -.02, .03]
    ipos[:, 3, 0] = np.linspace(.05, .15, nenv)
    return dict(body_ipos=ipos)


def build(device, nenv, override, seed=0):
    sim = Sim(XML, nenv, device)
    if override:
        sim.attach(ns.rigid.Options(body_override=records(nenv)))
    sim.step()  # the stored poses are now those of the start of that step
    sim.write(**state(nenv, seed))
    return sim


def forward(sim, override):
    """The fields ``NAMES`` of a forward pass of a second cpu Sim on the state of ``sim``."""
    probe = Sim(XML, sim.nenv, 'cpu')
    if override:
        probe.attach(ns.rigid.Options(body_override=records(sim.nenv)))
    probe.write(**sim.read('qpos', 'qvel', 'mocap_pos', 'mocap_quat'))
    probe.forward()
    return probe.read(*NAMES)


def close(actual, expected):
    """Within the kernel bound, 16 float32 eps of 1 + |value|."""
    for name, value in expected.items():
        value = np.asarray(value, np.float64)
        error = np.abs(actual[name] - value) / (16 * np.finfo(np.float32).eps * (1 + np.abs(value)))
        assert error.max() <= 1, (name, float(error.max()))


@pytest.mark.parametrize('override', [False, True])
def test_kinematics_is_a_forward_of_the_state_on_cpu(override):
    sim = build('cpu', 4, override)
    before = {name: np.array(value, copy=True) for name, value in vars(sim._data).items()
              if isinstance(value, np.ndarray)}
    found = launcher.kinematics(sim._model, sim._data, NAMES, device='cpu')
    expected = forward(sim, override)
    for name in NAMES:
        np.testing.assert_array_equal(found[name], expected[name], err_msg=name)
    # the stored poses are still those of the start of the step: nothing of the Sim changed
    for name, value in vars(sim._data).items():
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(value, before[name], err_msg=name)
    assert not np.array_equal(sim.read('xipos')['xipos'], expected['xipos'])


def test_kinematics_refuses_a_field_the_passes_do_not_write():
    sim = Sim(XML, 1, 'cpu')
    with pytest.raises(ValueError, match='qacc: not written by kinematics, com_pos, com_vel'):
        launcher.kinematics(sim._model, sim._data, ('xpos', 'qacc'), device='cpu')


def test_kinematics_steps_take_the_declared_centre_of_mass_pass():
    sim = Sim(XML, 1, 'cpu')
    assert [step.name for step in launcher.kinematics_steps(sim._model)] == ['kinematics', 'com_pos', 'com_vel']
    sim.attach(ns.rigid.Options(body_override=True))
    assert [step.name for step in launcher.kinematics_steps(sim._model)] == ['kinematics', 'body_override_com_pos',
                                                                             'com_vel']


@pytest.mark.simulator
@pytest.mark.parametrize('override', [False, True])
def test_kinematics_on_the_simulator(override):
    sim = build('sim', 4, override)
    before = sim.read(*NAMES)
    close(launcher.kinematics(sim._model, sim._data, NAMES, device='sim'), forward(sim, override))
    for name, value in sim.read(*NAMES).items():
        np.testing.assert_array_equal(value, before[name], err_msg=name)


def _stored(sim):
    """Every tensor of the resident batch of ``sim``, by field: the tensor objects and copies of their values."""
    return {name: [(tensor, None if tensor is None else tensor.values.copy()) for tensor in tensors]
            for name, tensors in sim._data.tensors.items()}


def _unchanged(sim, stored):
    for name, tensors in stored.items():
        now = sim._data.tensors[name]
        assert len(now) == len(tensors), name
        for (tensor, values), current in zip(tensors, now, strict=True):
            assert current is tensor, name
            if tensor is not None:
                np.testing.assert_array_equal(tensor.values, values, err_msg=name)


@pytest.mark.simulator
@pytest.mark.parametrize('override', [False, True])
def test_resident_kinematics_writes_only_scratch(override):
    """On trainium the passes read the resident batch and write scratch tensors: every tensor of the batch is the
    same object with the same bytes afterwards, the values are those of a forward of the state (within the kernel
    bound of cpu), a second call allocates nothing, and a write of ``qpos`` and ``qvel`` is followed."""
    from tests.support.simulated_trainium import trainium

    with trainium() as runtime:
        sim = build('trainium', NENV, override)
        stored = _stored(sim)
        first = launcher.kinematics(sim._model, sim._data, NAMES, device='trn')
        _unchanged(sim, stored)
        close(first, forward(sim, override))
        segments = ['kinematics', 'body_override_com_pos' if override else 'com_pos', 'com_vel']
        assert runtime.executed[-6:] == [name for name in segments for _ in range(2)]

        allocated = runtime.allocated
        again = launcher.kinematics(sim._model, sim._data, NAMES, device='trn')
        assert runtime.allocated == allocated
        for name in NAMES:
            np.testing.assert_array_equal(again[name], first[name], err_msg=name)
        _unchanged(sim, stored)

        sim.write(**state(NENV, 1))
        close(launcher.kinematics(sim._model, sim._data, NAMES, device='trn'), forward(sim, override))
