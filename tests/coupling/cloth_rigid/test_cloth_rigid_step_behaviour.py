"""Replay the cloth attachment reference against the actual two-way public step, including compiled leaves."""

from contextlib import nullcontext
from dataclasses import replace
from inspect import signature
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.coupling.cloth_rigid import cloth_rigid_step as step
from neuron_sim.runtime import launcher, step_extension
from neuron_sim.sim import Sim
from neuron_sim.cloth.core import cloth_step_state as state
from neuron_sim.cloth.core.cloth_batch_state import reference as cloth
from tests.support.cases import cloth_attachment_reference
from tests.coupling.deformable.test_rigid_fem_cable_joint import _launch

DT = cloth_attachment_reference.DT
XML = f'''<mujoco><option timestep="{DT}" gravity="0 0 0"><flag contact="disable"/></option>
<worldbody><body pos=".25 -.5 .75"><joint name="slide" type="slide" axis="1 0 0"/>
<inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/></body>
<body pos=".625 .25 -.375"><joint type="hinge" axis="0 0 1"/>
<inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/></body></worldbody>
<actuator><motor joint="slide"/></actuator></mujoco>'''
# the kernels one link step launches: the cloth trial step is the resident cloth program's leaves
# (cloth_step_entry.build runs cloth_resident.build), then the exchange
LEAVES = {'cloth_faces', 'cloth_history', 'cloth_sums', 'cloth_nodes', 'coupling_point_motion',
          'cloth_rigid_exchange', 'coupling_wrench_merge', 'coupling_generalized_load', 'cloth_rigid_commit'}


@pytest.fixture(scope='module', params=['reference', 'nki', 'trn2'])
def backend(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv

    builds = {}
    original = _conv.Kernel.simulate_batch
    calls = []

    def execute(program, *args):
        if program.segment not in LEAVES:
            return original(program, *args)
        calls.append(program.segment)
        assert 0 < program.sbuf_peak <= _conv.CAPACITY
        if request.param == 'nki':
            return original(program, *args)
        key = program.segment, program.shapes
        folder = builds.get(key) or tmp_path_factory.mktemp(program.segment)
        # the compiled program names its input files after the kernel function's parameters (the cloth leaves
        # take arg0, arg1, ...; their input_names are the ports), and _launch writes a repeat launch's inputs there
        physical = replace(program, reads=tuple(signature(program.function).parameters)[:len(args)])
        return _launch(builds, key, physical, args, folder)

    if request.param == 'reference':
        yield 'reference', calls
    else:
        with patch.object(_conv.Kernel, 'simulate_batch', execute):
            yield 'sim', calls


def _case(nenv, link_first):
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, -1, 0]], np.float32)
    mesh = state.bind(cloth.bind(points, points / 8, cloth_attachment_reference.FACES, .5, 1, 6,
                                 seam_sides=cloth_attachment_reference.SIDES,
                                 coordinate=cloth_attachment_reference.COORDINATE))
    frames = []
    for data, inputs in cloth_attachment_reference.trajectory(nenv, np.float32, link_first):
        fixed = data.node_id[..., 0] == 0
        snapshot = mesh.data_class(**vars(data.replace(fixed=fixed)))
        links = dict(inputs, env_id=data.env_id, body=inputs['body'] + 1)
        frames.append((snapshot, links))
    return mesh, frames


def _start(device, mesh, frame, *, rupture=False, xml=XML):
    snapshot, links = frame
    sim = Sim(xml, snapshot.nenv, device)
    pos = np.zeros((snapshot.nenv, 2), np.float32)
    pos[:, 0] = np.arange(snapshot.nenv) / 512
    pos[:, 1] = .75
    sim.write(qpos=pos, qvel=np.tile(np.array([.125, -.25], np.float32), (snapshot.nenv, 1)))
    if sim._model.nu:
        sim.write(ctrl=np.full((snapshot.nenv, 1), .125, np.float32))
    seam = dict(stiffness=1.5, rate=32. if rupture else 0., strength=.01 if rupture else 1.)
    step.enable(sim, mesh, snapshot, links, seam=seam, lame_lambda=0., lame_mu=0., bending_stiffness=0.)
    return sim


def _reference(data, links, rigid):
    pos, speed = rigid['qpos'].astype(float), rigid['qvel'].astype(float)
    center = np.zeros((data.nenv, 3, 3))
    center[:, 1] = [.25, -.5, .75]
    center[:, 1, 0] += pos[:, 0]
    center[:, 2] = [.625, .25, -.375]
    orientation = np.zeros((data.nenv, 3, 4))
    orientation[..., 0] = 1
    orientation[:, 2, 0] = np.cos(pos[:, 1] / 2)
    orientation[:, 2, 3] = np.sin(pos[:, 1] / 2)
    velocity, omega = np.zeros_like(center), np.zeros_like(center)
    velocity[:, 1, 0], omega[:, 2, 2] = speed.T
    inputs = dict(links, position=data.position, velocity=data.velocity, xpos=center, xquat=orientation,
                  body_velocity=velocity, omega=omega)
    expected, seam, _ = cloth_attachment_reference.reference(data, inputs)
    force = expected['node_force'] + seam
    coupling = np.column_stack((expected['body_force'][:, 1, 0], expected['body_torque'][:, 2, 2]))
    drive = coupling + [.125, 0.]
    next_speed = speed + DT * drive
    fixed = data.fixed[..., None]
    motion = np.where(fixed, 0., data.velocity + DT * force / data.mass[..., None])
    result = {'exchange_' + name: value for name, value in expected.items()}
    result.update(cloth_seam_active=data.seam_active, cloth_external_force=seam, cloth_total_force=force,
                  cloth_reaction=np.where(fixed, -force, 0), cloth_velocity=motion,
                  cloth_position=data.position + DT * motion, qfrc_coupling=coupling,
                  qfrc_actuator=np.zeros_like(coupling) + [.125, 0.], qvel=next_speed, qpos=pos + DT * next_speed, time=rigid['time'] + DT)
    return result


def _check(actual, expected):
    ratios = {}
    for name, target in expected.items():
        value = actual[name]
        assert value.shape == target.shape, name
        if target.dtype.kind != 'f':
            equal(value, target, err_msg=name)
        else:
            assert value.dtype == np.float32
            ratios[name] = np.max(abs(value.astype(float) - target) / (abs(target) + 1)) / (16 * np.finfo('f').eps)
            assert ratios[name] <= 1, (name, ratios[name])
    absent = expected['exchange_active_id'] == -1
    for name in ('point_force', 'point_velocity', 'point_position', 'target_velocity', 'target_position'):
        equal(actual['exchange_' + name][absent], 0.)
    equal(actual['cloth_point_force'][~expected['cloth_seam_active']], 0.)


def _advance(sim, backend, data, links):
    from tests.support.kernel_contract_checks import simulator_only

    device, calls = backend
    expected = _reference(data, links, sim.read('qpos', 'qvel', 'time'))
    calls.clear()
    with simulator_only() if device == 'sim' else nullcontext():
        sim.step()
    segments = [record['segment'] for record in launcher.last_run()['steps']]
    # The link runs in the coupling phase; its load reaches the bodies through the coupled acceleration.
    assert (segments.index('actuation') < segments.index(step.BINDING.segment)
            < segments.index('coupled_acceleration'))
    assert segments.count(step.BINDING.segment) == 1
    if device == 'sim':
        assert set(calls) == LEAVES
        assert all(calls.count(name) == (data.nenv + 127) // 128 for name in LEAVES)
    actual = step_extension.read_state(sim) | sim.read('qpos', 'qvel', 'qfrc_actuator', 'time')
    return actual, expected


@pytest.fixture(scope='module', params=[(1, False), (7, True), (129, False)])
def trajectory(backend, request):
    mesh, frames = _case(*request.param)
    sim = _start(backend[0], mesh, frames[0])
    results = []
    for index, (data, links) in enumerate(frames):
        if index:
            step.update(sim, links, snapshot=data)
        results.append(_advance(sim, backend, data, links))
    return results


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('tick', range(8))
def test_lifecycle(trajectory, tick):
    _check(*trajectory[tick])


@pytest.mark.simulator
@pytest.mark.compiled
def test_continuous_and_release(backend):
    mesh, frames = _case(7, False)
    data, links = frames[0]
    sim = _start(backend[0], mesh, frames[0])
    before = step_extension.read_state(sim)
    sim.forward()
    sim.step(0)
    for name, value in step_extension.read_state(sim).items():
        equal(value, before[name], err_msg=name)
    for tick, enabled in enumerate((True, True, False, True)):
        current = dict(links, active=np.full_like(links['active'], enabled))
        if tick >= 2:
            step.update(sim, current)
        actual, expected = _advance(sim, backend, data, current)
        _check(actual, expected)
        data = data.replace(**{name: actual['cloth_' + name] for name in state.STATE})


@pytest.mark.simulator
@pytest.mark.compiled
def test_same_frame_failure(backend):
    mesh, frames = _case(7, True)
    data, links = frames[0]
    sim = _start(backend[0], mesh, frames[0], rupture=True)
    failed = data.replace(seam_active=np.zeros_like(data.seam_active))
    actual, expected = _advance(sim, backend, failed, links)
    equal(actual['cloth_seam_damage'], 1.)
    _check(actual, expected)


FREE = XML.replace('<actuator><motor joint="slide"/></actuator>', '')


@pytest.mark.simulator
@pytest.mark.compiled
def test_no_actuators_and_drive_only_actuator_force(backend):
    """A model without actuators takes the link, and qfrc_actuator never carries the cloth's load."""
    mesh, frames = _case(7, False)
    free = _start(backend[0], mesh, frames[0], xml=FREE)
    driven = _start(backend[0], mesh, frames[0])
    assert free._model.nu == 0 and driven._model.nu == 1
    results = []
    for sim in (free, driven):
        before = sim.read('qvel')['qvel'].astype(float)
        sim.step()
        results.append((before, step_extension.read_state(sim) | sim.read('qvel', 'qfrc_actuator')))
    (before, free_state), (_, driven_state) = results
    equal(free_state['qfrc_actuator'], 0.)
    coupling = free_state['qfrc_coupling'].astype(float)
    assert np.any(coupling != 0)
    # Unit masses, no gravity, no contact: the cloth's load alone changes the free model's velocity.
    np.testing.assert_allclose(free_state['qvel'], before + DT * coupling, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(driven_state['qfrc_actuator'], np.zeros_like(coupling) + [.125, 0.], rtol=1e-6)
    np.testing.assert_allclose(driven_state['qfrc_coupling'], coupling, rtol=1e-5, atol=1e-6)
