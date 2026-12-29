"""Deformable bodies that ``add_deformable`` refused on trainium until 2026-12-28, built and stepped there.

- A cloth with weight (``Cloth.weight_devices``): the weight is the ``cloth_mass_load`` term, which the cloth
  solver takes on trainium since 0.1.0 (the resident cloth program adds the term's force; b840571b).
- ``MpmLiquid``, ``MpmPlastic`` and ``MpmSand`` (their ``devices``): their stress models run in the host MPM
  advance, which runs on trainium since 54f695a4 (its stages launch their kernels on the NeuronCore between the
  resident segments). ``build_mpm._device_path`` gives them the one-environment-per-partition frame on every kernel
  device, as on the simulator.

The simulator tests run on ``tests.support.simulated_trainium`` (the trainium code with every launch in the NKI
simulator); ``tests/chip/api/test_trainium_materials.py`` runs the same comparisons on a NeuronCore against cpu.

Bounds:

- cloth: after the first step positions and velocities match cpu within 16 float32 eps of 1 + |cpu| (``LIMIT`` of
  ``tests/cloth/core/test_cloth_step_entry.py``, the cloth step's kernel bound); a velocity is a position difference
  over the step, so its scale is the positions it is taken from over the step (as in
  ``tests/pbd/wiring/test_pbd_mass_ports.py``), here the largest coordinate of the node: the forces that change a
  node's velocity are computed from all its coordinates, so a coordinate near zero carries the rounding of the
  others (on this sheet z is about 1 and x, y pass through 0). The further steps are checked with the same bound:
  the first ten steps of this damped sheet stay well inside it (measured: under 0.01 of it in position, under 0.03
  in velocity).
- MPM: a cube resting on the ground plane, pushed into it at 0.5 m/s, so the stress model works from the first
  step. After every step the whole trainium frame is the simulator's bit for bit (the same kernels and host code);
  after the first step its particle positions, velocities and deformation gradients match cpu within 64 float32 ulps
  of each field's largest magnitude (``tests/mpm/wiring/test_step_ports_on_device._compare``). The other frame
  fields are not compared with cpu: several are rounding residue (a velocity gradient of about 1e-9 on a cube that
  moves as a whole), for which a bound relative to their own magnitude says nothing.
"""

from contextlib import ExitStack
from unittest import mock

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim import deformables as nd
from neuron_sim import ops

EPS = float(np.finfo(np.float32).eps)
CLOTH_STEPS = 10
MPM_STEPS = 3
DT = 1e-3
MATERIALS = {'MpmLiquid': nd.MpmLiquid(), 'MpmPlastic': nd.MpmPlastic(), 'MpmSand': nd.MpmSand()}


def _cloth(device):
    scene = ns.Scene(dt=DT)
    sheet = scene.add_deformable(
        'cloth', nd.Sheet((0.2, 0.2)), name='sheet',
        material=nd.Cloth(youngs_modulus=50.0, bending_stiffness=1e-6, areal_density=0.2, damping=1e-3),
        pos=(0.0, 0.0, 1.0), resolution=0.05, pin=lambda points: points[:, 1] > 0.1 - 1e-6)
    return scene.build(nenv=2, device=device), sheet


def _close(actual, expected, before):
    """``actual`` cloth position and velocity against cpu's ``expected`` (see the module docstring)."""
    for name in ('position', 'velocity'):
        want, got = expected[name].astype(np.float64), actual[name].astype(np.float64)
        scale = np.abs(want)
        if name == 'velocity':
            moved = np.abs(before) + np.abs(expected['position'].astype(np.float64))
            scale = moved.max(axis=-1, keepdims=True) / DT
        ratio = np.abs(got - want) / (16 * EPS * (1 + scale))
        assert ratio.max() <= 1, (name, float(ratio.max()))


def cloth_weight(device):
    """``CLOTH_STEPS`` steps of a weighted sheet pinned on one edge on ``device`` next to cpu; the load term runs its
    kernel on ``device`` (never its reference) and the sheet falls as on cpu. Returns the Sim on ``device``."""
    from tests.support.wiring_device import routed

    (sim, sheet), (cpu, _) = _cloth(device), _cloth('cpu')
    assert sheet.material.weight_devices == ('cpu', 'simulator', 'trainium')
    rest = sheet.get_positions()
    internal = {'trainium': 'trn', 'simulator': 'sim'}[device]
    for _ in range(CLOTH_STEPS):
        before = cpu.solver('cloth').read('position')['position'].astype(np.float64)
        with routed(['cloth_mass_load'], device=internal):
            sim.step()
        cpu.step()
        _close(sim.solver('cloth').read('position', 'velocity'), cpu.solver('cloth').read('position', 'velocity'),
               before)
    drop = rest[..., 2] - sheet.get_positions()[..., 2]
    assert drop[:, ~sheet.pinned].min() > 0 and np.all(drop[:, sheet.pinned] == 0)
    return sim


def _mpm(device, material):
    scene = ns.Scene(dt=2e-4)
    scene.add_plane()
    body = scene.add_deformable('mpm', nd.Box((0.1, 0.1, 0.1)), name='body', material=material,
                                pos=(0.0, 0.0, 0.05), resolution=0.025, domain=((-0.1, -0.1, 0.0), (0.1, 0.1, 0.2)))
    sim = scene.build(nenv=2, device=device)
    velocity = np.zeros((2, body.count, 3), np.float32)
    velocity[..., 2] = -0.5
    body.set_velocities(velocity)
    return sim


def _first_step(actual, expected):
    for field in ('particle_position', 'particle_velocity', 'deformation_gradient'):
        value, observed = np.asarray(expected[field]), np.asarray(actual[field])
        if value.dtype.kind != 'f':
            np.testing.assert_array_equal(observed, value, err_msg=field)
            continue
        scale = float(np.abs(value).max(initial=0.))
        error = np.abs(observed.astype(np.float64) - value)
        assert error.max(initial=0.) <= 64 * EPS * scale, (field, float(error.max()), scale)


def mpm_material(name, device, reference='simulator'):
    """``MPM_STEPS`` steps of a cube of ``MATERIALS[name]`` on ``device`` next to ``reference`` and cpu (see the
    module docstring); the material's stress model builds its kernel and never calls its NumPy reference on
    ``device``. Returns the Sim on ``device``."""
    material = MATERIALS[name]
    assert 'trainium' in material.devices
    sims = {key: _mpm(key, material) for key in dict.fromkeys((device, reference, 'cpu'))}
    stress = material.stress
    kernel, numpy = ops.locate(stress, 'kernel'), ops.locate(stress, 'reference')
    for step in range(MPM_STEPS):
        for key, sim in sims.items():
            if key != device:
                sim.step()
                continue
            with ExitStack() as stack:
                build = stack.enter_context(mock.patch.object(kernel, 'build', wraps=kernel.build))
                function = ops.get(stress).default_reference
                called = stack.enter_context(mock.patch.object(numpy, function, wraps=getattr(numpy, function)))
                sim.step()
            assert build.call_count and not called.call_count, (stress, build.call_count, called.call_count)
        frames = {key: sim.solver('mpm').read() for key, sim in sims.items()}
        if step == 0:
            _first_step(frames[device], frames['cpu'])
        if reference != 'cpu':
            for field, value in frames[reference].items():
                np.testing.assert_array_equal(frames[device][field], value, err_msg=f'step {step} {field}')
    records = sims[device].last_run()['steps']
    assert any(record['segment'] == 'mpm_step_entry' and record['execution'] == 'host' for record in records)
    return sims[device]


@pytest.mark.simulator
def test_cloth_with_weight_on_simulated_trainium():
    from tests.support.simulated_trainium import trainium

    with trainium() as runtime:
        cloth_weight('trainium')
    # the load term's kernel launches standalone; the cloth step is the resident cloth program
    assert runtime.operators, runtime.operators
    assert {'cloth_prepare', 'cloth_faces', 'cloth_history', 'cloth_sums', 'cloth_nodes'} <= set(runtime.executed), runtime.executed


@pytest.mark.simulator
@pytest.mark.parametrize('name', sorted(MATERIALS))
def test_mpm_material_on_simulated_trainium(name):
    from tests.support.simulated_trainium import trainium

    with trainium() as runtime:
        mpm_material(name, 'trainium')
    assert runtime.operators, name


@pytest.mark.parametrize('name', sorted(MATERIALS))
def test_mpm_material_takes_the_one_partition_frame_on_the_kernel_devices(name):
    """``_device_path`` gives the liquid, plastic and sand materials the frame of one environment per partition on
    the simulator and trainium, whatever the scene's size (the wide, bricked and streamed steps are MpmElastic's)."""
    from types import SimpleNamespace

    from neuron_sim.deformables import build_mpm

    for device in ('sim', 'trn'):
        plan = SimpleNamespace(material=type(MATERIALS[name]))
        assert build_mpm._device_path(plan, SimpleNamespace(device=device)) == build_mpm._Path('one', 1)
