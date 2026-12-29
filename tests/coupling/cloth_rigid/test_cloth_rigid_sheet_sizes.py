"""The size of sheet the cloth-rigid link fits on trainium, and its blocks.

- Capacity: the link's trainium program runs the leaves of the resident cloth program (``cloth_resident``: faces,
  history, sums, nodes, with their tables in HBM), then the exchange and the commit, which also keep the node,
  face and exchange tables in HBM and read them a block at a time. A flat sheet of 32 x 32 vertices with one
  seam, two bodies and three links builds with every leaf within ``conv.CAPACITY``. Until 2026-12-29 one fused
  leaf refused 9 x 9.
- The step: a 12 x 12 sheet tied to two bodies steps on the simulator within the bound of
  ``test_cloth_rigid_step_behaviour`` against cpu, and the trainium code (``tests.support.simulated_trainium``)
  gives the simulator's bits; it keeps the inputs of its resident step besides (``against_cpu``, the check the chip
  test makes). The same step with blocks of a few rows (exchange, commit) gives the same bits.

``tests/chip/coupling/test_cloth_rigid_sheet_sizes.py`` reruns the sheets on a NeuronCore against cpu.
"""

from contextlib import ExitStack
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.cloth.core import cloth_step_state as state
from neuron_sim.cloth.core.cloth_batch_state import reference as cloth
from neuron_sim.coupling.cloth_rigid import cloth_rigid_step as step
from neuron_sim.runtime import step_extension
from neuron_sim.sim import Sim
from tests.cloth.core.test_cloth_sheet_sizes import sheet
from tests.coupling.cloth_rigid.test_cloth_rigid_step_behaviour import XML

LARGEST = 32       # vertices along a side of the sheet the simulator test builds; the chip test also runs 64
NENV = 2
PARAMETERS = dict(seam=dict(stiffness=1.5), lame_lambda=0., lame_mu=0., bending_stiffness=0.)
RESIDENT = ('cloth_enabled', 'cloth_material', 'cloth_dt', 'cloth_seam_command')


def mesh(vertices):
    """The flat sheet of ``test_cloth_sheet_sizes.sheet`` as a cloth binding with one seam (the link needs one)."""
    initial = sheet('cpu', vertices, nenv=1)[0].solver('cloth').model.binding.initial
    points = initial.position[:initial.count]
    binding = cloth.bind(points, np.zeros_like(points), np.asarray(initial.faces), np.float32(.01), np.float32(1.),
                         int(initial.count), seam_sides=[[(0, 0), (1, 1)]])
    return state.bind(binding)


def _rows(values, kind=np.float32):
    return np.repeat(np.array(values, kind)[None], NENV, axis=0)


def run(device, vertices, steps=1):
    """``steps`` steps of the sheet, its first row fixed, tied by three links to the two bodies of ``XML``:
    the cloth and exchange state and the rigid state after them."""
    model = mesh(vertices)
    env = np.arange(NENV)
    snapshot = state.pack(model, cloth.create(model.binding, env))
    snapshot.velocity[:, :, 2] = np.linspace(-.25, .25, snapshot.velocity.shape[1], dtype=np.float32)
    fixed = np.zeros_like(snapshot.fixed)
    fixed[:, :vertices] = True
    snapshot = snapshot.replace(fixed=fixed)
    faces = len(model.binding.initial.faces)
    links = dict(env_id=env, attachment_id=_rows([41, 13, 72], int), attachment_seam=_rows([-1, -1, 0], int),
                 body=_rows([1, 2, 2], int), weights=_rows([[.5, .375, .125], [.25, .25, .5], [.125, .625, .25]]),
                 local_offset=_rows([[.25, -.125, .25], [-.375, .25, .125], [.125, .25, -.25]]),
                 stiffness=_rows([1.25, .75, .5]), damping=_rows([.25, .5, .125]),
                 active=_rows([True, True, True], bool), attachment_face=_rows([0, faces // 2, 1], int),
                 face_active=np.ones((NENV, faces), bool))
    sim = Sim(XML, NENV, device)
    sim.write(qvel=np.tile(np.array([.125, -.25], np.float32), (NENV, 1)))
    step.enable(sim, model, snapshot, links, **PARAMETERS)
    sim.step(steps)
    return {name: np.asarray(value).copy() for name, value in
            (step_extension.read_state(sim) | sim.read('qpos', 'qvel', 'qfrc_actuator', 'time')).items()}


def close(actual, expected):
    """The bound of ``test_cloth_rigid_step_behaviour._check``: integers equal, floats within 16 eps of
    ``|expected| + 1``."""
    assert actual.keys() == expected.keys()
    for name, target in expected.items():
        value = actual[name]
        assert value.shape == target.shape, name
        if target.dtype.kind != 'f':
            equal(value, target, err_msg=name)
        elif target.size:
            ratio = np.max(abs(value.astype(float) - target) / (abs(target.astype(float)) + 1))
            assert ratio <= 16 * np.finfo('f').eps, (name, ratio)


def against_cpu(actual, expected, vertices):
    """``close`` on every field of the cpu run ``expected``. On trainium the link also keeps the inputs of its
    resident step (``RESIDENT``: ``cloth_rigid_resident.extension`` and ``cloth_rigid_step.resident_extension``);
    after ``run`` they still hold what ``enable`` gave: every row enabled, no seam command, and the material and dt
    of ``cloth_rigid_resident.parameters``."""
    from neuron_sim.cloth.core.cloth_step_entry import kernel as entry
    from neuron_sim.coupling.cloth_rigid import cloth_rigid_resident as resident

    assert actual.keys() - expected.keys() == set(RESIDENT), sorted(actual.keys() ^ expected.keys())
    close({name: actual[name] for name in expected}, expected)
    dt = np.float32(Sim(XML, 1, 'cpu')._model.opt.timestep)
    initial = resident.parameters(entry.bind(mesh(vertices), dt=dt, **PARAMETERS), NENV)
    equal(actual['cloth_enabled'], np.ones(NENV, bool), err_msg='cloth_enabled')
    equal(actual['cloth_seam_command'], np.full_like(actual['cloth_seam_command'], -1), err_msg='cloth_seam_command')
    for name in ('cloth_material', 'cloth_dt'):
        equal(actual[name], initial[name], err_msg=name)


@pytest.mark.simulator
def test_sheet_fits():
    from neuron_sim.coupling.cloth_rigid import cloth_rigid_resident
    from neuron_sim.runtime import conv

    plan = cloth_rigid_resident.build(mesh(LARGEST), 2, 3)
    names = [stage.name for stage in plan.steps]
    assert names == ['material', 'faces', 'history', 'sums', 'nodes', 'mask', 'exchange', 'commit']
    for stage in plan.steps:
        assert stage.target.sbuf_estimate <= conv.CAPACITY, (stage.name, stage.target.sbuf_estimate)


@pytest.mark.simulator
def test_sheet_steps_on_the_simulator_and_trainium_code():
    from tests.support.simulated_trainium import trainium

    simulated = run('simulator', 12)
    close(simulated, run('cpu', 12))
    with trainium() as runtime:
        device = run('trainium', 12)
    assert {'cloth_faces', 'cloth_rigid_exchange', 'resident_cloth_commit'} <= set(runtime.executed)
    against_cpu(device, run('cpu', 12), 12)
    for name, value in simulated.items():
        equal(device[name], value, err_msg=name)


@pytest.mark.simulator
def test_blocks_give_the_same_bits():
    from neuron_sim.coupling.cloth_rigid import cloth_rigid_resident
    from neuron_sim.coupling.cloth_rigid.cloth_rigid_exchange import kernel as exchange
    from tests.support.simulated_trainium import trainium

    whole = run('simulator', 6)
    with ExitStack() as stack:
        stack.enter_context(patch.object(exchange, '_BLOCKS', (5,)))
        stack.enter_context(patch.object(step, '_COMMIT_BLOCKS', (7,)))
        stack.enter_context(patch.object(cloth_rigid_resident, '_COMMIT_BLOCKS', (7,)))
        blocked = run('simulator', 6)
        with trainium():
            device = run('trainium', 6)
    for name, value in whole.items():
        equal(blocked[name], value, err_msg=name)
        equal(device[name], value, err_msg=name)
