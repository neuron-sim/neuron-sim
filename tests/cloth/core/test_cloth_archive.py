"""Restart a torn strip between two irreversible seam failures."""

from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.cloth.core import step_cloth
from neuron_sim.runtime import step_extension
from neuron_sim.io.checkpoint.checkpoint_step_extension import restore_state, save_state
from neuron_sim.sim import Sim
from neuron_sim.cloth.core import cloth_step_state as state
from neuron_sim.cloth.core.cloth_batch_state import reference as cloth
from tests.cloth.core.test_step_cloth_behaviour import XML, _compare, _run, leaves
from tests.cloth.core.test_cloth_batch_state import launch as launch
from tests.cloth.core.test_cloth_step_entry import AIR, DT, MODULI, _mixed_reference
from tests.cloth.core.test_cloth_batch_state import CREASE, SEAM, binding, masks, shuffled

pytestmark = pytest.mark.simulator

PARAMETERS = dict(damping=.125, crease=CREASE, seam=SEAM, **AIR, **MODULI)
IDS = np.arange(129)


def _instance(model, initial):
    sim = Sim(XML, initial.nenv, 'sim')
    step_cloth.enable(sim, model, initial, **PARAMETERS)
    return sim


def _read(sim, model, ids, tick):
    rigid = sim.read('time', 'qpos', 'qvel')
    velocity = (ids[:, None] + 1).astype(np.float32) / 8
    equal(rigid['time'], DT * tick)
    equal(rigid['qvel'], velocity, strict=True)
    equal(rigid['qpos'], velocity * DT * tick, strict=True)
    return model.data_class(len(ids), np.float32, **step_extension.read_state(sim))


def _step(sim, model, ids, tick, launch):
    from neuron_sim.runtime import conv as _conv
    from tests.support.kernel_contract_checks import simulator_only

    original = _conv.Kernel.simulate_batch
    calls = []

    names = leaves(model)

    def execute(program, *args):
        if program.segment not in names:
            return original(program, *args)
        calls.append(program.segment)
        with patch.object(_conv.Kernel, 'simulate_batch', original):
            return launch(program, *args)

    with patch.object(_conv.Kernel, 'simulate_batch', execute), simulator_only():
        sim.step()
    assert len(calls) == (len(ids) + 127) // 128 * len(names)
    return _read(sim, model, ids, tick)


def _same(actual, expected, ids, fields=state.STATE + state.SCRATCH):
    for name in fields:
        value = getattr(actual, name)
        target = getattr(expected, name)[ids]
        equal(value, target, strict=True, err_msg=name)
        assert value.tobytes() == target.tobytes(), name


@pytest.fixture(scope='module')
def checkpoint(launch, tmp_path_factory):
    model = state.bind(binding(np.float32))
    batch = shuffled(model.binding, IDS, masks(IDS + 1), 341)
    batch.seam_damage[batch.seam_id == 2] = .93
    initial = state.pack(model, batch)
    _, frames = _run(model, initial, launch, [1] * 4, **PARAMETERS)
    writer = _instance(model, initial)
    writer.write(qvel=(IDS[:, None] + 1).astype(np.float32) / 8)
    saved = _step(writer, model, IDS, 1, launch)
    _same(saved, frames[1], IDS)
    folder = tmp_path_factory.mktemp('cloth_archive')
    save_state(writer, folder / 'complete', env_ids=IDS)
    for name in ('seam_damage', 'rest_angle'):
        damaged = step_extension.read_state(writer)
        damaged[name].fill(0)
        with patch.object(step_extension, 'read_state', return_value=damaged):
            save_state(writer, folder / name, env_ids=IDS)
    return model, frames, folder


@pytest.fixture(scope='module', params=[1, 7, 129])
def restart(request, checkpoint, launch):
    model, frames, folder = checkpoint
    ids = np.roll(IDS, 1)[:request.param]
    fresh = _instance(model, state.pack(model, cloth.create(model.binding, ids)))
    restore_state(fresh, folder / 'complete', env_ids=ids)
    resumed = [_read(fresh, model, ids, 1)]
    for tick in range(2, len(frames)):
        resumed.append(_step(fresh, model, ids, tick, launch))
    return ids, resumed


def test_uninterrupted_loads(checkpoint):
    model, frames, _ = checkpoint
    for before, after in zip(frames[:-1], frames[1:], strict=True):
        _compare(after, _mixed_reference(model, before))
        assert all(np.isfinite(getattr(after, name)).all() for name in state.STATE + state.SCRATCH)


def test_checkpoint_topology(checkpoint, restart):
    model, frames, _ = checkpoint
    ids, resumed = restart
    initial, saved = frames[:2]
    assert initial.count.min() == 6 and initial.count.max() == model.nnode
    assert np.unique(initial.faces, axis=0).shape[0] > 1
    assert (saved.rest_angle[ids] != initial.rest_angle[ids]).any()
    assert (initial.seam_active[ids] & ~saved.seam_active[ids]).any(axis=1).all()
    assert (saved.seam_damage[ids] > initial.seam_damage[ids])[saved.seam_active[ids]].all()
    _same(resumed[0], saved, ids)
    state.unpack(model, resumed[0])


def test_first_step(checkpoint, restart):
    _, frames, _ = checkpoint
    ids, resumed = restart
    _same(resumed[1], frames[2], ids)
    assert resumed[1].point_force.any() and resumed[1].bending_force.any()
    assert (resumed[1].position != resumed[0].position).any()


def test_later_steps(checkpoint, restart):
    _, frames, _ = checkpoint
    ids, resumed = restart
    for actual, expected in zip(resumed[2:], frames[3:], strict=True):
        _same(actual, expected, ids)
    failed = resumed[1].seam_active & ~resumed[2].seam_active
    assert failed.any(axis=1).all()
    equal(resumed[2].seam_damage[failed], 1.)


def test_inactive_connections(checkpoint, restart):
    model, frames, _ = checkpoint
    ids, resumed = restart
    for before, after in zip(resumed[:-1], resumed[1:], strict=True):
        _same(after, frames[0], ids, state.IDENTITY + ('active', 'boundary'))
        inactive = ~before.seam_active
        equal(after.seam_active[inactive], False)
        equal(after.seam_damage[inactive], before.seam_damage[inactive], strict=True)
        equal(after.point_force[~after.seam_active], 0.)
        equal(after.rest_angle[~before.active], before.rest_angle[~before.active], strict=True)
        equal(after.bending_force[~before.active], 0.)
        spare = np.arange(model.nnode) >= before.count[:, None]
        equal(after.position[spare], before.position[spare], strict=True)
        equal(after.velocity[spare], before.velocity[spare], strict=True)
        equal(after.total_force[spare], 0.)


@pytest.mark.parametrize(('history', 'force'), [('seam_damage', 'point_force'), ('rest_angle', 'bending_force')])
def test_erased_history(checkpoint, history, force, launch):
    model, frames, folder = checkpoint
    ids = np.roll(IDS, 1)[:7]
    fresh = _instance(model, state.pack(model, cloth.create(model.binding, ids)))
    restore_state(fresh, folder / history, env_ids=ids)
    corrupted = _read(fresh, model, ids, 1)
    equal(getattr(corrupted, history), 0.)
    _same(corrupted, frames[1], ids, tuple(name for name in state.STATE if name != history))
    actual = _step(fresh, model, ids, 2, launch)
    for name in (force, 'velocity'):
        with pytest.raises(AssertionError, match=name):
            _same(actual, frames[2], ids, (name,))
