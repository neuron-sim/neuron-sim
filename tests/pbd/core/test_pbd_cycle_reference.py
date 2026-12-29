"""The row-wise references of tests/support/cases/pbd_cycle_reference.py follow the operators they stand in for.

``mixed_rounds`` and ``distance_frame`` are the independent references of the resident PBD chip test
(tests/chip/pbd/test_step_pbd.py) and of the pbd_rigid restart case. They are written row by row, apart from
``pbd_mixed_schedule`` and ``pbd_frame_history``, so a rule those operators change (the per-row scale of a
synchronous group, the half, row-scaled warm-start seed) must change here too. In float64 the two agree to rounding.
"""

import numpy as np
import pytest

from neuron_sim.pbd.scheduling.pbd_frame_history.reference import pbd_frame_history
from neuron_sim.pbd.scheduling.pbd_mixed_schedule.reference import ScheduleFamily
from tests.pbd.core.test_pbd_step_state import FRAME, MIXED, edges, frame, mixed, scene
from tests.support.cases.pbd_cycle_reference import distance_frame, mixed_rounds

TOLERANCE = 1e-12


def _close(actual, target, name):
    error = abs(np.asarray(actual, float) - target)
    assert (error <= TOLERANCE * (1 + abs(target))).all(), (name, float(error.max()))


def _nodes(inputs):
    return [inputs[name] for name in ('position', 'velocity', 'acceleration', 'inv_mass', 'valid')]


@pytest.mark.parametrize('count', [1, 7])
def test_mixed_rounds_scale_each_synchronous_group(count):
    inputs = scene(count)
    inputs['position'][:, 3, 2] += np.arange(count) / 8
    families = {name: ScheduleFamily(MIXED.endpoints(name), *values[1:])
                for name, values in inputs['families'].items()}
    target = mixed(inputs)
    rounds = list(mixed_rounds(inputs['timestep'], *_nodes(inputs), families, MIXED.schedule))
    for name in ('position', 'velocity', 'predicted_position'):
        _close(getattr(rounds[-1], name), getattr(target, name), name)
    for name in families:
        _close(rounds[-1].multiplier[name], target.multiplier[name], name + ' multiplier')
        _close(np.stack([item.residual[name] for item in rounds[1:]], 1), target.residual[name], name + ' residual')
    # node 1 has three rows in the first group (two distance rows, one area row): the plain sum differs there
    assert np.any(target.multiplier['area'] != 0)


@pytest.mark.parametrize('count', [1, 7])
def test_distance_frame_seeds_half_scaled_multiplier(count):
    inputs = edges(count)
    first = frame(inputs)
    moved = dict(inputs, position=first.position, velocity=first.velocity)
    target = frame(moved, history=first.history)
    assert (target.claimed_slot >= 0).any()
    history = first.history
    family = FRAME.endpoints('distance'), *inputs['families']['distance'][1:]
    ids = np.broadcast_to(inputs['families']['distance'][0], history.valid.shape)
    previous = [{} for _ in range(count)]
    for row, slot in zip(*np.nonzero(history.valid), strict=True):
        soft = history.compliance[row, slot]
        key = ids[row, slot], frozenset(history.endpoints[slot]), history.rest_length[row, slot], soft > 0
        previous[row][key] = slot, history.timestep, soft, history.multiplier[row, slot]
    result = distance_frame(moved['timestep'], *_nodes(moved), family, ids, FRAME.iterations, previous)
    np.testing.assert_array_equal(result.claimed_slot, target.claimed_slot)
    np.testing.assert_array_equal(result.valid, target.history.valid)
    for name in ('position', 'velocity', 'predicted_position', 'initial_multiplier'):
        _close(getattr(result, name), getattr(target, name), name)
    _close(result.multiplier, target.history.multiplier, 'multiplier')
    # node 1 carries both claimed rows: each seed is a quarter of the force-preserving one
    assert np.any(target.initial_multiplier != 0)


def test_distance_frame_without_history_is_cold():
    inputs = edges(3)
    target = pbd_frame_history(**{key: value for key, value in inputs.items() if key != 'families'},
                               rest_length=inputs['families']['distance'][1],
                               compliance=inputs['families']['distance'][2], endpoints=FRAME.endpoints('distance'),
                               constraint_valid=inputs['families']['distance'][3],
                               constraint_id=inputs['families']['distance'][0], iterations=FRAME.iterations)
    family = FRAME.endpoints('distance'), *inputs['families']['distance'][1:]
    ids = np.broadcast_to(inputs['families']['distance'][0], target.history.valid.shape)
    result = distance_frame(inputs['timestep'], *_nodes(inputs), family, ids, FRAME.iterations)
    assert not result.initial_multiplier.any() and (result.claimed_slot == -1).all()
    _close(result.position, target.position, 'position')
    _close(result.multiplier, target.history.multiplier, 'multiplier')
