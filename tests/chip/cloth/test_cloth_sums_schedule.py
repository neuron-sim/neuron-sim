"""Trainium: the block schedule of the cloth sums leaf on a NeuronCore (``tests/cloth/core/test_cloth_sums_schedule.py``
runs the same cases in the NKI simulator).

A sheet whose sums tables stay in HBM reads only the table blocks its layout reaches and writes a count of the used
rows it left out; the runtime reads that count from the device after the leaf and runs the leaf's full version (the
sums kernel the step had before the schedule, the same instructions) on a batch where it is not 0. Here the
scheduled step gives the full step's bits on a NeuronCore, a reference layout is never repaired and a shuffled one
is, on every batch.

Written before a chip run: none of these cases has run on a NeuronCore yet.
"""

from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.cloth.core import cloth_step_state as state
from tests.cloth.core.test_cloth_batch_state import CREASE, SEAM, binding, masks, shuffled
from tests.cloth.core.test_cloth_sheet_sizes import sheet
from tests.cloth.core.test_cloth_step_entry import AIR, DT, MODULI
from tests.cloth.core.test_cloth_sums_schedule import _records, _sums_kernel, _sums_only

pytestmark = pytest.mark.chip


def _step(plan, initial, applied):
    """One step of ``plan`` on the NeuronCore from ``initial``: the stepped fields and the step's launches."""
    from neuron_sim.runtime import device as _device

    bound = plan.upload(initial, True, applied)
    launches = bound.run()
    return {key: _device.read_field(bound.data, key) for key in state.STATE + state.SCRATCH}, launches


@pytest.mark.parametrize('order', ['reference', 'shuffled'])
def test_a_repair_runs_exactly_where_the_schedule_misses(order):
    """The strip of the simulator test (two launch batches), the sums leaf at (2, 3): with the reference layout no
    batch is repaired, shuffled every batch is, right after its scheduled launch; the bits are those of a step
    whose sums leaf is the full one."""
    from neuron_sim.cloth.core import cloth_resident
    from neuron_sim.cloth.core.cloth_batch_state import kernel as batch, reference
    from neuron_sim.cloth.core.cloth_step_entry import kernel as entry
    from tests.cloth.core.test_cloth_resident import _forces

    model = state.bind(binding(np.float32))
    material = dict(dt=DT, damping=.125, crease=CREASE, seam=SEAM, **AIR, **MODULI)
    ids = np.arange(129)
    layout = (reference.create(model.binding, ids) if order == 'reference'
              else shuffled(model.binding, ids, masks(ids + 1), 341))
    initial = state.pack(model, layout)
    applied = _forces(initial, 11)
    with _sums_only((2, 3)):
        scheduled = cloth_resident.build(entry.bind(model, **material), applied=True)
        with patch.object(batch, '_fan_schedule', lambda *args: ({}, 0)):
            full = cloth_resident.build(entry.bind(model, **material), applied=True)
    sums = next(leaf for leaf in scheduled.program.steps if leaf.kernel.segment == 'cloth_sums')
    actual, launches = _step(scheduled, initial, applied)
    expected, _ = _step(full, initial, applied)
    batches = sorted({launch['batch'] for launch in launches})
    checked = [launch for launch in launches if launch['path'] == sums.path]
    repairs = [index for index, launch in enumerate(launches) if launch.get('repair')]
    assert [launch['missed'] for launch in checked] == [order == 'shuffled'] * len(batches)
    assert len(repairs) == (0 if order == 'reference' else len(batches))
    assert all(launches[index]['path'] == sums.path + '/repair' and launches[index - 1]['path'] == sums.path
               for index in repairs)
    for name in expected:
        assert np.asarray(actual[name]).tobytes() == np.asarray(expected[name]).tobytes(), name


def test_a_sheet_steps_with_the_full_bits():
    """A weighted 32 x 32 sheet (its sums tables in HBM, scheduled by default), two environments, ten steps on the
    NeuronCore: every field has the bytes of the same sheet with the full sums leaf after every step, each step
    reads a flag of 0 for each batch and runs no repair."""
    from neuron_sim.cloth.core.cloth_batch_state import kernel as batch

    def run(sim, check):
        frames = []
        for step in range(10):
            sim.step()
            check(step, list(_records(sim.last_run())))
            fields = sim.solver('cloth').read(*state.STATE)
            frames.append({name: np.asarray(value).tobytes() for name, value in fields.items()})
        return frames

    def scheduled_launches(step, launches):
        sums = [launch for launch in launches if launch['kernel'] == 'cloth_sums']
        assert sums and [launch['missed'] for launch in sums] == [False] * len(sums), step
        assert not [launch for launch in launches if launch.get('repair')], step

    def full_launches(step, launches):
        assert not [launch for launch in launches if 'missed' in launch or launch.get('repair')], step

    scheduled, _ = sheet('trainium', 32)
    assert hasattr(_sums_kernel(scheduled), 'repair')
    actual = run(scheduled, scheduled_launches)
    with patch.object(batch, '_fan_schedule', lambda *args: ({}, 0)):
        full, _ = sheet('trainium', 32)
        assert not hasattr(_sums_kernel(full), 'repair')
        expected = run(full, full_launches)
    for step, (got, want) in enumerate(zip(actual, expected, strict=True)):
        assert got == want, (step, [name for name in want if got[name] != want[name]])
