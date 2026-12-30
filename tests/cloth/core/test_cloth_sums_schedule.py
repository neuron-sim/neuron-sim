"""The block schedule of the cloth sums leaf (``batch._fan_schedule``, ``cloth_resident._sums``).

With its tables in HBM the sums leaf reads only the blocks a reference layout reaches and counts the used rows it
left out (``sums_missed``); the runtime runs the leaf's full version on a batch where that count is not 0
(``resident_plan.repair_of``). The scheduled leaf must give the full leaf's bits on a reference layout, whatever the
values; a shuffled layout must be repaired; a reference layout must never be.
"""

from functools import partial
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.cloth.core import cloth_step_state as state
from tests.cloth.core.test_cloth_batch_state import CREASE, SEAM, binding, masks, shuffled
from tests.cloth.core.test_cloth_batch_state import launch as launch
from tests.cloth.core.test_cloth_resident import _forces, _run_applied
from tests.cloth.core.test_cloth_sheet_sizes import sheet
from tests.cloth.core.test_cloth_step_entry import AIR, DT, MODULI

LAYOUT = 8, 16          # node slots a block of the sums leaf, table rows a block in SBUF: its tables in HBM


def _sums_only(layout):
    """A ``batch._fit`` that builds the sums leaf (and its full version) at ``layout`` and every other leaf as
    usual (every table in SBUF for a small sheet), so a test steps only the sums leaf with its tables in HBM."""
    from neuron_sim.cloth.core.cloth_batch_state import kernel as batch

    fit = batch._fit

    def only_sums(build, layouts=None):
        cells = dict(zip(build.__code__.co_freevars, (cell.cell_contents for cell in build.__closure__ or ()),
                         strict=True))
        return fit(build, (layout,) if cells.get('name') == 'sums' else layouts)

    return patch.object(batch, '_fit', only_sums)


def _records(record, key='repair'):
    """Every launch entry of a ``Sim.last_run()`` record (nested ``steps`` and ``launches``)."""
    if isinstance(record, dict):
        if 'kernel' in record and ('executed' in record or 'seconds' in record):
            yield record
        for value in record.values():
            yield from _records(value, key)
    elif isinstance(record, list):
        for value in record:
            yield from _records(value, key)


def _sums_kernel(sim):
    from neuron_sim.cloth.core import cloth_resident
    from neuron_sim.cloth.core.cloth_batch_state import kernel as batch

    solver = sim.solver('cloth')
    plan = cloth_resident.build(batch.Bound((solver.model, solver.material)), applied=True)
    return next(leaf.kernel for leaf in plan.program.steps if leaf.kernel.segment == 'cloth_sums')


@pytest.mark.simulator
@pytest.mark.parametrize('device, steps', [('trainium', 100), ('simulator', 10)])
def test_a_reference_layout_is_never_repaired(device, steps):
    """``steps`` steps of a sheet uploaded in its reference layout, the sums tables in HBM: each step launches the
    scheduled sums leaf and no repair (``repair=True`` in no launch of ``Sim.last_run()``), so a schedule that
    misses rows cannot fall back to the full leaf unseen. 100 steps through the trainium runtime (the record of
    ``device._resident_launch``, simulated), 10 through the simulator's plan (about 3 s a step each)."""
    from contextlib import nullcontext

    from tests.support.simulated_trainium import trainium

    with _sums_only(LAYOUT), trainium() if device == 'trainium' else nullcontext():
        sim, _ = sheet(device, 5, nenv=3)
        assert hasattr(_sums_kernel(sim), 'repair')
        for _ in range(steps):
            sim.step()
            launches = list(_records(sim.last_run()))
            sums = [entry for entry in launches if entry['kernel'] in ('cloth_sums', 'cloth_sums.kernel')]
            assert sums, launches
            assert not [entry for entry in launches if entry.get('repair')]
            if device == 'trainium':
                # the runtime read each batch's flag and found it 0
                assert [entry['missed'] for entry in sums] == [False] * len(sums)


@pytest.mark.simulator
def test_unused_rows_never_reach_the_sums():
    """The scheduled sums leaf gives the bytes of the full leaf on a reference layout when the endpoint values are
    negative, signed zeros, infinite or NaN: a value the schedule does not read belongs to a row that is not used,
    and every such row is dropped by a select, never multiplied by a 0 mask (which would turn -x into -0 and inf
    into NaN in the full leaf only). Its missed count is 0."""
    import nki

    from neuron_sim.cloth.core import cloth_resident
    from neuron_sim.cloth.core.cloth_batch_state import kernel as batch, reference

    solver = sheet('cpu', 7, nenv=1)[0].solver('cloth')
    bound = batch.Bound((solver.model, solver.material))
    with _sums_only(LAYOUT):
        scheduled = next(leaf.kernel for leaf in cloth_resident.build(bound, applied=True).program.steps
                         if leaf.kernel.segment == 'cloth_sums')
    flag, full = scheduled.repair
    assert full.writes == tuple(port for port in scheduled.writes if port != flag)
    layout = reference.create(solver.model.binding, np.arange(128))
    special = np.array([-0., 0., -1.5, 2.5, np.inf, -np.inf, np.nan, -3e38], np.float32)
    rng = np.random.default_rng(7)
    args = []
    for port, shape, dtype in zip(scheduled.input_names, scheduled.shapes, scheduled.dtypes, strict=True):
        if port.endswith('_slot'):
            ids = np.asarray(getattr(layout, port.replace('_slot', '_id'))).reshape(128, -1)
            value = np.argsort(ids, axis=1)
        elif hasattr(layout, port):
            value = np.asarray(getattr(layout, port))
        else:
            # an endpoint value table: specials and random values, a different mix in each partition
            value = rng.choice(special, size=shape) * rng.choice([1., 1e-3, 1e3], size=shape)
        args.append(np.ascontiguousarray(np.asarray(value).reshape(shape), dtype))
    launch = partial(nki.simulate)
    got = dict(zip(scheduled.writes, launch(scheduled.function)(*args), strict=True))
    want = dict(zip(full.writes, launch(full.function)(*args), strict=True))
    assert np.all(np.asarray(got.pop(flag)) == 0)
    assert got.keys() == want.keys()
    for port in want:
        assert np.asarray(got[port]).tobytes() == np.asarray(want[port]).tobytes(), port


@pytest.mark.simulator
@pytest.mark.parametrize('order', ['reference', 'shuffled'])
def test_a_repair_runs_exactly_where_the_schedule_misses(order, launch):
    """The strip of ``test_blocks_give_the_same_bits`` (two batches), one step with an added force, the sums leaf at
    (2, 3): uploaded in its reference layout no batch is repaired; with its faces, hinges and seams shuffled every
    batch is, in a launch recorded ``repair=True`` right after its scheduled one, and the bits are those of the
    full leaf, which ``test_blocks_give_the_same_bits`` compares to the whole strip."""
    from neuron_sim.cloth.core import cloth_resident
    from neuron_sim.cloth.core.cloth_batch_state import kernel as batch, reference
    from neuron_sim.cloth.core.cloth_step_entry import kernel as entry
    from neuron_sim.runtime import resident_plan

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
    assert not any(hasattr(leaf.kernel, 'repair') for leaf in full.program.steps)
    sums = next(leaf for leaf in scheduled.program.steps if leaf.kernel.segment == 'cloth_sums')
    assert resident_plan.repair_of(sums).kernel is sums.kernel.repair[1]
    records, run = [], resident_plan.Bound.run

    def recorded(self):
        records.append(run(self))
        return records[-1]

    with patch.object(resident_plan.Bound, 'run', recorded):
        actual, _ = _run_applied(scheduled, initial, applied, launch)
    paths = [(entry['path'], entry.get('repair', False)) for entry in records[-1]]
    batches = sorted({entry['batch'] for entry in records[-1]})
    repairs = [path for path, repair in paths if repair]
    assert len(repairs) == (0 if order == 'reference' else len(batches)), paths
    assert [entry['missed'] for entry in records[-1] if entry['path'] == sums.path] == [order == 'shuffled'] * len(
        batches)
    for index, (path, repair) in enumerate(paths):
        if repair:
            assert path == sums.path + '/repair' and paths[index - 1] == (sums.path, False)
    expected, _ = _run_applied(full, initial, applied, launch)
    for name in state.STATE + state.SCRATCH:
        equal(getattr(actual, name), getattr(expected, name), err_msg=name)
