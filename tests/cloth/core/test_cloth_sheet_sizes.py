"""The size of sheet the cloth program fits in one SBUF partition, its blocks, and the simulator's cloth step.

- Instructions: one step of the 64 x 64 sheet emits at most 130,000 instructions (647,822 before 2026-12-29).
- Capacity: the resident cloth leaves read faces, hinges and seams by slot number (``cloth_batch_state._gather``)
  and sum their endpoint forces over the material fans (``_fan_sums``), a few hundred bytes per element in a
  partition; a sheet too large for that leaves its tables in HBM and reads them a block at a time
  (``cloth_batch_state.Table``, ``_fit``). A flat sheet of 64 x 64 vertices builds with every leaf within
  ``conv.CAPACITY``, with and without ``cloth_applied_force``. With every table in SBUF (as before 2026-12-29,
  when 19 x 19 was refused) a 20 x 20 sheet fits and a 21 x 21 one is refused with ``CapacityError``. Until
  2026-12-28 dense slot-match tables refused 6 x 6.
- Blocks: a leaf that evaluates its elements in blocks (``cloth_batch_state._fit``, ``_chunks``; the last block
  moved back over rows of the one before) gives the same bits as the whole-sheet leaf, on the shuffled strip of
  ``test_cloth_resident`` (split nodes, creases, seams, empty slots).
- Restore: the restore (``cloth_batch_state.restore``) of a 21 x 21 sheet is one kernel; from 22 x 22 on
  ``build`` splits it into leaf kernels (``cloth_batch_state._leaves``) that each fit a partition, up to the 64 x 64
  sheet at least. Both give the bits of the reference (the 64 x 64 one in the chip rerun: about ten minutes in the
  simulator).
- The simulator's cloth step: a weighted 11 x 11 sheet (the ``cloth_mass_load`` term, no step variant) runs the
  resident leaves on the simulator, never ``cloth_step_entry.reference.run``, gives the bits of the trainium code
  (``tests.support.simulated_trainium``) and stays within the bound of
  ``tests/api/deformables/test_trainium_materials.py`` against cpu.

``tests/chip/cloth/test_cloth_sheet_sizes.py`` reruns the sheets on a NeuronCore against cpu.
"""

from contextlib import nullcontext
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

import neuron_sim as ns
from neuron_sim import deformables as nd
from neuron_sim.cloth.core import cloth_step_state as state
from tests.api.deformables.test_trainium_materials import _close
from tests.cloth.core.test_cloth_batch_state import CREASE, SEAM, binding, masks, shuffled
from tests.cloth.core.test_cloth_batch_state import launch as launch
from tests.cloth.core.test_cloth_resident import _forces, _run_applied
from tests.cloth.core.test_cloth_step_entry import AIR, DT, MODULI

SPACING = 0.05
LARGEST = 64              # vertices along a side of the largest flat sheet the tests build
RESIDENT = 20             # the largest that fits with every table in SBUF
RESTORED = 21             # the largest whose restore is one kernel; a larger one runs as leaf kernels
LEAVES = ('cloth_faces', 'cloth_history', 'cloth_sums', 'cloth_nodes')


def sheet(device, vertices, nenv=2):
    """A weighted square sheet of ``vertices`` x ``vertices`` vertices pinned along its +y edge."""
    size = SPACING * (vertices - 1)
    scene = ns.Scene(dt=1e-3)
    body = scene.add_deformable(
        'cloth', nd.Sheet((size, size)), name='sheet',
        material=nd.Cloth(youngs_modulus=50.0, bending_stiffness=1e-6, areal_density=0.2, damping=1e-3),
        pos=(0.0, 0.0, 1.0), resolution=SPACING, pin=lambda points: points[:, 1] > size / 2 - 1e-6)
    assert body.count == vertices * vertices
    return scene.build(nenv=nenv, device=device), body


def _program(vertices, applied):
    from neuron_sim.cloth.core import cloth_resident
    from neuron_sim.cloth.core.cloth_batch_state import kernel as batch

    solver = sheet('cpu', vertices, nenv=1)[0].solver('cloth')
    return cloth_resident.build(batch.Bound((solver.model, solver.material)), applied=applied)


@pytest.mark.simulator
@pytest.mark.parametrize('applied', [False, True])
@pytest.mark.parametrize('vertices', [11, LARGEST])
def test_sheet_fits(vertices, applied):
    from neuron_sim.runtime import conv

    plan = _program(vertices, applied)
    assert [leaf.kernel.segment for leaf in plan.program.steps] == list(LEAVES)
    for leaf in plan.program.steps:
        assert leaf.kernel.sbuf_estimate <= conv.CAPACITY, (leaf.kernel.segment, leaf.kernel.sbuf_estimate)
    # the instructions of one step (124,854 for 64 x 64 on 2026-12-30, the fan sums at node chunks of 256 with
    # a block schedule; 127,614 on 2026-12-29; 647,822 before the corners were read as runs of rows and the
    # blocked gathers shared their masks)
    total = sum(sum(leaf.kernel.instructions.values()) for leaf in plan.program.steps)
    assert total <= {11: 2_000, LARGEST: 130_000}[vertices], total


@pytest.mark.simulator
def test_larger_sheet_refused_with_every_table_in_sbuf():
    from neuron_sim.cloth.core.cloth_batch_state import kernel as batch
    from neuron_sim.runtime import conv

    with patch.object(batch, '_CHUNKS', batch._RESIDENT):
        plan = _program(RESIDENT, True)
        assert all(leaf.kernel.cloth_layout[1] is None for leaf in plan.program.steps)
        with pytest.raises(conv.CapacityError, match='bytes( per |/)partition'):
            _program(RESIDENT + 1, True)


@pytest.mark.simulator
@pytest.mark.parametrize('vertices', [RESTORED, RESTORED + 3])
def test_restore_of_a_large_sheet(launch, vertices):
    restored(vertices, launch)


@pytest.mark.simulator
def test_chip_restore_launch_on_simulated_trainium():
    """The per-leaf launch of the chip test (``tests/chip/cloth/test_cloth_restore_sizes.py``) through
    ``device._launch`` with the NeuronCore runtime replaced by the NKI simulator, on a sheet that restores as leaf
    kernels: each leaf's inputs bound by name (``old_labels`` is read and written), the reference's bits."""
    from tests.chip.cloth import test_cloth_restore_sizes as chip
    from tests.support.simulated_trainium import trainium

    with trainium() as runtime:
        restored(RESTORED + 3, chip._chip(chip._Owner()))
    assert runtime.executed and all(name.startswith('cloth_restore_') for name in runtime.executed)


@pytest.mark.simulator
def test_restore_leaves_of_the_largest_sheet():
    from neuron_sim.cloth.core.cloth_batch_state import kernel as batch
    from neuron_sim.runtime import conv

    program = batch.build(sheet('cpu', LARGEST, nenv=1)[0].solver('cloth').model.binding)
    assert isinstance(program, batch._Leaves)
    for leaf in program.leaves:
        assert leaf.sbuf_estimate <= conv.CAPACITY, (leaf.segment, leaf.sbuf_estimate)


def restored(vertices, launch):
    """Restore two environments of a ``vertices`` x ``vertices`` sheet (one with its faces in another slot order)
    with the kernel program ``build`` gives, against the reference: the same bits."""
    from neuron_sim.cloth.core.cloth_batch_state import kernel as batch
    from neuron_sim.cloth.core.cloth_batch_state import reference as cloth
    from neuron_sim.runtime import conv

    solver = sheet('cpu', vertices, nenv=1)[0].solver('cloth')
    model = solver.model.binding
    program = batch.build(model)
    assert program.sbuf_estimate <= conv.CAPACITY
    assert isinstance(program, batch._Leaves) == (vertices > RESTORED)
    # the source of environment 3 holds other values and its first environment's faces in another slot order
    target, source = cloth.create(model, [3, 8]), cloth.create(model, [8, 3])
    rng = np.random.default_rng(0)
    for name in ('position', 'velocity', 'previous', 'damage', 'rest_angle', 'seam_damage'):
        getattr(source, name)[:] = rng.normal(size=getattr(source, name).shape).astype(np.float32)
    order = rng.permutation(source.face_id.shape[1])
    for name in ('face_id', 'faces', 'boundary', 'plastic_stretch', 'previous', 'direction', 'reversal', 'damage'):
        getattr(source, name)[0] = getattr(source, name)[0][order]
    actual, accepted = batch.restore(model, target, [3, 8], source, program=program, launch=launch)
    expected = cloth.restore(model, target, [3, 8], source)
    equal(accepted, [True, True])
    for name, value, want in zip(actual._fields, actual, expected, strict=True):
        equal(value, want, strict=True, err_msg=name)


@pytest.mark.simulator
@pytest.mark.parametrize('layout', [(2, None), (3, None), (2, 3), (3, 5)])
def test_blocks_give_the_same_bits(layout, launch):
    """Blocks of 2 (even) and 3 (the last moved back), with every table in SBUF and with the tables of more than 3
    or 5 rows left in HBM (read a block at a time, outputs written a block at a time), against the whole strip:
    one step with an added force."""
    from neuron_sim.cloth.core import cloth_resident
    from neuron_sim.cloth.core.cloth_batch_state import kernel as batch
    from neuron_sim.cloth.core.cloth_step_entry import kernel as entry

    model = state.bind(binding(np.float32))
    material = dict(dt=DT, damping=.125, crease=CREASE, seam=SEAM, **AIR, **MODULI)
    ids = np.arange(129)
    initial = state.pack(model, shuffled(model.binding, ids, masks(ids + 1), 341))
    applied = _forces(initial, 11)
    chunk, block = layout
    assert max(model.nface, model.nhinge, model.nseam) > chunk
    assert block is None or model.nnode > block
    with patch.object(batch, '_CHUNKS', ((None, None),)):
        whole = cloth_resident.build(entry.bind(model, **material), applied=True)
    with patch.object(batch, '_CHUNKS', (layout,)):
        blocked = cloth_resident.build(entry.bind(model, **material), applied=True)
    assert all(leaf.kernel.cloth_layout == layout for leaf in blocked.program.steps)
    expected, _ = _run_applied(whole, initial, applied, launch)
    actual, _ = _run_applied(blocked, initial, applied, launch)
    for name in state.STATE + state.SCRATCH:
        equal(getattr(actual, name), getattr(expected, name), err_msg=name)


def against_cpu(device, vertices, steps, guard=nullcontext):
    """``steps`` steps of the weighted sheet on ``device`` next to cpu, within the bound of
    ``tests/api/deformables/test_trainium_materials.py`` after every step; the sheet falls on its free side. The
    build and steps on ``device`` run inside ``guard()``. Returns the Sim on ``device``."""
    cpu, _ = sheet('cpu', vertices)
    with guard():
        sim, body = sheet(device, vertices)
    rest = body.get_positions()
    for _ in range(steps):
        before = cpu.solver('cloth').read('position')['position'].astype(np.float64)
        with guard():
            sim.step()
        cpu.step()
        _close(sim.solver('cloth').read('position', 'velocity'), cpu.solver('cloth').read('position', 'velocity'),
               before)
    drop = rest[..., 2] - body.get_positions()[..., 2]
    assert drop[:, ~body.pinned].min() > 0 and np.all(drop[:, body.pinned] == 0)
    return sim


@pytest.mark.simulator
def test_weighted_sheet_runs_the_cloth_kernels_on_the_simulator():
    from neuron_sim.cloth.core.cloth_step_entry import reference as entry_reference
    from tests.support.simulated_trainium import trainium

    steps = 3

    def guard():
        return patch.object(entry_reference, 'run', side_effect=AssertionError('cloth step reference called'))

    simulator = against_cpu('simulator', 11, steps, guard)
    with guard():
        record = next(item for item in simulator.last_run()['steps'] if item['segment'] == 'cloth_step_entry')
        assert [item['kernel'] for item in record['steps']] == list(LEAVES)
        with trainium() as runtime:
            device, _ = sheet('trainium', 11)
            device.step(steps)
            for name, value in device.solver('cloth').read('position', 'velocity').items():
                equal(value, simulator.solver('cloth').read(name)[name], err_msg=name)
        assert set(LEAVES) <= set(runtime.executed)
