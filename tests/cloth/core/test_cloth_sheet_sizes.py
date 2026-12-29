"""The size of sheet the cloth program fits in one SBUF partition, its blocks, and the simulator's cloth step.

- Capacity: the resident cloth leaves read faces, hinges and seams by slot number (``cloth_batch_state._gather``)
  and sum their endpoint forces over the material fans (``_fan_sums``), a few hundred bytes per element in a
  partition. A flat sheet of 18 x 18 vertices builds with every leaf within ``conv.CAPACITY``, with and without
  ``cloth_applied_force``; a 19 x 19 sheet is refused with ``CapacityError`` at the build. Until 2026-12-29 dense
  slot-match tables refused 6 x 6.
- Blocks: a leaf that evaluates its elements in blocks (``cloth_batch_state._fit``, ``_chunks``; the last block
  moved back over rows of the one before) gives the same bits as the whole-sheet leaf, on the shuffled strip of
  ``test_cloth_resident`` (split nodes, creases, seams, empty slots).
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
LARGEST = 18              # vertices along a side of the largest flat sheet that fits
LEAVES = ('cloth_faces', 'cloth_history', 'cloth_nodes')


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


@pytest.mark.simulator
def test_larger_sheet_refused():
    from neuron_sim.runtime import conv

    with pytest.raises(conv.CapacityError, match='bytes per partition'):
        _program(LARGEST + 1, True)


@pytest.mark.simulator
@pytest.mark.parametrize('chunk', [2, 3])
def test_blocks_give_the_same_bits(chunk, launch):
    """Blocks of 2 (even) and 3 (the last moved back) against the whole strip, one step with an added force."""
    from neuron_sim.cloth.core import cloth_resident
    from neuron_sim.cloth.core.cloth_batch_state import kernel as batch
    from neuron_sim.cloth.core.cloth_step_entry import kernel as entry

    model = state.bind(binding(np.float32))
    material = dict(dt=DT, damping=.125, crease=CREASE, seam=SEAM, **AIR, **MODULI)
    ids = np.arange(129)
    initial = state.pack(model, shuffled(model.binding, ids, masks(ids + 1), 341))
    applied = _forces(initial, 11)
    assert max(model.nface, model.nhinge, model.nseam) > chunk
    whole = cloth_resident.build(entry.bind(model, **material), applied=True)
    with patch.object(batch, '_CHUNKS', (chunk,)):
        blocked = cloth_resident.build(entry.bind(model, **material), applied=True)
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
