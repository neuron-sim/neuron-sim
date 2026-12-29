"""The cloth programs of a Sim of fewer than 128 environments move and gather only its partitions.

Each environment is one partition and every cloth operation is partition-local, so a leaf built inside
``cloth_batch_state.live_rows(rows)`` gives its first ``rows`` partitions the bits of a leaf of all 128 while its
loads, stores, constants and gathers touch only those partitions. On a chip that is what a small batch pays for: a
64 x 64 cloth-rigid sheet of 2 environments streamed and gathered all 128 partitions of its tables (2.07 s a step).
Here the trainium programs (``tests.support.simulated_trainium``) of the weighted sheet and of the cloth-rigid link
are built with the Sim's 3 environments, and step bit for bit as the simulator.
"""

from collections import Counter
from unittest.mock import patch

import pytest
from numpy.testing import assert_array_equal as equal


def _traced(run):
    """``run()`` on simulated trainium, counting the cloth kernels traced by their live rows (128: all)."""
    from neuron_sim.cloth.core.cloth_batch_state import kernel as batch
    from tests.support.simulated_trainium import trainium

    traced = Counter()
    tensors = batch._hbm_tensors

    def count(entries, args, G=1):
        traced[next((entry[1] for entry in entries if entry[0] == 'live'), 128)] += 1
        return tensors(entries, args, G)

    with patch.object(batch, '_hbm_tensors', count), trainium():
        result = run()
    return result, traced


def test_live_rows_marks_the_kernels_built_inside():
    pytest.importorskip('nki')
    from neuron_sim.cloth.core.cloth_batch_state import kernel as batch
    from neuron_sim.runtime import conv

    def entries():
        cx = conv.Context(1)
        batch._hbm(cx, ('input', 0))
        return cx.hbm

    assert entries() == [('input', 0)]
    with batch.live_rows(3):
        assert entries() == [('live', 3), ('input', 0)]
    with batch.live_rows(128):
        assert entries() == [('input', 0)]
    with batch.live_rows(None):
        assert entries() == [('input', 0)]
    for rows in (0, 129, 2.0):
        with pytest.raises(ValueError), batch.live_rows(rows):
            pass


@pytest.mark.simulator
def test_weighted_sheet_of_three_environments():
    from tests.cloth.core.test_cloth_sheet_sizes import sheet

    def steps(device):
        sim, _ = sheet(device, 5, nenv=3)
        sim.step(2)
        return sim.solver('cloth').read('position', 'velocity')

    device, traced = _traced(lambda: steps('trainium'))
    assert traced[3] and set(traced) == {3}, traced
    for name, value in steps('simulator').items():
        equal(device[name], value, err_msg=name)


@pytest.mark.simulator
def test_cloth_rigid_sheet_of_three_environments():
    import tests.coupling.cloth_rigid.test_cloth_rigid_sheet_sizes as sizes

    with patch.object(sizes, 'NENV', 3):
        device, traced = _traced(lambda: sizes.run('trainium', 6, 2))
        simulated = sizes.run('simulator', 6, 2)
    assert traced[3] and set(traced) == {3}, traced
    for name, value in simulated.items():
        equal(device[name], value, err_msg=name)
