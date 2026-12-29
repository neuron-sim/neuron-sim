"""Body and traction loads switched on with Options(terms=...): the row against the operator, then one step."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.cloth.wiring.case import panel, seamed
from tests.cloth.wiring.test_cloth_bend_damping import applied, check_step, per_row

LOAD = dict(density=.5, acceleration=(0., 0., -9.81), traction=(0., .25, 0.))


def test_cloth_mass_load_term():
    model, snapshot = panel()
    before, force = applied(model, snapshot, 'cloth_mass_load', **LOAD)

    def expected(row, nodes):
        result = ops.reference('cloth_mass_load')(
            model.reference[before['node_id'][row, :nodes[1].stop, 0]], before['position'][nodes],
            before['faces'][row], LOAD['density'], before['fixed'][nodes], LOAD['acceleration'], LOAD['traction'])
        return result.body_force + result.face_force

    target = per_row(before, expected)
    assert np.any(target)
    assert_array_equal(force, target)
    assert_array_equal(before['mass'], snapshot.mass)
    check_step(model, snapshot, 'cloth_mass_load', target, **LOAD)


@pytest.mark.parametrize('case', [panel, seamed])
def test_rows_of_one_topology_share_one_call(case):
    """The term calls the operator once per group of rows with the same live count and faces, not once per row,
    and each row gets the bits of the operator on that row alone (per-face density and traction in the row's slot
    order). The panel's rows share one group; the seamed strip's shuffled rows do not."""
    from unittest.mock import patch

    model, snapshot = case()
    nface = model.binding.initial.faces.shape[0]
    load = dict(density=np.linspace(.25, 1., nface), acceleration=(0., 0., -9.81),
                traction=np.linspace(-.5, .5, 3 * nface).reshape(nface, 3))
    run = ops.run
    with patch.object(ops, 'run', side_effect=run) as calls:
        before, force = applied(model, snapshot, 'cloth_mass_load', **load)
    groups = {(int(live), before['faces'][row].tobytes()) for row, live in enumerate(before['count'])}
    assert sum(call.args[0] == 'cloth_mass_load' for call in calls.call_args_list) == len(groups)

    def expected(row, nodes):
        order = before['face_id'][row]
        result = ops.reference('cloth_mass_load')(
            model.reference[before['node_id'][row, :nodes[1].stop, 0]], before['position'][nodes],
            before['faces'][row], load['density'][order], before['fixed'][nodes], load['acceleration'],
            load['traction'][order])
        return result.body_force + result.face_force

    assert_array_equal(force, per_row(before, expected))
