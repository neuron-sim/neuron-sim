"""newton_eq_cone_direction: the Newton direction over equality and elliptic cone rows that share degrees of freedom."""

from dataclasses import replace

import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.solver.core.solver_common import reference as _solver
from neuron_sim.types import make_data_class
from tests.solver.newton.test_newton_eq_cone_block import shared_dofs  # noqa: F401
from tests.constraint.core.test_efc_jac import compile_program
from tests.solver.linesearch.test_search_row_slope import jac_vec


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('count,omit', [(1, None), (7, 'equality'), (129, 'cone')],
                         ids=['full', 'perturb-equality', 'perturb-cone'])
def test_direction(shared_dofs, level, count, omit, tmp_path):  # noqa: F811
    from neuron_sim.solver.newton_directions.newton_eq_cone_direction import kernel
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.solver.newton_directions.newton_eq_cone_direction.reference import eq_cone_direction

    mjm, source, model, jar, (mass, equality, contact) = shared_dofs
    data = loader.put_data(mjm, [source] * count, model, np.float32)
    env = np.arange(count)
    changed = env % 2 == 1
    start = source.contact.efc_address[0]
    if omit == 'equality':
        data.efc_active[changed, :start] = False
    elif omit == 'cone':
        data.efc_active[changed, start:] = False
    grad = np.array([2, -1, 3, .25, -.5, 0], np.float32) * (1 + env[:, None] // 2 % 3).astype(np.float32)
    ctx = _solver.init_context(model, data, data.qacc)
    ctx = _solver.update_constraint(model, data, replace(ctx, Jaref=np.tile(jar, (count, 1))))
    numpy_ref = eq_cone_direction(model, data, ctx, grad)
    system = mass + data.efc_active[:, :1, None] * equality + data.efc_active[:, start:start + 1, None] * contact
    expected = np.linalg.solve(system, -grad[..., None])[..., 0]
    projected = np.where(data.efc_active, np.stack([jac_vec(mjm, source, vector) for vector in expected]), 0)
    fields = dict(M=data.M, efc_J=data.efc_J, efc_D=data.efc_D, active=ctx.active, efc_active=data.efc_active,
                  Jaref=ctx.Jaref, fri=ctx.fri[:, 0, :3], grad=grad, direction=np.full_like(grad, np.nan),
                  Jv=np.full_like(ctx.Jaref, np.nan))
    packet = make_data_class(fields)(nenv=count, dtype=np.float32, **fields)
    program = kernel.build(model, (count + 127) // 128)
    if level == 'nki':
        with _testing.simulator_only():
            result = program.simulate(packet)
        actual = result.direction, result.Jv
    else:
        args, = program.batches(packet)
        outputs, _, _ = compile_program(program, args, tmp_path)
        actual = tuple(value.reshape(128 * program.G, -1)[:count] for value in outputs)

    from tests.support.mujoco_reference import kernel_compare as ladder

    names = ('qacc', 'Jaref')
    segment = ladder.seglib.Segment(kernel.BINDING.segment, 'direction and row projection of this round', '', '', writes=names)
    snapshots = [{'dense': dict(qacc=vector, Jaref=rate)} for vector, rate in zip(expected, projected, strict=True)]
    case = ladder.runner.Case(seg=segment, key='solve_newton@training', model='shared_dofs', xml='inline',
                              variant='training', nenv=count, seed=0, group=program.G, nstep=1, mjm_e=mjm, mjm_r=mjm,
                              inputs=[], expected=snapshots, extras={})
    table = ladder.metrics.CaseTolerances(ladder.metrics.Tolerances.load(), {})
    got = dict(zip(names, actual, strict=True))
    results = ladder.kernel_vs_reference(case, got, dict(zip(names, numpy_ref, strict=True)), table)
    results += ladder.runner.compare(case, got, table, 'float32', 'float32')
    assert all(result.ok for result in results), [result.line() for result in results]
    np.testing.assert_array_equal(actual[1][~data.efc_active], 0)
    if omit:
        bounds = table.lookup('solve_newton@training', 'qacc', 'kernel')
        assert not ladder.metrics.check_array('qacc', numpy_ref[0][:1], numpy_ref[0][1:2], *bounds, np.float32).ok
