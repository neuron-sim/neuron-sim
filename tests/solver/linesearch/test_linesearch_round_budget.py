# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
"""linesearch_round_budget: the line-search budget reset between Newton rounds, solo and packed, against the recorded rounds."""

from copy import copy

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from tests.support.cases.accepted_budget_witness import accepted_budget_witness
from tests.constraint.core.test_efc_jac import compile_program
from tests.solver.linesearch.test_budget_trace_ports import pack
from tests.scenarios.test_newton_search_budget_reset import check_exit, first_ports, second_ports


def reference(first_budget, early, next_budget):
    witness = accepted_budget_witness(3 if early else first_budget)
    model = witness.mjm
    if early:
        model.opt.ls_tolerance = 4e7
    model.opt.ls_iterations = first_budget
    width = max(first_budget, next_budget) + 1
    first = first_ports(witness, width)
    solo, = testing.staged(model, [witness.source], 'mj_fwdConstraint')
    check_exit(first, witness.start.qacc.item(), witness.search.item(), solo, 0)
    assert (solo.solver[0].neval < first_budget) == early

    model.opt.iterations = 2
    consecutive, = testing.staged(model, [witness.source], 'mj_fwdConstraint')
    assert consecutive.solver_niter[0] == 2
    assert consecutive.solver[0].neval == solo.solver[0].neval
    model.opt.iterations = 1
    model.opt.ls_iterations = next_budget
    model.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_WARMSTART)
    source = copy(witness.source)
    source.qacc_warmstart[:] = solo.qacc
    independent, = testing.staged(model, [source], 'mj_fwdConstraint')
    second, direction = second_ports(witness, next_budget, width)
    for solved, iteration in ((independent, 0), (consecutive, 1)):
        check_exit(second, solo.qacc.item(), direction, solved, iteration)
    rows = np.array([row.probe for row in witness.evaluations], np.float32)
    ends = tuple(field.item() for field in (first.lo_index, first.hi_index, first.source_index))
    return model, rows, range(len(rows)), ends, solo.solver[0].neval, second


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('count,cases', [
    (1, [(4, False, 4)]),
    (7, [(7, True, 3), (7, True, 6)]),
    (129, [(3, False, 3), (4, True, 3), (4, False, 3), (4, True, 6), (4, False, 6)]),
], ids=['exhausted', 'early', 'mixed'])
def test_second_entry(count, cases, level, tmp_path):
    from neuron_sim.solver.linesearch import linesearch_round_budget as entry
    from tests.support import kernel_contract_checks as _testing

    references = {case: reference(*case) for case in cases}
    batch = [cases[index % len(cases)] for index in range(count)]
    models, rows, calls, ends, used, second = zip(*(references[case] for case in batch), strict=True)
    first_budget, _, requested = np.array(batch, np.int32).T
    ports = pack(rows, calls, ends, max(map(len, rows)) + 1, level, tmp_path / 'pack')
    np.testing.assert_array_equal(ports.budget, used)
    group = (count + 127) // 128
    kernel = entry.build(loader.put_model(models[0]), group)
    lanes = np.arange(128 * group) % count
    args = tuple(value[lanes].reshape(shape) for value, shape in
                 zip((first_budget, ports.budget, requested), kernel.shapes, strict=True))
    if level == 'nki':
        with _testing.simulator_only():
            outputs = kernel.simulate_batch(*args)
    else:
        outputs, _, _ = compile_program(kernel, args, tmp_path / 'entry')
    for value in outputs:
        assert value.shape == args[0].shape and value.dtype == np.int32
    previous, cursor, remaining = (value.ravel()[:count] for value in outputs)
    np.testing.assert_array_equal(previous, first_budget - used)
    np.testing.assert_array_equal(cursor, [np.flatnonzero(trace.done_before[0] == 0)[0] for trace in second])
    np.testing.assert_array_equal(remaining, requested)
    actual_neval = np.array([trace.budget.item() for trace in second])
    assert np.all(remaining >= actual_neval)
    if (first_budget == used).any():
        assert np.any(np.minimum(previous, actual_neval) != actual_neval)
