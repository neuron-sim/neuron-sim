"""linesearch_eval_mask: which line-search evaluations still run under the per-environment budget, against the recorded trace."""

import numpy as np
import pytest

from tests.support.cases.accepted_budget_witness import accepted_budget_witness
from tests.constraint.core.test_efc_jac import compile_program
from tests.solver.linesearch.test_budget_trace_ports import observed, pack
from tests.solver.linesearch.test_search_eval_mask import early_trace, ledger


def launch(indices, limits, level, folder):
    from neuron_sim.solver.linesearch import linesearch_eval_mask as device
    from tests.support import kernel_contract_checks as _testing

    count, width = indices.shape
    group = (count + 127) // 128
    kernel = device.build(G=group, width=width)
    lanes = np.pad(np.arange(count), (0, 128 * group - count))
    args = tuple(data[lanes].reshape(shape) for data, shape in zip((indices, limits), kernel.shapes, strict=True))
    if level == 'nki':
        with _testing.simulator_only():
            result = kernel.simulate_batch(*args)
    else:
        result, _, _ = compile_program(kernel, args, folder)
    assert result.shape == (128, group, width, 1)
    return result.reshape(-1, width)[:count]


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('count,first', [(1, 3), (7, 0), (129, 3)])
def test_packed_trajectories(count, first, level, tmp_path):
    from neuron_sim.solver.linesearch import budget_trace_ports as _budget_trace_ports

    width = 7
    cases = []
    for budget in (2, 3, 4):
        witness = accepted_budget_witness(budget)
        cases.append((budget, np.asarray([record.probe for record in witness.evaluations], np.float32)))
    cases.append((6, early_trace(np.float32, 6)))
    histories, calls, limits, lengths = [], [], [], []
    for env in range(count):
        limit, points = cases[(env + first) % len(cases)]
        real = np.arange(len(points)) * 2
        history = np.tile(points[-1], (2 * width, 1))
        history[real] = points
        histories.append(history)
        calls.append(real)
        limits.append(limit)
        lengths.append(len(points))
    *_, indices, _ = _budget_trace_ports.prepare_inputs(histories, calls, [(0, 0, 0)] * count, width)
    limits = np.asarray(limits, np.int32)
    done = np.arange(width) >= np.asarray(lengths)[:, None]
    expected, _ = ledger(limits, done)
    actual = launch(indices, limits, level, tmp_path)
    np.testing.assert_array_equal(actual, expected.astype(np.int32), strict=True)
    np.testing.assert_array_equal(actual.sum(axis=1), lengths)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
def test_mixed_matches_solo(level, tmp_path):
    from neuron_sim.solver.linesearch import budget_trace_ports as _budget_trace_ports

    targets = [1.984375, 0.8125]
    width = 8
    histories, calls, ends = observed(targets)
    for history, real in zip(histories, calls, strict=True):
        invalid = np.ones(len(history), dtype=bool)
        invalid[real] = False
        history[invalid] = history[real[-1]]
    ports = pack(histories, calls, ends, width, level, tmp_path / 'pack')
    *_, indices, _ = _budget_trace_ports.prepare_inputs(histories, calls, ends, width)
    actual = launch(indices, ports.budget, level, tmp_path / 'mask')
    lengths = [len(observed([target])[1][0]) for target in targets]
    assert lengths == [3, 4]
    expected, _ = ledger([width] * len(targets), np.arange(width) >= np.asarray(lengths)[:, None])
    np.testing.assert_array_equal(actual, expected.astype(np.int32), strict=True)
    np.testing.assert_array_equal(actual.sum(axis=1), lengths)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
def test_padding_aliases_valid_candidate(level, tmp_path):
    indices = np.array([[0, 2, 4, 2, 2], [0, 2, -1, -1, -1], [0, 0, 0, 0, 0]], np.int32)
    limits = np.array([3, 5, 0], np.int32)
    expected, _ = ledger(limits, indices < 0)
    actual = launch(indices, limits, level, tmp_path)
    np.testing.assert_array_equal(actual, expected.astype(np.int32), strict=True)
    np.testing.assert_array_equal(actual.sum(axis=1), [3, 2, 0])
