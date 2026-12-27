"""Scoped Newton leaves for one packed island and one iteration, G=1."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime.resident_plan import Plan, Stage, Tensor
from neuron_sim.solver.core.solver_common import kernel as _solver
from neuron_sim.solver.newton import solve_newton_iter as _solve_newton_iter
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="cholesky_resident",
    summary="Factor and solve leaves of one packed Newton island for a single iteration.",
    reference=(),
    kernel=("build", "BINDING", "FACTOR", "SOLVE", "emit_factor", "emit_solve"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    standalone=True,
    # build returns a child Plan whose matrix, grad and ndof ports only a parent resident Newton solve
    # supplies, so the unit is not a resident composition that ns.ops.run reaches with a model and its data.
    pattern="emitter",
)

BINDING = Binding('cholesky_resident', ('matrix', 'grad', 'ndof'), ('not_spd', 'Mgrad', 'search'))
FACTOR = Binding('island_factor', ('matrix', 'ndof'), ('lower', 'inverse', 'not_spd'))
SOLVE = Binding('island_solve', ('lower', 'inverse', 'grad', 'ndof'), ('Mgrad', 'search'))


def emit_factor(cx, matrix, ndof):
    """Consume the lower triangle. Extend the valid prefix by I, then hide padding."""
    size = matrix.shape[0]
    zero = cx.temp(1, size)
    cx.issue('fill', zero, zero, 0.)
    one = cx.binary('fill', ndof, 1.)
    inactive = cx.temp(size, 1)
    for index in range(size):
        mask = inactive.rows(index, 1)
        cx.issue('le', mask, ndof, index)
        row = matrix.rows(index, 1)
        _solver._issue(cx, 'commit', row, zero, mask.ref())
        cx.issue('copy_if', row.cols(index), one, mask)
    cx.release(one)
    inverse, failed = _chol.emit_factor(cx, matrix)
    for index in range(size):
        mask = inactive.rows(index, 1)
        _solver._issue(cx, 'commit', matrix.rows(index, 1), zero, mask.ref())
        cx.issue('copy_if', inverse.rows(index, 1), zero.cols(0), mask)
    cx.release(zero)
    cx.release(inactive)
    return inverse, failed


def emit_solve(cx, lower, inverse, grad, ndof):
    """Consume grad in place, leaving both factor inputs read-only."""
    zero = cx.binary('fill', ndof, 0.)
    for index in range(grad.shape[0]):
        mask = cx.binary('le', ndof, index)
        cx.issue('copy_if', grad.rows(index, 1), zero, mask)
        cx.release(mask)
    cx.release(zero)
    _chol.emit_solve(cx, lower, inverse, grad)
    return cx.binary('neg', grad)


def _factor(size):
    cx = _conv.Context(1)
    matrix = cx.temp(size, size)
    count = cx.temp(1, 1, nl.int32)
    inverse, failed = emit_factor(cx, matrix, count)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    inv_slot, flag_slot = inverse.slot, failed.slot
    cx.instructions['DMA'] += 5

    @nki.jit
    def kernel(matrix, ndof):
        slots = [nl.ndarray(shape, dtype=types[idx], buffer=nl.sbuf) for idx, shape in enumerate(shapes)]
        nisa.dma_copy(dst=slots[0], src=matrix)
        nisa.dma_copy(dst=slots[1], src=ndof)
        _solve_newton_iter.execute_ops(slots, ops)
        lower = nl.ndarray(shapes[0], dtype=nl.float32, buffer=nl.shared_hbm)
        inverse = nl.ndarray(shapes[inv_slot], dtype=nl.float32, buffer=nl.shared_hbm)
        failed = nl.ndarray(shapes[flag_slot], dtype=nl.int32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=lower, src=slots[0])
        nisa.dma_copy(dst=inverse, src=slots[inv_slot])
        nisa.dma_copy(dst=failed, src=slots[flag_slot])
        return lower, inverse, failed

    return _conv.Kernel(FACTOR.segment, FACTOR.reads, FACTOR.writes, 1, cx.instructions, cx.peak,
                        kernel, shapes[:2], (np.float32, np.int32))


def _solve(size):
    cx = _conv.Context(1)
    lower, inverse, grad = cx.temp(size, size), cx.temp(size, 1), cx.temp(size, 1)
    count = cx.temp(1, 1, nl.int32)
    search = emit_solve(cx, lower, inverse, grad, count)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    search_slot = search.slot
    cx.instructions['DMA'] += 6

    @nki.jit
    def kernel(lower, inverse, grad, ndof):
        slots = [nl.ndarray(shape, dtype=types[idx], buffer=nl.sbuf) for idx, shape in enumerate(shapes)]
        nisa.dma_copy(dst=slots[0], src=lower)
        nisa.dma_copy(dst=slots[1], src=inverse)
        nisa.dma_copy(dst=slots[2], src=grad)
        nisa.dma_copy(dst=slots[3], src=ndof)
        _chol.execute_ops(slots, ops)
        mgrad = nl.ndarray(shapes[2], dtype=nl.float32, buffer=nl.shared_hbm)
        search = nl.ndarray(shapes[2], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=mgrad, src=slots[2])
        nisa.dma_copy(dst=search, src=slots[search_slot])
        return mgrad, search

    return _conv.Kernel(SOLVE.segment, SOLVE.reads, SOLVE.writes, 1, cx.instructions, cx.peak,
                        kernel, shapes[:4], (np.float32, np.float32, np.float32, np.int32))


def build(m=None, *, nv=None):
    """Return a child Plan. Bind matrix, grad and 0 <= ndof <= nv in local DOF order."""
    if nv is None and m is not None:
        nv = m.nv
    if type(nv) is not int or nv < 1:
        raise ValueError('expected positive island capacity')
    matrix, vector, scalar = Tensor((nv, nv)), Tensor((nv,)), Tensor((), np.int32)
    inputs = dict(matrix=matrix, grad=vector, ndof=scalar)
    values = dict(lower=matrix, inverse=vector, not_spd=scalar, Mgrad=vector, search=vector)
    specs = inputs | values

    def stage(name, kernel):
        return Stage(name, kernel, {port: port for port in kernel.reads}, {port: port for port in kernel.writes},
                     auxiliary={port: specs[port] for port in kernel.reads + kernel.writes})

    def leaves():
        return _factor(nv), _solve(nv)

    factor, solve = leaves() if m is None else m.cache((__name__, nv), leaves)
    return Plan(inputs, values, (stage('factor', factor), stage('solve', solve)),
                {port: port for port in BINDING.writes}, {'lower': 'factor', 'inverse': 'diag'})
