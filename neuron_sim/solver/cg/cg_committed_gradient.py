"""Rebuild the second CG gradient from resident committed endpoint tiles."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.solver.cg import (
    cg_commit_force as _cg_commit_force,
    cg_commit_row_force as _cg_commit_row_force,
    cg_precondition_gradient as _cg_precondition_gradient,
)
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.newton import newton_trial_gradient as _newton_trial_gradient
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="cg_committed_gradient",
    summary="Rebuild the second CG gradient and its preconditioned form from committed endpoint tiles.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_cg_committed_gradient',
                  ('accepted', 'retained_qacc', 'candidate_qacc', 'M', 'qfrc_smooth', 'qLD', 'qLDiagInv',
                   'retained_efc_force', 'candidate_efc_force', 'efc_active', 'efc_J'),
                  ('qacc', 'efc_force', 'qfrc_constraint', 'grad', 'Mgrad'))


def emit(cx, qacc, efc_force, efc_active, efc_J, mass, smooth, qLD, qLDiagInv):
    """Borrow a committed pair and cx.model; return owned constraint, grad and Mgrad columns."""
    if not cx.model.nv:
        return tuple(cx.temp(0, 1) for _ in range(3))
    masked = cx.select(efc_active, efc_force, 0.) if efc_force.shape[0] else efc_force
    ma, constraint, grad = _newton_trial_gradient.emit(cx, cx.model, mass, qacc, smooth, efc_J, masked)
    if efc_force.shape[0]:
        cx.release(masked)
    cx.release(ma)
    return constraint, grad, _cg_precondition_gradient.emit(cx, qLD, qLDiagInv, grad)


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))


def _build(model, group):
    cx = _conv.Context(group)
    cx.model = model
    dofs = model.nv
    rows = make_constraint_layout(model).nefc_max
    decision, retained, candidate, mass, smooth, lower, inverse, old_force, new_force = [
        cx.temp(size, 1) for size in (1, dofs, dofs, model.nC, dofs, model.nC, dofs, rows, rows)]
    active, jac = cx.temp(rows, 1, nl.int32), cx.temp(rows, dofs)
    sources = (decision, retained, candidate, mass, smooth, lower, inverse, old_force, new_force, active, jac)
    qacc = _cg_commit_row_force.emit(cx, decision, retained, candidate)
    force = _cg_commit_row_force.emit(cx, decision, old_force, new_force)
    results = (qacc, force, *emit(cx, qacc, force, active, jac, mass, smooth, lower, inverse))
    inputs = tuple(tile.slot for tile in sources if all(tile.shape))
    outputs = tuple(tile.slot for tile in results if all(tile.shape))
    names = tuple(name for name, tile in zip(BINDING.writes, results, strict=True) if all(tile.shape))
    if not outputs:
        empty = cx.temp(1, 1)
        cx.issue('fill', empty, empty, 0.)
        outputs, names = (empty.slot,), ('_empty',)
    shapes, types, ops, peak = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops), cx.peak
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def kernel(accepted, retained_qacc=None, candidate_qacc=None, mass=None, smooth=None, lower=None, inverse=None,
               retained_force=None, candidate_force=None, active=None, jac=None):
        assert peak <= nl.tile_size.sbuf_fmax_bytes
        args = (accepted, retained_qacc, candidate_qacc, mass, smooth, lower, inverse,
                retained_force, candidate_force, active, jac)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) if shape[2] and shape[3] else None
                 for index, shape in enumerate(shapes)]
        for position, index in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=args[position])
        _cg_commit_force.execute_ops(slots, ops)
        returned = []
        for index in outputs:
            out = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            returned.append(out)
        return tuple(returned)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, peak, kernel,
                        tuple(shapes[index] for index in inputs),
                        tuple(np.int32 if index == active.slot else np.float32 for index in inputs),
                        tuple(BINDING.reads[index] for index in inputs), names)
