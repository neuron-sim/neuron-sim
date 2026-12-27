"""Newton direction from aligned point records for a friction row and a limit row."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.newton import (
    newton_accepted_curvature as _newton_accepted_curvature,
    newton_committed_gradient as _newton_committed_gradient,
    newton_limit_curvature as _newton_limit_curvature,
)
from neuron_sim.solver.newton_directions.newton_direction import kernel as _newton_direction
from neuron_sim.solver.newton_directions.newton_friction_next_direction import kernel as _newton_friction_next_direction
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="newton_mixed_next_direction",
    summary="Newton direction from aligned point records for one friction row and one limit row.",
    reference=(),
    kernel=("build", "BINDING", "emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_newton_mixed_next_direction',
                  ('source_index', 'qacc_records', 'efc_force_records', 'M', 'qfrc_smooth', 'efc_J',
                   'limit_Jaref', 'friction_Jaref', 'limit_present', 'limit_D', 'friction_D', 'efc_frictionloss'),
                  ('grad', 'limit_curvature', 'friction_curvature', 'hessian', 'direction'))


def emit(cx, model, source, records, mass, smooth, jac, limit_residual, friction_residual, present,
         limit_D, friction_D, loss):
    """Borrow compact rows in friction, limit order; return five owned tiles."""
    if limit_residual.shape != (len(records), 1) or jac.shape != (2, model.nv):
        raise ValueError('expected two Jacobian rows and one residual per point per row')
    ma, constraint, grad = _newton_committed_gradient.emit(cx, model, source, records, mass, smooth, jac)
    cx.release(ma)
    cx.release(constraint)
    limit, friction, hessian = _newton_accepted_curvature.emit(
        cx, model, mass, source, limit_residual, friction_residual, present, limit_D, jac.rows(1, 1),
        friction_D, jac.rows(0, 1), loss)
    factor = cx.binary('copy', hessian)
    direction = _newton_direction.emit(cx, factor, cx.binary('copy', grad))
    cx.release(factor)
    return grad, limit, friction, hessian, direction


def execute_ops(slots, ops):
    _newton_limit_curvature.execute_ops(slots, ops, _newton_friction_next_direction.execute_ops)


def build(m, G=1, *, record_count=None):
    count = max(2, m.opt.ls_iterations) if record_count is None else record_count
    if count < 1:
        raise ValueError('record zero must exist')
    return m.cache((__name__, G, count), lambda: _build(m, G, count))


def _build(model, group, count):
    cx = _conv.Context(group)
    dofs = model.nv
    inputs = (cx.temp(1, 1, nl.int32), cx.temp(count * dofs, 1), cx.temp(count * 2, 1), cx.temp(model.nC, 1),
              cx.temp(dofs, 1), cx.temp(2, dofs), cx.temp(count, 1), cx.temp(count, 1), cx.temp(1, 1, nl.int32),
              cx.temp(1, 1), cx.temp(1, 1), cx.temp(1, 1))
    source, accs, forces = inputs[:3]
    records = [(accs.rows(index * dofs, dofs), forces.rows(index * 2, 2)) for index in range(count)]
    targets = tuple(tile.slot for tile in emit(cx, model, source, records, *inputs[3:]))
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(source, accs, forces, mass, smooth, jac, limit_residual, friction_residual, present, limit_D,
               friction_D, loss):
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, field in enumerate((source, accs, forces, mass, smooth, jac, limit_residual, friction_residual,
                                       present, limit_D, friction_D, loss)):
            nisa.dma_copy(dst=slots[index], src=field)
        execute_ops(slots, ops)
        outputs = []
        for index in targets:
            out = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            outputs.append(out)
        return tuple(outputs)

    ports = len(inputs)
    cx.instructions['DMA'] += ports + len(targets)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                        kernel, shapes[:ports], types[:ports])
