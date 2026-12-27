"""Mixed Newton curvature from two aligned candidate columns and one adoption decision."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.newton import newton_accepted_friction as _newton_accepted_friction, newton_accepted_limit as _newton_accepted_limit
from neuron_sim.solver.newton.newton_friction_curvature import kernel as _newton_friction_curvature
from neuron_sim.solver.newton.newton_mass_base import kernel as _newton_mass_base
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="newton_accepted_curvature",
    summary="Limit, friction and total Newton curvature at one adopted line-search record.",
    reference=(),
    kernel=("build", "BINDING", "emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_newton_accepted_curvature', ('M', 'source_index', 'limit_Jaref', 'friction_Jaref',
                  'limit_present', 'limit_D', 'limit_J', 'friction_D', 'friction_J', 'efc_frictionloss'),
                  ('limit_curvature', 'friction_curvature', 'hessian'))


def emit(cx, model, matrix, source_index, limit_Jaref, friction_Jaref, limit_present, limit_D, limit_J,
         friction_D, friction_J, efc_frictionloss):
    """Borrow aligned chronological records and raw row data; return three caller-owned matrices."""
    if limit_Jaref.shape != friction_Jaref.shape:
        raise ValueError('limit and friction residuals must describe the same records')
    residual, active, limit = _newton_accepted_limit.emit_indexed(cx, source_index, limit_Jaref, limit_present,
                                                                 limit_D, limit_J)
    cx.release(residual)
    cx.release(active)
    friction = _newton_accepted_friction.emit(cx, source_index, friction_Jaref, friction_J, friction_D, efc_frictionloss)
    total = _newton_mass_base.emit_mass_base(cx, model, matrix)
    cx.issue('add', total, total, limit)
    cx.issue('add', total, total, friction)
    return limit, friction, total


def execute_ops(slots, ops):
    _newton_accepted_limit.execute_ops(slots, ops, lower=_newton_friction_curvature.execute_ops)


def build(m, G=1, *, records=None):
    records = max(2, m.opt.ls_iterations) if records is None else records
    return m.cache((__name__, G, records), lambda: _build(m, G, records))


def _build(model, group, records):
    cx = _conv.Context(group)
    inputs = (cx.temp(model.nC, 1), cx.temp(1, 1, nl.int32), cx.temp(records, 1), cx.temp(records, 1),
              cx.temp(1, 1, nl.int32), cx.temp(1, 1), cx.temp(1, model.nv), cx.temp(1, 1), cx.temp(1, model.nv),
              cx.temp(1, 1))
    targets = tuple(tile.slot for tile in emit(cx, model, *inputs))
    shapes, types, ops, peak = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops), cx.peak

    @nki.jit
    def kernel(matrix, source_index, limit_residuals, friction_residuals, present, limit_D, limit_J,
               friction_D, friction_J, loss):
        assert peak <= nl.tile_size.sbuf_fmax_bytes
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        sources = (matrix, source_index, limit_residuals, friction_residuals, present, limit_D, limit_J,
                   friction_D, friction_J, loss)
        for index, source in enumerate(sources):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        outputs = []
        for target in targets:
            result = nl.ndarray(shapes[target], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[target])
            outputs.append(result)
        return tuple(outputs)

    cx.instructions['DMA'] += len(inputs) + len(targets)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, peak, kernel,
                        shapes[:len(inputs)], types[:len(inputs)])
