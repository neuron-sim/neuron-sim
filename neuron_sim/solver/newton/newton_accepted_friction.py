# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_constraint.c (MuJoCo 4.1.0).
# Changes: accepted-record friction Hessian.
"""Curvature of one friction-loss row at the budget exit's selected record."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.newton.newton_friction_curvature import kernel as _newton_friction_curvature
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="newton_accepted_friction",
    summary="Curvature of one friction-loss row at the record selected by a budget exit.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_newton_accepted_friction', ('source_index', 'trial_Jaref', 'efc_J', 'efc_D', 'efc_frictionloss'),
                  ('curvature',))


def emit(cx, source_index, trial_Jaref, efc_J, efc_D, efc_frictionloss):
    """Borrow the budget exit's zero-based index and chronological residuals; return an owned matrix."""
    records, width = trial_Jaref.shape
    if (records < 1 or width != 1 or source_index.shape != (1, 1) or cx.dtypes[source_index.slot] != nl.int32
            or efc_D.shape != (1, 1) or efc_frictionloss.shape != (1, 1)):
        raise ValueError('expected a residual column, int32 source index and scalar friction parameters')
    residual = cx.binary('copy', trial_Jaref.rows(0, 1))
    for offset in range(1, records):
        take = cx.binary('ge', source_index, offset)
        cx.issue('copy_if', residual, trial_Jaref.rows(offset, 1), take)
        cx.release(take)
    magnitude = cx.binary('abs', residual)
    cx.release(residual)
    scaled = cx.binary('mul', magnitude, efc_D)
    cx.release(magnitude)
    quadratic = cx.binary('greater', efc_frictionloss, scaled)
    cx.release(scaled)
    result = _newton_friction_curvature.emit(cx, efc_J, efc_D, quadratic)
    cx.release(quadratic)
    return result


def build(m, G=1):
    cx = _conv.Context(G)
    inputs = (cx.temp(1, 1, nl.int32), cx.temp(max(2, m.opt.ls_iterations), 1), cx.temp(1, m.nv),
              cx.temp(1, 1), cx.temp(1, 1))
    result = emit(cx, *inputs).slot
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(source_index, trial_Jaref, efc_J, efc_D, efc_frictionloss):
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((source_index, trial_Jaref, efc_J, efc_D, efc_frictionloss)):
            nisa.dma_copy(dst=slots[index], src=source)
        _newton_friction_curvature.execute_ops(slots, ops)
        curvature = nl.ndarray(shapes[result], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=curvature, src=slots[result])
        return curvature

    cx.instructions['DMA'] += len(inputs) + 1
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], types[:len(inputs)])
