# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
# Changes: compose batched force passes.
"""Current external and internal body wrenches at fixed motion."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.postconstraint import post_body_net_force as _post_body_net_force, postconstraint_ext_sum as _postconstraint_ext_sum
from neuron_sim.solver.postconstraint.postconstraint_force_scan import kernel as _postconstraint_force_scan
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="postconstraint_current_force",
    summary="Current external and internal body wrenches at fixed motion.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_postconstraint_current_force', ('cinert', 'cvel', 'cacc', 'cfrc_ext',
                  *_postconstraint_ext_sum.BINDING.reads), ('cfrc_ext', 'cfrc_int'))


def emit(cx, model, cinert, cvel, cacc, cfrc_ext, contact, equality, tendon, user):
    """Borrow the inputs (including the unused old cfrc_ext); return two caller-owned tiles."""
    current = _postconstraint_ext_sum.emit(cx, contact, equality, tendon, user)
    net = _post_body_net_force.emit(cx, cinert, cvel, cacc, current)
    internal = _postconstraint_force_scan.emit(cx, model, net)
    cx.release(net)
    return current, internal


def _build(model, group):
    cx = _conv.Context(group)
    inputs = [cx.temp(model.nbody, 10 if name == 'cinert' else 6) for name in BINDING.reads]
    external, internal = (tile.slot for tile in emit(cx, model, *inputs))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + 2

    @nki.jit
    def kernel(cinert, cvel, cacc, cfrc_ext, contact, equality, tendon, user):
        sources = (cinert, cvel, cacc, cfrc_ext, contact, equality, tendon, user)
        tiles = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index in range(len(sources)):
            nisa.dma_copy(dst=tiles[index], src=sources[index])
        _conv.execute_ops(tiles, ops)
        ext = nl.ndarray(shapes[external], nl.float32, buffer=nl.shared_hbm)
        internal_force = nl.ndarray(shapes[internal], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=ext, src=tiles[external])
        nisa.dma_copy(dst=internal_force, src=tiles[internal])
        return ext, internal_force

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)])


def build(model, G=1):
    return model.cache((__name__, G), lambda: _build(model, G))
