"""Resident tendon/user wrench subtraction and reverse internal-force scan."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.postconstraint import post_body_net_force as _post_body_net_force, tendon_user_body_wrench as _tendon_user_body_wrench
from neuron_sim.solver.postconstraint.postconstraint_force_scan import kernel as _postconstraint_force_scan
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="leaf_tendon_user_internal",
    summary="Internal body wrenches with tendon and user-applied loads as the external sources.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_leaf_tendon_user_internal', ('cinert', 'cvel', 'cacc', *_tendon_user_body_wrench.BINDING.reads),
                  ('cfrc_int',))


def emit(cx, model, cinert, cvel, cacc, subtree_com, xfrc_applied, xipos, ten_wrapadr, ten_wrapnum,
         wrap_obj, wrap_xpos, ten_frc):
    external = _tendon_user_body_wrench.emit(cx, model, subtree_com, xfrc_applied, xipos, ten_wrapadr,
                                             ten_wrapnum, wrap_obj, wrap_xpos, ten_frc)
    net = _post_body_net_force.emit(cx, cinert, cvel, cacc, external)
    cx.release(external)
    internal = _postconstraint_force_scan.emit(cx, model, net)
    cx.release(net)
    return internal


def build(model, G=1):
    cx = _conv.Context(G)
    sizes = [(model.nbody, width) for width in (10, 6, 6, 3, 6, 3)]
    tendons, points = len(model.tendon_type), 2 * len(model.wrap_type)
    if tendons:
        sizes.extend(((tendons, 1), (tendons, 1), (points, 1), (points, 3), (tendons, 1)))
    ports = len(sizes)
    reads = BINDING.reads[:ports]
    integers = {'ten_wrapadr', 'ten_wrapnum', 'wrap_obj'}
    inputs = [cx.temp(*size, nl.int32 if name in integers else nl.float32)
              for name, size in zip(reads, sizes, strict=True)]
    dst = emit(cx, model, *(inputs + [None] * (len(BINDING.reads) - ports))).slot
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += ports + 1

    @nki.jit
    def kernel(cinert, cvel, cacc, subtree_com, xfrc_applied, xipos, ten_wrapadr=None, ten_wrapnum=None,
               wrap_obj=None, wrap_xpos=None, ten_frc=None):
        sources = (cinert, cvel, cacc, subtree_com, xfrc_applied, xipos, ten_wrapadr, ten_wrapnum,
                   wrap_obj, wrap_xpos, ten_frc)
        tiles = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(ports):
            nisa.dma_copy(dst=tiles[index], src=sources[index])
        _conv.execute_ops(tiles, ops)
        output = nl.ndarray(shapes[dst], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=tiles[dst])
        return output

    return _conv.Kernel(BINDING.segment, reads, BINDING.writes, G, cx.instructions, cx.peak, kernel, shapes[:ports],
                        tuple(np.int32 if name in integers else np.float32 for name in reads))
