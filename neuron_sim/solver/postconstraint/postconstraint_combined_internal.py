# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
"""Resident contact/equality debit followed by the reverse body-force scan."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.postconstraint import post_body_net_force as _post_body_net_force, postconstraint_contact_equality as _postconstraint_contact_equality
from neuron_sim.solver.postconstraint.postconstraint_force_scan import kernel as _postconstraint_force_scan
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="postconstraint_combined_internal",
    summary="Internal body wrenches from contact and equality loads followed by the reverse body-force scan.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_postconstraint_combined_internal',
                  (*_postconstraint_contact_equality.BINDING.reads, 'cinert', 'cvel', 'cacc'), ('cfrc_int',))


def emit(cx, model, local_force, contact_frame, contact_pos, contact_geom, contact_cand, efc_active,
         subtree_com, efc_force, xpos, xquat, cinert, cvel, cacc):
    """Borrow all input tiles; transfer only the completed internal wrench to the caller."""
    external = _postconstraint_contact_equality.emit(cx, model, local_force, contact_frame, contact_pos,
                                                     contact_geom, contact_cand, efc_active, subtree_com,
                                                     efc_force, xpos, xquat)
    net = _post_body_net_force.emit(cx, cinert, cvel, cacc, external)
    cx.release(external)
    internal = _postconstraint_force_scan.emit(cx, model, net)
    cx.release(net)
    return internal


def build(model, G=1):
    layout = make_constraint_layout(model)
    slots, bodies, rows = len(layout.contact_efc_address), model.nbody, layout.nefc_max
    contact = any(address >= 0 for address in layout.contact_efc_address)
    equality = any(family.name in ('equality_connect', 'equality_weld') and family.rows.stop > family.rows.start
                   for family in layout.families)
    sizes = [(slots, width) for width in (6, 9, 3, 2, 1)] + [(rows, 1), (bodies, 3), (rows, 1)] + [
        (bodies, width) for width in (3, 4, 10, 6, 6)]
    integer = {'contact_geom', 'contact_cand', 'efc_active'}
    needed = [contact] * 6 + [True] + [equality] * 3 + [True] * 3
    cx = _conv.Context(G)
    inputs = {name: cx.temp(*size, nl.int32 if name in integer else nl.float32)
              for name, size, used in zip(BINDING.reads, sizes, needed, strict=True) if used}
    dst = emit(cx, model, *(inputs.get(name) for name in BINDING.reads)).slot
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    ports = len(inputs)
    cx.instructions['DMA'] += ports + 1

    @nki.jit
    def kernel(first, second, third, fourth, fifth=None, sixth=None, seventh=None, eighth=None,
               ninth=None, tenth=None, eleventh=None, twelfth=None, thirteenth=None):
        sources = (first, second, third, fourth, fifth, sixth, seventh, eighth, ninth, tenth, eleventh,
                   twelfth, thirteenth)
        tiles = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(ports):
            nisa.dma_copy(dst=tiles[index], src=sources[index])
        _conv.execute_ops(tiles, ops)
        output = nl.ndarray(shapes[dst], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=tiles[dst])
        return output

    return _conv.Kernel(BINDING.segment, tuple(inputs), BINDING.writes, G, cx.instructions, cx.peak, kernel,
                        shapes[:ports], tuple(np.int32 if name in integer else np.float32 for name in inputs))
