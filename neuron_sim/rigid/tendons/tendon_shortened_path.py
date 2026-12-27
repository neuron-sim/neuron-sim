# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
# Changes: resident path masks. batched addTendon/addExternal.
"""Fuse the path slice's current intervals with the tendon path wrench in one SBUF context."""

from dataclasses import replace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.postconstraint import post_tendon_path_force as _post_tendon_path_force
from neuron_sim.rigid.tendons.tendon_path_slice import kernel as _tendon_path_slice
from neuron_sim.types import TendonType

OPERATOR = Operator(
    name="tendon_shortened_path",
    summary="Gather each active tendon path prefix and compute the tendon wrench in one SBUF context.",
    reference=(),
    kernel=("build", "BINDING", "execute_ops", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = replace(_post_tendon_path_force.BINDING, segment='_tendon_shortened_path')
execute_ops = _tendon_path_slice.execute_ops


def emit(cx, model, ten_wrapadr, ten_wrapnum, wrap_obj, wrap_xpos, ten_frc, subtree_com):
    """Borrow snapshot tiles, gather each active prefix and return an owned wrench tile."""
    spatial = [index for index, kind in enumerate(model.tendon_type) if kind != TendonType.FIXED]
    if not spatial:
        return _post_tendon_path_force.emit(cx, model, ten_wrapadr, ten_wrapnum, wrap_obj, wrap_xpos,
                                            ten_frc, subtree_com)
    starts = cx.temp(len(model.tendon_type), 1, nl.int32)
    objects = cx.temp(*wrap_obj.shape, nl.int32)
    points = cx.temp(*wrap_xpos.shape)
    for target in (starts, objects, points):
        cx.issue('fill', target, target, 0)
    for tendon in spatial:
        start = 2 * int(model.tendon_adr[tendon])
        capacity = 2 * int(model.tendon_num[tendon])
        valid, obj, xpos = _tendon_path_slice.emit(cx, ten_wrapadr, ten_wrapnum, wrap_obj, wrap_xpos, tendon)
        cx.issue('fill', starts.rows(tendon, 1), starts.rows(tendon, 1), start)
        cx.issue('copy', objects.rows(start, capacity), obj.rows(0, capacity))
        cx.issue('copy', points.rows(start, capacity), xpos.rows(0, capacity))
        for tile in (valid, obj, xpos):
            cx.release(tile)
    out = _post_tendon_path_force.emit(cx, model, starts, ten_wrapnum, objects, points, ten_frc, subtree_com)
    for tile in (starts, objects, points):
        cx.release(tile)
    return out


def build(model, G=1):
    """Bind only topology and layout; use this frame's six input ports on every launch."""
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')
    return model.cache((__name__, G), lambda: _build(model, G))


def _build(model, G):
    """Standalone tensor ports; no Data fields or segment registration required."""
    cx = _conv.Context(G)
    tendons = len(model.tendon_type)
    points = 2 * len(model.wrap_type)
    sizes = [(tendons, 1), (tendons, 1), (points, 1), (points, 3), (tendons, 1), (model.nbody, 3)]
    indices = [index for index, (rows, _) in enumerate(sizes) if rows]
    fields = [cx.temp(*sizes[index], nl.int32 if index < 3 else nl.float32) for index in indices]
    inputs = dict(zip(indices, fields, strict=True))
    output = emit(cx, model, *(inputs.get(index) for index in range(6))).slot
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    ports = len(fields)
    cx.instructions['DMA'] += ports + 1

    @nki.jit
    def kernel(ten_wrapadr, ten_wrapnum=None, wrap_obj=None, wrap_xpos=None, ten_frc=None, subtree_com=None):
        sources = (ten_wrapadr, ten_wrapnum, wrap_obj, wrap_xpos, ten_frc, subtree_com)
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(ports):
            nisa.dma_copy(dst=slots[index], src=sources[index])
        execute_ops(slots, ops)
        out = nl.ndarray(shapes[output], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=out, src=slots[output])
        return out

    return _conv.Kernel(BINDING.segment, tuple(BINDING.reads[index] for index in indices), BINDING.writes,
                        G, cx.instructions, cx.peak, kernel, shapes[:ports],
                        tuple(np.int32 if index < 3 else np.float32 for index in indices))
