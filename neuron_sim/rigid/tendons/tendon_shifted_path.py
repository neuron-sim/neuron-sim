# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Changes: fuse stores and gather.
"""Reconstruct the second tendon's current path from two segmented updates."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.rigid.tendons.tendon_path_slice import kernel as _tendon_path_slice
from neuron_sim.rigid.tendons import tendon_path_store as _tendon_path_store
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="tendon_shifted_path",
    summary="Reconstruct the second tendon's current path from two segmented path updates.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

_FRAME = ('ten_wrapadr', 'ten_wrapnum', 'path_obj', 'path_xpos')
BINDING = Binding('_tendon_shifted_path', tuple('prev_' + name for name in _FRAME) + _FRAME,
                  ('valid', 'obj', 'xpos'))


def emit(cx, previous, current, points):
    """Borrow two sets of segment tiles; return the owned second-tendon slice."""
    tables = (cx.temp(points, 1, nl.int32), cx.temp(points, 3))
    for tile in tables:
        cx.issue('fill', tile, tile, 0)
    for frame in (previous, current):
        _tendon_path_store.emit(cx, *frame, *tables)
    result = _tendon_path_slice.emit(cx, current[0], current[1], *tables, tendon=1)
    for tile in tables:
        cx.release(tile)
    return result


def build(model, G=1, *, capacity=None):
    tendons, points = len(model.tendon_type), 2 * len(model.wrap_type)
    if tendons < 2:
        raise ValueError('second tendon is missing')
    rows = tendons * (points if capacity is None else capacity)
    cx = _conv.Context(G)

    def frame():
        return (cx.temp(tendons, 1, nl.int32), cx.temp(tendons, 1, nl.int32),
                cx.temp(rows, 1, nl.int32), cx.temp(rows, 3))

    previous, current = frame(), frame()
    targets = tuple(tile.slot for tile in emit(cx, previous, current, points))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    count = len(BINDING.reads)
    cx.instructions['DMA'] += count + len(targets)

    @nki.jit
    def kernel(prev_ten_wrapadr, prev_ten_wrapnum, prev_path_obj, prev_path_xpos,
               ten_wrapadr, ten_wrapnum, path_obj, path_xpos):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, field in enumerate((prev_ten_wrapadr, prev_ten_wrapnum, prev_path_obj, prev_path_xpos,
                                       ten_wrapadr, ten_wrapnum, path_obj, path_xpos)):
            nisa.dma_copy(dst=slots[index], src=field)
        _tendon_path_store.execute_ops(slots, ops)
        outputs = []
        for index in targets:
            out = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            outputs.append(out)
        return tuple(outputs)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:count], ((np.int32,) * 3 + (np.float32,)) * 2)
