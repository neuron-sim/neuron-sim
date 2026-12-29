"""Standalone NKI nearest-neighbour RGB sampling for the reference texture layout."""

from dataclasses import dataclass
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('texture_sample', ('textures', 'texid', 'uv', 'valid'), ('rgb', 'sampled'))
_Data = make_data_class(BINDING.reads + BINDING.writes)


@dataclass(frozen=True)
class TextureSpec:
    layout: tuple
    samples: int


def bind(textures, texid, uv, valid):
    """Return static layout and runtime fields, preserving camera and pixel axes."""
    if texid.ndim < 1 or valid.shape != texid.shape or uv.shape != (*texid.shape, 2):
        raise ValueError('expected matching sample shapes and a final UV pair')
    if texid.dtype.kind not in 'iu' or valid.dtype != np.bool_ or uv.dtype != np.float32:
        raise TypeError('expected integer IDs, boolean validity and float32 UV')
    layout, pixels = [], []
    for texture in textures:
        if texture.ndim != 3 or texture.shape[2] != 3 or not texture.size:
            raise ValueError('expected nonempty (H,W,3) textures')
        if texture.dtype != np.uint8 and texture.dtype.kind != 'f':
            raise TypeError('expected uint8 or floating RGB')
        layout.append((*texture.shape[:2], texture.dtype == np.uint8))
        pixels.append(texture.reshape(-1))
    packed = np.concatenate(pixels, dtype=np.float32) if pixels else np.zeros(1, np.float32)
    nenv = texid.shape[0]
    if texid.dtype.itemsize > 4 or texid.dtype == np.uint32:
        texid = texid.clip(0 if texid.dtype.kind == 'u' else -2147483648, 2147483647)
    data = _Data(nenv, np.float32, np.broadcast_to(packed, (nenv, packed.size)), texid, uv, valid,
                 np.empty((*texid.shape, 3), np.float32), np.empty(texid.shape, bool))
    return TextureSpec(tuple(layout), prod(texid.shape[1:])), data


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, left, right = instruction
        dst = _conv._view(slots, dest)
        src = _conv._view(slots, left)
        if kind == 'finite':
            nisa.activation(dst=dst, op=nl.is_finite, data=src)
        elif kind == 'clamp':
            nisa.tensor_scalar(dst=dst, data=src, op0=nl.maximum, operand0=0., op1=nl.minimum, operand1=right,
                               engine=nisa.vector_engine)
        elif kind == 'equal':
            nisa.tensor_scalar(dst=dst, data=src, op0=nl.equal, operand0=right, engine=nisa.vector_engine)
        elif kind == 'lookup':
            indices = _conv._view(slots, right)
            for group in range(dst.shape[1]):
                nisa.nc_n_gather(dst=dst[:, group, :, :], data=src[:, group, 0, :],
                                 indices=indices[:, group, :, :])
        else:
            _conv.execute_ops(slots, (instruction,))


def emit(cx, model, lut):
    """Emit a packed RGB address per sample, then gather all channels together."""
    fields = cx.fields
    rgb, sampled = fields['rgb'], fields['sampled']
    cx.issue('fill', sampled, sampled, 0.)
    cx.issue('fill', rgb, rgb, 0.)
    if not model.layout:
        return

    def custom(kind, dst, src, arg=None):
        cx.ops.append((kind, dst.ref(), src.ref(), arg))
        engine = {'finite': 'Scalar', 'lookup': 'GpSimd'}.get(kind, 'Vector')
        cx.instructions[engine] += cx.G if kind == 'lookup' else 1

    count = model.samples
    finite = cx.temp(count, 2)
    custom('finite', finite, fields['uv'])
    ok = cx.temp(count, 1)
    cx.issue('min_cols', ok, finite)
    cx.issue('mul', ok, ok, fields['valid'])
    coords = cx.select(finite, fields['uv'], 0.)
    custom('clamp', coords, coords, 1.)
    cx.release(finite)

    def axis(component, size):
        scaled = cx.binary('scale', coords.cols(component), float(size))
        custom('clamp', scaled, scaled, float(size - 1))
        rounded = cx.temp(count, 1, nl.int32)
        cx.issue('copy', rounded, scaled)
        over = cx.binary('greater', rounded, scaled)
        cx.issue('sub', scaled, rounded, over)
        cx.release(rounded)
        cx.release(over)
        return scaled

    address = cx.temp(count, 1)
    cx.issue('fill', address, address, 0.)
    if lut is not None:
        byte_mask = cx.temp(count, 1)
        cx.issue('fill', byte_mask, byte_mask, 0.)
    offset = 0
    for index, (height, width, byte) in enumerate(model.layout):
        col, row = axis(0, width), axis(1, height)
        cx.issue('scale', row, row, float(width))
        cx.issue('add', row, row, col)
        cx.issue('scale', row, row, 3.)
        cx.issue('offset', row, row, float(offset))
        custom('equal', col, fields['texid'], index)
        cx.issue('mul', col, col, ok)
        cx.issue('copy_if', address, row, col)
        cx.issue('add', sampled, sampled, col)
        if byte:
            cx.issue('add', byte_mask, byte_mask, col)
        cx.release(col)
        cx.release(row)
        offset += height * width * 3
    cx.release(coords)
    cx.release(ok)
    indices = cx.temp(count, 3, nl.uint32)
    for channel in range(3):
        cx.issue('offset', indices.cols(channel), address, float(channel))
    cx.release(address)
    colors = cx.temp(count, 3)
    custom('lookup', colors, fields['textures'], indices.ref())
    if lut is not None:
        codes = cx.temp(count, 3)
        cx.issue('fill', codes, codes, 0.)
        for channel in range(3):
            cx.issue('copy_if', codes.cols(channel), colors.cols(channel), byte_mask)
        cx.issue('copy', indices, codes)
        custom('lookup', codes, lut, indices.ref())
        for channel in range(3):
            cx.issue('copy_if', colors.cols(channel), codes.cols(channel), byte_mask)
        cx.release(codes)
        cx.release(byte_mask)
    for channel in range(3):
        cx.issue('copy_if', rgb.cols(channel), colors.cols(channel), sampled)
    cx.release(indices)
    cx.release(colors)


def build(m: TextureSpec, G=1) -> _conv.Kernel:
    if m.samples < 1:
        raise ValueError('a physical tile requires at least one sample')
    cx = _conv.Context(G)
    size = sum(height * width * 3 for height, width, _ in m.layout)
    cx.fields['textures'] = cx.temp(1, max(size, 1))
    for name, width, dtype in (('texid', 1, nl.int32), ('uv', 2, nl.float32), ('valid', 1, nl.int32),
                               ('rgb', 3, nl.float32), ('sampled', 1, nl.int32)):
        cx.fields[name] = cx.temp(m.samples, width, dtype)
    has_bytes = any(byte for _, _, byte in m.layout)
    lut = cx.temp(1, 256) if has_bytes else None
    emit(cx, m, lut)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = 6 + int(has_bytes)
    if has_bytes:
        values = np.asarray([code / 255 for code in range(256)], np.float32)
        table = np.broadcast_to(values, shapes[6]).copy()

    @nki.jit
    def kernel(textures, texid, uv, valid):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        nisa.dma_copy(dst=slots[0], src=textures)
        nisa.dma_copy(dst=slots[1], src=texid)
        nisa.dma_copy(dst=slots[2], src=uv)
        nisa.dma_copy(dst=slots[3], src=valid)
        if has_bytes:
            nisa.dma_copy(dst=slots[6], src=_conv.shared_constant(table))
        _execute(slots, ops)
        rgb = nl.ndarray(shapes[4], nl.float32, buffer=nl.shared_hbm)
        sampled = nl.ndarray(shapes[5], nl.int32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=rgb, src=slots[4])
        nisa.dma_copy(dst=sampled, src=slots[5])
        return rgb, sampled

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:4], (np.float32, np.int32, np.float32, np.int32))


def sample_texture(textures, texid, uv, valid):
    model, data = bind(textures, texid, uv, valid)
    if texid.size:
        data = build(model).simulate(data)
    return data.rgb, data.sampled
