"""Project dynamic cubemaps onto nine real harmonics and recover diffuse light."""

from dataclasses import dataclass, field
from math import atan2, pi, prod, sqrt

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.render.lighting import environment_lighting as lighting
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('environment_diffuse', ('cubemap', 'face_valid', 'env_xmat', 'normal', 'valid'),
                  ('coeff', 'irradiance', 'hit'))
_Data = make_data_class(BINDING.reads + BINDING.writes)
_SCALE = tuple(sqrt(factor / (4 * pi)) for factor in (1, 3, 3, 3, 15, 15, 1.25, 15, 3.75))
_BANDS = (pi, 2 * pi / 3, 2 * pi / 3, 2 * pi / 3, pi / 4, pi / 4, pi / 4, pi / 4, pi / 4)


@dataclass(frozen=True)
class DiffuseSpec:
    size: int
    samples: int
    _cache: dict = field(default_factory=dict, compare=False, repr=False)

    def cache(self, key, factory):
        if key not in self._cache:
            self._cache[key] = factory()
        return self._cache[key]


def bind(cubemap, face_valid, env_xmat, normal, valid):
    if not valid.ndim or normal.shape != (*valid.shape, 3):
        raise ValueError('expected valid (E,...) and normal (E,...,3)')
    nenv = len(valid)
    size = cubemap.shape[-2] if cubemap.ndim >= 2 else 0
    if not size:
        raise ValueError('expected nonempty square faces')
    if any(value.dtype != np.float32 for value in (cubemap, env_xmat, normal)):
        raise TypeError('expected float32 RGB, rotations and normals')
    if face_valid.dtype != bool or valid.dtype != bool:
        raise TypeError('expected boolean masks')

    def shared(value, shape):
        if value.shape not in (shape, (nenv, *shape)):
            raise ValueError(f'expected shared or per-environment {shape}')
        return np.broadcast_to(value, (nenv, *shape))

    data = _Data(nenv, np.float32, shared(cubemap, (6, size, size, 3)), shared(face_valid, (6,)),
                 shared(env_xmat, (3, 3)), normal, valid, np.empty((nenv, 9, 3), np.float32),
                 np.empty_like(normal), np.empty_like(valid))
    return DiffuseSpec(size, prod(valid.shape[1:])), data


def _weights(size):
    edges = [2 * index / size - 1 for index in range(size + 1)]
    corners = [[atan2(across * down, sqrt(1 + across**2 + down**2)) for across in edges] for down in edges]
    table = np.zeros((128, (6 * size**2 + 127) // 128, 9), np.float32)
    for row in range(size):
        top, bottom = corners[row:row + 2]
        down = (2 * row + 1) / size - 1
        for col in range(size):
            area = bottom[col + 1] - top[col + 1] - bottom[col] + top[col]
            across = (2 * col + 1) / size - 1
            pole = 1 / sqrt(1 + across**2 + down**2)
            right, lower = across * pole, down * pole
            faces = ((pole, -lower, -right), (-pole, -lower, right), (right, pole, lower),
                     (right, -pole, -lower), (right, -lower, pole), (-right, -lower, -pole))
            for face, (east, north, up) in enumerate(faces):
                basis = (1, east, north, up, east * north, north * up, 3 * up**2 - 1, east * up, east**2 - north**2)
                block, lane = divmod((face * size + row) * size + col, 128)
                table[lane, block] = [term * factor * area for term, factor in zip(basis, _SCALE, strict=True)]
    return table


def _execute(slots, ops):
    for instruction in ops:
        kind, dst, source, arg = instruction
        if kind == 'wide_mask':
            nisa.tensor_copy(dst=_conv._view(slots, dst), src=_conv._view(slots, source).broadcast(3, arg),
                             engine=nisa.vector_engine)
        elif kind == 'project':
            weights, scratch, pixels = arg
            groups = slots[source].shape[1]
            rgb = slots[source].reshape((128, groups, pixels, 3))
            for group in range(groups):
                for channel in range(3):
                    result = nl.ndarray((128, 9), nl.float32, buffer=nl.psum)
                    for block in range((pixels + 127) // 128):
                        start = block * 128
                        count = min(128, pixels - start)
                        transposed = nl.ndarray((count, 128), nl.float32, buffer=nl.psum)
                        nisa.nc_transpose(dst=transposed, data=rgb[:, group, start:start + count, channel])
                        fixed = slots[scratch][:count, group, 0, :]
                        nisa.tensor_copy(dst=fixed, src=transposed, engine=nisa.vector_engine)
                        nisa.nc_matmul(dst=result, stationary=fixed, moving=slots[weights][:count, 0, block, :],
                                       accumulate=block != 0)
                    nisa.tensor_copy(dst=slots[dst][:, group, :, channel], src=result, engine=nisa.vector_engine)
        else:
            lighting._execute(slots, (instruction,))


def _finite(cx, value):
    bits = cx.temp(*value.shape)
    lighting._issue(cx, 'finite', bits, value)
    mask = cx.temp(value.shape[0], 1)
    cx.issue('min_cols', mask, bits)
    cx.release(bits)
    return mask


def _project(cx, model, weights):
    fields = cx.fields
    cube = fields['cubemap']
    enabled = _finite(cx, cube)
    cx.issue('mul', enabled, enabled, fields['face_valid'])
    mask = cx.temp(*cube.shape)
    lighting._issue(cx, 'wide_mask', mask, enabled, cube.shape[1])
    rgb = cx.select(mask, cube, 0.)
    cx.release(mask)
    scratch = cx.temp(1, 128)
    cx.ops.append(('project', fields['coeff'].slot, rgb.slot, (weights.slot, scratch.slot, 6 * model.size**2)))
    cx.instructions['Tensor'] += 6 * cx.G * weights.shape[0]
    cx.instructions['Vector'] += 3 * cx.G * (weights.shape[0] + 1)
    _math._release(cx, scratch, rgb)
    if not model.samples:
        cx.release(enabled)
        return None
    count = cx.binary('copy', enabled.rows(0, 1))
    for face in range(1, 6):
        cx.issue('add', count, count, enabled.rows(face, 1))
    cx.issue('ge', count, count, 1.)
    cx.release(enabled)
    return count


def _local(cx, ready):
    fields = cx.fields
    normal, rotation = fields['normal'], fields['env_xmat']
    finite = _finite(cx, rotation)
    cx.issue('mul', ready, ready, finite)
    mask = cx.temp(1, 9)
    lighting._issue(cx, 'wide_mask', mask, finite, 9)
    safe = cx.select(mask, rotation, 0.)
    _math._release(cx, finite, mask)
    hit = _finite(cx, normal)
    cx.issue('mul', hit, hit, fields['valid'])
    cx.issue('mul_rows', hit, hit, ready)
    cx.release(ready)
    scaled = lighting._direction(cx, normal, hit)
    unit, length = emit_normalize3(cx, scaled)
    _math._release(cx, length, scaled)
    matrix = cx.temp(normal.shape[0], 9)
    lighting._issue(cx, 'expand', matrix, safe, normal.shape[0])
    cx.release(safe)
    local = _math.emit_mat_t_vec(cx, matrix, unit)
    _math._release(cx, unit, matrix)
    cx.issue('copy', fields['hit'], hit)
    return local, hit


def emit(cx, model, weights):
    ready = _project(cx, model, weights)
    if not model.samples:
        return
    local, hit = _local(cx, ready)
    east, north, up = (local.cols(axis) for axis in range(3))
    constant = cx.binary('fill', up, 1.)
    zonal = cx.binary('mul', up, up)
    cx.issue('scale', zonal, zonal, 3.)
    cx.issue('offset', zonal, zonal, -1.)
    difference = cx.binary('mul', east, east)
    square = cx.binary('mul', north, north)
    cx.issue('sub', difference, difference, square)
    cx.release(square)
    basis = (constant, east, north, up, cx.binary('mul', east, north), cx.binary('mul', north, up),
             zonal, cx.binary('mul', east, up), difference)
    total = cx.temp(model.samples, 3)
    term = cx.temp(model.samples, 3)
    for index, value in enumerate(basis):
        cx.issue('scale', value, value, _SCALE[index] * _BANDS[index])
        lighting._issue(cx, 'expand', term, cx.fields['coeff'].rows(index, 1), model.samples)
        lighting._issue(cx, 'weight', term, term, value)
        if index == 0:
            cx.issue('copy', total, term)
        else:
            cx.issue('add', total, total, term)
    _math._release(cx, term, local, constant, *basis[4:])
    output = cx.fields['irradiance']
    cx.issue('fill', output, output, 0.)
    for channel in range(3):
        cx.issue('copy_if', output.cols(channel), total.cols(channel), hit)
    _math._release(cx, total, hit)


def build(m: DiffuseSpec, G=1) -> _conv.Kernel:
    cx = _conv.Context(G)
    samples = m.samples
    layout = ((6, 3 * m.size**2), (6, 1), (1, 9), (samples, 3), (samples, 1), (9, 3), (samples, 3), (samples, 1))
    reads = BINDING.reads if samples else BINDING.reads[:2]
    writes = BINDING.writes if samples else BINDING.writes[:1]
    for name, shape in zip(BINDING.reads + BINDING.writes, layout, strict=True):
        if name not in reads + writes:
            continue
        dtype = nl.int32 if name in ('face_valid', 'valid', 'hit') else nl.float32
        cx.fields[name] = cx.temp(*shape, dtype)
    values = _weights(m.size)
    weights = cx.temp(values.shape[1], 9)
    emit(cx, m, weights)
    nread, nfields = len(reads), len(reads) + len(writes)
    cx.instructions['DMA'] = nfields + 1
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(cubemap, face_valid, env_xmat=None, normal=None, valid=None):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (cubemap, face_valid, env_xmat, normal, valid)
        for index in range(nread):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        nisa.dma_copy(dst=slots[nfields][:, 0, :, :], src=_conv.shared_constant(values))
        _execute(slots, ops)
        outputs = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm) for index in range(nread, nfields)]
        for index in range(nfields - nread):
            nisa.dma_copy(dst=outputs[index], src=slots[index + nread])
        if not samples:
            return outputs[0]
        return outputs[0], outputs[1], outputs[2]

    inputs = (np.float32, np.int32, np.float32, np.float32, np.int32)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:nread], inputs[:nread], reads, writes)


def environment_diffuse(cubemap, face_valid, env_xmat, normal, valid):
    model, data = bind(cubemap, face_valid, env_xmat, normal, valid)
    data = build(model).simulate(data)
    return data.coeff, data.irradiance, data.hit
