"""Regional tetrahedral volume penalty on resident float32 tiles."""

from dataclasses import dataclass
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime.conv import Context, Kernel, execute_ops, gather_static, scatter_add_static
from neuron_sim.primitives.vector_math.kernel import _release, emit_cross, emit_dot3
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding


class FemRegionPressure(NamedTuple):
    volume_ratio: np.ndarray
    reference_volume: np.ndarray
    strain: np.ndarray
    pressure: np.ndarray
    energy: np.ndarray
    element_force: np.ndarray
    nodal_force: np.ndarray


BINDING = Binding('fem_region_pressure', ('current', 'bulk', 'valid'), FemRegionPressure._fields)


def _zeros(cx, rows, width=1):
    tile = cx.temp(rows, width)
    cx.issue('fill', tile, tile, 0.)
    return tile


def _regions(cx, region, bulk, weight, ratio):
    volume = _zeros(cx, bulk.shape[0])
    scatter_add_static(cx, volume, region, weight)
    strain = _zeros(cx, bulk.shape[0])
    active = cx.binary('greater', volume, strain)
    inverse = emit_recip_or(cx, volume, active, 0., seed=lambda ctx, value: ctx.binary('recip_exact', value), steps=0)
    per_element = gather_static(cx, inverse, region)
    _release(cx, active, inverse)
    cx.issue('mul', per_element, per_element, weight)
    delta = cx.binary('offset', ratio, -1.)
    cx.issue('mul', per_element, per_element, delta)
    scatter_add_static(cx, strain, region, per_element)
    _release(cx, per_element, delta)
    pressure = cx.binary('mul', bulk, strain)
    cx.issue('neg', pressure, pressure)
    energy = cx.binary('scale', volume, -.5)
    cx.issue('mul', energy, energy, pressure)
    cx.issue('mul', energy, energy, strain)
    return volume, strain, pressure, energy


def emit(cx, current, bulk, valid, geometry, tets, region):
    """Gather masked vertices, reduce by region, then scatter local forces in element order."""
    vertices = []
    for indices in tets.T:
        source = gather_static(cx, current, indices)
        vertex = _zeros(cx, len(tets), 3)
        for axis in range(3):
            cx.issue('copy_if', vertex.cols(axis), source.cols(axis), valid)
        cx.release(source)
        vertices.append(vertex)
    base, first, second, third = vertices
    for edge in (first, second, third):
        cx.issue('sub', edge, edge, base)
    cx.release(base)
    normal = emit_cross(cx, second, third)
    signed = emit_dot3(cx, first, normal)
    cx.issue('mul', signed, signed, geometry.cols(0))
    ratio = cx.select(valid, signed, 0.)
    cx.release(signed)
    weight = cx.select(valid, geometry.cols(1), 0.)
    volume, strain, pressure, energy = _regions(cx, region, bulk, weight, ratio)
    cx.release(weight)
    scale = gather_static(cx, pressure, region)
    cx.issue('mul', scale, scale, geometry.cols(2))
    cofactors = normal, emit_cross(cx, third, first), emit_cross(cx, first, second)
    _release(cx, first, second, third)
    local = _zeros(cx, len(tets), 12)
    origin = local.cols(0, 3)
    for corner, cofactor in enumerate(cofactors, 1):
        force = local.cols(3 * corner, 3)
        for axis in range(3):
            component = cofactor.cols(axis)
            cx.issue('mul', component, scale, component)
            cx.issue('copy_if', force.cols(axis), component, valid)
        cx.issue('sub', origin, origin, force)
    _release(cx, scale, *cofactors)
    nodal = _zeros(cx, current.shape[0], 3)
    for row, nodes in enumerate(tets.tolist()):
        for corner, node in enumerate(nodes):
            target = nodal.rows(node, 1)
            cx.issue('add', target, target, local.rows(row, 1).cols(3 * corner, 3))
    return ratio, volume, strain, pressure, energy, local, nodal


@dataclass(kw_only=True)
class RegionKernel(Kernel):
    degenerate: np.ndarray

    def run(self, current, bulk, valid=True):
        if current.ndim != 3 or current.shape[1:] != self.shapes[0][2:]:
            raise ValueError('expected current (env, node, 3)')
        if current.dtype != np.float32 or bulk.dtype != np.float32:
            raise TypeError('expected float32 coordinates and bulk')
        regions = self.shapes[1][2]
        if bulk.shape != (regions,) or (bulk < 0).any() or not np.isfinite(bulk).all():
            raise ValueError('expected finite nonnegative bulk (region,)')
        count = len(current)
        valid = np.broadcast_to(valid, (count, len(self.degenerate)))
        if valid.dtype != np.bool_:
            raise TypeError('expected boolean validity')
        if valid[:, self.degenerate].any():
            raise ValueError('zero active reference volume')
        data = SimpleNamespace(nenv=count, current=current, valid=valid, bulk=np.broadcast_to(bulk, (count, regions)))
        outputs = FemRegionPressure(np.zeros(valid.shape, np.float32),
                                    *(np.zeros((count, regions), np.float32) for _ in range(4)),
                                    np.zeros((*valid.shape, 4, 3), np.float32), np.zeros_like(current))
        if not valid.size:
            return outputs
        width = 128 * self.G
        for batch, args in enumerate(self.batches(data)):
            for target, result in zip(outputs, self.simulate_batch(*args), strict=True):
                chunk = target[batch * width:(batch + 1) * width]
                chunk[:] = result.reshape(width, *target.shape[1:])[:len(chunk)]
        return outputs


def build(reference, tets, region, nregion, G=1):
    """Specialize only to reference geometry, connectivity and region count."""
    if reference.ndim != 2 or reference.shape[1] != 3:
        raise ValueError('expected reference (node, 3)')
    if reference.dtype != np.float32:
        raise TypeError('expected float32 reference')
    if tets.ndim != 2 or tets.shape[1] != 4 or tets.dtype.kind not in 'iu':
        raise ValueError('expected integer tetrahedron indices (tet, 4)')
    if (tets < 0).any() or (tets >= len(reference)).any():
        raise IndexError('tetrahedron node index out of bounds')
    if region.shape != (len(tets),) or region.dtype.kind not in 'iu':
        raise ValueError('expected integer region indices (tet,)')
    if (region < 0).any() or (region >= nregion).any():
        raise IndexError('region index out of bounds')
    base, first, second, third = reference[tets.T]
    first, second, third = first - base, second - base, third - base
    det = sum(first[:, axis] * (second[:, head] * third[:, tail] - second[:, tail] * third[:, head])
              for axis, head, tail in ((0, 1, 2), (1, 2, 0), (2, 0, 1)))
    if not np.isfinite(det).all():
        raise ValueError('non-finite reference volume')
    weight = abs(det) / 6
    inverse = np.zeros_like(det)
    inverse[weight != 0] = 1. / det[weight != 0]
    orientation = (det > 0).astype(np.float32) - (det < 0).astype(np.float32)
    values = np.stack((inverse, weight, orientation / 6), axis=1)
    cx = Context(G)
    current = cx.temp(len(reference), 3)
    bulk = cx.temp(nregion, 1)
    valid = cx.temp(len(tets), 1, nl.int32)
    geometry = cx.temp(len(tets), 3)
    constants = np.broadcast_to(values, cx.shapes[geometry.slot]).copy()
    outputs = tuple(tile.slot for tile in emit(cx, current, bulk, valid, geometry, tets, region))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = 4 + len(outputs)

    @nki.jit
    def kernel(current, bulk, valid):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        nisa.dma_copy(dst=slots[0], src=current)
        nisa.dma_copy(dst=slots[1], src=bulk)
        nisa.dma_copy(dst=slots[2], src=valid)
        nisa.dma_copy(dst=slots[3], src=_conv.shared_constant(constants))
        execute_ops(slots, ops)
        results = [nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm) for index in outputs]
        for index in range(len(outputs)):
            nisa.dma_copy(dst=results[index], src=slots[outputs[index]])
        return tuple(results)

    return RegionKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:3], (np.float32, np.float32, np.int32), degenerate=weight == 0)


def assemble(reference, tets, current, region, bulk, valid=True, *, G=1):
    return build(reference, tets, region, len(bulk), G).run(current, bulk, valid)
