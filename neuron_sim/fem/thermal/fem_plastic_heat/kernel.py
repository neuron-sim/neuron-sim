"""Step-integrated tetrahedral plastic heating on a static reference mesh."""

from dataclasses import dataclass
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime.conv import Context, Kernel, execute_ops
from neuron_sim.primitives.vector_math.kernel import _release
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding


class FemPlasticHeat(NamedTuple):
    invalid_tets: np.ndarray
    plastic_work: np.ndarray
    element_heat: np.ndarray
    unconverted_work: np.ndarray
    nodal_capacity: np.ndarray
    nodal_heat: np.ndarray
    fixed_heat: np.ndarray
    temperature_increment: np.ndarray
    temperature: np.ndarray


BINDING = Binding('fem_plastic_heat', (
    'previous_equivalent_plastic_strain', 'equivalent_plastic_strain', 'yield_stress', 'hardening',
    'heat_fraction', 'heat_capacity', 'temperature', 'valid', 'fixed',
), FemPlasticHeat._fields[1:])


def emit(cx, inputs, volume, nodes):
    """Borrow runtime fields and positive reference volumes, return the eight dynamic fields."""
    old, new, strength, slope, fraction, capacity, temperature, valid, fixed = inputs
    masked_volume = cx.select(valid, volume, 0.)
    zero = cx.binary('fill', volume, 0.)
    active = cx.binary('greater', masked_volume, zero)
    _release(cx, masked_volume, zero)
    old, new, strength, slope, fraction, capacity = [
        cx.select(active, field, 0.) for field in (old, new, strength, slope, fraction, capacity)
    ]
    cx.release(active)
    change = cx.binary('sub', new, old)
    cx.issue('add', old, old, new)
    cx.issue('mul', slope, slope, old)
    cx.issue('scale', slope, slope, 0.5)
    cx.issue('add', strength, strength, slope)
    cx.issue('mul', strength, strength, volume)
    work = cx.binary('mul', strength, change)
    _release(cx, old, new, slope, strength, change)
    heat = cx.binary('mul', fraction, work)
    cx.release(fraction)
    remaining = cx.binary('sub', work, heat)

    shares = cx.temp(volume.shape[0], 2)
    cx.issue('mul', shares.cols(0), capacity, volume)
    cx.release(capacity)
    cx.issue('copy', shares.cols(1), heat)
    cx.issue('scale', shares, shares, 0.25)
    totals = cx.temp(temperature.shape[0], 2)
    cx.issue('fill', totals, totals, 0.)
    for element, corners in nodes:
        for node in corners:
            target = totals.rows(node, 1)
            cx.issue('add', target, target, shares.rows(element, 1))
    cx.release(shares)
    mass, energy = (cx.binary('copy', totals.cols(index)) for index in range(2))
    cx.release(totals)
    removed = cx.binary('neg', energy)
    fixed_heat = cx.select(fixed, removed, 0.)
    cx.release(removed)
    zero = cx.binary('fill', mass, 0.)
    free = cx.binary('greater', mass, zero)
    positive = cx.binary('greater', energy, zero)
    cx.issue('mul', free, free, positive)
    cx.issue('copy_if', free, zero, fixed)
    _release(cx, positive, zero)
    inverse = emit_recip_or(cx, mass, free, 0.)
    increment = cx.binary('mul', energy, inverse)
    cx.release(inverse)
    candidate = cx.binary('add', temperature, increment)
    updated = cx.select(free, candidate, temperature)
    _release(cx, candidate, free)
    return work, heat, remaining, mass, energy, fixed_heat, increment, updated


@dataclass(kw_only=True)
class HeatKernel(Kernel):
    invalid_tets: np.ndarray

    def run(self, previous_equivalent_plastic_strain, equivalent_plastic_strain, yield_stress, hardening,
            heat_fraction, heat_capacity, temperature, *, valid=True, fixed=False):
        histories = previous_equivalent_plastic_strain, equivalent_plastic_strain
        shape = (len(temperature), len(self.invalid_tets))
        if temperature.shape != (shape[0], self.shapes[6][2]) or any(field.shape != shape for field in histories):
            raise ValueError('expected histories (env, tet) and temperature (env, node)')
        if any(field.dtype != np.float32 for field in (*histories, temperature)):
            raise TypeError('expected float32 histories and temperature')
        valid = np.broadcast_to(valid, shape)
        fixed = np.broadcast_to(fixed, temperature.shape)
        if valid.dtype != np.bool_ or fixed.dtype != np.bool_:
            raise TypeError('expected boolean masks')
        materials = [np.broadcast_to(np.asarray(value, np.float32), shape)
                     for value in (yield_stress, hardening, heat_fraction, heat_capacity)]
        active = valid & ~self.invalid_tets
        old, new, strength, slope, fraction, capacity = [field[active] for field in (*histories, *materials)]
        if not all(np.isfinite(field).all() for field in (old, new, strength, slope, fraction, capacity, temperature)):
            raise ValueError('expected finite active inputs')
        if (old < 0).any() or (new < old).any() or (strength < 0).any() or (slope < 0).any():
            raise ValueError('invalid history or hardening law')
        if (fraction < 0).any() or (fraction > 1).any() or (capacity <= 0).any():
            raise ValueError('invalid heat fraction or capacity')
        fields = (*histories, *materials, temperature, valid, fixed)
        data = SimpleNamespace(nenv=shape[0], **dict(zip(self.reads, fields, strict=True)))
        outputs = [np.empty(size, np.float32) for size in (shape,) * 3 + (temperature.shape,) * 5]
        width = 128 * self.G
        for batch, args in enumerate(self.batches(data)):
            for target, result in zip(outputs, self.simulate_batch(*args), strict=True):
                chunk = target[batch * width:(batch + 1) * width]
                chunk[:] = result.reshape(width, target.shape[1])[:len(chunk)]
        return FemPlasticHeat(self.invalid_tets.copy(), *outputs)


def build(reference, tets, G=1):
    if reference.ndim != 2 or reference.shape[1] != 3 or reference.dtype != np.float32:
        raise TypeError('expected float32 reference (node, 3)')
    if tets.ndim != 2 or tets.shape[1] != 4 or tets.dtype.kind not in 'iu':
        raise ValueError('expected integer tetrahedra (tet, 4)')
    if (tets < 0).any() or (tets >= len(reference)).any():
        raise IndexError('tetrahedron node index out of bounds')
    volume = np.zeros(len(tets), np.float32)
    connectivity = []
    for index, corners in enumerate(tets.tolist()):
        if len(set(corners)) != 4:
            continue
        nodes = sorted(corners)
        base, first, second, third = reference[nodes]
        edge, left, right = first - base, second - base, third - base
        signed = sum(edge[axis] * (left[head] * right[tail] - left[tail] * right[head])
                     for axis, head, tail in ((0, 1, 2), (1, 2, 0), (2, 0, 1)))
        volume[index] = abs(signed) / 6
        if volume[index] > 0:
            connectivity.append((index, nodes))
    if not np.isfinite(volume).all():
        raise ValueError('expected finite reference volumes')
    cx = Context(G)
    inputs = [cx.temp(len(tets), 1) for _ in range(6)]
    inputs.extend((cx.temp(len(reference), 1), cx.temp(len(tets), 1, nl.int32), cx.temp(len(reference), 1, nl.int32)))
    geometry = cx.temp(len(tets), 1)
    constants = np.broadcast_to(volume[:, None], cx.shapes[geometry.slot]).copy()
    outputs = tuple(tile.slot for tile in emit(cx, inputs, geometry, connectivity))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + 1 + len(outputs)

    @nki.jit
    def kernel(old, new, strength, slope, fraction, capacity, temperature, valid, fixed):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        fields = (old, new, strength, slope, fraction, capacity, temperature, valid, fixed,
                  _conv.shared_constant(constants))
        for index, field in enumerate(fields):
            nisa.dma_copy(dst=slots[index], src=field)
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return HeatKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                      kernel, shapes[:len(inputs)], (np.float32,) * 7 + (np.int32,) * 2, invalid_tets=volume == 0)


def fem_plastic_heat(reference, tets, previous_equivalent_plastic_strain, equivalent_plastic_strain,
                     yield_stress, hardening, heat_fraction, heat_capacity, temperature, *,
                     valid=True, fixed=False, G=1):
    return build(reference, tets, G).run(previous_equivalent_plastic_strain, equivalent_plastic_strain,
                                         yield_stress, hardening, heat_fraction, heat_capacity, temperature,
                                         valid=valid, fixed=fixed)
