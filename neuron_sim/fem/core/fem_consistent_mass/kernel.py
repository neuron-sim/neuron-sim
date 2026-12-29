"""Consistent tetrahedral mass actions on a static reference mesh."""

from collections import namedtuple
from dataclasses import dataclass
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime.conv import (
    CAPACITY,
    CapacityError,
    Context,
    Kernel,
    execute_ops,
    gather_static,
    scatter_add_static,
)
from neuron_sim.primitives.vector_math.kernel import _join, _release, _scale, emit_dot3
from neuron_sim.types import Binding

FemConsistentMass = namedtuple('FemConsistentMass',
                               'volume element_mass valid momentum inertia kinetic_energy fixed_valid')
BINDING = Binding('fem_consistent_mass', ('density', 'velocity', 'acceleration', 'valid', 'fixed'),
                  FemConsistentMass._fields[1:])


def _apply(cx, corners, field, active, quarter, energy=None):
    assembled = cx.binary('fill', field, 0.)
    local = []
    for indices in corners:
        values = gather_static(cx, field, indices)
        local.append(cx.select(active, values, 0.))
        cx.release(values)
    total = cx.binary('add', local[0], local[1])
    for values in local[2:]:
        cx.issue('add', total, total, values)
    for indices, values in zip(corners, local, strict=True):
        row = cx.binary('add', total, values)
        cx.issue('scale', row, row, .2)
        action = _scale(cx, quarter, row)
        if energy is not None:
            work = emit_dot3(cx, values, action)
            cx.issue('add', energy, energy, work)
            cx.release(work)
        scatter_add_static(cx, assembled, indices, action)
        _release(cx, values, row, action)
    cx.release(total)
    return assembled


def emit(cx, tets, volume, density, velocity, acceleration, valid, fixed):
    """Borrow reference and input tiles; return six environment-dependent outputs."""
    zero = cx.binary('fill', volume, 0.)
    geometric = cx.binary('greater', volume, zero)
    enabled = cx.temp(*valid.shape, nl.int32)
    cx.issue('fill', enabled, enabled, 0)
    cx.issue('copy_if', enabled, valid, geometric)
    cx.release(geometric)
    mass = cx.select(enabled, density, 0.)
    cx.issue('mul', mass, mass, volume)
    positive = cx.binary('greater', mass, zero)
    cx.release(zero)
    corners = tets.T.tolist()
    count = cx.temp(fixed.shape[0], 1)
    cx.issue('fill', count, count, 0.)
    for indices in corners:
        scatter_add_static(cx, count, indices, positive)
    fixed_valid = cx.temp(*fixed.shape, nl.int32)
    cx.issue('fill', fixed_valid, fixed_valid, 0)
    for axis in range(3):
        cx.issue('copy_if', fixed_valid.cols(axis), fixed.cols(axis), count)
    cx.release(count)
    active = _join(cx, positive, positive, positive)
    cx.release(positive)
    quarter = cx.binary('scale', mass, .25)
    energy = cx.binary('fill', mass, 0.)
    momentum = _apply(cx, corners, velocity, active, quarter, energy)
    cx.issue('scale', energy, energy, .5)
    inertia = _apply(cx, corners, acceleration, active, quarter)
    _release(cx, active, quarter)
    return mass, enabled, momentum, inertia, energy, fixed_valid


@dataclass(kw_only=True)
class MassKernel(Kernel):
    volume: np.ndarray

    def run(self, density, velocity, acceleration, valid=True, fixed=False):
        if velocity.shape[1:] != self.shapes[1][2:] or acceleration.shape != velocity.shape:
            raise ValueError('expected matching velocity and acceleration (env, node, 3)')
        if velocity.dtype != np.float32 or acceleration.dtype != np.float32:
            raise TypeError('expected float32 fields')
        shape = (len(velocity), len(self.volume))
        valid = np.broadcast_to(valid, shape)
        fixed = np.broadcast_to(fixed, velocity.shape)
        if valid.dtype != np.bool_ or fixed.dtype != np.bool_:
            raise TypeError('expected boolean masks')
        density = np.broadcast_to(np.asarray(density, np.float32), shape)
        if (valid & (self.volume > 0) & ((density < 0) | ~np.isfinite(density))).any():
            raise ValueError('expected finite nonnegative active density')
        data = SimpleNamespace(nenv=len(velocity), density=density, velocity=velocity, acceleration=acceleration,
                               valid=valid, fixed=fixed)
        outputs = FemConsistentMass(self.volume.copy(), np.empty_like(density), np.empty_like(valid),
                                    np.zeros_like(velocity), np.zeros_like(velocity), np.empty_like(density),
                                    np.zeros_like(fixed))
        if density.size:
            width = 128 * self.G
            for batch, args in enumerate(self.batches(data)):
                for target, result in zip(outputs[1:], self.simulate_batch(*args), strict=True):
                    chunk = target[batch * width:(batch + 1) * width]
                    chunk[:] = result.reshape(width, *target.shape[1:])[:len(chunk)]
        return outputs


def build(reference, tets, G=1):
    """Specialize connectivity and unsigned rest volumes, never density or state."""
    if reference.ndim != 2 or reference.shape[1] != 3:
        raise ValueError('expected reference (node, 3)')
    if reference.dtype != np.float32:
        raise TypeError('expected float32 coordinates')
    if tets.ndim != 2 or tets.shape[1] != 4 or tets.dtype.kind not in 'iu':
        raise ValueError('expected integer tets (tet, 4)')
    if (tets < 0).any() or (tets >= len(reference)).any():
        raise IndexError('tetrahedron node index out of bounds')
    base, first, second, third = reference[tets.T]
    first, second, third = first - base, second - base, third - base
    signed = sum(first[:, axis] * (second[:, head] * third[:, tail] - second[:, tail] * third[:, head])
                 for axis, head, tail in ((0, 1, 2), (1, 2, 0), (2, 0, 1)))
    volume = abs(signed) / 6
    if not np.isfinite(volume).all():
        raise ValueError('non-finite reference volume')

    cx = Context(G)
    nodes, elements = len(reference), len(tets)
    inputs = (cx.temp(elements, 1), cx.temp(nodes, 3), cx.temp(nodes, 3),
              cx.temp(elements, 1, nl.int32), cx.temp(nodes, 3, nl.int32))
    rest = cx.temp(elements, 1)
    constants = np.broadcast_to(volume[:, None], cx.shapes[rest.slot]).copy()
    outputs = tuple(tile.slot for tile in emit(cx, tets, rest, *inputs))
    if cx.slot_bytes > CAPACITY:
        raise CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + 1 + len(outputs)

    @nki.jit
    def kernel(density, velocity, acceleration, valid, fixed):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, field in enumerate((density, velocity, acceleration, valid, fixed)):
            nisa.dma_copy(dst=slots[index], src=field)
        nisa.dma_copy(dst=slots[5], src=_conv.shared_constant(constants))
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return MassKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                      kernel, shapes[:5], (np.float32, np.float32, np.float32, np.int32, np.int32), volume=volume)


def fem_consistent_mass(reference, tets, density, velocity, acceleration, valid=True, fixed=False, *, G=1):
    return build(reference, tets, G).run(density, velocity, acceleration, valid, fixed)
