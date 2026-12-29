"""Resident matrix-free backward Euler heat sweeps on a fixed tetrahedral mesh."""

from dataclasses import dataclass
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime.conv import Context, Kernel, execute_ops, gather_static
from neuron_sim.primitives.vector_math.kernel import _release, emit_dot3, emit_mat_t_vec
from neuron_sim.fem.core.fem_deformation_gradient import _reference
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding


class FemImplicitHeat(NamedTuple):
    nodal_capacity: np.ndarray
    temperature: np.ndarray
    boundary_heat: np.ndarray
    residual: np.ndarray


BINDING = Binding('fem_implicit_heat', ('conductivity', 'heat_capacity', 'temperature', 'dt', 'source',
                                        'fixed', 'fixed_temperature', 'active'), FemImplicitHeat._fields)


def _geometry(reference, tets):
    if reference.ndim != 2 or reference.shape[1] != 3:
        raise ValueError('expected reference (node, 3)')
    if reference.dtype != np.float32:
        raise TypeError('expected float32 reference')
    if tets.ndim != 2 or tets.shape[1] != 4 or tets.dtype.kind not in 'iu':
        raise ValueError('expected integer tets (tet, 4)')
    if (tets < 0).any() or (tets >= len(reference)).any():
        raise IndexError('tetrahedron node index out of bounds')
    first, second, third = (reference[tets[:, 1:]] - reference[tets[:, :1]]).transpose(1, 0, 2)
    signed = sum(first[:, axis] * (second[:, head] * third[:, tail] - second[:, tail] * third[:, head])
                 for axis, (head, tail) in enumerate(((1, 2), (2, 0), (0, 1))))
    if not np.isfinite(signed).all():
        raise ValueError('non-finite determinant')
    valid = signed != 0
    for corner in range(4):
        for previous in range(corner):
            valid &= tets[:, corner] != tets[:, previous]
    geometry = np.zeros((max(1, len(tets)), 13), np.float32)
    if valid.any():
        volume, inverse = _reference(reference, tets[valid])
        geometry[valid, 0] = volume
        geometry[valid, 1:4] = -inverse[:, :9].reshape(-1, 3, 3).sum(axis=1)
        geometry[valid, 4:] = inverse[:, :9]
    return geometry, valid


def _assemble(cx, nodes, tets, local):
    total = cx.temp(nodes, 1)
    cx.issue('fill', total, total, 0.)
    for row, corners in enumerate(tets):
        for corner, node in enumerate(corners):
            part = total.rows(int(node), 1)
            cx.issue('add', part, part, local.rows(row, 1).cols(0 if local.shape[1] == 1 else corner))
    cx.release(local)
    return total


def _action(cx, values, tets, geometry, weight, diagonal=False):
    if not diagonal:
        base = gather_static(cx, values, tets[:, 0])
        difference = cx.temp(len(tets), 3)
        for axis in range(3):
            other = gather_static(cx, values, tets[:, axis + 1])
            cx.issue('sub', difference.cols(axis), other, base)
            cx.release(other)
        gradient = emit_mat_t_vec(cx, geometry.cols(4, 9), difference)
        _release(cx, base, difference)
    local = cx.temp(len(tets), 4)
    for corner in range(4):
        basis = geometry.cols(1 + 3 * corner, 3)
        dot = emit_dot3(cx, basis if diagonal else gradient, basis)
        cx.issue('mul', local.cols(corner), weight, dot)
        cx.release(dot)
    if not diagonal:
        cx.release(gradient)
    return _assemble(cx, values.shape[0], tets, local)


def emit(cx, tets, iterations, geometry, conductivity, heat_capacity, temperature, dt, source,
         fixed, fixed_temperature, active):
    """Borrow all inputs; return four owned node tiles after the final balance."""
    nodes = temperature.shape[0]
    volume = geometry.cols(0)

    def lump(field):
        local = cx.select(active, field, 0.)
        cx.issue('mul', local, volume, local)
        cx.issue('scale', local, local, 0.25)
        return _assemble(cx, nodes, tets, local)

    capacity = lump(heat_capacity)
    supplied = lump(source)
    cx.issue('mul_rows', supplied, supplied, dt)
    weight = cx.binary('mul_rows', volume, dt)
    material = cx.select(active, conductivity, 0.)
    cx.issue('mul', weight, weight, material)
    cx.release(material)
    enabled = cx.binary('fill', temperature, 1.)
    cx.issue('mul_rows', enabled, enabled, dt)
    stopped = cx.binary('le', enabled, 0.)
    cx.release(enabled)
    current = cx.select(fixed, fixed_temperature, temperature)
    cx.issue('copy_if', current, temperature, stopped)
    zero = cx.binary('fill', temperature, 0.)
    if iterations:
        diagonal = _action(cx, temperature, tets, geometry, weight, diagonal=True)
        cx.issue('add', diagonal, capacity, diagonal)
        free = cx.binary('greater', diagonal, zero)
        cx.issue('copy_if', free, zero, fixed)
        cx.issue('copy_if', free, zero, stopped)
        inverse = emit_recip_or(cx, diagonal, free, 0.)
        cx.release(diagonal)
    cx.release(stopped)
    for sweep in range(iterations + 1):
        conducted = _action(cx, current, tets, geometry, weight)
        balance = cx.binary('sub', current, temperature)
        cx.issue('mul', balance, capacity, balance)
        cx.issue('sub', balance, supplied, balance)
        cx.issue('sub', balance, balance, conducted)
        cx.release(conducted)
        if sweep < iterations:
            magnitude = cx.binary('abs', balance)
            moving = cx.binary('greater', magnitude, zero)
            cx.issue('mul', moving, moving, free)
            cx.issue('mul', balance, balance, inverse)
            cx.issue('scale', balance, balance, 0.25)
            cx.issue('add', balance, current, balance)
            cx.issue('copy_if', current, balance, moving)
            _release(cx, magnitude, moving, balance)
    if iterations:
        _release(cx, free, inverse)
    _release(cx, supplied, weight)
    negative = cx.binary('neg', balance)
    reaction = cx.select(fixed, negative, zero)
    cx.release(negative)
    cx.issue('copy_if', balance, zero, fixed)
    cx.release(zero)
    return capacity, current, reaction, balance


@dataclass(kw_only=True)
class HeatKernel(Kernel):
    valid: np.ndarray
    node_count: int

    def inputs(self, conductivity, heat_capacity, temperature, dt, *, source=0, fixed=False,
               fixed_temperature=None, active=True):
        if temperature.ndim != 2 or temperature.shape[1] != self.node_count:
            raise ValueError('expected temperature (env, node)')
        if temperature.dtype != np.float32:
            raise TypeError('expected float32 temperature')
        count = len(temperature)
        elements = (count, len(self.valid))
        fixed = np.broadcast_to(fixed, temperature.shape)
        active = np.broadcast_to(active, elements)
        if fixed.dtype != np.bool_ or active.dtype != np.bool_:
            raise TypeError('expected boolean masks')
        active = active & self.valid
        dt = np.broadcast_to(np.asarray(dt, np.float32), (count,))
        target = temperature if fixed_temperature is None else np.asarray(fixed_temperature, np.float32)
        target = np.broadcast_to(target, temperature.shape)
        fields = [np.broadcast_to(np.asarray(value, np.float32), elements)
                  for value in (conductivity, heat_capacity, source)]
        if not all(np.isfinite(value).all() for value in (temperature, dt, target[fixed & (dt[:, None] > 0)],
                                                          *(field[active] for field in fields))):
            raise ValueError('non-finite thermal inputs')
        if (dt < 0).any() or any((field[active] < 0).any() for field in fields[:2]):
            raise ValueError('negative thermal coefficient or step')
        if not len(self.valid):
            fields = [np.zeros((count, 1), np.float32) for field in fields]
            active = np.zeros((count, 1), bool)
        return SimpleNamespace(nenv=count, conductivity=fields[0], heat_capacity=fields[1], temperature=temperature,
                               dt=dt, source=fields[2], fixed=fixed, fixed_temperature=target, active=active)

    def run(self, conductivity, heat_capacity, temperature, dt, **kwargs):
        data = self.inputs(conductivity, heat_capacity, temperature, dt, **kwargs)
        result = FemImplicitHeat(*(np.empty_like(temperature) for name in self.writes))
        if not temperature.size:
            return result
        width = 128 * self.G
        for batch, args in enumerate(self.batches(data)):
            for field, tile in zip(result, self.simulate_batch(*args), strict=True):
                section = field[batch * width:(batch + 1) * width]
                section[:] = tile.reshape(width, -1)[:len(section)]
        return result


def build(reference, tets, iterations, G=1):
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    values, valid = _geometry(reference, tets)
    if not len(tets):
        tets = np.zeros((1, 4), int)
    cx = Context(G)
    elements, nodes = len(tets), max(1, len(reference))
    sizes = (elements, elements, nodes, 1, elements, nodes, nodes, elements)
    inputs = [cx.temp(size, 1, nl.int32 if name in ('active', 'fixed') else nl.float32)
              for name, size in zip(BINDING.reads, sizes, strict=True)]
    geometry = cx.temp(elements, 13)
    constants = np.broadcast_to(values, cx.shapes[geometry.slot]).copy()
    outputs = tuple(tile.slot for tile in emit(cx, tets.astype(int), int(iterations), geometry, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + 1 + len(outputs)

    @nki.jit
    def kernel(conductivity, heat_capacity, temperature, dt, source, fixed, fixed_temperature, active):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        args = (conductivity, heat_capacity, temperature, dt, source, fixed, fixed_temperature, active)
        for index in range(8):
            nisa.dma_copy(dst=slots[index], src=args[index])
        nisa.dma_copy(dst=slots[8], src=_conv.shared_constant(constants))
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    physical = tuple(np.int32 if name in ('active', 'fixed') else np.float32 for name in BINDING.reads)
    return HeatKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                      kernel, shapes[:len(inputs)], physical, valid=valid, node_count=len(reference))


def fem_implicit_heat(reference, tets, conductivity, heat_capacity, temperature, dt, iterations, *,
                      source=0, fixed=False, fixed_temperature=None, active=True, G=1):
    return build(reference, tets, iterations, G).run(conductivity, heat_capacity, temperature, dt, source=source,
                                                    fixed=fixed, fixed_temperature=fixed_temperature, active=active)
