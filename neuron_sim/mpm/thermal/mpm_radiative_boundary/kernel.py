"""Implicit grey-body exchange and conservative MPM enthalpy transfer on Trainium."""

from collections import namedtuple
from dataclasses import dataclass, field
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import NODE_TINY
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import _release
from neuron_sim.coupling.deformable.mpm_pbd_heat.kernel import _columns, _exact, _execute, _positive
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('mpm_radiative_boundary', (
    'mass', 'specific_heat', 'temperature', 'valid', 'node_index', 'weight', 'neighbor_valid',
    'dt', 'area', 'emissivity', 'ambient', 'exposure'), (
    'grid_capacity', 'grid_enthalpy', 'grid_temperature', 'grid_area', 'boundary_heat', 'external_heat',
    'grid_enthalpy_new', 'grid_temperature_new', 'slot_heat', 'particle_heat', 'particle_enthalpy',
    'particle_temperature', 'particle_error', 'grid_error'))
RadiativeBoundary = namedtuple('RadiativeBoundary', BINDING.writes)
BoundaryData = make_data_class(BINDING.reads + BINDING.writes)
MAX_FLOAT = float(np.finfo(np.float32).max)


@dataclass(frozen=True)
class Model:
    particles: int
    slots: int
    grid_shape: tuple
    _kernels: dict = field(default_factory=dict, compare=False, repr=False)

    def cache(self, key, factory):
        if key not in self._kernels:
            self._kernels[key] = factory()
        return self._kernels[key]

    def shape(self, name):
        if name in ('dt', 'external_heat'):
            return ()
        if name in ('weight', 'node_index', 'neighbor_valid', 'slot_heat'):
            return self.particles, self.slots
        if name.startswith('grid_') or name in ('ambient', 'emissivity', 'boundary_heat'):
            return (prod(self.grid_shape),)
        return (self.particles,)


def _vector(cx, op, dest, source, other=None):
    cx.ops.append((op, dest.ref(), source.ref(), other.ref() if isinstance(other, _conv.Tile) else other))
    cx.instructions['Vector'] += 1


def _execute_boundary(slots, ops):
    for instruction in ops:
        op, dest, left, right = instruction
        if op in ('total', 'coldest', 'hottest'):
            func = nl.add if op == 'total' else (nl.minimum if op == 'coldest' else nl.maximum)
            nisa.tensor_reduce(dst=_conv._view(slots, dest), data=_conv._view(slots, left),
                               op=func, axis=(2, 3), engine=nisa.vector_engine)
        elif op in ('min', 'max'):
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right), op=nl.minimum if op == 'min' else nl.maximum,
                               engine=nisa.vector_engine)
        else:
            _execute(slots, (instruction,))


def _bounded(cx, value, upper=MAX_FLOAT):
    good = cx.binary('ge', value, 0.)
    within = cx.binary('le', value, upper)
    cx.issue('mul', good, good, within)
    cx.release(within)
    return good


def _inverse(cx, value, floor=0.):
    positive = _positive(cx, value, floor)
    result = emit_recip_or(cx, value, positive, 0., seed=_exact, steps=0)
    cx.release(positive)
    return result


def _particles(cx):
    fields = cx.fields
    neighbors = cx.binary('copy', fields['neighbor_valid'])
    weight = cx.select(neighbors, fields['weight'], 0.)
    cx.release(neighbors)
    magnitude = cx.binary('abs', weight)
    finite = cx.binary('le', magnitude, MAX_FLOAT)
    cx.release(magnitude)
    active = cx.temp(weight.shape[0], 1)
    cx.issue('min_cols', active, finite)
    cx.release(finite)
    valid = cx.binary('copy', fields['valid'])
    cx.issue('mul', active, active, valid)
    for name in ('mass', 'specific_heat', 'temperature', 'area', 'exposure'):
        good = _bounded(cx, fields[name], 1. if name == 'exposure' else MAX_FLOAT)
        cx.issue('mul', active, active, good)
        cx.release(good)
    error = cx.binary('sub', valid, active)
    cx.release(valid)
    mass = cx.select(active, fields['mass'], 0.)
    specific = cx.select(active, fields['specific_heat'], 0.)
    capacity = cx.binary('mul', mass, specific)
    _release(cx, mass, specific, active)
    # a capacity at or below the smallest normal float32 is empty (mpm_grid_update.static.held): its reciprocal is inf
    supported = _positive(cx, capacity, NODE_TINY)
    source, area, exposure = (cx.select(supported, fields[name], 0.)
                              for name in ('temperature', 'area', 'exposure'))
    positive = _positive(cx, weight)
    keep = _columns(cx, positive, supported)
    clean = cx.select(keep, weight, 0.)
    _release(cx, positive, weight, supported)
    total = cx.temp(*capacity.shape)
    cx.issue('sum_cols', total, clean)
    inverse = _inverse(cx, total)
    fraction = _columns(cx, clean, inverse)
    _release(cx, total, clean, inverse)
    amount = _columns(cx, fraction, capacity)
    surface = _columns(cx, fraction, area)
    exposed = _columns(cx, surface, exposure)
    _release(cx, fraction, area, exposure, surface)
    return capacity, source, keep, amount, exposed, error


def _scatter(cx, nodes, source, keep, amount, exposed):
    total, enthalpy, surface, cold, hot = (cx.temp(nodes, 1) for _ in range(5))
    ones = cx.binary('fill', amount, 1.)
    temperatures = _columns(cx, ones, source)
    cx.release(ones)
    energy = cx.binary('mul', amount, temperatures)
    match = cx.temp(*amount.shape)
    for node in range(nodes):
        _vector(cx, 'match', match, cx.fields['node_index'], node)
        cx.issue('mul', match, match, keep)
        for dest, values, op in ((total, amount, 'total'), (enthalpy, energy, 'total'),
                                 (surface, exposed, 'total'), (cold, temperatures, 'coldest'),
                                 (hot, temperatures, 'hottest')):
            selected = cx.select(match, values, MAX_FLOAT if op == 'coldest' else 0.)
            _vector(cx, op, dest.rows(node, 1), selected)
            cx.release(selected)
    _release(cx, match, temperatures, energy)
    inverse = _inverse(cx, total, NODE_TINY)
    initial = cx.binary('mul', enthalpy, inverse)
    _vector(cx, 'max', initial, initial, cold)
    _vector(cx, 'min', initial, initial, hot)
    _release(cx, hot, inverse)
    return total, enthalpy, surface, initial, cold


def _exchange(cx, total, surface, initial):
    fields = cx.fields
    good = _bounded(cx, fields['ambient'])
    material = _bounded(cx, fields['emissivity'], 1.)
    cx.issue('mul', good, good, material)
    cx.release(material)
    exposed = _positive(cx, surface)
    cx.issue('mul', good, good, exposed)
    error = cx.binary('sub', exposed, good)
    cx.release(exposed)
    emissivity = cx.select(good, fields['emissivity'], 0.)
    step = cx.binary('scale', fields['dt'], 5.670374419e-8)
    coefficient = cx.binary('mul_rows', surface, step)
    cx.issue('mul', coefficient, coefficient, emissivity)
    _release(cx, step, emissivity, good)
    enabled = _positive(cx, coefficient)
    ambient = cx.select(enabled, fields['ambient'], initial)
    cx.release(enabled)
    square = cx.binary('mul', ambient)
    lower, upper = cx.temp(*initial.shape), cx.temp(*initial.shape)
    _vector(cx, 'min', lower, initial, ambient)
    _vector(cx, 'max', upper, initial, ambient)
    trial, coupling, left, right, below = (cx.temp(*initial.shape) for _ in range(5))
    for _ in range(32):
        cx.issue('sub', trial, upper, lower)
        cx.issue('scale', trial, trial, .5)
        cx.issue('add', trial, lower, trial)
        cx.issue('add', coupling, ambient, trial)
        cx.issue('mul', coupling, coefficient, coupling)
        cx.issue('mul', right, trial, trial)
        cx.issue('add', right, square, right)
        cx.issue('mul', coupling, coupling, right)
        cx.issue('sub', left, trial, initial)
        cx.issue('mul', left, total, left)
        cx.issue('sub', right, ambient, trial)
        cx.issue('mul', right, coupling, right)
        cx.issue('greater', below, right, left)
        cx.issue('copy_if', lower, trial, below)
        cx.issue('le', below, below, 0.)
        cx.issue('copy_if', upper, trial, below)
    _release(cx, left, right, below, lower, upper, coefficient, square)
    denominator = cx.binary('add', total, coupling)
    inverse = _inverse(cx, denominator, NODE_TINY)
    cx.issue('mul', coupling, coupling, inverse)
    delta = cx.binary('sub', ambient, initial)
    cx.issue('mul', delta, delta, coupling)
    _release(cx, ambient, denominator, inverse, coupling)
    return trial, delta, error


def _return_heat(cx, keep, amount, source, cold, initial, delta):
    minimum = cx.binary('add', cold, delta)
    limited = cx.binary('lt', minimum, 0.)
    inverse = _inverse(cx, initial)
    scale = cx.binary('mul', delta, inverse)
    _release(cx, minimum, inverse)
    change = cx.binary('fill', amount, 0.)
    match = cx.temp(*amount.shape)
    ones = cx.binary('fill', source, 1.)
    for node in range(delta.shape[0]):
        _vector(cx, 'match', match, cx.fields['node_index'], node)
        local = cx.binary('mul_rows', source, scale.rows(node, 1))
        shared = cx.binary('mul_rows', ones, delta.rows(node, 1))
        use_scale = cx.binary('mul_rows', ones, limited.rows(node, 1))
        cx.issue('copy_if', shared, local, use_scale)
        part = _columns(cx, match, shared)
        cx.issue('copy_if', change, part, match)
        _release(cx, local, shared, part, use_scale)
    _release(cx, limited, scale, match, ones)
    cx.issue('mul', change, change, amount)
    slots = cx.select(keep, change, 0.)
    cx.release(change)
    received = cx.temp(*source.shape)
    cx.issue('sum_cols', received, slots)
    return slots, received


def emit(cx, model):
    capacity, source, keep, amount, exposed, error = _particles(cx)
    total, enthalpy, surface, initial, cold = _scatter(cx, prod(model.grid_shape), source, keep, amount, exposed)
    cx.release(exposed)
    updated, delta, bad = _exchange(cx, total, surface, initial)
    heat = cx.binary('mul', total, delta)
    external = cx.temp(1, 1)
    _vector(cx, 'total', external, heat)
    slots, received = _return_heat(cx, keep, amount, source, cold, initial, delta)
    _release(cx, keep, amount, cold, delta)
    zero = cx.binary('fill', source, 0.)
    cx.issue('add', received, zero, received)
    result = cx.binary('mul', capacity, source)
    cx.issue('add', result, result, received)
    inverse = _inverse(cx, capacity)
    final = cx.binary('mul', received, inverse)
    cx.issue('add', final, final, source)
    _vector(cx, 'max', final, final, zero)
    magnitude = cx.binary('abs', received)
    unchanged = cx.binary('le', magnitude, 0.)
    cx.issue('copy_if', final, cx.fields['temperature'], unchanged)
    _release(cx, capacity, source, inverse, zero, magnitude, unchanged)
    masks = []
    for flag in (error, bad):
        mask = cx.temp(*flag.shape, nl.int32)
        cx.issue('copy', mask, flag)
        masks.append(mask)
        cx.release(flag)
    return (total, enthalpy, initial, surface, heat, external, cx.binary('add', enthalpy, heat), updated,
            slots, received, result, final, *masks)


def build(m, G=1):
    cx = _conv.Context(G)
    for name in BINDING.reads:
        rows, width = (m.shape(name) + (1, 1))[:2]
        kind = nl.int32 if name in ('valid', 'neighbor_valid', 'node_index') else nl.float32
        cx.fields[name] = cx.temp(rows, width, kind)
    results = tuple(tile.slot for tile in emit(cx, m))
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    inputs = len(BINDING.reads)
    cx.instructions['DMA'] = inputs + len(results)

    @nki.jit
    def kernel(mass, specific_heat, temperature, valid, node_index, weight, neighbor_valid,
               dt, area, emissivity, ambient, exposure):
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, value in enumerate((mass, specific_heat, temperature, valid, node_index, weight, neighbor_valid,
                                       dt, area, emissivity, ambient, exposure)):
            nisa.dma_copy(dst=slots[index], src=value)
        _execute_boundary(slots, ops)
        outputs = []
        for index in results:
            out = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            outputs.append(out)
        return tuple(outputs)

    dtypes = tuple(np.int32 if kind == nl.int32 else np.float32 for kind in types[:inputs])
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:inputs], dtypes)


def prepare(mass, specific_heat, temperature, valid, node_index, weight, neighbor_valid, grid_shape, dt,
            *, area, emissivity, ambient, exposure=1):
    if any(value.dtype != np.float32 for value in (mass, specific_heat, temperature, weight)):
        raise TypeError('expected float32 fields')
    if node_index.dtype.kind not in 'iu' or valid.dtype != bool or neighbor_valid.dtype != bool:
        raise TypeError('expected integer indices and boolean masks')
    if mass.ndim != 2 or not mass.shape == specific_heat.shape == temperature.shape == valid.shape:
        raise ValueError('expected matching particle fields')
    if (weight.ndim != 3 or weight.shape[:2] != mass.shape
            or not weight.shape == node_index.shape == neighbor_valid.shape):
        raise ValueError('expected matching slot fields')
    shape = np.asarray(grid_shape)
    if shape.shape != (3,) or shape.dtype.kind not in 'iu' or min(shape) < 0:
        raise ValueError('expected three nonnegative node counts')
    nenv, particles = mass.shape
    model = Model(particles, weight.shape[2], tuple(map(int, shape)))
    inputs = locals()
    fields = {name: inputs[name] for name in BINDING.reads}
    for name in ('area', 'exposure', 'ambient', 'emissivity', 'dt'):
        fields[name] = np.broadcast_to(np.asarray(inputs[name], np.float32), (nenv, *model.shape(name)))
    if not np.isfinite(fields['dt']).all() or (fields['dt'] < 0).any():
        raise ValueError('expected finite nonnegative dt')
    outside = neighbor_valid & (weight > 0) & ((node_index < 0) | (node_index >= prod(model.grid_shape)))
    if outside.any():
        eligible = valid & (mass > 0) & (specific_heat > 0) & (fields['exposure'] <= 1)
        for name in ('mass', 'specific_heat', 'temperature', 'area', 'exposure'):
            eligible &= np.isfinite(fields[name]) & (fields[name] >= 0)
        eligible &= ~(neighbor_valid & ~np.isfinite(weight)).any(axis=2)
        if (outside.any(axis=2) & eligible).any():
            raise IndexError('active slot outside grid')
    if not particles or not weight.shape[2] or not prod(model.grid_shape):
        grid = model.grid_shape if prod(model.grid_shape) else (1, 1, 1)
        model = Model(max(1, particles), max(1, weight.shape[2]), grid)
        for name, value in fields.items():
            if not value.size:
                fields[name] = np.zeros((nenv, *model.shape(name)), value.dtype)
    for name in BINDING.writes:
        fields[name] = np.empty((nenv, *model.shape(name)), bool if name.endswith('_error') else np.float32)
    return model, BoundaryData(nenv, np.float32, **fields)


def run(mass, specific_heat, temperature, valid, node_index, weight, neighbor_valid, grid_shape, dt,
        *, area, emissivity, ambient, exposure=1):
    model, data = prepare(**locals())
    result = build(model).simulate(data)
    logical = Model(mass.shape[1], weight.shape[2], grid_shape)
    return RadiativeBoundary(*(getattr(result, name)[(slice(None), *(slice(size) for size in logical.shape(name)))]
                               for name in BINDING.writes))
