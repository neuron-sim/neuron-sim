"""Implicit thermal resistance network on material-resolved MPM grid tiles."""

from collections import namedtuple
from dataclasses import dataclass
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import NODE_TINY
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import _release
from neuron_sim.coupling.deformable.mpm_pbd_heat.kernel import (
    _columns,
    _exact,
    _execute,
    _positive,
    _sum_cols,
    _sum_rows,
    _support,
)
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('mpm_gap_conductance', (
    'mass', 'specific_heat', 'temperature', 'material', 'valid', 'node_index', 'weight', 'neighbor_valid',
    'interface', 'gap', 'area', 'gap_conductivity', 'contact_coefficient', 'thickness', 'conductivity',
    'interface_valid', 'dt'), (
    'grid_capacity', 'grid_enthalpy', 'grid_temperature', 'interface_resistance', 'material_resistance',
    'conductance', 'interface_heat', 'grid_enthalpy_new', 'grid_temperature_new', 'particle_enthalpy',
    'particle_temperature'))
GapHeat = namedtuple('GapHeat', BINDING.writes)
GapData = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))
MASKS = ('valid', 'neighbor_valid', 'interface_valid')
INDICES = ('material', 'node_index', 'interface')


@dataclass(frozen=True)
class Model:
    particles: int
    slots: int
    nodes: int
    materials: int
    edges: int

    def layout(self):
        rows = (self.particles,) * 8 + (self.edges,) * 8 + (1,)
        widths = (1,) * 5 + (self.slots,) * 3 + (4, 1, 1, 1, 1, 2, 2, 1, 1)
        return zip(BINDING.reads, rows, widths, strict=True)


def _match(cx, index, value):
    result = cx.temp(*index.shape)
    cx.ops.append(('match', result.ref(), index.ref(), value))
    cx.instructions['Vector'] += 1
    return result


def _inverse(cx, value, enabled):
    return emit_recip_or(cx, value, enabled, 0., seed=_exact, steps=0)


def _deposit(cx, model):
    fields = cx.fields
    active = _positive(cx, fields['mass'])
    cx.issue('mul', active, active, _positive(cx, fields['specific_heat']))
    cx.issue('mul', active, active, fields['valid'])
    weights, supported = _support(cx, model.nodes, fields['node_index'], fields['weight'],
                                  fields['neighbor_valid'], active)
    fraction = cx.temp(model.particles, model.nodes * model.materials)
    for phase in range(model.materials):
        match = _match(cx, fields['material'], phase)
        for node in range(model.nodes):
            cx.issue('mul', fraction.cols(node * model.materials + phase), weights.cols(node), match)
        cx.release(match)
    particle = cx.binary('mul', fields['mass'], fields['specific_heat'])
    amount = _columns(cx, fraction, cx.select(supported, particle, 0.))
    heat = _columns(cx, amount, cx.select(supported, fields['temperature'], 0.))
    capacity, enthalpy = _sum_rows(cx, amount), _sum_rows(cx, heat)
    _release(cx, weights, amount, heat, active, supported)
    # a node capacity at or below the smallest normal float32 is empty (mpm_grid_update.static.held): its reciprocal
    # is inf
    inverse = _inverse(cx, capacity, _positive(cx, capacity, NODE_TINY))
    return particle, fraction, capacity, enthalpy, inverse, cx.binary('mul', enthalpy, inverse)


def _incidence(cx, model, capacity):
    endpoints = cx.fields['interface']
    active = cx.binary('copy', cx.fields['interface_valid'])
    sides = []
    for offset in (0, 2):
        side = cx.temp(model.edges, model.nodes * model.materials)
        phases = [_match(cx, endpoints.cols(offset + 1), phase) for phase in range(model.materials)]
        for node in range(model.nodes):
            match = _match(cx, endpoints.cols(offset), node)
            for phase, mask in enumerate(phases):
                cx.issue('mul', side.cols(node * model.materials + phase), match, mask)
            cx.release(match)
        _release(cx, *phases)
        values = cx.binary('mul_rows', side, capacity)
        cx.issue('mul', active, active, _positive(cx, _sum_cols(cx, values), NODE_TINY))
        cx.release(values)
        sides.append(side)
    incidence = cx.binary('sub', sides[1], sides[0])
    _release(cx, *sides)
    distinct = _positive(cx, _sum_cols(cx, cx.binary('mul', incidence, incidence)))
    cx.issue('mul', active, active, distinct)
    return incidence, active


def _valid_parameter(cx, field, enabled, signed=False):
    value = cx.select(enabled, field, 0.)
    exponent = cx.binary('mask_bits', value, 0x7f800000)
    valid = cx.binary('lt', exponent, float('inf'))
    if not signed:
        cx.issue('mul', valid, valid, cx.binary('ge', value, 0.))
    _release(cx, exponent, value)
    return valid


def _resistance(cx, active):
    fields = cx.fields
    valid = _valid_parameter(cx, fields['area'], active)
    cx.issue('mul', active, active, _positive(cx, fields['area']))
    for name in ('gap', 'gap_conductivity', 'contact_coefficient', 'thickness', 'conductivity'):
        field = fields[name]
        for column in range(field.shape[1]):
            check = _valid_parameter(cx, field.cols(column), active, signed=name == 'gap')
            cx.issue('mul', valid, valid, check)
            cx.release(check)
    cx.issue('mul', active, active, valid)
    area = cx.select(active, fields['area'], 0.)
    gap = cx.select(active, fields['gap'], 0.)
    opened = _positive(cx, gap)
    coefficient = cx.select(opened, fields['gap_conductivity'], fields['contact_coefficient'])
    enabled = cx.binary('mul', active, _positive(cx, coefficient))
    denominator = cx.binary('mul', area, cx.select(enabled, coefficient, 0.))
    surface = cx.binary('mul', cx.select(opened, gap, 1.), _inverse(cx, denominator, enabled))
    layers = cx.temp(active.shape[0], 2)
    conducting = cx.binary('copy', enabled)
    for side in range(2):
        depth = cx.select(active, fields['thickness'].cols(side), 0.)
        bulk = cx.select(active, fields['conductivity'].cols(side), 0.)
        positive = _positive(cx, bulk)
        layer = cx.binary('mul', depth, _inverse(cx, cx.binary('mul', area, bulk), positive))
        allowed = cx.select(_positive(cx, depth), positive, active)
        cx.issue('mul', conducting, conducting, allowed)
        cx.issue('copy', layers.cols(side), cx.select(allowed, layer, float('inf')))
    surface = cx.select(enabled, surface, float('inf'))
    total = cx.binary('add', surface, _sum_cols(cx, layers))
    return cx.select(valid, surface, -1.), layers, _inverse(cx, total, conducting), conducting


def _solve(cx, incidence, inverse, initial, conductance, conducting):
    """Eliminate the SPD edge system [R + dt B C^-1 B^T | -dt B T]."""
    count = incidence.shape[0]
    step = cx.fields['dt']
    basis = _columns(cx, incidence, conducting)
    weighted = cx.binary('mul_rows', basis, inverse)
    resistance = cx.select(conducting, _inverse(cx, conductance, conducting), 1.)
    rhs = cx.binary('neg', _sum_cols(cx, cx.binary('mul_rows', basis, initial)))
    matrix = cx.temp(count, count + 1)
    for edge in range(count):
        row = matrix.rows(edge, 1)
        product = cx.binary('mul_rows', weighted, basis.rows(edge, 1))
        column = _sum_cols(cx, product)
        for other in range(count):
            cx.issue('mul', row.cols(other), column.rows(other, 1), step)
        cx.issue('add', row.cols(edge), row.cols(edge), resistance.rows(edge, 1))
        cx.issue('mul', row.cols(count), rhs.rows(edge, 1), step)
        _release(cx, product, column)
    for pivot in range(count):
        row = matrix.rows(pivot, 1).cols(pivot, count + 1 - pivot)
        reciprocal = emit_recip(cx, row.cols(0), seed=_exact, steps=0)
        normal = _columns(cx, row, reciprocal)
        cx.issue('copy', row, normal)
        for below in range(pivot + 1, count):
            target = matrix.rows(below, 1).cols(pivot, row.shape[1])
            correction = _columns(cx, normal, target.cols(0))
            cx.issue('sub', target, target, correction)
            cx.release(correction)
        _release(cx, reciprocal, normal)
    solution = cx.temp(count, 1)
    for edge in reversed(range(count)):
        row = matrix.rows(edge, 1)
        result = solution.rows(edge, 1)
        cx.issue('copy', result, row.cols(count))
        for other in range(edge + 1, count):
            term = cx.binary('mul', row.cols(other), solution.rows(other, 1))
            cx.issue('sub', result, result, term)
            cx.release(term)
    flow = cx.select(cx.binary('le', cx.binary('abs', solution), 0.), cx.binary('fill', solution, 0.), solution)
    return flow, _sum_rows(cx, _columns(cx, basis, flow))


def emit(cx, model):
    particle, fraction, capacity, enthalpy, inverse, initial = _deposit(cx, model)
    incidence, active = _incidence(cx, model, capacity)
    surface, layers, conductance, conducting = _resistance(cx, active)
    flow, net = _solve(cx, incidence, inverse, initial, conductance, conducting)
    delta = cx.binary('mul', net, inverse)
    increment = _sum_cols(cx, cx.binary('mul_rows', fraction, delta))
    temperature = cx.fields['temperature']
    updated = cx.binary('add', temperature, increment)
    cx.issue('copy_if', updated, temperature, cx.binary('le', cx.binary('abs', increment), 0.))
    return (capacity, enthalpy, initial, surface, layers, conductance, flow, cx.binary('add', enthalpy, net),
            cx.binary('add', initial, delta), cx.binary('mul', particle, updated), updated)


def build(m, G=1):
    cx = _conv.Context(G)
    for name, rows, width in m.layout():
        kind = nl.int32 if name in INDICES + MASKS else nl.float32
        cx.fields[name] = cx.temp(rows, width, kind)
    for name in MASKS:
        cx.fields[name] = cx.binary('copy', cx.fields[name])
    results = tuple(tile.slot for tile in emit(cx, m))
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    inputs = len(BINDING.reads)
    cx.instructions['DMA'] = inputs + len(results)

    @nki.jit
    def kernel(mass, specific_heat, temperature, material, valid, node_index, weight, neighbor_valid,
               interface, gap, area, gap_conductivity, contact_coefficient, thickness, conductivity,
               interface_valid, dt):
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((mass, specific_heat, temperature, material, valid, node_index, weight,
                                        neighbor_valid, interface, gap, area, gap_conductivity, contact_coefficient,
                                        thickness, conductivity, interface_valid, dt)):
            nisa.dma_copy(dst=slots[index], src=source)
        _execute(slots, ops)
        outputs = []
        for index in results:
            output = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            outputs.append(output)
        return tuple(outputs)

    dtypes = tuple(np.int32 if kind == nl.int32 else np.float32 for kind in types[:inputs])
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:inputs], dtypes)


def prepare(mass, specific_heat, temperature, material, valid, node_index, weight, neighbor_valid,
            grid_shape, nmaterial, interface, gap, area, gap_conductivity, contact_coefficient,
            thickness, conductivity, dt, *, interface_valid=True):
    nenv, particles = mass.shape
    shape = np.asarray(grid_shape)
    if (shape.shape != (3,) or shape.dtype.kind not in 'iu' or min(shape) < 0
            or not isinstance(nmaterial, (int, np.integer)) or nmaterial < 0):
        raise ValueError('expected nonnegative grid and material counts')
    if weight.ndim != 3 or interface.ndim != 4 or interface.shape[2:] != (2, 2):
        raise ValueError('expected neighbor slots and pairs of addresses')
    model = Model(particles, weight.shape[2], prod(map(int, shape)), int(nmaterial), interface.shape[1])
    inputs = locals()
    fields = {}
    for name, rows, width in model.layout():
        value = np.asarray(inputs[name])
        if name in MASKS and value.dtype != np.bool_ or name in INDICES and value.dtype.kind not in 'iu':
            raise TypeError('expected boolean masks and integer addresses')
        if name in ('mass', 'specific_heat', 'temperature', 'weight') and value.dtype != np.float32:
            raise TypeError('expected float32 state')
        if name == 'dt':
            value = np.broadcast_to(value.astype(np.float32), (nenv,))
            if not np.isfinite(value).all() or value.min(initial=0) < 0:
                raise ValueError('expected finite nonnegative dt')
        elif name == 'interface':
            if value.shape[0] != nenv:
                raise ValueError('inconsistent interface batch')
        elif name in BINDING.reads[:8]:
            if value.shape != ((nenv, rows, width) if name in BINDING.reads[5:8] else (nenv, rows)):
                raise ValueError(f'inconsistent shape for {name}')
        else:
            target = (nenv, rows, width) if width > 1 else (nenv, rows)
            value = np.broadcast_to(value.astype(bool if name in MASKS else np.float32), target)
        fields[name] = value
    ends = interface[fields['interface_valid']]
    if ends.min(initial=0) < 0 or (ends >= (model.nodes, model.materials)).any():
        raise IndexError('interface address out of range')
    slots = neighbor_valid & (weight > 0) & (valid & (mass > 0) & (specific_heat > 0))[..., None]
    nodes, phases = node_index[slots], material[slots.any(axis=2)]
    for addresses, size in ((nodes, model.nodes), (phases, model.materials)):
        if addresses.size and (addresses.min() < 0 or addresses.max() >= size):
            raise IndexError('particle address out of range')
    for name, value in fields.items():
        if 0 in value.shape[1:]:
            fields[name] = np.zeros((nenv, *(max(1, size) for size in value.shape[1:])), value.dtype)
    model = Model(max(1, particles), max(1, model.slots), max(1, model.nodes), max(1, model.materials),
                  max(1, model.edges))
    for name in BINDING.writes:
        if name.startswith('grid_'):
            tail = (model.nodes, model.materials)
        elif name.startswith('particle_'):
            tail = (model.particles,)
        else:
            tail = (model.edges, 2) if name == 'material_resistance' else (model.edges,)
        fields[name] = np.empty((nenv, *tail), np.float32)
    return model, GapData(nenv, np.float32, **fields)


def unpack(result, grid_shape, nmaterial, particles, edges):
    """Trim physical dummy slots and report the device's invalid-resistance sentinel."""
    if (result.interface_resistance < 0).any():
        raise ValueError('invalid active thermal parameters')
    values = []
    for name in BINDING.writes:
        value = getattr(result, name)
        if name.startswith('grid_'):
            values.append(value[:, :prod(grid_shape), :nmaterial])
        else:
            values.append(value[:, :particles if name.startswith('particle_') else edges])
    return GapHeat(*values)


def run(mass, specific_heat, temperature, material, valid, node_index, weight, neighbor_valid,
        grid_shape, nmaterial, interface, gap, area, gap_conductivity, contact_coefficient,
        thickness, conductivity, dt, *, interface_valid=True):
    model, state = prepare(**locals())
    result = build(model).simulate(state)
    return unpack(result, grid_shape, nmaterial, mass.shape[1], interface.shape[1])
