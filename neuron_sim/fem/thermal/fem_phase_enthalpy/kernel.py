"""Resident float32 phase change and heat balance on a fixed tetrahedral mesh."""

from collections import namedtuple
from itertools import combinations
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime.conv import Context, Kernel, execute_ops, gather_static
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding

_MATERIAL = ('solid_capacity', 'liquid_capacity', 'latent_heat', 'solid_conductivity', 'liquid_conductivity')
_NODE = ('solidus', 'liquidus', 'state', 'from_enthalpy', 'plateau_fraction', 'external_heat', 'fixed')
_FACE = ('heat_flux', 'convection', 'ambient')
BINDING = Binding('fem_phase_enthalpy', _MATERIAL + _NODE + _FACE + ('dt',), (
    'initial_enthalpy', 'initial_temperature', 'initial_fraction', 'element_power', 'face_power',
    'nodal_heat', 'fixed_heat', 'net_heat', 'enthalpy', 'temperature', 'liquid_fraction',
    'element_fraction', 'conductivity', 'heat_capacity',
))
FemPhaseEnthalpy = namedtuple('FemPhaseEnthalpy', ('invalid_tets', 'faces', *BINDING.writes))


def _mesh(reference, tets):
    def cross(left, right):
        return np.stack([left[..., head] * right[..., tail] - left[..., tail] * right[..., head]
                         for head, tail in ((1, 2), (2, 0), (0, 1))], axis=-1)

    if reference.ndim != 2 or reference.shape[1] != 3 or not np.isfinite(reference).all():
        raise ValueError('expected finite reference (node, 3)')
    if reference.dtype != np.float32:
        raise TypeError('expected float32 reference')
    if tets.ndim != 2 or tets.shape[1] != 4 or tets.dtype.kind not in 'iu':
        raise ValueError('expected integer tets (tet, 4)')
    if (tets < 0).any() or (tets >= len(reference)).any():
        raise IndexError('tetrahedron index out of bounds')
    nodes = np.asarray([sorted(row) for row in tets.tolist()], dtype=np.int64).reshape(-1, 4)
    vertices = reference[nodes]
    edges = vertices[:, 1:] - vertices[:, :1]
    adj = cross(edges[:, [1, 2, 0]], edges[:, [2, 0, 1]])
    det = (edges[:, 0] * adj[:, 0]).sum(axis=1)
    invalid = (det == 0) | (nodes[:, 1:] == nodes[:, :-1]).any(axis=1)
    det[invalid] = 0
    geometry = np.zeros((len(nodes), 11), np.float32)
    geometry[:, 0], geometry[:, 1] = abs(det) / 24, abs(det) / 6
    geometry[~invalid, 2:] = adj[~invalid].reshape(-1, 9) / det[~invalid, None]
    owners = {}
    for tet in nodes[~invalid].tolist():
        for face in combinations(tet, 3):
            owners.setdefault(face, []).append(sum(tet) - sum(face))
    boundary = [face for face in sorted(owners) if len(owners[face]) == 1]
    faces = np.asarray(boundary, dtype=tets.dtype).reshape(-1, 3)
    opposite = [owners[face][0] for face in boundary]
    base, mid, end = reference[faces.T]
    inward = (cross(mid - base, end - base) * (reference[opposite] - base)).sum(axis=1) > 0
    faces[inward] = faces[inward, ::-1]
    base, mid, end = reference[faces.T]
    normal = cross(mid - base, end - base)
    area = (normal * normal).sum(axis=1) ** .5 / 2
    return nodes, invalid, faces, geometry, area[:, None]


def _sum(cx, terms):
    result = terms[0]
    for term in terms[1:]:
        result = cx.binary('add', result, term)
    return result


def _total(cx, field):
    return _sum(cx, [field.rows(row, 1) for row in range(field.shape[0])])


def _scatter(cx, dst, indices, columns):
    for row, corners in enumerate(indices.tolist()):
        for index, column in zip(corners, columns, strict=True):
            target = dst.rows(index, 1)
            cx.issue('add', target, target, column.rows(row, 1))


def _flow(cx, nodes, faces, geometry, area, temperature, conductivity):
    op = cx.binary
    local = [gather_static(cx, temperature, indices) for indices in nodes.T]
    delta = [op('sub', value, local[0]) for value in local[1:]]
    basis = [[geometry.cols(2 + 3 * row + axis) for axis in range(3)] for row in range(3)]

    def dot(left, right):
        return _sum(cx, [op('mul', first, second) for first, second in zip(left, right, strict=True)])

    gradient = [dot(delta, column) for column in zip(*basis, strict=True)]
    scale = op('neg', op('mul', conductivity, geometry.cols(1)))
    power = [op('mul', scale, dot(gradient, row)) for row in basis]
    power.insert(0, op('neg', _sum(cx, power)))
    nodal = op('fill', temperature, 0.)
    _scatter(cx, nodal, nodes, power)
    face = op('fill', area, 0.)
    if len(faces):
        fields = cx.fields
        difference = [op('sub', fields['ambient'], gather_static(cx, temperature, indices)) for indices in faces.T]
        total = _sum(cx, difference)
        flux = op('scale', fields['heat_flux'], 1 / 3)
        surface = []
        for value in difference:
            exchange = op('mul', fields['convection'], op('add', value, total))
            surface.append(op('mul', area, op('add', flux, op('scale', exchange, 1 / 12))))
        _scatter(cx, nodal, faces, surface)
        cx.issue('copy', face, _sum(cx, surface))
    return power, face, nodal


def emit(cx, nodes, tets, faces, geometry, area):
    """Build one complete step from resident inputs and reference coefficients."""
    fields, op = cx.fields, cx.binary
    start, end, state = (fields[name] for name in ('solidus', 'liquidus', 'state'))
    solid, liquid, latent, cold, hot = (fields[name] for name in _MATERIAL)

    def lump(material):
        result = op('fill', state, 0.)
        weighted = op('mul', material, geometry.cols(0))
        _scatter(cx, result, nodes, [weighted] * 4)
        return result

    lower_cap, upper_cap = lump(solid), lump(liquid)
    width = op('sub', end, start)
    lower = op('mul', lower_cap, start)
    span = op('add', op('mul', op('add', lower_cap, upper_cap), op('scale', width, .5)), lump(latent))
    upper = op('add', lower, span)
    zero, one = op('fill', state, 0.), op('fill', state, 1.)
    active, melting, interval = [op('greater', value, zero) for value in (lower_cap, span, width)]

    def inverse(value, mask):
        return emit_recip_or(cx, value, mask, 0., seed=lambda ctx, tile: ctx.binary('recip_exact', tile), steps=0)

    inv_solid = inverse(lower_cap, active)
    inv_liquid = inverse(upper_cap, active)
    inv_span = inverse(span, melting)

    def recover(energy):
        excess = op('sub', energy, lower)
        above = op('sub', energy, upper)
        ratio = cx.select(melting, op('mul', excess, inv_span), op('greater', excess, zero))
        cx.issue('copy_if', ratio, one, op('mul', melting, op('ge', above, 0.)))
        cx.issue('copy_if', ratio, zero, op('lt', ratio, 0.))
        cx.issue('copy_if', ratio, one, op('ge', ratio, 1.))
        fraction = cx.select(active, ratio, 0.)
        temp = op('add', start, op('mul', width, fraction))
        cx.issue('copy_if', temp, end, op('ge', fraction, 1.))
        cx.issue('copy_if', temp, op('mul', energy, inv_solid), op('lt', excess, 0.))
        increment = cx.select(op('greater', above, zero), op('mul', above, inv_liquid), 0.)
        return cx.select(active, op('add', temp, increment), 0.), fraction

    below, above = op('greater', start, state), op('greater', state, end)
    progress = op('mul', op('sub', state, start), inverse(width, interval))
    cx.issue('copy_if', progress, one, op('ge', op('sub', state, end), 0.))
    phase = cx.select(interval, progress, cx.select(melting, fields['plateau_fraction'], 0.))
    cx.issue('copy_if', phase, zero, below)
    cx.issue('copy_if', phase, one, above)
    phase = cx.select(active, phase, 0.)
    extra = cx.select(above, op('sub', state, end), 0.)
    energy = _sum(cx, [lower, op('mul', span, phase), op('mul', upper_cap, extra)])
    cx.issue('copy_if', energy, op('mul', lower_cap, state), below)
    initial_temp, initial_phase = recover(state)
    mode = fields['from_enthalpy']
    energy = cx.select(mode, state, energy)
    temperature = cx.select(mode, initial_temp, state)
    fraction = cx.select(mode, initial_phase, phase)
    valid = op('greater', geometry.cols(0), op('fill', solid, 0.))

    def centroid(values):
        corners = [gather_static(cx, values, indices) for indices in tets.T]
        return cx.select(valid, op('scale', _sum(cx, corners), .25), 0.)

    def mix(left, right, ratio):
        complement = op('sub', op('fill', ratio, 1.), ratio)
        return cx.select(valid, op('add', op('mul', complement, left), op('mul', ratio, right)), 0.)

    conductivity = mix(cold, hot, centroid(fraction))
    power, face, nodal = _flow(cx, nodes, faces, geometry, area, temperature, conductivity)
    element = cx.temp(len(nodes), 4)
    for row, corners in enumerate(np.argsort(np.argsort(tets, axis=1), axis=1).tolist()):
        for col, index in enumerate(corners):
            cx.issue('copy', element.rows(row, 1).cols(col), power[index].rows(row, 1))
    source = cx.select(active, fields['external_heat'], 0.)
    heat = op('add', op('mul_rows', nodal, fields['dt']), source)
    fixed = fields['fixed']
    reaction = cx.select(fixed, op('neg', heat), 0.)
    net = op('add', op('mul', _total(cx, face), fields['dt']), _total(cx, op('add', source, reaction)))
    updated = cx.select(fixed, energy, op('add', energy, heat))
    final, liquid_fraction = recover(updated)
    unchanged = op('add', fixed, op('mul', op('le', heat, 0.), op('ge', heat, 0.)))
    cx.issue('copy_if', final, temperature, unchanged)
    cx.issue('copy_if', liquid_fraction, fraction, unchanged)
    ratio = centroid(liquid_fraction)
    return (energy, temperature, fraction, element, face, heat, reaction, net, updated, final, liquid_fraction,
            ratio, mix(cold, hot, ratio), mix(solid, liquid, ratio))


class PhaseKernel(Kernel):
    def inputs(self, solid_capacity, liquid_capacity, latent_heat, solidus, liquidus, solid_conductivity,
               liquid_conductivity, dt, *, enthalpy=None, temperature=None, plateau_fraction=0,
               external_heat=0, heat_flux=0, convection=0, ambient=0, fixed=False):
        if (enthalpy is None) == (temperature is None):
            raise ValueError('supply exactly one of temperature and enthalpy')
        state = temperature if enthalpy is None else enthalpy
        if state.ndim != 2 or state.shape[1] != self.node_count:
            raise ValueError('expected state (env, node)')
        if state.dtype != np.float32 or np.asarray(fixed).dtype != np.bool_:
            raise TypeError('expected float32 state and boolean fixed mask')
        values = (solid_capacity, liquid_capacity, latent_heat, solid_conductivity, liquid_conductivity,
                  solidus, liquidus, state, enthalpy is not None, plateau_fraction if enthalpy is None else 0,
                  external_heat, fixed, heat_flux, convection, ambient, dt)
        data = SimpleNamespace(nenv=len(state))
        for name, value in zip(self.reads, values, strict=True):
            rows = len(self.faces) if name in _FACE else self.node_count
            if name in _MATERIAL:
                rows = len(self.invalid_tets)
            shape = (len(state),) if name == 'dt' else (len(state), rows)
            field = np.broadcast_to(np.asarray(value, np.float32), shape)
            if not np.isfinite(field).all():
                raise ValueError('expected finite thermal inputs')
            setattr(data, name, field if rows else np.zeros((len(state), 1), np.float32))
        if ((data.solidus > data.liquidus).any() or (data.dt < 0).any() or (data.convection < 0).any()
                or (data.plateau_fraction < 0).any() or (data.plateau_fraction > 1).any()
                or any((getattr(data, name) < 0).any() for name in _MATERIAL[2:])
                or (len(self.invalid_tets) and any((getattr(data, name) <= 0).any() for name in _MATERIAL[:2]))):
            raise ValueError('invalid thermal parameters')
        return data

    def evaluate(self, data, launch):
        """Batch the same physical kernel for either simulation backend."""
        batches = [launch(*args) for args in self.batches(data)]
        fields = []
        for index, name in enumerate(self.writes):
            rows = self.node_count
            if name in ('element_power', 'element_fraction', 'conductivity', 'heat_capacity'):
                rows = len(self.invalid_tets)
            elif name == 'face_power':
                rows = len(self.faces)
            tail = () if name == 'net_heat' else (rows, 4) if name == 'element_power' else (rows,)
            if not batches or not rows:
                fields.append(np.empty((data.nenv, *tail), np.float32))
            else:
                fields.append(np.concatenate([batch[index] for batch in batches]).reshape(-1, *tail)[:data.nenv])
        return FemPhaseEnthalpy(self.invalid_tets.copy(), self.faces.copy(), *fields)

    def run(self, *args, **kwargs):
        return self.evaluate(self.inputs(*args, **kwargs), self.simulate_batch)


def build(reference, tets, G=1):
    nodes, invalid, faces, geometry, area = _mesh(reference, tets)
    if not len(reference):
        raise ValueError('expected a nonempty reference mesh')
    if not len(nodes):
        nodes = tets = np.zeros((1, 4), np.int64)
        geometry = np.zeros((1, 11), np.float32)
    if not len(area):
        area = np.zeros((1, 1), np.float32)
    cx = Context(G)
    for name in BINDING.reads:
        rows = len(nodes) if name in _MATERIAL else len(area) if name in _FACE else len(reference)
        cx.fields[name] = cx.temp(1 if name == 'dt' else rows, 1)
    basis, surface = cx.temp(*geometry.shape), cx.temp(*area.shape)
    outputs = tuple(tile.slot for tile in emit(cx, nodes, tets, faces, basis, surface))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    basis_id, area_id = basis.slot, surface.slot
    coefficients = np.broadcast_to(geometry, shapes[basis_id]).copy()
    areas = np.broadcast_to(area, shapes[area_id]).copy()
    cx.instructions['DMA'] = len(BINDING.reads) + 2 + len(outputs)

    @nki.jit
    def kernel(solid, liquid, latent, cold, hot, start, end, state, mode, plateau, source, fixed, flux, conv, air, dt):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        inputs = (solid, liquid, latent, cold, hot, start, end, state, mode, plateau,
                  source, fixed, flux, conv, air, dt)
        for index, value in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=value)
        nisa.dma_copy(dst=slots[basis_id], src=_conv.shared_constant(coefficients))
        nisa.dma_copy(dst=slots[area_id], src=_conv.shared_constant(areas))
        execute_ops(slots, ops)
        result = []
        for index in outputs:
            target = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[index])
            result.append(target)
        return tuple(result)

    program = PhaseKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                          kernel, shapes[:len(BINDING.reads)])
    program.invalid_tets, program.faces, program.node_count = invalid, faces, len(reference)
    return program


def fem_phase_enthalpy(reference, tets, *args, G=1, **kwargs):
    return build(reference, tets, G).run(*args, **kwargs)
