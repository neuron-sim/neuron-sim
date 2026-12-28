"""One explicit MPM/FEM thermal step with static topology and runtime bindings."""

from operator import index

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import NODE_TINY
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding, make_data_class

BINDING = Binding(
    'mpm_fem_heat_exchange',
    ('mass', 'specific_heat', 'temperature', 'valid', 'node_index', 'weight', 'neighbor_valid',
     'grid_position', 'face_index', 'barycentric', 'fem_position', 'fem_capacity', 'fem_temperature',
     'spacing', 'conductance', 'dt', 'fixed'),
    ('grid_capacity', 'grid_heat', 'grid_temperature', 'surface_position', 'surface_temperature',
     'coverage', 'exchange_heat', 'grid_change', 'grid_heat_new', 'grid_temperature_new', 'fem_heat',
     'fixed_heat', 'fem_temperature', 'particle_temperature'),
)
_INTEGER = {'valid', 'node_index', 'neighbor_valid', 'face_index', 'fixed'}
_Data = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, left, right = instruction
        if kind == 'expand':
            target, source = _conv._view(slots, dest), _conv._view(slots, left)
            if source.shape[2] != target.shape[2]:
                source = source.broadcast(2, target.shape[2])
            if source.shape[3] != target.shape[3]:
                source = source.broadcast(3, target.shape[3])
            nisa.tensor_copy(dst=target, src=source, engine=nisa.vector_engine)
        elif kind == 'total':
            nisa.tensor_reduce(dst=_conv._view(slots, dest), data=_conv._view(slots, left),
                               op=nl.add, axis=(2, 3), engine=nisa.vector_engine)
        elif kind == 'equal_index':
            nisa.tensor_scalar(dst=_conv._view(slots, dest), data=_conv._view(slots, left),
                               op0=nl.equal, operand0=right, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def emit(cx, faces):
    """Return resident output tiles; the input FEM temperature remains live until commit."""
    fields = cx.fields
    particles, neighbors = fields['weight'].shape
    nodes = fields['grid_position'].shape[0]
    samples = fields['face_index'].shape[0]
    vertices = fields['fem_capacity'].shape[0]
    scratch = []

    def keep(tile):
        scratch.append(tile)
        return tile

    def op(kind, left, right=None):
        return keep(cx.binary(kind, left, right))

    def custom(kind, source, shape, value=None):
        target = keep(cx.temp(*shape))
        cx.ops.append((kind, target.ref(), source.ref(), value))
        cx.instructions['Vector'] += 1
        return target

    def expand(source, rows, width=1):
        return custom('expand', source, (rows, width))

    def total(source):
        return custom('total', source, (1, 1))

    def positive(source, floor=0.):
        return op('le', op('le', source, floor), 0.)

    def inverse(source, floor=0.):
        return keep(emit_recip_or(cx, source, positive(source, floor), 0.,
                                  seed=lambda ctx, value: ctx.binary('recip_exact', value), steps=0))

    def retain(*tiles):
        for tile in scratch:
            if tile not in tiles:
                cx.release(tile)
        scratch[:] = tiles

    def zeros(rows, width=1):
        tile = keep(cx.temp(rows, width))
        cx.issue('fill', tile, tile, 0.)
        return tile

    def accumulate(target, term):
        cx.issue('add', target, target, term)

    def update(original, delta):
        changed = op('mask_bits', delta, 0x7fffffff)
        return keep(cx.select(changed, op('add', original, delta), original))

    mass, specific = fields['mass'], fields['specific_heat']
    live = op('mul', positive(mass), positive(specific))
    live = keep(cx.select(fields['valid'], live, 0.))
    weights = keep(cx.select(fields['neighbor_valid'], fields['weight'], 0.))
    weights = keep(cx.select(op('mul', positive(weights), expand(live, particles, neighbors)), weights, 0.))
    sums = keep(cx.temp(particles, 1))
    cx.issue('sum_cols', sums, weights)
    fractions = op('mul', weights, expand(inverse(sums), particles, neighbors))
    portions = op('mul', fractions, expand(op('mul', mass, specific), particles, neighbors))
    energy = op('mul', portions, expand(fields['temperature'], particles, neighbors))
    capacity, heat = zeros(nodes), zeros(nodes)
    matches = []
    for node in range(nodes):
        match = custom('equal_index', fields['node_index'], fractions.shape, node)
        matches.append(match)
        for dest, values in ((capacity, portions), (heat, energy)):
            cx.issue('copy', dest.rows(node, 1), total(op('mul', match, values)))
    # a node capacity at or below the smallest normal float32 is empty (mpm_grid_update.static.held): its reciprocal
    # is inf
    grid_inverse = inverse(capacity, NODE_TINY)
    initial = op('mul', heat, grid_inverse)
    retain(capacity, heat, initial, grid_inverse, fractions, *matches)

    fixed, solid = fields['fixed'], fields['fem_capacity']
    free = op('le', fixed, 0.)
    blocked = op('mul', free, op('le', solid, 0.))
    basis = [zeros(samples) for _ in range(vertices)]
    usable = zeros(samples)
    for number, face in enumerate(faces):
        selected = custom('equal_index', fields['face_index'], (samples, 1), number)
        triangle = [fields['fem_position'].rows(vertex, 1) for vertex in face]
        first, second = [op('sub', point, triangle[0]) for point in triangle[1:]]
        area = zeros(1)
        for axis, other in ((1, 2), (2, 0), (0, 1)):
            component = op('sub', op('mul', first.cols(axis), second.cols(other)),
                           op('mul', first.cols(other), second.cols(axis)))
            accumulate(area, op('abs', component))
        accumulate(usable, op('mul', selected, expand(positive(area), samples)))
        for corner, vertex in enumerate(face):
            accumulate(basis[vertex], keep(cx.select(selected, fields['barycentric'].cols(corner), 0.)))

    position, surface = zeros(samples, 3), zeros(samples)
    for vertex, column in enumerate(basis):
        invalid = op('mul', column, expand(blocked.rows(vertex, 1), samples))
        cx.issue('mul', usable, usable, op('le', invalid, 0.))
        coords = expand(fields['fem_position'].rows(vertex, 1), samples, 3)
        accumulate(position, op('mul', expand(column, samples, 3), coords))
        accumulate(surface, op('mul', column, expand(fields['fem_temperature'].rows(vertex, 1), samples)))

    coverage = zeros(samples, nodes)
    radius_inverse = expand(inverse(fields['spacing']), samples, 3)
    for node in range(nodes):
        center = expand(fields['grid_position'].rows(node, 1), samples, 3)
        distance = op('mul', op('abs', op('sub', center, position)), radius_inverse)
        hats = op('offset', op('scale', distance, -1.), 1.)
        tent = keep(cx.select(positive(hats), hats, 0.))
        overlap = op('mul', usable, expand(positive(capacity.rows(node, 1), NODE_TINY), samples))
        for axis in range(3):
            cx.issue('mul', overlap, overlap, tent.cols(axis))
        cx.issue('copy', coverage.cols(node), overlap)

    retain(capacity, heat, initial, grid_inverse, fractions, *matches, *basis, free, position, surface, coverage)

    strength = op('mul', fields['conductance'], expand(fields['dt'], samples))
    coefficient = op('mul', coverage, expand(strength, samples, nodes))
    active = positive(coefficient)

    def to_grid(edges):
        result = zeros(nodes)
        for node in range(nodes):
            cx.issue('copy', result.rows(node, 1), total(edges.cols(node)))
        return result

    def to_solid(edges):
        sums = keep(cx.temp(samples, 1))
        cx.issue('sum_cols', sums, edges)
        result = zeros(vertices)
        for vertex, column in enumerate(basis):
            cx.issue('copy', result.rows(vertex, 1), total(op('mul', column, sums)))
        return result

    grid_load = op('mul', to_grid(active), grid_inverse)
    solid_inverse = op('mul', free, inverse(solid))
    response = op('mul', to_solid(active), solid_inverse)
    point_load = zeros(samples)
    for vertex, column in enumerate(basis):
        accumulate(point_load, op('mul', column, expand(response.rows(vertex, 1), samples)))
    denominator, difference = zeros(samples, nodes), zeros(samples, nodes)
    for node in range(nodes):
        cx.issue('add', denominator.cols(node), point_load, expand(grid_load.rows(node, 1), samples))
        cx.issue('sub', difference.cols(node), surface, expand(initial.rows(node, 1), samples))
    limit = inverse(denominator)
    bounded = keep(cx.select(op('greater', coefficient, limit), limit, coefficient))
    exchange = op('mul', bounded, difference)
    change = to_grid(exchange)
    fem_heat = op('sub', zeros(vertices), to_solid(exchange))
    external = keep(cx.select(fixed, op('neg', fem_heat), 0.))
    updated = update(fields['fem_temperature'], op('mul', fem_heat, solid_inverse))
    delta = op('mul', change, grid_inverse)
    gathered = zeros(particles, neighbors)
    for node, match in enumerate(matches):
        accumulate(gathered, op('mul', match, expand(delta.rows(node, 1), particles, neighbors)))
    increment = keep(cx.temp(particles, 1))
    cx.issue('sum_cols', increment, op('mul', gathered, fractions))
    outputs = (capacity, heat, initial, position, surface, coverage, exchange, change,
               op('add', heat, change), op('add', initial, delta), fem_heat, external, updated,
               update(fields['temperature'], increment))
    retain(*outputs)
    fields.update(zip(BINDING.writes, outputs, strict=True))
    return outputs


def build(m=None, G=1, *, faces, nparticle, nneighbor, ngrid, nsample, nfem):
    """Specialize mesh topology and positive dimensions, never environment data."""
    topology = tuple(tuple(map(index, face)) for face in faces)
    sizes = (nparticle, nneighbor, ngrid, nsample, nfem)
    if any(type(size) is not int or size < 1 for size in sizes):
        raise ValueError('expected positive dimensions')
    if any(len(face) != 3 or not all(0 <= vertex < nfem for vertex in face) for face in topology):
        raise ValueError('invalid triangle topology')
    if m is not None:
        return m.cache((__name__, G, topology, sizes), lambda: build(
            G=G, faces=topology, nparticle=nparticle, nneighbor=nneighbor, ngrid=ngrid, nsample=nsample, nfem=nfem))
    cx = _conv.Context(G)
    stencil = (nparticle, nneighbor)
    tails = ((nparticle, 1),) * 4 + (stencil,) * 3 + (
        (ngrid, 3), (nsample, 1), (nsample, 3), (nfem, 3), (nfem, 1), (nfem, 1),
        (1, 3), (nsample, 1), (1, 1), (nfem, 1))
    for name, tail in zip(BINDING.reads, tails, strict=True):
        cx.fields[name] = cx.temp(*tail, nl.int32 if name in _INTEGER else nl.float32)
    results = tuple(tile.slot for tile in emit(cx, topology))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(tails) + len(results)

    @nki.jit
    def kernel(mass, specific_heat, temperature, valid, node_index, weight, neighbor_valid, grid_position,
               face_index, barycentric, fem_position, fem_capacity, fem_temperature, spacing, conductance, dt, fixed):
        sources = (mass, specific_heat, temperature, valid, node_index, weight, neighbor_valid, grid_position,
                   face_index, barycentric, fem_position, fem_capacity, fem_temperature, spacing, conductance,
                   dt, fixed)
        slots = [nl.ndarray(shape, dtypes[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, source in enumerate(sources):
            nisa.dma_copy(dst=slots[num], src=source)
        _execute(slots, ops)
        outputs = [nl.ndarray(shapes[num], nl.float32, buffer=nl.shared_hbm) for num in results]
        for num, slot in enumerate(results):
            nisa.dma_copy(dst=outputs[num], src=slots[slot])
        return tuple(outputs)

    types = tuple(np.int32 if name in _INTEGER else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(tails)], types)


def mpm_fem_heat_exchange(mass, specific_heat, temperature, valid, node_index, weight, neighbor_valid,
                          grid_position, faces, face_index, barycentric, fem_position, fem_capacity,
                          fem_temperature, spacing, conductance, dt, *, fixed=False):
    """The reference's call on the kernel: the same arguments, broadcast as the reference broadcasts them.

    Returns ``{output: array}`` with the fields of the reference's result, in float32 and the reference's shapes.
    """
    temperature = np.asarray(temperature, np.float32)
    weight = np.asarray(weight, np.float32)
    grid_position = np.asarray(grid_position, np.float32)
    face_index = np.asarray(face_index)
    fem_temperature = np.asarray(fem_temperature, np.float32)
    nenv, nparticle = temperature.shape
    nneighbor, ngrid, nfem = weight.shape[2], grid_position.shape[1], fem_temperature.shape[1]
    nsample = face_index.shape[1]

    def field(value, tail, dtype=np.float32):
        return np.broadcast_to(np.asarray(value, dtype), (nenv, *tail))

    particle, stencil, sample = (nparticle,), (nparticle, nneighbor), (nsample,)
    fields = dict(
        mass=field(mass, particle), specific_heat=field(specific_heat, particle), temperature=temperature,
        valid=field(valid, particle, bool), node_index=field(node_index, stencil, np.int32), weight=weight,
        neighbor_valid=field(neighbor_valid, stencil, bool), grid_position=grid_position,
        face_index=field(face_index, sample, np.int32), barycentric=field(barycentric, (nsample, 3)),
        fem_position=field(fem_position, (nfem, 3)), fem_capacity=field(fem_capacity, (nfem,)),
        fem_temperature=fem_temperature, spacing=np.broadcast_to(np.asarray(spacing, np.float32), (nenv, 3)),
        conductance=field(conductance, sample), dt=field(dt, ()), fixed=field(fixed, (nfem,), bool))
    tails = {'surface_position': (nsample, 3), 'surface_temperature': sample, 'coverage': (nsample, ngrid),
             'exchange_heat': (nsample, ngrid), 'fem_heat': (nfem,), 'fixed_heat': (nfem,)}
    for name in BINDING.writes:
        if name not in fields:
            fields[name] = np.empty((nenv, *tails.get(name, (ngrid,))), np.float32)
    fields['particle_temperature'] = np.empty((nenv, nparticle), np.float32)
    kernel = build(faces=np.asarray(faces), nparticle=nparticle, nneighbor=nneighbor, ngrid=ngrid, nsample=nsample,
                   nfem=nfem)
    result = kernel.simulate(_Data(nenv, np.float32, **fields))
    return {name: getattr(result, name) for name in BINDING.writes}
