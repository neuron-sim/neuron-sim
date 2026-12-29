"""Quadratic PIC and ordered cloth contacts in one resident NKI program."""

from contextlib import contextmanager
from dataclasses import dataclass
from itertools import product
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import NODE_TINY
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding, make_data_class

BINDING = Binding(
    'mpm_cloth_exchange',
    ('position', 'mass', 'velocity', 'valid', 'cloth_position', 'cloth_velocity', 'cloth_mass',
     'fixed', 'barycentric', 'friction', 'normal_limit'),
    ('sample_position', 'sample_velocity', 'sample_normal', 'sample_impulse', 'grid_mass',
     'grid_momentum', 'grid_impulse', 'grid_velocity', 'node_impulse', 'reaction', 'cloth_velocity',
     'particle_velocity', 'particle_valid', 'sample_valid'),
)
ExchangeData = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))


@dataclass(frozen=True)
class Model:
    nparticle: int
    nvertex: int
    origin: tuple
    spacing: float | tuple
    grid_shape: tuple
    face: tuple
    sample_face: tuple


def _output_shapes(model):
    samples, nodes = len(model.sample_face), prod(model.grid_shape)
    return ((samples, 3),) * 4 + ((nodes,),) + ((nodes, 3),) * 3 + ((model.nvertex, 3),) * 3 + (
        (model.nparticle, 3), (model.nparticle,), (samples,))


def prepare(position, mass, velocity, valid, origin, spacing, grid_shape, cloth_position, cloth_velocity,
            cloth_mass, fixed, face, sample_face, barycentric, friction, normal_limit=np.inf):
    """Pack arrays for build(model).simulate(data); only topology and lattice are static."""
    count, particles = mass.shape
    vertices, samples = cloth_mass.shape[1], len(sample_face)
    if valid.dtype != np.bool_ or fixed.dtype != np.bool_:
        raise TypeError('expected boolean valid and fixed')
    if (~fixed & (cloth_mass <= 0)).any():
        raise ValueError('free cloth vertices require positive mass')
    model = Model(particles, vertices, origin, spacing, grid_shape, face, sample_face)
    fields = dict(position=position, mass=mass, velocity=velocity, valid=valid, cloth_position=cloth_position,
                  cloth_velocity=cloth_velocity, cloth_mass=cloth_mass, fixed=fixed)
    for name, value, tail in (('barycentric', barycentric, (samples, 3)), ('friction', friction, (samples,)),
                              ('normal_limit', normal_limit, (samples,))):
        fields[name] = np.broadcast_to(np.asarray(value, np.float32), (count, *tail))
    for name, tail in zip(BINDING.writes, _output_shapes(model), strict=True):
        if name not in fields:
            fields[name] = np.empty((count, *tail), bool if name.endswith('_valid') else np.float32)
    return model, ExchangeData(count, np.float32, **fields)


@contextmanager
def _scratch(cx):
    live = set(range(len(cx.shapes))) - cx.free
    yield
    for slot in sorted(set(range(len(cx.shapes))) - cx.free - live):
        rows, width = cx.shapes[slot][2:]
        cx.release(_conv.Tile(slot, 0, rows, 0, width))


def _positive(cx, value, floor=0.):
    return cx.binary('greater', value, cx.binary('fill', value, floor))


def _inverse(cx, value, mask):
    return emit_recip_or(cx, value, mask, 0., seed=lambda ctx, src: ctx.binary('recip_exact', src), steps=0)


def _unit_factor(cx, squared):
    safe = cx.select(_positive(cx, squared), squared, 1.)
    return emit_rsqrt(cx, safe, seed=lambda ctx, src: ctx.binary('rsqrt_exact', src), steps=0)


def _sum(cx, column, grid_shape):
    """Reduce short grid lines along z, x, then y, retaining the environment axes."""
    nx, ny, _ = grid_shape
    total = cx.temp(1, 1)
    with _scratch(cx):
        plane = cx.temp(nx * ny, 1)
        line = cx.temp(ny, 1)
        for source, target, transpose in ((column, plane, False), (plane, line, True), (line, total, False)):
            cx.ops.append(('grid_sum', target.ref(), source.ref(), transpose))
            cx.instructions['Vector'] += 1
    return total


def _interpolate(cx, weights, values):
    total = cx.temp(1, 1)
    with _scratch(cx):
        terms = cx.binary('mul', weights, values)
        ones = cx.binary('fill', terms, 1.)
        prefix = cx.temp(*terms.shape)
        cx.ops.append(('prefix', prefix.ref(), terms.ref(), ones.ref()))
        cx.instructions['Vector'] += cx.G
        cx.issue('copy', total, prefix.rows(terms.shape[0] - 1, 1))
    return total


def _dot(cx, left, right):
    terms = [cx.binary('mul', first, second) for first, second in zip(left, right, strict=True)]
    return cx.binary('add', cx.binary('add', terms[0], terms[1]), terms[2])


def _weights(cx, point, active, coords, axes):
    weights = cx.temp(coords.shape[0], 1)
    with _scratch(cx):
        ones = cx.binary('fill', weights, 1.)
        cx.issue('mul_rows', weights, ones, active)
        for axis, (start, step) in enumerate(axes):
            with _scratch(cx):
                value = cx.select(active, point.cols(axis), start)
                cx.issue('offset', value, value, -start)
                cx.issue('scale', value, value, 1. / step)
                delta = cx.binary('sub', cx.binary('mul_rows', ones, value), coords.cols(axis))
                distance = cx.binary('abs', delta)
                center = cx.binary('offset', cx.binary('scale', cx.binary('mul', delta), -1.), .75)
                edge = cx.binary('offset', distance, -1.5)
                tail = cx.binary('scale', cx.binary('mul', edge), .5)
                basis = cx.select(cx.binary('lt', distance, .5), center, tail)
                inside = cx.select(cx.binary('lt', distance, 1.5), basis, 0.)
                cx.issue('mul', weights, weights, inside)
    return weights


def _surface(cx, nodes, shape, point, speed, normal):
    vertices = [cx.fields['cloth_position'].rows(node, 1) for node in nodes]
    velocities = [cx.fields['cloth_velocity'].rows(node, 1) for node in nodes]
    for axis in range(3):
        for dst, source in ((point, vertices), (speed, velocities)):
            cx.issue('copy', dst.cols(axis), _dot(cx, shape, [row.cols(axis) for row in source]))
    first, second = [cx.binary('sub', vertex, vertices[0]) for vertex in vertices[1:]]
    area = []
    for left, right in ((1, 2), (2, 0), (0, 1)):
        area.append(cx.binary('sub', cx.binary('mul', first.cols(left), second.cols(right)),
                              cx.binary('mul', first.cols(right), second.cols(left))))
    squared = _dot(cx, area, area)
    factor = _unit_factor(cx, squared)
    for axis in range(3):
        cx.issue('mul', normal.cols(axis), area[axis], factor)
    return _positive(cx, squared)


def _response(cx, relative, normal, effective, bound, friction, impulse):
    direction = [normal.cols(axis) for axis in range(3)]
    slip = _dot(cx, relative, direction)
    tangent = [cx.binary('sub', value, cx.binary('mul', slip, axis))
               for value, axis in zip(relative, direction, strict=True)]
    raw = cx.binary('mul', effective, slip)
    lower = cx.binary('scale', bound, -1.)
    clipped = cx.select(cx.binary('greater', raw, bound), bound, raw)
    push = cx.select(cx.binary('greater', lower, raw), lower, clipped)
    cone = cx.binary('mul', friction, cx.binary('abs', push))
    limit = cx.binary('mul', cone, _unit_factor(cx, _dot(cx, tangent, tangent)))
    scale = cx.select(cx.binary('greater', effective, limit), limit, effective)
    for axis in range(3):
        cx.issue('add', impulse.cols(axis), cx.binary('mul', push, direction[axis]),
                 cx.binary('mul', scale, tangent[axis]))


def _exchange(cx, sample, nodes, coords, axes, grid_shape, occupied, grid_inv, cloth_inv):
    fields = cx.fields
    point, speed, normal, impulse = [fields[name].rows(sample, 1) for name in BINDING.writes[:4]]
    shape = [fields['barycentric'].rows(sample, 1).cols(axis) for axis in range(3)]
    active = _surface(cx, nodes, shape, point, speed, normal)
    valid = fields['sample_valid'].rows(sample, 1)
    if coords is None:
        cx.issue('fill', valid, valid, 0.)
        cx.issue('fill', impulse, impulse, 0.)
        return
    weights = _weights(cx, point, active, coords, axes)
    cx.issue('mul', weights, weights, occupied)
    total = _sum(cx, weights, grid_shape)
    supported = _positive(cx, total)
    cx.issue('copy', valid, supported)
    cx.issue('mul_rows', weights, weights, _inverse(cx, total, supported))
    scaled = cx.binary('mul', weights, grid_inv)
    mobility = _sum(cx, cx.binary('mul', weights, scaled), grid_shape)
    inverses = [cloth_inv.rows(node, 1) for node in nodes]
    cloth = _dot(cx, [cx.binary('mul', value) for value in shape], inverses)
    effective = _inverse(cx, cx.binary('add', mobility, cloth), supported)
    grid = fields['grid_velocity']
    relative = []
    for axis in range(3):
        difference = cx.temp(*weights.shape)
        cx.ops.append(('relative', difference.ref(), grid.cols(axis).ref(), speed.cols(axis).ref()))
        cx.instructions['Vector'] += 1
        cx.issue('mul', difference, difference, weights)
        relative.append(_sum(cx, difference, grid_shape))
        cx.release(difference)
    _response(cx, relative, normal, effective, fields['normal_limit'].rows(sample, 1),
              fields['friction'].rows(sample, 1), impulse)
    for axis in range(3):
        component = impulse.cols(axis)
        for dest, factor in ((fields['grid_impulse'], weights), (grid, scaled)):
            target = dest.cols(axis)
            cx.issue('sub', target, target, cx.binary('mul_rows', factor, component))
        for node, fraction, inverse in zip(nodes, shape, inverses, strict=True):
            share = cx.binary('mul', fraction, component)
            target = fields['node_impulse'].rows(node, 1).cols(axis)
            cx.issue('add', target, target, share)
            velocity = fields['cloth_velocity'].rows(node, 1).cols(axis)
            change = cx.binary('mul', inverse, share)
            cx.issue('copy_if', velocity, cx.binary('add', velocity, change), cx.binary('abs', change))


def emit(cx, model, coords):
    fields = cx.fields
    axes = tuple(zip(map(float, model.origin), map(float, np.broadcast_to(model.spacing, (3,))), strict=True))
    for name in ('grid_mass', 'grid_momentum', 'grid_impulse', 'node_impulse', 'particle_velocity'):
        if name in fields:
            cx.issue('fill', fields[name], fields[name], 0.)
    active = cx.select(fields['valid'], _positive(cx, fields['mass']), 0.)
    cx.issue('copy', fields['particle_valid'], active)
    stencils = []
    grid_inv = occupied = None
    if coords is not None:
        for particle in range(model.nparticle):
            mask = active.rows(particle, 1)
            weights = _weights(cx, fields['position'].rows(particle, 1), mask, coords, axes)
            stencils.append(weights)
            with _scratch(cx):
                mass = cx.select(mask, fields['mass'].rows(particle, 1), 0.)
                amount = cx.binary('mul_rows', weights, mass)
                cx.issue('add', fields['grid_mass'], fields['grid_mass'], amount)
                for axis in range(3):
                    speed = cx.select(mask, fields['velocity'].rows(particle, 1).cols(axis), 0.)
                    target = fields['grid_momentum'].cols(axis)
                    cx.issue('add', target, target, cx.binary('mul_rows', amount, speed))
        # a node at or below the smallest normal float32 is empty (mpm_grid_update.static.held): its reciprocal is inf
        occupied = _positive(cx, fields['grid_mass'], NODE_TINY)
        grid_inv = _inverse(cx, fields['grid_mass'], occupied)
        for axis in range(3):
            cx.issue('mul', fields['grid_velocity'].cols(axis), fields['grid_momentum'].cols(axis), grid_inv)
    cloth_inv = _inverse(cx, fields['cloth_mass'], _positive(cx, fields['cloth_mass']))
    zero = cx.binary('fill', cloth_inv, 0.)
    cx.issue('copy_if', cloth_inv, zero, fields['fixed'])
    for sample, face in enumerate(model.sample_face):
        with _scratch(cx):
            _exchange(cx, sample, tuple(map(int, model.face[face])), coords, axes, model.grid_shape,
                      occupied, grid_inv, cloth_inv)
    for axis in range(3):
        opposite = cx.binary('scale', fields['node_impulse'].cols(axis), -1.)
        cx.issue('copy', fields['reaction'].cols(axis), cx.select(fields['fixed'], opposite, 0.))
        for particle, weights in enumerate(stencils):
            with _scratch(cx):
                value = _interpolate(cx, weights, fields['grid_velocity'].cols(axis))
                cx.issue('copy', fields['particle_velocity'].rows(particle, 1).cols(axis), value)


def _execute(slots, ops):
    for instruction in ops:
        op, dst, src, right = instruction
        if op == 'prefix':
            target, source, ones = [_conv._view(slots, ref) for ref in (dst, src, right)]
            for group in range(target.shape[1]):
                nisa.tensor_tensor_scan(dst=target[:, group, :, 0], data0=ones[:, group, :, 0],
                                        data1=source[:, group, :, 0], initial=0., op0=nl.multiply, op1=nl.add)
        elif op == 'grid_sum':
            target = _conv._view(slots, dst)
            groups, rows = target.shape[1:3]
            source = slots[src[0]]
            width = source.shape[2] // rows
            if right:
                view = source.reshape((128, groups, width, rows)).permute((0, 1, 3, 2))
            else:
                view = source.reshape((128, groups, rows, width))
            nisa.tensor_reduce(dst=target, data=view, axis=(3,), op=nl.add, engine=nisa.vector_engine)
        elif op == 'relative':
            target = _conv._view(slots, dst)
            velocity = _conv._view(slots, right).broadcast(2, target.shape[2])
            nisa.tensor_tensor(dst=target, data1=_conv._view(slots, src), data2=velocity,
                               op=nl.subtract, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def build(m, G=1):
    cx = _conv.Context(G)
    particles, vertices, samples, nodes = m.nparticle, m.nvertex, len(m.sample_face), prod(m.grid_shape)
    if len(m.grid_shape) != 3 or min(m.grid_shape) < 0 or min(particles, vertices, samples) < 1:
        raise ValueError('expected xyz grid and positive particle, vertex and sample counts')
    inputs = ((particles, 3), (particles, 1), (particles, 3), (particles, 1), (vertices, 3), (vertices, 3),
              (vertices, 1), (vertices, 1), (samples, 3), (samples, 1), (samples, 1))
    outputs = tuple(tail if len(tail) == 2 else (*tail, 1) for tail in _output_shapes(m))
    bits = ('valid', 'fixed', 'particle_valid', 'sample_valid')
    for name, tail in zip(BINDING.reads + BINDING.writes, inputs + outputs, strict=True):
        if tail[0] and name not in cx.fields:
            cx.fields[name] = cx.temp(*tail, nl.int32 if name in bits else nl.float32)
    coords = cx.temp(nodes, 3) if nodes else None
    constants = []
    if nodes:
        indices = np.array(list(product(*(range(size) for size in m.grid_shape))), np.float32)
        constants.append((coords.slot, np.broadcast_to(indices, cx.shapes[coords.slot]).copy()))
    emit(cx, m, coords)
    names = tuple(name for name in BINDING.writes if name in cx.fields)
    indices = tuple(cx.fields[name].slot for name in names)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(constants) + len(names)

    @nki.jit
    def kernel(position, mass, velocity, valid, cloth_position, cloth_velocity, cloth_mass, fixed,
               barycentric, friction, normal_limit):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((position, mass, velocity, valid, cloth_position, cloth_velocity,
                                        cloth_mass, fixed, barycentric, friction, normal_limit)):
            nisa.dma_copy(dst=slots[index], src=source)
        for slot, values in constants:
            nisa.dma_copy(dst=slots[slot], src=_conv.shared_constant(values))
        _execute(slots, ops)
        results = []
        for index in indices:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    types = tuple(np.int32 if name in bits else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], types, output_names=names)
