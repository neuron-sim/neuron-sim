"""Resident dense-grid quadratic PIC, ordered face exchange and moving supports."""

from collections import namedtuple
from itertools import product
from math import prod
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import NODE_TINY
from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_normalize3, emit_rsqrt
from neuron_sim.types import Binding

Exchange = namedtuple('Exchange', 'sample_position sample_velocity sample_normal sample_impulse grid_mass '
                      'grid_momentum grid_impulse grid_velocity node_impulse reaction cloth_velocity particle_velocity')
Attachment = namedtuple('Attachment', 'point_position point_velocity point_force node_force anchor_force anchor_torque')
Cloth = namedtuple('Cloth', 'total_force reaction velocity position')
Rigid = namedtuple('Rigid', 'inertia inv_inertia inv_mass velocity omega xpos xquat')
Result = namedtuple('Result', 'exchange target_position target_velocity attachment body_impulse angular_impulse '
                    'particle_position particle_velocity cloth rigid')
_GROUPS = {'exchange': Exchange, 'attachment': Attachment, 'cloth': Cloth, 'rigid': Rigid}
_READS = ('position mass velocity valid origin spacing indices cloth_position cloth_velocity cloth_mass fixed '
          'barycentric friction normal_limit xpos xquat body_velocity omega body_mass inertia body_fixed '
          'weights local_offset stiffness damping active dt').split()
_WRITES = tuple(key + '.' + part if key in _GROUPS else key for key in Result._fields
                for part in (_GROUPS[key]._fields if key in _GROUPS else ('',)))
BINDING = Binding('mpm_cloth_body', tuple(_READS), _WRITES)


def _product(cx, left, right):
    rows, width = (max(pair) for pair in zip(left.shape, right.shape, strict=True))
    dest = cx.temp(rows, width)

    def pattern(tile):
        height, cols = tile.shape
        return _chol._pattern(cx, tile, rows, width, cx.shapes[tile.slot][-1] if height > 1 else 0,
                              1 if cols > 1 else 0)

    _chol._binary(cx, 'broadcast_mul', pattern(dest), pattern(left), pattern(right))
    return dest


def _sum_rows(cx, tile):
    rows, width = tile.shape
    result = cx.temp(1, width)
    _chol._binary(cx, 'rhs_sum', _chol._pattern(cx, result, width, 1, 1, 0),
                  _chol._pattern(cx, tile, width, rows, 1, cx.shapes[tile.slot][-1]), None)
    return result


def _where(cx, mask, value, other=0.):
    if mask.shape == value.shape:
        return cx.select(mask, value, other)
    result = cx.temp(*value.shape)
    if isinstance(other, _conv.Tile):
        cx.issue('copy', result, other)
    else:
        cx.issue('fill', result, result, other)
    for col in range(value.shape[1]):
        cx.issue('copy_if', result.cols(col), value.cols(col), mask)
    return result


def _positive(cx, value, floor=0.):
    return cx.binary('greater', value, cx.binary('fill', value, floor))


def _basis(cx, point, enabled, inv_spacing):
    op = cx.binary
    coord = op('mul', op('sub', point, cx.fields['origin']), inv_spacing)
    indices = cx.fields['indices']
    delta = cx.temp(*indices.shape)
    rows, width = delta.shape
    _chol._binary(cx, 'block_sub', _chol._pattern(cx, delta, rows, width, width, 1),
                  _chol._pattern(cx, indices, rows, width, width, 1),
                  _chol._pattern(cx, coord, rows, width, 0, 1))
    distance = op('abs', delta)
    inner = op('mul', distance, distance)
    cx.issue('neg', inner, inner)
    cx.issue('offset', inner, inner, .75)
    edge = op('offset', distance, -1.5)
    cx.issue('mul', edge, edge, edge)
    cx.issue('scale', edge, edge, .5)
    support, center = op('lt', distance, 1.5), op('lt', distance, .5)
    factors = cx.select(support, edge, 0.)
    cx.issue('copy_if', factors, inner, center)
    weight = op('mul', factors.cols(0), factors.cols(1))
    cx.issue('mul', weight, weight, factors.cols(2))
    result = _product(cx, weight, enabled)
    for tile in (coord, delta, distance, inner, edge, support, center, factors, weight):
        cx.release(tile)
    return result


def _interpolate(cx, field, nodes, bary):
    terms = []
    for index, node in enumerate(nodes):
        terms.append(_product(cx, field.rows(node, 1), bary.cols(index)))
    return cx.binary('add', cx.binary('add', terms[0], terms[1]), terms[2])


def _exchange(cx, corners, inverse):
    fields, op = cx.fields, cx.binary
    grid_mass, momentum = fields['exchange.grid_mass'], fields['exchange.grid_momentum']
    grid_delta, node_delta = fields['exchange.grid_impulse'], fields['exchange.node_impulse']
    for tile in (grid_mass, momentum, grid_delta, node_delta):
        cx.issue('fill', tile, tile, 0.)
    inv_spacing = emit_recip(cx, fields['spacing'])
    valid = op('mul', fields['valid'], _positive(cx, fields['mass']))
    stencils = []
    for particle in range(valid.shape[0]):
        enabled = valid.rows(particle, 1)
        weights = _basis(cx, fields['position'].rows(particle, 1), enabled, inv_spacing)
        stencils.append(weights)
        amount = _product(cx, weights, cx.select(enabled, fields['mass'].rows(particle, 1), 0.))
        velocity = _where(cx, enabled, fields['velocity'].rows(particle, 1))
        cx.issue('add', grid_mass, grid_mass, amount)
        contribution = _product(cx, amount, velocity)
        cx.issue('add', momentum, momentum, contribution)
        cx.release(contribution)
        cx.release(amount)
    # a node at or below the smallest normal float32 is empty (mpm_grid_update.static.held): its reciprocal is inf
    occupied = _positive(cx, grid_mass, NODE_TINY)
    inv_grid = emit_recip_or(cx, grid_mass, occupied, 0.)
    grid = _product(cx, momentum, inv_grid)
    updated = op('copy', fields['cloth_velocity'])
    for sample, nodes in enumerate(corners):
        bary = fields['barycentric'].rows(sample, 1)
        position = fields['cloth_position']
        point = _interpolate(cx, position, nodes, bary)
        speed = _interpolate(cx, updated, nodes, bary)
        first, second, third = (position.rows(node, 1) for node in nodes)
        area = _math.emit_cross(cx, op('sub', second, first), op('sub', third, first))
        square = _math.emit_dot3(cx, area, area)
        enabled = _positive(cx, square)
        normal = _product(cx, area, emit_rsqrt(cx, cx.select(enabled, square, 1.)))
        weights = cx.select(occupied, _basis(cx, point, enabled, inv_spacing), 0.)
        total = _sum_rows(cx, weights)
        contact = _positive(cx, total)
        weights = _product(cx, weights, emit_recip_or(cx, total, contact, 0.))
        ratio = op('mul', weights, inv_grid)
        mobility = _sum_rows(cx, op('mul', weights, ratio))
        for index, node in enumerate(nodes):
            share = bary.cols(index)
            cx.issue('add', mobility, mobility, op('mul', op('mul', share, share), inverse.rows(node, 1)))
        effective = emit_recip_or(cx, mobility, contact, 0.)
        relative = op('sub', _sum_rows(cx, _product(cx, weights, grid)), speed)
        slip = _math.emit_dot3(cx, relative, normal)
        tangent = op('sub', relative, _product(cx, slip, normal))
        limit = fields['normal_limit'].rows(sample, 1)
        push = op('mul', effective, slip)
        push = cx.select(op('greater', push, limit), limit, push)
        lower = op('neg', limit)
        push = cx.select(op('greater', lower, push), lower, push)
        cone = op('mul', fields['friction'].rows(sample, 1), op('abs', push))
        length2 = _math.emit_dot3(cx, tangent, tangent)
        scale = op('mul', cone, emit_rsqrt(cx, cx.select(_positive(cx, length2), length2, 1.)))
        scale = cx.select(op('greater', scale, effective), effective, scale)
        impulse = op('add', _product(cx, push, normal), _product(cx, scale, tangent))
        for name, value in zip(Exchange._fields[:4], (point, speed, normal, impulse), strict=True):
            cx.issue('copy', fields['exchange.' + name].rows(sample, 1), value)
        cx.issue('sub', grid_delta, grid_delta, _product(cx, weights, impulse))
        cx.issue('sub', grid, grid, _product(cx, ratio, impulse))
        for index, node in enumerate(nodes):
            share = _product(cx, bary.cols(index), impulse)
            load, current = node_delta.rows(node, 1), updated.rows(node, 1)
            cx.issue('add', load, load, share)
            change = _product(cx, inverse.rows(node, 1), share)
            cx.issue('copy_if', current, op('add', current, change), op('mask_bits', change, 0x7fffffff))
    cx.issue('copy', fields['exchange.grid_velocity'], grid)
    cx.issue('copy', fields['exchange.cloth_velocity'], updated)
    cx.issue('copy', fields['exchange.reaction'], _where(cx, fields['fixed'], op('neg', node_delta)))
    recovered = fields['particle_velocity']
    for particle, weights in enumerate(stencils):
        cx.issue('copy', recovered.rows(particle, 1), _sum_rows(cx, _product(cx, weights, grid)))
    cx.issue('copy', fields['exchange.particle_velocity'], recovered)
    advanced = op('add', fields['position'], _product(cx, fields['dt'], recovered))
    cx.issue('copy', fields['particle_position'], _where(cx, valid, advanced, fields['position']))


def _attach(cx, bindings, rotation):
    fields, op = cx.fields, cx.binary
    for name in Attachment._fields[3:]:
        tile = fields['attachment.' + name]
        cx.issue('fill', tile, tile, 0.)
    for index, (*nodes, body) in enumerate(bindings):
        vertices = fields['cloth_position'].shape[0]
        if not 0 <= body < rotation.shape[0] or any(not 0 <= node < vertices for node in nodes):
            for name in ('target_position', 'target_velocity', 'attachment.point_position',
                         'attachment.point_velocity', 'attachment.point_force'):
                row = fields[name].rows(index, 1)
                cx.issue('fill', row, row, 0.)
            continue
        enabled = fields['active'].rows(index, 1)
        bary = fields['weights'].rows(index, 1)
        arm = _math.emit_mat_vec(cx, rotation.rows(body, 1), fields['local_offset'].rows(index, 1))
        target = op('add', fields['xpos'].rows(body, 1), arm)
        motion = _math.emit_cross(cx, fields['omega'].rows(body, 1), arm)
        speed = op('add', fields['body_velocity'].rows(body, 1), motion)
        point = _interpolate(cx, fields['cloth_position'], nodes, bary)
        velocity = _interpolate(cx, fields['cloth_velocity'], nodes, bary)
        force = op('add', _product(cx, fields['stiffness'].rows(index, 1), op('sub', target, point)),
                   _product(cx, fields['damping'].rows(index, 1), op('sub', speed, velocity)))
        values = {'target_position': target, 'target_velocity': speed, 'attachment.point_position': point,
                  'attachment.point_velocity': velocity, 'attachment.point_force': force}
        for name, value in values.items():
            cx.issue('copy', fields[name].rows(index, 1), _where(cx, enabled, value))
        for col, node in enumerate(nodes):
            load = fields['attachment.node_force'].rows(node, 1)
            cx.issue('add', load, load, _where(cx, enabled, _product(cx, bary.cols(col), force)))
        reaction = op('neg', force)
        torque = _math.emit_cross(cx, arm, reaction)
        for name, value in (('anchor_force', reaction), ('anchor_torque', torque)):
            load = fields['attachment.' + name].rows(body, 1)
            cx.issue('add', load, load, _where(cx, enabled, value))


def _inverse(cx, world, dynamic):
    result = cx.temp(*world.shape)
    identity = cx.temp(3, 3)
    cx.issue('fill', identity, identity, 0.)
    for axis in range(3):
        diag = identity.rows(axis, 1).cols(axis)
        cx.issue('fill', diag, diag, 1.)
    for body in range(world.shape[0]):
        active = dynamic.rows(body, 1)
        matrix = cx.temp(3, 3)
        rhs = cx.binary('copy', identity)
        for axis in range(3):
            row = world.rows(body, 1).cols(3 * axis, 3)
            cx.issue('copy', matrix.rows(axis, 1), _where(cx, active, row, identity.rows(axis, 1)))
        pivots, failed = _chol.emit_factor(cx, matrix)
        _chol.emit_solve(cx, matrix, pivots, rhs)
        for axis in range(3):
            cx.issue('copy', result.rows(body, 1).cols(3 * axis, 3), _where(cx, active, rhs.rows(axis, 1)))
        for tile in (matrix, rhs, pivots, failed):
            cx.release(tile)
    return result


def emit(cx, corners, bindings):
    fields, op = cx.fields, cx.binary
    free = op('lt', fields['fixed'], .5)
    inverse = emit_recip_or(cx, fields['cloth_mass'], free, 0.)
    _exchange(cx, corners, inverse)
    rotation = _math.emit_quat_to_mat(cx, fields['xquat'])
    _attach(cx, bindings, rotation)
    step = fields['dt']
    total = op('add', fields['attachment.node_force'],
               _product(cx, fields['exchange.node_impulse'], emit_recip(cx, step)))
    velocity = op('add', fields['cloth_velocity'], _product(cx, step, _product(cx, inverse, total)))
    position = op('add', fields['cloth_position'], _product(cx, step, velocity))
    cx.issue('copy', fields['cloth.total_force'], total)
    cx.issue('copy', fields['cloth.reaction'], _where(cx, fields['fixed'], op('neg', total)))
    cx.issue('copy', fields['cloth.velocity'], _where(cx, free, velocity))
    cx.issue('copy', fields['cloth.position'], _where(cx, free, position, fields['cloth_position']))
    force, torque = fields['attachment.anchor_force'], fields['attachment.anchor_torque']
    cx.issue('copy', fields['body_impulse'], _product(cx, step, force))
    cx.issue('copy', fields['angular_impulse'], _product(cx, step, torque))
    dynamic = op('mul', _positive(cx, fields['body_mass']), op('lt', fields['body_fixed'], .5))
    inv_mass = emit_recip_or(cx, fields['body_mass'], dynamic, 0.)
    world = _math.emit_mat_mat(cx, _math.emit_mat_mat(cx, rotation, fields['inertia']), _math.emit_mat_t(cx, rotation))
    inv_world = _inverse(cx, world, dynamic)
    cx.issue('copy', fields['rigid.inertia'], world)
    cx.issue('copy', fields['rigid.inv_inertia'], inv_world)
    cx.issue('copy', fields['rigid.inv_mass'], inv_mass)
    omega = fields['omega']
    gyro = _math.emit_cross(cx, omega, _math.emit_mat_vec(cx, world, omega))
    alpha = _math.emit_mat_vec(cx, inv_world, op('sub', torque, gyro))
    spin = op('add', omega, _product(cx, step, alpha))
    linear = op('add', fields['body_velocity'], _product(cx, step, _product(cx, inv_mass, force)))
    xpos = op('add', fields['xpos'], _product(cx, step, linear))
    axis, speed = emit_normalize3(cx, spin)
    delta = _math.emit_axis_angle_to_quat(cx, axis, _product(cx, step, speed))
    quat = _math._normalize_quat(cx, _math.emit_quat_mul(cx, delta, fields['xquat']))
    for name, value, old in (('velocity', linear, 'body_velocity'), ('omega', spin, 'omega'),
                             ('xpos', xpos, 'xpos'), ('xquat', quat, 'xquat')):
        cx.issue('copy', fields['rigid.' + name], _where(cx, dynamic, value, fields[old]))


def _layout(particles, vertices, bodies, nodes, samples, anchors):
    particle, cloth, body = (particles, 3), (vertices, 3), (bodies, 3)
    vector, grid, sample, anchor = (1, 3), (nodes, 3), (samples, 3), (anchors, 3)
    coefficient, scalar = (anchors, 1), (bodies, 1)
    reads = (particle, (particles, 1), particle, (particles, 1), vector, vector, grid,
             cloth, cloth, (vertices, 1), (vertices, 1), sample, (samples, 1), (samples, 1),
             body, (bodies, 4), body, body, scalar, (bodies, 9), scalar,
             anchor, anchor, coefficient, coefficient, coefficient, (1, 1))
    writes = (sample, sample, sample, sample, (nodes, 1), grid, grid, grid, cloth, cloth, cloth, particle,
              anchor, anchor, anchor, anchor, anchor, cloth, body, body, body, body, particle, particle,
              cloth, cloth, cloth, cloth, (bodies, 9), (bodies, 9), scalar, body, body, body, (bodies, 4))
    return dict(zip((*BINDING.reads, *BINDING.writes), (*reads, *writes), strict=True))


def build(m=None, G=1, *, nparticle, nvertex, nbody, grid_shape, face, sample_face, bindings):
    """Specialize dimensions and shared topology only; all coefficients remain inputs."""
    corners = np.asarray(face)[sample_face].tolist()
    links = np.asarray(bindings).tolist()
    if m is not None:
        key = (__name__, G, nparticle, nvertex, nbody, tuple(grid_shape), tuple(map(tuple, corners)),
               tuple(map(tuple, links)))
        return m.cache(key, lambda: build(G=G, nparticle=nparticle, nvertex=nvertex, nbody=nbody,
                                         grid_shape=grid_shape, face=face, sample_face=sample_face, bindings=bindings))
    cx = _conv.Context(G)
    layout = _layout(nparticle, nvertex, nbody, prod(map(int, grid_shape)), len(corners), len(links))
    for name, (rows, width) in layout.items():
        cx.fields[name] = cx.temp(max(rows, 1), width)
        if not rows and name in BINDING.writes:
            cx.issue('fill', cx.fields[name], cx.fields[name], 0.)
    if not layout['indices'][0]:
        cx.fields['valid'] = cx.binary('fill', cx.fields['valid'], 0.)
    emit(cx, corners, links)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(layout)

    @nki.jit
    def kernel(position, mass, velocity, valid, origin, spacing, indices, cloth_position, cloth_velocity,
               cloth_mass, fixed, barycentric, friction, normal_limit, xpos, xquat, body_velocity, omega,
               body_mass, inertia, body_fixed, weights, local_offset, stiffness, damping, active, dt):
        sources = (position, mass, velocity, valid, origin, spacing, indices, cloth_position, cloth_velocity,
                   cloth_mass, fixed, barycentric, friction, normal_limit, xpos, xquat, body_velocity, omega,
                   body_mass, inertia, body_fixed, weights, local_offset, stiffness, damping, active, dt)
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, source in enumerate(sources):
            nisa.dma_copy(dst=slots[index], src=source)
        _chol.execute_ops(slots, ops)
        results = []
        for index in outputs:
            output = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            results.append(output)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(BINDING.reads)])


def run(position, mass, velocity, valid, origin, spacing, grid_shape,
        cloth_position, cloth_velocity, cloth_mass, face, sample_face, barycentric, friction,
        xpos, xquat, body_velocity, omega, body_mass, inertia, bindings, weights, local_offset,
        stiffness, damping, dt, *, normal_limit=np.inf, fixed=False, body_fixed=False, active=True,
        launch=None, G=1):
    """Pack raw fields, launch one fused kernel per batch and restore logical shapes."""
    inputs = locals().copy()
    states = (position, mass, velocity, cloth_position, cloth_velocity, xpos, xquat, body_velocity, omega,
              body_mass, inertia)
    if any(field.dtype != np.float32 for field in states):
        raise TypeError('expected float32 state')
    if any(np.asarray(mask).dtype != np.bool_ for mask in (valid, fixed, body_fixed, active)):
        raise TypeError('expected boolean masks')
    if len(grid_shape) != 3 or any(int(size) < 0 for size in grid_shape):
        raise ValueError('expected three nonnegative grid dimensions')
    if not all(np.isfinite(value) and value > 0 for value in np.asarray(dt).flat):
        raise ValueError('expected positive finite dt')
    count, particles = position.shape[:2]
    vertices, bodies = cloth_position.shape[1], xpos.shape[1]
    enabled = np.broadcast_to(active, (count, len(bindings)))
    for index in np.unique(np.nonzero(enabled)[1]):
        *nodes, body = bindings[index]
        if not 0 <= body < bodies or any(not 0 <= node < vertices for node in nodes):
            raise IndexError('active binding index out of range')
    nodes = prod(map(int, grid_shape))
    layout = _layout(particles, vertices, bodies, nodes, len(sample_face), len(bindings))
    inputs['indices'] = np.array(list(product(*map(range, grid_shape))), np.float32).reshape(nodes, 3)
    inputs['inertia'] = np.broadcast_to(inertia, (count, bodies, 3, 3)).reshape(count, bodies, 9)
    data = SimpleNamespace(nenv=count)
    for name in BINDING.reads:
        rows, width = layout[name]
        shape = (count,) if name == 'dt' else (count, rows) if width == 1 else (count, rows, width)
        value = np.broadcast_to(inputs[name], shape)
        if not rows:
            value = np.zeros((count, 1, width), np.float32)
        setattr(data, name, value)
    kernel = build(G=G, nparticle=particles, nvertex=vertices, nbody=bodies, grid_shape=grid_shape,
                   face=face, sample_face=sample_face, bindings=bindings)
    batches = [kernel.simulate_batch(*args) if launch is None else launch(kernel, *args)
               for args in kernel.batches(data)]
    fields = {}
    for name, values in zip(BINDING.writes, zip(*batches, strict=True), strict=True):
        rows, width = layout[name]
        array = np.concatenate(values).reshape(-1, max(1, rows), width)[:count, :rows]
        if width == 9:
            array = array.reshape(count, rows, 3, 3)
        fields[name] = array[..., 0] if width == 1 else array
    for key, group in _GROUPS.items():
        fields[key] = group(*(fields.pop(key + '.' + part) for part in group._fields))
    return Result(**fields)
