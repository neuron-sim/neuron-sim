"""Resident quadratic PIC, segment exchange and rigid endpoint integration."""

from collections import namedtuple
from dataclasses import dataclass
from itertools import product
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import NODE_TINY
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_normalize3, emit_rsqrt
from neuron_sim.types import Binding, make_data_class

Cable = namedtuple('Cable', 'tension node_force reaction position velocity')
Body = namedtuple('Body', 'inertia inv_inertia inv_mass velocity omega xpos xquat')
Step = namedtuple('Step', 'grid_mass grid_momentum free_velocity sample_position sample_velocity material_velocity '
                  'sample_impulse grid_impulse node_impulse grid_velocity cable body_force body_torque body '
                  'particle_velocity particle_position')
BINDING = Binding('mpm_cable_body', (
    'position', 'mass', 'velocity', 'valid', 'dt', 'cable_position', 'cable_velocity', 'inv_mass',
    'rest_length', 'stiffness', 'damping', 'coordinate', 'axial_gain', 'transverse_gain', 'body_id', 'anchor',
    'xpos', 'xquat', 'body_velocity', 'omega', 'body_mass', 'inertia', 'axial_limit', 'transverse_limit',
    'sample_valid', 'fixed', 'body_fixed'), (
    *Step._fields[:10], 'tension', 'node_force', 'reaction', 'next_position', 'next_velocity',
    'body_force', 'body_torque', 'world_inertia', 'inv_inertia', 'body_inv_mass', 'linear', 'spin', 'center',
    'orientation', 'particle_velocity', 'particle_position'))
_Data = make_data_class((*BINDING.reads, *BINDING.writes))
_INTEGER = {'valid', 'sample_valid', 'fixed', 'body_fixed', 'body_id'}


@dataclass(frozen=True)
class Model:
    nparticle: int
    nnode: int
    nbody: int
    edges: tuple
    sample_edge: tuple
    grid_shape: tuple
    origin: tuple
    spacing: tuple

    def shapes(self):
        particle, node, body = self.nparticle, self.nnode, self.nbody
        grid, edge, sample = prod(self.grid_shape), len(self.edges), len(self.sample_edge)
        inputs = ((particle, 3), (particle,), (particle, 3), (particle,), (), (node, 3), (node, 3), (node,),
                  *((edge,),) * 3, *((sample,),) * 3, (node,), (node, 3), (body, 3), (body, 4), (body, 3),
                  (body, 3), (body,), (body, 3, 3), *((sample,),) * 3, (node,), (body,))
        outputs = ((grid,), (grid, 3), (grid, 3), *((sample, 3),) * 4, (grid, 3), (node, 3), (grid, 3),
                   (edge,), *((node, 3),) * 4, (body, 3), (body, 3), (body, 3, 3), (body, 3, 3), (body,),
                   (body, 3), (body, 3), (body, 3), (body, 4), (particle, 3), (particle, 3))
        return dict(zip((*BINDING.reads, *BINDING.writes), (*inputs, *outputs), strict=True))


def _row(tile, index):
    return tile.rows(index, 1)


def _resident(cx):
    return set(range(len(cx.shapes))) - cx.free


def _release_since(cx, previous):
    for index in _resident(cx) - previous:
        rows, width = cx.shapes[index][2:]
        cx.release(_conv.Tile(index, 0, rows, 0, width))


def _sum(cx, tile):
    while tile.shape[0] > 1:
        count, width = tile.shape
        half = count // 2
        result = cx.temp(count - half, width)
        cx.issue('add', result.rows(0, half), tile.rows(0, half), tile.rows(half, half))
        if count % 2:
            cx.issue('copy', _row(result, half), _row(tile, count - 1))
        tile = result
    return tile


def _choose(cx, mask, yes, no):
    result = cx.binary('copy', no)
    for axis in range(yes.shape[1]):
        cx.issue('copy_if', result.cols(axis), yes.cols(axis), mask)
    return result


def _splat(cx, scalar, rows):
    ones = cx.temp(rows, scalar.shape[1])
    cx.issue('fill', ones, ones, 1.)
    result = cx.binary('mul_rows', ones, scalar)
    cx.release(ones)
    return result


def _basis(cx, model, grid, point, enabled):
    op = cx.binary
    weight = _splat(cx, enabled, grid.shape[0])
    if not prod(model.grid_shape):
        cx.issue('fill', weight, weight, 0.)
        return weight
    for axis in range(3):
        previous = _resident(cx)
        coord = op('offset', point.cols(axis), -float(model.origin[axis]))
        coord = op('scale', coord, 1. / float(model.spacing[axis]))
        expanded = _splat(cx, coord, grid.shape[0])
        delta = op('sub', expanded, grid.cols(axis))
        distance = op('abs', delta)
        middle = op('offset', op('neg', op('mul', delta, delta)), .75)
        tail = op('offset', op('neg', distance), 1.5)
        outer = op('scale', op('mul', tail, tail), .5)
        factor = cx.select(op('lt', distance, .5), middle, outer)
        cx.issue('mul', weight, weight, cx.select(op('lt', distance, 1.5), factor, 0.))
        _release_since(cx, previous)
    return weight


def _drag(cx, component, gain, limit):
    op = cx.binary
    norm2 = _math.emit_dot3(cx, component, component)
    safe = cx.select(op('le', norm2, 0.), op('fill', norm2, 1.), norm2)
    cap = op('mul', limit, emit_rsqrt(cx, safe))
    return _math._scale(cx, cx.select(op('greater', gain, cap), cap, gain), component)


def _bind(cx, points, speeds, center, orientation, linear, spin):
    op, fields = cx.binary, cx.fields
    count = points.shape[0]
    bindings = []
    for body in range(center.shape[0]):
        def broadcast(tile, index=body):
            return _splat(cx, _row(tile, index), count)

        mask = op('mul', op('ge', fields['body_id'], body), op('lt', fields['body_id'], body + 1))
        arm = _math.emit_rotate(cx, fields['anchor'], broadcast(orientation))
        points = _choose(cx, mask, op('add', broadcast(center), arm), points)
        speeds = _choose(cx, mask, op('add', broadcast(linear), _math.emit_cross(cx, broadcast(spin), arm)), speeds)
        bindings.append((mask, arm))
    return points, speeds, bindings


def _motion(cx, bindings):
    fields, op = cx.fields, cx.binary
    for body, (mask, arm) in enumerate(bindings):
        load = _math._scale(cx, mask, fields['node_force'])
        cx.issue('copy', _row(fields['body_force'], body), _sum(cx, load))
        cx.issue('copy', _row(fields['body_torque'], body), _sum(cx, _math.emit_cross(cx, arm, load)))
    mass, quat, omega = fields['body_mass'], fields['xquat'], fields['omega']
    dt = _splat(cx, fields['dt'], mass.shape[0])
    dynamic = op('mul', op('lt', fields['body_fixed'], 1), op('greater', mass, op('fill', mass, 0.)))
    inverse = emit_recip_or(cx, mass, dynamic, 0.)
    rotation = _math.emit_quat_to_mat(cx, quat)
    world = _math.emit_mat_mat(cx, _math.emit_mat_mat(cx, rotation, fields['inertia']), _math.emit_mat_t(cx, rotation))
    rows = [world.cols(3 * axis, 3) for axis in range(3)]
    cofactors = [_math.emit_cross(cx, rows[(axis + 1) % 3], rows[(axis + 2) % 3]) for axis in range(3)]
    determinant = _math.emit_dot3(cx, rows[0], cofactors[0])
    adjugate = _math.emit_mat_t(cx, _math._join(cx, *cofactors))
    inv_world = _math._scale(cx, emit_recip_or(cx, determinant, dynamic, 0.), adjugate)
    gyro = _math.emit_cross(cx, omega, _math.emit_mat_vec(cx, world, omega))
    alpha = _math.emit_mat_vec(cx, inv_world, op('sub', fields['body_torque'], gyro))
    spin = _math.emit_scale_add(cx, omega, dt, alpha)
    linear = _math.emit_scale_add(cx, fields['body_velocity'], dt, _math._scale(cx, inverse, fields['body_force']))
    center = _choose(cx, dynamic, _math.emit_scale_add(cx, fields['xpos'], dt, linear), fields['xpos'])
    axis, speed = emit_normalize3(cx, spin)
    delta = _math.emit_axis_angle_to_quat(cx, axis, op('mul', dt, speed))
    orientation = _choose(cx, dynamic, _math._normalize_quat(cx, _math.emit_quat_mul(cx, delta, quat)), quat)
    fields.update(world_inertia=world, inv_inertia=inv_world, body_inv_mass=inverse, linear=linear, spin=spin,
                  center=center, orientation=orientation)
    fields['next_position'], fields['next_velocity'], _ = _bind(
        cx, fields['next_position'], fields['next_velocity'], center, orientation, linear, spin)


def _exchange(cx, model, grid, points, speeds, occupied):
    fields, op = cx.fields, cx.binary
    edges = []
    for edge, (start, end) in enumerate(model.edges):
        delta = op('sub', _row(points, end), _row(points, start))
        relative = op('sub', _row(speeds, end), _row(speeds, start))
        axis, length = emit_normalize3(cx, delta)
        live = op('greater', length, op('fill', length, 0.))
        stretch = op('sub', length, _row(fields['rest_length'], edge))
        spring = op('mul', _row(fields['stiffness'], edge), stretch)
        damping = op('mul', _row(fields['damping'], edge), _math.emit_dot3(cx, relative, axis))
        tension = cx.select(live, op('add', spring, damping), 0.)
        cx.issue('copy', _row(fields['tension'], edge), tension)
        force = _math._scale(cx, tension, axis)
        for node, sign in ((start, 'add'), (end, 'sub')):
            target = _row(fields['node_force'], node)
            cx.issue(sign, target, target, force)
        edges.append((delta, relative, axis, live))

    for sample, edge in enumerate(model.sample_edge):
        previous = _resident(cx)
        def slot(name, index=sample):
            return _row(fields[name], index)

        start, end = model.edges[edge]
        delta, relative, axis, live = edges[edge]
        fraction = slot('coordinate')
        point = _math.emit_scale_add(cx, _row(points, start), fraction, delta)
        speed = _math.emit_scale_add(cx, _row(speeds, start), fraction, relative)
        cx.issue('copy', slot('sample_position'), point)
        cx.issue('copy', slot('sample_velocity'), speed)
        enabled = cx.select(slot('sample_valid'), live, 0.)
        weight = op('mul', occupied, _basis(cx, model, grid, point, enabled))
        total = _sum(cx, weight)
        supported = op('greater', total, op('fill', total, 0.))
        share = op('mul_rows', weight, emit_recip_or(cx, total, supported, 0.))
        slip = op('sub', fields['free_velocity'], _splat(cx, speed, grid.shape[0]))
        mean = _sum(cx, _math._scale(cx, share, slip))
        cx.issue('copy', slot('material_velocity'), _math._scale(cx, supported, op('add', speed, mean)))
        axial = _math._scale(cx, _math.emit_dot3(cx, mean, axis), axis)
        impulse = op('add', _drag(cx, axial, slot('axial_gain'), slot('axial_limit')),
                     _drag(cx, op('sub', mean, axial), slot('transverse_gain'), slot('transverse_limit')))
        cx.issue('copy', slot('sample_impulse'), impulse)
        distributed = _math._scale(cx, share, _splat(cx, impulse, grid.shape[0]))
        cx.issue('sub', fields['grid_impulse'], fields['grid_impulse'], distributed)
        for node, ratio in ((start, op('offset', op('neg', fraction), 1.)), (end, fraction)):
            target = _row(fields['node_impulse'], node)
            cx.issue('add', target, target, _math._scale(cx, ratio, impulse))
        _release_since(cx, previous)


def emit(cx, model, grid):
    fields, op = cx.fields, cx.binary
    for name in ('grid_mass', 'grid_momentum', 'grid_impulse', 'node_impulse', 'node_force'):
        cx.issue('fill', fields[name], fields[name], 0.)
    mass = fields['mass']
    active = cx.select(fields['valid'], op('greater', mass, op('fill', mass, 0.)), 0.)
    safe_mass = cx.select(active, mass, 0.)
    safe_velocity = _choose(cx, active, fields['velocity'], op('fill', fields['velocity'], 0.))
    weights = []
    for particle in range(model.nparticle):
        weight = _basis(cx, model, grid, _row(fields['position'], particle), _row(active, particle))
        weights.append(weight)
        previous = _resident(cx)
        amount = op('mul_rows', weight, _row(safe_mass, particle))
        momentum = _math._scale(cx, amount, _splat(cx, _row(safe_velocity, particle), grid.shape[0]))
        cx.issue('add', fields['grid_mass'], fields['grid_mass'], amount)
        cx.issue('add', fields['grid_momentum'], fields['grid_momentum'], momentum)
        _release_since(cx, previous)
    # a node at or below the smallest normal float32 is empty (mpm_grid_update.static.held): its reciprocal is inf
    occupied = op('greater', fields['grid_mass'], op('fill', fields['grid_mass'], NODE_TINY))
    inverse = emit_recip_or(cx, fields['grid_mass'], occupied, 0.)
    fields['free_velocity'] = _math._scale(cx, inverse, fields['grid_momentum'])
    points, speeds, bindings = _bind(cx, fields['cable_position'], fields['cable_velocity'], fields['xpos'],
                                     fields['xquat'], fields['body_velocity'], fields['omega'])
    _exchange(cx, model, grid, points, speeds, occupied)
    dt = _splat(cx, fields['dt'], model.nnode)
    loads = _math._scale(cx, emit_recip(cx, dt), fields['node_impulse'])
    cx.issue('add', fields['node_force'], fields['node_force'], loads)
    constrained = op('add', op('ge', fields['body_id'], 0), op('le', fields['inv_mass'], 0.))
    constrained = cx.select(fields['fixed'], op('fill', constrained, 1.), constrained)
    free = op('lt', constrained, 1.)
    fields['reaction'] = _math._scale(cx, op('offset', free, -1.), fields['node_force'])
    acceleration = _math._scale(cx, fields['inv_mass'], fields['node_force'])
    fields['next_velocity'] = _choose(cx, free, _math.emit_scale_add(cx, speeds, dt, acceleration), speeds)
    fields['next_position'] = _choose(cx, free, _math.emit_scale_add(cx, points, dt, fields['next_velocity']), points)
    _motion(cx, bindings)
    updated = _math.emit_scale_add(cx, fields['free_velocity'], inverse, fields['grid_impulse'])
    fields['grid_velocity'] = updated
    for particle, weight in enumerate(weights):
        velocity = _sum(cx, _math._scale(cx, weight, updated))
        position = _math.emit_scale_add(cx, _row(fields['position'], particle), fields['dt'], velocity)
        cx.issue('copy', _row(fields['particle_velocity'], particle), velocity)
        cx.issue('copy', _row(fields['particle_position'], particle), position)


def build(m, G=1):
    """Specialize only the topology, Cartesian grid and object counts."""
    if min(m.nparticle, m.nnode, m.nbody, len(m.edges), len(m.sample_edge)) < 1 or min(m.grid_shape) < 0:
        raise ValueError('expected nonempty object axes and nonnegative grid sizes')
    if len(m.grid_shape) != 3 or len(m.origin) != 3 or len(m.spacing) != 3 or min(m.spacing) <= 0:
        raise ValueError('expected xyz grid geometry with positive spacing')
    if any(not 0 <= node < m.nnode for pair in m.edges for node in pair) or any(
            not 0 <= edge < len(m.edges) for edge in m.sample_edge):
        raise ValueError('invalid edge or sample topology')
    cx = _conv.Context(G)
    for name, shape in m.shapes().items():
        if name in BINDING.reads or name in ('grid_mass', 'grid_momentum', 'sample_position', 'sample_velocity',
                                             'material_velocity', 'sample_impulse', 'grid_impulse', 'node_impulse',
                                             'tension', 'node_force', 'body_force', 'body_torque', 'particle_velocity',
                                             'particle_position'):
            cx.fields[name] = cx.temp(max(1, shape[0]) if shape else 1, prod(shape[1:]),
                                      nl.int32 if name in _INTEGER else nl.float32)
    grid = cx.temp(max(1, prod(m.grid_shape)), 3)
    coords = np.asarray(list(product(*map(range, m.grid_shape))) or [(0, 0, 0)], dtype=np.float32)
    constant = np.broadcast_to(coords, cx.shapes[grid.slot]).copy()
    grid_slot = grid.slot
    emit(cx, m, grid)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    logical = m.shapes()
    names = tuple(name for name in BINDING.writes if prod(logical[name]))
    outputs = tuple(cx.fields[name].slot for name in names)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs) + 1

    @nki.jit
    def kernel(position, mass, velocity, valid, dt, cable_position, cable_velocity, inv_mass, rest_length,
               stiffness, damping, coordinate, axial_gain, transverse_gain, body_id, anchor, xpos, xquat,
               body_velocity, omega, body_mass, inertia, axial_limit, transverse_limit,
               sample_valid, fixed, body_fixed):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (position, mass, velocity, valid, dt, cable_position, cable_velocity, inv_mass, rest_length,
                  stiffness, damping, coordinate, axial_gain, transverse_gain, body_id, anchor, xpos, xquat,
                  body_velocity, omega, body_mass, inertia, axial_limit, transverse_limit,
                  sample_valid, fixed, body_fixed)
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        nisa.dma_copy(dst=slots[grid_slot], src=_conv.shared_constant(constant))
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(BINDING.reads)],
                        tuple(np.int32 if name in _INTEGER else np.float32 for name in BINDING.reads),
                        output_names=names)


def prepare(position, mass, velocity, valid, origin, spacing, grid_shape, dt, *,
            cable_position, cable_velocity, inv_mass, edges, rest_length, stiffness, damping,
            sample_edge, coordinate, axial_gain, transverse_gain, body_id, anchor, xpos, xquat,
            body_velocity, omega, body_mass, inertia, axial_limit=np.inf, transverse_limit=np.inf,
            sample_valid=True, fixed=False, body_fixed=False):
    """Broadcast inputs without deriving any frame-dependent quantities."""
    inputs = locals()
    count = len(position)
    model = Model(mass.shape[1], cable_position.shape[1], xpos.shape[1], tuple(map(tuple, edges.tolist())),
                  tuple(sample_edge.tolist()), tuple(map(int, grid_shape)), tuple(origin),
                  tuple(np.broadcast_to(spacing, (3,))))
    values = {}
    for name, tail in model.shapes().items():
        shape = (count, *tail)
        if name in BINDING.reads:
            value = np.asarray(inputs[name])
            if name in _INTEGER:
                if value.dtype.kind not in ('iu' if name == 'body_id' else 'b'):
                    raise TypeError(f'invalid mask or index: {name}')
            elif isinstance(inputs[name], np.ndarray) and value.dtype != np.float32:
                raise TypeError(f'expected float32: {name}')
            else:
                value = value.astype(np.float32, copy=False)
            values[name] = np.broadcast_to(value, shape)
        else:
            values[name] = np.empty(shape, np.float32)
    if any(index < -1 or index >= model.nbody for index in np.unique(values['body_id'])):
        raise ValueError('invalid body index')
    return model, _Data(count, np.dtype(np.float32), **values)


def result(data):
    fields = [getattr(data, name) for name in BINDING.writes]
    return Step(*fields[:10], Cable(*fields[10:15]), *fields[15:17], Body(*fields[17:24]), *fields[24:])


def run(*args, **kwargs):
    model, data = prepare(*args, **kwargs)
    return result(build(model).simulate(data))
