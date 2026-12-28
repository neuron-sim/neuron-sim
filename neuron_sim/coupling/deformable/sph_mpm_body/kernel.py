"""Fused dense-grid quadratic PIC, SPH and shared rigid-body step."""

from collections import namedtuple
from itertools import combinations, product
from math import pi, prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import NODE_TINY
from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_normalize3, emit_rsqrt
from neuron_sim.types import Binding

Neighbors = namedtuple('Neighbors', 'cell particle_id pair pair_valid count overflow')
Drag = namedtuple('Drag', 'interface_velocity relative_velocity particle_impulse grid_impulse '
                  'particle_momentum grid_momentum')
Rigid = namedtuple('Rigid', 'inertia inv_inertia inv_mass velocity omega xpos xquat')
GROUPS = {'neighbors': Neighbors, 'exchange': Drag, 'rigid': Rigid}
DEFAULTS = dict(fixed=False, friction=0, distance=0, plane_enabled=True)
DISCRETE = frozenset(('sph_valid', 'mpm_valid', 'body_id', 'fixed', 'boundary_valid', 'plane_enabled'))


def _layout(fluid, solid, bodies, walls, nodes):
    inputs = dict(origin=(3,), spacing=(3,), smoothing_length=(), viscosity=(), drag=(), dt=(),
                  xpos=(bodies, 3), xquat=(bodies, 4), velocity=(bodies, 3), omega=(bodies, 3),
                  inertia=(bodies, 3, 3), body_mass=(bodies,), fixed=(bodies,),
                  boundary_local=(walls, 3), normal_local=(walls, 3), reference_density=(fluid,),
                  pressure_coefficient=(fluid,))
    for name in ('boundary_mass', 'body_id', 'boundary_valid', 'plane_enabled', 'friction', 'distance'):
        inputs[name] = (walls,)
    pairs = fluid * (fluid - 1) // 2
    outputs = {'neighbors.cell': (fluid, 3), 'neighbors.particle_id': (fluid,), 'neighbors.pair': (pairs, 2),
               'neighbors.pair_valid': (pairs,), 'neighbors.count': (), 'neighbors.overflow': (),
               'density': (fluid,), 'pressure': (fluid,), 'boundary_pos': (walls, 3),
               'sph_internal_force': (fluid, 3), 'sph_boundary_impulse': (fluid, 3), 'grid_mass': (nodes,)}
    for name in ('grid_momentum', 'grid_velocity', 'grid_impulse'):
        outputs[name] = (nodes, 3)
    for prefix, count in (('sph', fluid), ('mpm', solid)):
        for key in ('pos', 'vel'):
            inputs[f'{prefix}_{key}'] = outputs[f'{prefix}_{key}'] = (count, 3)
        for key in ('mass', 'valid'):
            inputs[f'{prefix}_{key}'] = (count,)
    for prefix in ('sph_', 'mpm_', ''):
        for key in ('body_impulse', 'angular_impulse'):
            outputs[prefix + key] = (bodies, 3)
    outputs.update(body_force=(bodies, 3), body_torque=(bodies, 3))
    for key in Drag._fields:
        outputs['exchange.' + key] = (nodes, 1, 3) if key.startswith('grid') else (fluid, 3)
    for key in Rigid._fields:
        outputs['rigid.' + key] = inputs[{'inv_inertia': 'inertia', 'inv_mass': 'body_mass'}.get(key, key)]
    return inputs, outputs


_reads, _writes = _layout(1, 1, 1, 1, 1)
BINDING = Binding('sph_mpm_body', tuple(_reads), tuple(_writes))


class Value:
    """One scalar per environment or a full column of node values."""

    def __init__(self, cx, tile):
        self.cx, self.tile = cx, tile
        self.width = tile.shape[1]
        self.expanded = None

    def wide(self, width):
        if self.width == width:
            return self
        if self.width != 1:
            raise ValueError('node width mismatch')
        if self.expanded is None:
            dst = self.cx.temp(1, width)
            self.cx.ops.append(('expand', dst.ref(), self.tile.ref(), None))
            self.cx.instructions['Vector'] += 1
            self.expanded = Value(self.cx, dst)
        return self.expanded

    def op(self, name, other=None):
        if isinstance(other, Value):
            width = max(self.width, other.width)
            return Value(self.cx, self.cx.binary(name, self.wide(width).tile, other.wide(width).tile))
        return Value(self.cx, self.cx.binary(name, self.tile, other))

    def __add__(self, other):
        return self.op('add', other) if isinstance(other, Value) else self.op('offset', float(other))

    __radd__ = __add__

    def __sub__(self, other):
        return self.op('sub', other) if isinstance(other, Value) else self + (-other)

    def __rsub__(self, other):
        return -self + other

    def __neg__(self):
        return self.op('neg')

    def __mul__(self, other):
        return self.op('mul', other) if isinstance(other, Value) else self.op('scale', float(other))

    __rmul__ = __mul__

    def gt(self, other=0.):
        return self.op('greater', other if isinstance(other, Value) else self.op('fill', other))

    def pick(self, yes, no=0.):
        width = max(self.width, getattr(yes, 'width', 1), getattr(no, 'width', 1))
        mask = self.wide(width)
        yes = yes.wide(width) if isinstance(yes, Value) else mask.op('fill', float(yes))
        no = no.wide(width).tile if isinstance(no, Value) else no
        return Value(self.cx, self.cx.select(mask.tile, yes.tile, no))

    def inv(self):
        positive = self.gt()
        return positive.pick(Value(self.cx, emit_recip(self.cx, positive.pick(self, 1.).tile)))

    def root(self):
        safe = self.gt().pick(self, 1.)
        return self * Value(self.cx, emit_rsqrt(self.cx, safe.tile))

    def total(self):
        dst = self.cx.temp(1, 1)
        self.cx.issue('sum_cols', dst, self.tile)
        return Value(self.cx, dst)

    def floor(self):
        integer = self.cx.temp(1, 1, nl.int32)
        self.cx.issue('copy', integer, self.tile)
        rounded = Value(self.cx, self.cx.binary('copy', integer))
        self.cx.release(integer)
        return rounded - rounded.gt(self)


def _parts(cx, tile):
    return tuple(Value(cx, tile.cols(col)) for col in range(tile.shape[1]))


def _join(vector):
    return _math._join(vector[0].cx, *(item.tile for item in vector))


def _add(left, right):
    return tuple(first + second for first, second in zip(left, right, strict=True))


def _sub(left, right):
    return tuple(first - second for first, second in zip(left, right, strict=True))


def _scale(vector, factor):
    return tuple(item * factor for item in vector)


def _mask(mask, vector, fallback=None):
    return tuple(mask.pick(item, 0. if fallback is None else fallback[axis]) for axis, item in enumerate(vector))


def _dot(left, right):
    return left[0] * right[0] + left[1] * right[1] + left[2] * right[2]


def _cross(left, right):
    return tuple(left[head] * right[tail] - left[tail] * right[head] for head, tail in ((1, 2), (2, 0), (0, 1)))


def _reduce(vector):
    return tuple(item.total() for item in vector)


def _basis(pos, active, grid):
    origin, inv_spacing, indices = grid
    weight = active
    for coord, start, inverse, index in zip(pos, origin, inv_spacing, indices, strict=True):
        delta = ((coord - start) * inverse - index).op('abs')
        edge = delta.op('lt', 1.5).pick(1.5 - delta)
        weight = weight * delta.op('lt', .5).pick(.75 - delta * delta, .5 * edge * edge)
    return weight


def _exchange(data, fluid, solid, grid, out):
    mass = grid[2][0].op('fill', 0.)
    momentum = (mass,) * 3
    weights = []
    for pos, vel, amount, active in solid:
        basis = _basis(pos, active, grid)
        total = basis.total()
        weight = basis * total.inv()
        weights.append((weight, total.gt()))
        deposit = weight * amount
        mass = mass + deposit
        momentum = _add(momentum, _scale(vel, deposit))
    out['grid_mass'], out['grid_momentum'] = [mass], momentum
    # a node at or below the smallest normal float32 is empty (mpm_grid_update.static.held): its reciprocal is inf
    occupied = mass.gt(NODE_TINY)
    inverse = occupied.pick(Value(mass.cx, emit_recip(mass.cx, occupied.pick(mass, 1.).tile)))
    velocity = _scale(momentum, inverse)
    available = occupied.pick(mass)
    shares = []
    load = mass.op('fill', 0.)
    for pos, _, _, active in fluid:
        raw = _basis(pos, active, grid) * available
        total = raw.total()
        share = raw * total.inv()
        load = load + share
        shares.append((share, total.gt()))
    updated = []
    reaction = (mass.op('fill', 0.),) * 3
    drag = data['drag'][0] * data['dt'][0]
    for (_, vel, amount, _), (share, supported) in zip(fluid, shares, strict=True):
        incoming = _scale(vel, amount)
        inv_mass = amount.inv()
        source = _mask(supported, _scale(incoming, inv_mass))
        relative = _reduce(_scale(_sub(velocity, source), share))
        cap = (inv_mass + (share * load * inverse).total()).inv()
        impulse = _scale(relative, drag.gt(cap).pick(cap, drag))
        reaction = _sub(reaction, _scale(impulse, share))
        updated.append(_add(vel, _scale(impulse, inv_mass)))
        for key, vector in (('interface_velocity', _add(source, relative)), ('relative_velocity', relative),
                            ('particle_impulse', impulse), ('particle_momentum', _add(incoming, impulse))):
            out['exchange.' + key].extend(vector)
    before = _add(momentum, reaction)
    out['exchange.grid_impulse'], out['exchange.grid_momentum'] = reaction, before
    return updated, weights, mass, occupied, inverse, before


def _planes(data, walls, nodes, mass, occupied, inverse, before, weights, reactions, out):
    corrected = before
    for slot, (point, normal, center, linear, spin, enabled, owners) in enumerate(walls):
        arm = _sub(nodes, center)
        wall = _add(linear, _cross(spin, arm))
        unit = _scale(normal, _dot(normal, normal).root().inv())
        gap = _dot(_sub(nodes, point), unit)
        relative = _sub(_scale(corrected, inverse), wall)
        inward = -_dot(relative, unit)
        hit = enabled * data['plane_enabled'][slot] * occupied * inward.gt() * (1 - gap.gt(data['distance'][slot]))
        tangent = _add(relative, _scale(unit, inward))
        speed = _dot(tangent, tangent).root()
        remain = speed - data['friction'][slot] * inward
        new = _scale(_add(wall, _scale(tangent, remain.gt().pick(remain) * speed.inv())), mass)
        after = _mask(hit, new, corrected)
        reaction = _sub(corrected, after)
        _accumulate(reactions, owners, _reduce(reaction), _reduce(_cross(arm, reaction)))
        corrected = after
    grid_vel = _scale(corrected, inverse)
    out['grid_velocity'], out['grid_impulse'] = grid_vel, _sub(corrected, before)
    for slot, (weight, supported) in enumerate(weights):
        vel = _reduce(_scale(grid_vel, weight))
        _advance(data, 'mpm', slot, supported, vel, out)


def _accumulate(reactions, owners, force, torque):
    for body, owner in enumerate(owners):
        linear, angular = reactions[body]
        reactions[body] = _add(linear, _mask(owner, force)), _add(angular, _mask(owner, torque))


def _advance(data, prefix, slot, active, vel, out):
    start = 3 * slot
    pos = data[prefix + '_pos'][start:start + 3]
    original = data[prefix + '_vel'][start:start + 3]
    out[prefix + '_vel'].extend(_mask(active, vel, original))
    out[prefix + '_pos'].extend(_mask(active, _add(pos, _scale(vel, data['dt'][0])), pos))


def _neighbors(data, fluid, radius, zero, out):
    cells = []
    inverse = radius.inv()
    for pos, _, _, active in fluid:
        cell = _mask(active, tuple((coord * inverse).floor() for coord in _sub(pos, data['origin'])))
        cells.append(cell)
        out['neighbors.cell'].extend(cell)
    ranks = [zero] * len(fluid)
    for first, second in combinations(range(len(fluid)), 2):
        later = zero
        for axis in (2, 1, 0):
            left, right = cells[first][axis], cells[second][axis]
            later = left.gt(right).pick(1., right.gt(left).pick(0., later))
        ranks[first] = ranks[first] + later * fluid[second][3]
        ranks[second] = ranks[second] + (1 - later) * fluid[first][3]
    for slot in range(len(fluid)):
        entry = zero - 1
        for index, rank in enumerate(ranks):
            match = (rank - slot).op('abs').op('lt', .5) * fluid[index][3]
            entry = match.pick(index, entry)
        out['neighbors.particle_id'].append(entry)


def _fluid(data, fluid, velocity, walls, reactions, zero, out):
    radius = data['smoothing_length'][0]
    _neighbors(data, fluid, radius, zero, out)
    squared = radius * radius
    cube = squared * radius
    scale = (315 / (64 * pi)) * cube.inv()
    laplace = (45 / pi) * (cube * cube).inv()
    inverse = squared.inv()
    viscosity = data['viscosity'][0]

    def interaction(delta, active):
        distance2 = _dot(delta, delta)
        inside = active * squared.gt(distance2)
        base = inside.pick(1 - distance2 * inverse)
        weight = scale * (base * base * base)
        gradient = _scale(delta, -6 * scale * inverse * (base * base))
        diffusion = inside.pick(laplace * (radius - distance2.root()))
        return inside, weight, gradient, diffusion

    density = [amount * scale for _, _, amount, _ in fluid]
    pairs = []
    count = zero
    for first, second in combinations(range(len(fluid)), 2):
        left, right = fluid[first], fluid[second]
        valid, weight, grad, lap = interaction(_sub(left[0], right[0]), left[3] * right[3])
        density[first] = density[first] + weight * right[2]
        density[second] = density[second] + weight * left[2]
        pairs.append((first, second, valid, count, grad, lap))
        count = count + valid
    out['neighbors.count'], out['neighbors.overflow'] = [count], [zero]
    for slot in range(len(pairs)):
        left = right = zero - 1
        for first, second, valid, rank, _, _ in pairs:
            match = valid * (rank - slot).op('abs').op('lt', .5)
            left, right = match.pick(first, left), match.pick(second, right)
        out['neighbors.pair'].extend((left, right))
        out['neighbors.pair_valid'].append(count.gt(slot))

    contacts = []
    for index, (pos, _, _, active) in enumerate(fluid):
        increment = zero
        for slot, (point, _, center, linear, spin, enabled, owners) in enumerate(walls):
            _, weight, grad, lap = interaction(_sub(pos, point), active * enabled)
            sample = enabled.pick(data['boundary_mass'][slot])
            arm = _sub(point, center)
            wall = _add(linear, _cross(spin, arm))
            contacts.append((index, sample, grad, lap, arm, wall, owners))
            increment = increment + weight * sample
        density[index] = density[index] + increment
    pressure = [particle[3].pick((density[index] - data['reference_density'][index]) *
                                 data['pressure_coefficient'][index]) for index, particle in enumerate(fluid)]
    out['density'], out['pressure'] = density, pressure
    terms = [value * (rho * rho).inv() for value, rho in zip(pressure, density, strict=True)]
    inv_rho = [rho.inv() for rho in density]
    volume = [particle[2] * inv_rho[index] for index, particle in enumerate(fluid)]
    internal = [(zero,) * 3] * len(fluid)
    boundary = internal.copy()
    for first, second, _, _, grad, lap in pairs:
        strength = -fluid[first][2] * fluid[second][2] * (terms[first] + terms[second])
        drag = viscosity * (volume[first] * volume[second]) * lap
        force = _add(_scale(grad, strength), _scale(_sub(velocity[second], velocity[first]), drag))
        internal[first] = _add(internal[first], force)
        internal[second] = _sub(internal[second], force)
    for index, sample, grad, lap, arm, wall, owners in contacts:
        strength = -fluid[index][2] * sample * (2 * terms[index])
        drag = viscosity * (volume[index] * (sample * inv_rho[index])) * lap
        force = _add(_scale(grad, strength), _scale(_sub(wall, velocity[index]), drag))
        boundary[index] = _add(boundary[index], force)
        opposite = _scale(force, -1)
        _accumulate(reactions, owners, opposite, _cross(arm, opposite))
    step = data['dt'][0]
    for index, (_, _, amount, active) in enumerate(fluid):
        out['sph_internal_force'].extend(internal[index])
        out['sph_boundary_impulse'].extend(_scale(boundary[index], step))
        acc = _scale(_add(internal[index], boundary[index]), amount.inv())
        _advance(data, 'sph', index, active, _add(velocity[index], _scale(acc, step)), out)


def _body(data, name, index, width=3):
    return data[name][index * width:(index + 1) * width]


def _walls(cx, data, zero, out):
    walls = []
    for slot, enabled in enumerate(data['boundary_valid']):
        owners = [enabled * (data['body_id'][slot] - body).op('abs').op('lt', .5)
                  for body in range(len(data['body_mass']))]

        def gather(name, width=3, owners=owners):
            vector = (zero,) * width
            for body, owner in enumerate(owners):
                vector = _mask(owner, _body(data, name, body, width), vector)
            return vector

        quat = _join(gather('xquat', 4))
        center = gather('xpos')
        local = _join(_mask(enabled, _body(data, 'boundary_local', slot)))
        axis = _join(_mask(enabled * data['plane_enabled'][slot], _body(data, 'normal_local', slot)))
        point = _add(center, _parts(cx, _math.emit_rotate(cx, local, quat)))
        normal = _parts(cx, _math.emit_rotate(cx, axis, quat))
        out['boundary_pos'].extend(point)
        walls.append((point, normal, center, gather('velocity'), gather('omega'), enabled, owners))
    return walls


def _rigid(cx, data, body, force, torque, out):
    step = data['dt'][0]
    mass = data['body_mass'][body]
    active = mass.gt() * (1 - data['fixed'][body])
    inv_mass = active.pick(mass.inv())
    quat = _body(data, 'xquat', body, 4)
    rotation = _math.emit_quat_to_mat(cx, _join(quat))
    rotated = _math.emit_mat_mat(cx, rotation, _join(_body(data, 'inertia', body, 9)))
    world = _math.emit_mat_mat(cx, rotated, _math.emit_mat_t(cx, rotation))
    entries = _parts(cx, world)
    rows = [entries[start:start + 3] for start in (0, 3, 6)]
    cofactors = [_cross(rows[head], rows[tail]) for head, tail in ((1, 2), (2, 0), (0, 1))]
    reciprocal = active.pick(_dot(rows[0], cofactors[0]).inv())
    inverse = tuple(active.pick(cofactors[col][row] * reciprocal) for row in range(3) for col in range(3))
    spin = _body(data, 'omega', body)
    momentum = _parts(cx, _math.emit_mat_vec(cx, world, _join(spin)))
    net = _sub(torque, _cross(spin, momentum))
    alpha = _parts(cx, _math.emit_mat_vec(cx, _join(inverse), _join(net)))
    omega = _add(spin, _scale(alpha, step))
    velocity = _body(data, 'velocity', body)
    linear = _add(velocity, _scale(_scale(force, inv_mass), step))
    pos = _body(data, 'xpos', body)
    axis, speed = emit_normalize3(cx, _join(omega))
    delta = _math.emit_axis_angle_to_quat(cx, axis, cx.binary('mul', step.tile, speed))
    orientation = _math._normalize_quat(cx, _math.emit_quat_mul(cx, delta, _join(quat)))
    out['rigid.inertia'].extend(entries)
    out['rigid.inv_inertia'].extend(inverse)
    out['rigid.inv_mass'].append(inv_mass)
    for name, new, old in (('omega', omega, spin), ('velocity', linear, velocity),
                           ('xpos', _add(pos, _scale(linear, step)), pos), ('xquat', _parts(cx, orientation), quat)):
        out['rigid.' + name].extend(_mask(active, new, old))


def emit(cx, data, indices):
    out = {name: [] for name in BINDING.writes}
    zero = data['dt'][0].op('fill', 0.)

    def particles(prefix):
        result = []
        for slot, mass in enumerate(data[prefix + '_mass']):
            active = data[prefix + '_valid'][slot] * mass.gt() * mass.op('lt', float('inf'))
            pos = _mask(active, _body(data, prefix + '_pos', slot))
            vel = _mask(active, _body(data, prefix + '_vel', slot))
            result.append((pos, vel, active.pick(mass), active))
        return result

    fluid, solid = particles('sph'), particles('mpm')
    grid = data['origin'], tuple(item.inv() for item in data['spacing']), indices
    nodes = tuple(start + spacing * index for start, spacing, index in
                  zip(data['origin'], data['spacing'], indices, strict=True))
    walls = _walls(cx, data, zero, out)
    sph = [((zero,) * 3, (zero,) * 3)] * len(data['body_mass'])
    mpm = sph.copy()
    velocity, weights, mass, occupied, inverse, before = _exchange(data, fluid, solid, grid, out)
    _fluid(data, fluid, velocity, walls, sph, zero, out)
    _planes(data, walls, nodes, mass, occupied, inverse, before, weights, mpm, out)
    step = data['dt'][0]
    inv_step = step.inv()
    for body, (fluid_load, grid_load) in enumerate(zip(sph, mpm, strict=True)):
        loads = []
        for axis, key, name in ((0, 'body_impulse', 'body_force'), (1, 'angular_impulse', 'body_torque')):
            impulse = _scale(fluid_load[axis], step)
            total = _add(impulse, grid_load[axis])
            loads.append(_scale(total, inv_step))
            out['sph_' + key].extend(impulse)
            out['mpm_' + key].extend(grid_load[axis])
            out[key].extend(total)
            out[name].extend(loads[-1])
        _rigid(cx, data, body, *loads, out)
    return out


def _program(ops):
    start = 0
    for index, (op, dst, src, _) in enumerate(ops):
        if op == 'expand':
            yield tuple(ops[start:index]), dst, src
            start = index + 1
    yield tuple(ops[start:]), (), ()


def _execute(slots, program):
    for ops, dest, source in program:
        conv.execute_ops(slots, ops)
        if len(dest):
            dst = conv._view(slots, dest)
            src = conv._view(slots, source)
            nisa.tensor_copy(dst=dst, src=src.broadcast(3, dst.shape[3]), engine=nisa.vector_engine)


class JointKernel(conv.Kernel):
    def simulate(self, data):
        return self.run(data)

    def batches(self, data):
        if tuple(data['grid_shape']) != self.grid_shape:
            raise ValueError('grid shape differs from build')
        count = len(data['sph_pos'])
        fields = [[], []]
        for name, shape in self.inputs.items():
            array = np.asarray(data[name] if name in data else DEFAULTS[name])
            if name in ('sph_pos', 'mpm_pos', 'sph_vel', 'mpm_vel', 'xpos', 'xquat', 'velocity', 'omega'):
                if array.dtype != np.float32 or array.shape != (count, *shape):
                    raise ValueError(f'{name} must match the float32 build')
            fields[name in DISCRETE].append(np.broadcast_to(array, (count, *shape)).reshape(count, prod(shape)))
        fields[0].append(np.broadcast_to(self.indices, (count, self.indices.size)))
        packed = [np.concatenate(group, axis=1, dtype=dtype, casting='unsafe')
                  for group, dtype in zip(fields, self.dtypes, strict=True)]
        for start in range(0, count, 128):
            batch = np.arange(start, start + 128)
            batch[batch >= count] = 0
            yield tuple(array[batch].reshape(shape) for array, shape in zip(packed, self.shapes, strict=True))

    def run(self, data, launch=None):
        launch = self.simulate_batch if launch is None else launch
        count = len(data['sph_pos'])
        chunks = [[], []]
        for args in self.batches(data):
            for group, array in zip(chunks, launch(*args), strict=True):
                group.append(array[:, 0, 0])
        packed = [np.concatenate(group)[:count] if group else np.empty((0, width), dtype)
                  for group, width, dtype in zip(chunks, self.widths, self.dtypes, strict=True)]
        result = {}
        offsets = [0, 0]
        for name, shape in self.outputs.items():
            group = name.startswith('neighbors.')
            offset = offsets[group]
            end = offset + prod(shape)
            values = packed[group][:, offset:end]
            if name.startswith(('grid_', 'exchange.grid_')) and name != 'grid_mass':
                values = values.reshape(count, 3, shape[0]).transpose(0, 2, 1)
            if group:
                key = name.split('.')[1]
                dtype = dict(cell=np.int64, count=np.int64, overflow=bool, pair_valid=bool).get(key, np.int32)
                values = values.astype(dtype)
            result[name] = values.reshape(count, *shape)
            offsets[group] = end
        for prefix, record in GROUPS.items():
            result[prefix] = record(*(result.pop(prefix + '.' + key) for key in record._fields))
        return result


def build(m=None, G=1, *, fluid=2, solid=2, bodies=1, walls=1, grid_shape=(2, 2, 2)):
    grid_shape = tuple(grid_shape)
    if m is not None:
        return m.cache((__name__, G, fluid, solid, bodies, walls, grid_shape),
                       lambda: build(G=G, fluid=fluid, solid=solid, bodies=bodies, walls=walls, grid_shape=grid_shape))
    if G != 1 or len(grid_shape) != 3 or min(grid_shape) <= 0:
        raise ValueError('expected G=1 and a positive 3-D grid')
    nodes = prod(grid_shape)
    inputs, outputs = _layout(fluid, solid, bodies, walls, nodes)
    cx = conv.Context(G)
    controls = sum(prod(inputs[name]) for name in DISCRETE)
    source = cx.temp(1, sum(map(prod, inputs.values())) - controls + 3 * nodes)
    discrete = cx.temp(1, controls, nl.int32)
    flags = cx.binary('copy', discrete)
    data = {}
    offsets = [0, 0]
    for name, shape in inputs.items():
        group = name in DISCRETE
        data[name] = _parts(cx, (source, flags)[group].cols(offsets[group], prod(shape)))
        offsets[group] += prod(shape)
    indices = tuple(Value(cx, source.cols(offsets[0] + axis * nodes, nodes)) for axis in range(3))
    values = emit(cx, data, indices)
    neighbors = sum(prod(shape) for name, shape in outputs.items() if name.startswith('neighbors.'))
    target = cx.temp(1, sum(map(prod, outputs.values())) - neighbors)
    topology = cx.temp(1, max(1, neighbors), nl.int32)
    offsets = [0, 0]
    for name, shape in outputs.items():
        group = name.startswith('neighbors.')
        end = offsets[group] + prod(shape)
        for value in values[name]:
            cx.issue('copy', (target, topology)[group].cols(offsets[group], value.width), value.tile)
            offsets[group] += value.width
        if offsets[group] != end:
            raise ValueError(name)
    shapes, dtypes, program = tuple(cx.shapes), tuple(cx.dtypes), tuple(_program(cx.ops))
    output, integer = target.slot, topology.slot
    cx.instructions['DMA'] = 4
    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError(cx.slot_bytes)

    @nki.jit
    def kernel(state, controls):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        nisa.dma_copy(dst=slots[0], src=state)
        nisa.dma_copy(dst=slots[1], src=controls)
        _execute(slots, program)
        result = nl.ndarray(shapes[output], dtype=nl.float32, buffer=nl.shared_hbm)
        neighbors = nl.ndarray(shapes[integer], dtype=nl.int32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=slots[output])
        nisa.dma_copy(dst=neighbors, src=slots[integer])
        return result, neighbors

    leaf = JointKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       kernel, shapes[:2], (np.float32, np.int32), ('state', 'controls'), ('result', 'neighbors'))
    leaf.widths = tuple(offsets)
    leaf.inputs, leaf.outputs, leaf.grid_shape = inputs, outputs, grid_shape
    leaf.indices = np.asarray(list(product(*(range(size) for size in grid_shape))), np.float32).T.reshape(-1)
    return leaf


def run(sph_pos, sph_vel, sph_mass, sph_valid, mpm_pos, mpm_vel, mpm_mass, mpm_valid, **fields):
    leaf = build(fluid=sph_pos.shape[1], solid=mpm_pos.shape[1], bodies=fields['xpos'].shape[1],
                 walls=fields['body_id'].shape[1], grid_shape=fields['grid_shape'])
    return leaf.run(dict(fields, sph_pos=sph_pos, sph_vel=sph_vel, sph_mass=sph_mass, sph_valid=sph_valid,
                         mpm_pos=mpm_pos, mpm_vel=mpm_vel, mpm_mass=mpm_mass, mpm_valid=mpm_valid))
