"""Fused quadratic PIC, moving node contacts and world-frame rigid response."""

from dataclasses import dataclass
from itertools import product
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.constraint.maximal.maximal_free_motion import kernel as maximal_free_motion
from neuron_sim.mpm.domain.mpm_grid_boundary import kernel as mpm_grid_boundary
from neuron_sim.mpm.core.mpm_grid_to_particle import kernel as mpm_grid_to_particle
from neuron_sim.mpm.core.mpm_particle_advection import kernel as mpm_particle_advection
from neuron_sim.mpm.core.mpm_quadratic_transfer import kernel as pic
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding

BINDING = Binding('mpm_rigid_coupling',
                  ('position', 'mass', 'velocity', 'valid', 'dt', 'xpos', 'xquat', 'body_velocity', 'omega',
                   'body_mass', 'inertia', 'fixed', 'node_index', 'body_id', 'point', 'normal', 'distance',
                   'friction', 'enabled'),
                  ('grid_mass', 'grid_momentum', 'free_velocity', 'wall_velocity', 'grid_velocity', 'grid_impulse',
                   'body_impulse', 'angular_impulse', 'inertia', 'inv_inertia', 'inv_mass', 'body_velocity',
                   'omega', 'xpos', 'xquat', 'particle_velocity', 'particle_position'))


@dataclass(frozen=True)
class Grid(pic.Grid):
    nbody: int
    ncontact: int


@dataclass
class CouplingKernel(_conv.Kernel):
    nodes: int = 0

    def batches(self, data):
        """Check expanded input mappings before narrowing indices for physical DMA."""
        for nodes, bodies, enabled in zip(data.node_index, data.body_id, data.enabled, strict=True):
            seen = set()
            for node, body, active in zip(nodes, bodies, enabled, strict=True):
                if not active:
                    continue
                if not 0 <= node < self.nodes or not 0 <= body < data.xpos.shape[1]:
                    raise IndexError('enabled contact outside grid or body array')
                if node in seen:
                    raise ValueError('duplicate enabled grid node')
                seen.add(node)
        yield from super().batches(data)


def _indices(cx, index, enabled):
    safe = cx.temp(*index.shape, nl.int32)
    cx.issue('fill', safe, safe, 0)
    cx.issue('copy_if', safe, index, enabled)
    return safe


def _gather(cx, table, index):
    values = cx.temp(index.shape[0], table.shape[1])
    column = cx.temp(table.shape[0], 1)
    for axis in range(table.shape[1]):
        cx.issue('copy', column, table.cols(axis))
        cx.ops.append(('gather', values.cols(axis).ref(), column.ref(), index.ref()))
        cx.instructions['GpSimd'] += cx.G
    cx.release(column)
    return values


def _owners(cx, ids, index, enabled):
    mask = pic._special(cx, 'owner', cx.temp(*ids.shape), ids, index)
    cx.issue('mul_rows', mask, mask, cx.binary('copy', enabled))
    return mask


def _contacts(cx, node_ids, body_ids, coordinates):
    fields = cx.fields
    enabled = fields['enabled']
    node = _indices(cx, fields['node_index'], enabled)
    body = _indices(cx, fields['body_id'], enabled)
    arm = cx.binary('sub', fields['point'], _gather(cx, fields['xpos'], body))
    rotation = _math.emit_cross(cx, _gather(cx, fields['omega'], body), arm)
    speed = cx.binary('add', _gather(cx, fields['body_velocity'], body), rotation)
    for axis in range(3):
        cx.issue('copy', fields['wall_velocity'].cols(axis), cx.select(enabled, speed.cols(axis), 0.))

    planes = {name: fields[name] for name in mpm_grid_boundary.BINDING.reads[3:]}
    planes.update(position=_gather(cx, coordinates, node), mass=_gather(cx, fields['grid_mass'], node),
                  momentum=_gather(cx, fields['grid_momentum'], node))
    grid = fields['grid_velocity']
    cx.issue('copy', grid, fields['free_velocity'])
    ones = cx.binary('fill', grid.cols(0), 1.)
    for slot in range(enabled.shape[0]):
        with pic._scratch(cx):
            plane = {name: value.rows(slot, 1) for name, value in planes.items()}
            plane.update(velocity=cx.temp(1, 3), impulse=cx.temp(1, 3), reaction=cx.temp(1, 3))
            cx.fields = plane
            mpm_grid_boundary.emit(cx)
            cx.fields = fields
            owner = _owners(cx, node_ids, node.rows(slot, 1), plane['enabled'])
            for axis in range(3):
                value = cx.binary('mul_rows', ones, plane['velocity'].cols(axis))
                cx.issue('copy_if', grid.cols(axis), value, owner)

    change = cx.binary('sub', grid, fields['free_velocity'])
    for axis in range(3):
        cx.issue('mul', fields['grid_impulse'].cols(axis), fields['grid_mass'], change.cols(axis))
    reaction = cx.binary('neg', _gather(cx, fields['grid_impulse'], node))
    moment = _math.emit_cross(cx, arm, reaction)
    terms = ((fields['body_impulse'], reaction), (fields['angular_impulse'], moment))
    for total, _ in terms:
        cx.issue('fill', total, total, 0.)
    for slot in range(enabled.shape[0]):
        with pic._scratch(cx):
            owner = _owners(cx, body_ids, body.rows(slot, 1), enabled.rows(slot, 1))
            for total, value in terms:
                for axis in range(3):
                    term = cx.select(enabled.rows(slot, 1), value.rows(slot, 1).cols(axis), 0.)
                    cx.issue('add', total.cols(axis), total.cols(axis), cx.binary('mul_rows', owner, term))


def _commit(cx, model):
    fields = cx.fields
    inverse = emit_recip(cx, fields['dt'])
    rigid = dict(fields, velocity=fields['body_velocity'], mass=fields['body_mass'], body_inertia=fields['inertia'],
                 gravity=cx.temp(1, 3), kinematic=cx.temp(model.nbody, 1, nl.int32))
    for name in ('gravity', 'kinematic'):
        cx.issue('fill', rigid[name], rigid[name], 0)
    for name, impulse in (('force', 'body_impulse'), ('torque', 'angular_impulse')):
        rigid[name] = cx.temp(model.nbody, 3)
        for axis in range(3):
            cx.issue('mul_rows', rigid[name].cols(axis), fields[impulse].cols(axis), inverse)
    cx.fields = rigid
    maximal_free_motion.emit(cx, model, ())
    fields['inertia'] = rigid['inertia']
    cx.fields = fields


def emit(cx, model, constants):
    fields = cx.fields
    particles = model.nparticle
    with pic._scratch(cx):
        active = cx.binary('greater', fields['mass'], cx.binary('fill', fields['mass'], 0.))
        cx.issue('mul', active, active, cx.binary('copy', fields['valid']))
        transfer = dict(fields, particle_valid=active, node_index=cx.temp(particles, 27, nl.int32),
                        neighbor_valid=cx.temp(particles, 27, nl.int32), weight=cx.temp(particles, 27),
                        velocity_new=fields['particle_velocity'], position_next=fields['particle_position'])
        cx.fields = transfer
        with pic._scratch(cx):
            transfer['weight_gradient'] = cx.temp(particles, 81)
            pic._stencil(cx, model.axes(), constants[:3], active)
        pic._scatter(cx, constants[3], active)
        with pic._scratch(cx):
            cx.fields = dict(fields, grid_velocity=fields['free_velocity'])
            pic._grid_velocity(cx)
        cx.fields = fields
        with pic._scratch(cx):
            _contacts(cx, *constants[3:])
        cx.fields = transfer
        mpm_grid_to_particle.emit(cx)
        mpm_particle_advection.emit(cx)
        cx.fields = fields
    _commit(cx, model)


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, source, other = instruction
        if kind == 'owner':
            ids = _conv._view(slots, source)
            index = _conv._view(slots, other).broadcast(2, ids.shape[2])
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=ids, data2=index,
                               op=nl.equal, engine=nisa.vector_engine)
        else:
            pic.execute_ops(slots, (instruction,))


def build(m, G=1):
    axes = m.axes()
    particles, bodies, contacts = m.nparticle, m.nbody, m.ncontact
    nodes = prod(axis[0] for axis in axes)
    if min(particles, bodies, contacts, nodes) < 1:
        raise ValueError('expected positive capacities; use valid/enabled to mask empty sets')
    cx = _conv.Context(G)
    inputs = ((particles, 3), (particles, 1), (particles, 3), (particles, 1), (1, 1), (bodies, 3), (bodies, 4),
              (bodies, 3), (bodies, 3), (bodies, 1), (bodies, 9), (bodies, 1), (contacts, 1), (contacts, 1),
              (contacts, 3), (contacts, 3), (contacts, 1), (contacts, 1), (contacts, 1))
    integers = ('valid', 'fixed', 'node_index', 'body_id', 'enabled')
    for name, shape in zip(BINDING.reads, inputs, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32 if name in integers else nl.float32)
    outputs = ((nodes, 1), (nodes, 3), (nodes, 3), (contacts, 3), (nodes, 3), (nodes, 3), (bodies, 3), (bodies, 3),
               (bodies, 9), (bodies, 1), (particles, 3), (particles, 3))
    names = [name for name in BINDING.writes if name not in cx.fields]
    for name, shape in zip(names, outputs, strict=True):
        cx.fields[name] = cx.temp(*shape)
    offsets = np.array(list(product(range(3), repeat=3)), dtype=np.float32).T
    coords = np.array(list(product(*(range(size) for size in m.grid_shape))), dtype=np.float32)
    coords = np.asarray(m.origin, np.float32) + coords * np.asarray(m.spacing, np.float32)
    values = (*(np.broadcast_to(offset, (particles, 27)) for offset in offsets),
              np.arange(nodes, dtype=np.int32)[:, None], np.arange(bodies, dtype=np.int32)[:, None], coords)
    constants = [cx.temp(*value.shape, nl.int32 if value.dtype == np.int32 else nl.float32) for value in values]
    tables = tuple((tile.slot, np.broadcast_to(value, cx.shapes[tile.slot]).copy())
                   for tile, value in zip(constants, values, strict=True))
    emit(cx, m, constants)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    results = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(inputs) + len(tables) + len(results)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')

    @nki.jit
    def kernel(position, mass, velocity, valid, dt, xpos, xquat, body_velocity, omega, body_mass, inertia, fixed,
               node_index, body_id, point, normal, distance, friction, enabled):
        slots = [nl.ndarray(shape, dtypes[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        args = (position, mass, velocity, valid, dt, xpos, xquat, body_velocity, omega, body_mass, inertia, fixed,
                node_index, body_id, point, normal, distance, friction, enabled)
        for num, source in enumerate(args):
            nisa.dma_copy(dst=slots[num], src=source)
        for slot, value in tables:
            nisa.dma_copy(dst=slots[slot], src=_conv.shared_constant(value))
        _execute(slots, ops)
        outputs = []
        for slot in results:
            result = nl.ndarray(shapes[slot], dtypes[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[slot])
            outputs.append(result)
        return tuple(outputs)

    physical = tuple(np.int32 if name in integers else np.float32 for name in BINDING.reads)
    return CouplingKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                          cx.slot_bytes, kernel, shapes[:len(inputs)], physical, nodes=nodes)
