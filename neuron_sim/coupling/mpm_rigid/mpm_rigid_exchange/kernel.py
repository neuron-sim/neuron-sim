"""Current-grid contact exchange with runtime rigid identities."""

from dataclasses import dataclass
from math import isfinite, prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout import field_shapes
from neuron_sim.runtime import conv as _conv
from neuron_sim.mpm.core.mpm_active_grid import kernel as mpm_active_grid
from neuron_sim.mpm.core.mpm_quadratic_transfer import kernel as pic
from neuron_sim.coupling.mpm_rigid.mpm_rigid_coupling import kernel as coupling
from neuron_sim.mpm.core.mpm_batch_state import static as batch
from neuron_sim.coupling.mpm_rigid.mpm_rigid_exchange.static import BINDING, FIELDS

_SPECS = {spec.name: spec for spec in (*batch.FIELDS, *FIELDS)}
_KINDS = {'real': np.float32, 'bool': np.bool_, 'int': np.int32}


@dataclass
class ExchangeKernel(_conv.Kernel):
    layout: tuple = ()

    def batches(self, data):
        for name, shape in self.layout:
            value = getattr(data, name)
            if value.shape != (data.nenv, *shape) or value.dtype != _KINDS[_SPECS[name].kind]:
                raise ValueError(f'invalid exchange field: {name}')
        for env in range(data.nenv):
            version = int(data.particle_version[env])
            if not 0 <= version < np.iinfo(np.int32).max:
                raise ValueError('invalid particle version')
            if data.grid_version[env] != version + 1 or data.response_version[env] != version:
                raise ValueError('out-of-order grid or response version')
            if data.contact_version[env] != data.grid_version[env]:
                raise ValueError('stale contact version')
            if not isfinite(data.dt[env]) or data.dt[env] <= 0 or not all(data.body_mass[env] >= 0):
                raise ValueError('expected finite positive dt and nonnegative body mass')
            ids = data.rigid_id[env]
            if any(ids < 0) or len(set(ids)) != len(ids):
                raise ValueError('invalid or duplicate rigid_id')
            for slot, enabled in enumerate(data.enabled[env]):
                if not enabled:
                    continue
                if not 0 <= data.boundary_node[env, slot] < data.grid_mass.shape[1]:
                    raise IndexError('enabled boundary outside grid')
                if data.boundary_body_id[env, slot] not in ids:
                    raise ValueError('unknown boundary_body_id')
                if not data.normal[env, slot].any():
                    raise ValueError('enabled plane needs a nonzero normal')
                for name in ('boundary_id', 'boundary_node'):
                    values = getattr(data, name)[env]
                    if values[slot] < 0 or any(data.enabled[env, :slot] & (values[:slot] == values[slot])):
                        raise ValueError(f'invalid or duplicate {name}')
        yield from super().batches(data)


def _body_rows(cx):
    keys = cx.fields['boundary_body_id']
    rows = cx.temp(*keys.shape, nl.int32)
    cx.issue('fill', rows, rows, 0)
    bits = cx.temp(*keys.shape, nl.int32)
    match = cx.temp(*keys.shape)
    ordinal = cx.temp(*keys.shape, nl.int32)
    ids = cx.fields['rigid_id']
    for body in range(1, ids.shape[0]):
        mpm_active_grid._vector(cx, 'xor_key', bits, keys, ids.rows(body, 1))
        mpm_active_grid._vector(cx, 'zero_word', match, bits)
        cx.issue('fill', ordinal, ordinal, body)
        cx.issue('copy_if', rows, ordinal, match)
    return rows


def emit(cx, model, constants):
    fields = cx.fields
    work = dict(fields, xpos=fields['rigid_xpos'], xquat=fields['rigid_xquat'], grid_impulse=fields['impulse'])
    with pic._scratch(cx):
        cx.fields = dict(work, grid_velocity=fields['free_velocity'])
        pic._grid_velocity(cx)
    cx.fields = work
    with pic._scratch(cx):
        if constants:
            work.update(node_index=fields['boundary_node'], body_id=_body_rows(cx))
            coupling._contacts(cx, *constants, fields['grid_position'])
            enabled = fields['enabled']
            node = coupling._indices(cx, fields['boundary_node'], enabled)
            delta = coupling._gather(cx, fields['impulse'], node)
            for axis in range(3):
                value = cx.select(enabled, cx.binary('neg', delta.cols(axis)), 0.)
                cx.issue('copy', fields['reaction'].cols(axis), value)
        else:
            cx.issue('copy', fields['grid_velocity'], fields['free_velocity'])
            for name in ('impulse', 'body_impulse', 'angular_impulse'):
                cx.issue('fill', fields[name], fields[name], 0.)
    with pic._scratch(cx):
        work.update(inv_inertia=cx.temp(model.nbody, 9), inv_mass=cx.temp(model.nbody, 1))
        coupling._commit(cx, model)
    cx.fields = fields
    fields['response_version'] = fields['grid_version']


def _execute(slots, ops):
    for instruction in ops:
        if instruction[0] in ('xor_key', 'zero_word'):
            mpm_active_grid.execute_ops(slots, (instruction,))
        else:
            coupling._execute(slots, (instruction,))


def _build(model, group):
    dims = batch.dimensions(model)
    if dims.nneighbor != 27:
        raise ValueError('quadratic exchange requires 27 neighbors')
    cx = _conv.Context(group)
    layout = {name: field_shapes(_SPECS[name], model)[0] for name in (*BINDING.reads, *BINDING.writes)}
    for name, shape in layout.items():
        if prod(shape):
            rows = shape[0] if shape else 1
            dtype = nl.float32 if _SPECS[name].kind == 'real' else nl.int32
            cx.fields[name] = cx.temp(rows, prod(shape[1:]), dtype)
    inputs = tuple(name for name in BINDING.reads if name in cx.fields)
    outputs = tuple(name for name in BINDING.writes if name in cx.fields)
    constants = []
    tables = []
    if dims.nplane:
        for size in (dims.nnode, model.nbody):
            tile = cx.temp(size, 1, nl.int32)
            constants.append(tile)
            values = np.arange(size, dtype=np.int32)[:, None]
            tables.append((tile.slot, np.broadcast_to(values, cx.shapes[tile.slot]).copy()))
    emit(cx, model, constants)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    results = tuple(cx.fields[name].slot for name in outputs)
    cx.instructions['DMA'] += len(inputs) + len(tables) + len(results)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')

    def launch(args):
        slots = [nl.ndarray(shape, types[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, source in enumerate(args):
            nisa.dma_copy(dst=slots[num], src=source)
        for slot, value in tables:
            nisa.dma_copy(dst=slots[slot], src=_conv.shared_constant(value))
        _execute(slots, ops)
        written = []
        for slot in results:
            result = nl.ndarray(shapes[slot], types[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[slot])
            written.append(result)
        return tuple(written)

    @nki.jit
    def kernel(particle_version, grid_version, response_version, contact_version, dt, grid_position, grid_mass,
               grid_momentum, boundary_id, boundary_node, boundary_body_id, enabled, point, normal, distance,
               friction, rigid_id, fixed, body_mass, inertia, rigid_xpos, rigid_xquat, body_velocity, omega):
        return launch((particle_version, grid_version, response_version, contact_version, dt, grid_position,
                       grid_mass, grid_momentum, boundary_id, boundary_node, boundary_body_id, enabled, point,
                       normal, distance, friction, rigid_id, fixed, body_mass, inertia, rigid_xpos, rigid_xquat,
                       body_velocity, omega))

    @nki.jit
    def empty(particle_version, grid_version, response_version, contact_version, dt, grid_position, grid_mass,
              grid_momentum, rigid_id, fixed, body_mass, inertia, rigid_xpos, rigid_xquat, body_velocity, omega):
        return launch((particle_version, grid_version, response_version, contact_version, dt, grid_position,
                       grid_mass, grid_momentum, rigid_id, fixed, body_mass, inertia, rigid_xpos, rigid_xquat,
                       body_velocity, omega))

    physical = tuple(np.float32 if _SPECS[name].kind == 'real' else np.int32 for name in inputs)
    return ExchangeKernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.slot_bytes,
                          kernel if dims.nplane else empty, shapes[:len(inputs)], physical, inputs, outputs,
                          tuple((name, layout[name]) for name in BINDING.reads))


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))
