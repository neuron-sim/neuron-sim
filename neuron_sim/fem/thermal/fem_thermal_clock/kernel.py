"""A resident, fixed-budget merge of mechanical and thermal event streams."""

from collections import namedtuple
from dataclasses import dataclass
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.fem.material.fem_element_force import kernel as fem_element_force
from neuron_sim.fem.core.fem_green_strain import kernel as fem_green_strain
from neuron_sim.fem.core.fem_mass_load import kernel as fem_mass_load
from neuron_sim.fem.core.fem_nodal_step import kernel as fem_nodal_step
from neuron_sim.fem.material import fem_piola_transform
from neuron_sim.fem.material.fem_stvk_stress import kernel as fem_stvk_stress
from neuron_sim.fem.material.fem_viscous_force import kernel as fem_viscous_force
from neuron_sim.runtime.conv import Context, Kernel, execute_ops, gather_static
from neuron_sim.fem.core.fem_deformation_gradient import _reference
from neuron_sim.fem.thermal.fem_surface_radiation.kernel import _area, _topology
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.fem.thermal.fem_thermal_clock.static import BINDING, STATE

FemThermalClock = namedtuple('FemThermalClock', BINDING.writes)


def _motion(cx, tets, model, valid, elastic, viscous, position, velocity, fixed, load, inverse, step):
    geometry = model.cols(0, 13)
    if viscous:
        result = fem_viscous_force.emit(cx, position, velocity, model.cols(15), model.cols(16), valid, tets, geometry)
        gradient, damping = result[0], result[5]
    elif elastic:
        gradient = fem_viscous_force._gradient(cx, position, tets, geometry.cols(3, 9), valid)
    if elastic:
        strain = fem_green_strain.emit(cx, gradient, valid)
        stress = fem_stvk_stress.emit(cx, strain, model.cols(13), model.cols(14), valid)
        first = fem_piola_transform.emit(cx, gradient, stress, valid)
        force = fem_element_force.emit(cx, first, valid, geometry)
        if viscous:
            cx.issue('add', force, force, damping)
    elif viscous:
        force = damping
    elif len(tets):
        force = cx.temp(len(tets), 12)
        cx.issue('fill', force, force, 0.)
    else:
        force = None
    _, _, moved, speed = fem_nodal_step.emit(cx, tets, force, valid, load, inverse, fixed, position, velocity, step)
    cx.issue('copy', position, moved)
    cx.issue('copy', velocity, speed)


def _exchange(cx, faces, position, temperature, ambient, coefficient, span):
    scale = _area(cx, position, faces)
    cx.issue('mul', scale, scale, coefficient)
    cx.issue('mul_rows', scale, scale, span)
    cx.issue('scale', scale, scale, 1. / 12.)
    delta = [cx.binary('sub', ambient, gather_static(cx, temperature, nodes)) for nodes in faces.T]
    total = cx.binary('add', delta[0], delta[1])
    cx.issue('add', total, total, delta[2])
    for field in delta:
        cx.issue('add', field, total, field)
        cx.issue('mul', field, field, scale)
    nodal = cx.binary('fill', temperature, 0.)
    for face, nodes in enumerate(faces.tolist()):
        for node, field in zip(nodes, delta, strict=True):
            target = nodal.rows(node, 1)
            cx.issue('add', target, target, field.rows(face, 1))
    return nodal


def _commit(cx, heat, temperature, committed, due, free, reciprocal):
    delta = cx.binary('mul', heat, reciprocal)
    changing = cx.binary('mul', due, free)
    cx.issue('mul', changing, changing, cx.binary('greater', cx.binary('abs', heat), cx.binary('fill', heat, 0.)))
    cx.issue('copy_if', temperature, cx.binary('add', temperature, delta), changing)
    cx.issue('copy_if', committed, cx.binary('add', committed, heat), due)
    cx.issue('copy_if', heat, cx.binary('fill', heat, 0.), due)


def emit(cx, inputs, model, vertices, tets, faces, elastic, viscous):
    """Return resident results and the operation slice repeated once per merged event."""
    (position, velocity, temperature, origin, heat, elapsed, first, backlog, dt, limit, period, budget,
     acceleration, fixed, capacity, ambient, coefficient, thermal_fixed, insulated) = inputs
    valid = cx.binary('fill', model.cols(0), 1.)
    if len(tets):
        mass = fem_mass_load.emit(cx, tets, vertices, model.cols(17), acceleration, valid, fixed)
        load, inverse = mass[5], mass[3]
    else:
        load, inverse = cx.binary('fill', acceleration, 0.), cx.binary('fill', heat, 0.)
    free = cx.binary('lt', thermal_fixed, 1.)
    reciprocal = emit_recip_or(cx, capacity, free, 0.,
                               seed=lambda ctx, value: ctx.binary('recip_exact', value), steps=0)
    coefficient = cx.select(cx.binary('lt', insulated, 1.), coefficient, 0.)
    ones = cx.binary('fill', heat, 1.)
    zero = cx.binary('fill', origin, 0.)
    cursor = cx.binary('copy', origin)
    deadline = cx.binary('copy', first)
    requested = cx.binary('add', backlog, dt)
    advanced, offset, steps, updates, last, failed = (cx.binary('copy', zero) for _ in range(6))
    committed = cx.binary('fill', heat, 0.)

    def moving():
        return cx.binary('mul', cx.binary('greater', requested, advanced), cx.binary('greater', budget, steps))

    begin = len(cx.ops)
    active = moving()
    candidate = cx.binary('mul', cx.binary('offset', steps, 1.), limit)
    target = cx.select(cx.binary('greater', candidate, requested), requested, candidate)
    end = cx.binary('add', origin, target)
    thermal_first = cx.binary('greater', end, deadline)
    mechanical_first = cx.binary('greater', deadline, end)
    finish = cx.binary('sub', active, cx.binary('mul', active, thermal_first))
    due = cx.binary('sub', active, cx.binary('mul', active, mechanical_first))
    endpoint = cx.select(thermal_first, cx.binary('sub', deadline, origin), target)
    span = cx.select(active, cx.binary('sub', endpoint, offset), 0.)
    stop = cx.select(thermal_first, deadline, end)
    stalled = cx.binary('lt', cx.binary('greater', stop, cursor), 1.)
    cx.issue('add', failed, failed, cx.binary('mul', active, stalled))
    cx.issue('copy_if', cursor, stop, active)
    cx.issue('copy_if', offset, endpoint, active)
    if len(faces):
        exchange = _exchange(cx, faces, position, temperature, ambient, coefficient, span)
        cx.issue('copy_if', heat, cx.binary('add', heat, exchange), cx.binary('mul_rows', ones, active))
    cx.issue('copy_if', elapsed, cx.binary('add', elapsed, span), active)
    step = cx.select(finish, cx.binary('sub', target, advanced), 0.)
    _motion(cx, tets, model, valid, elastic, viscous, position, velocity, fixed, load, inverse,
            cx.binary('mul_rows', ones, step))
    cx.issue('copy_if', advanced, target, finish)
    cx.issue('add', steps, steps, finish)
    _commit(cx, heat, temperature, committed, cx.binary('mul_rows', ones, due), free, reciprocal)
    cx.issue('copy_if', elapsed, zero, due)
    cx.issue('copy_if', last, deadline, due)
    cx.issue('add', updates, updates, due)
    following = cx.binary('add', first, cx.binary('mul', updates, period))
    cx.issue('copy_if', deadline, following, due)
    cx.issue('add', failed, failed, cx.binary('lt', cx.binary('greater', deadline, cursor), 1.))
    end_loop = len(cx.ops)

    cx.issue('copy_if', steps, cx.binary('fill', steps, -1.), moving())
    cx.issue('copy_if', steps, cx.binary('fill', steps, -2.), failed)
    counts = cx.temp(1, 1, nl.int32), cx.temp(1, 1, nl.int32)
    cx.issue('copy', counts[0], steps)
    cx.issue('copy', counts[1], updates)
    outputs = (position, velocity, temperature, cursor, heat, elapsed, deadline, cx.binary('sub', requested, advanced),
               advanced, *counts, last, committed, cx.select(thermal_fixed, committed, 0.))
    return outputs, begin, end_loop


@dataclass(kw_only=True)
class ClockKernel(Kernel):
    faces: int

    def inputs(self, position, velocity, temperature, time, pending_heat, pending_dt, next_thermal_time, remaining_dt,
               dt, mechanical_dt, thermal_period, max_substeps, acceleration, fixed, capacity, ambient, coefficient,
               thermal_fixed=False, insulated=False):
        values = locals().copy()
        count, nodes = len(position), self.shapes[0][2]
        for name, shape, dtype in zip(self.reads, self.shapes, self.dtypes, strict=True):
            value = np.asarray(values[name])
            if name in ('ambient', 'coefficient', 'insulated'):
                tail = (self.faces,)
            elif name in ('position', 'velocity', 'acceleration'):
                tail = (nodes, 3)
            elif name in ('temperature', 'pending_heat', 'fixed', 'capacity', 'thermal_fixed'):
                tail = (nodes,)
            else:
                tail = ()
            if name in STATE or name == 'acceleration':
                if value.dtype != np.float32:
                    raise TypeError('expected float32 ' + name)
                if value.shape != (count, *tail):
                    raise ValueError('invalid shape for ' + name)
            if name == 'max_substeps':
                if value.dtype.kind not in 'iu' or (value < 0).any() or (value > np.iinfo(np.int32).max).any():
                    raise ValueError('expected nonnegative int32 budgets')
            elif dtype == np.int32 and value.dtype != np.bool_:
                raise TypeError('expected boolean ' + name)
            value = np.broadcast_to(value.astype(dtype, copy=False), (count, *tail))
            if tail == (0,):
                value = np.zeros((count, shape[2]), dtype)
            values[name] = value
        data = SimpleNamespace(nenv=count, **{name: values[name] for name in self.reads})
        if (not np.isfinite([data.time, data.pending_dt, data.next_thermal_time, data.remaining_dt,
                             data.dt, data.mechanical_dt, data.thermal_period]).all()
                or (data.next_thermal_time <= data.time).any() or (data.dt < 0).any() or (data.remaining_dt < 0).any()
                or (data.pending_dt < 0).any() or (data.mechanical_dt <= 0).any() or (data.thermal_period <= 0).any()):
            raise ValueError('invalid clock or duration')
        if (data.coefficient < 0).any() or not (data.capacity[data.thermal_fixed == 0] > 0).all():
            raise ValueError('invalid coefficient or free capacity')
        return data

    def run(self, *args, launch=None, **kwargs):
        data = self.inputs(*args, **kwargs)
        outputs = [np.empty_like(getattr(data, name)) for name in STATE]
        outputs.extend(np.empty(data.nenv, dtype) for dtype in (np.float32, np.int32, np.int32, np.float32))
        outputs.extend(np.empty_like(data.temperature) for _ in range(2))
        width = 128 * self.G
        for index, batch in enumerate(self.batches(data)):
            for result, field in zip(outputs, (launch or self.simulate_batch)(*batch), strict=True):
                chunk = result[index * width:(index + 1) * width]
                chunk[:] = field.reshape(width, *result.shape[1:])[:len(chunk)]
        result = FemThermalClock(*outputs)
        clocks = result.time, result.next_thermal_time, result.remaining_dt
        if (result.substeps == -2).any() or not np.isfinite(clocks).all():
            raise FloatingPointError('unrepresentable clock advance')
        if (result.substeps < 0).any():
            raise OverflowError('merged event capacity exhausted; increase event_capacity')
        return result


def build(reference, tets, faces, lame_lambda, lame_mu, bulk, shear, density, G=1, *, event_capacity=32):
    """Specialize shared geometry/material and the maximum number of distinct events per frame."""
    if not isinstance(event_capacity, int) or not 0 < event_capacity <= 2**24:
        raise ValueError('expected positive event capacity up to 2**24')
    volume, values = _reference(reference, tets)
    if not len(reference):
        raise ValueError('expected at least one node')
    exterior = {tuple(sorted(row)) for row in _topology(reference, tets)[3].tolist()}
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected triangle indices')
    for row in faces.tolist():
        key = tuple(sorted(row))
        if key not in exterior:
            raise ValueError('expected unique exterior faces')
        exterior.remove(key)
    material = [np.broadcast_to(np.asarray(field, np.float32), (len(tets),))
                for field in (lame_lambda, lame_mu, bulk, shear, density)]
    if not np.isfinite(material).all() or (material[-1] < 0).any():
        raise ValueError('invalid material')
    inverse = values[:, :9]
    base = -(inverse[:, :3] + inverse[:, 3:6] + inverse[:, 6:])
    table = np.concatenate((base, inverse, -volume[:, None], *(field[:, None] for field in material)), axis=1)
    cx = Context(G)
    nodes, triangles = len(reference), max(len(faces), 1)
    vector, scalar, node, face = (nodes, 3), (1, 1), (nodes, 1), (triangles, 1)
    tails = (vector, vector, node, scalar, node, *([scalar] * 7), vector, node, node, face, face, node, face)
    types = tuple(np.int32 if name in ('max_substeps', 'fixed', 'thermal_fixed', 'insulated') else np.float32
                  for name in BINDING.reads)
    inputs = [cx.temp(*tail, nl.int32 if dtype == np.int32 else nl.float32)
              for tail, dtype in zip(tails, types, strict=True)]
    model = cx.temp(max(1, len(tets)), 18)
    vertices = cx.temp(max(1, 4 * len(tets)), 3)
    constants = np.broadcast_to(table if len(tets) else np.float32(0), cx.shapes[model.slot]).copy()
    coords = np.broadcast_to(reference[tets.T.ravel()] if len(tets) else np.float32(0), cx.shapes[vertices.slot]).copy()
    elastic = any(field.any() for field in material[:2])
    viscous = any(field.any() for field in material[2:4])
    results, begin, end = emit(cx, inputs, model, vertices, tets, faces, elastic, viscous)
    outputs = tuple(field.slot for field in results)
    shapes, dtypes = tuple(cx.shapes), tuple(cx.dtypes)
    setup, body, commit = tuple(cx.ops[:begin]), tuple(cx.ops[begin:end]), tuple(cx.ops[end:])
    cx.instructions['DMA'] = len(inputs) + 2 + len(outputs)

    @nki.jit
    def kernel(position, velocity, temperature, time, pending_heat, pending_dt, next_thermal_time, remaining_dt,
               dt, mechanical_dt, thermal_period, max_substeps, acceleration, fixed, capacity, ambient, coefficient,
               thermal_fixed, insulated):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        sources = (position, velocity, temperature, time, pending_heat, pending_dt, next_thermal_time, remaining_dt,
                   dt, mechanical_dt, thermal_period, max_substeps, acceleration, fixed, capacity, ambient, coefficient,
                   thermal_fixed, insulated, _conv.shared_constant(constants), _conv.shared_constant(coords))
        for index, source in enumerate(sources):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, setup)

        def event(index):
            execute_ops(slots, body)

        nl.fori_loop(0, event_capacity, event, unroll=False)
        execute_ops(slots, commit)
        results = []
        for slot in outputs:
            value = nl.ndarray(shapes[slot], dtype=dtypes[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=value, src=slots[slot])
            results.append(value)
        return tuple(results)

    return ClockKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       kernel, shapes[:len(inputs)], types, faces=len(faces))


def fem_thermal_clock(*args, reference, tets, faces, lame_lambda, lame_mu, bulk, shear, density,
                      G=1, event_capacity=32, **kwargs):
    return build(reference, tets, faces, lame_lambda, lame_mu, bulk, shear, density, G,
                 event_capacity=event_capacity).run(*args, **kwargs)
