"""Consistent tetrahedral heat loads and constrained nodal updates on NKI."""

from collections import namedtuple
from dataclasses import dataclass
from itertools import combinations
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives import matvec as _matvec
from neuron_sim.fem.core.fem_boundary_mesh import kernel as boundary
from neuron_sim.runtime.conv import CAPACITY, CapacityError, Context, Kernel, execute_ops, scatter_add_static
from neuron_sim.primitives.vector_math.kernel import _join, _release, _scale, emit_cross, emit_dot3, emit_mat_t_vec, emit_mat_vec
from neuron_sim.fem.core.fem_deformation_gradient import _reference
from neuron_sim.primitives.prim_recip import emit_div, emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.fem.thermal.fem_volume_heat.static import BINDING
from neuron_sim.types import Binding

SOURCE_BINDING = Binding(
    'fem_volume_heat',
    ('current', 'heat_capacity', 'temperature', 'dt', 'source', 'corner_source', 'fixed', 'cumulative_heat'),
    ('current_volume', 'element_power', 'nodal_capacity', 'nodal_heat', 'fixed_heat', 'input_heat',
     'cumulative_heat', 'delta_temperature', 'temperature'),
)
FemVolumeHeat = namedtuple('FemVolumeHeat', ('reference_volume', *SOURCE_BINDING.writes))
FemVolumeConduction = namedtuple('FemVolumeConduction', BINDING.writes)


def _volume(cx, current, tets):
    edges = [cx.temp(len(tets), 3) for _ in range(3)]
    for row, nodes in enumerate(tets):
        base = current.rows(nodes[0], 1)
        for edge, node in zip(edges, nodes[1:], strict=True):
            cx.issue('sub', edge.rows(row, 1), current.rows(node, 1), base)
    normal = emit_cross(cx, edges[1], edges[2])
    signed = emit_dot3(cx, edges[0], normal)
    _release(cx, *edges, normal)
    magnitude = cx.binary('abs', signed)
    cx.release(signed)
    cx.issue('scale', magnitude, magnitude, 1 / 6)
    return magnitude


def emit(cx, tets, reference_volume, volume, current, heat_capacity, temperature, dt, source, corner_source,
         fixed, cumulative_heat):
    """Borrow resident fields and return the nine dynamic outputs in binding order."""
    current_volume = _volume(cx, current, tets)
    measure = current_volume if volume == 'current' else reference_volume
    quarter = cx.binary('scale', measure, .25)
    total = cx.temp(len(tets), 1)
    cx.issue('sum_cols', total, corner_source)
    element = cx.temp(len(tets), 4)
    storage = cx.binary('mul', heat_capacity, reference_volume)
    cx.issue('scale', storage, storage, .25)
    capacity = cx.binary('fill', temperature, 0.)
    power = cx.binary('fill', temperature, 0.)
    for local in range(4):
        column = element.cols(local)
        cx.issue('add', column, total, corner_source.cols(local))
        cx.issue('scale', column, column, .2)
        cx.issue('add', column, column, source)
        cx.issue('mul', column, column, quarter)
        indices = [nodes[local] for nodes in tets]
        scatter_add_static(cx, capacity, indices, storage)
        scatter_add_static(cx, power, indices, column)
    _release(cx, storage, total, quarter)
    heat = cx.binary('mul_rows', power, dt)
    cx.release(power)
    supplied = cx.binary('copy', heat.rows(0, 1))
    for node in range(1, heat.shape[0]):
        cx.issue('add', supplied, supplied, heat.rows(node, 1))
    history = cx.binary('add', cumulative_heat, supplied)
    negative = cx.binary('neg', heat)
    reaction = cx.select(fixed, negative, 0.)
    cx.release(negative)
    zero = cx.binary('fill', capacity, 0.)
    active = cx.binary('greater', capacity, zero)
    cx.issue('copy_if', active, zero, fixed)
    cx.release(zero)
    safe = cx.select(active, capacity, 1.)
    quotient = emit_div(cx, heat, safe)
    cx.release(safe)
    delta = cx.select(active, quotient, 0.)
    _release(cx, active, quotient)
    candidate = cx.binary('add', temperature, delta)
    changed = cx.binary('abs', delta)
    updated = cx.select(changed, candidate, temperature)
    _release(cx, candidate, changed)
    return current_volume, element, capacity, heat, reaction, supplied, history, delta, updated


@dataclass(kw_only=True)
class HeatKernel(Kernel):
    reference_volume: np.ndarray
    node_count: int

    def run(self, current, heat_capacity, temperature, dt, *, source=0, corner_source=0, fixed=False,
            cumulative_heat=0):
        nenv = len(current)
        nodes = (nenv, self.node_count)
        elements = (nenv, len(self.reference_volume))
        if current.shape != (*nodes, 3) or temperature.shape != nodes:
            raise ValueError('expected current (env, node, 3) and temperature (env, node)')
        if current.dtype != np.float32 or temperature.dtype != np.float32:
            raise TypeError('expected float32 coordinates and temperature')
        fixed = np.broadcast_to(fixed, nodes)
        if fixed.dtype != np.bool_:
            raise TypeError('expected boolean fixed mask')

        def field(value, shape):
            return np.broadcast_to(np.asarray(value, np.float32), shape)

        data = SimpleNamespace(nenv=nenv, current=current, heat_capacity=field(heat_capacity, elements),
                               temperature=temperature, dt=field(dt, (nenv,)), source=field(source, elements),
                               corner_source=field(corner_source, (*elements, 4)), fixed=fixed,
                               cumulative_heat=field(cumulative_heat, (nenv,)))
        if not all(np.isfinite(getattr(data, name)).all() for name in self.reads):
            raise ValueError('expected finite geometry and thermal inputs')
        if (data.heat_capacity <= 0).any() or (data.dt < 0).any():
            raise ValueError('expected positive heat capacity and nonnegative dt')
        if not len(self.reference_volume):
            data.heat_capacity = np.ones((nenv, 1), np.float32)
            data.source = np.zeros((nenv, 1), np.float32)
            data.corner_source = np.zeros((nenv, 1, 4), np.float32)
        if not self.node_count:
            data.current = np.zeros((nenv, 1, 3), np.float32)
            data.temperature = np.zeros((nenv, 1), np.float32)
            data.fixed = np.zeros((nenv, 1), bool)
        shapes = (elements, (*elements, 4), nodes, nodes, nodes, (nenv,), (nenv,), nodes, nodes)
        outputs = [np.empty(shape, np.float32) for shape in shapes]
        width = 128 * self.G
        for batch, args in enumerate(self.batches(data)):
            for target, result in zip(outputs, self.simulate_batch(*args), strict=True):
                if not target.size:
                    continue
                chunk = target[batch * width:(batch + 1) * width]
                chunk[:] = result.reshape(width, *target.shape[1:])[:len(chunk)]
        if not np.isfinite(outputs[0]).all():
            raise ValueError('expected finite current volume')
        return FemVolumeHeat(self.reference_volume.copy(), *outputs)


def build(reference, tets, G=1, *, volume='reference'):
    """Specialize to topology, static reference volume and choice of source measure."""
    if volume not in ('reference', 'current'):
        raise ValueError('expected reference or current volume')
    if not np.isfinite(reference).all():
        raise ValueError('expected finite reference geometry')
    rest, _ = _reference(reference, tets)
    cx = Context(G)
    nodes, elements = max(1, len(reference)), max(1, len(tets))
    topology = tets.tolist() or [[0, 0, 0, 0]]
    inputs = (cx.temp(nodes, 3), cx.temp(elements, 1), cx.temp(nodes, 1), cx.temp(1, 1),
              cx.temp(elements, 1), cx.temp(elements, 4), cx.temp(nodes, 1, nl.int32), cx.temp(1, 1))
    geometry = cx.temp(elements, 1)
    constants = np.zeros(cx.shapes[geometry.slot], np.float32)
    constants[:, :, :len(rest), 0] = rest
    outputs = tuple(tile.slot for tile in emit(cx, topology, geometry, volume, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + 1 + len(outputs)

    @nki.jit
    def kernel(current, heat_capacity, temperature, dt, source, corner_source, fixed, cumulative_heat):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        fields = (current, heat_capacity, temperature, dt, source, corner_source, fixed, cumulative_heat)
        for index, field in enumerate(fields):
            nisa.dma_copy(dst=slots[index], src=field)
        nisa.dma_copy(dst=slots[len(fields)], src=_conv.shared_constant(constants))
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return HeatKernel(SOURCE_BINDING.segment, SOURCE_BINDING.reads, SOURCE_BINDING.writes, G,
                      cx.instructions, cx.slot_bytes,
                      kernel, shapes[:len(inputs)], (np.float32,) * 6 + (np.int32, np.float32),
                      reference_volume=rest, node_count=len(reference))


def fem_volume_heat(reference, tets, current, heat_capacity, temperature, dt, *, volume='reference', G=1, **options):
    return build(reference, tets, G, volume=volume).run(current, heat_capacity, temperature, dt, **options)


def _corners(cx, indices, nodes, positions, temperature):
    weights = [boundary._pairs(cx, indices.cols(col), nodes) for col in range(indices.shape[1])]
    points = [boundary._gather(cx, mask, positions) for mask in weights]
    local = [_matvec.emit_jv(cx, mask, temperature) for mask in weights]
    return weights, points, local


def _assemble(cx, weights, loads):
    result = cx.temp(weights[0].shape[1], 1)
    cx.issue('fill', result, result, 0.)
    for mask, load in zip(weights, loads, strict=True):
        contribution = _matvec.emit_jtf(cx, mask, load)
        cx.issue('add', result, result, contribution)
        cx.release(contribution)
    _release(cx, *weights)
    return result


def _conduct(cx, reference, tets, nodes, temperature, conductivity, dt, active):
    weights, points, local = _corners(cx, tets, nodes, reference, temperature)
    counts = cx.binary('add', weights[0], weights[1])
    for mask in weights[2:]:
        cx.issue('add', counts, counts, mask)
    repeated = cx.binary('ge', counts, 2.)
    cx.release(counts)
    duplicates = cx.temp(tets.shape[0], 1)
    cx.issue('sum_cols', duplicates, repeated)
    cx.release(repeated)
    for point, value in zip(points[1:], local[1:], strict=True):
        cx.issue('sub', point, point, points[0])
        cx.issue('sub', value, value, local[0])
    normals = [emit_cross(cx, points[head], points[tail]) for head, tail in ((2, 3), (3, 1), (1, 2))]
    determinant = emit_dot3(cx, points[1], normals[0])
    _release(cx, *points)
    magnitude = cx.binary('abs', determinant)
    zero = cx.binary('fill', magnitude, 0.)
    live = cx.binary('greater', magnitude, zero)
    cx.issue('copy_if', live, zero, duplicates)
    disabled = cx.binary('lt', active, 1)
    cx.issue('copy_if', live, zero, disabled)
    _release(cx, disabled, duplicates, zero)
    inverse = emit_recip_or(cx, determinant, live, 0., seed=lambda ctx, tile: ctx.binary('recip_exact', tile), steps=0)
    adjugate = _join(cx, *normals)
    basis = _scale(cx, inverse, adjugate)
    delta = _join(cx, *local[1:])
    _release(cx, determinant, inverse, adjugate, *normals, *local)
    gradient = emit_mat_t_vec(cx, basis, delta)
    material = cx.select(live, conductivity, 0.)
    cx.issue('neg', material, material)
    flux = _scale(cx, material, gradient)
    inactive = cx.binary('le', live, 0.)
    zero = cx.binary('fill', live, 0.)
    for field in (gradient, flux):
        for axis in range(3):
            cx.issue('copy_if', field.cols(axis), zero, inactive)
    _release(cx, inactive, zero)
    projection = emit_mat_vec(cx, basis, flux)
    cx.issue('scale', magnitude, magnitude, 1 / 6)
    cx.issue('mul_rows', magnitude, magnitude, dt)
    loads = _scale(cx, magnitude, projection)
    _release(cx, basis, delta, material, projection, magnitude)
    first = cx.temp(tets.shape[0], 1)
    cx.issue('sum_cols', first, loads)
    cx.issue('neg', first, first)
    conducted = _assemble(cx, weights, [first, loads.cols(0), loads.cols(1), loads.cols(2)])
    _release(cx, first, loads)
    return gradient, flux, conducted, live


def _live_faces(cx, faces, tets, live):
    owner = cx.temp(faces.shape[0], tets.shape[0])
    cx.issue('fill', owner, owner, 1.)
    for corner in range(3):
        member = boundary._pairs(cx, faces.cols(corner), tets.cols(0))
        for col in range(1, 4):
            match = boundary._pairs(cx, faces.cols(corner), tets.cols(col))
            cx.issue('add', member, member, match)
            cx.release(match)
        cx.issue('mul', owner, owner, member)
        cx.release(member)
    valid = _matvec.emit_jv(cx, owner, live)
    cx.release(owner)
    return valid


def _convection(cx, nodes, faces, current, temperature, dt, ambient, coefficient, insulated, valid):
    weights, points, local = _corners(cx, faces, nodes, current, temperature)
    normal = boundary._area_vector(cx, *points)
    squared = emit_dot3(cx, normal, normal)
    _release(cx, *points, normal)
    safe = cx.select(squared, squared, 1.)
    inverse = emit_rsqrt(cx, safe)
    area = cx.binary('mul', squared, inverse)
    cx.issue('scale', area, area, .5)
    scale = cx.select(valid, coefficient, 0.)
    zero = cx.binary('fill', scale, 0.)
    cx.issue('copy_if', scale, zero, insulated)
    cx.issue('mul', scale, scale, area)
    cx.issue('mul_rows', scale, scale, dt)
    cx.issue('scale', scale, scale, 1 / 12)
    _release(cx, zero, area, squared, safe, inverse)
    for value in local:
        cx.issue('sub', value, ambient, value)
    total = cx.binary('add', local[0], local[1])
    cx.issue('add', total, total, local[2])
    for value in local:
        cx.issue('add', value, total, value)
        cx.issue('mul', value, value, scale)
    result = _assemble(cx, weights, local)
    _release(cx, total, scale, *local)
    return result


def emit_conduction(cx, nodes, reference, tets, faces, current, temperature, capacity, conductivity, dt,
                    active, fixed, ambient, coefficient, insulated):
    """Return the seven resident fields and a live-cell mask for material validation."""
    gradient, flux, conducted, live = _conduct(cx, reference, tets, nodes, temperature, conductivity, dt, active)
    valid = _live_faces(cx, faces, tets, live)
    surface = _convection(cx, nodes, faces, current, temperature, dt, ambient, coefficient, insulated, valid)
    cx.release(valid)
    net = cx.binary('add', conducted, surface)
    negative = cx.binary('neg', net)
    reaction = cx.select(fixed, negative, 0.)
    free = cx.binary('lt', fixed, 1)
    safe = cx.select(free, capacity, 1.)
    delta = emit_div(cx, net, safe)
    candidate = cx.binary('add', temperature, delta)
    moving = cx.binary('abs', net)
    updated = cx.select(moving, candidate, temperature)
    cx.issue('copy_if', updated, temperature, fixed)
    _release(cx, negative, free, safe, delta, candidate, moving)
    return gradient, flux, conducted, surface, net, reaction, updated, live


def _validate_faces(tets, faces):
    counts = {}
    for tet in tets.tolist():
        if len(set(tet)) == 4:
            for face in combinations(sorted(tet), 3):
                counts[face] = counts.get(face, 0) + 1
    for face in faces.tolist():
        if counts.pop(tuple(sorted(face)), 0) != 1:
            raise ValueError('expected unique exterior tetrahedron faces')


@dataclass(kw_only=True)
class ConductionKernel(Kernel):
    sizes: tuple

    def run(self, reference, tets, faces, current, temperature, capacity, conductivity, dt,
            active=True, fixed=False, ambient=0, coefficient=0, insulated=False):
        nodes, elements, triangles = self.sizes
        nenv = len(current)
        if (reference.shape != (nodes, 3) or current.shape != (nenv, nodes, 3)
                or temperature.shape != (nenv, nodes)):
            raise ValueError('inconsistent geometry and temperature shapes')
        if any(field.dtype != np.float32 for field in (reference, current, temperature)):
            raise TypeError('expected float32 geometry and temperature')
        for indices, shape in ((tets, (elements, 4)), (faces, (triangles, 3))):
            if indices.shape != shape or indices.dtype.kind not in 'iu':
                raise ValueError('expected matching integer connectivity')
            if (indices < 0).any() or (indices >= nodes).any():
                raise IndexError('node index out of bounds')
        if triangles:
            _validate_faces(tets, faces)

        def field(value, size, mask=False):
            array = np.broadcast_to(np.asarray(value, dtype=None if mask else np.float32), (nenv, size))
            if mask and array.dtype != np.bool_:
                raise TypeError('expected boolean masks')
            return array

        data = SimpleNamespace(nenv=nenv, current=current, temperature=temperature, capacity=field(capacity, nodes),
                               conductivity=field(conductivity, elements), dt=np.broadcast_to(np.float32(dt), (nenv,)),
                               active=field(active, elements, True), fixed=field(fixed, nodes, True),
                               ambient=field(ambient, triangles), coefficient=field(coefficient, triangles),
                               insulated=field(insulated, triangles, True))
        if not all(np.isfinite(value).all() for value in (reference, current, temperature, data.capacity, data.dt,
                                                          ambient, coefficient)):
            raise ValueError('expected finite geometry and thermal fields')
        if (data.capacity[~data.fixed] <= 0).any() or (data.dt < 0).any() or (data.coefficient < 0).any():
            raise ValueError('expected positive free capacity and nonnegative dt and coefficient')
        for name, array in (('reference', reference), ('tets', tets), ('faces', faces)):
            setattr(data, name, np.broadcast_to(array, (nenv, *array.shape)))
        for name in self.input_names:
            array = getattr(data, name)
            if array.ndim > 1 and not array.shape[1]:
                setattr(data, name, np.full((nenv, 1, *array.shape[2:]), int(name == 'capacity'), array.dtype))
        shapes = [(nenv, elements, 3)] * 2 + [(nenv, nodes)] * 5
        outputs = [np.empty(shape, np.float32) for shape in shapes]
        width = 128 * self.G
        for batch, args in enumerate(self.batches(data)):
            start = batch * width
            count = min(width, nenv - start)
            *fields, live = self.simulate_batch(*args)
            material = data.conductivity[start:start + count][live.reshape(width, -1)[:count] != 0]
            if not np.isfinite(material).all() or (material < 0).any():
                raise ValueError('expected finite nonnegative conductivity')
            for output, value in zip(outputs, fields, strict=True):
                if output.size:
                    output[start:start + count] = value.reshape(width, *output.shape[1:])[:count]
        return FemVolumeConduction(*outputs)


def build_conduction(nodes, elements, triangles, G=1):
    """Specialize only the three mesh dimensions; connectivity is a physical input."""
    cx = Context(G)
    sizes = nodes, elements, triangles
    nodes, elements, triangles = (max(1, count) for count in sizes)
    inputs = (cx.temp(nodes, 3), cx.temp(elements, 4, nl.int32), cx.temp(triangles, 3, nl.int32),
              cx.temp(nodes, 3), cx.temp(nodes, 1), cx.temp(nodes, 1), cx.temp(elements, 1), cx.temp(1, 1),
              cx.temp(elements, 1, nl.int32), cx.temp(nodes, 1, nl.int32), cx.temp(triangles, 1),
              cx.temp(triangles, 1), cx.temp(triangles, 1, nl.int32))
    indices = cx.temp(nodes, 1, nl.int32)
    sequence = np.broadcast_to(np.arange(nodes, dtype=np.int32)[:, None], cx.shapes[indices.slot]).copy()
    outputs = tuple(tile.slot for tile in emit_conduction(cx, indices, *inputs))
    if cx.slot_bytes > CAPACITY:
        raise CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + 1 + len(outputs)

    @nki.jit
    def kernel(reference, tets, faces, current, temperature, capacity, conductivity, dt,
               active, fixed, ambient, coefficient, insulated):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        fields = (reference, tets, faces, current, temperature, capacity, conductivity, dt,
                  active, fixed, ambient, coefficient, insulated)
        for index, field in enumerate(fields):
            nisa.dma_copy(dst=slots[index], src=field)
        nisa.dma_copy(dst=slots[len(fields)], src=_conv.shared_constant(sequence))
        boundary._execute(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    names = ('reference', 'tets', 'faces', *BINDING.reads)
    types = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:len(inputs)])
    return ConductionKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                            kernel, shapes[:len(inputs)], types, input_names=names,
                            output_names=(*BINDING.writes, 'live'), sizes=sizes)


def fem_volume_conduction(reference, tets, faces, current, temperature, capacity, conductivity, dt,
                          active=True, fixed=False, ambient=0, coefficient=0, insulated=False, *, G=1):
    kernel = build_conduction(len(reference), len(tets), len(faces), G)
    return kernel.run(reference, tets, faces, current, temperature, capacity, conductivity, dt,
                      active, fixed, ambient, coefficient, insulated)
