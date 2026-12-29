"""Convected-domain PIC with node-owned quadrature and stable support compaction."""

from collections import namedtuple
from dataclasses import dataclass
from itertools import product
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.mpm.core.mpm_grid_update.static import NODE_TINY
from neuron_sim.mpm.core.mpm_quadratic_transfer import kernel as mpm_quadratic_transfer
from neuron_sim.mpm.core.mpm_quadratic_transfer.kernel import _scratch
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('mpm_convected_domain',
                  ('position', 'mass', 'velocity', 'valid', 'reference_half_axes', 'deformation_gradient', 'dt'),
                  ('corners', 'domain_valid', 'node_index', 'neighbor_valid', 'weight_sum', 'weight',
                   'weight_gradient', 'updated', 'grid_mass', 'grid_momentum', 'grid_velocity',
                   'particle_velocity_new', 'particle_position'))
Transfer = namedtuple('Transfer', BINDING.writes)
ParticleData = make_data_class(BINDING.reads + BINDING.writes)
SLOTS = 216


@dataclass(frozen=True)
class Grid(mpm_quadratic_transfer.Grid):
    matrix_axes: bool = False


def _issue(cx, kind, dst, src, arg=None):
    cx.ops.append((kind, dst.ref(), src.ref(), arg.ref() if isinstance(arg, _conv.Tile) else arg))
    if kind in ('scan', 'gather'):
        cx.instructions['GpSimd' if kind == 'gather' else 'Vector'] += cx.G * dst.shape[0]
    else:
        cx.instructions['Vector'] += 1
    return dst


def _wide(cx, column, width):
    return _issue(cx, 'expand', cx.temp(column.shape[0], width), column)


def _positive(cx, value, floor=0.):
    return cx.binary('greater', value, cx.binary('fill', value, floor))


def _finite(cx, value):
    exponent = cx.binary('mask_bits', value, 0x7f800000)
    result = cx.temp(value.shape[0], 1)
    cx.issue('min_cols', result, cx.binary('lt', exponent, float('inf')))
    return result


def _right_handed(cx, matrix):
    area = _math.emit_cross(cx, matrix.cols(3, 3), matrix.cols(6, 3))
    return _positive(cx, _math.emit_dot3(cx, matrix.cols(0, 3), area))


def _geometry(cx):
    fields, op = cx.fields, cx.binary
    active = op('copy', fields['valid'])
    for name in BINDING.reads[:-1]:
        if name != 'valid':
            cx.issue('mul', active, active, _finite(cx, fields[name]))
    cx.issue('mul', active, active, _positive(cx, fields['mass']))
    reference = fields['reference_half_axes']
    reference = cx.select(_wide(cx, active, reference.shape[1]), reference, 0.)
    if reference.shape[1] == 3:
        matrix = cx.temp(active.shape[0], 9)
        cx.issue('fill', matrix, matrix, 0.)
        for axis in range(3):
            length = reference.cols(axis)
            cx.issue('mul', active, active, _positive(cx, length))
            cx.issue('copy', matrix.cols(4 * axis), length)
    else:
        matrix = reference
        cx.issue('mul', active, active, _right_handed(cx, matrix))
    deformation = cx.select(_wide(cx, active, 9), fields['deformation_gradient'], 0.)
    cx.issue('mul', active, active, _right_handed(cx, deformation))
    axes = _math.emit_mat_mat(cx, deformation, matrix)
    columns = _math.emit_mat_t(cx, axes)
    corners = fields['corners']
    for corner, signs in enumerate(product((-1, 1), repeat=3)):
        with _scratch(cx):
            offset = op('scale', columns.cols(0, 3), float(signs[0]))
            for axis in (1, 2):
                cx.issue('add' if signs[axis] > 0 else 'sub', offset, offset, columns.cols(axis * 3, 3))
            cx.issue('add', corners.cols(3 * corner, 3), fields['position'], offset)
    cx.issue('mul', active, active, _finite(cx, corners))
    cx.issue('copy', fields['domain_valid'], active)
    cx.issue('copy', corners, cx.select(_wide(cx, active, 24), corners, 0.))


def _axis(cx, point, spec, coordinate, inside, basis, slope):
    size, origin, step = spec
    op = cx.binary
    local = op('scale', op('offset', point, -origin), 1. / step)
    overlap = op('mul', op('ge', local, -1.5), op('lt', local, size + .5))
    local = cx.select(overlap, local, 0.)
    shifted = op('offset', local, -.5)
    integer = cx.temp(*local.shape, nl.int32)
    cx.issue('copy', integer, shifted)
    rounded = op('copy', integer)
    center = op('offset', op('sub', rounded, op('greater', rounded, shifted)), 1.)
    delta = op('sub', local, center)
    width = inside.shape[1]
    offset = _issue(cx, 'difference', cx.temp(*inside.shape), coordinate, center)
    for mask in (_wide(cx, overlap, width), op('ge', offset, -1.), op('le', offset, 1.)):
        cx.issue('mul', inside, inside, mask)
    middle = op('offset', op('neg', op('mul', delta, delta)), .75)
    _issue(cx, 'expand', basis, middle)
    _issue(cx, 'expand', slope, op('scale', delta, -2.))
    for sign, comparison in ((-1., 'le'), (1., 'ge')):
        mask = op(comparison, offset, sign)
        side = op('offset', delta, sign * .5)
        cx.issue('copy_if', slope, _wide(cx, side, width), mask)
        cx.issue('copy_if', basis, _wide(cx, op('scale', op('mul', side, side), .5), width), mask)
    cx.issue('scale', slope, slope, 1. / step)


def _integrate(cx, axes, coordinates, support, weight, gradients):
    op = cx.binary
    for tile in (support, weight, *gradients):
        cx.issue('fill', tile, tile, 0.)
    for corner in range(8):
        with _scratch(cx):
            inside = _wide(cx, op('copy', cx.fields['domain_valid']), weight.shape[1])
            basis = [cx.temp(*weight.shape) for _ in axes]
            slopes = [cx.temp(*weight.shape) for _ in axes]
            for axis, spec in enumerate(axes):
                point = cx.fields['corners'].cols(3 * corner + axis)
                with _scratch(cx):
                    _axis(cx, point, spec, coordinates.rows(axis, 1), inside, basis[axis], slopes[axis])
            cx.issue('add', support, support, inside)
            cx.issue('scale', inside, inside, .125)
            value = op('mul', op('mul', basis[0], basis[1]), basis[2])
            cx.issue('add', weight, weight, op('mul', value, inside))
            for axis, gradient in enumerate(gradients):
                with _scratch(cx):
                    term = op('mul', slopes[axis], basis[(axis + 1) % 3])
                    cx.issue('mul', term, term, basis[(axis + 2) % 3])
                    cx.issue('add', gradient, gradient, op('mul', term, inside))
    total = cx.fields['weight_sum']
    cx.issue('sum_cols', total, weight)
    updated = _positive(cx, total)
    cx.issue('copy', cx.fields['updated'], updated)
    inverse = emit_recip_or(cx, total, updated, 1.)
    _issue(cx, 'times', weight, weight, inverse)
    for gradient in gradients:
        with _scratch(cx):
            derivative = cx.temp(*total.shape)
            cx.issue('sum_cols', derivative, gradient)
            correction = _issue(cx, 'times', cx.temp(*weight.shape), weight, derivative)
            cx.issue('sub', gradient, gradient, correction)
            _issue(cx, 'times', gradient, gradient, inverse)


def _compact(cx, support, ranks, weight, gradients):
    """Invert each row's inclusive support scan by parallel lower bounds."""
    fields, op = cx.fields, cx.binary
    particles, nodes = support.shape
    prefix = _issue(cx, 'scan', cx.temp(*support.shape), _positive(cx, support), op('fill', support, 1.))
    target = cx.temp(particles, SLOTS)
    _issue(cx, 'repeat', target, ranks)
    valid = _issue(cx, 'below', cx.temp(*target.shape), target, prefix.cols(nodes - 1))
    cx.issue('copy', fields['neighbor_valid'], valid)
    index = op('fill', target, 0.)
    keys = cx.temp(*target.shape, nl.int32)
    for power in reversed(range((nodes - 1).bit_length())):
        with _scratch(cx):
            candidate = op('offset', index, float(1 << power))
            fits = op('lt', candidate, float(nodes))
            probe = op('mul', fits, op('offset', candidate, -1.))
            cx.issue('copy', keys, probe)
            count = _issue(cx, 'gather', cx.temp(*target.shape), prefix, keys)
            accept = op('mul', fits, op('le', op('sub', count, target), 0.))
            cx.issue('copy_if', index, candidate, accept)
    cx.issue('copy', fields['node_index'], cx.select(valid, index, -1.))
    cx.issue('copy', keys, index)
    values = cx.temp(*target.shape)
    for component, source in enumerate((weight, *gradients)):
        _issue(cx, 'gather', values, source, keys)
        cx.issue('mul', values, values, valid)
        if component == 0:
            cx.issue('copy', fields['weight'], values)
        else:
            _issue(cx, 'interleave', fields['weight_gradient'], values, component - 1)


def _transfer(cx, weight):
    fields, op = cx.fields, cx.binary
    particles, nodes = weight.shape
    updated = fields['updated']
    amount = _issue(cx, 'times', cx.temp(*weight.shape), weight, cx.select(updated, fields['mass'], 0.))
    grid_mass = fields['grid_mass']
    for particle in range(particles):
        row = amount.rows(particle, 1)
        if particle:
            cx.issue('add', grid_mass, grid_mass, row)
        else:
            cx.issue('copy', grid_mass, row)
    # a node at or below the smallest normal float32 is empty (mpm_grid_update.static.held): its reciprocal is inf
    inverse = emit_recip_or(cx, grid_mass, _positive(cx, grid_mass, NODE_TINY), 0.)
    for axis in range(3):
        with _scratch(cx):
            speed = cx.select(updated, fields['velocity'].cols(axis), 0.)
            impulse = _issue(cx, 'times', cx.temp(*weight.shape), amount, speed)
            momentum = op('copy', impulse.rows(0, 1))
            for particle in range(1, particles):
                cx.issue('add', momentum, momentum, impulse.rows(particle, 1))
            velocity = op('mul', momentum, inverse)
            _issue(cx, 'interleave', fields['grid_momentum'], momentum, axis)
            _issue(cx, 'interleave', fields['grid_velocity'], velocity, axis)
            terms = op('mul_rows', weight, velocity)
            sample = cx.temp(particles, 1)
            cx.issue('sum_cols', sample, terms)
            advance = op('mul_rows', sample, fields['dt'])
            cx.issue('copy_if', fields['particle_velocity_new'].cols(axis), sample, updated)
            position = fields['particle_position'].cols(axis)
            cx.issue('copy_if', position, op('add', position, advance), updated)


def emit(cx, axes, constants):
    fields = cx.fields
    with _scratch(cx):
        _geometry(cx)
    cx.issue('copy', fields['particle_velocity_new'], fields['velocity'])
    cx.issue('copy', fields['particle_position'], fields['position'])
    if not constants:
        for name in ('node_index', 'neighbor_valid', 'weight_sum', 'weight', 'weight_gradient', 'updated'):
            cx.issue('fill', fields[name], fields[name], -1 if name == 'node_index' else 0)
        return
    coordinates, ranks = constants
    with _scratch(cx):
        shape = (fields['mass'].shape[0], coordinates.shape[1])
        support, weight, *gradients = [cx.temp(*shape) for _ in range(5)]
        with _scratch(cx):
            _integrate(cx, axes, coordinates, support, weight, gradients)
        with _scratch(cx):
            _compact(cx, support, ranks, weight, gradients)
        _transfer(cx, weight)


def execute_ops(slots, ops):
    for instruction in ops:
        kind, dest, left, right = instruction
        dst, src = _conv._view(slots, dest), _conv._view(slots, left)
        if kind in ('expand', 'repeat'):
            axis = 3 if kind == 'expand' else 2
            nisa.tensor_copy(dst=dst, src=src.broadcast(axis, dst.shape[axis]), engine=nisa.vector_engine)
        elif kind in ('difference', 'times', 'below'):
            column = _conv._view(slots, right).broadcast(3, dst.shape[3])
            if kind == 'difference':
                nisa.tensor_tensor(dst=dst, data1=src.broadcast(2, dst.shape[2]), data2=column,
                                   op=nl.subtract, engine=nisa.vector_engine)
            else:
                nisa.tensor_tensor(dst=dst, data1=src, data2=column, op=nl.multiply if kind == 'times' else nl.less,
                                   engine=nisa.vector_engine)
        elif kind in ('scan', 'gather'):
            other = _conv._view(slots, right)
            for group in range(dst.shape[1]):
                for row in range(dst.shape[2]):
                    if kind == 'scan':
                        nisa.tensor_tensor_scan(dst=dst[:, group, row, :], data0=other[:, group, row, :],
                                                data1=src[:, group, row, :], initial=0., op0=nl.multiply, op1=nl.add)
                    else:
                        nisa.nc_n_gather(dst=dst[:, group, row, :], data=src[:, group, row, :],
                                         indices=other[:, group, row, :].view(nl.uint32))
        elif kind == 'interleave':
            nisa.tensor_copy(dst=dst[:, :, :, right::3], src=src, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def build(m, G=1):
    axes = m.axes()
    nodes = prod(axis[0] for axis in axes)
    if not m.nparticle:
        raise ValueError('build requires positive particle capacity')
    cx = _conv.Context(G)
    widths = (3, 1, 3, 1, 9 if m.matrix_axes else 3, 9, 1, 24, 1, SLOTS, SLOTS, 1, SLOTS, 3 * SLOTS,
              1, nodes, 3 * nodes, 3 * nodes, 3, 3)
    integers = ('valid', 'domain_valid', 'node_index', 'neighbor_valid', 'updated')
    for name, width in zip(BINDING.reads + BINDING.writes, widths, strict=True):
        rows = 1 if name.startswith('grid_') or name == 'dt' else m.nparticle
        if width:
            cx.fields[name] = cx.temp(rows, width, nl.int32 if name in integers else nl.float32)
    constants = (cx.temp(3, nodes), cx.temp(1, SLOTS)) if nodes else ()
    emit(cx, axes, constants)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    tables = ()
    if nodes:
        xyz = np.asarray(list(product(*(range(size) for size in m.grid_shape))), np.float32).T
        tables = tuple((tile.slot, np.broadcast_to(value, shapes[tile.slot]).copy()) for tile, value in
                       zip(constants, (xyz, np.arange(SLOTS, dtype=np.float32)), strict=True))
    names = tuple(name for name in BINDING.writes if name in cx.fields)
    outputs = tuple(cx.fields[name].slot for name in names)
    cx.instructions['DMA'] += len(BINDING.reads) + len(tables) + len(outputs)

    @nki.jit
    def kernel(position, mass, velocity, valid, reference_half_axes, deformation_gradient, dt):
        slots = [nl.ndarray(shape, dtype=dtypes[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, source in enumerate((position, mass, velocity, valid, reference_half_axes, deformation_gradient, dt)):
            nisa.dma_copy(dst=slots[num], src=source)
        for slot, value in tables:
            nisa.dma_copy(dst=slots[slot], src=_conv.shared_constant(value))
        execute_ops(slots, ops)
        results = []
        for slot in outputs:
            target = nl.ndarray(shapes[slot], dtype=dtypes[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[slot])
            results.append(target)
        return tuple(results)

    inputs = tuple(np.int32 if name in integers else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], inputs, output_names=names)


def pack(model, position, mass, velocity, valid, reference_half_axes, deformation_gradient, dt=0):
    fields = (position, mass, velocity, reference_half_axes, deformation_gradient)
    if any(field.dtype != np.float32 for field in fields) or valid.dtype != np.bool_:
        raise TypeError('expected float32 particles and boolean validity')
    scalar = (len(mass), model.nparticle)
    vector = (*scalar, 3)
    matrix = (*vector, 3)
    if (mass.shape != scalar or valid.shape != scalar or position.shape != vector or velocity.shape != vector
            or deformation_gradient.shape != matrix
            or reference_half_axes.shape != (matrix if model.matrix_axes else vector)):
        raise ValueError('inconsistent particle shapes')
    step = np.broadcast_to(np.asarray(dt, np.float32), (len(mass),))
    slots = (*scalar, SLOTS)
    grid = (len(mass), prod(axis[0] for axis in model.axes()))
    return ParticleData(len(mass), np.float32, position, mass, velocity, valid, reference_half_axes,
                        deformation_gradient, step, np.empty((*scalar, 8, 3), np.float32), np.empty_like(valid),
                        np.empty(slots, np.int32), np.empty(slots, bool), np.empty_like(mass),
                        np.empty(slots, np.float32), np.empty((*slots, 3), np.float32), np.empty_like(valid),
                        np.empty(grid, np.float32), np.empty((*grid, 3), np.float32), np.empty((*grid, 3), np.float32),
                        np.empty_like(velocity), np.empty_like(position))


def run(position, mass, velocity, valid, reference_half_axes, deformation_gradient,
        origin, spacing, grid_shape, dt=0):
    """Launch the resident kernel on padded physical batches of float32 particles."""
    environments, particles = mass.shape
    matrix_axes = reference_half_axes.ndim == 4
    model = Grid(particles, origin, spacing, grid_shape, matrix_axes)
    data = pack(model, position, mass, velocity, valid, reference_half_axes, deformation_gradient, dt)
    if not particles:
        model = Grid(1, origin, spacing, grid_shape, matrix_axes)
        scalar = np.zeros((environments, 1), np.float32)
        vector = np.zeros((*scalar.shape, 3), np.float32)
        matrix = np.zeros((*vector.shape, 3), np.float32)
        data = pack(model, vector, scalar, vector, scalar.astype(bool), matrix if matrix_axes else vector, matrix, dt)
    result = build(model).simulate(data)
    return Transfer(*(getattr(result, name) if name.startswith('grid_') else getattr(result, name)[:, :particles]
                      for name in BINDING.writes))
