"""Plane–sphere candidates and fixed-slot contact assembly, P indexing environments."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import flags
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_compact import kernel as _contact_compact
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.contact.narrowphase.narrowphase_plane_ellipsoid.kernel import _standalone_sbuf
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.narrowphase.narrowphase_plane_sphere.static import BINDING, tables


def _project(cx, source, indices, matrix, components, outputs):
    packed = _conv.gather_static(cx, source, indices)
    stationary = cx.temp(1, 128)
    moving = cx.temp(1, matrix.shape[1])
    cx.ops.append(('ps_matrix', moving.slot, matrix, None))
    cx.instructions['DMA'] += 1
    for axis, col in enumerate(components):
        cx.ops.append(('ps_project', tuple(tile.cols(axis).ref() for tile in outputs), packed.cols(col).ref(),
                       (stationary.slot, moving.slot)))
        cx.instructions['Tensor'] += 2 * cx.G
        cx.instructions['Vector'] += (1 + len(outputs)) * cx.G
    for tile in (packed, stationary, moving):
        cx.release(tile)


def execute_ops(slots, ops):
    for op, dst, left, right in ops:
        if op == 'ps_matrix':
            nisa.dma_copy(dst=slots[dst][:left.shape[0], 0, 0, :], src=_conv.shared_constant(left))
        elif op == 'ps_project':
            source, first, end, col, _ = left
            fixed, moving = right
            count = end - first
            width = slots[moving].shape[3]
            for group in range(slots[source].shape[1]):
                transposed = nl.ndarray((count, 128), nl.float32, buffer=nl.psum)
                nisa.nc_transpose(dst=transposed, data=slots[source][:, group, first:end, col])
                nisa.tensor_copy(dst=slots[fixed][:count, group, 0, :], src=transposed)
                result = nl.ndarray((128, width), nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=result, stationary=slots[fixed][:count, group, 0, :],
                               moving=slots[moving][:count, 0, 0, :], accumulate=False)
                offset = 0
                for slot, start, stop, component, _ in dst:
                    nisa.tensor_copy(dst=slots[slot][:, group, start:stop, component],
                                     src=result[:, offset:offset + stop - start])
                    offset += stop - start
        else:
            _contact_compact.execute_ops(slots, ((op, dst, left, right),))


def _frame(cx, normal, frame):
    unit, length = emit_normalize3(cx, normal)
    cx.release(length)
    magnitude = cx.binary('abs', unit.cols(1))
    use_y = cx.binary('lt', magnitude, .5)
    cx.release(magnitude)
    projection = cx.select(use_y, unit.cols(1), unit.cols(2))
    tangent = cx.temp(*normal.shape)
    for col in range(3):
        component = tangent.cols(col)
        cx.issue('mul', component, projection, unit.cols(col))
        axis = cx.binary('fill', use_y, float(col == 2))
        if col == 1:
            cx.issue('copy', axis, use_y)
        elif col == 2:
            cx.issue('sub', axis, axis, use_y)
        cx.issue('sub', component, axis, component)
        cx.release(axis)
    cx.release(projection)
    cx.release(use_y)
    second, length = emit_normalize3(cx, tangent)
    cx.release(tangent)
    cx.release(length)
    third = _math.emit_cross(cx, unit, second)
    for row, tile in enumerate((unit, second, third)):
        cx.issue('copy', frame.cols(3 * row, 3), tile)
        cx.release(tile)


def emit(cx, model, constants=None):
    """Write only this family's resident candidate rows; lower with execute_ops."""
    table = tables(model)
    if table is None:
        return
    slots, planes, spheres, radii = table
    for offset in range(0, len(planes), 64):
        plane, sphere = planes[offset:offset + 64], spheres[offset:offset + 64]
        count = len(plane)
        index = np.arange(count)
        ids = sorted(set(plane) | set(sphere))
        choose = np.zeros((len(ids), 2 * count), dtype=np.float32)
        choose[np.searchsorted(ids, sphere), index] = 1
        choose[np.searchsorted(ids, plane), index] = -1
        choose[np.searchsorted(ids, sphere), count + index] = 1
        delta, center, normal = (cx.temp(count, 3) for _ in range(3))
        _project(cx, cx.fields['geom_xpos'], ids, choose, (0, 1, 2), (delta, center))
        ids = np.unique(plane)
        choose = np.zeros((len(ids), count), dtype=np.float32)
        choose[np.searchsorted(ids, plane), index] = 1
        _project(cx, cx.fields['geom_xmat'], ids, choose, (2, 5, 8), (normal,))
        radius = cx.temp(count, 1)
        for row in range(count):
            value = radius.rows(row, 1)
            cx.issue('fill', value, value, float(np.float32(radii[offset + row])))
        dist, pos, frame = (cx.fields[name].rows(slots.start + offset, count) for name in BINDING.writes[:3])
        height = _math.emit_dot3(cx, delta, normal)
        cx.release(delta)
        cx.issue('sub', dist, height, radius)
        cx.issue('scale', height, dist, .5)
        cx.issue('add', height, height, radius)
        cx.release(radius)
        for col in range(3):
            component = pos.cols(col)
            cx.issue('mul', component, height, normal.cols(col))
            cx.issue('sub', component, center.cols(col), component)
        cx.release(center)
        cx.release(height)
        _frame(cx, normal, frame)
        cx.release(normal)


def _build(model, group):
    model = model.cast(np.float32)
    layout = make_contact_layout(model)
    cx = _conv.Context(group)
    shapes = {'contact_' + name: (layout.ncon_max, width) for name, width in _contact_compact._WIDTH.items()}
    shapes.update(geom_xpos=(model.ngeom, 3), geom_xmat=(model.ngeom, 9), cand_dist=(layout.ncand, 1),
                  cand_pos=(layout.ncand, 3), cand_frame=(layout.ncand, 9), pair_hit=(layout.npair, 1),
                  ncon=(1, 1), flags=(1, 1),
                  overflow_count=(1, getattr(model, 'noverflow', max(1, flags.counter_count()))))
    writes = tuple(name for name in BINDING.writes if shapes[name][0])
    reads = BINDING.reads if tables(model) is not None else writes
    for name in dict.fromkeys((*reads, *writes)):
        cx.fields[name] = cx.temp(*shapes[name], nl.int32 if name in _contact_compact._INT else nl.float32)
    if tables(model) is not None:
        emit(cx, model)
        for name in ('geom_xpos', 'geom_xmat'):
            cx.release(cx.fields[name])
        _contact_compact.emit_compact(cx, layout, make_contact_params(model))
    sizes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in writes)
    cx.instructions['DMA'] += len(reads) + len(writes)

    count = len(reads)

    @nki.jit
    def plane_sphere_kernel(first, second, third, fourth=None, fifth=None, sixth=None, seventh=None,
                           eighth=None, ninth=None, tenth=None, eleventh=None, twelfth=None, thirteenth=None,
                           fourteenth=None, fifteenth=None, sixteenth=None, seventeenth=None):
        inputs = (first, second, third, fourth, fifth, sixth, seventh, eighth, ninth, tenth, eleventh, twelfth,
                  thirteenth, fourteenth, fifteenth, sixteenth, seventeenth)
        tiles = [nl.ndarray(sizes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(sizes))]
        for index in range(count):
            nisa.dma_copy(dst=tiles[index], src=inputs[index])
        execute_ops(tiles, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(sizes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=tiles[index])
            result.append(out)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, _standalone_sbuf(cx),
                        plane_sphere_kernel, sizes[:len(reads)],
                        tuple(np.int32 if key in _contact_compact._INT else np.float32 for key in reads), reads, writes)


def build(m, G=1):
    try:
        return m.cache((__name__, G), lambda: _build(m, G))
    except _conv.CapacityError as error:
        raise _conv.CapacityError(f'ngeom={m.ngeom}, npair={make_contact_layout(m).npair}, G={G}: {error}') from error


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
