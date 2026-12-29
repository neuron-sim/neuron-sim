"""Static per-camera selection, parallel over environments and query rows."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.render.core.camera_lens.host import bind, cameras
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.ray_extra.kernel import _Math
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.render.core.camera_lens.static import BINDING, PROJECT


def _rotate(work, matrix, vector, transpose):
    result = []
    for axis in range(3):
        terms = [work.op('mul_rows', value, matrix.cols(3 * idx + axis if transpose else 3 * axis + idx))
                 for idx, value in enumerate(vector)]
        result.append(work.op('add', work.op('add', terms[0], terms[1]), terms[2]))
    return result


def _sqrt(work, value):
    return work.op('mul', value, work.keep(emit_rsqrt(work.cx, value)))


def _inside(work, sample, size):
    return work.all(*(work.all(work.op('ge', sample.cols(axis), -.5),
                               work.op('le', sample.cols(axis), extent - .5))
                      for axis, extent in enumerate(size)))


def _project(work, cam, size, sample, origin, matrix):
    op = work.op
    delta = [op('sub', sample.cols(axis), value) for axis, value in enumerate(origin)]
    local = _rotate(work, matrix, delta, True)
    depth = op('neg', local[2])
    focals, centre = cam.focals, cam.principal
    if cam.xi:
        square = work.dot(local, local)
        valid = work.all(op('ge', depth, 0.), op('greater', square, work.const(depth, 0)),
                         op('lt', square, float('inf')))
        length = _sqrt(work, work.select(valid, square, 1.))
        denom = op('add', depth, op('scale', length, cam.xi))
    else:
        valid = work.all(op('greater', depth, work.const(depth, 0)), op('lt', depth, float('inf')))
        for value, extent, focal, axis, sign in zip(local[:2], size, focals, centre, (1, -1), strict=True):
            if cam.centre is None:
                bound = op('scale', depth, extent / (2 * focal))
                valid = work.all(valid, op('ge', op('sub', bound, op('abs', value)), 0.))
            else:
                # An off-centre axis: lower * depth <= sign * value <= upper * depth (the reference's bounds).
                signed = value if sign > 0 else op('neg', value)
                lower = op('scale', depth, -(axis + .5) / focal)
                upper = op('scale', depth, (extent - .5 - axis) / focal)
                valid = work.all(valid, op('ge', op('sub', signed, lower), 0.),
                                 op('ge', op('sub', upper, signed), 0.))
        denom = depth
    inverse = work.recip(work.select(valid, denom, 1.))
    scale = op('scale', inverse, focals[0])
    scale_y = scale if focals[1] == focals[0] else op('scale', inverse, focals[1])
    offset = [op('mul', local[0], scale), op('mul', op('neg', local[1]), scale_y)]
    if not cam.xi:
        for axis, extent in enumerate(size):
            if cam.centre is None:
                low, high = -extent / 2, extent / 2
            else:
                low, high = -(centre[axis] + .5), extent - .5 - centre[axis]
            value = offset[axis]
            value = work.select(op('ge', value, low), value, low)
            offset[axis] = work.select(op('le', value, high), value, high)
    pixels = [op('offset', value, axis) for value, axis in zip(offset, centre, strict=True)]
    return valid, (pixels,)


def _rays(work, cam, size, sample, origin, matrix):
    op = work.op
    delta = [op('offset', sample.cols(axis), -centre) for axis, centre in enumerate(cam.principal)]
    valid = _inside(work, sample, size)
    if cam.xi:
        radial = work.dot(delta, delta)
        limit = (min(size) / 2)**2
        valid = work.all(valid, op('le', radial, limit))
    uv = [op('scale', work.select(valid, value, 0.), sign / focal)
          for value, sign, focal in zip(delta, (1, -1), cam.focals, strict=True)]
    radius = work.dot(uv, uv)
    norm = op('offset', radius, 1.)
    if cam.xi:
        root = _sqrt(work, op('offset', op('scale', radius, 1 - cam.xi**2), 1.))
        scale = op('mul', op('offset', root, cam.xi), work.recip(norm))
    else:
        scale = work.keep(emit_rsqrt(work.cx, norm))
    axial = op('offset', op('neg', scale), cam.xi)
    if cam.xi:
        axial = work.select(op('lt', radial, limit), axial, 0.)
    axial = work.select(op('greater', radius, work.const(radius, 0)), axial, -1.)
    local = [op('mul', value, scale) for value in uv] + [axial]
    world = _rotate(work, matrix, local, False)
    for value in (*origin, *world):
        valid = work.all(valid, op('lt', op('abs', value), float('inf')))
    return valid, (origin, world)


def emit(cx, model, constants):
    optics, count, binding = constants
    pos, rot, samples = (cx.fields[name] for name in binding.reads)
    for index, cam in enumerate(optics):
        work = _Math(cx)
        start = index * count
        sample = samples.rows(start, count)
        ones = work.const(sample.cols(0), 1)
        origin = [work.op('mul_rows', ones, pos.rows(index, 1).cols(axis)) for axis in range(3)]
        mapping = _project if binding == PROJECT else _rays
        valid, outputs = mapping(work, cam, (cam.width, cam.height), sample, origin, rot.rows(index, 1))
        cx.issue('copy', cx.fields['valid'].rows(start, count), valid)
        for name, values in zip(binding.writes[:-1], outputs, strict=True):
            target = cx.fields[name].rows(start, count)
            for axis, value in enumerate(values):
                cx.issue('copy', target.cols(axis), work.select(valid, value, 0.))
        work.finish()


def _kernel(model, group, optics, count, binding):
    cx = _conv.Context(group)
    widths = {'cam_xpos': 3, 'cam_xmat': 9, 'points': 3, 'pixels': 2, 'ray_pnt': 3, 'ray_vec': 3, 'valid': 1}
    names = binding.reads + binding.writes
    for name in names:
        rows = model.ncam if name.startswith('cam_') else model.ncam * count
        cx.fields[name] = cx.temp(rows, widths[name])
    emit(cx, model, (optics, count, binding))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] += len(names)
    end = len(names)

    @nki.jit
    def kernel(position, rotation, samples):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[0], src=position)
        nisa.dma_copy(dst=slots[1], src=rotation)
        nisa.dma_copy(dst=slots[2], src=samples)
        _conv.execute_ops(slots, ops)
        outputs = [nl.ndarray(shapes[idx], nl.float32, buffer=nl.shared_hbm) for idx in range(3, end)]
        for idx in range(3, end):
            nisa.dma_copy(dst=outputs[idx - 3], src=slots[idx])
        return tuple(outputs)

    return _conv.Kernel(binding.segment, binding.reads, binding.writes, group, cx.instructions, cx.peak,
                        kernel, shapes[:3])


def build(m, G=1, *, lenses=None, count=1, projection=False):
    if type(count) is not int or count < 1:
        raise ValueError('expected positive sample count')
    optics = cameras(m, lenses)
    binding = PROJECT if projection else BINDING
    return m.cache((__name__, G, optics, count, binding.segment), lambda: _kernel(m, G, optics, count, binding))


def _simulate(m, query, lenses, projection):
    binding = PROJECT if projection else BINDING
    count = query.valid.shape[-1]
    width = min(256, max(1, 1024 // max(m.ncam, 1)))
    for start in range(0, count, width):
        section = slice(start, start + width)
        kernel = build(m, lenses=lenses, count=min(width, count - start), projection=projection)
        fields = {name: getattr(query, name)[:, :, section] for name in (binding.reads[-1], *binding.writes)}
        result = kernel.simulate(query.replace(**fields))
        for name in binding.writes:
            fields[name][...] = getattr(result, name)
    return query


def rays(m, d, pixels, lenses=None):
    return _simulate(m, bind(m, d, pixels=pixels), lenses, False)


def project(m, d, points, lenses=None):
    return _simulate(m, bind(m, d, points=points), lenses, True)
