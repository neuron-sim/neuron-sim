"""Shade current raster hits in camera-local strips, with runtime light poses."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout_render import _hw
from neuron_sim.runtime import conv as _conv
from neuron_sim.render.core.material_lighting import kernel as material_lighting
from neuron_sim.render.core.lighting_diffuse.kernel import _DIRECTIONAL, _POINT, _SPOT, _execute
from neuron_sim.render.core.raster.static import check_supported, pixels
from neuron_sim.render.lighting.render_light_step.static import BINDING, LIGHT_FIELDS, materials


def _surface(cx, model, camera, rays):
    fields = cx.fields
    count = rays.shape[0]
    depth = fields['raster_depth'].rows(0, count)
    ids = fields['raster_geomid'].rows(0, count)
    valid = cx.binary('ge', ids, 0)
    forward = cx.binary('ge', depth, 0.)
    cx.issue('mul', valid, valid, forward)
    cx.release(forward)
    axial = cx.select(valid, depth, 0.)
    view = cx.temp(count, 3)
    for axis in range(3):
        row = fields['cam_xmat'].rows(3 * camera + axis, 1)
        products = cx.binary('mul_rows', rays, row)
        component = view.cols(axis)
        cx.issue('sum_cols', component, products)
        cx.release(products)
        cx.issue('mul', component, component, axial)
    cx.release(axial)
    position = cx.binary('fill', view, 1.)
    cx.issue('mul_rows', position, position, fields['cam_xpos'].rows(camera, 1))
    cx.issue('add', position, position, view)
    cx.issue('neg', view, view)
    base, specular, shininess = materials(model)
    coefficients = cx.temp(count, 5)
    for col, scalar in enumerate((*base[0], specular[0], shininess[0])):
        cx.issue('fill', coefficients.cols(col), coefficients.cols(col), float(scalar))
    value = cx.temp(count, 1)
    for index in range(1, model.ngeom):
        selected = cx.binary('ge', ids, index)
        for col, scalar in enumerate((*base[index], specular[index], shininess[index])):
            cx.issue('fill', value, value, float(scalar))
            cx.issue('copy_if', coefficients.cols(col), value, selected)
        cx.release(selected)
    cx.release(value)
    return valid, view, position, coefficients


def emit(cx, model, camera, rays):
    """Shade one contiguous strip, using the resident camera and light tables."""
    fields = cx.fields
    count = rays.shape[0]
    light = SimpleNamespace(ambient=model.light_ambient[model.light_active].sum(axis=0),
                            **{name: getattr(model, name) for name in LIGHT_FIELDS})
    valid, view, position, coefficients = _surface(cx, model, camera, rays)
    sampled = cx.binary('fill', valid, 0.)
    visible = cx.temp(count, model.nlight)
    cx.issue('fill', visible, visible, 1.)
    bits = cx.temp(count, 1)
    cx.fields = dict(normal=fields['raster_normal'].rows(0, count), valid=valid, view=view,
                     position=position, base_rgb=coefficients.cols(0, 3), mat_specular=coefficients.cols(3),
                     mat_shininess=coefficients.cols(4), sampled=sampled, texture_rgb=coefficients.cols(0, 3),
                     visibility=visible, light_xpos=fields['light_xpos'], light_xdir=fields['light_xdir'],
                     surface_valid=bits, rgb=fields['raster_rgb'].rows(0, count))
    material_lighting.emit(cx, light)
    cx.fields = fields
    for tile in (valid, view, position, coefficients, sampled, visible, bits):
        cx.release(tile)


def _build(model, group):
    check_supported(model)
    if any(kind not in (_DIRECTIONAL, _POINT, _SPOT) for kind in model.light_type):
        raise NotImplementedError('unsupported light_type')
    height, width = _hw(model)
    size = height * width
    rows = model.ncam * size
    cx = _conv.Context(group)
    lit = bool(rows and any(model.light_active))
    names = BINDING.reads if lit else (('cam_xpos',) if rows else ())
    shapes = ((model.ncam, 3), (3 * model.ncam, 3), (model.nlight, 3), (model.nlight, 3),
              (rows, 1), (rows, 1), (rows, 3))[:len(names)]
    inputs = tuple((128, group, *shape) for shape in shapes)
    dtypes = tuple(np.int32 if name == 'raster_geomid' else np.float32 for name in names)
    strip = min(size, max(1, 256 // group))
    blocks = []
    ray_data = None
    if lit:
        for index, (name, (length, channels)) in enumerate(zip(names, shapes, strict=True)):
            dtype = nl.int32 if name == 'raster_geomid' else nl.float32
            cx.fields[name] = cx.temp(length if index < 4 else strip, channels, dtype)
        tiles, directions = pixels(model)
        flat = np.empty((model.ncam, size, 3), np.float32)
        flat[:, tiles.indices[tiles.valid]] = directions[:, tiles.valid]
        ray_data = np.broadcast_to(flat.reshape(rows, 3), (1, group, rows, 3)).copy()
        rays = cx.temp(strip, 3)
        cx.instructions['DMA'] = 4
    if rows:
        rgb = cx.temp(strip, 3)
        cx.fields['raster_rgb'] = rgb
        for camera in range(model.ncam):
            for offset in range(0, size, strip):
                start = camera * size + offset
                count = min(strip, size - offset)
                if lit:
                    emit(cx, model, camera, rays.rows(0, count))
                    cx.instructions['DMA'] += 4
                else:
                    cx.issue('fill', rgb, rgb, 0.)
                blocks.append((start, start + count, tuple(cx.ops)))
                cx.ops.clear()
                cx.instructions['DMA'] += 1
    slots_shape, types = tuple(cx.shapes), tuple(cx.dtypes)
    output_slot = rgb.slot if rows else None
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')

    @nki.jit
    def kernel(cam_xpos=None, cam_xmat=None, light_xpos=None, light_xdir=None,
               raster_depth=None, raster_geomid=None, raster_normal=None):
        args = (cam_xpos, cam_xmat, light_xpos, light_xdir, raster_depth, raster_geomid, raster_normal)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(slots_shape)]
        if lit:
            for index in range(4):
                nisa.dma_copy(dst=slots[index], src=args[index])
            table = _conv.shared_constant(ray_data)
        if rows:
            result = nl.ndarray((128, group, rows, 3), nl.float32, buffer=nl.shared_hbm)
            for start, end, ops in blocks:
                count = end - start
                if lit:
                    for index in range(4, 7):
                        nisa.dma_copy(dst=slots[index][:, :, :count, :], src=args[index][:, :, start:end, :])
                    nisa.dma_copy(dst=slots[7][:, :, :count, :], src=table[:, :, start:end, :].broadcast(0, 128))
                _execute(slots, ops)
                nisa.dma_copy(dst=result[:, :, start:end, :], src=slots[output_slot][:, :, :count, :])
            return result
        return ()

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.slot_bytes,
                        kernel, inputs, dtypes, names, BINDING.writes if rows else ())


def build(m, G=1):
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')
    model = m.cast(np.float32)
    return model.cache((__name__, G), lambda: _build(model, G))
