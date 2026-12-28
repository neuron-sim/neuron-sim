"""Per-geom material layers blended per pixel inside the lighting step (``Options.layers``).

material_layer_blend blends the layers of the geom under each pixel; where a layer is present, the blended
colour replaces the geom colour and the blended scalar replaces the Blinn shininess of the step's material
(the layer scalar is a shininess, blended linearly as the operator blends roughness). The weights are one
row per geom, or a shared RGB weight texture of three layers sampled at the frame's ``raster_uv`` (with
texture). Layer normals need per-pixel tangent frames the raster does not publish: the layers carry no
normal and the shading normal stays the published one.

``layers`` keys (G geoms, L layers): ``rgb`` (G,L,3) linear colour, ``shininess`` (G,L), ``valid`` (G,L)
bool (default every layer), and ``weights`` (G,L) or ``weight_texture`` (H,W,3) with L = 3. Rows are MJCF
geoms; on a Sim whose meshes contact ``Options(nonconvex=...)`` splits, every convex piece takes the row of
its geom (a table with one row per piece is used as given).
"""

from types import MappingProxyType

import numpy as np

from neuron_sim.render.wiring import tiles
from neuron_sim.render.wiring.statics import geom_count, geom_rows

_KEYS = ('rgb', 'shininess', 'valid', 'weights', 'weight_texture')


def table(value, model):
    """``layers`` checked against ``model``, as read-only arrays."""
    from neuron_sim.errors import OptionsError

    unknown = set(value) - set(_KEYS)
    if unknown:
        raise OptionsError(f'render Options.layers: layers has no key {", ".join(sorted(unknown))}')
    if 'rgb' not in value or 'shininess' not in value:
        raise OptionsError('render Options.layers: layers needs rgb and shininess')
    rgb = np.array(value['rgb'], float)
    if rgb.ndim == 3:
        rgb = np.array(geom_rows(model, rgb))
    if rgb.ndim != 3 or rgb.shape[0] != model.ngeom or rgb.shape[2] != 3 or not rgb.shape[1]:
        raise OptionsError(f'render Options.layers: layers rgb is ({geom_count(model)}, L, 3)')
    count = rgb.shape[1]

    def rows(array):
        return np.array(geom_rows(model, array)) if array.ndim == 2 else array

    chosen = {'rgb': rgb, 'shininess': rows(np.array(value['shininess'], float)),
              'valid': rows(np.array(value.get('valid', True), bool))}
    try:
        chosen['valid'] = np.broadcast_to(chosen['valid'], rgb.shape[:2]).copy()
    except ValueError:
        raise OptionsError(f'render Options.layers: layers valid is ({geom_count(model)}, L) or broadcasts '
                           'to it') from None
    if chosen['shininess'].shape != rgb.shape[:2]:
        raise OptionsError(f'render Options.layers: layers shininess is ({geom_count(model)}, L)')
    if ('weights' in value) == ('weight_texture' in value):
        raise OptionsError('render Options.layers: layers takes weights or weight_texture')
    if 'weights' in value:
        chosen['weights'] = rows(np.array(value['weights'], float))
        if chosen['weights'].shape != rgb.shape[:2]:
            raise OptionsError(f'render Options.layers: layers weights is ({geom_count(model)}, L)')
    else:
        chosen['weight_texture'] = np.array(value['weight_texture'], float)
        if chosen['weight_texture'].ndim != 3 or chosen['weight_texture'].shape[2] != 3 or count != 3:
            raise OptionsError('render Options.layers: layers weight_texture is (H, W, 3) for three layers')
    for array in chosen.values():
        array.setflags(write=False)
    return MappingProxyType(chosen)


def _pixels(values, geomid):
    """Per-pixel rows of a per-geom table; a miss (-1) reads a zero row."""
    return np.concatenate((values, np.zeros_like(values[:1])))[geomid]


def run(chosen, geomid, valid, normal, rgb, shininess, uv=None, device='reference'):
    """``(rgb, shininess)`` per pixel: the blended layers where present, else the step's material.

    material_layer_blend runs on ``device``: its NumPy reference on ``'reference'``, else its kernel on tiles of
    pixels (``tiles.run``)."""
    from neuron_sim.errors import OptionsError

    dtype = rgb.dtype
    layer_rgb = _pixels(chosen['rgb'].astype(dtype), geomid)
    local = np.zeros_like(layer_rgb)
    local[..., 2] = 1
    zero = np.zeros_like(rgb)
    if 'weights' in chosen:
        weights, uv = _pixels(chosen['weights'].astype(dtype), geomid), None
    else:
        if uv is None:
            raise OptionsError('render Options.layers: layers weight_texture is sampled at raster_uv, and the lighting '
                               'step was given none')
        weights = chosen['weight_texture'].astype(dtype)
    blend = tiles.run(
        'material_layer_blend', device, valid, layer_rgb, _pixels(chosen['shininess'].astype(dtype), geomid), local, weights,
        _pixels(chosen['valid'], geomid), zero, zero, normal, valid, uv=uv)
    present = blend.valid
    return np.where(present[..., None], blend.rgb, rgb), np.where(present, blend.roughness, shininess)
