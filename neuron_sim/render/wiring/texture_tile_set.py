"""Texture lookup of the texture step by texture_tile_set (``Options(texture_lookup='tile_set')``).

The hit pixels of the chosen geoms sample sparse UV tiles (each unit square of UV space maps to its own mip
chain) at ``raster_uv``, filtered with one fixed footprint: ``offsets`` in UV units around the pixel's UV and
their ``weights``, at the level of detail of the pixel's geom. The raster gives no per-pixel footprint, so the
footprint is the same for every pixel. A point outside every tile reads ``default``. Pixels of the other geoms,
and pixels with nonfinite UV, are left as the step leaves an untextured hit.

``texture_tables`` keys (N footprint points, G geoms): ``layout``, ``textures`` and ``tiles`` as
sample_texture_tile_set takes them; optional ``offsets`` (N,2) and ``weights`` (N,) (default one point at the
pixel's UV), ``lod`` scalar or (G,) (default 0), ``default`` RGB (default white: the frame unchanged) and
``geoms`` (G,) bool (default every geom).
"""

from types import MappingProxyType

import numpy as np

from neuron_sim.render.wiring import frame, statics, tiles
from neuron_sim.render.wiring.material_atlas import check_keys, per_geom

_KEYS = ('layout', 'textures', 'tiles', 'offsets', 'weights', 'lod', 'default', 'geoms')


def table(value, model):
    """The tile set checked for shapes, with the defaults filled in."""
    from neuron_sim.errors import OptionsError

    check_keys(value, _KEYS, ('layout', 'textures', 'tiles'), 'tile_set')
    offsets = np.array(value.get('offsets', ((0., 0.),)), float)
    weights = np.array(value.get('weights', np.ones(len(offsets))), float)
    if offsets.ndim != 2 or offsets.shape[1] != 2 or weights.shape != offsets.shape[:1] or not len(weights):
        raise OptionsError("render Options.texture_tables: texture_tables for 'tile_set' need offsets (N,2) and "
                           "weights (N,)")
    default = np.array(value.get('default', (1., 1., 1.)), float)
    if default.shape != (3,):
        raise OptionsError("render Options.texture_tables: texture_tables default is an RGB triple")
    chosen = {'offsets': offsets, 'weights': weights, 'default': default,
              'lod': per_geom(value.get('lod', 0.), model, 'lod'),
              'geoms': per_geom(value.get('geoms', True), model, 'geoms', bool)}
    for array in chosen.values():
        array.setflags(write=False)
    chosen.update(layout=tuple(value['layout']), textures=tuple(value['textures']),
                  tiles=MappingProxyType(dict(value['tiles'])))
    return MappingProxyType(chosen)


def run(chosen, m, d, hit):
    """Colour (E,C,H,W,3) and sampled (E,C,H,W) of the tile set with the fixed footprint."""
    uv, geomid = d.raster_uv, d.raster_geomid
    dtype = uv.dtype
    valid = hit & np.where(hit, chosen['geoms'][np.where(hit, geomid, 0)], False)
    shape = valid.shape
    offsets = np.broadcast_to(chosen['offsets'].astype(dtype), (*shape, *chosen['offsets'].shape))
    weights = np.broadcast_to(chosen['weights'].astype(dtype), (*shape, *chosen['weights'].shape))
    rgb, _, _, _ = tiles.run(
        'texture_tile_set', statics.device(m), valid, chosen['layout'], chosen['textures'], chosen['tiles'], uv,
        offsets, weights, frame.per_geom(chosen['lod'], geomid, m.ngeom, dtype), valid, chosen['default'].astype(dtype),
        pixels=32)
    return rgb, valid & np.isfinite(uv).all(axis=-1)
