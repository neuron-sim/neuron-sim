"""Texture lookup of the texture step by texture_triplanar (``Options(texture_lookup='triplanar')``).

Each hit pixel samples its geom's texture along the three world axes at the surface point the frame shows
(``frame.surface``: axial depth along the raster's rays and the camera poses of the frame), blended by the
published world normal. ``raster_uv`` is not read. The mapped normal is not applied: the texture step runs
after the frame is shaded, and it publishes colour only.

``texture_tables`` keys (G geoms), all optional: ``layout`` and ``textures`` as sample_texture_mip takes them,
with ``texid`` (G,) (default the model's own RGB textures and the texture of each geom's material);
``normal_texid`` (G,) (default -1, none); ``scale`` (repeats per world unit), ``sharpness`` (positive) and
``lod``, each a scalar or (G,) (defaults 1, 1 and 0).
"""

from types import MappingProxyType

import numpy as np

from neuron_sim.render.texture.render_texture_step.static import texture_resources
from neuron_sim.render.wiring import frame, statics, tiles
from neuron_sim.render.wiring.material_atlas import check_keys, per_geom, pixel_ids

_KEYS = ('layout', 'textures', 'texid', 'normal_texid', 'scale', 'sharpness', 'lod')


def table(value, model):
    """The triplanar tables checked against ``model``, with the defaults filled in."""
    from neuron_sim.errors import OptionsError

    check_keys(value, _KEYS, (), 'triplanar')
    given = [key for key in ('layout', 'textures', 'texid') if key in value]
    if given and len(given) != 3:
        raise OptionsError("render Options.texture_tables: texture_tables for 'triplanar' give layout, textures and "
                           "texid together")
    if given:
        layout, textures = tuple(value['layout']), tuple(value['textures'])
        texid = per_geom(value['texid'], model, 'texid', np.int64)
    else:
        resources = texture_resources(model)
        layout, textures, texid = resources.layout, resources.textures, resources.geom_texture
    return MappingProxyType({
        'layout': layout, 'textures': textures, 'texid': texid,
        'normal_texid': per_geom(value.get('normal_texid', -1), model, 'normal_texid', np.int64),
        'scale': per_geom(value.get('scale', 1.), model, 'scale'),
        'sharpness': per_geom(value.get('sharpness', 1.), model, 'sharpness'),
        'lod': per_geom(value.get('lod', 0.), model, 'lod')})


def run(chosen, m, d, hit):
    """Colour (E,C,H,W,3) and sampled (E,C,H,W) of the triplanar lookup on the surface of the frame."""
    geomid = d.raster_geomid
    dtype = d.raster_normal.dtype
    surface = frame.surface(m, d.raster_depth, geomid, d.cam_xpos, d.cam_xmat)
    valid = hit & surface.valid

    def pixels(key):
        return frame.per_geom(chosen[key], geomid, m.ngeom, dtype)

    sample = tiles.run(
        'texture_triplanar', statics.device(m), valid, chosen['layout'], chosen['textures'], pixel_ids(chosen['texid'], geomid, valid),
        pixel_ids(chosen['normal_texid'], geomid, valid), surface.position, d.raster_normal, pixels('scale'),
        pixels('sharpness'), pixels('lod'), valid)
    return sample.rgb, sample.sampled
