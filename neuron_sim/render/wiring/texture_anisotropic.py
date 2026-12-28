"""Texture lookup of the texture step by texture_anisotropic (``Options(texture_lookup='anisotropic')``).

Each hit pixel samples the atlas rectangles of its geom's texture at ``raster_uv``, averaged along the major
axis of its screen footprint. The footprint is the UV derivative of the pixel along the image columns and
rows. ``raster_uv`` is given by the user, so its derivatives are given with it, in ``texture_tables``.
When ``raster_uv`` changes, ``duvdx`` and ``duvdy`` must change with it.

``texture_tables`` keys (G geoms, C cameras, H x W images): ``atlas`` and ``layout`` as sample_texture_anisotropic
takes them, ``texid`` (G,) texture of each geom (-1 none), ``duvdx`` and ``duvdy`` (C,H,W,2) or (E,C,H,W,2);
optional ``modes`` (two of 'clamp', 'mirror', 'repeat'; default clamp) and ``max_samples`` (1 to 16; default 16).
"""

from types import MappingProxyType

import numpy as np

from neuron_sim.render.wiring import statics, tiles
from neuron_sim.render.wiring.material_atlas import check_keys, per_geom, pixel_ids
from neuron_sim.runtime.layout_render import _hw

_KEYS = ('atlas', 'layout', 'texid', 'duvdx', 'duvdy', 'modes', 'max_samples')


def table(value, model, nenv=None):
    """The atlas tables and UV derivatives checked against ``model`` (and a leading environment axis against
    ``nenv``, the Sim's environment count, when given), with the defaults filled in."""
    from neuron_sim.errors import OptionsError

    check_keys(value, _KEYS, ('atlas', 'layout', 'texid', 'duvdx', 'duvdy'), 'anisotropic')
    image = (model.ncam, *_hw(model), 2)
    chosen = {'atlas': tuple(np.asarray(level) for level in value['atlas']), 'layout': tuple(value['layout']),
              'texid': per_geom(value['texid'], model, 'texid', np.int64),
              'modes': tuple(value.get('modes', ('clamp', 'clamp'))), 'max_samples': value.get('max_samples', 16)}
    for key in ('duvdx', 'duvdy'):
        array = np.array(value[key], float)
        if array.ndim not in (4, 5) or array.shape[-4:] != image:
            raise OptionsError(f'render Options.texture_tables: texture_tables {key} is {image} or with a leading '
                               'environment axis')
        if array.ndim == 5 and nenv is not None and len(array) != nenv:
            raise OptionsError(f'render Options.texture_tables: texture_tables {key} has {len(array)} environments, '
                               f'the Sim {nenv}')
        array.setflags(write=False)
        chosen[key] = array
    return MappingProxyType(chosen)


def run(chosen, m, d, hit):
    """Colour (E,C,H,W,3) and sampled (E,C,H,W) of the anisotropic lookup at ``raster_uv``."""
    uv = d.raster_uv
    dtype = uv.dtype

    def derivative(key):
        array = chosen[key]
        if array.ndim == 5 and len(array) != d.nenv:
            raise ValueError(f'render texture: {key} has {len(array)} environments, the Sim {d.nenv}')
        return np.broadcast_to(array.astype(dtype), uv.shape)

    return tiles.run(
        'texture_anisotropic', statics.device(m), hit, chosen['atlas'], chosen['layout'], pixel_ids(chosen['texid'], d.raster_geomid, hit), uv,
        derivative('duvdx'), derivative('duvdy'), hit, modes=chosen['modes'], max_samples=chosen['max_samples'])
