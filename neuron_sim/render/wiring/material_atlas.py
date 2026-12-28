"""Texture lookup of the texture step by material_atlas (``Options(texture_lookup='atlas')``).

Each hit pixel samples its material's colour binding in a packed multi-level atlas at ``raster_uv`` with the
material's wrap modes and UV transform, at the level of detail of its geom. A material without a colour
binding leaves the pixel as the step leaves an untextured hit (its constant colour is not applied).

``texture_tables`` keys (M materials, G geoms): ``atlas``, ``layout``, ``bindings`` and ``constants`` (M,3,3)
as sample_material_atlas takes them; optional ``matid`` (G,) material of each geom (default the model's
``geom_matid``) and ``lod`` scalar or (G,) (default 0).
"""

from types import MappingProxyType

import numpy as np

from neuron_sim.render.wiring import frame, statics, tiles
from neuron_sim.render.wiring.statics import geom_count, geom_rows

_KEYS = ('atlas', 'layout', 'bindings', 'constants', 'matid', 'lod')


def check_keys(value, keys, required, lookup):
    """Refuse keys outside ``keys`` and missing ``required`` keys of the ``lookup`` tables."""
    from neuron_sim.errors import OptionsError

    unknown = set(value) - set(keys)
    if unknown:
        raise OptionsError(f'render Options.texture_tables: texture_tables for {lookup!r} have no key '
                           f'{", ".join(sorted(unknown))}')
    missing = [key for key in required if key not in value]
    if missing:
        raise OptionsError(f'render Options.texture_tables: texture_tables for {lookup!r} need {", ".join(missing)}')


def per_geom(value, model, name, dtype=float):
    """A scalar or (G,) table as a read-only (G,) array of model geoms.

    G counts MJCF geoms; on a Sim whose meshes contact ``Options(nonconvex=...)`` splits, every convex piece
    takes the value of its geom (``statics.geom_rows``; a table with one value per piece is used as given).
    """
    from neuron_sim.errors import OptionsError

    array = np.array(value, dtype)
    if array.ndim == 0:
        array = np.full(model.ngeom, array, dtype)
    elif array.ndim == 1:
        array = np.array(geom_rows(model, array), dtype)
    if array.shape != (model.ngeom,):
        raise OptionsError(f'render Options.texture_tables: texture_tables {name} is a scalar or one value per geom '
                           f'({geom_count(model)})')
    array.setflags(write=False)
    return array


def pixel_ids(table, geomid, hit):
    """Per-pixel ids of a per-geom id table; -1 where ``hit`` is False."""
    return np.where(hit, table[np.where(hit, geomid, 0)], -1)


def table(value, model):
    """The atlas tables checked against ``model``, with the defaults filled in."""
    from neuron_sim.errors import OptionsError

    check_keys(value, _KEYS, ('atlas', 'layout', 'bindings', 'constants'), 'atlas')
    constants = np.array(value['constants'], float)
    bindings = tuple(tuple(row) for row in value['bindings'])
    if constants.shape != (len(bindings), 3, 3):
        raise OptionsError('render Options.texture_tables: texture_tables constants is (M,3,3) for the M material '
                           'bindings')
    constants.setflags(write=False)
    matid = per_geom(value.get('matid', model.geom_matid), model, 'matid', np.int64)
    return MappingProxyType({'atlas': tuple(np.asarray(level) for level in value['atlas']),
                             'layout': tuple(value['layout']), 'bindings': bindings, 'constants': constants,
                             'matid': matid, 'lod': per_geom(value.get('lod', 0.), model, 'lod')})


def run(chosen, m, d, hit):
    """Colour (E,C,H,W,3) and sampled (E,C,H,W) of the material colour bindings at ``raster_uv``."""
    uv, geomid = d.raster_uv, d.raster_geomid
    dtype = uv.dtype
    values, _, sampled = tiles.run(
        'material_atlas', statics.device(m), hit, chosen['atlas'], chosen['layout'], chosen['bindings'], chosen['constants'].astype(dtype),
        pixel_ids(chosen['matid'], geomid, hit), uv, frame.per_geom(chosen['lod'], geomid, m.ngeom, dtype), hit)
    return values[..., 0, :], sampled[..., 0]
