"""Thin-surface shading of the lighting step by two_sided_material (``Options.two_sided``).

two_sided_material replaces material_lighting: a pixel whose published normal faces away from the camera is
shaded with the geom's back material on the flipped normal (or culled, black, when the geom is not two-sided),
and two-sided geoms add the diffuse light that reaches the opposite side, times their transmission colour.
The front material is the step's (after layers and decals); no normal map is applied (sampled is False), so
no tangent frame is needed.

``two_sided`` keys (G geoms), all optional: ``two_sided`` (G,) bool (default every geom), ``back_rgb``
(G,3), ``back_specular`` (G,), ``back_shininess`` (G,) (default the front material), ``transmission``
(G,3) and ``back_transmission`` (G,3) (default zero). Rows are MJCF geoms; on a Sim whose meshes contact
``Options(nonconvex=...)`` splits, every convex piece takes the row of its geom (a table with one row per
piece is used as given).
"""

from types import MappingProxyType

import numpy as np

from neuron_sim import ops
from neuron_sim.render.wiring import tiles
from neuron_sim.render.wiring.statics import geom_count, geom_rows

_SHAPES = {'two_sided': (), 'back_rgb': (3,), 'back_specular': (), 'back_shininess': (), 'transmission': (3,),
           'back_transmission': (3,)}


# (low, high, rule) of the values each float key takes; every value must also be finite in float32
_RANGES = {'back_rgb': (-np.inf, np.inf, 'finite'), 'back_specular': (-np.inf, np.inf, 'finite'),
           'back_shininess': (0, np.inf, 'finite and nonnegative'), 'transmission': (0, 1, 'in [0, 1]'),
           'back_transmission': (0, 1, 'in [0, 1]')}


def _floats(key, value):
    """``two_sided[key]`` as a float array, refused unless finite in float32 and within its range."""
    from neuron_sim.errors import OptionsError

    try:
        array = np.array(value, float)
    except (TypeError, ValueError):
        raise OptionsError(f'render Options.two_sided: two_sided {key} is a float array, got {value!r}') from None
    low, high, rule = _RANGES[key]
    with np.errstate(over='ignore'):
        bad = ~np.isfinite(array.astype(np.float32)) | (array < low) | (array > high)
    if bad.any():
        raise OptionsError(f'render Options.two_sided: two_sided {key} is {rule} (in float32), got '
                           f'{array[bad].flat[0]!r}')
    return array


def table(value, model):
    """``two_sided`` checked against ``model``, as read-only per-geom arrays."""
    from neuron_sim.errors import OptionsError

    unknown = set(value) - set(_SHAPES)
    if unknown:
        raise OptionsError(f'render Options.two_sided: two_sided has no key {", ".join(sorted(unknown))}')
    chosen = {}
    for key, tail in _SHAPES.items():
        if key == 'two_sided':
            mask = np.array(value.get(key, True))
            if mask.dtype != np.bool_:
                raise OptionsError(f'render Options.two_sided: two_sided two_sided is a bool mask, one per geom; got '
                                   f'{value[key]!r}')
            array = geom_rows(model, mask)
            if array.ndim <= 1 and array.size in (1, model.ngeom):
                array = np.broadcast_to(array, (model.ngeom,))
            array = np.array(array)
        elif key in value:
            array = _floats(key, value[key])
            if array.ndim == 1 + len(tail):
                array = np.array(geom_rows(model, array))
        elif key.endswith('transmission'):
            array = np.zeros((model.ngeom, 3))
        else:
            continue
        if array.shape != (model.ngeom, *tail):
            shape = ', '.join((geom_count(model), *map(str, tail)))
            raise OptionsError(f'render Options.two_sided: two_sided {key} is ({shape})')
        array.setflags(write=False)
        chosen[key] = array
    return MappingProxyType(chosen)


def _pixels(values, geomid, dtype=None):
    """Per-pixel rows of a per-geom table; a miss (-1) reads a zero row."""
    values = values if dtype is None else values.astype(dtype)
    return np.concatenate((values, np.zeros_like(values[:1])))[geomid]


def run(chosen, geomid, position, view, valid, rgb, specular, shininess, normal, visibility, lights,
        device='reference'):
    """Linear RGB (E,...,3) of the two_sided_material shading on ``device``: the NumPy reference on
    ``'reference'``, else the kernel on tiles of pixels (``tiles.run``). The front and back sides are the
    reference's ``MaterialSide`` records, which both forms take."""
    dtype = position.dtype
    side = ops.reference('two_sided_material', 'MaterialSide')
    neutral = np.full_like(rgb, .5)
    unsampled = np.zeros(valid.shape, bool)

    def back(key, front):
        return front if key not in chosen else _pixels(chosen[key], geomid, dtype)

    front = side(rgb, _pixels(chosen['transmission'], geomid, dtype), specular, shininess, neutral, unsampled)
    reverse = side(back('back_rgb', rgb), _pixels(chosen['back_transmission'], geomid, dtype),
                   back('back_specular', specular), back('back_shininess', shininess), neutral, unsampled)
    shaded = tiles.run(
        'two_sided_material', device, valid, position, normal, np.zeros_like(position), np.ones(valid.shape, dtype),
        view, valid, _pixels(chosen['two_sided'], geomid), front, reverse, visibility, **lights,
        env=('light_xpos', 'light_xdir'))
    return shaded.rgb
