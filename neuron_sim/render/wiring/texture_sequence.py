"""Texture lookup of the texture step by texture_sequence (``Options(texture_lookup='sequence')``).

The hit pixels of the chosen geoms sample one texture sequence shared by the batch at ``raster_uv``, at the
playback time of the step: ``data.time`` of the frame (the time at the start of the step) times ``rate`` plus
``offset``. Pixels of the other geoms are left as the step leaves an untextured hit. The colour layers modulate
the frame; the alpha and normal layers are not applied (the texture step publishes colour only).

``texture_tables`` keys (F frames, G geoms): ``frame_time`` (F,) increasing from zero, ``rgb`` (F,H,W,3) and
``period``; optional ``alpha`` (F,H,W) (default one), ``normal_rgb`` (F,H,W,3) (default flat), ``layer_valid``
(F,) (default every frame), ``rate``, ``offset`` and ``loop`` (scalars or one per environment; defaults 1, 0,
False) and ``geoms`` (G,) bool (default every geom).
"""

from types import MappingProxyType

import numpy as np

from neuron_sim.render.wiring import statics, tiles
from neuron_sim.render.wiring.material_atlas import check_keys, per_geom

_KEYS = ('frame_time', 'rgb', 'alpha', 'normal_rgb', 'layer_valid', 'period', 'rate', 'offset', 'loop', 'geoms')


def _layer(value, key):
    """A colour, alpha or normal layer as uint8 (0..255) or floating (0..1) values; other dtypes are refused, as
    the lookup scales uint8 layers by 1/255 only (integer lists would come out 255 times too bright)."""
    from neuron_sim.errors import OptionsError

    try:
        array = np.array(value)
    except (TypeError, ValueError):
        raise OptionsError(f"render Options.texture_tables: texture_tables for 'sequence': {key} is a uint8 or float "
                           "array") from None
    if array.dtype != np.uint8 and array.dtype.kind != 'f':
        raise OptionsError(f"render Options.texture_tables: texture_tables for 'sequence': {key} is uint8 (0..255) or "
                           "float (0..1), "
                           f'got dtype {array.dtype}; convert integer layers with np.asarray(..., np.uint8)')
    if array.dtype.kind == 'f' and not np.isfinite(array).all():
        raise OptionsError(f"render Options.texture_tables: texture_tables for 'sequence': {key} is finite")
    return array


def _playback(value, key, kind, nenv):
    """``rate``, ``offset`` or ``loop``: a scalar or one per environment (``nenv``, when given)."""
    from neuron_sim.errors import OptionsError

    try:
        array = np.array(value, kind)
    except (TypeError, ValueError):
        raise OptionsError(f"render Options.texture_tables: texture_tables for 'sequence': {key} is a scalar or one "
                           "per "
                           f'environment, got {value!r}') from None
    if array.ndim > 1 or (array.ndim == 1 and nenv is not None and array.shape != (nenv,)):
        raise OptionsError(f"render Options.texture_tables: texture_tables for 'sequence': {key} is a scalar or one "
                           "per "
                           f'environment ({nenv}), got shape {array.shape}')
    if kind is float and not np.isfinite(array).all():
        raise OptionsError(f"render Options.texture_tables: texture_tables for 'sequence': {key} is finite, got "
                           f"{value!r}")
    return array


def table(value, model, nenv=None):
    """The sequence checked for shapes, dtypes and timing (playback settings against ``nenv``, the Sim's
    environment count, when given), with the defaults filled in."""
    from neuron_sim.errors import OptionsError

    check_keys(value, _KEYS, ('frame_time', 'rgb', 'period'), 'sequence')
    try:
        frame_time = np.array(value['frame_time'], float)
    except (TypeError, ValueError):
        raise OptionsError("render Options.texture_tables: texture_tables for 'sequence': frame_time is a float "
                           f"array, got {value['frame_time']!r}") from None
    try:
        period = float(value['period'])
    except (TypeError, ValueError):
        raise OptionsError("render Options.texture_tables: texture_tables for 'sequence': period is a float, got "
                           f"{value['period']!r}") from None
    rgb = _layer(value['rgb'], 'rgb')
    if frame_time.ndim != 1 or rgb.ndim != 4 or rgb.shape[0] != frame_time.size or rgb.shape[-1] != 3:
        raise OptionsError("render Options.texture_tables: texture_tables for 'sequence' need frame_time (F,) and rgb "
                           "(F,H,W,3)")
    if (not frame_time.size or frame_time[0] != 0 or not np.isfinite(frame_time).all()
            or np.any(np.diff(frame_time) <= 0)):
        raise OptionsError("render Options.texture_tables: texture_tables for 'sequence': frame_time increases "
                           "strictly from zero, "
                           f'got {frame_time.tolist()}')
    if not np.isfinite(period) or period <= frame_time[-1]:
        raise OptionsError("render Options.texture_tables: texture_tables for 'sequence': period is finite and longer "
                           "than the last "
                           f'frame_time {frame_time[-1]}, got {period!r}')
    count = frame_time.size
    chosen = {
        'frame_time': frame_time, 'rgb': rgb,
        'alpha': _layer(value.get('alpha', np.ones(rgb.shape[:-1])), 'alpha'),
        'normal_rgb': _layer(value.get('normal_rgb', np.full(rgb.shape, .5)), 'normal_rgb'),
        'layer_valid': np.array(value.get('layer_valid', np.ones(count, bool)), bool),
        'rate': _playback(value.get('rate', 1.), 'rate', float, nenv),
        'offset': _playback(value.get('offset', 0.), 'offset', float, nenv),
        'loop': _playback(value.get('loop', False), 'loop', bool, nenv),
        'geoms': per_geom(value.get('geoms', True), model, 'geoms', bool),
    }
    alpha = chosen['alpha']
    if (chosen['layer_valid'].shape != frame_time.shape or alpha.shape != rgb.shape[:-1]
            or chosen['normal_rgb'].shape != rgb.shape):
        raise OptionsError("render Options.texture_tables: texture_tables for 'sequence': layer_valid (F,), alpha "
                           "(F,H,W) and "
                           'normal_rgb (F,H,W,3) match frame_time and rgb')
    for array in chosen.values():
        array.setflags(write=False)
    chosen['period'] = period
    return MappingProxyType(chosen)


def run(chosen, m, d, hit):
    """Colour (E,C,H,W,3) and sampled (E,C,H,W) of the sequence at the step time."""
    uv, geomid = d.raster_uv, d.raster_geomid
    dtype = uv.dtype

    def layer(key):
        array = chosen[key]
        return array if array.dtype == np.uint8 else array.astype(dtype)

    valid = hit & np.where(hit, chosen['geoms'][np.where(hit, geomid, 0)], False)
    sample = tiles.run(
        'texture_sequence', statics.device(m), valid, chosen['frame_time'].astype(dtype), layer('rgb'), layer('alpha'), layer('normal_rgb'), chosen['layer_valid'],
        np.asarray(d.time, dtype), uv, valid, period=chosen['period'], rate=chosen['rate'], offset=chosen['offset'],
        loop=chosen['loop'], env=(5, 'rate', 'offset', 'loop'))
    return sample.rgb, sample.valid
