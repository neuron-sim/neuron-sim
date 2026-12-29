"""The tables of the render selections checked against on-chip memory when the options are attached.

On the simulator and trainium the per-pixel operators of the host passes run on tiles of pixels (``tiles.run``), and
the table an operator samples (a light profile, a texture atlas, the frames of a sequence, a decal atlas) sits in
every partition next to the tile. A table that does not fit with one tile used to raise ``CapacityError`` at the
first step, from the kernel build. :func:`check` builds the same kernels when the options are attached: for each
selected table it binds the operator's kernel to one tile of placeholder pixels (``tiles.PIXELS``, or the tile the
pass uses) with the table itself, and builds it. The build sizes depend only on the tables and the tile, so the
check gives the bytes per partition the step's build would (``conv.CapacityError``: ``N bytes/partition exceeds
212984``) and raises :class:`~neuron_sim.runtime.conv.CapacityError` naming the option. Nothing is launched.

Without the NKI toolchain (``nki`` cannot be imported) no kernel can be built, so there is nothing to measure: the
check is skipped and the options attach, as every Sim on ``"simulator"`` does without the toolchain; its first step
raises ``ops.ToolchainMissing`` with the install command, before any kernel build (``Sim`` documents it).

The environment_light term's mip chain (``levels``, which its kernel form environment_lighting keeps packed in every
partition) and material_layer_blend's ``weight_texture`` (``Options.layers``) are checked the same way:
:func:`check_term` when the term's constants are checked (``Sim.attach`` and ``Sim.configure``), :func:`check` with
the other tables.

cpu runs the NumPy references on whole frames and has no such limit; the check is skipped there.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.render.wiring import tiles

__all__ = ['check', 'check_term']

_F32 = np.float32


def _fits(name, where, *args, **kwargs):
    """Bind the kernel of ``name`` to ``args`` (one environment, one tile) and build it; CapacityError names
    ``where``."""
    from neuron_sim.runtime.conv import CAPACITY, CapacityError

    module = ops.locate(name, 'kernel')
    spec, _ = module.bind(*args, **kwargs)
    try:
        module.build(spec)
    except CapacityError as error:
        raise CapacityError(f'{where}: the {name} kernel keeps this table in every partition of on-chip memory, '
                            f'next to its tile of pixels, and its build refuses it: {error} (one partition holds '
                            f'{CAPACITY} bytes). Use a smaller table, or device="cpu"') from error


def _tile(pixels=tiles.PIXELS):
    """Placeholder per-pixel arrays of one environment and one tile."""
    return dict(valid=np.ones((1, pixels), bool), ids=np.zeros((1, pixels), np.int32),
                scalar=np.zeros((1, pixels), _F32), uv=np.zeros((1, pixels, 2), _F32),
                vector=np.zeros((1, pixels, 3), _F32), normal=np.tile(np.array([0, 0, 1], _F32), (1, pixels, 1)))


def _layer(array):
    return array if array.dtype == np.uint8 else array.astype(_F32)


def _first(value):
    """The setting of the first environment: a per-environment array cut to one row, a scalar as it is."""
    array = np.asarray(value)
    return array[:1] if array.ndim else array


def _texture(lookup, chosen):
    where = f"render Options.texture_tables ({lookup!r})"
    if lookup == 'atlas':
        t = _tile()
        _fits('material_atlas', where, chosen['atlas'], chosen['layout'], chosen['bindings'],
              chosen['constants'].astype(_F32), t['ids'], t['uv'], t['scalar'], t['valid'])
    elif lookup == 'tile_set':
        t = _tile(32)       # the tile of texture_tile_set (wiring.texture_tile_set)
        shape = t['valid'].shape
        _fits('texture_tile_set', where, chosen['layout'], chosen['textures'], chosen['tiles'], t['uv'],
              np.broadcast_to(chosen['offsets'].astype(_F32), (*shape, *chosen['offsets'].shape)),
              np.broadcast_to(chosen['weights'].astype(_F32), (*shape, *chosen['weights'].shape)), t['scalar'],
              t['valid'], chosen['default'].astype(_F32))
    elif lookup == 'triplanar':
        t = _tile()
        _fits('texture_triplanar', where, chosen['layout'], chosen['textures'], t['ids'], t['ids'], t['vector'],
              t['normal'], t['scalar'] + 1, t['scalar'] + 1, t['scalar'], t['valid'])
    elif lookup == 'sequence':
        t = _tile()
        _fits('texture_sequence', where, chosen['frame_time'].astype(_F32), _layer(chosen['rgb']),
              _layer(chosen['alpha']), _layer(chosen['normal_rgb']), chosen['layer_valid'], np.zeros(1, _F32),
              t['uv'], t['valid'], period=chosen['period'], rate=_first(chosen['rate']),
              offset=_first(chosen['offset']), loop=_first(chosen['loop']))
    elif lookup == 'anisotropic':
        t = _tile()
        _fits('texture_anisotropic', where, chosen['atlas'], chosen['layout'], t['ids'], t['uv'], t['uv'], t['uv'],
              t['valid'], modes=chosen['modes'], max_samples=chosen['max_samples'])


def _profiles(chosen):
    t = _tile()
    for light, profile in zip(chosen['lights'], chosen['profiles'], strict=True):
        _fits('light_profile', f'render Options.light_profiles: light {light}', t['vector'], t['normal'], t['valid'],
              light_xpos=np.zeros((1, 1, 3), _F32), light_xmat=np.eye(3, dtype=_F32)[None, None],
              profile=np.asarray(profile, _F32)[None])


def _decals(chosen):
    t = _tile()
    count = chosen['bodyid'].size
    world = np.broadcast_to(np.eye(4, dtype=_F32), (1, count, 4, 4))
    _fits('surface_decal', 'render Options.decals', t['vector'], t['normal'], np.zeros((*t['valid'].shape, 2, 3), _F32),
          t['ids'], t['valid'], world, np.ones((1, count), bool), chosen['depth'].astype(_F32),
          chosen['edge'].astype(_F32), chosen['opacity'].astype(_F32), chosen['object_mask'], chosen['order'],
          chosen['matid'], chosen['lod'].astype(_F32), chosen['atlas'], chosen['layout'], chosen['bindings'],
          chosen['constants'].astype(_F32))


def _layers(chosen):
    """material_layer_blend keeps ``weight_texture`` in every partition; per-geom ``weights`` are per pixel."""
    if 'weight_texture' not in chosen:
        return
    t = _tile()
    shape = t['valid'].shape
    count = chosen['rgb'].shape[1]
    triples = np.zeros((*shape, count, 3), _F32)
    _fits('material_layer_blend', 'render Options.layers: weight_texture', triples, np.zeros((*shape, count), _F32),
          triples, chosen['weight_texture'].astype(_F32), np.ones((*shape, count), bool), t['vector'], t['vector'],
          t['normal'], t['valid'], uv=t['uv'])


def _environment(levels):
    """environment_lighting keeps the packed mip chain ``levels`` in every partition (as the term passes it)."""
    t = _tile()
    _fits('environment_lighting', 'render Options.terms: environment_light levels', t['normal'], t['vector'],
          t['valid'], t['vector'], t['scalar'], t['scalar'], np.eye(3, dtype=_F32)[None],
          tuple(np.asarray(level) for level in levels))


def _toolchain():
    """True when the kernel runtime imports; False when a package of the NKI toolchain is missing (any other missing
    module raises)."""
    from neuron_sim.ops import toolchain

    try:
        import neuron_sim.runtime.conv  # noqa: F401
    except ModuleNotFoundError as error:
        if (error.name or '').partition('.')[0] in toolchain.PACKAGES:
            return False
        raise
    return True


def check(chosen, device):
    """Build, for one tile, the kernels of the tables in ``chosen`` (the model statics ``Options.attach`` stores)
    on ``device`` ``'sim'`` or ``'trn'``; raise :class:`~neuron_sim.runtime.conv.CapacityError` for a table that
    does not fit one partition with its tile. Nothing on ``'reference'``, nor without the NKI toolchain (the first
    step raises ``ops.ToolchainMissing``)."""
    if device not in ('sim', 'trn') or not _toolchain():
        return
    if chosen.get('texture_lookup') is not None:
        _texture(chosen['texture_lookup'], chosen['texture_tables'])
    if chosen.get('light_profiles') is not None:
        _profiles(chosen['light_profiles'])
    if chosen.get('decals') is not None:
        _decals(chosen['decals'])
    if chosen.get('layers') is not None:
        _layers(chosen['layers'])


# the render terms whose constants hold a table a kernel keeps in every partition, and its check
_TERMS = {'environment_light': lambda constants: _environment(constants['levels'])}


def check_term(name, constants, device):
    """Build, for one tile, the kernel of the term ``name`` with the table among its ``constants`` (the
    environment_light mip chain) on ``device`` ``'sim'`` or ``'trn'``; raise
    :class:`~neuron_sim.runtime.conv.CapacityError` when it does not fit one partition with its tile. Nothing for
    another term, on ``'reference'``, nor without the NKI toolchain, as :func:`check`."""
    if name not in _TERMS or device not in ('sim', 'trn') or not _toolchain():
        return
    _TERMS[name](constants)
