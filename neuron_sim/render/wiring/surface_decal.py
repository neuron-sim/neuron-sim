"""Box decals attached to bodies, composited onto the surface inside the lighting step (``Options.decals``).

render_instances places the decal boxes from the current body poses (one instance per decal); surface_decal
composites them onto the material and normal of the published surface before shading. The decal material
is the atlas colour and surface channels (sample_material_atlas); the surface channel holds the Blinn
(specular, shininess, unused) of the step's material, and the atlas normal channel is applied through
normal_texture_frame on each decal's own frame.

``decals`` keys (D decals, B bodies, G geoms): ``bodyid`` (D,) (-1 fixed in the world), ``local_pos`` (D,3),
``local_mat`` (D,3,3), ``scale`` (D,3) box half sizes along local X, Y and Z; ``matid`` (D,), ``atlas``,
``layout``, ``bindings``, ``constants`` (M,3,3) as sample_material_atlas takes them; optional ``depth``
(D,2) local Z interval (default -1..1), ``edge`` (D,) (0), ``opacity`` (D,) (1), ``object_mask`` (D,G)
(every geom), ``order`` (D,) bottom first (storage order), ``lod`` (D,) (0) and ``visible`` (D,) (every decal).

``Options`` checks the values at attach: ``matid`` in [0, len(bindings)), ``order`` a permutation of the decal
rows, ``opacity`` in [0, 1], ``edge`` finite and nonnegative, ``depth`` finite with depth[:, 0] <= depth[:, 1],
``lod`` finite. ``object_mask`` columns are MJCF geoms; on a Sim whose meshes contact ``Options(nonconvex=...)``
splits, every convex piece takes the column of its geom (a mask with one column per piece is used as given).
"""

from types import MappingProxyType

import numpy as np

from neuron_sim.render.wiring import render_instances as wiring_render_instances
from neuron_sim.render.wiring import tiles
from neuron_sim.render.wiring.statics import geom_count, geom_rows

_ARRAYS = ('bodyid', 'local_pos', 'local_mat', 'scale', 'matid', 'constants', 'depth', 'edge', 'opacity',
           'object_mask', 'order', 'lod', 'visible')
_TABLES = ('atlas', 'layout', 'bindings')


def table(value, model):
    """``decals`` checked against ``model``, with the defaults filled in."""
    from neuron_sim.errors import OptionsError

    unknown = set(value) - set(_ARRAYS) - set(_TABLES)
    if unknown:
        raise OptionsError(f'render Options.decals: decals has no key {", ".join(sorted(unknown))}')
    missing = [key for key in ('bodyid', 'local_pos', 'local_mat', 'scale', 'matid', 'constants', *_TABLES)
               if key not in value]
    if missing:
        raise OptionsError(f'render Options.decals: decals needs {", ".join(missing)}')
    bodyid = np.array(value['bodyid'], np.int64)
    count = bodyid.size
    if bodyid.shape != (count,) or not count or np.any(bodyid < -1) or np.any(bodyid >= model.nbody):
        raise OptionsError(f'render Options.decals: decals bodyid is (D,) in [-1, nbody={model.nbody})')
    chosen = {
        'bodyid': bodyid, 'local_pos': np.array(value['local_pos'], float),
        'local_mat': np.array(value['local_mat'], float), 'scale': np.array(value['scale'], float),
        'matid': np.array(value['matid'], np.int64), 'constants': np.array(value['constants'], float),
        'depth': np.array(value.get('depth', np.tile([-1., 1.], (count, 1))), float),
        'edge': np.array(value.get('edge', np.zeros(count)), float),
        'opacity': np.array(value.get('opacity', np.ones(count)), float),
        'object_mask': np.array(value.get('object_mask', np.ones((count, model.ngeom), bool)), bool),
        'order': np.array(value.get('order', np.arange(count)), np.int64),
        'lod': np.array(value.get('lod', np.zeros(count)), float),
        'visible': np.array(value.get('visible', np.ones(count, bool)), bool),
    }
    shapes = {'local_pos': (count, 3), 'local_mat': (count, 3, 3), 'scale': (count, 3), 'matid': (count,),
              'depth': (count, 2), 'edge': (count,), 'opacity': (count,), 'object_mask': (count, model.ngeom),
              'order': (count,), 'lod': (count,), 'visible': (count,)}
    if chosen['object_mask'].ndim == 2:
        chosen['object_mask'] = np.array(geom_rows(model, chosen['object_mask'], axis=1))
    wrong = [key for key, shape in shapes.items() if chosen[key].shape != shape]
    if wrong:
        raise OptionsError(f'render Options.decals: decals {", ".join(wrong)} do not match {count} decals and '
                           f'{geom_count(model)} geoms')
    _check_values(chosen, len(value['bindings']))
    for array in chosen.values():
        array.setflags(write=False)
    chosen.update({key: value[key] for key in _TABLES})
    return MappingProxyType(chosen)


def _check_values(chosen, nbinding):
    """Refuse decal settings the compositing would drop silently or fail on at every step."""
    from neuron_sim.errors import OptionsError

    count = chosen['bodyid'].size
    matid = chosen['matid']
    if np.any(matid < 0) or np.any(matid >= nbinding):
        raise OptionsError(f'render Options.decals: decals matid is in [0, len(bindings)={nbinding}); '
                           f'got {matid.tolist()}')
    if not np.array_equal(np.sort(chosen['order']), np.arange(count)):
        raise OptionsError(f'render Options.decals: decals order is a permutation of the {count} decal rows '
                           f'(0..{count - 1}), bottom first')
    opacity = chosen['opacity']
    if not np.isfinite(opacity).all() or np.any((opacity < 0) | (opacity > 1)):
        raise OptionsError('render Options.decals: decals opacity is in [0, 1]')
    edge = chosen['edge']
    if not np.isfinite(edge).all() or np.any(edge < 0):
        raise OptionsError('render Options.decals: decals edge is finite and nonnegative')
    depth = chosen['depth']
    if not np.isfinite(depth).all() or np.any(depth[:, 0] > depth[:, 1]):
        raise OptionsError('render Options.decals: decals depth is a finite local Z interval (low, high) with low <= '
                           'high')
    if not np.isfinite(chosen['lod']).all():
        raise OptionsError('render Options.decals: decals lod is finite')
    # the step casts them to the Sim dtype, float32 by default: a value such as 1e39 becomes inf there and
    # every lit frame would be refused
    for key in ('depth', 'edge', 'lod', 'opacity'):
        with np.errstate(over='ignore'):
            bad = ~np.isfinite(np.asarray(chosen[key], np.float64).astype(np.float32))
        if bad.any():
            raise OptionsError(f'render Options.decals: decals {key}={chosen[key][bad].flat[0]!r} overflows float32; '
                               'the '
                               f'largest value is {float(np.finfo(np.float32).max):g}')


def run(chosen, xpos, xmat, position, valid, geomid, rgb, specular, shininess, normal, model=None,
        device='reference'):
    """``(rgb, specular, shininess, normal)`` per pixel after compositing the decals.

    On ``device``: the NumPy references on ``'reference'``; on a device the decal boxes are placed by the
    render_instances kernel built for ``model`` (``render_instances.place``) and composited by the surface_decal
    kernel on tiles of pixels (``tiles.run``)."""
    dtype = position.dtype
    xpos = np.asarray(xpos, dtype)
    count = chosen['bodyid'].size
    table = dict(bodyid=chosen['bodyid'], local_pos=chosen['local_pos'].astype(dtype),
                 local_mat=chosen['local_mat'].astype(dtype), scale=chosen['scale'].astype(dtype),
                 instance_id=np.arange(count))
    placed = wiring_render_instances.place(model, device, xpos, np.asarray(xmat, dtype).reshape(*xpos.shape, 3),
                                           table, chosen['visible'])
    material = np.stack((rgb, np.stack((specular, shininess, np.zeros_like(specular)), -1)), -2)
    composited = tiles.run(
        'surface_decal', device, valid, position, normal, material, geomid, valid, placed.world, placed.visible, chosen['depth'].astype(dtype),
        chosen['edge'].astype(dtype), chosen['opacity'].astype(dtype), chosen['object_mask'], chosen['order'],
        chosen['matid'], chosen['lod'].astype(dtype), chosen['atlas'], chosen['layout'], chosen['bindings'],
        chosen['constants'].astype(dtype), env=(5, 6))
    surface = composited.material
    return surface[..., 0, :], surface[..., 1, 0], surface[..., 1, 1], composited.world_normal
