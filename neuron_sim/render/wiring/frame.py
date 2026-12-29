"""Render state written by the terms of the render topic, and the frame each image term starts from.

The published images (``raster_*``) are written only by the step. A term that changes an image writes
the render state instead: ``render_rgb``, ``render_depth`` and ``render_geomid`` hold the frame after the
last image term of the step, so image terms compose in ``Options(terms=...)`` order and the user reads
the final frame with ``sim.solver('render').read('render_rgb')``. The fields are inputs of the render
chain the topic declares (:class:`TermChain`); only those the selected terms need are declared.

Fields (E environments, C cameras, H x W images):

render_rgb, render_depth, render_geomid   (E,C,H,W[,3]) frame after the last image term of the step
render_exposure                           (E,C) linear camera gain; initial value ``Options.exposure``
render_exposure_time                      (E,) time of the frame the exposure was metered on, -1 before
render_display                            (E,C,H,W,4) display RGBA (sRGB, alpha)
render_occlusion                          (E,C,H,W) screen-space ambient occlusion fraction
render_history_rgb, _depth, _geomid       (E,C,H,W[,3]) resolved previous frame
render_history_time                       (E,) time of the resolved previous frame, -1 before
render_previous_geom_xpos, _geom_xmat     (E,ngeom,3[,3]) geom poses of the resolved previous frame
render_previous_cam_xpos, _cam_xmat       (E,C,3[,3]) camera poses of the resolved previous frame

A light term (``LIGHTS``) shades the surface the step published (:func:`surface` of ``raster_depth``,
``raster_geomid`` and the camera poses, with ``raster_normal``) and adds its light to the frame it starts
from; depth and ids pass through.

A history term treats an environment as reset when ``data.time`` is not later than its history time
(the step clock went back: ``sim.reset``) or when it has no history yet.
"""

from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np

from neuron_sim.render.core.raster.static import pixels
from neuron_sim.runtime import layout_render
from neuron_sim.render.lighting.render_light_step.static import materials
from neuron_sim.render.wiring import statics
from neuron_sim.runtime.layout import FieldSpec, field_shapes
from neuron_sim.runtime.layout_render import _IMAGE, _hw
from neuron_sim.runtime.step_extension import ResidentChain


@dataclass(frozen=True)
class TermChain(ResidentChain):
    """The selected render chain plus the render state of the terms, declared as further inputs.

    ``base`` is the chain ``Options.attach`` picked. Its own inputs and checks stay in force, so a chain
    that declares more than the plain passes (the dynamic texture chain reads ``raster_uv`` and
    ``geom_matid`` and checks its own bindings) keeps them under the terms.
    """

    extra: tuple = ()
    base: object = None

    @property
    def inputs(self):
        own = super().inputs if self.base is None else self.base.inputs
        return (*own, *self.extra)

    def validate(self, model):
        if self.base is None:
            super().validate(model)
        else:
            replace(self.base, host=self.host).validate(model)


def _spec(name, shape, kind='real', zero=0):
    return FieldSpec(name, shape, kind, 'render', name, zero=zero)


FIELDS = {spec.name: spec for spec in (
    _spec('render_rgb', (*_IMAGE, 3)),
    _spec('render_depth', _IMAGE, zero=-1),
    _spec('render_geomid', _IMAGE, 'int', -1),
    _spec('render_exposure', ('ncam',)),
    _spec('render_exposure_time', (), zero=-1),
    _spec('render_display', (*_IMAGE, 4)),
    _spec('render_occlusion', _IMAGE),
    _spec('render_history_rgb', (*_IMAGE, 3)),
    _spec('render_history_depth', _IMAGE, zero=-1),
    _spec('render_history_geomid', _IMAGE, 'int', -1),
    _spec('render_history_time', (), zero=-1),
    _spec('render_previous_geom_xpos', ('ngeom', 3)),
    _spec('render_previous_geom_xmat', ('ngeom', 3, 3)),
    _spec('render_previous_cam_xpos', ('ncam', 3)),
    _spec('render_previous_cam_xmat', ('ncam', 3, 3)),
)}

FRAME = ('render_rgb', 'render_depth', 'render_geomid')
HISTORY = ('render_history_rgb', 'render_history_depth', 'render_history_geomid', 'render_history_time',
           'render_previous_geom_xpos', 'render_previous_geom_xmat', 'render_previous_cam_xpos',
           'render_previous_cam_xmat')

# terms that add light to the frame: they shade the surface the step published (pixel rays, depth, ids,
# world normals) and add the operator's light to the frame they start from
LIGHTS = ('area_lighting', 'environment_diffuse', 'environment_light', 'light_probe_grid', 'reflection_probe',
          'render_env_specular', 'projector_light')

# term -> the render state it reads or writes
NEEDS = {
    'camera_distortion': FRAME,
    'depth_fog': FRAME,
    'auto_exposure': (*FRAME, 'render_exposure', 'render_exposure_time'),
    'display_transform': (*FRAME, 'render_exposure', 'render_display'),
    'screen_occlusion': ('render_occlusion',),
    'temporal_resolve': (*FRAME, *HISTORY),
    **{name: FRAME for name in LIGHTS},
}

# terms that write the frame (render_rgb, render_depth, render_geomid)
WRITERS = frozenset(('camera_distortion', 'depth_fog', 'temporal_resolve', *LIGHTS))

# term -> the published images it reads
IMAGES = {
    'camera_distortion': ('raster_rgb', 'raster_depth', 'raster_geomid'),
    'depth_fog': ('raster_rgb', 'raster_depth', 'raster_geomid'),
    'auto_exposure': ('raster_rgb', 'raster_depth', 'raster_geomid'),
    'display_transform': ('raster_rgb', 'raster_depth', 'raster_geomid'),
    'screen_occlusion': ('raster_depth', 'raster_normal'),
    'temporal_resolve': ('raster_rgb', 'raster_depth', 'raster_geomid'),
    **{name: ('raster_rgb', 'raster_depth', 'raster_geomid', 'raster_normal') for name in LIGHTS},
}

# term -> terms that must not run before it (they work on pinhole frames)
_PINHOLE = {'camera_distortion': ('depth_fog', 'temporal_resolve', *LIGHTS)}


def needed(names):
    """Render state fields the terms ``names`` need, in declaration order."""
    wanted = {field for name in names for field in NEEDS.get(name, ())}
    return tuple(name for name in FIELDS if name in wanted)


def check(names, outputs):
    """Refuse terms whose published images the chain does not publish, or a lens warp before pinhole terms."""
    from neuron_sim.errors import OptionsError

    for name in names:
        missing = [image for image in IMAGES.get(name, ()) if image not in outputs]
        if missing:
            raise OptionsError(f'render Options.terms: {name} reads {", ".join(missing)}, which the selected '
                               'render chain does not publish')
    for warp, pinhole in _PINHOLE.items():
        if warp in names:
            late = [name for name in names[names.index(warp) + 1:] if name in pinhole]
            if late:
                raise OptionsError(f'render Options.terms: {", ".join(late)} work on pinhole frames; '
                                   f'put {warp} after them in terms')


def chain(selected, names):
    """``selected`` (the render chain ``Options.attach`` picked) with the state of ``names`` as inputs."""
    extra = tuple(FIELDS[name] for name in needed(names))
    if not extra:
        return selected
    return TermChain(selected.bindings, selected.outputs, getattr(selected, 'groups', ()), extra, base=selected,
                     host=selected.host)


def initial(model, nenv, dtype, names, exposure=1.0):
    """Initial arrays of the state of ``names``: ``Options.exposure`` for the exposure, else each field's zero."""
    kinds = {'real': np.dtype(dtype), 'int': np.dtype(np.int32)}
    arrays = {}
    for name in needed(names):
        spec = FIELDS[name]
        shape = (nenv, *field_shapes(spec, model)[0])
        value = exposure if name == 'render_exposure' else spec.zero
        arrays[name] = np.full(shape, value, kinds[spec.kind])
    return arrays


def base(term, stat, raster, render):
    """Copies of the frame ``term`` starts from: ``render`` when an image term ran before it in this step.

    ``raster`` and ``render`` are ``(rgb, depth, geomid)``; ``stat`` is the model statics holding the
    selected terms in order. Each term is named once (``Options`` refuses a repeated name), so the term's
    position is the first index of its name.
    """
    order = statics.chosen(stat, 'terms') or ()
    earlier = order[:order.index(term)] if term in order else order
    source = render if WRITERS.intersection(earlier) else raster
    rgb, depth, geomid = (np.array(array) for array in source)
    return rgb, depth, geomid.astype(np.int32, copy=False)


def times(time, last):
    """Per environment: True where the history written at ``last`` does not continue to ``time``."""
    return (time <= last) | (last < 0)


def intrinsics(cam_fovy, height, width, dtype, cam_intrinsic=None, cam_sensorsize=None):
    """(C,4) pinhole intrinsics (fx, fy, cx, cy) in pixels of the raster's cameras (``layout_render.pinhole``).

    Without ``cam_intrinsic`` and ``cam_sensorsize`` every camera is taken by its ``fovy`` (square pixels, the
    principal point at the image centre).
    """
    ncam = len(np.asarray(cam_fovy).reshape(-1))
    if cam_intrinsic is None or cam_sensorsize is None:
        cam_intrinsic, cam_sensorsize = np.zeros((ncam, 4)), np.zeros((ncam, 2))
    resolution = np.broadcast_to(np.asarray((width, height)), (ncam, 2))
    return layout_render.pinhole(cam_fovy, resolution, cam_intrinsic, cam_sensorsize).astype(dtype)


def rays(model):
    """Camera-local pixel-centre rays (C,H,W,3) with Z = -1, the raster's own rays in image order."""
    def build():
        tiles, directions = pixels(model)
        height, width = _hw(model)
        local = np.empty((model.ncam, height * width, 3), directions.dtype)
        for tile, lanes in enumerate(tiles.valid):
            local[:, tiles.indices[tile, lanes]] = directions[:, tile, lanes]
        local = local.reshape(model.ncam, height, width, 3)
        local.setflags(write=False)
        return local

    return model.cache('render.wiring.rays', build)


class Surface(NamedTuple):
    position: np.ndarray
    view: np.ndarray
    valid: np.ndarray
    base_rgb: np.ndarray
    specular: np.ndarray
    shininess: np.ndarray


def surface(model, depth, geomid, cam_xpos, cam_xmat):
    """World surface point, view vector, valid mask and per-pixel material rows of an (E,C,H,W) frame.

    As render_light_step: axial depth along the Z = -1 rays, camera poses of the frame, material rows
    indexed by geom id.
    """
    model = model.cast(depth.dtype)
    valid = (geomid >= 0) & (depth >= 0)
    world = np.einsum('ecij,chwj->echwi', cam_xmat, rays(model))
    offset = world * np.where(valid, depth, 0)[..., None]
    position = cam_xpos[:, :, None, None, :] + offset
    rgb, specular, shininess = materials(model)
    return Surface(position, -offset, valid, rgb[geomid], specular[geomid], shininess[geomid])


def per_env(value, nenv, dtype, ndim):
    """A constant of ``ndim`` axes, shared or with a leading environment axis, as (E, ...) in ``dtype``."""
    value = np.asarray(value, dtype)
    if value.ndim not in (ndim, ndim + 1) or (value.ndim > ndim and len(value) != nenv):
        raise ValueError(f'expected a shared or per-environment table of {ndim} axes, got {value.shape}')
    return np.broadcast_to(value, (nenv, *value.shape[value.ndim - ndim:])).copy()


def per_geom(values, geomid, ngeom, dtype, model=None):
    """Per-pixel values of a per-geom table (a scalar or (ngeom,)) indexed by ``geomid``; a miss reads zero.

    With ``model`` (a table the user gave), the table may also hold one value per MJCF geom: on a Sim whose
    meshes contact ``Options(nonconvex=...)`` splits, every convex piece takes the value of its geom
    (``statics.geom_rows``). ``geomid`` holds model (piece) ids, as the step stores them.
    """
    values = np.asarray(values, dtype)
    if values.ndim == 0:
        values = np.full(ngeom, values, dtype)
    elif model is not None:
        values = np.asarray(statics.geom_rows(model, values), dtype)
    if values.shape != (ngeom,):
        count = f'{ngeom}' if model is None else statics.geom_count(model)
        raise ValueError(f'expected one value per geom ({count}), got {values.shape}')
    return np.append(values, values.dtype.type(0))[geomid]
