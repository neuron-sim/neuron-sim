"""Opt-in post-integration hard shadows. Read shadow_rgb via step_extension.read_state.

With a shadow map selected (``Options.shadow_map``, model statics), the visibility of the lights the map
covers comes from the map (``neuron_sim.render.wiring.shadow_maps``), the rest from the ray pass. On the
simulator the step's local plan launches the pose, ray and shading kernels and the map kernels: shadow_depth_pass
in bands of map rows and the lookups on tiles of pixels with the texels they read (``render.wiring.shadow_taps``),
so maps of any ``shadow_size`` fit on-chip memory. On trainium a step with a shadow map runs that local plan on the
host between the resident segments (``Implementation.host_trainium``), its kernels launched on the NeuronCore
(``declare(..., device='trn')``).

Both backend roles of this step are provided by this adapter, not by the existing
shadow modules. Only the explicit SHADOW declaration schedules it. Base fields are
read-only ports: intermediate Data replacements stay local to the frame.

The endpoint poses are refreshed with the centre-of-mass pass of the step: next to randomized body records
(``ns.randomize.Options``) or ``ns.rigid.Options(body_override=...)``, cameras and lights that track a centre of
mass (TRACKCOM, TARGETBODYCOM) follow the per-environment records, as ``sim.forward`` does (``declare``).
"""

from copy import copy
from dataclasses import dataclass, replace
from functools import partial
from types import SimpleNamespace

import numpy as np

from neuron_sim import ops
from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import launcher, layout, plan, step_extension
from neuron_sim.runtime.layout_render import _IMAGE, _hw
from neuron_sim.rigid.core.com_pos import static as com_pos
from neuron_sim.rigid.core.kinematics import static as kinematics
from neuron_sim.render.lighting.render_shadow_step import static as render_shadow_step
from neuron_sim.render.lighting.render_light_step.static import LIGHT_FIELDS, materials
from neuron_sim.render.wiring import shadow_maps
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="step_shadow",
    summary="Opt-in post-integration hard shadows published as step extension state.",
    reference=(),
    kernel=(),
    static=(),
    host=("BINDING", "SHADOW", "declare", "enable", "run", "build"),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="host",
)


def _field(name, tail=(), kind='real', zero=0):
    return layout.FieldSpec(name, (*_IMAGE, *tail), kind, 'advance', name, zero=zero)


_STATE = (
    _field('shadow_visibility', ('nlight',), 'bool'),
    _field('shadow_ray_geomid', ('nlight',), 'int', -1),
    _field('shadow_geomid', kind='int', zero=-1),
    _field('shadow_position', (3,)),
    _field('shadow_rgb', (3,)),
)
_STAGES = (kinematics.BINDING, com_pos.BINDING, render_shadow_step.BINDING)
BINDING = Binding(
    'step_shadow',
    kinematics.BINDING.reads + tuple(name for stage in _STAGES for name in stage.writes),
    tuple(spec.name for spec in _STATE),
    tuple(stage.segment for stage in _STAGES),
)


def _resident(model, G=1, *, rows=128, com=None):
    from neuron_sim.render.lighting import shadow_resident

    return shadow_resident.build(model, G, rows=rows, com=com)


SHADOW = step_extension.ResidentExtension(BINDING, 'advance', _STATE, resident=_resident)


@dataclass(frozen=True)
class _Adapter:
    """The shadows of a step that replaces the centre-of-mass pass.

    ``BINDING`` also reads the body records of that pass (``com``), so the endpoint refresh runs it in place of
    ``com_pos``, with the same records as the step.
    """

    BINDING: Binding
    com: Binding

    def run(self, model, data):
        return run(model, data, com=self.com)

    def build(self, model, G=1):
        return build(model, G, com=self.com)


def declare(items, *, host=False, device=None):
    """The shadow item of a step that declares ``items``; registers its segment.

    Without a centre-of-mass pass among ``items`` this is :data:`SHADOW`. With one (randomized body mass,
    centre of mass or inertia, ``ns.rigid.Options(body_override=...)``), the item has its own segment and also
    reads the body records of that pass, so cameras and lights that track a centre of mass are posed from the
    same centres of mass as the step uses. ``host`` runs the item with its references on the host (devices
    "simulator" and "trainium" with clip planes or a fitted cascade, ``Options._host_shadow``). ``device='trn'``
    (shadow maps on trainium) runs the item on the host between the resident segments (``host_trainium``): its
    host form with ``host``, else the local plan of :func:`build` with every leaf launched on the NeuronCore.

    Raises
    ------
    UnsupportedSettingError
        The centre-of-mass pass stores a body record port under another batch field name (also a
        NotImplementedError).
    """
    com = plan.com_pass(items)
    if com is None:
        item, run_host, build_host = SHADOW, run, build
    else:
        extra = plan.com_records(com, BINDING.reads, 'shadows')
        calls = tuple(com.binding.segment if name == com_pos.BINDING.segment else name for name in BINDING.calls)
        binding = Binding(f'{BINDING.segment}_{com.binding.segment}', (*BINDING.reads, *extra), BINDING.writes,
                          calls)
        adapter = _Adapter(binding, com.binding)
        for role in ('reference', 'kernel'):
            if ops.provide(binding.segment, role, adapter) != adapter:
                raise ImportError(f'conflicting step implementation: {ops.label(binding.segment, role)}')
        item = replace(SHADOW, binding=binding, resident=partial(_resident, com=com.binding))
        run_host, build_host = adapter.run, adapter.build
    if device == 'trn':
        run_trn = run_host if host else partial(_run_launched, build=build_host)
        item = replace(item, implementation=plan.Implementation(item.binding, run_trn, build_host, host=True,
                                                                host_trainium=True))
    elif host:
        item = replace(item, implementation=plan.Implementation(item.binding, run_host, build_host, host=True))
    return item


def _run_launched(model, data, *, build):
    """The local plan ``build(model)`` on ``data`` with every leaf launched as a standalone kernel launch on the
    NeuronCore (the step's host form on trainium, ``Implementation.host_trainium``)."""
    from neuron_sim.runtime import executor

    model = model.cast(np.float32)
    local = model.cache((__name__, 'launched', build), lambda: build(model))
    with executor.using('trn'):
        return local.run(data, lambda leaf, *args: leaf.simulate_batch(*args))


def enable(sim):
    """Enable the frame on this Sim only. Light slots follow model indices."""
    step_extension.enable(sim, declare(step_extension.declarations(sim._model)))


def _commit(data, frame, rgb):
    return data.replace(shadow_visibility=frame.visibility, shadow_ray_geomid=frame.ray_geomid,
                        shadow_geomid=frame.data.raster_geomid, shadow_position=frame.position, shadow_rgb=rgb)


def _lights(model):
    return dict(ambient=model.light_ambient[model.light_active].sum(axis=0),
                **{name: getattr(model, name) for name in LIGHT_FIELDS})


def run(model, data, *, com=None):
    from neuron_sim.rigid.core.com_pos import reference as com_pos
    from neuron_sim.rigid.core.kinematics import reference as kinematics
    from neuron_sim.render.lighting.render_shadow_step import reference as render_shadow_step
    from neuron_sim.render.core.material_lighting.reference import material_lighting

    posed = kinematics.run(model, data)
    # ``com``: the centre-of-mass pass of the step that reads per-environment body records, else com_pos
    posed = com_pos.run(model, posed) if com is None else launcher.run_segment(model, posed, com.segment,
                                                                                device='reference')
    frame, shaded = shadow_maps.apply(model, render_shadow_step.run(model, posed))
    surface = frame.data
    view = surface.cam_xpos[:, :, None, None] - frame.position
    rgb, _ = material_lighting(
        frame.position, surface.raster_normal, view, frame.valid,
        *(table[surface.raster_geomid] for table in materials(model)),
        np.ones_like(view), np.zeros_like(frame.valid), shaded.visibility,
        light_xpos=surface.light_xpos, light_xdir=surface.light_xdir, **_lights(model),
    )
    return _commit(data, frame, rgb)


def _shader(model, group):
    """Bind one receiver per lane to the existing surface and lighting emitters."""
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.render.core.material_lighting import kernel as material_lighting
    from neuron_sim.render.lighting.render_light_step import kernel as render_light_step
    from neuron_sim.render.core.lighting_diffuse.kernel import _execute

    cx = _conv.Context(group)
    fields = cx.fields
    lights = max(1, model.nlight)
    for name, rows, width in (('cam_xpos', 1, 3), ('cam_xmat', 3, 3), ('pixel', 1, 3),
                              ('raster_depth', 1, 1), ('raster_geomid', 1, 1), ('normal', 1, 3),
                              ('valid', 1, 1), ('visibility', 1, lights),
                              ('light_xpos', lights, 3), ('light_xdir', lights, 3)):
        fields[name] = cx.temp(rows, width, nl.int32 if name in ('raster_geomid', 'valid') else nl.float32)
    inputs = tuple(fields)
    fields['rgb'] = cx.temp(1, 3)
    _, view, position, coeff = render_light_step._surface(cx, model, 0, fields['pixel'])
    fields.update(view=view, position=position, base_rgb=coeff.cols(0, 3), mat_specular=coeff.cols(3),
                  mat_shininess=coeff.cols(4), texture_rgb=coeff.cols(0, 3),
                  sampled=cx.binary('fill', fields['valid'], 0.), surface_valid=cx.temp(1, 1, nl.int32))
    material_lighting.emit(cx, SimpleNamespace(**_lights(model)))
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + 1
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')

    @nki.jit
    def shade(camera, rotation, pixel, depth, owner, normal, valid, visibility, source, direction):
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        args = (camera, rotation, pixel, depth, owner, normal, valid, visibility, source, direction)
        for index, arg in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=arg)
        _execute(slots, ops)
        rgb = nl.ndarray(shapes[len(inputs)], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=rgb, src=slots[len(inputs)])
        return (rgb,)

    return _conv.Kernel('shadow_lighting', inputs, ('rgb',), group, cx.instructions, cx.slot_bytes,
                        shade, shapes[:len(inputs)], tuple(map(np.dtype, types[:len(inputs)])))


def _shade(frame, rays, shader, launch):
    surface = frame.data
    rgb = np.empty_like(frame.position)
    size = frame.valid.size
    batch = 128 * shader.G
    for start in range(0, size, batch):
        indices = np.arange(start, start + batch)
        indices[indices >= size] = 0
        env, camera, row, col = np.unravel_index(indices, frame.valid.shape)
        pixel = (env, camera, row, col)
        values = (surface.cam_xpos[env, camera], surface.cam_xmat[env, camera], rays[camera, row, col],
                  surface.raster_depth[pixel], surface.raster_geomid[pixel], surface.raster_normal[pixel],
                  frame.valid[pixel], frame.visibility[pixel], surface.light_xpos[env], surface.light_xdir[env])
        args = tuple(np.ascontiguousarray(value, dtype).reshape(shape) if value.size else np.zeros(shape, dtype)
                     for value, shape, dtype in zip(values, shader.shapes, shader.dtypes, strict=True))
        live = min(batch, size - start)
        colors, = launch(shader, *args)
        rgb.reshape(-1, 3)[start:start + live] = colors.reshape(-1, 3)[:live]
    return rgb


def _bound(stage, launch):
    """Route nested launches through LocalPlan without changing cached kernels."""
    local = copy(stage)
    local.simulate_batch = partial(launch, stage)
    return local


# Receiver queries and shaded pixels per partition and launch at most (``_packed``)
_LANES = 16


def _packed(make, count, G):
    """``make(lanes)``: a kernel that takes ``128 * lanes`` queries or pixels a launch, for ``count`` of them. With
    ``G`` = 1, ``lanes`` is the smallest power of two up to :data:`_LANES` that takes them in one launch, or the
    largest that fits a partition: each standalone launch of the host form costs a round trip to the device, and
    every lane is computed by the same operations whatever ``lanes``. A packed (``G`` > 1) build keeps ``G``."""
    from neuron_sim.runtime import conv as _conv

    if G != 1:
        return make(G)
    lanes = 1
    while lanes < _LANES and 128 * lanes < count:
        lanes *= 2
    while True:
        try:
            return make(lanes)
        except _conv.CapacityError:
            if lanes == 1:
                raise
            lanes //= 2


def build(model, G=1, *, com=None):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.rigid.core.com_pos import kernel as com_pos
    from neuron_sim.rigid.core.kinematics import kernel as kinematics
    from neuron_sim.render.lighting.render_shadow_step import kernel as render_shadow_step

    model = model.cast(np.float32)
    # ``com``: the centre-of-mass pass of the step that reads per-environment body records, else com_pos
    center = com_pos if com is None else (launcher._implementation(model, com.segment)
                                          or ops.locate(com.segment, 'kernel'))
    poses = kinematics.build(model, G), center.build(model, G)
    images = model.ncam * int(np.prod(_hw(model)))
    slots = max(1, len(render_shadow_step.light_ids(model)))

    def execute(data, launch):
        current = data
        for stage in poses:
            current = _bound(stage, launch).simulate(current)
        shadow = _packed(lambda lanes: render_shadow_step.build(model, G, lanes=lanes), data.nenv * images * slots,
                         G)
        shader = _packed(lambda lanes: model.cache((__name__, 'shader', lanes), lambda: _shader(model, lanes)),
                         data.nenv * images, G)
        query = _bound(shadow, launch)
        query.poses = _bound(shadow.poses, launch)
        query.raster = _bound(shadow.raster, launch)
        # the map kernels launch through the plan too: depth maps in bands of rows, lookups on tiles of pixels
        frame, shaded = shadow_maps.apply(model, query.simulate(current), route=partial(_bound, launch=launch))
        return _commit(data, frame, _shade(shaded, query.rays, shader, launch))

    return _conv.LocalPlan(execute)


_this = ops.own_module(__name__)
for _role in ('reference', 'kernel'):
    if ops.provide(BINDING.segment, _role, _this) is not _this:
        raise ImportError(f'conflicting step implementation: {ops.label(BINDING.segment, _role)}')
