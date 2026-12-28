"""Render options and solver handle: lighting, texture, shadows and pose export of the step.

``Options`` selects what each ``Sim.step`` publishes: the lit raster frame, the textured raster
frame (with per-geom material ids on trainium), hard shadows after integration, and retained render
poses. ``sim.solver('render')`` reads the shadow fields and the published poses, replaces the
texture inputs and resets environments. ``export_pose`` snapshots the current poses without
stepping. ``OPERATORS`` says which operators of the topic run inside the step, which ``Options(terms=...)``
switches on around it, which ``sim.query`` and ``sim.tool`` run, and which are only called by name
through ``ns.ops``.

Switched on with ``Options(terms=...)``, after every step, on the published frame, in the order given
(they need lighting, or texture with the images they read; their results are render state read with
``sim.solver('render').read(...)``):

camera_distortion   Brown-Conrady lens warp of the frame (``render_rgb``, ``render_depth``, ``render_geomid``);
                    ``ops.Use('camera_distortion', coefficients=(k1, k2, p1, p2, k3))``.
depth_fog           height-falloff fog along the camera rays, blended into ``render_rgb``.
temporal_resolve    reprojects the resolved previous frame by the motion of the surface under each pixel
                    (render_motion) and blends the accepted history into the frame.
auto_exposure       histogram metering and temporal adaptation of the camera gains ``render_exposure``.
display_transform   exposure, tone mapping and sRGB encoding of the frame into ``render_display`` (RGBA).
screen_occlusion    screen-space ambient occlusion of the published depth and normals, ``render_occlusion``.

Switched on by ``Options(pathtrace=PathTrace(every=N))`` with N >= 1 (added to ``terms`` by ``Options`` and dropped
again by a copy without ``every``; naming it without ``every`` is refused), after every step, on every device,
with or without the other fields:

pathtrace_frames    path traces every camera of every environment after every N-th step with ``Options.pathtrace``
                    and keeps the frame (and the temporal denoising history) in ``sim.solver('render').pathtrace``;
                    read it with ``sim.query('pathtrace', latest=True)`` or ``sim.camera(name).render(
                    mode='pathtrace')``. Frame k draws the random sample counters from ``k * spp``.

Light added to the frame after the step (with texture, after texture modulation), on the surface the
step published (they need lighting: depth, ids and world normals), tables given with ``ops.Use``:

area_lighting        direct light of one-sided rectangular emitters by fixed sample patterns
                     (light_xpos, light_u, light_v, light_diffuse, light_specular, pattern).
environment_diffuse  surface colour times the irradiance of an environment cubemap
                     (cubemap, face_valid, env_xmat).
environment_light    diffuse and rough specular light of a latitude-longitude mip chain
                     (levels, env_xmat, roughness per geom); on the host, on cpu (the NumPy reference), and on
                     simulator and trainium, where it launches the kernel form environment_lighting on tiles of
                     pixels.
light_probe_grid     surface colour times the light of a world lattice of first-order probes
                     (origin, spacing, coeff, probe_valid, occlusion).
reflection_probe     material specular times box-projected reflections of placed cubemap probes
                     (probe_xpos, probe_xmat, size, capture, blend, cubemaps, fallback).
render_env_specular  Fresnel specular light of a prefiltered cubemap (levels, roughness and metallic per geom).
projector_light      spotlight light of pattern projectors with shadows on their own depth maps
                     (light_xpos, light_xmat, light_projection, near, far, light_diffuse, light_specular,
                     texture; ``shadow_size`` and ``shadow_bias``); the NumPy references of shadow_depth_pass
                     and projector_light on the host, on cpu and simulator.

The frame terms (camera_distortion, depth_fog, temporal_resolve and the light terms) each start from the
frame the term before them wrote in this step, the first from the published images. camera_distortion
goes after the other frame terms, which work on pinhole frames.

Shadow maps, with ``shadows`` (``Options.shadow_map``), replace the ray-traced visibility of the lights they
cover inside the shadow step; maps are rendered from the scene triangles by shadow_depth_pass
(``shadow_size`` texels a side) and compared with ``shadow_bias``:

filter    shadow_filter, four-tap PCF, directional and spot lights; a nonzero normal offset or slope scale in
          ``shadow_bias`` compares through shadow_receiver.
soft      soft_shadow, blocker search and variable-width PCF (``light_size`` texels), directional and spot lights.
cascade   cascade_shadow, directional lights, maps per camera and cascade (``cascade``: splits, fit, overlap);
          fit 'stable' runs shadow_stable_cascades, fit 'union' shadow_camera_union.
point     point_shadow, point lights, six cube faces per light.

Inside the lighting step, with lighting, on every device (``Options`` fields; see
``neuron_sim.render.wiring.light_step``). On the simulator and trainium the lighting step runs on the host (on
trainium between the resident passes, on a host copy of the batch) and these operators launch their kernels on the
Sim's device, the per-pixel ones on tiles of pixels (``neuron_sim.render.wiring.tiles``); the shadow maps of
spotlight stay NumPy references (see the shadow maps above), and trainium refuses spotlight='shadow_map':

layers          material_layer_blend: per-geom material layers blended per pixel (colour and shininess).
decals          surface_decal: box decals attached to bodies (placed by render_instances), with normal maps
                through normal_texture_frame, composited onto the material before shading.
light_profiles  light_profile: tabulated angular intensity of point lights.
spotlight       'shadow_map': spotlight_shading, spot lights with percentage-closer shadows on
                shadow_depth_pass maps (``shadow_size``, ``shadow_bias``) instead of the cone.
two_sided       two_sided_material replaces material_lighting: back materials and thin-surface transmission.

Inside the texture step, with texture, on every device (``Options.texture_lookup`` with
``Options.texture_tables``; see ``neuron_sim.render.wiring.texture_step``), in place of the step's mip
lookup of the model's textures; on the simulator and trainium the lookup's kernel runs on tiles of pixels, with the
textures in on-chip memory of every partition:

atlas        material_atlas: per-material bindings into a packed multi-level atlas.
anisotropic  texture_anisotropic: atlas rectangles filtered along the footprint of given UV derivatives.
triplanar    texture_triplanar: three world-axis projections of the surface the frame shows.
sequence     texture_sequence: frames of a texture sequence at the time of the step.
tile_set     texture_tile_set: sparse UV tiles with their own mip chains, a fixed filter footprint.

Inside the step, with lighting or texture, on every device: ``Options.clip`` (per-camera near and
far) makes the raster pass of the lit and textured frame and the shadow step's frame render through
raster_clip instead of raster (on the simulator and trainium the raster_clip kernel; trainium refuses clip next to
shadows, whose frame only the shadow step's host form clips). ``camera.render()`` and
``sim.query('batch_camera')`` ignore clip on every device.

Inside the lighting step, with lighting, on every device: ``Options.samples`` (an n-by-n grid or given positions
inside each pixel) renders and lights the frame once per sample position and render_msaa_resolve averages the samples
into the published ``raster_rgb`` (see ``neuron_sim.render.wiring.render_msaa_resolve``; on the simulator and trainium
its kernel).

Queries, ``sim.query(name, **arguments)``, on the current state without stepping:

batch_camera  renders every camera of every environment from the current poses (the four raster images;
              ``raster_geomid`` holds MJCF geom ids, also with contact ``Options(nonconvex=...)``).
camera_lens   pinhole and fisheye lenses: world ``points`` to pixels, or ``pixels`` to world rays.
pathtrace     path traced images of every camera, the outputs ``PathTrace.outputs`` names: by default linear
              (float32) and sRGB (uint8) ``(nenv, ncam, height, width, 3)``, also albedo, normal, depth,
              segmentation and denoised images; settings from ``settings=``, else ``Options.pathtrace``, else
              ``PathTrace()``, with keyword arguments replacing single ``PathTrace`` fields (``env_ids=`` selects
              environments, ``history=`` continues temporal denoising, ``latest=True`` returns the frame the step
              loop made last). On reference every stage is its NumPy reference on the host; on simulator and
              trainium every stage is its NKI kernel, with ray compaction and sRGB encoding on the host between
              kernels, or with the path state kept on the device (``PathTrace(resident=True)``).
              Only model lights, ``PathTrace.lights``, emissive geoms, ``PathTrace.environment`` and
              ``PathTrace.background`` light the scene (no headlight, no ambient light; the default background is
              black): see ``PathTrace``.
render_pick   nearest geom and world point at ``queries`` pixels of the published depth and geom ids
              (needs ``Options(lighting=True)``, or texture with those images; without them every pick is
              invalid). The ids are MJCF geom ids, also with contact ``Options(nonconvex=...)``.

Tools, ``sim.tool(name, **arguments)``, host work for a receiver or an external renderer (history-carrying
tools return their history; pass it back as ``previous=`` on the next call):

render_pose, render_world_pose         body, geom and camera world poses with names; render_world_pose gathers
                                       selected ones on the device (simulator kernel; cpu raises
                                       ``DeviceUnavailable``).
render_pose_sample                     body poses at a display time between two pose commits.
render_shutter_samples                 body poses across each camera's shutter interval.
render_motion                          two-frame screen motion of the bodies (``world_to_clip``, ``local_points``).
pose_publish_shard_layout              routes of the attached pose export across environment shards (``groups``;
                                       needs ``Options(poses=...)``).
render_instances                       instance transforms from body poses and a static instance table.
render_visibility                      per-camera frustum culling of instance boxes (``local_aabb``).
render_draw_batches                    indexed draw batches of the visible instances.
render_instance_lod                    screen-size detail levels with hysteresis.
render_occlusion_hierarchy             hierarchical depth culling against the published depth images (needs
                                       ``Options(lighting=True)``, or texture with those images).
render_light_links                     camera and light layer linking of instances.
instance_light_budget                  budgeted lights per instance with hysteresis.
render_instance_delta                  added, removed, moved and rebound instances between two frames.
render_basis_exchange                  instances, view and velocities in another unit and axis basis.
external_camera_packet                 view and projection matrices of the cameras.
render_lens_distortion                 Brown-Conrady sampling maps and ideal rays of the cameras (``coefficients``).
render_skinning                        linear blend skinning of a bind mesh from body poses.
render_deformed_mesh                   per-environment world vertices, normals and bounds of a deforming mesh
                                       placed on the bodies (render_instances); its vertices given, or blended
                                       per environment from a bind mesh by render_morph_targets (``morph``).
deformed_surface_export                triangle list with smooth normals and tangent frames (mesh_tangent_frame)
                                       of a bind mesh skinned to the bodies (render_skinning).
render_extension_shard_layout          element addresses of the render images and tables across cores (``shards``).
texture_page_requests                  ranked requests of missing texture pages per environment.
texture_pyramid                        area-filtered mip chains of the model's RGB textures or of a given atlas.
"""

import copy
import numbers
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from types import MappingProxyType, SimpleNamespace

import numpy as np

from neuron_sim.contact.wiring.nonconvex_mesh import decomposed, source_geoms
from neuron_sim.errors import InvalidTypeError, OptionsError
from neuron_sim.render.export import render_pose, step_pose_export
from neuron_sim.render.export.render_pose_export import static as exchange
from neuron_sim.render.lighting import step_lighting, step_shadow
from neuron_sim.render.pathtrace.pathtrace_frames.host import Frames
from neuron_sim.render.pathtrace.pathtrace_scene import host as pathtrace_scene
from neuron_sim.render.pathtrace.pathtrace_scene.static import (
    Denoise, PathEnvironment, PathImage, PathLight, PathMaterial, PathTrace,
)
from neuron_sim.render.texture import step_texture
from neuron_sim.render.wiring import area_lighting as wiring_area_lighting
from neuron_sim.render.wiring import auto_exposure as wiring_auto_exposure
from neuron_sim.render.wiring import batch_camera as wiring_batch_camera
from neuron_sim.render.wiring import camera_distortion as wiring_camera_distortion
from neuron_sim.render.wiring import camera_lens as wiring_camera_lens
from neuron_sim.render.wiring import capacity as wiring_capacity
from neuron_sim.render.wiring import deformed_surface_export as wiring_deformed_surface_export
from neuron_sim.render.wiring import depth_fog as wiring_depth_fog
from neuron_sim.render.wiring import display_transform as wiring_display_transform
from neuron_sim.render.wiring import environment_diffuse as wiring_environment_diffuse
from neuron_sim.render.wiring import environment_light as wiring_environment_light
from neuron_sim.render.wiring import external_camera_packet as wiring_external_camera_packet
from neuron_sim.render.wiring import frame as wiring_frame
from neuron_sim.render.wiring import instance_light_budget as wiring_instance_light_budget
from neuron_sim.render.wiring import light_probe_grid as wiring_light_probe_grid
from neuron_sim.render.wiring import light_step as wiring_light_step
from neuron_sim.render.wiring import pathtrace as wiring_pathtrace
from neuron_sim.render.wiring import pose_publish_shard_layout as wiring_pose_publish_shard_layout
from neuron_sim.render.wiring import projector_light as wiring_projector_light
from neuron_sim.render.wiring import raster_clip as wiring_raster_clip
from neuron_sim.render.wiring import reflection_probe as wiring_reflection_probe
from neuron_sim.render.wiring import render_basis_exchange as wiring_render_basis_exchange
from neuron_sim.render.wiring import render_deformed_mesh as wiring_render_deformed_mesh
from neuron_sim.render.wiring import render_draw_batches as wiring_render_draw_batches
from neuron_sim.render.wiring import render_env_specular as wiring_render_env_specular
from neuron_sim.render.wiring import render_extension_shard_layout as wiring_render_extension_shard_layout
from neuron_sim.render.wiring import render_instance_delta as wiring_render_instance_delta
from neuron_sim.render.wiring import render_instance_lod as wiring_render_instance_lod
from neuron_sim.render.wiring import render_instances as wiring_render_instances
from neuron_sim.render.wiring import render_lens_distortion as wiring_render_lens_distortion
from neuron_sim.render.wiring import render_light_links as wiring_render_light_links
from neuron_sim.render.wiring import render_motion as wiring_render_motion
from neuron_sim.render.wiring import render_msaa_resolve as wiring_render_msaa_resolve
from neuron_sim.render.wiring import render_occlusion_hierarchy as wiring_render_occlusion_hierarchy
from neuron_sim.render.wiring import render_pick as wiring_render_pick
from neuron_sim.render.wiring import render_pose as wiring_render_pose
from neuron_sim.render.wiring import render_pose_sample as wiring_render_pose_sample
from neuron_sim.render.wiring import render_shutter_samples as wiring_render_shutter_samples
from neuron_sim.render.wiring import render_skinning as wiring_render_skinning
from neuron_sim.render.wiring import render_visibility as wiring_render_visibility
from neuron_sim.render.wiring import render_world_pose as wiring_render_world_pose
from neuron_sim.render.wiring import screen_occlusion as wiring_screen_occlusion
from neuron_sim.render.wiring import shadow_maps as wiring_shadow_maps
from neuron_sim.render.wiring import statics as wiring_statics
from neuron_sim.render.wiring import temporal_resolve as wiring_temporal_resolve
from neuron_sim.render.wiring import texture_page_requests as wiring_texture_page_requests
from neuron_sim.render.wiring import texture_pyramid as wiring_texture_pyramid
from neuron_sim.render.wiring import texture_step as wiring_texture_step
from neuron_sim.runtime import attach, launcher, plan, step_extension
from neuron_sim.runtime.attach import Attachment, Stage
from neuron_sim.runtime.layout import FieldSpec, field_shapes
from neuron_sim.runtime.render_chain import UV, RenderChain

__all__ = ['CALL_ARGUMENTS', 'CALL_DEVICE', 'CALL_STATE', 'OPERATORS', 'TERM_STATE', 'TERM_SWITCH', 'Denoise',
           'Options', 'PathEnvironment', 'PathImage', 'PathLight', 'PathMaterial', 'PathTrace', 'Solver',
           'export_pose']


def _frame(**reads):
    """Reads of a term on the frame: the published images, the render frame, the model statics, the device."""
    return {'raster_rgb': 'data.raster_rgb', 'raster_depth': 'data.raster_depth',
            'raster_geomid': 'data.raster_geomid', 'render_rgb': 'state.render_rgb',
            'render_depth': 'state.render_depth', 'render_geomid': 'state.render_geomid', 'stat': 'model.stat',
            'device': 'device', **reads}


_FRAME_WRITES = {'rgb': 'state.render_rgb', 'depth': 'state.render_depth', 'geomid': 'state.render_geomid'}
# Fields of the render state that hold model geom ids: convex piece ids on a model with decomposed meshes, which
# Solver.read reports as MJCF geom ids (Solver._read_stored keeps them as stored).
_GEOM_ID_FIELDS = ('render_geomid', 'render_history_geomid', 'shadow_geomid', 'shadow_ray_geomid')


# reads of a term that adds light to the frame on the surface the step published
_LIGHT = _frame(raster_normal='data.raster_normal', sim='sim', cam_xpos='data.cam_xpos', cam_xmat='data.cam_xmat')

# reads of the path tracer: the query and the step-loop term render from the same poses
_PATHTRACE = {'sim': 'sim', 'device': 'device', 'geom_xpos': 'data.geom_xpos', 'geom_xmat': 'data.geom_xmat',
              'cam_xpos': 'data.cam_xpos', 'cam_xmat': 'data.cam_xmat', 'light_xpos': 'data.light_xpos',
              'light_xdir': 'data.light_xdir'}

OPERATORS = {
    'lighting_diffuse':
        Stage('standalone', reason='it takes position, normal, valid and material_diffuse, and the light arrays '
                                   'as keywords light_xpos, light_xdir, light_type, light_active and '
                                   'light_diffuse; the step lights pixels with material_lighting, which shares '
                                   'its NKI helpers'),
    'material_lighting': Stage('step'),
    'pose_export_resident': Stage('step', option='poses'),
    'raster': Stage('step'),
    'raster_setup': Stage('step'),
    'ray': Stage('step'),
    'render_light_resident': Stage('step', option='lighting', value=True),
    'render_light_step': Stage('step', option='lighting', value=True),
    'render_mesh': Stage('step'),
    'render_pose_export': Stage('step', option='poses'),
    'render_shadow_step': Stage('step', option='shadows', value=True),
    'render_texture_resident':
        Stage('step', option='materials',
              reason='with texture alone, on trainium: Options(texture=..., materials=...)'),
    'render_texture_step': Stage('step', option='texture'),
    'shadow_resident': Stage('step', option='shadows', value=True),
    'shadow_visibility': Stage('step', option='shadows', value=True),
    'step_lighting': Stage('step', option='lighting', value=True),
    'step_pose_export': Stage('step', option='poses'),
    'step_shadow': Stage('step', option='shadows', value=True),
    'step_texture': Stage('step', option='texture'),
    'texture_mip_sample': Stage('step', option='texture'),
    'texture_sample': Stage('step', option='texture'),
    'area_lighting':
        Stage('after', reads=_LIGHT, writes=_FRAME_WRITES,
              constants=('light_xpos', 'light_u', 'light_v', 'light_diffuse', 'light_specular', 'pattern'),
              entry=wiring_area_lighting.run),
    'auto_exposure':
        Stage('after', reads=_frame(exposure='state.render_exposure', exposure_time='state.render_exposure_time',
                                    time='data.time', opt='model.opt'),
              writes={'exposure': 'state.render_exposure', 'time': 'state.render_exposure_time'},
              constants=('low', 'high', 'min_exposure', 'max_exposure', 'tau_bright', 'tau_dark'),
              entry=wiring_auto_exposure.run),
    'batch_camera':
        Stage('query', reads={'sim': 'sim', 'device': 'device'}, entry=wiring_batch_camera.run),
    'camera_distortion':
        Stage('after', reads=_frame(cam_fovy='model.cam_fovy'), writes=_FRAME_WRITES, constants=('coefficients',),
              entry=wiring_camera_distortion.run),
    'camera_lens':
        Stage('query', reads={'sim': 'sim', 'cam_xpos': 'data.cam_xpos', 'cam_xmat': 'data.cam_xmat',
                              'device': 'device'}, entry=wiring_camera_lens.run),
    'cascade_shadow': Stage('step', option='shadow_map', value='cascade'),
    'deformed_surface_export':
        Stage('tool', reads={'sim': 'sim', 'device': 'device', 'xpos': 'data.xpos', 'xmat': 'data.xmat'},
              constants=('bodyid', 'inverse_bind', 'position', 'normal', 'jointid', 'weight', 'tri',
                         'smoothing_group', 'uv', 'seam'),
              entry=wiring_deformed_surface_export.run),
    'depth_fog':
        Stage('after', reads=_frame(sim='sim', cam_xpos='data.cam_xpos', cam_xmat='data.cam_xmat'),
              writes=_FRAME_WRITES,
              constants=('density', 'fog_rgb', 'background_rgb', 'far', 'falloff', 'height'),
              entry=wiring_depth_fog.run),
    'display_transform':
        Stage('after', reads=_frame(exposure='state.render_exposure'), writes={'': 'state.render_display'},
              entry=wiring_display_transform.run),
    'environment_diffuse':
        Stage('after', reads=_LIGHT, writes=_FRAME_WRITES,
              constants=('cubemap', 'face_valid', 'env_xmat'),
              entry=wiring_environment_diffuse.run),
    'environment_light':
        Stage('after', reads=_LIGHT, writes=_FRAME_WRITES,
              constants=('levels', 'env_xmat', 'roughness'),
              entry=wiring_environment_light.run),
    'environment_lighting':
        Stage('standalone', reason='the kernel form of the environment_light term, which the term launches on '
                                   'simulator and trainium; by name: ns.ops.run("environment_lighting", normal, '
                                   'view, valid, base_rgb, mat_specular, roughness, env_xmat, levels, device="simulator") with '
                                   'float32 fields; it returns a dict with the keys diffuse, specular, rgb and hit '
                                   '(the environment_light reference returns them as a tuple)'),
    'external_camera_packet':
        Stage('tool', reads={'cam_xpos': 'data.cam_xpos', 'cam_xmat': 'data.cam_xmat', 'cam_fovy': 'model.cam_fovy',
                             'cam_resolution': 'model.cam_resolution', 'cam_projection': 'model.cam_projection',
                             'device': 'device'}, constants=('near', 'far'), entry=wiring_external_camera_packet.run),
    'instance_light_budget':
        Stage('tool', reads={'light_xpos': 'data.light_xpos', 'light_xdir': 'data.light_xdir',
                             'light_type': 'model.light_type', 'light_cutoff': 'model.light_cutoff',
                             'model_light_active': 'model.light_active', 'model_light_range': 'model.light_range',
                             'model_light_intensity': 'model.light_intensity', 'device': 'device'},
              constants=('world_aabb', 'budget', 'instance_id'), entry=wiring_instance_light_budget.run),
    'light_probe_grid':
        Stage('after', reads=_LIGHT, writes=_FRAME_WRITES,
              constants=('origin', 'spacing', 'coeff', 'probe_valid', 'occlusion'),
              entry=wiring_light_probe_grid.run),
    'light_profile':
        Stage('step', option='light_profiles',
              reason='with lighting: Options(lighting=True, light_profiles=...), on every device'),
    'material_atlas': Stage('step', option='texture_lookup', value='atlas'),
    'material_layer_blend':
        Stage('step', option='layers',
              reason='with lighting: Options(lighting=True, layers=...), on every device'),
    'mesh_tangent_frame':
        Stage('standalone', reason='per-corner tangent frames: deformed_surface_export (sim.tool, on a bind mesh '
                                   'skinned to the bodies) calls it; no step or call of its own'),
    'normal_texture_frame':
        Stage('step', option='decals',
              reason='the normal maps of the decals, with lighting: Options(lighting=True, decals=...), on every '
                     'device'),
    'pathtrace': Stage('query', reads=_PATHTRACE, entry=wiring_pathtrace.run),
    'pathtrace_frames':
        Stage('after', reads={'sim': 'sim', 'device': 'device'}, entry=wiring_pathtrace.frame,
              reason='appended by Options(pathtrace=ns.render.PathTrace(every=N)) with N >= 1; naming it in terms '
                     'without that is refused'),
    'point_shadow': Stage('step', option='shadow_map', value='point'),
    'pose_publish_shard_layout':
        Stage('tool', reads={'sim': 'sim', 'time': 'data.time'}, entry=wiring_pose_publish_shard_layout.run),
    'projector_light':
        Stage('after', reads={**_LIGHT, 'geom_xpos': 'data.geom_xpos', 'geom_xmat': 'data.geom_xmat'},
              writes=_FRAME_WRITES,
              constants=('light_xpos', 'light_xmat', 'light_projection', 'near', 'far', 'light_diffuse',
                         'light_specular', 'texture'),
              entry=wiring_projector_light.run),
    'raster_camera_bindings':
        Stage('standalone', reason='raster port and per-camera pixel-interval tables of a resident raster '
                                   'workspace; not composed into a step. build needs the nki package (the '
                                   'simulator toolchain): it builds the raster_setup and raster kernels and '
                                   'traces their ports with the NKI compiler frontend'),
    'raster_clip':
        Stage('step', option='clip',
              reason='with lighting or texture: Options(lighting=True, clip=...). The step renders through it on '
                     'the host on cpu (its reference), simulator and trainium (its kernel); trainium refuses clip '
                     'next to shadows. The kernel '
                     'is called directly: kernel = ns.ops.build("raster_clip", model, intervals), then kernel.simulate(data) '
                     'on a float32 engine batch, inside neuron_sim.runtime.executor.using("trainium") to launch on '
                     'the chip'),
    'ray_batch_bindings':
        Stage('standalone', reason='routing of dense ray batches to launch ports; not composed into a step'),
    'ray_launch_extent':
        Stage('standalone', reason='environment and ray bounds of one resident ray launch; not composed into a '
                                   'step'),
    'reflection_probe':
        Stage('after', reads=_LIGHT, writes=_FRAME_WRITES,
              constants=('probe_xpos', 'probe_xmat', 'size', 'capture', 'blend', 'cubemaps', 'fallback'),
              entry=wiring_reflection_probe.run),
    'render_basis_exchange':
        Stage('tool', reads={'cam_xpos': 'data.cam_xpos', 'cam_xmat': 'data.cam_xmat', 'cam_fovy': 'model.cam_fovy',
                             'cam_resolution': 'model.cam_resolution', 'cam_projection': 'model.cam_projection',
                             'device': 'device'},
              constants=('instances', 'linear_velocity', 'angular_velocity', 'basis', 'length_scale'),
              entry=wiring_render_basis_exchange.run),
    'render_deformed_mesh':
        Stage('tool', reads={'xpos': 'data.xpos', 'xmat': 'data.xmat', 'sim': 'sim', 'device': 'device'},
              constants=('tri', 'bodyid', 'local_pos', 'local_mat', 'scale'),
              entry=wiring_render_deformed_mesh.run),
    'render_draw_batches':
        Stage('tool', reads={'device': 'device'},
              constants=('visibility', 'mesh_id', 'material_id', 'draw_class', 'mesh_range'),
              entry=wiring_render_draw_batches.run),
    'render_env_specular':
        Stage('after', reads=_LIGHT, writes=_FRAME_WRITES,
              constants=('levels', 'roughness', 'metallic'),
              entry=wiring_render_env_specular.run),
    'render_extension_shard_layout':
        Stage('tool', reads={'sim': 'sim'}, entry=wiring_render_extension_shard_layout.run),
    'render_instance_delta':
        Stage('tool', reads={'device': 'device'}, constants=('current', 'previous'),
              entry=wiring_render_instance_delta.run),
    'render_instance_lod':
        Stage('tool', reads={'cam_xpos': 'data.cam_xpos', 'cam_xmat': 'data.cam_xmat', 'cam_fovy': 'model.cam_fovy',
                             'cam_resolution': 'model.cam_resolution', 'cam_projection': 'model.cam_projection',
                             'device': 'device'}, constants=('world_aabb', 'visible', 'instance_id', 'thresholds'),
              entry=wiring_render_instance_lod.run),
    'render_instances':
        Stage('tool', reads={'xpos': 'data.xpos', 'xmat': 'data.xmat', 'sim': 'sim', 'device': 'device'},
              constants=('bodyid', 'local_pos', 'local_mat', 'scale', 'instance_id'),
              entry=wiring_render_instances.run),
    'render_lens_distortion':
        Stage('tool', reads={'sim': 'sim', 'device': 'device'}, entry=wiring_render_lens_distortion.run),
    'render_light_links':
        Stage('tool', reads={'ncam': 'model.ncam', 'nlight': 'model.nlight', 'model_light_active': 'model.light_active',
                             'device': 'device'}, constants=('instance_id',), entry=wiring_render_light_links.run),
    'render_morph_targets':
        Stage('standalone', reason='blend shapes of a bind mesh: render_deformed_mesh (sim.tool, morph=...) calls '
                                   'it for the vertices of each environment; no step or call of its own'),
    'render_motion':
        Stage('tool', reads={'xpos': 'data.xpos', 'xmat': 'data.xmat', 'device': 'device'},
              entry=wiring_render_motion.run),
    'render_msaa_resolve':
        Stage('step', option='samples',
              reason='with lighting and more than one sample: Options(lighting=True, samples=n) with n > 1, or '
                     '(S, 2) positions, on every device'),
    'render_occlusion_hierarchy':
        Stage('tool', reads={'raster_depth': 'data.raster_depth', 'raster_geomid': 'data.raster_geomid',
                             'cam_xpos': 'data.cam_xpos', 'cam_xmat': 'data.cam_xmat', 'cam_fovy': 'model.cam_fovy',
                             'cam_resolution': 'model.cam_resolution', 'cam_projection': 'model.cam_projection',
                             'device': 'device'}, constants=('world_aabb', 'visible', 'instance_id'),
              entry=wiring_render_occlusion_hierarchy.run),
    'render_pick':
        Stage('query', reads={'sim': 'sim', 'depth': 'data.raster_depth', 'geomid': 'data.raster_geomid',
                              'cam_xpos': 'data.cam_xpos', 'cam_xmat': 'data.cam_xmat', 'cam_fovy': 'model.cam_fovy',
                              'device': 'device'},
              entry=wiring_render_pick.run),
    'render_pose':
        Stage('tool', reads={'sim': 'sim', 'xpos': 'data.xpos', 'xmat': 'data.xmat', 'geom_xpos': 'data.geom_xpos',
                             'geom_xmat': 'data.geom_xmat', 'cam_xpos': 'data.cam_xpos', 'cam_xmat': 'data.cam_xmat'},
              entry=wiring_render_pose.run),
    'render_pose_sample':
        Stage('tool', reads={'time': 'data.time', 'xpos': 'data.xpos', 'xquat': 'data.xquat', 'device': 'device'},
              entry=wiring_render_pose_sample.run),
    'render_resident_batches':
        Stage('standalone', reason='routes of ray and raster batches to resident launches; not composed into a '
                                   'step'),
    'render_shutter_samples':
        Stage('tool', reads={'time': 'data.time', 'xpos': 'data.xpos', 'xquat': 'data.xquat', 'device': 'device'},
              entry=wiring_render_shutter_samples.run),
    'render_skinning':
        Stage('tool', reads={'sim': 'sim', 'device': 'device', 'xpos': 'data.xpos', 'xmat': 'data.xmat'},
              entry=wiring_render_skinning.run),
    'render_visibility':
        Stage('tool', reads={'cam_xpos': 'data.cam_xpos', 'cam_xmat': 'data.cam_xmat', 'cam_fovy': 'model.cam_fovy',
                             'cam_resolution': 'model.cam_resolution', 'cam_projection': 'model.cam_projection',
                             'device': 'device'}, constants=('local_aabb',), entry=wiring_render_visibility.run),
    'render_world_pose':
        Stage('tool', reads={'sim': 'sim', 'device': 'device', 'xpos': 'data.xpos', 'xmat': 'data.xmat',
                             'geom_xpos': 'data.geom_xpos', 'geom_xmat': 'data.geom_xmat', 'cam_xpos': 'data.cam_xpos',
                             'cam_xmat': 'data.cam_xmat'}, entry=wiring_render_world_pose.run),
    'screen_occlusion':
        Stage('after', reads={'raster_depth': 'data.raster_depth', 'raster_normal': 'data.raster_normal',
                              'cam_fovy': 'model.cam_fovy', 'cam_xmat': 'data.cam_xmat', 'device': 'device'},
              writes={'': 'state.render_occlusion'}, constants=('radius', 'bias'),
              entry=wiring_screen_occlusion.run),
    'shadow_camera_union':
        Stage('step', option='cascade',
              reason="only with the fit 'union': Options(shadows=True, shadow_map='cascade', "
                     "cascade={'splits': ..., 'fit': 'union'}), on cpu and simulator"),
    'shadow_depth_pass':
        Stage('step', option='shadow_map',
              reason="renders the maps of every shadow map, with shadows: Options(shadows=True, "
                     "shadow_map='filter'), 'soft', 'point', or 'cascade' with cascade=...; also the maps of "
                     "spotlight='shadow_map'; on cpu and simulator"),
    'shadow_filter': Stage('step', option='shadow_map', value='filter'),
    'shadow_receiver':
        Stage('step', option='shadow_bias',
              reason="only with a nonzero normal offset or slope scale: Options(shadows=True, shadow_map='filter', "
                     "shadow_bias=(constant, normal_offset, slope_scale)); a bias of the constant alone compares "
                     "through shadow_filter; on cpu and simulator"),
    'shadow_stable_cascades':
        Stage('step', option='cascade',
              reason="only with the fit 'stable': Options(shadows=True, shadow_map='cascade', "
                     "cascade={'splits': ..., 'fit': 'stable'}), on cpu and simulator"),
    'soft_shadow': Stage('step', option='shadow_map', value='soft'),
    'spotlight_shading': Stage('step', option='spotlight', value='shadow_map'),
    'surface_decal':
        Stage('step', option='decals',
              reason='with lighting: Options(lighting=True, decals=...), on every device'),
    'temporal_resolve':
        Stage('after', reads=_frame(history_rgb='state.render_history_rgb', history_depth='state.render_history_depth',
                                    history_geomid='state.render_history_geomid',
                                    history_time='state.render_history_time',
                                    previous_geom_xpos='state.render_previous_geom_xpos',
                                    previous_geom_xmat='state.render_previous_geom_xmat',
                                    previous_cam_xpos='state.render_previous_cam_xpos',
                                    previous_cam_xmat='state.render_previous_cam_xmat', geom_xpos='data.geom_xpos',
                                    geom_xmat='data.geom_xmat', cam_xpos='data.cam_xpos', cam_xmat='data.cam_xmat',
                                    time='data.time', sim='sim'),
              writes={**_FRAME_WRITES, 'history_rgb': 'state.render_history_rgb',
                      'history_depth': 'state.render_history_depth', 'history_geomid': 'state.render_history_geomid',
                      'history_time': 'state.render_history_time',
                      'previous_geom_xpos': 'state.render_previous_geom_xpos',
                      'previous_geom_xmat': 'state.render_previous_geom_xmat',
                      'previous_cam_xpos': 'state.render_previous_cam_xpos',
                      'previous_cam_xmat': 'state.render_previous_cam_xmat'},
              constants=('depth_tolerance', 'history_weight'), entry=wiring_temporal_resolve.run),
    'texture_anisotropic': Stage('step', option='texture_lookup', value='anisotropic'),
    'texture_page_requests':
        Stage('tool', reads={'sim': 'sim', 'device': 'device'}, entry=wiring_texture_page_requests.run),
    'texture_pyramid':
        Stage('tool', reads={'sim': 'sim', 'device': 'device'}, entry=wiring_texture_pyramid.run),
    'texture_sequence': Stage('step', option='texture_lookup', value='sequence'),
    'texture_tile_set': Stage('step', option='texture_lookup', value='tile_set'),
    'texture_triplanar': Stage('step', option='texture_lookup', value='triplanar'),
    'two_sided_material':
        Stage('step', option='two_sided',
              reason='with lighting: Options(lighting=True, two_sided=...), on every device'),
}

# Terms an Options field appends by itself: operator -> (Options field, value source). The catalogue shows that
# field, never terms=[...], because naming the term in terms without the field is refused. Nothing reads it at
# run time.
TERM_SWITCH = {'pathtrace_frames': ('pathtrace', 'ns.render.PathTrace(every=N)')}

# Step operators: the other Options fields the option that selects them needs, which Options.__post_init__
# refuses without (shadow maps need shadows, the lighting-step inserts lighting, the texture lookups texture and
# their tables). The catalogue shows them next to the option, and ``Solver.STEP_FIELDS`` adds them to the refusal of
# such a row named in ``terms``, so the Options call it prints is accepted.
TERM_STATE = {
    'cascade_shadow': ('shadows', 'cascade'),
    'point_shadow': ('shadows',),
    'shadow_filter': ('shadows',),
    'soft_shadow': ('shadows',),
    'shadow_depth_pass': ('shadows',),
    'shadow_camera_union': ('shadows', 'shadow_map'),
    'shadow_stable_cascades': ('shadows', 'shadow_map'),
    'shadow_receiver': ('shadows', 'shadow_map'),
    'spotlight_shading': ('lighting',),
    'light_profile': ('lighting',),
    'material_layer_blend': ('lighting',),
    'surface_decal': ('lighting',),
    'normal_texture_frame': ('lighting',),
    'two_sided_material': ('lighting',),
    'render_msaa_resolve': ('lighting',),
    'raster_clip': ('lighting',),
    'material_atlas': ('texture', 'texture_tables'),
    'texture_anisotropic': ('texture', 'texture_tables'),
    'texture_sequence': ('texture', 'texture_tables'),
    'texture_tile_set': ('texture', 'texture_tables'),
    'texture_triplanar': ('texture',),
    'render_texture_resident': ('texture',),
}

# Queries and tools: keywords with a default of None that the call still needs one form of (the wiring refuses
# the call without them). The catalogue shows them after the keywords that have no default. Each names one
# working form: camera_lens takes points or pixels; render_visibility instances, or transform and instance_id;
# the culling tools near and far, or clip (view for render_basis_exchange); render_deformed_mesh local, or
# morph. Nothing reads it at run time.
CALL_ARGUMENTS = {
    'camera_lens': ('points',),
    'render_visibility': ('instances', 'near', 'far'),
    'render_occlusion_hierarchy': ('near', 'far'),
    'render_instance_lod': ('near', 'far'),
    'render_basis_exchange': ('near', 'far'),
    'render_deformed_mesh': ('local',),
}

# Queries and tools: the Options fields the call needs attached. render_pick and render_occlusion_hierarchy read
# the published depth and geom ids (lighting, or texture with those images in outputs); pose_publish_shard_layout
# partitions the attached pose export and raises ValueError without it. The catalogue shows the field before the
# call. Nothing reads it at run time.
CALL_STATE = {
    'pose_publish_shard_layout': ('poses',),
    'render_pick': ('lighting',),
    'render_occlusion_hierarchy': ('lighting',),
}

# Queries and tools that need a kernel device: the device to show the call on. render_world_pose has no NumPy
# reference and raises DeviceUnavailable on cpu. The catalogue shows the device with the call. Nothing reads it
# at run time.
CALL_DEVICE = {'render_world_pose': 'simulator'}

_COMBINATIONS = frozenset(map(frozenset, (
    (), ('lighting',), ('texture',), ('shadows',), ('poses',),
    ('poses', 'lighting'), ('poses', 'shadows'), ('texture', 'shadows'), ('poses', 'lighting', 'texture', 'shadows'),
)))
_INPUTS = ('raster_uv', 'geom_matid')
_POSES = {'pose_generation': 'generation', 'pose_frame': 'frame', 'pose_updated': 'updated',
          'pose_render_time': 'time', 'pose_render_xpos': 'xpos', 'pose_render_xmat': 'xmat'}


def _check_matid(values, nmat, name, error=ValueError):
    """Refuse integer material ids outside [-1, nmat): the texture step would draw those geoms black.

    The dtype and shape are checked where the values are stored; only integer arrays are range checked here.
    ``error`` is the exception raised: ``OptionsError`` for ``Options.materials``.
    """
    array = np.asarray(values)
    if array.dtype.kind not in 'iu' or not array.size:
        return
    bad = np.unique(array[(array < -1) | (array >= nmat)])
    if bad.size:
        raise error(f'{name} holds material ids in [-1, nmat={int(nmat)}) (-1 is no material); '
                    f'got {bad[:8].tolist()}')


def _check_real(field, value):
    """Refuse an ``Options`` field that is not a real number (bools included) before its range check."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise InvalidTypeError(f'render Options.{field}: {field} must be a real number, got {type(value).__name__}')


def _check_cascade_type(value):
    """Refuse an ``Options.cascade`` that is neither a mapping nor a sequence of splits."""
    if isinstance(value, Mapping):
        return
    if isinstance(value, np.ndarray):
        ok = value.ndim == 1
    else:
        ok = isinstance(value, Sequence) and not isinstance(value, (str, bytes))
    if not ok:
        raise InvalidTypeError('render Options.cascade: cascade must be a mapping or a sequence of splits, '
                               f'got {type(value).__name__}')


class _FramesTerm(str):
    """The term name pathtrace_frames as ``Options`` appends it for ``PathTrace(every=N)``; equal to the plain name."""

    __slots__ = ()


@dataclass(frozen=True)
class Options:
    """What the render topic publishes on each step.

    lighting   publish depth, geom ids, world normals and lit RGB.
    shadows    publish hard shadows after integration (``shadow_*`` fields).
    texture    normalized UV per pixel, ``(nenv, ncam, height, width, 2)``: publish textured RGB.
    materials  int32 ``(nenv, ngeom)`` material ids with ``texture``, each in [-1, nmat) (-1 no material),
               checked at attach and by ``Solver.write(geom_matid=...)``; trainium only.
    poses      ``True`` for every object, or ``(kind, model_id)`` pairs in publication order.
               Next to per-environment body records (``ns.randomize.Options`` with body ranges,
               ``ns.rigid.Options(body_override=...)``), ``shadows`` and ``poses`` pose the cameras and lights
               that track a centre of mass (TRACKCOM, TARGETBODYCOM) from those records, as the step does.
    outputs    with ``texture`` and without ``lighting``: the raster images the textured chain publishes.
    terms      operators of the topic that run before or after every step or after a reset, by name or
               ``ops.Use(name, ...)``, in the order given: camera_distortion, depth_fog, temporal_resolve,
               auto_exposure, display_transform, screen_occlusion, and the light added to the frame:
               area_lighting, environment_diffuse, environment_light, light_probe_grid,
               reflection_probe, render_env_specular, projector_light (see the module docstring). Each
               term is named once (a light term takes arrays of lights). pathtrace_frames is added by
               ``pathtrace`` with ``every >= 1`` and refused when named without it; a copy whose
               ``pathtrace`` has no ``every`` (``dataclasses.replace``) drops the added term.
    exposure   initial linear camera gain ``render_exposure`` (every environment and camera), read by the
               auto_exposure and display_transform terms.
    shadow_map with shadows: 'ray' ray-traced visibility (the default); 'filter', 'soft', 'cascade' or
               'point' replaces the visibility of the lights the map covers (see the module docstring).
               ``shadow_visibility`` then holds, per light, whether any of its light reaches the pixel
               (map fraction > 0), ``shadow_rgb`` the shading with the filtered fraction.
    shadow_size side of every shadow depth map in texels (the cube face side with 'point'), at least 2;
               also the maps of ``spotlight='shadow_map'`` and of the projector_light term.
    shadow_bias (constant, normal_offset, slope_scale), nonnegative. constant: normalized map depth
               ('filter', 'soft', 'cascade', spot lights, projectors), world units ('point'). normal_offset
               (world units) and slope_scale go with 'filter' and compare through shadow_receiver.
    cascade    with 'cascade': the K+1 view distances of the cascade splits, near to far, or a mapping with
               ``splits``, ``fit`` ('frustum' fitted per camera slice, 'stable' world-anchored and texel-snapped,
               'union' one projection per level for all cameras of an environment) and ``overlap`` (view
               units blended across each inner split; not with 'stable').
    light_size with 'soft': light size in map texels.
    spotlight  with lighting: 'cone' the step's spot cone (the default); 'shadow_map' shades the active,
               shadow-casting spot lights with a cutoff below 89 degrees by spotlight_shading: the cutoff as a
               hard cone edge, percentage-closer shadows on a depth map of the scene, no distance attenuation.
    light_profiles with lighting: ``{light index: (H,W) profile}`` of point lights; light_profile's intensity
               toward each pixel scales the light (rows: polar angle from the light direction, columns:
               azimuth).
    layers     with lighting: per-geom material layers blended by material_layer_blend: ``rgb`` (G,L,3),
               ``shininess`` (G,L), ``valid`` (G,L), and ``weights`` (G,L) or ``weight_texture`` (H,W,3) for
               three layers sampled at ``raster_uv`` (needs texture).
    decals     with lighting: box decals composited by surface_decal: ``bodyid``, ``local_pos``,
               ``local_mat``, ``scale``, ``matid``, ``atlas``, ``layout``, ``bindings``, ``constants`` and
               optionally ``depth``, ``edge``, ``opacity``, ``object_mask``, ``order``, ``lod``, ``visible``
               (see ``neuron_sim.render.wiring.surface_decal``).
    two_sided  with lighting: two_sided_material shading with per-geom ``two_sided``, ``back_rgb``,
               ``back_specular``, ``back_shininess``, ``transmission``, ``back_transmission`` (all optional).
               Per-geom tables (layers, two_sided, decals ``object_mask``, texture_tables and per-geom
               term constants) take one entry per MJCF geom; with contact ``Options(nonconvex=...)`` every
               convex piece takes the entry of its geom (one entry per piece is accepted too).
    texture_lookup with texture: 'mip' the step's lookup of the model's textures (the default); 'atlas'
               material_atlas, 'anisotropic' texture_anisotropic, 'triplanar' texture_triplanar, 'sequence'
               texture_sequence or 'tile_set' texture_tile_set gives the colour that modulates each hit.
    texture_tables with a texture_lookup other than 'mip': the tables of that lookup (see
               ``neuron_sim.render.wiring.<operator>``); optional for 'triplanar'.
    clip       with lighting or texture: (ncam, 2) near and far axial distances per camera, in world units;
               the raster pass of the lit and textured frame and the shadow step's frame render through
               raster_clip; ``camera.render()`` and ``sim.query('batch_camera')`` ignore clip on every device.
    samples    with lighting: 1 one sample at the pixel centre (the default); n > 1 an n-by-n grid of sample
               positions per pixel, or (S, 2) positions (x, y) in [0, 1) inside the pixel from its top-left
               corner: the lighting step renders and lights the frame at each position and
               render_msaa_resolve averages them into ``raster_rgb`` (depth, ids and normals stay pixel-centre).
    pathtrace  None, or a ``PathTrace``: the settings ``sim.query('pathtrace')`` uses when the call gives no
               ``settings=`` (keyword arguments still replace single fields). The path tracing scene tables
               are built at attach, so a scene the path tracer cannot render (visible heightfield or SDF
               geoms, flex objects, no camera, cameras of different resolutions, more than MAX_LIGHTS
               lights) is refused there. With ``every=0`` (the default) it adds nothing to the step; with
               ``every=N >= 1`` the term pathtrace_frames is appended to ``terms`` and renders a frame after
               every N-th step (``sim.query('pathtrace', latest=True)``, ``Camera.render(mode='pathtrace')``).
               It combines with every other field.

    Fields combine in these sets only: each alone, lighting with poses, poses with shadows, texture
    with shadows, and all four together. ``materials`` goes with texture alone. The step operators
    of the topic are switched on by these fields and the terms by ``terms``. Without any field: the
    queries batch_camera, camera_lens and pathtrace run with ``sim.query``, and the render_* export tools,
    external_camera_packet, instance_light_budget, deformed_surface_export, texture_page_requests and
    texture_pyramid with ``sim.tool`` (see the module docstring), except these (``CALL_STATE``,
    ``CALL_DEVICE``): the query render_pick and the tool render_occlusion_hierarchy read the published depth
    and geom ids, so they need ``lighting=True`` (or ``texture`` with those images in ``outputs``); without
    it every pick and every pixel comes back invalid. The tool pose_publish_shard_layout needs ``poses``
    (without it the tool raises ``ValueError``). The tool render_world_pose is a kernel without a NumPy
    reference: it runs on simulator and raises ``DeviceUnavailable`` on cpu (use render_pose there).
    Shadow maps, the term projector_light (its maps and shading run as NumPy references on the host),
    spotlight='shadow_map' and clip next to shadows are not available on trainium. The term environment_light
    (on the host; on simulator and trainium it launches its kernel form environment_lighting) and light_profiles,
    layers, decals, two_sided, texture_lookup, clip and samples run on every device: on simulator and trainium
    the render passes that compute them (raster, render_light_step, render_texture_step) run their references on
    the host (``RenderChain.host``; on trainium between the resident passes, on a host copy of the resident
    batch), and with clip or the cascade fits 'stable' and 'union' the shadow step runs its host form (simulator
    only); inside them the operators of these selections launch their kernels on the Sim's device (raster_clip,
    render_msaa_resolve, the lighting inserts and the texture lookups, the per-pixel ones on tiles of pixels, and
    the fits shadow_stable_cascades and shadow_camera_union), while the shadow maps (shadow_depth_pass and the
    map lookups) stay NumPy references: their kernels hold whole maps, which overflow on-chip memory at the
    default ``shadow_size``.

    Poses publish frame zero at attach on every device, also next to other step extensions (another
    render field or another topic): the publication runs the pose export items only.
    """

    lighting: bool = False
    shadows: bool = False
    texture: np.ndarray | None = None
    materials: np.ndarray | None = None
    poses: object = False
    outputs: tuple | None = None
    terms: tuple = ()
    exposure: float = 1.0
    shadow_map: str = 'ray'
    shadow_size: int = 256
    shadow_bias: tuple = (0., 0., 0.)
    cascade: object = ()
    light_size: float = 0.
    spotlight: str = 'cone'
    light_profiles: Mapping | None = None
    layers: Mapping | None = None
    decals: Mapping | None = None
    two_sided: Mapping | None = None
    texture_lookup: str = 'mip'
    texture_tables: Mapping | None = None
    clip: np.ndarray | None = None
    samples: object = 1
    pathtrace: PathTrace | None = None

    topic = 'render'

    def __post_init__(self):
        attach.check_terms(self.topic, self.terms)             # one name or one ops.Use: refused, not split
        if self.materials is not None and self.texture is None:
            raise OptionsError('render Options.materials: materials needs texture')
        if self.outputs is not None and (self.texture is None or self.lighting):
            raise OptionsError('render Options.outputs: outputs selects the images of the textured chain without '
                               'lighting')
        selected = self._selected()
        if selected not in _COMBINATIONS:
            raise OptionsError(f'render Options.{sorted(selected)[0]}: {", ".join(sorted(selected))} were never '
                               'stepped together')
        if self.materials is not None and selected != {'texture'}:
            raise OptionsError('render Options.materials: materials goes with texture alone')
        names = wiring_statics.term_names(self.terms)
        repeated = sorted({name for name in names if names.count(name) > 1})
        if repeated:
            raise OptionsError(f'render Options.terms: the terms {", ".join(repeated)} are named more than once; each '
                               'term '
                               'runs once per step and a later copy would start again from the published images. '
                               'Give all lights to one term (each light term takes arrays of lights)')
        _check_real('exposure', self.exposure)
        if not (np.isfinite(self.exposure) and self.exposure >= 0):
            raise OptionsError('render Options.exposure: exposure is a finite nonnegative gain')
        if self.exposure != 1.0 and not {'auto_exposure', 'display_transform'}.intersection(names):
            raise OptionsError('render Options.exposure: exposure needs the auto_exposure or display_transform term')
        self._check_shadow_map()
        self._check_light_step()
        self._check_texture_step()
        if self.pathtrace is not None and not isinstance(self.pathtrace, PathTrace):
            raise OptionsError('render Options.pathtrace: pathtrace is a PathTrace')
        self._check_frames(names)

    def _check_frames(self, names):
        """Append the term pathtrace_frames when ``pathtrace.every >= 1``; refuse it when named without.

        The appended entry is a ``_FramesTerm``. A copy of these options with ``every < 1``
        (``dataclasses.replace(options, pathtrace=PathTrace())``) drops it; only a term the caller named is refused.
        """
        every = 0 if self.pathtrace is None else self.pathtrace.every
        if every >= 1:
            if 'pathtrace_frames' not in names:
                object.__setattr__(self, 'terms', (*self.terms, _FramesTerm('pathtrace_frames')))
            return
        if any(type(item) is _FramesTerm for item in self.terms):
            object.__setattr__(self, 'terms', tuple(item for item in self.terms if type(item) is not _FramesTerm))
            names = wiring_statics.term_names(self.terms)
        if 'pathtrace_frames' in names:
            raise OptionsError('render Options.terms: the term pathtrace_frames renders the frames of '
                               'Options.pathtrace; '
                               'give pathtrace=PathTrace(every=N) with N >= 1 instead of naming it')

    def _check_texture_step(self):
        lookups = ('mip', *wiring_texture_step.OPERATORS)
        if self.texture_lookup not in lookups:
            raise OptionsError("render Options.texture_lookup: texture_lookup is one of "
                               f"{', '.join(map(repr, lookups))}")
        if self.texture_lookup != 'mip' and self.texture is None:
            raise OptionsError(f'render Options.texture_lookup: texture_lookup={self.texture_lookup!r} needs texture')
        if self.texture_tables is not None:
            if not isinstance(self.texture_tables, Mapping):
                raise OptionsError('render Options.texture_tables: texture_tables is a mapping')
            if self.texture_lookup == 'mip':
                raise OptionsError("render Options.texture_tables: texture_tables go with a texture_lookup other than "
                                   "'mip'")
        elif self.texture_lookup not in ('mip', 'triplanar'):
            raise OptionsError(f'render Options.texture_lookup: texture_lookup={self.texture_lookup!r} needs '
                               'texture_tables')
        if self.clip is not None and not self.lighting and self.texture is None:
            raise OptionsError('render Options.clip: clip needs lighting or texture')
        if wiring_render_msaa_resolve.table(self.samples) is not None and not self.lighting:
            raise OptionsError('render Options.samples: samples needs lighting')

    def _check_light_step(self):
        if self.spotlight not in ('cone', 'shadow_map'):
            raise OptionsError("render Options.spotlight: spotlight is 'cone' or 'shadow_map'")
        for field in ('light_profiles', 'layers', 'decals', 'two_sided'):
            value = getattr(self, field)
            if value is not None and not isinstance(value, Mapping):
                raise OptionsError(f'render Options.{field}: {field} is a mapping')
        fields = wiring_light_step.requested(self)
        if fields and not self.lighting:
            raise OptionsError(f'render Options.lighting: {", ".join(fields)} need lighting')
        if self.layers is not None and 'weight_texture' in self.layers and self.texture is None:
            raise OptionsError('render Options.layers: the layers weight_texture is sampled at raster_uv; it needs '
                               'texture')

    def _check_shadow_map(self):
        kind = self.shadow_map
        if kind != 'ray' and kind not in wiring_shadow_maps.MAPS:
            raise OptionsError("render Options.shadow_map: shadow_map is 'ray' or one of "
                               f"{', '.join(wiring_shadow_maps.MAPS)}")
        if kind != 'ray' and not self.shadows:
            raise OptionsError('render Options.shadow_map: shadow_map needs shadows')
        size = self.shadow_size
        if isinstance(size, (bool, np.bool_)) or not isinstance(size, (int, np.integer)) or size < 2:
            raise OptionsError('render Options.shadow_size: shadow_size is an integer of at least 2')
        try:
            bias = np.asarray(self.shadow_bias, float)
        except (TypeError, ValueError, OverflowError):
            raise OptionsError('render Options.shadow_bias: shadow_bias is three nonnegative numbers (constant, '
                               'normal_offset, '
                               f'slope_scale), got {self.shadow_bias!r}') from None
        if bias.shape != (3,) or not (np.isfinite(bias) & (bias >= 0)).all():
            raise OptionsError('render Options.shadow_bias: shadow_bias is (constant, normal_offset, slope_scale), '
                               'nonnegative')
        if kind == 'ray' and not wiring_statics.maps_lit(self) and (size != 256 or bias.any()):
            raise OptionsError("render Options.shadow_size: shadow_size and shadow_bias need a shadow_map, "
                               "spotlight='shadow_map' "
                               'or the projector_light term')
        if bias[1:].any() and kind != 'filter':
            raise OptionsError("render Options.shadow_bias: the normal offset and slope scale of shadow_bias go with "
                               "shadow_map='filter'")
        _check_real('light_size', self.light_size)
        if not (np.isfinite(self.light_size) and self.light_size >= 0):
            raise OptionsError('render Options.light_size: light_size is finite and nonnegative')
        if self.light_size and kind != 'soft':
            raise OptionsError("render Options.light_size: light_size goes with shadow_map='soft'")
        _check_cascade_type(self.cascade)
        has_cascade = isinstance(self.cascade, Mapping) or len(self.cascade) > 0
        if has_cascade != (kind == 'cascade'):
            raise OptionsError("render Options.cascade: cascade goes with shadow_map='cascade', which needs it")
        if has_cascade:
            chosen = wiring_statics.cascade(self.cascade)
            splits = np.asarray(chosen['splits'])
            widths = np.diff(splits)
            if splits.size < 2 or not (np.isfinite(splits) & (splits > 0)).all() or not (widths > 0).all():
                raise OptionsError('render Options.cascade: cascade splits are finite positive increasing view '
                                   'distances, '
                                   'near and far included')
            if chosen['fit'] not in wiring_shadow_maps.FITS:
                raise OptionsError("render Options.cascade: cascade fit is one of "
                                   f"{', '.join(wiring_shadow_maps.FITS)}")
            overlap = chosen['overlap']
            if not (np.isfinite(overlap) and overlap >= 0) or (overlap > widths[:-1]).any():
                raise OptionsError('render Options.cascade: cascade overlap is nonnegative and fits each inner cascade')
            if overlap and chosen['fit'] == 'stable':
                raise OptionsError("render Options.cascade: cascade fit 'stable' takes no overlap")

    def _check_precision(self, sim):
        """Refuse ``exposure``, ``light_size`` and ``shadow_bias`` when they overflow the floating dtype of
        ``sim`` (float32 by default: 1e39 becomes inf there, which starts the exposure at inf or drops every soft
        shadow); the passes outside the NumPy references compute in float32 on every dtype. Only the NumPy
        references read the dtype of ``sim``: the Sim refuses any other dtype on the kernel devices."""
        dtypes = {np.dtype(sim._data.dtype)} if sim._device == 'reference' else {np.dtype(np.float32)}
        for field in ('exposure', 'light_size', 'shadow_bias'):
            value = getattr(self, field)
            for dtype in dtypes:
                with np.errstate(over='ignore'):
                    cast = np.asarray(value, np.float64).astype(dtype)
                if not np.isfinite(cast).all():
                    raise OptionsError(f'render Options.{field}: {field}={value!r} overflows {dtype.name}; the '
                                       'largest value '
                                       f'is {float(np.finfo(dtype).max):g}')

    def _texture_variants(self):
        """The texture-step, raster and lighting-step variants switched on, as ``field=value (operator)``."""
        variants = []
        if self.texture_lookup != 'mip':
            variants.append(f'texture_lookup={self.texture_lookup!r} '
                            f'({wiring_texture_step.OPERATORS[self.texture_lookup]})')
        if self.clip is not None:
            variants.append('clip (raster_clip)')
        if wiring_render_msaa_resolve.table(self.samples) is not None:
            variants.append('samples (render_msaa_resolve)')
        return tuple(variants)

    def _selected(self):
        poses = self.poses is True or (not isinstance(self.poses, bool) and bool(self.poses))
        return frozenset(name for name, on in (
            ('lighting', self.lighting), ('shadows', self.shadows), ('texture', self.texture is not None),
            ('poses', poses),
        ) if on)

    def _shadow_device(self, device):
        operator = wiring_shadow_maps.VARIANTS[self.shadow_map]
        if device == 'trn':
            raise NotImplementedError(f'render Options.shadow_map: shadow_map={self.shadow_map!r} ({operator}) is not '
                                      'available on device trainium: the resident shadow program ray-traces its '
                                      'visibility')

    def _host_shadow(self):
        """True when the shadow step needs its host form on sim: clip planes, or a cascade fit with no kernel."""
        fit = wiring_statics.cascade(self.cascade)['fit'] if self.shadow_map == 'cascade' else 'frustum'
        return self.clip is not None or fit != 'frustum'

    def _host_passes(self):
        """The render passes whose selections only their references compute, run on the host on sim."""
        passes = []
        if self.clip is not None:
            passes.append(step_texture.CHAIN.bindings[0].segment)
        if wiring_light_step.requested(self) or wiring_render_msaa_resolve.table(self.samples) is not None:
            passes.append(step_lighting.LIGHTING.bindings[-1].segment)
        if self.texture_lookup != 'mip':
            passes.append(step_texture.CHAIN.bindings[-1].segment)
        return tuple(passes)

    def _trainium_refusals(self, sim):
        """Refuse on trainium the selections that need what its programs lack, each with its reason.

        The lighting inserts, the texture lookups, clipping and multisampling run there as on the simulator: the
        pass that composes them runs on the host between the resident passes (``RenderChain.host``) and the
        operators inside launch their kernels on the NeuronCore. Refused: the spot-light shadow maps (``spotlight=
        'shadow_map'``: the maps and their lookup run as NumPy references on the host on every device, see
        ``wiring.spotlight_shading``) and clipping next to shadows (the shadow step renders its frame through
        raster_clip in its host form only).
        """
        if sim._device != 'trn':
            return
        if getattr(self, 'spotlight', 'cone') == 'shadow_map':
            raise NotImplementedError(
                "render Options.spotlight: spotlight='shadow_map' (spotlight_shading) is not available on trainium: "
                'its shadow maps and their lookup run as the NumPy references of shadow_depth_pass and '
                'spotlight_shading on the host (devices cpu and simulator)')
        if self.shadows and self.clip is not None:
            raise NotImplementedError(
                'render Options.clip: clipping next to shadows=True is not available on trainium: the shadow step '
                'renders its frame through raster_clip in its host form, which runs on cpu and the simulator; the '
                'trainium shadow program renders the frame without the clip planes')

    def attach(self, sim):
        """Build the render part of ``sim``; ``Sim.attach`` calls this.

        Parameters
        ----------
        sim : Sim
            The simulation being attached.

        Returns
        -------
        Attachment
            The render :class:`Solver` handle, the pose export, shadow, lighting and texture items of the
            selected passes (declared through ``compose``: next to a centre-of-mass pass of another topic,
            randomized or overridden body records, the pose export and the shadows refresh the endpoint poses
            with that pass, so cameras and lights that track a centre of mass follow the records), their
            initial arrays and the model edit that stores the chosen settings.

        Raises
        ------
        ValueError
            ``exposure``, ``light_size`` or ``shadow_bias`` is not finite in the dtype of ``sim`` (or in float32
            on devices ``"simulator"`` and ``"trainium"``),
            ``pathtrace`` cannot render the model's scene, ``materials`` is given on a device other than
            ``"trainium"`` or holds an id outside [-1, nmat), or terms that work on the published frame have no
            lighting or texture pass.
        NotImplementedError
            On device ``"trainium"``: a ``shadow_map`` other than ``'ray'``, ``spotlight='shadow_map'``,
            ``clip`` next to ``shadows`` or the term ``projector_light``; these run on devices ``"cpu"``
            and ``"simulator"``.
            Also a path tracing scene with an unsupported geom or light.
        """
        self._check_precision(sim)
        if self.pathtrace is not None:
            # built once here so that a scene the path tracer cannot render fails at attach
            pathtrace_scene.scene(sim._model, self.pathtrace)
        extensions, initial, objects, keys = [], {}, 0, None
        posing = 'poses' in self._selected()
        if posing:
            keys = None if self.poses is True else self.poses
            # checks the keys here; the items are declared in ``compose``, next to the other topics' items
            objects = len(exchange.scene_objects(sim._model, keys))
        host_shadow = False
        if self.shadows:
            if self.shadow_map != 'ray':
                self._shadow_device(sim._device)
            host_shadow = sim._device == 'sim' and self._host_shadow()
        if self.lighting and self.texture is not None:
            passes = step_lighting.LIGHTING.bindings
            group = tuple(binding.segment for binding in passes)
            extensions.append(step_extension.ResidentChain((*passes, step_texture.CHAIN.bindings[-1]),
                                                           groups=((group, step_lighting.build_resident),)))
            initial = dict(initial, raster_uv=self.texture)
        elif self.lighting:
            extensions.append(step_lighting.LIGHTING)
        elif self.texture is not None:
            if self.materials is None:
                chain = step_texture.CHAIN if self.outputs is None else replace(step_texture.CHAIN,
                                                                                 outputs=self.outputs)
                extensions.append(chain)
                initial = dict(initial, raster_uv=self.texture)
            else:
                if sim._device != 'trn':
                    raise ValueError('dynamic texture requires device trainium')
                _check_matid(self.materials, sim._model.nmat, 'render Options.materials: materials', OptionsError)
                chain = step_texture.resident_chain() if self.outputs is None \
                    else step_texture.resident_chain(self.outputs)
                extensions.append(chain)
                initial = dict(initial, raster_uv=self.texture, geom_matid=self.materials)
        self._trainium_refusals(sim)
        names = wiring_statics.term_names(self.terms)
        if 'projector_light' in names and sim._device == 'trn':
            raise NotImplementedError('render Options.terms: the term projector_light is not available on '
                                      f'{sim._device}: '
                                      'its depth maps and shading run as the NumPy references of shadow_depth_pass '
                                      'and projector_light on the host, on cpu and simulator (the kernels take whole '
                                      f'maps of shadow_size={self.shadow_size} texels a side and whole frames, which '
                                      'do not fit on-chip memory at normal sizes)')
        stateful = tuple(name for name in names if name in wiring_frame.NEEDS)
        state = {}
        if stateful:
            if not self.lighting and self.texture is None:
                raise OptionsError(f'render Options.terms: the terms {", ".join(stateful)} work on the published '
                                   'frame; '
                                   'switch on lighting or texture')
            wiring_frame.check(stateful, extensions[-1].outputs)
            extensions[-1] = wiring_frame.chain(extensions[-1], stateful)
            state = wiring_frame.initial(sim._model, sim._data.nenv, sim._data.dtype, stateful, self.exposure)
            initial = dict(initial, **state)
        host = self._host_passes() if sim._device in ('sim', 'trn') else ()
        if host:
            extensions = [replace(item, host=tuple(name for name in host if name in {
                binding.segment for binding in item.bindings})) if isinstance(item, RenderChain) else item
                for item in extensions]
        chosen = {**wiring_statics.selection(self), **wiring_light_step.selection(self, sim._model),
                  **wiring_texture_step.selection(self, sim._model, sim._data.nenv)}
        if self.clip is not None:
            chosen['clip'] = wiring_raster_clip.table(self.clip, sim._model)
        positions = wiring_render_msaa_resolve.table(self.samples)
        if positions is not None:
            chosen['samples'] = positions
        if chosen:
            # the tables the per-pixel kernels keep in every partition, built for one tile now, not at the first step
            wiring_capacity.check(chosen, sim._device)
            # the inserts and variants the host passes compute launch their kernels on the Sim's device
            chosen['device'] = sim._device
        solver = Solver(sim, self, objects=objects, state=state)
        built = {'initial': {}, 'finish': None}

        def compose(items):
            # The pose export and the shadows refresh the poses at the endpoint with the centre-of-mass pass the
            # other topics declare (randomized or overridden body records), as the step does; they come first,
            # in the order of the passes, then the lighting and texture items.
            head = []
            if posing:
                solver._poses, built['initial'], built['finish'] = _poses(sim, keys, items)
                head.extend(solver._poses)
            if self.shadows:
                head.append(step_shadow.declare(items, host=host_shadow))
            return (*head, *extensions)

        def finish(sim):
            if built['finish'] is not None:
                built['finish'](sim)

        return Attachment(solver, compose=compose, initial=lambda model, data: {**built['initial'], **initial},
                          finish=finish, prepare=wiring_statics.prepare(chosen))


_POSE_FIELDS = ('xpos', 'xmat', 'geom_xpos', 'geom_xmat', 'cam_xpos', 'cam_xmat')


def export_pose(sim):
    """Snapshot the current body, geom and camera world poses of ``sim`` with their names, without stepping.

    Parameters
    ----------
    sim : Sim
        The simulation to read; the poses are those after its last ``step`` or ``forward``.

    Returns
    -------
    RenderPose
        The poses as ``sim.read`` returns them on every device, with their names (see
        ``neuron_sim.render.export.render_pose``).
    """
    return render_pose.export_render_pose(sim._model, SimpleNamespace(**sim.read(*_POSE_FIELDS)))


def _poses(sim, keys, items=()):
    """Declaration of the pose export of a step that declares ``items``: ``(extensions, initial, finish)``.

    A centre-of-mass pass among ``items`` (randomized or overridden body records) refreshes the camera poses at
    the endpoint in place of ``com_pos`` (``step_pose_export.declare``).
    """
    if sim._device == 'trn':
        com = plan.com_pass(items)
        if com is not None:
            # the refresh leaf reads the body records by their port names, as on the host (``declare``)
            plan.com_records(com, step_pose_export.BINDING.reads, 'pose export')
        poses, initial, _ = step_pose_export._resident_items(sim._model, sim._data.nenv, keys,
                                                              None if com is None else com.binding)
        return poses, initial, partial(_publish_resident, poses)
    state = exchange.initial_state(sim._model, sim._data, keys)
    specs = [FieldSpec('pose_reset', (), 'bool', 'advance', 'pose_reset')]
    for name in exchange.BINDING.writes:
        if name == 'updated':
            shape, kind = (), 'bool'
        else:
            source = name.replace('render_', 'pending_')
            shape = getattr(state, source).shape[1:]
            if name in step_pose_export._TAGS:
                shape = (*shape, 2)
            kind = 'int' if name in step_pose_export._TAGS or name == 'front' else 'real'
        port = 'pose_' + name
        zero = -1 if name in ('frame', 'pending_frame') else 0
        specs.append(FieldSpec(port, shape, kind, 'advance', port, zero=zero))
    binding = step_pose_export.declare(items)
    item = step_pose_export._Export(binding, 'advance', tuple(specs), objects=state.objects)
    return (item,), {}, _publish_first


def _publish_first(sim):
    segment = step_pose_export.declared(sim._model).segment
    sim._data = launcher.run_segment(sim._model, sim._data, segment, device=sim._device)


def _publish_resident(items, sim):
    """Publish frame zero at attach: run the pose export items only, whatever else the step declares."""
    step_pose_export._endpoint(sim, items=items)


def _arrays_copied(value):
    """``value`` with its arrays copied: an array, or a mapping whose array values are copied (else as is)."""
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, Mapping):
        return {key: item.copy() if isinstance(item, np.ndarray) else item for key, item in value.items()}
    return value


class Solver(attach.Solver):
    """Handle of the attached render topic.

    ``pathtrace`` is the store of the frames ``Options.pathtrace`` with ``every >= 1`` makes inside the step loop
    (a ``pathtrace_frames.host.Frames``: ``count``, ``frame``, ``latest``, ``history``); it exists with every
    options and stays empty without them. A copy of the handle (``copy.copy``, which ``Sim.fork`` makes) has its
    own frame store, so stepping one Sim never moves the frame count, latest frame or history of the other. The
    copy's store is marked stale (``Frames.stale``): the fork holds the state of a checkpoint, not the state the
    latest frame shows, so its first ``Camera.render(mode='pathtrace')`` renders anew and its temporal history
    starts again. ``sim.restore`` and ``sim.set_state`` mark the restored rows stale the same way, a reset marks
    the reset rows stale (:meth:`reset_rows`), and ``Sim.clone`` copies the frame and history rows with the
    batch rows (:meth:`cloned`).

    ``Options.attach`` builds the handle; reach it with ``sim.solver('render')``.

    Parameters
    ----------
    sim : Sim
        The simulation the topic is attached to.
    options : Options
        The render options that were attached.
    objects : int, optional
        Number of objects of the pose export (default 0).
    poses : tuple, optional
        The pose export items the options declared; ``Options.attach`` sets them when the step is composed.
    state : mapping, optional
        Initial arrays of the render state the terms carry; ``reset`` restores them.
    """

    topic = 'render'
    OPERATORS = OPERATORS
    STEP_FIELDS = MappingProxyType(dict(TERM_STATE))

    def __init__(self, sim, options, *, objects=0, poses=(), state=None):
        super().__init__(sim, options)
        # frames of PathTrace(every=N) made inside the step loop (the term pathtrace_frames)
        self.pathtrace = Frames(options.pathtrace)
        self._poses = poses
        self._state = dict(state or {})
        model, selected = sim._model, options._selected()
        kinds = {'real': np.dtype(sim._data.dtype), 'int': np.dtype(np.int32), 'bool': np.dtype(bool)}
        specs = ()
        if 'shadows' in selected:
            specs += step_shadow.SHADOW.state
        if 'texture' in selected:
            specs += (UV,) if options.materials is None else (UV, step_texture.MATERIAL)
        fields = {spec.name: (field_shapes(spec, model)[0], kinds[spec.kind]) for spec in specs}
        if 'poses' in selected:
            real = kinds['real']
            fields.update(pose_generation=((), np.dtype(np.int64)), pose_frame=((), np.dtype(np.int64)),
                          pose_updated=((), np.dtype(bool)), pose_render_time=((), real),
                          pose_render_xpos=((objects, 3), real), pose_render_xmat=((objects, 3, 3), real))
        fields.update({name: (value.shape[1:], value.dtype) for name, value in self._state.items()})
        self.fields = MappingProxyType(fields)

    def __copy__(self):
        """A shallow copy of the handle with its own frame store (:meth:`_frames_copy`); ``Sim.fork`` makes one.

        The copy's frame store is marked stale for every environment: the fork holds the restored checkpoint,
        which the latest frame does not show, and its temporal history must not blend in the old images.
        """
        handle = type(self).__new__(type(self))
        handle.__dict__.update(self.__dict__)
        handle.pathtrace = self._frames_copy()
        handle.pathtrace.stale()
        return handle

    def _frames_copy(self):
        """An independent copy of the frame store ``pathtrace``: same settings, counters, latest frame and history.

        The settings are shared (a frozen ``PathTrace``); the arrays of the latest frame and of the history are
        copied, so advancing or storing frames in the copy leaves this store as it was.
        """
        frames = copy.copy(self.pathtrace)
        frames.latest = _arrays_copied(frames.latest)
        frames.history = _arrays_copied(frames.history)
        return frames

    def read(self, *fields, env_ids=None):
        """Return a copy of shadow fields, published poses and the render state of the terms.

        Parameters
        ----------
        *fields : str
            Field names out of ``self.fields`` except the inputs ``raster_uv`` and ``geom_matid``; none reads
            every field but those inputs.
        env_ids : sequence of int, optional
            Environments to read; None (default) reads all.

        Returns
        -------
        dict of str to ndarray
            Each field, environment axis first.

        Raises
        ------
        ValueError
            A name is not a field.
        NotImplementedError
            An input (``raster_uv``, ``geom_matid``) is named.

        Notes
        -----
        On a Sim whose meshes contact ``Options(nonconvex=...)`` splits into convex pieces, the geom id fields
        (``render_geomid``, ``render_history_geomid``, ``shadow_geomid``, ``shadow_ray_geomid``) hold MJCF geom
        ids (every piece reported as the geom it was split from), as ``sim.read('raster_geomid')`` and the
        contacts do.
        """
        result = self._read_stored(*fields, env_ids=env_ids)
        if decomposed(self._sim._model):
            for name in _GEOM_ID_FIELDS:
                if name in result:
                    result[name] = source_geoms(self._sim._model, result[name])
        return result

    def _read_stored(self, *fields, env_ids=None):
        """:meth:`read` as the step stores the fields: ``render_geomid`` keeps model (convex piece) geom ids.

        The render terms read their state through this (``attach.call``), so a term that copies the frame
        forward never renames its ids twice.
        """
        names = tuple(dict.fromkeys(fields)) or tuple(name for name in self.fields if name not in _INPUTS)
        unknown = [name for name in names if name not in self.fields]
        if unknown:
            raise ValueError(f'render solver: unknown field {", ".join(unknown)}')
        inputs = [name for name in names if name in _INPUTS]
        if inputs:
            raise NotImplementedError(f'render solver: read is not available for the inputs {", ".join(inputs)}')
        ids = None if env_ids is None else self._sim._env_ids(env_ids)
        state = [name for name in names if name in self._state]
        if state and self._sim._adapter:
            result = self._sim._read(*state, env_ids=ids)
        else:
            result = {name: getattr(self._sim._data, name)[slice(None) if ids is None else ids].copy()
                      for name in state}
        shadow = [name for name in names if name not in _POSES and name not in self._state]
        if shadow:
            state = step_extension.read_state(self._sim)
            result.update({name: state[name] if ids is None else state[name][ids] for name in shadow})
        poses = [name for name in names if name in _POSES]
        if poses:
            frame = step_pose_export.read(self._sim, env_ids)
            result.update({name: getattr(frame, _POSES[name]) for name in poses})
        return {name: result[name] for name in names}

    def write(self, env_ids=None, **fields):
        """Replace the texture inputs for subsequent steps; ``raster_uv`` for the whole batch.

        The published frame is not changed. A reset (``sim.reset`` or :meth:`reset`) puts the values given at
        attach back for the reset environments, on every device, as it does for every declared field.
        ``geom_matid`` is checked in full before ``raster_uv`` is stored, and ``raster_uv`` before ``geom_matid``
        is, so a refused write changes nothing.

        Parameters
        ----------
        env_ids : sequence of int, optional
            Environments for ``geom_matid``; ``raster_uv`` takes None only. None (default) writes all.
        **fields : ndarray
            ``raster_uv`` and, with ``materials``, ``geom_matid``.

        Raises
        ------
        ValueError
            A name is not a field, or ``geom_matid`` holds an id outside [-1, nmat) (-1 is no material).
        NotImplementedError
            A name is not an input, or ``raster_uv`` is written with ``env_ids``.
        InvalidTypeError
            A value is not a NumPy array of the field's dtype (also a TypeError), on every device.
        ShapeError
            A value has the wrong shape (also a ValueError), on every device.
        """
        unknown = [name for name in fields if name not in self.fields]
        if unknown:
            raise ValueError(f'render solver: unknown field {", ".join(unknown)}')
        published = [name for name in fields if name not in _INPUTS]
        if published:
            raise NotImplementedError(f'render solver: write is not available for {", ".join(published)}')
        if 'raster_uv' in fields and env_ids is not None:
            raise NotImplementedError('render solver: raster_uv replaces the whole batch; env_ids is not available')
        sim = self._sim
        if 'geom_matid' in fields:
            # checked in full (ids, dtype, shape, range) before raster_uv is stored, so a refused write changes
            # nothing; Sim.write below stores it with the same checks
            if sim._data is not None:
                sim._values(sim._env_ids(env_ids, explain=True), {'geom_matid': fields['geom_matid']}, explain=True)
            _check_matid(fields['geom_matid'], sim._model.nmat, 'render solver: geom_matid')
        if 'raster_uv' in fields:
            step_texture.write_uv(sim, fields['raster_uv'])
        if 'geom_matid' in fields:
            sim.write(env_ids, geom_matid=fields['geom_matid'])

    def reset(self, env_ids=None):
        """Reset environments; with poses, publish frame zero for them as ``step_pose_export.reset`` does.

        The render state of the terms and the texture inputs return to their initial values for the reset
        environments, as a plain ``sim.reset`` does on every device. The path traced history of the reset
        environments starts again (:meth:`reset_rows`).

        Parameters
        ----------
        env_ids : sequence of int, optional
            Environments to reset; None (default) resets all.
        """
        # Sim.reset restores the term state and the render inputs on every device (the host reset table on cpu
        # and simulator, the device reset table on trainium) before it draws new randomize episodes and runs
        # the reset-mode terms; nothing is written back afterwards, so those draws and writes are kept.
        if 'poses' in self.options._selected():
            step_pose_export.reset(self._sim, env_ids)
        else:
            self._sim.reset(env_ids)
        # Sim.reset runs reset_rows of every attached topic, so the path traced history of the reset rows has
        # already started again here.

    def reset_rows(self, ids):
        """Take in a reset of rows ``ids``: their path traced history starts again (``Frames.stale``).

        A reset puts rows back in their initial state without a step, so the latest frame no longer shows them:
        it is marked outdated, and with temporal denoising the history count of the rows is set to 0, so their
        next frame starts a new accumulation instead of blending in the images of the previous episode. The
        history arrays are replaced, never written in place; the other rows keep theirs. The render state of the
        terms (the raster temporal history included) is reset state, which ``Sim.reset`` restores itself.

        Parameters
        ----------
        ids : ndarray of intp
            ``(n,)`` reset rows, each once.
        """
        ids = np.asarray(ids, dtype=np.int64).reshape(-1)
        if ids.size:
            self.pathtrace.stale(ids)

    def cloned(self, src, dst, previous):
        """Take in a ``Sim.clone``: copy rows ``src`` of the path traced frame store onto rows ``dst``.

        The latest frame and the temporal history of each destination row become those of its source row
        (``Frames.clone_rows``), so the destination's next frame continues the source's accumulation instead
        of blending in the destination's old images. The render state of the terms is batch state, which
        ``Sim.clone`` copies itself. Path traced frames draw their noise per row, so a destination's later
        frames match its source's up to that noise.

        Parameters
        ----------
        src, dst : ndarray of intp
            ``(n,)`` source and destination rows; they share no row.
        previous : object
            The batch before the copy (unused).
        """
        self.pathtrace.clone_rows(src, dst)
