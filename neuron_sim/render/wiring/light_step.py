"""Inserts and variants of the lighting step, switched on with ``Options`` fields (model statics).

With any of them selected, render_light_step lights the published surface through :func:`run` on the host
(reference, and sim and trn through ``RenderChain.host``; on trn between the resident passes) instead of its tile
loop; without them the step is unchanged. On sim and trn the inserts launch their kernels (on tiles of pixels,
``tiles.run``; decal placement through the render_instances kernel), on reference they run their NumPy references;
spotlight_shading and the shadow maps it reads stay NumPy references (their kernels hold whole maps, which overflow
on-chip memory at the default ``shadow_size``), and trn refuses spotlight='shadow_map' at attach. In this order:

layers          material_layer_blend: per-geom layers blended per pixel replace the colour and shininess.
decals          surface_decal: body-attached box decals (placed by render_instances) composited onto the
                material and normal; their normal maps go through normal_texture_frame.
light_profiles  light_profile: a point light's tabulated angular intensity scales its light.
spotlight       'shadow_map': spotlight_shading shades the spot lights, with percentage-closer shadows on
                shadow_depth_pass maps, instead of the step's cone.
two_sided       two_sided_material replaces material_lighting (back materials, thin-surface transmission).

The surface is the step's (``frame.surface``: axial depth along the raster's rays, materials by geom id).
"""

from types import SimpleNamespace

import numpy as np

from neuron_sim.render.core.material_lighting.reference import material_lighting
from neuron_sim.render.lighting.render_light_step.static import LIGHT_FIELDS
from neuron_sim.render.wiring import frame, statics
from neuron_sim.render.wiring import light_profile as wiring_light_profile
from neuron_sim.render.wiring import material_layer_blend as wiring_material_layer_blend
from neuron_sim.render.wiring import spotlight_shading as wiring_spotlight_shading
from neuron_sim.render.wiring import surface_decal as wiring_surface_decal
from neuron_sim.render.wiring import two_sided_material as wiring_two_sided_material

# Options field -> the operator it switches on inside the lighting step
OPERATORS = {'layers': 'material_layer_blend', 'decals': 'surface_decal', 'light_profiles': 'light_profile',
             'spotlight': 'spotlight_shading', 'two_sided': 'two_sided_material'}
_TABLES = {'layers': wiring_material_layer_blend.table, 'decals': wiring_surface_decal.table,
           'light_profiles': wiring_light_profile.table, 'two_sided': wiring_two_sided_material.table}


def requested(options):
    """The lighting-step fields ``options`` switches on, in :data:`OPERATORS` order."""
    return tuple(field for field in OPERATORS
                 if (getattr(options, field, None) is not None if field != 'spotlight'
                     else getattr(options, field, 'cone') != 'cone'))


def selection(options, model):
    """Model statics of the requested fields: the checked tables, and ``spotlight``."""
    chosen = {}
    for field in requested(options):
        value = getattr(options, field)
        chosen[field] = value if field == 'spotlight' else _TABLES[field](value, model)
    return chosen


def selected(model):
    """True when a lighting-step insert or variant is switched on."""
    return any(statics.selected(model, field) is not None for field in OPERATORS)


def run(m, d):
    """Lit linear RGB (E,C,H,W,3) of the published surface with the selected inserts and variants."""
    m = m.cast(d.dtype)
    device = statics.device(m)
    geomid = d.raster_geomid
    hit = frame.surface(m, d.raster_depth, geomid, d.cam_xpos, d.cam_xmat)
    rgb, specular, shininess, normal = hit.base_rgb, hit.specular, hit.shininess, d.raster_normal
    layers = statics.selected(m, 'layers')
    if layers is not None:
        rgb, shininess = wiring_material_layer_blend.run(layers, geomid, hit.valid, normal, rgb, shininess,
                                                         getattr(d, 'raster_uv', None), device)
    decals = statics.selected(m, 'decals')
    if decals is not None:
        rgb, specular, shininess, normal = wiring_surface_decal.run(decals, d.xpos, d.xmat, hit.position, hit.valid,
                                                                    geomid, rgb, specular, shininess, normal, m,
                                                                    device)
    visibility = np.ones((*hit.valid.shape, m.nlight), d.dtype)
    profiles = statics.selected(m, 'light_profiles')
    if profiles is not None:
        visibility = wiring_light_profile.run(profiles, d.light_xpos, d.light_xdir, hit.position, normal, hit.valid,
                                              visibility, device)
    spot = np.zeros_like(hit.position)
    if statics.selected(m, 'spotlight') == 'shadow_map':
        surface = SimpleNamespace(rgb=rgb, specular=specular, shininess=shininess, normal=normal)
        visibility, spot = wiring_spotlight_shading.run(m, d, hit.position, hit.view, hit.valid, surface, visibility)
    lights = dict(ambient=m.light_ambient[m.light_active].sum(axis=0), light_xpos=d.light_xpos,
                  light_xdir=d.light_xdir, **{name: getattr(m, name) for name in LIGHT_FIELDS})
    two_sided = statics.selected(m, 'two_sided')
    if two_sided is None:
        lit, _ = material_lighting(
            hit.position, normal, hit.view, hit.valid, rgb, specular, shininess,
            texture_rgb=np.broadcast_to(d.dtype.type(1), hit.position.shape),
            sampled=np.broadcast_to(False, hit.valid.shape), visibility=visibility, **lights)
    else:
        lit = wiring_two_sided_material.run(two_sided, geomid, hit.position, hit.view, hit.valid, rgb, specular,
                                            shininess, normal, visibility, lights, device)
    return lit + spot
