"""Light of pattern projectors added to the frame after the step, on the surface the step published.

Each projector is a lamp of its own (not a model light): pose, projection, colours and an RGB pattern given
with ``ops.Use('projector_light', ...)``. Its shadows compare with a depth map of the scene rendered by
shadow_depth_pass through the projector's own view and projection (``Options.shadow_size`` texels a side,
``Options.shadow_bias`` constant in normalized map depth); ``near`` and ``far`` are the axial distances of
the projection's depth range.

The term runs on the host after the step on every device it is attached on. On "cpu" the maps are the NumPy
reference of shadow_depth_pass and the shading the NumPy reference of projector_light. On "simulator" and
"trainium" they are kernels launched on that device, as the shadow step's maps (``shadow_taps``): the maps in
shadow_depth_pass's band form, projector_light in its taps form on tiles of pixels, which reads only the shadow-map
texels each pixel samples; the patterns stay in every partition.
"""

from types import SimpleNamespace

import numpy as np

from neuron_sim import ops
from neuron_sim.render.wiring import frame, shadow_maps, shadow_taps, statics


def run(raster_rgb, raster_depth, raster_geomid, raster_normal, render_rgb, render_depth, render_geomid, stat, sim,
        cam_xpos, cam_xmat, geom_xpos, geom_xmat, device, light_xpos, light_xmat, light_projection, near, far,
        light_diffuse, light_specular, texture):
    """Add the ``projector_light`` RGB of the projectors (positions (L,3) or (E,L,3), local-to-world rotations
    emitting along -Z (L,3,3) or (E,L,3,3), projections (L,4,4), near and far (L,), colours (L,3), patterns
    (L,H,W,3)) to the frame."""
    rgb, depth, geomid = frame.base('projector_light', stat, (raster_rgb, raster_depth, raster_geomid),
                                    (render_rgb, render_depth, render_geomid))
    dtype, nenv, model = rgb.dtype, rgb.shape[0], sim._model.cast(rgb.dtype)
    hit = frame.surface(model, raster_depth, raster_geomid, cam_xpos, cam_xmat)
    xpos = frame.per_env(light_xpos, nenv, dtype, 2)
    xmat = frame.per_env(light_xmat, nenv, dtype, 3)
    projection = np.asarray(light_projection, dtype)
    tri = shadow_maps.triangles(model, SimpleNamespace(geom_xpos=geom_xpos, geom_xmat=geom_xmat), dtype)
    view = shadow_maps._look(xmat.swapaxes(-1, -2), xpos)
    size = statics.chosen(stat, 'shadow_size')
    with shadow_taps.launches(model, device=device) as route:
        maps = shadow_maps.depth_maps(model, tri, view, np.broadcast_to(projection, view.shape),
                                      np.broadcast_to(np.asarray(near, dtype), xpos.shape[:2]),
                                      np.broadcast_to(np.asarray(far, dtype), xpos.shape[:2]), size, route)
        arguments = (hit.position, raster_normal, hit.view, hit.valid, hit.base_rgb, hit.specular, hit.shininess)
        options = dict(light_xpos=xpos, light_xmat=xmat, light_projection=projection,
                       light_diffuse=np.asarray(light_diffuse, dtype), light_specular=np.asarray(light_specular, dtype),
                       texture=np.asarray(texture), depth=maps,
                       bias=dtype.type(statics.chosen(stat, 'shadow_bias')[0]))
        if route is None:
            result = ops.reference('projector_light')(*arguments, **options)
        else:
            result = shadow_taps.lookup(model, 'projector_light', route, hit.valid, *arguments,
                                        env=('light_xpos', 'light_xmat'), maps='depth', ports=('rgb',), **options)
    return {'rgb': rgb + result.rgb.astype(dtype, copy=False), 'depth': depth, 'geomid': geomid}

