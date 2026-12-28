"""Light of a latitude-longitude environment map added to the frame after the step, on the surface the step
published."""

import numpy as np

from neuron_sim import ops
from neuron_sim.render.wiring import frame, tiles


def run(raster_rgb, raster_depth, raster_geomid, raster_normal, render_rgb, render_depth, render_geomid, stat, sim,
        cam_xpos, cam_xmat, device, levels, env_xmat, roughness):
    """Add the ``environment_light`` RGB of the map (mip ``levels`` (H,W,3) finest first, rotation (3,3) or
    (E,3,3), ``roughness`` per MJCF geom or one value) to the frame. On cpu the term runs the NumPy reference
    environment_light; on the simulator its kernel form environment_lighting, which takes the same arguments
    (on float32 fields), on tiles of the frame's pixels (``tiles.run``), and so on trainium, where the term reads
    the published frame from the resident batch."""
    rgb, depth, geomid = frame.base('environment_light', stat, (raster_rgb, raster_depth, raster_geomid),
                                    (render_rgb, render_depth, render_geomid))
    dtype, model = rgb.dtype, sim._model
    hit = frame.surface(model, raster_depth, raster_geomid, cam_xpos, cam_xmat)
    rough = frame.per_geom(roughness, raster_geomid, model.ngeom, dtype, model)
    rotation = np.asarray(env_xmat, dtype)
    levels = tuple(np.asarray(level) for level in levels)
    if device == 'reference':
        _, _, light, _ = ops.reference('environment_light')(raster_normal, hit.view, hit.valid, hit.base_rgb,
                                                            hit.specular, rough, rotation, levels)
    else:
        rotation = np.broadcast_to(rotation, (len(rgb), 3, 3))
        light = tiles.run('environment_lighting', device, hit.valid, raster_normal, hit.view, hit.valid, hit.base_rgb,
                          hit.specular, rough, rotation, levels, env=(6,))['rgb']
    return {'rgb': rgb + light.astype(dtype, copy=False), 'depth': depth, 'geomid': geomid}
