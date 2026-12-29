"""Lens selection by camera id. Queries have shape (env, camera, sample, component)."""

from collections.abc import Mapping
from math import radians, tan

import numpy as np

from neuron_sim.render.core.camera_lens.static import Camera, Lens, Query
from neuron_sim.runtime.device_names import canonical


def cameras(m, lenses=None):
    lenses = {} if lenses is None else lenses
    if not isinstance(lenses, Mapping):
        raise TypeError('lenses must map camera ids to Lens')
    for index, lens in lenses.items():
        if isinstance(index, bool) or not isinstance(index, (int, np.integer)) or not 0 <= index < m.ncam:
            raise ValueError('invalid camera id')
        if not isinstance(lens, Lens):
            raise TypeError('expected Lens')
    if not m.ncam:
        raise ValueError('at least one camera required')
    result = []
    for index in range(m.ncam):
        width, height = map(int, m.cam_resolution[index])
        if min(width, height) <= 0:
            raise ValueError('invalid cam_resolution')
        xi = float(lenses.get(index, Lens()).xi)
        if xi:
            focal = xi * min(width, height) / 2
        else:
            angle = float(m.cam_fovy[index])
            if not 0 < angle < 180:
                raise ValueError('invalid pinhole cam_fovy')
            focal = height / (2 * tan(radians(angle) / 2))
        result.append(Camera(width, height, focal, xi))
    pinholes = [index for index, camera in enumerate(result) if not camera.xi]
    if pinholes and getattr(m, 'cam_sensorsize', None) is not None:
        from neuron_sim.render.core.raster_setup.static import require_square

        require_square('the camera lens model (path tracer, camera_lens)',
                       *(np.asarray(field)[pinholes] for field in (m.cam_fovy, m.cam_resolution, m.cam_intrinsic,
                                                                   m.cam_sensorsize)), ids=pinholes)
    return tuple(result)


def bind(m, d, *, points=None, pixels=None):
    if (points is None) == (pixels is None):
        raise ValueError('supply either points or pixels')
    values = np.asarray(points if pixels is None else pixels, dtype=d.dtype)
    if (values.ndim != 4 or values.shape[:2] != (d.nenv, m.ncam) or not values.shape[2]
            or values.shape[3] != (3 if pixels is None else 2)):
        raise ValueError('expected (nenv, ncam, nsample, 3 or 2)')
    shape = values.shape[:-1]
    query = Query(d.cam_xpos, d.cam_xmat, valid=np.empty(shape, bool))
    if pixels is None:
        return query.replace(points=values, pixels=np.empty((*shape, 2), d.dtype))
    return query.replace(pixels=values, ray_pnt=np.empty((*shape, 3), d.dtype), ray_vec=np.empty((*shape, 3), d.dtype))


def ray_inputs(d, query):
    """Pack camera-major; ray requires nonzero directions even for padding."""
    directions = query.ray_vec.copy()
    directions[~query.valid] = (0, 0, -1)
    return d.replace(ray_pnt=query.ray_pnt.reshape(d.nenv, -1, 3), ray_vec=directions.reshape(d.nenv, -1, 3))


def trace(m, d, pixels, lenses=None, *, device='sim'):
    """Return (lens query, ray Data); validity is authoritative for invalid pixels."""
    device = canonical(device)
    if device == 'sim':
        from neuron_sim.render.core.camera_lens import kernel as camera_lens
        from neuron_sim.render.core.ray import kernel as ray
        query = camera_lens.rays(m, d, pixels, lenses)
        hits = ray.build(m).simulate(ray_inputs(d, query))
    elif device == 'reference':
        from neuron_sim.render.core.camera_lens import reference as camera_lens
        from neuron_sim.render.core.ray import reference as ray
        query = camera_lens.rays(m, d, pixels, lenses)
        hits = ray.run(m, ray_inputs(d, query))
    else:
        raise ValueError('expected simulator or reference')
    valid = query.valid.reshape(hits.ray_dist.shape)
    return query, hits.replace(ray_vec=query.ray_vec.reshape(hits.ray_vec.shape),
                               ray_dist=np.where(valid, hits.ray_dist, -1),
                               ray_geomid=np.where(valid, hits.ray_geomid, -1))
