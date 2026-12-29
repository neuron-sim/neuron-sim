"""World-space shadow queries independent of the raster and lighting stages."""

from dataclasses import replace
from typing import NamedTuple

import numpy as np

from neuron_sim.render.core.ray.reference import ray


class ShadowVisibility(NamedTuple):
    visible: np.ndarray
    ray_dist: np.ndarray
    ray_geomid: np.ndarray


def shadow_visibility(m, d, pnt, geomid, valid, *, light_xpos=None, light_xdir=None):
    """Trace from (nenv, nsample, 3) surfaces to one light per sample.

    Supply exactly one world-space position or emission direction; (3,) and
    (nenv, 3) lights are shared across samples. Owner geom IDs and validity
    broadcast to (nenv, nsample). Invalid samples, unknown owners and zero
    directions are not visible. A coincident point light is unobstructed.

    Exclude the owner geom, not its entire body. Only positive intersections
    strictly before the light block it. Return -1 for both blocker fields
    when there is no blocker, including invalid samples.
    """
    positional = light_xpos is not None
    if positional == (light_xdir is not None):
        raise ValueError("supply exactly one of light_xpos and light_xdir")
    pnt = np.asarray(pnt, dtype=d.dtype)
    if pnt.ndim != 3 or pnt.shape[-1] != 3:
        raise ValueError("pnt must have shape (nenv, nsample, 3)")
    shape = (d.nenv, pnt.shape[1])
    pnt = np.broadcast_to(pnt, (*shape, 3))
    light = np.asarray(light_xpos if positional else light_xdir, dtype=d.dtype)
    if light.ndim not in (1, 2, 3) or light.shape[-1] != 3:
        raise ValueError("light must have shape (3,), (nenv, 3) or (nenv, nsample, 3)")
    if light.ndim == 2:
        light = light[:, None, :]
    light = np.broadcast_to(light, pnt.shape)
    geomid = np.broadcast_to(geomid, shape)
    active = np.broadcast_to(np.asarray(valid, bool), shape) & (geomid >= 0) & (geomid < m.ngeom)
    active &= np.isfinite(pnt).all(axis=-1) & np.isfinite(light).all(axis=-1)
    pnt = np.where(active[..., None], pnt, 0)
    light = np.where(active[..., None], light, 0)
    vec = light - pnt if positional else -light
    length = np.linalg.norm(vec, axis=-1)
    trace = active & (length > 0)
    vec = np.where(trace[..., None], vec, np.array([1, 0, 0], dtype=d.dtype))
    vec /= np.where(trace, length, 1)[..., None]

    nearest = length if positional else np.full(shape, np.inf, dtype=d.dtype)
    blocker = np.full(shape, -1, dtype=np.int32)
    for index in range(m.ngeom):
        dist, hit = ray(_excluding(m, index), d, pnt, vec, geomgroup=(1, 0, 0, 0, 0, 0))
        closer = trace & (geomid != index) & (dist > 0) & (dist < nearest)
        nearest = np.where(closer, dist, nearest)
        blocker = np.where(closer, hit, blocker)

    visible = (active if positional else trace) & (blocker == -1)
    return ShadowVisibility(visible, np.where(blocker >= 0, nearest, -1), blocker)


def _excluding(m, index):
    """``m`` with every geom but ``index`` in group 0, kept on ``m``: building a Model normalizes all of its arrays
    (about 1 ms), and the ray groups are kept on the model built (2026-12-29 chip profile: the fitted-cascade
    shadow step spent 190 of its 409 ms a step building these per query)."""
    def build():
        group = (np.arange(m.ngeom) != index).astype(m.geom_group.dtype)
        return replace(m, arrays={**m.arrays, "geom_group": group})

    return m.cache((__name__, 'excluding', index), build)
