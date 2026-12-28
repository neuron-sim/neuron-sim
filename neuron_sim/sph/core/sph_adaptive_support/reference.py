"""Fixed-round adaptive Poly6 support in three dimensions."""

import numpy as np


def sph_adaptive_support(pos, mass, valid, smoothing_length, h_min, h_max, eta, iterations, *, box=None):
    """Iterate h <- clip(eta * cbrt(mass / density)) in position precision.

    pos is (E,N,3); mass and valid are (E,N). Initial h and positive bounds
    broadcast to (E,N); eta is a positive scalar. Clip before the first sum.
    Directed (E,N,N) candidate and neighbor masks include self once. An
    isolated particle still updates from self density. Disabled or nonpositive
    mass rows keep their input h, have no neighbors and return zero density.

    Final omega = 1 + h/(3 rho) d(rho)/dh for h proportional to rho^(-1/3).
    For Poly6, q = r²/h², this reduces to 2 sum(m q (1-q)²) / sum(m (1-q)³).
    Use neutral omega=1 at either bound (fixed h), on inactive rows and for
    singular self-only or coincident support. All particle outputs are (E,N).

    With box = (box_size, periodic), xyz lengths and flags, pair offsets take
    minimum images on the periodic axes (keep h_max below half the box there).
    """
    return _adaptive_support(pos, mass, valid, smoothing_length, h_min, h_max, eta, iterations, box=box)


def _minimum_image(delta, box):
    """``delta`` (..., 3) with each periodic axis of ``box = (box_size, periodic)`` reduced to its nearest image."""
    length = np.asarray(box[0], delta.dtype)
    periodic = np.asarray(box[1], bool)
    if not length.shape == periodic.shape == (3,) or not np.all(np.isfinite(length) & (length > 0)):
        raise ValueError('expected positive finite xyz box_size and xyz periodic flags')
    return delta - np.where(periodic, length * np.round(delta / length), 0).astype(delta.dtype)


def _adaptive_support(pos, mass, valid, smoothing_length, h_min, h_max, eta, iterations, box=None):
    """``sph_adaptive_support``; with ``box = (box_size, periodic)`` pair offsets take minimum images.

    Positions need not be wrapped into the box. The candidates of a particle are its nearest images
    within ``h_max``; with ``h_max`` below half the box on every periodic axis each pair counts once.
    """
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.shape[-1] != 3 or pos.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (env, particle, 3)')
    dtype = pos.dtype
    mass = np.asarray(mass, dtype=dtype)
    valid = np.asarray(valid, dtype=bool)
    if not mass.shape == valid.shape == pos.shape[:2]:
        raise ValueError('mass and valid must match pos')
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('iterations must be a nonnegative integer')
    eta = np.asarray(eta, dtype=dtype)
    if eta.ndim or not np.isfinite(eta) or eta <= 0:
        raise ValueError('expected positive finite scalar eta')
    initial, lower, upper = (np.broadcast_to(np.asarray(field, dtype=dtype), mass.shape)
                             for field in (smoothing_length, h_min, h_max))
    if not np.all((lower > 0) & (lower <= upper) & np.isfinite(upper)):
        raise ValueError('expected finite 0 < h_min <= h_max')
    active = valid & np.isfinite(mass) & (mass > 0)
    if not np.isfinite(initial[active]).all() or not np.isfinite(pos[active]).all():
        raise ValueError('active positions and initial lengths must be finite')

    radius = np.where(active, np.clip(initial, lower, upper), 1)
    pos = np.where(active[..., None], pos, 0)
    delta = pos[:, :, None] - pos[:, None, :]
    if box is not None:
        delta = _minimum_image(delta, box)
    distance2 = np.sum(delta * delta, axis=-1)
    candidate = active[:, :, None] & active[:, None, :] & (distance2 < (upper * upper)[..., None])
    env, target, source = np.nonzero(candidate)
    dist = distance2[env, target, source]
    scale = dtype.type(315 / (64 * np.pi))
    for step in range(int(iterations) + 1):
        square = radius * radius
        inside = dist < square[env, target]
        rows = env[inside], target[inside]
        ratio = dist[inside] / square[rows]
        factor = 1 - ratio
        weight = mass[env[inside], source[inside]] * factor * factor
        total = np.zeros_like(mass)
        np.add.at(total, rows, weight * factor)
        density = np.zeros_like(mass)
        density[active] = scale * total[active] / (square[active] * radius[active])
        if step < iterations:
            update = eta * np.cbrt(mass[active] / density[active])
            radius[active] = np.clip(update, lower[active], upper[active])

    neighbor = np.zeros_like(candidate)
    neighbor[rows[0], rows[1], source[inside]] = True
    moment = np.zeros_like(mass)
    np.add.at(moment, rows, weight * ratio)
    free = (radius > lower) & (radius < upper) & (moment > 0)
    omega = np.ones_like(mass)
    np.divide(2 * moment, total, out=omega, where=free)
    return dict(smoothing_length=np.where(active, radius, initial), density=density, omega=omega,
                candidate_valid=candidate, neighbor_valid=neighbor)
