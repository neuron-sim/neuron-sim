"""Per-particle support lengths before every step: the ``before`` row of ``sph_adaptive_support``.

The step reads per-particle smoothing lengths only with ``Options(support='particle')``
(``sph_dual_support``); ``Options.attach`` refuses this term otherwise. The operator iterates
``h = clip(eta * cbrt(mass / density), h_min, h_max)`` on the state the step starts from; the row
writes ``smoothing_length``. The operator runs on the Sim's device: on ``"cpu"`` its NumPy reference, on
``"simulator"`` and ``"trainium"`` its kernel (the periodic form below runs on the host, on every device).

With ``Options(advance='periodic')`` the pair offsets take minimum images in the box of the SPH
``Config`` (``box_size`` and ``periodic``), as ``sph_periodic_multires`` pairs them, so a particle
near a periodic face keeps its neighbours across it. Keep ``h_max`` below half the box on every
periodic axis.

Constants: ``h_min`` and ``h_max`` (m, scalars or ``(E, N)``), ``eta`` (scalar) and ``iterations``
(a nonnegative integer).
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.sph.core.sph_adaptive_support.reference import _adaptive_support

__all__ = ['entry']


def entry(sim, pos, mass, valid, smoothing_length, h_min, h_max, eta, iterations):
    """Return the operator's outputs with ``smoothing_length`` in the state's dtype and shape.

    A valid particle with a non-finite position, which the step leaves out, is left out here as well: it
    keeps its ``smoothing_length`` and the other particles and environments are updated as usual.
    """
    options = sim.solver('sph').options
    stray = np.asarray(valid, bool) & ~np.isfinite(np.asarray(pos)).all(axis=-1)
    valid = np.asarray(valid, bool) & ~stray
    if options.advance == 'periodic':
        config = options.config
        result = _adaptive_support(pos, mass, valid, smoothing_length, h_min, h_max, eta, iterations,
                                   box=(config.box_size, config.periodic))
    else:
        result = ops.run('sph_adaptive_support', pos, mass, valid, smoothing_length, h_min, h_max, eta, iterations,
                         device=sim._device)
    dtype = np.asarray(pos).dtype
    updated = np.asarray(result['smoothing_length'], dtype)
    if stray.any():
        updated = np.where(stray, np.broadcast_to(np.asarray(smoothing_length, dtype), stray.shape), updated)
    result['smoothing_length'] = np.ascontiguousarray(updated, dtype=dtype)
    return result
