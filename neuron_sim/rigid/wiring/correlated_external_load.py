"""``correlated_external_load`` before every step: time-correlated random forces added to ``xfrc_applied``."""

import numpy as np

from neuron_sim import ops
from neuron_sim.rigid.wiring.term_state import applied, per_env


def entry(*, opt, xpos, xquat, xipos, xfrc_applied, common, independent, count, episode, load, device,
          tau, group_id, coefficient, scale, body_id, direction, local_pos, local, seed=0, channel=0):
    """Replace the term's previous load in ``xfrc_applied`` with this step's; return the total and the history.

    Each step draws one sample per group and per slot from ``env_random_stream`` (key ``seed``,
    ``channel``, uint32 scalars, both 0 by default; stable environment ID = environment index; ``episode``
    and ``count`` are the episode number and the stream position of every environment) and standardizes it to zero mean and unit
    variance, ``(unit - 0.5) * sqrt(12)``. ``sim.solver('rigid').reset(env_ids)`` adds one to the
    episode number of the reset environments and sets their count to zero, so every episode draws
    new samples. ``tau`` is a scalar or ``(nenv,)``; slot tables are ``(N, ...)`` (the same in every
    environment) or ``(nenv, N, ...)``. ``common``, ``independent``, ``count`` and ``episode`` are the
    history; ``load`` is the term's previous load.
    """
    nenv, dtype = xfrc_applied.shape[0], xfrc_applied.dtype
    ngroup = common.shape[1]
    _, unit, count = ops.run('env_random_stream', seed, np.arange(nenv, dtype=np.uint32), episode, channel,
                             count, size=ngroup + independent.shape[1], dtype=dtype.type, device=device)
    samples = (unit - dtype.type(0.5)) * dtype.type(np.sqrt(12))
    role = 'reference' if device == 'reference' else 'kernel'     # the history container of the role that runs
    history = ops.locate('correlated_external_load', role).LoadHistory(common, independent)
    contribution, history = ops.run(
        'correlated_external_load', np.ascontiguousarray(samples[:, :ngroup]),
        np.ascontiguousarray(samples[:, ngroup:]), np.full(nenv, opt.timestep, dtype), per_env(tau, nenv, 0, dtype),
        per_env(group_id, nenv, 1), per_env(coefficient, nenv, 1, dtype), per_env(scale, nenv, 1, dtype),
        per_env(body_id, nenv, 1), per_env(direction, nenv, 2, dtype), per_env(local_pos, nenv, 2, dtype),
        per_env(local, nenv, 1, bool), xpos, xquat, xipos, history, device=device)
    total, load = applied(xfrc_applied, load, contribution)
    return {'xfrc_applied': total, 'load': load, 'common': history.common, 'independent': history.independent,
            'count': count}
