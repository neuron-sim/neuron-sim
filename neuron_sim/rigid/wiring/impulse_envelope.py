"""``impulse_envelope`` before every step: step-averaged forces that deliver scheduled impulses."""

from functools import lru_cache

import numpy as np

from neuron_sim import ops
from neuron_sim.rigid.wiring.term_state import applied, per_env

NAME = 'impulse_envelope'


@lru_cache(maxsize=32)
def _kernel(nbody, nevent, nknot):
    return ops.build(NAME, nbody=nbody, nevent=nevent, nknot=nknot)


def step_scale(step_start, step_stop, timestep):
    """Per environment, the width ``step_stop - step_start`` of a step in the Sim dtype over its timestep, float64.

    The step applies a load for ``timestep`` (in the Sim dtype); the operator divides each impulse share by the
    width. Their ratio is 1 while the time is exactly representable around the step.

    Raises
    ------
    ValueError
        The time of an environment is so large that a timestep no longer advances it in the Sim dtype.
    """
    step_start, step_stop = np.asarray(step_start), np.asarray(step_stop)
    dtype = step_start.dtype
    width = step_stop - step_start
    stuck = ~(width > 0)
    if stuck.any():
        env = int(np.flatnonzero(stuck)[0])
        raise ValueError(f'impulse_envelope: environment {env} is at time {step_start[env]:g}, where a timestep of '
                         f'{float(timestep):g} no longer advances the time in {dtype}; use a float64 Sim or reset '
                         'the environment')
    return width.astype(np.float64) / np.float64(dtype.type(timestep))


def entry(*, time, opt, xpos, xquat, xipos, xfrc_applied, end, fraction, cancelled, missed, load, device,
          start, stop, body_id, impulse, local_pos, knots, heights):
    """Replace the term's previous load in ``xfrc_applied`` with this step's; return the total and the history.

    The step is ``[time, time + timestep)``. ``start`` and ``stop`` are absolute times. Tables are
    ``(N, ...)`` (the same in every environment) or ``(nenv, N, ...)``. ``end``, ``fraction``,
    ``cancelled`` and ``missed`` are the operator's history; ``load`` is the term's previous load. The
    result also holds the cumulative ``used`` and the ``remaining`` impulse of every event. The operator runs on the
    simulation's ``device``: on ``"cpu"`` its NumPy reference, on ``"simulator"`` and ``"trainium"`` its kernel,
    built once per body, event and knot count and launched on its ports, after the reference's checks of the
    tables and the step bounds.

    The step bounds are in the Sim dtype, so they match the time the step stores. Late in a long float32 run
    ``time + timestep - time`` is not the timestep (time is quantized): the operator spreads the step's share of
    each impulse over that width, while the step applies the load for one timestep, so the load is rescaled by
    ``width / timestep`` (:func:`step_scale`) and each step delivers its share of the impulse exactly. A time
    so large that a timestep no longer advances it is refused.
    """
    nenv, dtype = xfrc_applied.shape[0], xfrc_applied.dtype
    step_stop = time + dtype.type(opt.timestep)
    scale = step_scale(time, step_stop, opt.timestep)
    tables = (per_env(start, nenv, 1, dtype), per_env(stop, nenv, 1, dtype), per_env(body_id, nenv, 1),
              per_env(impulse, nenv, 2, dtype), per_env(local_pos, nenv, 2, dtype), per_env(knots, nenv, 2, dtype),
              per_env(heights, nenv, 2, dtype))
    if device == 'reference':
        history = ops.reference(NAME, 'ImpulseHistory')(end, fraction, cancelled, missed)
        result = ops.run(NAME, time, step_stop, *tables, xpos, xquat, xipos, history, device=device)
        step_load, used, remaining = result.xfrc_applied, result.used, result.remaining
        end, fraction, cancelled, missed = result.history
    else:
        step_load, used, remaining, end, fraction, cancelled, missed = _launch(
            time, step_stop, *tables, xpos, xquat, xipos, end, fraction, cancelled, missed, device)
    step_load = (np.asarray(step_load, np.float64) * scale[:, None, None]).astype(dtype)
    total, load = applied(xfrc_applied, load, step_load)
    return {'xfrc_applied': total, 'load': load, 'end': end, 'fraction': fraction, 'cancelled': cancelled,
            'missed': missed, 'used': used, 'remaining': remaining}


def _check(step_start, step_stop, start, stop, body_id, knots, heights):
    """The operator's checks of the step bounds, intervals and envelopes (``ValueError`` as on cpu)."""
    if body_id.dtype.kind not in 'iu':
        raise ValueError(f'{NAME}: expected integer body ids')
    if not all(np.isfinite(field).all() for field in (step_start, step_stop, start, stop, knots, heights)):
        raise ValueError(f'{NAME}: expected finite intervals and envelope')
    if np.any(step_stop - step_start <= 0) or np.any(stop - start <= 0):
        raise ValueError(f'{NAME}: expected finite envelope and positive finite intervals')
    if knots.shape[-1] < 2 or np.any(np.diff(knots, axis=-1) <= 0) or np.any(knots[..., 0] != 0) or np.any(
            knots[..., -1] != 1):
        raise ValueError(f'{NAME}: knots must increase strictly from 0 to 1')
    area = np.sum(np.diff(knots, axis=-1) * ((heights[..., :-1] + heights[..., 1:]) * 0.5), axis=-1)
    if np.any(heights < 0) or np.any(area <= 0) or not np.isfinite(area).all():
        raise ValueError(f'{NAME}: expected nonnegative heights with positive finite area')


def _launch(step_start, step_stop, start, stop, body_id, impulse, local_pos, knots, heights, xpos, xquat, xipos,
            end, fraction, cancelled, missed, device):
    """The kernel's ``(load, used, remaining, end, fraction, cancelled, missed)`` for one step; no event is
    cancelled now and no environment reset (the term's history carries both)."""
    _check(step_start, step_stop, start, stop, body_id, knots, heights)
    nenv, nbody = xpos.shape[:2]
    nevent, nknot = knots.shape[1:]
    if np.any(body_id < np.iinfo(np.int32).min) or np.any(body_id > np.iinfo(np.int32).max):
        raise ValueError(f'{NAME}: on the device body ids are int32; a body id is outside it')
    capacity = max(nevent, 1)
    if not nevent:
        # a table without events gets one inert event on the world body (no load, nothing used)
        nknot = max(nknot, 2)
        heights = np.ones((nenv, 0, nknot), heights.dtype)

    def table(value, fill=0):
        padded = np.full((nenv, capacity, *value.shape[2:]), fill, value.dtype)
        padded[:, :nevent] = value
        return padded

    ports = dict(step_start=step_start, step_stop=step_stop, start=table(start), stop=table(stop, 1),
                 body_id=table(body_id), impulse=table(impulse), local_pos=table(local_pos),
                 knots=table(knots) if nevent else np.broadcast_to(np.linspace(0, 1, nknot, dtype=knots.dtype),
                                                                   (nenv, 1, nknot)),
                 heights=table(heights, 1), xpos=xpos, xquat=xquat, xipos=xipos, end=end, fraction=table(fraction),
                 cancelled=table(cancelled), missed=table(missed), cancel=np.zeros((nenv, capacity), bool),
                 reset=np.zeros(nenv, bool))
    tiles = ops.launch(_kernel(int(nbody), capacity, int(nknot)), device=device,
                       **{name: np.ascontiguousarray(value) for name, value in ports.items()})
    real = xpos.dtype

    def events(name, *tail):
        return np.asarray(tiles[name]).reshape(nenv, capacity, *tail)[:, :nevent]

    return (np.asarray(tiles['xfrc_applied'], real).reshape(nenv, nbody, 6), events('used', 3).astype(real),
            events('remaining', 3).astype(real), np.asarray(tiles['end'], real).reshape(nenv),
            events('fraction').astype(real), events('cancelled').astype(bool), events('missed').astype(bool))
