"""``disturbance_envelope`` before every step: step-averaged disturbance pulses added to ``xfrc_applied``."""

from neuron_sim import ops
from neuron_sim.rigid.wiring.term_state import per_env


def entry(*, time, opt, xpos, xquat, xipos, xfrc_applied, user, load, device,
          start, stop, body_id, local_pos, local_end, force, torque, knots=None, values=None):
    """Add this step's average of every pulse to ``xfrc_applied``; return the total, the overlap mask and the history.

    The step is ``[time, time + timestep)``. ``start`` and ``stop`` are absolute times. Tables are
    ``(N, ...)`` (the same in every environment) or ``(nenv, N, ...)``; ``knots`` and ``values`` are
    both None (unit rectangles, the default) or both ``(N, K)`` tables. ``user`` and ``load`` are the term's history.
    """
    nenv, dtype = xfrc_applied.shape[0], xfrc_applied.dtype
    if knots is not None:
        knots = per_env(knots, nenv, 2, dtype)
    if values is not None:
        values = per_env(values, nenv, 2, dtype)
    # the history container of the role that runs: the reference's (shared with disturbance_event) on cpu, the
    # kernel's own on simulator and trainium
    history = (ops.reference('disturbance_event', 'DisturbanceHistory') if device == 'reference'
               else ops.locate('disturbance_envelope', 'kernel').DisturbanceHistory)(user, load)
    total, overlapping, history = ops.run(
        'disturbance_envelope', time, opt.timestep, per_env(start, nenv, 1, dtype), per_env(stop, nenv, 1, dtype),
        per_env(body_id, nenv, 1), per_env(local_pos, nenv, 2, dtype), per_env(local_end, nenv, 2, dtype),
        per_env(force, nenv, 2, dtype), per_env(torque, nenv, 2, dtype), xpos, xquat, xipos, xfrc_applied,
        history, knots=knots, values=values, device=device)
    return {'xfrc_applied': total, 'overlapping': overlapping, 'user': history.user, 'load': history.disturbance}
