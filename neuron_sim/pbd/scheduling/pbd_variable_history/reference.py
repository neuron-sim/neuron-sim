"""Variable-duration XPBD substeps with material-bound distance history."""

import numpy as np

from neuron_sim.pbd.scheduling.pbd_frame_history.reference import FrameHistory, FrameStep, _bindings, pbd_frame_history


def _retain_material(history, constraint_id, compliance, active, reset):
    shape = (len(active), len(history.endpoints))
    if (history.valid.shape != shape or history.valid.dtype != np.bool_
            or history.constraint_id.shape != shape or history.constraint_id.dtype.kind not in 'iu'
            or history.compliance.shape != shape):
        raise ValueError('incompatible history layout')
    retained = np.zeros(shape, bool)
    previous = _bindings(history.constraint_id, history.valid & ~reset[:, None])
    ids = np.broadcast_to(constraint_id, active.shape)
    for env, slot in zip(*np.nonzero(active), strict=True):
        old = previous[env].get(int(ids[env, slot]))
        if old is not None and history.compliance[env, old] == compliance[env, slot]:
            retained[env, old] = True
    return history._replace(valid=retained)


def pbd_variable_history(timestep, position, velocity, acceleration, inv_mass, rest_length, compliance,
                         endpoints, valid, constraint_valid, iterations, constraint_id, *,
                         history: FrameHistory | None = None, reset=None) -> FrameStep:
    """Advance one substep of duration timestep; pass the previous FrameHistory to resume.

    As in pbd_frame_history, IDs are unique per environment and endpoints
    are unordered shared pairs. Only identical rest length and compliance
    retain force. Thus the frame solver's seed is half the force-preserving
    lambda_old * (h_new / h_old)**2 over the largest number of claimed rows
    at a movable node of the row (see pbd_frame_history), with no
    soft-material conversion.
    It applies the seed once before sequential sweeps. A boolean (E,) reset
    discards incoming history only; particle state comes from the caller.
    Zero sweeps predict and recover velocity but export no bindings.
    """
    if reset is None:
        reset = np.zeros(len(position), bool)
    if reset.shape != (len(position),) or reset.dtype != np.bool_:
        raise ValueError('expected (E,) boolean reset mask')
    if history is not None and iterations:
        shape = (len(position), len(endpoints))
        if (constraint_id.shape not in ((len(endpoints),), shape) or constraint_id.dtype.kind not in 'iu'
                or compliance.shape != shape or constraint_valid.shape != shape or constraint_valid.dtype != np.bool_):
            raise ValueError('incompatible constraint layout')
        if (endpoints.shape != (shape[1], 2) or endpoints.dtype.kind not in 'iu'
                or np.any(endpoints < 0) or np.any(endpoints >= position.shape[1])):
            raise ValueError('expected in-range particle pairs')
        active = constraint_valid & valid[:, endpoints].all(axis=-1)
        history = _retain_material(history, constraint_id, compliance, active, reset)
    return pbd_frame_history(timestep, position, velocity, acceleration, inv_mass, rest_length, compliance,
                             endpoints, valid, constraint_valid, iterations, constraint_id,
                             history=history, warm_start=history is not None)
