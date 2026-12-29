"""Per-edge material switches for one XPBD distance step."""

import numpy as np

from neuron_sim.pbd.scheduling.pbd_frame_history.reference import FrameHistory, FrameStep, _bindings, pbd_frame_history
from neuron_sim.pbd.scheduling.pbd_compliance_switch.static import DISABLE as DISABLE
from neuron_sim.pbd.scheduling.pbd_compliance_switch.static import KEEP_FORCE as KEEP_FORCE
from neuron_sim.pbd.scheduling.pbd_compliance_switch.static import RESET as RESET


def _force_history(history, ids, keep, compliance):
    shape = (len(keep), len(history.endpoints))
    if (history.valid.shape != shape or history.valid.dtype != np.bool_
            or history.constraint_id.shape != shape or history.constraint_id.dtype.kind not in 'iu'
            or history.compliance.shape != shape or history.compliance.dtype != compliance.dtype):
        raise ValueError('incompatible history layout')
    previous = _bindings(history.constraint_id, history.valid)
    retained = np.zeros(shape, bool)
    material = history.compliance.copy()
    for env, slot in zip(*np.nonzero(keep), strict=True):
        old = previous[env].get(int(ids[env, slot]))
        if old is None:
            continue
        if not np.isfinite(material[env, old]) or material[env, old] < 0:
            raise ValueError('invalid history compliance')
        retained[env, old] = True
        material[env, old] = compliance[env, slot]
    return history._replace(valid=retained, compliance=material)


def pbd_compliance_switch(timestep, position, velocity, acceleration, inv_mass, rest_length, compliance,
                          endpoints, valid, constraint_valid, iterations, constraint_id, policy, *,
                          history: FrameHistory | None = None) -> FrameStep:
    """Advance one step with integer (E,C) policies and the preceding frame's history.

    KEEP_FORCE expresses the old binding in the new material before the
    frame solver claims it. Equal material on both sides leaves only the
    timestep scaling of lambda, including transitions to/from rigidity; the
    frame solver seeds half of it (see pbd_frame_history).
    ID, unordered endpoints and rest length must still match. RESET solves
    cold and records fresh history; DISABLE neither solves nor records.
    Zero sweeps predict and recover velocity without exporting bindings.
    """
    shape = (len(position), len(endpoints))
    if (policy.shape != shape or policy.dtype.kind not in 'iu'
            or not np.isin(policy, (KEEP_FORCE, RESET, DISABLE)).all()):
        raise ValueError('expected (E,C) integer switch policies')
    if constraint_valid.shape != shape or constraint_valid.dtype != np.bool_:
        raise ValueError('expected (E,C) boolean constraint mask')
    enabled = constraint_valid & (policy != DISABLE)
    if history is not None and iterations:
        if (endpoints.shape != (shape[1], 2) or endpoints.dtype.kind not in 'iu'
                or np.any(endpoints < 0) or np.any(endpoints >= position.shape[1])):
            raise ValueError('expected in-range particle pairs')
        if (constraint_id.shape not in ((shape[1],), shape) or constraint_id.dtype.kind not in 'iu'
                or compliance.shape != shape or valid.shape != position.shape[:2] or valid.dtype != np.bool_):
            raise ValueError('incompatible switch layout')
        keep = enabled & (policy == KEEP_FORCE) & valid[:, endpoints].all(axis=-1)
        history = _force_history(history, np.broadcast_to(constraint_id, shape), keep, compliance)
    return pbd_frame_history(timestep, position, velocity, acceleration, inv_mass, rest_length, compliance,
                             endpoints, valid, enabled, iterations, constraint_id,
                             history=history, warm_start=history is not None)
