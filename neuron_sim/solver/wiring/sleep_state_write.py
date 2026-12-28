"""Binds the bodies of the sleep advance to sleep_state_write and writes the stepped bodies back."""

import numpy as np

from neuron_sim import ops
from neuron_sim.solver.sleep.sleep_commit.reference import SleepState


def run(sim, xpos, xquat, qvel, qacc_warmstart, sleeping, quiet_time, fixed, edges, valid, qacc, *,
        selected, pose=None, orientation=None, twist=None, record_valid=None, acceleration=None):
    """Write external poses and twists into sleep bodies, then step only the islands they touch.

    ``selected`` is ``(nenv, nbody, 3)``: per body, write the centre-of-mass position (``pose``),
    the wxyz orientation (``orientation``), the world twist, linear then angular (``twist``).
    Unselected values may be omitted. ``record_valid`` (default every body) disables records;
    ``acceleration`` (default the advance's ``qacc`` input) is the fresh world acceleration of the
    touched islands. The step length is the model timestep. Writes the advanced pose, twist, warm
    start, sleep flag and quiet time of the whole batch and returns the operator's
    ``StateWriteResult``. The operator runs on the Sim's device: its NumPy reference on ``"cpu"``, its kernel
    on ``"simulator"``.
    """
    shape = sleeping.shape
    selected = np.broadcast_to(np.asarray(selected, bool), (*shape, 3)).copy()
    record_valid = np.ones(shape, bool) if record_valid is None else np.broadcast_to(
        np.asarray(record_valid, bool), shape).copy()

    def given(value, current):
        if value is None:
            return current.copy()
        return np.broadcast_to(np.asarray(value, current.dtype), current.shape).copy()

    result = ops.run(
        'sleep_state_write', SleepState(xpos, xquat, qvel, qacc_warmstart, sleeping), quiet_time, ~fixed, edges, valid,
        record_valid=record_valid, selected=selected, xpos=given(pose, xpos), xquat=given(orientation, xquat),
        qvel=given(twist, qvel), qacc=given(acceleration, qacc), dt=sim._model.opt.timestep, device=sim._device)
    advanced = result.advanced
    sim.solver('solver').write(xpos=advanced.xpos, xquat=advanced.xquat, qvel=advanced.qvel,
                               qacc_warmstart=advanced.qacc_warmstart, sleeping=advanced.sleeping,
                               quiet_time=result.quiet_time)
    return result
