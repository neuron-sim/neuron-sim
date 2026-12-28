"""Per-episode joint and DOF load use against two-sided ratings: ``sim.query("joint_load_envelope", ...)``.

The load is the simulation's ``qfrc_actuator`` (generalized actuator force per DOF); ``load`` replaces it
with the caller's ``(nenv, nv)`` array. ``positive`` and ``negative`` are the ``(nv,)`` rating magnitudes
(required; cast to the state precision). The joints are the model's ``jnt_dofadr``. Keywords: ``dt``
(default the model timestep), ``valid``, ``reset_ids`` and ``state`` (the previous result: the caller
carries it). ``valid`` defaults to the axes whose load is finite: an axis whose load is NaN or infinite
(its environment's state blew up) contributes zero and breaks its streak in its own row, and the other
environments are read as usual. An explicit ``valid`` must cover only finite loads, else ValueError. The
query runs on the simulation's ``device``: on ``"cpu"`` the NumPy reference, on ``"simulator"`` and
``"trainium"`` the operator's kernel, built once per DOF count and joint layout, bound with its ``bind`` and
launched on its ports; the result is a ``JointLoadEnvelope`` on every device.
"""

from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from neuron_sim import ops
from neuron_sim.sensors.observation.joint_load_envelope.reference import JointLoadEnvelope, LoadView
from neuron_sim.sensors.wiring import _frames

NAME = 'joint_load_envelope'


@lru_cache(maxsize=32)
def _kernel(nv, jnt_dofadr):
    return ops.build(NAME, (nv, jnt_dofadr))


def _flat(state):
    """The kernel's history fields (``time``, ``dof_<metric>``, ``joint_<metric>``) of a ``JointLoadEnvelope``."""
    if state is None:
        return None
    fields = {'time': state.time}
    for level in ('dof', 'joint'):
        for name, value in getattr(state, level)._asdict().items():
            fields[f'{level}_{name}'] = value
    return SimpleNamespace(**fields)


def run(qfrc_actuator, jnt_dofadr, opt, device, positive, negative, load=None, dt=None, valid=None, reset_ids=(),
        state=None):
    load = qfrc_actuator if load is None else load
    dtype = load.dtype
    if valid is None:
        valid = np.isfinite(load)
    dt = opt.timestep if dt is None else dt
    positive, negative = np.asarray(positive, dtype), np.asarray(negative, dtype)
    if device == 'reference':
        return ops.run(NAME, load, positive, negative, jnt_dofadr, dt, valid=valid, reset_ids=reset_ids, state=state,
                       device=device)
    offsets = np.asarray(jnt_dofadr)
    if offsets.ndim != 1 or (offsets.size and offsets.dtype.kind not in 'iu'):
        raise ValueError('expected integer jnt_dofadr vector')
    kernel = _kernel(int(load.shape[1]), tuple(int(offset) for offset in offsets))
    data = ops.locate(NAME, 'kernel').bind(load, positive, negative, offsets, dt, valid=valid, reset_ids=reset_ids,
                                           state=_flat(state))
    history = _frames.outputs(kernel, data, device)

    def field(name):
        # a model without DOFs launches the clock only; its (nenv, 0) histories are those bound
        return history[name] if name in history else getattr(data, name)

    level = {part: LoadView(*(field(f'{part}_{name}') for name in LoadView._fields)) for part in ('dof', 'joint')}
    return JointLoadEnvelope(field('time'), level['dof'], level['joint'])
