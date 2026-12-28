"""Actuator power and signed work per actuator group on the current state: ``sim.query("actuator_work_view", ...)``.

Binds ``actuator_moment``, ``qvel`` and ``actuator_force`` of the simulation. These belong to one frame
after ``sim.forward()``; right after ``sim.step()`` the velocity is the integrated one. Keywords:
``group_ids`` (one group index per actuator, default all in group 0), ``ngroup`` (default the largest
index plus one), ``dt`` (elapsed time, default the model timestep), ``old_work`` (the ``next_work`` of the
previous result: the caller carries the ledger) and ``reset`` (boolean per environment).
The query runs on the simulation's ``device``: on ``"cpu"`` the NumPy reference, on ``"simulator"`` and
``"trainium"`` the operator's kernel, built once per DOF count and group mapping, bound with its ``bind`` and
launched on its ports.
"""

from functools import lru_cache

import numpy as np

from neuron_sim import ops
from neuron_sim.sensors.wiring import _frames

NAME = 'actuator_work_view'


@lru_cache(maxsize=32)
def _kernel(nv, group_ids, ngroup):
    return ops.build(NAME, nv=nv, group_ids=np.asarray(group_ids, np.intp), ngroup=ngroup)


def run(actuator_moment, qvel, actuator_force, opt, device, group_ids=None, ngroup=None, dt=None, old_work=None,
        reset=None):
    ids = np.zeros(actuator_force.shape[1], np.intp) if group_ids is None else np.asarray(group_ids)
    if ngroup is None:
        ngroup = int(ids.max()) + 1 if ids.size else 1
    dt = opt.timestep if dt is None else dt
    if device == 'reference':
        return ops.run(NAME, actuator_moment, qvel, actuator_force, ids, ngroup, dt, old_work, reset=reset,
                       device=device)
    if (ids.shape != (actuator_force.shape[1],) or (ids.size and ids.dtype.kind not in 'iu')
            or np.any(ids >= ngroup)):
        raise ValueError('expected one integer group index in [0, ngroup) per output')
    kernel = _kernel(int(qvel.shape[1]), tuple(int(value) for value in ids), int(ngroup))
    data = kernel.bind(actuator_moment, qvel, actuator_force, dt, old_work, reset=reset)
    return kernel.unpack(data.replace(**_frames.outputs(kernel, data, device)))
