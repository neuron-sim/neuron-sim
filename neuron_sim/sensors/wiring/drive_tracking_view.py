"""Tracking statistics of drive commands against the drives' lengths: ``sim.query("drive_tracking_view", ...)``.

The sample stream is the simulation's ``actuator_length``, one sample per actuator at ``data.time`` (the
quantity a position drive tracks); ``samples`` replaces it with the caller's own ``DriveEvents``.
``commands`` is the caller's ``DriveEvents`` of new targets since the previous call (default none).
``band`` and ``hold`` are required; ``state`` is the ``state`` of the previous result (the caller carries
it) and ``reset`` drops rows before ingestion. Samples must advance strictly per drive: query once per
step. The query runs on the simulation's ``device``: on ``"cpu"`` the NumPy reference, on ``"simulator"`` and
``"trainium"`` the operator's kernel, built per drive count and event capacity (the new commands plus the
longest queue of pending commands in ``state``, and the samples), bound with its ``bind`` and launched on its
ports.
"""

from functools import lru_cache

import numpy as np

from neuron_sim import ops
from neuron_sim.sensors.observation.drive_tracking_view.reference import DriveEvents
from neuron_sim.sensors.wiring import _frames

NAME = 'drive_tracking_view'


@lru_cache(maxsize=32)
def _kernel(nu, command_slots, sample_slots):
    return ops.build(NAME, nu, command_slots=command_slots, sample_slots=sample_slots)


def run(time, actuator_length, device, band, hold, commands=None, samples=None, state=None, reset=False):
    nenv, nu = actuator_length.shape
    dtype = actuator_length.dtype
    if samples is None:
        samples = DriveEvents(np.tile(np.arange(nu, dtype=np.int32), (nenv, 1)),
                              np.repeat(time.astype(dtype)[:, None], nu, axis=1), actuator_length)
    if commands is None:
        commands = DriveEvents(np.zeros((nenv, 0), np.int32), np.zeros((nenv, 0), dtype), np.zeros((nenv, 0), dtype))
    if device == 'reference':
        return ops.run(NAME, commands, samples, nu, band=band, hold=hold, state=state, reset=reset, device=device)
    kernel_module = ops.locate(NAME, 'kernel')
    if not nu:
        real, entries = np.empty((nenv, 0), np.float32), np.empty((nenv, 0), object)
        return kernel_module.TrackingView(kernel_module.TrackingState(*(real,) * 6, entries, entries.copy()),
                                          entries.copy())
    pending = 0 if state is None else max((len(queue) for queue in np.ravel(state.pending)), default=0)
    kernel = _kernel(int(nu), int(commands.value.shape[1]) + pending, max(int(samples.value.shape[1]), 1))
    data = kernel_module.bind(kernel, commands, samples, band=band, hold=hold, state=state, reset=reset)
    return kernel_module.unpack(data.replace(**_frames.outputs(kernel, data, device)))
