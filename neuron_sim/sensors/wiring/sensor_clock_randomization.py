"""``Options(sensor_clock_randomization=...)``: per-device sensor clocks with random offset and rate error.

It replaces the sample clock of the sensor schedule: the schedule takes every frame (so ``interval`` must
be left unset; ``delay`` still applies) and each sensor refreshes its channels only in the frames where
its clock ticks, holding them otherwise. A clock advances over each step's interval ``(time - timestep,
time]`` (``time`` after the step) at its own rate and ticks at ``frequency``.

Parameters: ``frequency`` (a scalar or ``[G]``, samples per local second; G clocks), ``groups`` (a scalar
or one integer per model sensor: its clock) and optionally ``bounds`` (broadcast to ``[G, 2, 2]``:
``(low, high)`` of the start offset in seconds, then of the fractional frequency error; default zero).

State, per clock: ``sensor_clock_local_time``, ``sensor_clock_rate``, ``sensor_clock_phase``,
``sensor_clock_sequence`` (ticks so far), ``sensor_clock_last_local`` and ``sensor_clock_last_sim`` (time
of the last tick, NaN before the first); per sensor ``sensor_clock_count`` (ticks in the last step); per
channel ``sensor_clock_held``. The caller writes ``sensor_clock_samples`` (``[G, 2]`` in ``[0, 1]``, zero
at first); the step only reads them. ``sensor_clock_redraw`` (per clock, true at first and after a reset)
restarts those clocks from the samples on the next step; the step clears it once used.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.sensors.models.sensor_clock_randomization.reference import SensorClockState
from neuron_sim.sensors.wiring import _frames

NAME = 'sensor_clock_randomization'
REQUIRED = ('frequency', 'groups')
INPUTS = ('sensor_clock_samples',)
READS = ('time',)
CLOCK = ('local_time', 'rate', 'phase', 'sequence', 'last_local', 'last_sim')


def check(model, parameters):
    from neuron_sim.errors import OptionsError

    parameters = _frames.mapping(NAME, parameters, REQUIRED, ('bounds',))
    frequency = np.atleast_1d(np.asarray(parameters['frequency'], np.float64))
    if frequency.ndim != 1:
        raise OptionsError(f'sensors Options.{NAME}: {NAME}: frequency is a scalar or one value per clock')
    size = len(frequency)
    owner = np.empty(model.nsensordata, np.int64)
    for sensor, (address, width) in enumerate(zip(model.sensor_adr, model.sensor_dim, strict=True)):
        owner[int(address):int(address) + int(width)] = sensor
    owner.setflags(write=False)
    values = {'frequency': _frames.per_channel(NAME, 'frequency', frequency, size),
              'groups': _frames.per_channel(NAME, 'groups', parameters['groups'], model.nsensor, dtype=np.int64),
              'bounds': _frames.per_channel(NAME, 'bounds', parameters.get('bounds', 0), size, (2, 2)),
              'owner': owner}
    dtype = model.dtype
    _frames.checked(NAME, lambda: ops.reference(NAME)(
        np.zeros(1, dtype), model.opt.timestep, values['frequency'], values['groups'],
        samples=np.zeros((1, size, 2), dtype), bounds=values['bounds']))
    return _frames.frozen(values)


def fields(model, parameters):
    clocks = (len(parameters['frequency']),)
    result = {f'sensor_clock_{name}': (clocks, 'uint64' if name == 'sequence' else 'real', 0) for name in CLOCK}
    result.update({'sensor_clock_count': ((model.nsensor,), 'int', 0),
                   'sensor_clock_held': ((model.nsensordata,), 'real', 0),
                   'sensor_clock_samples': ((*clocks, 2), 'real', 0), 'sensor_clock_redraw': (clocks, 'bool', 1)})
    return result


def initial(model, nenv, dtype, parameters):
    shape = (nenv, len(parameters['frequency']))
    return {f'sensor_clock_{name}': np.full(shape, np.nan, dtype) for name in ('last_local', 'last_sim')}


def advance(model, data, raw, parameters, device):
    dtype = raw.dtype
    state = SensorClockState(*(getattr(data, f'sensor_clock_{name}').astype(np.int64 if name == 'sequence'
                                                                              else dtype) for name in CLOCK))
    dt = model.opt.timestep
    result = ops.run(NAME, data.time - dt, dt, parameters['frequency'].astype(dtype), parameters['groups'],
                     state=state, samples=data.sensor_clock_samples, bounds=parameters['bounds'].astype(dtype),
                     reset=data.sensor_clock_redraw, device=device)
    refresh = result.count[:, parameters['owner']] > 0
    held = np.where(refresh, raw, data.sensor_clock_held)
    changed = {f'sensor_clock_{name}': value for name, value in zip(CLOCK, result.state, strict=True)}
    changed.update({'sensor_clock_count': result.count, 'sensor_clock_held': held,
                    'sensor_clock_redraw': np.zeros_like(data.sensor_clock_redraw)})
    return held, changed
