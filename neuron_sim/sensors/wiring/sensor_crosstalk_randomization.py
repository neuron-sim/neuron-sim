"""``Options(sensor_crosstalk_randomization=...)``: randomized crosstalk between sensordata channels.

Parameters: ``groups`` (integer ``[C, C]``, the gain group of each destination/source link, -1 for no link
and on the diagonal), ``limits`` (``[G, 2]``, the gain interval of each group), ``bounds`` (one
``(lower, upper)`` pair or ``[C, 2]``, the sensor range) and optionally ``enabled`` (boolean ``[C, C]``,
default every link). Every channel gets itself plus the linked channels times their group gain, clipped
to its range; a sum over a nonfinite source is zero.

State: ``sensor_crosstalk_gains`` (per group), ``sensor_crosstalk_saturated`` and ``sensor_crosstalk_valid``
(per channel). The caller writes ``sensor_crosstalk_samples`` (per group, in ``[0, 1]``, zero at first);
the step only reads them. ``sensor_crosstalk_resample`` (per group, true at first and after a reset)
draws the gains of those groups from the samples on the next step; the step clears it once used.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.sensors.wiring import _frames

NAME = 'sensor_crosstalk_randomization'
REQUIRED = ('groups', 'limits', 'bounds')
INPUTS = ('sensor_crosstalk_samples',)


def check(model, parameters):
    from neuron_sim.errors import OptionsError

    parameters = _frames.mapping(NAME, parameters, REQUIRED, ('enabled',))
    count = model.nsensordata
    groups = np.asarray(parameters['groups'])
    if groups.dtype.kind not in 'iu':
        raise OptionsError(f'sensors Options.{NAME}: {NAME}: groups is an integer')
    limits = np.asarray(parameters['limits'], np.float64)
    if limits.ndim != 2 or not len(limits):
        raise OptionsError(f'sensors Options.{NAME}: {NAME}: limits is one (low, high) pair per group')
    values = {'groups': _frames.per_channel(NAME, 'groups', groups, count, (count,), dtype=np.int64),
              'limits': _frames.per_channel(NAME, 'limits', limits, len(limits), (2,)),
              'bounds': _frames.per_channel(NAME, 'bounds', parameters['bounds'], count, (2,)),
              'enabled': _frames.per_channel(NAME, 'enabled', parameters.get('enabled', True), count, (count,),
                                             dtype=np.bool_)}
    dtype = model.dtype
    _frames.checked(NAME, lambda: ops.reference(NAME)(
        np.zeros((1, count), dtype), values['groups'], values['limits'].astype(dtype),
        np.zeros((1, len(limits)), dtype), values['bounds'].astype(dtype), enabled=values['enabled']))
    return _frames.frozen(values)


def fields(model, parameters):
    frame, groups = (model.nsensordata,), (len(parameters['limits']),)
    return {'sensor_crosstalk_gains': (groups, 'real', 0), 'sensor_crosstalk_saturated': (frame, 'bool', 0),
            'sensor_crosstalk_valid': (frame, 'bool', 0), 'sensor_crosstalk_samples': (groups, 'real', 0),
            'sensor_crosstalk_resample': (groups, 'bool', 1)}


def advance(model, data, raw, parameters, device):
    dtype = raw.dtype
    reading, saturated, valid, _, gains = ops.run(
        NAME, raw, parameters['groups'], parameters['limits'].astype(dtype), data.sensor_crosstalk_samples,
        parameters['bounds'].astype(dtype), enabled=parameters['enabled'], state=data.sensor_crosstalk_gains,
        resample=data.sensor_crosstalk_resample, device=device)
    return reading, {'sensor_crosstalk_gains': gains, 'sensor_crosstalk_saturated': saturated,
                     'sensor_crosstalk_valid': valid,
                     'sensor_crosstalk_resample': np.zeros_like(data.sensor_crosstalk_resample)}
