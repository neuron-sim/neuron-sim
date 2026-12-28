"""``Options(sensor_calibration_batch=...)``: temperature-dependent calibration of three-axis sensors.

Parameters: ``sensors`` (one sensor or a sequence of three-axis sensors, by name or id; S of them; a
scene short name works as in ``sim.sensor``),
``group`` (a scalar or one integer per named sensor, indexing the G calibration groups) and ``original``
(a mapping of the group calibration: ``matrix [G,3,3]``, ``reference [G]`` and ``zero``, ``offset_slope``,
``gain``, ``gain_slope [G,3]``). The named sensors' sensordata spans get the calibrated readings, a triad
that is not finite is zeroed; every other channel passes through.

State: ``sensor_calibration_state_<name>`` (each calibration array per environment, starting at
``original``) and ``sensor_calibration_valid`` (per named sensor). The caller writes
``sensor_calibration_temperature`` (one temperature per named sensor, zero at first) and
``sensor_calibration_replacement_<name>`` (starting at ``original``); the step only reads them. Writing
``sensor_calibration_recalibrate`` (per group) loads the replacement and ``sensor_calibration_restore``
the original before the next reading (restore wins); the step clears both once used.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.sensors.wiring import _frames

NAME = 'sensor_calibration_batch'
REQUIRED = ('sensors', 'group', 'original')
CALIBRATION = ('matrix', 'reference', 'zero', 'offset_slope', 'gain', 'gain_slope')
_TAILS = dict(matrix=(3, 3), reference=(), zero=(3,), offset_slope=(3,), gain=(3,), gain_slope=(3,))
INPUTS = ('sensor_calibration_temperature', *(f'sensor_calibration_replacement_{name}' for name in CALIBRATION))


def check(model, parameters):
    from neuron_sim.errors import OptionsError

    parameters = _frames.mapping(NAME, parameters, REQUIRED)
    named = parameters['sensors']
    named = (named,) if isinstance(named, (str, int, np.integer)) else list(named)
    if not named:
        raise OptionsError(f'sensors Options.{NAME}: {NAME}: sensors names no sensor')
    spans = np.stack([_frames.sensor(NAME, model, value) for value in named])
    if len(np.unique(spans[:, 0])) != len(spans):
        raise OptionsError(f'sensors Options.{NAME}: {NAME}: a sensor is named twice')
    spans.setflags(write=False)
    original = _frames.mapping(f'{NAME} original', parameters['original'], CALIBRATION)
    reference = np.asarray(original['reference'], np.float64)
    if reference.ndim != 1 or not len(reference):
        raise OptionsError(f'sensors Options.{NAME}: {NAME}: original reference is one temperature per group')
    count = len(reference)
    values = {'spans': spans,
              'group': _frames.per_channel(NAME, 'group', parameters['group'], len(spans), dtype=np.int64)}
    for name, tail in _TAILS.items():
        values[f'original_{name}'] = _frames.per_channel(NAME, f'original {name}', original[name], count, tail)
    zero = np.zeros((1, len(spans), 3), model.dtype)
    _frames.checked(NAME, lambda: ops.reference(NAME)(zero, zero[..., 0], values['group'],
                                                      _original(values, model.dtype)))
    return _frames.frozen(values)


def _original(parameters, dtype):
    return {name: parameters[f'original_{name}'].astype(dtype) for name in CALIBRATION}


def fields(model, parameters):
    sensors, groups = len(parameters['spans']), len(parameters['original_reference'])
    result = {}
    for name in CALIBRATION:
        shape = (groups, *_TAILS[name])
        result[f'sensor_calibration_state_{name}'] = (shape, 'real', 0)
        result[f'sensor_calibration_replacement_{name}'] = (shape, 'real', 0)
    result.update({'sensor_calibration_valid': ((sensors,), 'bool', 0),
                   'sensor_calibration_temperature': ((sensors,), 'real', 0),
                   'sensor_calibration_recalibrate': ((groups,), 'bool', 0),
                   'sensor_calibration_restore': ((groups,), 'bool', 0)})
    return result


def initial(model, nenv, dtype, parameters):
    arrays = {}
    for name, value in _original(parameters, dtype).items():
        for prefix in ('state', 'replacement'):
            arrays[f'sensor_calibration_{prefix}_{name}'] = np.repeat(value[None], nenv, axis=0)
    return arrays


def advance(model, data, raw, parameters, device):
    spans = parameters['spans']
    state = {name: getattr(data, f'sensor_calibration_state_{name}') for name in CALIBRATION}
    replacement = {name: getattr(data, f'sensor_calibration_replacement_{name}') for name in CALIBRATION}
    reading, valid, calibration = ops.run(
        NAME, raw[:, spans], data.sensor_calibration_temperature, parameters['group'],
        _original(parameters, raw.dtype), state=state, replacement=replacement,
        recalibrate=data.sensor_calibration_recalibrate, restore=data.sensor_calibration_restore, device=device)
    result = raw.copy()
    result[:, spans] = reading
    changed = {f'sensor_calibration_state_{name}': value for name, value in calibration.items()}
    changed.update({'sensor_calibration_valid': valid,
                    'sensor_calibration_recalibrate': np.zeros_like(data.sensor_calibration_recalibrate),
                    'sensor_calibration_restore': np.zeros_like(data.sensor_calibration_restore)})
    return result, changed
