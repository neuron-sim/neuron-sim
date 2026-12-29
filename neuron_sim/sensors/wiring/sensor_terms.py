"""The sensor terms: operators that ``Options`` switches on inside the step, on the raw sensordata frame.

Selecting any of them attaches the sample-and-hold schedule and declares one more step extension,
``sensor_terms``, before it. Each step the plan copies ``sensordata`` into ``sensor_raw`` after the
acceleration sensors; ``sensor_terms`` then runs every selected operator, in ``ORDER``, on that frame;
the schedule samples, delays and holds the result and copies it back into ``sensordata``. With the
model's default seconds (interval and delay zero) ``sensordata`` is the terms' output of the same step.
The terms in ``CLOCKS`` replace the schedule's sample clock: at most one of them is selected, the schedule
then samples every frame and the term holds each channel between its own samples.

A term is a module ``neuron_sim.sensors.wiring.<operator>`` with:

NAME        the operator name, which is also the ``Options`` field that selects it.
INPUTS      its state fields that the caller writes (``sim.solver("sensors").write``); the step only reads them.
            A one-shot flag (recalibrate, resample, redraw) is written by the caller and cleared by the step.
READS       (optional) base batch fields beyond ``sensor_raw`` and its state that ``advance`` reads, such as
            ``time``; the extension declares them as read-only ports. Default ``()``.
check       ``check(model, parameters)`` checks the mapping given to ``Options`` and returns the
            parameters as ``(name, array)`` pairs; it raises ``ValueError`` on a bad mapping.
fields      ``fields(model, parameters)`` returns its state fields as ``{name: (shape, kind, zero)}``.
advance     ``advance(model, data, raw, parameters, device)`` returns ``(raw, {field: array})``: the next
            frame and its changed state; it runs the operator on ``device``, the Sim's (``"reference"``: the
            NumPy reference; ``"sim"`` and ``"trn"``: its kernel, through ``ops.run`` or ``ops.build`` /
            ``ops.launch``).
initial     (optional) ``initial(model, nenv, dtype, parameters)`` returns initial arrays of its fields
            that do not start at their ``zero``.

The extension is a host stage of the step on every device. On ``"reference"`` each term runs its operator's NumPy
reference; on ``"simulator"`` each term launches its operator's kernel in the simulator, never the NumPy reference,
and the step keeps the result. On ``"trainium"`` the stage runs between the resident launches
(``plan.Implementation.host_trainium``): ``sensor_raw``, the declared reads and the terms' state are copied off the
resident batch, each term launches its operator's kernel on the NeuronCore, and the frame and the changed state are
copied back before the schedule's launch samples it.
"""

import numpy as np

from neuron_sim.runtime import layout, plan
from neuron_sim.sensors.wiring import (imu_noise_process, observation_decimator, observation_noise,
                                       sensor_availability, sensor_calibration_batch, sensor_clock_randomization,
                                       sensor_crosstalk_randomization, sensor_digitizer, sensor_drift_process)
from neuron_sim.types import Binding

SEGMENT = 'sensor_terms'
KEY = 'sensor_terms.parameters'
DEVICE = 'sensor_terms.device'
ORDER = ('sensor_calibration_batch', 'sensor_crosstalk_randomization', 'imu_noise_process', 'sensor_drift_process',
         'observation_noise', 'sensor_digitizer', 'sensor_availability', 'observation_decimator',
         'sensor_clock_randomization')
CLOCKS = ('observation_decimator', 'sensor_clock_randomization')
TERMS = {module.NAME: module for module in (sensor_calibration_batch, sensor_crosstalk_randomization,
                                            imu_noise_process, sensor_drift_process, observation_noise,
                                            sensor_digitizer, sensor_availability, observation_decimator,
                                            sensor_clock_randomization)}


def selected(options):
    """Names of the terms an ``Options`` value switches on, in ``ORDER``."""
    return tuple(name for name in ORDER if getattr(options, name, None) is not None)


def clock(options):
    """The selected term that replaces the schedule's sample clock, or None."""
    return next((name for name in CLOCKS if getattr(options, name, None) is not None), None)


def configure(model, options):
    """Check the selected terms on ``model`` and return ``((name, parameters), ...)`` in ``ORDER``."""
    return tuple((name, TERMS[name].check(model, getattr(options, name))) for name in selected(options))


def _specs(model, terms):
    specs, inputs, reads = [], set(), {}
    for name, parameters in terms:
        module = TERMS[name]
        for field, (shape, kind, zero) in module.fields(model, dict(parameters)).items():
            specs.append(layout.FieldSpec(field, shape, kind, 'advance', field, zero=zero))
        inputs.update(module.INPUTS)
        reads.update(dict.fromkeys(getattr(module, 'READS', ())))
    return tuple(specs), inputs, tuple(reads)


def extension(model, terms, device):
    """Declare the ``sensor_terms`` extension for ``configure``'s result on ``device`` (the Sim's internal device
    code, ``"reference"``, ``"sim"`` or ``"trn"``); the schedule declares ``sensor_raw``."""
    specs, inputs, reads = _specs(model, terms)
    names = tuple(spec.name for spec in specs)
    binding = Binding(SEGMENT, ('sensor_raw', *reads, *names),
                      ('sensor_raw', *(name for name in names if name not in inputs)))
    selection = ', '.join(name for name, _ in terms)

    def build(model, G=1):
        raise NotImplementedError(f'sensors options: {selection} run in the host stage sensor_terms on every '
                                  'device; they have no resident program')

    def run(model, data):
        raw = data.sensor_raw
        updates = {}
        for name, parameters in model.stat[KEY]:
            raw, changed = TERMS[name].advance(model, data, raw, dict(parameters), model.stat[DEVICE])
            for field, value in changed.items():
                target = getattr(data, field)
                updates[field] = np.asarray(value).astype(target.dtype, copy=False).reshape(target.shape)
        raw = np.asarray(raw).astype(data.sensor_raw.dtype, copy=False).reshape(data.sensor_raw.shape)
        return data.replace(sensor_raw=raw, **updates)

    return plan.StepExtension(binding, 'advance', specs, static_config=((KEY, terms), (DEVICE, device)),
                              implementation=plan.Implementation(binding, run, build, host=True,
                                                                 host_trainium=True))


def initial(model, data):
    """Initial arrays of the declared term state, by field name, for ``launcher.bind_batch``."""
    arrays = {}
    for name, parameters in model.stat.get(KEY, ()):
        start = getattr(TERMS[name], 'initial', None)
        if start is not None:
            arrays.update(start(model, data.nenv, data.dtype, dict(parameters)))
    return arrays


def declared(model):
    """The declared ``sensor_terms`` extension of a model, or None."""
    return next((item for item in plan.declarations(model)
                 if isinstance(item, plan.StepExtension) and item.binding.segment == SEGMENT), None)
