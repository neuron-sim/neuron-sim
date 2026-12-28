"""Shared pieces of the in-step sensor terms: parameter mappings checked once, one value per channel."""

from collections.abc import Mapping

import numpy as np

from neuron_sim.types import SensorType


def mapping(operator, parameters, required, optional=()):
    """Check the parameter mapping given as ``Options(<operator>=...)`` and return a plain copy."""
    from neuron_sim.errors import InvalidTypeError, OptionsError

    if not isinstance(parameters, Mapping):
        raise InvalidTypeError(f'sensors Options.{operator}: {operator} is a mapping of its parameters, '
                               f'not {type(parameters).__name__}')
    missing = [name for name in required if name not in parameters]
    unknown = sorted(set(parameters) - set(required) - set(optional))
    if missing or unknown:
        raise OptionsError(f'sensors Options.{operator}: {operator}: missing parameters {missing}, unknown {unknown}')
    return dict(parameters)


def per_channel(operator, name, value, count, tail=(), dtype=np.float64):
    """``value`` broadcast to ``(count, *tail)`` as a read-only array: a scalar (or one ``tail``) for every channel."""
    from neuron_sim.errors import OptionsError

    array = np.asarray(value)
    if dtype is np.bool_ and array.dtype != np.bool_:
        raise OptionsError(f'sensors Options.{operator}: {operator}: {name} is boolean')
    if np.issubdtype(dtype, np.integer) and array.dtype.kind not in 'iu':
        raise OptionsError(f'sensors Options.{operator}: {operator}: {name} is an integer')
    try:
        array = np.array(np.broadcast_to(array, (count, *tail)), dtype)
    except ValueError:
        raise OptionsError(f'sensors Options.{operator}: {operator}: {name} has shape {np.shape(value)}; expected '
                           f'{(count, *tail)} or a value that broadcasts to it') from None
    array.setflags(write=False)
    return array


def sensor_index(names, name_sensoradr, value):
    """The id of the sensor named ``value``: the full name, or a scene short name as ``sim.sensor`` takes it.

    In a Scene every entity sensor is named ``<entity>/<name>``; ``"gyro"`` finds ``"drone/gyro"`` when
    exactly one sensor ends with ``/gyro``. A missing name raises ValueError ``no sensor named ...``; a short
    name that several entities share raises ValueError listing the full names to choose from.
    """
    from neuron_sim.errors import UnknownNameError
    from neuron_sim.sim import name_index

    blob = np.asarray(names).tobytes()
    table = []
    for address in np.asarray(name_sensoradr).reshape(-1).tolist():
        end = blob.find(b'\0', address)
        table.append(blob[address:end if end >= 0 else len(blob)].decode('utf-8'))
    try:
        return name_index(table, 'sensor', value)
    except UnknownNameError as error:
        if value and any(full.endswith(f'/{value}') for full in table):
            raise ValueError(str(error)) from None
        raise ValueError(f'no sensor named {value!r}; {error}') from None


def sensor(operator, model, value, kind=None):
    """The sensordata indices of one three-axis sensor (of ``kind`` when given), by name or id.

    A name is the full model name or, in a Scene, the short name without the entity prefix when exactly one
    sensor has it (as ``sim.sensor`` takes it).
    """
    from neuron_sim.errors import InvalidTypeError, OptionsError

    if isinstance(value, str):
        try:
            index = sensor_index(model.names, model.name_sensoradr, value)
        except ValueError as error:
            raise OptionsError(f'sensors Options.{operator}: {operator}: {error}') from None
    elif isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        index = int(value)
        if not 0 <= index < model.nsensor:
            raise OptionsError(f'sensors Options.{operator}: {operator}: sensor id {index} out of range')
    else:
        raise InvalidTypeError(f'sensors Options.{operator}: {operator}: a sensor is a name or an id, not '
                               f'{type(value).__name__}')
    if int(model.sensor_dim[index]) != 3:
        raise OptionsError(f'sensors Options.{operator}: {operator}: sensor {value!r} has '
                           f'{int(model.sensor_dim[index])} '
                           'values, not three')
    if kind is not None and int(model.sensor_type[index]) != kind:
        raise OptionsError(f'sensors Options.{operator}: {operator}: sensor {value!r} is not a '
                           f'{SensorType(kind).name} sensor')
    address = int(model.sensor_adr[index])
    return np.arange(address, address + 3)


def checked(operator, call):
    """Run the operator once on a zero frame so that a bad parameter is refused when options attach."""
    from neuron_sim.errors import OptionsError

    try:
        call()
    except ValueError as error:
        raise OptionsError(f'sensors Options.{operator}: {operator}: {error}') from None


def frozen(values):
    """Parameters as sorted ``(name, array)`` pairs, kept in the model's static configuration."""
    return tuple(sorted(values.items()))


def element_ids(kind, value, count, model=None):
    """Body (or site, ...) ids of ``value`` as an ``intp`` array of the same shape, checked against ``count``.

    ``value`` is an integer id, a name, or a sequence or array of them. A name is resolved with
    ``neuron_sim.sim.element_id`` on ``model`` (the full name, or a scene short name that exactly one element
    has). Raises ``OutOfRangeError`` (an IndexError) for an id outside ``[0, count)``, so ``-1`` never reads
    the last element; ``InvalidTypeError`` (a TypeError) for a bool, a float or a name without a model; and
    ``UnknownNameError`` (a KeyError) for a name the model does not have.
    """
    from neuron_sim.errors import InvalidTypeError, OutOfRangeError

    count = int(count)

    def out_of_range(index):
        return OutOfRangeError(f'{kind} id {index} out of range; the model has {count} of that kind')

    def one(item):
        if isinstance(item, (bool, np.bool_)):
            raise InvalidTypeError(f'a {kind} is given by name or integer id, got {type(item).__name__}')
        if isinstance(item, str):
            if model is None:
                raise InvalidTypeError(f'a {kind} is given by integer id here, got the name {item!r}')
            from neuron_sim.sim import element_id
            index = element_id(model, kind, item)
            if not 0 <= index < count:
                raise out_of_range(index)
            return index
        if isinstance(item, (int, np.integer)):
            index = int(item)
            if not 0 <= index < count:
                raise out_of_range(index)
            return index
        raise InvalidTypeError(f'a {kind} is given by name or integer id, got {type(item).__name__}')

    if isinstance(value, np.ndarray) and value.dtype.kind in 'iu':
        if value.size:
            low, high = int(value.min()), int(value.max())
            if low < 0 or high >= count:
                raise out_of_range(low if low < 0 else high)
        return value.astype(np.intp)
    if isinstance(value, (str, bool, np.bool_, int, np.integer)):
        return np.asarray(one(value), np.intp)
    if isinstance(value, np.ndarray) and value.dtype.kind not in 'OUS':
        raise InvalidTypeError(f'{kind} ids are integers or names, got an array of dtype {value.dtype}')
    try:
        items = np.asarray(value, dtype=object)
    except (TypeError, ValueError):
        raise InvalidTypeError(f'a {kind} is given by name or integer id, got {type(value).__name__}') from None
    if items.ndim == 0:
        return np.asarray(one(items.item()), np.intp)
    return np.array([one(item) for item in items.reshape(-1).tolist()], np.intp).reshape(items.shape)


_KERNELS = {}


def kernel(key, factory):
    """The kernel ``factory()`` builds for ``key`` (the operator and its build arguments), built once per process."""
    if key not in _KERNELS:
        _KERNELS[key] = factory()
    return _KERNELS[key]


def launch(built, device, ports, outputs):
    """Launch a built kernel on ``device`` with ``ports`` (``{port: array}``, environment axis first).

    ``outputs`` is ``{output port: (shape, dtype)}``: each output comes back from its physical tile in that
    logical shape and dtype.
    """
    from neuron_sim import ops

    tiles = ops.launch(built, device=device, **ports)
    return {name: np.asarray(tiles[name]).reshape(shape).astype(dtype, copy=False)
            for name, (shape, dtype) in outputs.items()}


def outputs(built, data, device):
    """Launch ``built`` on ``device`` with the input ports of ``data``, a bound frame (one field per port, the
    environment axis first, as the kernel's ``bind`` packs it); return ``{written field: array}`` in the shape
    and dtype of the frame's field of the same name, as ``Kernel.simulate`` gives them back."""
    from neuron_sim.ops.adapters import port_names

    reads, writes = port_names(built)
    return launch(built, device, {name: getattr(data, name) for name in reads},
                  {name: (np.shape(getattr(data, name)), np.asarray(getattr(data, name)).dtype) for name in writes})
