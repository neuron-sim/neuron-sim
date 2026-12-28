"""Launch an MPM kernel without an array-level entry (a ``ports`` operator) from the host glue.

:func:`launch` builds the operator's kernel with the sizes of its ``build`` and runs it on the Sim's device with
``ops.launch``, one array per input port. The glue passes its arrays by port name, as the NumPy reference takes them
(the environment axis first); a value the reference broadcasts is broadcast here to the port's tile:

- an array with the environment axis first and the tile's elements per environment is passed as it is;
- a scalar, to every element of every environment;
- one value per environment, ``(nenv,)`` or ``(nenv, width)``, to every row of the environment's tile;
- one table without the environment axis (the tile's size, or one row of it), to every environment.

The outputs come back as ``{port: (nenv, rows, width)}`` in the kernel's physical dtype; :func:`shaped` gives them
the shape and dtype of the reference's arrays.

:func:`call` takes the inputs in the order of the kernel's input ports, which for these operators is the order of
the reference's arguments, and returns a record of the output ports, which are the fields of the reference's
result, in their order. :func:`stage` is the call of a host-advance stage: the NumPy reference on ``'reference'``,
the kernel through :func:`call` on a device.
"""

from collections import namedtuple
from functools import cache

import numpy as np

from neuron_sim import ops

__all__ = ['call', 'launch', 'own_batches', 'records', 'shaped', 'stage']


def _port(name, value, nenv, rows, width):
    """``value`` with the environment axis first and the tile's elements per environment.

    An array that has them already is passed as it is (a kernel with its own ``batches`` checks or broadcasts the
    arrays the reference takes); a broadcast one is ``(nenv, rows, width)`` without the axes of length 1.
    """
    array = np.asarray(value)
    size = rows * width
    shape = (nenv, *(length for length in (rows, width) if length != 1))
    if array.ndim and array.shape[0] == nenv and array.size == nenv * size:
        return array
    if array.ndim == 0:
        return np.broadcast_to(array, shape)
    if array.shape[0] == nenv and array.size == nenv * width:
        return np.broadcast_to(array.reshape(nenv, 1, width), (nenv, rows, width)).reshape(shape)
    if array.size == size:
        return np.broadcast_to(array.reshape(1, rows, width), (nenv, rows, width)).reshape(shape)
    if array.size == width:
        return np.broadcast_to(array.reshape(1, 1, width), (nenv, rows, width)).reshape(shape)
    raise ValueError(f'port {name}: an array of shape {array.shape} does not fill the tile ({rows}, {width}) of '
                     f'{nenv} environments')


def _inputs(kernel):
    return tuple(kernel.reads if kernel.input_names is None else kernel.input_names)


def _run(kernel, device, nenv, ports):
    tiles = {port: tuple(shape[2:]) for port, shape in zip(_inputs(kernel), kernel.shapes, strict=True)}
    arrays = {port: _port(port, ports[port], nenv, *tile) for port, tile in tiles.items()}
    return ops.launch(kernel, device=device, **arrays)


def launch(name, device, nenv, sizes, ports):
    """Run the kernel of ``name`` built with ``sizes`` on ``device`` (``'sim'`` or ``'trn'``); ``{output: array}``.

    ``ports`` holds one value per input port of the kernel (see the module docstring for broadcasting).
    """
    return _run(ops.build(name, **sizes), device, nenv, ports)


@cache
def _record(names):
    return namedtuple('Outputs', names)


def call(name, device, nenv, sizes, *inputs, **like):
    """The kernel of ``name`` built with ``sizes`` on ``inputs`` (one per input port, in port order), on ``device``.

    Returns a record of the output ports in their order; the outputs named in ``like`` take its shapes and dtypes
    (:func:`shaped`), the others stay ``(nenv, rows, width)``.
    """
    kernel = ops.build(name, **sizes)
    names = _inputs(kernel)
    if len(inputs) != len(names):
        raise TypeError(f'{name}: {len(inputs)} inputs for the {len(names)} input ports {names}')
    outputs = _run(kernel, device, nenv, dict(zip(names, inputs, strict=True)))
    outputs.update(shaped(outputs, **like))
    writes = tuple(kernel.writes if kernel.output_names is None else kernel.output_names)
    return _record(writes)(**{port: outputs[port] for port in writes})


def stage(step, name, inputs, extra=(), sizes=None, **like):
    """``name`` on the device of ``step`` (an ``advance.Step``).

    On ``'reference'`` the NumPy reference's result of ``(*inputs, *extra)``; on a device :func:`call` of the
    kernel built with ``sizes`` (default: ``nnode``, ``nparticle`` and ``nneighbor`` of the step's stencil) on
    ``inputs``, with the outputs named in ``like`` shaped like them.
    """
    if step.device == 'reference':
        return ops.reference(name)(*inputs, *extra)
    frame = step.frame
    if sizes is None:
        sizes = dict(nnode=step.nnode, nparticle=frame.node_index.shape[1], nneighbor=frame.node_index.shape[2])
    return call(name, step.device, len(frame.particle_mass), sizes, *inputs, **like)


def shaped(outputs, **like):
    """``{name: output}`` with each output given the shape and dtype of ``like[name]``: an array, or a
    ``(shape, dtype)`` pair. A boolean output takes the kernel's integer flags as ``!= 0``."""
    result = {}
    for name, reference in like.items():
        shape, dtype = reference if isinstance(reference, tuple) else (np.shape(reference), reference.dtype)
        value = np.asarray(outputs[name]).reshape(shape)
        result[name] = value != 0 if np.dtype(dtype) == np.bool_ else value.astype(dtype, copy=False)
    return result


def grid_update(step, mass, momentum, force=None, gravity=None, floor=0.0):
    """``mpm_grid_update`` on the device of ``step``: the grid velocity of ``mass`` and ``momentum`` after ``force``
    and ``gravity`` over the step's dt (zero when not given), ``momentum``'s shape; ``floor`` is the node mass floor
    (``mpm_grid_update.static.mass_floor``)."""
    force = np.zeros_like(momentum) if force is None else force
    gravity = np.zeros_like(step.gravity) if gravity is None else gravity
    extra = (floor,) if floor else ()
    result = stage(step, 'mpm_grid_update', (mass, momentum, force, gravity, step.dt), extra,
                   {'nnode': mass.shape[1], 'mass_floor': float(floor)}, velocity=momentum)
    return result if step.device == 'reference' else result.velocity


def advect(step, position, velocity, valid):
    """``mpm_particle_advection`` on the device of ``step``: ``position`` moved by ``velocity`` over the step's dt
    where ``valid``."""
    result = stage(step, 'mpm_particle_advection', (position, velocity, step.dt, valid),
                   sizes={'nparticle': position.shape[1]}, position_next=position)
    return result if step.device == 'reference' else result.position_next


def own_batches(kernel, device, nenv, ports, **like):
    """Launch ``kernel``, whose ``batches`` takes the reference's arrays as they are (it broadcasts and checks them
    itself, a scalar ``dt`` included), on ``device`` with ``ports`` by name; returns the outputs named in ``like``
    shaped as :func:`shaped` does.

    Each output tile is put back into one row per environment of its batch as ``ops.launch`` does it: the
    ``(128, G, ...)`` tile of a kernel that packs G environments per partition, or the stored rows of a kernel
    that spreads one environment over P partitions (``kernel.placement(port).join``, with the tail of the input
    port of the same name when there is one)."""
    from types import SimpleNamespace

    from neuron_sim.ops import adapters
    from neuron_sim.runtime import executor

    wide = getattr(kernel, 'partitions', 1) != 1
    chunks = {name: [] for name in kernel.writes}
    with executor.using(device) as scope:
        for batch in kernel.batches(SimpleNamespace(nenv=nenv, **ports)):
            outputs = kernel.simulate_batch(*batch)
            for name, tile in zip(kernel.writes, outputs if isinstance(outputs, tuple) else (outputs,), strict=True):
                if wide:
                    host = ports.get(name)
                    chunks[name].append(adapters._join(kernel, name, tile, None if host is None else np.asarray(host)))
                else:
                    chunks[name].append(adapters._per_environment(tile, kernel.G))
    if device == 'trn' and not scope.launches:
        raise ops.DeviceUnavailable(f'{kernel.segment}: device="trainium" was asked for but no kernel launch reached '
                                    'the device')
    return shaped({name: np.concatenate(parts)[:nenv] for name, parts in chunks.items()}, **like)


def records(name, device, sizes, ports, targets):
    """The kernel of ``name`` built with ``sizes``, on ``device``, for an operator whose input ports are the fields of
    its reference's arguments (records flattened into their fields) and whose output ports are the fields of its
    reference's result, flattened the same way.

    ``ports`` maps every input port of the kernel's ``reads`` to an array with the environment axis first and the
    shape the reference takes; a port the kernel leaves out (an empty field) is not launched. ``targets`` holds one
    ``(shape, dtype)`` per port of the kernel's ``writes``. Returns the outputs in ``writes`` order with those shapes
    and dtypes (a boolean takes the kernel's flags as ``!= 0``); an output the kernel does not write (an empty
    field) is an array of zeros of its target shape.
    """
    kernel = ops.build(name, **sizes)
    outputs = ops.launch(kernel, device=device, **{port: np.ascontiguousarray(ports[port]) for port in _inputs(kernel)})
    result = []
    for port, (shape, dtype) in zip(kernel.writes, targets, strict=True):
        if port not in outputs:
            result.append(np.zeros(shape, dtype))
            continue
        value = np.asarray(outputs[port]).reshape(shape)
        result.append(value != 0 if np.dtype(dtype) == np.bool_ else value.astype(dtype, copy=False))
    return tuple(result)
