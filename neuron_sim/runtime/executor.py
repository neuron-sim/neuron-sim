"""Standalone kernel launches: one built kernel, one physical batch, in the NKI simulator or on a core.

Status: both branches run in tests. Every simulator test of a kernel launched through ``Kernel.simulate_batch``
takes the simulator branch; ``tests/support/chip_rerun.py`` runs the simulator tests of an operator again
inside ``using('trn')`` (``tests/chip/<topic>``), which takes the device branch on a Trainium core.

``Kernel.simulate_batch`` delegates to :func:`launch`, so every simulator launch passes through the
simulator branch of this module, those of the simulation step on ``'sim'`` included. Only the device
step bypasses it: stepping a ``Sim`` on the device keeps its state resident and goes through
``neuron_sim.runtime.device``. The device branch exists so that a kernel which is not a stage of the
step (an operator called by name) can be launched on a Trainium core as well as in the simulator.

How it is used::

    from neuron_sim.runtime import executor

    with executor.using('trn') as scope:
        velocity = kernel_role.pbd_velocity_recovery(dt, before, after, inv_mass, valid)
    scope.launches            # how many launches the block sent through launch()

Inside the block every call of :func:`launch` runs on the selected device. :func:`launch` is the
body of ``Kernel.simulate_batch`` in ``neuron_sim.runtime.conv``, the single method
through which the array-level entry functions, ``Kernel.simulate`` and the host loops of local
plans launch a kernel. Outside any block, and inside ``using('sim')``, :func:`launch` is the plain
simulator call, ``nki.simulate(kernel.function)(*args)``.

What the device branch relies on:

1. ``Kernel.simulate_batch`` delegates to :func:`launch`. A kernel that launches in another way
   never reaches this module and keeps running in the simulator whatever ``using`` selected.
   ``Scope.launches`` stays at zero in that case; ``neuron_sim.ops`` checks it and refuses to
   return a simulator result as a device result.
2. ``runtime.device._compile(kernel)`` returns ``(model, sources, targets)``: the loaded program,
   a map from its input keys to the kernel's input port names and a map from its output keys to
   the output port names. ``model.input_tensors_info[key]`` and ``model.output_tensors_info[key]``
   expose ``size`` (bytes), ``shape`` and ``dtype``. ``runtime.device._runtime()`` returns the
   device runtime module and its session, or raises ``RuntimeError`` when no device is usable.
   Copies to and from the device go through ``Sim._buffers(recorder).write(array=, name=, core=)``
   and ``.read(tensor)``, the same private buffer view ``runtime.device`` uses for its uploads;
   with a plain dictionary as the recorder it counts bytes and copies in that dictionary.
3. The arguments are the physical input tiles in the order of the kernel's input ports, with the
   shapes and dtypes the kernel was built for, as ``Kernel.batches`` produces them. An argument
   whose byte size or dtype differs from the compiled program's input is refused.
4. An output tensor read back from the device takes the shape the kernel declared for it
   (``_Executable.output_shapes``), the shape the simulator returns for the same output; the loaded
   program itself reports its tensors with contiguous axes merged.
5. The return form. The simulator returns whatever the kernel function returns: one array, or a
   tuple (a kernel function with one output may return a 1-tuple). ``runtime.device._compile``
   records the form the compiler traced (``returns_tuple`` of the executable), and this module
   returns the outputs in that form. A kernel object may set ``returns_tuple`` to True or False to
   say otherwise; with neither, it returns a tuple unless the kernel has exactly one output port.
6. A device tensor is released by the device runtime when its handle is dropped. Nothing is
   freed explicitly here.

Known limits:

- Every launch uploads its inputs and downloads its outputs. This is for calling one operator,
  not for stepping a simulation.
- One core (core 0) and no sharding.
- A kernel compiled with an in-place output (an input key ending in ``.must_alias_input``) is
  refused; such kernels need resident execution.
- Compiled programs are cached per ``Kernel.build_key`` for the life of the process. A unit whose
  ``build`` is not cached makes a new kernel function on every call and is compiled every time.
- Six kernels call the simulator themselves instead of ``Kernel.simulate_batch`` and never
  reach this module: ``cloth_step_entry``, ``constraint_limit_joint``, ``constraint_limit_tendon``,
  ``fem_cloth_advance``, ``raster_setup`` (its own ``simulate``) and ``ray``.
- Some array-level entry functions run a stage through ``conv.run_segment``. Inside
  ``using('trn')`` the launches of that stage go to the device, while
  the information ``conv`` returns for it still says ``"executed": "simulator"``. The launch
  count of the :class:`Scope` is right; that record is not.
- The selected device lives in a context variable. A thread started inside a ``using`` block
  does not inherit it and launches in the simulator.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from threading import Lock

import numpy as np

from neuron_sim.runtime.device_names import canonical

DEVICES = ('sim', 'trn')


class Scope:
    """The device one ``using`` block selected and the number of launches it has performed."""

    def __init__(self, device):
        self.device = device
        self.launches = 0


_SCOPE = ContextVar('neuron_sim_standalone_launch', default=None)
_LOCK = Lock()
_COMPILED = {}
_TRANSFERS = {'bytes_in': 0, 'uploads': 0, 'bytes_out': 0, 'downloads': 0}


def current():
    """Return the device standalone kernels launch on in the current context: ``'sim'`` or ``'trn'``."""
    scope = _SCOPE.get()
    return 'sim' if scope is None else scope.device


@contextmanager
def using(device):
    """Launch the standalone kernels of the block on ``'sim'`` or ``'trn'``; yields the block's :class:`Scope`.

    The long names ``'simulator'`` and ``'trainium'`` are accepted too.
    """
    device = canonical(device)
    if device not in DEVICES:
        raise ValueError(f'a standalone kernel is launched on one of {DEVICES}, not {device!r}')
    scope = Scope(device)
    token = _SCOPE.set(scope)
    try:
        yield scope
    finally:
        _SCOPE.reset(token)


def launch(kernel, *args):
    """Launch one physical batch of ``kernel`` and return its outputs.

    ``args`` are the input tiles in the order of the kernel's input ports. In the simulator the
    result is exactly what ``nki.simulate(kernel.function)(*args)`` returns. On the device it is
    the downloaded output arrays in the order of the kernel's output ports, as one array or as a
    tuple (see point 5 of the module docstring).
    """
    scope = _SCOPE.get()
    if scope is not None and scope.device == 'trn':
        outputs = _launch_on_device(kernel, args)
    else:
        import nki

        outputs = nki.simulate(kernel.function)(*args)
    if scope is not None:
        scope.launches += 1
    return outputs


def transfers():
    """Return a copy of the byte and call counters of all standalone device launches of this process."""
    return dict(_TRANSFERS)


def _compiled(kernel):
    """Compile ``kernel`` for the device once per build key and return ``(model, sources, targets)``."""
    from neuron_sim.runtime import device as adapter

    key = kernel.build_key
    with _LOCK:
        if key not in _COMPILED:
            _COMPILED[key] = adapter._compile(kernel)
        return _COMPILED[key]


def _launch_on_device(kernel, args):
    from neuron_sim.runtime import device as adapter
    from neuron_sim.sim import Sim

    runtime, session = adapter._runtime()
    buffers = Sim._buffers(_TRANSFERS)
    executable = _compiled(kernel)
    model, sources, targets = executable
    # The loaded program reports its tensors with contiguous axes merged; the kernel declared the shapes.
    declared = {targets[key]: shape for key, shape in getattr(executable, 'output_shapes', {}).items()}
    # The ports the compile bound to the kernel function's tensors (``device._input_ports``), in argument order.
    reads = getattr(executable, 'ports', None)
    if reads is None:
        reads = kernel.reads if kernel.input_names is None else kernel.input_names
    writes = kernel.writes if kernel.output_names is None else kernel.output_names
    arrays = dict(zip(reads, args, strict=True))

    uploaded, inputs = {}, {}
    for key, name in sources.items():
        if key.endswith('.must_alias_input'):
            raise NotImplementedError(f'{kernel.segment}: a kernel with an in-place output needs resident execution')
        info = model.input_tensors_info[key]
        physical = np.ascontiguousarray(arrays[name])
        if physical.nbytes != info.size or physical.dtype != np.dtype(info.dtype):
            raise ValueError(f'{kernel.segment}: input {name} is {physical.nbytes} bytes of {physical.dtype}; '
                             f'the compiled kernel expects {info.size} bytes of {np.dtype(info.dtype)}')
        if name not in uploaded:
            uploaded[name] = buffers.write(array=physical, name=name, core=adapter._CORE)
        inputs[key] = uploaded[name].tensor_ref

    results, outputs = {}, {}
    for key, name in targets.items():
        info = model.output_tensors_info[key]
        ref = session.allocate_tensor(size=info.size, core_id=adapter._CORE, name=name)
        results[name] = runtime.NrtpyTensor(ref, tuple(info.shape), np.dtype(info.dtype), name)
        outputs[key] = results[name].tensor_ref

    session.execute(model.model_ref, inputs, outputs)

    values = tuple(_declared(buffers.read(results[name]), declared.get(name)) for name in writes)
    as_tuple = getattr(kernel, 'returns_tuple', None)
    if as_tuple is None:
        as_tuple = getattr(executable, 'returns_tuple', None)
    if as_tuple is None:
        as_tuple = len(values) != 1
    return values if as_tuple else values[0]


def _declared(array, shape):
    """``array`` read back from the device with the shape the kernel declared for it (same bytes)."""
    array = np.asarray(array)
    if shape is None or array.shape == tuple(shape):
        return array
    if array.size != int(np.prod(shape)):
        raise RuntimeError(f'an output of {array.size} elements cannot take the declared shape {tuple(shape)}')
    return array.reshape(shape)
