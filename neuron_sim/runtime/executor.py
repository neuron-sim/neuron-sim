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
- Compiled programs are cached per ``Kernel.build_key`` for the life of the process. The key compares
  the kernel function by what its trace reads (``program_key``): a unit whose ``build`` is not
  cached makes a new kernel function on every call and is compiled once, unless the function closes
  over a value that is compared by identity (an object that is no dataclass, the engine ``Model``).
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

import dataclasses
import enum
import functools
import marshal
import types
import weakref
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Lock, RLock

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
    """Compile ``kernel`` for the device once per build key and return ``(model, sources, targets)``.

    The build key compares the kernel function by what its trace reads (``program_key``), so an operator
    that makes a new kernel function on every call launches the program compiled for the first.
    """
    from neuron_sim.runtime import device as adapter

    key = kernel.build_key
    with _LOCK:
        if key not in _COMPILED:
            _COMPILED[key] = adapter._compile(kernel)
        executable = _COMPILED[key]
    allocations = getattr(kernel, '_allocations', None)
    allocated = getattr(executable, 'sbuf_allocated', None)
    if isinstance(allocations, dict) and allocated is not None:
        allocations.setdefault(key, allocated)
    return executable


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


# ----------------------------------------------------------------------------------------------- program keys
#
# The program a kernel function traces, as a hashable key: equal for two functions that trace the same program.
#
# ``conv.Kernel.build_key`` names the compiled program of a kernel, and every compile cache of the device path is keyed
# by it (the standalone launches of this module, the resident segments and leaves of ``runtime.device`` and
# ``runtime.launcher``). Many operators make their ``nki.jit`` function inside ``build`` and do not cache the build
# (``drive_slew.run`` calls ``build(nu)``; ``tgs_compliance`` builds per call), so each call makes a new function.
# Keyed by the function object, every such call compiled and loaded the program again: on the chip about 1.5 s a
# compile, every step of a host stage. :func:`program_key` keys the function by what its trace reads instead: its code, its
# module globals, its defaults and the content of every value it closes over, and the options of the ``nki.jit``
# object around it.
#
# What is compared by content (:func:`structure`): scalars by type and bits; containers of plain values by their
# ``marshal`` bytes (fast; a tuple of thousands of emitted ops); other tuples, lists, dicts and sets item by item in
# iteration order; numpy arrays, scalars and dtypes by dtype, shape and bytes; functions as above; dataclass instances
# (the ``nki.jit`` object) by type and every field. Classes, modules, enum members, code objects and builtins are
# themselves. Everything else is kept by identity (:class:`Same`, which holds the object, so its ``id`` is never
# reused while a key exists): the engine ``Model`` (a Sim keeps one, and its ``stat`` table is filled after build), an
# object that is no dataclass, and a value that contains itself. Identity is what the key held before for the whole
# function, so a value kept by identity can only make two builds miss each other, never match wrongly.
#
# The key is a :class:`ProgramKey`: the content above with its hash computed once, interned so that equal contents give
# one object while any holds it. Every launch hashes its kernel's build key (the resident caches and the allocation
# table of ``runtime.device``); a bare content tuple of a fused step is thousands of nested tuples, rehashed on each
# lookup, which cost the 16-chip bench 11-12% of its rate (12/29, c09031ba). :func:`program_key` also keeps the key of
# each function object it has seen (by a weak reference, so neither the function nor its key is kept alive), so a
# function is walked once, however many kernels carry it.

_SCALARS = frozenset((type(None), bool, int, float, complex, str, bytes))
_PLAIN = (tuple, list, dict, set, frozenset)
_UNSET = ('unset field',)


class Same:
    """``value`` compared by identity, held so that its ``id`` stays its own while the key lives."""

    __slots__ = ('value',)

    def __init__(self, value):
        self.value = value

    def __eq__(self, other):
        return isinstance(other, Same) and other.value is self.value

    def __hash__(self):
        return id(self.value)

    def __repr__(self):
        return f'Same({type(self.value).__qualname__} at {id(self.value):#x})'


class ProgramKey:
    """The :func:`structure` of a kernel function with its hash computed once; equal contents compare equal.

    :func:`program_key` returns one object for equal contents while any is alive, so a cache lookup with the key of a
    kept kernel compares by identity and never walks the content."""

    __slots__ = ('content', 'hash', '__weakref__')

    def __init__(self, content, hashed):
        self.content = content
        self.hash = hashed

    def __eq__(self, other):
        return self is other or (type(other) is ProgramKey and other.hash == self.hash and other.content == self.content)

    def __hash__(self):
        return self.hash

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def __repr__(self):
        return f'ProgramKey({self.hash:#x})'


_KEYS = {}       # hash -> weak references to the live ProgramKeys of that hash
_FUNCTIONS = {}  # id(function) -> (weak reference to the function, weak reference to its ProgramKey)
_KEYS_LOCK = RLock()


def program_key(function):
    """The key of kernel function ``function`` (an ``nki.jit`` object or a plain function): a :class:`ProgramKey` of
    its :func:`structure`, walked once per function object while its key is alive."""
    marker = id(function)
    known = _FUNCTIONS.get(marker)
    if known is not None and known[0]() is function:
        key = known[1]()
        if key is not None:
            return key
    key = _interned(structure(function))
    try:
        seen = weakref.ref(function, functools.partial(_forget_function, marker))
    except TypeError:  # an object without weak references is walked on every call
        return key
    _FUNCTIONS[marker] = seen, weakref.ref(key)
    return key


def _interned(content):
    hashed = hash(content)
    with _KEYS_LOCK:
        for held in _KEYS.get(hashed, ()):
            key = held()
            if key is not None and key.content == content:
                return key
        key = ProgramKey(content, hashed)
        _KEYS[hashed] = [*_KEYS.get(hashed, ()), weakref.ref(key, functools.partial(_forget_key, hashed))]
        return key


def _forget_key(hashed, held):
    with _KEYS_LOCK:
        rest = [other for other in _KEYS.get(hashed, ()) if other is not held]
        if rest:
            _KEYS[hashed] = rest
        else:
            _KEYS.pop(hashed, None)


def _forget_function(marker, seen):
    known = _FUNCTIONS.get(marker)
    if known is not None and known[0] is seen:
        del _FUNCTIONS[marker]


def structure(value, active=None):
    """A hashable key of ``value``, equal for two values a kernel trace cannot tell apart (see the comment above
    :class:`Same`)."""
    kind = type(value)
    if kind in _SCALARS:
        if kind is float:
            return kind, np.float64(value).tobytes()
        if kind is complex:
            return kind, np.complex128(value).tobytes()
        return kind, value
    if isinstance(value, (type, types.ModuleType, types.CodeType, types.BuiltinFunctionType, enum.Enum)):
        return value
    if isinstance(value, np.dtype):
        return 'dtype', value.str, value.descr if value.fields else None
    if isinstance(value, (np.ndarray, np.generic)) and np.asarray(value).dtype != object:
        array = np.asarray(value)
        return kind, array.dtype.str, array.shape, np.ascontiguousarray(array).tobytes()
    if kind in _PLAIN and _plain(value):
        # version 2 writes no back-references, so equal plain values give equal bytes; the bytes load back into the
        # value with its types, so unequal values never give equal bytes
        return 'marshal', marshal.dumps(value, 2)
    active = set() if active is None else active
    marker = id(value)
    if marker in active:
        return Same(value)
    active.add(marker)
    try:
        return _composite(value, kind, active)
    finally:
        active.discard(marker)


def _composite(value, kind, active):
    from neuron_sim.types import Model

    if kind in _PLAIN or (isinstance(value, tuple) and hasattr(value, '_fields')):
        if kind is dict:
            return kind, tuple((structure(name, active), structure(item, active)) for name, item in value.items())
        return kind, tuple(structure(item, active) for item in value)
    if isinstance(value, types.FunctionType):
        # not the function's attributes: the compilers keep their caches there (``_nki_compile_cache``)
        cells = tuple(structure(cell.cell_contents, active) if _filled(cell) else _UNSET
                      for cell in value.__closure__ or ())
        return (kind, value.__code__, Same(value.__globals__), cells, structure(value.__defaults__, active),
                structure(value.__kwdefaults__, active))
    if isinstance(value, types.MethodType):
        return kind, structure(value.__func__, active), structure(value.__self__, active)
    if isinstance(value, functools.partial):
        return kind, structure(value.func, active), structure(value.args, active), structure(value.keywords, active)
    if dataclasses.is_dataclass(value) and not isinstance(value, Model):
        # every field, those the dataclass leaves out of its comparison too
        return kind, tuple((item.name, structure(getattr(value, item.name, _UNSET), active))
                           for item in dataclasses.fields(value))
    return Same(value)


def _plain(value):
    """True when ``value`` holds only exact scalars and exact containers: what ``marshal`` writes with its type.
    (It writes any other object with the buffer protocol, a numpy array, as bare bytes.)"""
    stack, mutable = [value], set()
    pop, extend = stack.pop, stack.extend
    while stack:
        item = pop()
        kind = type(item)
        if kind is tuple or kind is frozenset:
            extend(item)
        elif kind is list or kind is set or kind is dict:
            # only a mutable container can contain itself
            if id(item) in mutable:
                return False
            mutable.add(id(item))
            extend(item.values() if kind is dict else item)
            if kind is dict:
                extend(item.keys())
        elif kind not in _SCALARS:
            return False
    return True


def _filled(cell):
    """False for a closure cell whose variable is not assigned yet."""
    try:
        cell.cell_contents  # noqa: B018 - reading it is the test
    except ValueError:
        return False
    return True
