"""Ordered, scoped SSA plans over G=1 DeviceData. No host-array executor.

A plan's leaves either all use one partition per environment (the default) or all span the same P partitions
per environment (``conv.Kernel.partitions``); the program then launches once per 128 / P environments and
every value carries the :class:`~neuron_sim.runtime.layout.Placement` its leaves read and write.
"""

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from math import prod
from time import perf_counter

import numpy as np

from neuron_sim.runtime import layout
from neuron_sim.runtime import conv as _conv, device as _device
from neuron_sim.types import Model


@dataclass(frozen=True)
class Tensor:
    """Logical per-environment tail and physical HBM dtype.

    ``placement`` says how one environment's value is stored (:class:`~neuron_sim.runtime.layout.Placement`);
    the default stores one row per environment in batches of 128 rows. A value of a leaf that spans P
    partitions per environment declares the leaf's placement, for example
    ``Tensor((ntet, 9), placement=layout.Placement(P, 'wide'))``.
    """

    shape: tuple
    dtype: np.dtype = np.dtype('float32')
    placement: layout.Placement = layout.DEFAULT_PLACEMENT

    def __post_init__(self):
        if not isinstance(self.shape, tuple) or any(type(dim) is not int or dim <= 0 for dim in self.shape):
            raise ValueError(f'invalid tensor shape: {self.shape}')
        dtype = np.dtype(self.dtype)
        if dtype not in (np.dtype('float32'), np.dtype('int32')):
            raise ValueError(f'invalid HBM dtype: {dtype}')
        object.__setattr__(self, 'dtype', dtype)
        if not isinstance(self.placement, layout.Placement):
            raise ValueError(f'invalid placement: {self.placement}')
        self.placement.row_tail(self.shape)

    @property
    def rows(self):
        """HBM rows of one stored batch: 128, or ``128 / P`` for a compact value."""
        return self.placement.rows()

    @property
    def row_shape(self):
        """The tail of one stored row: ``shape``, or ``(ceil(n / P), ...)`` for a wide value."""
        return self.placement.row_tail(self.shape)

    @property
    def stored_shape(self):
        """Shape of one stored batch: ``(128, *shape)`` with the default placement."""
        return (self.rows, *self.row_shape)

    @property
    def size(self):
        return self.rows * prod(self.row_shape) * self.dtype.itemsize


def field_tensor(data, name):
    """The :class:`Tensor` field ``name`` of resident ``data`` is stored as."""
    shape, dtype = data.fields[name]
    return Tensor(shape, _device._physical_dtype(dtype), _device.placement(data, name))


@dataclass(frozen=True)
class Plan:
    """Root inputs/outputs are public fields. Children see only their explicit ports.

    A string spec denotes a version of that field; Tensor declares scratch storage.
    Outputs map external ports to local definitions. Workspace maps private values
    to reusable scope-local slots, never to input or exported storage.
    """

    inputs: dict[str, str | Tensor]
    values: dict[str, str | Tensor]
    steps: tuple['Stage', ...]
    outputs: dict[str, str]
    workspace: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Stage:
    """Port -> local name bindings. A factory builds a leaf for the effective model."""

    name: str
    target: Plan | _conv.Kernel | Callable[[Model], _conv.Kernel]
    inputs: dict[str, str]
    outputs: dict[str, str]
    model: Model | None = None
    auxiliary: dict[str, Tensor | str] = field(default_factory=dict)


@dataclass(frozen=True)
class Leaf:
    path: str
    model: Model
    kernel: _conv.Kernel
    inputs: dict[str, str]
    outputs: dict[str, str]


@dataclass(frozen=True)
class Program:
    """``partitions`` is the P every leaf shares; the program launches once per ``128 // partitions`` envs."""

    steps: tuple[Leaf, ...]
    specs: dict[str, Tensor]
    slots: dict[str, str]
    commits: dict[str, str]
    partitions: int = 1


def _fields(model):
    return model.cache((__name__, 'fields'), lambda: layout.table(model))


def _spec(model, declaration):
    if isinstance(declaration, Tensor):
        return declaration
    item = _fields(model).get(declaration)
    if item is None:
        raise ValueError(f'unknown field or untyped port: {declaration}')
    shape, _ = layout.field_shapes(item, model)
    return Tensor(shape, np.float32 if item.kind == 'real' else np.int32, layout.placement(item, model))


def _names(names):
    if any(not isinstance(name, str) or not name.isidentifier() for name in names):
        raise ValueError(f'invalid local name: {names}')


def _ports(expected, actual):
    if len(expected) != len(actual) or set(expected) != actual.keys():
        raise ValueError(f'port mismatch: expected {tuple(expected)}, got {tuple(actual)}')


def repair_of(leaf):
    """The leaf that redoes ``leaf`` in full, or None. A leaf kernel with ``repair = (flag, full)`` reads only part
    of its tables (a block schedule, ``cloth_resident._sums``) and writes in its output ``flag`` how many used rows
    that left out in each environment; ``full`` takes the same inputs and writes every other output. A runtime runs
    it on a batch whose flag is not 0 (:func:`missed`), before any later leaf reads the outputs."""
    repair = getattr(leaf.kernel, 'repair', None)
    if repair is None:
        return None
    flag, full = repair
    return replace(leaf, path=leaf.path + '/repair', kernel=full,
                   outputs={port: value for port, value in leaf.outputs.items() if port != flag})


def missed(leaf, tensors):
    """True when ``leaf``'s flag (``repair_of``) is not 0 for an environment of the batch: ``tensors(value)`` gives
    the batch's tensor of a value. The flag (128 float32 values, 512 bytes) is read from the device; the runtimes
    record its outcome as ``missed`` in the leaf's launch, not in the step's transfers of fields."""
    from neuron_sim.sim import Sim

    value = leaf.outputs[leaf.kernel.repair[0]]
    flag = Sim._buffers(dict(bytes_out=0, downloads=0)).read(tensors(value))
    return bool(np.any(np.asarray(flag) != 0))


def _check(name, actual, expected):
    if actual != expected:
        raise ValueError(f'{name}: expected {expected}, got {actual}')


def _leaf(stage, model, path, inputs, outputs, specs):
    kernel = stage.target(model) if callable(stage.target) else stage.target
    if not isinstance(kernel, _conv.Kernel) or kernel.G != 1:
        raise ValueError(f'{path}: expected G=1 device leaf')
    reads = kernel.reads if kernel.input_names is None else kernel.input_names
    writes = kernel.writes if kernel.output_names is None else kernel.output_names
    _ports(reads, inputs)
    _ports(writes, outputs)
    fields = _fields(model)
    _ports((set(reads) | set(writes)) - fields.keys(), stage.auxiliary)
    for mapping in (inputs, outputs):
        for port, value in mapping.items():
            _check(f'{path}.{port}', specs[value], _spec(model, stage.auxiliary.get(port, port)))
            _check(f'{path}.{port} placement', kernel.placement(port), specs[value].placement)
    for port, shape, dtype in zip(reads, kernel.shapes, kernel.dtypes, strict=True):
        spec = specs[inputs[port]]
        if not shape or any(dim <= 0 for dim in shape):
            raise ValueError(f'{path}.{port}: invalid physical shape {shape}')
        _check(port, (shape[0], prod(shape[1:]), np.dtype(dtype)), (spec.rows, prod(spec.row_shape), spec.dtype))
    return Leaf(path, model, kernel, inputs, outputs)


def build(model, plan):
    """Expand in declaration order. An input and output overlap during a launch."""
    steps, specs, slots = [], {}, {}

    def expand(node, current, prefix, incoming, outgoing, ancestors):
        if id(node) in ancestors:
            raise ValueError(f'{prefix}: recursive plan')
        _names((*node.inputs, *node.values, *node.outputs, *node.workspace.values()))
        _ports(node.inputs, incoming)
        _ports(node.outputs, outgoing)
        exports = {local: outgoing[port] for port, local in node.outputs.items()}
        if len(exports) != len(outgoing) or not exports.keys() <= node.values.keys():
            raise ValueError(f'{prefix}: outputs must export distinct local definitions')
        if node.inputs.keys() & node.values.keys() or not node.workspace.keys() <= node.values.keys() - exports.keys():
            raise ValueError(f'{prefix}: invalid workspace or input shadow')
        names = dict(incoming)
        for name, declaration in node.inputs.items():
            _check(name, specs[names[name]], _spec(current, declaration))
        for name, declaration in node.values.items():
            key = names[name] = exports.get(name, prefix + name)
            spec = _spec(current, declaration)
            _check(key, specs.setdefault(key, spec), spec)
            if name in node.workspace:
                slots[key] = prefix + '$' + node.workspace[name]
            else:
                slots.setdefault(key, key)
        defined, seen = set(node.inputs), set()
        for stage in node.steps:
            _names((stage.name,))
            path = prefix + stage.name
            if stage.name in seen:
                raise ValueError(f'duplicate stage: {path}')
            seen.add(stage.name)
            if not set(stage.inputs.values()) <= defined:
                raise ValueError(f'{path}: undefined read or cyclic dependency')
            targets = set(stage.outputs.values())
            if len(targets) != len(stage.outputs) or not targets <= node.values.keys() - defined:
                raise ValueError(f'{path}: invalid target or overwrite')
            inputs = {port: names[name] for port, name in stage.inputs.items()}
            outputs = {port: names[name] for port, name in stage.outputs.items()}
            effective = current if stage.model is None else stage.model
            if not isinstance(effective, Model):
                raise ValueError(f'{path}: invalid stage model')
            if isinstance(stage.target, Plan):
                if stage.auxiliary:
                    raise ValueError(f'{path}: nested ports are declared by the child')
                expand(stage.target, effective, path + '/', inputs, outputs, (*ancestors, id(node)))
            else:
                steps.append(_leaf(stage, effective, path, inputs, outputs, specs))
            defined.update(targets)
        if missing := node.values.keys() - defined:
            raise ValueError(f'{prefix}: undefined values {missing}')

    for name, declaration in plan.inputs.items():
        specs[name] = _spec(model, declaration if isinstance(declaration, Tensor) else name)
    commits = dict(plan.outputs)
    expand(plan, model, '', {name: name for name in plan.inputs}, commits, ())
    for name, value in commits.items():
        _check(name, specs[value], _spec(model, name))
    partitions = {step.kernel.partitions for step in steps} or {1}
    if len(partitions) > 1:
        raise ValueError(f'leaves span different partitions per environment: {sorted(partitions)}')
    partitions, = partitions
    last = {name: index for index, step in enumerate(steps) for name in step.inputs.values()}
    last.update(dict.fromkeys(commits.values(), len(steps)))
    owners = {}
    for index, step in enumerate(steps):
        for value in step.outputs.values():
            slot = slots[value]
            if slot in owners:
                previous, end = owners[slot]
                _check(slot, specs[value], specs[previous])
                if end >= index:
                    raise ValueError(f'{slot}: {previous} still live at {step.path}')
            owners[slot] = value, last.get(value, index)
    return Program(tuple(steps), specs, slots, commits, partitions)


def _compile(step, specs):
    executable, sources, targets = _device._compile(step.kernel)
    for ports, mapping, metadata in ((step.inputs, sources, executable.input_tensors_info),
                                     (step.outputs, targets, executable.output_tensors_info)):
        _ports(tuple(mapping.values()), ports)
        for key, port in mapping.items():
            if key.endswith('.must_alias_input'):
                raise ValueError(f'{step.path}: in-place NEFF cannot preserve snapshots')
            info, spec = metadata[key], specs[ports[port]]
            _check(key, (info.shape[0], info.size, np.dtype(info.dtype)), (spec.rows, spec.size, spec.dtype))
    return executable, sources, targets


def _allocate(name, spec):
    runtime, session = _device._runtime()
    ref = session.allocate_tensor(size=spec.size, core_id=_device._CORE, name=name)
    return runtime.NrtpyTensor(ref, spec.stored_shape, spec.dtype, name)


class Bound:
    """Reusable on one DeviceData. Only swap public handles after all batches succeed."""

    def __init__(self, program, data):
        if not isinstance(data, _device.DeviceData):
            raise TypeError('expected resident DeviceData')
        self.program, self.data = program, data
        self.batches = len(range(0, data.nenv, _device._ROWS // getattr(program, 'partitions', 1)))
        inputs = program.specs.keys() - program.slots.keys()
        missing, handles = [], set()
        for name in inputs | program.commits.keys():
            spec = program.specs[program.commits.get(name, name)]
            _check(name, field_tensor(data, name), spec)
            _check(name, len(data.tensors[name]), self.batches)
            for batch, tensor in enumerate(data.tensors[name]):
                if tensor is None:
                    if name in inputs:
                        raise ValueError(f'{name}: input is not resident')
                    missing.append((name, batch))
                    continue
                _check(name, (tensor.shape, tensor.dtype), (spec.stored_shape, spec.dtype))
                if id(tensor.tensor_ref) in handles:
                    raise ValueError(f'{name}: aliased public storage')
                handles.add(id(tensor.tensor_ref))
        self.calls, self.storage, self.reserve = [], {}, {}
        if not self.batches:
            return
        compiled = {}
        for step in program.steps:
            key = id(step.model), id(step.kernel)
            if key not in compiled:
                compiled[key] = _compile(step, program.specs)
            self.calls.append(compiled[key])
        for value, slot in program.slots.items():
            if slot not in self.storage:
                self.storage[slot] = [_allocate(slot, program.specs[value]) for _ in range(self.batches)]
        for name, batch in missing:
            value = program.commits[name]
            self.reserve[name, batch] = _allocate(value, program.specs[value])

    def tensors(self, value):
        if value in self.program.slots:
            return self.storage[self.program.slots[value]]
        return self.data.tensors[value]

    def run(self):
        if not self.batches:
            return []
        _, session = _device._runtime()
        launches = []
        for step, (executable, sources, targets) in zip(self.program.steps, self.calls, strict=True):
            repair, full = repair_of(step), None
            for batch in range(self.batches):
                inputs = {key: self.tensors(step.inputs[port])[batch].tensor_ref for key, port in sources.items()}
                outputs = {key: self.tensors(step.outputs[port])[batch].tensor_ref for key, port in targets.items()}
                start = perf_counter()
                session.execute(executable.model_ref, inputs, outputs)
                launches.append(dict(path=step.path, batch=batch, seconds=perf_counter() - start))
                if repair is None:
                    continue
                launches[-1]['missed'] = missed(step, lambda value, batch=batch: self.tensors(value)[batch])
                if not launches[-1]['missed']:
                    continue
                full = full or _compile(repair, self.program.specs)
                executable_full, sources_full, targets_full = full
                inputs = {key: self.tensors(repair.inputs[port])[batch].tensor_ref for key, port in sources_full.items()}
                outputs = {key: self.tensors(repair.outputs[port])[batch].tensor_ref
                           for key, port in targets_full.items()}
                start = perf_counter()
                session.execute(executable_full.model_ref, inputs, outputs)
                launches.append(dict(path=repair.path, batch=batch, seconds=perf_counter() - start, repair=True))
        for (name, batch), tensor in self.reserve.items():
            if self.data.tensors[name][batch] is None:
                self.data.tensors[name][batch] = tensor
        self.reserve.clear()
        for name, value in self.program.commits.items():
            slot = self.program.slots[value]
            old = self.data.tensors[name]
            self.data.tensors[name], self.storage[slot] = self.storage[slot], old
            self.data.written.add(name)
        return launches


def bind(model, data, plan):
    return Bound(build(model, plan), data)
