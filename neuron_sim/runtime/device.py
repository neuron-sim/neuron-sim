"""Blocking trn2 launches. Only explicit state access crosses the HBM boundary."""

import inspect
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import cache
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from weakref import WeakKeyDictionary

import numpy as np

from neuron_sim import ops
from neuron_sim.runtime import layout, plan
from neuron_sim.runtime.accounting import Recorder
from neuron_sim.runtime.launcher import _ENVS_PER_PARTITION, _SHARDS, MissingSegment
from neuron_sim.types import Data

_ROWS = 128
_CORE = 0
_DEVICE = Path('/dev/neuron0')
_LAST_ALLOCATIONS = ContextVar('last_allocations', default=())
_standalone_transfers = Recorder()
# Host writes of each field, by the Recorder of the Sim they went through (``write``, ``writes``).
_WRITES = WeakKeyDictionary()


def topology():
    """Query the runtime allocation, not the host machine's unassigned cores."""
    _, session = _runtime()
    lnc = int(os.environ.get('NEURON_LOGICAL_NC_CONFIG', '1'))
    if lnc not in (1, 2):
        raise ValueError('trn2 requires LNC=1 or 2')

    visible = session.get_visible_neuron_core_count()
    if visible < 1:
        raise RuntimeError('no visible NeuronCores')
    return dict(lnc=lnc, visible=visible, cores_per_chip=8 // lnc)


def resolve_shards(count, info):
    """The number of cores a ``shards`` setting asks for, given ``topology()``.

    ``None`` (``ns.shards()`` with no count) means every core of one chip that is visible: the cores of the
    first chip, or every visible core when fewer than one chip's worth are visible. An explicit count is
    returned unchanged; :func:`upload` refuses one that does not fit in one visible chip.
    """
    if count is None:
        return min(info['visible'], info['cores_per_chip'])
    return count


def last_allocations():
    """Return a detached snapshot of the latest run_segment's physical launches."""
    return [dict(item) for item in _LAST_ALLOCATIONS.get()]


@cache
def _runtime():
    os.environ.setdefault('NEURON_LOGICAL_NC_CONFIG', '1')
    os.environ.update(NEURON_PLATFORM_TARGET_OVERRIDE='trn2',
                      NEURON_RT_ASYNC_EXEC_MAX_INFLIGHT_REQUESTS='0', NKI_LNC1_SHARED_HBM='0')
    try:
        import nrtpy
    except ImportError as error:
        from neuron_sim.ops import toolchain

        if (error.name or '').partition('.')[0] != 'nrtpy':
            raise RuntimeError(f'device="trainium" requires nrtpy, and importing it failed: {error}. Run python -m '
                               f'neuron_sim.ops.toolchain --require trainium') from error
        found = toolchain.problem('nrtpy') or 'nrtpy cannot be imported'
        raise ops.ToolchainMissing(
            f'device="trainium" runs the kernels through the Neuron runtime nrtpy, which cannot be imported '
            f'({error}). {found}. Install: {toolchain.install_command("trainium")}. Check with: python -m '
            f'neuron_sim.ops.toolchain --require trainium. device="simulator" or device="cpu" runs the same '
            f'model without it.', name=error.name) from error
    if not callable(getattr(nrtpy, 'get_nrtpy_singleton', None)):
        # the placeholder nrtpy from PyPI imports cleanly and holds nothing
        from neuron_sim.ops import toolchain

        found = (toolchain.problem('nrtpy')
                 or f'the nrtpy at {getattr(nrtpy, "__file__", None) or "an unknown path"} has no get_nrtpy_singleton')
        raise ops.ToolchainMissing(
            f'device="trainium" runs the kernels through the Neuron runtime nrtpy, and the nrtpy installed is not '
            f'the Neuron runtime. {found}. Install: {toolchain.install_command("trainium")}. Check with: python -m '
            f'neuron_sim.ops.toolchain --require trainium. device="simulator" or device="cpu" runs the same '
            f'model without it.', name='nrtpy')
    try:
        session = nrtpy.get_nrtpy_singleton()
    except (ImportError, OSError, RuntimeError) as error:
        raise RuntimeError(f'device="trainium" requires a working Trainium core, and the Neuron runtime could not '
                           f'open one: {error}. Check that no other process holds the NeuronCores and run '
                           f'python -m neuron_sim.ops.toolchain --require trainium') from error
    return nrtpy, session


def build_key(segment, envs_per_partition=1):
    """Return the cache key of a segment's device build.

    With one environment per partition the key is ``(__name__, segment, 'build')``, the key used before
    packing existed, so cached builds stay shared. Any other count adds the count as a fourth item.
    """
    if envs_per_partition == 1:
        return (__name__, segment, 'build')
    return (__name__, segment, 'build', envs_per_partition)


@dataclass(frozen=True)
class DeviceData(Data):
    """Logical shapes and resident physical batches, never a stale NumPy mirror.

    Every field is stored as a list of HBM tensors of ``batch_rows`` rows each. ``envs_per_partition``
    environments share one SBUF partition in a launch, so one batch holds ``128 * envs_per_partition`` rows.

    ``placements`` maps a field that spans several partitions per environment to its
    :class:`~neuron_sim.runtime.layout.Placement`; a field it omits has the default layout. Such a field is
    stored in batches of ``128 / P`` environments, each batch shaped as :func:`stored_shape` says, so its
    batch list is longer than that of a default field. See :func:`batch_envs`.
    """

    fields: dict
    tensors: dict
    spare: dict
    initial: dict = field(default_factory=dict)
    written: set = field(default_factory=set)
    workspaces: dict = field(default_factory=dict, repr=False)
    core: int = 0
    global_size: int = 0
    shards: tuple = ()
    recorder: Recorder = field(default_factory=Recorder, repr=False, compare=False)
    envs_per_partition: int = 1
    placements: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.dtype != np.float32:
            raise TypeError('device="trainium" requires float32 Data')

    @property
    def batch_rows(self):
        """Rows in each stored batch: 128 partitions times the environments packed in each."""
        return _ROWS * self.envs_per_partition


def _physical_dtype(dtype):
    return np.dtype(np.float32 if dtype.kind == 'f' else np.int32)


def placement(data, name):
    """The :class:`~neuron_sim.runtime.layout.Placement` of field ``name`` of ``data`` (default: P = 1)."""
    return getattr(data, 'placements', {}).get(name, layout.DEFAULT_PLACEMENT)


def batch_envs(data, name):
    """Environments in one stored batch of field ``name``: ``batch_rows``, or ``128 / P`` for a wide placement."""
    item = placement(data, name)
    return data.batch_rows if item.partitions == 1 else item.envs()


def stored_shape(data, name):
    """Shape of one stored batch tensor of field ``name``: ``(batch_rows, *tail)`` with the default layout."""
    tail = data.fields[name][0]
    item = placement(data, name)
    return (data.batch_rows, *tail) if item.partitions == 1 else item.hbm_shape(tail)


def _rows(data, name, envs):
    """Lay ``envs`` rows (one per environment) of field ``name`` out as stored rows."""
    item = placement(data, name)
    return envs if item.partitions == 1 else item.spread(envs)


def _envs(data, name, stored):
    """The environment rows of one stored batch of field ``name``."""
    item = placement(data, name)
    if item.partitions == 1:
        return stored
    return item.join(stored, item.envs(), data.fields[name][0])


def _placements(model, group, specs):
    """The non-default placements of ``specs`` in ``model``; refused with ``group`` (G) above 1."""
    found = {spec.name: layout.placement(spec, model) for spec in specs}
    found = {name: item for name, item in found.items() if item.partitions > 1}
    if found and group > 1:
        from neuron_sim.errors import UnsupportedSettingError

        raise UnsupportedSettingError(f'{", ".join(sorted(found))}: fields that span several partitions per '
                                      'environment need envs_per_partition 1')
    return found


def _transfer_tensor(recorder, *, tensor=None, array=None, name=None, core=0, offset=None):
    """Count completed NRT copies, using physical rather than logical bytes."""
    runtime, session = _runtime()
    if array is None:
        result = tensor.numpy()
        direction, size = 'out', result.nbytes
    else:
        physical = np.ascontiguousarray(array)
        if tensor is None:
            tensor = runtime.NrtpyTensor.from_numpy(physical, name, core_id=core)
        elif offset is None:
            tensor.write_from_numpy(physical)
        else:
            session.tensor_write_from_pybuffer(tensor.tensor_ref, physical, offset)
        result, direction, size = tensor, 'in', physical.nbytes
    if isinstance(recorder, dict):
        recorder['bytes_' + direction] += size
        recorder['uploads' if direction == 'in' else 'downloads'] += 1
    else:
        recorder.transfer(direction, size)
    return result


def _upload_batch(array, name, transfers, core=0):
    from neuron_sim.sim import Sim

    view = Sim._buffers(_standalone_transfers if transfers is None else transfers)
    return view.write(array=np.asarray(array, _physical_dtype(array.dtype)), name=name, core=core)


def _upload_local(data, batch, name, transfers):
    if transfers is None:
        transfers = data.recorder
    if data.core == _CORE:
        return _upload_batch(batch, name, transfers)
    return _upload_batch(batch, name, transfers, core=data.core)


def _input(data, name, index, transfers=None):
    batches = data.tensors[name]
    if batches[index] is None:
        if placement(data, name).partitions == 1:
            batch = np.broadcast_to(data.initial[name], stored_shape(data, name))
        else:
            # Laid out like an uploaded batch, so the padding of a wide field holds its fill.
            envs = np.broadcast_to(data.initial[name], (batch_envs(data, name), *data.fields[name][0]))
            batch = _rows(data, name, envs)
        batches[index] = _upload_local(data, batch, name, transfers)
    return batches[index]


def upload(model, data, transfers=None, *, write_only=()):
    """Place host Data on the device, split across the cores of the ``shards`` setting.

    The ``envs_per_partition`` setting in force now fixes the batch size of the placed state for its lifetime.
    ``envs_per_partition`` above 1, or more than one core, with topic extensions or renders raises
    :class:`~neuron_sim.errors.UnsupportedSettingError` (also a NotImplementedError); more cores than one chip
    has raises :class:`~neuron_sim.errors.SettingError` (also a ValueError). A ``shards`` setting with no count
    uses the cores of one chip (:func:`resolve_shards`). A Sim places its state before
    topics are attached, so the extensions and renders a later attach declares on state split across cores are
    refused when they are bound (:func:`neuron_sim.runtime.launcher.bind_batch`).

    On a machine without a Trainium device (``/dev/neuron0``) it raises
    :class:`~neuron_sim.errors.DeviceError` (also a ValueError); without the Neuron runtime package ``nrtpy``
    it raises :class:`~neuron_sim.ops.ToolchainMissing` (also a ModuleNotFoundError) with the install command.
    """
    if data.dtype != np.float32:
        raise TypeError('device="trainium" requires float32 Data')
    if not _DEVICE.exists():
        from neuron_sim.errors import DeviceError

        raise DeviceError(f'device="trainium" needs a Trainium instance ({_DEVICE} not found); use '
                          f'device="simulator" or device="cpu" on this machine, or check it with python -m '
                          f'neuron_sim.ops.toolchain --require trainium')
    if isinstance(data, DeviceData):
        return data
    _runtime()
    group = _ENVS_PER_PARTITION.get()
    if group > 1 and plan.declarations(model):
        from neuron_sim.errors import UnsupportedSettingError

        raise UnsupportedSettingError('envs_per_partition > 1 needs a physics-only step: topic extensions and '
                                      'renders run with 1')
    count = _SHARDS.get()
    if count != 1:
        info = topology()
        count = resolve_shards(count, info)
        if count > min(info['visible'], info['cores_per_chip']):
            from neuron_sim.errors import SettingError

            raise SettingError(f'{count} cores requested outside one visible chip: {info}')
        if count > 1 and plan.declarations(model):
            from neuron_sim.errors import UnsupportedSettingError

            raise UnsupportedSettingError('sharding requires a physics-only plan')
    count = min(count, max(1, data.nenv))
    size, extra = divmod(data.nenv, count)
    shards = []
    recorder = transfers if isinstance(transfers, Recorder) else Recorder()
    placements = _placements(model, group, layout.table(model).values())
    start = 0
    for core in range(count):
        rows = size + (core < extra)
        shard = DeviceData(rows, data.dtype, {}, {}, {}, core=core, global_size=data.nenv, recorder=recorder,
                           envs_per_partition=group, placements=dict(placements))
        _upload_slice(model, data, shard, start, transfers, write_only)
        shards.append((start, shard))
        start += rows
    if count == 1:
        return shard
    return DeviceData(data.nenv, data.dtype, shard.fields, {}, {}, shards=tuple(shards), recorder=recorder,
                      envs_per_partition=group, placements=dict(placements))


def _upload_slice(model, data, state, offset, transfers, write_only):
    for name in layout.table(model):
        if name in write_only:
            continue
        size = batch_envs(state, name)
        array = getattr(data, name)[offset:offset + state.nenv]
        state.fields[name] = (array.shape[1:], array.dtype)
        batches = state.tensors[name] = []
        if not array.size:
            continue
        if not array.flags.writeable and not any(array.strides):
            state.initial[name] = array.flat[0]
            state.tensors[name] = [None] * ((state.nenv + size - 1) // size)
            continue
        for start in range(0, state.nenv, size):
            batch = array[start:start + size]
            if len(batch) < size:
                batch = np.concatenate((batch, np.broadcast_to(array[0], (size - len(batch), *array.shape[1:]))))
            batches.append(_upload_local(state, _rows(state, name, batch), name, transfers))


def read_field(data, name):
    """Copy all logical rows, converting physical storage to the field dtype."""
    from neuron_sim.sim import Sim

    if data.shards:
        return np.concatenate([read_field(shard, name) for _, shard in data.shards])
    shape, dtype = data.fields[name]
    if name in data.initial and name not in data.written:
        return np.broadcast_to(data.initial[name], (data.nenv, *shape))
    result = np.empty((data.nenv, *shape), dtype)
    size = batch_envs(data, name)
    for index, tensor in enumerate(data.tensors[name]):
        start = index * size
        rows = result[start:start + size]
        if tensor is None:
            rows[:] = data.initial[name]
        else:
            rows[:] = _envs(data, name, Sim._buffers(data.recorder).read(tensor))[:len(rows)]
    return result


def _selections(data, ids):
    for start, shard in data.shards:
        selected = (ids >= start) & (ids < start + shard.nenv)
        if selected.any():
            yield shard, selected, ids[selected] - start


def read(data, name, ids, recorder):
    from neuron_sim.sim import Sim

    shape, dtype = data.fields[name]
    result = np.empty((len(ids), *shape), dtype)
    if data.shards:
        for shard, selected, local in _selections(data, ids):
            result[selected] = read(shard, name, local, recorder)
        return result
    size = batch_envs(data, name)
    for index, tensor in enumerate(data.tensors[name]):
        selected = ids // size == index
        if selected.any():
            if tensor is None:
                result[selected] = data.initial[name]
                continue
            batch = _envs(data, name, Sim._buffers(recorder).read(tensor))
            result[selected] = batch[ids[selected] % size]
    return result


def writes(recorder, name):
    """How many host writes of field ``name`` went through ``recorder`` (``write``) so far.

    A Sim keeps its recorder until its resident batch is replaced (the first upload, ``Sim.restore``,
    ``Sim.set_state``, ``ns.load``, a ``Sim.fork`` branch), which gives it a new one; ``Sim.reset`` and
    ``Sim.clone`` write rows through this function. So a host-held copy of resident rows is still the device
    content while the recorder and this count of every field it covers are the same as when it was taken.
    """
    return _WRITES.get(recorder, {}).get(name, 0) if recorder is not None else 0


def write(data, name, ids, values, recorder):
    from neuron_sim.sim import Sim

    if not values.size:
        return
    if recorder is not None:
        counts = _WRITES.setdefault(recorder, {})
        counts[name] = counts.get(name, 0) + 1
    if data.shards:
        for shard, selected, local in _selections(data, ids):
            write(shard, name, local, values[selected], recorder)
        return
    view = Sim._buffers(recorder)
    if name in data.initial and name not in data.written and not any(values.strides):
        if values.flat[0] == data.initial[name]:
            return
    values = np.asarray(values, _physical_dtype(data.fields[name][1]))
    size = batch_envs(data, name)
    if placement(data, name).partitions > 1:
        # One environment's stored rows are contiguous (its P partitions, or one compact row), so an
        # environment is written as its laid-out rows at its own offset.
        def laid(rows):
            return _rows(data, name, rows)
    else:
        def laid(rows):
            return rows
    stride = laid(values[:1]).nbytes

    def store(batch, offset, rows):
        tensor = _input(data, name, batch, recorder)
        view.write(tensor=tensor, array=laid(rows), offset=offset * stride)
        data.written.add(name)

    for index, row in enumerate(ids):
        batch, offset = divmod(int(row), size)
        store(batch, offset, values[index:index + 1])
        if row == 0 and data.nenv % size:
            tail = data.nenv % size
            store(-1, tail, np.broadcast_to(values[index], (size - tail, *values.shape[1:])))


def stored_batches(data, name, values):
    """``values`` (``(nenv, *tail)``, one row per environment) of field ``name`` laid out as its stored batches.

    One physical array per stored batch, in the layout :func:`upload` gives it: the field's placement, the
    physical dtype, and the padding rows of the last batch holding environment 0's value.
    """
    values = np.asarray(values)
    size = batch_envs(data, name)
    physical = _physical_dtype(data.fields[name][1])
    result = []
    for start in range(0, data.nenv, size):
        rows = np.arange(start, start + size)
        rows[rows >= data.nenv] = 0
        result.append(np.asarray(_rows(data, name, values[rows]), physical))
    return result


def write_field(data, name, values):
    """Write all ``nenv`` logical rows of field ``name`` into the resident batch, one copy per stored batch.

    The counterpart of :func:`read_field` for a host stage inside a step (``plan.Implementation.host_trainium``):
    ``values`` is ``(nenv, *tail)`` in the field's stored dtype (a ``uint64`` state field as its two 32-bit words),
    laid out as :func:`stored_batches` gives it.
    """
    from neuron_sim.sim import Sim

    if data.shards:
        for start, shard in data.shards:
            write_field(shard, name, values[start:start + shard.nenv])
        return
    if not np.size(values):
        return
    view = Sim._buffers(data.recorder)
    for index, rows in enumerate(stored_batches(data, name, values)):
        view.write(tensor=_input(data, name, index), array=rows, offset=0)
    data.written.add(name)


def _compile_neff(kernel, folder):
    """Stop the pinned NKI 0.8 standalone pipeline before its host-array executor."""
    from nki._standalone.execute import _resolve_framework_and_get_kernel_frontend
    from nki.compiler.driver import _compile_bir_to_neff, _tensor_inputs
    from nki.framework.compiled import compile_kernel_to_nir

    args = tuple(np.zeros(shape, dtype) for shape, dtype in zip(kernel.shapes, kernel.dtypes, strict=True))
    jit, frontend = _resolve_framework_and_get_kernel_frontend(kernel.function, sys._getframe(1), *args)
    inputs = jit._bind_args(args, {})
    options = replace(jit._compile_opts(), artifacts_dir=folder, output_path=str(Path(folder) / 'kernel.neff'),
                      enable_simulation=False)
    graph = compile_kernel_to_nir(jit, inputs=inputs, compile_opts=options, frontend=frontend, enable_cache=False)
    tensors = _tensor_inputs(inputs)
    dual = options.lnc == 2
    with kernel.compilation(Path(folder) / 'nc00' if dual else folder):
        compiled = _compile_bir_to_neff(graph, options, tensors)
        if dual:
            from neuron_sim.runtime import conv as _conv

            second = _conv._allocated_bytes(Path(folder) / 'nc01')
            if second > _conv.CAPACITY:
                raise _conv.CapacityError(f'{second} bytes/partition on nc01')
    if dual:
        kernel._allocations[kernel.build_key] = max(kernel.sbuf_allocated, second)
    return compiled, tensors


class _Executable(tuple):
    """Keep the three-item resident ABI while tagging the loaded build.

    ``output_shapes`` maps output keys to the shapes the kernel declared for them (``{}`` when unknown). The
    loaded program reports its tensors with contiguous axes merged (a ``(128, 8, 1, 3)`` output as
    ``(1024, 3)``); the bytes are the same. ``returns_tuple`` is whether the kernel function returns a tuple
    (None when unknown), as the compiler traced it: a function with one output may return a 1-tuple. ``ports`` are
    the names a standalone launch gives its arguments, in the order of the kernel function's tensors
    (:func:`_input_ports`; None when unknown).
    """

    def __new__(cls, parts, kernel, output_shapes=None, returns_tuple=None, ports=None):
        result = super().__new__(cls, parts)
        result.build_key = kernel.build_key
        result.sbuf_allocated = kernel.sbuf_allocated
        result.output_shapes = dict(output_shapes or {})
        result.returns_tuple = returns_tuple
        result.ports = None if ports is None else tuple(ports)
        return result


def _input_ports(kernel, tensors):
    """The input port of ``kernel`` that names each tensor its kernel function takes (``tensors``, in order).

    A kernel's input ports are its ``input_names``, else its binding reads, one per tensor parameter of the kernel
    function in the same order. A leaf whose binding reads are not its kernel inputs leaves ``input_names`` unset
    with another count (the raster leaf: its kernel also takes the camera tables; the resident step launches its
    adapter ``build_resident`` instead): launched on its own it takes the kernel function's tensors in order, as
    the simulator does, so its ports are the function's tensor parameters. ``input_names`` that name more or fewer
    inputs than the function takes are refused here, with both lists, before anything is uploaded.
    """
    tensors = tuple(tensors)
    if kernel.input_names is None:
        reads = kernel.reads if len(kernel.reads) == len(tensors) else tensors
    else:
        reads = tuple(kernel.input_names)
    if len(tensors) != len(reads):
        raise ValueError(f'{kernel.segment}: the kernel function takes {len(tensors)} tensors '
                         f'({", ".join(tensors)}), its input_names name {len(reads)} ({", ".join(reads)})')
    return dict(zip(tensors, reads, strict=True))


def _compile(kernel):
    runtime, _ = _runtime()
    with TemporaryDirectory(prefix='neuron_trn_') as folder:
        compiled, tensors = _compile_neff(kernel, folder)
        model = runtime.NrtpyModel.load_from_neff(compiled.neff_path, core_id=_CORE)
        if topology()['visible'] > 1:
            model.neff_bytes = Path(compiled.neff_path).read_bytes()
    writes = kernel.writes if kernel.output_names is None else kernel.output_names
    arguments = _input_ports(kernel, tensors)
    sources = {key: arguments[key.removesuffix('.must_alias_input')] for key in model.input_tensors_info}
    targets = dict(zip((spec.name for spec in compiled.output_specs), writes, strict=True))
    if targets.keys() != model.output_tensors_info.keys():
        raise RuntimeError(f'{kernel.segment}: unexpected NEFF outputs')
    shapes = {spec.name: tuple(int(axis) for axis in spec.shape) for spec in compiled.output_specs}
    return _Executable((model, sources, targets), kernel, shapes, bool(compiled.is_tuple_return),
                       arguments.values())


def _on_core(owner, executable, core):
    if not core:
        return executable

    def load():
        runtime, _ = _runtime()
        with TemporaryDirectory(prefix='neuron_replica_') as folder:
            path = Path(folder) / 'kernel.neff'
            path.write_bytes(executable.neff_bytes)
            return runtime.NrtpyModel.load_from_neff(path, core_id=core)

    return owner.cache((__name__, 'replica', executable.model_ref, core), load)


class _LaunchLog(list):
    def __init__(self):
        super().__init__()
        self.allocations = []


def _kernel_placement(kernel, port):
    return kernel.placement(port) if getattr(kernel, 'partitions', 1) != 1 else layout.DEFAULT_PLACEMENT


def _idle(data, kernel):
    """True when every field the kernel writes is empty, as factor_m's of a model with nv = 0 (a soft-body scene):
    there is nothing to compute, so nothing is launched (NKI refuses a zero-sized port), as ``conv.Kernel.idle``
    on the simulator."""
    fields = [data.fields.get(name) for name in getattr(kernel, 'writes', ())]
    return bool(fields) and all(field is not None and not prod(field[0]) for field in fields)


def _check_placements(data, kernel):
    """Every port of ``kernel`` must be stored as the kernel lays it out (P and tile)."""
    reads = kernel.reads if kernel.input_names is None else kernel.input_names
    writes = kernel.writes if kernel.output_names is None else kernel.output_names
    for name in dict.fromkeys((*reads, *writes)):
        expected, stored = _kernel_placement(kernel, name), placement(data, name)
        if expected != stored:
            raise ValueError(f'{kernel.segment}: {name} is stored with {stored.partitions} partition(s) per '
                             f'environment as {stored.tile!r} (fill {stored.fill}), the kernel reads '
                             f'{expected.partitions} as {expected.tile!r} (fill {expected.fill})')


def _launch(model, data, kernel, launches, transfers=None):
    if not data.nenv:
        return
    group = getattr(data, 'envs_per_partition', 1)
    if kernel.G != group:
        raise ValueError(f'{kernel.segment}: kernel packs {kernel.G} environments per partition, '
                         f'the batch holds {group}')
    if _idle(data, kernel):
        return
    size = _ROWS * group
    partitions = getattr(kernel, 'partitions', 1)
    if partitions != 1 or getattr(data, 'placements', None):
        _check_placements(data, kernel)
        size = layout.envs_per_batch(group, partitions)
    runtime, session = _runtime()
    core = getattr(data, 'core', _CORE)
    key = (__name__, kernel.segment, getattr(data, 'global_size', 0) or data.nenv, kernel.G)
    if kernel.segment in ('ray', 'raster'):
        key = (__name__, kernel.segment, kernel.G, kernel.shapes, kernel.dtypes)
    resident = model.cache(key, lambda: _compile(kernel))
    if isinstance(resident, _Executable):
        if resident.build_key != kernel.build_key:
            with model._lock:
                resident = model._tables[key] = _compile(kernel)
        kernel._allocations[resident.build_key] = resident.sbuf_allocated
    executable, sources, targets = resident
    executable = _on_core(model, executable, core)
    allocated = getattr(kernel, 'sbuf_allocated', None) if isinstance(launches, _LaunchLog) else None
    for index, start in enumerate(range(0, data.nenv, size)):
        inputs = {key: _input(data, name, index, transfers).tensor_ref for key, name in sources.items()}
        outputs = {}
        swaps = []
        for key, name in targets.items():
            tensor = data.tensors[name][index]
            if tensor is None:
                shape, dtype = data.fields[name]
                ref = session.allocate_tensor(size=executable.output_tensors_info[key].size,
                                              core_id=core, name=name)
                stored = (size, *shape) if partitions == 1 else stored_shape(data, name)
                tensor = runtime.NrtpyTensor(ref, stored, _physical_dtype(dtype), name)
                data.tensors[name][index] = tensor
            if sources.get(key + '.must_alias_input') == name:
                outputs[key] = session.slice_from_tensor(tensor.tensor_ref, name=key)
            elif name in sources.values():
                slot = (name, index)
                if slot not in data.spare:
                    ref = session.allocate_tensor(size=executable.output_tensors_info[key].size, core_id=core,
                                                  name=name)
                    data.spare[slot] = runtime.NrtpyTensor(ref, tensor.shape, tensor.dtype, name)
                outputs[key] = data.spare[slot].tensor_ref
                swaps.append(slot)
            else:
                outputs[key] = tensor.tensor_ref
        started = perf_counter()
        session.execute(executable.model_ref, inputs, outputs)
        elapsed = perf_counter() - started
        data.written.update(targets.values())
        for slot in swaps:
            name, batch = slot
            data.tensors[name][batch], data.spare[slot] = data.spare[slot], data.tensors[name][batch]
        nenv = min(size, data.nenv - start)
        launches.append(dict(kernel=kernel.segment, executed='chip', nenv=nenv,
                             seconds=elapsed, instructions=dict(kernel.instructions), sbuf_peak=kernel.sbuf_peak))
        if isinstance(launches, _LaunchLog):
            launches.allocations.append(dict(kernel=kernel.segment, nenv=nenv, sbuf_allocated=allocated))


def _ray_launch(model, data, module, launches, transfers):
    batches = (data.nenv + _ROWS - 1) // _ROWS
    shape = data.fields['ray_pnt'][0]
    if len(shape) != 2 or shape[1] != 3 or data.fields['ray_vec'][0] != shape:
        raise ValueError('expected matching (nenv,nray,3) ray inputs')
    width = shape[0]
    for name in ('ray_pnt', 'ray_vec'):
        if data.fields[name][1] != np.float32:
            raise TypeError(f'{name} must be float32')
        slots = data.tensors[name]
        if len(slots) != (batches if width else 0) or any(
            (tensor is None and name not in data.initial) or
            (tensor is not None and (tuple(tensor.shape) != (_ROWS, *shape) or tensor.dtype != np.float32))
            for tensor in slots
        ):
            raise ValueError(f'{name}: invalid physical batches')
    active = batches and width and model.ngeom
    for name, dtype in zip(module.BINDING.writes, (np.float32, np.int32), strict=True):
        spec = ((width,), np.dtype(dtype))
        count = batches if width else 0
        if not active or data.fields.get(name) != spec or len(data.tensors[name]) != count:
            data.fields[name] = spec
            data.tensors[name] = [None] * count
        data.initial.pop(name, None)
        data.written.discard(name)
        if not active:
            data.initial[name] = dtype(-1)
    if active:
        _launch(model, data, module.build_resident(model, width), launches, transfers)


_PART = 'raster_part'


def _part_tensor(storage, first, core, transfers):
    """The device tensor holding ``first`` (the first pack of one launch of a split leaf), made once per core and
    kept with the program's workspace. A launch parameter, not Sim state, but a host-to-device write all the same:
    it goes through the recorded upload (one upload of 512 bytes per launch part, at the program's first run on
    that core)."""
    key = (_PART, first, core)
    if key not in storage:
        storage[key] = _upload_batch(np.full((_ROWS, 1), first, np.int32), _PART, transfers, core=core or _CORE)
    return storage[key]


def _live_rows(data):
    """Environment rows of the fullest 128-row batch of the Sim ``data`` belongs to (all its shards share one
    build, so a shard counts the whole Sim)."""
    return min(_ROWS, getattr(data, 'global_size', 0) or data.nenv)


def _resident_launch(program, data, launches, transfers):
    from neuron_sim.runtime import resident_plan as resident

    if getattr(data, 'envs_per_partition', 1) > 1:
        from neuron_sim.errors import UnsupportedSettingError

        segments = ', '.join(dict.fromkeys(step.kernel.segment for step in program.steps)) or 'resident program'
        raise UnsupportedSettingError(f'{segments}: envs_per_partition > 1 runs only the whole fused step')
    # A program whose leaves span P partitions per environment covers 128 / P environments per launch.
    envs = _ROWS // getattr(program, 'partitions', 1)
    batches = range(0, data.nenv, envs)
    if not batches:
        return
    inputs = program.specs.keys() - program.slots.keys()
    # A leaf split into several launches per batch (kernel.parts, the batch camera) reads the first pack of
    # each launch from a port the launcher fills; it is no field of the Sim.
    given = {step.inputs[port]: port for step in program.steps if len(getattr(step.kernel, 'parts', ())) > 1
             for port in step.inputs if port == _PART}
    inputs -= given.keys()
    handles = set()
    for name in inputs | program.commits.keys():
        spec = program.specs[program.commits.get(name, name)]
        resident._check(name, resident.field_tensor(data, name), spec)
        resident._check(name, len(data.tensors[name]), len(batches))
        for batch, tensor in enumerate(data.tensors[name]):
            if tensor is None:
                if name not in inputs:
                    continue
                raise ValueError(f'{name}: input batch {batch} is not resident')
            resident._check(name, (tensor.shape, tensor.dtype), (spec.stored_shape, spec.dtype))
            if id(tensor.tensor_ref) in handles:
                raise ValueError(f'{name}: aliased public storage')
            handles.add(id(tensor.tensor_ref))

    calls = []
    for step in program.steps:
        kernel = step.kernel
        key = (__name__, 'resident_leaf', kernel.build_key)
        call = step.model.cache(key, lambda leaf=step: _Executable(resident._compile(leaf, program.specs), leaf.kernel))
        kernel._allocations[call.build_key] = call.sbuf_allocated
        calls.append(call)

    _, storage = data.workspaces.setdefault(id(program), (program, {}))
    tensors = {name: data.tensors[name] for name in inputs}
    for value, slot in program.slots.items():
        buffers = storage.setdefault(slot, [None] * len(batches))
        for batch, tensor in enumerate(buffers):
            if tensor is None:
                if data.core:
                    runtime, session = _runtime()
                    spec = program.specs[value]
                    ref = session.allocate_tensor(size=spec.size, core_id=data.core, name=slot)
                    buffers[batch] = runtime.NrtpyTensor(ref, spec.stored_shape, spec.dtype, slot)
                else:
                    buffers[batch] = resident._allocate(slot, program.specs[value])
        tensors[value] = buffers

    _, session = _runtime()
    for step, call in zip(program.steps, calls, strict=True):
        executable, sources, targets = call
        executable = _on_core(step.model, executable, data.core)
        kernel = step.kernel
        parts = getattr(kernel, 'parts', ())
        split = ([_part_tensor(storage, first, data.core, data.recorder if transfers is None else transfers)
                  for first in parts] if len(parts) > 1 else [None])
        for batch, start in enumerate(batches):
            for part in split:
                reads = {key: (part if port == _PART and part is not None else
                               tensors[step.inputs[port]][batch]).tensor_ref for key, port in sources.items()}
                writes = {key: tensors[step.outputs[port]][batch].tensor_ref for key, port in targets.items()}
                started = perf_counter()
                session.execute(executable.model_ref, reads, writes)
                elapsed = perf_counter() - started
                nenv = min(envs, data.nenv - start)
                launches.append(dict(kernel=kernel.segment, executed='chip', path=step.path, batch=batch,
                                     build_id=id(executable), nenv=nenv, seconds=elapsed,
                                     instructions=dict(kernel.instructions), sbuf_peak=kernel.sbuf_peak))
                launches.allocations.append(dict(kernel=kernel.segment, nenv=nenv,
                                                 sbuf_allocated=call.sbuf_allocated))
                _repair(program, step, tensors, batch, nenv, data.core, session, launches)
    for name, value in program.commits.items():
        slot = program.slots[value]
        data.tensors[name], storage[slot] = storage[slot], data.tensors[name]
        data.written.add(name)


def _repair(program, step, tensors, batch, nenv, core, session, launches):
    """Run ``step``'s full leaf (``resident_plan.repair_of``) on ``batch`` when its block schedule left out rows
    there; the launch is recorded with ``repair=True``, and the step's launch before it with ``missed``, the
    outcome of its flag."""
    from neuron_sim.runtime import resident_plan as resident

    repair = resident.repair_of(step)
    if repair is None:
        return
    launches[-1]['missed'] = resident.missed(step, lambda value: tensors[value][batch])
    if not launches[-1]['missed']:
        return
    kernel = repair.kernel
    key = (__name__, 'resident_leaf', kernel.build_key)
    call = repair.model.cache(key, lambda: _Executable(resident._compile(repair, program.specs), kernel))
    executable, sources, targets = call
    executable = _on_core(repair.model, executable, core)
    reads = {key: tensors[repair.inputs[port]][batch].tensor_ref for key, port in sources.items()}
    writes = {key: tensors[repair.outputs[port]][batch].tensor_ref for key, port in targets.items()}
    started = perf_counter()
    session.execute(executable.model_ref, reads, writes)
    launches.append(dict(kernel=kernel.segment, executed='chip', path=repair.path, batch=batch,
                         build_id=id(executable), nenv=nenv, seconds=perf_counter() - started,
                         instructions=dict(kernel.instructions), sbuf_peak=kernel.sbuf_peak, repair=True))
    launches.allocations.append(dict(kernel=kernel.segment, nenv=nenv, sbuf_allocated=call.sbuf_allocated))


def _stage_inputs(data, names, transfers):
    """Materialize deferred standalone segment inputs before entering execution."""
    for name in names:
        if name in data.initial:
            for index in range(len(data.tensors[name])):
                _input(data, name, index, transfers)


def _dispatch(model, data, segment, launches, transfers, parents=()):
    from neuron_sim.runtime import conv as _conv

    if segment in parents:
        raise ValueError(f'recursive kernel schedule: {(*parents, segment)}')
    name = ops.label(segment, 'kernel')
    try:
        module = ops.locate(segment, 'kernel')
    except ops.MissingOperator as error:
        if not error.concerns(segment, 'kernel'):
            raise
        raise MissingSegment(f'{segment}: device="trainium" requires {name}') from error
    if not data.nenv and segment not in ('raster', 'ray'):
        # An empty batch launches nothing. Skip the kernel builds and the envs_per_partition refusal so that
        # nenv=0 behaves the same under every setting, as it does on the reference device.
        return
    group = getattr(data, 'envs_per_partition', 1)
    builder = getattr(module, 'build_resident', None)
    if group > 1 and (segment in ('raster', 'ray') or builder is not None):
        from neuron_sim.errors import UnsupportedSettingError

        raise UnsupportedSettingError(f'{segment}: envs_per_partition > 1 runs only the whole fused step')
    if segment == 'raster':
        if data.nenv and model.ncam:
            counters = data.fields['overflow_count'][0][0]
            rows = _live_rows(data)
            kernel = model.cache((__name__, segment, counters, rows),
                                 lambda: module.build_resident(model, counters, rows))
            _launch(model, data, kernel, launches, transfers)
        return
    if segment == 'ray':
        return _ray_launch(model, data, module, launches, transfers)
    if builder is not None:
        if not isinstance(data, DeviceData):
            raise TypeError(f'{segment}: expected resident DeviceData')
        from neuron_sim.runtime import resident_plan as _resident_plan

        # A builder that takes ``rows`` draws only a batch's environment rows (the batch camera): a Sim of
        # fewer than 128 environments does not pay for the padding rows.
        rows = _live_rows(data) if 'rows' in inspect.signature(builder).parameters else None

        def build_program():
            plan = builder(model, G=1) if rows is None else builder(model, G=1, rows=rows)
            if not isinstance(plan, _resident_plan.Plan):
                raise TypeError(f'{segment}: build_resident must return a resident Plan')
            return _resident_plan.build(model, plan)

        program = model.cache((__name__, segment, 'resident', builder, rows), build_program)
        _stage_inputs(data, program.specs.keys() - program.slots.keys(), transfers)
        return _resident_launch(program, data, launches, transfers)
    kernel = model.cache(build_key(segment, group), lambda: module.build(model, G=group))
    if isinstance(kernel, _conv.Schedule):
        for child in kernel.steps:
            _dispatch(model, data, child, launches, transfers, (*parents, segment))
    elif isinstance(kernel, _conv.LocalPlan):
        raise MissingSegment(f'{segment}: host-array LocalPlan needs a resident device implementation')
    else:
        _launch(model, data, kernel, launches, transfers)


def _movement(step, data):
    """Build the copy or zero kernel of a plan movement step for one stored batch of ``data``.

    A batch of ``128 * G`` rows is moved as 128 partitions of ``G`` packed rows each, so the kernel works on the
    same bytes the storage holds.
    """
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime.conv import Kernel

    destination, *sources = (name.strip() for name in step.name.split('<-'))
    group = getattr(data, 'envs_per_partition', 1)
    shape = (_ROWS, group * prod(data.fields[destination][0]))
    copy = step.kind == 'copy'
    item = placement(data, destination)
    options = {}
    if item.partitions > 1:
        # A field that spans P partitions per environment is moved batch by batch in its stored layout.
        if any(placement(data, name) != item for name in sources):
            raise ValueError(f'{step.name}: the fields are stored with different layouts')
        rows, *tail = stored_shape(data, destination)
        shape = (rows, prod(tail))
        ports = (destination, *sources)
        options = dict(partitions=item.partitions, port_tiles=dict.fromkeys(ports, item.tile),
                       port_fills={} if item.fill is None else dict.fromkeys(ports, item.fill))

    @nki.jit
    def move(source=None):
        tile = nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf)
        if copy:
            nisa.dma_copy(dst=tile, src=source)
        else:
            nisa.memset(dst=tile, value=0.0)
        output = nl.ndarray(shape, dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=tile)
        return output

    return Kernel(step.name, tuple(sources), (destination,), group, {'DMA': 1 + int(copy), 'Vector': int(not copy)},
                  shape[1] * 4, move, (shape,) if copy else (), **options)


@cache
def _workers():
    return ThreadPoolExecutor(max_workers=8, thread_name_prefix='neuron')


def _run_shard(model, shard, segment):
    _, info = run_segment(model, shard, segment)
    for launch in info['launches']:
        launch['core'] = shard.core
    return info, last_allocations()


def run_segment(m, d, segment):
    launches = _LaunchLog()
    _LAST_ALLOCATIONS.set(launches.allocations)
    transfers = {'bytes_in': 0, 'uploads': 0}
    if segment == 'ray':
        from neuron_sim.render.core.ray.static import BINDING

        data = upload(m, d, transfers, write_only=BINDING.writes)
    else:
        data = upload(m, d, transfers)
    shards = getattr(data, 'shards', ())
    if shards:
        futures = [_workers().submit(_run_shard, m, shard, segment) for _, shard in shards]
        wait(futures)
        for future in futures:
            info, allocations = future.result()
            name = info['kernel']
            launches.extend(info['launches'])
            launches.allocations.extend(allocations)
            for key in transfers:
                transfers[key] += info[key]
    elif isinstance(segment, str):
        _dispatch(m, data, segment, launches, transfers)
        name = ops.label(segment, 'kernel')
    else:
        name = segment.name
        group = getattr(data, 'envs_per_partition', 1)
        kernel = m.cache(build_key(segment, group), lambda: _movement(segment, data))
        if data.tensors[kernel.writes[0]]:
            _launch(m, data, kernel, launches, transfers)
    counts = Counter()
    for launch in launches:
        counts.update(launch['instructions'])
    return data, dict(executed='chip', kernel=name, kernel_module=name, launches=list(launches), **transfers,
                      instructions=dict(counts), sbuf_peak=max((item['sbuf_peak'] for item in launches), default=0))
