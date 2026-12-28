"""Dispatch only: host reference and lazy simulator / Trainium adapters."""

import json
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy, deepcopy
from dataclasses import dataclass, make_dataclass, replace
from dataclasses import fields as dataclasses_fields
from inspect import signature
from math import prod
from numbers import Integral
from pathlib import Path
from time import perf_counter

import numpy as np

from neuron_sim import ops
from neuron_sim.runtime import accounting, layout, plan
from neuron_sim.runtime.device_names import EXPECTED as _DEVICE_NAMES, canonical
from neuron_sim.runtime.render_chain import DIAGNOSTICS, IMAGES, RenderChain
from neuron_sim.types import Binding, Data, DisableBit, Model, make_data_class

_recorder = None
_last_run = None
_SHARDS = ContextVar('shards', default=1)


@contextmanager
def shards(cores=None):
    """Place newly created trn batches on the first N visible cores (default: the cores of one chip).

    ``cores=None`` uses every core of the first visible chip (every visible core when fewer than one chip's
    worth are visible), so it works on a host with any number of chips. A ``cores`` that is not a positive
    integer or None raises :class:`~neuron_sim.errors.SettingError` (also a ValueError); an explicit count with
    more cores than one chip has, or than are visible, raises it when the state is placed on the device. State
    split across more than one core runs physics only: attaching topic extensions or renders to it raises
    :class:`~neuron_sim.errors.UnsupportedSettingError` (also a NotImplementedError).
    """
    if cores is not None and (isinstance(cores, bool) or not isinstance(cores, Integral) or cores < 1):
        from neuron_sim.errors import SettingError

        raise SettingError('cores must be a positive integer or None')
    token = _SHARDS.set(cores)
    try:
        yield
    finally:
        _SHARDS.reset(token)


_ENVS_PER_PARTITION = ContextVar('envs_per_partition', default=1)
_CONVERGENCE_EXIT = ContextVar('convergence_exit', default=False)
_BALANCE_ENGINES = ContextVar('balance_engines', default=False)
_DENSE_INERTIA = ContextVar('dense_inertia', default=False)
_MATRIX_ENGINE_HESSIAN = ContextVar('matrix_engine_hessian', default=False)
DENSE_REASON = 'dense_inertia and matrix_engine_hessian need the Newton solver without islands'
NO_ROWS_REASON = ('dense_inertia and matrix_engine_hessian do not apply: the model has no constraints, so there is '
                  'no Newton solve')
EXIT_REASON = 'convergence_exit needs the Newton solver without islands, tolerance > 0 and iterations > 1'
EXIT_NO_ROWS_REASON = ('convergence_exit does not apply: the model has no constraints, so there is no Newton '
                       'solve')


@contextmanager
def envs_per_partition(count):
    """Pack ``count`` environments into each SBUF partition of the fused step (default 1).

    One launch then covers 128 * count environments per NeuronCore. Every step runs as one fused program
    (as with ``substeps``). On trainium the value in force when the Sim's state is placed on the device (the
    Sim is created, or reset for the first time) holds for that Sim; on the simulator it is read at each step;
    the reference device ignores it.

    A count above 1 is never dropped: whatever cannot run it is refused with an error. A step that does not
    fit SBUF (the error names the largest count that fits) or a model the fused step cannot build raises
    :class:`~neuron_sim.errors.SettingError` (also a ValueError) or, when the fused step does not support the
    model, :class:`~neuron_sim.errors.UnsupportedSettingError` (also a NotImplementedError); the original error
    is the ``__cause__``. Topic extensions and renders raise :class:`~neuron_sim.errors.UnsupportedSettingError`;
    a term that carries state declares it as a topic extension, and a term without state runs around the step
    and works with any count. On trainium dynamics queries, inverse dynamics, inverse kinematics and indexed
    resets with a pose stream also need 1. ``sim.forward()`` works with any count: on the simulator it runs with
    one environment per partition, and on trainium packed state is copied through the host. ``run_plan`` with
    ``nstep=0`` refuses a count above 1. A ``count`` that is not a positive integer raises
    :class:`~neuron_sim.errors.SettingError`.
    """
    if isinstance(count, bool) or not isinstance(count, Integral) or count < 1:
        from neuron_sim.errors import SettingError

        raise SettingError('envs_per_partition must be a positive integer')
    token = _ENVS_PER_PARTITION.set(int(count))
    try:
        yield
    finally:
        _ENVS_PER_PARTITION.reset(token)


@contextmanager
def convergence_exit(enabled=True):
    """Stop the fused Newton solve once every environment of a launch has converged.

    Converged environments are already frozen, so results equal the fixed-round solve at the same tolerance.
    When it acts, every step runs as one fused program. It acts only when the solver is Newton without
    islands, the model has constraints, tolerance > 0 and iterations > 1, and only on whole steps of a
    simulation with no topic extensions or renders. Anywhere else it is dropped and the step takes its
    usual route; so is a model the fused step cannot build. ``sim.last_run()['settings_ignored']`` then
    says why. With ``substeps`` above 1 the step is fused anyway, and such a model raises as it does without
    the switch. ``enabled`` turns it on or off; a value that is not a boolean raises
    :class:`~neuron_sim.errors.InvalidTypeError` (also a TypeError).
    """
    if not isinstance(enabled, bool):
        from neuron_sim.errors import InvalidTypeError

        raise InvalidTypeError('convergence_exit takes a boolean')
    token = _CONVERGENCE_EXIT.set(enabled)
    try:
        yield
    finally:
        _CONVERGENCE_EXIT.reset(token)


@contextmanager
def balance_engines(enabled=True):
    """Issue every second copy and fill of the fused step's plain blocks on the GpSimd engine.

    Results are bit-identical; only the engine that executes those instructions changes. Every step runs as
    one fused program, so on trainium it also replaces the per-segment route. It applies only to whole steps
    of a simulation with no topic extensions or renders. Anywhere else, and for a model the fused step
    cannot build, it is dropped and ``sim.last_run()['settings_ignored']`` says why. With ``substeps``
    above 1 the step is fused anyway, and such a model raises as it does without the switch.
    ``enabled`` turns it on or off; a value that is not a boolean raises
    :class:`~neuron_sim.errors.InvalidTypeError` (also a TypeError).
    """
    if not isinstance(enabled, bool):
        from neuron_sim.errors import InvalidTypeError

        raise InvalidTypeError('balance_engines takes a boolean')
    token = _BALANCE_ENGINES.set(enabled)
    try:
        yield
    finally:
        _BALANCE_ENGINES.reset(token)


@contextmanager
def dense_inertia(enabled=True):
    """Keep the mass matrix dense through the fused Newton solve.

    The solve builds a full and a lower-triangle copy of the mass matrix once, so each mass product takes one
    row product and one row sum on the Vector engine, and each Hessian starts from one copy of the lower
    triangle. Results stay within the solver tolerances but are no longer bit-identical, because sums run in
    a different order. When it acts, every step runs as one fused program. It acts only when the solver is
    Newton without islands and the model has constraints, and only on whole steps of a simulation with no
    topic extensions or renders. Islands are on by default in MuJoCo models; turn them off with
    ``model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ISLAND``. Anywhere else it is dropped and the
    step takes its usual route; so is a model the fused step cannot build.
    ``sim.last_run()['settings_ignored']`` then says why. With ``substeps`` above 1 the step is fused
    anyway, and such a model raises as it does without the switch.
    ``enabled`` turns it on or off; a value that is not a boolean raises
    :class:`~neuron_sim.errors.InvalidTypeError` (also a TypeError).
    """
    if not isinstance(enabled, bool):
        from neuron_sim.errors import InvalidTypeError

        raise InvalidTypeError('dense_inertia takes a boolean')
    token = _DENSE_INERTIA.set(enabled)
    try:
        yield
    finally:
        _DENSE_INERTIA.reset(token)


@contextmanager
def matrix_engine_hessian(enabled=True):
    """Compute the fused Newton Hessian on the matrix engine.

    Each environment's ``J^T D J`` becomes one matrix product per block of 128 constraint rows, and the
    result is turned back to one environment per partition on the matrix engine. It implies
    ``dense_inertia``. Results stay within the solver tolerances but are no longer bit-identical, because
    sums run in a different order. When it acts, every step runs as one fused program. It needs the Newton
    solver without islands (on by default in MuJoCo models), a model with constraints and whole steps of a
    simulation with no topic extensions or renders; anywhere else it is dropped together with
    ``dense_inertia``. It also needs pyramidal cones and at most 128 dofs; without them the Hessian stays on
    the Vector engine and ``dense_inertia`` still acts. A model the fused step cannot build drops it too.
    ``sim.last_run()['settings_ignored']`` says why in each case. With ``substeps`` above 1 the step is
    fused anyway, and such a model raises as it does without the switch.
    ``enabled`` turns it on or off; a value that is not a boolean raises
    :class:`~neuron_sim.errors.InvalidTypeError` (also a TypeError).
    """
    if not isinstance(enabled, bool):
        from neuron_sim.errors import InvalidTypeError

        raise InvalidTypeError('matrix_engine_hessian takes a boolean')
    token = _MATRIX_ENGINE_HESSIAN.set(enabled)
    try:
        yield
    finally:
        _MATRIX_ENGINE_HESSIAN.reset(token)


@dataclass(frozen=True)
class StepSettings:
    """The fused step options in force for one ``run_plan`` call.

    ``envs_per_partition`` is the number of environments packed into each SBUF partition,
    ``convergence_exit`` stops the Newton solve once a launch has converged, ``balance_engines`` moves
    every second plain copy and fill to the GpSimd engine, ``dense_inertia`` keeps the mass matrix dense
    through the Newton solve, and ``matrix_engine_hessian`` computes the Newton Hessian on the matrix engine
    (it implies ``dense_inertia``). The defaults are the plain fused step.
    """

    envs_per_partition: int = 1
    convergence_exit: bool = False
    balance_engines: bool = False
    dense_inertia: bool = False
    matrix_engine_hessian: bool = False

    def is_default(self) -> bool:
        """Whether these settings leave the step exactly as it runs without them."""
        return self == StepSettings()

    def build_options(self) -> dict:
        """Keywords for ``fused_step.build`` besides ``G``, ``K`` and ``unroll``."""
        return dict(convergence_exit=self.convergence_exit, balance_engines=self.balance_engines,
                    dense_inertia=self.dense_inertia, matrix_engine_hessian=self.matrix_engine_hessian)


def step_settings() -> StepSettings:
    """The settings in force in this context."""
    return StepSettings(envs_per_partition=_ENVS_PER_PARTITION.get(), convergence_exit=_CONVERGENCE_EXIT.get(),
                        balance_engines=_BALANCE_ENGINES.get(), dense_inertia=_DENSE_INERTIA.get(),
                        matrix_engine_hessian=_MATRIX_ENGINE_HESSIAN.get())


class MissingSegment(NotImplementedError):
    """A required implementation is absent; never substitute another device."""


def set_recorder(rec):
    """Install a Recorder-compatible object, or None to stop recording."""
    global _recorder
    _recorder = rec


def last_run():
    """Snapshot the last completed dispatch, or None before/after a failed call.

    Records contain segment, device, execution (reference/simulator/host/chip), and kernel
    (implementation name or None). Plan records also contain ordered step records and
    nstep, and ``settings_ignored`` (the reason) when a speed setting in force was dropped; a Sim shows the
    record of its own last step as ``sim.last_run()``. Simulator adapter info is merged into its segment
    record unchanged.
    """
    return deepcopy(_last_run)


def last_record():
    """The record of the last completed dispatch as it is (not a copy), or None; callers must not change it.

    ``Sim`` keeps it after each step and forward for ``Sim.last_run``. Every dispatch binds a new record, and a
    record is never changed after its dispatch returns, so holding it is safe; :func:`last_run` gives a copy.
    """
    return _last_run


def _device(device):
    """Return the short name of ``device``; the long names are accepted too."""
    device = canonical(device)
    if device not in ("reference", "sim", "trn"):
        raise ValueError(f"Unknown device {device!r}; expected {_DEVICE_NAMES}")
    return device


def _import(segment, role):
    try:
        return ops.locate(segment, role)
    except ops.MissingOperator as error:
        if not error.concerns(segment, role):
            raise
        raise MissingSegment(f"Segment {segment!r} requires a missing {role} implementation") from error


def _record(record, seconds, *, live=False):
    if _recorder is not None:
        if record['device'] == 'trn':
            launches = record.get('launches', [record])
            if live and record['execution'] == 'chip' and any(
                    launch.get('executed') == 'chip' for launch in record.get('launches', ())):
                from neuron_sim.runtime import device as _device

                allocated = accounting.launch_allocations(launches, _device.last_allocations())
            else:
                allocated = [None] * len(launches)
            if record.get('uploads'):
                _recorder.transfer('in', record['bytes_in'], record['uploads'])
            for launch, used in zip(launches, allocated, strict=True):
                chip = record['execution'] == 'chip' and launch.get('executed') == 'chip'
                _recorder.record(record['segment'], 'trn' if chip else 'host', launch.get('seconds', seconds),
                                 kernel=launch['kernel'], nenv=launch['nenv'], instructions=launch.get('instructions'),
                                 sbuf_peak=launch.get('sbuf_peak'), sbuf_allocated=used,
                                 core=launch.get('core') if chip else None)
            return
        metrics = {name: record[name] for name in ("instructions", "sbuf_peak", "bytes_in", "bytes_out")
                   if name in record}
        _recorder.record(record["segment"], record["device"], seconds, **metrics)


def run_segment(m: Model, d: Data, segment: str, *, device) -> Data:
    """Run exactly one segment; forward callbacks retain the selected device."""
    global _last_run
    _last_run = None
    device = _device(device)
    started = perf_counter()
    try:
        result, record = _dispatch(m, d, segment, device)
        _record(record, perf_counter() - started, live=device == 'trn')
    except Exception:
        _last_run = None
        raise
    _last_run = record
    return result


def _implementation(model, name):
    return next((item.implementation for item in plan.declarations(model)
                 if isinstance(item, plan.StepExtension) and item.binding.segment == name), None)


def _host_pass(model, name):
    """True when a declared render chain runs pass ``name`` on the host on device "sim" or "trn"
    (``RenderChain.host``)."""
    return any(isinstance(item, RenderChain) and name in item.host for item in plan.declarations(model))


def _kernel(model, binding, *, plans=False):
    """The G=1 kernel that the declared implementation of ``binding`` builds, checked against the binding.

    With ``plans=True`` a ``conv.LocalPlan`` is returned as well: a plan launches its own leaves and runs on
    the host arrays of the segment's ports, so only a ``conv.Kernel`` is checked port by port.
    """
    from neuron_sim.runtime import conv as _conv

    name = binding.segment
    module = _implementation(model, name) or _import(name, 'kernel')
    if getattr(module, 'BINDING', None) != binding:
        raise ValueError(f'{binding.segment}: implementation binding mismatch')
    kernel = model.cache((__name__, 'leaf', binding), lambda: module.build(model, G=1))
    if plans and isinstance(kernel, _conv.LocalPlan):
        return kernel
    if not isinstance(kernel, _conv.Kernel) or (kernel.segment, kernel.reads, kernel.writes, kernel.G) != (
            binding.segment, binding.reads, binding.writes, 1):
        raise ValueError(f'{binding.segment}: kernel binding mismatch')
    return kernel


def rk4_leaf(model, item):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.rigid.integrators import rk4_plan as _rk4_plan

    class ForwardLeaf(_conv.LocalPlan):
        kind = 'extension'

    kernel = _kernel(model, item.binding)

    def run(data, launch):
        outputs = _rk4_plan._bind(kernel, data, launch)
        return data.replace(**{key: value for key, value in outputs.items() if key in plan.forward_outputs(item)})

    return ForwardLeaf(run)


def _toolchain_missing(device, what, error):
    """The ``ops.ToolchainMissing`` for ``error`` when it is a missing NKI toolchain package, else None.

    ``what`` names what was to run (a segment, or the fused step). The message names the device, the
    package and why it cannot be used, gives the install command and points to ``device="cpu"``, which
    runs the same model without the toolchain.
    """
    from neuron_sim.ops import toolchain

    root = (error.name or '').partition('.')[0]
    if root not in toolchain.PACKAGES:
        return None
    target = 'trainium' if device == 'trn' else 'simulator'
    text = (f'device="{target}" runs {what} as NKI kernels, and the NKI toolchain cannot be imported on this '
            f'machine ({error}).')
    found = toolchain.problem(root)
    if found is not None:
        text += f' {found}.'
    text += (f' Install: {toolchain.install_command(target)}. Check with: python -m neuron_sim.ops.toolchain '
             f'--require {target}. device="cpu" runs the same model without the toolchain.')
    return ops.ToolchainMissing(text, name=error.name)


def _load_fused(device):
    """Import the kernel runtime and the fused step, turning a missing NKI toolchain into ToolchainMissing.

    ``run_plan`` calls it before it routes a step through the fused step, so that the ``except`` clause of
    :func:`_refusals`, which imports the kernel runtime as well, never meets a bare ``ModuleNotFoundError``.
    """
    try:
        import neuron_sim.runtime.conv  # noqa: F401
        import neuron_sim.runtime.fused.fused_step  # noqa: F401

        if device == 'trn':
            import nki.compiler._errors  # noqa: F401
    except ModuleNotFoundError as error:
        missing = _toolchain_missing(device, 'the fused step', error)
        if missing is None:
            raise
        raise missing from error


def _dispatch(m, d, segment, device):
    try:
        stat = m.stat
    except AttributeError:
        stat = {}
    extensions = stat.get(plan.EXTENSION_KEY, ())
    impl = _implementation(m, segment) if extensions else None
    if device == "reference":
        module_name = ops.label(segment, 'reference')
        module = impl or _import(segment, 'reference')
        kwargs = {}
        if "forward" in getattr(getattr(module, "BINDING", None), "calls", ()):
            kwargs["forward"] = lambda model, data: run_plan(model, data, device=device, nstep=0)
        result = module.run(m.cast(d.dtype), d, **kwargs)
        record = {"segment": segment, "device": device, "execution": "reference", "kernel": module_name}
    elif device == 'trn':
        from neuron_sim.runtime import device as adapter

        if impl:
            launches = adapter._LaunchLog()
            adapter._LAST_ALLOCATIONS.set(launches.allocations)
            transfers = dict(bytes_in=0, uploads=0)
            adapter._launch(m, d, _kernel(m, impl.binding), launches, transfers)
            result, info = d, _chip_info(segment, launches, transfers)
        else:
            adapter._LAST_ALLOCATIONS.set(())
            result, info = adapter.run_segment(m, d, segment)
        name = segment if isinstance(segment, str) else segment.name
        record = {'segment': name, 'device': device, 'execution': info['executed'], 'nenv': d.nenv, **info}
    elif impl is not None and impl.host:
        # a step extension never calls forward (step_extension._validate), so run takes (model, data)
        result = impl.run(m.cast(d.dtype), d)
        record = {"segment": segment, "device": device, "execution": "host", "kernel": ops.label(segment, 'host')}
    elif extensions and _host_pass(m, segment):
        result = _import(segment, 'reference').run(m.cast(d.dtype), d)
        record = {"segment": segment, "device": device, "execution": "host", "kernel": ops.label(segment, 'host')}
    else:
        try:
            import neuron_sim.runtime.conv as module
        except ModuleNotFoundError as error:
            name = segment if isinstance(segment, str) else segment.name
            missing = _toolchain_missing(device, repr(name), error)
            if missing is not None:
                raise missing from error
            raise RuntimeError(f"Simulator for {segment!r} cannot load the kernel runtime: {error}") from error
        module_name = module.__name__
        if impl:
            kernel = _kernel(m, impl.binding, plans=True)
            if isinstance(kernel, module.LocalPlan):
                # a declared step whose build is a plan of leaves (for example a link step): the plan runs here
                # and launches each leaf on the simulator, as the kernel role's plans do in conv.run_segment
                if impl.simulate_config is not None:
                    raise ValueError(f'{segment}: simulate_config applies to a conv.Kernel, not a LocalPlan')
                result, info = module.run_local_plan(kernel, d, segment)
            else:
                options = {} if impl.simulate_config is None else dict(m.stat[impl.simulate_config])
                result = kernel.simulate(d, **options)
                batches = layout.batch_count(d.nenv, kernel.G, getattr(kernel, 'partitions', 1))
                info = dict(executed='simulator', kernel=segment, kernel_module=module_name,
                            instructions={key: value * batches for key, value in kernel.instructions.items()},
                            sbuf_peak=kernel.sbuf_peak)
        else:
            if segment == 'integrate_rk4' and any(isinstance(item, plan.StepExtension) and item.phase in (
                    'replace_com_pos', 'material', 'post_assembly') for item in extensions):
                m = m.cache(plan.RK4_LEAVES, lambda: replace(m, stat={**m.stat, plan.RK4_LEAVES: True}))
            result, info = module.run_segment(m, d, segment)
        record = {"segment": segment, "device": device, "execution": "simulator", "kernel": module_name}
        record.update(info)
    return result, record


def _initial_arrays(model, data, items, initial):
    required = {spec.name: spec for item in items if isinstance(item, RenderChain) for spec in item.inputs}
    if required.keys() - initial.keys():
        raise ValueError(f'missing render inputs: {sorted(required.keys() - initial.keys())}')
    specs = tuple(spec for item in items if isinstance(item, plan.StepExtension) for spec in item.state)
    specs += tuple(required.values())
    unknown = initial.keys() - {spec.name for spec in specs}
    if unknown:
        raise ValueError(f'unknown initial state: {sorted(unknown)}')
    kinds = {'real': data.dtype, 'int': np.int32, 'bool': np.bool_, 'uint32': np.uint32, 'uint64': np.uint64}
    arrays = {}
    for spec in specs:
        shape = (data.nenv, *layout.field_shapes(spec, model)[0])
        dtype = kinds[spec.kind]
        if spec.name in initial:
            value = initial[spec.name]
            if not isinstance(value, np.ndarray) or value.shape != shape or value.dtype != dtype:
                raise ValueError(f'{spec.name}: expected initial shape {shape} and dtype {dtype}')
            arrays[spec.name] = value.copy()
        else:
            arrays[spec.name] = np.full(shape, spec.zero, dtype)
    return arrays


def _words(array):
    if array.dtype == np.uint64:
        return np.ascontiguousarray(array)[..., None].view(np.uint32)
    return array


def bind_batch(model: Model, data: Data, **initial: np.ndarray) -> Data:
    """Allocate declared fields once on a fresh batch, never on the model.

    On device state, extension fields are stored in batches of ``data.batch_rows`` rows, like every other field.
    A declared field whose ``tile`` is not ``"env"``, in a model whose kernels span P > 1 partitions per
    environment (``layout.partitions``), is stored in batches of ``128 / P`` environments laid out as its
    :class:`~neuron_sim.runtime.layout.Placement` says. Device state split across cores (``shards``) holds
    physics fields only: binding declared fields to it raises :class:`~neuron_sim.errors.UnsupportedSettingError`
    (also a NotImplementedError) before any upload.
    """
    items = plan.declarations(model)
    owner = getattr(type(data), '_step_owner', None)
    if not items and owner is None and not initial:
        return data
    if owner is not None:
        if owner is not items:
            raise ValueError('extension batch belongs to another model')
        if initial:
            raise ValueError('extension batch already initialized')
        return data
    resident = hasattr(data, 'tensors')
    if resident and getattr(data, 'shards', ()):
        from neuron_sim.errors import UnsupportedSettingError

        raise UnsupportedSettingError('sharding requires a physics-only plan')
    if (resident and getattr(data, 'envs_per_partition', 1) > 1
            and any(getattr(item, 'resident', None) is not None for item in items)):
        from neuron_sim.errors import UnsupportedSettingError

        raise UnsupportedSettingError('resident topic extensions need envs_per_partition 1')
    placements = {}
    if resident:
        from neuron_sim.runtime import device as _device

        specs = [spec for item in items for spec in (*getattr(item, 'state', ()), *getattr(item, 'inputs', ()))]
        placements = _device._placements(model, getattr(data, 'envs_per_partition', 1), specs)
        physical = {plan.batch_field(item, port) for item in items if getattr(item, 'resident', None) is not None
                    for port in item.binding.reads + item.binding.writes}
        if physical & placements.keys():
            from neuron_sim.errors import UnsupportedSettingError

            raise UnsupportedSettingError('resident topic extensions with packed physical leaves keep one '
                                          'partition per environment')
    arrays = _initial_arrays(model, data, items, initial)
    if not resident and not arrays and all(isinstance(item, plan.StepExtension) and not item.static_config
                                           and item.implementation is None for item in items):
        return data

    def batch_type():
        fields = [] if resident else [(name, np.ndarray) for name in arrays]
        return make_dataclass('StepBatch', fields, bases=(type(data),), frozen=True,
                              namespace={'_step_owner': items})

    cls = model.cache((plan.EXTENSION_KEY, type(data)), batch_type)
    if not resident:
        return cls(**vars(data), **arrays)
    from neuron_sim.runtime import device as _device

    batch = cls(**vars(data)).replace(fields=data.fields.copy(), tensors=data.tensors.copy(), spare=data.spare.copy(),
                                     written=data.written.copy(), initial=data.initial.copy())
    if placements:
        batch = batch.replace(placements={**data.placements, **placements})
    arrays = {name: _words(array) for name, array in arrays.items()}
    batch.spare['reset'] = arrays
    bindings = [binding for item in items for binding in (
        item.bindings if isinstance(item, RenderChain) else (item.binding,))]
    stored = {binding: _stored(model, binding) for binding in bindings}
    external = {stored[binding].get(name, name) for binding in bindings for name in binding.reads} & arrays.keys()
    batch.spare['external'] = external - {stored[binding].get(name, name) for binding in bindings
                                          for name in binding.writes}
    transfers = dict(bytes_in=0, uploads=0)
    size = data.batch_rows
    if any(isinstance(item, RenderChain) for item in items):
        for name in DIAGNOSTICS:
            shape, dtype = batch.fields[name]
            blank = np.zeros((size, *shape), dtype)
            batch.spare['blank', name] = [_device._upload_batch(blank, name, transfers)
                                          for _ in batch.tensors[name]]
    for binding in bindings:
        for name in {stored[binding].get(port, port) for port in binding.reads + binding.writes} - arrays.keys():
            for index in range(len(batch.tensors.get(name, ()))):
                _device._input(batch, name, index, transfers)
    for name, array in arrays.items():
        batch.fields[name] = (array.shape[1:], array.dtype)
        slots = batch.tensors[name] = []
        if array.size:
            count = _device.batch_envs(batch, name)
            for start in range(0, data.nenv, count):
                rows = np.arange(start, start + count)
                rows[rows >= data.nenv] = 0
                slots.append(_device._upload_batch(_device._rows(batch, name, array[rows]), name, transfers))
    for item in items:
        if getattr(item, 'resident', None) is not None:
            _bind_physical(model, batch, item, transfers)
    if _recorder is not None and transfers['uploads']:
        _recorder.transfer('in', transfers['bytes_in'], transfers['uploads'])
    return batch


def _bind_physical(model, data, item, transfers):
    from neuron_sim.runtime import device as _device
    from neuron_sim.runtime import resident_plan as resident

    data = port_view(model, data, item.binding)

    for rows in {min(_device._ROWS, data.nenv - start) for start in range(0, data.nenv, _device._ROWS)}:
        physical = model.cache((__name__, item.resident, rows),
                               lambda count=rows: item.resident(model, G=1, rows=count))
        _check_ports(data, item.binding, physical.inputs, physical.commits)
        if physical.rows != rows or set(physical.inputs) & physical.constants.keys():
            raise ValueError('invalid resident batch declaration')
        defined = set(physical.inputs) | physical.constants.keys()
        for leaf in physical.steps:
            if not isinstance(leaf, resident.Leaf) or not defined.issuperset(leaf.inputs.values()):
                raise ValueError('invalid physical leaf or undefined input')
            targets = set(leaf.outputs.values())
            if len(targets) != len(leaf.outputs) or defined & targets:
                raise ValueError(f'{leaf.path}: duplicate resident value')
            defined.update(targets)
        commits = {}
        for name, spans in physical.commits.items():
            commits[name] = tuple(_pieces(data.fields[name][0], spans, rows))
            if not defined.issuperset(value for value, _ in commits[name]):
                raise ValueError(f'{name}: undefined resident shard')
        from neuron_sim.sim import Sim

        buffers = Sim._buffers(transfers)
        constants = {name: buffers.write(array=value, name=name, core=_device._CORE)
                     for name, value in physical.constants.items()}
        data.spare['physical', item.binding.segment, rows] = physical, constants, commits


def _stored(model, binding):
    """``{port: field}`` of a declared binding whose ports the batch stores under another name."""
    return model.cache((plan.EXTENSION_KEY, 'stored_as', binding), lambda: plan.port_fields(model, binding))


def port_view(model, data, binding):
    """The resident batch ``data`` with the fields of ``binding`` also under its port names.

    The view shares the batch's tensor lists and spare storage; a launch through it reads and writes
    the fields the ports stand for.
    """
    stored = _stored(model, binding)
    if not stored:
        return data
    view = data.replace(fields={**data.fields, **{port: data.fields[field] for port, field in stored.items()}},
                        tensors={**data.tensors, **{port: data.tensors[field] for port, field in stored.items()}})
    placements = getattr(data, 'placements', None)
    if placements and stored.values() & placements.keys():
        view = view.replace(placements={**placements, **{port: placements[field] for port, field in stored.items()
                                                         if field in placements}})
    return view


def _ports(model, data, binding, frame=None, *, whole=False):
    """Project the current batch onto the segment's declared interface.

    With ``whole`` (a render pass that runs its reference: device "cpu", or a ``RenderChain.host`` pass on
    "simulator") the batch also carries every other field of ``data``, read-only, with the images of the
    current frame in place of the published ones: the inserts and variants such a pass computes on the host
    read poses, time and ``raster_uv`` beyond its ports.
    """
    ports = tuple(dict.fromkeys(binding.reads + binding.writes))
    extra = ()
    if whole:
        extra = tuple(field.name for field in dataclasses_fields(data)
                      if field.name not in ('nenv', 'dtype') and field.name not in ports)
    names = ports + extra

    def projection():
        cls = make_data_class(names)
        item = next((item for item in plan.declarations(model)
                     if isinstance(item, plan.StepExtension) and item.binding == binding), None)
        cls._forward_outputs = plan.forward_outputs(item) if item else ()
        return cls

    cls = model.cache((plan.EXTENSION_KEY, binding) + ((names,) if whole else ()), projection)
    stored = _stored(model, binding)
    arrays = {}
    for name in extra:
        if frame is not None and name in IMAGES and name in frame:
            source = frame[name]
        elif frame is not None and name in DIAGNOSTICS:
            source = np.zeros_like(getattr(data, name))
        else:
            source = getattr(data, name)
        array = source.view()
        array.flags.writeable = False
        arrays[name] = array
    for name in ports:
        if binding == plan.JOINT and name in ('efc_type', 'efc_id'):
            from neuron_sim.runtime.layout_constraint import make_constraint_layout

            source = np.broadcast_to(getattr(make_constraint_layout(model), name), getattr(data, name).shape)
        elif frame is not None and name in IMAGES and name in binding.reads:
            source = frame[name]
        elif frame is not None and name in DIAGNOSTICS:
            source = np.zeros_like(getattr(data, name))
        else:
            source = getattr(data, stored.get(name, name))
        array = source.view() if name in binding.reads else np.zeros_like(source)
        array.flags.writeable = False
        arrays[name] = array
    return cls(data.nenv, data.dtype, **arrays)


def _outputs(data, batch, result, binding, *, forward):
    if type(result) is not type(batch) or result.nenv != data.nenv or result.dtype != data.dtype:
        raise ValueError(f'{binding.segment}: incompatible result batch')
    updates = {}
    for name in binding.writes:
        value, original = getattr(result, name), getattr(batch, name)
        if (name not in binding.reads or name in IMAGES) and value is original:
            raise ValueError(f'{binding.segment}: missing output {name}')
        if value.shape != original.shape or value.dtype != original.dtype:
            raise ValueError(f'{binding.segment}: incompatible output {name}')
        if not forward or name in type(batch)._forward_outputs:
            updates[name] = value.copy()
    return updates


def _commit(data, batch, result, binding, *, forward):
    updates = _outputs(data, batch, result, binding, forward=forward)
    return data.replace(**updates)


def _run_binding(model, data, binding, device, *, forward=False, frame=None):
    name = binding.segment
    host = device == 'sim' and _host_pass(model, name)
    role = 'reference' if device == 'reference' or host else 'kernel'
    module = _implementation(model, name) or _import(name, role)
    if getattr(module, 'BINDING', None) != binding:
        raise ValueError(f'{binding.segment}: implementation binding mismatch')
    batch = _ports(model, data, binding, frame,
                   whole=frame is not None and role == 'reference' and not hasattr(data, 'tensors'))
    host = host or (isinstance(module, plan.Implementation) and module.host)
    wide = [name for name in dict.fromkeys(binding.reads + binding.writes)
            if device == 'sim' and not host and getattr(batch, name).dtype == np.uint64]
    if wide:
        batch = batch.replace(**{name: _words(getattr(batch, name)) for name in wide})
    result = run_segment(model, batch, binding.segment, device=device)
    updates = _outputs(data, batch, result, binding, forward=forward)
    for name in wide:
        if name in updates:
            updates[name] = updates[name].view(np.uint64)[..., 0]
    stored = _stored(model, binding)
    return {stored.get(name, name): value for name, value in updates.items()}


def _resident_kernel(model, data, binding, builder=None, required=None):
    from neuron_sim.runtime import conv as _conv, device as _device

    name = binding.segment
    if builder is not None:
        return _program(model, data, binding, builder, required)
    module = _implementation(model, name) or _import(name, 'kernel')
    if getattr(module, 'BINDING', None) != binding:
        raise ValueError(f'{name}: implementation binding mismatch')
    builder = getattr(module, 'build_resident', None)
    if builder is not None and 'counters' in signature(builder).parameters and 'G' not in signature(builder).parameters:
        return _counter_program(model, data, binding, module)
    if builder is not None and name != 'ray':
        return _program(model, data, binding, builder)
    if not callable(getattr(module, 'build', None)) or name == 'ray':
        raise MissingSegment(f'{name}: missing resident extension build')
    kernel = (_kernel(model, binding, plans=True) if isinstance(module, plan.Implementation) else
              model.cache((_device.__name__, name, 'build'), lambda: module.build(model, G=1)))
    if not isinstance(kernel, _conv.Kernel):
        raise MissingSegment(f'{name}: {type(kernel).__name__} is not a resident extension kernel')
    if (kernel.segment, kernel.reads, kernel.writes, kernel.G) != (name, binding.reads, binding.writes, 1):
        raise ValueError(f'{name}: kernel binding mismatch')
    reads = kernel.reads if kernel.input_names is None else kernel.input_names
    writes = kernel.writes if kernel.output_names is None else kernel.output_names
    required = tuple(port for port in binding.writes if prod(data.fields[port][0]))
    if (not required or reads != tuple(port for port in binding.reads if port in reads)
            or writes != required or len(reads) != len(kernel.shapes)):
        raise ValueError(f'{name}: incompatible resident ports')
    if kernel.partitions != 1 or getattr(data, 'placements', None):
        _device._check_placements(data, kernel)
    for port, shape, dtype in zip(reads, kernel.shapes, kernel.dtypes, strict=True):
        tail, logical = data.fields[port]
        rows, size = _stored_rows(data, port)
        if (not shape or shape[0] != rows or prod(shape[1:]) != size
                or not _compatible_dtype(logical, dtype)):
            raise ValueError(f'{name}: incompatible resident input {port}')
    key = (_device.__name__, name, data.nenv, kernel.G)
    resident = model.cache(key, lambda: _device._compile(kernel))
    executable, sources, targets = resident
    if resident.build_key != kernel.build_key or any(key.endswith('.must_alias_input') for key in sources):
        raise ValueError(f'{name}: incompatible or aliased resident executable')
    for mapping, metadata in ((sources, executable.input_tensors_info), (targets, executable.output_tensors_info)):
        for key, port in mapping.items():
            tail, dtype = data.fields[port]
            physical = _device._physical_dtype(dtype)
            info = metadata[key]
            rows, size = _stored_rows(data, port)
            if (info.shape[0] != rows or info.size != rows * size * physical.itemsize
                    or not _compatible_dtype(dtype, info.dtype)):
                raise ValueError(f'{name}: incompatible resident tensor {port}')
    return set(sources.values()), tuple(targets.values())


def _stored_rows(data, name):
    """Rows of one stored resident batch of field ``name`` and the elements of each row.

    ``(128, prod(tail))`` with the default layout; a field that spans P partitions per environment has the rows
    and row tail of its placement.
    """
    from neuron_sim.runtime import device as _device

    tail = data.fields[name][0]
    item = _device.placement(data, name)
    if item.partitions == 1:
        return _device._ROWS, prod(tail)
    return item.rows(), prod(item.row_tail(tail))


def _resident_envs(data, name):
    """Environments in one stored resident batch of field ``name``: 128, or ``128 / P``."""
    from neuron_sim.runtime import device as _device

    item = _device.placement(data, name)
    return _device._ROWS if item.partitions == 1 else item.envs()


def _compatible_dtype(logical, physical):
    from neuron_sim.runtime import device as _device

    return np.dtype(physical) == _device._physical_dtype(logical) or logical == np.uint32 == np.dtype(physical)


def _counter_program(model, data, binding, module):
    """Adapt the older (model, counters) packed ABI or an already dense producer."""
    from neuron_sim.runtime import resident_plan as resident

    def build():
        kernel = module.build(model, G=1)
        if kernel.input_names is None and len(kernel.shapes) != len(kernel.reads):
            kernel = module.build_resident(model, data.fields['overflow_count'][0][0])
        if (kernel.segment, kernel.reads, kernel.writes) != (binding.segment, binding.reads, binding.writes):
            raise ValueError(f'{binding.segment}: kernel binding mismatch')
        reads = kernel.reads if kernel.input_names is None else kernel.input_names
        inputs = {name: name for name in reads}
        outputs = {name: 'next_' + name for name in kernel.writes}
        _check_ports(data, binding, inputs, outputs)
        stage = resident.Stage(binding.segment, kernel, inputs, outputs)
        root = resident.Plan(inputs, {value: name for name, value in outputs.items()}, (stage,), outputs)
        return resident.build(model, root)

    return model.cache((__name__, binding, module.build), build)


def _check_ports(data, binding, inputs, outputs, required=None):
    allowed = {name for name in binding.writes if prod(data.fields[name][0])}
    if required is None:
        required = allowed
    if not outputs or set(inputs) - set(binding.reads) or not required <= set(outputs) <= allowed:
        raise ValueError(f'{binding.segment}: incompatible resident ports')


def resident_fields(model, binding):
    """The field table a resident Plan of the declared item with ``binding`` is expanded against.

    It holds ``layout.table(model)``, then the declared state and inputs of every item under their batch
    names (a ``uint64`` state field widened to two 32-bit words), then the ports of the item with
    ``binding`` that the batch stores under another name (``StepExtension.stored_as``) under their port
    names. A Plan names its ports as the item declared them, so the ports of a topic whose fields
    ``Sim.attach`` qualified (``cloth_position`` for ``position``) still resolve.
    """
    fields = layout.table(model)
    for item in plan.declarations(model):
        for spec in getattr(item, 'state', ()):
            fields[spec.name] = (replace(spec, shape=(*spec.shape, 2), tile_tail=None)
                                 if spec.kind == 'uint64' else spec)
        for spec in getattr(item, 'inputs', ()):
            fields[spec.name] = spec
    for port, field in _stored(model, binding).items():
        if field in fields:
            fields[port] = fields[field]
    return fields


def resident_scope(model, binding):
    """A copy of ``model`` whose resident field table is :func:`resident_fields` for ``binding``."""
    from neuron_sim.runtime import resident_plan as resident

    fields = resident_fields(model, binding)
    scope = replace(model)
    scope.cache((resident.__name__, 'fields'), lambda: fields)
    return scope


def _program(model, data, binding, builder, required=None):
    from neuron_sim.runtime import resident_plan as resident

    def build():
        root = builder(model) if required is not None else builder(model, G=1)
        if not isinstance(root, resident.Plan):
            raise TypeError(f'{binding.segment}: build_resident must return a resident Plan')
        _check_ports(data, binding, root.inputs, root.outputs, required)
        program = resident.build(resident_scope(model, binding), root)
        for name in root.inputs.keys() | root.outputs.keys():
            expected = resident.field_tensor(data, name)
            if name in root.inputs:
                resident._check(name, program.specs[name], expected)
            if name in root.outputs:
                resident._check(name, program.specs[program.commits[name]], expected)
        return program

    return model.cache((__name__, binding, builder, required), build)


def _splice(shape, dtype, width, pieces):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv

    size = prod(shape)
    copies = []
    end = 0
    for offset, source, length in pieces:
        if offset > end:
            copies.append((0, end, end, offset - end))
        for start in range(0, length, 4096):
            copies.append((1, offset + start, source + start, min(4096, length - start)))
        end = offset + length
    if end < size:
        copies.append((0, end, end, size - end))
    live = [count for index, _, _, count in copies if index]
    capacity = max(live)

    @nki.jit
    def merge(previous, block):
        result = nl.ndarray((1, size), previous.dtype, buffer=nl.shared_hbm)
        tile = nl.ndarray((1, capacity), block.dtype, buffer=nl.sbuf)
        for index, dest, start, count in copies:
            if index:
                nisa.dma_copy(dst=tile[:, :count], src=block[:, start:start + count])
                nisa.dma_copy(dst=result[:, dest:dest + count], src=tile[:, :count])
            else:
                nisa.dma_copy(dst=result[:, dest:dest + count], src=previous[:, start:start + count])
        return result

    return _conv.Kernel('resident_splice', ('previous', 'block'), ('result',), 1, {'DMA': len(copies) + len(live)},
                        capacity * dtype.itemsize, merge, ((1, size), (1, width)), (dtype, dtype))


def _pieces(shape, spans, rows):
    groups = shape[0]
    pixels, channels = (prod(shape[1:3]), prod(shape[3:])) if len(shape) >= 3 else (1, prod(shape[1:]))
    ends = [0] * groups
    for span in spans:
        group = span.camera
        if (not 0 <= group < groups or span.start != ends[group] or not 0 < span.count <= 128
                or span.start + span.count > rows * pixels):
            raise ValueError('invalid resident span')
        pieces = []
        cursor = span.start
        ends[group] += span.count
        while cursor < ends[group]:
            row, pixel = divmod(cursor, pixels)
            count = min(pixels - pixel, ends[group] - cursor)
            dest = ((row * groups + group) * pixels + pixel) * channels
            pieces.append((dest, (cursor - span.start) * channels, count * channels))
            cursor += count
        yield span.value, tuple(pieces)
    if ends != [rows * pixels] * groups:
        raise ValueError('incomplete resident spans')


def _compile_physical(kernel):
    """Packed leaves can use fewer than 128 SBUF partitions, unlike environment leaves."""
    from neuron_sim.runtime import conv as _conv, device as _device

    @contextmanager
    def compilation(folder):
        try:
            with kernel.compilation(folder):
                yield
        except ValueError as error:
            if not str(error).startswith('Unexpected SB allocation:'):
                raise
            path, = (Path(folder) / 'sg00').glob('bir_debug.*after-coloring_allocator_sb*.json')
            function, = json.loads(path.read_text())['functions']
            intervals = []
            for allocation in function['allocations']:
                for location in allocation.get('memorylocations', ()):
                    if location['type'] != 'SB' or location.get('runtime_reserved') is True:
                        continue
                    partitions, width = location['dims']
                    start = location['addr']
                    if (location['allocated'] is not True or not 0 < partitions <= _device._ROWS
                            or width <= 0 or start < 0 or type(location.get('runtime_reserved', False)) is not bool):
                        raise
                    intervals.append((start, start + width))
            used = end = 0
            for start, stop in sorted(intervals):
                used += max(0, stop - max(start, end))
                end = max(stop, end)
            if not 0 < used <= _conv.CAPACITY:
                raise _conv.CapacityError(f'{used} bytes/partition') from error
            kernel._allocations[kernel.build_key] = used

    packed = copy(kernel)
    packed.compilation = compilation
    return _device._compile(packed)


def _physical_leaf(model, leaf, values, pool, batch, rows, launches):
    from neuron_sim.runtime import conv as _conv, device as _device
    from neuron_sim.runtime import resident_plan as resident

    kernel = leaf.kernel
    if not isinstance(kernel, _conv.Kernel) or kernel.G != 1:
        raise ValueError(f'{leaf.path}: expected G=1 device leaf')
    call = model.cache((__name__, 'physical_leaf', kernel.build_key), lambda: _compile_physical(kernel))
    executable, sources, targets = call
    runtime, session = _device._runtime()
    reads, writes = {}, {}
    resident._ports(tuple(targets.values()), leaf.outputs)
    for key, port in sources.items():
        if key.endswith('.must_alias_input'):
            raise ValueError(f'{leaf.path}: in-place resident input')
        tensor = values[leaf.inputs[port]]
        info = executable.input_tensors_info[key]
        resident._check(port, (prod(tensor.shape) * tensor.dtype.itemsize, tensor.dtype),
                        (info.size, np.dtype(info.dtype)))
        reads[key] = tensor.tensor_ref
    for key, port in targets.items():
        value = leaf.outputs[port]
        info = executable.output_tensors_info[key]
        slot = batch, value
        if slot not in pool:
            ref = session.allocate_tensor(size=info.size, core_id=_device._CORE, name=port)
            pool[slot] = runtime.NrtpyTensor(ref, tuple(info.shape), np.dtype(info.dtype), port)
        values[value] = pool[slot]
        writes[key] = pool[slot].tensor_ref
    started = perf_counter()
    session.execute(executable.model_ref, reads, writes)
    launches.append(dict(kernel=kernel.segment, executed='chip', path=leaf.path, batch=batch, build_id=id(executable),
                         nenv=rows, seconds=perf_counter() - started, instructions=dict(kernel.instructions),
                         sbuf_peak=kernel.sbuf_peak))
    launches.allocations.append(dict(kernel=kernel.segment, nenv=rows, sbuf_allocated=call.sbuf_allocated))


def _merge(model, data, name, batch, rows, parts, pool, launches):
    from neuron_sim.runtime import device as _device
    from neuron_sim.runtime import resident_plan as resident

    tail, logical = data.fields[name]
    shape, dtype = (_device._ROWS, *tail), _device._physical_dtype(logical)
    if _device.placement(data, name).partitions > 1:
        shape = _device.stored_shape(data, name)
    previous = data.tensors[name][batch]
    for index, (block, pieces) in enumerate(parts):
        width = prod(block.shape)
        if block.dtype != dtype or any(start + count > width for _, start, count in pieces):
            raise ValueError(f'{name}: incompatible resident shard')
        key = (__name__, 'splice', shape, dtype, width, pieces)
        kernel = model.cache(key, lambda size=width, spans=pieces: _splice(shape, dtype, size, spans))
        slot = ('merge', name, index % 2)
        leaf = resident.Leaf(f'commit/{name}/{index}', model, kernel, {'previous': 'old', 'block': 'new'},
                             {'result': slot})
        values = {'old': previous, 'new': block}
        _physical_leaf(model, leaf, values, pool, batch, rows, launches)
        previous = values[slot]
        previous.shape = shape
    del pool[batch, slot]
    return previous


def _run_program(model, data, binding, program, tensors, pool):
    global _last_run
    from neuron_sim.runtime import device as _device

    started = perf_counter()
    launches = _device._LaunchLog()
    _device._LAST_ALLOCATIONS.set(launches.allocations)
    transfers = dict(bytes_in=0, uploads=0)
    scratch = pool.setdefault(('scratch',), {})
    pending = {}
    if program is not None:
        view = data.replace(tensors=tensors, written=set())
        _device._resident_launch(program, view, launches, transfers)
        if data.nenv:
            storage = view.workspaces[id(program)][1]
            for name, value in program.commits.items():
                workspace = storage[program.slots[value]]
                workspace[:] = tensors[name]
                pending[name] = workspace
        envs = _device._ROWS // getattr(program, 'partitions', 1)
        rows = data.nenv % envs
        if rows:
            for name in program.commits:
                batch = len(tensors[name]) - 1
                stored, size = _stored_rows(data, name)
                # The first ``rows`` environments of the last batch hold ``rows * stored / envs`` stored rows.
                parts = [(tensors[name][batch], ((0, 0, rows * (stored // envs) * size),))]
                if pool[name][batch] is not None:
                    scratch[batch, ('merge', name, 0)] = pool[name][batch]
                tensors[name][batch] = _merge(model, data, name, batch, rows, parts, scratch, launches)
    else:
        for batch, start in enumerate(range(0, data.nenv, _device._ROWS)):
            rows = min(_device._ROWS, data.nenv - start)
            physical, constants, commits = data.spare['physical', binding.segment, rows]
            values = {name: tensors[name][batch] for name in physical.inputs}
            values.update(constants)
            for leaf in physical.steps:
                _physical_leaf(model, leaf, values, scratch, batch, rows, launches)
            for name, spans in commits.items():
                parts = [(values[value], pieces) for value, pieces in spans]
                if pool[name][batch] is not None:
                    scratch[batch, ('merge', name, (len(parts) - 1) % 2)] = pool[name][batch]
                tensors[name][batch] = _merge(model, data, name, batch, rows, parts, scratch, launches)
    _last_run = dict(segment=binding.segment, device='trn', execution='chip', nenv=data.nenv,
                     **_chip_info(binding.segment, launches, transfers))
    if program is not None and program.commits:
        _last_run['resident_leaves'] = [[leaf.path, leaf.kernel.segment] for leaf in program.steps]
        _last_run['resident_commits'] = list(program.commits)
    _record(_last_run, perf_counter() - started, live=True)
    return pending


def _chip_info(segment, launches, transfers):
    counts = Counter()
    for launch in launches:
        counts.update(launch['instructions'])
    module = ops.label(segment, 'kernel')
    return dict(executed='chip', kernel=module, kernel_module=module, launches=list(launches), **transfers,
                instructions=dict(counts), sbuf_peak=max((item['sbuf_peak'] for item in launches), default=0))


def _publish(data, name, slots, owner, workspace, key=None):
    key = name if key is None else key
    data.tensors[name], owner[key] = slots, data.tensors[name]
    if workspace is not None:
        full = data.nenv // _resident_envs(data, name)
        workspace[:full] = owner[key][:full]
    data.written.add(name)


def _run_extension(model, data, step, frame, forward, ports):
    binding = step.render or step.extension.binding
    if ports is None:
        reads, writes = binding.reads, binding.writes
    elif isinstance(ports, tuple):
        reads, writes = ports
    else:
        reads, writes = ports.specs.keys() - ports.slots.keys(), ports.commits
    pool = data.spare.setdefault(('extension', binding), {})
    stored = {} if step.render else _stored(model, binding)
    ported = port_view(model, data, binding) if stored else data
    tensors, spare = {}, {}
    for name in reads:
        if step.render and name in IMAGES:
            tensors[name] = frame[name][0].copy()
        elif step.render and name in DIAGNOSTICS:
            tensors[name] = data.spare['blank', name].copy()
        else:
            tensors[name] = ported.tensors[name].copy()
    for name in writes:
        slots = pool.setdefault(name, [None] * len(ported.tensors[name]))
        if name in reads:
            for index, tensor in enumerate(slots):
                if tensor is not None:
                    spare[name, index] = tensor
        else:
            tensors[name] = slots.copy()
    if isinstance(ports, tuple):
        pending = {}
        view = ported.replace(tensors=tensors, spare=spare, written=set())
        run_segment(model, view, binding.segment, device='trn')
    else:
        pending = _run_program(model, ported, binding, ports, tensors, pool)
    for name in writes:
        pool[name] = tensors[name]
        if step.render:
            frame[name] = tensors[name], pool, pending.get(name)
        elif not forward or name in plan.forward_outputs(step.extension):
            _publish(data, stored.get(name, name), tensors[name], pool, pending.get(name), key=name)
    for name in step.outputs:
        _publish(data, name, *frame[name])
    if step.outputs:
        frame.clear()


# ``_resident_steps`` marks an extension whose implementation runs on the host on trainium (``resident_host``)
_HOST = 'host'


def _host_implementation(step):
    """The implementation of extension ``step`` when it runs on the host on trainium (``resident_host``), else
    None."""
    implementation = getattr(step.extension, 'implementation', None)
    if step.kind == 'extension' and implementation is not None and implementation.host and \
            implementation.resident_host:
        return implementation
    return None


def _write_rows(data, name, values):
    """Write all environment rows ``values`` of field ``name`` into the resident batch ``data``, one copy per
    stored batch (the last batch padded with environment zero, as an upload lays it out)."""
    from neuron_sim.runtime import device as _device
    from neuron_sim.sim import Sim

    size = _device.batch_envs(data, name)
    view = Sim._buffers(data.recorder)
    values = np.asarray(values, _device._physical_dtype(data.fields[name][1]))
    if not values.size:
        return
    for index, start in enumerate(range(0, data.nenv, size)):
        rows = values[start:start + size]
        if len(rows) < size:
            rows = np.concatenate((rows, np.broadcast_to(values[0], (size - len(rows), *values.shape[1:]))))
        tensor = _device._input(data, name, index, data.recorder)
        view.write(tensor=tensor, array=_device._rows(data, name, rows), offset=0)
    data.written.add(name)


def _run_host_extension(model, data, step, forward):
    """Run the host form of extension ``step`` (``Implementation.resident_host``) between the resident segments.

    The segment's read ports are copied from the resident batch, ``run`` computes on the host (launching the
    kernels it uses as standalone operator launches on the NeuronCore) and every written port is written back
    into the resident batch; with ``forward`` only the forward outputs, as on the other devices.
    """
    global _last_run
    from types import SimpleNamespace

    from neuron_sim.runtime import device as _device

    started = perf_counter()
    binding = step.extension.binding
    implementation = step.extension.implementation
    stored = _stored(model, binding)
    arrays = {}
    for name in dict.fromkeys(binding.reads + binding.writes):
        field = stored.get(name, name)
        if name in binding.reads:
            arrays[field] = _device.read_field(data, field)
        else:
            shape, dtype = data.fields[field]
            arrays[field] = np.zeros((data.nenv, *shape), dtype)
    batch = _ports(model, SimpleNamespace(nenv=data.nenv, dtype=data.dtype, **arrays), binding)
    result = implementation.run(model.cast(data.dtype), batch)
    for name, value in _outputs(data, batch, result, binding, forward=forward).items():
        _write_rows(data, stored.get(name, name), value)
    _last_run = dict(segment=binding.segment, device='trn', execution='host', nenv=data.nenv,
                     kernel=ops.label(binding.segment, 'host'))
    _record(_last_run, perf_counter() - started)


# ``_resident_steps`` marks a render pass that runs its reference on the host on trainium (``RenderChain.host``)
_HOST_PASS = 'host pass'


def _read_rows(data, name, tensors):
    """The environment rows of field ``name`` held in the stored batches ``tensors`` (a frame's images)."""
    from neuron_sim.runtime import device as _device
    from neuron_sim.sim import Sim

    shape, dtype = data.fields[name]
    result = np.empty((data.nenv, *shape), dtype)
    size = _device.batch_envs(data, name)
    view = Sim._buffers(data.recorder)
    for index, tensor in enumerate(tensors):
        rows = result[index * size:(index + 1) * size]
        rows[:] = _device._envs(data, name, view.read(tensor))[:len(rows)]
    return result


def _host_batch(model, data, frame):
    """Every field of the resident batch ``data`` copied to the host, the images of the current ``frame`` in place of
    the published ones, the diagnostics zero: the batch a render pass's reference reads (``_ports(whole=True)``)."""
    from neuron_sim.runtime import device as _device

    arrays = {}
    for name, (shape, dtype) in data.fields.items():
        if name in IMAGES and name in frame:
            arrays[name] = _read_rows(data, name, frame[name][0])
        elif name in DIAGNOSTICS:
            arrays[name] = np.zeros((data.nenv, *shape), dtype)
        else:
            arrays[name] = _device.read_field(data, name)
    names = tuple(arrays)
    cls = model.cache((__name__, 'host batch', names), lambda: make_data_class(names))
    return cls(data.nenv, data.dtype, **arrays)


def _run_host_pass(model, data, step, frame):
    """Run render pass ``step`` (``RenderChain.host``) on trainium: its reference on the host, between the kernels
    of the other passes.

    The pass reads a host copy of the resident batch (:func:`_host_batch`), as on the simulator, and its images go
    into the frame as stored batches the following passes read; the images of the chain's last pass are published,
    as a kernel pass publishes them. The inserts and variants the reference composes launch their kernels on the
    NeuronCore (the model statics hold the Sim's device).
    """
    global _last_run
    from neuron_sim.runtime import device as _device
    from neuron_sim.sim import Sim

    started = perf_counter()
    binding = step.render
    host = _host_batch(model, data, frame)
    batch = _ports(model, host, binding, whole=True)
    result = _import(binding.segment, 'reference').run(model.cast(data.dtype), batch)
    pool = data.spare.setdefault(('extension', binding), {})
    view = Sim._buffers(data.recorder)
    for name, value in _outputs(host, batch, result, binding, forward=False).items():
        size = _device.batch_envs(data, name)
        value = np.asarray(value, _device._physical_dtype(data.fields[name][1]))
        slots = list(pool.get(name) or [None] * len(data.tensors[name]))
        for index, start in enumerate(range(0, data.nenv, size)):
            rows = value[start:start + size]
            if len(rows) < size:
                rows = np.concatenate((rows, np.broadcast_to(value[0], (size - len(rows), *value.shape[1:]))))
            rows = _device._rows(data, name, rows)
            if slots[index] is None:
                slots[index] = _device._upload_local(data, rows, name, data.recorder)
            else:
                view.write(tensor=slots[index], array=rows, offset=0)
        pool[name] = slots
        frame[name] = slots, pool, None
    for name in step.outputs:
        _publish(data, name, *frame[name])
    if step.outputs:
        frame.clear()
    _last_run = dict(segment=binding.segment, device='trn', execution='host', nenv=data.nenv,
                     kernel=ops.label(binding.segment, 'host'))
    _record(_last_run, perf_counter() - started)


def _group_ports(steps, start, names):
    stop = start + len(names)
    reads, writes = set(), set()
    for member in steps[start:stop]:
        reads.update(set(member.render.reads) - writes)
        writes.update(member.render.writes)
    images = writes.intersection(IMAGES)
    required, remaining = set(), images.copy()
    last = steps[stop - 1]
    while not last.outputs:
        last = steps[stop]
        required.update(remaining.intersection(last.render.reads))
        remaining.difference_update(last.render.writes)
        stop += 1
    required.update(remaining.intersection(last.outputs))
    binding = Binding(names[0], tuple(sorted(reads)), tuple(sorted(images)), names)
    return binding, frozenset(required)


def _resident_steps(model, data, steps):
    chains = (item for item in plan.declarations(model) if isinstance(item, RenderChain))
    result, resident = [], {}
    index = 0
    while index < len(steps):
        step = steps[index]
        index += 1
        if _host_implementation(step) is not None:
            resident[len(result)] = _HOST
        elif step.kind in ('extension', 'render'):
            builder = required = None
            if step.render:
                if index == 1 or not steps[index - 2].render or steps[index - 2].outputs:
                    current = {names[0]: (names, builder) for names, builder in getattr(next(chains), 'groups', ())}
                # a group with a host pass runs pass by pass: the host pass between the kernels of the others
                if step.name in current and not any(_host_pass(model, name) for name in current[step.name][0]):
                    names, builder = current[step.name]
                    binding, required = _group_ports(steps, index - 1, names)
                    index += len(names) - 1
                    step = replace(step, render=binding, outputs=steps[index - 1].outputs)
                elif _host_pass(model, step.name):
                    resident[len(result)] = _HOST_PASS
                    result.append(step)
                    continue
            binding = step.render or step.extension.binding
            ported = data if step.render else port_view(model, data, binding)
            resident[len(result)] = (None if getattr(step.extension, 'resident', None) is not None else
                                     _resident_kernel(model, ported, binding, builder, required))
        elif step.name in ('fused_step', 'fused_smooth', 'fused_collision', 'fused_constraint_solve',
                           'integrate_finish_fused'):
            _prepare_group(model, data, step.name)
        result.append(step)
    return result, resident


_STEP_LIMIT = None


def _prepare_group(model, data, name):
    from neuron_sim.runtime import device as adapter

    module = ops.locate(name, 'kernel')
    builder = getattr(module, 'build_resident', None)
    if builder is not None:
        return _prepare_resident_group(model, name, builder)
    group = getattr(data, 'envs_per_partition', 1)
    kernel = model.cache(adapter.build_key(name, group), lambda: module.build(model, G=group))
    if name == 'fused_step' and _STEP_LIMIT is not None and kernel.sbuf_peak > _STEP_LIMIT:
        from neuron_sim.runtime.conv import CapacityError

        raise CapacityError(f'{kernel.sbuf_peak} bytes/partition exceeds step budget {_STEP_LIMIT}')
    key = (adapter.__name__, name, data.nenv, kernel.G)
    model.cache(key, lambda: adapter._compile(kernel))


def _prepare_resident_group(model, name, builder):
    from neuron_sim.runtime import device as adapter
    from neuron_sim.runtime import resident_plan as _resident_plan

    def build_program():
        root = builder(model, G=1)
        if not isinstance(root, _resident_plan.Plan):
            raise TypeError(f'{name}: build_resident must return a resident Plan')
        return _resident_plan.build(model, root)

    key = (adapter.__name__, name, 'resident', builder)
    program = model.cache(key, build_program)
    for step in program.steps:
        key = (adapter.__name__, 'resident_leaf', step.kernel.build_key)
        step.model.cache(key, lambda leaf=step: adapter._Executable(
            _resident_plan._compile(leaf, program.specs), leaf.kernel))


def _device_steps(model, data, schedule):
    """Resolve every executable before the first state-changing launch."""
    from nki.compiler._errors import NCCError

    from neuron_sim.runtime.conv import CapacityError

    if schedule.cone_collision:
        return schedule.steps, 'segments', 'specialized cone collision'
    groups = plan.fusion_groups(schedule)
    if not groups:
        return schedule.steps, 'segments', 'unsupported plan'
    if groups[2][-1] == 'qfrc_constraint':
        return schedule.steps, 'segments', 'explicit acceleration copy and constraint reset'
    try:
        steps, _ = _resident_steps(model, data, [plan.Step('segment', 'fused_step', 'integrate', 'step')])
        return steps, 'step', None
    except (CapacityError, NotImplementedError, NCCError) as error:
        reason = str(error)
    if plan.whole_step_sensors(groups):
        return schedule.steps, 'segments', reason + '; position and velocity sensors need the whole fused step'
    names = ['fused_smooth']
    if groups[1]:
        names.append('fused_collision')
    if groups[2][-1] not in ('solve_cg', 'solve_newton', 'newton_islands'):
        return schedule.steps, 'segments', reason + '; unsupported constraint group'
    names.extend(('fused_constraint_solve', 'integrate_finish_fused'))
    steps = [plan.Step('segment', name, 'integrate', 'group') for name in names]
    try:
        steps, _ = _resident_steps(model, data, steps)
    except (CapacityError, NotImplementedError, NCCError) as error:
        return schedule.steps, 'segments', reason + '; ' + str(error)
    return steps, 'groups', reason


def _substep_program(model, data, device, steps, count, unroll, settings=StepSettings()):
    """Isolate the adapters' segment-keyed caches for each static variant.

    A variant is a copy of ``model`` that carries the fused step built for ``count`` substeps, ``unroll`` and
    ``settings``. The plain single step uses ``model`` itself.
    """
    from neuron_sim.runtime import conv as _conv, device as _device
    from neuron_sim.runtime.fused import fused_step

    group = settings.envs_per_partition
    kernel = fused_step.build(model, G=group, K=count, unroll=unroll, **settings.build_options())
    if settings.is_default():
        key = (__name__, 'substeps', count, unroll)
        variant = model.cache(key, lambda: replace(model)) if count > 1 else model
    else:
        variant = model.cache((__name__, 'substeps', count, unroll, settings), lambda: replace(model))
    if device == 'trn':
        variant.cache(_device.build_key('fused_step', group), lambda: kernel)
        _resident_steps(variant, data, steps)
    else:
        variant.cache((_conv.__name__, 'fused_step', 1), lambda: kernel)
    return variant


def _newton_applies(schedule):
    """Whether the step of ``schedule`` solves with the Newton solver without islands."""
    return any(step.kind == 'segment' and step.name == 'solve_newton' for step in schedule.steps)


def _no_rows(schedule):
    """Whether ``schedule`` has no constraints: the step zeroes ``qfrc_constraint`` instead of solving."""
    return any(step.kind == 'zero' and step.name == 'qfrc_constraint' for step in schedule.steps)


def _dense_reason(schedule):
    """Why ``dense_inertia`` and ``matrix_engine_hessian`` are dropped for ``schedule``; see ``_newton_applies``."""
    return NO_ROWS_REASON if _no_rows(schedule) else DENSE_REASON


def _exit_reason(schedule):
    """Why ``convergence_exit`` is dropped for ``schedule``; see ``_exit_applies``."""
    return EXIT_NO_ROWS_REASON if _no_rows(schedule) else EXIT_REASON


def _exit_applies(model, schedule):
    """Whether ``convergence_exit`` changes the fused step of ``model``.

    It needs the Newton solver without islands, tolerance > 0 and iterations > 1; the fused step emits the
    early exit under the same conditions.
    """
    return bool(model.opt.tolerance > 0 and model.opt.iterations > 1 and _newton_applies(schedule))


def _refusals(device):
    """The errors that mean the fused step cannot run a model with the settings asked for."""
    from neuron_sim.runtime.conv import CapacityError

    errors = (plan.UnsupportedPlanError, CapacityError, NotImplementedError)
    if device == 'trn':
        from nki.compiler._errors import NCCError

        errors += (NCCError,)
    return errors


def _setting_refusal(error, count, group):
    """The package error that refuses ``substeps`` ``count`` or ``envs_per_partition`` ``group`` for ``error``.

    ``error`` is one of :func:`_refusals`. A ValueError (such as a step that does not fit SBUF) becomes a
    ``SettingError``, anything else an ``UnsupportedSettingError``; the message names the settings asked for
    and keeps the original text. The caller raises it ``from error``.
    """
    from neuron_sim.errors import SettingError, UnsupportedSettingError

    asked = []
    if count > 1:
        asked.append(f'substeps={count}')
    if group > 1:
        asked.append(f'envs_per_partition={group}')
    what = ' and '.join(asked)
    kind = SettingError if isinstance(error, ValueError) else UnsupportedSettingError
    return kind(f'{what}: the fused step cannot run this model: {error}')


def _step_route(m, d, device, nstep, count, unroll, settings):
    """Prepare the whole fused step for ``nstep`` steps in launches of ``count`` substeps.

    Return ``(chunks, iterations, grouped, single, route)``: the launches of ``count`` substeps, the launches
    in all, the model variant of each kind and the route record. Nothing has run yet when this raises.
    """
    chunks, tail = divmod(nstep, count)
    steps = [plan.Step('segment', 'fused_step', 'integrate', 'step')]
    grouped = single = m
    if chunks:
        grouped = _substep_program(m, d, device, steps, count, unroll, settings)
    if tail:
        single = _substep_program(m, d, device, steps, 1, False, settings)
    route = {'path': 'step', 'fallback_reason': None, 'substeps': count, 'unroll': unroll}
    if not settings.is_default():
        from neuron_sim.runtime.fused import fused_step

        kernel = fused_step.build(m, G=settings.envs_per_partition, K=count if chunks else 1,
                                  unroll=unroll if chunks else False, **settings.build_options())
        route.update(envs_per_partition=settings.envs_per_partition,
                     convergence_exit=bool(kernel.convergence_exit),
                     balance_engines=settings.balance_engines)
        if settings.dense_inertia or settings.matrix_engine_hessian:
            route.update(dense_inertia=bool(kernel.dense_inertia),
                         matrix_engine_hessian=bool(kernel.matrix_engine_hessian))
    return chunks, chunks + tail, grouped, single, route


# The passes of the step that place the bodies and give their velocities from qpos, qvel and the mocap poses (a
# declared centre-of-mass pass, phase replace_com_pos, runs in place of com_pos), and the key of the scratch storage
# that runs them on a resident batch (``DeviceData.workspaces``).
KINEMATICS = ('kinematics', 'com_pos', 'com_vel')
_KINEMATICS_SCRATCH = (__name__, 'kinematics')


def kinematics_steps(m: Model) -> list:
    """The steps of ``m``'s step plan that :func:`kinematics` runs, in plan order: ``kinematics``, the
    centre-of-mass pass (``com_pos`` or the declared pass that replaces it) and ``com_vel``."""
    schedule = m.cache((__name__, 'plan', 'kinematics'), lambda: plan.build_plan(m))
    return [step for step in schedule.steps
            if (step.kind == 'segment' and step.name in KINEMATICS) or step.group == 'replace_com_pos']


def _writes(step):
    """The batch fields plan step ``step`` (a segment or an extension) writes."""
    if step.kind == 'segment':
        return _import(step.name, 'static').BINDING.writes
    return tuple(plan.batch_field(step.extension, port) for port in step.extension.binding.writes)


def kinematics(m: Model, d: Data, names, *, device) -> dict:
    """Fields ``names`` of the body poses and velocities ``d`` gives, with ``d`` left unchanged.

    Runs the steps of :func:`kinematics_steps` (the kinematics, centre-of-mass and body-velocity passes the step
    starts with, the same segments on the same device) on the positions, velocities, mocap poses and body records
    of ``d`` and returns ``{name: array}`` for ``names``, which must be among the fields those passes write
    (``xpos``, ``xquat``, ``xmat``, ``xipos``, ``ximat``, ``subtree_com``, ``cinert``, ``cdof``, ``cvel``, ...). A
    forward pass gives the same values: these are the passes of it that they depend on.

    On cpu and the simulator the passes run on a copy of ``d``. On trainium they run on the resident batch itself,
    reading its fields in place, and every field they write goes to scratch storage of the batch
    (``DeviceData.workspaces``), allocated on the first call and reused: no published tensor of the batch is
    written, and only the asked fields are read back to the host. A batch whose environments are packed (more than
    one per partition) or split across cores runs no topic extension, so it never reaches here.
    """
    device = _device(device)
    steps = kinematics_steps(m)
    written = {name for step in steps for name in _writes(step)}
    unknown = sorted(set(names) - written)
    if unknown:
        raise ValueError(f'kinematics: {", ".join(unknown)}: not written by {", ".join(KINEMATICS)}')
    with envs_per_partition(1):
        if device == 'trn':
            return _resident_kinematics(m, d, steps, written, names)
        data = bind_batch(m, d.replace(**{field.name: getattr(d, field.name).copy()
                                         for field in dataclasses_fields(d) if field.name not in ('nenv', 'dtype')}))
        for step in steps:
            if step.kind == 'segment':
                data = run_segment(m, data, step.name, device=device)
            else:
                data = data.replace(**_run_binding(m, data, step.extension.binding, device, forward=True))
    return {name: getattr(data, name) for name in names}


def _resident_kinematics(m, d, steps, written, names):
    """:func:`kinematics` on the resident batch ``d``: the passes read its tensors and write scratch ones.

    The view the passes run on holds, for every field they write, a scratch tensor list of the batch's
    ``workspaces`` (and its own spare and workspace storage, which the launches swap and allocate in), and the
    batch's own tensor lists for the fields they only read. A pass that reads a field it writes (the centre-of-mass
    pass reads and writes ``xipos``) reads the scratch tensor kinematics wrote before it.
    """
    from neuron_sim.runtime import device as _device

    data = bind_batch(m, d)
    if not data.nenv:
        return {name: np.zeros((0, *data.fields[name][0]), data.fields[name][1]) for name in names}
    _, scratch = data.workspaces.setdefault(_KINEMATICS_SCRATCH, (_KINEMATICS_SCRATCH, {}))
    tensors = scratch.setdefault('tensors', {})
    for name in written:
        tensors.setdefault(name, [None] * len(data.tensors[name]))
    view = data.replace(tensors={**data.tensors, **tensors}, spare=scratch.setdefault('spare', {}),
                        workspaces=scratch.setdefault('workspaces', {}), written=set(data.written))
    for step in steps:
        if step.kind == 'segment':
            run_segment(m, view, step.name, device='trn')
        else:
            run_segment(m, port_view(m, view, step.extension.binding), step.extension.binding.segment, device='trn')
    # a launch swaps scratch tensors inside these lists and fills them in place; keep the lists the view holds
    tensors.update((name, view.tensors[name]) for name in written)
    return {name: _device.read_field(view, name) for name in names}


def run_plan(m: Model, d: Data, *, device, nstep=1) -> Data:
    """Execute nstep whole schedules; zero executes only the forward stages.

    The ``envs_per_partition``, ``convergence_exit``, ``balance_engines``, ``dense_inertia`` and
    ``matrix_engine_hessian`` settings in force run the steps as one fused program on the simulator and
    trainium; the reference device ignores them. Where they cannot run, ``envs_per_partition`` above 1 is
    refused and the switches are dropped, with the reasons in ``sim.last_run()['settings_ignored']``.
    ``matrix_engine_hessian`` implies ``dense_inertia``; where only the matrix Hessian cannot run, it alone is
    dropped.

    Refusals raise package errors: :class:`~neuron_sim.errors.SettingError` (also a ValueError) when the
    trainium state was placed with another ``envs_per_partition``, or when the fused step cannot run the model
    with ``substeps`` above 1 or ``envs_per_partition`` above 1 because of a value (for example a step that
    does not fit SBUF); :class:`~neuron_sim.errors.UnsupportedSettingError` (also a NotImplementedError) when
    the fused step does not support the model, or ``envs_per_partition`` above 1 meets ``nstep == 0`` or topic
    extensions or renders. A wrapped refusal keeps the original error as its ``__cause__``.
    """
    global _last_run
    _last_run = None
    device = _device(device)
    if isinstance(nstep, bool) or not isinstance(nstep, Integral):
        raise TypeError("nstep must be a nonnegative integer")
    if nstep < 0:
        raise ValueError("nstep must be a nonnegative integer")
    slots = (tuple(plan.COLLISION_STEPS), tuple(plan.CONSTRAINT_STEPS), tuple(plan.SOLVE_STEPS))
    fuse = plan.fusion_enabled()
    key = (__name__, 'plan', slots)
    schedule = m.cache((*key, 'fused') if fuse else key, lambda: plan.build_plan(m))
    steps = plan.forward_steps(schedule) if nstep == 0 else schedule.steps
    if device == 'trn' and plan.declarations(m):
        from neuron_sim.runtime.device import DeviceData

        if not isinstance(d, DeviceData):
            raise TypeError('trainium extensions require resident DeviceData')
        if d.shards:
            from neuron_sim.errors import UnsupportedSettingError

            raise UnsupportedSettingError('sharding requires a physics-only plan')
    d = bind_batch(m, d)
    resident = {}
    route = None
    count, unroll = plan.SUBSTEPS.get()
    settings = step_settings()
    if device == 'reference':
        settings = StepSettings()
    elif device == 'trn':
        stored = getattr(d, 'envs_per_partition', 1)
        if settings.envs_per_partition not in (1, stored):
            from neuron_sim.errors import SettingError

            if not hasattr(d, 'envs_per_partition'):
                raise SettingError(f'envs_per_partition={settings.envs_per_partition} needs state placed on '
                                   'trainium with that setting; set it when the Sim is created')
            plural = 's' if stored != 1 else ''
            raise SettingError(f'this simulation keeps {stored} environment{plural} per partition on the device; '
                               'set envs_per_partition when the Sim is created')
        settings = replace(settings, envs_per_partition=stored)
    packed = settings.envs_per_partition > 1
    if packed and (nstep == 0 or plan.declarations(m)):
        from neuron_sim.errors import UnsupportedSettingError

        raise UnsupportedSettingError('envs_per_partition > 1 runs whole steps of a physics-only simulation; '
                                      'a forward (nstep=0), topic extensions and renders need 1')
    ignored = None
    if not settings.is_default() and nstep == 0:
        settings, ignored = StepSettings(), 'sim.forward() does not run the fused step'
    elif not settings.is_default() and plan.declarations(m):
        settings, ignored = StepSettings(), 'topic extensions and renders do not run in the fused step'
    else:
        reasons = []
        if settings.convergence_exit and not _exit_applies(m, schedule):
            settings = replace(settings, convergence_exit=False)
            reasons.append(_exit_reason(schedule))
        if settings.matrix_engine_hessian:
            settings = replace(settings, dense_inertia=True)
        if settings.dense_inertia and not _newton_applies(schedule):
            settings = replace(settings, dense_inertia=False, matrix_engine_hessian=False)
            reasons.append(_dense_reason(schedule))
        elif settings.matrix_engine_hessian:
            _load_fused(device)
            from neuron_sim.runtime.fused import fused_step

            why = fused_step.matrix_engine_reason(m)
            if why is not None:
                settings = replace(settings, matrix_engine_hessian=False)
                reasons.append(f'matrix_engine_hessian does not apply ({why}); the Hessian stays on the Vector '
                               'engine')
        ignored = '; '.join(reasons) or None
    special = not settings.is_default()
    iterations = max(1, nstep)
    chunks = 0
    grouped = single = m
    routed = False
    if device == 'trn' and plan.declarations(m):
        steps, resident = _resident_steps(m, d, steps)
        routed = True
    elif (count > 1 or special) and nstep and d.nenv and device != 'reference' and not plan.declarations(m):
        _load_fused(device)
        try:
            chunks, iterations, grouped, single, route = _step_route(m, d, device, nstep, count, unroll, settings)
            steps = [plan.Step('segment', 'fused_step', 'integrate', 'step')]
            routed = True
        except _refusals(device) as error:
            if count > 1 or packed:
                raise _setting_refusal(error, count, settings.envs_per_partition) from error
            ignored = f'the fused step cannot run this model: {error}'
    if (not routed and fuse and device == 'trn' and nstep and steps and getattr(schedule, 'fusion_candidate', False)
            and d.nenv):
        if d.dtype != np.float32:
            raise TypeError('device="trainium" requires float32 Data')
        key = (__name__, 'fusion', slots, d.nenv, _STEP_LIMIT)
        steps, path, reason = m.cache(key, lambda: _device_steps(m, d, schedule))
        route = {'path': path, 'fallback_reason': reason}
    records = []
    try:
        for iteration in range(iterations):
            frame = {}
            for index, step in enumerate(steps):
                started = perf_counter()
                if (step.kind in ('segment', 'extension', 'render')
                        or (device == 'trn' and step.kind in ('copy', 'zero'))):
                    try:
                        if device == 'trn' and resident.get(index) is _HOST:
                            _run_host_extension(m, d, step, nstep == 0)
                        elif device == 'trn' and resident.get(index) is _HOST_PASS:
                            _run_host_pass(m, d, step, frame)
                        elif device == 'trn' and step.kind in ('extension', 'render'):
                            _run_extension(m, d, step, frame, nstep == 0, resident[index])
                        elif step.kind == 'extension':
                            updates = _run_binding(m, d, step.extension.binding, device, forward=nstep == 0)
                            d = d.replace(**updates)
                        elif step.kind == 'render':
                            frame.update(_run_binding(m, d, step.render, device, frame=frame))
                            if step.outputs:
                                d = d.replace(**{name: frame[name] for name in step.outputs})
                                frame.clear()
                        else:
                            segment = step.name if step.kind == 'segment' else step
                            model = grouped if iteration < chunks else single
                            if schedule.activation_committed and step.stage == 'integrate' and step.kind == 'segment':
                                # A committed activation comes from an actuator extension, and extensions force
                                # default settings (see above), so the plain model is the one to copy here.
                                model = m.cache((__name__, 'rigid_only'), lambda: replace(
                                    m, opt=replace(m.opt, disableflags=m.opt.disableflags | DisableBit.ACTUATION)))
                            d = run_segment(model, d, segment, device=device)
                    except MissingSegment as error:
                        if device == 'trn' and step.name == 'contact_assemble':
                            raise
                        raise MissingSegment(
                            f"Plan iteration {iteration + 1}, step {index + 1} "
                            f"({step.stage}/{step.name}): {error}"
                        ) from error
                    records.append(last_run())
                else:
                    if step.kind == "copy":
                        destination, source = (name.strip() for name in step.name.split("<-"))
                        d = d.replace(**{destination: getattr(d, source).copy()})
                    elif step.kind == "zero":
                        d = d.replace(**{step.name: np.zeros_like(getattr(d, step.name))})
                    else:
                        raise ValueError(f"Unknown plan step kind {step.kind!r}: {step.name}")
                    record = {"segment": step.name, "device": device, "execution": "host", "kernel": None}
                    _record(record, perf_counter() - started)
                    records.append(record)
    except Exception:
        _last_run = None
        raise
    execution = {'reference': 'reference', 'sim': 'simulator', 'trn': 'chip'}[device]
    if device == 'trn' and any(step['execution'] != 'chip' for step in records):
        execution = 'mixed'
    _last_run = {"segment": "plan", "device": device, "execution": execution,
                 "kernel": None, "nstep": int(nstep), "steps": records}
    if route is not None:
        _last_run.update(route)
    if ignored is not None:
        _last_run['settings_ignored'] = ignored
    return d
