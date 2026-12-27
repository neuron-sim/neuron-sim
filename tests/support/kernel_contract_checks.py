"""Host-only contract checks. Never imported by simulator dispatch."""

import json
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path
from time import perf_counter

import numpy as np

from neuron_sim import ops
from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime import launcher, layout, loader
from tests.support import chip_replay, chip_replay_constraint
from tests.support import fixtures as testing

STAGES = {"subtree_vel": ("mj_fwdPosition", "mj_comVel"), "check_state": (), "velocity": ("mj_fwdPosition",),
          "kinematics": ()}


def _stages(segment):
    try:
        module = ops.locate(segment, "static")
    except ops.MissingOperator as error:
        if not error.concerns(segment, "static"):
            raise
        module = None
    if hasattr(module, "STAGES"):
        return module.STAGES
    if segment in STAGES:
        return STAGES[segment]
    raise ValueError(f"{segment} declares no prerequisite stages: add STAGES = (...) to {ops.label(segment, 'static')}")


def fixture(segment, model, nenv, seed):
    stages = _stages(segment)
    mjm = testing.model(model)
    state = testing.staged(mjm, testing.states(mjm, nenv, seed), *stages)
    converted = loader.put_model(mjm)
    return converted, loader.put_data(mjm, state, converted, np.float32)


def _module(segment):
    return ops.locate(segment, "kernel")


@contextmanager
def simulator_only(launch=True):
    """Test-only execution witness; fail even when a fallback agrees numerically.

    The reference is never allowed to run. ``launch=False`` is for calls with no kernel work (every sampled
    output has zero elements): there the simulator must not launch either. ``launch=None`` only bars the reference
    (a chip helper that counts the device launches itself). Inside ``executor.using('trn')``
    (a simulator test run again on the chip, ``tests/support/chip_rerun.py``) the witness is the device launch
    of ``neuron_sim.runtime.executor`` instead of the simulator.
    """
    import nki._simulator as backend

    from neuron_sim.runtime import executor

    root = Path(_conv.__file__).resolve().parents[2]
    units = [ops.get(name) for name in ops.names(internal=True)]
    numpy_ref = {str(root.joinpath(*unit.module.split("."), "reference.py")) for unit in units
                 if unit.shape == "package" and unit.reference}
    numpy_ref |= {str(root.joinpath(*unit.module.split("."))) + ".py" for unit in units
                  if unit.shape == "module" and unit.reference and not unit.kernel}
    # Inside a chip replay (tests.support.chip_replay or chip_replay_constraint), or with the executor on 'trn',
    # launches go to a NeuronCore and the device launch is the witness.
    replay = chip_replay.witness() or chip_replay_constraint.witness()
    device = replay is not None or executor.current() == 'trn'
    witness = replay or (executor._launch_on_device if device else backend.simulate_kernel).__code__
    where = 'the Trainium core' if device else 'NKI simulator'
    called = False
    old = sys.getprofile()

    def observe(frame, event, arg):
        nonlocal called
        if event == "call":
            if frame.f_code.co_filename in numpy_ref:
                raise AssertionError(("device run" if device else "simulator") + " called the reference")
            called |= frame.f_code is witness
        if old is not None:                 # a nested witness: the enclosing one sees the same calls
            old(frame, event, arg)

    sys.setprofile(observe)
    try:
        yield
    finally:
        sys.setprofile(old)
    if launch:
        assert called, f"{where} did not execute"
    elif launch is not None:
        assert not called, f"{where} launched for a call with no work"


@contextmanager
def trainium_only(launch=True):
    """The chip counterpart of :func:`simulator_only`: every standalone launch of the block runs on a NeuronCore.

    The block runs inside ``runtime.executor.using('trn')``; neither the NumPy reference nor the NKI simulator may
    run in it, and at least one launch must reach the device (none with ``launch=False``).
    """
    import nki._simulator as backend

    from neuron_sim.runtime import executor

    root = Path(_conv.__file__).resolve().parents[2]
    units = [ops.get(name) for name in ops.names(internal=True)]
    numpy_ref = {str(root.joinpath(*unit.module.split("."), "reference.py")) for unit in units
                 if unit.shape == "package" and unit.reference}
    numpy_ref |= {str(root.joinpath(*unit.module.split("."))) + ".py" for unit in units
                  if unit.shape == "module" and unit.reference and not unit.kernel}
    witness = backend.simulate_kernel.__code__
    old = sys.getprofile()

    def observe(frame, event, arg):
        if event == "call":
            if frame.f_code.co_filename in numpy_ref:
                raise AssertionError("trainium launch called the reference")
            if frame.f_code is witness:
                raise AssertionError("trainium launch ran the NKI simulator")
        if old is not None:
            old(frame, event, arg)

    with executor.using("trn") as scope:
        sys.setprofile(observe)
        try:
            yield scope
        finally:
            sys.setprofile(old)
    if launch:
        assert scope.launches, "no launch reached the NeuronCore"
    else:
        assert not scope.launches, "a NeuronCore launch for a call with no work"


_FUNCTIONS = {}


def launch_function(function, args, returns_tuple=None):
    """Launch a bare NKI kernel function once on the NeuronCore, as ``nki.simulate(function)(*args)`` in the simulator.

    For the probe kernels that simulator tests build without a ``conv.Kernel``; only inside :func:`trainium_only`.
    The outputs come back in the function's return order with the shapes it declared, as one array when there is
    exactly one (a tuple with ``returns_tuple=True``, for a function that returns a 1-tuple).
    """
    from tempfile import TemporaryDirectory

    from neuron_sim.runtime import device as _device
    from neuron_sim.runtime import executor
    from neuron_sim.sim import Sim

    scope = executor._SCOPE.get()
    assert scope is not None and scope.device == "trn", "launch_function runs inside trainium_only()"
    arrays = [np.ascontiguousarray(value) for value in args]
    shapes = tuple(array.shape for array in arrays)
    dtypes = tuple(array.dtype for array in arrays)
    key = function, shapes, dtypes
    runtime, session = _device._runtime()
    if key not in _FUNCTIONS:
        reads = tuple(f"input_{index}" for index in range(len(arrays)))
        kernel = _conv.Kernel(getattr(function, "__name__", "kernel"), reads, (), 1, {}, 0, function, shapes,
                              input_dtypes=dtypes)
        with TemporaryDirectory(prefix="neuron_function_") as folder:
            compiled, tensors = _device._compile_neff(kernel, folder)
            model = runtime.NrtpyModel.load_from_neff(compiled.neff_path, core_id=_device._CORE)
        sources = dict(zip(tensors, range(len(arrays)), strict=True))
        targets = [(spec.name, tuple(int(axis) for axis in spec.shape)) for spec in compiled.output_specs]
        _FUNCTIONS[key] = model, sources, targets
    model, sources, targets = _FUNCTIONS[key]
    buffers = Sim._buffers(dict.fromkeys(("bytes_in", "uploads", "bytes_out", "downloads"), 0))
    inputs = {}
    for name, info in model.input_tensors_info.items():
        index = sources[name.removesuffix(".must_alias_input")]
        assert arrays[index].nbytes == info.size and arrays[index].dtype == np.dtype(info.dtype), name
        inputs[name] = buffers.write(array=arrays[index], name=name, core=_device._CORE).tensor_ref
    results, outputs = [], {}
    for name, shape in targets:
        info = model.output_tensors_info[name]
        ref = session.allocate_tensor(size=info.size, core_id=_device._CORE, name=name)
        results.append((runtime.NrtpyTensor(ref, tuple(info.shape), np.dtype(info.dtype), name), shape))
        outputs[name] = results[-1][0].tensor_ref
    session.execute(model.model_ref, inputs, outputs)
    scope.launches += 1
    CHIP_BODY["launches"] += 1
    values = tuple(buffers.read(tensor).reshape(shape) for tensor, shape in results)
    return values if returns_tuple or len(values) != 1 else values[0]


CHIP_BODY = {"armed": False, "launches": 0}


def on_trainium(monkeypatch, returns_tuple=None):
    """Run a simulator test body on the chip: its ``simulator_only`` witnesses become :func:`trainium_only`, and a
    bare ``nki.simulate(function)(*args)`` inside them launches the function with :func:`launch_function`.

    The NKI simulator itself is refused for the rest of the test, whichever way it is reached, and
    ``tests/chip/conftest.py`` fails the test when no launch reached the NeuronCore.
    """
    import nki
    from nki.framework import _simulate

    from neuron_sim.runtime import executor

    def refuse(self, *args, **kwargs):
        raise AssertionError("a chip test ran the NKI simulator")

    device = executor._launch_on_device

    def counted(kernel, args):
        CHIP_BODY["launches"] += 1
        return device(kernel, args)

    CHIP_BODY.update(armed=True, launches=0)
    monkeypatch.setattr(_simulate.SimulateKernel, "__call__", refuse)
    monkeypatch.setattr(executor, "_launch_on_device", counted)
    monkeypatch.setattr(sys.modules[__name__], "simulator_only", trainium_only)
    monkeypatch.setattr(nki, "simulate", lambda function: lambda *args: launch_function(function, args,
                                                                                       returns_tuple))


@contextmanager
def launches():
    """Record the kernel launches of the block: yields a list that gets the function of each launched kernel.

    Here a launch is a call of ``nki.simulate``; a chip replay (``tests/support/chip_replay_solver.py``) records the
    block's launches on the NeuronCore instead.
    """
    import nki

    simulate = nki.simulate
    calls = []

    def observe(function):
        calls.append(function)
        return simulate(function)

    nki.simulate = observe
    try:
        yield calls
    finally:
        nki.simulate = simulate


def resident_view(model, data):
    """Attach a Sim reader to an already staged state, without resetting it."""
    from neuron_sim.runtime.accounting import Recorder
    from neuron_sim.runtime import device as _device
    from neuron_sim.sim import Sim

    view = Sim.__new__(Sim)
    view._model, view._device, view._adapter = model, 'trn', _device
    view._data = _device.upload(model, data)
    view._fields = frozenset(view._data.fields)
    view._recorder = Recorder()
    return view


def _outputs(model, data, kernel, device):
    if device == 'sim':
        actual = kernel.simulate(data)
        return {name: getattr(actual, name) for name in kernel.writes}
    if device != 'trn':
        raise ValueError('expected sim or trn')
    if kernel.G == 1:
        state = launcher.run_segment(model, data, kernel.segment, device='trn')
        assert launcher.last_run()['executed'] == 'chip'
        return resident_view(model, state).read(*kernel.writes)

    from neuron_sim.runtime import device as _device

    # G environments share each partition: batches of 128 * G consecutive environments, partition p holding
    # environments p * G .. p * G + G - 1, as device.upload places them under envs_per_partition(G).
    padded, valid = layout.pad(data, kernel.G)
    packed = _device.DeviceData(padded.nenv, data.dtype, {}, {}, {}, envs_per_partition=kernel.G)
    for name in dict.fromkeys((*kernel.reads, *kernel.writes)):
        array = getattr(padded, name)
        packed.fields[name] = (array.shape[1:], array.dtype)
        batches = array.reshape(-1, packed.batch_rows, *array.shape[1:]) if array.size else ()
        packed.tensors[name] = [_device._upload_batch(batch, name, packed.recorder) for batch in batches]
    _device._launch(model, packed, kernel, [])
    fields = resident_view(model, packed).read(*kernel.writes)
    return {name: value[valid] for name, value in fields.items()}


def check_against_reference(segment, model, nenv, G, seed, device='sim', launch=True):
    """``launch=False`` (simulator only): the case has no kernel work, every written field is empty."""
    converted, data = fixture(segment, model, nenv, seed)
    expected = launcher.run_segment(converted, data, segment, device="reference")
    with simulator_only(launch) if device == 'sim' else nullcontext():
        kernel = _module(segment).build(converted, G)
        got = _outputs(converted, data, kernel, device)
    want = {name: getattr(expected, name) for name in kernel.writes}
    assert_kernel_fields(segment, model, got, want)


def assert_kernel_fields(segment, model, got, want):
    """Use the shared field lookup; compare at the kernel rather than CPU precision tier."""
    table = json.loads((testing._TEST_ASSETS / "tolerances.json").read_text())["segments"]
    for name, reference in want.items():
        assert got[name].shape == reference.shape, name
        if reference.dtype.kind == "f":
            assert got[name].dtype == reference.dtype == np.float32, name
            reference = reference.astype(np.float64)
            entry = testing._comparison_entry(table, segment, model, name, reference)
            scaled = abs(got[name] - reference) / (abs(reference) + entry["floor"])
            maximum = scaled.max(initial=0)
            assert maximum <= entry["kernel"], f"{name}: {maximum} > {entry['kernel']}"
        else:
            testing.assert_fields({name: got[name]}, {name: reference}, segment, model, np.float32)


def check_padding(segment, model, device='sim'):
    for size in (1, 7, 129):
        converted, data = fixture(segment, model, size, 42)
        kernel = _module(segment).build(converted)
        normal = _outputs(converted, data, kernel, device)
        padded, valid = layout.pad(data, kernel.G)
        for name in kernel.reads:
            getattr(padded, name)[~valid] = 0
        changed = _outputs(converted, padded, kernel, device)
        for name in kernel.writes:
            np.testing.assert_array_equal(normal[name], changed[name][valid])
            if device == 'trn':
                assert normal[name].tobytes() == changed[name][valid].tobytes(), name


def check_compiles(segment, model, device='sim'):
    kernel = _module(segment).build(loader.put_model(testing.model(model)))
    if device == 'trn':
        from neuron_sim.runtime import device as _device

        started = perf_counter()
        _device._compile(kernel)
        return perf_counter() - started
    if device != 'sim':
        raise ValueError('expected sim or trn')
    return kernel.compile()["seconds"]


def check_capacity(segment, model, G, device='sim'):
    kernel = _module(segment).build(loader.put_model(testing.model(model)), G)
    assert kernel.sbuf_peak <= _conv.CAPACITY
    if device == 'trn':
        from neuron_sim.runtime import device as _device

        _device._compile(kernel)
    elif device != 'sim':
        raise ValueError('expected sim or trn')
    return kernel.sbuf_peak


def instruction_report(kernel):
    return {"segment": kernel.segment, "G": kernel.G, "emitted": dict(kernel.instructions),
            "sbuf_bytes_per_partition": kernel.sbuf_peak}
