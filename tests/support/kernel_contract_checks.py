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
from tests.support import chip_rerun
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
    output has zero elements): there the simulator must not launch either. Inside a chip module
    (``tests/support/chip_rerun.py``, a unit's simulator tests run again on a NeuronCore) the witness is a
    launch on the core instead of the simulator, and so it is inside ``executor.using('trn')``.
    """
    import nki._simulator as backend

    from neuron_sim.runtime import executor

    root = Path(_conv.__file__).resolve().parents[2]
    units = [ops.get(name) for name in ops.names(internal=True)]
    numpy_ref = {str(root.joinpath(*unit.module.split("."), "reference.py")) for unit in units
                 if unit.shape == "package" and unit.reference}
    numpy_ref |= {str(root.joinpath(*unit.module.split("."))) + ".py" for unit in units
                  if unit.shape == "module" and unit.reference and not unit.kernel}
    chip = chip_rerun.active()
    device = chip is not None or executor.current() == 'trn'
    # In a chip module every launch is counted there; elsewhere the witness is the code that launches.
    witness = None if chip is not None else (executor._launch_on_device if device else backend.simulate_kernel).__code__
    before = chip.launches if chip is not None else 0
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
    if chip is not None:
        called = chip.launches > before
    if launch:
        assert called, f"{where} did not execute"
    else:
        assert not called, f"{where} launched for a call with no work"
        if chip is not None:
            chip.idle += 1


@contextmanager
def launches():
    """Record the kernel launches of the block: yields a list that gets the function of each launched kernel.

    Here a launch is a call of ``nki.simulate``. In a chip module (``tests/support/chip_rerun.py``) every launch
    enters ``nki.simulate`` too, so the list gets the kernels the block launched on the NeuronCore.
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
