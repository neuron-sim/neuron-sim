"""A standalone kernel launch on trainium compiles each program once, however often its operator rebuilds the kernel.

2026-12-29 chip run (speed1, 7750f6d4): a trainium step with a host stage (``plan.Implementation.host_trainium``: an
actuation chain or PD law, a sensor term, a PGS/TGS/NoSlip variant, a sleep hook) took 1.6 to 1.9 s against a few
milliseconds for a resident step, up to 37 s for the TGS variants. The stage's operators build their kernel inside
their ``run`` (``drive_slew``: ``kernel = build(nu)``), which makes a new ``nki.jit`` function on every call, and
``executor._compiled`` keyed the compiled program by that function object: every step compiled and loaded the
operator's NEFF again (about 1.5 s each on the chip), once per launch for a TGS solve.

Now ``Kernel.build_key`` names the kernel function by what its trace reads (``executor.program_key``: code, globals,
defaults, every closure value, the jit options), so a rebuilt kernel launches the program compiled for the first one
and a kernel that differs in anything the trace reads compiles its own. Every compile cache of the device path is
keyed by the build key (the resident segments recompiled a rebuilt kernel the same way: ``cable_material_transport``,
3.8 s a step on the chip).
"""

import contextlib
import types
from unittest import mock

import numpy as np
import pytest


@contextlib.contextmanager
def _compiles():
    """Count the device compiles, by kernel segment, inside ``simulated_trainium.trainium()`` (which gives the
    standalone launches a fresh program cache)."""
    from neuron_sim.runtime import device

    counts = {}
    compile_ = device._compile

    def counted(kernel):
        counts[kernel.segment] = counts.get(kernel.segment, 0) + 1
        return compile_(kernel)

    with mock.patch.object(device, '_compile', counted):
        yield counts


def _slew(nu, seed):
    rng = np.random.default_rng(seed)
    previous, target = (rng.standard_normal((3, nu)).astype(np.float32) for _ in range(2))
    return previous, target, np.float32(0.01), np.float32(2.0), np.float32(3.0), np.float32(-1.0), np.float32(1.0)


@pytest.mark.simulator
def test_a_rebuilt_kernel_launches_the_program_of_the_first():
    """``drive_slew.run`` builds a new kernel function per call: on trainium three calls compile one program and give
    the simulator's results bit for bit; another channel count compiles its own."""
    from neuron_sim.actuation.drives.drive_slew import kernel as slew
    from neuron_sim.runtime import executor
    from tests.support.simulated_trainium import trainium

    assert slew.build(4).function is not slew.build(4).function
    expected = [slew.run(*_slew(4, seed)) for seed in range(3)]
    with trainium(), _compiles() as counts:
        with executor.using('trn') as scope:
            results = [slew.run(*_slew(4, seed)) for seed in range(3)]
        assert scope.launches == 3 and counts == {'drive_slew': 1}, (scope.launches, counts)
        with executor.using('trn'):
            slew.run(*_slew(5, 0))
        assert counts == {'drive_slew': 2}, counts
    for got, want in zip(results, expected, strict=True):
        for name in want._fields:
            np.testing.assert_array_equal(getattr(got, name), getattr(want, name), strict=True)


def test_structure_tells_apart_what_a_trace_reads():
    """Equal for equal content; scalars keep their type and bits, arrays their dtype, shape and bytes (inside plain
    containers too), closures their values; an object it cannot compare by content (and a value that contains
    itself) is kept by identity and holds it."""
    from neuron_sim.runtime.executor import Same, structure

    def make(scale, shape):
        def kernel(x):
            return x * scale, shape
        return kernel

    assert structure(make(2.0, (3, 4))) == structure(make(2.0, (3, 4)))
    for other in (make(2.5, (3, 4)), make(2, (3, 4)), make(2.0, (3, 5)), make(np.float32(2.0), (3, 4))):
        assert structure(make(2.0, (3, 4))) != structure(other)
    assert structure(0.0) != structure(-0.0) and structure(1) != structure(True) and structure(1) != structure(1.0)
    assert structure((1, 2.0, None)) != structure((1, 2, None)) != structure((True, 2, None))
    assert structure(((0.0,),)) != structure(((-0.0,),))
    assert structure(np.zeros(3, np.float32)) == structure(np.zeros(3, np.float32))
    assert structure(np.zeros(3, np.float32)) != structure(np.zeros(3, np.int32)) != structure(np.zeros((3, 1), np.int32))
    # marshal writes a numpy array as its bare bytes: inside a container it is still told apart by dtype and shape
    one = np.ones(1, np.float32)
    assert structure((one,)) != structure((one.view(np.int32),)) != structure((one.tobytes(),))
    assert structure((1, [2, {'a': 3}])) == structure((1, [2, {'a': 3}])) != structure((1, [2, {'a': 4}]))

    marker = types.SimpleNamespace()
    assert structure(marker) == Same(marker) and structure(marker).value is marker
    assert structure(types.SimpleNamespace()) != structure(types.SimpleNamespace())
    loop = []
    loop.append(loop)
    assert structure(loop) != structure([[]])


@pytest.mark.simulator
def test_structure_of_an_nki_kernel_ignores_the_compile_cache_it_carries():
    """The jit object of a rebuilt kernel has the key of the first one after the first has been simulated (nki keeps
    its compile cache on the function); the jit options are part of it, and so is the build key."""
    import dataclasses

    from neuron_sim.actuation.drives.drive_slew import kernel as slew
    from neuron_sim.runtime.executor import program_key as of

    first, second = slew.build(4), slew.build(4)
    for args in first.batches(types.SimpleNamespace(**_ports(first))):
        first.simulate_batch(*args)
    assert of(first.function) == of(second.function) and first.build_key == second.build_key
    assert first.build_key != slew.build(5).build_key
    other = dataclasses.replace(second.function, dead_code_elim=not second.function.dead_code_elim)
    assert of(other) != of(second.function)
    assert dataclasses.replace(second, function=other).build_key != second.build_key


def _ports(kernel):
    data = {'nenv': 2}
    for name, dtype in zip(kernel.reads, kernel.dtypes, strict=True):
        data[name] = np.zeros((2, 4), dtype)
    return data


@pytest.mark.simulator
def test_a_host_stage_step_compiles_nothing_after_the_first(monkeypatch):
    """The ``drive_slew`` wiring test replayed on trainium (tests/actuation/wiring/test_on_trainium.py): the chain
    runs as a host stage and launches ``drive_slew`` on the NeuronCore each step; only each Sim's first step
    compiles."""
    from neuron_sim.sim import Sim
    from tests.actuation.wiring import device_routing
    from tests.actuation.wiring.test_on_trainium import CASES
    from tests.support.simulated_trainium import trainium

    steps, step = {}, Sim.step

    def counted(self, *args, **kwargs):
        before = sum(counts.values())
        result = step(self, *args, **kwargs)
        steps.setdefault(id(self), []).append(sum(counts.values()) - before)
        return result

    monkeypatch.setattr(Sim, 'step', counted)
    with trainium(), _compiles() as counts:
        trn = device_routing.replay('drive_slew', CASES['drive_slew'], 'trn', 2)
    assert 'drive_slew' in trn.launches and counts.get('drive_slew') == 1, (trn.launches, counts)
    assert steps and all(len(made) > 1 and made[0] and not any(made[1:]) for made in steps.values()), steps


def _scaled(scale):
    """A one-input kernel that multiplies by ``scale``, an immediate embedded in its emitted ops; built anew per call,
    as an operator that does not cache its build."""
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv

    cx = conv.Context(1)
    source = cx.temp(1, 4)
    result = cx.binary('scale', source, scale)
    shapes, dtypes, ops, slot = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops), result.slot

    @nki.jit
    def scaled(value):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        nisa.dma_copy(dst=slots[0], src=value)
        conv.execute_ops(slots, ops)
        output = nl.ndarray(shapes[slot], dtype=dtypes[slot], buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[slot])
        return output

    return conv.Kernel('scaled', ('value',), ('result',), 1, cx.instructions, cx.slot_bytes, scaled, shapes[:1])


@pytest.mark.simulator
def test_a_changed_constant_compiles_its_own_program():
    """Two builds with the same immediate launch one program on trainium; a build with another immediate compiles
    its own, and each gives the simulator's bits (its own scale, not the cached program's)."""
    from neuron_sim.runtime import executor
    from tests.support.simulated_trainium import trainium

    value = np.arange(128 * 4, dtype=np.float32).reshape(128, 1, 1, 4) / 7
    expected = {scale: np.asarray(_scaled(scale).simulate_batch(value)) for scale in (2.0, 3.0)}
    with trainium(), _compiles() as counts, executor.using('trn'):
        first, second, third = (np.asarray(_scaled(scale).simulate_batch(value)) for scale in (2.0, 2.0, 3.0))
    assert counts == {'scaled': 2}, counts
    np.testing.assert_array_equal(first, expected[2.0], strict=True)
    np.testing.assert_array_equal(second, expected[2.0], strict=True)
    np.testing.assert_array_equal(third, expected[3.0], strict=True)
    assert not np.array_equal(expected[2.0], expected[3.0])


def test_a_program_key_hashes_once_and_is_shared_by_equal_functions():
    """Every launch hashes its kernel's build key (the resident caches and the allocation table of
    ``runtime.device``). A bare content tuple was walked on each hash: on the 16-chip bench (8 cores, fused step, G2)
    c09031ba ran quadruped and arm 11-12% slower than dad72c23. The key now carries its hash and equal contents share
    one object, so a cache lookup compares by identity; each function object is walked once, and neither the function
    nor its key is kept alive by that."""
    import gc

    from neuron_sim.runtime import executor
    from neuron_sim.runtime.executor import ProgramKey, program_key, structure

    def make(scale):
        def kernel(x):
            return x * scale
        return kernel

    first, second, other = make(2.0), make(2.0), make(3.0)
    key = program_key(first)
    assert isinstance(key, ProgramKey) and key.content == structure(first)
    assert program_key(second) is key and program_key(other) != key and hash(key) == hash(structure(first))
    with mock.patch.object(executor, 'structure', side_effect=AssertionError('walked again')):
        assert program_key(first) is key and program_key(second) is key
        assert {key: 1}[program_key(first)] == 1

    marker, hashed = id(first), key.hash
    del first, second, key
    gc.collect()
    assert marker not in executor._FUNCTIONS and hashed not in executor._KEYS
