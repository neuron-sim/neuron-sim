"""State the step carries without a kernel, host forms of extensions on the simulator, declared-state writes."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.runtime import attach, launcher, plan, step_extension
from neuron_sim.runtime.layout import FieldSpec
from neuron_sim.sim import Sim
from neuron_sim.types import Binding

MODEL = 'pendula'
NENV = 2


def carried():
    """Carried state ``test_history`` (three reals per environment)."""
    spec = FieldSpec('test_history', (3,), 'real', 'pre_step', 'test_history')
    return step_extension.carried('test_carried', (spec,))


def counter():
    """An ``advance`` extension whose host form adds one to its own field ``test_count``; it has no kernel."""
    binding = Binding('test_counter', ('test_count',), ('test_count',))

    def run(model, data):
        return data.replace(test_count=data.test_count + 1)

    def build(model, G=1):
        raise NotImplementedError('test_counter has no kernel')

    return plan.StepExtension(binding, 'advance', (FieldSpec('test_count', (), 'real', 'advance', 'test_count'),),
                              implementation=plan.Implementation(binding, run, build, host=True))


def history():
    return np.arange(NENV * 3, dtype=np.float32).reshape(NENV, 3)


def test_carried_state_schedules_nothing():
    sim = Sim(ns.asset(MODEL), NENV, 'reference')
    plain = [(step.kind, step.name) for step in plan.build_plan(sim._model).steps]
    step_extension.enable(sim, carried(), test_history=history())
    assert [(step.kind, step.name) for step in plan.build_plan(sim._model).steps] == plain


def test_carried_state_is_kept_written_and_reset():
    sim = Sim(ns.asset(MODEL), NENV, 'reference')
    start = history()
    step_extension.enable(sim, carried(), test_history=start)
    sim.step(2)
    assert_array_equal(step_extension.read_state(sim)['test_history'], start)
    attach.write_state(sim, test_history=start + 1)
    sim.step()
    assert_array_equal(step_extension.read_state(sim)['test_history'], start + 1)
    sim.reset([1])
    expected = start + 1
    expected[1] = start[1]
    assert_array_equal(step_extension.read_state(sim)['test_history'], expected)


def test_carried_state_has_no_implementation():
    item = carried()
    model = Sim(ns.asset(MODEL), NENV, 'reference')._model
    implemented = replace(item, implementation=plan.Implementation(item.binding, lambda m, d: d, lambda m, G=1: None))
    with pytest.raises(ValueError, match='carried state'):
        step_extension.with_extensions(model, implemented)


def test_host_implementation_on_the_reference_device():
    sim = Sim(ns.asset(MODEL), NENV, 'reference')
    step_extension.enable(sim, counter())
    sim.step(3)
    assert_array_equal(step_extension.read_state(sim)['test_count'], np.full(NENV, 3, np.float32))


@pytest.mark.simulator
def test_host_implementation_runs_on_the_simulator():
    sim = Sim(ns.asset(MODEL), NENV, 'sim')
    step_extension.enable(sim, counter())
    sim.step(3)
    assert_array_equal(step_extension.read_state(sim)['test_count'], np.full(NENV, 3, np.float32))
    records = [record for record in launcher.last_run()['steps'] if record['segment'] == 'test_counter']
    assert [(record['execution'], record['kernel']) for record in records] == [
        ('host', ops.label('test_counter', 'host'))] * 3


@pytest.mark.simulator
def test_carried_state_on_the_simulator():
    sim = Sim(ns.asset(MODEL), NENV, 'sim')
    start = history()
    step_extension.enable(sim, carried(), test_history=start)
    sim.step()
    attach.write_state(sim, test_history=start * 2)
    sim.step()
    assert_array_equal(step_extension.read_state(sim)['test_history'], start * 2)


def wide_counter():
    """A host stage (``Implementation.host_trainium``) that adds one to a ``uint64`` field and to a real field.

    The ``uint64`` field is stored on the device as two 32-bit words; started just below 2**32 its count crosses
    into the high word within three steps."""
    binding = Binding('test_wide_counter', ('test_ticks', 'test_count'), ('test_ticks', 'test_count'))

    def run(model, data):
        return data.replace(test_ticks=data.test_ticks + np.uint64(1), test_count=data.test_count + 1)

    def build(model, G=1):
        raise NotImplementedError('test_wide_counter has no kernel')

    specs = (FieldSpec('test_ticks', (), 'uint64', 'advance', 'test_ticks'),
             FieldSpec('test_count', (), 'real', 'advance', 'test_count'))
    return plan.StepExtension(binding, 'advance', specs,
                              implementation=plan.Implementation(binding, run, build, host=True, host_trainium=True))


@pytest.mark.simulator
def test_host_stage_on_trainium_carries_uint64_state():
    """On trainium a host stage reads its ports from the resident batch (a ``uint64`` field from its two words),
    runs on the host and writes them back: three steps count three, across the 32-bit boundary, as on the
    simulator, and each step records the stage as ``execution="host"``."""
    from tests.support.simulated_trainium import trainium

    start = np.full(NENV, 2 ** 32 - 2, np.uint64)
    expected = {'test_ticks': start + np.uint64(3), 'test_count': np.full(NENV, 3, np.float32)}
    sim = Sim(ns.asset(MODEL), NENV, 'sim')
    step_extension.enable(sim, wide_counter(), test_ticks=start)
    sim.step(3)
    state = step_extension.read_state(sim)
    for name, value in expected.items():
        assert_array_equal(state[name], value)
    with trainium():
        sim = Sim(ns.asset(MODEL), NENV, 'trn')
        step_extension.enable(sim, wide_counter(), test_ticks=start)
        sim.step(3)
        state = step_extension.read_state(sim)
        records = [record for record in launcher.last_run()['steps'] if record['segment'] == 'test_wide_counter']
    for name, value in expected.items():
        assert state[name].dtype == value.dtype
        assert_array_equal(state[name], value)
    assert [(record['execution'], record['kernel']) for record in records] == [
        ('host', ops.label('test_wide_counter', 'host'))] * 3
