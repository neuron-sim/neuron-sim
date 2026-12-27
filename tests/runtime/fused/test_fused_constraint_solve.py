"""Bitwise comparison with the public segment kernels, not a host solver.
"""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.types import DisableBit, SolverType

CASES = (
    ('humanoid', 0, 'solve_newton', 'training'),
    ('quadratic_frictionloss', 0, 'solve_cg', 'validation'),
    ('constraints', 0, 'solve_cg', 'training'),
    ('boxstack', 0, 'solve_newton', 'validation'),
    ('boxstack', 1, 'solve_cg', 'training'),
)


def problem(case, size):
    from neuron_sim.runtime.fused import fused_constraint_solve as fused

    name, index, solver, mode = case
    source = testing.model(name, index)
    source.opt.disableflags |= int(DisableBit.ISLAND)
    source.opt.solver = int(SolverType.CG if solver == 'solve_cg' else SolverType.NEWTON)
    source.opt.iterations, source.opt.tolerance = (8, 0.) if mode == 'training' else (100, 1e-8)
    frames = testing.staged(source, testing.states(source, size, 12), 'mj_forward')
    model = loader.put_model(source).cast(np.float32)
    data = loader.put_data(source, frames, model, np.float32)
    return model, data.replace(**{field: np.zeros_like(getattr(data, field)) for field in fused.ASSEMBLY.writes})


def identical(expected, actual):
    from neuron_sim.runtime.fused import fused_constraint_solve as fused

    for name in fused.BINDING.writes:
        left, right = expected[name], actual[name]
        assert left.shape == right.shape and left.dtype == right.dtype, name
        assert np.isfinite(right).all(), name
        assert left.tobytes() == right.tobytes(), name


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_segments(case):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.runtime.fused import fused_constraint_solve as fused

    model, data = problem(case, 129 if case == CASES[0] else 7)
    kernel = fused.build(model)
    assert 0 < kernel.live_peak == fused.sbuf_bytes(model) <= _conv.CAPACITY
    assert not set(kernel.input_names).intersection(fused.ASSEMBLY.writes)
    assert kernel.output_names == fused.BINDING.writes
    rows, _ = _conv.run_segment(model, data, 'constraint_assemble')
    expected, _ = _conv.run_segment(model, rows, case[2])
    actual = kernel.simulate(data)
    identical(vars(expected), vars(actual))


def islands_problem():
    from neuron_sim.runtime.fused import fused_constraint_solve as fused

    source = testing.model('boxstack', 0)
    source.opt.solver = int(SolverType.NEWTON)
    source.opt.iterations, source.opt.tolerance = 100, 1e-8
    assert source.ntree > 1 and not source.opt.disableflags & DisableBit.ISLAND
    frames = testing.staged(source, testing.states(source, 7, 12), 'mj_forward')
    model = loader.put_model(source).cast(np.float32)
    data = loader.put_data(source, frames, model, np.float32)
    return model, data.replace(**{field: np.zeros_like(getattr(data, field)) for field in fused.ASSEMBLY.writes})


@pytest.mark.simulator
def test_islands():
    """A Newton model that keeps islands on solves in the group as its plan does: island by island."""
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.runtime.fused import fused_constraint_solve as fused

    model, data = islands_problem()
    rows, _ = _conv.run_segment(model, data, 'constraint_assemble')
    expected, _ = _conv.run_segment(model, rows, 'newton_islands')
    identical(vars(expected), vars(fused.build(model).simulate(data)))


@pytest.mark.simulator
@pytest.mark.parametrize('case', ['islands', CASES[1]])
def test_early_stores(case):
    """The fallback for a working set that does not fit: the assembly outputs the solve does not touch are
    stored right after the assembly. Every output is the same as the segment kernels', and the live peak drops
    by those outputs."""
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.runtime.fused import fused_constraint_solve as fused

    model, data = islands_problem() if case == 'islands' else problem(case, 7)
    solver = 'newton_islands' if case == 'islands' else case[2]
    kernel = fused._build(model, 1, early=True)
    early = fused._early(fused.newton_islands if case == 'islands' else fused.solve_newton)
    assert {'efc_pos', 'efc_solref', 'efc_solimp'} <= set(early)
    assert not set(early).intersection(fused.SOLVE.reads + fused.SOLVE.writes)
    assert kernel.output_names == fused.BINDING.writes
    assert kernel.live_peak < fused.build(model).live_peak
    rows, _ = _conv.run_segment(model, data, 'constraint_assemble')
    expected, _ = _conv.run_segment(model, rows, solver)
    identical(vars(expected), vars(kernel.simulate(data)))


@pytest.mark.simulator
def test_empty():
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.runtime.fused import fused_constraint_solve as fused

    source = mujoco.MjModel.from_xml_string('<mujoco/>')
    model = loader.put_model(source).cast(np.float32)
    data = loader.make_data(model, 1, np.float32)
    result, info = _conv.run_segment(model, data, fused.BINDING.segment)
    assert result is data and info['steps'] == [] and not fused.sbuf_bytes(model)


@pytest.mark.simulator
def test_capacity():
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.runtime.fused import fused_constraint_solve as fused

    model, _ = problem(CASES[0], 1)
    with pytest.raises(_conv.CapacityError):
        fused.build(model, 32)


@pytest.mark.simulator
@pytest.mark.parametrize('case', [CASES[0], CASES[1]])
def test_identity_counted(monkeypatch, case):
    """The group kernel's SBUF bound counts the ``nc_transpose`` identity, as the fused step's does."""
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.runtime.fused import fused_constraint_solve as fused
    from neuron_sim.solver.newton import hessian_matrix_engine

    allocation = hessian_matrix_engine.slot_allocation
    seen = []

    def recorded(cx):
        result = allocation(cx)
        seen.append((cx.instructions['Tensor'], result))
        return result

    monkeypatch.setattr(hessian_matrix_engine, 'slot_allocation', recorded)
    model, _ = problem(case, 1)
    fused.build(model)
    # the group build first builds constraint_assemble's kernel (its input ports), which allocates too
    _assembly, (tensor, (size, _offsets, identity)) = seen
    assert identity == (hessian_matrix_engine.IDENTITY_BYTES if tensor else 0)
    assert size + identity <= _conv.CAPACITY


@pytest.mark.simulator
def test_identity_refusal_reaches_the_build(monkeypatch):
    """A group kernel that does not fit beside the identity is refused at build, so the route falls back."""
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.runtime.fused import fused_constraint_solve as fused
    from neuron_sim.solver.newton import hessian_matrix_engine

    def refuse(cx):
        raise _conv.CapacityError('the nc_transpose identity included')

    monkeypatch.setattr(hessian_matrix_engine, 'slot_allocation', refuse)
    model, _ = problem(CASES[0], 1)
    with pytest.raises(_conv.CapacityError, match='identity'):
        fused.build(model)


def _limited():
    source = mujoco.MjModel.from_xml_string('''<mujoco>
        <option iterations="3" ls_iterations="3" tolerance="0"><flag island="disable"/></option>
        <worldbody><body><joint type="slide" limited="true" range="-.1 .1"/>
        <geom size=".1"/></body></worldbody></mujoco>''')
    frame = mujoco.MjData(source)
    frame.qpos[0] = .2
    mujoco.mj_forward(source, frame)
    model = loader.put_model(source).cast(np.float32)
    return model, loader.put_data(source, [frame], model, np.float32)


@pytest.mark.simulator
def test_bad_handoff(monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.runtime.fused import fused_constraint_solve as fused

    model, data = _limited()
    rows, _ = _conv.run_segment(model, data, 'constraint_assemble')
    expected, _ = _conv.run_segment(model, rows, 'solve_newton')
    emit = fused.solve_newton.emit

    def reverse_jacobian(cx, model, constants):
        jacobian = cx.fields['efc_J']
        cx.issue('neg', jacobian, jacobian)
        return emit(cx, model, constants)

    monkeypatch.setattr(fused.solve_newton, 'emit', reverse_jacobian)
    wrong = fused.build(model).simulate(data)
    with pytest.raises(AssertionError, match='efc_J'):
        identical(vars(expected), vars(wrong))
    assert not np.array_equal(expected.qacc, wrong.qacc)


@pytest.mark.compiled
def test_compiled(tmp_path):
    from neuron_sim.runtime.fused import fused_constraint_solve as fused
    from tests.constraint.core.test_constraint_assemble import _compiled

    model, data = _limited()
    rows = _compiled(fused.constraint_assemble.build(model), data, tmp_path / 'assembly')
    solved = _compiled(fused.solve_newton.build(model), data.replace(**rows), tmp_path / 'solve')
    result = _compiled(fused.build(model), data, tmp_path / 'fused')
    identical(rows | solved, result)
