"""Rows of the solver table say where their operators run; the glue of terms and tools runs them on the Sim's device.

The checks read the source with ``ast`` and import only the solver table, so nothing runs a step.
"""

import ast
import dataclasses
import importlib.util
import re
from pathlib import Path

import pytest

from neuron_sim.solver import solver
from neuron_sim.solver.solver import OPERATORS, TERM_STATE, Options

WIRING = Path(importlib.util.find_spec('neuron_sim.solver.wiring').submodule_search_locations[0])

GLUE_ROWS = sorted(name for name, stage in OPERATORS.items()
                   if stage.mode in ('before', 'after', 'reset', 'query', 'tool') and stage.entry is not None)

FIELDS = {field.name for field in dataclasses.fields(Options)}
STEP_ROWS = sorted(name for name, stage in OPERATORS.items() if stage.mode == 'step' and stage.option is not None)

# Options fields whose selection Options refuses without another field, and that field as TERM_STATE writes it:
# with its value when only one value works, else by its name.
NEEDS = {'pgs_contact': "method='pgs'", 'pgs_warmstart': "method='pgs'", 'pgs_solve': "method='pgs'",
         'pgs_rows': "method='pgs'", 'clutches': "method='pgs'", 'motors': "method='pgs'",
         'tgs_contact': "method='tgs'", 'tgs_friction': "method='tgs'", 'tgs_warmstart': "method='tgs'",
         'distance_pairs': "method='tgs'", 'joint_loss': "method='tgs'", 'rotational_friction': "method='tgs'",
         'noslip': 'noslip_iterations', 'conveyor': 'noslip_iterations'}

# Rows of the default constraint solve: the model's solver and island flag choose them, not an option.
MODEL_SOLVES = {'solve_newton': ('Newton', 'island="disable"', 'newton_islands runs instead'),
                'newton_islands': ('Newton', 'keeps islands on', 'solve_newton runs instead'),
                'solve_cg': ('CG', 'island="disable"', 'CG with islands on is refused'),
                'cg_iteration': ('solve_cg', 'island="disable"', 'CG with islands on is refused'),
                'cg_box_budget_exit': ('solve_cg', 'island="disable"', 'CG with islands on is refused'),
                'solve_cg_resident_plan': ('solve_cg', 'trainium', 'CG with islands on is refused')}

SLEEP_CHOICES = {'sleep_hysteresis': "decision='hysteresis'", 'sleep_island_energy': "decision='island_energy'",
                 'sleep_impulse_memory': "decision='impulse_memory'", 'sleep_excitation': "wake='excitation'",
                 'loop_sleep_transition': 'joints=SleepJoints(...)', 'sleep_after_noslip': "source='noslip'"}


def _calls(path):
    """``(function, operator)`` of every ``ops.<function>('<operator>', ...)`` call in a module."""
    calls = []
    for node in ast.walk(ast.parse(path.read_text())):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name) and node.func.value.id == 'ops'):
            name = node.args[0].value if node.args and isinstance(node.args[0], ast.Constant) else None
            calls.append((node.func.attr, name))
    return calls


@pytest.mark.parametrize('name', ['friction_disk_projection', 'iterative_step_state'])
def test_pgs_and_tgs_operators_name_the_methods_that_run_them(name):
    """No single option value selects these operators, so the row names the two calls that reach them in its
    reason, each a call that attaches, never ``method='pgs' or 'tgs'`` (a Python expression that gives 'pgs')."""
    stage = OPERATORS[name]
    assert stage.mode == 'step' and stage.option is None and stage.value is None
    assert "Options(method='pgs')" in stage.reason and "Options(method='tgs')" in stage.reason
    assert "'pgs' or 'tgs'" not in stage.reason


def test_friction_disk_projection_names_the_noslip_variants_that_run_it():
    reason = OPERATORS['friction_disk_projection'].reason
    for name in ('noslip_sweep', 'noslip_sleep', 'noslip_conveyor', 'never in the Newton or CG solve'):
        assert name in reason


@pytest.mark.parametrize('name', sorted(MODEL_SOLVES))
def test_default_solve_rows_say_the_model_chooses_them(name):
    """runtime/plan.py picks solve_newton, newton_islands and solve_cg by the model's solver and island flag;
    ``Options(method=...)`` only sets the solver. The row says so in its reason instead of naming an option."""
    stage = OPERATORS[name]
    assert stage.mode == 'step' and stage.option is None and stage.value is None
    for word in (*MODEL_SOLVES[name], 'no option selects it'):
        assert word in stage.reason, (name, word)
    assert '<' not in stage.reason          # printed in Markdown tables: no tag-like text


def test_resident_newton_plan_is_called_as_a_resident_composition():
    """build returns a resident Plan, so the unit is a resident composition, called with ns.ops.run on
    trainium, not a kernel launched port by port."""
    from neuron_sim import ops
    operator = ops.get('newton_resident_plan')
    assert operator.invocation == 'resident' and operator.devices == ('trn',)
    stage = OPERATORS['newton_resident_plan']
    assert 'test executor' in stage.reason
    assert (stage.mode, stage.option, stage.value) == ('step', 'newton_resident', True)


def test_cholesky_resident_is_not_called_as_a_resident_composition():
    """build returns a child Plan whose matrix, grad and ndof ports only a parent Newton solve supplies, so
    the unit is not reached with ns.ops.run(name, model, data, device="trainium")."""
    from neuron_sim import ops
    operator = ops.get('cholesky_resident')
    assert operator.invocation != 'resident' and 'trn' not in operator.devices
    reason = OPERATORS['cholesky_resident'].reason
    assert 'child plan' in reason and 'parent Newton solve' in reason


def test_resident_linesearch_row_says_build_is_the_leaf():
    reason = OPERATORS['linesearch_resident'].reason
    assert 'solver_linesearch leaf' in reason and 'linesearch_resident.plan(model)' in reason


def test_rne_postconstraint_says_it_needs_acceleration_frame_sensors():
    """The step plan adds rne_postconstraint only for acceleration, force and torque sensors."""
    stage = OPERATORS['rne_postconstraint']
    assert stage.mode == 'step' and stage.option is None
    for word in ('accelerometer', 'force', 'torque', 'sensor', 'no option'):
        assert word in stage.reason


def test_the_topic_docstring_says_terms_and_tools_run_on_the_sims_device():
    text = ' '.join(solver.__doc__.split())
    assert ('The terms and tools of this topic, and the hooks of the PGS, TGS, NoSlip and sleep variants below, run '
            "their operator on the Sim's device") in text
    assert 'never with Newton or CG' in text


def _device_calls(path):
    """The calls of a module that launch on a device it was given: ``ops.run`` / ``ops.launch`` / ``ops.entry(...)``
    with a ``device=`` keyword that is not a literal, and every call into ``_kernel_ports``; and the literal
    ``device='reference'`` / ``'cpu'`` keywords, which keep a call on the reference whatever the Sim's device."""
    routed, pinned = [], []
    for node in ast.walk(ast.parse(path.read_text())):
        if not isinstance(node, ast.Call):
            continue
        for keyword in node.keywords:
            if keyword.arg == 'device':
                (pinned if isinstance(keyword.value, ast.Constant) else routed).append(ast.unparse(node.func))
        if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and \
                node.func.value.id == '_kernel_ports':
            routed.append(ast.unparse(node.func))
    return routed, pinned


@pytest.mark.parametrize('name', GLUE_ROWS)
def test_term_and_tool_glue_runs_the_operator_on_the_sims_device(name):
    """A term or tool whose operator has a kernel reads the Sim's device (the ``device`` row source, or ``sim``)
    and launches the operator there; no call is pinned to the reference. A row whose operator has no kernel (the
    restart, restore, shard-layout and wake-receipt tools: host tables) calls no kernel."""
    from neuron_sim import ops

    stage = OPERATORS[name]
    module = stage.entry.__module__.rpartition('.')[2]
    path = WIRING / f'{module}.py'
    assert path.is_file(), path
    routed, pinned = _device_calls(path)
    if ops.get(name).has_role('kernel'):
        assert 'device' in stage.reads.values() or 'sim' in stage.reads.values(), name
        assert routed and not pinned, (name, routed, pinned)
    else:
        kernels = [call for call in _calls(path) if call[0] in ('run', 'device_entry', 'launch')]
        assert not kernels and not routed, (name, kernels, routed)


@pytest.mark.parametrize('name', STEP_ROWS)
def test_step_row_option_is_an_options_field(name):
    """The catalogue and the refusal of attach print ``Options(<option>=...)``: the option is a field of
    Options, never a dotted path into a nested option."""
    assert OPERATORS[name].option in FIELDS, name


@pytest.mark.parametrize('name', sorted(SLEEP_CHOICES))
def test_sleep_variant_rows_give_the_sleep_call(name):
    """A sleep variant is selected through ``sleep=Sleep(...)``; the row's value is that call, with its choice."""
    stage = OPERATORS[name]
    assert stage.option == 'sleep'
    call = ast.parse(stage.value, mode='eval').body
    assert isinstance(call, ast.Call) and call.func.id == 'Sleep'
    assert SLEEP_CHOICES[name] in stage.value


@pytest.mark.parametrize('name', STEP_ROWS)
def test_step_row_lists_the_fields_its_selection_needs(name):
    """Options refuses ``pgs_contact``, ``pgs_rows``, the ``tgs_*`` fields and the inserts without ``method`` and
    the NoSlip variants without ``noslip_iterations``; the row lists that field in TERM_STATE, with the one value
    that works (``method='pgs'`` or ``method='tgs'``, never a bare ``method``)."""
    stage = OPERATORS[name]
    needed = NEEDS.get(stage.option)
    if stage.option == 'sleep' and "source='noslip'" in str(stage.value):
        needed = 'noslip_iterations'
    if needed is not None:
        assert needed in TERM_STATE.get(name, ()), name
    assert 'method' not in TERM_STATE.get(name, ()), name
    if stage.option == 'noslip' and stage.value == 'sleep':
        assert 'sleep=Sleep(..., bodies=...)' in TERM_STATE[name]


def _entry(item):
    """``(field, value source or None)`` of one TERM_STATE entry: ``"method='pgs'"`` or ``'noslip_iterations'``."""
    field, equals, value = item.partition('=')
    return field, (value if equals else None)


def test_term_state_names_options_fields():
    """A bare entry is a field of Options or a dotted path into Sleep; an entry with ``=`` is a keyword of
    Options with a value that parses, so the printed call is Python."""
    for name, items in TERM_STATE.items():
        assert name in OPERATORS, name
        for item in items:
            field, value = _entry(item)
            head, _, rest = field.partition('.')
            assert head in FIELDS, (name, item)
            if rest:
                assert value is None and OPERATORS[name].mode != 'step', (name, item)
                assert rest in {field.name for field in dataclasses.fields(solver.Sleep)}, (name, item)
            if value is not None:
                assert OPERATORS[name].mode == 'step', (name, item)
                ast.parse(f'Options({item})', mode='eval')


@pytest.mark.parametrize('name', sorted(name for name, items in TERM_STATE.items()
                                        if any(item.startswith('method=') for item in items)))
def test_term_state_method_values_are_the_ones_options_accepts(name):
    """The written method is the one Options requires for the row's own option: 'pgs' for the PGS variants,
    'tgs' for the TGS variants."""
    (value,) = [ast.literal_eval(_entry(item)[1]) for item in TERM_STATE[name] if item.startswith('method=')]
    assert value == ('pgs' if name.startswith('pgs_') else 'tgs'), name


def test_step_fields_refusal_prints_the_method_value():
    """attach.resolve prints an entry with ``=`` as it is: the refusal names a call that attaches."""
    from neuron_sim.runtime import attach
    with pytest.raises(ValueError) as error:
        attach.resolve('solver', OPERATORS, ('pgs_anisotropic',), fields=solver.Solver.STEP_FIELDS)
    assert "select it with Options(pgs_contact='anisotropic', method='pgs')" in str(error.value)
    with pytest.raises(ValueError) as error:
        attach.resolve('solver', OPERATORS, ('tgs_stick',), fields=solver.Solver.STEP_FIELDS)
    assert "select it with Options(tgs_friction='stick', method='tgs')" in str(error.value)
    with pytest.raises(ValueError) as error:
        attach.resolve('solver', OPERATORS, ('noslip_sleep',), fields=solver.Solver.STEP_FIELDS)
    assert ("select it with Options(noslip='sleep', noslip_iterations=..., sleep=Sleep(..., bodies=...))"
            in str(error.value))


@pytest.mark.parametrize('name', ['solver_common', 'solver_linesearch'])
def test_newton_cg_helpers_say_they_never_run_with_pgs_or_tgs(name):
    stage = OPERATORS[name]
    assert stage.mode == 'step' and stage.option is None
    for word in ('Newton and CG', 'never with method="pgs" or "tgs"', 'noslip_iterations', 'cone_groups'):
        assert word in stage.reason


def test_warmstart_writeback_says_it_runs_in_the_rk4_step_only():
    stage = OPERATORS['warmstart_writeback']
    assert stage.mode == 'step' and stage.option is None
    for word in ('rk4', 'integrator="rk4"', 'rk4_warmstart_commit', 'Euler', 'no solver option'):
        assert word in stage.reason


def test_term_refusal_names_the_sleep_call():
    """A term whose sleep state is missing is refused with the Sleep call that declares it."""
    with pytest.raises(ValueError, match=re.escape('set sleep=Sleep(..., contacts=...)')):
        Options(terms=('island_impulse_wake',))._term_state()
    with pytest.raises(ValueError, match=re.escape('set sleep=Sleep(..., gravity=...)')):
        Options(terms=('sleep_gravity_change',))._term_state()


def test_term_state_leaves_step_rows_to_resolve():
    """A step row named in terms is refused by attach.resolve with the call that selects it, not by the term
    state check."""
    Options(terms=('pgs_anisotropic', 'noslip_sweep'))._term_state()
