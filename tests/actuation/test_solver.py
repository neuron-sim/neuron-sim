"""How the actuation table says an operator is reached, and that the call it names is one Options accepts.

The refusal text of ``runtime.attach.resolve`` and the operator catalogue both write the call from the table: a
sequence option needs a 1-tuple value, a ``pd_law`` row needs ``implicit_pd`` too (``TERM_STATE``), and a row the
step cannot run with its option alone is ``standalone``; a step row that only some settings of its option run names
those settings as a call (``motor_envelope``), and a step row no option selects gives its reason.
"""

import pytest

from neuron_sim import ops
from neuron_sim.actuation.solver import _INSERTS, _LAWS, _PD_LAWS, OPERATORS, TERM_STATE, Options, Solver
from neuron_sim.runtime import attach


def _refusal(name):
    with pytest.raises(ValueError) as error:
        attach.resolve('actuation', OPERATORS, (name,), Solver.OPTION_GLUE)
    return str(error.value)


def test_every_insert_row_names_a_one_tuple_of_an_insert():
    rows = {name: stage for name, stage in OPERATORS.items() if stage.option == 'inserts'}
    assert rows
    for name, stage in rows.items():
        assert isinstance(stage.value, tuple) and len(stage.value) == 1, name
        assert stage.value[0] in _INSERTS, name


def test_insert_refusal_names_a_tuple_call():
    assert "select it with Options(inserts=('action_interpolation',))" in _refusal('action_interpolation')
    text = _refusal('drive_slew')
    assert "Options(inserts=(ns.ops.Use('drive_slew', rise=..., fall=..., lower=..., upper=..." in text
    assert text.endswith('),))')


def test_one_insert_given_alone_is_a_one_tuple():
    assert Options(inserts='action_interpolation').inserts == ('action_interpolation',)
    use = ops.Use('action_interpolation', mode='smooth')
    assert Options(inserts=use).inserts == (use,)


def test_every_pd_law_row_needs_implicit_pd():
    rows = [name for name, stage in OPERATORS.items() if stage.option == 'pd_law']
    assert rows
    for name in rows:
        assert TERM_STATE.get(name) == ('implicit_pd',), name
        assert OPERATORS[name].value in _PD_LAWS, name
    for name, module in _PD_LAWS.items():
        assert tuple(module.OPTIONS) == ('implicit_pd',), name


def test_pd_law_refusal_names_implicit_pd():
    assert "select it with Options(pd_law='implicit_pd', implicit_pd=...)" in _refusal('implicit_pd')
    assert ', implicit_pd=...)' in _refusal('transmission_pd')


def test_pd_law_without_implicit_pd_is_refused():
    with pytest.raises(ValueError, match='give implicit_pd too'):
        Options(pd_law='implicit_pd')


def test_dual_chamber_drive_is_selected_by_chambers():
    stage = OPERATORS['dual_chamber_drive']
    assert (stage.mode, stage.option) == ('step', 'chambers')
    assert 'select it with Options(chambers=Chambers(actuator_id=..., area=...' in _refusal('dual_chamber_drive')
    assert 'dual_chamber_drive' not in TERM_STATE   # chambers alone select the general drive


@pytest.mark.parametrize('name', ['dual_chamber_drive', 'implicit_pd_ball'])
def test_chip_row_is_reached_by_its_option_on_every_device(name):
    assert not OPERATORS[name].reason
    text = _refusal(name)
    assert 'select it with Options(' in text
    assert 'NotImplementedError' not in text and 'by name' not in text


def test_only_implicit_pd_ball_runs_as_its_own_device_kernel():
    """Every other PD law runs on the host on every device, trainium included, and launches its operator's
    kernel from there (tests/actuation/wiring/test_on_trainium.py)."""
    from neuron_sim.actuation.wiring import pd_law

    built = sorted(name for name, module in _PD_LAWS.items() if pd_law.has_device_build(module))
    assert built == ['implicit_pd_ball']


def test_implicit_muscle_velocity_names_the_implicitfast_integrator():
    text = _refusal('implicit_muscle_velocity')
    assert "ns.rigid.Options(integrator='implicitfast')" in text
    assert 'nothing selects it' not in text


def test_motor_envelope_names_the_envelope_tables():
    assert ('select it with Options(implicit_pd=ImplicitPD(mass_response=..., pd_speed=..., pd_drive=..., '
            'pd_brake=...))') in _refusal('motor_envelope')


@pytest.mark.parametrize('name', ['drive_irregular_clock', 'actuator_multirate_activation', 'drive_fractional_delay'])
def test_law_example_names_the_optional_constants_it_needs(name):
    module = _LAWS[name]
    assert module.EXAMPLE and set(module.EXAMPLE) <= set(module.OPTIONAL)
    assert not set(module.EXAMPLE) & set(module.CONSTANTS)
