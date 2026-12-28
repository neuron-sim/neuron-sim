"""The host MPM advance and the step fields of ``ns.mpm.Options``."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.errors import InvalidTypeError, OptionsError
from neuron_sim.mpm.core import mpm_step_state as state
from neuron_sim.mpm.core.mpm_step_entry import reference as step_entry
from neuron_sim.mpm.wiring import advance
from neuron_sim.runtime import launcher
from tests.mpm.core.test_mpm_step_entry import _scene
from tests.mpm.core.test_step_mpm_behaviour import _frame

DT = np.float32(.0625)


def _sim(nenv=2, device='reference'):
    xml = '''<mujoco><option timestep=".0625" gravity="0 0 -1"/>
    <custom><numeric name="mpm_nparticle" data="3"/><numeric name="mpm_grid_shape" data="3 2 2"/>
    <numeric name="mpm_nneighbor" data="8"/></custom>
    <worldbody><body><joint type="slide"/><geom size=".1" mass="1"/></body></worldbody></mujoco>'''
    return ns.Sim(xml, nenv=nenv, device=device)


def _values(nenv=2):
    """The frame of the step-entry scene, as ``Options.state`` arrays."""
    layout, initial = _frame(_sim(nenv))
    return {name: getattr(initial, name).copy() for name in layout.shapes}


def _run(values, nenv=2, **fields):
    """Attach ``values`` with the given ``Options`` fields, step once and return the MPM state."""
    sim = _sim(nenv)
    sim.attach(ns.mpm.Options(state={name: value.copy() for name, value in values.items()}, **fields))
    sim.step()
    return sim.solver('mpm').read()


def _active(result):
    return result['neighbor_valid'].any(axis=-1)


def _elastic_force(values, result):
    return ops.reference('mpm_stress_scatter')(
        values['deformation_gradient'], values['reference_volume'], values['lame_lambda'], values['shear_modulus'],
        result['node_index'], result['weight_gradient'], _active(result), result['neighbor_valid'],
        result['grid_mass'].shape[1])[3]


def test_default_plan_matches_step_entry():
    model, plan, data = _scene(2)
    expected = step_entry.run(model, data)
    actual = advance.run(model, data)
    for name in state.build(model, 2, np.float32).shapes:
        assert_array_equal(getattr(actual, name), getattr(expected, name), err_msg=name)


def test_default_options_step_as_before():
    values = _values()
    assert ns.mpm.Options(state=values).stress == 'mpm_stress_scatter'
    plain = _run(values)
    named = _run(values, stress='mpm_stress_scatter', gradient='mpm_deformation_update')
    for name, value in plain.items():
        assert_array_equal(named[name], value, err_msg=name)


@pytest.mark.parametrize(('fields', 'error', 'match'), [
    (dict(stress='mpm_gradient_fit'), ValueError, 'not a value of stress'),
    (dict(stress='no_such_operator'), ValueError, 'mpm Options'),
    (dict(force_terms=('mpm_volume_plastic',)), ValueError, 'constants: missing'),
    (dict(force_terms=(ops.Use('mpm_volume_plastic', compression_limit=.9, expansion_limit=1.1, scale=1),)),
     ValueError, 'unknown'),
    (dict(velocity_terms='mpm_viscous_stress'), OptionsError,
     r"velocity_terms is a tuple .* write velocity_terms=\('mpm_viscous_stress',\) with the comma"),
    (dict(particle_terms=ops.Use('mpm_return_energy_limit', budget=1.)), OptionsError,
     'particle_terms=.* with the comma'),
    (dict(force_terms=5), OptionsError, 'force_terms is a tuple of operator names'),
    (dict(force_terms=(3,)), InvalidTypeError, 'mpm Options.force_terms: an operator is a name or ops.Use'),
    (dict(velocity_terms=(ops.Use(3),)), InvalidTypeError, 'velocity_terms: an ops.Use names its operator'),
    (dict(stress=ops.Use(3)), InvalidTypeError, 'stress: an ops.Use names its operator'),
    (dict(transfer='mpm_stress_scatter'), ValueError, 'not a value of transfer'),
    (dict(stress='mpm_fluid_stress', fibers=True), ValueError, 'fibers'),
])
def test_refused_values(fields, error, match):
    sim = _sim()
    with pytest.raises(error, match=match):
        sim.attach(ns.mpm.Options(state=_values(), **fields))


def _plastic(compression, expansion):
    return dict(force_terms=(ops.Use('mpm_volume_plastic', compression_limit=compression, expansion_limit=expansion),))


@pytest.mark.parametrize(('fields', 'match'), [
    (_plastic(1.2, .8), 'mpm Options.force_terms: mpm_volume_plastic compression_limit: expected values in \\(0, 1\\]'),
    (_plastic(0., 1.1), 'mpm_volume_plastic compression_limit'),
    (_plastic(.9, np.nan), 'mpm Options.force_terms: mpm_volume_plastic expansion_limit: expected finite values >= 1'),
    (_plastic(.9, np.array([[1.1, .5, 1.1], [1.1, 1.1, 1.1]])), 'mpm_volume_plastic expansion_limit: .*row 0'),
    (_plastic(.9, np.ones(5)), 'expansion_limit: expected a value broadcastable to'),
    (dict(velocity_terms=(ops.Use('mpm_viscous_stress', bulk_viscosity=-1.),)),
     'mpm Options.velocity_terms: mpm_viscous_stress bulk_viscosity: expected finite values >= 0'),
    (dict(particle_terms=(ops.Use('mpm_return_energy_limit', budget=np.nan),)),
     'mpm_return_energy_limit budget: expected real numbers with 1 or 2 axes'),
    (dict(particle_terms=(ops.Use('mpm_return_energy_limit', budget=[1., np.inf]),)),
     'mpm Options.particle_terms: mpm_return_energy_limit budget: expected finite values >= 0'),
    (dict(particle_terms=(ops.Use('mpm_return_energy_limit', budget=np.ones((3, 1))),)),
     'mpm_return_energy_limit budget: expected a \\(nmaterial,\\) table or one row per environment'),
])
def test_stage_constants_are_checked_when_attached(fields, match):
    sim = _sim()
    with pytest.raises(OptionsError, match=match):
        sim.attach(ns.mpm.Options(state=_values(), **fields))


def test_stage_constants_of_inactive_particles_are_not_checked():
    values = _values()
    valid = np.array(values['particle_valid'], copy=True)
    valid[0, -1] = False
    values['particle_valid'] = valid
    compression = np.full(valid.shape, .9)
    compression[0, -1] = 0                      # the operator drops this slot anyway
    _sim().attach(ns.mpm.Options(state=values, **_plastic(compression, 1.1)))
    _sim().attach(ns.mpm.Options(state=_values(), particle_terms=(
        ops.Use('mpm_return_energy_limit', budget=np.ones((2, 1))),)))


def test_term_names_step_field():
    sim = _sim()
    with pytest.raises(ValueError, match="Options\\(stress='mpm_fluid_stress'\\)"):
        sim.attach(ns.mpm.Options(state=_values(), terms=('mpm_fluid_stress',)))


@pytest.mark.simulator
def test_simulator_runs_the_host_advance():
    """The host composition runs on the simulator; its sub-stages launch their kernels there (2026-12-28: they ran
    the NumPy references, so the state was the cpu state bit for bit), and the state matches cpu as
    ``tests.mpm.wiring.test_step_ports_on_device`` bounds it (64 float32 ulps of each field's largest magnitude)."""
    from tests.mpm.wiring.test_step_ports_on_device import _compare

    values = _values()
    expected = _run(values, gradient='mpm_gradient_fit')
    sim = _sim(device='sim')
    sim.attach(ns.mpm.Options(state={name: value.copy() for name, value in values.items()},
                              gradient='mpm_gradient_fit'))
    sim.step()
    records = [record for record in launcher.last_run()['steps'] if record['segment'] == 'mpm_step_entry']
    assert [(record['execution'], record['kernel']) for record in records] == [
        ('host', ops.label('mpm_step_entry', 'host'))]
    _compare(sim.solver('mpm').read(), expected)
