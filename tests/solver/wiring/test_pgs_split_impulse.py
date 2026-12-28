"""pgs_split_impulse as an after term: free spheres sunk into a floor, against the operator on the stepped state."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.rigid.core.solve_m import reference as solve_m
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.sim import Sim
from neuron_sim.solver.solver import Options
from neuron_sim.types import ConstraintType
from tests.solver.wiring._kernel_route import counted, counts, within

XML = '''<mujoco><option timestep=".125" gravity="0 0 0" cone="elliptic"/>
  <worldbody><geom type="plane" size="4 4 .1"/>
    <body pos="0 0 .2"><freejoint/><geom type="sphere" size=".25" mass="1"/></body>
    <body pos="1 0 .22"><freejoint/><geom type="sphere" size=".25" mass="2"/></body>
  </worldbody></mujoco>'''
CONSTANTS = dict(slop=1 / 64, beta=1 / 2, max_speed=1, iterations=4)


def test_pgs_split_impulse_term():
    plain = Sim(XML, 2, 'reference', options=(Options(method='pgs'),))
    termed = Sim(XML, 2, 'reference',
                 options=(Options(method='pgs', terms=(ops.Use('pgs_split_impulse', **CONSTANTS),)),))
    plain.step()
    termed.step()

    state = plain.read('efc_J', 'efc_pos', 'efc_margin', 'efc_active', 'qLD', 'qLDiagInv', 'qpos', 'qvel')
    model = plain._model.cast(np.float32)
    layout = make_constraint_layout(model)
    first = layout.contact_efc_address[layout.contact_efc_address >= 0]
    assert np.all(layout.efc_type[first] == ConstraintType.CONTACT_ELLIPTIC)
    normal = state['efc_J'][:, first]
    response = solve_m.solve(model, state['qLD'], state['qLDiagInv'], normal)
    rows = (2, len(first), 2, 6)
    expected = ops.reference('pgs_split_impulse')(
        normal.reshape(rows), response.reshape(rows), state['efc_margin'][:, first] - state['efc_pos'][:, first],
        np.float32(CONSTANTS['slop']), state['efc_active'][:, first], state['qpos'].reshape(2, 2, 7),
        state['qvel'].reshape(2, 2, 6), np.float32(.125), np.float32(CONSTANTS['beta']),
        np.float32(CONSTANTS['max_speed']), CONSTANTS['iterations'])
    final = termed.read('qpos', 'qvel')
    assert_array_equal(final['qpos'], expected[3].reshape(2, 14), strict=True)
    assert_array_equal(final['qvel'], state['qvel'], strict=True)
    assert np.any(final['qpos'] != state['qpos'])


def _expected(sim):
    """The operator's NumPy reference on the stepped state of ``sim`` (no term), in float32."""
    state = sim.read('efc_J', 'efc_pos', 'efc_margin', 'efc_active', 'qLD', 'qLDiagInv', 'qpos', 'qvel')
    model = sim._model.cast(np.float32)
    layout = make_constraint_layout(model)
    first = layout.contact_efc_address[layout.contact_efc_address >= 0]
    normal = state['efc_J'][:, first]
    response = solve_m.solve(model, state['qLD'], state['qLDiagInv'], normal)
    rows = (2, len(first), 2, 6)
    return state, ops.reference('pgs_split_impulse')(
        normal.reshape(rows), response.reshape(rows), state['efc_margin'][:, first] - state['efc_pos'][:, first],
        np.float32(CONSTANTS['slop']), state['efc_active'][:, first], state['qpos'].reshape(2, 2, 7),
        state['qvel'].reshape(2, 2, 6), np.float32(.125), np.float32(CONSTANTS['beta']),
        np.float32(CONSTANTS['max_speed']), CONSTANTS['iterations'])


@pytest.mark.simulator
def test_pgs_split_impulse_term_on_simulator():
    """On the simulator the after term builds and launches the pgs_split_impulse kernel and never runs its NumPy
    reference; on cpu it runs the reference and builds no kernel. The corrected qpos is the reference's on the
    same stepped state within 16 float32 eps of 1 + |value| (the bound of the kernel tests,
    tests/solver/pgs/test_pgs_split_impulse.py::_kernel_compare), qvel is unchanged and the term moves qpos."""
    for device in ('sim', 'reference'):
        plain = Sim(XML, 2, device, options=(Options(method='pgs'),))
        termed = Sim(XML, 2, device,
                     options=(Options(method='pgs', terms=(ops.Use('pgs_split_impulse', **CONSTANTS),)),))
        plain.step()
        with counted('pgs_split_impulse') as (build, numpy):
            termed.step()
        counts(device, build, numpy)
        state, expected = _expected(plain)
        final = termed.read('qpos', 'qvel')
        within('qpos', final['qpos'], expected[3].reshape(2, 14))
        assert_array_equal(final['qvel'], state['qvel'], strict=True)
        assert np.any(final['qpos'] != state['qpos'])
