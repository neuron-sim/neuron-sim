"""pgs_tendon_rows as a row-family solve of method="pgs": a linear tendon coupling and a stop against the operator."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from neuron_sim import ops
from neuron_sim.sim import Sim
from neuron_sim.solver.solver import Options
from tests.solver.pgs.test_pgs_solve import scene
from tests.solver.wiring._kernel_route import counted, counts, launches, prepared, within
from tests.solver.wiring.test_pgs_anisotropic import stepped
from tests.solver.wiring.test_pgs_coupled_sweep import mixed_inputs
from tests.solver.wiring.test_pgs_tendon_coupling import POSITION, SLIDERS, SPEED, tendons


def test_pgs_tendon_rows_rows():
    extra = tendons(limited=True)
    options = Options(method='pgs', pgs_rows=('tendon_rows',))
    sim = stepped(options, SLIDERS, POSITION, SPEED, extra=extra)
    state, args = mixed_inputs(SLIDERS, extra, POSITION, SPEED)
    data = state.data
    assert args['efc_active'][0, :2].all()
    coupling = np.array([[1, -.5]])
    bounds = np.array([[-1, 1], [-np.inf, np.inf]])
    _, impulse, _, _, _ = ops.reference('pgs_tendon_rows')(
        data.ten_length, data.ten_J, args['qvel'], args['inv_mass'], coupling, np.zeros(1), bounds,
        args['iterations'], margin=np.zeros((2, 1)), gain=options.pgs_rows_beta / state.dt)
    assert impulse[0, 1] > 0
    tension = impulse[:, :1] @ coupling + impulse[:, 1::2] - impulse[:, 2::2]
    expected = np.einsum('etv,et->ev', data.ten_J, tension) / state.dt
    assert_allclose(sim.read('qfrc_constraint')['qfrc_constraint'], expected, rtol=1e-9, atol=1e-9)


def test_pgs_tendon_rows_refuse_curved_couplings():
    source, _ = scene(SLIDERS, tendons(polycoef='0 .5 .25 0 0'))
    with pytest.raises(ValueError, match='linear tendon couplings'):
        Sim(source, 1, 'reference', options=(Options(method='pgs', pgs_rows=('tendon_rows',)),))


@pytest.mark.simulator
def test_pgs_tendon_rows_rows_on_simulator():
    """On the simulator the row-family hook builds and launches the pgs_tendon_rows kernel (every environment in
    one launch) and never runs its NumPy reference; on cpu it runs the reference and builds no kernel. Each
    launch's impulses are the reference's on the same ports, one environment at a time, within 16 float32 eps of
    1 + |value| (the bound of tests/solver/pgs/test_pgs_tendon_rows.py::_check), and the stepped state agrees
    with the cpu Sim."""
    source, _ = scene(SLIDERS, tendons(limited=True))
    options = Options(method='pgs', pgs_rows=('tendon_rows',))
    final = {}
    for device in ('sim', 'reference'):
        sim = prepared(source, POSITION, SPEED, options, device)
        with counted('pgs_tendon_rows', 'solve') as (build, numpy), launches() as calls:
            sim.step()
        counts(device, build, numpy)
        assert (len(calls) >= 1) == (device == 'sim')
        for build_keywords, ports, outputs in calls:
            for env in range(len(ports['qvel'])):
                one = {name: value[env:env + 1] for name, value in ports.items()}
                _, impulse, _, _, _ = ops.reference('pgs_tendon_rows')(
                    one['ten_length'], one['ten_J'], one['qvel'], one['inv_mass'], one['coupling'][0],
                    one['target'][0], one['tendon_range'][0], build_keywords['iterations'], margin=one['margin'][0],
                    gain=one['gain'])
                within('impulse', outputs['impulse'][env:env + 1], impulse)
                assert np.any(impulse != 0)
        final[device] = sim.read('qvel', 'qfrc_constraint')
    for name in ('qvel', 'qfrc_constraint'):
        assert_allclose(final['sim'][name], final['reference'][name], rtol=1e-4, atol=1e-5, err_msg=name)
