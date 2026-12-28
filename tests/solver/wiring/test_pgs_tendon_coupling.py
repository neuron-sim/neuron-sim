"""pgs_tendon_coupling as a row-family solve of method="pgs": a tendon equality of two sliders against the operator."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from neuron_sim import ops
from neuron_sim.solver.solver import Options
from tests.solver.pgs.test_pgs_solve import scene
from tests.solver.wiring._kernel_route import counted, counts, launches, prepared, within
from tests.solver.wiring.test_pgs_anisotropic import stepped
from tests.solver.wiring.test_pgs_coupled_sweep import mixed_inputs

SLIDERS = '''<body><joint name="left" type="slide" axis="0 0 1"/><geom size=".25" mass="2"/></body>
             <body pos="2 0 0"><joint name="right" type="slide" axis="0 0 1"/><geom size=".25" mass="1"/></body>'''
POSITION = np.array([[-1.125, -.25]])
SPEED = np.array([[-1., .5]])


def tendons(limited=False, polycoef='0 .5 0 0 0'):
    """Two fixed tendons on the sliders, the first one limited or not, coupled by one tendon equality."""
    limit = ' limited="true" range="-1 1"' if limited else ''
    return f'''<tendon><fixed name="first"{limit}><joint joint="left" coef="1"/></fixed>
                 <fixed name="second"><joint joint="right" coef="2"/></fixed></tendon>
               <equality><tendon tendon1="first" tendon2="second" polycoef="{polycoef}" solimp=".5 .5 .01"/>
               </equality>'''


def test_pgs_tendon_coupling_rows():
    extra = tendons(polycoef='.125 .5 .25 0 0')
    options = Options(method='pgs', pgs_rows=('tendon_coupling',))
    sim = stepped(options, SLIDERS, POSITION, SPEED, extra=extra)
    state, args = mixed_inputs(SLIDERS, extra, POSITION, SPEED)
    model, data = state.model, state.data
    assert args['efc_active'].all()
    _, _, jac, impulse, _, _, _ = ops.reference('pgs_tendon_coupling')(
        data.ten_length, data.ten_J, args['qvel'], args['inv_mass'], model.tendon_length0, model.eq_obj1id,
        model.eq_obj2id, model.eq_data, args['efc_active'], args['iterations'], gain=options.pgs_rows_beta / state.dt)
    expected = np.einsum('erv,er->ev', jac, impulse) / state.dt
    assert_allclose(sim.read('qfrc_constraint')['qfrc_constraint'], expected, rtol=1e-9, atol=1e-9)


@pytest.mark.simulator
def test_pgs_tendon_coupling_rows_on_simulator():
    """On the simulator the row-family hook builds and launches the pgs_tendon_coupling kernel and never runs its
    NumPy reference; on cpu it runs the reference and builds no kernel. Each launch's row Jacobian and impulse are
    the reference's on the same ports within 16 float32 eps of 1 + |value| (the bound of
    tests/solver/pgs/test_pgs_tendon_coupling.py::_check), and the stepped state agrees with the cpu Sim."""
    source, _ = scene(SLIDERS, tendons(polycoef='.125 .5 .25 0 0'))
    options = Options(method='pgs', pgs_rows=('tendon_coupling',))
    final = {}
    for device in ('sim', 'reference'):
        sim = prepared(source, POSITION, SPEED, options, device)
        with counted('pgs_tendon_coupling', 'solve') as (build, numpy), launches() as calls:
            sim.step()
        counts(device, build, numpy)
        assert (len(calls) >= 1) == (device == 'sim')
        for build_keywords, ports, outputs in calls:
            _, _, jac, impulse, _, _, _ = ops.reference('pgs_tendon_coupling')(
                ports['ten_length'], ports['ten_J'], ports['qvel'], ports['inv_mass'],
                build_keywords['tendon_length0'].astype(np.float32), build_keywords['eq_obj1id'],
                build_keywords['eq_obj2id'], build_keywords['eq_data'].astype(np.float32),
                ports['eq_active'].astype(bool), build_keywords['iterations'], efc_R=ports['efc_R'],
                gain=ports['gain'])
            within('efc_J', outputs['efc_J'], jac)
            within('impulse', outputs['impulse'], impulse)
            assert np.any(impulse != 0)
        final[device] = sim.read('qvel', 'qfrc_constraint')
    for name in ('qvel', 'qfrc_constraint'):
        assert_allclose(final['sim'][name], final['reference'][name], rtol=1e-4, atol=1e-5, err_msg=name)
