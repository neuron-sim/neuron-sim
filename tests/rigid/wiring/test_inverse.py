"""inverse as a query: ``sim.query`` against MuJoCo's inverse dynamics at the stepped state, state unchanged."""

import mujoco
import numpy as np
import pytest

from neuron_sim import rigid
from neuron_sim.sim import Sim
from neuron_sim.types import DisableBit
from tests.support import fixtures as testing

STATE = ('qpos', 'qvel', 'act', 'ctrl', 'qfrc_applied', 'xfrc_applied', 'time')


def loaded(mjm, nenv, device, dtype=np.float32, seed=0):
    """A Sim holding ``testing.states`` of ``mjm``, one per environment."""
    sim = Sim(mjm, nenv, device, dtype)
    sources = testing.states(mjm, nenv, seed=seed)
    sim.write(**{name: np.stack([np.asarray(getattr(source, name), dtype) for source in sources]) for name in STATE})
    return sim


def mujoco_inverse(mjm, sim, qacc):
    state = sim.read('qpos', 'qvel', 'act', 'ctrl')
    result = []
    for env, accel in enumerate(qacc):
        data = mujoco.MjData(mjm)
        for name, value in state.items():
            getattr(data, name)[:] = value[env]
        data.qacc[:] = accel
        mujoco.mj_inverse(mjm, data)
        result.append(data.qfrc_inverse.copy())
    return np.stack(result)


@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
def test_inverse_query(device):
    mjm = testing.model('pendula')
    mjm.opt.disableflags |= DisableBit.CONSTRAINT
    sim = loaded(mjm, 7, device, seed=1069)
    sim.attach(rigid.Options())
    sim.step(3)
    names = (*STATE, 'qacc', 'xpos', 'M', 'qfrc_bias', 'qfrc_inverse')
    before = sim.read(*names)
    qacc = np.random.default_rng(7).normal(size=before['qacc'].shape).astype(np.float32)
    actual = sim.query('inverse', qacc=qacc)
    testing.assert_fields({'qfrc_inverse': actual}, {'qfrc_inverse': mujoco_inverse(mjm, sim, qacc)},
                          'inverse', model='pendula', dtype=np.float32)
    np.testing.assert_array_equal(sim.query('inverse'), sim.query('inverse', qacc=before['qacc']))
    for name, value in sim.read(*names).items():
        np.testing.assert_array_equal(value, before[name], err_msg=name)


def test_inverse_rejects_layout():
    mjm = testing.model('pendula')
    sim = loaded(mjm, 2, 'reference')
    with pytest.raises(TypeError):
        sim.query('inverse', qacc=np.zeros((2, mjm.nv)))
    with pytest.raises(ValueError):
        sim.query('inverse', qacc=np.zeros((3, mjm.nv), np.float32))


@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator),
                                    pytest.param('trn', marks=pytest.mark.chip)])
def test_a_nonfinite_row_stays_in_its_environment(device):
    """One environment's qacc is NaN: its row of the result is not finite, every other row is answered."""
    mjm = testing.model('pendula')
    mjm.opt.disableflags |= DisableBit.CONSTRAINT
    sim = loaded(mjm, 4, device, seed=1069)
    sim.attach(rigid.Options())
    sim.step(2)
    qacc = np.random.default_rng(11).normal(size=(4, mjm.nv)).astype(np.float32)
    qacc[2, 0] = np.nan
    actual = sim.query('inverse', qacc=qacc)
    assert not np.isfinite(actual[2]).all()
    keep = [0, 1, 3]
    testing.assert_fields({'qfrc_inverse': actual[keep]}, {'qfrc_inverse': mujoco_inverse(mjm, sim, np.nan_to_num(qacc))[keep]},
                          'inverse', model='pendula', dtype=np.float32)


SLIDER = '''<mujoco><option gravity="0 0 0"/><worldbody><body>
  <joint type="slide" axis="0 0 1" range="0 1"/>
  <geom type="sphere" size=".1" mass="1"/>
</body></worldbody></mujoco>'''
# Row 0 starts 1 cm below the lower limit (the limit row is active), row 1 inside the range.
SLIDER_QPOS = [[-.01], [.1]]
DEVICE_DTYPES = [('reference', np.float64), ('reference', np.float32),
                 pytest.param('sim', np.float32, marks=pytest.mark.simulator)]


@pytest.mark.parametrize('device,dtype', DEVICE_DTYPES)
def test_inverse_at_an_active_limit(device, dtype):
    """The force for zero acceleration is MuJoCo's: the limit's reaction at the requested acceleration (-500 N),
    not the reaction of the forward pass (-25 N, which accelerates the slider at 23.75 m/s^2). Applied, it gives
    zero acceleration back on both rows, and the query leaves the state as it was."""
    mjm = mujoco.MjModel.from_xml_string(SLIDER)
    sim = Sim(SLIDER, 2, device, dtype)
    qpos = np.array(SLIDER_QPOS, dtype)
    sim.write(qpos=qpos)
    sim.forward()
    names = (*STATE, 'qacc', 'qfrc_constraint', 'efc_force')
    before = sim.read(*names)
    qacc = np.zeros_like(qpos)
    force = sim.query('inverse', qacc=qacc)
    for name, value in sim.read(*names).items():
        np.testing.assert_array_equal(value, before[name], err_msg=name)
    expected = mujoco_inverse(mjm, sim, qacc)
    # MuJoCo at the stored qpos (-0.01 rounded to the Sim dtype).
    np.testing.assert_allclose(expected, [[-500.], [0.]], rtol=1e-6)
    # float32: a handful of roundings of values near 1 (impedance, reference acceleration); 1e-5 is ~80 ulp.
    tolerance = 1e-12 if dtype == np.float64 else 1e-5
    np.testing.assert_allclose(force, expected, rtol=tolerance, atol=tolerance)
    sim.write(qfrc_applied=force)
    sim.forward()
    # The forward solve returns the acceleration to the solver's tolerance (MuJoCo's default 1e-8, relative).
    np.testing.assert_allclose(sim.read('qacc')['qacc'], qacc, atol=500 * tolerance)


@pytest.mark.parametrize('name,cone', [('pendula', None), ('quadratic_frictionloss', None),
                                       ('humanoid', mujoco.mjtCone.mjCONE_ELLIPTIC)],
                         ids=['limits', 'frictionloss', 'elliptic'])
@pytest.mark.parametrize('device,dtype', DEVICE_DTYPES)
def test_inverse_query_with_constraints(device, dtype, name, cone):
    """Active constraint rows at a stepped state (joint limits, friction loss, pyramidal and elliptic contacts),
    random accelerations: MuJoCo's inverse dynamics."""
    mjm = testing.model(name)
    if cone is not None:
        mjm.opt.cone = cone
    sim = loaded(mjm, 4, device, dtype, seed=1069)
    sim.attach(rigid.Options())
    sim.step(3)
    assert sim.read('efc_active')['efc_active'].any()
    qacc = np.random.default_rng(7).normal(size=(4, mjm.nv)).astype(dtype)
    actual = sim.query('inverse', qacc=qacc)
    testing.assert_fields({'qfrc_inverse': actual}, {'qfrc_inverse': mujoco_inverse(mjm, sim, qacc)},
                          'inverse', model=name, dtype=dtype)


@pytest.mark.simulator
def test_inverse_with_constraints_matches_on_the_simulator():
    """The simulator kernel evaluates the reaction as the reference does, from the same float32 state."""
    from tests.support import kernel_contract_checks as _testing

    mjm = testing.model('pendula')
    source = loaded(mjm, 7, 'reference', seed=1069)
    source.attach(rigid.Options())
    source.step(3)
    target = Sim(mjm, 7, 'sim', np.float32)
    target.write(**source.read(*STATE))
    qacc = np.random.default_rng(7).normal(size=(7, mjm.nv)).astype(np.float32)
    expected = source.query('inverse', qacc=qacc)
    _testing.assert_kernel_fields('inverse', 'pendula', {'qfrc_inverse': target.query('inverse', qacc=qacc)},
                                  {'qfrc_inverse': expected})


def _refused_on_trainium():
    sim = Sim(SLIDER, 2, 'trn', np.float32)
    sim.write(qpos=np.array(SLIDER_QPOS, np.float32))
    with pytest.raises(NotImplementedError, match='this model has constraint rows'):
        sim.query('inverse', qacc=np.zeros((2, 1), np.float32))


@pytest.mark.simulator
def test_inverse_on_simulated_trainium_refuses_constraint_rows():
    """Trainium does not evaluate the reaction: a model with a joint limit is refused, never answered wrongly.
    Here the trainium code runs with its launches in the NKI simulator; the chip test below runs it on a core."""
    from tests.support.simulated_trainium import trainium

    with trainium():
        _refused_on_trainium()


@pytest.mark.chip
def test_inverse_on_trainium_refuses_constraint_rows():
    _refused_on_trainium()
