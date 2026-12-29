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


# Trainium with constraint rows: the forward passes the rows come from run on the resident state (the reaction
# steps), then the inverse kernel. Cases: an active slider limit, joint limits and tendons, friction loss with
# pyramidal contacts, elliptic contacts, randomized body records with randomized contact friction (the
# centre-of-mass and material extensions of the step), and same-frame contact material, whose post-assembly
# extension rewrites the contact rows' reference acceleration.
TRAINIUM_CASES = [('slider', None, None), ('pendula', None, None), ('quadratic_frictionloss', None, None),
                  ('humanoid', mujoco.mjtCone.mjCONE_ELLIPTIC, None), ('humanoid', None, 'randomize'),
                  ('humanoid', None, 'material')]
TRAINIUM_IDS = ['slider-limit', 'limits', 'frictionloss', 'elliptic', 'randomized', 'contact-material']


def constrained_case(name, cone, nenv=3):
    """The MuJoCo model of a case, a state with active rows (``STATE`` fields) and random accelerations."""
    if name == 'slider':
        mjm = mujoco.MjModel.from_xml_string(SLIDER)
        state = dict(qpos=np.array(SLIDER_QPOS, np.float32))
        nenv = len(SLIDER_QPOS)
    else:
        mjm = testing.model(name)
        if cone is not None:
            mjm.opt.cone = cone
        source = loaded(mjm, nenv, 'reference', seed=1069)
        source.attach(rigid.Options())
        source.step(3)
        state = source.read(*STATE)
    qacc = np.random.default_rng(7).normal(size=(nenv, mjm.nv)).astype(np.float32)
    return mjm, state, qacc


def constrained_sim(mjm, state, device, topic):
    """A float32 Sim of ``mjm`` on ``device`` with ``topic`` attached, holding ``state``."""
    from neuron_sim import randomize
    from neuron_sim.contact.material import step_contact_material

    nenv = len(state['qpos'])
    sim = Sim(mjm, nenv, device, np.float32)
    if topic == 'randomize':
        sim.attach(randomize.Options(mass=(0.5, 1.5), friction=(-0.3, 0.3), seed=5))
        sim.reset()
    elif topic == 'material':
        # restitution 0.5 to 0.9 and no velocity threshold: every approaching contact row gets a new reference
        table = np.zeros((nenv, mjm.ngeom, 2), np.float32)
        table[..., 0] = np.linspace(.5, .9, nenv)[:, None]
        step_contact_material.enable(sim, table)
    sim.write(**state)
    return sim


def published(sim):
    """Every field of the resident batch of a trainium ``sim`` that holds device tensors, read back."""
    from neuron_sim.runtime import device

    data = sim._data
    return {name: device.read_field(data, name) for name, tensors in data.tensors.items()
            if tensors and all(tensor is not None for tensor in tensors)}


def inverse_on_trainium(sim, qacc):
    """``sim.query('inverse')`` twice on a trainium ``sim``; the Sim's tensors are the same objects with the same
    values afterwards. Returns both answers."""
    tensors = {name: list(batches) for name, batches in sim._data.tensors.items()}
    before = published(sim)
    first = sim.query('inverse', qacc=qacc)
    for name, batches in tensors.items():
        assert all(now is then for now, then in zip(sim._data.tensors[name], batches, strict=True)), name
    for name, value in published(sim).items():
        np.testing.assert_array_equal(value, before[name], err_msg=name)
    return first, sim.query('inverse', qacc=qacc)


def check_on_trainium(name, cone, topic, executed=None):
    """The trainium answer for a case, checked as on every device: MuJoCo's inverse dynamics (with a topic, which
    MuJoCo does not model, the cpu device's), the Sim unchanged, a second query the same, and the passes that ran
    (``executed``, the launch list of the trainium runtime, when there is one). Returns the answer."""
    mjm, state, qacc = constrained_case(name, cone)
    sim = constrained_sim(mjm, state, 'trn', topic)
    start = len(executed) if executed is not None else 0
    first, again = inverse_on_trainium(sim, qacc)
    np.testing.assert_array_equal(again, first, strict=True)
    if executed is not None:
        launched = executed[start:]
        assert 'constraint_assemble' in launched and launched[-1] == 'inverse'
        assert not {'factor_m', 'actuation', 'acceleration', 'solve_newton', 'newton_islands'} & set(launched)
    if topic is None:
        expected = mujoco_inverse(mjm, sim, qacc)
    else:
        expected = constrained_sim(mjm, state, 'reference', topic).query('inverse', qacc=qacc)
    testing.assert_fields({'qfrc_inverse': first}, {'qfrc_inverse': expected}, 'inverse',
                          model=name if name != 'slider' else '*', dtype=np.float32)
    return first


@pytest.mark.simulator
@pytest.mark.parametrize('name,cone,topic', TRAINIUM_CASES, ids=TRAINIUM_IDS)
def test_inverse_with_constraint_rows_on_simulated_trainium(name, cone, topic):
    """Trainium evaluates the reaction at the requested acceleration from the passes of the forward pass the rows
    come from, with no tensor of the Sim written: bit for bit the simulator's answer. Here the trainium code runs
    with its launches in the NKI simulator; tests/chip/rigid/test_inverse_constraint_rows.py runs it on a core."""
    from tests.support.simulated_trainium import trainium

    mjm, state, qacc = constrained_case(name, cone)
    expected = constrained_sim(mjm, state, 'sim', topic).query('inverse', qacc=qacc)
    with trainium() as runtime:
        actual = check_on_trainium(name, cone, topic, runtime.executed)
    np.testing.assert_array_equal(actual, expected, strict=True)


@pytest.mark.simulator
def test_inverse_without_rows_on_simulated_trainium():
    """Without constraint rows the trainium inverse runs the smooth passes and zeroes the reaction, as before: the
    simulator's answer bit for bit, twice."""
    from tests.support.simulated_trainium import trainium

    mjm = testing.model('pendula')
    mjm.opt.disableflags |= DisableBit.CONSTRAINT
    _, state, qacc = constrained_case('pendula', None)
    expected = constrained_sim(mjm, state, 'sim', None).query('inverse', qacc=qacc)
    with trainium() as runtime:
        first, again = inverse_on_trainium(constrained_sim(mjm, state, 'trn', None), qacc)
    np.testing.assert_array_equal(first, expected, strict=True)
    np.testing.assert_array_equal(again, first, strict=True)
    assert runtime.executed[-11:] == ['kinematics', 'com_pos', 'tendon', 'crb', 'transmission', 'velocity',
                                      'com_vel', 'rne', 'passive', 'qfrc_constraint', 'inverse']


def step_query_step(device, query):
    """The slider rows after a step, the inverse at the limit (if ``query``) with MuJoCo's at that state, and
    another step."""
    sim = Sim(SLIDER, 2, device, np.float32)
    sim.write(qpos=np.array(SLIDER_QPOS, np.float32), qvel=np.array([[-.3], [.2]], np.float32))
    sim.step()
    force = expected = None
    if query:
        qacc = np.zeros((2, 1), np.float32)
        force, expected = sim.query('inverse', qacc=qacc), mujoco_inverse(mujoco.MjModel.from_xml_string(SLIDER),
                                                                          sim, qacc)
    sim.step()
    return force, expected, sim.read(*STATE, 'qacc', 'qfrc_constraint', 'efc_force', 'efc_J', 'efc_aref')


def check_steps_around_a_query(device):
    """The step after a trainium inverse with constraint rows is the step without it, bit for bit: the query's own
    storage never takes the place of the step's tensors or spares. The force is MuJoCo's. Returns the force."""
    force, expected, queried = step_query_step(device, True)
    _, _, plain = step_query_step(device, False)
    for name, value in plain.items():
        np.testing.assert_array_equal(queried[name], value, strict=True, err_msg=name)
    testing.assert_fields({'qfrc_inverse': force}, {'qfrc_inverse': expected}, 'inverse', model='*',
                          dtype=np.float32)
    return force


@pytest.mark.simulator
def test_a_query_between_steps_changes_nothing_on_simulated_trainium():
    """See ``check_steps_around_a_query``; the force is the simulator's."""
    from tests.support.simulated_trainium import trainium

    expected, _, _ = step_query_step('sim', True)
    with trainium():
        force = check_steps_around_a_query('trn')
    np.testing.assert_array_equal(force, expected, strict=True)
