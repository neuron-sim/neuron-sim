"""contact_netforce_step: force-only CONTACT netforce readings from the second CG return's raw rows, guarded.

``test_second_solved_netforce`` checks the NumPy reference readings at that handoff against MuJoCo C first."""

from xml.etree import ElementTree

import mujoco
import numpy as np
import pytest

from neuron_sim import assets
from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.launcher import run_segment
from neuron_sim.sensors.core.sensor.static import table
from neuron_sim.contact.core.contact_force import contact_force
from neuron_sim.sensors.contact.contact_netforce_oriented import oriented_netforce
from neuron_sim.contact.slots.sensor_contact_match.reference import match
from neuron_sim.types import SensorType
from tests.runtime.test_boxstack_cg_step import CG, RECIPE, TABLE, metrics, mjref
from tests.runtime.test_boxstack_trajectory import SEGMENTS
from tests.contact.core import test_boxstack_second_contact_force as k059
from tests.support.cases.cases import rebuild
from tests.constraint.core.test_efc_jac import compile_program


PAIRS = {'direct': ('box0', 'box1'), 'reverse': ('box1', 'box0'), 'absent': ('floor', 'loose')}


def _sensor_model():
    root = ElementTree.parse(assets.MODELS_DIR / RECIPE.xml).getroot()
    sensors = ElementTree.SubElement(root, 'sensor')
    for name, (first, second) in PAIRS.items():
        ElementTree.SubElement(sensors, 'contact', name=name, geom1=first, geom2=second,
                               data='force', reduce='netforce')
    model = mujoco.MjModel.from_xml_string(ElementTree.tostring(root, encoding='unicode'))
    model.opt.solver = RECIPE.solver
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER
    return mjref.with_options(model, CG.variants['validation'])


@pytest.fixture(scope='module', params=[np.float32, np.float64], ids=['float32', 'float64'])
def handoff(request):
    dtype = request.param
    original, initial = rebuild(RECIPE)
    mjm = _sensor_model()
    if dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
    state = mujoco.mjtState.mjSTATE_INTEGRATION
    integration = np.empty(mujoco.mj_stateSize(original, state))
    mujoco.mj_getState(original, initial, integration, state)
    reference = mujoco.MjData(mjm)
    mujoco.mj_setState(mjm, reference, integration, state)
    if dtype == np.float32:
        mjref.round_data_f32(reference)

    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, [reference], model, dtype)
    solved = []
    for _ in range(2):
        for segment in SEGMENTS:
            data = run_segment(model, data, segment, device='reference')
            if segment == 'solve_cg':
                solved.append(data)

    mujoco.mj_step(mjm, reference)
    mujoco.mj_forward(mjm, reference)
    assert not reference.warning.number.any()
    return mjm, reference, model, *solved


def _reference(mjm, reference, name):
    first, second = (mjm.geom(geom).id for geom in PAIRS[name])
    total = np.zeros((1, 3))
    count = 0
    for index, contact in enumerate(reference.contact):
        wrench = np.empty(6)
        mujoco.mj_contactForce(mjm, reference, index, wrench)
        pair = tuple(contact.geom)
        if pair in ((first, second), (second, first)):
            world = wrench[:3] @ contact.frame.reshape(3, 3)
            total[0] += world if pair == (first, second) else -world
            count += 1
    return total, count


def _read(model, current):
    sensors = table(model, (SensorType.CONTACT,))
    selected = match(sensors, current.contact_geom, current.contact_cand >= 0)
    forces = oriented_netforce(sensors, current.contact_geom, selected, current.contact_frame,
                               contact_force(model, current))
    return forces, selected


def _check(actual, expected, dtype):
    limits = TABLE.lookup('sensor_acc', 'sensordata', np.dtype(dtype).name)
    check = metrics.check_array('sensordata', actual, expected, *limits, dtype)
    assert check.n == 3 and np.isfinite(check.err), check.line()
    return check


@pytest.mark.parametrize('name', PAIRS)
def test_second_solved_netforce(handoff, name):
    mjm, reference, model, first, current = handoff
    index = mjm.sensor(name).id
    expected, count = _reference(mjm, reference, name)
    assert (count > 0) == (name != 'absent')
    oracle = _check(reference.sensor(name).data[None, :], expected, np.float64)
    assert oracle.ok, oracle.line()
    forces, selected = _read(model, current)
    assert selected[0, index].sum() == count
    check = _check(forces[:, index], expected, current.dtype)
    assert check.ok, check.line()

    if name == 'direct':
        assert np.any(expected)
        stale, _ = _read(model, current.replace(efc_force=first.efc_force))
        assert not _check(stale[:, index], expected, current.dtype).ok, 'previous CG forces passed'
    elif name == 'reverse':
        opposite = _check(forces[:, index], -forces[:, mjm.sensor('direct').id], current.dtype)
        assert opposite.ok, opposite.line()


solved_steps = k059.handoff


@pytest.fixture(scope='module')
def case(solved_steps):
    _, first, current, _, _ = solved_steps
    original, initial = rebuild(RECIPE)
    root = ElementTree.parse(assets.MODELS_DIR / RECIPE.xml).getroot()
    sensors = ElementTree.SubElement(root, 'sensor')
    for name, (geom1, geom2) in PAIRS.items():
        ElementTree.SubElement(sensors, 'clock')
        ElementTree.SubElement(sensors, 'contact', name=name, geom1=geom1, geom2=geom2,
                               data='force', reduce='netforce')
    ElementTree.SubElement(sensors, 'contact', geom1='box0', geom2='box1', data='dist', reduce='mindist')
    mjm = mujoco.MjModel.from_xml_string(ElementTree.tostring(root, encoding='unicode'))
    mjm.opt.solver, mjm.opt.integrator = original.opt.solver, original.opt.integrator
    mjm = mjref.round_model_f32(mjref.with_options(mjm, CG.variants['validation']))
    state = mujoco.mjtState.mjSTATE_INTEGRATION
    integration = np.empty(mujoco.mj_stateSize(original, state))
    mujoco.mj_getState(original, initial, integration, state)
    reference = mujoco.MjData(mjm)
    mujoco.mj_setState(mjm, reference, integration, state)
    mjref.round_data_f32(reference)
    mujoco.mj_step(mjm, reference)
    mujoco.mj_forward(mjm, reference)
    assert not reference.warning.number.any()
    model = loader.put_model(mjm).cast(np.float32)
    address = make_constraint_layout(model).contact_efc_address
    fields = (current.contact_cand[..., None], address[None, :, None], current.contact_dim[..., None],
              current.contact_geom, current.contact_frame.reshape(1, len(address), 9), current.contact_friction)
    rows = np.stack((current.efc_force[0], first.efc_force[0]))[..., None]
    numpy_ref = np.concatenate([_read(model, step)[0][:, :len(PAIRS)] for step in
                           (current, current.replace(efc_force=first.efc_force))])
    expected, targets = [], []
    for name in PAIRS:
        value, count = _reference(mjm, reference, name)
        assert (count > 0) == (name != 'absent')
        checked = _check(reference.sensor(name).data[None], value, np.float64)
        assert checked.ok, checked.line()
        expected.append(value[0])
        targets.append(int(mjm.sensor_adr[mjm.sensor(name).id]) + np.arange(3))
    return model, fields, rows, numpy_ref, np.array(expected), np.array(targets)


@pytest.mark.parametrize('solved_steps', [np.float32], indirect=True)
@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('stale', [False, True], ids=['current', 'first-rows'])
def test_step_netforce(case, nenv, compiled, stale, tmp_path):
    from neuron_sim.sensors.contact import contact_netforce_step as device
    from tests.support import kernel_contract_checks as _testing

    model, fields, rows, numpy_ref, expected, targets = case
    group = (nenv + 127) // 128
    lanes = np.arange(128 * group)
    source = (lanes % 2 == 0).astype(int) if stale else np.zeros_like(lanes)
    initial = (lanes[:, None] * model.nsensordata + np.arange(model.nsensordata)).astype(np.float32)
    initial[:, targets] = np.nan
    batch = (initial[..., None], *(np.broadcast_to(field, (len(lanes), *field.shape[1:])) for field in fields),
             rows[source])
    kernel = device.build(model, group)
    args = [np.ascontiguousarray(value.reshape(shape)) for value, shape in zip(batch, kernel.shapes, strict=True)]
    if compiled:
        output, _, _ = compile_program(kernel, args, tmp_path)
    else:
        with _testing.simulator_only():
            output = kernel.simulate_batch(*args)
    actual = output.reshape(len(lanes), -1)[:nenv]
    guards = np.setdiff1d(np.arange(model.nsensordata), targets)
    np.testing.assert_array_equal(actual[:, guards], initial[:nenv, guards])
    readings = actual[:, targets]
    _testing.assert_kernel_fields('sensor_acc', 'boxstack', {'sensordata': readings},
                                  {'sensordata': numpy_ref[source[:nenv]]})
    np.testing.assert_array_equal(readings[:, 1], -readings[:, 0])
    np.testing.assert_array_equal(readings[:, 2], 0.)
    limits = TABLE.lookup('sensor_acc', 'sensordata', 'float32')
    for lane, row in enumerate(readings):
        for index, reading in enumerate(row):
            check = metrics.check_array('sensordata', reading, expected[index], *limits, np.float32)
            assert check.n == 3 and np.isfinite(check.err), check.line()
            assert check.ok == (source[lane] == 0 or index == 2), check.line()
