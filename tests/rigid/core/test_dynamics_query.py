"""Independent dense MuJoCo queries at the exact input state, then the public boundary and the kernel.

The host part covers selection, stale derived state, ownership and validation at the public boundary.
The kernel part exercises the entire public query through NKI and trn2 instruction simulation.
"""

from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import pytest

from neuron_sim.rigid.core.dynamics_query.host import dynamics_query, inverse_dynamics, query
from neuron_sim.rigid.core.dynamics_query.static import DynamicsQuery
from neuron_sim.sim import Sim
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources

XML = """<mujoco>
<option gravity="1 -2 -9"/>
<default><geom type="box" size=".08 .06 .05" mass=".23"/></default>
<worldbody>
  <body pos=".1 -.2 .5"><freejoint/><geom pos=".02 0 .04"/>
    <body pos=".14 .05 .1"><joint type="ball"/><geom pos=".1 .04 0"/>
      <body pos=".2 0 .1"><joint name="elbow" axis="0 1 0" armature=".03"/><geom pos=".08 0 0"/>
        <body pos=".12 0 0"><geom mass=".07"/></body>
      </body>
    </body>
    <body pos="0 .16 0"><joint type="slide" axis="1 1 0"/><geom/></body>
  </body>
  <body pos="-.4 0 0"><joint axis="1 0 0"/><geom pos="0 .1 .03"/></body>
</worldbody>
<actuator><general joint="elbow" dyntype="filter"/></actuator>
</mujoco>"""


def scene(count, device='reference', dtype=np.float32, xml=XML, options=()):
    model = mj.MjModel.from_xml_string(xml)
    sim = Sim(model, count, device, dtype, options=options)
    rng = np.random.default_rng(961 + count)
    positions = np.tile(model.qpos0, (count, 1))
    for row in positions:
        mj.mj_integratePos(model, row, rng.normal(size=model.nv), .23)
    velocities = rng.uniform(-.85, .85, (count, model.nv)).astype(dtype)
    velocities[1::4] = 0
    sim.write(qpos=positions.astype(dtype), qvel=velocities)
    bodies = np.resize([4, 5, 6, 0, 1, 2, 3], count)
    points = rng.uniform(-.6, .6, (count, 3)).astype(dtype)
    return model, sim, dict(body_ids=bodies, points=points, env_ids=np.arange(count)[::-1])


def reference(model, sim, body_ids, points, env_ids):
    state = sim.read('qpos', 'qvel', env_ids=env_ids)
    count, width = len(body_ids), model.nv
    jacp, jacr = np.empty((2, count, 3, width))
    mass = np.empty((count, width, width))
    gravity, bias = np.empty((2, count, width))
    for index, (body, point) in enumerate(zip(body_ids, points, strict=True)):
        data = mj.MjData(model)
        data.qpos[:] = state['qpos'][index]
        mj.mj_fwdPosition(model, data)
        mj.mj_jac(model, data, jacp[index], jacr[index], point.astype(float), int(body))
        mj.mj_fullM(model, data, mass[index])
        for velocity, target in ((0., gravity), (state['qvel'][index], bias)):
            data.qvel[:] = velocity
            mj.mj_comVel(model, data)
            mj.mj_rne(model, data, 0, target[index])
    return DynamicsQuery(jacp, jacr, mass, gravity, bias - gravity), bias


def check(actual, expected, bias, dtype):
    tolerance = 16 * np.finfo(np.float32).eps if dtype == np.float32 else 1e-12
    for name in (*expected._fields, 'bias'):
        value = actual.gravity + actual.coriolis if name == 'bias' else getattr(actual, name)
        target = bias if name == 'bias' else getattr(expected, name)
        assert value.shape == target.shape and value.dtype == dtype
        error = abs(value.astype(float) - target)
        scale = abs(bias) + abs(expected.gravity) if name == 'coriolis' else abs(target)
        ratio = (error / (tolerance * (scale + 1))).max()
        assert ratio <= 1, name


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_mixed_chain(count, dtype):
    model, sim, args = scene(count, dtype=dtype)
    result = dynamics_query(sim, **args)
    check(result, *reference(model, sim, **args), dtype)
    np.testing.assert_array_equal(result.mass, result.mass.swapaxes(1, 2))
    still = args['env_ids'] % 4 == 1
    np.testing.assert_array_equal(result.coriolis[still], 0)


def test_disabled_gravity():
    xml = XML.replace('<option gravity="1 -2 -9"/>', '<option><flag gravity="disable"/></option>')
    model, sim, args = scene(7, xml=xml)
    result = dynamics_query(sim, **args)
    check(result, *reference(model, sim, **args), np.float32)
    assert not result.gravity.any() and result.coriolis.any()


@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
def test_same_configuration_different_velocities(device):
    model, sim, args = scene(2, device)
    pose = sim.read('qpos')['qpos'][:1]
    sim.write(qpos=np.repeat(pose, 2, axis=0))
    args.update(env_ids=[0, 1], body_ids=[4, 4], points=np.repeat(args['points'][:1], 2, axis=0))
    result = dynamics_query(sim, **args)
    check(result, *reference(model, sim, **args), np.float32)
    for field in (result.jacp, result.jacr, result.mass, result.gravity):
        np.testing.assert_array_equal(field[0], field[1])
    assert result.coriolis[0].any()
    np.testing.assert_array_equal(result.coriolis[1], 0)


@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
def test_repeated_rows_and_isolation(device):
    model, sim, _ = scene(7, device)
    data = sim._data
    names = ('time', 'ctrl', 'act', 'qacc', 'qacc_warmstart', 'qfrc_applied', 'cdof', 'M', 'cvel', 'qfrc_bias')
    for index, name in enumerate(names):
        getattr(data, name).fill(index + .375)
    before = sim.read(*names, 'qpos', 'qvel')
    args = dict(env_ids=[6, 2, 6, 6, 0], body_ids=[4, 2, 4, 5, 0],
                points=np.array([[1, 2, 3], [0, 0, 0], [-1, 0, 1], [1, 2, 3], [0, 0, 0]], np.float32))
    result = dynamics_query(sim, **args)
    check(result, *reference(model, sim, **args), np.float32)
    np.testing.assert_array_equal(result.jacr[0], result.jacr[2])
    assert not np.array_equal(result.jacp[0], result.jacp[2])
    assert not np.array_equal(result.jacr[0], result.jacr[3])
    for value in result:
        value.fill(99)
    assert sim._data is data
    for name, value in before.items():
        np.testing.assert_array_equal(getattr(data, name), value, strict=True)


@pytest.mark.parametrize(('key', 'bad', 'error'), [
    ('env_ids', [-1], IndexError), ('env_ids', [1], IndexError), ('env_ids', [True], TypeError),
    ('body_ids', [-1], IndexError), ('body_ids', [7], IndexError), ('body_ids', [1.], TypeError),
    ('body_ids', [[1]], TypeError), ('body_ids', [1, 2], ValueError), ('points', [1, 2, 3], ValueError),
    ('points', [[0, np.nan, 0]], ValueError), ('points', [['a', 'b', 'c']], ValueError),
])
def test_invalid_rows(key, bad, error):
    _, sim, args = scene(1)
    args[key] = bad
    with pytest.raises(error):
        dynamics_query(sim, **args)


@pytest.mark.parametrize(('key', 'bad'), [('env_ids', [0, True]), ('body_ids', (1, np.bool_(False)))])
def test_mixed_boolean_ids(key, bad):
    _, sim, args = scene(2)
    args[key] = bad
    with pytest.raises(TypeError, match=key):
        dynamics_query(sim, **args)


@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
def test_single_slide_and_world(device):
    xml = '''<mujoco><worldbody><body><joint type="slide" armature=".2"/>
             <geom type="sphere" size=".04"/></body></worldbody></mujoco>'''
    model, sim, args = scene(2, device, xml=xml)
    args['body_ids'] = [0, 1]
    result = dynamics_query(sim, **args)
    check(result, *reference(model, sim, **args), np.float32)
    assert not result.jacp[0].any() and not result.jacr.any()
    assert result.jacp[1, 2, 0] == 1


@pytest.mark.parametrize('placement', ['shards', 'packed'])
def test_trainium_split_state_is_refused(placement):
    """State split across cores or packed several per partition is refused before any launch."""
    from neuron_sim.errors import UnsupportedSettingError
    from neuron_sim.runtime.device import DeviceData

    _, sim, args = scene(2)
    if placement == 'shards':
        parts = tuple((start, DeviceData(1, np.float32, {}, {}, {}, core=start)) for start in range(2))
        data = DeviceData(2, np.float32, {}, {}, {}, shards=parts)
        match = 'one core'
    else:
        data = DeviceData(2, np.float32, {}, {}, {}, envs_per_partition=2)
        match = 'envs_per_partition'
    with pytest.raises(UnsupportedSettingError, match=match):
        query(sim._model, data, **args, device='trn')


@pytest.mark.parametrize(('data', 'match'), [
    (SimpleNamespace(shards=(1, 2)), 'split across 2 cores'),
    (SimpleNamespace(shards=(), envs_per_partition=2), 'this simulation keeps 2'),
])
def test_inverse_dynamics_refuses_split_trainium_state(data, match):
    """Split or packed trainium state is a setting the call cannot run, refused before any launch."""
    from neuron_sim.errors import UnsupportedSettingError

    sim = SimpleNamespace(_device='trn', _data=data)
    with pytest.raises(UnsupportedSettingError, match=match) as info:
        inverse_dynamics(sim, np.zeros((2, 1), np.float32))
    assert isinstance(info.value, NotImplementedError)


@pytest.mark.parametrize('armature,flags,match', [
    ([.1], 0, 'this model has tendon armature'),
    ([0.], 1 << 3, 'this model has INVDISCRETE'),  # EnableBit.INVDISCRETE
])
def test_inverse_dynamics_names_what_trainium_refuses(armature, flags, match):
    """Tendon armature and INVDISCRETE are refused on trainium before any launch, by name; constraint rows are
    not (tests/rigid/wiring/test_inverse.py evaluates their reaction on trainium)."""
    from neuron_sim.types import EnableBit

    assert flags in (0, EnableBit.INVDISCRETE)
    model = SimpleNamespace(tendon_armature=np.array(armature), opt=SimpleNamespace(enableflags=flags))
    sim = SimpleNamespace(_device='trn', _data=SimpleNamespace(shards=()), _model=model)
    with pytest.raises(NotImplementedError, match=match):
        inverse_dynamics(sim, np.zeros((2, 1), np.float32))


@pytest.mark.parametrize('device', ['reference', 'sim'])
def test_inverse_dynamics_needs_trainium(device):
    from neuron_sim.errors import UnsupportedSettingError

    sim = SimpleNamespace(_device=device, _data=SimpleNamespace(shards=()))
    with pytest.raises(NotImplementedError, match='inverse_dynamics requires Trainium') as info:
        inverse_dynamics(sim, np.zeros((2, 1), np.float32))
    assert not isinstance(info.value, UnsupportedSettingError)


def test_empty_and_fixed():
    sim = Sim('<mujoco/>', 3)
    for ids in ([], [1, 2]):
        result = dynamics_query(sim, [0] * len(ids), np.zeros((len(ids), 3)), env_ids=ids)
        assert result.jacp.shape == (len(ids), 3, 0)
        assert result.mass.shape == (len(ids), 0, 0)


def test_default_order_and_precision():
    model, sim, args = scene(7, dtype=np.float64)
    args.pop('env_ids')
    result = dynamics_query(sim, **args)
    check(result, *reference(model, sim, **args, env_ids=np.arange(7)), np.float64)
    with pytest.raises(TypeError, match='float32'):
        query(sim._model, sim._data, **args, device='sim')


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
def test_public_query(count, level, monkeypatch, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    tendon = '<tendon><fixed armature=".13"><joint joint="elbow" coef="2"/></fixed></tendon>'
    xml = XML.replace('<actuator>', tendon + '<actuator>') if count == 7 else XML
    model, sim, args = scene(count, 'sim', xml=xml)
    if count > 1:
        args['env_ids'][:4] = [count - 1, 2, count - 1, count - 1]
        args['body_ids'][:4] = [4, 6, 4, 5]
        args['points'][3] = args['points'][0]
    expected = reference(model, sim, **args)
    numpy_ref = query(sim._model, sim._data, **args)
    before = sim.read('qpos', 'qvel', 'time', 'qacc_warmstart', 'act', 'ctrl')
    if level == 'nki':
        with _testing.simulator_only():
            result = dynamics_query(sim, **args)
    else:
        compile_trn2 = compiled_support.namespace()['compile_trn2']
        calls = []

        def compiled(program, *inputs):
            folder = tmp_path / f'{len(calls)}-{program.segment}'
            folder.mkdir()
            with program.compilation(folder):
                neff, values = compile_trn2(program.function, *inputs, artifacts_dir=str(folder),
                                            simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
            assert 0 < program.sbuf_allocated <= _conv.CAPACITY
            resources(folder)
            calls.append(program.segment)
            return values

        monkeypatch.setattr(_conv.Kernel, 'simulate_batch', compiled)
        result = dynamics_query(sim, **args)
        stages = ['kinematics', 'com_pos'] + (['tendon'] if model.ntendon else []) + ['dynamics_query']
        assert calls == [name for name in stages for _ in range((count + 127) // 128)]
    check(result, *expected, np.float32)
    check(result, numpy_ref, numpy_ref.gravity + numpy_ref.coriolis, np.float32)
    for name, value in before.items():
        np.testing.assert_array_equal(getattr(sim._data, name), value, strict=True)


@pytest.mark.simulator
@pytest.mark.parametrize(('fault', 'field'), [('swap', 'jacp'), ('diagonal', 'mass'), ('moving', 'gravity')])
def test_nki_rejects_faults(monkeypatch, fault, field):
    from neuron_sim.rigid.core.dynamics_query import kernel

    model, sim, args = scene(7, 'sim')
    expected = reference(model, sim, **args)
    original = kernel.emit

    def broken(cx, model, constants):
        jacp, jacr, mass, gravity, coriolis = original(cx, model, constants)
        if fault == 'swap':
            jacp, jacr = jacr, jacp
        elif fault == 'diagonal':
            for row in range(model.nv):
                for col in range(model.nv):
                    if row != col:
                        cell = mass.rows(row * model.nv + col, 1)
                        cx.issue('fill', cell, cell, 0.)
        else:
            cx.issue('add', gravity, gravity, coriolis)
        return jacp, jacr, mass, gravity, coriolis

    monkeypatch.setattr(kernel, 'emit', broken)
    result = dynamics_query(sim, **args)
    with pytest.raises(AssertionError, match=field):
        check(result, *expected, np.float32)


# A spatial tendon with armature between the floating base and the elbow link: its length rate depends
# on the configuration, so the step adds a tendon-armature velocity bias to qfrc_bias.
SPATIAL = (XML.replace('<freejoint/><geom pos=".02 0 .04"/>',
                       '<freejoint/><geom pos=".02 0 .04"/><site name="from" pos="0 .03 .06"/>')
           .replace('armature=".03"/><geom pos=".08 0 0"/>',
                    'armature=".03"/><geom pos=".08 0 0"/><site name="to" pos=".1 0 .05"/>')
           .replace('<actuator>', '<tendon><spatial armature=".4"><site site="from"/><site site="to"/></spatial>'
                                  '</tendon><actuator>'))


@pytest.mark.parametrize(('device', 'dtype'), [('reference', np.float64),
                                               pytest.param('sim', np.float32, marks=pytest.mark.simulator)])
def test_spatial_tendon_armature_bias(device, dtype):
    """gravity + coriolis is the whole bias of the step, the tendon-armature term of a spatial tendon included."""
    assert SPATIAL.count('site name=') == 2 and '<spatial' in SPATIAL
    model, sim, args = scene(7, device, dtype, xml=SPATIAL)
    result = dynamics_query(sim, **args)
    expected, newton_euler = reference(model, sim, **args)
    state = sim.read('qpos', 'qvel', env_ids=args['env_ids'])
    bias = np.empty((len(args['env_ids']), model.nv))
    for index in range(len(bias)):
        data = mj.MjData(model)
        data.qpos[:], data.qvel[:] = state['qpos'][index], state['qvel'][index]
        mj.mj_forward(model, data)
        bias[index] = data.qfrc_bias
    # Newton-Euler alone misses the tendon term on the moving rows, so the check below can fail.
    assert not np.allclose(bias, newton_euler)
    check(result, expected._replace(coriolis=bias - expected.gravity), bias, dtype)
    sim.forward()
    step = sim.read('qfrc_bias', env_ids=args['env_ids'])['qfrc_bias']
    tolerance = 64 * np.finfo(dtype).eps
    np.testing.assert_allclose(result.gravity + result.coriolis, step, rtol=tolerance,
                               atol=tolerance * (abs(step).max() + 1))


def _scaled(model, scale):
    """``model`` with every body mass and inertia multiplied by ``scale``, its derived constants recomputed."""
    copy = mj.MjModel.from_xml_string(XML)
    copy.body_mass[:] = model.body_mass * scale
    copy.body_inertia[:] = model.body_inertia * scale
    mj.mj_setConst(copy, mj.MjData(copy))
    return copy


@pytest.mark.parametrize(('device', 'dtype'), [('reference', np.float64),
                                               pytest.param('sim', np.float32, marks=pytest.mark.simulator)])
def test_body_override_uses_each_environment_records(device, dtype):
    """With per-environment body records, mass, gravity and bias are those of each row's own bodies."""
    import neuron_sim as ns

    model, sim, args = scene(3, device, dtype, options=(ns.rigid.Options(body_override=True),))
    scales = np.array([1., .5, 2.3])
    solver = sim.solver('rigid')
    tables = solver.read('body_mass', 'body_ipos', 'body_inertia')
    tables['body_mass'] = (tables['body_mass'] * scales[:, None]).astype(dtype)
    tables['body_inertia'] = (tables['body_inertia'] * scales[:, None, None, None]).astype(dtype)
    solver.write(**tables)
    result = dynamics_query(sim, **args)
    nominal, _ = reference(model, sim, **args)
    for row, env in enumerate(args['env_ids']):
        pick = {key: [value[row]] for key, value in args.items()}
        expected, bias = reference(_scaled(model, scales[env]), sim, **pick)
        check(DynamicsQuery(*(field[row:row + 1] for field in result)), expected, bias, dtype)
        if scales[env] != 1:
            assert not np.allclose(result.mass[row], nominal.mass[row])
            assert not np.allclose(result.gravity[row], nominal.gravity[row])


def test_body_records_name_the_step_fields():
    """The query reads the body records the step's centre-of-mass pass reads."""
    import neuron_sim as ns
    from neuron_sim import randomize
    from neuron_sim.rigid.core.dynamics_query.static import RESIDENT, body_records, resident_binding

    plain = scene(1)[1]
    assert body_records(plain._model) is None and resident_binding(plain._model) is RESIDENT
    override = scene(1, options=(ns.rigid.Options(body_override=True),))[1]
    assert body_records(override._model) == ('body_override_com_pos', ('body_mass', 'body_ipos', 'body_inertia'))
    assert set(body_records(override._model)[1]) <= set(resident_binding(override._model).reads)
    randomized = scene(1, options=(randomize.Options(mass=(.8, 1.2)),))[1]
    segment, fields = body_records(randomized._model)
    assert segment == 'randomize_com_entry' and len(fields) == 3
    for name in fields:
        assert getattr(randomized._data, name).shape[:2] == (1, randomized._model.nbody)
