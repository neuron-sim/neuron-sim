"""Exercise the public USDA loader against independently authored MJCF trajectories."""

import json
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from tests.support import fixtures as testing
from neuron_sim.io.usd.usd_step_extension import compile_usd, load_usd
from tests.runtime.test_layout_constraint_cases import kernel_compare
from tests.constraint.core.test_efc_jac import compile_program

DEVICES = pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
HEADER = '#usda 1.0\n'
APIS = '(prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI", "PhysicsCollisionAPI"])'
BODY = f'def Sphere "Ball" {APIS} {{ double radius = 25 float physics:mass = 2 }}'
SCENE = '''def PhysicsScene "Physics" {
    vector3f physics:gravityDirection = (0,0,-2)
    float physics:gravityMagnitude = 800
    int physics:timeStepsPerSecond = 128
}'''
BASE = HEADER + '(upAxis="Z")' + SCENE + BODY
SLIDER = 'def PhysicsPrismaticJoint "Slide" { rel physics:body1 = </Ball> token physics:axis = "Z" }'
LOOSE = 'def PhysicsJoint "Loose" { rel physics:body1 = </Ball> }'
LIMITED = '''def PhysicsJoint "Guide" (prepend apiSchemas = [
    "PhysicsLimitAPI:rotY", "PhysicsLimitAPI:transX", "PhysicsLimitAPI:rotZ",
    "PhysicsLimitAPI:transZ", "PhysicsLimitAPI:rotX", "PhysicsLimitAPI:transY"]) {
    rel physics:body1 = </Ball>
    float limit:transY:physics:low = 1 float limit:transY:physics:high = 0
    float limit:rotZ:physics:high = -inf float limit:rotZ:physics:low = inf
    float limit:transX:physics:low = 2 float limit:transX:physics:high = -2
    float limit:rotX:physics:low = 1 float limit:rotX:physics:high = 0
    float limit:transZ:physics:low = 1 float limit:transZ:physics:high = 40
    float limit:rotY:physics:low = -60 float limit:rotY:physics:high = -2
}'''
OPTIONS = '''<option timestep="0.0078125" gravity="0 0 -8" solver="CG" iterations="10" ls_iterations="4">
    <flag island="disable"/></option>'''
XML = '<mujoco>' + OPTIONS + '''<worldbody><body>{}<geom type="sphere" size=".25" mass="2"/>
    </body></worldbody></mujoco>'''
SIX = '''<joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
    <joint axis="1 0 0"/><joint axis="0 1 0"/><joint axis="0 0 1"/>'''
GUIDE = '<joint type="slide" axis="0 0 1" range=".01 .4"/><joint axis="0 1 0" range="-60 -2"/>'
STATE = ('time', 'qpos', 'qvel')
FORWARD = ('xpos', 'xquat', 'xaxis', 'geom_xpos', 'qacc', 'qfrc_constraint')
RULES = json.loads((testing._TEST_ASSETS / 'tolerances.json').read_text())['segments']


def _compare(got, expected, segment, column, check=True):
    peak = 0.
    for key, value in expected.items():
        rule = RULES[segment]['*'][key]
        error = np.abs(got[key].astype(float) - value) / (np.abs(value) + rule['floor'])
        ratio = error.max(initial=0.) / rule[column]
        if check:
            assert ratio <= 1., (key, ratio)
        peak = max(peak, ratio)
    return peak


def _stack(states, keys):
    return {key: np.stack([getattr(state, key) for state in states]) for key in keys}


def _step(sim, device):
    if device == 'sim':
        with kernel_compare.SimWatch(Path(__file__).resolve().parents[3]) as watch:
            sim.step()
        assert watch.sim_calls > 0 and not watch.reference_hits
        assert all(row.ok for row in watch.verdict())
    else:
        sim.step()
    log = launcher.last_run()
    assert log['device'] == device and log['nstep'] == 1
    executed = {row['segment']: row['execution'] for row in log['steps']}
    for segment in ('kinematics', 'factor_m', 'acceleration', 'integrate_euler'):
        assert executed[segment] == ('simulator' if device == 'sim' else 'reference')


def _trajectory(source, xml, count, device, dtype, limited=False):
    sim = load_usd(source, count, device, dtype)
    ref = mujoco.MjModel.from_xml_string(xml)
    model = sim._model
    assert (model.nbody, model.ngeom, model.njnt, model.nv) == (ref.nbody, ref.ngeom, ref.njnt, ref.nv)
    for name in ('body_parentid', 'jnt_type', 'jnt_limited', 'geom_bodyid', 'geom_type'):
        np.testing.assert_array_equal(getattr(model, name), getattr(ref, name), err_msg=name)
    for name in ('body_pos', 'body_quat', 'body_mass', 'body_inertia', 'jnt_axis', 'jnt_range', 'geom_size'):
        np.testing.assert_allclose(getattr(model, name), getattr(ref, name), rtol=0, atol=16 * np.finfo(float).eps)
    assert model.opt.timestep == ref.opt.timestep
    np.testing.assert_array_equal(model.opt.gravity, ref.opt.gravity)
    states = [mujoco.MjData(ref) for _ in range(count)]
    initial = loader.put_data(ref, states, loader.put_model(ref), dtype)
    for key, actual in sim.read(*STATE).items():
        np.testing.assert_array_equal(actual, getattr(initial, key), strict=True)
    peak = independent = kernel = 0.
    for step in range(3):
        if step == 1:
            forces = np.arange(1, count * ref.nv + 1, dtype=dtype).reshape(count, -1) / 32
            sim.write(qfrc_applied=forces)
            for state, force in zip(states, forces, strict=True):
                state.qfrc_applied[:] = force
        entrance = sim.read(*STATE, 'qacc_warmstart', 'qfrc_applied')
        replay = [mujoco.MjData(ref) for _ in states]
        for index, data in enumerate(replay):
            for key, values in entrance.items():
                setattr(data, key, values[index])
        if device == 'sim':
            numpy_ref = launcher.run_plan(model, sim._data, device='reference', nstep=1)
        _step(sim, device)
        for data in states + replay:
            mujoco.mj_step(ref, data)
        got = sim.read(*STATE, *FORWARD, 'qacc_warmstart')
        if limited and step == 0:
            assert (got['qvel'][:, 0] > 0).all() and (got['qvel'][:, 1] < 0).all()
            assert np.all(got['qfrc_constraint'] != 0)
        np.testing.assert_array_equal(got['qacc_warmstart'], got['qacc'])
        for segment, keys in [('step', STATE), ('forward', FORWARD)]:
            expected = _stack(replay, keys)
            testing.assert_fields(got, expected, segment, dtype=dtype)
            column = np.dtype(dtype).name
            peak = max(peak, _compare(got, expected, segment, column))
            independent = max(independent, _compare(got, _stack(states, keys), segment, column, False))
            if device == 'sim':
                kernel = max(kernel, _compare(got, {key: getattr(numpy_ref, key) for key in keys}, segment, 'kernel'))
    assert np.any(got['qvel']) and np.any(got['qpos'] != ref.qpos0)
    sim.reset()
    np.testing.assert_array_equal(sim.read('qpos')['qpos'], initial.qpos)


@DEVICES
@pytest.mark.parametrize('joint,expected,count', [(LOOSE, SIX, 7), (LIMITED, GUIDE, 1),
                                                  (SLIDER, '<joint type="slide"/>', 129)],
                         ids=['unlimited', 'active_limits', 'slider'])
def test_physics(device, joint, expected, count):
    _trajectory(BASE + joint, XML.format(expected), count, device, np.float32, joint == LIMITED)


def _hierarchy(scale):
    return HEADER + f'''(metersPerUnit = {1 / scale} upAxis = "Z")
    def PhysicsScene "World" {{float physics:gravityMagnitude = {8 * scale} int physics:timeStepsPerSecond = 128}}
    def Xform "Root" {{
        double3 xformOp:translate = ({scale},0,{scale * 2})
        float xformOp:rotateZ = 90
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateZ"]
        def Xform "Mass" {APIS.replace(', "PhysicsCollisionAPI"', '')} {{
            float physics:mass = 2
            double3 xformOp:translate = ({scale / 2},0,0)
            uniform token[] xformOpOrder = ["xformOp:translate"]
            def Sphere "Shape" (apiSchemas=["PhysicsCollisionAPI"]) {{ double radius = {scale / 4} }}
        }}
    }}'''


@DEVICES
@pytest.mark.parametrize('scale', [1, 100])
def test_hierarchy_and_units(device, scale):
    xml = XML.format('<freejoint/>').replace('<body>', '<body pos="1 .5 2" quat="1 0 0 1">')
    _trajectory(_hierarchy(scale), xml, 7, device, np.float32)


def test_reference_double_precision():
    _trajectory(BASE + LIMITED, XML.format(GUIDE), 7, 'reference', np.float64, True)


@DEVICES
def test_metre_limits_and_frame_identity(device):
    source = BASE.replace('upAxis', 'metersPerUnit=1 upAxis').replace('radius = 25', 'radius = .25')
    source = source.replace('= 800', '= 8') + LIMITED.replace('transZ:physics:low = 1', 'transZ:physics:low = .01')
    source = source.replace('high = 40', 'high = .4')
    model = load_usd(source, device=device)._model
    names = [model.names[offset:].tobytes().split(b'\0', 1)[0] for offset in model.name_jntadr]
    assert names == [b'/Guide:transZ', b'/Guide:rotY']
    np.testing.assert_array_equal(model.jnt_range, [[.01, .4], [-np.pi / 3, -np.pi / 90]])
    np.testing.assert_array_equal(model.jnt_axis, [[0, 0, 1], [0, 1, 0]])


@DEVICES
def test_sim_fixed_only_steps(device):
    text = BASE + 'def PhysicsFixedJoint "Fix" {rel physics:body1=</Ball>}'
    assert compile_usd(text).nv == 0
    sim = load_usd(text, device=device)
    sim.step(2)
    assert np.isfinite(sim.read('xpos')['xpos']).all()


@DEVICES
def test_sublayer_and_tree(device, tmp_path):
    base = tmp_path / 'base.usda'
    base.write_text(HEADER + BODY + f'''def Cube "Link" {APIS} {{
        double size=50 float physics:density=.000016
        double3 xformOp:translate=(100,0,0) token[] xformOpOrder=["xformOp:translate"] }}
        def PhysicsRevoluteJoint "Joint" {{ rel physics:body0=</Ball> rel physics:body1=</Link>
        token physics:axis="Y" point3f physics:localPos0=(50,0,0) point3f physics:localPos1=(-50,0,0) }}''')
    root = tmp_path / 'root.usda'
    root.write_text(HEADER + '''(subLayers=[@base.usda@] upAxis="Z" metersPerUnit=.01)
        over "Ball" { float physics:mass=4 }''' + SCENE + SLIDER)
    xml = '<mujoco>' + OPTIONS + '''<worldbody><body><joint type="slide"/><geom size=".25" mass="4"/>
        <body pos="1 0 0"><joint axis="0 1 0" pos="-.5 0 0"/><geom type="box" size=".25 .25 .25" mass="2"/>
        </body></body></worldbody></mujoco>'''
    _trajectory(root, xml, 1, device, np.float32)


@DEVICES
def test_one_sided_and_equal(device):
    text = BASE + '''def PhysicsJoint "Guide" (apiSchemas=["PhysicsLimitAPI:rotX", "PhysicsLimitAPI:transY",
        "PhysicsLimitAPI:transZ"]) {rel physics:body1=</Ball> float limit:rotX:physics:high=90
        float limit:transY:physics:low=-4 float limit:transZ:physics:low=2 float limit:transZ:physics:high=2}'''
    model = compile_usd(text)
    np.testing.assert_array_equal(model.jnt_limited, [0, 1, 1, 1, 0, 0])
    np.testing.assert_array_equal(model.jnt_range[1:4], [[-.04, np.inf], [.02, .02], [-np.inf, np.pi / 2]])
    sim = load_usd(text, device=device)
    _step(sim, device)
    result = sim.read('efc_pos', 'qvel', 'efc_active')
    assert np.isfinite(result['efc_pos']).all() and np.isfinite(result['qvel']).all()
    assert result['efc_active'].sum() == 1 and result['qvel'][0, 2] > 0


@DEVICES
def test_default_y_up_and_compound_mass(device):
    source = HEADER + '''def Xform "Body" (apiSchemas=["PhysicsRigidBodyAPI", "PhysicsMassAPI"]) {
        float physics:density = .001 double3 xformOp:translate=(100,200,300) token[] xformOpOrder=["xformOp:translate"]
        def Cube "Left" { double size=10 }
        def Cube "Right" { double size=10 double3 xformOp:translate=(20,0,0)
            token[] xformOpOrder=["xformOp:translate"] }
    }'''
    sim = load_usd(source, device=device)
    expected = np.array([1, -3, 2, 2**-.5, 2**-.5, 0, 0], np.float32)
    np.testing.assert_array_equal(sim.read('qpos')['qpos'][0], expected)
    assert sim._model.body_mass[1] == 2
    np.testing.assert_array_equal(sim._model.body_ipos[1], [.1, 0, 0])
    _step(sim, device)
    assert sim.read('qvel')['qvel'][0, 2] < 0


@DEVICES
@pytest.mark.parametrize('source', [
    '', HEADER, HEADER + SCENE, BASE + 'def Unknown "Oops" {}', BASE + BODY,
    BASE.replace('upAxis', 'metersPerUnit=0 upAxis'), BASE.replace('800', '-1'),
    BASE + LOOSE.replace('/Ball', '/Missing'), BASE + LOOSE + SLIDER,
    BASE + LIMITED.replace('rotY', 'rotQ'), BASE + LIMITED.replace('"PhysicsLimitAPI:transX",', ''),
    BASE + LIMITED.replace('high = 40', 'high = nan'), BASE + SLIDER.replace('"Z" }', '"W" }'),
    BASE + LOOSE.replace('rel physics:body1', 'rel physics:body0=</Ball> rel physics:body1'),
    _hierarchy(1).replace('"xformOp:rotateZ"', '"xformOp:missing"'),
    BASE.replace('physics:mass = 2', 'physics:mass = -2'), BASE.replace('physics:mass', 'physics:unknown'),
    BASE + SLIDER.replace('token physics:axis', 'point3f physics:localPos0=(1,2,3) token physics:axis'),
    BASE + LIMITED.replace('high = 40', 'high = 1.000000001'),
    BASE + SLIDER.replace('token physics:axis = "Z"', 'float physics:axis = 2'),
], ids=['header', 'empty', 'no_body', 'unknown', 'duplicate', 'unit', 'gravity', 'dangling', 'two_parents',
        'axis', 'unapplied', 'nan', 'slider_axis', 'cycle', 'order', 'mass', 'property', 'anchor', 'collapse', 'type'])
def test_reject(device, source):
    with pytest.raises((ValueError, NotImplementedError)):
        load_usd(source, device=device)


IDENTITY = '((1,0,0,0), (0,1,0,0), (0,0,1,0), (0,0,0,1))'


@pytest.mark.parametrize('source', [
    BASE.replace('double radius = 25', 'double3 xformOp:translate.timeSamples = {0: (0,0,0)} double radius = 25'),
    BASE.replace('double radius = 25', 'double radius.connect = </Other> double radius = 25'),
    BASE.replace('double radius = 25', f'matrix4d xformOp:transform = {IDENTITY} '
                 'uniform token[] xformOpOrder = ["xformOp:transform"] double radius = 25'),
    BASE.replace('double radius = 25', 'double xformOp:translateX = 1 '
                 'uniform token[] xformOpOrder = ["xformOp:translateX"] double radius = 25'),
    BASE.replace('double radius = 25', 'float xformOp:scaleZ = 2 '
                 'uniform token[] xformOpOrder = ["xformOp:scaleZ"] double radius = 25'),
    BASE + 'def Camera "Eye" { float focalLength = 50 }',
    BASE + 'def DistantLight "Sun" { float inputs:intensity = 1 }',
    BASE + 'def Material "Paint" { }',
    BASE + 'def Mesh "Panel" (prepend apiSchemas = ["PhysicsCollisionAPI"]) { int[] faceVertexCounts = [3] }',
], ids=['time_samples', 'connection', 'matrix', 'translate_x', 'scale_z', 'camera', 'light', 'material',
        'mesh_collider'])
def test_reject_unread_feature(source):
    """A USD feature the reader does not read is refused as unsupported, never as a malformed stage."""
    import neuron_sim.usd as usd
    from neuron_sim.errors import UnsupportedModelError
    with pytest.raises(NotImplementedError) as info:
        load_usd(source)
    assert not isinstance(info.value, ValueError)
    with pytest.raises(UnsupportedModelError):
        usd.compile(source)
    with pytest.raises(UnsupportedModelError):
        usd.load(source)


def test_plain_mesh_is_skipped():
    mesh = 'def Mesh "Panel" { point3f[] points = [(0,0,2), (1,0,2), (0,1,2)] int[] faceVertexCounts = [3] }'
    model, expected = compile_usd(BASE + mesh), compile_usd(BASE)
    assert (model.nbody, model.njnt, model.ngeom) == (expected.nbody, expected.njnt, expected.ngeom)


@pytest.mark.parametrize('kind', ['Mesh', 'TetMesh', 'Points', 'BasisCurves'])
@pytest.mark.parametrize('nested, path', [
    (f'def Cube "Box" {APIS} {{ double size = 10 float physics:mass = 1 }}', '/Panel/Box'),
    ('def GeomSubset "Faces" { int[] indices = [0] def PhysicsRevoluteJoint "Hinge" '
     '{ rel physics:body1 = </Ball> token physics:axis = "Z" } }', '/Panel/Faces/Hinge'),
    ('def Xform "Frame" { }', '/Panel/Frame'),
    ('over "Ball" { }', '/Panel/Ball'),
], ids=['shape', 'joint_in_subset', 'xform', 'over'])
def test_rigid_prim_inside_skipped_prim_is_refused(kind, nested, path):
    """A prim the rigid scene reads, nested in a prim it skips, is refused with its path, never dropped."""
    import neuron_sim.usd as usd
    from neuron_sim.errors import UnsupportedModelError
    from neuron_sim.sim import Sim
    source = BASE + f'def {kind} "Panel" {{ point3f[] points = [(0,0,2), (1,0,2), (0,1,2)] {nested} }}'
    for call in (compile_usd, usd.compile, usd.load, Sim):
        with pytest.raises(UnsupportedModelError if call is not compile_usd else NotImplementedError,
                           match=f'{path}: an? ') as info:
            call(source)
        assert not isinstance(info.value, ValueError)


def test_other_prim_inside_skipped_mesh_stays_skipped():
    subset = 'def GeomSubset "Faces" (customData = {int group = 1}) { uniform token elementType = "face" int[] indices = [0] }'
    mesh = f'def Mesh "Panel" {{ point3f[] points = [(0,0,2), (1,0,2), (0,1,2)] {subset} }}'
    model, expected = compile_usd(BASE + mesh), compile_usd(BASE)
    assert (model.nbody, model.njnt, model.ngeom) == (expected.nbody, expected.njnt, expected.ngeom)


def test_dtype_follows_sim():
    from neuron_sim.errors import InvalidTypeError
    from neuron_sim.sim import Sim
    sim, reference = load_usd(BASE, dtype=None), Sim(BASE, dtype=None)
    assert sim.dtype == reference.dtype == np.dtype(np.float32)
    np.testing.assert_array_equal(sim._model.jnt_range, reference._model.jnt_range)
    for dtype in ('not-a-dtype', np.int32, np.float16):
        with pytest.raises(InvalidTypeError):
            load_usd(BASE, dtype=dtype)


@pytest.mark.simulator
@pytest.mark.compiled
def test_sim_compiled_euler(tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    sim = load_usd(BASE + SLIDER, 7, 'sim')
    sim.write(qvel=np.arange(7, dtype=np.float32)[:, None] / 8)
    simulate = _conv.Kernel.simulate_batch
    launches = []

    def capture(leaf, *args):
        if leaf.segment == 'integrate_euler':
            launches.append((leaf, tuple(arg.copy() for arg in args)))
        return simulate(leaf, *args)

    monkeypatch.setattr(_conv.Kernel, 'simulate_batch', capture)
    _step(sim, 'sim')
    (leaf, args), = launches
    values, _, counts = compile_program(leaf, args, tmp_path)
    assert 0 < leaf.sbuf_peak <= _conv.CAPACITY
    compiled = dict(zip(leaf.output_names, values, strict=True))
    velocity = np.zeros((128, 1, 1), np.float32)
    velocity[:7, 0, 0] = np.arange(7) / 8
    velocity -= 1 / 16
    expected = dict(qpos=velocity / 128, qvel=velocity, time=np.full((128, 1), 1 / 128, np.float32),
                    qacc_warmstart=np.full_like(velocity, -8))
    for name, target in expected.items():
        np.testing.assert_array_equal(compiled[name], target, strict=True)
        actual = sim.read(name)[name]
        np.testing.assert_array_equal(actual, target[:7].reshape(actual.shape), strict=True)
