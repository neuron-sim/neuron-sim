"""USD joint drives and collision groups in ns.usd.compile, against independently authored MJCF trajectories.

The drives are read by ``usd_joint_drives`` and become actuators; the collision groups are resolved by
``usd_collision_groups`` and become body-pair contact excludes.
"""

import math

import numpy as np
import pytest

from neuron_sim.io.usd.usd_step_extension import compile_usd, load_usd
from tests.io.usd.test_usd_step_extension_behaviour import APIS, BASE, DEVICES, HEADER, SCENE, XML, _trajectory

SLIDE = '''def PhysicsPrismaticJoint "Slide" (prepend apiSchemas = ["PhysicsDriveAPI:linear"]) {{
    rel physics:body1 = </Ball> token physics:axis = "Z"
    float drive:linear:physics:stiffness = 400 float drive:linear:physics:damping = 20
    float drive:linear:physics:targetPosition = 10 float drive:linear:physics:maxForce = {limit}
    uniform token drive:linear:physics:type = "force" }}'''
HINGE = '''def PhysicsRevoluteJoint "Hinge" (prepend apiSchemas = ["PhysicsDriveAPI:angular"]) {
    rel physics:body1 = </Ball> token physics:axis = "X"
    float drive:angular:physics:stiffness = 1000 float drive:angular:physics:damping = 50
    float drive:angular:physics:targetPosition = 30 float drive:angular:physics:targetVelocity = -90 }'''
# The stage is in centimetres (the USD default) and kilograms: a linear gain stays N/m, a force is 1/100 N per unit,
# an angular gain per degree is (1/100)^2 N m per degree, so 180/pi (1/100)^2 N m per radian.
ANGULAR = 180 / math.pi * 1e-4


def _actuated(joint, actuator):
    xml = XML.format(joint)
    return xml.replace('</mujoco>', f'<actuator>{actuator}</actuator></mujoco>')


@DEVICES
@pytest.mark.parametrize('limit,clamped', [(3000, True), ('inf', False)], ids=['force_limited', 'unlimited'])
def test_linear_drive_is_an_affine_actuator(device, limit, clamped):
    source = BASE + SLIDE.format(limit=limit)
    model = compile_usd(source)
    assert model.nu == 1 and model.actuator_trntype[0] == 0
    np.testing.assert_array_equal(model.actuator_gainprm[0, :3], [400, 0, 0])
    np.testing.assert_array_equal(model.actuator_biasprm[0, :3], [400 * .1, -400, -20])
    assert bool(model.actuator_forcelimited[0]) == clamped
    if clamped:
        np.testing.assert_array_equal(model.actuator_forcerange[0], [-30, 30])
    force = ' forcelimited="true" forcerange="-30 30"' if clamped else ''
    actuator = f'<general joint="s" gainprm="400" biastype="affine" biasprm="40 -400 -20"{force}/>'
    _trajectory(source, _actuated('<joint name="s" type="slide"/>', actuator), 7, device, np.float32)


@DEVICES
def test_angular_drive_converts_degrees(device):
    source = BASE + HINGE
    model = compile_usd(source)
    kp, kd = 1000 * ANGULAR, 50 * ANGULAR
    bias = kp * math.pi / 6 + kd * -math.pi / 2
    np.testing.assert_allclose(model.actuator_gainprm[0, :3], [kp, 0, 0], rtol=1e-12)
    np.testing.assert_allclose(model.actuator_biasprm[0, :3], [bias, -kp, -kd], rtol=1e-12)
    assert not model.actuator_forcelimited[0]
    actuator = f'<general joint="h" gainprm="{kp!r}" biastype="affine" biasprm="{bias!r} {-kp!r} {-kd!r}"/>'
    _trajectory(source, _actuated('<joint name="h" axis="1 0 0"/>', actuator), 7, device, np.float32)


def test_drive_control_moves_the_position_target_and_velocity_only_drives_take_damping_gain():
    sim = load_usd(BASE + SLIDE.format(limit='inf'), nenv=2)
    # with ctrl the target is .1 + ctrl metres: equal and opposite ctrl around the target give opposite forces
    sim.write(qpos=np.array([[.1], [.1]], np.float32), ctrl=np.array([[.05], [-.05]], np.float32))
    sim.forward()
    force = sim.read('qfrc_actuator')['qfrc_actuator'][:, 0]
    np.testing.assert_allclose(force, [20, -20], rtol=1e-5)
    velocity = BASE + SLIDE.format(limit='inf').replace('stiffness = 400', 'stiffness = 0')
    model = compile_usd(velocity)
    np.testing.assert_array_equal(model.actuator_gainprm[0, :3], [20, 0, 0])
    np.testing.assert_array_equal(model.actuator_biasprm[0, :3], [0, 0, -20])


def test_drive_scales_with_kilograms_per_unit():
    source = BASE.replace('upAxis', 'kilogramsPerUnit=2 upAxis') + SLIDE.format(limit=3000)
    model = compile_usd(source)
    np.testing.assert_array_equal(model.actuator_gainprm[0, :3], [800, 0, 0])
    np.testing.assert_array_equal(model.actuator_forcerange[0], [-60, 60])


def test_generic_joint_drive_and_drives_without_gains():
    generic = BASE + '''def PhysicsJoint "Six" (prepend apiSchemas = ["PhysicsDriveAPI:rotY", "PhysicsDriveAPI:transX"]) {
        rel physics:body1 = </Ball>
        float drive:rotY:physics:stiffness = 10 float drive:transX:physics:damping = 3 }'''
    model = compile_usd(generic)
    names = [model.actuator(index).name for index in range(model.nu)]
    assert names == ['/Six:transX:drive', '/Six:rotY:drive']
    np.testing.assert_array_equal(model.actuator_trnid[:, 0], [model.joint('/Six:transX').id, model.joint('/Six:rotY').id])
    silent = BASE + SLIDE.format(limit=3000).replace('stiffness = 400', 'stiffness = 0').replace('damping = 20',
                                                                                            'damping = 0')
    assert compile_usd(silent).nu == 0


@pytest.mark.parametrize('source,error', [
    (BASE + SLIDE.format(limit=3000).replace('"force"', '"acceleration"'), NotImplementedError),
    (BASE + SLIDE.format(limit=3000).replace('PhysicsDriveAPI:linear', 'PhysicsDriveAPI:angular'), ValueError),
    (BASE + SLIDE.format(limit=3000).replace('maxForce = 3000', 'maxForce = -1'), ValueError),
    (BASE + 'def PhysicsFixedJoint "Fix" (prepend apiSchemas = ["PhysicsDriveAPI:linear"]) {rel physics:body1=</Ball>}',
     ValueError),
    (BASE + '''def PhysicsJoint "Six" (prepend apiSchemas = ["PhysicsLimitAPI:transX", "PhysicsDriveAPI:transX"]) {
        rel physics:body1 = </Ball> float limit:transX:physics:low = 1 float limit:transX:physics:high = 0
        float drive:transX:physics:stiffness = 10 }''', ValueError),
    (BASE + SLIDE.format(limit=3000).replace('physics:damping', 'physics:unknown'), ValueError),
], ids=['acceleration', 'wrong_instance', 'negative_force', 'fixed', 'locked_axis', 'unknown_attribute'])
def test_drive_refusals(source, error):
    with pytest.raises(error):
        compile_usd(source)


OTHER = f'''def Sphere "Other" {APIS} {{ double radius = 25 float physics:mass = 1
    double3 xformOp:translate = (0,0,30) uniform token[] xformOpOrder = ["xformOp:translate"] }}'''
GROUP = '''def PhysicsCollisionGroup "{name}" (prepend apiSchemas = ["CollectionAPI:colliders"]) {{
    rel collection:colliders:includes = [{members}]
    prepend rel physics:filteredGroups = [{filtered}] }}'''
OPTIONS_XML = XML[:XML.index('<worldbody>')]
PAIR = OPTIONS_XML + '''<worldbody><body name="/Ball"><freejoint/><geom type="sphere" size=".25" mass="2"/></body>
    <body name="/Other" pos="0 0 .3"><freejoint/><geom type="sphere" size=".25" mass="1"/></body>
    </worldbody>{contact}</mujoco>'''


def _groups(*groups):
    return ''.join(GROUP.format(name=name, members=members, filtered=filtered) for name, members, filtered in groups)


@DEVICES
@pytest.mark.parametrize('groups', [
    (('Both', '</Ball>, </Other>', '</Both>'),),
    (('Low', '</Ball>', '</High>'), ('High', '</Other>', '')),
], ids=['self_filtered', 'one_direction'])
def test_collision_groups_become_body_excludes(device, groups):
    source = BASE + OTHER + _groups(*groups)
    model = compile_usd(source)
    assert model.nexclude == 1
    exclude = '<contact><exclude body1="/Ball" body2="/Other"/></contact>'
    _trajectory(source, PAIR.format(contact=exclude), 7, device, np.float32)


@DEVICES
def test_unfiltered_groups_keep_contacts(device):
    source = BASE + OTHER + _groups(('Low', '</Ball>', ''), ('High', '</Other>', '</High>'))
    assert compile_usd(source).nexclude == 0
    _trajectory(source, PAIR.format(contact=''), 7, device, np.float32)


def test_collision_groups_with_the_world_sublayers_and_partial_filters(tmp_path):
    ground = '''def Cube "Ground" (prepend apiSchemas = ["PhysicsCollisionAPI"]) { double size = 100
        double3 xformOp:translate = (0,0,-80) uniform token[] xformOpOrder = ["xformOp:translate"] }'''
    model = compile_usd(BASE + ground + _groups(('Floor', '</Ground>', '</Balls>'), ('Balls', '</Ball>', '')))
    assert model.nexclude == 1 and model.exclude_signature[0] == model.body('/Ball').id
    layer = tmp_path / 'groups.usda'
    layer.write_text(HEADER + _groups(('Both', '</Ball>, </Other>', '</Both>')))
    root = tmp_path / 'root.usda'
    root.write_text(HEADER + '(subLayers=[@groups.usda@] upAxis="Z")' + SCENE + f'def Sphere "Ball" {APIS} '
                    '{ double radius = 25 float physics:mass = 2 }' + OTHER)
    assert compile_usd(root).nexclude == 1
    second = '''def Cube "Extra" (prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMassAPI"]) {
        double size = 10 float physics:mass = .5 }'''
    partial = BASE.replace('float physics:mass = 2 }', f'float physics:mass = 2 {second} }}') + OTHER
    with pytest.raises(NotImplementedError, match='whole bodies'):
        compile_usd(partial + _groups(('Both', '</Ball/Extra>, </Other>', '</Both>')))
    whole = compile_usd(partial + _groups(('Both', '</Ball>, </Other>', '</Both>')))
    assert whole.nexclude == 1


@pytest.mark.parametrize('opinion,expected', [('prepend rel', 2), ('rel', 1)], ids=['prepend_composes', 'explicit'])
def test_a_stronger_layer_prepends_filtered_groups_over_a_sublayer(tmp_path, opinion, expected):
    # the sublayer filters A against B; the root adds C to A's filtered groups with a prepend list op, which keeps B,
    # while an explicit list in the root replaces the sublayer's
    groups = _groups(('A', '</Ball>', '</B>'), ('B', '</Other>', ''), ('C', '</Third>', ''))
    (tmp_path / 'groups.usda').write_text(HEADER + groups.replace('prepend rel', 'rel'))
    third = OTHER.replace('"Other"', '"Third"').replace('(0,0,30)', '(0,30,0)')
    root = tmp_path / 'root.usda'
    root.write_text(HEADER + '(subLayers=[@groups.usda@] upAxis="Z")' + SCENE + f'def Sphere "Ball" {APIS} '
                    '{ double radius = 25 float physics:mass = 2 }' + OTHER + third
                    + f'over "A" {{ {opinion} physics:filteredGroups = [</C>] }}')
    model = compile_usd(root)
    assert model.nexclude == expected
    pairs = {tuple(sorted((model.body(int(item & 0xFFFF)).name, model.body(int(item >> 16)).name)))
             for item in model.exclude_signature}
    assert ('/Ball', '/Third') in pairs and (('/Ball', '/Other') in pairs) == (expected == 2)


@pytest.mark.parametrize('source,error', [
    (BASE + OTHER + _groups(('Both', '</Missing>', '</Both>')), ValueError),
    (BASE + OTHER + _groups(('Both', '</Ball>', '</Nowhere>')), ValueError),
    (BASE + OTHER + _groups(('Both', '</Ball>', '</Both>')).replace(
        'prepend rel physics:filteredGroups', 'bool physics:invertFilteredGroups = 1 prepend rel physics:filteredGroups'),
     ValueError),
    (BASE + OTHER + _groups(('Both', '</Ball>', '</Both>')).replace('CollectionAPI:colliders', 'CollectionAPI:other'),
     NotImplementedError),
    (BASE + OTHER + _groups(('Both', '</Ball>', '</Both>')).replace(
        'rel collection:colliders:includes', 'uniform token collection:colliders:expansionRule = "bogus" '
        'rel collection:colliders:includes'), ValueError),
], ids=['dangling_member', 'unknown_group', 'invert', 'other_collection', 'expansion_rule'])
def test_collision_group_refusals(source, error):
    with pytest.raises(error):
        compile_usd(source)
