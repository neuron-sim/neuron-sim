"""Scene.add_robot: prefixes and placement, fixed and free bases, PD actuators, files, text and URDF, the
file's world body and keyframes."""

# Written against the code as it is: neuron_sim/scene.py and neuron_sim/entity.py. Where the code differs
# from the design: a control mapping leaves the joints it does not list at the default kind ("position" when
# kp is given, else "velocity" when kv is given, else "force"); kp and kv are not used for "force" joints;
# joints or force_range without kp, kv or control is a SceneError; add_robot turns off the robot file's
# fusestatic so the entity's bodies stay in the model.

import shutil

import mujoco
import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim.errors import SceneError, UnknownNameError

TWO_LINK = """<mujoco model="twolink">
  <default><geom contype="0" conaffinity="0"/></default>
  <worldbody>
    <body name="base" pos="0 0 0.5">
      <geom type="box" size="0.05 0.05 0.05" mass="1"/>
      <body name="upper">
        <joint name="shoulder" axis="0 1 0" damping="0.1" armature="0.01"/>
        <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.02" mass="0.5"/>
        <body name="lower" pos="0.3 0 0">
          <joint name="elbow" axis="0 1 0" damping="0.1" armature="0.01"/>
          <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.02" mass="0.5"/>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="shoulder_motor" joint="shoulder" gear="10"/>
  </actuator>
</mujoco>"""

WITH_KEYFRAME = TWO_LINK.replace(
    "</actuator>", "</actuator>\n  <keyframe><key name='bent' qpos='0.5 -0.5'/></keyframe>")

# The base collides with the arm (a fixed base is part of the world body, which the parent filter does not
# cover), so it is a sphere: a cylinder against a box has no contact routine (docs/known-limits.md).
URDF = """<?xml version="1.0"?>
<robot name="bot">
  <link name="base">
    <inertial><origin xyz="0 0 0"/><mass value="1"/>
      <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/></inertial>
    <collision><geometry><sphere radius="0.05"/></geometry></collision>
  </link>
  <link name="arm">
    <inertial><origin xyz="0 0 0.15"/><mass value="0.5"/>
      <inertia ixx="0.004" ixy="0" ixz="0" iyy="0.004" iyz="0" izz="0.0001"/></inertial>
    <collision><origin xyz="0 0 0.15"/><geometry><cylinder radius="0.02" length="0.3"/></geometry></collision>
  </link>
  <joint name="hinge" type="revolute">
    <parent link="base"/><child link="arm"/>
    <origin xyz="0 0 0.05"/><axis xyz="0 1 0"/>
    <limit lower="-1" upper="1" effort="10" velocity="1"/>
  </joint>
</robot>
"""

MESH_ROBOT = """<mujoco model="gripper">
  <compiler meshdir="meshes"/>
  <asset><mesh name="tet" file="tet.stl" scale="0.4 0.4 0.4"/></asset>
  <worldbody>
    <body name="palm" pos="0 0 0.5">
      <freejoint/>
      <geom type="mesh" mesh="tet"/>
    </body>
  </worldbody>
</mujoco>"""


def two_link_file(tmp_path, text=TWO_LINK, name="twolink.xml"):
    path = tmp_path / name
    path.write_text(text)
    return path


def actuator(model, name):
    return model.actuator(name)


def humanoid_direct():
    return mujoco.MjModel.from_xml_path(str(ns.asset("humanoid")))


# ------------------------------------------------------------------------------------------------ humanoid

def test_humanoid_is_prefixed_and_placed():
    scene = ns.Scene()
    robot = scene.add_robot("humanoid", pos=(1, 2, 0))
    sim = scene.build()
    model, direct = sim.mjmodel, humanoid_direct()
    assert robot.name == "humanoid" and robot.prefix == "humanoid/"
    torso = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "humanoid/torso")
    assert torso > 0
    shift = np.array([1.0, 2.0, 0.0])
    np.testing.assert_allclose(model.body_pos[torso], direct.body("torso").pos + shift, atol=1e-12)
    np.testing.assert_allclose(model.qpos0[:3], direct.qpos0[:3] + shift, atol=1e-12)
    np.testing.assert_allclose(robot.get_pos()[0], direct.qpos0[:3] + shift, atol=1e-5)
    assert robot.base_link == "torso"
    assert robot.is_free
    assert sim.entity("humanoid") is robot


def test_humanoid_entity_knows_its_joints():
    scene = ns.Scene()
    robot = scene.add_robot("humanoid")
    scene.build()
    assert "abdomen_z" in robot.joints
    assert "humanoid/abdomen_z" in scene.sim.names("joint")
    assert robot.joint("abdomen_z").type == "hinge"
    assert robot.joint("humanoid/abdomen_z") == robot.joint("abdomen_z")
    assert robot.n_dofs == humanoid_direct().nv


def test_fixed_base_removes_the_free_joint():
    free_scene, fixed_scene = ns.Scene(), ns.Scene()
    free_scene.add_robot("humanoid")
    fixed = fixed_scene.add_robot("humanoid", fixed_base=True)
    free_model, fixed_model = free_scene.build().mjmodel, fixed_scene.build().mjmodel
    assert fixed_model.nq == free_model.nq - 7
    assert fixed_model.nv == free_model.nv - 6
    assert mujoco.mjtJoint.mjJNT_FREE not in fixed_model.jnt_type
    assert not fixed.is_free


def test_fixed_base_false_adds_a_free_joint(tmp_path):
    scene = ns.Scene()
    arm = scene.add_robot(two_link_file(tmp_path), fixed_base=False)
    model = scene.build().mjmodel
    assert model.nq == 9
    assert model.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE
    assert arm.is_free


def test_fixed_base_none_keeps_the_file(tmp_path):
    scene = ns.Scene()
    arm = scene.add_robot(two_link_file(tmp_path))
    assert scene.build().mjmodel.nq == 2
    assert not arm.is_free


def test_fixed_base_must_be_a_bool(tmp_path):
    with pytest.raises(SceneError, match="fixed_base"):
        ns.Scene().add_robot(two_link_file(tmp_path), fixed_base="yes")


# ------------------------------------------------------------------------------------------------ PD actuators

def test_kp_and_kv_make_position_actuators_on_every_hinge():
    scene = ns.Scene()
    robot = scene.add_robot("humanoid", kp=50.0, kv=5.0)
    sim = scene.build()
    model = sim.mjmodel
    hinges = int(np.sum(model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE))
    assert hinges == 21
    assert model.nu == hinges
    assert model.nactuator == hinges
    np.testing.assert_array_equal(model.actuator_gainprm[:, 0], 50.0)
    np.testing.assert_array_equal(model.actuator_biasprm[:, 1], -50.0)
    np.testing.assert_array_equal(model.actuator_biasprm[:, 2], -5.0)
    kinds = robot.control_kinds()
    hinge_names = [name for name in robot.joints if robot.joint(name).type == "hinge"]
    assert len(hinge_names) == hinges
    assert {kinds[name] for name in hinge_names} == {("position",)}
    assert robot.dof_names[0].startswith("root:")
    assert kinds[robot.dof_names[0]] == ()


def test_the_files_own_motors_are_gone():
    scene = ns.Scene()
    robot = scene.add_robot("humanoid", kp=50.0, kv=5.0)
    model = scene.build().mjmodel
    names = {model.actuator(i).name for i in range(model.nactuator)}
    hinge_names = {name for name in robot.joints if robot.joint(name).type == "hinge"}
    assert names == {f"humanoid/{name}" for name in hinge_names}
    assert np.all(model.actuator_biastype == mujoco.mjtBias.mjBIAS_AFFINE)
    assert np.all(model.actuator_dyntype == mujoco.mjtDyn.mjDYN_NONE)
    np.testing.assert_array_equal(model.actuator_gear[:, 0], 1.0)
    # the file's <motor ctrlrange="-1 1"> default does not limit the new targets
    np.testing.assert_array_equal(model.actuator_ctrllimited, 0)
    np.testing.assert_array_equal(model.actuator_forcelimited, 0)


def test_per_joint_kp_mapping(tmp_path):
    scene = ns.Scene()
    scene.add_robot(two_link_file(tmp_path), name="arm", kp={"shoulder": 30.0, "elbow": 10.0}, kv=1.0)
    model = scene.build().mjmodel
    assert actuator(model, "arm/shoulder").gainprm[0] == 30.0
    assert actuator(model, "arm/elbow").gainprm[0] == 10.0
    assert actuator(model, "arm/shoulder").biasprm[2] == -1.0


def test_per_joint_kp_sequence(tmp_path):
    scene = ns.Scene()
    scene.add_robot(two_link_file(tmp_path), name="arm", kp=[30.0, 10.0])
    model = scene.build().mjmodel
    assert actuator(model, "arm/shoulder").gainprm[0] == 30.0
    assert actuator(model, "arm/elbow").gainprm[0] == 10.0
    assert actuator(model, "arm/elbow").biasprm[2] == 0.0


@pytest.mark.parametrize("kwargs, match", [
    ({"control": "velocity"}, "kv"),
    ({"control": "velocity", "kp": 10.0}, "kv"),
    ({"control": "position", "kv": 1.0}, "kp"),
    ({"kp": 0.0}, "kp"),
    ({"kp": 10.0, "kv": -1.0}, "kv"),
    ({"kp": [1.0, 2.0, 3.0]}, "3 values"),
    ({"kp": {"wrist": 1.0}}, "wrist"),
    ({"kp": 10.0, "control": "torque"}, "torque"),
    ({"kp": 10.0, "joints": ["knee"]}, "knee"),
    ({"kp": 10.0, "force_range": (3.0, -3.0)}, "low <= high"),
    ({"joints": ["elbow"]}, "kp, kv or control"),
])
def test_bad_pd_arguments_raise_scene_error(tmp_path, kwargs, match):
    with pytest.raises(SceneError, match=match):
        ns.Scene().add_robot(two_link_file(tmp_path), **kwargs)


def test_a_rejected_robot_leaves_the_scene_unchanged(tmp_path):
    scene = ns.Scene()
    with pytest.raises(SceneError):
        scene.add_robot(two_link_file(tmp_path), control="velocity")
    arm = scene.add_robot(two_link_file(tmp_path), kv=2.0)
    assert arm.name == "twolink"
    assert scene.build().mjmodel.nu == 2


def test_force_range_sets_forcerange(tmp_path):
    scene = ns.Scene()
    scene.add_robot(two_link_file(tmp_path), name="arm", kp=20.0, force_range=(-3.0, 3.0))
    model = scene.build().mjmodel
    np.testing.assert_array_equal(model.actuator_forcerange, [[-3.0, 3.0], [-3.0, 3.0]])
    np.testing.assert_array_equal(model.actuator_forcelimited, [1, 1])
    np.testing.assert_array_equal(model.actuator_ctrllimited, [0, 0])


def test_force_range_per_joint_and_on_motors(tmp_path):
    scene = ns.Scene()
    scene.add_robot(two_link_file(tmp_path), name="arm", control="force", force_range={"elbow": (-2.0, 1.0)})
    model = scene.build().mjmodel
    elbow = actuator(model, "arm/elbow")
    np.testing.assert_array_equal(elbow.ctrlrange, [-2.0, 1.0])
    assert model.actuator_ctrllimited[elbow.id] == 1
    assert model.actuator_forcelimited[elbow.id] == 0
    assert model.actuator_ctrllimited[actuator(model, "arm/shoulder").id] == 0
    assert model.actuator_biastype[elbow.id] == mujoco.mjtBias.mjBIAS_NONE


def test_a_mixed_control_mapping(tmp_path):
    scene = ns.Scene()
    arm = scene.add_robot(two_link_file(tmp_path), name="arm", kp=20.0, kv=2.0,
                          control={"shoulder": "position", "elbow": "velocity"})
    model = scene.build().mjmodel
    kinds = arm.control_kinds()
    assert kinds["shoulder"] == ("position",)
    assert kinds["elbow"] == ("velocity",)
    assert actuator(model, "arm/elbow").gainprm[0] == 2.0
    assert actuator(model, "arm/elbow").biasprm[2] == -2.0
    assert actuator(model, "arm/shoulder").gainprm[0] == 20.0


def test_a_control_mapping_leaves_other_joints_at_the_default(tmp_path):
    scene = ns.Scene()
    arm = scene.add_robot(two_link_file(tmp_path), name="arm", kp=20.0, control={"elbow": "force"})
    scene.build()
    assert arm.control_kinds() == {"shoulder": ("position",), "elbow": ("force",)}


def test_joints_selects_the_controlled_joints(tmp_path):
    scene = ns.Scene()
    arm = scene.add_robot(two_link_file(tmp_path), name="arm", kp=20.0, joints=["elbow"])
    model = scene.build().mjmodel
    assert model.nu == 2                                   # the file's shoulder motor stays
    assert arm.control_kinds() == {"shoulder": ("force",), "elbow": ("position",)}
    assert actuator(model, "arm/shoulder_motor").gear[0] == 10.0


def test_position_control_converges(tmp_path):
    scene = ns.Scene(gravity=(0, 0, 0), integrator="implicitfast")
    arm = scene.add_robot(two_link_file(tmp_path), kp=50.0, kv=5.0)
    sim = scene.build(nenv=2)
    assert arm.name == "twolink"
    assert arm.dof_names == ("shoulder", "elbow")
    target = np.array([0.3, -0.2])
    arm.control_dofs_position(target)
    sim.step(2000)
    np.testing.assert_allclose(arm.get_dofs_position(), np.broadcast_to(target, (2, 2)), atol=1e-2)
    np.testing.assert_allclose(arm.get_dofs_velocity(), 0.0, atol=1e-2)


# ------------------------------------------------------------------------------------------------ files and names

def test_the_same_file_twice_gets_two_names(tmp_path):
    path = two_link_file(tmp_path)
    scene = ns.Scene()
    first = scene.add_robot(path, kp=10.0)
    second = scene.add_robot(path, pos=(1, 0, 0), kp=10.0)
    assert (first.name, second.name) == ("twolink", "twolink_1")
    assert (first.prefix, second.prefix) == ("twolink/", "twolink_1/")
    sim = scene.build()
    bodies = sim.names("body")
    assert "twolink/upper" in bodies and "twolink_1/upper" in bodies
    assert first.links == second.links == ("base", "upper", "lower")
    assert sim.mjmodel.nu == 4
    np.testing.assert_allclose(second.get_pos()[0] - first.get_pos()[0], (1, 0, 0), atol=1e-6)


def test_a_given_name_is_used(tmp_path):
    scene = ns.Scene()
    arm = scene.add_robot(two_link_file(tmp_path), name="left_arm")
    sim = scene.build()
    assert arm.name == "left_arm"
    assert "left_arm/upper" in sim.names("body")
    assert sim.entities() == ("left_arm",)


def test_a_small_urdf_loads(tmp_path):
    path = tmp_path / "bot.urdf"
    path.write_text(URDF)
    scene = ns.Scene()
    bot = scene.add_robot(path, kp=5.0)
    sim = scene.build()
    assert bot.name == "bot"
    assert bot.joints == ("hinge",)
    assert "bot/hinge" in sim.names("joint")
    assert sim.mjmodel.nu == 1
    assert bot.control_kinds() == {"hinge": ("position",)}


def test_meshes_are_found_relative_to_the_robot_file(tmp_path, monkeypatch):
    folder = tmp_path / "robot"
    (folder / "meshes").mkdir(parents=True)
    shutil.copy(ns.assets.model_path("convex/meshes/tetrahedron.stl"), folder / "meshes" / "tet.stl")
    path = folder / "gripper.xml"
    path.write_text(MESH_ROBOT)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    scene = ns.Scene()
    scene.add_plane()
    gripper = scene.add_robot(path)
    sim = scene.build()
    assert sim.mjmodel.nmesh == 1
    assert [name for name in sim.names("mesh") if name.endswith("tet")]
    assert gripper.is_free and gripper.base_link == "palm"
    sim.step(10)
    assert np.all(np.isfinite(sim.read("qpos")["qpos"]))


def test_mjcf_text_as_the_source():
    scene = ns.Scene()
    named = scene.add_robot(TWO_LINK)
    renamed = scene.add_robot(TWO_LINK, name="arm", pos=(0, 1, 0))
    sim = scene.build()
    assert named.name == "twolink"
    assert renamed.name == "arm"
    assert "arm/upper" in sim.names("body")
    assert sim.mjmodel.nq == 4


def test_a_shipped_name_and_an_asset_path_give_the_same_robot():
    by_name, by_path = ns.Scene(), ns.Scene()
    by_name.add_robot("humanoid")
    by_path.add_robot(ns.asset("humanoid"))
    first, second = by_name.build().mjmodel, by_path.build().mjmodel
    assert (first.nq, first.nbody, first.ngeom) == (second.nq, second.nbody, second.ngeom)


def test_a_missing_robot_file_raises(tmp_path):
    with pytest.raises(SceneError, match="no file"):
        ns.Scene().add_robot(tmp_path / "missing.xml")


def test_a_file_with_a_keyframe_keeps_it_on_the_entity(tmp_path):
    scene = ns.Scene()
    arm = scene.add_robot(two_link_file(tmp_path, WITH_KEYFRAME))
    sim = scene.build()
    assert sim.mjmodel.nkey == 0                       # the scene model has no keys: its state is another size
    np.testing.assert_array_equal(arm.get_qpos(), [[0.0, 0.0]])
    assert arm.keyframes == ("bent",)
    pose = arm.keyframe("bent")
    np.testing.assert_array_equal(pose["qpos"], [0.5, -0.5])
    np.testing.assert_array_equal(pose["qvel"], [0.0, 0.0])
    assert pose["qpos"].dtype == sim.dtype
    arm.set_qpos(pose["qpos"])
    np.testing.assert_allclose(arm.get_qpos(), [[0.5, -0.5]])


def test_keyframes_survive_pd_actuators_and_a_second_robot(tmp_path):
    scene = ns.Scene()
    scene.add_robot(TWO_LINK, name="plain")
    arm = scene.add_robot(two_link_file(tmp_path, WITH_KEYFRAME), name="arm", kp=10.0, pos=(0, 1, 0))
    scene.build()
    np.testing.assert_array_equal(arm.keyframe("bent")["qpos"], [0.5, -0.5])
    assert scene.entity("plain").keyframes == ()


# ------------------------------------------------------------------------------------------------ world body

WITH_FLOOR = """<mujoco model="onfloor">
  <worldbody>
    <light name="sun" pos="0 0 3"/>
    <geom name="floor" type="plane" size="5 5 0.1"/>
    <site name="marker" pos="1 0 0"/>
    <frame pos="0 0 0">
      <geom name="ramp" type="box" size="0.5 0.5 0.05" pos="2 0 0"/>
    </frame>
    <body name="ball" pos="0 0 0.5">
      <freejoint/>
      <geom name="ball_geom" size="0.1"/>
      <site name="tip" pos="0 0 0.1"/>
    </body>
  </worldbody>
  <contact>
    <pair geom1="floor" geom2="ball_geom" friction="0.5 0.5 0.005 0.0001 0.0001"/>
  </contact>
</mujoco>"""


def test_the_world_body_comes_along_by_default_and_moves_with_pos():
    scene = ns.Scene()
    scene.add_robot(WITH_FLOOR, name="bot", pos=(0, 0, 1))
    sim = scene.build()
    model = sim.mjmodel
    assert {"bot/floor", "bot/ramp", "bot/ball_geom"} <= set(sim.names("geom"))
    assert "bot/sun" in sim.names("light")
    assert "bot/marker" in sim.names("site")
    assert model.npair == 1
    np.testing.assert_allclose(model.geom("bot/floor").pos, [0.0, 0.0, 1.0], atol=1e-12)


def test_world_false_leaves_the_files_floor_light_and_pairs_out():
    scene = ns.Scene()
    scene.add_plane()
    ball = scene.add_robot(WITH_FLOOR, name="bot", pos=(0, 0, 1), world=False)
    sim = scene.build()
    model = sim.mjmodel
    geoms = set(sim.names("geom"))
    assert "bot/floor" not in geoms and "bot/ramp" not in geoms
    assert "bot/ball_geom" in geoms and "ground" in geoms
    assert "bot/sun" not in sim.names("light")
    assert "bot/marker" not in sim.names("site") and "bot/tip" in sim.names("site")
    assert model.npair == 0                            # the pair named the floor
    assert ball.is_free and ball.sites == ("tip",)
    sim.step(200)
    assert np.all(np.isfinite(ball.get_pos()))


WORLD_SITE_USERS = """<mujoco model="anchored">
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1"/>
    <site name="laser" pos="0 0 2" zaxis="0 0 -1"/>
    <site name="anchor" pos="0 0 2"/>
    <site name="marker" pos="1 0 0"/>
    <body name="ball" pos="0 0 0.5">
      <freejoint/>
      <geom name="ball_geom" size="0.1"/>
      <site name="tip" pos="0 0 0.1"/>
    </body>
  </worldbody>
  <tendon>
    <spatial name="rope">
      <site site="anchor"/>
      <site site="tip"/>
    </spatial>
  </tendon>
  <sensor>
    <rangefinder name="range" site="laser"/>
  </sensor>
</mujoco>"""

WORLD_GEOM_USER = WORLD_SITE_USERS.replace(
    '<rangefinder name="range" site="laser"/>',
    '<rangefinder name="range" site="laser"/>\n    <distance name="gap" geom1="floor" geom2="ball_geom"/>')


def test_world_false_keeps_the_world_sites_other_elements_use():
    scene = ns.Scene()
    scene.add_plane()
    ball = scene.add_robot(WORLD_SITE_USERS, name="bot", world=False)
    sim = scene.build()
    sites = set(sim.names("site"))
    assert {"bot/laser", "bot/anchor", "bot/tip"} <= sites    # the rangefinder and the tendon use them
    assert "bot/marker" not in sites                          # nothing uses it
    assert "bot/floor" not in sim.names("geom")
    assert ball.sites == ("tip",)


def test_world_false_refuses_a_world_geom_other_elements_use():
    scene = ns.Scene()
    with pytest.raises(SceneError, match="world=False") as caught:
        scene.add_robot(WORLD_GEOM_USER, name="bot", world=False)
    assert "geom 'floor' is used by sensor 'gap'" in str(caught.value)
    scene.add_robot(WORLD_GEOM_USER, name="bot")              # the name was not taken; world=True keeps it


def test_world_false_on_the_shipped_quadruped_keeps_its_sensor_site():
    scene = ns.Scene()
    scene.add_plane()
    scene.add_robot(ns.asset("quadruped"), name="dog", world=False)
    sim = scene.build()
    assert "dog/origin" in sim.names("site")                  # the gyro, accelerometer and framequat site
    assert "dog/hfield_floor" not in sim.names("geom")


def test_world_must_be_a_bool():
    with pytest.raises(SceneError, match="world"):
        ns.Scene().add_robot(WITH_FLOOR, world="no")


# ----------------------------------------------------------------------------------------- keyframes of free bodies

FREE_WITH_KEYS = """<mujoco model="hopper">
  <worldbody>
    <body name="torso" pos="0 0 1">
      <freejoint name="root"/>
      <geom type="box" size="0.1 0.1 0.1" mass="1"/>
      <body name="leg">
        <joint name="knee" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.3" size="0.02" mass="0.2"/>
      </body>
    </body>
  </worldbody>
  <keyframe>
    <key name="standing" qpos="0.1 0.2 0.7 1 0 0 0 0.3" qvel="1 0 0 0 0 0.5 0.2"/>
    <key qpos="0 0 1 0.7071067811865476 0 0 0.7071067811865476 -0.3"/>
  </keyframe>
</mujoco>"""


def test_a_free_base_keyframe_is_moved_by_pos_and_quat():
    quarter = (np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4))          # 90 degrees about z
    scene = ns.Scene()
    hopper = scene.add_robot(FREE_WITH_KEYS, name="hopper", pos=(1, 2, 0), quat=quarter)
    sim = scene.build(dtype=np.float64)
    assert hopper.keyframes == ("standing", "key1")
    standing = hopper.keyframe("standing")
    # position: pos + R p with R a quarter turn about z, so (x, y) -> (-y, x)
    np.testing.assert_allclose(standing["qpos"][:3], [1 - 0.2, 2 + 0.1, 0.7], atol=1e-12)
    np.testing.assert_allclose(standing["qpos"][3:7], quarter, atol=1e-12)
    np.testing.assert_allclose(standing["qpos"][7], 0.3)
    # linear velocity rotated, angular velocity (body frame) kept, the knee as written
    np.testing.assert_allclose(standing["qvel"], [0, 1, 0, 0, 0, 0.5, 0.2], atol=1e-12)
    turned = hopper.keyframe("key1")
    half = np.array([0.0, 0.0, 0.0, 1.0])                               # two quarter turns about z
    np.testing.assert_allclose(np.abs(turned["qpos"][3:7]), half, atol=1e-12)
    np.testing.assert_array_equal(turned["qvel"], np.zeros(7))
    hopper.set_qpos(standing["qpos"])
    sim.forward()
    np.testing.assert_allclose(hopper.get_pos()[0], [0.8, 2.1, 0.7], atol=1e-12)


def test_fixed_base_keeps_the_joint_values_and_drops_the_free_joint():
    scene = ns.Scene()
    hopper = scene.add_robot(FREE_WITH_KEYS, name="hopper", fixed_base=True)
    scene.build()
    np.testing.assert_allclose(hopper.keyframe("standing")["qpos"], [0.3])
    np.testing.assert_allclose(hopper.keyframe("standing")["qvel"], [0.2])


def test_a_free_joint_added_by_fixed_base_false_takes_its_start_value(tmp_path):
    scene = ns.Scene()
    arm = scene.add_robot(two_link_file(tmp_path, WITH_KEYFRAME), name="arm", fixed_base=False, pos=(0, 0, 1))
    sim = scene.build()
    pose = arm.keyframe("bent")
    assert arm.joint(arm.joints[0]).type == "free" and arm.joint(arm.joints[0]).qpos == tuple(range(7))
    np.testing.assert_allclose(pose["qpos"][:7], sim.mjmodel.qpos0[:7], atol=1e-6)
    np.testing.assert_array_equal(pose["qpos"][7:], [0.5, -0.5])
    np.testing.assert_array_equal(pose["qvel"], np.zeros(8))


def test_an_unknown_keyframe_lists_the_names(tmp_path):
    scene = ns.Scene()
    arm = scene.add_robot(two_link_file(tmp_path, WITH_KEYFRAME))
    scene.build()
    with pytest.raises(UnknownNameError, match="bent"):
        arm.keyframe("crouch")


# ------------------------------------------------------------------------------ sensors of replaced actuators

TWO_MOTORS_ONE_JOINT = TWO_LINK.replace(
    '<motor name="shoulder_motor" joint="shoulder" gear="10"/>',
    '<motor name="shoulder_motor" joint="shoulder" gear="10"/>\n'
    '    <motor name="shoulder_boost" joint="shoulder" gear="5"/>').replace(
    "</actuator>", '</actuator>\n  <sensor><actuatorfrc name="shoulder_force" actuator="shoulder_boost"/></sensor>')


def test_pd_actuators_take_over_the_sensors_of_the_actuators_they_replace():
    scene = ns.Scene()
    scene.add_robot("sensor", kp=10.0)                     # motor0 on hinge0 and motor1 on hinge1 are replaced
    model = scene.build().mjmodel
    for sensor, joint in (("actuatorfrc0", "hinge0"), ("actuatorpos0", "hinge0"), ("actuatorvel0", "hinge0"),
                          ("actuatorfrc1", "hinge1"), ("actuatorpos1", "hinge1"), ("actuatorvel1", "hinge1")):
        index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, f"sensor/{sensor}")
        assert index >= 0
        assert model.sensor_objtype[index] == mujoco.mjtObj.mjOBJ_ACTUATOR
        assert model.sensor_objid[index] == actuator(model, f"sensor/{joint}").id


def test_a_sensor_on_one_of_several_replaced_actuators_raises():
    with pytest.raises(SceneError, match="sensor 'shoulder_force'") as caught:
        ns.Scene().add_robot(TWO_MOTORS_ONE_JOINT, kp=10.0)
    assert "shoulder_boost" in str(caught.value) and "shoulder_motor" in str(caught.value)
    scene = ns.Scene()
    scene.add_robot(TWO_MOTORS_ONE_JOINT, kp=10.0, joints=["elbow"])   # the shoulder motors stay
    assert scene.build().mjmodel.nu == 3


def test_a_scene_file_source_writes_absolute_mesh_paths(tmp_path, monkeypatch):
    folder = tmp_path / "robot"
    (folder / "meshes").mkdir(parents=True)
    shutil.copy(ns.assets.model_path("convex/meshes/tetrahedron.stl"), folder / "meshes" / "tet.stl")
    path = folder / "gripper.xml"
    path.write_text(MESH_ROBOT)
    text = ns.Scene(path).to_xml()
    tet = str((folder / "meshes" / "tet.stl").resolve())
    assert tet in text
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "copy.xml").write_text(text)
    monkeypatch.chdir(elsewhere)
    assert mujoco.MjModel.from_xml_path(str(elsewhere / "copy.xml")).nmesh == 1


# ------------------------------------------------------------------------------------------------ velocity gains

# A position servo's kv (and a velocity servo) is a force -kv * qdot. MuJoCo's Euler step integrates it
# explicitly, which diverges when kv * dt is more than about twice the joint's inertia: the quick start's hand
# (finger inertia about 2e-4) with kv=5 and dt=0.002 reached NaN at step 8 on cpu, and MuJoCo itself only
# looked stable because mj_step resets the state when qacc blows up. An empty scene therefore builds with
# implicitfast once add_robot gives velocity gains, unless something chose the integrator.

STEP_FIELDS = ("qpos", "qvel", "act", "ctrl", "time", "qacc_warmstart")

# Two light links like the hand's fingers: inertia about the joints near 2e-4 (mostly armature), no contact.
LIGHT_FINGER = """<mujoco model="finger">
  <default><geom contype="0" conaffinity="0"/><joint axis="0 1 0" armature="0.0002"/></default>
  <worldbody>
    <body name="knuckle" pos="0 0 0.3">
      <geom type="box" size="0.02 0.02 0.02" mass="0.1"/>
      <body name="proximal">
        <joint name="j1"/>
        <geom type="capsule" fromto="0 0 0 0.04 0 0" size="0.008" mass="0.02"/>
        <body name="distal" pos="0.04 0 0">
          <joint name="j2"/>
          <geom type="capsule" fromto="0 0 0 0.03 0 0" size="0.007" mass="0.015"/>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>"""


def quick_start_hand(device="cpu", nenv=2):
    """The quick start's scene (docs/quickstart.md): the shipped hand with kp=50, kv=5, raised 0.15 m above the
    scene's ground plane, without the file's own floor and lights."""
    scene = ns.Scene()
    scene.add_plane()
    arm = scene.add_robot(ns.asset("arm"), name="arm", pos=(0.0, 0.0, 0.15), world=False, kp=50.0, kv=5.0)
    return arm, scene.build(nenv=nenv, device=device)


def contact_count(model, state):
    """MuJoCo's contact count (``ncon``) in ``state``, a MjData of ``model``, after mj_forward."""
    data = mujoco.MjData(model)
    data.qpos[:], data.qvel[:] = state.qpos, state.qvel
    mujoco.mj_forward(model, data)
    return int(data.ncon)


def ground_contacts(model, data):
    """The contacts of ``data`` between the scene's ground and a geom of the hand (not the loose ball)."""
    ground = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ground")
    ball = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "arm/object")
    return sum(1 for contact in data.contact[:data.ncon]
               if ground in (contact.geom1, contact.geom2)
               and ball not in (model.geom_bodyid[contact.geom1], model.geom_bodyid[contact.geom2]))


def step_against_mujoco(sim, arm, targets, steps):
    """Step ``sim`` with ``targets`` (one row per environment); each step is checked against mj_step from
    the same state with the reference "step" tolerances. Returns the largest |qvel| seen."""
    from tests.support import fixtures as testing

    model = sim.mjmodel
    data = mujoco.MjData(model)
    largest = 0.0
    for _ in range(steps):
        arm.control_dofs_position(targets)
        before = sim.read(*STEP_FIELDS)
        expected = {field: [] for field in ("qpos", "qvel", "time")}
        for env in range(sim.nenv):
            mujoco.mj_resetData(model, data)
            data.time = float(before["time"][env])
            for field, batch in before.items():
                if field != "time":
                    getattr(data, field)[:] = batch[env]
            mujoco.mj_step(model, data)
            for field in expected:
                expected[field].append(np.copy(getattr(data, field)))
        sim.step()
        got = sim.read(*expected)
        testing.assert_fields(got, expected, "step", dtype=sim.dtype)
        largest = max(largest, float(np.abs(got["qvel"]).max()))
    return largest


def test_the_quick_start_hand_stays_finite_and_matches_mujoco():
    from neuron_sim.runtime.layout_contact import make_contact_layout

    arm, sim = quick_start_hand()
    assert sim.mjmodel.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    # The file's max_contact_points=15, taken over by the scene, caps the slots on every device.
    assert make_contact_layout(sim._model).ncon_max == 15
    targets = np.array([[0.3], [0.1]])
    largest = step_against_mujoco(sim, arm, targets, 100)
    state = sim.read("qpos", "qvel")
    assert np.isfinite(state["qpos"]).all() and np.isfinite(state["qvel"]).all()
    assert largest < 50.0          # under Euler the fingers reach 3e3 rad/s by step 2 and NaN by step 8
    assert not sim.flags()["flags"].any()


def test_the_quick_start_hand_is_above_the_ground():
    # The raised hand touches the ground nowhere; its contacts are the ball in the hand and finger on finger.
    arm, sim = quick_start_hand(nenv=1)
    model = sim.mjmodel
    data = mujoco.MjData(model)
    counts, touching = [], 0
    for _ in range(300):
        arm.control_dofs_position(0.3)
        data.ctrl[:] = sim.read("ctrl")["ctrl"][0]
        mujoco.mj_step(model, data)
        counts.append(data.ncon)
        touching += ground_contacts(model, data)
    assert touching == 0
    assert 0 < max(counts) <= 15


@pytest.mark.parametrize(("make", "kwargs", "expected"), [
    (lambda: ns.Scene(), dict(kp=50.0, kv=5.0), "mjINT_IMPLICITFAST"),
    (lambda: ns.Scene(), dict(kv=2.0), "mjINT_IMPLICITFAST"),                   # velocity servos
    (lambda: ns.Scene(), dict(kp=50.0), "mjINT_EULER"),                          # no velocity gain
    (lambda: ns.Scene(), dict(kp=50.0, kv=0.0), "mjINT_EULER"),
    (lambda: ns.Scene(), dict(control="force"), "mjINT_EULER"),
    (lambda: ns.Scene(integrator="euler"), dict(kp=50.0, kv=5.0), "mjINT_EULER"),  # chosen
    (lambda: ns.Scene(integrator="rk4"), dict(kp=50.0, kv=5.0), "mjINT_RK4"),
    (lambda: ns.Scene(dt=0.001), dict(kp=50.0, kv=5.0), "mjINT_IMPLICITFAST"),
    (lambda: ns.Scene("<mujoco><worldbody/></mujoco>"), dict(kp=50.0, kv=5.0), "mjINT_EULER"),  # the source's
    (lambda: ns.Scene(options=[ns.rigid.Options(integrator="euler")]), dict(kp=50.0, kv=5.0), "mjINT_EULER"),
])
def test_velocity_gains_choose_implicitfast_only_when_nothing_else_did(tmp_path, make, kwargs, expected):
    scene = make()
    scene.add_robot(two_link_file(tmp_path), **kwargs)
    assert scene.build().mjmodel.opt.integrator == getattr(mujoco.mjtIntegrator, expected)


def test_a_model_implicitfast_cannot_run_falls_back_to_euler_with_a_warning(tmp_path):
    scene = ns.Scene()
    scene.add_robot(two_link_file(tmp_path), kp=50.0, kv=5.0)
    scene.spec.option.density = 1.2          # fluid forces: the implicitfast step has no fluid derivative
    with pytest.warns(UserWarning, match="built with the Euler integrator, not implicitfast"):
        sim = scene.build()
    assert sim.mjmodel.opt.integrator == mujoco.mjtIntegrator.mjINT_EULER
    sim.step(5)
    assert np.isfinite(sim.read("qpos")["qpos"]).all()


def test_light_links_with_kv_stay_finite_and_match_mujoco():
    scene = ns.Scene()
    finger = scene.add_robot(LIGHT_FINGER, kp=50.0, kv=5.0)
    sim = scene.build(nenv=2)
    assert sim.mjmodel.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    largest = step_against_mujoco(sim, finger, np.array([[0.3, -0.2], [0.1, 0.4]]), 100)
    assert np.isfinite(sim.read("qpos")["qpos"]).all() and largest < 50.0


@pytest.mark.simulator
def test_light_links_with_kv_match_mujoco_in_the_simulator():
    scene = ns.Scene()
    finger = scene.add_robot(LIGHT_FINGER, kp=50.0, kv=5.0)
    sim = scene.build(nenv=2, device="simulator")
    assert sim.mjmodel.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    largest = step_against_mujoco(sim, finger, np.array([[0.3, -0.2], [0.1, 0.4]]), 10)
    assert np.isfinite(sim.read("qpos")["qpos"]).all() and largest < 50.0


def settle(sim, arm, targets, steps):
    """Write into ``sim`` the state MuJoCo reaches from the initial state in ``steps`` steps with ``targets``
    (one row per environment); return the contact count of each environment there."""
    model = sim.mjmodel
    qpos, qvel, time, counts = [], [], [], []
    for env in range(sim.nenv):
        data = mujoco.MjData(model)
        arm.control_dofs_position(targets)
        controls = sim.read("ctrl")["ctrl"][env]
        for _ in range(steps):
            data.ctrl[:] = controls
            mujoco.mj_step(model, data)
        qpos.append(data.qpos.copy())
        qvel.append(data.qvel.copy())
        time.append(data.time)
        counts.append(contact_count(model, data))
    sim.write(qpos=np.array(qpos, sim.dtype), qvel=np.array(qvel, sim.dtype), time=np.array(time, sim.dtype))
    return counts


@pytest.mark.simulator
def test_the_quick_start_hand_builds_and_matches_mujoco_in_the_simulator():
    # The quick start as typed: the file's max_contact_points=15 caps the slots (497 candidates, 60 contact
    # rows), so no automatic cap is needed. The checked steps start where the ball has landed in the hand and
    # MuJoCo has contacts, so the contact rows are exercised.
    from neuron_sim.runtime.layout_constraint import make_constraint_layout
    from neuron_sim.runtime.layout_contact import AUTOMATIC_CAP, make_contact_layout

    arm, sim = quick_start_hand(device="simulator")
    assert sim.mjmodel.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    contacts = make_contact_layout(sim._model)
    assert (contacts.ncand, contacts.ncon_max) == (497, 15)
    assert make_constraint_layout(sim._model).nefc_max == 108 and not sim._model.stat.get(AUTOMATIC_CAP)
    targets = np.array([[0.3], [0.1]])
    assert min(settle(sim, arm, targets, 45)) > 0
    largest = step_against_mujoco(sim, arm, targets, 3)
    assert np.isfinite(sim.read("qpos")["qpos"]).all() and largest < 50.0
    assert not sim.flags()["flags"].any()


# ------------------------------------------------------------------------------------------------ contact cap

def crates(cap=None):
    """Robot text: three free boxes that fall on the ground, with a max_contact_points numeric when ``cap``."""
    numeric = "" if cap is None else f'<custom><numeric name="max_contact_points" data="{cap}"/></custom>'
    bodies = "".join(f'<body pos="{0.3 * index} 0 0.2"><freejoint/><geom type="box" size=".1 .1 .1"/></body>'
                     for index in range(3))
    return f"<mujoco>{numeric}<worldbody>{bodies}</worldbody></mujoco>"


def scene_cap(sim):
    """The unprefixed max_contact_points numeric of the built model, None without one."""
    model = sim.mjmodel
    for index in range(model.nnumeric):
        if model.numeric(index).name == "max_contact_points":
            return float(model.numeric(index).data[0])
    return None


def contact_slots(scene):
    from neuron_sim.runtime.layout_contact import make_contact_layout

    layout = make_contact_layout(scene.build()._model)
    return layout.ncand, layout.ncon_max


def test_a_robots_contact_cap_is_taken_over_by_the_scene():
    scene = ns.Scene()
    scene.add_plane()
    scene.add_robot(crates(2), name="crates")
    ncand, slots = contact_slots(scene)
    assert scene_cap(scene.sim) == 2 and ncand > 2 and slots == 2


def test_the_caps_of_several_robots_add_up():
    scene = ns.Scene()
    scene.add_plane()
    scene.add_robot(crates(2), name="left", pos=(0, -1, 0))
    scene.add_robot(crates(3), name="right", pos=(0, 1, 0))
    assert contact_slots(scene)[1] == 5 and scene_cap(scene.sim) == 5


def test_a_robot_without_a_cap_leaves_the_scene_uncapped():
    scene = ns.Scene()
    scene.add_plane()
    scene.add_robot(crates(2), name="capped", pos=(0, -1, 0))
    scene.add_robot(crates(), name="free", pos=(0, 1, 0))
    ncand, slots = contact_slots(scene)
    assert scene_cap(scene.sim) is None and slots == ncand


def test_the_scenes_own_cap_wins():
    scene = ns.Scene()
    scene.add_plane()
    scene.add_robot(crates(2), name="crates")
    scene.spec.add_numeric(name="max_contact_points", data=[7], size=1)     # after add_robot: still the scene's
    assert contact_slots(scene)[1] == 7 and scene_cap(scene.sim) == 7
    source = ns.Scene('<mujoco><custom><numeric name="max_contact_points" data="4"/></custom>'
                      '<worldbody><geom type="plane" size="0 0 1"/></worldbody></mujoco>')
    source.add_robot(crates(2), name="crates")
    assert contact_slots(source)[1] == 4


def test_the_quick_start_hand_keeps_the_files_cap_of_15():
    arm, sim = quick_start_hand(nenv=1)
    assert scene_cap(sim) == 15


def test_a_failed_build_counts_the_robots_added_after_it():
    scene = ns.Scene()
    scene.add_plane()
    scene.add_robot(crates(2), name="left", pos=(0, -1, 0))
    broken = scene.spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="missing")
    with pytest.raises(SceneError, match="could not compile"):
        scene.build()
    scene.spec.delete(broken)
    scene.add_robot(crates(3), name="right", pos=(0, 1, 0))
    assert contact_slots(scene)[1] == 5 and scene_cap(scene.sim) == 5
