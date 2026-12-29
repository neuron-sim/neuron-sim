"""Schedule structure and producer/consumer checks, independent of execution."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.assets import asset
from neuron_sim.runtime import plan
from neuron_sim.types import DisableBit, IntegratorType, Model, Option, SensorType

BODY = '<body name="body"><joint name="joint"/><geom size=".1"/><site name="site"/></body>'


def model_from_mujoco(upstream, dtype=np.float64):
    names = [name for name in dir(upstream) if not name.startswith("_")]
    return Model(
        opt=Option(integrator=upstream.opt.integrator, disableflags=upstream.opt.disableflags),
        sizes={name: getattr(upstream, name) for name in names
               if name.startswith("n") and isinstance(getattr(upstream, name), int)},
        arrays={name: getattr(upstream, name) for name in names
                if isinstance(getattr(upstream, name), np.ndarray) and getattr(upstream, name).dtype.kind in "biuf"},
        stat={}, dtype=dtype,
    )


def compile_model(body=BODY, extra="", dtype=np.float64):
    return model_from_mujoco(mujoco.MjModel.from_xml_string(
        f"<mujoco><worldbody>{body}</worldbody>{extra}</mujoco>"
    ), dtype)


def names(schedule):
    return [step.name for step in schedule.steps]


def disable(model, flags):
    return replace(model, opt=replace(model.opt, disableflags=model.opt.disableflags | flags))


READS_WRITES = {
    "kinematics": ({"qpos", "mocap_pos", "mocap_quat"},
                   {"xpos", "xquat", "xmat", "xipos", "ximat", "xanchor", "xaxis",
                    "geom_xpos", "geom_xmat", "site_xpos", "site_xmat"}),
    "com_pos": ({"xpos", "xipos", "ximat", "xanchor", "xaxis"}, {"subtree_com", "cinert", "cdof"}),
    "camlight": ({"xpos", "xmat", "subtree_com"}, {"cam_xpos", "cam_xmat", "light_xpos", "light_xdir"}),
    "tendon": ({"qpos", "site_xpos", "geom_xpos", "geom_xmat"}, {"ten_length", "ten_J"}),
    "crb": ({"cinert", "cdof", "ten_J"}, {"M", "crb"}),
    "factor_m": ({"M"}, {"qLD", "qLDiagInv"}),
    "transmission": ({"qpos", "xpos", "xmat", "site_xpos", "site_xmat", "cdof", "ten_J", "ten_length"},
                     {"actuator_length", "actuator_moment"}),
    "velocity": ({"qvel", "ten_J", "actuator_moment"}, {"ten_velocity", "actuator_velocity"}),
    "com_vel": ({"qvel", "cdof"}, {"cvel", "cdof_dot"}),
    "passive": ({"qpos", "qvel", "cvel", "cdof", "ten_length", "ten_J", "ten_velocity"}, {"qfrc_passive"}),
    "rne": ({"cinert", "cvel", "cdof", "cdof_dot"}, {"qfrc_bias"}),
    "tendon_bias": ({"qfrc_bias", "ten_J", "cvel", "cdof_dot"}, {"qfrc_bias"}),
    "subtree_vel": ({"cvel", "subtree_com", "xipos", "ximat"}, {"subtree_linvel", "subtree_angmom"}),
    "actuation": ({"ctrl", "act", "actuator_length", "actuator_velocity", "actuator_moment"},
                  {"qfrc_actuator", "actuator_force", "act_dot"}),
    "acceleration": ({"qfrc_passive", "qfrc_bias", "qfrc_actuator", "qfrc_applied", "xfrc_applied",
                      "qLD", "qLDiagInv", "cdof", "subtree_com"}, {"qfrc_smooth", "qacc_smooth"}),
    "rne_postconstraint": ({"qacc", "qfrc_constraint", "cvel", "cdof", "cinert"},
                           {"cacc", "cfrc_int", "cfrc_ext"}),
    "sensor_pos_scalar": ({"qpos", "ten_length", "actuator_length", "subtree_com", "time"}, {"sensordata"}),
    "sensor_pos_frame": ({"xpos", "xquat", "xmat", "site_xpos", "site_xmat", "cam_xpos", "cam_xmat"},
                         {"sensordata"}),
    "sensor_vel_scalar": ({"qvel", "ten_velocity", "actuator_velocity", "subtree_linvel", "subtree_angmom"},
                          {"sensordata"}),
    "sensor_vel_frame": ({"cvel", "site_xmat", "subtree_com"}, {"sensordata"}),
    "sensor_acc_scalar": ({"actuator_force", "qfrc_actuator"}, {"sensordata"}),
    "sensor_acc_frame": ({"cacc", "cfrc_int", "cfrc_ext", "site_xmat"}, {"sensordata"}),
    "check_state": ({"qpos", "qvel", "qacc"}, {"flags"}),
    "integrate_euler": ({"qpos", "qvel", "qacc", "act", "act_dot", "time", "M"},
                        {"qpos", "qvel", "act", "time"}),
    "integrate_rk4": ({"qpos", "qvel", "qacc", "act", "act_dot", "time"}, {"qpos", "qvel", "act", "time"}),
    "integrate_implicit": ({"qpos", "qvel", "qacc", "act", "act_dot", "time", "M", "qfrc_smooth"},
                           {"qpos", "qvel", "act", "time"}),
}


def check_dependencies(model, schedule):
    written = {"qpos", "qvel", "act", "ctrl", "qfrc_applied", "xfrc_applied", "mocap_pos", "mocap_quat", "time"}
    if not model.ntendon:
        written.update({"ten_J", "ten_length", "ten_velocity"})
    if not model.nu:
        written.update({"actuator_length", "actuator_moment", "actuator_velocity", "actuator_force",
                        "qfrc_actuator", "act_dot"})
    for step in schedule.steps:
        if step.kind == "copy":
            destination, source = step.name.split(" <- ")
            assert source in written
            written.add(destination)
        elif step.kind == "zero":
            written.add(step.name)
        else:
            reads, writes = READS_WRITES[step.name]
            assert reads <= written, (step.name, reads - written)
            written.update(writes)


@pytest.fixture(scope="module", params=["pendula/pendula", "humanoid/humanoid", "tendon/armature",
                                       "sensor/sensor", "boxstack/boxstack"])
def compiled(request):
    return request.param, model_from_mujoco(mujoco.MjModel.from_xml_path(str(asset(f"{request.param}.xml"))))


def test_reference_models(compiled):
    name, model = compiled
    if name == "sensor/sensor":
        assert names(plan.build_plan(disable(model, DisableBit.CONSTRAINT))).count("range_scan") == 1
        model = disable(model, DisableBit.SENSOR)
    if name != "tendon/armature":
        assert "newton_islands" in names(plan.build_plan(model))
    schedule = plan.build_plan(disable(model, DisableBit.CONSTRAINT))
    check_dependencies(model, schedule)
    assert ("camlight" in names(schedule)) == bool(model.ncam or model.nlight)
    assert ("tendon" in names(schedule)) == bool(model.ntendon)
    assert ("transmission" in names(schedule)) == bool(model.nu)
    assert ("actuation" in names(schedule)) == bool(model.nu)
    assert ("velocity" in names(schedule)) == bool(model.nu or model.ntendon)
    assert ("tendon_bias" in names(schedule)) == bool(model.ntendon and np.any(model.tendon_armature > 0))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_minimal_exact_schedule(dtype):
    model = compile_model(dtype=dtype)
    schedule = plan.build_plan(model)
    assert names(schedule) == ["kinematics", "com_pos", "crb", "factor_m", "com_vel", "passive", "rne",
                               "acceleration", "qacc <- qacc_smooth", "qfrc_constraint", "check_state",
                               "integrate_euler"]
    assert [step.kind for step in schedule.steps[8:10]] == ["copy", "zero"]
    assert [step.stage for step in schedule.steps] == (
        ["position"] * 4 + ["velocity"] * 3 + ["acceleration"] * 4 + ["integrate"]
    )
    assert all(step.group for step in schedule.steps)
    check_dependencies(model, schedule)
    assert not {"solve_m", "passive_gravcomp", "passive_fluid"}.intersection(names(schedule))


def test_zero_size_world_and_light():
    schedule = plan.build_plan(compile_model(body='<light pos="0 0 1"/>'))
    assert "camlight" in names(schedule)
    assert "velocity" not in names(schedule)


@pytest.mark.parametrize("integrator,expected", [(IntegratorType.EULER, "integrate_euler"),
                                                (IntegratorType.RK4, "integrate_rk4"),
                                                (IntegratorType.IMPLICIT, "integrate_implicit"),
                                                (IntegratorType.IMPLICITFAST, "integrate_implicit")])
def test_integrators_and_forward_slice(integrator, expected):
    model = compile_model()
    model = replace(model, opt=replace(model.opt, integrator=integrator))
    schedule = plan.build_plan(model)
    assert names(schedule)[-1] == expected
    assert plan.forward_steps(schedule) == schedule.steps[:-1]
    assert plan.forward_steps(schedule) is not schedule.steps
    check_dependencies(model, schedule)


def test_unsupported_integrator():
    model = compile_model()
    with pytest.raises(plan.UnsupportedPlanError, match="integrator"):
        plan.build_plan(replace(model, opt=replace(model.opt, integrator=IntegratorType.DISCRETE)))


@pytest.mark.parametrize("body,extra,flag", [
    (BODY.replace('<joint name="joint"/>', '<joint name="joint" limited="true" range="-1 1"/>'), "", DisableBit.LIMIT),
    (BODY.replace('<joint name="joint"/>', '<joint name="joint" frictionloss="1"/>'), "", DisableBit.FRICTIONLOSS),
    (BODY, '<equality><joint joint1="joint"/></equality>', DisableBit.EQUALITY),
    (BODY, '<tendon><fixed limited="true" range="-1 1"><joint joint="joint" coef="1"/></fixed></tendon>',
     DisableBit.LIMIT),
    (BODY, '<tendon><fixed frictionloss="1"><joint joint="joint" coef="1"/></fixed></tendon>', DisableBit.FRICTIONLOSS),
    (BODY + '<geom type="plane" size="1 1 .1"/>', "", DisableBit.CONTACT),
])
def test_each_constraint_source_requires_slots(body, extra, flag):
    model = compile_model(body, extra)
    scheduled = names(plan.build_plan(model))
    assert scheduled.index("constraint_assemble") < scheduled.index("newton_islands")
    assert "qacc <- qacc_smooth" in names(plan.build_plan(disable(model, flag)))
    assert "qfrc_constraint" in names(plan.build_plan(disable(model, DisableBit.CONSTRAINT)))


@pytest.mark.parametrize("body,extra", [
    (BODY.replace('<geom size=".1"/>', '<geom size=".1" contype="0" conaffinity="0"/>')
     + '<body><joint/><geom size=".1" contype="0" conaffinity="0"/></body>', ""),
    (BODY.replace('</body>', '<geom size=".2"/></body>'), ""),
    (BODY.replace('</body>', '<body><geom size=".2"/></body></body>'), ""),
    ('<body><geom size=".1"/></body><body><geom size=".2"/></body>', ""),
    (BODY + '<body name="other"><joint/><geom size=".1"/></body>',
     '<contact><exclude body1="body" body2="other"/></contact>'),
])
def test_noncolliding_geometries(body, extra):
    assert "qacc <- qacc_smooth" in names(plan.build_plan(compile_model(body, extra)))


@pytest.mark.parametrize("masks", [(1, 0, 0, 1), (0, 1, 1, 0)])
def test_collision_masks_are_bidirectional(masks):
    contype1, affinity1, contype2, affinity2 = masks
    body = BODY.replace('<geom size=".1"/>',
                        f'<geom size=".1" contype="{contype1}" conaffinity="{affinity1}"/>')
    body += f'<body><joint/><geom size=".1" contype="{contype2}" conaffinity="{affinity2}"/></body>'
    assert "contact_assemble" in names(plan.build_plan(compile_model(body), through="constraint_assemble"))


def test_parent_filter_and_explicit_pair():
    child = '<body><joint/><geom name="child" size=".1"/></body>'
    model = compile_model(BODY.replace('</body>', child + '</body>'))
    plan.build_plan(model)
    assert "contact_assemble" in names(plan.build_plan(disable(model, DisableBit.FILTERPARENT),
                                                      through="constraint_assemble"))
    model = compile_model(BODY.replace('<geom size=".1"/>', '<geom name="parent" size=".1"/>')
                          .replace('</body>', child + '</body>'),
                          '<contact><pair geom1="parent" geom2="child"/></contact>')
    assert "contact_assemble" in names(plan.build_plan(model, through="constraint_assemble"))


def test_constraint_extension_slots(monkeypatch):
    entries = [("COLLISION_STEPS", plan.Step("segment", "collision", "position", "collision")),
               ("CONSTRAINT_STEPS", plan.Step("segment", "assembly", "position", "constraints")),
               ("SOLVE_STEPS", plan.Step("segment", "solve", "acceleration", "constraints"))]
    for slot, step in entries:
        monkeypatch.setattr(plan, slot, [step])
    model = compile_model(BODY + '<geom type="plane" size="1 1 .1"/>',
                          '<actuator><motor joint="joint"/></actuator>')
    scheduled = names(plan.build_plan(model))
    assert (scheduled.index("factor_m") < scheduled.index("collision")
            < scheduled.index("assembly") < scheduled.index("transmission"))
    assert scheduled.index("acceleration") < scheduled.index("solve") < scheduled.index("check_state")
    assert "qacc <- qacc_smooth" not in scheduled
    disabled = names(plan.build_plan(disable(model, DisableBit.CONSTRAINT)))
    assert not {"collision", "assembly", "solve"}.intersection(disabled)
    monkeypatch.setattr(plan, "SOLVE_STEPS", [])
    fallback = names(plan.build_plan(model))
    assert fallback.index("acceleration") < fallback.index("newton_islands") < fallback.index("check_state")
    monkeypatch.setattr(plan, "ISLAND_STEPS", ())
    with pytest.raises(plan.UnsupportedPlanError, match="SOLVE_STEPS"):
        plan.build_plan(model)


FAMILY_TYPES = {
    "sensor_pos_scalar": "JOINTPOS TENDONPOS ACTUATORPOS BALLQUAT CLOCK SUBTREECOM",
    "sensor_pos_frame": "MAGNETOMETER CAMPROJECTION FRAMEPOS FRAMEXAXIS FRAMEYAXIS FRAMEZAXIS FRAMEQUAT",
    "sensor_vel_scalar": "JOINTVEL TENDONVEL ACTUATORVEL BALLANGVEL SUBTREELINVEL SUBTREEANGMOM",
    "sensor_vel_frame": "VELOCIMETER GYRO FRAMELINVEL FRAMEANGVEL",
    "sensor_acc_scalar": "ACTUATORFRC JOINTACTFRC TENDONACTFRC",
    "sensor_acc_frame": "ACCELEROMETER FORCE TORQUE FRAMELINACC FRAMEANGACC",
    "sensor_contact": "CONTACT",
}


@pytest.mark.parametrize("family,sensor_name", [(family, sensor_name) for family, types in FAMILY_TYPES.items()
                                              for sensor_name in types.split()])
def test_sensor_family_selection(family, sensor_name):
    model = compile_model()
    model = replace(model, sizes={**model.sizes, "nsensor": 2},
                    arrays={**model.arrays, "sensor_type": np.array([SensorType[sensor_name]] * 2),
                            "sensor_needstage": np.array([3, 3])})
    schedule = plan.build_plan(model)
    assert [name for name in names(schedule) if name.startswith("sensor_")] == [family]
    assert ("subtree_vel" in names(schedule)) == (sensor_name in {"SUBTREELINVEL", "SUBTREEANGMOM"})
    assert ("rne_postconstraint" in names(schedule)) == (family == "sensor_acc_frame")
    assert not any("sensor_" in name for name in names(plan.build_plan(disable(model, DisableBit.SENSOR))))
    assert "subtree_vel" not in names(plan.build_plan(disable(model, DisableBit.SENSOR)))
    assert "rne_postconstraint" not in names(plan.build_plan(disable(model, DisableBit.SENSOR)))


def test_touch_sensor_admitted_after_solve():
    from neuron_sim.sensors.core.touch_sensor.static import BINDING

    model = compile_model(body='<geom type="plane" size="1 1 .1"/>' + BODY,
                          extra='<sensor><touch site="site"/></sensor>')
    schedule = plan.build_plan(model)
    assert BINDING.segment == "sensor_touch"
    assert BINDING.sensor_types == (SensorType.TOUCH,)
    assert plan.PLAN_SENSOR_FAMILIES[BINDING.segment] == ("acceleration", BINDING.sensor_types)
    assert [step for step in schedule.steps if step.name == BINDING.segment] == [
        plan.Step("segment", BINDING.segment, "acceleration", "sensors")]
    order = names(schedule)
    assert order.index("newton_islands") < order.index(BINDING.segment) < order.index("check_state")


@pytest.mark.parametrize("sensor_type,expected", [(SensorType.USER, "USER"), (9999, "9999")])
def test_unknown_sensor_rejected(sensor_type, expected):
    model = compile_model()
    model = replace(model, sizes={**model.sizes, "nsensor": 1},
                    arrays={**model.arrays, "sensor_type": np.array([sensor_type])})
    with pytest.raises(plan.UnsupportedPlanError, match=expected):
        plan.build_plan(model)
    plan.build_plan(disable(model, DisableBit.SENSOR))


def test_contact_stages_from_compiler():
    model = compile_model(extra='<sensor><contact data="found"/><contact data="linvel"/>'
                                '<contact data="force"/></sensor>')
    schedule = plan.build_plan(model)
    assert [step.stage for step in schedule.steps if step.name == "sensor_contact"] == [
        "position", "velocity", "acceleration"]
    assert "rne_postconstraint" not in names(schedule)


def test_compiled_supported_sensors_dependencies():
    upstream = mujoco.MjModel.from_xml_path(str(asset("sensor/sensor.xml")))
    model = disable(model_from_mujoco(upstream), DisableBit.CONSTRAINT)
    supported = ~np.isin(model.sensor_type, [SensorType.TOUCH, SensorType.RANGEFINDER])
    model = replace(model, sizes={**model.sizes, "nsensor": int(supported.sum())},
                    arrays={**model.arrays, "sensor_type": model.sensor_type[supported],
                            "sensor_needstage": model.sensor_needstage[supported]})
    schedule = plan.build_plan(model)
    check_dependencies(model, schedule)
    assert {name for name in names(schedule) if name.startswith("sensor_")} == set(FAMILY_TYPES) - {"sensor_contact"}
    assert names(schedule).index("subtree_vel") < names(schedule).index("sensor_vel_scalar")
    assert names(schedule).index("rne_postconstraint") < names(schedule).index("sensor_acc_frame")


def test_host_trainium_needs_the_host_form():
    """``host_trainium`` runs the host form inside the trainium step; without ``host`` there is no host form to run
    on the simulator either, so the pair is refused when the implementation is made."""
    from neuron_sim.types import Binding

    binding = Binding('host_stage_probe', ('qvel',), ('qfrc_applied',))
    with pytest.raises(ValueError, match='host_trainium=True. needs host=True'):
        plan.Implementation(binding, lambda m, d: d, lambda m, G=1: None, host_trainium=True)
    implementation = plan.Implementation(binding, lambda m, d: d, lambda m, G=1: None, host=True, host_trainium=True)
    assert implementation.host and implementation.host_trainium
