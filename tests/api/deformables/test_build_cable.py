"""Cable builder: polyline geometry, model numerics, the cable grid, bindings and controls, device and attachment
refusals, the views, and a pinned cable hanging on the simulator."""

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.deformables import build_cable, samplers, shapes
from neuron_sim.deformables.bodies import BuildContext, Built, DeformableBody
from neuron_sim.deformables.build_cable import CableView
from neuron_sim.deformables.materials import Cable
from neuron_sim.deformables.rigid_surfaces import scan
from neuron_sim.errors import SceneError

GRAVITY = (0.0, 0.0, -9.81)


def _xml(ncable=None, capacity=None, bodies='<body><joint type="slide"/><geom size="0.1" mass="1"/></body>',
         timestep=0.001):
    numerics = "" if ncable is None else (
        f'<custom><numeric name="cable_ncable" data="{ncable}"/>'
        f'<numeric name="cable_capacity" data="{capacity}"/></custom>')
    return (f'<mujoco><option timestep="{timestep}" gravity="{" ".join(map(str, GRAVITY))}"/>{numerics}'
            f'<worldbody>{bodies}</worldbody></mujoco>')


def _context(xml, *, device="sim", nenv=2, roots=None, dtype=np.float32):
    model = mujoco.MjModel.from_xml_string(xml)
    return BuildContext(mjmodel=model, rigid=scan(model, roots or {}), nenv=nenv, device=device,
                        dtype=np.dtype(dtype), timestep=float(model.opt.timestep),
                        gravity=np.array(model.opt.gravity, dtype=np.float64), integrator="euler")


def _body(name, index, polyline, resolution, material=None, *, pin=None, attach=(), velocity=(0.0, 0.0, 0.0),
          placement=None, **options):
    material = Cable() if material is None else material
    geometry = build_cable.make_geometry(("shape", polyline), material, placement or shapes.Placement(),
                                         resolution=resolution, sampler="grid", seed=0, options=options)
    count = geometry.points.shape[0]
    mask = None if pin is None else np.isin(np.arange(count), np.arange(count)[pin])
    attached = tuple((np.isin(np.arange(count), np.arange(count)[nodes]), target) for nodes, target in attach)
    return DeformableBody(kind="cable", name=name, index=index, geometry=geometry, material=material,
                          velocity=np.asarray(velocity, dtype=np.float64), pin=mask, attach=attached,
                          options=options)


LINE = shapes.Polyline.line((0.0, 0.0, 1.0), (1.0, 0.0, 1.0))           # 1 m along x
BENT = shapes.Polyline([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0)])  # 2 m, one corner


# ------------------------------------------------------------------------------------------------ contract

def test_module_contract():
    assert build_cable.KIND == "cable"
    assert build_cable.MATERIALS == (Cable,)
    assert build_cable.SOURCES == ("shape",)
    assert dict(build_cable.OPTIONS) == {"max_stretch": 0.0}
    assert build_cable.OPERATOR.name == "build_cable"


# ------------------------------------------------------------------------------------------------ geometry

def test_make_geometry_places_then_resamples_in_the_world():
    placement = shapes.Placement(pos=(0.0, 0.0, 1.0), scale=2.0)
    path = build_cable.make_geometry(("shape", shapes.Polyline.line((0, 0, 0), (0.5, 0, 0))), Cable(), placement,
                                     resolution=0.25, sampler="grid", seed=0, options={})
    assert isinstance(path, samplers.CablePath)
    assert path.points.shape == (5, 3)                    # 1 m in the world at 0.25 m per segment
    np.testing.assert_allclose(path.points[0], (0.0, 0.0, 1.0))
    np.testing.assert_allclose(path.points[-1], (1.0, 0.0, 1.0))
    assert path.edges.tolist() == [[0, 1], [1, 2], [2, 3], [3, 4]]


def test_make_geometry_default_resolution_is_twenty_segments():
    path = build_cable.make_geometry(("shape", BENT), Cable(), None, resolution=None, sampler="grid", seed=0,
                                     options={})
    assert path.points.shape == (21, 3)
    np.testing.assert_allclose(np.linalg.norm(np.diff(path.points, axis=0), axis=1).sum(), 2.0, rtol=1e-12)


@pytest.mark.parametrize("source", [("shape", shapes.Box((0.1, 0.1, 0.1))), ("mesh", object()), ("file", "a.msh"),
                                    "line"])
def test_make_geometry_refuses_other_sources(source):
    with pytest.raises(SceneError, match="Polyline"):
        build_cable.make_geometry(source, Cable(), None, resolution=0.1, sampler="grid", seed=0, options={})


@pytest.mark.parametrize("resolution", [0.0, -0.1, float("nan")])
def test_make_geometry_refuses_a_bad_resolution(resolution):
    with pytest.raises(SceneError):
        build_cable.make_geometry(("shape", LINE), Cable(), None, resolution=resolution, sampler="grid", seed=0,
                                  options={})


# ------------------------------------------------------------------------------------------------ numerics

def test_numerics_count_cables_and_the_largest_node_count():
    short = _body("short", 0, LINE, 0.25)                 # 5 nodes
    long = _body("long", 1, BENT, 0.25)                   # 9 nodes
    assert build_cable.numerics([long, short], None) == {"cable_ncable": (2.0,), "cable_capacity": (9.0,)}
    assert build_cable.numerics([], None) == {}


def test_build_needs_the_declared_numerics():
    body = _body("rope", 0, LINE, 0.25)
    with pytest.raises(SceneError, match="does not declare"):
        build_cable.build([body], _context(_xml()))
    with pytest.raises(SceneError, match="cable_capacity"):
        build_cable.build([body], _context(_xml(1, 7)))


# ------------------------------------------------------------------------------------------------ grid

@pytest.fixture(scope="module")
def two_cables():
    material = Cable(stiffness=200.0, damping=0.4, bending_stiffness=2e-3, linear_density=0.3,
                     transient_stiffness=10.0, relaxation_time=0.5)
    first = _body("first", 0, LINE, 0.25, material, pin=[0], velocity=(0.0, 0.5, 0.0))
    second = _body("second", 1, BENT, 0.25, material, max_stretch=0.1)
    context = _context(_xml(2, 9), nenv=3)
    return material, (first, second), context, build_cable.build([second, first], context)


def test_built_is_cable_options_with_warmup(two_cables):
    _, (first, second), _, built = two_cables
    assert isinstance(built, Built)
    assert not built.coupled and built.warmup
    options, = built.options
    assert options.topic == "cable"
    assert set(built.views) == {"first", "second"}
    assert [built.views[name].cable for name in ("first", "second")] == [0, 1]
    assert [built.views[name].count for name in ("first", "second")] == [first.count, second.count]
    assert all(isinstance(view, CableView) and view.topic == "cable" for view in built.views.values())
    assert all(view.needs_after_step for view in built.views.values())


def test_target_holds_every_cable_in_material_order(two_cables):
    _, (first, second), _, built = two_cables
    target = built.options[0].target
    assert target["arc"].shape == (3, 2, 9) and target["arc"].dtype == np.float32
    assert target["position"].shape == (3, 2, 9, 3)
    assert target["reference_length"].shape == (3, 2, 8)
    assert target["cable_id"].tolist() == [[0, 1]] * 3
    assert target["node_id"][:, 0].tolist() == [[0, 1, 2, 3, 4, -1, -1, -1, -1]] * 3
    assert target["node_id"][:, 1].tolist() == [list(range(9))] * 3
    for slot, body in enumerate((first, second)):
        n = body.count
        np.testing.assert_allclose(target["position"][:, slot, :n], np.broadcast_to(body.geometry.points, (3, n, 3)),
                                   atol=1e-6)
        rest = np.linalg.norm(np.diff(body.geometry.points, axis=0), axis=1)
        np.testing.assert_allclose(target["reference_length"][:, slot, :n - 1], np.broadcast_to(rest, (3, n - 1)),
                                   rtol=1e-6)
        assert np.all(np.diff(target["arc"][:, slot, :n], axis=-1) > 0)
        assert target["arc"][0, slot, 0] == 0
        assert target["endpoint_id"][0, slot].tolist() == [0, n - 1]
    assert target["fixed"][0, 0].tolist() == [True] + [False] * 8
    assert not target["fixed"][:, 1].any()
    assert target["endpoint_fixed"][0, 0].tolist() == [True, False]
    np.testing.assert_array_equal(target["velocity"][:, 0, 0], 0)            # a pinned node starts at rest
    np.testing.assert_allclose(target["velocity"][:, 0, 1:5], np.broadcast_to((0.0, 0.5, 0.0), (3, 4, 3)))
    np.testing.assert_array_equal(target["velocity"][:, 1], 0)


def test_node_masses_add_up_to_linear_density_times_length(two_cables):
    material, (first, second), _, built = two_cables
    options = built.options[0]
    inv_mass = options.controls["inv_mass"]
    for slot, body, length in ((0, first, 1.0), (1, second, 2.0)):
        n = body.count
        live = inv_mass[0, slot, :n]
        free = ~body.pin
        mass = np.empty(n)
        mass[free] = 1.0 / live[free].astype(np.float64)
        chords = np.linalg.norm(np.diff(body.geometry.points, axis=0), axis=1)
        mass[~free] = material.linear_density * (np.r_[0.0, chords / 2] + np.r_[chords / 2, 0.0])[~free]
        np.testing.assert_allclose(mass.sum(), material.linear_density * length, rtol=1e-5)
        np.testing.assert_array_equal(live[body.pin], 0)
        segment = options.target["mass"][0, slot, :n - 1].astype(np.float64)
        np.testing.assert_allclose(segment.sum(), material.linear_density * length, rtol=1e-5)
    momentum = options.target["momentum"][0, 0, :first.count - 1]
    np.testing.assert_allclose(momentum[1:, 1], options.target["mass"][0, 0, 1:first.count - 1] * 0.5, rtol=1e-6)


def test_controls_shapes_and_values(two_cables):
    material, (first, second), context, built = two_cables
    controls = built.options[0].controls
    nodes, segments = (3, 2, 9), (3, 2, 8)
    expected = dict(inv_mass=nodes, bending_stiffness=nodes, external_force=(*nodes, 3), rest_position=(*nodes, 3),
                    stiffness=segments, damping=segments, speed=segments, min_length=segments, max_length=segments)
    assert set(controls) == set(expected)
    for name, shape in expected.items():
        assert controls[name].shape == shape and controls[name].dtype == np.float32, name
    np.testing.assert_array_equal(controls["speed"], 0)
    target = built.options[0].target
    for slot, body, stretch in ((0, first, 0.0), (1, second, 0.1)):
        n = body.count
        rest = np.linalg.norm(np.diff(body.geometry.points, axis=0), axis=1)
        np.testing.assert_allclose(controls["stiffness"][0, slot, :n - 1], material.stiffness / rest, rtol=1e-6)
        np.testing.assert_allclose(controls["damping"][0, slot, :n - 1], material.damping / rest, rtol=1e-6)
        hinge = (np.r_[rest[0], rest] + np.r_[rest, rest[-1]]) / 2
        np.testing.assert_allclose(controls["bending_stiffness"][0, slot, :n], material.bending_stiffness / hinge,
                                   rtol=1e-6)
        payout = rest * (1 + stretch)
        for name in ("min_length", "max_length"):
            np.testing.assert_allclose(controls[name][0, slot, :n - 1], payout, rtol=1e-6)
        np.testing.assert_allclose(target["length"][0, slot, :n - 1], payout, rtol=1e-6)
        np.testing.assert_allclose(controls["rest_position"][0, slot, :n], body.geometry.points, atol=1e-6)
        free = ~body.pin
        mass = 1.0 / controls["inv_mass"][0, slot, :n][free].astype(np.float64)
        np.testing.assert_allclose(controls["external_force"][0, slot, :n][free],
                                   mass[:, None] * np.asarray(GRAVITY), rtol=1e-5)
    np.testing.assert_array_equal(controls["inv_mass"][:, 0, first.count:], 0)   # vacant slots


def test_material_bindings_are_keyed_by_cable_identity(two_cables):
    material, (first, second), _, built = two_cables
    bindings = built.options[0].materials
    assert sorted(bindings) == [0, 1]
    for slot, body in enumerate((first, second)):
        mean = np.linalg.norm(np.diff(body.geometry.points, axis=0), axis=1).mean()
        binding = bindings[slot]
        assert binding.stiffness == 0.0
        assert binding.transient_stiffness == pytest.approx(material.transient_stiffness / mean)
        assert binding.relaxation_time == material.relaxation_time


@pytest.mark.parametrize("stretch", [-0.1, float("inf"), "a lot"])
def test_max_stretch_is_checked(stretch):
    body = _body("rope", 0, LINE, 0.25, max_stretch=stretch)
    with pytest.raises(SceneError, match="max_stretch"):
        build_cable.build([body], _context(_xml(1, 5)))


# ------------------------------------------------------------------------------------------------ refusals

def test_cpu_is_refused():
    body = _body("rope", 0, LINE, 0.25)
    with pytest.raises(SceneError, match="simulator and on trainium"):
        build_cable.build([body], _context(_xml(1, 5), device="reference"))


def test_float64_is_refused():
    body = _body("rope", 0, LINE, 0.25)
    with pytest.raises(SceneError, match="float32"):
        build_cable.build([body], _context(_xml(1, 5), dtype=np.float64))


def test_couple_and_domain_are_refused():
    body = _body("rope", 0, LINE, 0.25)
    coupled = DeformableBody(kind="cable", name="rope", index=0, geometry=body.geometry, material=body.material,
                             couple="all")
    with pytest.raises(SceneError, match="attach="):
        build_cable.build([coupled], _context(_xml(1, 5)))
    boxed = DeformableBody(kind="cable", name="rope", index=0, geometry=body.geometry, material=body.material,
                           domain=((-1, -1, -1), (1, 1, 1)))
    with pytest.raises(SceneError, match="domain"):
        build_cable.build([boxed], _context(_xml(1, 5)))


def test_no_cable_builds_nothing():
    built = build_cable.build([], _context(_xml()))
    assert built.options == () and dict(built.views) == {}


# ------------------------------------------------------------------------------------------------ views

class _Solver:
    """A cable solver stand-in: a committed snapshot and a frame that advances once per step."""

    def __init__(self, snapshot):
        self.snapshot = snapshot
        self.advanced = False
        self.writes = 0

    def committed(self, *names):
        return {name: self.snapshot[name].copy() for name in names}

    read = committed

    def write(self, env_ids=None, **fields):
        if not self.advanced:
            raise RuntimeError("cable frame has not advanced")
        self.advanced = False
        self.writes += 1


def _fake_sim(solver):
    return SimpleNamespace(dtype=np.dtype(np.float32), solver=lambda topic: solver)


def test_views_read_their_row_of_the_committed_snapshot(two_cables):
    _, (first, second), _, built = two_cables
    position = np.arange(3 * 2 * 9 * 3, dtype=np.float32).reshape(3, 2, 9, 3)
    sim = _fake_sim(_Solver({"position": position, "velocity": -position}))
    ids = np.array([2, 0])
    np.testing.assert_array_equal(built.views["first"].positions(sim, ids), position[[2, 0], 0, :first.count])
    np.testing.assert_array_equal(built.views["second"].velocities(sim, ids), -position[[2, 0], 1, :second.count])


def test_after_step_binds_one_frame_per_step(two_cables):
    _, _, _, built = two_cables
    solver = _Solver({})
    sim = _fake_sim(solver)
    for _ in range(3):
        solver.advanced = True                            # a step ran
        for view in built.views.values():
            view.after_step(sim)
        built.views["first"].after_step(sim)
    assert solver.writes == 3


def test_after_step_passes_other_errors_on(two_cables):
    _, _, _, built = two_cables

    class Broken(_Solver):
        def write(self, env_ids=None, **fields):
            raise RuntimeError("something else")

    with pytest.raises(RuntimeError, match="something else"):
        built.views["first"].after_step(_fake_sim(Broken({})))


def test_views_refuse_writes(two_cables):
    _, (first, _), _, built = two_cables
    view = built.views["first"]
    with pytest.raises(NotImplementedError, match="frame target"):
        view.set_positions(None, np.zeros((1, first.count, 3)), np.array([0]))
    with pytest.raises(NotImplementedError, match="frame target"):
        view.set_velocities(None, np.zeros((1, first.count, 3)), np.array([0]))


# ------------------------------------------------------------------------------------------------ attachments

WEIGHT = '<body name="weight" pos="0.2 0 0.5"><freejoint/><geom type="sphere" size="0.05" mass="0.5"/></body>'


def _hanging(attach, material=None):
    line = shapes.Polyline.line((0.2, 0.0, 1.0), (0.2, 0.0, 0.6))
    return _body("rope", 0, line, 0.1, material, pin=[0], attach=attach)


@pytest.mark.parametrize("name", ["load", "weight"])
def test_attach_builds_the_cable_rigid_link(name):
    from neuron_sim.coupling.solver import Options as CouplingOptions

    body = _hanging(((-1, name),))
    context = _context(_xml(1, 5, WEIGHT), roots={"load": ("weight",)})
    built = build_cable.build([body], context)
    assert built.coupled and built.warmup                 # the link needs no work after a step
    options, = built.options
    assert isinstance(options, CouplingOptions) and options.topic == "coupling"
    link, = options.links
    assert link.pair == ("cable", "rigid")
    endpoint, = link.arrays["endpoints"]
    assert endpoint.connection_id == 0 and endpoint.cable_id == 0 and endpoint.end is None
    assert endpoint.rigid_id == 1
    np.testing.assert_allclose(endpoint.anchor, (0.0, 0.0, 0.1), atol=1e-9)
    assert endpoint.coordinate == float(link.arrays["target"]["arc"][0, 0, 4])
    np.testing.assert_allclose(endpoint.coordinate, 0.4, rtol=1e-6)
    material = body.material
    for key, value in (("link_rest_length", 1e-3 * 0.1), ("link_stiffness", material.stiffness / 0.1),
                       ("link_damping", material.damping / 0.1)):
        array = link.arrays[key]
        assert array.shape == (2, 1) and array.dtype == np.float32
        np.testing.assert_allclose(array, value, rtol=1e-5)
    for key in ("inv_mass", "external_force", "rest_position", "stiffness", "damping", "bending_stiffness",
                "speed", "min_length", "max_length"):
        assert key in link.arrays
    view = built.views["rope"]
    assert view.topic == "coupling"
    assert not view.needs_after_step
    with pytest.raises(NotImplementedError, match="coupling"):
        view.set_positions(None, np.zeros((1, body.count, 3)), np.array([0]))


def test_attach_builds_with_no_environments():
    body = _hanging(((-1, "weight"),))
    built = build_cable.build([body], _context(_xml(1, 5, WEIGHT), nenv=0))
    link, = built.options[0].links
    endpoint, = link.arrays["endpoints"]
    np.testing.assert_allclose(endpoint.coordinate, 0.4, rtol=1e-6)
    assert link.arrays["link_rest_length"].shape == (0, 1)


def test_attach_to_the_world_or_an_unknown_body_is_refused():
    context = _context(_xml(1, 5, WEIGHT))
    with pytest.raises(SceneError, match="pin="):
        build_cable.build([_hanging(((-1, "world"),))], context)
    with pytest.raises(SceneError, match="neither an entity nor a body"):
        build_cable.build([_hanging(((-1, "crane"),))], context)


@pytest.mark.parametrize("name", ["gripper", "hand"])
def test_attach_to_a_mocap_body_is_refused(name):
    """A mocap body carries no velocity in the rigid state, so the tether damping would hold it back."""
    mocap = '<body name="gripper" mocap="true" pos="0.2 0 0.5"><geom type="sphere" size="0.05" mass="0.5"/></body>'
    context = _context(_xml(1, 5, mocap), roots={"hand": ("gripper",)})
    with pytest.raises(SceneError, match="mocap"):
        build_cable.build([_hanging(((-1, name),))], context)


@pytest.mark.parametrize("name", ["finger", "fingers"])
def test_attach_to_a_body_fixed_to_a_mocap_body_is_refused(name):
    """A body with no joint under a mocap body has no velocity in the rigid state either."""
    mocap = ('<body name="gripper" mocap="true" pos="0.2 0 0.5"><geom type="sphere" size="0.05" mass="0.5"/>'
             '<body name="finger" pos="0 0 -0.1"><geom type="sphere" size="0.02" mass="0.1"/></body></body>')
    context = _context(_xml(1, 5, mocap), roots={"fingers": ("finger",)})
    assert context.rigid.entities["fingers"] == (context.rigid.bodies[-1].body,)
    with pytest.raises(SceneError, match="fixed to a mocap body"):
        build_cable.build([_hanging(((-1, name),))], context)


def test_attach_needs_an_axial_stiffness():
    body = _hanging(((-1, "weight"),), Cable(stiffness=0.0))
    with pytest.raises(SceneError, match="stiffness"):
        build_cable.build([body], _context(_xml(1, 5, WEIGHT)))


# ------------------------------------------------------------------------------------------------ simulator

@pytest.mark.simulator
def test_a_pinned_cable_hangs_on_the_simulator():
    from neuron_sim.sim import Sim

    steps, nenv = 20, 2
    xml = _xml(1, 6)
    material = Cable(stiffness=50.0, damping=0.5, bending_stiffness=1e-4, linear_density=0.1)
    body = _body("rope", 0, shapes.Polyline.line((0.0, 0.0, 1.0), (0.5, 0.0, 1.0)), 0.1, material, pin=[0])
    assert body.count == 6
    built = build_cable.build([body], _context(xml, nenv=nenv))
    sim = Sim(xml, nenv, "simulator", options=built.options)
    view = built.views["rope"]
    ids = np.arange(nenv)
    start = view.positions(sim, ids)
    np.testing.assert_allclose(start, np.broadcast_to(body.geometry.points, (nenv, 6, 3)), atol=1e-6)
    for _ in range(steps):
        sim.step()
        view.after_step(sim)
        view.after_step(sim)                              # a second call in the same step binds nothing
    np.testing.assert_allclose(sim.read("time")["time"], steps * 0.001, rtol=1e-5)
    end = view.positions(sim, ids)
    velocity = view.velocities(sim, ids)
    assert np.all(np.isfinite(end)) and np.all(np.isfinite(velocity))
    np.testing.assert_array_equal(end[:, 0], start[:, 0])                  # the pinned node stays
    assert np.all(end[:, -1, 2] < start[:, -1, 2] - 5e-4)                  # the free end falls
    assert np.all(velocity[:, -1, 2] < 0)
    np.testing.assert_allclose(end[0], end[1], atol=1e-6)                  # equal environments stay equal
    rest = np.linalg.norm(np.diff(body.geometry.points, axis=0), axis=1)
    stretch = np.linalg.norm(np.diff(end, axis=1), axis=-1) / rest
    assert np.all(stretch < 1.01)                                          # held near the rest length
