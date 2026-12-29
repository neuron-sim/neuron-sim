"""Cloth builder: geometry, node masses, the cloth model and Options, weight, refusals, attachments and views."""

from math import pi

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim.deformables import build_cloth, rigid_surfaces, samplers
from neuron_sim.deformables.bodies import BuildContext, DeformableBody, select
from neuron_sim.deformables.materials import Cloth
from neuron_sim.deformables.shapes import Box, Mesh, Placement, Polyline, Sheet
from neuron_sim.errors import SceneError, ShapeError
from neuron_sim.ops.operator import Use

XML = """<mujoco>
  <option timestep="0.001"/>
  <worldbody>
    <body name="post" pos="2 0 0"><geom type="box" size=".1 .1 .1"/></body>
    <body name="bar" pos="0 .12 1"><freejoint/><geom type="box" size=".2 .02 .02" mass="1"/></body>
    <body name="target" mocap="true" pos="0 1 1"><geom type="sphere" size=".05" contype="0" conaffinity="0"/></body>
  </worldbody>
</mujoco>"""
STEP_XML = """<mujoco><option timestep="0.001"/>
<worldbody><body name="slider"><joint type="slide" axis="1 0 0"/><geom size="0.1" mass="1"/></body></worldbody>
</mujoco>"""
WEIGHTLESS = XML.replace('<option timestep="0.001"/>', '<option timestep="0.001" gravity="0 0 0"/>')
SOFT = Cloth(youngs_modulus=50.0, bending_stiffness=1e-6)


def _context(xml=XML, *, nenv=2, device="reference", dtype=np.float32):
    model = mujoco.MjModel.from_xml_string(xml)
    rigid = rigid_surfaces.scan(model, {"rail": ("bar",)} if xml != STEP_XML else {})
    return BuildContext(model, rigid, nenv, device, np.dtype(dtype), float(model.opt.timestep),
                        np.array(model.opt.gravity, dtype=np.float64), rigid.integrator)


def _body(name="sheet", index=0, *, material=SOFT, shape=None, resolution=0.05, pos=(0.0, 0.0, 1.0), pin=None,
          attach=(), velocity=(0.0, 0.0, 0.0), **options):
    shape = Sheet((0.2, 0.2)) if shape is None else shape
    geometry = build_cloth.make_geometry(("shape", shape), material, Placement(pos=pos), resolution=resolution,
                                         sampler="grid", seed=0, options=options)
    pinned = None if pin is None else select(pin, geometry.points, "pin")
    tied = tuple((select(selector, geometry.points, "attach"), target) for selector, target in attach)
    return DeformableBody("cloth", name, index, geometry, material, velocity=velocity, pin=pinned, attach=tied,
                          options=options)


def _area(geometry):
    corners = np.asarray(geometry.points)[np.asarray(geometry.faces)]
    return 0.5 * np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)


# ------------------------------------------------------------------------------------------------ contract

def test_builder_contract():
    assert build_cloth.KIND == "cloth"
    assert build_cloth.MATERIALS == (Cloth,)
    assert dict(build_cloth.OPTIONS) == {"weight": True}
    assert build_cloth.SOURCES == ("shape", "mesh")
    assert build_cloth.numerics([_body()], _context()) == {}
    assert build_cloth.build([], _context()).options == ()


# ------------------------------------------------------------------------------------------------ geometry

def test_sheet_geometry_is_placed():
    surface = build_cloth.make_geometry(("shape", Sheet((0.2, 0.1))), Cloth(), Placement(pos=(1, 2, 3)),
                                        resolution=0.05, sampler="grid", seed=0, options={})
    assert isinstance(surface, samplers.Surface)
    assert surface.points.shape == (15, 3) and surface.faces.shape == (16, 3)
    assert_allclose(surface.points[:, 2], 3.0)
    assert_allclose(surface.points.min(0)[:2], (0.9, 1.95))
    assert_allclose(surface.points.max(0)[:2], (1.1, 2.05))


def test_default_resolution_is_a_twentieth_of_the_extent():
    surface = build_cloth.make_geometry(("shape", Sheet((1.0, 0.5))), Cloth(), Placement(), resolution=None,
                                        sampler="grid", seed=0, options={})
    assert len(surface.points) == 21 * 11


def test_resolution_is_a_world_edge_length_under_a_scale():
    sheet = Sheet((0.4, 0.2))
    surface = build_cloth.make_geometry(("shape", sheet), Cloth(), Placement(scale=2.0), resolution=0.2,
                                        sampler="grid", seed=0, options={})
    local = samplers.surface_mesh(sheet, 0.1)
    assert_allclose(surface.points, 2.0 * local.points)
    assert_array_equal(surface.faces, local.faces)
    assert len(surface.points) == 5 * 3


def test_closed_shell_and_mesh_sources():
    shell = build_cloth.make_geometry(("shape", Box((0.2, 0.2, 0.2))), Cloth(), Placement(), resolution=0.1,
                                      sampler="grid", seed=0, options={})
    assert len(shell.edges) * 2 == len(shell.faces) * 3          # closed: every edge in two triangles
    square = Mesh([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 1, 2], [0, 2, 3]])
    sheet = build_cloth.make_geometry(("mesh", square), Cloth(), Placement(), resolution=None, sampler=None,
                                      seed=0, options={})
    assert sheet.points.shape == (4, 3) and sheet.faces.shape == (2, 3)


@pytest.mark.parametrize("source, match", [
    (("file", "beam.msh"), "tetrahedral files"),
    (("shape", Polyline.line((0, 0, 0), (1, 0, 0))), "cable"),
    (("shape", object()), "Sheet, a solid primitive or a Mesh"),
])
def test_unsupported_sources_refused(source, match):
    with pytest.raises(SceneError, match=match):
        build_cloth.make_geometry(source, Cloth(), Placement(), resolution=0.1, sampler="grid", seed=0, options={})


def test_particle_sampler_and_bad_resolution_refused():
    with pytest.raises(SceneError, match="particle kinds"):
        build_cloth.make_geometry(("shape", Sheet((1, 1))), Cloth(), Placement(), resolution=0.1,
                                  sampler="poisson", seed=0, options={})
    with pytest.raises(SceneError, match="resolution"):
        build_cloth.make_geometry(("shape", Sheet((1, 1))), Cloth(), Placement(), resolution=-1.0,
                                  sampler="grid", seed=0, options={})


def test_inconsistent_winding_refused():
    flipped = Mesh([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 1, 2], [0, 3, 2]])
    with pytest.raises(SceneError, match="wound the same way"):
        build_cloth.make_geometry(("mesh", flipped), Cloth(), Placement(), resolution=None, sampler="grid",
                                  seed=0, options={})


def test_bowtie_vertex_refused():
    bowtie = Mesh([[0, 0, 0], [1, 0, 0], [1, 1, 0], [-1, 0, 0], [-1, -1, 0]], [[0, 1, 2], [0, 3, 4]])
    with pytest.raises(SceneError, match="split that vertex"):
        build_cloth.make_geometry(("mesh", bowtie), Cloth(), Placement(), resolution=None, sampler="grid",
                                  seed=0, options={})


# ------------------------------------------------------------------------------------------------ model

def test_node_mass_capacity_and_state():
    material = Cloth(areal_density=0.3)
    body = _body(material=material, pin=lambda p: p[:, 1] > 0.099, velocity=(0.0, 0.0, 0.5))
    built = build_cloth.build([body], _context(nenv=3))
    options, = built.options
    assert options.topic == "cloth" and not built.coupled
    model, state = options.panel, options.state
    count = body.count
    assert model.nnode == count and model.nface == len(body.geometry.faces)
    assert state.nenv == 3 and state.dtype == np.float32
    assert_array_equal(state.count, [count] * 3)
    assert_array_equal(state.env_id, [0, 1, 2])
    assert_allclose(state.mass.sum(axis=1), material.areal_density * 0.2 * 0.2, rtol=1e-5)
    expected = np.zeros(count)
    np.add.at(expected, body.geometry.faces, (material.areal_density * _area(body.geometry) / 3)[:, None])
    assert_allclose(state.mass[0], expected, rtol=1e-5)
    assert_array_equal(state.fixed[0], body.pin)
    assert_allclose(state.position[1], body.geometry.points.astype(np.float32))
    assert_allclose(state.velocity[0, ~body.pin], [[0.0, 0.0, 0.5]] * int((~body.pin).sum()))
    assert not state.velocity[0, body.pin].any()
    assert not state.rest_angle.any()                              # a flat sheet rests flat


def test_options_keywords_and_weight_term():
    material = Cloth(youngs_modulus=800.0, poisson_ratio=0.25, areal_density=0.4, bending_stiffness=2e-4,
                     damping=0.1, air_density=1.2, drag_normal=0.9, drag_tangent=0.05)
    options, = build_cloth.build([_body(material=material)], _context()).options
    lam, mu = 800.0 * 0.25 / (1 - 0.25 ** 2), 800.0 / (2 * 1.25)
    assert set(options.material) == {"lame_lambda", "lame_mu", "bending_stiffness", "damping", "density",
                                     "normal_coeff", "tangent_coeff"}
    assert_allclose([options.material["lame_lambda"], options.material["lame_mu"]], [lam, mu])
    assert options.material["bending_stiffness"] == 2e-4 and options.material["damping"] == 0.1
    assert options.material["density"] == 1.2
    assert (options.material["normal_coeff"], options.material["tangent_coeff"]) == (0.9, 0.05)
    assert options.terms == (Use("cloth_mass_load", density=0.4, acceleration=(0.0, 0.0, -9.81),
                                 traction=(0.0, 0.0, 0.0)),)


def test_no_weight_term_without_weight_or_gravity():
    options, = build_cloth.build([_body(weight=False)], _context()).options
    assert options.terms == ()
    options, = build_cloth.build([_body()], _context(WEIGHTLESS)).options
    assert options.terms == ()


def test_two_bodies_share_one_model():
    light = _body("light", 0, material=Cloth(areal_density=0.2))
    heavy = _body("heavy", 1, material=Cloth(areal_density=0.5), pos=(1.0, 0.0, 1.0), weight=False)
    built = build_cloth.build([light, heavy], _context())
    options, = built.options
    assert options.panel.nnode == light.count + heavy.count
    sums = [options.state.mass[0, :light.count].sum(), options.state.mass[0, light.count:].sum()]
    assert_allclose(sums, [0.2 * 0.04, 0.5 * 0.04], rtol=1e-5)
    term, = options.terms
    density = term.options()["density"]
    nlight = len(light.geometry.faces)
    assert density == (0.2,) * nlight + (0.0,) * len(heavy.geometry.faces)
    assert_array_equal(built.views["light"].vertices, np.arange(light.count))
    assert_array_equal(built.views["heavy"].vertices, light.count + np.arange(heavy.count))


def test_different_step_values_refused():
    first = _body("a", 0, material=Cloth(youngs_modulus=100.0))
    second = _body("b", 1, material=Cloth(youngs_modulus=200.0), pos=(1.0, 0.0, 1.0))
    with pytest.raises(SceneError, match="youngs_modulus"):
        build_cloth.build([first, second], _context())


def test_curved_shell_rests_in_its_shape():
    shell = _body(shape=Box((0.2, 0.2, 0.2)), resolution=0.1, weight=False)
    options, = build_cloth.build([shell], _context()).options
    assert np.abs(options.state.rest_angle).max() > 1.0           # box edges fold by about pi / 2


# ------------------------------------------------------------------------------------------------ refusals

def test_weight_on_trainium_builds_the_load_term():
    """Until 2026-12-28 a cloth with weight was refused on trainium; the cloth solver takes the load term there
    (tests/api/deformables/test_trainium_materials.py steps it)."""
    on_cpu, = build_cloth.build([_body()], _context()).options
    options, = build_cloth.build([_body()], _context(device="trn")).options
    assert options.terms == on_cpu.terms and len(options.terms) == 1
    options, = build_cloth.build([_body(weight=False)], _context(device="trn")).options
    assert options.terms == ()


def test_float64_refused():
    with pytest.raises(SceneError, match="float32"):
        build_cloth.build([_body()], _context(dtype=np.float64))


def test_bad_weight_option_refused():
    with pytest.raises(SceneError, match="weight"):
        build_cloth.build([_body(weight="yes")], _context())


# ------------------------------------------------------------------------------------------------ attach

EDGE = ((-1.0, 0.099, 0.0), (1.0, 1.0, 2.0))


def test_attach_with_weight_refused():
    with pytest.raises(SceneError, match="weight=False"):
        build_cloth.build([_body(attach=[(EDGE, "bar")])], _context())


@pytest.mark.parametrize("target, match", [("post", "fixed to the world"), ("target", "mocap"),
                                           ("nothing", "neither an entity nor a body")])
def test_attach_targets_refused(target, match):
    with pytest.raises(SceneError, match=match):
        build_cloth.build([_body(attach=[(EDGE, target)], weight=False)], _context())


WELDED = XML.replace(
    '<body name="target" mocap="true" pos="0 1 1"><geom type="sphere" size=".05" contype="0" conaffinity="0"/></body>',
    '<body name="target" mocap="true" pos="0 1 1"><geom type="sphere" size=".05" contype="0" conaffinity="0"/>'
    '<body name="grip" pos="0 0 -.1"><geom type="sphere" size=".05" mass=".2"/></body></body>')


def test_attach_to_a_body_fixed_to_a_mocap_body_is_refused():
    """A body with no joint under a mocap body has no velocity in the rigid state, as the mocap body itself."""
    assert WELDED != XML
    with pytest.raises(SceneError, match="fixed to a mocap body"):
        build_cloth.build([_body(attach=[(EDGE, "grip")], weight=False)], _context(WELDED))
    model = mujoco.MjModel.from_xml_string(WELDED)
    rigid = rigid_surfaces.scan(model, {"hand": ("target",)})
    context = BuildContext(model, rigid, 2, "reference", np.dtype(np.float32), float(model.opt.timestep),
                           np.array(model.opt.gravity, dtype=np.float64), rigid.integrator)
    with pytest.raises(SceneError, match="no body that moves with mass"):
        build_cloth.build([_body(attach=[(EDGE, "hand")], weight=False)], context)


@pytest.mark.parametrize("target", ["bar", "rail"])
def test_attach_builds_the_cloth_rigid_link(target):
    context = _context()
    body = _body(attach=[(EDGE, target)], weight=False)
    built = build_cloth.build([body], context)
    assert built.coupled
    options, = built.options
    link, = options.links
    assert options.topic == "coupling" and link.pair == ("cloth", "rigid")
    assert link.arrays["snapshot"].nenv == 2 and link.arrays["mesh"].nnode == body.count
    tied = np.flatnonzero(select(EDGE, body.geometry.points, "attach"))
    table = link.arrays["attachments"]
    bar = mujoco.mj_name2id(context.mjmodel, mujoco.mjtObj.mjOBJ_BODY, "bar")
    assert table["active"].shape == (2, len(tied)) and table["active"].all()
    assert_array_equal(table["body"], [bar] * len(tied))
    assert_allclose(table["weights"].sum(axis=1), 1.0)
    data = mujoco.MjData(context.mjmodel)
    mujoco.mj_forward(context.mjmodel, data)
    rotation = data.xmat[bar].reshape(3, 3)
    anchors = data.xipos[bar] + table["local_offset"] @ rotation.T
    faces = link.arrays["mesh"].binding.initial.faces
    corner = np.argmax(table["weights"], axis=1)
    vertices = faces[table["attachment_face"], corner]
    assert_array_equal(np.sort(vertices), tied)
    assert_allclose(anchors, body.geometry.points[vertices], atol=1e-6)
    omega = 2 * pi / (build_cloth.ATTACHMENT_PERIOD * context.timestep)
    mass = link.arrays["snapshot"].mass[0, vertices]
    stiffness, damping = np.asarray(table["stiffness"]), np.asarray(table["damping"])
    assert np.all(stiffness > 0) and np.all(stiffness <= mass * omega ** 2 * (1 + 1e-5))
    assert_allclose(damping ** 2, 4 * stiffness * (stiffness / omega ** 2), rtol=1e-4)
    view = built.views["sheet"]
    assert view.topic == "coupling"


# ------------------------------------------------------------------------------------------------ views

class _Solver:
    def __init__(self, state, device):
        self.state, self.device, self.written = state, device, None

    def read(self, *names, env_ids=None):
        ids = slice(None) if env_ids is None else np.asarray(env_ids)
        return {name: self.state[name][ids] for name in names}

    def write(self, env_ids=None, **fields):
        self.written = env_ids, fields


class _Sim:
    dtype = np.dtype(np.float32)

    def __init__(self, state, device="reference", topic="cloth"):
        self._device = device
        self._solver = _Solver(state, device)
        self._topic = topic

    def solver(self, topic):
        assert topic == self._topic
        return self._solver


def _shuffled_state(nenv=2, nvertex=5):
    """Node slots in a different order per environment: slot s of row r holds vertex order[r][s]."""
    order = np.array([[4, 2, 0, 1, 3], [1, 0, 3, 4, 2]])[:nenv]
    vertex = np.arange(nvertex, dtype=np.float32)
    position = np.stack([np.stack([vertex[row], 10 + vertex[row], 100 * (r + 1) + vertex[row]], -1)
                         for r, row in enumerate(order)])
    node_id = np.stack([order, np.zeros_like(order)], -1).astype(np.int32)
    return {"position": position, "velocity": -position, "node_id": node_id,
            "count": np.full(nenv, nvertex, np.int32)}


def test_view_maps_vertices_by_node_key():
    state = _shuffled_state()
    view = build_cloth.ClothView("cloth", [1, 3], 5)
    sim = _Sim(state)
    positions = view.positions(sim, np.array([0, 1]))
    assert positions.dtype == np.float32 and positions.shape == (2, 2, 3)
    assert_array_equal(positions[:, :, 0], [[1, 3], [1, 3]])
    assert_array_equal(positions[:, :, 2], [[101, 103], [201, 203]])
    assert_array_equal(view.velocities(sim, np.array([1]))[0, :, 0], [-1, -3])


def test_view_reads_the_coupling_fields():
    state = {"cloth_" + name: value for name, value in _shuffled_state().items()}
    view = build_cloth.ClothView("coupling", [0, 4], 5)
    positions = view.positions(_Sim(state, topic="coupling"), np.array([1]))
    assert_array_equal(positions[0, :, 0], [0, 4])
    with pytest.raises(NotImplementedError, match="cloth-rigid link"):
        view.set_positions(_Sim(state, "trn", "coupling"), np.zeros((1, 2, 3), np.float32), np.array([1]))


def test_view_writes_positions_on_trainium_only():
    view = build_cloth.ClothView("cloth", [1, 3], 5)
    with pytest.raises(NotImplementedError, match="trainium only"):
        view.set_positions(_Sim(_shuffled_state()), np.zeros((1, 2, 3), np.float32), np.array([0]))
    with pytest.raises(NotImplementedError, match="velocity="):
        view.set_velocities(_Sim(_shuffled_state()), np.zeros((1, 2, 3), np.float32), np.array([0]))
    sim = _Sim(_shuffled_state(), "trn")
    with pytest.raises(ShapeError):
        view.set_positions(sim, np.zeros((1, 3, 3), np.float32), np.array([0]))
    target = np.full((1, 2, 3), 7.0, np.float32)
    view.set_positions(sim, target, np.array([1]))
    ids, fields = sim._solver.written
    assert_array_equal(ids, [1])
    whole = fields["position"]
    assert whole.dtype == np.float32 and whole.shape == (1, 5, 3)
    assert_array_equal(whole[0, [0, 2]], 7.0)                      # row 1 keeps vertex 1 in slot 0, 3 in slot 2
    assert_array_equal(whole[0, [1, 3, 4], 0], [0, 4, 2])


# ------------------------------------------------------------------------------------------------ steps

def _stepped(steps, **options):
    from neuron_sim.sim import Sim

    body = _body(pin=lambda p: p[:, 1] > 0.099, **options)
    built = build_cloth.build([body], _context(STEP_XML))
    sim = Sim(STEP_XML, 2, "cpu", options=built.options)
    view, ids = built.views["sheet"], np.arange(2)
    start = view.positions(sim, ids)
    for _ in range(steps):
        sim.step(1)
    return body, start, view.positions(sim, ids), view.velocities(sim, ids)


def test_sheet_pinned_on_one_edge_falls_on_the_free_side():
    body, start, end, velocity = _stepped(50)
    assert_allclose(start, np.broadcast_to(body.geometry.points.astype(np.float32), start.shape))
    pinned, free = body.pin, body.geometry.points[:, 1] < -0.099
    assert_array_equal(end[:, pinned], start[:, pinned])
    assert np.all(end[:, free, 2] < start[:, free, 2] - 1e-3)
    assert np.all(velocity[:, free, 2] < 0)
    assert_allclose(end[0], end[1])                                # every environment starts alike


def test_weightless_sheet_stays_still():
    _, start, end, velocity = _stepped(50, weight=False)
    assert_allclose(end, start, atol=1e-6)
    assert_allclose(velocity, 0.0, atol=1e-6)
