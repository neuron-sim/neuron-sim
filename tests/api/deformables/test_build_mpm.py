"""The MPM builder: geometry, numerics, the frame, boundary planes, the force-free link and refusals.

``Scene.add_deformable`` is not used here: ``_scene`` runs the path ``Scene.build`` takes (probe compile,
``numerics``, final compile with those numerics, ``build``, ``Sim``) directly on MJCF text.
"""

import math

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import neuron_sim as ns
from neuron_sim.deformables import build_mpm, materials, rigid_surfaces, shapes
from neuron_sim.deformables.bodies import BuildContext, DeferredOptions, DeformableBody, SliceView
from neuron_sim.errors import SceneError
from neuron_sim.ops.operator import Use
from neuron_sim.sim import Sim, device_code

GROUND = '<geom name="ground" type="plane" size="0 0 0.05" friction="0.7 0.005 0.0001"/>'
PARKED = ('<body name="parked" pos="5 0 1"><joint type="slide" axis="1 0 0"/>'
          '<geom size="0.01" mass="0.1" contype="0" conaffinity="0"/></body>')
CRATE = ('<body name="crate" pos="0 0 0.05"><freejoint/>'
         '<geom name="crate" type="box" size="0.05 0.05 0.05" mass="1"/></body>')
ROCK = ('<body name="rock" pos="0 0 0.05"><freejoint/>'
        '<geom name="rock" type="mesh" mesh="tetra" mass="1"/></body>')
TETRA = '<mesh name="tetra" vertex="0 0 0  0.1 0 0  0 0.1 0  0 0 0.1"/>'
EULER = 'timestep="0.001" integrator="Euler"'
DOMAIN = ((-0.2, -0.2, 0.0), (0.2, 0.2, 0.4))


def _xml(world, numerics=None, option=EULER, asset=""):
    custom = ""
    if numerics:
        rows = "".join(f'<numeric name="{name}" data="{" ".join(f"{value:.17g}" for value in data)}"/>'
                       for name, data in numerics.items())
        custom = f"<custom>{rows}</custom>"
    asset = f"<asset>{asset}</asset>" if asset else ""
    return f"<mujoco><option {option}/>{asset}{custom}<worldbody>{world}</worldbody></mujoco>"


def _context(model, nenv=1, device="reference", dtype=np.float32, entities=None):
    rigid = rigid_surfaces.scan(model, entities or {})
    return BuildContext(mjmodel=model, rigid=rigid, nenv=nenv, device=device, dtype=np.dtype(dtype),
                        timestep=rigid.timestep, gravity=np.array(rigid.gravity), integrator=rigid.integrator)


def _body(shape=None, material=None, *, pos=(0.0, 0.0, 0.2), resolution=0.025, name="jelly", index=0,
          domain=DOMAIN, **fields):
    material = materials.MpmElastic(youngs_modulus=1e5) if material is None else material
    shape = shapes.Box((0.1, 0.1, 0.1)) if shape is None else shape
    geometry = build_mpm.make_geometry(("shape", shape), material, shapes.Placement(pos=pos), resolution=resolution,
                                       sampler="grid", seed=0, options=build_mpm.OPTIONS)
    return DeformableBody(kind="mpm", name=name, index=index, geometry=geometry, material=material, domain=domain,
                          **fields)


def _probe(bodies, world=GROUND + PARKED, *, nenv=1, device="cpu", option=EULER, asset="", entities=None):
    model = mujoco.MjModel.from_xml_string(_xml(world, option=option, asset=asset))
    return _context(model, nenv, device_code(device), entities=entities)


def _scene(bodies, world=GROUND + PARKED, *, nenv=1, device="cpu", option=EULER):
    """Probe compile, numerics, final compile, build and Sim, as ``Scene.build`` does."""
    numerics = build_mpm.numerics(bodies, _probe(bodies, world, nenv=nenv, device=device, option=option))
    model = mujoco.MjModel.from_xml_string(_xml(world, numerics, option))
    built = build_mpm.build(bodies, _context(model, nenv, device_code(device)))
    sim = Sim(model, nenv, device, options=built.options)
    return sim, built, numerics


def _positions(sim, built, name="jelly"):
    return built.views[name].positions(sim, np.arange(sim.nenv))


# --------------------------------------------------------------------------------------------- geometry

def test_contract():
    assert build_mpm.KIND == "mpm"
    assert build_mpm.MATERIALS[0] is materials.MpmElastic
    assert set(build_mpm.MATERIALS) == {materials.MpmElastic, materials.MpmLiquid, materials.MpmPlastic,
                                        materials.MpmSand}
    assert dict(build_mpm.OPTIONS) == {"grid_spacing": None, "wall_friction": 0.3}
    assert build_mpm.CONTACT_BAND == 1.5
    assert build_mpm.SOURCES == ("shape", "mesh", "points")


def test_default_resolution_is_an_eighth_of_the_smallest_extent():
    placement = shapes.Placement(pos=(1.0, 2.0, 3.0))
    record = build_mpm.make_geometry(("shape", shapes.Box((0.4, 0.2, 0.8))), materials.MpmElastic(), placement,
                                     resolution=None, sampler="grid", seed=0, options={})
    assert record.spacing == pytest.approx(0.2 / 8)
    assert_allclose(record.volume.sum(), 0.4 * 0.2 * 0.8, rtol=1e-9)
    assert_allclose(record.points.mean(axis=0), (1.0, 2.0, 3.0), atol=1e-9)


def test_resolution_is_the_world_spacing_under_a_scale():
    placement = shapes.Placement(scale=2.0)
    record = build_mpm.make_geometry(("shape", shapes.Sphere(0.1)), materials.MpmElastic(), placement,
                                     resolution=0.04, sampler="grid", seed=0, options={})
    assert record.spacing == pytest.approx(0.04)
    assert np.linalg.norm(record.points, axis=1).max() <= 0.2


def test_mesh_source_is_filled():
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float) * 0.2
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    record = build_mpm.make_geometry(("mesh", (vertices, faces)), materials.MpmElastic(), shapes.Placement(),
                                     resolution=0.02, sampler="grid", seed=0, options={})
    assert len(record.points) > 0
    assert np.all(record.points.sum(axis=1) <= 0.2 + 1e-12)


@pytest.mark.parametrize("source", [("shape", shapes.Sheet((1.0, 1.0))), ("file", "beam.msh")])
def test_make_geometry_refuses_non_solids(source):
    with pytest.raises(SceneError):
        build_mpm.make_geometry(source, materials.MpmElastic(), shapes.Placement(), resolution=0.1,
                                sampler="grid", seed=0, options={})


# --------------------------------------------------------------------------------------------- grid and numerics

def test_grid_reaches_one_cell_beyond_the_domain():
    body = _body()
    grid = build_mpm.grid_of([body])
    assert grid.spacing == pytest.approx(2 * body.geometry.spacing)
    assert_allclose(grid.lower, DOMAIN[0])
    assert np.all(grid.upper >= np.asarray(DOMAIN[1]) - 1e-12)
    assert_allclose(grid.origin, grid.lower - grid.spacing)
    cells = np.round((grid.upper - grid.lower) / grid.spacing).astype(int)
    assert grid.shape == tuple(int(count) + 3 for count in cells)
    nodes = grid.positions()
    assert nodes.shape == (grid.nnode, 3)
    assert_allclose(nodes[0], grid.origin)
    assert_allclose(nodes[1] - nodes[0], (0.0, 0.0, grid.spacing))          # z fastest


def test_default_domain_surrounds_the_body():
    body = _body(domain=None, pos=(0.0, 0.0, 1.0))
    grid = build_mpm.grid_of([body])
    # The body's bounds are the volume its particles stand for: centres grown by half a particle spacing.
    half = 0.5 * body.geometry.spacing
    low, high = body.geometry.points.min(axis=0) - half, body.geometry.points.max(axis=0) + half
    margin = np.maximum(0.5 * (high - low), 4 * grid.spacing)
    assert_allclose(grid.lower, low - margin)
    # With the default spacing (two particle spacings) no particle lies on a node: all sit a quarter cell off.
    offset = ((body.geometry.points - grid.origin) / grid.spacing) % 1.0
    assert_allclose(np.minimum(offset, 1.0 - offset), 0.25, atol=1e-9)
    assert np.all(grid.upper >= high + margin - 1e-12)


def test_grid_spacing_option():
    body = _body(options={"grid_spacing": 0.04})
    assert build_mpm.grid_of([body]).spacing == 0.04


def test_numerics_standalone():
    body = _body()
    context = _probe([body])
    numerics = build_mpm.numerics([body], context)
    grid = build_mpm.grid_of([body])
    planes = build_mpm.boundary_planes([body], context, grid)
    assert numerics == {
        "mpm_nparticle": (float(body.count),),
        "mpm_grid_shape": tuple(float(size) for size in grid.shape),
        "mpm_nneighbor": (8.0,),
        "mpm_nplane": (float(planes.count),),
        "mpm_mass_floor": (numerics["mpm_mass_floor"][0],),
    }
    assert planes.count == 7                                                  # six walls and the ground


def test_mass_floor_is_the_square_of_the_cfl_number_in_particle_masses():
    # E = 1e5, nu = 0.2, rho = 1000: P-wave modulus lambda + 2 mu = 1.111e5 Pa, c = 10.54 m/s; dt = 1e-3 s
    # (EULER), h = 0.05 m: CFL 0.2108, so the floor is 0.0444 of a particle's mass.
    body = _body()
    numerics = build_mpm.numerics([body], _probe([body]))
    lam, mu = materials.lame(1e5, 0.2)
    spacing = build_mpm.grid_of([body]).spacing
    mass = 1000.0 * body.geometry.spacing ** 3
    cfl = math.sqrt((lam + 2 * mu) / 1000.0) * 1e-3 / spacing
    assert numerics["mpm_mass_floor"][0] == pytest.approx(cfl ** 2 * mass, rel=1e-12)
    assert numerics["mpm_mass_floor"][0] / mass == pytest.approx(0.0444, abs=1e-4)
    # a liquid's floor takes the bulk modulus
    liquid = _body(material=materials.MpmLiquid(bulk_modulus=2e5))
    floor = build_mpm.numerics([liquid], _probe([liquid]))["mpm_mass_floor"][0]
    assert floor == pytest.approx(2e5 * body.geometry.spacing ** 3 * (1e-3 / spacing) ** 2, rel=1e-12)


def test_two_bodies_share_one_grid_and_own_their_slices():
    first = _body(name="a", index=0, pos=(-0.1, 0.0, 0.2))
    second = _body(name="b", index=1, pos=(0.1, 0.0, 0.2), shape=shapes.Sphere(0.04))
    numerics = build_mpm.numerics([first, second], _probe([first, second]))
    assert numerics["mpm_nparticle"] == (float(first.count + second.count),)
    built = build_mpm.build([first, second], _context(mujoco.MjModel.from_xml_string(
        _xml(GROUND + PARKED, numerics))))
    assert_array_equal(built.views["a"].index[:, -1], np.arange(first.count))
    assert_array_equal(built.views["b"].index[:, -1], np.arange(first.count, first.count + second.count))


# --------------------------------------------------------------------------------------------- planes

def test_boundary_planes_walls_and_ground():
    body = _body(options={"wall_friction": 0.4})
    grid = build_mpm.grid_of([body])
    planes = build_mpm.boundary_planes([body], _probe([body]), grid)
    assert planes.names[:6] == tuple(f"domain wall {side}" for side in ("-x", "+x", "-y", "+y", "-z", "+z"))
    assert_allclose(planes.normal[:6], [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])
    assert_allclose(planes.point[4], grid.lower)
    assert_allclose(planes.point[5], grid.upper)
    assert_allclose(planes.friction[:6], 0.4)
    assert planes.names[6] == "plane geom 'ground'"
    assert_allclose(planes.normal[6], (0, 0, 1), atol=1e-12)
    assert_allclose(planes.point[6], (0, 0, 0), atol=1e-12)
    assert planes.friction[6] == pytest.approx(0.7)
    assert_array_equal(planes.distance, 0)


def test_ground_below_the_domain_is_not_a_plane_and_warns():
    body = _body(pos=(0.0, 0.0, 0.7), domain=((-0.2, -0.2, 0.5), (0.2, 0.2, 0.9)))
    context = _probe([body])
    assert build_mpm.numerics([body], context)["mpm_nplane"] == (6.0,)
    with pytest.warns(UserWarning, match="below the MPM domain"):
        build_mpm.build([body], context)


def test_body_below_the_ground_is_refused():
    body = _body(pos=(0.0, 0.0, -0.1), domain=((-0.2, -0.2, -0.3), (0.2, 0.2, 0.3)))
    with pytest.raises(SceneError, match="below the plane"):
        build_mpm.numerics([body], _probe([body]))


def test_domain_behind_the_ground_is_refused():
    body = _body(pos=(0.0, 0.0, -0.75), domain=((-0.2, -0.2, -1.0), (0.2, 0.2, -0.5)))
    with pytest.raises(SceneError, match="wholly behind"):
        build_mpm.numerics([body], _probe([body]))


def test_unfelt_rigid_geoms_warn():
    body = _body()
    table = '<geom name="table" type="box" pos="0 0 0.05" size="0.1 0.1 0.01"/>'
    with pytest.warns(UserWarning, match="pass through"):
        build_mpm.build([body], _probe([body], GROUND + PARKED + table))


# --------------------------------------------------------------------------------------------- frame

def test_frame_is_complete():
    body = _body(velocity=(0.0, 0.5, 0.0))
    sim, built, numerics = _scene([body], nenv=2)
    option, = built.options
    assert isinstance(option, DeferredOptions) and option.topic == "mpm" and not built.coupled
    layout = ns.mpm.layout(sim)
    dims = layout.dimensions
    assert (dims.nparticle, tuple(map(float, dims.grid_shape)), dims.nneighbor, dims.nplane) == (
        numerics["mpm_nparticle"][0], numerics["mpm_grid_shape"], 8, numerics["mpm_nplane"][0])
    state = option.real.state
    assert state.keys() == layout.shapes.keys()
    for name, shape in layout.shapes.items():
        assert state[name].shape == shape and state[name].dtype == layout.dtypes[name], name
    assert_allclose(state["deformation_gradient"], np.broadcast_to(np.eye(3), state["deformation_gradient"].shape))
    assert_array_equal(state["volume_ratio"], 1)
    assert_array_equal(state["plastic_ratio"], 1)
    assert_array_equal(state["affine"], 0)
    assert_array_equal(state["external_force"], 0)
    assert state["particle_valid"].all() and state["enabled"].all()
    assert_array_equal(state["env_id"], [0, 1])
    assert_array_equal(state["particle_id"], np.broadcast_to(np.arange(body.count), (2, body.count)))
    assert_allclose(state["particle_velocity"], np.broadcast_to((0.0, 0.5, 0.0), (2, body.count, 3)))
    grid = build_mpm.grid_of([body])
    assert_allclose(state["grid_position"][0], grid.positions(), atol=1e-6)
    lam, mu = materials.lame(1e5, 0.2)
    assert_allclose(state["lame_lambda"], lam, rtol=1e-6)
    assert_allclose(state["shear_modulus"], mu, rtol=1e-6)


def test_mass_is_density_times_volume():
    material = materials.MpmElastic(youngs_modulus=1e5, density=1200.0)
    body = _body(shapes.Box((0.1, 0.1, 0.1)), material)
    sim, built, _ = _scene([body])
    state = built.options[0].real.state
    assert_allclose(state["particle_mass"].sum(axis=1), 1200.0 * 0.1 ** 3, rtol=1e-5)
    assert_allclose(state["reference_volume"].sum(axis=1), 0.1 ** 3, rtol=1e-5)
    read = sim.solver("mpm").read("particle_mass")["particle_mass"]
    assert_allclose(read, state["particle_mass"])


def test_view_reads_and_writes_the_body():
    body = _body()
    sim, built, _ = _scene([body], nenv=2)
    view = built.views["jelly"]
    assert isinstance(view, SliceView) and view.topic == "mpm" and view.write == "solver"
    assert_allclose(_positions(sim, built), np.broadcast_to(body.geometry.points, (2, body.count, 3)), atol=1e-6)
    moved = view.velocities(sim, np.array([1]))
    moved[...] = (0.0, 0.0, 1.0)
    view.set_velocities(sim, moved, np.array([1]))
    after = view.velocities(sim, np.arange(2))
    assert_array_equal(after[0], 0)
    assert_array_equal(after[1], moved[0])


# --------------------------------------------------------------------------------------------- stress models

def test_liquid_selects_the_fluid_stress():
    body = _body(material=materials.MpmLiquid(bulk_modulus=1e5, viscosity=0.01))
    sim, built, _ = _scene([body])
    real = built.options[0].real
    assert real.stress == "mpm_fluid_stress" and real.added is None
    assert_allclose(real.state["bulk_modulus"], 1e5, rtol=1e-6)
    assert_allclose(real.state["viscosity"], 0.01, rtol=1e-6)
    sim.step(2)
    assert np.isfinite(_positions(sim, built)).all()


def test_plastic_constants_per_particle_when_bodies_differ():
    first = _body(material=materials.MpmPlastic(yield_stress=1e4), name="a", index=0, pos=(-0.1, 0.0, 0.2))
    second = _body(material=materials.MpmPlastic(yield_stress=2e4), name="b", index=1, pos=(0.1, 0.0, 0.2))
    sim, built, _ = _scene([first, second], nenv=2)
    stress = built.options[0].real.stress
    assert isinstance(stress, Use) and stress.name == "mpm_deviatoric_plasticity"
    constants = stress.options()
    expected = np.concatenate([np.full(first.count, 1e4), np.full(second.count, 2e4)])
    assert_allclose(constants["yield_stress"], np.broadcast_to(expected, (2, first.count + second.count)))
    assert float(constants["hardening_modulus"]) == 0.0
    sim.step()


def test_sand_tables_and_material_ids():
    first = _body(material=materials.MpmSand(friction=0.5), name="a", index=0, pos=(-0.1, 0.0, 0.2))
    second = _body(material=materials.MpmSand(friction=0.8), name="b", index=1, pos=(0.1, 0.0, 0.2))
    sim, built, _ = _scene([first, second])
    real = built.options[0].real
    constants = real.stress.options()
    assert real.stress.name == "mpm_frictional_yield"
    assert_allclose(constants["friction"], [0.5, 0.8], rtol=1e-6)
    assert_allclose(constants["shear_modulus"], [materials.lame(3e5, 0.3)[1]] * 2, rtol=1e-6)
    ids = real.added["material_id"]
    assert ids.dtype == np.int32
    assert_array_equal(ids[0], np.repeat([0, 1], [first.count, second.count]))
    sim.step()


# --------------------------------------------------------------------------------------------- refusals

def test_mixed_material_classes_are_refused():
    first = _body(name="a", index=0, pos=(-0.1, 0.0, 0.2))
    second = _body(material=materials.MpmLiquid(), name="b", index=1, pos=(0.1, 0.0, 0.2))
    with pytest.raises(SceneError, match="one material class"):
        build_mpm.numerics([first, second], _probe([first, second]))


@pytest.mark.parametrize("material", [materials.MpmLiquid(), materials.MpmPlastic(), materials.MpmSand()],
                         ids=lambda material: type(material).__name__)
def test_host_material_builds_on_trainium_as_on_the_simulator(material):
    """Until 2026-12-28 the liquid, plastic and sand materials were refused on trainium; they run the host MPM
    advance there with the simulator's one-environment-per-partition frame (tests/api/deformables/
    test_trainium_materials.py steps them)."""
    body = _body(material=material)
    numerics = build_mpm.numerics([body], _probe([body], device="trainium"))
    assert numerics == build_mpm.numerics([body], _probe([body], device="simulator"))


def test_disagreeing_grid_spacing_is_refused():
    first = _body(name="a", index=0, pos=(-0.1, 0.0, 0.2), options={"grid_spacing": 0.05})
    second = _body(name="b", index=1, pos=(0.1, 0.0, 0.2), options={"grid_spacing": 0.04})
    with pytest.raises(SceneError, match="same grid_spacing"):
        build_mpm.grid_of([first, second])


def test_particles_outside_the_domain_are_refused():
    body = _body(pos=(0.0, 0.0, 0.39))
    with pytest.raises(SceneError, match="outside the MPM domain"):
        build_mpm.grid_of([body])


def test_pins_are_refused():
    body = _body()
    pinned = DeformableBody(kind="mpm", name="jelly", index=0, geometry=body.geometry, material=body.material,
                            pin=np.arange(body.count) == 0)
    with pytest.raises(SceneError, match="cannot be pinned"):
        build_mpm.numerics([pinned], _probe([pinned]))


def test_couple_is_refused_because_the_link_is_force_free():
    body = _body(couple="all")
    with pytest.raises(SceneError, match="force-free"):
        build_mpm.numerics([body], _probe([body], GROUND + CRATE))
    with pytest.raises(SceneError, match="force-free"):
        build_mpm.build([body], _probe([body], GROUND + CRATE))


# --------------------------------------------------------------------------------------------- the force-free link

def test_link_slots_and_anchors_for_a_box():
    body = _body(pos=(0.0, 0.0, 0.25))
    context = _probe([body], GROUND + CRATE, entities={"crate": ("crate",)})
    numerics = build_mpm.link_numerics([body], context, couple=("crate",))
    grid = build_mpm.grid_of([body])
    slots = build_mpm.contact_slots([body], context, grid, couple=("crate",))
    assert numerics["mpm_nneighbor"] == (27.0,)
    assert numerics["mpm_nplane"] == (float(slots.count),)
    assert slots.count > 0 and len(np.unique(slots.node)) == slots.count
    assert np.all(np.diff(slots.node) > 0)
    crate = next(item.body for item in context.rigid.bodies if item.name == "crate")
    on_crate = slots.body == crate
    assert on_crate.any()
    assert all(name == "geom 'crate'" for name, mine in zip(slots.names, on_crate, strict=False) if mine)
    assert_allclose(np.abs(slots.local_anchor[on_crate]).max(axis=1), 0.05, atol=1e-9)
    assert_allclose(slots.point[on_crate], slots.local_anchor[on_crate] + (0.0, 0.0, 0.05), atol=1e-9)
    assert_allclose(slots.friction[on_crate], 1.0)
    walls = np.array([name.startswith("domain wall") for name in slots.names])
    assert walls.any() and np.all(slots.body[walls] == 0)
    assert_allclose(slots.local_anchor[walls], slots.point[walls])
    band = 1.5 * grid.spacing
    nodes = grid.positions()[slots.node]
    assert np.all(np.abs(np.einsum("ij,ij->i", nodes - slots.point, slots.normal)) <= band + 1e-9)
    wide = build_mpm.contact_slots([body], context, grid, couple=("crate",), contact_band=3.0)
    assert wide.count > slots.count
    assert build_mpm.link_numerics([body], context, couple=("crate",), contact_band=3.0)["mpm_nplane"] == (
        float(wide.count),)
    for bad in (0.0, -1.0, float("nan"), True, "1"):
        with pytest.raises(SceneError, match="contact_band"):
            build_mpm.contact_slots([body], context, grid, couple=("crate",), contact_band=bad)


def test_link_is_force_free():
    body = _body(pos=(0.0, 0.0, 0.25))
    world = GROUND + CRATE
    entities = {"crate": ("crate",)}
    numerics = build_mpm.link_numerics([body], _probe([body], world, entities=entities), couple=("crate",))
    model = mujoco.MjModel.from_xml_string(_xml(world, numerics))
    built = build_mpm.build_linked([body], _context(model, entities=entities), couple=("crate",))
    option, = built.options
    assert built.coupled and option.topic == "coupling"
    assert built.views["jelly"].topic == "coupling"
    sim = Sim(model, 1, "cpu", options=built.options)
    before = _positions(sim, built)
    sim.step(5)
    assert_array_equal(_positions(sim, built), before)       # no gravity reaches the particles


def test_link_refuses_a_non_euler_integrator():
    body = _body(pos=(0.0, 0.0, 0.25))
    context = _probe([body], GROUND + CRATE, option='timestep="0.001" integrator="RK4"')
    with pytest.raises(SceneError, match="euler"):
        build_mpm.link_numerics([body], context)


def test_link_refuses_a_non_elastic_material():
    body = _body(material=materials.MpmLiquid(), pos=(0.0, 0.0, 0.25))
    with pytest.raises(SceneError, match="MpmElastic"):
        build_mpm.link_numerics([body], _probe([body], GROUND + CRATE))


def test_link_refuses_a_mesh_geom():
    body = _body(pos=(0.0, 0.0, 0.25))
    context = _probe([body], GROUND + ROCK, asset=TETRA, entities={"rock": ("rock",)})
    with pytest.raises(SceneError, match="mesh"):
        build_mpm.link_numerics([body], context, couple=("rock",))


def test_link_refuses_a_scene_without_degrees_of_freedom():
    body = _body(pos=(0.0, 0.0, 0.25))
    with pytest.raises(SceneError, match="degree of freedom"):
        build_mpm.link_numerics([body], _probe([body], GROUND), couple=None)


# --------------------------------------------------------------------------------------------- device size
# The step kernel of one environment (frame and temporaries) must fit one SBUF partition on the simulator and
# trainium. These tests only make BuildContexts for those devices; nothing is built or run on them, except in the
# simulator-marked test that builds (does not run) the kernel to compare its byte count with the replay.

JELLY_DOMAIN = ((-0.4, -0.4, 0.0), (0.4, 0.4, 0.8))             # the cpu scene of examples/mpm/jelly_on_ground.py
DEVICE_DOMAIN = ((-0.16, -0.16, 0.0), (0.16, 0.16, 0.48))       # its simulator and trainium scene (7 x 7 x 9 nodes)
UNDER_DOMAIN = ((-0.2, -0.4, 0.0), (0.2, 0.4, 0.8))             # 125 particles: 8 x 13 x 13 = 1,352 nodes fit
OVER_DOMAIN = ((-0.24, -0.4, 0.0), (0.24, 0.4, 0.8))            # 125 particles: 9 x 13 x 13 = 1,521 nodes do not
OVER_SHIFTED_DOMAIN = ((-0.22, -0.38, 0.0), (0.26, 0.42, 0.8))   # the same grid, no particle on a node
HUGE_DOMAIN = ((-1.6, -1.6, 0.0), (1.6, 1.6, 3.2))              # 83 x 83 x 83 nodes at 0.04 m: too many, even wide
SMALL_GRID = ((-0.1, -0.1, 0.0), (0.1, 0.1, 0.2))               # the 0.2 m cube itself: 4 x 4 x 4 nodes at 0.2 m
LARGE_SPACING = 0.01                                            # examples/mpm/jelly_on_ground.py --large: 8,000
LARGE_DOMAIN = DEVICE_DOMAIN                                    # particles on 19 x 19 x 27 nodes


def _jelly(resolution=0.02, domain=JELLY_DOMAIN, material=None, pos=(0.0, 0.0, 0.3)):
    return _body(shapes.Box((0.2, 0.2, 0.2)), material, pos=pos, resolution=resolution, domain=domain)


def _cube_on_the_smallest_grid(per_axis):
    """``per_axis ** 3`` particles filling a 0.2 m cube that is the whole domain, on a 4 x 4 x 4 node grid."""
    return _body(shapes.Box((0.2, 0.2, 0.2)), pos=(0.0, 0.0, 0.1), resolution=0.2 / per_axis, domain=SMALL_GRID,
                 options={"grid_spacing": 0.2})


def test_partition_size_is_the_kernel_capacity():
    conv = pytest.importorskip("neuron_sim.runtime.conv")        # needs the nki package
    assert build_mpm._PARTITION_BYTES == conv.CAPACITY == 212984


@pytest.mark.simulator
def test_roll_settings_are_the_kernels():
    entry = pytest.importorskip("neuron_sim.mpm.core.mpm_step_entry.kernel")    # needs the nki package
    from neuron_sim.mpm.material.mpm_stress_scatter import kernel as scatter

    assert build_mpm._ROLL_NODES == entry.ROLL_NODES and build_mpm._ROLL_LIMIT == scatter.ROLL_LIMIT


def test_size_check_counts_every_frame_field():
    body = _body(pos=(0.0, 0.0, 0.15))
    sim, _, _ = _scene([body])
    frame = sum(4 * math.prod(shape[1:]) for shape in ns.mpm.layout(sim).shapes.values())
    plan = build_mpm._plan([body], _probe([body]))
    assert build_mpm._frame_bytes(plan)[0] == frame
    # The per-particle, per-node and per-plane sizes of the frame (about 600, 88 and 60 bytes); the force-free
    # link warns on them.
    assert build_mpm._frame_units(8) == {"particle": 604, "node": 88, "plane": 60, "": 4}


def test_step_bytes_are_the_largest_working_set():
    # the device jelly of examples/mpm/jelly_on_ground.py: 40 % of the partition (the frame alone is 114,732)
    assert build_mpm._step_bytes(125, (7, 7, 9), 7) == 85_820
    old = _jelly(resolution=0.04, domain=DEVICE_DOMAIN)
    assert build_mpm._frame_bytes(build_mpm._plan([old], _probe([old])))[0] == 114_732
    assert build_mpm._step_bytes(64, (11, 11, 11), 7) == 187_512                # the block of the stepping tests
    assert build_mpm._step_bytes(1000, (23, 23, 23), 7) == 1_847_672            # the cpu jelly
    assert build_mpm._step_bytes(125, (8, 13, 13), 7) == 207_432
    assert build_mpm._step_bytes(125, (9, 13, 13), 7) == 231_096
    # the particle stage sets the limit on a small grid, about 488 bytes per particle; the plane boundary on a
    # large one, about 132 bytes per node
    assert build_mpm._step_bytes(301, (4, 4, 4), 7) - build_mpm._step_bytes(300, (4, 4, 4), 7) == 488
    assert build_mpm._step_bytes(20, (31, 30, 30), 7) - build_mpm._step_bytes(20, (30, 30, 30), 7) == 132 * 900 + 4
    # the one-word counter of the rolled node loops lands in a gap here
    assert build_mpm._step_bytes(8, (4, 4, 4), 7, roll=True) == build_mpm._step_bytes(8, (4, 4, 4), 7) == 10_288
    assert build_mpm._most_particles((4, 4, 4), 7) == 434 and build_mpm._most_particles((7, 7, 9), 7) == 402
    assert build_mpm._most_nodes(125, 7) == (11, 11, 11) and build_mpm._most_nodes(512, 7) is None


@pytest.mark.parametrize("device", ["simulator", "trainium"])
def test_too_large_scene_is_refused_on_the_devices(device):
    # 64,000 particles on 83 x 83 x 83 nodes: too large even spread over the 128 partitions of a NeuronCore
    body = _jelly(resolution=0.005)
    assert body.count == 64_000 and build_mpm.grid_of([body]).shape == (83, 83, 83)
    context = _probe([body], device=device)
    for call in (build_mpm.numerics, build_mpm.build):
        with pytest.raises(SceneError) as caught:
            call([body], context)
        message = str(caught.value)
        assert f"fit device {device!r}" in message and "all 128 SBUF partitions of a NeuronCore" in message
        assert "64,000 particles, 571,787 grid nodes (83, 83, 83) and 7 boundary planes" in message
        assert "(500 particle rows and 4,468 grid node rows per partition)" in message
        assert "need 696,176 bytes in each partition of 212,984 bytes" in message
        assert "107,240,647 exchange instructions per step, where the limit is 1,000,000" in message
        assert "no particle fits on this grid" in message
        # Streamed from HBM, every particle row still meets every node row: 500 x 4,468 pairs are too many per step.
        assert "Streamed from HBM" in message and "every particle row meets every node row" in message
        room = build_mpm._most_device_nodes(64_000, 7)
        assert f"At 64,000 particles the grid may have about {math.prod(room):,} nodes at most" in message
        assert "grid_spacing" in message and "domain=" in message and "'cpu'" in message


def test_too_large_scene_builds_on_cpu():
    body = _jelly()
    context = _probe([body])
    assert build_mpm.numerics([body], context)["mpm_nparticle"] == (1000.0,)
    assert build_mpm.build([body], context).views["jelly"].topic == "mpm"


def test_refusal_names_the_largest_grid_that_fits():
    body = _jelly(domain=HUGE_DOMAIN)                            # 1,000 particles on 571,787 nodes: 590,432 bytes
    assert build_mpm.grid_of([body]).shape == (83, 83, 83)
    # The wide step fits up to 59 x 59 x 59 nodes (205,379); streamed, the particles leave SBUF and the grid may
    # grow a little more. Streamed, this grid alone is too large for SBUF.
    room = build_mpm._most_device_nodes(1000, 7)
    assert math.prod(room) >= 205_379 and build_mpm._most_wide_nodes(1000, 7) == (59, 59, 59)
    with pytest.raises(SceneError) as caught:
        build_mpm.numerics([body], _probe([body], device="simulator"))
    message = str(caught.value)
    assert f"At 1,000 particles the grid may have about {math.prod(room):,} nodes at most" in message
    assert f"({' x '.join(map(str, room))} fits)" in message
    assert "Streamed from HBM, the grid stays in SBUF" in message


def test_too_many_particles_for_the_wide_step_stream_from_hbm():
    body = _cube_on_the_smallest_grid(30)                        # 27,000 particles: 224,300 bytes per partition
    assert body.count == 27_000 and build_mpm.grid_of([body]).shape == (4, 4, 4)
    context = _probe([body], device="trainium")
    plan = build_mpm._plan([body], context)
    sizes = len(plan.points), tuple(plan.grid.shape), plan.boundary.count
    assert build_mpm._path_partitions(*sizes) is None            # too large for the wide step
    rows, buffers = build_mpm._stream_choice(*sizes)
    assert build_mpm._stream_bytes(*sizes, rows, buffers) <= build_mpm._PARTITION_BYTES
    numerics = build_mpm.numerics([body], context)
    assert numerics.pop("mpm_partitions") == (128.0,)
    assert numerics.pop("mpm_stream_rows") == (float(rows),) and numerics.pop("mpm_stream_buffers") == (float(buffers),)
    assert numerics == build_mpm.numerics([body], _probe([body]))   # the other numerics are the reference path's
    assert build_mpm.build([body], context).views["jelly"].topic == "mpm"
    # The particles stay in HBM, so the environments must fit the HBM of a core (est.).
    envs = build_mpm._stream_envs(*sizes)
    assert envs >= 1
    build_mpm.numerics([body], _probe([body], nenv=envs, device="trainium"))
    with pytest.raises(SceneError, match="bytes of HBM of one NeuronCore") as caught:
        build_mpm.numerics([body], _probe([body], nenv=envs + 1, device="trainium"))
    assert f"At most {envs:,} environments of this scene fit" in str(caught.value)


@pytest.mark.parametrize("device", ["simulator", "trainium"])
def test_device_sized_jelly_fits(device):
    body = _jelly(resolution=0.04, domain=DEVICE_DOMAIN)
    context = _probe([body], device=device)
    numerics = build_mpm.numerics([body], context)
    assert numerics["mpm_nparticle"] == (125.0,) and numerics["mpm_grid_shape"] == (7.0, 7.0, 9.0)
    plan = build_mpm._plan([body], context)
    # examples/mpm/jelly_on_ground.py quotes this size
    assert build_mpm._step_bytes(len(plan.points), plan.grid.shape, plan.boundary.count) == 85_820
    build_mpm.build([body], context)


@pytest.mark.parametrize("device", ["simulator", "trainium"])
def test_device_keeps_one_partition_just_under_and_goes_wide_just_over_the_bound(device):
    under, over = _jelly(resolution=0.04, domain=UNDER_DOMAIN), _jelly(resolution=0.04, domain=OVER_DOMAIN)
    assert under.count == over.count == 125
    assert build_mpm.grid_of([under]).shape == (8, 13, 13) and build_mpm.grid_of([over]).shape == (9, 13, 13)
    context = _probe([under], device=device)
    numerics = build_mpm.numerics([under], context)
    assert numerics["mpm_nplane"] == (7.0,) and "mpm_partitions" not in numerics      # 207,432 bytes: today's step
    build_mpm.build([under], context)
    # 231,096 bytes in one partition; spread over the 128 partitions of a core, 2,880 in each
    assert build_mpm._step_bytes(125, (9, 13, 13), 7) == 231_096
    assert build_mpm._wide_bytes(125, (9, 13, 13), 7) == 2_880
    context = _probe([over], device=device)
    numerics = build_mpm.numerics([over], context)
    assert numerics.pop("mpm_partitions") == (128.0,)
    assert numerics == build_mpm.numerics([over], _probe([over]))  # the other numerics are the reference path's
    build_mpm.build([over], context)
    assert "mpm_partitions" not in build_mpm.numerics([over], _probe([over]))  # the reference path has no limit


@pytest.mark.parametrize("device", ["simulator", "trainium"])
def test_scenes_that_fit_one_partition_keep_todays_numerics(device):
    # mpm_step_entry builds the wide step only for a model that declares mpm_partitions; a scene whose step fits
    # one partition declares exactly the numerics of the reference path, so it keeps today's kernel and numbers.
    for body in (_jelly(resolution=0.04, domain=DEVICE_DOMAIN), _jelly(resolution=0.04, domain=UNDER_DOMAIN)):
        context = _probe([body], device=device)
        declared = build_mpm.numerics([body], context)
        assert set(declared) == {"mpm_nparticle", "mpm_grid_shape", "mpm_nneighbor", "mpm_nplane", "mpm_mass_floor"}
        assert declared == build_mpm.numerics([body], _probe([body]))
        assert build_mpm._device_partitions(build_mpm._plan([body], context), context) == 1


def test_wide_bytes_spread_the_rows_over_the_partitions():
    # one environment over P partitions: ceil(n / P) particle rows and ceil(N / P) node rows in each
    assert build_mpm._wide_bytes(1000, (23, 23, 23), 7) == 15_120                 # the cpu jelly of the example
    assert build_mpm._wide_bytes(1000, (23, 23, 23), 7, 16) == 116_140
    assert build_mpm._wide_bytes(1000, (23, 23, 23), 7, 32) == 58_476
    assert build_mpm._wide_bytes(125, (9, 13, 13), 7, 2) == 116_140
    assert build_mpm._wide_bytes(8000, (19, 19, 27), 7) == 70_040                 # the --large jelly
    assert build_mpm._wide_bytes(10_010, (22, 22, 22), 7) == 84_428               # the kernel's 10k scene
    assert build_mpm._wide_bytes(1000, (23, 23, 23), 7) == build_mpm._wide_bytes(1024, (23, 23, 23), 7)
    # about 1,060 bytes per row of 128 particles on a small grid, about 131 per row of 128 nodes on a large one
    assert build_mpm._wide_bytes(128 * 301, (4, 4, 4), 7) - build_mpm._wide_bytes(128 * 300, (4, 4, 4), 7) == 1_060
    # the bound at 128 partitions: 200 rows of particles on the smallest grid, 59 x 59 x 59 nodes for 125
    assert build_mpm._wide_bytes(24_389, (4, 4, 4), 7) == 203_100
    assert build_mpm._wide_bytes(27_000, (4, 4, 4), 7) == 224_300
    assert build_mpm._most_wide_particles((4, 4, 4), 7) == 25_600
    assert build_mpm._most_wide_nodes(125, 7) == (59, 59, 59) and build_mpm._most_wide_nodes(27_000, 7) is None
    for partitions in (1, 3, 256, True):
        with pytest.raises(ValueError, match="partitions"):
            build_mpm._wide_bytes(125, (9, 13, 13), 7, partitions)
    with pytest.raises(ValueError, match="particle"):
        build_mpm._wide_bytes(0, (9, 13, 13), 7)


def test_wide_instructions_count_the_exchange():
    # 48 per pair of a particle row and a node row (eight scatter terms, eight gathers), and the rest
    rows, nodes = 8, 96                                          # the cpu jelly at 128 partitions
    assert build_mpm._wide_instructions(1000, (23, 23, 23), 7) == 48 * rows * nodes + nodes + 8 * rows + 74 + 7 * 15
    assert build_mpm._wide_instructions(1000, (23, 23, 23), 0) == 48 * rows * nodes + nodes + 8 * rows + 74
    # below 128 partitions every op also loads the environment base column
    assert build_mpm._wide_instructions(1000, (23, 23, 23), 0, 32) == 48 * 32 * 381 + 381 + 8 * 32 + 74 + 28
    assert build_mpm._wide_instructions(8000, (19, 19, 27), 7) == 233_608                 # the --large jelly
    assert build_mpm._wide_instructions(15_625, (23, 23, 33), 7) == 810_148
    # the instructions, not the bytes, bound large scenes: 10,000 particles fit up to 32 x 32 x 32 nodes
    assert build_mpm._most_wide_nodes(10_000, 7) == (32, 32, 32)
    assert build_mpm._wide_need(1000, (83, 83, 83), 7) == math.inf
    assert build_mpm._wide_instructions(1000, (83, 83, 83), 7) == 1_720_423 > build_mpm._INSTRUCTION_LIMIT


def test_wide_constants_are_the_exchange_ops_and_the_wide_step():
    kernel = pytest.importorskip("neuron_sim.runtime.exchange_ops.kernel")      # needs the nki package
    from neuron_sim.mpm.core.mpm_wide_step import static as wide
    from neuron_sim.runtime.exchange_ops import static

    assert build_mpm._BLOCK == static.BLOCK == 128 and build_mpm._IDENTITY_BYTES == kernel.IDENTITY_BYTES
    assert build_mpm._PARTITIONS == wide.PARTITIONS


@pytest.mark.parametrize("device", ["simulator", "trainium"])
def test_larger_scene_takes_the_wide_path_over_the_whole_core(device):
    body = _jelly()                                              # the cpu jelly: 1,000 particles on 23 x 23 x 23
    context = _probe([body], device=device)
    numerics = build_mpm.numerics([body], context)
    assert numerics.pop("mpm_partitions") == (128.0,)           # 1,847,672 bytes on one partition, 15,120 wide
    assert numerics == build_mpm.numerics([body], _probe([body]))
    built = build_mpm.build([body], context)
    assert isinstance(built.options[0], DeferredOptions) and built.views["jelly"].topic == "mpm"
    assert build_mpm._path_partitions(1000, (23, 23, 23), 7) == 128


def test_reference_device_and_host_materials_never_go_wide():
    body = _jelly()
    assert "mpm_partitions" not in build_mpm.numerics([body], _probe([body]))
    liquid = _jelly(material=materials.MpmLiquid())
    assert "mpm_partitions" not in build_mpm.numerics([liquid], _probe([liquid], device="simulator"))


@pytest.mark.parametrize("device", ["simulator", "trainium"])
def test_wide_path_builds_just_under_and_streams_just_over_its_bound(device):
    under, over = _cube_on_the_smallest_grid(29), _cube_on_the_smallest_grid(30)
    assert under.count == 24_389 and over.count == 27_000
    context = _probe([under], device=device)
    numerics = build_mpm.numerics([under], context)
    assert numerics["mpm_partitions"] == (128.0,) and "mpm_stream_rows" not in numerics   # 203,100 bytes: wide
    build_mpm.build([under], context)
    context = _probe([over], device=device)
    numerics = build_mpm.numerics([over], context)              # 224,300 bytes wide: the particles stay in HBM
    assert numerics["mpm_partitions"] == (128.0,) and numerics["mpm_stream_rows"] and numerics["mpm_stream_buffers"]
    build_mpm.build([over], context)
    assert "mpm_partitions" not in build_mpm.numerics([over], _probe([over]))


@pytest.mark.parametrize("device", ["simulator", "trainium"])
def test_large_jelly_of_the_example_takes_the_wide_path(device):
    body = _jelly(resolution=LARGE_SPACING, domain=LARGE_DOMAIN)
    assert body.count == 8_000 and build_mpm.grid_of([body]).shape == (19, 19, 27)
    numerics = build_mpm.numerics([body], _probe([body], device=device))
    # examples/mpm/jelly_on_ground.py quotes these: 128 partitions, 70,040 bytes in each
    assert numerics["mpm_partitions"] == (128.0,) and numerics["mpm_nplane"] == (7.0,)


def test_streamed_path_is_chosen_only_beyond_the_wide_step():
    # every scene that fitted before keeps its path and numbers; the streamed step takes only what the wide refused
    def path(*sizes, nenv=1):
        found = build_mpm._path(*sizes, nenv)
        return None if found is None else (found.name, found.partitions, found.stream)

    assert path(125, (7, 7, 9), 7) == ("one", 1, None)
    assert path(125, (9, 13, 13), 7) == ("wide", 128, None)
    assert path(1000, (23, 23, 23), 7) == ("wide", 128, None)
    assert path(24_389, (4, 4, 4), 7) == ("wide", 128, None)
    assert path(8000, (19, 19, 27), 7) == ("wide", 128, None)
    name, partitions, (rows, buffers) = path(27_000, (4, 4, 4), 7)
    assert (name, partitions) == ("stream", 128) and rows in build_mpm._STREAM_TRIES and buffers in (1, 2)
    assert build_mpm._path(27_000, (4, 4, 4), 7).bricks is None   # the streamed step runs one brick
    # a million particles in one environment: the grid stays in SBUF, the particles stream from HBM (est.)
    million = 128 * 7813
    assert path(million, (12, 12, 12), 7)[0] == "stream"
    assert build_mpm._stream_envs(million, (12, 12, 12), 7) >= 1
    assert path(64_000, (83, 83, 83), 7) is None                # too many pairs of rows per step
    assert path(1000, (83, 83, 83), 7) is None                  # the grid alone overflows SBUF
    envs = build_mpm._stream_envs(27_000, (4, 4, 4), 7)
    assert path(27_000, (4, 4, 4), 7, nenv=envs)[0] == "stream"
    assert path(27_000, (4, 4, 4), 7, nenv=envs + 1) is None


def test_stream_bytes_hold_the_grid_and_the_blocks_not_the_particles():
    # the particles enter only through the last block: 40 rows of particles need what 400 need
    assert build_mpm._stream_bytes(128 * 40, (12, 12, 12), 7, 4) == build_mpm._stream_bytes(128 * 400, (12, 12, 12),
                                                                                           7, 4)
    assert build_mpm._stream_bytes(128 * 400, (12, 12, 12), 7, 4, 1) < build_mpm._stream_bytes(128 * 400,
                                                                                              (12, 12, 12), 7, 4)
    assert build_mpm._stream_bytes(128 * 400, (12, 12, 12), 7, 2) < build_mpm._stream_bytes(128 * 400, (12, 12, 12),
                                                                                           7, 8)
    assert build_mpm._stream_bytes(128 * 400, (12, 12, 12), 7, 4) < build_mpm._wide_bytes(128 * 40, (12, 12, 12), 7)
    with pytest.raises(ValueError):
        build_mpm._stream_bytes(1000, (12, 12, 12), 7, 4, 3)
    with pytest.raises(ValueError, match="particle"):
        build_mpm._stream_bytes(0, (12, 12, 12), 7)


def test_stream_instructions_split_the_program_from_the_step():
    # one block per step: the program is the step; more blocks run the same body from a runtime loop
    one = build_mpm._stream_instructions(1000, (12, 12, 12), 7, 8)
    assert one[0] == one[1]
    program, step = build_mpm._stream_instructions(128 * 400, (12, 12, 12), 7, 4, 2)
    assert program < step and step > 48 * 400 * 14
    assert build_mpm._stream_instructions(128 * 40, (12, 12, 12), 7, 4, 2)[0] == program
    # the tail is one more copy of the body
    tail = build_mpm._stream_instructions(128 * 401, (12, 12, 12), 7, 4, 2)
    assert tail[0] > program and tail[1] > step
    assert build_mpm._stream_need(64_000, (83, 83, 83), 7) == math.inf


def test_stream_constants_are_the_streamed_step():
    from neuron_sim.mpm.core.mpm_stream_step import static as stream

    assert build_mpm._STREAM_ROWS == stream.ROWS and build_mpm._STREAM_BUFFERS == stream.BUFFERS
    assert max(build_mpm._STREAM_TRIES) >= stream.DEFAULT_ROWS and min(build_mpm._STREAM_TRIES) == 1


def test_build_refuses_a_model_that_declares_another_stream():
    body = _cube_on_the_smallest_grid(30)
    numerics = build_mpm.numerics([body], _probe([body], device="simulator"))
    assert "mpm_stream_rows" in numerics
    wide = {name: value for name, value in numerics.items() if not name.startswith("mpm_stream")}
    model = mujoco.MjModel.from_xml_string(_xml(GROUND + PARKED, wide))
    built = build_mpm.build([body], _context(model, device=device_code("simulator")))
    with pytest.raises(SceneError, match="mpm_stream_rows"):
        built.options[0].make(Sim(model, 1, "cpu"))


def test_build_refuses_a_model_that_declares_another_path():
    body = _jelly(resolution=0.04, domain=OVER_DOMAIN)
    numerics = build_mpm.numerics([body], _probe([body], device="simulator"))
    model = mujoco.MjModel.from_xml_string(_xml(GROUND + PARKED, numerics))
    built = build_mpm.build([body], _context(model))             # the reference path: one partition per environment
    sim = Sim(model, 1, "cpu")
    with pytest.raises(SceneError, match="mpm_partitions = 128"):
        built.options[0].make(sim)


@pytest.mark.simulator
def test_step_bytes_are_what_the_kernel_build_counts():
    entry = pytest.importorskip("neuron_sim.mpm.core.mpm_step_entry.kernel")
    for body in (_body(pos=(0.0, 0.0, 0.15)), _jelly(resolution=0.04, domain=DEVICE_DOMAIN),
                 _jelly(resolution=0.04, domain=UNDER_DOMAIN)):
        sim, _, _ = _scene([body])
        plan = build_mpm._plan([body], _probe([body]))
        sizes = len(plan.points), plan.grid.shape, plan.boundary.count
        for roll in (None, False, True):
            kernel = entry.build(sim._model, roll=roll)
            assert kernel.sbuf_estimate == kernel.live_peak == build_mpm._step_bytes(*sizes, roll=roll)
    over = _jelly(resolution=0.04, domain=OVER_DOMAIN)
    sim, _, _ = _scene([over])
    conv = pytest.importorskip("neuron_sim.runtime.conv")
    with pytest.raises(conv.CapacityError):                      # today's kernel refuses the scene that goes wide
        entry.build(sim._model)


@pytest.mark.simulator
def test_wide_bytes_are_what_the_wide_kernel_build_counts():
    wide = pytest.importorskip("neuron_sim.mpm.core.mpm_wide_step.kernel")
    from neuron_sim.runtime import layout, loader

    for body in (_jelly(resolution=0.04, domain=OVER_DOMAIN), _jelly(), _body(pos=(0.0, 0.0, 0.15))):
        plan = build_mpm._plan([body], _probe([body]))
        sizes = len(plan.points), plan.grid.shape, plan.boundary.count
        for partitions in (128, 32):
            numerics = {**build_mpm._numerics(plan), "mpm_partitions": (float(partitions),)}
            model = loader.put_model(mujoco.MjModel.from_xml_string(_xml(GROUND + PARKED, numerics)))
            kernel = wide.build(layout.with_partitions(model, partitions))
            assert kernel.sbuf_estimate == kernel.live_peak + 512 == build_mpm._wide_bytes(*sizes, partitions)
            exchange = build_mpm._wide_instructions(*sizes, partitions)
            assert exchange < sum(kernel.instructions.values()) < exchange + 20_000


@pytest.mark.simulator
def test_stream_bytes_are_what_the_streamed_kernel_build_counts():
    stream = pytest.importorskip("neuron_sim.mpm.core.mpm_stream_step.kernel")
    from neuron_sim.runtime import layout, loader

    over = _cube_on_the_smallest_grid(30)
    for body, rows, buffers in ((over, None, None), (over, 1, 1), (_jelly(), 3, 2), (_jelly(), 8, 1)):
        plan = build_mpm._plan([body], _probe([body]))
        sizes = len(plan.points), tuple(plan.grid.shape), plan.boundary.count
        if rows is None:
            rows, buffers = build_mpm._stream_choice(*sizes)
        numerics = {**build_mpm._numerics(plan), "mpm_partitions": (128.0,), "mpm_stream_rows": (float(rows),),
                    "mpm_stream_buffers": (float(buffers),)}
        model = loader.put_model(mujoco.MjModel.from_xml_string(_xml(GROUND + PARKED, numerics)))
        kernel = stream.build(layout.with_partitions(model, 128))
        assert kernel.sbuf_estimate == kernel.live_peak + 512 == build_mpm._stream_bytes(*sizes, rows, buffers)
        program, step = build_mpm._stream_instructions(*sizes, rows, buffers)
        assert step < sum(kernel.instructions.values())
        assert program < sum(kernel.program_instructions.values())


# --------------------------------------------------------------------------------------------- bricked and huge
# 8,000 particles of the 0.2 m cube at 0.01 m on the cpu jelly's domain: 43 x 43 x 43 nodes at 0.02 m. The wide
# step's bytes fit one partition with one brick (98,696) but its exchange does not (1,882,233 instructions), so the
# build cuts the node rows into bricks and the step re-buckets its particles: 2 bricks of 311 node rows, 11,520
# slots, sized as the step with re-bucketing (mpm_spatial_step.static): at most 203,304 bytes, 843,504 exchange
# instructions in the program and 1,686,843 per step.
BRICKED_RESOLUTION = 0.01
# 27,000 particles of the 0.2 m cube on 21 x 21 x 21 nodes: the wide step with one brick does not fit the bytes,
# the step with re-bucketing does, in many small buckets.
DENSE_RESOLUTION = 0.2 / 30
DENSE_DOMAIN = ((-0.12, -0.12, 0.0), (0.12, 0.12, 0.24))
HUGE_RESOLUTION = 0.0044                                        # examples/mpm/jelly_on_ground.py --huge: 97,336


def _bricked_jelly():
    return _jelly(resolution=BRICKED_RESOLUTION)


def _huge_jelly():
    return _jelly(resolution=HUGE_RESOLUTION, domain=DEVICE_DOMAIN)


def _dense_jelly():
    return _body(shapes.Box((0.2, 0.2, 0.2)), pos=(0.0, 0.0, 0.12), resolution=DENSE_RESOLUTION, domain=DENSE_DOMAIN)


def _bricked_model(body, device="simulator", nenv=1):
    """The model with the numerics of ``body`` on ``device``, and its build on that device."""
    numerics = build_mpm.numerics([body], _probe([body], nenv=nenv, device=device))
    model = mujoco.MjModel.from_xml_string(_xml(GROUND + PARKED, numerics))
    return model, numerics, build_mpm.build([body], _context(model, nenv, device_code(device)))


def test_brick_constants_are_the_wide_steps():
    from neuron_sim.mpm.core.mpm_wide_step import static as wide

    assert build_mpm._BRICK_ROWS == wide.ROWS and build_mpm._REBUCKET == wide.REBUCKET
    assert build_mpm._PARTITIONS == wide.PARTITIONS


def test_bricked_sizes_are_those_of_the_step_with_rebucketing():
    # the bricked path declares mpm_rebucket = 1, so its kernel is the step with re-bucketing: the pairing and the
    # move run in brick loops beside the two transfers, and mpm_spatial_step.static sizes it
    from neuron_sim.mpm.core.mpm_spatial_step import static as spatial
    from neuron_sim.mpm.core.mpm_wide_step import static as wide

    shape = (43, 43, 43)
    bricks = wide.bricks(shape, 11_520, rows=311, rebucket=True)
    assert bricks.rebucketed
    assert (bricks.count, bricks.window, bricks.capacity, bricks.padded_rows, bricks.band) == (2, 356, 5760, 667, 1)
    need = build_mpm._bricked_need(bricks, 7)
    assert need == (spatial.rebucket_bytes(bricks, 7), *spatial.rebucket_instructions(bricks, 7))
    assert need == (203_304, 843_504, 1_686_843)
    assert build_mpm._bricked_fits(bricks, 7)
    # the program holds each brick loop once; each further brick runs the same bodies again
    more = wide.bricks(shape, 3 * 3840, rows=208, rebucket=True)
    _, program, step = build_mpm._bricked_need(more, 7)
    assert more.count == 3 and program < step
    # the limits: bytes, then the program, then the step
    many = wide.bricks(shape, 42 * 1024, rows=15, rebucket=True)
    assert build_mpm._bricked_need(many, 7)[0] > build_mpm._PARTITION_BYTES and not build_mpm._bricked_fits(many, 7)


def test_bricked_path_is_chosen_when_only_the_exchange_is_too_large():
    body = _bricked_jelly()
    assert body.count == 8000 and build_mpm.grid_of([body]).shape == (43, 43, 43)
    sizes = 8000, (43, 43, 43), 7
    assert build_mpm._path_partitions(*sizes) is None
    assert build_mpm._wide_bytes(*sizes) == 98_696 <= build_mpm._PARTITION_BYTES
    assert build_mpm._wide_instructions(*sizes) == 1_882_233 > build_mpm._INSTRUCTION_LIMIT
    for device in ("simulator", "trainium"):
        context = _probe([body], device=device)
        path = build_mpm._device_path(build_mpm._plan([body], context), context)
        assert (path.name, path.partitions, path.stream) == ("bricked", 128, None)
        bricks = path.bricks
        assert (bricks.count, bricks.rows, bricks.capacity, bricks.nparticle) == (2, 311, 5760, 11_520)
        assert bricks.rebucketed and bricks.nparticle == bricks.count * bricks.capacity
        assert build_mpm._bricked_fits(bricks, 7)
        numerics = build_mpm.numerics([body], context)
        assert numerics.pop("mpm_partitions") == (128.0,)
        assert numerics.pop("mpm_brick_rows") == (311.0,) and numerics.pop("mpm_rebucket") == (1.0,)
        assert numerics.pop("mpm_nparticle") == (11_520.0,)
        reference = build_mpm.numerics([body], _probe([body]))
        assert reference.pop("mpm_nparticle") == (8000.0,) and numerics == reference
    # without particle positions the bricked path is not tried: the size alone picks the streamed step
    assert build_mpm._path(*sizes).name == "stream"


def test_brick_plans_are_cheapest_first_and_rebucketed():
    from neuron_sim.mpm.core.mpm_spatial_step import host
    from neuron_sim.mpm.core.mpm_spatial_step import static as spatial

    body = _bricked_jelly()
    context = _probe([body], device="simulator")
    plan = build_mpm._plan([body], context)
    points, positions = plan.points.astype(np.float32), plan.grid.positions().astype(np.float32)
    plans = build_mpm._brick_plans(points, plan.grid.shape, positions, 7)
    assert len(plans) == 48 and all(bricks.count > 1 and bricks.rebucketed for bricks in plans)
    # ranked as plan_rebucket ranks them: the fewest exchange instructions per step, then the fewest bytes
    needs = [build_mpm._bricked_need(bricks, 7) for bricks in plans]
    costs = [(step, need) for need, _, step in needs]
    assert costs == sorted(costs)
    # the cheapest exchange needs too many bytes; the path takes the first plan that fits, plan_rebucket's choice
    chosen = build_mpm._device_path(plan, context).bricks
    first = next(bricks for bricks in plans if build_mpm._bricked_fits(bricks, 7))
    assert chosen == first
    assert not build_mpm._bricked_fits(plans[0], 7)
    active, node_index = host.stencil(points, np.ones(len(points), bool), positions, plan.grid.shape)
    assert chosen == spatial.plan_rebucket(plan.grid.shape, node_index, active, 7, build_mpm._PARTITION_BYTES,
                                           build_mpm._INSTRUCTION_LIMIT, build_mpm._STREAM_STEP_LIMIT)


def test_bricks_are_tried_when_the_wide_bytes_do_not_fit():
    # the step with re-bucketing keeps less per particle than the wide step with one brick, so a scene whose wide
    # bytes overflow one partition may still fit in bricks before it streams
    body = _dense_jelly()
    context = _probe([body], device="simulator")
    plan = build_mpm._plan([body], context)
    sizes = len(plan.points), tuple(plan.grid.shape), plan.boundary.count
    assert sizes[:2] == (27_000, (21, 21, 21))
    assert build_mpm._wide_bytes(*sizes) > build_mpm._PARTITION_BYTES
    path = build_mpm._device_path(plan, context)
    assert (path.name, path.partitions, path.stream) == ("bricked", 128, None)
    assert path.bricks.count > 1 and build_mpm._bricked_fits(path.bricks, sizes[2])
    numerics = build_mpm.numerics([body], context)
    assert numerics["mpm_rebucket"] == (1.0,) and numerics["mpm_nparticle"] == (float(path.bricks.nparticle),)
    unplanned = build_mpm._path(*sizes)                             # without particle positions: no bricks
    assert unplanned is None or unplanned.bricks is None


def test_bricked_scene_streams_when_its_slots_leave_the_hbm():
    # 11,520 slots take 28,036,104 bytes of HBM per environment (est.), 8,000 particles streamed 23,861,256
    body = _bricked_jelly()
    sizes = 8000, (43, 43, 43), 7
    assert build_mpm._stream_hbm_bytes(11_520, sizes[1], 7) == 28_036_104
    assert build_mpm._stream_hbm_bytes(*sizes) == 23_861_256
    assert build_mpm._HBM_BYTES // 28_036_104 == 459 and build_mpm._stream_envs(*sizes) == 539
    assert "mpm_brick_rows" in build_mpm.numerics([body], _probe([body], nenv=459, device="trainium"))
    numerics = build_mpm.numerics([body], _probe([body], nenv=460, device="trainium"))
    assert "mpm_brick_rows" not in numerics and numerics["mpm_stream_rows"] == (8.0,)
    assert numerics["mpm_nparticle"] == (8000.0,)
    build_mpm.numerics([body], _probe([body], nenv=539, device="trainium"))
    with pytest.raises(SceneError) as caught:
        build_mpm.numerics([body], _probe([body], nenv=540, device="trainium"))
    message = str(caught.value)
    assert "Cut into bricks, the closest plan of the 48 tried" in message
    assert "(2 bricks of 311 node rows, buckets of 5,760 slots, 11,520 slots in all)" in message
    assert "540 environments of 28,036,104 bytes of HBM" in message
    assert "At most 539 environments of this scene fit" in message and "'cpu'" in message


def test_bricked_frame_starts_in_bucket_order():
    from neuron_sim.mpm.core.mpm_spatial_step import host
    from neuron_sim.mpm.core.mpm_spatial_step import static as spatial

    body = _bricked_jelly()
    model, numerics, built = _bricked_model(body)
    context = _probe([body], device="simulator")
    bricks = build_mpm._device_path(build_mpm._plan([body], context), context).bricks
    options = built.options[0].make(Sim(model, 2, "cpu"))
    state = options.state
    identity = np.asarray(state["particle_id"])
    assert identity.shape == (2, 11_520)
    assert all(np.array_equal(np.sort(row), np.arange(11_520)) for row in identity)
    assert_array_equal(identity[0], identity[1])                # every environment starts alike
    order = np.argsort(identity[0])                             # slot of particle i
    valid, mass = np.asarray(state["particle_valid"])[0], np.asarray(state["particle_mass"])[0]
    assert valid[order[:8000]].all() and not valid[order[8000:]].any()
    assert (mass[order[8000:]] == 0).all()
    assert_allclose(float(np.sum(mass, dtype=np.float64)), float(np.sum(mass[order[:8000]], dtype=np.float64)))
    plan = build_mpm._plan([body], context)
    assert_array_equal(np.asarray(state["particle_position"])[0][order[:8000]], plan.points.astype(np.float32))
    active, node_index = host.stencil(state["particle_position"][0], valid, state["grid_position"][0],
                                      bricks.grid_shape)
    assert not spatial.strays(node_index, active, bricks).any()
    homes = spatial.homes(node_index, active, bricks)
    assert_array_equal(homes[active], spatial.slot_buckets(bricks)[active])


def test_build_refuses_a_model_that_declares_other_bricks():
    body = _bricked_jelly()
    numerics = build_mpm.numerics([body], _probe([body], device="simulator"))
    one_brick = {name: value for name, value in numerics.items() if name not in ("mpm_brick_rows", "mpm_rebucket")}
    model = mujoco.MjModel.from_xml_string(_xml(GROUND + PARKED, one_brick))
    built = build_mpm.build([body], _context(model, device=device_code("simulator")))
    with pytest.raises(SceneError, match="mpm_brick_rows"):
        built.options[0].make(Sim(model, 1, "cpu"))
    unbucketed = {name: value for name, value in numerics.items() if name != "mpm_rebucket"}
    cases = (
        # whole buckets, but not the build's slots
        ({**numerics, "mpm_nparticle": (11_776.0,)}, "mpm_nparticle"),
        # the bodies' particles alone: not whole buckets of the declared bricks, so no frame
        ({**numerics, "mpm_nparticle": (8000.0,)}, "mpm_nparticle"),
        # the same bricks with another drift: other windows, lead and padding
        ({**numerics, "mpm_brick_drift": (2.0,)}, "311 node rows, drift 2, re-bucketed"),
        # the same bricks without re-bucketing: another kernel
        (unbucketed, "311 node rows, drift 1, not re-bucketed"),
    )
    for declared, match in cases:
        model = mujoco.MjModel.from_xml_string(_xml(GROUND + PARKED, declared))
        built = build_mpm.build([body], _context(model, device=device_code("simulator")))
        with pytest.raises(SceneError, match=match):
            built.options[0].make(Sim(model, 1, "cpu"))


def test_bricked_frame_steps_like_the_reference_scene():
    # The bricked frame on the reference device (which ignores the partitions and keeps every slot in place): the
    # bodies' particles, read by particle_id, move as those of the scene built for cpu, to float32 rounding; the
    # spare slots stay where they are.
    body = _bricked_jelly()
    model, _, built = _bricked_model(body)
    sim = Sim(model, 1, "cpu", options=built.options)
    reference, reference_built, _ = _scene([body])
    solver = sim.solver("mpm")
    start = solver.read("particle_position", "particle_id")
    sim.step(2)
    reference.step(2)
    end = solver.read("particle_position", "particle_id")
    assert_array_equal(end["particle_id"], start["particle_id"])
    order = np.argsort(end["particle_id"][0])
    moved = end["particle_position"][0][order]
    assert_allclose(moved[:8000], _positions(reference, reference_built)[0], rtol=0, atol=1e-5)
    assert_array_equal(moved[8000:], start["particle_position"][0][order][8000:])


def test_huge_jelly_of_the_example_streams_from_hbm():
    body = _huge_jelly()
    assert body.count == 97_336 and build_mpm.grid_of([body]).shape == (40, 40, 58)
    sizes = 97_336, (40, 40, 58), 7
    assert build_mpm._wide_bytes(*sizes) == 809_900                 # far beyond one partition, even wide
    assert build_mpm._stream_choice(*sizes) == (8, 2)
    assert build_mpm._stream_bytes(*sizes, 8, 2) == 96_328
    assert build_mpm._stream_instructions(*sizes, 8, 2) == (873_321, 26_559_997)
    assert build_mpm._stream_hbm_bytes(*sizes) == 134_109_192 and build_mpm._stream_envs(*sizes) == 96
    for device in ("simulator", "trainium"):
        numerics = build_mpm.numerics([body], _probe([body], nenv=4, device=device))
        assert numerics["mpm_partitions"] == (128.0,) and numerics["mpm_nparticle"] == (97_336.0,)
        assert numerics["mpm_stream_rows"] == (8.0,) and numerics["mpm_stream_buffers"] == (2.0,)
        assert "mpm_brick_rows" not in numerics
    with pytest.raises(SceneError, match="At most 96 environments of this scene fit"):
        build_mpm.numerics([body], _probe([body], nenv=97, device="trainium"))


def test_most_streamed_particles_on_a_grid():
    # the particles of the streamed step are bounded by the HBM of a core and by the exchange one step runs
    for shape, nenv in (((43, 43, 43), 1), ((4, 4, 4), 1), ((4, 4, 4), 4)):
        most = build_mpm._most_stream_particles(shape, 7, nenv)
        assert most % 128 == 0 and most > build_mpm._most_wide_particles(shape, 7)
        assert build_mpm._path(most, shape, 7, nenv).name == "stream"
        assert build_mpm._path(most + 128, shape, 7, nenv) is None
    assert build_mpm._most_stream_particles((83, 83, 83), 7) == 0     # the grid alone overflows SBUF


@pytest.mark.simulator
def test_bricked_bytes_bound_what_the_rebucketed_kernel_build_counts():
    wide_kernel = pytest.importorskip("neuron_sim.mpm.core.mpm_wide_step.kernel")
    from neuron_sim.runtime import layout, loader

    body = _bricked_jelly()
    context = _probe([body], device="simulator")
    plan = build_mpm._plan([body], context)
    bricks = build_mpm._device_path(plan, context).bricks
    numerics = build_mpm.numerics([body], context)
    model = loader.put_model(mujoco.MjModel.from_xml_string(_xml(GROUND + PARKED, numerics)))
    kernel = wide_kernel.build(layout.with_partitions(model, 128))
    assert kernel.bricks == bricks and bricks.rebucketed
    # the step with re-bucketing: pairing, move, particle to grid and grid to particle in four brick loops
    assert kernel.op_kinds["brick_loop"] == 4
    # rebucket_bytes is a bound on the peak, not a replay, so the build counts at most what the builder refused on
    need, program, step = build_mpm._bricked_need(bricks, plan.boundary.count)
    assert kernel.sbuf_estimate <= need <= build_mpm._PARTITION_BYTES
    assert program < step < sum(kernel.instructions.values())


@pytest.mark.simulator
def test_bricked_jelly_steps_on_the_simulator():
    # 8,000 particles on 43 x 43 x 43 nodes in two bricks: the step re-buckets on the device, the handle reads the
    # particles in particle order, and they move as on the reference device to float32 rounding
    body = _bricked_jelly()
    sim, built, numerics = _scene([body], device="simulator")
    assert numerics["mpm_brick_rows"] == (311.0,) and numerics["mpm_rebucket"] == (1.0,)
    reference, reference_built, _ = _scene([body])
    start = _positions(sim, built)
    assert_allclose(start, _positions(reference, reference_built), rtol=0, atol=0)
    sim.step(2)
    reference.step(2)
    end = _positions(sim, built)
    assert np.isfinite(end).all() and end[..., 2].mean() < start[..., 2].mean()
    assert_allclose(end, _positions(reference, reference_built), rtol=0, atol=1e-5)


@pytest.mark.parametrize("device", ["simulator", "trainium"])
def test_host_material_is_not_size_checked_on_the_kernel_devices(device):
    """1,000 liquid particles: too many for one partition of the elastic step, which would take the wide path; the
    host advance keeps the one-partition frame on both kernel devices (on trainium since 2026-12-28)."""
    body = _jelly(material=materials.MpmLiquid())
    numerics = build_mpm.numerics([body], _probe([body], device=device))
    assert numerics["mpm_nparticle"] == (1000.0,)
    assert numerics == build_mpm.numerics([body], _probe([body], device="simulator"))
    elastic = _jelly()
    assert build_mpm._device_path(build_mpm._plan([elastic], _probe([elastic], device=device)),
                                  _probe([elastic], device=device)).partitions == 128


def test_force_free_link_warns_instead_of_refusing():
    body = _jelly()
    context = _probe([body], GROUND + CRATE, device="simulator", entities={"crate": ("crate",)})
    build_mpm.link_numerics([body], context, couple=("crate",))
    with pytest.warns(UserWarning, match="may fail"):
        build_mpm.build_linked([body], context, couple=("crate",))


# --------------------------------------------------------------------------------------------- stepping

def test_block_falls_and_stays_above_the_ground():
    body = _body(pos=(0.0, 0.0, 0.15))
    sim, built, _ = _scene([body])
    spacing = build_mpm.grid_of([body]).spacing
    start = _positions(sim, built)[0]
    sim.step(300)
    end = _positions(sim, built)[0]
    assert np.isfinite(end).all()
    assert end[:, 2].mean() < start[:, 2].mean() - 0.03
    assert end[:, 2].mean() > 0
    assert end[:, 2].min() > -spacing


def test_particles_on_grid_nodes_stay_bounded():
    # This domain puts every other particle layer on a grid node: once a particle moves, the node one cell away
    # gets a vanishing mass and the full weight gradient. Without the node mass floor the particles reached about
    # 1e19 m/s within 50 steps; with it the block falls and settles.
    body = _body(pos=(0.0, 0.0, 0.15), domain=((-0.3125, -0.3125, -0.0125), (0.3125, 0.3125, 0.4875)))
    sim, built, _ = _scene([body])
    grid = build_mpm.grid_of([body])
    offset = ((body.geometry.points - grid.origin) / grid.spacing) % 1.0
    assert np.isclose(np.minimum(offset, 1.0 - offset), 0.0).any()           # particles on nodes
    start = _positions(sim, built)[0]
    # Free fall before the ground (0.05 m below): every particle keeps falling at g, the light nodes take no force
    # but keep their momentum. Emptying them instead dragged the block to 0.0095 m of the 0.0125 m here.
    steps, dt, g = 50, 1e-3, 9.81                                           # EULER, mujoco gravity
    sim.step(steps)
    fall = _positions(sim, built)[0] - start
    speed = sim.solver("mpm").read("particle_velocity")["particle_velocity"][0]
    assert_allclose(fall[:, 2], -g * dt ** 2 * steps * (steps + 1) / 2, rtol=0, atol=1e-4)   # symplectic Euler
    assert_allclose(speed, np.broadcast_to([0.0, 0.0, -g * dt * steps], speed.shape), rtol=0, atol=1e-3)
    sim.step(300 - steps)
    end = _positions(sim, built)[0]
    speed = sim.solver("mpm").read("particle_velocity")["particle_velocity"]
    assert np.isfinite(end).all() and np.abs(speed).max() < 5.0             # free fall from 0.1 m: 1.4 m/s
    assert end[:, 2].mean() < start[:, 2].mean() - 0.03
    assert end[:, 2].min() > -grid.spacing


@pytest.mark.simulator
def test_block_falls_on_the_simulator():
    body = _body(pos=(0.0, 0.0, 0.15))
    sim, built, _ = _scene([body], device="simulator")
    start = _positions(sim, built)[0]
    sim.step(20)
    end = _positions(sim, built)[0]
    assert np.isfinite(end).all()
    assert end[:, 2].mean() < start[:, 2].mean()


@pytest.mark.simulator
def test_particles_on_grid_nodes_agree_with_the_reference_on_the_simulator():
    # the scene of test_particles_on_grid_nodes_stay_bounded: the kernel empties the light nodes as the reference
    # does (its first near-massless node appears within ten steps)
    body = _body(pos=(0.0, 0.0, 0.15), domain=((-0.3125, -0.3125, -0.0125), (0.3125, 0.3125, 0.4875)))
    sim, built, numerics = _scene([body], device="simulator")
    reference, reference_built, _ = _scene([body])
    assert numerics["mpm_mass_floor"][0] > 0
    sim.step(20)
    reference.step(20)
    end = _positions(sim, built)
    assert np.isfinite(end).all()
    assert_allclose(end, _positions(reference, reference_built), rtol=0, atol=1e-5)


@pytest.mark.simulator
@pytest.mark.parametrize("resolution, domain", [(0.04, OVER_SHIFTED_DOMAIN), (0.02, JELLY_DOMAIN)])
def test_wide_path_agrees_with_the_reference_on_the_simulator(resolution, domain):
    # 125 particles on 9 x 13 x 13 nodes and the cpu jelly (1,000 particles on 23 x 23 x 23) go wide. The exchange
    # sums in the matrix engine's order, so the two paths agree to a tolerance, not bit for bit.
    # OVER_DOMAIN itself puts particles on grid nodes, where the trilinear weight gradient jumps: the wide kernel
    # and the reference round 50 of its 250 particles into different cells, two valid stencils with different
    # forces, and part ways by about 1e-5 m in 20 steps (by 43 m without the node mass floor, which blows one of
    # them up). OVER_SHIFTED_DOMAIN keeps its grid with every particle a quarter cell off the nodes, as the default
    # domain of scene.build does.
    body = _jelly(resolution=resolution, domain=domain)
    sim, built, numerics = _scene([body], nenv=2, device="simulator")
    assert numerics["mpm_partitions"] == (128.0,)
    reference, reference_built, _ = _scene([body], nenv=2)
    start = _positions(sim, built)
    sim.step(20)
    reference.step(20)
    end = _positions(sim, built)
    assert np.isfinite(end).all() and end[..., 2].mean() < start[..., 2].mean()
    assert_allclose(end, _positions(reference, reference_built), rtol=0, atol=1e-5)


@pytest.mark.simulator
def test_large_jelly_steps_on_the_simulator():
    # the --large jelly of examples/mpm/jelly_on_ground.py: 8,000 particles over the 128 partitions of a core
    body = _jelly(resolution=LARGE_SPACING, domain=LARGE_DOMAIN)
    sim, built, numerics = _scene([body], device="simulator")
    assert numerics["mpm_partitions"] == (128.0,)
    reference, reference_built, _ = _scene([body])
    start = _positions(sim, built)
    sim.step(2)
    reference.step(2)
    end = _positions(sim, built)
    assert np.isfinite(end).all() and end[..., 2].mean() < start[..., 2].mean()
    assert_allclose(end, _positions(reference, reference_built), rtol=0, atol=1e-5)


@pytest.mark.simulator
def test_streamed_cube_steps_on_the_simulator():
    # 27,000 particles on 4 x 4 x 4 nodes: too large for the wide step, so the particles stream from HBM
    body = _cube_on_the_smallest_grid(30)
    sim, built, numerics = _scene([body], device="simulator")
    assert numerics["mpm_partitions"] == (128.0,) and numerics["mpm_stream_rows"]
    reference, reference_built, _ = _scene([body])
    start = _positions(sim, built)
    sim.step(2)
    reference.step(2)
    end = _positions(sim, built)
    assert np.isfinite(end).all() and end[..., 2].mean() < start[..., 2].mean()
    assert_allclose(end, _positions(reference, reference_built), rtol=0, atol=1e-5)
