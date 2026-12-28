"""The deformable set of a scene: kind, source, material and keyword checks, the one-link rule, model numerics,
the Options of every builder and the views handed to the handles.

The set is used here without a Scene: a ``mujoco.MjSpec`` stands for the scene's specification and
``prepare`` / ``options`` are called as ``Scene.build`` calls them.
"""

import mujoco
import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim.deformables import assembly, shapes
from neuron_sim.deformables.assembly import DeformableSet
from neuron_sim.deformables.bodies import View
from neuron_sim.deformables.handles import DeformableEntity
from neuron_sim.deformables.materials import Cable, Cloth, FemElastic, MpmElastic, PbdCloth, SphLiquid
from neuron_sim.errors import InvalidArgumentError, InvalidTypeError, SceneError

XML = """<mujoco>
  <option timestep="0.001" integrator="Euler"/>
  <worldbody>
    <geom name="ground" type="plane" size="0 0 0.05"/>
    <body name="crate" pos="2 0 1">
      <freejoint/>
      <geom name="crate" type="box" size=".05 .05 .05" mass="1"/>
    </body>
  </worldbody>
</mujoco>"""

CLASH = XML.replace("<worldbody>", '<custom><numeric name="mpm_nparticle" data="1"/></custom><worldbody>')

DOMAIN = ((-0.3, -0.3, 0.0), (0.3, 0.3, 0.6))
MPM_NUMERICS = ("mpm_nparticle", "mpm_grid_shape", "mpm_nneighbor", "mpm_nplane", "mpm_mass_floor")
BOX = ("shape", shapes.Box((0.1, 0.1, 0.1)))
FIRST = (((-1.0, -1.0, -1.0), (-0.19, 1.0, 1.0)))          # the -x end of a 0.4 m beam at the origin


def _jelly(deformables, name="jelly", pos=(0.0, 0.0, 0.2), **keywords):
    return deformables.add("mpm", BOX, MpmElastic(youngs_modulus=1e5), shapes.Placement(pos=pos), name=name,
                           resolution=0.025, domain=DOMAIN, **keywords)


def _water(deformables, name="water", **keywords):
    return deformables.add("sph", ("shape", shapes.Box((0.2, 0.2, 0.2))), SphLiquid(stiffness=1.0),
                           shapes.Placement(pos=(0.0, 0.0, 0.1)), name=name, resolution=0.05, domain=DOMAIN,
                           **keywords)


def _beam(deformables, name="beam", **keywords):
    return deformables.add("fem", ("shape", shapes.Box((0.4, 0.1, 0.1))), FemElastic(youngs_modulus=2e5),
                           shapes.Placement(), name=name, resolution=0.05, **keywords)


def _rope(deformables, name="rope", **keywords):
    return deformables.add("cable", ("shape", shapes.Polyline.line((0.0, 0.0, 1.0), (0.5, 0.0, 1.0))), Cable(),
                           None, name=name, resolution=0.1, **keywords)


def _numerics(spec):
    return [str(element.name) for element in spec.numerics]


def _options(deformables, xml=XML, *, nenv=1, code="reference", dtype=np.float32, user=(), roots=None):
    """``prepare``, the final compile and ``options``, as ``Scene.build`` runs them."""
    spec = mujoco.MjSpec.from_string(xml)
    deformables.prepare(spec, roots or {}, nenv, code, dtype)
    model = spec.compile()
    return deformables.options(model, roots or {}, nenv, code, dtype, user), model


# --------------------------------------------------------------------------------------------- the module

def test_operator_lists_the_public_names():
    assert assembly.OPERATOR.name == "assembly"
    assert assembly.OPERATOR.host == ("DeformableSet",)
    assert assembly.OPERATOR.status == "reference"


def test_an_empty_set_builds_nothing():
    deformables = DeformableSet()
    spec = mujoco.MjSpec.from_string(XML)
    deformables.prepare(spec, {}, 1, "reference", np.float32)
    assert _numerics(spec) == []
    assert deformables.options(spec.compile(), {}, 1, "reference", np.float32, ()) == ()
    assert len(deformables) == 0 and deformables.warmup and not deformables.stepwise


# --------------------------------------------------------------------------------------------- add

def test_kind_is_matched_in_any_case_and_indexed_per_kind():
    deformables = DeformableSet()
    first = _jelly(deformables, "a")
    beam = _beam(deformables)
    second = deformables.add("Mpm", BOX, None, shapes.Placement(pos=(0.1, 0.0, 0.2)), name="b", resolution=0.025)
    assert isinstance(first, DeformableEntity) and not first.bound
    assert (first.kind, beam.kind, second.kind) == ("mpm", "fem", "mpm")
    assert [(body.name, body.index) for body in deformables.bodies] == [("a", 0), ("beam", 0), ("b", 1)]
    assert len(deformables) == 3


def test_unknown_kind_lists_the_kinds():
    with pytest.raises(SceneError, match="kinds: mpm, sph, pbd, fem, cloth, cable"):
        DeformableSet().add("jelly", BOX, None, None, name="x")


def test_a_name_is_used_once():
    deformables = DeformableSet()
    _jelly(deformables)
    with pytest.raises(SceneError, match="already used"):
        _jelly(deformables)


@pytest.mark.parametrize("kind, keywords, valid", [
    ("mpm", {"grid_size": 0.05}, "grid_spacing, wall_friction"),
    ("mpm", {"contact_band": 1.5}, "grid_spacing, wall_friction; contact_band belongs to .*build_linked"),
    ("sph", {"wall": "box"}, "walls, smoothing"),
    ("cloth", {"tetrahedralizer": "voxel"}, "valid cloth keywords: weight"),
    ("cable", {"weight": False}, "max_stretch"),
])
def test_unknown_keywords_list_the_valid_ones(kind, keywords, valid):
    with pytest.raises(SceneError, match=valid):
        DeformableSet().add(kind, BOX, None, None, name="x", options=keywords)


def test_the_default_material_is_the_first_of_the_kind():
    handle = DeformableSet().add("sph", ("shape", shapes.Box((0.2, 0.2, 0.2))), None, None, name="water",
                                 resolution=0.05)
    assert isinstance(handle.material, SphLiquid)


def test_a_material_of_another_kind_names_its_kind():
    with pytest.raises(SceneError, match="FemElastic is a material of fem bodies"):
        DeformableSet().add("mpm", BOX, FemElastic(), None, name="x")


def test_a_material_class_asks_for_an_instance():
    with pytest.raises(SceneError, match=r"MpmElastic\(\)"):
        DeformableSet().add("mpm", BOX, MpmElastic, None, name="x")


def test_a_source_the_kind_does_not_take_is_refused():
    with pytest.raises(SceneError, match="mpm bodies take shape=, mesh=, points=, not file="):
        DeformableSet().add("mpm", ("file", "beam.msh"), None, None, name="x")
    with pytest.raises(SceneError, match="unknown source 'volume'; sources: 'shape', 'mesh', 'file', 'tets', 'points'"):
        DeformableSet().add("mpm", ("volume", np.zeros((4, 3))), None, None, name="x")


@pytest.mark.parametrize("kind, source, match", [
    ("cloth", ("points", (np.zeros((4, 3)), None)), "cloth bodies take shape=, mesh=, not points="),
    ("cable", ("tets", (np.zeros((4, 3)), np.array([[0, 1, 2, 3]]))), "cable bodies take shape=, not tets="),
    ("sph", ("tets", (np.zeros((4, 3)), np.array([[0, 1, 2, 3]]))),
     "sph bodies take shape=, mesh=, points=, not tets="),
    ("fem", ("points", (np.zeros((4, 3)), None)), "fem bodies take shape=, mesh=, file=, tets=, not points="),
])
def test_array_sources_are_refused_by_kinds_that_do_not_take_them(kind, source, match):
    with pytest.raises(SceneError, match=match):
        DeformableSet().add(kind, source, None, None, name="x")


def test_array_sources_reach_the_builders():
    nodes = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.1]])
    beam = DeformableSet().add("fem", ("tets", (nodes, np.array([[0, 1, 2, 3]]))), None, None, name="beam")
    assert beam.count == 4 and beam.tets.shape == (1, 4)
    drops = DeformableSet().add("sph", ("points", (nodes, 0.05)), None, None, name="drops")
    np.testing.assert_array_equal(drops.rest_positions, nodes)
    np.testing.assert_allclose(drops._body.geometry.volume, 0.05 ** 3)


@pytest.mark.parametrize("kind", ["mpm", "sph"])
def test_particles_cannot_be_pinned_or_attached(kind):
    with pytest.raises(SceneError, match="particles cannot be pinned"):
        DeformableSet().add(kind, BOX, None, None, name="x", pin=[0])
    with pytest.raises(SceneError, match="particles cannot be attached"):
        DeformableSet().add(kind, BOX, None, None, name="x", attach=[([0], "crate")])


@pytest.mark.parametrize("kind", ["fem", "pbd", "cloth", "cable"])
def test_couple_is_for_sph_only(kind):
    with pytest.raises(SceneError, match="use attach="):
        DeformableSet().add(kind, BOX, None, None, name="x", couple="all")


def test_mpm_couple_is_refused_with_the_reason():
    with pytest.raises(SceneError, match="force-free"):
        _jelly(DeformableSet(), couple=True)


@pytest.mark.parametrize("kind", ["fem", "pbd", "cloth", "cable"])
def test_domain_is_for_mpm_and_sph_only(kind):
    with pytest.raises(SceneError, match="domain="):
        DeformableSet().add(kind, BOX, None, None, name="x", domain=DOMAIN)


@pytest.mark.parametrize("couple, stored", [
    (None, None), (False, None), (True, "all"), ("all", "all"), ("crate", ("crate",)), (["a", "b"], ("a", "b")),
])
def test_couple_values(couple, stored):
    handle = _water(DeformableSet(), couple=couple)
    assert handle._body.couple == stored


@pytest.mark.parametrize("couple", [3, "", [], ["a", 1]])
def test_bad_couple_values(couple):
    with pytest.raises(SceneError, match="couple must be"):
        _water(DeformableSet(), couple=couple)


def test_pin_and_attach_become_masks():
    deformables = DeformableSet()
    beam = _beam(deformables, pin=FIRST, attach=(lambda p: p[:, 0] > 0.19, "crate"))
    body = deformables.bodies[0]
    x = beam.rest_positions[:, 0]
    np.testing.assert_array_equal(body.pin, x < -0.19)
    (mask, target), = body.attach
    assert target == "crate"
    np.testing.assert_array_equal(mask, x > 0.19)
    np.testing.assert_array_equal(beam.pinned, body.pin)


def test_attach_takes_a_list_of_pairs():
    deformables = DeformableSet()
    _beam(deformables, attach=[(lambda p: p[:, 0] > 0.19, "crate"), (FIRST, "post")])
    assert [target for _, target in deformables.bodies[0].attach] == ["crate", "post"]


@pytest.mark.parametrize("attach", ["crate", {"crate": [0]}, [([0], 3)], [[0]]])
def test_bad_attach_values(attach):
    with pytest.raises(SceneError, match="attach"):
        _beam(DeformableSet(), attach=attach)


def test_an_empty_pin_selection_is_refused():
    with pytest.raises(SceneError, match="pin: the selector picks no point"):
        _beam(DeformableSet(), pin=((5.0, 5.0, 5.0), (6.0, 6.0, 6.0)))


# --------------------------------------------------------------------------------------------- one link

def test_two_kinds_that_need_a_coupling_link_are_refused():
    deformables = DeformableSet()
    _water(deformables, couple="all")
    with pytest.raises(SceneError, match="one coupling link per simulation"):
        _beam(deformables, attach=[(FIRST, "crate")])
    assert len(deformables) == 1


def test_the_one_link_rule_holds_in_either_order():
    deformables = DeformableSet()
    _beam(deformables, attach=[(FIRST, "crate")])
    with pytest.raises(SceneError, match="one coupling link per simulation"):
        _water(deformables, couple="all")


def test_bodies_of_one_kind_may_all_attach():
    deformables = DeformableSet()
    _beam(deformables, "a", attach=[(FIRST, "crate")])
    _beam(deformables, "b", attach=[(FIRST, "crate")])
    _water(deformables)                                  # an uncoupled liquid needs no link
    assert len(deformables) == 3


# --------------------------------------------------------------------------------------------- numerics

def test_prepare_adds_the_numerics_once():
    deformables = DeformableSet()
    jelly = _jelly(deformables)
    spec = mujoco.MjSpec.from_string(XML)
    deformables.prepare(spec, {}, 1, "reference", np.float32)
    assert sorted(_numerics(spec)) == sorted(MPM_NUMERICS)
    deformables.prepare(spec, {}, 1, "reference", np.float32)  # a retried build replaces them
    assert sorted(_numerics(spec)) == sorted(MPM_NUMERICS)
    model = spec.compile()
    assert model.numeric("mpm_nparticle").data[0] == jelly.count
    assert model.numeric("mpm_nneighbor").data[0] == 8
    assert len(model.numeric("mpm_grid_shape").data) == 3


def test_kinds_without_numerics_add_none():
    deformables = DeformableSet()
    _beam(deformables)
    _water(deformables)
    spec = mujoco.MjSpec.from_string(XML)
    deformables.prepare(spec, {}, 1, "reference", np.float32)
    assert _numerics(spec) == []


def test_a_numeric_the_scene_already_declares_is_refused():
    deformables = DeformableSet()
    _jelly(deformables)
    with pytest.raises(SceneError, match="already declares the custom numeric 'mpm_nparticle'"):
        deformables.prepare(mujoco.MjSpec.from_string(CLASH), {}, 1, "reference", np.float32)


def test_cable_numerics_count_the_cables():
    deformables = DeformableSet()
    _rope(deformables, "a")
    _rope(deformables, "b")
    spec = mujoco.MjSpec.from_string(XML)
    deformables.prepare(spec, {}, 1, "sim", np.float32)
    model = spec.compile()
    assert model.numeric("cable_ncable").data[0] == 2
    assert model.numeric("cable_capacity").data[0] == deformables.bodies[0].count


# --------------------------------------------------------------------------------------------- options

def test_options_give_every_handle_its_view_and_one_shared_list():
    deformables = DeformableSet()
    a = _jelly(deformables, "a", pos=(0.0, -0.1, 0.2))
    b = _jelly(deformables, "b", pos=(0.0, 0.1, 0.2))
    beam = _beam(deformables)
    options, _ = _options(deformables)
    assert sorted(option.topic for option in options) == ["fem", "mpm"]
    for handle in (a, b, beam):
        assert isinstance(handle._view, View)
    assert a._view is not b._view
    assert a._after is b._after is beam._after
    assert len(a._after) == 3
    assert deformables.warmup and not deformables.stepwise


def test_a_cable_keeps_the_warmup_and_binds_after_a_step():
    """A free cable binds its next frame on the host between steps (``stepwise``: the gym adapters bind it after
    their step); ``sim.step`` binds it itself, so the warm-up step of ``Scene.build`` runs."""
    deformables = DeformableSet()
    rope = _rope(deformables)
    options, _ = _options(deformables, code="sim")
    assert [option.topic for option in options] == ["cable"]
    assert rope._view is not None
    assert deformables.warmup
    assert deformables.stepwise


def test_a_cable_tied_to_a_rigid_body_keeps_the_warmup_and_steps_at_once():
    deformables = DeformableSet()
    _rope(deformables, pin=[0], attach=[(-1, "crate")])
    options, _ = _options(deformables, code="sim")
    assert [option.topic for option in options] == ["coupling"]
    assert deformables.warmup
    assert not deformables.stepwise


def test_a_user_options_of_a_deformable_topic_is_refused():
    deformables = DeformableSet()
    _jelly(deformables)
    with pytest.raises(SceneError, match="ns.mpm.Options"):
        _options(deformables, user=(ns.mpm.Options(state={}),))


def test_a_user_coupling_options_next_to_a_coupled_body_is_refused():
    deformables = DeformableSet()
    _water(deformables, couple="all")
    with pytest.raises(SceneError, match="one coupling link per simulation"):
        _options(deformables, user=(ns.coupling.Options(ns.coupling.Link("pbd", "rigid")),))


def test_a_user_coupling_step_of_a_deformable_kind_is_refused():
    deformables = DeformableSet()
    _jelly(deformables)
    with pytest.raises(SceneError, match="advance mpm"):
        _options(deformables, user=(ns.coupling.Options(ns.coupling.Link("mpm", "rigid")),))


def test_user_options_of_other_topics_pass():
    deformables = DeformableSet()
    _beam(deformables)
    options, _ = _options(deformables, user=(ns.mpm.Options(state={}),))
    assert [option.topic for option in options] == ["fem"]


def test_options_check_nenv_and_dtype():
    deformables = DeformableSet()
    _beam(deformables)
    spec = mujoco.MjSpec.from_string(XML)
    model = spec.compile()
    with pytest.raises(InvalidArgumentError):
        deformables.options(model, {}, -1, "reference", np.float32, ())
    with pytest.raises(InvalidTypeError):
        deformables.options(model, {}, 1.5, "reference", np.float32, ())
    with pytest.raises(InvalidTypeError):
        deformables.options(model, {}, 1, "reference", np.int32, ())


def test_builder_refusals_pass_through():
    deformables = DeformableSet()
    _rope(deformables)
    with pytest.raises(SceneError, match="simulator"):
        _options(deformables, code="reference")


def test_cloth_and_pbd_bodies_build_together():
    deformables = DeformableSet()
    sheet = deformables.add("cloth", ("shape", shapes.Sheet((0.2, 0.2))), Cloth(youngs_modulus=50.0), None,
                            name="sheet", resolution=0.05)
    tissue = deformables.add("pbd", ("shape", shapes.Sheet((0.3, 0.3))), PbdCloth(), shapes.Placement(pos=(1, 0, 0)),
                             name="tissue", resolution=0.1)
    options, _ = _options(deformables, nenv=2)
    assert sorted(option.topic for option in options) == ["cloth", "pbd"]
    assert sheet._view.kind == "cloth" and tissue._view.kind == "pbd"
