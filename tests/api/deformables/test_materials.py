"""Materials of deformable bodies: defaults, documented units, Lamé conversions, checks, kinds and devices."""

import dataclasses
import math
import re

import numpy as np
import pytest

import neuron_sim.deformables.materials as materials
from neuron_sim.errors import SceneError

CLASSES = tuple(cls for classes in materials.KIND_MATERIALS.values() for cls in classes)

DEFAULTS = {
    materials.MpmElastic: dict(youngs_modulus=3e5, poisson_ratio=0.2, density=1000.0),
    materials.MpmLiquid: dict(bulk_modulus=2e5, viscosity=1e-3, density=1000.0),
    materials.MpmPlastic: dict(youngs_modulus=3e5, poisson_ratio=0.2, density=1000.0, yield_stress=1e4,
                               hardening=0.0),
    materials.MpmSand: dict(youngs_modulus=3e5, poisson_ratio=0.3, density=1600.0, friction=0.6),
    materials.SphLiquid: dict(rest_density=1000.0, stiffness=1e4, viscosity=0.0),
    materials.FemElastic: dict(youngs_modulus=1e5, poisson_ratio=0.3, density=1000.0, bulk_damping=0.0,
                               shear_damping=0.0),
    materials.FemPlastic: dict(youngs_modulus=1e5, poisson_ratio=0.3, density=1000.0, yield_stress=1e4,
                               hardening=0.0),
    materials.FemViscoelastic: dict(youngs_modulus=1e5, poisson_ratio=0.3, density=1000.0,
                                    branch_youngs_modulus=5e4, relaxation_time=0.1),
    materials.PbdElastic: dict(density=1000.0, stretch_compliance=1e-6, iterations=10, substeps=1,
                               mode="compliant"),
    materials.PbdCloth: dict(areal_density=0.2, stretch_compliance=1e-7, area_compliance=1e-6,
                             bend_compliance=1e-4, iterations=10, mode="mixed"),
    materials.PbdParticles: dict(density=1000.0, mode="distance"),
    materials.Cloth: dict(youngs_modulus=1e3, poisson_ratio=0.3, areal_density=0.2, bending_stiffness=1e-4,
                          damping=0.0, air_density=0.0, drag_normal=1.0, drag_tangent=0.0),
    materials.Cable: dict(stiffness=1e3, damping=1.0, bending_stiffness=1e-3, linear_density=0.1,
                          transient_stiffness=0.0, relaxation_time=1.0),
}

ALL = ("cpu", "simulator", "trainium")        # the public names Sim.device gives
HOST = ("cpu", "simulator")
KIND_DEVICES = {
    materials.MpmElastic: ("mpm", ALL),
    materials.MpmLiquid: ("mpm", ALL),
    materials.MpmPlastic: ("mpm", ALL),
    materials.MpmSand: ("mpm", ALL),
    materials.SphLiquid: ("sph", ALL),
    materials.FemElastic: ("fem", ALL),
    materials.FemPlastic: ("fem", HOST),
    materials.FemViscoelastic: ("fem", HOST),
    materials.PbdElastic: ("pbd", ALL),
    materials.PbdCloth: ("pbd", ALL),
    materials.PbdParticles: ("pbd", ALL),
    materials.Cloth: ("cloth", ALL),
    materials.Cable: ("cable", ("simulator", "trainium")),
}


def test_every_class_is_listed_once():
    assert set(CLASSES) == set(DEFAULTS) == set(KIND_DEVICES)
    assert len(CLASSES) == len(set(CLASSES))


@pytest.mark.parametrize("cls", list(DEFAULTS), ids=lambda cls: cls.__name__)
def test_defaults(cls):
    material = cls()
    assert dataclasses.asdict(material) == DEFAULTS[cls]
    assert material == cls()
    assert hash(material) == hash(cls())


@pytest.mark.parametrize("cls", CLASSES, ids=lambda cls: cls.__name__)
def test_every_field_is_documented_with_its_unit(cls):
    doc = cls.__doc__
    for field in dataclasses.fields(cls):
        match = re.search(rf"^\s*{field.name} : \S[^\n]*\n(\s+\S[^\n]*)", doc, re.MULTILINE)
        assert match, f"{cls.__name__}.{field.name} is not documented"
        description = match.group(1).strip()
        if description.startswith("In "):        # dimensionless fields carry no unit
            assert re.match(r"In \S[^.]*\.", description), f"{cls.__name__}.{field.name} has an empty unit"


def test_units_of_the_main_fields():
    expected = {
        (materials.MpmElastic, "youngs_modulus"): "Pa",
        (materials.MpmElastic, "density"): "kg/m^3",
        (materials.MpmLiquid, "viscosity"): "Pa s",
        (materials.SphLiquid, "stiffness"): "m^2/s^2",
        (materials.FemViscoelastic, "relaxation_time"): "s",
        (materials.PbdElastic, "stretch_compliance"): "m/N",
        (materials.PbdCloth, "area_compliance"): "m^3/N",
        (materials.Cloth, "youngs_modulus"): "N/m",
        (materials.Cloth, "areal_density"): "kg/m^2",
        (materials.Cloth, "bending_stiffness"): "N m",
        (materials.Cable, "stiffness"): "N",
        (materials.Cable, "bending_stiffness"): "N m^2",
        (materials.Cable, "linear_density"): "kg/m",
    }
    for (cls, name), unit in expected.items():
        assert re.search(rf"^\s*{name} : [^\n]*\n\s+In {re.escape(unit)}\.", cls.__doc__, re.MULTILINE), (
            cls.__name__, name)


def test_module_docstring_tables_every_class_and_what_is_missing():
    doc = materials.__doc__
    for cls in CLASSES:
        assert cls.__name__ in doc
    for kind, entries in materials.NOT_AVAILABLE.items():
        for model, _ in entries:
            assert model in doc, (kind, model)


@pytest.mark.parametrize("youngs, ratio, expected", [
    (1e5, 0.25, (4e4, 4e4)),
    (3e5, 0.2, (6e4 / 0.72, 1.25e5)),
    (2e3, 0.0, (0.0, 1e3)),
    (2.6e3, 0.3, (780 / 0.52, 1e3)),
])
def test_lame_against_hand_values(youngs, ratio, expected):
    lam, mu = materials.lame(youngs, ratio)
    assert isinstance(lam, float) and isinstance(mu, float)
    assert lam == pytest.approx(expected[0], rel=1e-12)
    assert mu == pytest.approx(expected[1], rel=1e-12)


@pytest.mark.parametrize("youngs, ratio, expected", [
    (1e5, 0.25, 1e5 / 1.5),
    (3e5, 0.2, 3e5 / 1.8),
    (3e3, 0.0, 1e3),
])
def test_bulk_against_hand_values(youngs, ratio, expected):
    assert materials.bulk(youngs, ratio) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("youngs, ratio", [(1e5, 0.25), (3e5, 0.2), (7.5e6, 0.45), (1.0, 0.0)])
def test_bulk_is_lambda_plus_two_thirds_mu(youngs, ratio):
    lam, mu = materials.lame(youngs, ratio)
    assert materials.bulk(youngs, ratio) == pytest.approx(lam + 2 * mu / 3, rel=1e-12)
    assert mu == pytest.approx(youngs / (2 * (1 + ratio)), rel=1e-12)


@pytest.mark.parametrize("youngs, ratio", [(1e5, 0.5), (1e5, 0.6), (1e5, -0.1), (-1.0, 0.3),
                                           (math.nan, 0.3), (1e5, math.inf), ("1e5", 0.3), (True, 0.3)])
def test_conversions_refuse_bad_values(youngs, ratio):
    with pytest.raises(SceneError):
        materials.lame(youngs, ratio)
    with pytest.raises(SceneError):
        materials.bulk(youngs, ratio)


def test_cloth_membrane_lame_is_plane_stress():
    lam, mu = materials.Cloth().membrane_lame()
    assert lam == pytest.approx(300 / 0.91, rel=1e-12)
    assert mu == pytest.approx(1000 / 2.6, rel=1e-12)
    assert materials.Cloth(poisson_ratio=0.0).membrane_lame() == (0.0, 500.0)


@pytest.mark.parametrize("cls, kwargs", [
    (materials.MpmElastic, dict(youngs_modulus=-1.0)),
    (materials.MpmElastic, dict(youngs_modulus=0.0)),
    (materials.MpmElastic, dict(poisson_ratio=0.5)),
    (materials.MpmElastic, dict(poisson_ratio=-0.1)),
    (materials.MpmElastic, dict(density=math.nan)),
    (materials.MpmElastic, dict(density=math.inf)),
    (materials.MpmElastic, dict(density=0.0)),
    (materials.MpmElastic, dict(density="1000")),
    (materials.MpmElastic, dict(density=True)),
    (materials.MpmElastic, dict(density=np.ones(2))),
    (materials.MpmLiquid, dict(bulk_modulus=-1.0)),
    (materials.MpmLiquid, dict(viscosity=-1e-3)),
    (materials.MpmPlastic, dict(yield_stress=-1.0)),
    (materials.MpmPlastic, dict(hardening=math.nan)),
    (materials.MpmSand, dict(friction=-0.1)),
    (materials.SphLiquid, dict(rest_density=0.0)),
    (materials.SphLiquid, dict(stiffness=-1.0)),
    (materials.SphLiquid, dict(viscosity=math.inf)),
    (materials.FemElastic, dict(shear_damping=-1.0)),
    (materials.FemPlastic, dict(poisson_ratio=0.5)),
    (materials.FemViscoelastic, dict(relaxation_time=0.0)),
    (materials.FemViscoelastic, dict(branch_youngs_modulus=-1.0)),
    (materials.PbdElastic, dict(stretch_compliance=-1e-6)),
    (materials.PbdElastic, dict(iterations=-1)),
    (materials.PbdElastic, dict(iterations=2.5)),
    (materials.PbdElastic, dict(iterations=True)),
    (materials.PbdElastic, dict(substeps=0)),
    (materials.PbdElastic, dict(mode="mixed")),
    (materials.PbdElastic, dict(mode="distance", substeps=2)),
    (materials.PbdCloth, dict(mode="distance")),
    (materials.PbdCloth, dict(areal_density=0.0)),
    (materials.PbdParticles, dict(mode="compliant")),
    (materials.Cloth, dict(poisson_ratio=0.5)),
    (materials.Cloth, dict(air_density=-1.0)),
    (materials.Cable, dict(linear_density=0.0)),
    (materials.Cable, dict(relaxation_time=0.0)),
    (materials.Cable, dict(damping=-1.0)),
])
def test_validation_refuses(cls, kwargs):
    with pytest.raises(SceneError, match=cls.__name__):
        cls(**kwargs)


def test_refusal_is_a_value_error():
    with pytest.raises(ValueError):
        materials.MpmElastic(poisson_ratio=0.7)


def test_values_are_normalised():
    material = materials.MpmElastic(youngs_modulus=np.float32(2e5), density=900)
    assert type(material.youngs_modulus) is float and type(material.density) is float
    assert material.density == 900.0
    pbd = materials.PbdElastic(iterations=np.int64(4), substeps=np.int32(2))
    assert type(pbd.iterations) is int and pbd.iterations == 4 and pbd.substeps == 2
    assert materials.PbdElastic(mode="distance").mode == "distance"


def test_materials_are_frozen():
    material = materials.FemElastic()
    with pytest.raises(dataclasses.FrozenInstanceError):
        material.youngs_modulus = 1.0


@pytest.mark.parametrize("cls", list(KIND_DEVICES), ids=lambda cls: cls.__name__)
def test_kind_devices_and_model(cls):
    kind, devices = KIND_DEVICES[cls]
    assert cls.kind == kind
    assert cls.devices == devices
    assert set(cls.devices) <= set(ALL)
    assert isinstance(cls.model, str) and cls.model
    assert cls in materials.KIND_MATERIALS[kind]
    assert "kind" not in {field.name for field in dataclasses.fields(cls)}


def test_devices_are_the_names_sim_device_gives():
    from neuron_sim.runtime.device_names import LONG_NAMES

    for cls in KIND_DEVICES:
        assert set(cls.devices) <= set(LONG_NAMES.values())


def test_cloth_weight_runs_on_every_device():
    assert materials.Cloth.weight_devices == ALL


def test_kind_materials_keys_and_defaults_first():
    assert tuple(materials.KIND_MATERIALS) == ("mpm", "sph", "pbd", "fem", "cloth", "cable")
    firsts = {kind: classes[0] for kind, classes in materials.KIND_MATERIALS.items()}
    assert firsts == {"mpm": materials.MpmElastic, "sph": materials.SphLiquid, "pbd": materials.PbdElastic,
                      "fem": materials.FemElastic, "cloth": materials.Cloth, "cable": materials.Cable}


@pytest.mark.parametrize("kind", ["mpm", "sph", "pbd", "fem", "cloth", "cable"])
def test_default_material_is_the_first_class(kind):
    material = materials.default_material(kind)
    first = materials.KIND_MATERIALS[kind][0]
    assert type(material) is first
    assert material == first()


def test_default_material_refuses_an_unknown_kind():
    with pytest.raises(SceneError, match="mpm"):
        materials.default_material("mmp")


def test_not_available_names_the_missing_models():
    assert set(materials.NOT_AVAILABLE) == set(materials.KIND_MATERIALS)
    names = {model for model, _ in materials.NOT_AVAILABLE["mpm"]}
    assert {"snow", "corotated", "Neo-Hookean"} <= names
    assert {"Neo-Hookean", "corotated"} <= {model for model, _ in materials.NOT_AVAILABLE["fem"]}
    assert "liquid" in {model for model, _ in materials.NOT_AVAILABLE["pbd"]}
    for entries in materials.NOT_AVAILABLE.values():
        for model, reason in entries:
            assert isinstance(model, str) and model
            assert isinstance(reason, str) and reason


def test_masses_from_densities():
    assert materials.MpmElastic(density=500).particle_mass(2e-3) == pytest.approx(1.0)
    assert materials.SphLiquid(rest_density=800).particle_mass(1e-3) == pytest.approx(0.8)
    assert materials.FemElastic(density=2000).particle_mass(0.5) == pytest.approx(1000.0)
    volumes = np.array([1e-3, 2e-3, 0.0])
    np.testing.assert_allclose(materials.PbdParticles(density=1000).particle_mass(volumes), [1.0, 2.0, 0.0])
    assert materials.Cloth(areal_density=0.3).node_mass(2.0) == pytest.approx(0.6)
    assert materials.PbdCloth(areal_density=0.1).node_mass(5.0) == pytest.approx(0.5)
    np.testing.assert_allclose(materials.Cable(linear_density=0.2).node_mass(np.array([0.5, 1.0])), [0.1, 0.2])
    with pytest.raises(SceneError):
        materials.MpmElastic().particle_mass(-1.0)
    with pytest.raises(SceneError):
        materials.Cloth().node_mass(np.array([1.0, np.nan]))


def test_mpm_frame_moduli_and_stress_constants():
    lam, mu = materials.lame(3e5, 0.2)
    moduli = materials.MpmElastic().particle_moduli()
    assert moduli["lame_lambda"] == pytest.approx(lam) and moduli["shear_modulus"] == pytest.approx(mu)
    assert moduli["bulk_modulus"] == pytest.approx(materials.bulk(3e5, 0.2)) and moduli["viscosity"] == 0.0
    assert materials.MpmElastic.stress == "mpm_stress_scatter"
    assert materials.MpmElastic().stress_constants() == {}

    liquid = materials.MpmLiquid(bulk_modulus=1e5, viscosity=2e-3)
    assert liquid.stress == "mpm_fluid_stress"
    assert liquid.particle_moduli() == dict(lame_lambda=0.0, shear_modulus=0.0, bulk_modulus=1e5, viscosity=2e-3)

    plastic = materials.MpmPlastic(yield_stress=5e3, hardening=1e3)
    assert plastic.stress == "mpm_deviatoric_plasticity"
    assert plastic.stress_constants() == dict(yield_stress=5e3, hardening_modulus=1e3)

    sand = materials.MpmSand(youngs_modulus=2.6e5, poisson_ratio=0.3, friction=0.5)
    assert sand.stress == "mpm_frictional_yield"
    constants = sand.stress_constants()
    assert constants["shear_modulus"] == pytest.approx(1e5) and constants["friction"] == 0.5


def test_sph_material_params():
    assert materials.SphLiquid(rest_density=998, stiffness=2e4).material_params() == (998.0, 2e4)


def test_fem_table_rows():
    lam, mu = materials.lame(1e5, 0.3)
    elastic = materials.FemElastic(bulk_damping=2.0, shear_damping=3.0).table_row()
    assert elastic["lame_lambda"] == pytest.approx(lam) and elastic["lame_mu"] == pytest.approx(mu)
    assert (elastic["bulk"], elastic["shear"], elastic["plastic"]) == (2.0, 3.0, False)
    assert elastic["parameters"] == (0.0,) * 5
    assert not materials.FemElastic.history

    plastic = materials.FemPlastic(yield_stress=2e4, hardening=5e3).table_row()
    assert plastic["plastic"] is True and materials.FemPlastic.history
    np.testing.assert_allclose(plastic["parameters"], (materials.bulk(1e5, 0.3), mu, 2e4, 5e3, 0.0))

    maxwell = materials.FemViscoelastic(branch_youngs_modulus=2.6e4, relaxation_time=0.25).table_row()
    assert maxwell["plastic"] is False and materials.FemViscoelastic.history
    branch = materials.lame(2.6e4, 0.3)
    np.testing.assert_allclose(maxwell["parameters"], (lam, mu, *branch, 0.25))
    assert maxwell["parameters"][4] > 0


def test_cloth_step_keywords():
    cloth = materials.Cloth(youngs_modulus=2e3, poisson_ratio=0.0, bending_stiffness=1e-3, damping=0.1,
                            air_density=1.2, drag_normal=0.8, drag_tangent=0.05)
    assert cloth.step_keywords() == dict(lame_lambda=0.0, lame_mu=1e3, bending_stiffness=1e-3, damping=0.1,
                                         density=1.2, normal_coeff=0.8, tangent_coeff=0.05)


def test_cable_values_per_segment():
    cable = materials.Cable(stiffness=100, damping=2, bending_stiffness=0.5, transient_stiffness=10,
                            relaxation_time=0.5)
    assert cable.controls(0.5) == pytest.approx(dict(stiffness=200.0, damping=4.0, bending_stiffness=1.0))
    assert cable.binding(0.5) == pytest.approx(dict(stiffness=0.0, transient_stiffness=20.0,
                                                    relaxation_time=0.5))
    for length in (0.0, -1.0, math.nan):
        with pytest.raises(SceneError):
            cable.controls(length)
