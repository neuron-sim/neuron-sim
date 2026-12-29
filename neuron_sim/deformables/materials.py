"""Materials of deformable bodies: one small frozen dataclass per model a solver step implements.

Every value is in SI units and is checked when the material is made: a value that is not a finite real
number, a negative value, a zero where the step needs a positive one, or a Poisson ratio outside
``[0, 0.5)`` raises ``SceneError``. Each class has three class attributes: ``kind`` (the solver kind),
``devices`` (the public names of the devices it runs on, as ``Sim.device`` gives them: ``'cpu'`` is
the NumPy reference on the host, then ``'simulator'`` and ``'trainium'``) and ``model`` (a short name used
in messages); ``sim.device in nd.MpmLiquid.devices`` asks whether a material runs on a Sim's device.
Each class also says how its values become the inputs of the step, so a builder never repeats the unit
arithmetic.

What is available, per solver
=====  =======================  ======================================================  ========================
kind   class                    step model                                              devices
=====  =======================  ======================================================  ========================
mpm    MpmElastic (default)     Saint Venant-Kirchhoff (``mpm_stress_scatter``)          cpu, simulator, trainium
mpm    MpmLiquid                compressible Newtonian fluid (``mpm_fluid_stress``)      cpu, simulator
mpm    MpmPlastic               small-strain J2 plasticity, deviatoric only              cpu, simulator
                                (``mpm_deviatoric_plasticity``)
mpm    MpmSand                  cohesionless Drucker-Prager with a tension cutoff        cpu, simulator
                                (``mpm_frictional_yield``)
sph    SphLiquid (default)      weakly compressible liquid, linear equation of state     cpu, simulator, trainium
fem    FemElastic (default)     Saint Venant-Kirchhoff with material damping             cpu, simulator, trainium
fem    FemPlastic               small-strain J2 plasticity (history advance)             cpu, simulator
fem    FemViscoelastic          Maxwell branch beside a StVK solid (history advance)     cpu, simulator
pbd    PbdElastic (default)     distance rows along the tetrahedron edges                cpu, simulator, trainium
pbd    PbdCloth                 edge, triangle-area and bending distance rows            cpu, simulator, trainium
pbd    PbdParticles             free particles, no rows                                  cpu, simulator, trainium
cloth  Cloth (default)          StVK membrane, hinge bending, air drag                   cpu, simulator, trainium
                                (weight: cpu, simulator)
cable  Cable (default)          axial spring-damper, hinge bending, relaxing branch      simulator, trainium
=====  =======================  ======================================================  ========================

What is not available (:data:`NOT_AVAILABLE`), and why
- mpm: corotated and Neo-Hookean elasticity (the MPM stress steps are StVK, fluid, J2 and frictional
  only); snow (it needs corotated elasticity with volume hardening; the volumetric plastic term of the
  MPM step is perfectly plastic and is reached only through ``ns.mpm.Options``); muscle (the MPM fibre
  step is passive and tension-only and is set up through ``ns.mpm.Options(fibers=True)``).
- fem: Neo-Hookean and corotated elasticity (the FEM steps are StVK, J2 and Maxwell only); muscle (the
  active fibre is a term with per-element tables, reached through ``ns.fem.Options(terms=...)``).
- pbd: liquid (there is no position-based fluid step; use :class:`SphLiquid` or :class:`MpmLiquid`).
- sph: the divergence-free solver (the velocity-divergence projection is chosen only with
  ``ns.sph.Options(pressure='dual')``).

The other stress models, terms and variants of each solver stay reachable through that solver's own
``Options``. :func:`lame` and :func:`bulk` convert a Young's modulus and a Poisson ratio;
:func:`default_material` gives the default of a kind; :data:`KIND_MATERIALS` lists the classes of each
kind, default first.
"""

import math
import numbers
from dataclasses import dataclass, fields
from typing import ClassVar

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="materials",
    summary="Material dataclasses of the deformable solvers in SI units, with the models that are not available.",
    reference=(),
    kernel=(),
    static=(),
    host=("lame", "bulk", "MpmElastic", "MpmLiquid", "MpmPlastic", "MpmSand", "SphLiquid", "FemElastic",
          "FemPlastic", "FemViscoelastic", "PbdElastic", "PbdCloth", "PbdParticles", "Cloth", "Cable",
          "KIND_MATERIALS", "NOT_AVAILABLE", "default_material"),
    device_entry=None,
    status="reference",
    internal=False,
)

_ALL = ("cpu", "simulator", "trainium")
_HOST = ("cpu", "simulator")


def _refuse(message: str) -> None:
    from neuron_sim.errors import SceneError

    raise SceneError(message)


def _real(owner: str, name: str, value: object) -> float:
    """``value`` as a float, refused when it is not a finite real number."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        _refuse(f"{owner}: {name} must be a real number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        _refuse(f"{owner}: {name} must be finite, got {value!r}")
    return number


def _elastic(youngs_modulus: object, poisson_ratio: object, owner: str) -> tuple[float, float]:
    modulus = _real(owner, "youngs_modulus", youngs_modulus)
    ratio = _real(owner, "poisson_ratio", poisson_ratio)
    if modulus < 0:
        _refuse(f"{owner}: youngs_modulus must be >= 0 Pa, got {modulus!r}")
    if not 0 <= ratio < 0.5:
        _refuse(f"{owner}: poisson_ratio must be in [0, 0.5), got {ratio!r}")
    return modulus, ratio


def lame(youngs_modulus: float, poisson_ratio: float) -> tuple[float, float]:
    """The Lamé parameters ``(lambda, mu)`` in Pa of an isotropic solid.

    ``lambda = E nu / ((1 + nu) (1 - 2 nu))`` and ``mu = E / (2 (1 + nu))``, the shear modulus.

    Parameters
    ----------
    youngs_modulus : float
        Young's modulus ``E`` in Pa (N/m for a membrane, which gives N/m back); at least 0.
    poisson_ratio : float
        Poisson's ratio ``nu``, in ``[0, 0.5)``.

    Returns
    -------
    lambda, mu : float
        The first Lamé parameter and the shear modulus, in the unit of ``youngs_modulus``.

    Raises
    ------
    SceneError
        A value is not a finite number or lies outside its range.
    """
    modulus, ratio = _elastic(youngs_modulus, poisson_ratio, "lame")
    return modulus * ratio / ((1 + ratio) * (1 - 2 * ratio)), modulus / (2 * (1 + ratio))


def bulk(youngs_modulus: float, poisson_ratio: float) -> float:
    """The bulk modulus ``K = E / (3 (1 - 2 nu))`` in Pa, equal to ``lambda + 2 mu / 3``.

    Parameters
    ----------
    youngs_modulus : float
        Young's modulus ``E`` in Pa; at least 0.
    poisson_ratio : float
        Poisson's ratio ``nu``, in ``[0, 0.5)``.

    Returns
    -------
    float
        The bulk modulus, Pa.

    Raises
    ------
    SceneError
        A value is not a finite number or lies outside its range.
    """
    modulus, ratio = _elastic(youngs_modulus, poisson_ratio, "bulk")
    return modulus / (3 * (1 - 2 * ratio))


def _measure(owner: str, what: str, value: object) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(array)) or np.any(array < 0):
        _refuse(f"{owner}: {what} must be finite and >= 0")
    return array


def _scaled(factor: float, array: np.ndarray) -> float | np.ndarray:
    result = factor * array
    return float(result) if result.ndim == 0 else result


class _Material:
    """Checks shared by every material class (not public)."""

    kind: ClassVar[str] = ""
    devices: ClassVar[tuple] = ()
    model: ClassVar[str] = ""
    _POSITIVE: ClassVar[frozenset] = frozenset()
    _MODES: ClassVar[tuple] = ()

    def __post_init__(self) -> None:
        owner = type(self).__name__
        for item in fields(self):
            name, value = item.name, getattr(self, item.name)
            if name == "mode":
                if value not in self._MODES:
                    _refuse(f"{owner}: mode must be one of {', '.join(map(repr, self._MODES))}, got {value!r}")
                continue
            if name in ("iterations", "substeps"):
                least = 1 if name == "substeps" else 0
                if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < least:
                    _refuse(f"{owner}: {name} must be an integer >= {least}, got {value!r}")
                object.__setattr__(self, name, int(value))
                continue
            number = _real(owner, name, value)
            if number < 0:
                _refuse(f"{owner}: {name} must be >= 0, got {value!r}")
            if name in self._POSITIVE and number == 0:
                _refuse(f"{owner}: {name} must be > 0")
            if name == "poisson_ratio" and not number < 0.5:
                _refuse(f"{owner}: poisson_ratio must be in [0, 0.5), got {value!r}")
            object.__setattr__(self, name, number)


class _Volumetric(_Material):
    _DENSITY: ClassVar[str] = "density"

    def particle_mass(self, volume: float | np.ndarray) -> float | np.ndarray:
        """Mass in kg of a volume in m^3 (a scalar or an array): ``density x volume``."""
        return _scaled(getattr(self, self._DENSITY), _measure(type(self).__name__, "volume", volume))


class _Areal(_Material):
    def node_mass(self, area: float | np.ndarray) -> float | np.ndarray:
        """Mass in kg of a surface area in m^2 (a scalar or an array): ``areal_density x area``."""
        return _scaled(self.areal_density, _measure(type(self).__name__, "area", area))


class _MpmMaterial(_Volumetric):
    kind: ClassVar[str] = "mpm"
    stress: ClassVar[str] = "mpm_stress_scatter"

    def particle_moduli(self) -> dict:
        """The per-particle moduli of the MPM frame: ``lame_lambda``, ``shear_modulus``, ``bulk_modulus``
        (Pa) and ``viscosity`` (Pa s). Fields the stress model does not read are given for completeness."""
        lam, mu = lame(self.youngs_modulus, self.poisson_ratio)
        return dict(lame_lambda=lam, shear_modulus=mu, bulk_modulus=bulk(self.youngs_modulus, self.poisson_ratio),
                    viscosity=0.0)

    def stress_constants(self) -> dict:
        """The constants of ``ops.Use(stress, ...)``; empty when the stress model takes none."""
        return {}


@dataclass(frozen=True)
class MpmElastic(_MpmMaterial):
    """Elastic MPM solid: compressible Saint Venant-Kirchhoff, the default MPM step on every device.

    Parameters
    ----------
    youngs_modulus : float, optional
        In Pa. With ``poisson_ratio`` gives the per-particle frame fields ``lame_lambda`` and
        ``shear_modulus`` (:func:`lame`) that ``mpm_stress_scatter`` reads: ``W = lambda/2 tr(E)^2 + mu E:E``
        with the Green strain ``E = (F^T F - I) / 2`` per reference volume.
    poisson_ratio : float, optional
        Poisson ratio, in ``[0, 0.5)``.
    density : float, optional
        In kg/m^3. Particle mass = ``density x`` reference volume (:meth:`particle_mass`).

    Notes
    -----
    The stress is StVK: it softens under strong compression, so keep the strain moderate. The only MPM
    material whose step is the fused MPM kernel, with the wide, bricked and streamed steps for large scenes.
    """

    devices: ClassVar[tuple] = _ALL
    model: ClassVar[str] = "elastic (Saint Venant-Kirchhoff)"
    _POSITIVE: ClassVar[frozenset] = frozenset({"youngs_modulus", "density"})

    youngs_modulus: float = 3e5
    poisson_ratio: float = 0.2
    density: float = 1000.0


@dataclass(frozen=True)
class MpmLiquid(_MpmMaterial):
    """Compressible Newtonian liquid on the MPM grid: ``Options(stress='mpm_fluid_stress')``.

    Parameters
    ----------
    bulk_modulus : float, optional
        In Pa. The per-particle frame field ``bulk_modulus``; pressure ``p = K (1 - J)`` with the
        volume ratio ``J`` (frame field ``volume_ratio``) that the step advances by ``dJ/dt = J tr(L)``.
    viscosity : float, optional
        In Pa s. The per-particle frame field ``viscosity``, the dynamic viscosity ``mu`` of the
        Cauchy stress ``sigma = -p I + mu (L + L^T)``, ``L`` the grid velocity gradient.
    density : float, optional
        In kg/m^3. Particle mass = ``density x`` reference volume.

    Notes
    -----
    Runs on every device: the stages of the host MPM advance (``ns.mpm.Options(stress=...)``) are the NumPy
    references on cpu and launch their kernels on the simulator and trainium. The frame keeps one environment
    per SBUF partition; the wide, bricked and streamed steps are MpmElastic's. A large bulk modulus needs a small
    timestep: the sound speed is ``sqrt(K / density)``.
    """

    devices: ClassVar[tuple] = _ALL
    model: ClassVar[str] = "liquid (compressible Newtonian)"
    stress: ClassVar[str] = "mpm_fluid_stress"
    _POSITIVE: ClassVar[frozenset] = frozenset({"density"})

    bulk_modulus: float = 2e5
    viscosity: float = 1e-3
    density: float = 1000.0

    def particle_moduli(self) -> dict:
        """The per-particle moduli of the MPM frame; ``lame_lambda`` and ``shear_modulus`` are zero."""
        return dict(lame_lambda=0.0, shear_modulus=0.0, bulk_modulus=self.bulk_modulus, viscosity=self.viscosity)


@dataclass(frozen=True)
class MpmPlastic(_MpmMaterial):
    """Small-strain J2 plastic MPM solid with linear isotropic hardening, deviatoric only.

    ``Options(stress=ops.Use('mpm_deviatoric_plasticity', yield_stress=..., hardening_modulus=...))`` with
    the added fields ``plastic_strain`` and ``equivalent_plastic_strain`` (starting at zero).

    Parameters
    ----------
    youngs_modulus : float, optional
        In Pa. With ``poisson_ratio`` gives the frame field ``shear_modulus`` (:func:`lame`), the
        ``G`` of the trial deviatoric stress ``2 G dev(eps - eps_p)``; the total strain is
        ``(F + F^T) / 2 - I``.
    poisson_ratio : float, optional
        Poisson ratio, in ``[0, 0.5)``; it enters only through ``G``.
    density : float, optional
        In kg/m^3. Particle mass = ``density x`` reference volume.
    yield_stress : float, optional
        In Pa. The constant ``yield_stress``: initial von Mises yield strength ``q = sqrt(3/2 s:s)``.
    hardening : float, optional
        In Pa. The constant ``hardening_modulus``: the yield strength grows by ``hardening`` per unit
        accumulated equivalent plastic strain.

    Notes
    -----
    The model carries no pressure (no volumetric stiffness) and no finite rotations.

    Runs on every device: the stages of the host MPM advance (``ns.mpm.Options(stress=...)``) are the NumPy
    references on cpu and launch their kernels on the simulator and trainium. The frame keeps one environment
    per SBUF partition; the wide, bricked and streamed steps are MpmElastic's.
    """

    devices: ClassVar[tuple] = _ALL
    model: ClassVar[str] = "plastic (small-strain J2)"
    stress: ClassVar[str] = "mpm_deviatoric_plasticity"
    _POSITIVE: ClassVar[frozenset] = frozenset({"youngs_modulus", "density"})

    youngs_modulus: float = 3e5
    poisson_ratio: float = 0.2
    density: float = 1000.0
    yield_stress: float = 1e4
    hardening: float = 0.0

    def stress_constants(self) -> dict:
        """``yield_stress`` and ``hardening_modulus`` (Pa) for ``ops.Use('mpm_deviatoric_plasticity', ...)``."""
        return dict(yield_stress=self.yield_stress, hardening_modulus=self.hardening)


@dataclass(frozen=True)
class MpmSand(_MpmMaterial):
    """Cohesionless granular MPM material: Drucker-Prager cone with zero dilatancy and a tension cutoff.

    ``Options(stress=ops.Use('mpm_frictional_yield', shear_modulus=..., friction=...))`` with the added
    fields ``material_id``, ``plastic_shear``, ``trial_stress`` and ``elastic_stress``. The two constants
    are tables with one entry per material id: every sand body of a scene adds one row.

    Parameters
    ----------
    youngs_modulus : float, optional
        In Pa. With ``poisson_ratio`` gives the frame fields ``lame_lambda`` and ``shear_modulus``
        of the elastic StVK trial increment, and the table entry ``shear_modulus`` (``G``) the return uses to
        count plastic shear.
    poisson_ratio : float, optional
        Poisson ratio, in ``[0, 0.5)``.
    density : float, optional
        In kg/m^3. Particle mass = ``density x`` reference volume.
    friction : float, optional
        The table entry ``friction``: cone slope ``mu`` of ``tau <= mu p``, with
        ``tau = sqrt(s:s / 2)`` and pressure ``p = -tr(sigma) / 3``. Under tension (``p < 0``) the grains
        separate and carry no stress.

    Notes
    -----
    Runs on every device: the stages of the host MPM advance (``ns.mpm.Options(stress=...)``) are the NumPy
    references on cpu and launch their kernels on the simulator and trainium. The frame keeps one environment
    per SBUF partition; the wide, bricked and streamed steps are MpmElastic's.
    """

    devices: ClassVar[tuple] = _ALL
    model: ClassVar[str] = "sand (Drucker-Prager)"
    stress: ClassVar[str] = "mpm_frictional_yield"
    _POSITIVE: ClassVar[frozenset] = frozenset({"youngs_modulus", "density"})

    youngs_modulus: float = 3e5
    poisson_ratio: float = 0.3
    density: float = 1600.0
    friction: float = 0.6

    def stress_constants(self) -> dict:
        """This material's entries of the ``mpm_frictional_yield`` tables: ``shear_modulus`` (Pa) and
        ``friction`` (1). The builder stacks them in material-id order."""
        return dict(shear_modulus=lame(self.youngs_modulus, self.poisson_ratio)[1], friction=self.friction)


@dataclass(frozen=True)
class SphLiquid(_Volumetric):
    """Weakly compressible SPH liquid: the base SPH step on every device.

    Parameters
    ----------
    rest_density : float, optional
        In kg/m^3. ``material_params[..., 0]``, the ``rho0`` of the linear equation of state, and
        the particle mass ``rest_density x spacing^3`` (:meth:`particle_mass`).
    stiffness : float, optional
        In m^2/s^2. ``material_params[..., 1]``, the ``k`` of ``p = k (rho - rho0)`` (Pa per kg/m^3,
        the square of the numerical sound speed). A stiffer liquid compresses less and needs a smaller
        timestep.
    viscosity : float, optional
        In Pa s. ``Config.viscosity``, the dynamic viscosity of the pair viscous force. It is one value
        per scene: SPH bodies with different viscosities cannot share a scene.
    """

    kind: ClassVar[str] = "sph"
    devices: ClassVar[tuple] = _ALL
    model: ClassVar[str] = "liquid (weakly compressible SPH)"
    _POSITIVE: ClassVar[frozenset] = frozenset({"rest_density"})
    _DENSITY: ClassVar[str] = "rest_density"

    rest_density: float = 1000.0
    stiffness: float = 1e4
    viscosity: float = 0.0

    def material_params(self) -> tuple[float, float]:
        """``(rest_density, stiffness)``: columns 0 and 1 of the SPH ``material_params``."""
        return self.rest_density, self.stiffness


class _FemMaterial(_Volumetric):
    kind: ClassVar[str] = "fem"
    history: ClassVar[bool] = False

    def table_row(self) -> dict:
        """This material's row of the FEM material table: ``lame_lambda``, ``lame_mu``, ``bulk``, ``shear``,
        ``plastic`` and the five ``parameters``."""
        lam, mu = lame(self.youngs_modulus, self.poisson_ratio)
        return dict(lame_lambda=lam, lame_mu=mu, bulk=0.0, shear=0.0, plastic=False, parameters=(0.0,) * 5)


@dataclass(frozen=True)
class FemElastic(_FemMaterial):
    """Elastic tetrahedra: compressible Saint Venant-Kirchhoff with material damping, on every device.

    Parameters
    ----------
    youngs_modulus : float, optional
        In Pa. With ``poisson_ratio`` gives the table columns ``lame_lambda`` and ``lame_mu``
        (:func:`lame`) of the StVK second Piola stress ``S = lambda tr(E) I + 2 mu E``.
    poisson_ratio : float, optional
        Poisson ratio, in ``[0, 0.5)``.
    density : float, optional
        In kg/m^3. The element field ``density``; the step lumps ``density x`` element volume onto the
        nodes and applies the body acceleration (gravity) to that mass.
    bulk_damping : float, optional
        In Pa s. The table column ``bulk``, the bulk viscosity of the damping stress
        ``S_v = bulk tr(D) I + 2 shear dev(D)`` with ``D = dE/dt``.
    shear_damping : float, optional
        In Pa s. The table column ``shear``, the shear viscosity of that stress.
    """

    devices: ClassVar[tuple] = _ALL
    model: ClassVar[str] = "elastic (Saint Venant-Kirchhoff)"
    _POSITIVE: ClassVar[frozenset] = frozenset({"youngs_modulus", "density"})

    youngs_modulus: float = 1e5
    poisson_ratio: float = 0.3
    density: float = 1000.0
    bulk_damping: float = 0.0
    shear_damping: float = 0.0

    def table_row(self) -> dict:
        """This material's row of the FEM material table (``parameters`` are zero: no history)."""
        row = super().table_row()
        row.update(bulk=self.bulk_damping, shear=self.shear_damping)
        return row


@dataclass(frozen=True)
class FemPlastic(_FemMaterial):
    """Small-strain J2 plastic tetrahedra with linear isotropic hardening: ``Options(history=True)``.

    The element is marked ``plastic`` and its ``parameters`` row is ``(K, G, yield_stress, hardening, 0)``.

    Parameters
    ----------
    youngs_modulus : float, optional
        In Pa. With ``poisson_ratio`` gives the bulk modulus ``K`` (:func:`bulk`) of the
        volumetric stress ``K tr(eps)`` and the shear modulus ``G`` (:func:`lame`) of the deviatoric trial
        stress ``2 G (dev(eps) - eps_p)``; ``eps`` is the small strain of the displacement.
    poisson_ratio : float, optional
        Poisson ratio, in ``[0, 0.5)``.
    density : float, optional
        In kg/m^3. Element mass ``density x`` volume, lumped onto the nodes (``inv_mass``).
    yield_stress : float, optional
        In Pa. Initial von Mises yield strength.
    hardening : float, optional
        In Pa. Growth of the yield strength per unit accumulated equivalent plastic strain.

    Notes
    -----
    The history advance runs on the host (devices cpu and simulator). It takes no body load (gravity is not
    applied) and no material damping, and it uses small strains (a large rotation reads as strain).
    """

    devices: ClassVar[tuple] = _HOST
    model: ClassVar[str] = "plastic (small-strain J2)"
    history: ClassVar[bool] = True
    _POSITIVE: ClassVar[frozenset] = frozenset({"youngs_modulus", "density"})

    youngs_modulus: float = 1e5
    poisson_ratio: float = 0.3
    density: float = 1000.0
    yield_stress: float = 1e4
    hardening: float = 0.0

    def table_row(self) -> dict:
        """This material's row of the FEM material table: ``plastic`` and the J2 ``parameters`` row."""
        row = super().table_row()
        shear = lame(self.youngs_modulus, self.poisson_ratio)[1]
        row.update(plastic=True, parameters=(bulk(self.youngs_modulus, self.poisson_ratio), shear,
                                             self.yield_stress, self.hardening, 0.0))
        return row


@dataclass(frozen=True)
class FemViscoelastic(_FemMaterial):
    """Viscoelastic tetrahedra: one Maxwell branch beside an equilibrium StVK solid, ``Options(history=True)``.

    The ``parameters`` row is ``(lambda, mu, branch_lambda, branch_mu, tau)``. With the Green strain ``E``
    and the branch history ``H' = a H + (1 - a) E``, ``a = exp(-dt / tau)``, the second Piola stress is
    ``C_eq(E) + C_branch(E - H')`` with ``C(X) = lambda tr(X) I + 2 mu X``.

    Parameters
    ----------
    youngs_modulus : float, optional
        In Pa. With ``poisson_ratio`` gives the equilibrium ``lambda`` and ``mu`` (:func:`lame`).
    poisson_ratio : float, optional
        Poisson ratio, in ``[0, 0.5)``; shared by both branches.
    density : float, optional
        In kg/m^3. Element mass ``density x`` volume, lumped onto the nodes (``inv_mass``).
    branch_youngs_modulus : float, optional
        In Pa. With ``poisson_ratio`` gives ``branch_lambda`` and ``branch_mu``; 0 leaves
        a plain StVK solid.
    relaxation_time : float, optional
        In s. ``tau`` of the branch; must be > 0.

    Notes
    -----
    The history advance runs on the host (devices cpu and simulator). It takes no body load (gravity is not
    applied) and no material damping.
    """

    devices: ClassVar[tuple] = _HOST
    model: ClassVar[str] = "viscoelastic (Maxwell branch)"
    history: ClassVar[bool] = True
    _POSITIVE: ClassVar[frozenset] = frozenset({"youngs_modulus", "density", "relaxation_time"})

    youngs_modulus: float = 1e5
    poisson_ratio: float = 0.3
    density: float = 1000.0
    branch_youngs_modulus: float = 5e4
    relaxation_time: float = 0.1

    def table_row(self) -> dict:
        """This material's row of the FEM material table: the Maxwell ``parameters`` row."""
        row = super().table_row()
        branch = lame(self.branch_youngs_modulus, self.poisson_ratio)
        row.update(parameters=(row["lame_lambda"], row["lame_mu"], *branch, self.relaxation_time))
        return row


@dataclass(frozen=True)
class PbdElastic(_Volumetric):
    """Position-based solid: one distance row along every tetrahedron edge, on every device.

    Parameters
    ----------
    density : float, optional
        In kg/m^3. Element mass ``density x`` volume, lumped onto the nodes; ``inv_mass`` is its inverse
        (0 for a pinned node).
    stretch_compliance : float, optional
        In m/N. ``distance_compliance`` of every row; the step divides it by the squared
        (sub)step. Used in mode ``'compliant'`` only; 0 is rigid.
    iterations : int, optional
        ``Plan.iterations``, projection rounds per (sub)step.
    substeps : int, optional
        ``Plan.substeps``, mode ``'compliant'`` only.
    mode : str, optional
        ``Plan.mode``: ``'compliant'`` (soft rows with ``stretch_compliance``) or ``'distance'``
        (rigid rows; the compliance is ignored and ``substeps`` must be 1).
    """

    kind: ClassVar[str] = "pbd"
    devices: ClassVar[tuple] = _ALL
    model: ClassVar[str] = "elastic (distance rows)"
    _POSITIVE: ClassVar[frozenset] = frozenset({"density"})
    _MODES: ClassVar[tuple] = ("compliant", "distance")

    density: float = 1000.0
    stretch_compliance: float = 1e-6
    iterations: int = 10
    substeps: int = 1
    mode: str = "compliant"

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.mode == "distance" and self.substeps != 1:
            _refuse("PbdElastic: substeps must be 1 in mode 'distance' (use mode 'compliant' for substeps)")


@dataclass(frozen=True)
class PbdCloth(_Areal):
    """Position-based cloth in mode ``'mixed'``: soft distance and area rows swept in rounds, on every device.

    Parameters
    ----------
    areal_density : float, optional
        In kg/m^2. Each triangle gives a third of ``areal_density x`` area to each corner
        (:meth:`node_mass`); ``inv_mass`` is the inverse (0 for a pinned node).
    stretch_compliance : float, optional
        In m/N. ``distance`` family compliance of the edge rows.
    area_compliance : float, optional
        In m^3/N. ``area`` family compliance of the triangle rows (target: rest area, m^2).
    bend_compliance : float, optional
        In m/N. Compliance of the bending rows, distance rows between the two opposite vertices
        of each interior edge.
    iterations : int, optional
        Rounds of ``Plan.schedule`` (each round sweeps the distance group, then the area
        group); ``Plan.iterations`` stays 0 in mode ``'mixed'``.
    mode : str, optional
        ``'mixed'``, the only mode with area rows.

    Notes
    -----
    Every compliance is divided by the squared step; 0 is rigid.
    """

    kind: ClassVar[str] = "pbd"
    devices: ClassVar[tuple] = _ALL
    model: ClassVar[str] = "cloth (distance and area rows)"
    _POSITIVE: ClassVar[frozenset] = frozenset({"areal_density"})
    _MODES: ClassVar[tuple] = ("mixed",)

    areal_density: float = 0.2
    stretch_compliance: float = 1e-7
    area_compliance: float = 1e-6
    bend_compliance: float = 1e-4
    iterations: int = 10
    mode: str = "mixed"


@dataclass(frozen=True)
class PbdParticles(_Volumetric):
    """Free position-based particles: no rows, only the body acceleration, on every device.

    Parameters
    ----------
    density : float, optional
        In kg/m^3. Particle mass ``density x`` sampled volume (:meth:`particle_mass`).
    mode : str, optional
        ``'distance'`` with no rows.
    """

    kind: ClassVar[str] = "pbd"
    devices: ClassVar[tuple] = _ALL
    model: ClassVar[str] = "free particles"
    _POSITIVE: ClassVar[frozenset] = frozenset({"density"})
    _MODES: ClassVar[tuple] = ("distance",)

    density: float = 1000.0
    mode: str = "distance"


@dataclass(frozen=True)
class Cloth(_Areal):
    """Triangle cloth: StVK membrane, hinge bending, node drag and air drag (``ns.cloth.Options`` keywords).

    Parameters
    ----------
    youngs_modulus : float, optional
        In N/m. Membrane Young's modulus (Young's modulus times thickness). With
        ``poisson_ratio`` it gives the plane-stress ``lame_lambda = E nu / (1 - nu^2)`` and
        ``lame_mu = E / (2 (1 + nu))`` (:meth:`membrane_lame`) of the membrane energy
        ``mu E:E + lambda tr(E)^2 / 2`` per reference area.
    poisson_ratio : float, optional
        Poisson ratio, in ``[0, 0.5)``.
    areal_density : float, optional
        In kg/m^2. Node mass, a third of ``areal_density x`` area of each triangle per corner
        (:meth:`node_mass`); with ``weight`` the ``cloth_mass_load`` term gets it as ``density``.
    bending_stiffness : float, optional
        In N m. ``bending_stiffness`` of every hinge: energy ``k (theta - theta0)^2 / 2`` over
        the dihedral angle in radians. It is per hinge, so on a regular mesh it is close to the plate
        bending stiffness times a factor of order one.
    damping : float, optional
        In N s/m. ``damping``, a linear drag ``-damping x velocity`` on every node.
    air_density : float, optional
        In kg/m^3. ``density`` of the air drag; 0 turns the air drag off.
    drag_normal : float, optional
        ``normal_coeff``, the normal drag coefficient of the air drag.
    drag_tangent : float, optional
        ``tangent_coeff``, the tangential drag coefficient of the air drag.

    Notes
    -----
    The base cloth step has no weight: gravity comes from the ``cloth_mass_load`` term, which runs on the
    Sim's device (its NumPy reference on cpu, its kernel on the simulator and trainium; on trainium the resident
    cloth program takes the term's force). A cloth with or without weight runs on every device
    (``weight_devices``).
    """

    kind: ClassVar[str] = "cloth"
    devices: ClassVar[tuple] = _ALL
    weight_devices: ClassVar[tuple] = _ALL
    model: ClassVar[str] = "cloth (StVK membrane, hinge bending)"
    _POSITIVE: ClassVar[frozenset] = frozenset({"youngs_modulus", "areal_density"})

    youngs_modulus: float = 1e3
    poisson_ratio: float = 0.3
    areal_density: float = 0.2
    bending_stiffness: float = 1e-4
    damping: float = 0.0
    air_density: float = 0.0
    drag_normal: float = 1.0
    drag_tangent: float = 0.0

    def membrane_lame(self) -> tuple[float, float]:
        """The plane-stress membrane ``(lame_lambda, lame_mu)`` in N/m."""
        ratio = self.poisson_ratio
        return self.youngs_modulus * ratio / (1 - ratio * ratio), self.youngs_modulus / (2 * (1 + ratio))

    def step_keywords(self) -> dict:
        """The material keywords of ``ns.cloth.Options`` (``cloth_step_entry.bind``), without ``dt``."""
        lam, mu = self.membrane_lame()
        return dict(lame_lambda=lam, lame_mu=mu, bending_stiffness=self.bending_stiffness, damping=self.damping,
                    density=self.air_density, normal_coeff=self.drag_normal, tangent_coeff=self.drag_tangent)


@dataclass(frozen=True)
class Cable(_Material):
    """Cable of point masses joined by segments: axial spring-damper, hinge bending and a relaxing branch.

    The cable step reads one ``Binding`` per cable and per-node and per-segment controls. Values are given
    per unit length here and converted for a segment of rest length ``l`` (:meth:`controls`,
    :meth:`binding`).

    Parameters
    ----------
    stiffness : float, optional
        In N. Axial rigidity ``EA``; control ``stiffness = EA / l`` (N/m) of the signed axial spring
        ``tension = k (length - rest length) + c x rate``.
    damping : float, optional
        In N s. Axial damping per unit strain rate; control ``damping = damping / l`` (N s/m), the ``c``
        above.
    bending_stiffness : float, optional
        In N m^2. Bending rigidity ``EI``; control ``bending_stiffness = EI / l`` (J) of each
        hinge, energy ``k (c - c_rest)^2 / 2`` over the turning of the tangent at the node.
    linear_density : float, optional
        In kg/m. Node mass ``linear_density x`` length (:meth:`node_mass`), half of each adjacent
        segment.
    transient_stiffness : float, optional
        In N. Axial rigidity of the relaxing branch; ``Binding.transient_stiffness`` =
        ``transient_stiffness / l`` (N/m). Tension only; 0 turns the branch off.
    relaxation_time : float, optional
        In s. ``Binding.relaxation_time`` of that branch; must be > 0.

    Notes
    -----
    ``Binding.stiffness`` (the tension-only equilibrium spring of the binding) is 0: the axial spring is the
    control. The step is explicit: a stiff, finely sampled cable needs ``dt`` well below
    ``sqrt(node mass / (EA / l))``. Runs on the simulator and on Trainium only (devices simulator and trainium).
    """

    kind: ClassVar[str] = "cable"
    devices: ClassVar[tuple] = ("simulator", "trainium")
    model: ClassVar[str] = "cable (axial spring-damper, hinge bending)"
    _POSITIVE: ClassVar[frozenset] = frozenset({"linear_density", "relaxation_time"})

    stiffness: float = 1e3
    damping: float = 1.0
    bending_stiffness: float = 1e-3
    linear_density: float = 0.1
    transient_stiffness: float = 0.0
    relaxation_time: float = 1.0

    def node_mass(self, length: float | np.ndarray) -> float | np.ndarray:
        """Mass in kg of a cable length: ``linear_density x length``.

        Parameters
        ----------
        length : float or numpy.ndarray
            Length in m, at least 0; a scalar or an array.

        Returns
        -------
        float or numpy.ndarray
            Mass in kg, of the shape of ``length``.

        Raises
        ------
        SceneError
            ``length`` is negative or not finite.
        """
        return _scaled(self.linear_density, _measure("Cable", "length", length))

    def _length(self, segment_length: float) -> float:
        length = _real("Cable", "segment_length", segment_length)
        if length <= 0:
            _refuse(f"Cable: segment_length must be > 0 m, got {segment_length!r}")
        return length

    def controls(self, segment_length: float) -> dict:
        """The per-segment ``stiffness`` (N/m) and ``damping`` (N s/m) and the per-node ``bending_stiffness`` (J)
        controls for segments of one rest length.

        Parameters
        ----------
        segment_length : float
            Rest length of a segment in m, positive.

        Returns
        -------
        dict
            ``stiffness``, ``damping`` and ``bending_stiffness``.

        Raises
        ------
        SceneError
            ``segment_length`` is not a positive finite number.
        """
        length = self._length(segment_length)
        return dict(stiffness=self.stiffness / length, damping=self.damping / length,
                    bending_stiffness=self.bending_stiffness / length)

    def binding(self, segment_length: float) -> dict:
        """The keyword values of the cable's ``Binding`` for segments of one rest length.

        Parameters
        ----------
        segment_length : float
            Rest length of a segment in m, positive.

        Returns
        -------
        dict
            ``stiffness`` (0), ``transient_stiffness`` (N/m) and ``relaxation_time`` (s).

        Raises
        ------
        SceneError
            ``segment_length`` is not a positive finite number.
        """
        length = self._length(segment_length)
        return dict(stiffness=0.0, transient_stiffness=self.transient_stiffness / length,
                    relaxation_time=self.relaxation_time)


KIND_MATERIALS = {
    "mpm": (MpmElastic, MpmLiquid, MpmPlastic, MpmSand),
    "sph": (SphLiquid,),
    "pbd": (PbdElastic, PbdCloth, PbdParticles),
    "fem": (FemElastic, FemPlastic, FemViscoelastic),
    "cloth": (Cloth,),
    "cable": (Cable,),
}

NOT_AVAILABLE = {
    "mpm": (
        ("corotated", "the MPM stress steps are StVK, fluid, J2 and frictional only; use MpmElastic"),
        ("Neo-Hookean", "the MPM stress steps are StVK, fluid, J2 and frictional only; use MpmElastic"),
        ("snow", "it needs corotated elasticity with volume hardening; the volumetric plastic term of the MPM "
                 "step is perfectly plastic and is reached only through ns.mpm.Options"),
        ("muscle", "the MPM fibre step is passive and tension-only, set up through ns.mpm.Options(fibers=True)"),
    ),
    "sph": (
        ("divergence-free", "the velocity-divergence projection is chosen only with "
                            "ns.sph.Options(pressure='dual')"),
    ),
    "pbd": (
        ("liquid", "there is no position-based fluid step; use SphLiquid or MpmLiquid"),
    ),
    "fem": (
        ("Neo-Hookean", "the FEM steps are StVK, J2 and Maxwell only; use FemElastic"),
        ("corotated", "the FEM steps are StVK, J2 and Maxwell only; use FemElastic"),
        ("muscle", "the active fibre is a term with per-element tables, reached through "
                   "ns.fem.Options(terms=...)"),
    ),
    "cloth": (),
    "cable": (),
}


def default_material(kind: str) -> object:
    """The default material of a kind: the first class of ``KIND_MATERIALS[kind]`` with its defaults.

    Parameters
    ----------
    kind : str
        ``"mpm"``, ``"sph"``, ``"pbd"``, ``"fem"``, ``"cloth"`` or ``"cable"``.

    Returns
    -------
    object
        A new material instance.

    Raises
    ------
    SceneError
        Unknown kind; the message lists the kinds.
    """
    if kind not in KIND_MATERIALS:
        from neuron_sim.errors import unknown

        _refuse(unknown("deformable kind", kind, KIND_MATERIALS))
    return KIND_MATERIALS[kind][0]()
