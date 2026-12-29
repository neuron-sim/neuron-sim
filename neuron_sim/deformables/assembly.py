"""The deformable bodies of one scene: kind dispatch, model numerics, Options and handle binding.

``Scene.add_deformable`` hands every call to the scene's :class:`DeformableSet`. The set checks the call
against the builder module of the kind (``build_mpm`` ... ``build_cable``), samples the geometry at once (so
errors appear where the call is), keeps the :class:`~neuron_sim.deformables.bodies.DeformableBody` and returns
an unbound :class:`~neuron_sim.deformables.handles.DeformableEntity`.

``Scene.build`` then calls, in order:

1. :meth:`DeformableSet.prepare` on the model specification before the final compile: it compiles one copy
   of the specification (the probe), asks each builder for the MJCF custom numerics its bodies need
   (``mpm_nparticle``, ``cable_capacity``, ...) and adds them to the specification;
2. :meth:`DeformableSet.options` on the compiled model: it runs each builder and returns the Options for
   ``Sim(options=...)``, and gives every handle its view on the solver state;
3. after the Sim is made, the scene binds the handles like its other entities.

Rules the set enforces
    - Each kind takes the sources, materials and keywords its builder lists (``SOURCES``, ``MATERIALS``,
      ``OPTIONS``); anything else is a ``SceneError`` that lists what is accepted.
    - ``pin=`` and ``attach=`` are for fem, pbd, cloth and cable bodies; MPM and SPH particles cannot be
      pinned or attached. ``couple=`` is for SPH bodies (the mpm-rigid coupling step moves particles
      force-free, so MPM bodies refuse it; see ``build_mpm``). ``domain=`` is for MPM and SPH bodies only.
    - A simulation steps one coupling link: only one deformable kind may couple or attach to rigid bodies,
      and then the scene takes no ``ns.coupling.Options`` of its own.
    - The scene takes no Options of a topic its deformable bodies fill (``ns.mpm.Options`` next to an MPM
      body, ...).

Stepping
    Every scene steps with one ``sim.step(n)``, which ``Scene.step`` and ``DeformableEntity.advance`` call. A
    cable that is not tied to rigid bodies binds its next frame on the host between steps
    (``View.needs_after_step``); ``sim.step`` binds it before a step that no bind preceded, and
    :meth:`DeformableSet.after_step` binds it after a step (the gym adapters call it). A body that cannot take
    the warm-up step of ``Scene.build`` sets :attr:`DeformableSet.warmup` False; no body does.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from numbers import Integral
from typing import TYPE_CHECKING, Any

import numpy as np

from neuron_sim.deformables import rigid_surfaces, shapes
from neuron_sim.deformables.bodies import KINDS, BuildContext, DeformableBody, View, select
from neuron_sim.deformables.handles import DeformableEntity
from neuron_sim.ops.operator import Operator

if TYPE_CHECKING:
    from neuron_sim.sim import Sim

OPERATOR = Operator(
    name="assembly",
    summary="Deformable bodies of a scene: kind checks, model numerics, Options of every builder and handle views.",
    reference=(),
    kernel=(),
    static=(),
    host=("DeformableSet",),
    device_entry=None,
    status="reference",
    internal=False,
)

_SOURCE_WORDS = {"shape": "shape=", "mesh": "mesh=", "file": "file=", "tets": "tets=", "points": "points="}
_PARTICLE_KINDS = ("mpm", "sph")
_DOMAIN_KINDS = ("mpm", "sph")
_COUPLE_KINDS = ("sph",)
_PIN_HINTS = {
    "mpm": "an MPM body is held by the walls of its grid domain and the scene's ground planes (domain=)",
    "sph": "a liquid is held by its container (domain=, walls=) and meets rigid bodies with couple=",
}
_ATTACH_HINTS = {
    "mpm": "an MPM body meets rigid geometry through the walls of its grid domain and the scene's ground planes",
    "sph": "use couple= (True, 'all' or entity names) to let the liquid push and be pushed by rigid bodies",
}
_MPM_COUPLE = ("couple= is not available for mpm bodies: the mpm-rigid coupling step moves the particles "
               "force-free (its exchange applies neither gravity nor the material's stress to them), so a coupled "
               "body would neither fall nor keep its shape. Leave couple=None: the body then meets the walls of "
               "its domain and the scene's ground planes")
_REAL = (np.dtype(np.float32), np.dtype(np.float64))


def _error(message: str) -> Exception:
    """A ``SceneError`` with ``message`` (the errors module is imported here, not at module level)."""
    from neuron_sim.errors import SceneError

    return SceneError(message)


def _listed(names: Sequence[str]) -> str:
    return ", ".join(repr(name) for name in names)


def _builder(kind: str) -> Any:
    """The builder module of ``kind`` (imported on first use)."""
    if kind == "mpm":
        from neuron_sim.deformables import build_mpm as module
    elif kind == "sph":
        from neuron_sim.deformables import build_sph as module
    elif kind == "pbd":
        from neuron_sim.deformables import build_pbd as module
    elif kind == "fem":
        from neuron_sim.deformables import build_fem as module
    elif kind == "cloth":
        from neuron_sim.deformables import build_cloth as module
    elif kind == "cable":
        from neuron_sim.deformables import build_cable as module
    else:
        raise _error(f"unknown deformable kind {kind!r}; kinds: {', '.join(KINDS)}")
    return module


def _kind(kind: Any) -> str:
    """``kind`` lower-cased; ``SceneError`` listing the kinds when it is not one."""
    key = kind.lower() if isinstance(kind, str) else None
    if key not in KINDS:
        raise _error(f"unknown deformable kind {kind!r}; kinds: {', '.join(KINDS)}")
    return key


def _source(kind: str, module: Any, label: str, source: Any) -> tuple[str, Any]:
    """``(what, value)`` checked against the builder's ``SOURCES``."""
    try:
        what, value = source
    except (TypeError, ValueError):
        raise _error(f"{label}: the source must be ('shape', shape), ('mesh', Mesh), ('file', path), "
                     f"('tets', (nodes, tets)) or ('points', (points, spacing)), got {source!r}") from None
    if what not in _SOURCE_WORDS:
        raise _error(f"{label}: unknown source {what!r}; sources: {_listed(tuple(_SOURCE_WORDS))}")
    if what not in module.SOURCES:
        accepted = ", ".join(_SOURCE_WORDS[item] for item in module.SOURCES)
        raise _error(f"{label}: {kind} bodies take {accepted}, not {_SOURCE_WORDS[what]}")
    return what, value


def _material(kind: str, module: Any, label: str, material: Any) -> Any:
    """The material instance: the kind's default for ``None``; ``SceneError`` for another class."""
    accepted = module.MATERIALS
    names = ", ".join(cls.__name__ for cls in accepted)
    if material is None:
        return accepted[0]()
    if isinstance(material, accepted):
        return material
    if isinstance(material, type):
        hint = f"pass an instance, such as {material.__name__}()" if issubclass(material, accepted) else \
            f"{kind} materials: {names}"
        raise _error(f"{label}: material must be a material instance, got the class {material.__name__}; {hint}")
    other = getattr(type(material), "kind", None)
    if isinstance(other, str) and other in KINDS and other != kind:
        raise _error(f"{label}: {type(material).__name__} is a material of {other} bodies; use "
                     f"add_deformable({other!r}, ...) for it, or a {kind} material: {names}")
    raise _error(f"{label}: material must be one of {names}, got {type(material).__name__}")


def _options(kind: str, module: Any, label: str, options: Mapping[str, Any] | None) -> dict[str, Any]:
    """The given kind-specific keywords; ``SceneError`` listing the valid ones for an unknown keyword."""
    given = dict(options or {})
    unknown = sorted(set(given) - set(module.OPTIONS))
    if unknown:
        valid = ", ".join(module.OPTIONS) or "none"
        hint = ("; contact_band belongs to the force-free mpm-rigid link of a hand-made Sim "
                "(build_mpm.link_numerics and build_mpm.build_linked)" if kind == "mpm" and "contact_band" in unknown
                else "")
        raise _error(f"{label}: unknown keyword(s) {', '.join(unknown)} for {kind} bodies; valid {kind} keywords: "
                     f"{valid}{hint}")
    return given


def _couple(label: str, couple: Any) -> Any:
    """``None``, ``'all'`` or a tuple of entity names, from what ``couple=`` accepts."""
    if couple is None or couple is False:
        return None
    if couple is True or (isinstance(couple, str) and couple == "all"):
        return "all"
    if isinstance(couple, str) and couple:
        return (couple,)
    if isinstance(couple, (list, tuple)) and couple and all(isinstance(name, str) and name for name in couple):
        return tuple(couple)
    raise _error(f"{label}: couple must be None, True, 'all' or entity names, got {couple!r}")


def _pairs(label: str, attach: Any) -> tuple[tuple[Any, str], ...]:
    """``attach=`` as ``((selector, name), ...)``; one pair given alone is accepted."""
    if attach is None:
        return ()
    if isinstance(attach, (str, bytes, Mapping)):
        raise _error(f"{label}: attach must be a sequence of (selector, entity or body name) pairs, got {attach!r}")
    try:
        items = tuple(attach)
    except TypeError:
        raise _error(f"{label}: attach must be a sequence of (selector, entity or body name) pairs, "
                     f"got {type(attach).__name__}") from None
    if len(items) == 2 and isinstance(items[1], str):
        items = (items,)
    pairs = []
    for item in items:
        try:
            selector, target = item
        except (TypeError, ValueError):
            raise _error(f"{label}: each attachment must be (selector, entity or body name), got {item!r}") from None
        if not isinstance(target, str) or not target:
            raise _error(f"{label}: each attachment must name an entity or a body, got {target!r}")
        pairs.append((selector, target))
    return tuple(pairs)


def _links(body: DeformableBody) -> bool:
    """Whether the body meets rigid bodies through a coupling link (``couple=`` or ``attach=``)."""
    return body.couple is not None or bool(body.attach)


def _names(bodies: Sequence[DeformableBody]) -> str:
    return _listed([body.name for body in bodies])


class DeformableSet:
    """The deformable bodies of one scene, from ``add_deformable`` to the Options of its Sim.

    ``Scene`` makes one when its first deformable body is added; the set can also be used without a
    Scene (with a ``mujoco.MjSpec`` and the compiled model) to check what a scene would build.

    Attributes
    ----------
    bodies : tuple of DeformableBody
        The bodies, in the order they were added.
    warmup : bool
        False when a built body cannot take the warm-up step of ``Scene.build`` (``Built.warmup``; no
        builder sets it so); True before :meth:`options` has run.
    stepwise : bool
        True when some body needs :meth:`after_step` after every step (a cable not tied to rigid bodies).
    """

    def __init__(self) -> None:
        self._bodies: list[DeformableBody] = []
        self._handles: dict[str, DeformableEntity] = {}
        self._numerics: list[str] = []
        self._after: list[View] = []
        self._warmup = True

    # ------------------------------------------------------------------ bodies

    def add(self, kind: str, source: tuple[str, Any], material: Any = None,
            placement: shapes.Placement | None = None, *, name: str, resolution: float | None = None,
            sampler: str = "grid", seed: int = 0, velocity: Any = (0.0, 0.0, 0.0), pin: Any = None,
            attach: Any = None, couple: Any = None, domain: Any = None,
            options: Mapping[str, Any] | None = None) -> DeformableEntity:
        """Check one deformable body, sample its geometry and return its unbound handle.

        Parameters
        ----------
        kind : str
            ``'mpm'``, ``'sph'``, ``'pbd'``, ``'fem'``, ``'cloth'`` or ``'cable'`` (any case).
        source : tuple
            ``('shape', shape)``, ``('mesh', shapes.Mesh)``, ``('file', path)`` of a tetrahedral file,
            ``('tets', (nodes (n, 3) float64, tets (m, 4) int64))`` or ``('points', (points (n, 3) float64,
            spacing or None))``; ``Scene.add_deformable`` turns its ``tets=`` and ``points=`` into the last two.
        material : object, optional
            An instance of one of the kind's materials; ``None`` means the kind's default material.
        placement : shapes.Placement, optional
            Position, orientation and scale of the source; the identity by default.
        name : str
            The entity name of the body; unique in the set.
        resolution : float, optional
            Sampling spacing in metres (particle spacing, voxel pitch, edge or segment length); ``None``
            means the builder's default from the shape size.
        sampler : {'grid', 'poisson'}, optional
            Particle sampler of particle kinds; ``seed`` seeds ``'poisson'``.
        seed : int, optional
            Seed of the ``'poisson'`` sampler.
        velocity : sequence of 3 floats, optional
            Initial velocity of every point in every environment, m/s.
        pin : selector, optional
            Points held fixed (fem, pbd, cloth, cable): a boolean mask, point indices, a function of the
            ``(n, 3)`` world points or a world box ``((lower), (upper))``.
        attach : sequence of (selector, str), optional
            Points tied to rigid bodies by entity or body name (fem, pbd, cloth, cable); one pair may be
            given alone.
        couple : None, True, 'all', str or sequence of str, optional
            SPH bodies: the rigid bodies the liquid pushes and is pushed by.
        domain : ((3,), (3,)), optional
            MPM and SPH bodies: the world box of the grid or the container.
        options : Mapping, optional
            Kind-specific keywords of the builder (``OPTIONS``), such as ``grid_spacing`` or ``weight``.

        Returns
        -------
        DeformableEntity
            The body's handle; reads and writes work once the scene is built.

        Raises
        ------
        SceneError
            Unknown kind, source, material or keyword; ``pin``/``attach`` on particles; ``couple`` on a kind
            other than SPH; ``domain`` on a kind other than MPM and SPH; a second kind that meets rigid bodies
            through a coupling link; a name already in the set; and every refusal of the builder's
            ``make_geometry`` and of the selectors.
        """
        kind = _kind(kind)
        module = _builder(kind)
        if not isinstance(name, str) or not name:
            raise _error(f"a deformable body needs a non-empty name, got {name!r}")
        label = f"{kind} body {name!r}"
        if name in self._handles:
            raise _error(f"{label}: the name is already used by another deformable body")
        source = _source(kind, module, label, source)
        material = _material(kind, module, label, material)
        given = _options(kind, module, label, options)
        couple = _couple(label, couple)
        ties = _pairs(label, attach)
        if pin is not None and kind in _PARTICLE_KINDS:
            raise _error(f"{label}: particles cannot be pinned; {_PIN_HINTS[kind]}")
        if ties and kind in _PARTICLE_KINDS:
            raise _error(f"{label}: particles cannot be attached to rigid bodies; {_ATTACH_HINTS[kind]}")
        if couple is not None and kind == "mpm":
            raise _error(f"{label}: {_MPM_COUPLE}")
        if couple is not None and kind not in _COUPLE_KINDS:
            raise _error(f"{label}: couple= is for sph bodies; fem, cloth, pbd and cable bodies meet rigid bodies "
                         "through attachments only; use attach=[(selector, entity or body name)]")
        if domain is not None and kind not in _DOMAIN_KINDS:
            raise _error(f"{label}: domain= is the box of the MPM grid or the SPH container; {kind} bodies have "
                         "none, leave it out")
        if couple is not None or ties:
            others = [body for body in self._bodies if _links(body) and body.kind != kind]
            if others:
                kinds = sorted({body.kind for body in others})
                raise _error(f"one coupling link per simulation: {label} would meet rigid bodies through the "
                             f"{kind}-rigid link, but the {' and '.join(kinds)} bodies {_names(others)} already "
                             "meet them through their own link. Only one deformable kind of a scene can couple or "
                             "attach to rigid bodies")
        if placement is None:
            placement = shapes.Placement()
        if not isinstance(placement, shapes.Placement):
            raise _error(f"{label}: placement must be a shapes.Placement, got {type(placement).__name__}")
        geometry = module.make_geometry(source, material, placement, resolution=resolution, sampler=sampler,
                                        seed=seed, options=given)
        points = np.asarray(geometry.points, dtype=np.float64)
        pinned = None if pin is None else select(pin, points, f"{label}: pin")
        attached = tuple((select(selector, points, f"{label}: attach to {target!r}"), target)
                         for selector, target in ties)
        body = DeformableBody(kind=kind, name=name, index=sum(1 for item in self._bodies if item.kind == kind),
                              geometry=geometry, material=material,
                              velocity=(0.0, 0.0, 0.0) if velocity is None else velocity, pin=pinned,
                              attach=attached, couple=couple, domain=domain, options=given)
        handle = DeformableEntity(body)
        self._bodies.append(body)
        self._handles[name] = handle
        return handle

    @property
    def bodies(self) -> tuple[DeformableBody, ...]:
        """The bodies, in the order they were added."""
        return tuple(self._bodies)

    def __len__(self) -> int:
        return len(self._bodies)

    def __repr__(self) -> str:
        counts = {kind: sum(1 for body in self._bodies if body.kind == kind) for kind in KINDS}
        listed = ", ".join(f"{kind}={count}" for kind, count in counts.items() if count)
        return f"DeformableSet({listed or 'empty'})"

    # ------------------------------------------------------------------ build

    def prepare(self, spec: Any, roots: Mapping[str, Sequence[str]], nenv: int, code: str, dtype: Any) -> None:
        """Add the MJCF custom numerics the bodies need to ``spec``, before its final compile.

        One copy of ``spec`` is compiled (the probe) and scanned; every builder's ``numerics`` reads it, and
        each numeric is added with ``spec.add_numeric(name=..., data=[...], size=...)``. Numerics a previous
        call added are removed first, so a build that failed can be tried again.

        Parameters
        ----------
        spec : mujoco.MjSpec
            The scene's specification; changed in place.
        roots : Mapping[str, sequence of str]
            Scene entity name -> full names of its root bodies (for ``couple=`` and ``attach=`` names).
        nenv : int
            Number of environments.
        code : str
            Internal device code: ``'reference'``, ``'sim'`` or ``'trn'``.
        dtype : dtype
            Real dtype of the simulation; ``None`` is the default, float32.

        Raises
        ------
        SceneError
            The specification already declares a numeric a builder needs, MuJoCo could not compile the probe,
            or a builder refuses the bodies.
        InvalidTypeError, InvalidArgumentError
            Bad ``nenv`` or ``dtype``.
        """
        self._forget(spec)
        if not self._bodies:
            return
        context = _context(_probe(spec), roots, nenv, code, dtype)
        taken = {str(element.name) for element in getattr(spec, "numerics", ())}
        wanted: dict[str, list[float]] = {}
        owner: dict[str, str] = {}
        for kind, group in self._groups():
            for key, data in dict(_builder(kind).numerics(group, context) or {}).items():
                if key in taken:
                    raise _error(f"the scene already declares the custom numeric {key!r}, which the {kind} bodies "
                                 f"{_names(group)} set themselves; remove it from the scene source")
                if key in wanted:
                    raise _error(f"the {owner[key]} and {kind} bodies both need the custom numeric {key!r}")
                wanted[key] = [float(value) for value in np.asarray(data, dtype=np.float64).reshape(-1)]
                owner[key] = kind
        for key, data in wanted.items():
            spec.add_numeric(name=key, data=data, size=len(data))
            self._numerics.append(key)

    def options(self, mjmodel: Any, roots: Mapping[str, Sequence[str]], nenv: int, code: str, dtype: Any,
                user_options: Sequence[Any] = ()) -> tuple:
        """Build the Options of every deformable kind and give each handle its view.

        Parameters
        ----------
        mjmodel : mujoco.MjModel
            The compiled scene (with the numerics :meth:`prepare` added).
        roots : Mapping[str, sequence of str]
            Scene entity name -> full names of its root bodies.
        nenv : int
            Number of environments.
        code : str
            Internal device code: ``'reference'``, ``'sim'`` or ``'trn'``.
        dtype : dtype
            Real dtype of the simulation; ``None`` is the default, float32.
        user_options : sequence of Options, optional
            The Options given to the scene; checked against what the bodies fill.

        Returns
        -------
        tuple
            Objects for ``Sim(options=...)``: one Options (or deferred Options) per deformable kind, or one
            coupling Options for the kind that meets rigid bodies.

        Raises
        ------
        SceneError
            A user Options of a topic a deformable kind fills; a user ``ns.coupling.Options`` while a body
            couples or attaches, or whose stepped link advances a deformable kind of the scene; more than
            one kind that needs a coupling link; every refusal of the builders.
        InvalidTypeError, InvalidArgumentError
            Bad ``nenv`` or ``dtype``.
        """
        self._after = []
        self._warmup = True
        if not self._bodies:
            return ()
        self._refuse(user_options)
        context = _context(mjmodel, roots, nenv, code, dtype)
        results = [(kind, group, _builder(kind).build(group, context)) for kind, group in self._groups()]
        coupled = [(kind, group) for kind, group, built in results if built.coupled]
        if len(coupled) > 1:
            listed = "; ".join(f"{kind}: {_names(group)}" for kind, group in coupled)
            raise _error(f"one coupling link per simulation: the {' and '.join(kind for kind, _ in coupled)} "
                         f"bodies each need their own coupling link ({listed}); couple or attach one kind only")
        shared: list[View] = []
        for kind, group, built in results:
            for body in group:
                view = built.views.get(body.name)
                if not isinstance(view, View):
                    raise RuntimeError(f"the {kind} builder returned no view for body {body.name!r}")
                handle = self._handles[body.name]
                handle._view = view
                handle._after = shared
                shared.append(view)
        self._after = shared
        self._warmup = all(built.warmup for _, _, built in results)
        return tuple(option for _, _, built in results for option in built.options)

    @property
    def warmup(self) -> bool:
        """False when ``Scene.build`` must not run its warm-up step (a body binds a new frame after every step)."""
        return self._warmup

    @property
    def stepwise(self) -> bool:
        """True when some view has ``needs_after_step`` (a cable not tied to rigid bodies binds its next frame)."""
        return any(view.needs_after_step for view in self._after)

    def after_step(self, sim: Sim) -> None:
        """Run the host work every deformable body needs after one step of ``sim``.

        Parameters
        ----------
        sim : Sim
            The simulation built from the scene.
        """
        for view in self._after:
            if view.needs_after_step:
                view.after_step(sim)

    # ------------------------------------------------------------------ helpers

    def _groups(self) -> list[tuple[str, tuple[DeformableBody, ...]]]:
        """``(kind, bodies of that kind in index order)`` for every kind with bodies, in ``KINDS`` order."""
        groups = []
        for kind in KINDS:
            group = tuple(sorted((body for body in self._bodies if body.kind == kind), key=lambda body: body.index))
            if group:
                groups.append((kind, group))
        return groups

    def _forget(self, spec: Any) -> None:
        """Remove the numerics an earlier :meth:`prepare` added to ``spec``."""
        names = set(self._numerics)
        self._numerics = []
        if not names:
            return
        for element in [element for element in getattr(spec, "numerics", ()) if str(element.name) in names]:
            spec.delete(element)

    def _refuse(self, user_options: Sequence[Any]) -> None:
        """Refuse user Options that clash with the Options the bodies fill."""
        kinds = {body.kind for body in self._bodies}
        linked = [body for body in self._bodies if _links(body)]
        for option in tuple(user_options or ()):
            topic = getattr(option, "topic", None)
            if topic in kinds:
                group = [body for body in self._bodies if body.kind == topic]
                raise _error(f"the scene has {topic} deformable bodies ({_names(group)}), which fill the {topic} "
                             f"Options themselves; a simulation takes one Options per topic, so remove the "
                             f"ns.{topic}.Options given to the scene or build those bodies by hand")
            if topic != "coupling":
                continue
            if linked:
                kind = linked[0].kind
                raise _error(f"one coupling link per simulation: the {kind} bodies {_names(linked)} meet rigid "
                             f"bodies through the {kind}-rigid link the scene makes; remove the ns.coupling.Options "
                             "given to the scene, or the couple=/attach= of those bodies")
            for link in tuple(getattr(option, "links", ()) or ()):
                if getattr(link, "joined", False):
                    continue
                touched = sorted(set(getattr(link, "topics", ())) & kinds)
                if touched:
                    raise _error(f"the ns.coupling.Options given to the scene advance {', '.join(touched)} with "
                                 f"their own coupling step, but the scene's {', '.join(touched)} deformable bodies "
                                 "are advanced by their own Options; use couple= or attach= on the bodies instead")


def _probe(spec: Any) -> Any:
    """Compile a copy of ``spec``; keyframes are dropped when they no longer fit (as ``Scene.build`` does)."""
    probe = spec.copy()
    try:
        return probe.compile()
    except ValueError as error:
        keys = list(getattr(probe, "keys", ()))
        if not keys:
            raise _error(f"MuJoCo could not compile the scene: {error}") from None
    for key in keys:
        probe.delete(key)
    try:
        return probe.compile()
    except ValueError as error:
        raise _error(f"MuJoCo could not compile the scene: {error}") from None


def _context(mjmodel: Any, roots: Mapping[str, Sequence[str]], nenv: Any, code: str, dtype: Any) -> BuildContext:
    """The build context of a compiled model; ``nenv`` and ``dtype`` are checked as ``Sim`` checks them."""
    from neuron_sim.errors import InvalidArgumentError, InvalidTypeError

    if isinstance(nenv, (bool, np.bool_)) or not isinstance(nenv, Integral):
        raise InvalidTypeError("nenv must be a nonnegative integer")
    if nenv < 0:
        raise InvalidArgumentError("nenv must be a nonnegative integer")
    if dtype is None:
        dtype = np.float32
    try:
        real = np.dtype(dtype)
    except TypeError:
        raise InvalidTypeError(f"dtype must be float32 or float64, got {dtype!r}") from None
    if real not in _REAL:
        raise InvalidTypeError("dtype must be float32 or float64")
    rigid = rigid_surfaces.scan(mjmodel, roots or {})
    return BuildContext(mjmodel=mjmodel, rigid=rigid, nenv=int(nenv), device=code, dtype=real,
                        timestep=float(rigid.timestep), gravity=np.array(rigid.gravity, dtype=np.float64),
                        integrator=rigid.integrator)
