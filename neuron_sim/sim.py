"""The simulation object: a batch of environments of one model on one device.

``Sim`` owns the batched state of ``nenv`` copies of a model and advances them with the step program of the
chosen device. This module also holds the public device vocabulary (:data:`DEVICES`, :func:`device_code`,
:func:`device_label`), the element name table of a model (:func:`model_names`) and the lookup of one element
by name or id (:func:`element_id`).
"""

from __future__ import annotations

import math
import os
from copy import copy, deepcopy
from dataclasses import replace
from numbers import Integral
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np

from neuron_sim.runtime import device_names, flags, launcher, layout, layout_contact, loader
from neuron_sim.runtime.accounting import Recorder
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.types import Model

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from os import PathLike

    from numpy.typing import ArrayLike, DTypeLike

    from neuron_sim.camera import Camera
    from neuron_sim.deformables.handles import DeformableEntity
    from neuron_sim.entity import Entity, JointInfo
    from neuron_sim.state import State

    EnvIds = Sequence[int] | np.ndarray | None
    Source = str | PathLike[str] | Model | loader.mujoco.MjModel | loader.mujoco.MjSpec
    ResetPolicy = Callable[["Sim", np.ndarray, Mapping[str, np.ndarray], np.ndarray], Mapping[str, np.ndarray]]

_WRITABLE = frozenset((
    "qpos", "qvel", "act", "ctrl", "qfrc_applied", "xfrc_applied",
    "mocap_pos", "mocap_quat", "time",
))

_TOPIC_ORDER = (
    "solver", "rigid", "randomize", "contact", "constraint", "actuation", "mpm", "sph", "pbd", "fem", "cloth",
    "cable", "coupling", "sensors", "render",
)

# Fields a reset policy may return: the start state of the rows being reset.
_POLICY_FIELDS = ("qpos", "qvel", "act")

# Batch fields that hold model geom ids: on a model with decomposed meshes the step stores convex piece ids, and
# ``Sim.read`` reports them as MJCF geom ids (``nonconvex_mesh.source_geoms``).
_SOURCE_ID_FIELDS = ("contact_geom", "raster_geomid")

# Path suffixes routed to the USD reader; only ``.usda`` (text) is read, the others are refused there.
_USD_SUFFIXES = (".usda", ".usd", ".usdc", ".usdz")

DEVICES = MappingProxyType({**device_names.ALIASES, **{code: code for code in device_names.CODES}})
"""Every accepted device name and the internal code it maps to (from ``runtime.device_names``)."""

DEVICE_LABELS = MappingProxyType(dict(device_names.LONG_NAMES))
"""The public name of each internal device code."""

NAME_KINDS = MappingProxyType({
    "body": "body", "joint": "jnt", "geom": "geom", "site": "site", "camera": "cam", "light": "light",
    "actuator": "actuator", "sensor": "sensor", "tendon": "tendon", "mesh": "mesh", "equality": "eq",
    "key": "key",
})
"""Element kinds accepted by :func:`model_names` and ``Sim.names``, and the model's name-table suffix."""

_HINTS = (
    ("solver PGS", 'use <option solver="Newton"/> or solver="CG"'),
    ("fluid forces", 'use integrator="Euler" or "RK4", or set density and viscosity to 0'),
    ("integrator", 'use integrator="implicitfast", "Euler" or "RK4"'),
    ("noslip_iterations", 'set noslip_iterations="0"'),
    ("enableflags", "remove that <flag> setting from <option>"),
    ("nflex", "MuJoCo flex bodies are not loaded; use ns.fem, ns.cloth or ns.mpm Options for deformables"),
    ("nplastic", "remove the plastic joint settings from the model"),
    ("nplugin", "remove the <plugin> elements and the <extension> section; engine plugins are not run"),
    ("actuator_armature", "move the armature onto the joint (<joint armature=...>)"),
    ("actuator_trntype", "use a joint, jointinparent, tendon or site transmission on the actuator"),
    ("actuator_", "use motor, position, velocity, muscle or general actuators with fixed or affine gain and "
                  "bias (no user, dcmotor or pid types)"),
    ("geom_fluid", 'remove fluidshape="ellipsoid"'),
    ("integrate_implicit: cable or plastic", 'use <option integrator="Euler"/> or "RK4" (or '
                                             'ns.rigid.Options(integrator="euler")), or disable the damper with '
                                             '<flag damper="disable"/>; a damped cable may instead set its '
                                             'damping to 0'),
    ("integrate_implicit:", 'use <option integrator="Euler"/> or "RK4", or ns.rigid.Options(integrator="euler")'),
)
"""Prefix of an unsupported-feature message -> what to do instead; the first matching prefix wins, so a
specific entry comes before a general one with the same start."""


def device_code(device: str) -> str:
    """Return the internal code of a public device name.

    Parameters
    ----------
    device : str
        ``"cpu"`` (also ``"reference"``), ``"simulator"`` or ``"trainium"`` (also ``"trn"``). The older
        names are accepted too. Matching is exact or on the lower-cased string.

    Returns
    -------
    str
        The internal device code: ``"reference"`` (cpu), ``"sim"`` (simulator) or ``"trn"`` (trainium).

    Raises
    ------
    DeviceError
        The name is not a device (also a ValueError).
    """
    if isinstance(device, str):
        for key in (device, device.lower()):
            if key in DEVICES:
                return DEVICES[key]
    from neuron_sim.errors import DeviceError

    raise DeviceError(f"Unknown device {device!r}; expected {device_names.EXPECTED}")


def device_label(code: str) -> str:
    """Return the public name of an internal device code; any other value is returned unchanged.

    Parameters
    ----------
    code : str
        An internal device code.

    Returns
    -------
    str
        ``"cpu"``, ``"simulator"`` or ``"trainium"``, or ``code`` itself when it is not a device code.
    """
    if isinstance(code, str):
        return DEVICE_LABELS.get(code, code)
    return code


def model_names(model: Model, kind: str) -> tuple[str, ...]:
    """Return the names of one kind of model element in id order (``""`` for an unnamed element).

    Parameters
    ----------
    model : Model
        An engine model.
    kind : str
        A key of :data:`NAME_KINDS`: ``"body"``, ``"joint"``, ``"geom"``, ``"camera"``, ...

    Returns
    -------
    tuple of str
        One name per element. The table is computed once per model.

    Raises
    ------
    InvalidArgumentError
        ``kind`` is not a key of :data:`NAME_KINDS` (also a ValueError).
    """
    if not isinstance(kind, str) or kind not in NAME_KINDS:
        from neuron_sim.errors import InvalidArgumentError, unknown

        raise InvalidArgumentError(unknown("name kind", kind, NAME_KINDS))

    def build():
        try:
            addresses = getattr(model, f"name_{NAME_KINDS[kind]}adr")
        except AttributeError:
            return ()
        addresses = np.asarray(addresses).reshape(-1).tolist()
        try:
            blob = np.asarray(model.names, dtype=np.uint8).tobytes()
        except AttributeError:
            return ("",) * len(addresses)
        names = []
        for start in addresses:
            end = blob.find(b"\0", start)
            names.append(blob[start:end if end >= 0 else len(blob)].decode("utf-8"))
        return tuple(names)

    return model.cache(("api.names", kind), build)


def element_id(model: Model, kind: str, name: str | int) -> int:
    """Return the id of one model element given by name or by id.

    Parameters
    ----------
    model : Model
        An engine model (``sim._model``).
    kind : str
        A key of :data:`NAME_KINDS`: ``"body"``, ``"joint"``, ``"site"``, ``"sensor"``, ``"camera"``, ...
    name : str or int
        A full model name; or, when no element has that exact name, a short name that exactly one element
        ends with after a ``/`` (a scene entity prefix, so ``"gyro"`` finds ``"drone/gyro"``); or an integer
        id.

    Returns
    -------
    int
        The element id: the index of the element in the model arrays of its kind.

    Raises
    ------
    InvalidArgumentError
        ``kind`` is not a key of :data:`NAME_KINDS` (also a ValueError).
    UnknownNameError
        No element has that name, or several elements end with that short name; the message lists the
        names, or the matching full names to choose from (also a KeyError).
    OutOfRangeError
        An integer id is not in ``range(count)`` (also an IndexError).
    InvalidTypeError
        ``name`` is neither a string nor an integer; a bool is refused (also a TypeError).

    Examples
    --------
    >>> element_id(sim._model, "sensor", "gyro")          # "drone/gyro" in a scene
    0
    """
    names = model_names(model, kind)
    if isinstance(name, (bool, np.bool_)) or not isinstance(name, (str, Integral)):
        from neuron_sim.errors import InvalidTypeError

        raise InvalidTypeError(f"a {kind} is given by name or integer id, got {type(name).__name__}")
    if not isinstance(name, str):
        index = int(name)
        if not 0 <= index < len(names):
            from neuron_sim.errors import OutOfRangeError

            raise OutOfRangeError(f"{kind} id {index} out of range; the model has {len(names)} of that kind")
        return index
    return name_index(names, kind, name)


def name_index(names: tuple[str, ...] | list[str], kind: str, name: str) -> int:
    """Return the index of ``name`` in ``names`` by the rule of :func:`element_id`.

    The full name wins; else a short name that exactly one entry ends with after a ``/`` (a scene entity
    prefix). For callers that hold a decoded name table rather than a model, so a name resolves the same
    way everywhere.

    Raises
    ------
    UnknownNameError
        No entry has that name, or several end with that short name; the message lists the names, or the
        matching full names to choose from (also a KeyError).
    """
    names = tuple(names)
    if name and name in names:
        return names.index(name)
    from neuron_sim.errors import UnknownNameError, unknown

    suffix = f"/{name}"
    matches = [index for index, full in enumerate(names) if name and full.endswith(suffix)]
    if len(matches) == 1:
        return matches[0]
    if matches:
        listed = ", ".join(repr(names[index]) for index in matches)
        raise UnknownNameError(f"{kind} name {name!r} is ambiguous: it ends {listed}; give the full name")
    raise UnknownNameError(unknown(kind, name, [full for full in names if full]))


def _put(mjm, integrator=None):
    """The engine model of a ``mujoco.MjModel``; unsupported features raise UnsupportedModelError.

    ``integrator`` (an ``IntegratorType`` or None) replaces the model's own integrator before the support
    check, as :func:`_integrator_override` gives it; ``mjm`` itself is not changed. The error text names the
    feature as the loader reported it, last, after a hint on what to use instead.
    """
    try:
        return loader.put_model(mjm, integrator=integrator)
    except NotImplementedError as error:
        unsupported = _unsupported(error)
        if unsupported is None:
            raise
        raise unsupported from error


def _unsupported(error):
    """The UnsupportedModelError for a loader's ``NotImplementedError``; ``None`` when it is one already.

    The text names the feature as the loader reported it, last, after a hint on what to use instead.
    """
    from neuron_sim.errors import UnsupportedModelError

    if isinstance(error, UnsupportedModelError):
        return None
    text = str(error)
    hint = next((advice for prefix, advice in _HINTS if text.startswith(prefix)), None)
    what = f" ({hint})" if hint else ""
    return UnsupportedModelError(f"the model uses a feature the engine does not support{what}: {text}")


def _options_tuple(options):
    """``options`` given to :class:`Sim` as a tuple of topic Options.

    ``None`` is no Options, one object with a ``topic`` attribute is a tuple of one, and a list or tuple is
    kept as it is (its items are checked by :meth:`Sim.attach`). ``ns.Scene`` takes the same forms.
    """
    from neuron_sim.errors import InvalidTypeError

    if options is None:
        return ()
    if isinstance(options, (list, tuple)):
        items = tuple(options)
    elif hasattr(options, "topic"):
        items = (options,)
    else:
        raise InvalidTypeError(f"options must be a sequence of topic Options, got {type(options).__name__}")
    # A class is refused here, before an option builds the model from the source (``_option_model``).
    for option in items:
        message = _class_message(option)
        if message is not None:
            raise InvalidTypeError(message)
    return items


def _class_message(option):
    """Why ``option`` is refused as a topic's Options because it is a class, or ``None`` when it is not one.

    Every topic Options names its ``topic`` as a class attribute, so ``ns.rigid.Options`` given without
    parentheses looks like an Options object until its methods are called on the class.
    """
    if not isinstance(option, type):
        return None
    topic = getattr(option, "topic", None)
    example = f"ns.{topic}.Options()" if isinstance(topic, str) else "ns.rigid.Options()"
    return f"{option.__name__} is a class; pass an instance such as {example}"


def _integrator_override(options):
    """The ``IntegratorType`` that the rigid Options among ``options`` sets, or ``None`` when none sets one.

    ``ns.rigid.Options(integrator=...)`` replaces the model's integrator. :func:`_load` and ``Scene.build``
    apply it before the model is checked, also when an option builds the model, so a model whose own
    integrator the engine does not run (``implicit``, ``discrete``) loads with the one the Options name.
    """
    names = [option.integrator for option in options
             if getattr(option, "topic", None) == "rigid" and getattr(option, "integrator", None) is not None]
    if not names:
        return None
    # Imported here: the rigid topic loads only when its Options are given.
    from neuron_sim.rigid.solver import _INTEGRATORS

    # A repeated rigid topic is refused by Sim.attach; until then the first Options that names one counts.
    return _INTEGRATORS[names[0]]


def _option_model(source, options):
    """The engine model that one of ``options`` builds from ``source``, or ``None`` when none does.

    An option builds the model when its ``build_model(source)`` returns a ``Model`` (contact
    ``Options(nonconvex=...)`` does, for decomposed collision meshes); at most one option may.
    """
    for option in options:
        message = _class_message(option)
        if message is not None:
            # Scene.build reaches here with its Options before the Sim checks them
            from neuron_sim.errors import OptionsError

            raise OptionsError(message)
    built = [model for model in (getattr(option, 'build_model', lambda _: None)(source) for option in options)
             if model is not None]
    if len(built) > 1:
        from neuron_sim.errors import OptionsError

        raise OptionsError('more than one option builds the model from the source')
    return built[0] if built else None


def _with_integrator(source, integrator):
    """``source`` as a ``mujoco.MjSpec`` whose integrator is ``integrator``; ``source`` when it is ``None``.

    ``integrator`` is an ``IntegratorType`` (:func:`_integrator_override`). An MjSpec is copied, MJCF text (a
    string starting with ``<``) is parsed and any other string or path is read as a file, so the source the
    caller holds is never changed. Any other source is returned as it is, for the option to refuse.
    """
    if integrator is None:
        return source
    mujoco = loader.mujoco
    if isinstance(source, mujoco.MjSpec):
        spec = source.copy()
    elif isinstance(source, str) and source.lstrip().startswith("<"):
        spec = mujoco.MjSpec.from_string(source)
    elif isinstance(source, (str, os.PathLike)):
        spec = mujoco.MjSpec.from_file(os.fspath(source))
    else:
        return source
    spec.option.integrator = int(integrator)
    return spec


def _built_model(source, options, integrator=None):
    """:func:`_option_model`, with a loader refusal raised as UnsupportedModelError.

    An option that builds the model (contact ``Options(nonconvex=...)``) checks it with the loader, which
    raises a plain ``NotImplementedError``; this raises the same UnsupportedModelError, with its hint, that a
    model loaded without the option raises. :func:`_load` and ``Scene.build`` both build through here.
    ``integrator`` (an ``IntegratorType`` or None, :func:`_integrator_override`) is set in the source the
    option reads, so the option checks and builds the model with it.
    """
    try:
        if integrator is not None and any(callable(getattr(option, "build_model", None)) for option in options):
            source = _with_integrator(source, integrator)
        return _option_model(source, options)
    except NotImplementedError as error:
        unsupported = _unsupported(error)
        if unsupported is None:
            raise
        raise unsupported from error


def _check_name(source):
    """Refuse a string that is neither MJCF text nor a file, and has no suffix: a model name, not a path.

    ``ns.Sim("humanoid")`` names a shipped model; the Sim takes a path, so the message points to
    ``ns.asset("humanoid")``. Any other missing path is left to the loader, which names the file.
    """
    if not isinstance(source, str):
        return
    text = source.strip()
    if not text or text.startswith(("<", "#usda")) or os.path.splitext(text)[1] or os.path.exists(source):
        return
    from neuron_sim import assets
    from neuron_sim.errors import InvalidArgumentError, close_matches

    shipped = assets.names()
    if text in shipped:
        raise InvalidArgumentError(f"no file named {source!r}; ns.Sim takes a path or MJCF text: for the shipped "
                                   f"model pass ns.asset({text!r})")
    close = close_matches(text, shipped)
    hint = f"; did you mean ns.asset({close[0]!r})?" if close else ""
    raise InvalidArgumentError(f"no file named {source!r}; ns.Sim takes an MJCF, URDF or USDA path or MJCF text, "
                               f"and a shipped model as ns.asset(name) (names: ns.assets.names()){hint}")


def _is_usd(source):
    """True when ``source`` is USDA text (a string starting with ``#usda``) or a path with a USD suffix."""
    if isinstance(source, str) and source.lstrip().startswith("#usda"):
        return True
    if not isinstance(source, (str, os.PathLike)):
        return False
    name = os.fspath(source)
    return isinstance(name, str) and os.path.splitext(name)[1].lower() in _USD_SUFFIXES


def _compile_usd(source, dtype):
    """The ``mujoco.MjModel`` of a rigid USDA stage, with joint ranges made usable at ``dtype``.

    Binary ``.usd``, ``.usdc`` and ``.usdz`` files raise UnsupportedModelError, as does a stage feature the
    reader does not handle; a malformed stage raises InvalidArgumentError (``neuron_sim.usd._read``, the same
    mapping as ``ns.usd.compile`` and ``ns.usd.load``).
    """
    # Imported here: the USD reader imports this module.
    from neuron_sim.io.usd.usd_step_extension import compile_for
    from neuron_sim.usd import _read, _stage

    return _read(compile_for, _stage(source), dtype)


def _load(source, options, dtype=np.float32):
    """The engine model of ``source`` and, when this call compiled or received one, the ``mujoco.MjModel``.

    ``source`` is an MJCF or URDF path, MJCF text, a rigid USDA stage (a ``.usda`` path or text starting with
    ``#usda``), a ``mujoco.MjModel``, a ``mujoco.MjSpec`` or an engine ``Model``. An engine ``Model`` is used
    as it is. A USDA stage is compiled for ``dtype`` (the Sim dtype: infinite joint range sides become its
    largest finite value); ``.usd``, ``.usdc`` and ``.usdz`` raise UnsupportedModelError. Otherwise an option
    given to the constructor may build the model from the source (:func:`_option_model`). When the model is
    an engine ``Model`` or built by an option, the second value is ``None``.

    A rigid ``Options(integrator=...)`` among ``options`` replaces the integrator of a model compiled,
    received or built by an option here before the model is checked (:func:`_integrator_override`); the
    ``mujoco.MjModel`` returned keeps its own. An engine ``Model`` is used as it is: the rigid Options replace
    its integrator only when attached, after the check.
    """
    if isinstance(source, Model):
        return source, None
    _check_name(source)
    integrator = _integrator_override(options)
    if _is_usd(source):
        mjm = _compile_usd(source, dtype)
        return _put(mjm, integrator), mjm
    built = _built_model(source, options, integrator)
    if built is not None:
        return built, None
    if isinstance(source, loader.mujoco.MjSpec):
        mjm = source.compile()
    else:
        mjm = loader.compile_source(source)
    return _put(mjm, integrator), mjm


def _qualified_fields(groups, base):
    """Store every field name that two topics declare as ``<topic>_<name>`` for each of them.

    ``groups`` holds ``(topic, items)`` pairs and ``base`` the simulation's own field names. Returns
    the groups with their items qualified (``step_extension.qualify``: the segments keep the names the
    topic declared, the batch field changes) and ``{topic: {name: field}}``. Render chain inputs and the
    coupling load ``qfrc_coupling`` are read by their names across topics and are never qualified:
    two topics that declare one of them are refused, naming both.
    """
    from neuron_sim.errors import OptionsError
    from neuron_sim.runtime import step_extension

    owners, fixed = {}, set()
    for topic, items in groups:
        for item in items:
            for spec in getattr(item, "state", ()):
                owners.setdefault(spec.name, {})[topic] = None
            for spec in getattr(item, "inputs", ()):
                owners.setdefault(spec.name, {})[topic] = None
                fixed.add(spec.name)
    clashes = {name: tuple(topics) for name, topics in owners.items() if len(topics) > 1}
    if not clashes:
        return _resolve_foreign(groups, {}), {}
    kept = sorted(name for name in clashes if name in fixed or name == "qfrc_coupling")
    if kept:
        raise OptionsError(f"{' and '.join(clashes[kept[0]])} both declare the step field {kept[0]}, which the "
                           "step reads by that name; they cannot be stepped together")
    names = {}
    for name, topics in clashes.items():
        for topic in topics:
            names.setdefault(topic, {})[name] = f"{topic}_{name}"
    for topic, renamed in names.items():
        for name, field in renamed.items():
            if field in owners or field in base:
                raise OptionsError(f"{topic} declares the step field {name}, which another attached topic "
                                   f"declares too, and also {field}, the name it would be stored under")
    qualified = [(topic, tuple(step_extension.qualify(item, topic, names.get(topic, ())) for item in items))
                 for topic, items in groups]
    return _resolve_foreign(qualified, names), names


def _resolve_foreign(groups, names):
    """``groups`` with every ``stored_as`` field ``<topic>.<name>`` replaced by the batch field that holds
    that topic's ``name`` (``<topic>_<name>`` where it is qualified, ``name`` otherwise).

    An item of one topic that reads or writes a field another topic declares (a coupling stage reading
    the FEM ``position``) names it this way, so it follows the field when the field is qualified.
    """
    def resolve(item):
        stored = getattr(item, "stored_as", ())
        if not any("." in field for _, field in stored):
            return item
        pairs = []
        for declared, field in stored:
            if "." in field:
                topic, name = field.split(".", 1)
                field = names.get(topic, {}).get(name, name)
            if field != declared:
                pairs.append((declared, field))
        return replace(item, stored_as=tuple(pairs))

    return [(topic, tuple(resolve(item) for item in items)) for topic, items in groups]


def _composed_records(declared, groups, composed):
    """``groups`` (qualified) with the composed items reading the body records under their batch fields.

    ``declared`` holds the groups before qualification and ``composed`` the ids of the items a topic's
    ``Attachment.compose`` returned. Such an item reads the body records of the centre-of-mass pass among the
    items before it by the pass's port names (``plan.com_records``), as they stood before ``Sim.attach``
    qualified any field name. When qualification stored a record of the pass under another field
    (``<topic>_<name>``), the composed item reads that port from the same field, so it gets the records the step
    uses and not a field of the same name that another topic declares. A port the composed item declares as
    its own state keeps its own field.
    """
    from neuron_sim.runtime import plan

    com = plan.com_pass(item for _, items in groups for item in items)
    if com is None or not composed:
        return groups
    records = {port: field for port, field in com.stored_as if port in com.binding.reads and field != port}
    if not records:
        return groups
    result = []
    for (topic, olds), (_, news) in zip(declared, groups, strict=True):
        items = []
        for old, new in zip(olds, news, strict=True):
            own = {spec.name for spec in getattr(old, "state", ())}
            ports = [port for port in getattr(getattr(new, "binding", None), "reads", ())
                     if port in records and port not in own]
            if id(old) in composed and ports and new is not com:
                stored = dict(new.stored_as)
                stored.update((port, records[port]) for port in ports)
                new = replace(new, stored_as=tuple(stored.items()))
            items.append(new)
        result.append((topic, tuple(items)))
    return result


def _same_constant(target, value):
    """True when ``target`` is one value broadcast over every element and ``value`` holds only that value.

    ``loader.make_data`` stores a field above its size threshold as such a read-only broadcast; writing rows
    of the same value into it changes nothing.
    """
    if any(target.strides) or not target.size:
        return False
    value = np.asarray(value)
    if not value.size:
        return True
    start = target.flat[0]
    if not any(value.strides):
        return bool(value.flat[0] == start)
    return bool(np.all(value == start))


def _detached(value, template, branch):
    """``value``, an attribute of a topic handle of ``template``, made safe to change on ``branch``.

    Arrays are copied; plain dicts, lists and sets are copied with their array items copied; a helper bound
    to ``template`` (its ``_sim``) is copied and bound to ``branch``. Anything else is shared.
    """
    if isinstance(value, np.ndarray):
        return value.copy()
    if type(value) is dict:
        return {key: item.copy() if isinstance(item, np.ndarray) else item for key, item in value.items()}
    if type(value) is list:
        return [item.copy() if isinstance(item, np.ndarray) else item for item in value]
    if type(value) is set:
        return set(value)
    if getattr(value, "_sim", None) is template:
        helper = copy(value)
        helper._sim = branch
        return helper
    return value


def _rebound(solver, template, branch):
    """A copy of the topic handle ``solver`` of ``template`` that works on ``branch`` (``Sim.fork``)."""
    handle = copy(solver)
    state = getattr(handle, "__dict__", None)
    if state is not None:
        for name, value in tuple(state.items()):
            if name != "_sim":
                state[name] = _detached(value, template, branch)
    handle._sim = branch
    return handle


def _operator(name: Any) -> Any:
    """The operator called ``name``, for ``configure``, ``query`` and ``tool``.

    An unknown name raises ``OptionsError`` (the message of the registry, with close names) rather than the
    registry's ``MissingOperator`` (a LookupError), so one ``except OptionsError`` catches every refusal.
    """
    from neuron_sim import ops
    from neuron_sim.errors import InvalidTypeError, OptionsError

    if not isinstance(name, str):
        raise InvalidTypeError(f"an operator name is a string, not {type(name).__name__}")
    try:
        return ops.get(name)
    except ops.MissingOperator as error:
        raise OptionsError(str(error)) from None


def _writes(stage: Any) -> bool:
    """Whether a term row can change the Sim: it declares outputs, or it is handed the Sim itself."""
    return bool(stage.writes) or 'sim' in stage.reads.values()


def _step_failure_note(k: int, n: int, wrote: list[str], stepped: bool) -> str:
    """The note ``Sim.step`` adds to an error raised by a term or by the step ``k`` (from 0) of ``n``: which steps
    ran and which terms of the failing step already wrote outputs that stay in place."""
    done = f'steps 1 to {k} ran in full' if k > 1 else ('step 1 ran in full' if k == 1 else 'no step ran in full')
    terms = f'the terms {wrote} of this step already wrote and those writes stay' if wrote else (
        'no term of this step had written yet')
    where = ('the physics step of it ran and an after term failed' if stepped
             else 'its physics step did not complete')
    return (f'Sim.step: step {k + 1} of {n} failed ({where}); {done}; {terms}. Nothing was rolled back: '
            'stepping again applies those terms again; restore a state saved before stepping to undo them.')


def _real_dtype(dtype: Any) -> np.dtype:
    """``dtype`` as float32 or float64; ``None`` is the default, float32. ``InvalidTypeError`` otherwise."""
    from neuron_sim.errors import InvalidTypeError

    if dtype is None:
        return np.dtype(np.float32)
    try:
        real = np.dtype(dtype)
    except TypeError:
        raise InvalidTypeError(f"dtype must be float32 or float64, got {dtype!r}") from None
    if real not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise InvalidTypeError("dtype must be float32 or float64")
    return real


class Sim:
    """A batch of ``nenv`` environments of one model, stepped together on one device.

    The Sim owns the state of every environment and never falls back to another device. Build one from a
    scene, or directly from a model file::

        scene = ns.Scene()
        scene.add_plane()
        arm = scene.add_robot(ns.asset("arm"), pos=(0.0, 0.0, 0.15), world=False, kp=50.0, kv=5.0)
        sim = scene.build(nenv=16, device="cpu")
        arm.control_dofs_position(0.3)           # one target for every position-driven dof
        sim.step(100)

    ::

        sim = ns.Sim(ns.asset("humanoid"), nenv=16, device="cpu")
        sim.write(ctrl=np.zeros((16, sim.mjmodel.nu), np.float32))
        sim.step(100)
        qpos = sim.read("qpos")["qpos"]          # shape (16, nq)

    A rigid USD stage in text form works the same way: ``ns.Sim("robot.usda", nenv=16)``.

    Parameters
    ----------
    source : str, path-like, mujoco.MjModel, mujoco.MjSpec or Model
        An MJCF or URDF file path, MJCF text (a string starting with ``<``), a rigid USDA stage (a ``.usda``
        path, or text starting with ``#usda``), a compiled ``mujoco.MjModel``, a ``mujoco.MjSpec`` (compiled
        here) or an engine ``Model``. A USDA stage holds rigid bodies (Cube, Sphere and Cylinder prims),
        physics joints (fixed, revolute, prismatic and six-axis) with limits, and at most one physics scene;
        meshes and drives are not read.
        Its infinite joint range sides become the largest finite value of ``dtype``. Binary ``.usd``,
        ``.usdc`` and ``.usdz`` files are refused: export the stage as ``.usda`` text. Options that build the
        model from the source, such as contact ``Options(nonconvex=...)``, need an MJCF or URDF path, MJCF
        text or a spec.
    nenv : int, optional
        Number of environments (default 1).
    device : str, optional
        ``"cpu"`` (the NumPy reference on the host, also ``"reference"``; the default), ``"simulator"``
        (the NKI kernels in the NKI simulator) or ``"trainium"`` (the NKI kernels on a NeuronCore, also
        ``"trn"``). On the simulator and trainium, a model with no ``max_contact_points`` numeric whose
        contact slots do not fit one partition gets an automatic cap on its slots (docs/known-limits.md).
    dtype : dtype, optional
        ``np.float32`` (default) or ``np.float64``; ``None`` means the default, float32. The simulator and
        trainium need float32.
    options : Options or sequence of Options, optional
        Topic Options to attach at once (see :meth:`attach`). One Options object, a list or tuple of them,
        or ``None`` (no Options) are accepted, as in ``ns.Scene``.

    Raises
    ------
    DeviceError
        Unknown device name, or ``device="trainium"`` on a machine without a Trainium device
        (``/dev/neuron0``; also a ValueError).
    ToolchainMissing
        ``device="trainium"`` without the Neuron runtime package ``nrtpy``, or with the placeholder ``nrtpy``
        from PyPI (``ns.ops.ToolchainMissing``, also a ModuleNotFoundError); the message gives the install
        command. On ``device="simulator"`` the first
        :meth:`step` or :meth:`forward` raises it when ``nki`` cannot be imported.
    InvalidTypeError
        Wrong dtype (also one numpy does not understand), or float64 on the simulator or trainium, a
        non-integer nenv, ``options`` that is neither one Options, a list or tuple of them, nor ``None``, or an
        Options class given in place of an instance (``ns.rigid.Options`` without parentheses; also a
        TypeError).
    InvalidArgumentError
        Negative nenv, a model whose ``<option timestep>`` is zero, negative or not finite (also once rounded
        to ``dtype``: 1e-50 is 0 and 1e40 is infinite in float32), a malformed USDA stage, a USDA joint range
        that ``dtype`` cannot represent, or a string with no suffix that is no file, such as the shipped model
        name ``"humanoid"`` (pass ``ns.asset("humanoid")``; also a ValueError).
    UnsupportedModelError
        The model uses a MuJoCo feature the engine does not support, the source is a binary USD file, or the
        USDA stage uses a feature that is not read (also a NotImplementedError). The message says what to
        use instead.
    """

    def __init__(self, source: Source, nenv: int = 1, device: str = "cpu", dtype: DTypeLike = np.float32, *,
                 options: Sequence[Any] = ()) -> None:
        from neuron_sim.errors import InvalidArgumentError, InvalidTypeError

        options = _options_tuple(options)
        code = device_code(device)
        dtype = _real_dtype(dtype)
        if code in ('sim', 'trn') and dtype != np.dtype(np.float32):
            raise InvalidTypeError(f'device "{device_label(code)}" requires float32')
        if isinstance(nenv, (bool, np.bool_)) or not isinstance(nenv, Integral):
            raise InvalidTypeError("nenv must be a nonnegative integer")
        if nenv < 0:
            raise InvalidArgumentError("nenv must be a nonnegative integer")
        self._device = code
        self._model, self._mj_model = _load(source, options, dtype)
        if code in ('sim', 'trn'):
            # A model whose contact slots do not fit one partition gets the automatic contact cap.
            self._model = layout_contact.with_automatic_cap(self._model)
        timestep = float(self._model.opt.timestep)
        if not math.isfinite(timestep) or timestep <= 0:
            raise InvalidArgumentError(f"<option timestep> must be a positive finite number of seconds, got "
                                       f"{timestep!r}")
        # The step runs in the Sim dtype: a time step that is 0 or infinite there would freeze or blow up
        # every environment, so it is refused here too.
        with np.errstate(over="ignore", under="ignore"):
            narrowed = float(np.dtype(dtype).type(timestep))
        if not math.isfinite(narrowed) or narrowed <= 0:
            raise InvalidArgumentError(f"<option timestep> {timestep!r} is {narrowed!r} in {np.dtype(dtype).name}; "
                                       f"it must be a positive finite number of seconds in the Sim dtype")
        self._data = loader.make_data(self._model, int(nenv), dtype)
        self._fields = frozenset(layout.table(self._model))
        self._recorder = Recorder()
        self._adapter = None
        self._solvers = {}
        self._step_hooks = []            # frame owners outside a topic handle (step_cable.enable): before_step
        self._terms = ()
        self._qualified = {}
        self._entity_specs = {}
        self._handles = {}
        self._reset_counts = np.zeros(int(nenv), np.uint32)
        self._keyframes = {}             # entity name -> start poses kept by Scene.add_robot (Entity.keyframe)
        self._last_run = None            # the launcher's record of the last step or forward (see last_run)
        self.reset()
        launcher.set_recorder(self._recorder)
        if options:
            self.attach(*options)

    @classmethod
    def _buffers(cls, recorder):
        """Private physical-buffer view for kernel buffers that have no logical Data field."""
        from neuron_sim.runtime import device as _device

        view = cls.__new__(cls)
        view._data, view._adapter, view._recorder = None, _device, recorder
        return view

    # ----------------------------------------------------------------------------------------- description

    @property
    def nenv(self) -> int:
        """Number of environments in the batch."""
        return int(self._data.nenv)

    @property
    def device(self) -> str:
        """Public name of the device: ``"cpu"``, ``"simulator"`` or ``"trainium"``."""
        return device_label(self._device)

    @property
    def dtype(self) -> np.dtype:
        """Floating-point dtype of the state: float32 or float64."""
        return np.dtype(self._data.dtype)

    @property
    def timestep(self) -> float:
        """Simulation time step in seconds (``<option timestep>`` of the model)."""
        return float(self._model.opt.timestep)

    @property
    def mjmodel(self) -> loader.mujoco.MjModel | None:
        """The ``mujoco.MjModel`` this Sim was built from, or ``None``.

        It is ``None`` when the Sim was built from an engine ``Model`` or from a model that an option built,
        except for a Sim built by a Scene, which keeps the model the scene compiled. Attached Options may
        change the engine model (contact ``Options(nonconvex=...)`` adds collision pieces); this stays the
        model as it was loaded.
        """
        return self._mj_model

    def fields(self) -> tuple[str, ...]:
        """Return the names :meth:`read` accepts, sorted.

        Returns
        -------
        tuple of str
            Every batch field of the model and of the attached topics.
        """
        return tuple(sorted(self._fields | self._topic_fields()))

    def _topic_fields(self) -> frozenset[str]:
        """The stored names of the declared state of attached topics (their reset table)."""
        if self._adapter:
            return frozenset(self._data.spare.get('reset', {}))
        return frozenset(self.__dict__.get('_step_initial', {}))

    def writable_fields(self) -> tuple[str, ...]:
        """Return the names :meth:`write` accepts, sorted.

        Returns
        -------
        tuple of str
            ``act``, ``ctrl``, ``mocap_pos``, ``mocap_quat``, ``qfrc_applied``, ``qpos``, ``qvel``,
            ``time`` and ``xfrc_applied``, plus on trainium the inputs that attached topics declare.
        """
        names = set(_WRITABLE)
        if self._adapter:
            names.update(self._data.spare.get('external', ()))
        return tuple(sorted(names))

    def names(self, kind: str) -> tuple[str, ...]:
        """Return the names of one kind of model element in id order (``""`` for an unnamed element).

        Parameters
        ----------
        kind : str
            ``"body"``, ``"joint"``, ``"geom"``, ``"site"``, ``"camera"``, ``"light"``, ``"actuator"``,
            ``"sensor"``, ``"tendon"``, ``"mesh"``, ``"equality"`` or ``"key"``.

        Returns
        -------
        tuple of str
            One name per element; position ``i`` is the name of element id ``i``.

        Raises
        ------
        InvalidArgumentError
            Unknown kind (also a ValueError).
        """
        return model_names(self._model, kind)

    # ---------------------------------------------------------------------------------------------- handles

    def entity(self, name: str) -> Entity | DeformableEntity:
        """Return an entity handle: a robot or object added to a scene, a deformable body or a named top-level body.

        Parameters
        ----------
        name : str
            One of :meth:`entities`.

        Returns
        -------
        Entity or DeformableEntity
            The same handle object on every call: the DeformableEntity for a body added with
            ``Scene.add_deformable``, an Entity for everything else.

        Raises
        ------
        InvalidTypeError
            ``name`` is not a string (also a TypeError).
        UnknownNameError
            No entity has that name; the message lists the names (also a KeyError).
        StateError
            The name is a deformable body and the Sim keeps no handle for it (not made by ``Scene.build``,
            ``Sim.fork`` or ``ns.load``); also a ValueError.
        """
        from neuron_sim.entity import lookup

        return lookup(self, name)

    def entities(self) -> tuple[str, ...]:
        """Return the names :meth:`entity` accepts.

        Returns
        -------
        tuple of str
            For a Sim built by a Scene, the entities in the order they were added; otherwise the named
            bodies whose parent is the world body, in body order.
        """
        if self._entity_specs:
            return tuple(self._entity_specs)
        names = self.names("body")
        parents = np.asarray(self._model.body_parentid).reshape(-1)
        return tuple(names[body] for body in range(1, len(names)) if parents[body] == 0 and names[body])

    def camera(self, name: str) -> Camera:
        """Return the handle of a camera of the model.

        Parameters
        ----------
        name : str
            One of :meth:`cameras`.

        Returns
        -------
        Camera
            The same handle object on every call.

        Raises
        ------
        InvalidTypeError
            ``name`` is not a string (also a TypeError).
        UnknownNameError
            No camera has that name; the message lists the cameras (also a KeyError).
        """
        from neuron_sim.camera import lookup

        return lookup(self, name)

    def cameras(self) -> tuple[str, ...]:
        """Return the camera names of the model in id order (``""`` for an unnamed camera).

        Returns
        -------
        tuple of str
            One name per camera.
        """
        return self.names("camera")

    def sensor(self, name: str | int, env_ids: EnvIds = None) -> np.ndarray:
        """Return the readings of one model sensor.

        The values are those the last step or forward wrote into ``sensordata``. With a sensors-topic schedule
        (``ns.sensors.Options`` interval or delay), each step copies the delivered (held, delayed) readings back
        into ``sensordata``, so this returns the delayed readings; ``sim.solver("sensors").read`` gives the
        schedule state (``sensor_clock``, ``sensor_held``, ...).

        Parameters
        ----------
        name : str or int
            The sensor's model name; in a scene also its short name without the entity prefix (``"gyro"``
            for ``"drone/gyro"``) when only one sensor ends with it; or the sensor id.
        env_ids : sequence of int, optional
            Environments to read, in the order given; default all.

        Returns
        -------
        numpy.ndarray
            A new ``(n, dim)`` array of the Sim dtype: the sensor's slice of ``sensordata`` (``dim`` is 3 for
            a gyro, 1 for a touch sensor, ...).

        Raises
        ------
        UnknownNameError
            No sensor has that name, or the short name is ambiguous (also a KeyError).
        OutOfRangeError
            The sensor id or an environment id is out of range (also an IndexError).
        InvalidTypeError
            ``name`` is not a string or an integer, or ``env_ids`` is not a sequence of integers (also a
            TypeError).

        Examples
        --------
        >>> sim.sensor("gyro").shape                     # (nenv, 3)
        (16, 3)
        """
        model = self._model
        index = element_id(model, "sensor", name)
        start = int(np.asarray(model.sensor_adr).reshape(-1)[index])
        size = int(np.asarray(model.sensor_dim).reshape(-1)[index])
        values = self.read("sensordata", env_ids=env_ids)["sensordata"]
        return np.array(values[:, start:start + size], dtype=self.dtype)

    def joint(self, name: str | int) -> JointInfo:
        """Describe one joint of the whole model.

        Parameters
        ----------
        name : str or int
            The joint's model name; in a scene also its short name without the entity prefix when only one
            joint ends with it; or the joint id.

        Returns
        -------
        JointInfo
            ``name`` (the full model name; ``"joint<id>"`` when unnamed), ``type``, ``qpos`` (the columns of
            ``qpos``), ``qvel`` (the columns of ``qvel``), ``range``; ``dofs`` equals ``qvel`` here (model
            dof ids), where ``Entity.joint`` gives entity-local dof indices.

        Raises
        ------
        UnknownNameError
            No joint has that name, or the short name is ambiguous (also a KeyError).
        OutOfRangeError
            The joint id is out of range (also an IndexError).
        InvalidTypeError
            ``name`` is not a string or an integer (also a TypeError).

        Examples
        --------
        >>> info = sim.joint("arm/elbow")
        >>> sim.read("qpos")["qpos"][:, info.qpos]       # (nenv, 1)
        """
        from neuron_sim.entity import _JOINT_DOFS, _JOINT_QPOS, _JOINT_TYPE_NAMES, JointInfo
        from neuron_sim.types import JointType

        model = self._model
        index = element_id(model, "joint", name)
        kind = JointType(int(np.asarray(model.jnt_type).reshape(-1)[index]))
        start = int(np.asarray(model.jnt_qposadr).reshape(-1)[index])
        first = int(np.asarray(model.jnt_dofadr).reshape(-1)[index])
        qvel = tuple(range(first, first + _JOINT_DOFS[kind]))
        limited = bool(np.asarray(model.jnt_limited).reshape(-1)[index]) and kind != JointType.FREE
        bounds = np.asarray(model.jnt_range).reshape(-1, 2)[index]
        return JointInfo(name=self.names("joint")[index] or f"joint{index}", type=_JOINT_TYPE_NAMES[kind],
                         qpos=tuple(range(start, start + _JOINT_QPOS[kind])), dofs=qvel,
                         range=(float(bounds[0]), float(bounds[1])) if limited else None, qvel=qvel)

    # ------------------------------------------------------------------------------------------------ state

    def save(self, path: str | PathLike[str], *, labels: Sequence[int] | np.ndarray | None = None) -> None:
        """Write the state of every environment to a file.

        The file holds the integration state of the rigid model and the declared state of every attached
        topic, with a digest of the model and Options; it does not hold the model itself.

        Parameters
        ----------
        path : str or path-like
            The file to write.
        labels : sequence of int, optional
            Stable identities to label the rows with, one unique nonnegative integer per environment;
            :meth:`restore` maps rows by them. Every row is saved; these are not row indices.

        Raises
        ------
        StateError
            The state cannot be saved (also a ValueError).
        """
        from neuron_sim.state import save

        save(self, path, labels=labels)

    def restore(self, path: str | PathLike[str], *, labels: Sequence[int] | np.ndarray | None = None,
                selected: ArrayLike | None = None, remap: bool = False) -> None:
        """Load the state written by :meth:`save` into this Sim.

        The Sim must have the same model and the same attached Options as the one that saved the file.
        Restored rows run ``forward``, so their kinematic fields are up to date. The reset counts that reset
        policies see are not in the file; this Sim keeps its own (see :meth:`reset`).

        Parameters
        ----------
        path : str or path-like
            A file written by :meth:`save` or ``State.save``.
        labels : sequence of int, optional
            The identity of each row of this Sim, one per environment, matched against the labels given at
            save time. These are not row indices; ``selected`` chooses the rows.
        selected : array of bool, optional
            A ``(nenv,)`` mask of the rows to restore; the others are left as they are.
        remap : bool, optional
            ``remap=True`` restores a file saved from a model whose bodies, joints, actuators and other named
            elements were re-ordered; every element must still exist with the same name and the same
            connections; topic state cannot be remapped. Only the layout is compared, not physics
            parameters. The file must have been written by this version. With an unchanged model it makes
            no difference. Default False.

        Raises
        ------
        StateError
            The file does not match this Sim; with ``remap``, the element names or connections differ or
            topic state is present (also a ValueError).
        InvalidTypeError
            ``remap`` is not a bool (also a TypeError).
        FileNotFoundError
            The file does not exist.
        """
        from neuron_sim.state import restore

        restore(self, path, labels=labels, selected=selected, remap=remap)

    def get_state(self) -> State:
        """Return an in-memory snapshot of every environment.

        Returns
        -------
        State
            The same content as a :meth:`save` file; pass it to :meth:`set_state` later.
        """
        from neuron_sim.state import get_state

        return get_state(self)

    def set_state(self, state: State, *, labels: Sequence[int] | np.ndarray | None = None,
                  selected: ArrayLike | None = None, remap: bool = False) -> None:
        """Restore a snapshot taken with :meth:`get_state`.

        Parameters
        ----------
        state : State
            A snapshot of a Sim with the same model and the same attached Options.
        labels : sequence of int, optional
            As in :meth:`restore`.
        selected : array of bool, optional
            As in :meth:`restore`.
        remap : bool, optional
            ``remap=True`` restores a snapshot taken from a model whose bodies, joints, actuators and other
            named elements were re-ordered; every element must still exist with the same name and the same
            connections; topic state cannot be remapped. As in :meth:`restore`. Default False.

        Raises
        ------
        InvalidTypeError
            ``state`` is not a State, or ``remap`` is not a bool (also a TypeError).
        StateError
            The snapshot does not match this Sim (also a ValueError).
        """
        from neuron_sim.state import set_state

        set_state(self, state, labels=labels, selected=selected, remap=remap)

    def fork(self, path: str | PathLike[str], *, labels: Sequence[int] | np.ndarray | None = None) -> Sim:
        """Return a new Sim with this Sim's setup and the state saved in a file.

        The new Sim has the same model, device, dtype, number of environments and attached Options as this
        one, and the state of ``path``. It owns all of its state: stepping, writing, resetting or attaching
        to one never changes the other. This Sim is not changed. ``ns.load(path, like=sim)`` does the same.
        The reset counts that reset policies see are not in the file; the new Sim starts from this Sim's
        counts (see :meth:`reset`).

        Parameters
        ----------
        path : str or path-like
            A file written by :meth:`save` or ``State.save`` from a Sim with the same model, dtype, attached
            Options and number of environments.
        labels : sequence of int, optional
            The identity of each row of the new Sim, as in :meth:`restore`.

        Returns
        -------
        Sim
            The new Sim. Its kinematic fields are up to date, as after :meth:`restore`. Topic handles
            (:meth:`solver`) are its own; entity and camera handles are made again on first use, and a
            deformable body's handle (``Scene.add_deformable``) is a new DeformableEntity bound to the new
            Sim.

        Raises
        ------
        StateError
            The file does not match this Sim, is damaged, or ``labels`` does not fit (also a ValueError).
        FileNotFoundError
            The file does not exist.

        Examples
        --------
        >>> sim.save("checkpoint.bin")
        >>> branch = sim.fork("checkpoint.bin")
        >>> branch.step(100)                      # sim is unchanged
        """
        from neuron_sim.io.checkpoint import checkpoint_branch_ownership
        from neuron_sim.state import _is_package_error, _state_error

        try:
            branch = checkpoint_branch_ownership.restore_branch(self, path, env_ids=labels)
        except ValueError as error:
            if _is_package_error(error):
                raise
            raise _state_error(error, restoring=True) from error
        branch._solvers = {topic: _rebound(solver, self, branch) for topic, solver in self._solvers.items()}
        branch._step_hooks = [_detached(owner, self, branch) for owner in self.__dict__.get("_step_hooks", ())]
        from neuron_sim.entity import _deformable_on, _is_deformable

        # Rigid entity and camera handles are made again on first use; a deformable body has no record to
        # make one from, so its handle is copied and bound to the branch.
        branch._handles = {key: _deformable_on(handle, branch) for key, handle in self._handles.items()
                           if key[0] == "entity" and _is_deformable(handle)}
        branch._entity_specs = dict(self._entity_specs)
        branch._qualified = dict(self._qualified)
        if "_step_initial" in self.__dict__:
            branch._step_initial = {name: value.copy() if isinstance(value, np.ndarray) else value
                                    for name, value in self._step_initial.items()}
        branch._reset_counts = self._counts().copy()
        branch._keyframes = dict(self.__dict__.get("_keyframes", {}))
        branch._restored_hooks(None)
        return branch

    # ------------------------------------------------------------------------------------------ read, write

    def _env_ids(self, env_ids, *, explain=False):
        if env_ids is None:
            return np.arange(self._data.nenv)
        ids = np.asarray(env_ids)
        if ids.ndim != 1 or (ids.size and ids.dtype.kind not in "iu"):
            from neuron_sim.errors import InvalidTypeError

            raise InvalidTypeError("env_ids must be a one-dimensional integer sequence")
        if np.any(ids < 0) or np.any(ids >= self._data.nenv):
            from neuron_sim.errors import OutOfRangeError

            more = f"; nenv is {self._data.nenv}" if explain else ""
            raise OutOfRangeError(f"env_ids out of range{more}")
        return ids.astype(np.intp)

    def _values(self, env_ids, fields, *, explain=False):
        values = {}
        for name, value in fields.items():
            extra = self._adapter and name in self._data.spare.get('external', ())
            if name not in _WRITABLE and not extra:
                from neuron_sim.errors import FieldError

                more = f"; writable fields: {', '.join(self.writable_fields())}" if explain else ""
                raise FieldError(f"field {name!r} is not writable{more}")
            dtype = self._data.fields[name][1] if extra else self._data.dtype
            if not isinstance(value, np.ndarray) or value.dtype != dtype:
                from neuron_sim.errors import InvalidTypeError

                more = ""
                if explain:
                    what = type(value).__name__ if not isinstance(value, np.ndarray) else f"dtype {value.dtype}"
                    more = (f"; got {what}. Convert it with "
                            f"np.asarray(value, dtype=np.{np.dtype(dtype).name})")
                raise InvalidTypeError(f"{name} must be a NumPy array with dtype {dtype}{more}")
            tail = self._data.fields[name][0] if self._adapter else getattr(self._data, name).shape[1:]
            shape = (len(env_ids), *tail)
            if value.shape != shape:
                from neuron_sim.errors import ShapeError

                raise ShapeError(f"{name} must have shape {shape}, got {value.shape}")
            values[name] = value.copy()
        return values

    def read(self, *fields: str, env_ids: EnvIds = None) -> dict[str, np.ndarray]:
        """Return copies of batch fields for the selected environments.

        Parameters
        ----------
        *fields : str
            Field names (see :meth:`fields`): state ``qpos``, ``qvel``, ``act``, ``ctrl``, ``time``, ...;
            kinematics ``xpos``, ``xquat``, ``xmat``, ``cam_xpos``, ...; forces ``actuator_force``,
            ``qfrc_actuator``, ...; and the fields of attached topics. A name given twice is read once.
        env_ids : sequence of int, optional
            Environments to read, in the order given; default all.

        Returns
        -------
        dict of str to numpy.ndarray
            One array per field with the environment axis first, ``(len(env_ids), ...)``. Real fields have
            the Sim dtype. The arrays are copies: changing them does not change the simulation.

        Raises
        ------
        FieldError
            Unknown field; the message suggests close names and lists every field (also a ValueError).
        InvalidTypeError, OutOfRangeError
            A field name that is not a string, such as a list of names (an InvalidTypeError), or bad
            ``env_ids`` (also a TypeError or an IndexError).

        Notes
        -----
        Kinematic fields (``xpos``, ``cam_xpos``, ``cvel``, ...) are those of the last :meth:`forward`, or of
        the start of the last :meth:`step`: a step computes kinematics, then integrates. Call
        :meth:`forward` to bring them up to date with ``qpos`` and ``qvel``. On trainium every read copies
        the rows from the device to the host. On a model whose meshes contact ``Options(nonconvex=...)``
        split into convex pieces, ``contact_geom`` and ``raster_geomid`` hold MJCF geom ids: every piece is
        reported as the geom it was split from.
        """
        if self._data is None:
            tensor, = fields
            return self._adapter._transfer_tensor(self._recorder, tensor=tensor)
        return self._read(*fields, env_ids=env_ids, source_ids=True)

    def _read(self, *fields: str, env_ids: EnvIds = None, source_ids: bool = False) -> dict[str, np.ndarray]:
        """:meth:`read` as the step stores the fields; ``source_ids=True`` gives the user-facing ids.

        Without ``source_ids``, ``contact_geom`` and ``raster_geomid`` keep the model (piece) geom ids of a model
        with decomposed meshes, as model tables and the stored state need them. Internal callers that copy or
        restore state, and the topic terms and queries (``attach.call``), read through this.
        """
        for name in fields:
            if not isinstance(name, str):
                from neuron_sim.errors import InvalidTypeError

                raise InvalidTypeError(f"field names are strings, got {type(name).__name__} {name!r}; give "
                                       f"each name as its own argument: sim.read(*names)")
        ids = self._env_ids(env_ids, explain=True)
        fields = tuple(dict.fromkeys(fields))
        topic_fields = self._topic_fields()
        for name in fields:
            if name not in self._fields and name not in topic_fields:
                from neuron_sim.errors import FieldError, unknown

                raise FieldError(unknown("field", name, self.fields()))
        if self._adapter:
            values = {name: self._adapter.read(self._data, name, ids, self._recorder) for name in fields}
        else:
            values = {name: getattr(self._data, name)[ids].copy() for name in fields}
        if source_ids and 'geom_source' in self._model.arrays:
            # Decomposed meshes: the step stores piece ids; contacts and the published camera segmentation are
            # reported on the MJCF (source) geoms.
            from neuron_sim.contact.wiring.nonconvex_mesh import source_geoms

            for name in _SOURCE_ID_FIELDS:
                if name in values:
                    values[name] = source_geoms(self._model, values[name])
        return values

    def write(self, env_ids: EnvIds = None, **fields: np.ndarray) -> None:
        """Overwrite batch fields of the selected environments.

        Every value is checked before anything is stored, so a bad value changes nothing.

        Parameters
        ----------
        env_ids : sequence of int, optional
            Environments to write, in the order of the value rows; default all.
        **fields : numpy.ndarray
            Field name to new rows. Writable fields are ``qpos``, ``qvel``, ``act``, ``ctrl``,
            ``qfrc_applied``, ``xfrc_applied``, ``mocap_pos``, ``mocap_quat`` and ``time`` (see
            :meth:`writable_fields`). Each value must be a NumPy array with the Sim dtype and the shape
            ``(len(env_ids), ...)`` of the field; it is copied.

        Raises
        ------
        FieldError
            The field is not writable; the message lists the writable fields (also a ValueError).
        InvalidTypeError
            The value is not a NumPy array of the Sim dtype (also a TypeError).
        ShapeError
            The value has the wrong shape (also a ValueError).
        OutOfRangeError
            An environment id is out of range (also an IndexError).
        InvalidArgumentError
            On device ``"trainium"``, a written sleep edge or attachment id is out of range for a live slot
            (also a ValueError).

        Notes
        -----
        Kinematic fields are not recomputed by a write; call :meth:`forward` before reading them.
        """
        if self._data is None:
            return self._adapter._transfer_tensor(self._recorder, **fields)
        ids = self._env_ids(env_ids, explain=True)
        values = self._values(ids, fields, explain=True)
        if self._adapter:
            from neuron_sim.solver.sleep import step_sleep

            step_sleep.check_written(self, ids, values)
        for name, value in values.items():
            self._store(name, ids, value)

    def _store(self, name, ids, value):
        if self._adapter:
            self._adapter.write(self._data, name, ids, value, self._recorder)
            return
        target = getattr(self._data, name)
        if not target.flags.writeable:
            # A large field that loader.make_data left as a read-only broadcast of its start value. Writing
            # that same value changes nothing; anything else gets the field its own array first.
            if _same_constant(target, value):
                return
            self._data = self._data.replace(**{name: np.array(target)})
            target = getattr(self._data, name)
        target[ids] = value

    def _extension_specs(self):
        """``{field: spec}`` of the state of every declared step extension, in declaration order."""
        from neuron_sim.runtime.plan import StepExtension, declarations

        return {spec.name: spec for item in declarations(self._model) if isinstance(item, StepExtension)
                for spec in item.state}

    def _input_names(self):
        """The batch fields of the render chain inputs (``raster_uv``, ``geom_matid``, term render state)."""
        from neuron_sim.runtime.step_extension import input_specs

        return [spec.name for spec in input_specs(self._model)]

    def clone(self, src_ids: Sequence[int] | np.ndarray, dst_ids: Sequence[int] | np.ndarray) -> None:
        """Copy whole environments onto others: row ``dst_ids[i]`` becomes an exact copy of row ``src_ids[i]``.

        Every batch field is copied, and so is the declared state of every attached topic, the inputs of the
        render topic included (``raster_uv``, ``geom_matid`` and the render state of its terms: exposure,
        temporal history, ...), so the destination's next frames are those of the source. All source rows
        are read before any destination row is written. A row may be both a source and a destination only
        when it is copied onto itself. Rows that are not destinations do not change.

        Parameters
        ----------
        src_ids : sequence of int
            The environments to copy from. One may appear several times, to copy it onto several rows.
        dst_ids : sequence of int
            The environments to copy onto, one per entry of ``src_ids``, each at most once.

        Raises
        ------
        ShapeError
            ``src_ids`` and ``dst_ids`` have different lengths (also a ValueError).
        InvalidArgumentError
            A destination is given twice, or a row is a source of another row and also a destination of a
            different one (also a ValueError).
        InvalidTypeError, OutOfRangeError
            Bad environment ids (also a TypeError or an IndexError).

        Notes
        -----
        Kinematic fields (``xpos``, ``cvel``, ...) are copied as they are stored; call :meth:`forward`, or
        step, if they must match the copied ``qpos`` and ``qvel``. The reset values of the destination rows
        are not copied, so ``reset(dst_ids)`` returns them to their own start, and the reset counts that a
        reset policy sees stay those of the destination rows. The environment identity that topics keep with
        their state (cloth and FEM ``env_id``, the randomize record's ``env_ids``) is not copied either: each
        row keeps its own, since the topics refuse two rows with the same identity. The randomize record's
        draws, episodes and installed tables are copied, so the destination row steps with the source row's
        values until its next reset draws its own. Per-row values a topic keeps on the host move with their
        rows as well (each topic handle's ``cloned``): a free cable's controls, its last committed snapshot and
        its target, so the destination's later frames are bound with the source's settings. The path traced
        frame and temporal history rows of render ``Options.pathtrace`` are copied too; path tracing draws its
        noise per row, so the destination's later path traced frames match the source's up to that noise.

        Examples
        --------
        >>> sim.clone([0, 0, 0], [1, 2, 3])       # rows 1, 2 and 3 become copies of row 0
        """
        from neuron_sim.errors import InvalidArgumentError, ShapeError

        src = self._env_ids(src_ids, explain=True)
        dst = self._env_ids(dst_ids, explain=True)
        if len(src) != len(dst):
            raise ShapeError(f"src_ids and dst_ids must have the same length; got {len(src)} and {len(dst)}")
        if np.unique(dst).size != dst.size:
            raise InvalidArgumentError("dst_ids must name each environment at most once")
        crossed = np.isin(dst, src) & (dst != src)
        if crossed.any():
            row = int(dst[np.argmax(crossed)])
            raise InvalidArgumentError(f"environment {row} is both copied from and overwritten by another row; "
                                       "a row may be a source and a destination only when copied onto itself. "
                                       "Split the copy into two calls")
        if not src.size:
            return
        from neuron_sim.io.checkpoint.checkpoint_step_extension import identity_fields

        # The environment identity of a row's topic state (cloth and FEM env_id, randomize env_ids) stays the
        # destination's own:
        # two rows with one identity would be refused by the next topic step.
        identities = frozenset(identity_fields(self))
        extensions = [name for name in dict.fromkeys((*self._extension_specs(), *self._input_names()))
                      if name not in self._fields and name not in identities]
        previous = self._data
        if self._adapter:
            # Resident batch: read every source row first, then write; values move as stored (a uint64
            # field is a pair of uint32 words), with no conversion.
            stored = self._data.fields
            names = [*(name for name in sorted(self._fields) if name in stored),
                     *(name for name in extensions if name in stored)]
            values = {name: self._adapter.read(self._data, name, src, self._recorder) for name in names}
            for name, value in values.items():
                self._store(name, dst, value)
        else:
            from neuron_sim.io.state.state_branch.reference import state_branch

            present = vars(self._data)
            fields = [name for name in sorted(self._fields) if isinstance(present.get(name), np.ndarray)]
            history = [name for name in extensions if isinstance(present.get(name), np.ndarray)]
            self._data = state_branch(self._data, src, dst, fields, history_fields=history, history="copy")
        # Per-row values a topic keeps on the host (cable controls, its last snapshot) follow their rows too.
        moved = src != dst
        if moved.any():
            for solver in (*self._solvers.values(), *self.__dict__.get("_step_hooks", ())):
                hook = getattr(solver, "cloned", None)
                if hook is not None:
                    hook(src[moved].copy(), dst[moved].copy(), previous)

    def _counts(self):
        """The ``(nenv,)`` uint32 number of resets of each row so far, the constructor's included."""
        counts = self.__dict__.get("_reset_counts")
        if not isinstance(counts, np.ndarray) or counts.shape != (self._data.nenv,):
            counts = np.zeros(self._data.nenv, np.uint32)
        return counts

    def _count_reset(self, ids):
        """Add one to the reset count of rows ``ids``; a new array, so shallow copies keep their own counts."""
        counts = self._counts().copy()
        counts[ids] += np.uint32(1)
        self._reset_counts = counts

    def _set_initial(self, name: str, ids: np.ndarray, value: np.ndarray) -> None:
        """Make ``value`` the reset value of the declared extension field ``name`` for rows ``ids``.

        ``name`` is the batch field (``attach.field`` gives it for a topic's own name). ``value`` holds one
        row per entry of ``ids`` (or broadcasts to that) and is cast to the field dtype; a ``uint64`` field
        is given as ``uint64``. Later resets of those rows restore it; other rows keep their reset values.
        The stored reset table is replaced, not changed in place, so copies of this Sim are not affected.

        Raises
        ------
        FieldError
            ``name`` is not a declared extension field of this Sim (also a ValueError).
        ShapeError
            ``value`` does not broadcast to ``(len(ids), ...)`` of the field (also a ValueError).
        InvalidTypeError
            ``value`` is not numeric (also a TypeError).
        """
        from neuron_sim.errors import FieldError, InvalidTypeError, ShapeError, unknown

        ids = self._env_ids(ids, explain=True)
        nenv = self._data.nenv
        if self._adapter:
            table = self._data.spare.get("reset", {})
        else:
            table = self.__dict__.get("_step_initial", {})
        if name not in table:
            raise FieldError(unknown("declared extension field", name, sorted(table)))
        if self._adapter:
            tail, dtype = self._data.fields[name]
        else:
            stored = getattr(self._data, name)
            tail, dtype = stored.shape[1:], stored.dtype
        rows = np.asarray(value)
        if rows.dtype.kind not in "biuf":
            raise InvalidTypeError(f"the reset value of {name} must be numeric; got dtype {rows.dtype}")
        spec = self._extension_specs().get(name)
        if self._adapter and spec is not None and spec.kind == "uint64":
            # Stored as two uint32 words per value (attach.write_state does the same).
            rows = np.ascontiguousarray(rows.astype(np.uint64))[..., None].view(np.uint32)
        try:
            rows = np.broadcast_to(rows.astype(dtype, copy=False), (len(ids), *tail))
        except ValueError:
            raise ShapeError(f"the reset value of {name} must have shape {(len(ids), *tail)}; "
                             f"got {np.shape(value)}") from None
        current = np.array(np.broadcast_to(table[name], (nenv, *tail)), dtype=dtype)
        current[ids] = rows
        if self._adapter:
            self._data.spare["reset"] = {**table, name: current}
        else:
            self._step_initial = {**table, name: current}

    def _with_row_keys(self, fresh, ids):
        """Host Data ``fresh`` (one row per entry of ``ids``) with the reset value of the constraint row keys.

        No step stage writes ``efc_type`` and ``efc_id``, so every path that builds rows from a blank batch
        (reset, restore, ``set_state``, fork, ``ns.load``, warmup) takes them from here: the noncontact
        prefix of the model's constraint layout, then the full keys a topic put in the reset table (the cone
        step's; on the host the step's initial table, on device "trainium" the device reset table). ``ids``
        are the Sim rows the blank rows become. A Sim that does not store the keys gets ``fresh`` back.
        """
        if 'efc_type' not in self._fields:
            return fresh
        ids = np.asarray(ids, dtype=np.int64).reshape(-1)
        constraints = make_constraint_layout(self._model)
        fixed = constraints.ne + constraints.nf + constraints.nl
        if self._adapter:
            table = self._data.spare.get('reset', {})
        else:
            table = self.__dict__.get('_step_initial', {})
        if not fixed and 'efc_type' not in table and 'efc_id' not in table:
            return fresh
        keys = {}
        for name in ('efc_type', 'efc_id'):
            # make_data may store a large field as a read-only broadcast: the keys get their own array.
            values = np.array(getattr(fresh, name))
            values[:, :fixed] = getattr(constraints, name)[:fixed]
            if name in table:
                value = table[name]
                values[:] = value[ids] if isinstance(value, np.ndarray) and value.ndim == values.ndim else value
            keys[name] = values
        return fresh.replace(**keys)

    def reset(self, env_ids: EnvIds = None, *, qpos: np.ndarray | None = None, qvel: np.ndarray | None = None,
              keyframe: int | None = None, policy: ResetPolicy | None = None) -> None:
        """Put the selected environments back in the initial state of the model.

        Parameters
        ----------
        env_ids : sequence of int, optional
            Environments to reset; default all.
        qpos, qvel : numpy.ndarray, optional
            Start positions ``(len(env_ids), nq)`` and velocities ``(len(env_ids), nv)`` instead of the
            model's ``qpos0`` and zeros; same rules as :meth:`write`.
        keyframe : int, optional
            Index of a model keyframe to start from.
        policy : callable, optional
            A reset policy that chooses the start state of each reset row, such as ``ns.reset.JointUniform``.
            It is called as ``policy(sim, env_ids, start, episodes)`` and returns a dict with new values for
            some of ``"qpos"``, ``"qvel"`` and ``"act"``:

            - ``env_ids`` is the ``(k,)`` integer array of the rows being reset, in the order given;
            - ``start`` holds read-only ``(k, nq)``, ``(k, nv)`` and ``(k, na)`` arrays of the Sim dtype under
              ``"qpos"``, ``"qvel"`` and ``"act"``: the start the reset would use without the policy (the
              model start, the keyframe, or the given ``qpos`` and ``qvel``);
            - ``episodes`` is a ``(k,)`` uint32 array: the number of earlier resets of each row, the reset
              made when the Sim was built included, so the first call sees 1.

            Each returned array must have the shape and dtype of the matching ``start`` entry (same rules
            as :meth:`write`).

        Raises
        ------
        InvalidTypeError
            ``keyframe`` is not an integer, ``policy`` is not callable or does not return a dict, or a value
            has the wrong type (also a TypeError).
        OutOfRangeError
            ``keyframe`` or an environment id is out of range (also an IndexError).
        ShapeError
            ``qpos`` or ``qvel``, or a value the policy returns, has the wrong shape (also a ValueError).
        FieldError
            The policy returns a field other than ``qpos``, ``qvel`` and ``act`` (also a ValueError).
        DeviceError
            A policy is given while the batch is not yet on trainium; only the constructor's own reset
            places it there (also a ValueError).
        InvalidArgumentError
            With ``ns.randomize.Options(on_reset=True)``, the new episode of a reset row gives a mass or
            inertia that is not finite or not positive in the Sim dtype (a range that passed the episode
            checked at attach). The message names the rows and episodes; no row of the call is reset, its
            reset count is unchanged and the randomize record keeps its episode (also a ValueError).

        Notes
        -----
        Attached topics restore their own declared state as well, on every device; for the render topic that is
        its inputs too: ``raster_uv``, ``geom_matid`` and the render state of its terms go back to their values
        at attach, so a texture written later must be written again after a reset. With
        ``ns.randomize.Options(on_reset=True)`` attached, the reset rows also draw new random values. Every
        reset adds one to the reset count of each reset row; a row given twice counts once and draws one new
        random episode. :meth:`clone` does not copy these counts, and they are not saved: :meth:`restore` and
        :meth:`set_state` keep this Sim's counts, and :meth:`fork` copies them from the Sim it is called on.
        So a reset policy after a resume sees other episodes than the saved Sim would have (see
        ``ns.reset``). Host values a topic keeps per row start again too: with the render topic, the path
        traced temporal history of the reset rows restarts and the latest path traced frame is marked outdated.
        Kinematic fields are not recomputed; call :meth:`forward` before reading them.

        Examples
        --------
        >>> def tilt(sim, env_ids, start, episodes):
        ...     qpos = start["qpos"].copy()
        ...     qpos[:, 0] = 0.1 * (episodes % 3)
        ...     return {"qpos": qpos}
        >>> sim.reset([0, 1], policy=tilt)
        """
        ids = self._env_ids(env_ids, explain=True)
        if policy is not None:
            if not callable(policy):
                from neuron_sim.errors import InvalidTypeError

                raise InvalidTypeError("policy must be callable as policy(sim, env_ids, start, episodes); "
                                       f"got {type(policy).__name__}")
            if self._device == 'trn' and self._adapter is None:
                from neuron_sim.errors import DeviceError

                raise DeviceError("a reset policy needs the batch on the device; reset again after the Sim "
                                  "is built")
        overrides = self._values(ids, {name: value for name, value in (("qpos", qpos), ("qvel", qvel))
                                      if value is not None}, explain=True)
        if keyframe is not None:
            if isinstance(keyframe, (bool, np.bool_)) or not isinstance(keyframe, Integral):
                from neuron_sim.errors import InvalidTypeError

                raise InvalidTypeError("keyframe must be an integer index")
            if not 0 <= keyframe < self._model.nkey:
                from neuron_sim.errors import OutOfRangeError

                raise OutOfRangeError(f"keyframe out of range; the model has {self._model.nkey} keyframes")
        fresh = self._with_row_keys(loader.make_data(self._model, len(ids), self._data.dtype), ids)
        # Fields above the loader's size threshold are read-only broadcasts; the ones filled below get their
        # own arrays first.
        written = ["qpos", "eq_active"]
        if np.any(np.asarray(self._model.body_mocapid) >= 0):
            written += ["mocap_pos", "mocap_quat"]
        if keyframe is not None:
            written += ["qvel", "act", "ctrl", "time", "mocap_pos", "mocap_quat"]
        lazy = {name: np.array(getattr(fresh, name)) for name in dict.fromkeys(written)
                if not getattr(fresh, name).flags.writeable}
        if lazy:
            fresh = fresh.replace(**lazy)
        fresh.qpos[:] = self._model.qpos0
        fresh.eq_active[:] = self._model.eq_active0
        for body, mocap in enumerate(self._model.body_mocapid):
            if mocap >= 0:
                fresh.mocap_pos[:, mocap] = self._model.body_pos[body]
                fresh.mocap_quat[:, mocap] = self._model.body_quat[body]
        if keyframe is not None:
            for name, key in (("qpos", "key_qpos"), ("qvel", "key_qvel"), ("act", "key_act"),
                              ("ctrl", "key_ctrl"), ("time", "key_time"),
                              ("mocap_pos", "key_mpos"), ("mocap_quat", "key_mquat")):
                getattr(fresh, name)[:] = getattr(self._model, key)[keyframe].reshape(
                    getattr(fresh, name).shape[1:])
        if policy is not None:
            overrides.update(self._policy_values(policy, ids, fresh, overrides))
        if self._device == 'trn' and self._adapter is None:
            from neuron_sim.runtime import device as _device

            self._adapter = _device
            self._data = _device.upload(self._model, fresh)
            self._recorder = self._data.recorder
            for _, shard in self._data.shards or ((0, self._data),):
                for name in shard.initial:
                    if not name.startswith(('raster_', 'ray_')):
                        for index in range(len(shard.tensors[name])):
                            _device._input(shard, name, index, self._recorder)
            self._count_reset(ids)
            self._reset_hooks(ids)
            return
        randomizer = self._solvers.get('randomize')
        if randomizer is not None and getattr(randomizer.options, 'on_reset', False):
            # One new episode per reset row, read before the reset values below put the record back to its
            # attach-time episode. Repeated ids reset a row once.
            _, first = np.unique(ids, return_index=True)
            redraw = ids[np.sort(first)]
            episodes = randomizer._next_episodes(redraw)
            # Drawn and checked before anything is restored, so a draw the dtype cannot hold leaves the
            # whole call undone.
            drawn = randomizer._checked_draw(redraw, episodes, 'sim.reset (randomize on_reset)',
                                             'nothing was reset')
        else:
            redraw = None
        for name in self._fields:
            self._store(name, ids, overrides.get(name, getattr(fresh, name)))
        if self._adapter:
            for name, value in self._data.spare.get('reset', {}).items():
                self._store(name, ids, value[ids])
        else:
            for name, value in getattr(self, '_step_initial', {}).items():
                # _store: a field no kernel has written yet may still be make_data's read-only broadcast.
                self._store(name, ids, value[ids] if isinstance(value, np.ndarray) else value)
        if redraw is not None:
            randomizer._install(redraw, drawn)
        if self._terms:
            self._after_reset(ids)
        self._count_reset(ids)
        self._reset_hooks(ids)

    def _reset_hooks(self, ids):
        """Tell every attached topic, and every frame owner of :attr:`_step_hooks`, that rows ``ids`` were reset
        (each one's ``reset_rows``).

        Per-row values a topic keeps on the host, such as the path traced temporal history of the render topic,
        start again for those rows, as :meth:`clone` runs each handle's ``cloned``. Repeated ids are passed once,
        in the order first given.
        """
        _, first = np.unique(ids, return_index=True)
        rows = ids[np.sort(first)]
        for solver in (*self._solvers.values(), *self.__dict__.get("_step_hooks", ())):
            hook = getattr(solver, "reset_rows", None)
            if hook is not None:
                hook(rows.copy())

    def _before_step_hooks(self):
        """The topic handles with host work before a step (``before_step``) and the frame owners of
        :attr:`_step_hooks`, in the order :meth:`step` calls them."""
        hooks = [solver for solver in self._solvers.values() if hasattr(solver, 'before_step')]
        return hooks + list(self.__dict__.get('_step_hooks', ()))

    def _restored_hooks(self, selected):
        """Tell every attached topic, and every frame owner of :attr:`_step_hooks`, that a restore, ``set_state``,
        fork or load replaced the rows ``selected`` ((nenv,) bool, or None for every row): each one's
        ``restored_rows``. A free cable binds those rows with this Sim's controls at the next step."""
        for solver in (*self._solvers.values(), *self.__dict__.get("_step_hooks", ())):
            hook = getattr(solver, "restored_rows", None)
            if hook is not None:
                hook(None if selected is None else np.asarray(selected, dtype=bool).reshape(-1).copy())

    def _policy_values(self, policy, ids, fresh, overrides):
        """Call a reset policy on the start rows of ``ids`` and return its checked values by field.

        ``start`` is built from ``fresh`` (model start or keyframe) and the ``qpos`` / ``qvel`` overrides,
        as read-only copies; the values the policy returns pass the checks of :meth:`write`.
        """
        from collections.abc import Mapping

        from neuron_sim.errors import FieldError, InvalidTypeError

        start = {}
        for name in _POLICY_FIELDS:
            value = np.array(overrides[name] if name in overrides else getattr(fresh, name), copy=True)
            value.flags.writeable = False
            start[name] = value
        episodes = self._counts()[ids].copy()
        result = policy(self, ids.copy(), start, episodes)
        if not isinstance(result, Mapping):
            raise InvalidTypeError(f"a reset policy returns a dict of arrays by field; got {type(result).__name__}")
        extra = sorted(str(name) for name in result if name not in _POLICY_FIELDS)
        if extra:
            raise FieldError(f"a reset policy returns only {', '.join(_POLICY_FIELDS)}; got {', '.join(extra)}")
        return self._values(ids, dict(result), explain=True)

    def _after_reset(self, ids):
        from neuron_sim.runtime import attach as _attach

        for topic, name, stage, constants in self._terms:
            if stage.mode == 'reset':
                _attach.call(self, topic, name, stage, {**constants, 'env_ids': ids})

    def reset_counts(self, env_ids: EnvIds = None) -> np.ndarray:
        """Return how many times each environment has been reset.

        The reset made when the Sim was built counts, so a new Sim reads 1 everywhere. A reset policy is
        called with ``episodes`` equal to this count for each reset row (the first policy call sees 1). The
        counts are not saved: :meth:`restore` and :meth:`set_state` keep this Sim's counts, :meth:`fork`
        copies them, :meth:`clone` does not copy them (see :meth:`reset`).

        Parameters
        ----------
        env_ids : sequence of int, optional
            Environments to read, in the order given; default all.

        Returns
        -------
        numpy.ndarray
            A new ``(n,)`` uint32 array.

        Raises
        ------
        InvalidTypeError, OutOfRangeError
            Bad ``env_ids`` (also a TypeError or an IndexError).

        Examples
        --------
        >>> sim.reset([1])
        >>> sim.reset_counts()                          # nenv=3
        array([1, 2, 1], dtype=uint32)
        """
        ids = self._env_ids(env_ids, explain=True)
        return np.array(self._counts()[ids], dtype=np.uint32)

    # ---------------------------------------------------------------------------------------- terms, rows

    def configure(self, name: str, /, **constants: Any) -> None:
        """Change the constants of an attached term (``Options(terms=...)``) for the following steps.

        Parameters
        ----------
        name : str
            Operator name of the term.
        **constants
            New values; constants not given keep their current values.

        Raises
        ------
        InvalidTypeError
            ``name`` is not a string (also a TypeError).
        OptionsError
            No operator has that name (the message names close ones), the term is not attached, does not
            take one of the constants, or is given a constant that only
            seeds term state at attach (its topic's ``Solver.TERM_SEEDS``; write that term field with
            ``sim.solver(topic).write`` instead), would change the size of a term field set at attach (its
            topic's ``Solver.check_configure``), or a constant that names the items whose history the term
            carries (its topic's ``Solver.TERM_IDENTITY``; attach again instead), or a value that breaks a rule
            of the term's operator (its topic's ``Solver.CONSTANT_CHECKS``, also run at attach). Also a
            ValueError.
        """
        from neuron_sim.errors import OptionsError

        name = _operator(name).name
        terms = list(self._terms)
        for index, (topic, term, stage, current) in enumerate(terms):
            if term == name:
                unknown = sorted(set(constants) - set(stage.constants))
                if unknown:
                    raise OptionsError(f'{name}: unknown constants {", ".join(unknown)}; '
                                       f'it takes {", ".join(stage.constants) or "none"}')
                seeds = getattr(self._solvers.get(topic), 'TERM_SEEDS', {}).get(name, {})
                seeded = sorted(set(constants) & set(seeds))
                if seeded:
                    raise OptionsError(f'{name}: {", ".join(seeded)} only give the starting value of term state '
                                       f'at attach; write {", ".join(seeds[c] for c in seeded)} with '
                                       f'sim.solver({topic!r}).write(...) instead')
                check = getattr(self._solvers.get(topic), 'check_configure', None)
                if check is not None:
                    check(name, current, constants)
                identity = getattr(self._solvers.get(topic), 'TERM_IDENTITY', {}).get(name, {})
                fixed = sorted(set(constants) & set(identity))
                if fixed:
                    fields = ', '.join(dict.fromkeys(identity[c] for c in fixed))
                    raise OptionsError(f'{name}: {", ".join(fixed)} name the items whose history the term '
                                       f'carries and cannot change after attach; attach again, or clear that '
                                       f'history by writing {fields} with sim.solver({topic!r}).write(...)')
                values = getattr(self._solvers.get(topic), 'check_constants', None)
                if values is not None:
                    values(name, {**current, **constants})
                terms[index] = (topic, term, stage, {**current, **constants})
                self._terms = tuple(terms)
                return
        raise OptionsError(f'{name!r} is not an attached term')

    def query(self, name: str, /, **arguments: Any) -> Any:
        """Compute operator ``name`` (a ``query`` row of its topic) on the current state and return it.

        Parameters come from the state as the row says; keyword arguments give the others. A query does
        not change the simulation.

        Parameters
        ----------
        name : str
            Operator name, for example ``"batch_camera"``.
        **arguments
            Values for the parameters the state does not provide.

        Returns
        -------
        Any
            What the operator returns.

        Raises
        ------
        InvalidTypeError
            ``name`` is not a string (also a TypeError).
        OptionsError
            No operator has that name (the message names close ones), the operator is not a query row of
            its topic, or its topic has no Solver (io, envs, runtime and
            the other packages outside the step); also a ValueError.
        """
        return self._row(name, 'query', arguments)

    def tool(self, name: str, /, **arguments: Any) -> Any:
        """Run operator ``name`` (a ``tool`` row of its topic) on this simulation and return its result.

        Parameters
        ----------
        name : str
            Operator name.
        **arguments
            Values for the parameters the state does not provide.

        Returns
        -------
        Any
            What the operator returns.

        Raises
        ------
        InvalidTypeError
            ``name`` is not a string (also a TypeError).
        OptionsError
            No operator has that name (the message names close ones), the operator is not a tool row of
            its topic, or its topic has no Solver (io, envs, runtime and
            the other packages outside the step); also a ValueError.
        """
        return self._row(name, 'tool', arguments)

    def _row(self, name, mode, arguments):
        from neuron_sim.errors import OptionsError
        from neuron_sim.runtime import attach as _attach

        operator = _operator(name)
        if operator.topic not in _TOPIC_ORDER:
            # Packages such as io, envs or runtime have no Solver, so they have no row table.
            raise OptionsError(f'{operator.name!r} belongs to {operator.topic!r}, which has no step table; '
                               f'sim.{mode} runs {mode} rows of a solver topic. Call it with '
                               f'ns.ops.run({operator.name!r}, ...) or through its public function')
        stage = _attach.table(operator.topic).get(operator.name)
        if stage is None or stage.mode != mode:
            what = 'not in the table' if stage is None else f'a {stage.mode} row'
            raise OptionsError(f'{operator.name!r} is {what} of topic {operator.topic!r}; '
                               f'sim.{mode} runs {mode} rows')
        return _attach.call(self, operator.topic, operator.name, stage, arguments)

    # --------------------------------------------------------------------------------------------- stepping

    def step(self, n: int = 1) -> None:
        """Advance every environment by ``n`` time steps.

        Parameters
        ----------
        n : int, optional
            Number of steps (default 1); 0 does nothing.

        Raises
        ------
        InvalidTypeError
            ``n`` is not an integer (also a TypeError).
        InvalidArgumentError
            ``n`` is negative (also a ValueError).

        Notes
        -----
        Kinematic fields read after a step describe the start of that step; call :meth:`forward` to
        refresh them. On trainium the first step compiles the step program, which takes about a minute for
        a humanoid; :meth:`warmup` (which ``Scene.build`` calls on trainium) does that up front. :meth:`last_run`
        tells how the step ran.

        Every step starts from the state the last one committed, on every device. A free cable (the cable
        topic) binds its next frame from its last commit before a step when ``sim.solver("cable").write`` did not
        bind one since the last step, so ``sim.step(n)`` advances it as ``Scene.step(n)`` does. After
        :meth:`restore`, :meth:`set_state`, :meth:`fork` or ``ns.load`` the first step binds the restored rows with
        this Sim's cable controls, which a saved state does not hold.

        With terms (``Options(terms=...)``) each step runs the ``before`` terms one at a time, then the step,
        then the ``after`` terms, and each term saves its outputs as soon as it returns. Nothing is rolled
        back: when a later term or the step itself raises, the steps already done and the writes of the terms
        that already ran in the failing step stay in place. The error carries a note (``error.__notes__``)
        that names the failing step, whether the physics step of it ran, and the terms that already wrote.
        Stepping again after such an error applies those terms again. To roll back, keep a copy before
        stepping (:meth:`get_state` and :meth:`set_state`, or :meth:`save` and :meth:`restore`).
        """
        if isinstance(n, (bool, np.bool_)) or not isinstance(n, Integral):
            from neuron_sim.errors import InvalidTypeError

            raise InvalidTypeError("n must be a nonnegative integer")
        if n < 0:
            from neuron_sim.errors import InvalidArgumentError

            raise InvalidArgumentError("n must be a nonnegative integer")
        if not n:
            return
        launcher.set_recorder(self._recorder)
        self._recorder.reset()
        before = [term for term in self._terms if term[2].mode == 'before']
        after = [term for term in self._terms if term[2].mode == 'after']
        # A topic handle with host work before a step (the cable binds its next frame from its last commit when
        # no write did) has ``before_step``; ``needs_before_step`` says whether it may do any in this call. So
        # does a frame owner made outside a topic handle (``step_cable.enable``).
        hooks = self._before_step_hooks()
        if not before and not after and not any(solver.needs_before_step for solver in hooks):
            self._run_plan(int(n))
            return
        from neuron_sim.runtime import attach as _attach
        from neuron_sim.runtime import plan as _plan

        # Terms split the call into single steps, so substeps cannot group them; run each step plainly.
        token = _plan.SUBSTEPS.set((1, False))
        try:
            for k in range(int(n)):
                # Each term saves its outputs at once and nothing is rolled back (no device read or copy per
                # step); a failure says, in a note on the error, which terms of the failing step already wrote.
                wrote, stepped = [], False
                try:
                    for solver in hooks:
                        if solver.before_step():
                            wrote.append(f'{solver.topic}:frame bind')
                    for topic, name, stage, constants in before:
                        _attach.call(self, topic, name, stage, constants)
                        if _writes(stage):
                            wrote.append(f'{topic}:{name}')
                    self._run_plan(1)
                    stepped = True
                    for topic, name, stage, constants in after:
                        _attach.call(self, topic, name, stage, constants)
                        if _writes(stage):
                            wrote.append(f'{topic}:{name}')
                except Exception as error:
                    error.add_note(_step_failure_note(k, int(n), wrote, stepped))
                    raise
        finally:
            _plan.SUBSTEPS.reset(token)
        if isinstance(self._last_run, dict):
            # The steps ran one at a time; the record is the last one's, with the whole call's step count.
            self._last_run = {**self._last_run, "nstep": int(n)}

    def forward(self, env_ids: EnvIds = None) -> None:
        """Recompute kinematics, velocities and forces from the current state without advancing time.

        After :meth:`write`, :meth:`reset` or :meth:`step`, call this before reading kinematic fields
        (``xpos``, ``xquat``, ``cam_xpos``, ``cvel``, ...), sensor readings (``sensordata``) or rendering.

        Parameters
        ----------
        env_ids : sequence of int, optional
            Environments to recompute; default all. Only these rows change: every field of every other row
            keeps its stored bytes. A row given twice is recomputed once; an empty selection does nothing.

        Raises
        ------
        InvalidTypeError, OutOfRangeError
            Bad ``env_ids`` (also a TypeError or an IndexError).

        Notes
        -----
        A forward works whatever ``ns.envs_per_partition`` count is in force or the Sim was made with:

        - On the simulator, and on trainium state placed with one environment per partition, the forward
          always runs with one environment per partition; on the simulator the steps that follow still pack
          the environments as the setting in force says.
        - On trainium state placed with more than one environment per partition, the forward copies the
          state through the host: it is read, run forward on one core with one environment per partition,
          and placed again with the Sim's own cores and packing. That costs a few copies of the batch, so
          it is meant for setup (``Scene.build`` and the like), not for every step.

        With ``env_ids`` that leave some rows out, the selected rows run forward as a batch of their own on
        the same device (cpu, simulator or trainium), with the same step program and one environment per
        partition, and their fields are written back into those rows only. The rows carry every batch field
        and the declared state and render inputs of attached topics, so a recomputed row holds what a
        forward of the whole batch gives that row. A NaN or Inf in a row that is left out cannot reach the
        recomputed rows. On trainium the selected rows are read, placed on the device as their own batch,
        run forward, read back and written into their rows: a cost that grows with the number of selected
        rows, not with ``nenv``. If the call raises before the rows are written back, nothing has changed.
        A selection that names every row is a plain forward.

        :meth:`last_run` then describes the forward.

        Examples
        --------
        >>> sim.reset([2, 5])
        >>> sim.forward(env_ids=[2, 5])          # rows 2 and 5 get fresh xpos, sensordata, ...
        """
        if env_ids is not None:
            ids = np.unique(self._env_ids(env_ids, explain=True))
            if not ids.size:
                return
            if ids.size < self._data.nenv:
                self._forward_rows(ids)
                return
        launcher.set_recorder(self._recorder)
        self._recorder.reset()
        if self._device == 'trn' and getattr(self._data, 'envs_per_partition', 1) > 1:
            # Imported on use, like the other io helpers of this module.
            from neuron_sim.io.checkpoint import checkpoint_step_extension

            checkpoint_step_extension.forward_placed(self)
            return
        # A forward never packs: the simulator keeps no packed state, unpacked trainium state keeps one
        # environment per partition and the reference device ignores the setting.
        with launcher.envs_per_partition(1):
            self._run_plan(0)

    def _forward_rows(self, ids: np.ndarray, *, record: bool = True) -> None:
        """:meth:`forward` of the rows ``ids`` only, a unique sorted index array (every row works too).

        The rows are copied into a batch of their own (every batch field, plus the declared state and render
        inputs of attached topics), that batch runs the forward program on a shallow copy of this Sim on the
        same device, and the same fields are written back into rows ``ids``. Nothing of another row is read
        into the forward or written. Values move as stored, so fields the forward does not change keep their
        bytes in the written rows too. A call that raises before the write-back changes no row.

        With ``record`` (the public :meth:`forward`), :meth:`accounting` and :meth:`last_run` describe this
        forward alone, and a call that raises leaves :meth:`last_run` None. Without it (the environment
        wrappers, after their resets), the copies and launches are added to :meth:`accounting` as a
        :meth:`reset` adds its own, and :meth:`last_run` keeps describing the last step. Either way
        ``launcher.last_run()``, the record of the last dispatch of any Sim, describes this forward.
        """
        model, data = self._model, self._data
        previous = self.__dict__.get('_last_run')
        if record:
            self._recorder.reset()
        launcher.set_recorder(self._recorder)
        specs = self._extension_specs()
        topic = list(dict.fromkeys((*specs, *self._input_names())))
        staged = copy(self)
        try:
            if self._adapter:
                from neuron_sim.io.checkpoint.checkpoint_step_extension import _UNPACKED, _resident_batch

                stored = data.fields
                names = [name for name in sorted(self._fields) if name in stored]
                topic = [name for name in topic if name in stored]
                values = {name: self._adapter.read(data, name, ids, self._recorder) for name in (*names, *topic)}
                initial = {}
                for name in topic:
                    value = values[name]
                    if name in specs and specs[name].kind == 'uint64':
                        # Stored as pairs of uint32 words; the batch is bound with the uint64 values.
                        value = np.ascontiguousarray(value).view(np.uint64)[..., 0]
                    initial[name] = value
                base = loader.make_data(model, int(ids.size), data.dtype)
                base = base.replace(**{name: values[name] for name in names})
                # One core, one environment per partition: the plain forward, whatever the Sim's placement.
                staged._data = _resident_batch(staged, base, initial, _UNPACKED)
                with launcher.envs_per_partition(1):
                    staged._run_plan(0)
                rows = np.arange(ids.size)
                results = {name: staged._adapter.read(staged._data, name, rows, self._recorder)
                           for name in (*names, *topic)}
            else:
                present = vars(data)
                names = [name for name in sorted(self._fields) if isinstance(present.get(name), np.ndarray)]
                topic = [name for name in topic if isinstance(present.get(name), np.ndarray)]
                base = loader.make_data(model, int(ids.size), data.dtype)
                base = base.replace(**{name: np.array(present[name][ids]) for name in names})
                staged._data = launcher.bind_batch(model, base,
                                                   **{name: np.array(present[name][ids]) for name in topic})
                # Staged host rows are never packed; on the simulator this keeps a caller's envs_per_partition
                # setting, which applies to steps, away from this forward.
                with launcher.envs_per_partition(1):
                    staged._run_plan(0)
                results = {name: getattr(staged._data, name) for name in (*names, *topic)}
        except BaseException:
            if record:
                self._last_run = None
            launcher.set_recorder(self._recorder)
            raise
        launcher.set_recorder(self._recorder)
        for name, value in results.items():
            self._store(name, ids, value)
        self._last_run = staged.__dict__.get('_last_run') if record else previous

    def _run_plan(self, nstep: int) -> None:
        """Run the step plan ``nstep`` times (0: kinematics only) and keep the launcher's record of it.

        The record is what :meth:`last_run` reports; a call that raises leaves no record.
        """
        try:
            self._data = launcher.run_plan(self._model, self._data, device=self._device, nstep=nstep)
        except BaseException:
            self._last_run = None
            raise
        self._last_run = launcher.last_record()

    def warmup(self) -> bool:
        """Run one step and put the state back, so the step program is compiled now.

        On trainium the first step compiles the step program (about a minute for a humanoid); calling this
        before a timed loop moves that time here. On cpu and the simulator it costs one step. The state of
        every environment, the reset counts, the time and the path tracer frames of the render topic are the same
        afterwards, and so are the inputs of the render topic (texture coordinates, materials and the render
        state of its terms); :meth:`last_run` then describes the warm-up step. The state is put back once
        before the step too, so a state that cannot be restored is refused before anything runs.
        ``Scene.build(warmup=...)`` calls this.

        Returns
        -------
        bool
            ``True`` when the step ran and the state was put back. ``False``, with a warning, when the state
            cannot be saved and restored: the model has MuJoCo history or userdata (sensor delays,
            ``<size nuserdata>``), or :meth:`get_state` or :meth:`set_state` refused it; no step ran then, and
            the first :meth:`step` compiles the step program.

        Raises
        ------
        Error
            What :meth:`step` raises for this model and these settings (for example a ``SettingError`` of a
            speed setting) passes through unchanged; the warm-up step then did not complete.

        Examples
        --------
        >>> sim = ns.Sim(ns.asset("humanoid"), nenv=64, device="trainium")
        >>> sim.warmup()
        True
        """
        return self._warmup(stacklevel=3)

    def _warmup(self, stacklevel: int) -> bool:
        """:meth:`warmup`; a skip warning points ``stacklevel`` frames up (3: the caller of the public entry)."""
        import warnings

        model = self._model
        if getattr(model, "nhistory", 0) or getattr(model, "nuserdata", 0):
            warnings.warn("sim.warmup() skipped the warm-up: the model has MuJoCo history or userdata, which a "
                          "saved state does not hold; the first step() compiles the step program",
                          stacklevel=stacklevel)
            return False
        # The warm-up must leave the path tracer frames (render Options.pathtrace with every=N) as they are:
        # a restore marks the frame store stale and the warm-up step would count as a frame step. A copy of the
        # store stands in for the whole warm-up (both restores and the step), and the store is put back after.
        render = self._solvers.get("render")
        frames = getattr(render, "pathtrace", None)
        if frames is not None:
            render.pathtrace = render._frames_copy()
        try:
            return self._warmup_steps(stacklevel + 1)
        finally:
            if frames is not None:
                render.pathtrace = frames

    def _warmup_steps(self, stacklevel: int) -> bool:
        """The body of :meth:`_warmup` once the path tracer frame store is set aside."""
        import warnings

        from neuron_sim.errors import StateError

        try:
            state = self.get_state()
            # Put the state back once before stepping: a state that saves but cannot be restored is refused
            # here, before the warm-up step, so a refusal never leaves the Sim one step ahead. The state after
            # the warm-up is restored from the same snapshot, so this restore changes nothing in the result.
            self.set_state(state)
        except StateError as error:
            warnings.warn(f"sim.warmup() skipped the warm-up: the state cannot be saved and restored ({error}); "
                          "the first step() compiles the step program", stacklevel=stacklevel)
            return False
        # The render chain inputs (texture coordinates, materials, the render state of the terms: exposure,
        # temporal history, ...) are not part of a saved state; the warm-up step advances them, so they are
        # read now and put back after the state.
        from neuron_sim.runtime.step_extension import read_inputs

        rendered = read_inputs(self)
        self.step(1)
        self.set_state(state)
        if rendered:
            if self._adapter:
                rows = np.arange(self._data.nenv)
                for name, value in rendered.items():
                    self._store(name, rows, value)
            else:
                self._data = self._data.replace(**rendered)
        return True

    def attach(self, *options: Any) -> None:
        """Attach topic options once, before the first step or forward that should see them.

        Each argument is one physics topic's ``Options``. Several topics may add to the simulation
        step; they compose in one step in topic order (``solver``, ``rigid``, ``randomize``,
        ``contact``, ``constraint``, ``actuation``, ``mpm``, ``sph``, ``pbd``, ``fem``, ``cloth``,
        ``cable``, ``coupling``, ``sensors``, ``render``):

        - each topic's ``prepare`` edits the model the topics before it prepared; its ``compose`` adds
          items that depend on the items of the topics before it (batch views next to a randomized or
          overridden centre of mass read those body records);
        - the items of all topics (those a prepare declared first, then its extensions) are declared
          and checked as one sequence and advance in that order inside the step; two topics that
          write the same field or both replace one stage of the step (solver, integrator, actuation,
          acceleration) are refused, naming the topics;
        - a field name that two topics declare (``dt``, ``env_id``, ``position``, ...) is stored in
          the batch as ``<topic>_<name>`` for each of them (``attach.field`` gives the name); the
          topics' segments, ``initial`` arrays and solver handles (``sim.solver(topic).read`` and
          ``write``) keep the names the topic declared; an item whose ``stored_as`` names a field
          ``<topic>.<name>`` (a field of another topic) is pointed at wherever that field is stored;
        - one batch is bound for all of them, and ``reset`` restores every declared field;
        - each topic's ``finish`` runs after that, in topic order.

        Every deformable topic of a coupling link with its own coupling step (``ns.coupling.Link`` of
        a topic with rigid bodies, the stepped pairs fem-cloth, cloth-pbd, cable-pbd, sph-cloth,
        sph-fem and sph-pbd given with arrays, and every triple, whichever position names the topic)
        is advanced by the link and is not attached on its own; a link that joins two attached topics
        needs both of them attached. ``Options(terms=...)`` of a topic names further operators that
        run on every step (before or after it) or after a reset.

        Parameters
        ----------
        *options : Options
            One Options object per topic.

        Raises
        ------
        OptionsError
            Options were already attached, an argument is not a topic's Options (a list given as one
            argument, an Options class given in place of an instance and a solver handle included), a
            topic is unknown or repeated, the topics cannot be stepped together, or ``Options(terms=...)``
            names an unknown or unselectable operator, misses a constant or is one name or ``ops.Use``
            instead of a tuple (also a ValueError); every topic's terms are checked this way before any
            topic's ``attach`` runs. A term constant that breaks a rule of its operator (its topic's
            ``Solver.CONSTANT_CHECKS``: shape, finiteness, range) is refused once every topic's ``attach``
            returned, before any of them changes the simulation, naming the topic, the term and the constant.
            Errors raised by a topic itself pass through unchanged.
        InvalidTypeError
            A topic's ``attach`` returned something other than an Attachment, or an item of
            ``Options(terms=...)`` is neither a name nor an ``ops.Use`` (or an ``ops.Use`` whose name is not
            a string) (also a TypeError).
        """
        from neuron_sim.errors import InvalidTypeError, OptionsError
        from neuron_sim.runtime import step_extension
        from neuron_sim.runtime.attach import Attachment, check_terms, resolve
        from neuron_sim.runtime.plan import EXTENSION_KEY, declarations

        if self._solvers:
            raise OptionsError("options already attached")
        for option in options:
            message = _class_message(option)
            if message is not None:
                raise OptionsError(message)
            if not hasattr(option, "topic"):
                hint = "; pass each Options as its own argument" if isinstance(option, (list, tuple)) else ""
                raise OptionsError(f"each argument must be one topic's Options, got "
                                   f"{type(option).__name__}{hint}")
        topics = [option.topic for option in options]
        for topic in topics:
            if topic not in _TOPIC_ORDER:
                raise OptionsError(f"unknown topic {topic!r}; expected one of {', '.join(_TOPIC_ORDER)}")
        for option in options:
            # a solver handle also names its topic, but it has no attach
            if not callable(getattr(option, "attach", None)):
                raise OptionsError(f"each argument must be one topic's Options, got {type(option).__name__}, "
                                   f"which has no attach; pass ns.{option.topic}.Options()")
        repeated = sorted({topic for topic in topics if topics.count(topic) > 1})
        if repeated:
            raise OptionsError(f"one Options per topic; repeated: {', '.join(repeated)}")
        links = [link for option in options if option.topic == "coupling" for link in getattr(option, "links", ())]
        coupled = {topic for link in links if not getattr(link, "joined", False)
                   for topic in link.topics if topic != "rigid"}
        overlap = sorted(coupled & set(topics))
        if overlap:
            raise OptionsError(f"{', '.join(overlap)}: advanced by the coupling link; "
                               "pass its arrays to ns.coupling.Link instead of attaching the topic")
        for link in links:
            missing = [topic for topic in (link.first, link.second)
                       if getattr(link, "joined", False) and topic not in topics]
            if missing:
                raise OptionsError(f"the coupling link {link.first}-{link.second} joins two attached topics; "
                                   f"attach ns.{missing[0]}.Options too")
        ordered = sorted(options, key=lambda option: _TOPIC_ORDER.index(option.topic))
        # the shape, item types and names of every topic's terms, before any topic's attach reads them
        for option in ordered:
            check_terms(option.topic, getattr(option, "terms", ()) or (), names=True)
        parts = [option.attach(self) for option in ordered]
        for option, part in zip(ordered, parts, strict=True):
            if not isinstance(part, Attachment):
                raise InvalidTypeError(f"{option.topic} Options: attach returned {type(part).__name__}, "
                                       "not Attachment")
        # terms are checked (names, constants) before anything changes the simulation
        terms = tuple((option.topic, name, stage, constants) for option, part in zip(ordered, parts, strict=True)
                      for name, stage, constants in resolve(option.topic, part.solver.OPERATORS,
                                                            getattr(option, "terms", ()) or (),
                                                            getattr(part.solver, "OPTION_GLUE", {}),
                                                            getattr(part.solver, "STEP_FIELDS", {})))
        # and their constant values, against the rules of their operators (Solver.CONSTANT_CHECKS)
        handles = {option.topic: part.solver for option, part in zip(ordered, parts, strict=True)}
        for topic, name, _, constants in terms:
            check = getattr(handles[topic], "check_constants", None)
            if check is not None:
                check(name, constants)
        model, groups, composed = self._model, [], set()
        for option, part in zip(ordered, parts, strict=True):
            before = declarations(model)
            if part.prepare is not None:
                model = part.prepare(model)
            after = declarations(model)
            if len(after) < len(before) or any(item is not old for item, old in zip(after, before, strict=False)):
                raise OptionsError(f"{option.topic} Options: prepare removed or replaced a declared step item")
            own = (*after[len(before):], *part.extensions)
            if part.compose is not None:
                # items that depend on the other topics' items: called with every item that advances before them
                earlier = (*declarations(self._model), *(item for _, group in groups for item in group), *own)
                more = tuple(part.compose(earlier))
                composed.update(id(item) for item in more)
                own = (*own, *more)
            groups.append((option.topic, own))
        declared, (groups, names) = groups, _qualified_fields(groups, self._fields)
        # composed items read the records of the centre-of-mass pass under the fields qualification gave them
        groups = _composed_records(declared, groups, composed)
        swap = {id(old): new for (_, olds), (_, news) in zip(declared, groups, strict=True)
                for old, new in zip(olds, news, strict=True) if new is not old}
        present = declarations(model)
        if any(id(item) in swap for item in present):
            model = replace(model, stat={**model.stat, EXTENSION_KEY: tuple(swap.get(id(item), item)
                                                                            for item in present)})
        initial, owner = {}, {}
        for option, part in zip(ordered, parts, strict=True):
            given = part.initial(model, self._data) if callable(part.initial) else part.initial
            renamed = names.get(option.topic, {})
            given = {renamed.get(name, name): value for name, value in given.items()}
            twice = sorted(set(initial) & set(given))
            if twice:
                raise OptionsError(f"initial arrays {', '.join(twice)} given by {owner[twice[0]]} "
                                   f"and {option.topic}")
            initial.update(given)
            owner.update(dict.fromkeys(given, option.topic))
        items = tuple(item for _, group in groups for item in group)
        stepping = [topic for topic, group in groups if group]
        saved = {name: self.__dict__[name] for name in ("_model", "_data", "_step_initial", "_qualified")
                 if name in self.__dict__}
        try:
            self._model = model
            self._qualified = {topic: MappingProxyType(renamed) for topic, renamed in names.items()}
            if items:
                try:
                    step_extension.compose(self, model, items, **initial)
                except ValueError as error:
                    if len(stepping) < 2:
                        raise
                    raise OptionsError(f"{' and '.join(stepping)} cannot be stepped together: {error}") \
                        from error
            for part in parts:
                if part.finish is not None:
                    part.finish(self)
        except BaseException:
            self.__dict__.pop("_step_initial", None)
            self.__dict__.update(saved)
            raise
        self._solvers = {part.solver.topic: part.solver for part in parts}
        self._terms = terms

    def solver(self, topic: str) -> Any:
        """Return the handle of an attached topic.

        Parameters
        ----------
        topic : str
            A topic name such as ``"render"`` or ``"fem"``.

        Returns
        -------
        Any
            The topic's solver handle (its own ``read``, ``write`` and helpers).

        Raises
        ------
        NotAttachedError
            The topic is not attached; the message lists the attached topics (also a KeyError).
        """
        try:
            return self._solvers[topic]
        except KeyError:
            from neuron_sim.errors import NotAttachedError

            attached = ", ".join(self._solvers) or "none"
            raise NotAttachedError(f"topic {topic!r} is not attached; attached: {attached}") from None

    def flags(self) -> dict[str, Any]:
        """Return the per-environment status flags and overflow counters of the last step.

        Returns
        -------
        dict
            ``flags`` and ``overflow_count`` as read, ``decoded`` (one ``(nenv,)`` bool array per flag) and
            ``counters`` (one ``(nenv,)`` integer array per counter).
        """
        snapshot = self.read('flags', 'overflow_count')
        return {**snapshot, 'decoded': flags.decode(snapshot['flags']),
                'counters': {name: value.copy() for name, value in flags.counters(snapshot['overflow_count']).items()}}

    def accounting(self) -> dict[str, Any]:
        """Return a JSON-serialisable summary of the kernel launches and copies of the last step or forward.

        Returns
        -------
        dict
            Totals and a breakdown per step segment and per device.
        """
        return self._recorder.report()

    def last_run(self) -> dict[str, Any] | None:
        """Return how the last step or forward of this Sim ran.

        Use it to check which path a speed setting (``ns.substeps``, ``ns.envs_per_partition``, ...) took:
        ``settings_ignored`` says why a setting in force was dropped.

        Returns
        -------
        dict or None
            A new dict, or ``None`` before the first step or forward and after one that raised. Keys:

            - ``"device"``: the public device name (``"cpu"``, ``"simulator"`` or ``"trainium"``);
            - ``"execution"``: ``"reference"``, ``"simulator"`` or ``"chip"``; on trainium only, ``"mixed"``
              when some segments ran on the host (on the simulator, read ``"steps"`` for each segment);
            - ``"nstep"``: the number of steps of the call (0 for a forward);
            - ``"steps"``: one record per segment in run order, each with a public ``"device"``. With
              ``before`` or ``after`` terms attached, :meth:`step` runs its steps one at a time: ``"nstep"``
              still counts the whole call, while ``"steps"`` and every other key describe its last step;
            - ``"settings_ignored"``: always present; ``None``, or why a speed setting in force was dropped;
            - ``"segment"`` (``"plan"``) and ``"kernel"`` (``None``);
            - when the step was routed through the speed settings: ``"path"``, ``"fallback_reason"``,
              ``"substeps"``, ``"unroll"``, ``"envs_per_partition"``, ``"convergence_exit"``,
              ``"balance_engines"``, ``"dense_inertia"`` and ``"matrix_engine_hessian"``.

        Examples
        --------
        >>> sim.step(10)
        >>> sim.last_run()["device"], sim.last_run()["settings_ignored"]
        ('cpu', None)
        """
        record = self.__dict__.get("_last_run")
        if record is None:
            return None
        report = deepcopy(record)
        if "device" in report:
            report["device"] = device_label(report["device"])
        for step in report.get("steps") or ():
            if isinstance(step, dict) and "device" in step:
                step["device"] = device_label(step["device"])
        report.setdefault("settings_ignored", None)
        return report

    def __repr__(self) -> str:
        """Short description: environments, device, model sizes and attached topics."""
        if self._data is None:
            return f"{type(self).__name__}(buffers)"
        topics = list(self._solvers)
        return (f"{type(self).__name__}(nenv={self.nenv}, device={self.device!r}, nq={self._model.nq}, "
                f"nv={self._model.nv}, nu={self._model.nu}, topics={topics!r})")
