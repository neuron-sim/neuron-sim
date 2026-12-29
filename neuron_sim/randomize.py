"""Domain randomization: body mass, centre of mass, inertia, payloads and contact material per environment.

Two ways to randomize a batch of environments:

1. **Host functions** draw values once and write them into the per-environment body tables of an attached
   ``ns.rigid.Options(body_override=True)``. They need that rigid option; without it they raise
   :class:`~neuron_sim.errors.NotAttachedError`::

       sim = ns.Sim("robot.xml", nenv=64, options=[ns.rigid.Options(body_override=True)])
       ns.randomize.mass(sim, (0.8, 1.2), seed=7)                  # every body but the world
       ns.randomize.inertia(sim, com=(-0.01, 0.01), shape=(0.9, 1.1), bodies=["torso"], seed=7)
       ns.randomize.payload(sim, "hand", 0.5, pos=(0, 0, 0.05))   # a 0.5 kg point mass on the hand
       ns.randomize.redistribute(sim, ["thigh", "shin"], [0.2, -0.2])

   :func:`inertia`, :func:`mass`, :func:`com`, :func:`payload` and :func:`redistribute` start from the
   model's own body values, so repeated calls never compound: each call replaces the bodies it touches on
   the rows it is given, and leaves every other body and row as it is. With ``persist=True`` (the default)
   the written rows also become what ``sim.reset`` restores for those rows. :func:`material` draws contact
   material tables without changing the Sim; :func:`apply_material` installs such tables for the step, on a
   Sim with :class:`Options` that has a material range (``Options(friction=(0, 0), on_reset=False)`` carries
   them without drawing its own)::

       sim = ns.Sim("robot.xml", nenv=64, options=[ns.randomize.Options(friction=(0, 0), on_reset=False)])
       ns.randomize.apply_material(sim, ns.randomize.material(sim, friction=(-0.2, 0.2), seed=7))

   :func:`stream` gives the raw counter-based random numbers every draw uses.

   The body records reach the mass matrix, the gravity and velocity bias and the joint motion axes. They also
   set ``xipos``, so ``xfrc_applied``, gravity compensation, fluid forces and the rigid load terms apply at the
   record centre of mass with the record mass; only ``ximat`` keeps the model's inertial frame. The subtree
   velocity sensors (``subtreelinvel``, ``subtreeangmom``) follow the records on every device; gravity
   compensation and fluid forces follow them on device ``"cpu"`` only (see the Limits of the rigid topic). A
   liquid coupled to the bodies (the sph-rigid link of ``ns.coupling.Options``) follows them on ``"cpu"`` and
   ``"simulator"`` and is refused on ``"trainium"``. The cable-rigid, cloth-rigid and fem-rigid links (cable,
   cloth and FEM ``attach=``) keep their tie points on the bodies on ``"cpu"`` and ``"simulator"``; on
   ``"trainium"`` they are refused next to the records. The sph-cable-rigid, sph-cloth-rigid, sph-fem-rigid,
   sph-mpm-rigid, mpm-cable-rigid and mpm-cloth-rigid links keep their points on the bodies on ``"cpu"`` and
   ``"simulator"`` (they have no trainium program), and their operators use the record masses and inertias.
   The rigid_fem_cable_joint and rigid_cloth_cable_joint terms of the joined fem-cable and cloth-cable links keep
   their anchors on the bodies, and their operators use the record masses and inertias. The pbd-rigid link (PBD
   ``attach=``, ``Link('pbd', 'rigid')``) turns each body about its record centre of mass with the record mass and
   inertia on ``"cpu"`` and ``"simulator"`` (its step runs on the host there) and is refused next to the records on
   ``"trainium"``. The PGS and TGS solves (``ns.solver.Options(method="pgs" | "tgs")``) follow
   the records on every device. A drone's ``hover_speed`` uses the record masses.

2. **The step switch** :class:`Options` (topic ``'randomize'``) draws body and contact-material values on the
   host: for every row when it is attached, again for the reset rows of every ``sim.reset`` (``on_reset=True``),
   and on ``sim.solver('randomize').draw``. The step program installs the drawn values on every device::

       sim.attach(ns.randomize.Options(mass=(0.8, 1.2), friction=(-0.2, 0.2), seed=3))
       sim.reset([0, 5])                         # rows 0 and 5 get a new episode and new values
       values = sim.solver("randomize").read("body_mass", "geom_friction", "episodes")

Every draw is addressed by ``(seed, channel, environment row, episode, sample position)``. The same address
gives the same numbers on every device, in any row order, and with any other rows selected. A row's
environment identity is its row index.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np

from neuron_sim.runtime import attach, step_extension
from neuron_sim.types import Model

if TYPE_CHECKING:
    from collections.abc import Sequence
    from os import PathLike

    from neuron_sim.io.randomization.randomize_step_adapter.static import RandomizeConfig
    from neuron_sim.sim import Sim

__all__ = ['Options', 'Solver', 'apply_material', 'com', 'inertia', 'mass', 'material', 'payload', 'redistribute',
           'stream']

_REQUIRES = 'attach ns.rigid.Options(body_override=True) to randomize body mass, centre of mass and inertia'
_PREFIX = 'randomize_'
_PAIRS = ('counts', 'history_start')
_UINT32 = 0xFFFFFFFF
_MATERIAL_WIDTH = {'friction': 3, 'solref': 2, 'solimp': 5}
_BODY_RANGES = ('mass', 'com', 'shape')
_RANGES = (*_BODY_RANGES, 'friction', 'solref', 'solimp')


def _label(field):
    """``'randomize Options.<field>'``, the start of every message about a bad :class:`Options` value."""
    from neuron_sim.errors import options_label
    return options_label('randomize', field)


# ---------------------------------------------------------------------------------------------- validation


def _uint32(name, value, error, type_error=None):
    """``value`` as a Python int in ``[0, 2**32)``; refused with ``error`` otherwise.

    A value that is not one integer is refused with ``type_error`` (default ``error``).
    """
    array = np.asarray(value)
    if isinstance(value, (bool, np.bool_)) or array.ndim or array.dtype.kind not in 'iu':
        raise (type_error or error)(f'{name} must be an integer in [0, 2**32), got {value!r}')
    if not 0 <= int(array) <= _UINT32:
        raise error(f'{name} must be an integer in [0, 2**32), got {int(array)}')
    return int(array)


def _episodes(episode, count, error):
    """One uint32 episode number per row: a scalar for every row or a ``(count,)`` vector."""
    array = np.asarray(episode)
    if array.dtype.kind not in 'iu' or array.dtype == np.bool_:
        raise error(f'episode must be an integer or a vector of integers, got {episode!r}')
    if array.ndim == 0:
        array = np.full(count, array)
    elif array.shape != (count,):
        raise error(f'episode must be a scalar or have shape ({count},), got {array.shape}')
    if np.any(array < 0) or np.any(array > _UINT32):
        raise error('episode numbers must be in [0, 2**32)')
    return array.astype(np.uint32)


def _bounds(name, value, width, dtype, error, *, pair=True, type_error=None):
    """``(lo, hi)`` bounds as a finite, ordered ``(width, 2)`` array (``(2,)`` when ``width`` is None).

    With ``pair``, a single ``(lo, hi)`` applies to every one of the ``width`` components. Bounds that are not
    numeric are refused with ``type_error`` (default ``error``).
    """
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        raise (type_error or error)(f'{name} must be numeric (lo, hi) bounds, got {value!r}') from None
    shapes = [(2,)] if width is None else ([(2,), (width, 2)] if pair else [(width, 2)])
    if array.shape not in shapes:
        expected = ' or '.join(str(shape) for shape in shapes)
        raise error(f'{name} bounds must have shape {expected}, got {array.shape}')
    if width is not None:
        array = np.broadcast_to(array, (width, 2))
    if not np.isfinite(array).all():
        raise error(f'{name} bounds must be finite')
    if np.any(array[..., 0] > array[..., 1]):
        raise error(f'{name} bounds must be ordered (lo <= hi)')
    return np.array(array, dtype=dtype)


def _between(unit, bounds):
    """Map unit samples into ``bounds[..., 0]`` .. ``bounds[..., 1]`` the way the step draw does."""
    low, high = bounds[..., 0], bounds[..., 1]
    return np.where(low == high, low, (1 - unit) * low + unit * high).astype(bounds.dtype)


def _elements(model, kind, items, error, label=None):
    """Indices of model elements of one kind given by name or id, unique and in the order given.

    ``items`` is one name or id, or an iterable of them. With ``error`` :class:`OptionsError` (an ``Options``
    value) every refusal is an OptionsError, or an InvalidTypeError for a value of the wrong type; otherwise
    unknown names raise UnknownNameError, ids out of range OutOfRangeError and the rest ``error``. ``label``
    (such as ``'randomize Options.bodies'``) starts every message when given.
    """
    from neuron_sim.errors import InvalidTypeError, OptionsError, OutOfRangeError, UnknownNameError, unknown
    from neuron_sim.sim import model_names

    lead = f'{label}: ' if label else ''
    options = error is OptionsError
    wrong_type = InvalidTypeError if options else error
    plural = 'bodies' if kind == 'body' else f'{kind}s'
    count = int(getattr(model, f'n{kind}'))
    names = model_names(model, kind)
    if isinstance(items, np.ndarray) and items.ndim == 0:
        items = items[()]
    if isinstance(items, (str, int, np.integer)):
        items = (items,)
    try:
        items = list(items)
    except TypeError:
        raise wrong_type(f'{lead}{plural} is a {kind} name, an id or a sequence of them, got {items!r}') from None
    indices = []
    for item in items:
        if isinstance(item, str):
            if item not in names or not item:
                message = f'{lead}{unknown(kind, item, [name for name in names if name])}'
                raise OptionsError(message) if options else UnknownNameError(message)
            indices.append(names.index(item))
        elif isinstance(item, (int, np.integer)) and not isinstance(item, (bool, np.bool_)):
            if not 0 <= int(item) < count:
                message = f'{lead}{kind} id {int(item)} out of range; the model has {count} {plural}'
                raise OptionsError(message) if options else OutOfRangeError(message)
            indices.append(int(item))
        else:
            raise wrong_type(f'{lead}a {kind} is a name or an integer id, got {item!r}')
    if len(set(indices)) != len(indices):
        raise error(f'{lead}each {kind} may be given once')
    return np.asarray(indices, dtype=np.intp)


def _body_mask(model, bodies, error, label=None):
    """Boolean ``(nbody,)`` mask: the given bodies, or every body but the world."""
    mask = np.zeros(int(model.nbody), dtype=bool)
    if bodies is None:
        mask[1:] = True
    else:
        mask[_elements(model, 'body', bodies, error, label)] = True
    return mask


def _rows(sim, env_ids):
    """Row indices of ``sim`` (default all), unique."""
    from neuron_sim.errors import InvalidArgumentError
    ids = sim._env_ids(env_ids, explain=True)
    if np.unique(ids).size != ids.size:
        raise InvalidArgumentError('env_ids must not repeat a row')
    return ids


def _per_row(name, value, tail, count, dtype):
    """A value shared by every row (shape ``tail``) or one per row (``(count, *tail)``), as a new array."""
    from neuron_sim.errors import InvalidArgumentError
    try:
        array = np.asarray(value, dtype=dtype)
    except (TypeError, ValueError):
        raise InvalidArgumentError(f'{name} must be numeric, got {value!r}') from None
    if array.shape == tail:
        array = np.broadcast_to(array, (count, *tail))
    elif array.shape != (count, *tail):
        raise InvalidArgumentError(f'{name} must have shape {tail} or {(count, *tail)}, got {array.shape}')
    if not np.isfinite(array).all():
        raise InvalidArgumentError(f'{name} must be finite')
    return np.array(array)


def _draw(seed, ids, episodes, channel, size, dtype):
    """Unit samples ``(len(ids), size)`` of the rows ``ids`` at sample positions ``0 .. size-1``."""
    from neuron_sim.io.randomization.env_random_stream.reference import env_random_stream
    _, unit, _ = env_random_stream(seed, np.asarray(ids, np.uint32), episodes, channel,
                                   np.zeros(len(ids), np.uint64), size=int(size), dtype=dtype)
    return unit


# ------------------------------------------------------------------------------------------ body tables


def _rigid(sim):
    """The rigid handle of ``sim`` with the per-environment body tables, or NotAttachedError."""
    from neuron_sim.errors import NotAttachedError
    from neuron_sim.rigid.core.body_override_com_pos.static import OVERRIDES
    handle = getattr(sim, '_solvers', {}).get('rigid')
    if handle is None or not set(OVERRIDES) <= set(getattr(handle, 'fields', ())):
        raise NotAttachedError(_REQUIRES)
    return handle


def _baseline(model, dtype):
    """The model's body mass, inertial offset and full central inertia tensor in the body frame.

    Built exactly as ``ns.rigid.Options(body_override=True)`` builds its starting tables.
    """
    from neuron_sim.rigid.core.body_override_com_pos.static import OVERRIDES
    from neuron_sim.rigid.solver import model_overrides
    values = model_overrides(model, 1, dtype)
    return {name: np.ascontiguousarray(values[name][0]) for name in OVERRIDES}


def _reset_rows(sim, field, ids, like):
    """Copies of the reset values of the batch field ``field`` for rows ``ids``, shaped and typed as ``like``."""
    if sim._adapter:
        table = sim._data.spare.get('reset', {})
    else:
        table = sim.__dict__.get('_step_initial', {})
    full = np.broadcast_to(table[field], (sim._data.nenv, *like.shape[1:]))
    return np.array(full[ids], dtype=like.dtype)


def _commit(sim, handle, ids, columns, values, persist):
    """Write ``values`` (rows ``ids``, bodies ``columns``) into the body tables, whole batch at once.

    Every other body of those rows and every other row keep their current values. With ``persist``
    the written bodies of those rows also become the values ``sim.reset`` restores; the reset values of
    the other bodies are left as they are. Returns the new rows of each table.
    """
    current = handle.read(*values)
    rows = {}
    for name, value in values.items():
        table = current[name]
        block = table[ids]
        block[:, columns] = value[:, columns]
        table[ids] = block
        rows[name] = block
    handle.write(**current)
    if persist:
        for name, block in rows.items():
            field = attach.field(sim, 'rigid', name)
            reset = _reset_rows(sim, field, ids, block)
            reset[:, columns] = block[:, columns]
            sim._set_initial(field, ids, reset)
    return rows


def _refuse_bad(function, ids, bad, what):
    from neuron_sim.errors import InvalidArgumentError
    if np.any(bad):
        raise InvalidArgumentError(f'{function}: {what} for env_ids {ids[bad].tolist()}; nothing was written')


def inertia(sim: Sim, *, mass: Any = None, com: Any = None, shape: Any = None, bodies: Any = None,
            env_ids: Sequence[int] | np.ndarray | None = None, seed: int = 0, episode: Any = 0, channel: int = 0,
            persist: bool = True) -> dict[str, np.ndarray]:
    """Draw body mass, centre of mass and mass distribution per environment and write them into the Sim.

    Needs ``ns.rigid.Options(body_override=True)`` attached. Each selected body of each row starts from the
    model's own values, so calls never compound; bodies that are not selected keep their current values
    exactly, as do rows not in ``env_ids``. To change several quantities of one body, give them in one call:
    a later call replaces the earlier draw of the bodies it selects. The records also set ``xipos``, so
    ``xfrc_applied``, gravity compensation, fluid forces and the rigid load terms apply at the record centre of
    mass with the record mass; only ``ximat`` keeps the model's inertial frame. The subtree velocity sensors
    (``subtreelinvel``, ``subtreeangmom``) follow the records on every device; gravity compensation and fluid
    forces follow them on device ``"cpu"`` only.

    Parameters
    ----------
    sim : Sim
        A Sim with ``ns.rigid.Options(body_override=True)`` attached.
    mass : (lo, hi), optional
        Multiplicative scale range of the body mass.
    com : (lo, hi) or (3, 2), optional
        Additive offset range of the centre of mass, in the body frame (metres); one pair for every axis
        or one pair per axis.
    shape : (lo, hi) or (3, 2), optional
        Scale range of the body's mass distribution along its body-frame x, y and z axes. The inertia
        tensor follows the scaled distribution and the scaled mass.
    bodies : sequence of str or int, optional
        Body names or ids to randomize; default every body but the world.
    env_ids : sequence of int, optional
        Rows to randomize; default all.
    seed, channel : int, optional
        The stream key, each in ``[0, 2**32)``.
    episode : int or (len(env_ids),) ints, optional
        The episode of each row. Equal ``(seed, channel, row, episode)`` give equal values.
    persist : bool, optional
        True (default): ``sim.reset`` keeps the new values for these rows. False: the reset values of these
        rows are left as they are (the values at attach, or those of the last call with ``persist=True``).

    Returns
    -------
    dict of str to numpy.ndarray
        ``body_mass`` ``(len(env_ids), nbody)``, ``body_ipos`` ``(..., 3)`` and ``body_inertia``
        ``(..., 3, 3)`` (central inertia in the body frame): the new rows of the three tables.

    Raises
    ------
    NotAttachedError
        The rigid body tables are not attached (also a KeyError).
    InvalidArgumentError
        Bad ranges, a body that is not a name or an id or is given twice, repeated ``env_ids``, a bad seed
        or episode, or a draw that gives a non-physical body (a mass or a scale that is not positive); the
        message names the rows and nothing is written (also a ValueError).
    UnknownNameError
        An unknown body name (also a KeyError).
    OutOfRangeError
        A body id or a row of ``env_ids`` out of range (also an IndexError).
    InvalidTypeError
        ``env_ids`` is not a one-dimensional integer sequence (also a TypeError).

    Notes
    -----
    The random block of a row has ``7 * nbody`` samples: mass scales ``(nbody,)``, then distribution scales
    ``(nbody, 3)``, then centre-of-mass offsets ``(nbody, 3)``; a value is
    ``lo + u * (hi - lo)`` of its sample ``u``. Zero-mass bodies are never changed.
    """
    from neuron_sim.errors import InvalidArgumentError
    from neuron_sim.io.randomization.randomize_inertia.reference import randomize_inertia
    from neuron_sim.rigid.core.body_override_com_pos.static import OVERRIDES
    if mass is None and com is None and shape is None:
        raise InvalidArgumentError('inertia: give at least one of mass, com and shape')
    handle = _rigid(sim)
    model, dtype = sim._model, sim._data.dtype
    ids = _rows(sim, env_ids)
    seed = _uint32('seed', seed, InvalidArgumentError)
    channel = _uint32('channel', channel, InvalidArgumentError)
    episodes = _episodes(episode, len(ids), InvalidArgumentError)
    chosen = _body_mask(model, bodies, InvalidArgumentError)
    nbody, nenv = int(model.nbody), len(ids)
    mass_bounds = _bounds('mass', (1, 1) if mass is None else mass, None, dtype, InvalidArgumentError)
    com_bounds = _bounds('com', (0, 0) if com is None else com, 3, dtype, InvalidArgumentError)
    shape_bounds = _bounds('shape', (1, 1) if shape is None else shape, 3, dtype, InvalidArgumentError)
    base = _baseline(model, dtype)

    unit = _draw(seed, ids, episodes, channel, 7 * nbody, dtype)
    mass_scale = _between(unit[:, :nbody], np.broadcast_to(mass_bounds, (nbody, 2)))
    shape_scale = _between(unit[:, nbody:4 * nbody].reshape(nenv, nbody, 3), shape_bounds)
    com_offset = _between(unit[:, 4 * nbody:].reshape(nenv, nbody, 3), com_bounds)
    rotation = np.broadcast_to(np.eye(3, dtype=dtype), (nenv, nbody, 3, 3))
    try:
        result, bad = randomize_inertia(
            base['body_mass'], base['body_ipos'], base['body_inertia'], mass_scale=mass_scale,
            shape_scale=shape_scale, com_offset=com_offset, rotation=rotation, reference=base['body_ipos'],
            selected=np.ones(nenv, dtype=bool), fixed=~chosen)
    except ValueError as error:
        raise InvalidArgumentError(f'inertia: {error}') from None
    _refuse_bad('inertia', ids, bad, 'non-physical mass or inertia')
    values = {name: result[name] for name in OVERRIDES}
    return _commit(sim, handle, ids, np.flatnonzero(chosen), values, persist)


def mass(sim: Sim, scale: Any = (0.8, 1.2), **kwargs: Any) -> dict[str, np.ndarray]:
    """Scale body masses per environment: :func:`inertia` with ``mass=scale``.

    The inertia tensor scales with the mass; the centre of mass does not move.

    Parameters
    ----------
    sim : Sim
        A Sim with ``ns.rigid.Options(body_override=True)`` attached.
    scale : (lo, hi), optional
        Multiplicative scale range of the body mass; default ``(0.8, 1.2)``.
    **kwargs
        The other keyword arguments of :func:`inertia`: ``bodies``, ``env_ids``, ``seed``, ``episode``,
        ``channel`` and ``persist``.

    Returns
    -------
    dict of str to numpy.ndarray
        As :func:`inertia`: the new rows of ``body_mass``, ``body_ipos`` and ``body_inertia``.

    Raises
    ------
    NotAttachedError, InvalidArgumentError, UnknownNameError, OutOfRangeError, InvalidTypeError
        As :func:`inertia`.
    """
    return inertia(sim, mass=scale, **kwargs)


def com(sim: Sim, offset: Any = (-0.01, 0.01), **kwargs: Any) -> dict[str, np.ndarray]:
    """Offset body centres of mass per environment: :func:`inertia` with ``com=offset``.

    Parameters
    ----------
    sim : Sim
        A Sim with ``ns.rigid.Options(body_override=True)`` attached.
    offset : (lo, hi) or (3, 2), optional
        Additive offset range of the centre of mass, in metres in the body frame: one pair for every axis or
        one pair per axis; default ``(-0.01, 0.01)``.
    **kwargs
        The other keyword arguments of :func:`inertia`: ``bodies``, ``env_ids``, ``seed``, ``episode``,
        ``channel`` and ``persist``.

    Returns
    -------
    dict of str to numpy.ndarray
        As :func:`inertia`: the new rows of ``body_mass``, ``body_ipos`` and ``body_inertia``.

    Raises
    ------
    NotAttachedError, InvalidArgumentError, UnknownNameError, OutOfRangeError, InvalidTypeError
        As :func:`inertia`.
    """
    return inertia(sim, com=offset, **kwargs)


def payload(sim: Sim, body: str | int, mass: Any, *, pos: Any = (0, 0, 0), inertia: Any = None,
            env_ids: Sequence[int] | np.ndarray | None = None, persist: bool = True) -> dict[str, np.ndarray]:
    """Mount a rigid payload on one body per environment and write the combined body into the Sim.

    Needs ``ns.rigid.Options(body_override=True)`` attached. The body starts from the model's own mass,
    centre of mass and inertia on every given row (an earlier draw on that body is replaced); the combined
    mass, centre of mass and central inertia then include the payload. Other bodies are not changed.

    Parameters
    ----------
    sim : Sim
        A Sim with ``ns.rigid.Options(body_override=True)`` attached.
    body : str or int
        The body that carries the payload (not the world body).
    mass : float or (len(env_ids),) floats
        Payload mass in kilograms, positive.
    pos : (3,) or (len(env_ids), 3), optional
        Payload centre of mass in the body frame (the frame of ``body_ipos``), default the body origin.
    inertia : (3,), (3, 3), (len(env_ids), 3) or (len(env_ids), 3, 3), optional
        Payload inertia about its own centre of mass in the body frame: principal moments or a full tensor.
        Default zero, a point mass. With exactly 3 rows a ``(3, 3)`` array could be either one shared tensor
        or per-row moments, so it is refused: give ``(3, 3, 3)`` tensors or ``(3,)`` shared moments.
    env_ids : sequence of int, optional
        Rows to change; default all.
    persist : bool, optional
        As in :func:`inertia`.

    Returns
    -------
    dict of str to numpy.ndarray
        The new rows of ``body_mass``, ``body_ipos`` and ``body_inertia``.

    Raises
    ------
    NotAttachedError
        The rigid body tables are not attached (also a KeyError).
    InvalidArgumentError
        Bad shapes (also a ``(3, 3)`` ``inertia`` with 3 rows), a body that is not one name or id, the world
        body, repeated ``env_ids``, or a payload that is not physical (mass not positive, inertia not symmetric or breaking the triangle
        inequality); nothing is written (also a ValueError).
    UnknownNameError
        An unknown body name (also a KeyError).
    OutOfRangeError
        A body id or a row of ``env_ids`` out of range (also an IndexError).
    InvalidTypeError
        ``env_ids`` is not a one-dimensional integer sequence (also a TypeError).
    """
    from neuron_sim.errors import InvalidArgumentError
    from neuron_sim.io.randomization.payload_randomization.reference import payload_randomization
    from neuron_sim.rigid.core.body_override_com_pos.static import OVERRIDES
    handle = _rigid(sim)
    model, dtype = sim._model, sim._data.dtype
    ids = _rows(sim, env_ids)
    if isinstance(body, (bool, np.bool_)) or not isinstance(body, (str, int, np.integer)):
        raise InvalidArgumentError(f'payload: body is one body name or id, got {body!r}')
    index = int(_elements(model, 'body', body, InvalidArgumentError)[0])
    if index == 0:
        raise InvalidArgumentError('payload: the world body cannot carry a payload')
    nenv, nbody = len(ids), int(model.nbody)
    masses = _per_row('mass', mass, (), nenv, dtype)
    positions = _per_row('pos', pos, (3,), nenv, dtype)
    if inertia is None:
        tensors = np.zeros((nenv, 3, 3), dtype)
    else:
        try:
            array = np.asarray(inertia, dtype=dtype)
        except (TypeError, ValueError):
            raise InvalidArgumentError(f'inertia must be numeric, got {inertia!r}') from None
        if nenv == 3 and array.shape == (3, 3):
            raise InvalidArgumentError('payload: inertia of shape (3, 3) is ambiguous with 3 rows; give a '
                                       '(3, 3, 3) array of tensors or a (3,) shared principal-moment vector')
        if array.shape != (3, 3) and array.shape in ((3,), (nenv, 3)):
            array = np.broadcast_to(array, (nenv, 3))[..., None] * np.eye(3, dtype=dtype)
        tensors = _per_row('inertia', array, (3, 3), nenv, dtype)
    base = _baseline(model, dtype)
    installed = np.zeros((nenv, nbody, 1), dtype=bool)
    installed[:, index, 0] = True
    payload_mass = np.zeros((nenv, nbody, 1), dtype)
    payload_mass[:, index, 0] = masses
    mount_pos = np.zeros((nenv, nbody, 1, 3), dtype)
    mount_pos[:, index, 0] = positions
    mount_mat = np.broadcast_to(np.eye(3, dtype=dtype), (nenv, nbody, 1, 3, 3)).copy()
    payload_inertia = np.zeros((nenv, nbody, 1, 3, 3), dtype)
    payload_inertia[:, index, 0] = tensors
    try:
        result, bad = payload_randomization(
            base['body_mass'], base['body_ipos'], base['body_inertia'], payload_mass=payload_mass,
            mount_pos=mount_pos, mount_mat=mount_mat, payload_ipos=np.zeros((nenv, nbody, 1, 3), dtype),
            payload_inertia=payload_inertia, installed=installed, selected=np.ones(nenv, dtype=bool))
    except ValueError as error:
        raise InvalidArgumentError(f'payload: {error}') from None
    _refuse_bad('payload', ids, bad, 'a payload that is not physical')
    return _commit(sim, handle, ids, np.array([index]), {name: result[name] for name in OVERRIDES}, persist)


def _reference_com(sim, columns):
    """World positions of the bodies' centres of mass at the model's reference pose ``qpos0``."""
    from neuron_sim.errors import InvalidArgumentError
    mjm = sim.mjmodel
    if mjm is None or mjm.nbody != int(sim._model.nbody):
        raise InvalidArgumentError('redistribute: preserve_com needs body positions in one frame; this Sim has '
                                   'no MuJoCo model to take them from, so pass positions=... or '
                                   'preserve_com=False')
    from neuron_sim.runtime import loader

    data = loader.mujoco.MjData(mjm)
    data.qpos[:] = mjm.qpos0
    loader.mujoco.mj_kinematics(mjm, data)
    return np.array(data.xipos[columns])


def redistribute(sim: Sim, bodies: Sequence[str | int], delta: Any, *, lower: Any = None, upper: Any = None,
                 preserve_com: Any = True, positions: Any = None, env_ids: Sequence[int] | np.ndarray | None = None,
                 persist: bool = True) -> dict[str, np.ndarray]:
    """Move mass between a group of bodies per environment, keeping the group's total mass.

    Needs ``ns.rigid.Options(body_override=True)`` attached. The requested change ``delta`` is projected
    onto the closest change that keeps the group's total mass, stays within the bounds and, with
    ``preserve_com``, keeps the group's centre of mass. Each body's inertia scales with its mass; centres of
    mass do not move. The bodies start from the model's own values on every given row (mass, inertia and
    centre of mass: an earlier :func:`com` or :func:`payload` offset on them is replaced by the model's
    ``body_ipos``, also in the reset values with ``persist``); other bodies are not changed.

    Parameters
    ----------
    sim : Sim
        A Sim with ``ns.rigid.Options(body_override=True)`` attached.
    bodies : sequence of str or int
        The group: body names or ids, each once.
    delta : (k,) or (len(env_ids), k)
        Requested additive mass change of each body, in kilograms.
    lower, upper : (k,) or (len(env_ids), k), optional
        Absolute mass bounds; default 0 and the group's total mass. A body with zero mass stays at zero.
    preserve_com : bool or (3,) bool, optional
        Keep the group's centre of mass, on every axis or on the axes marked True. Default True.
    positions : (k, 3), optional
        Body centres of mass in one shared frame, used by ``preserve_com``. Default the world positions at the
        model's reference pose ``qpos0`` (computed with the MuJoCo model the Sim was loaded from).
    env_ids : sequence of int, optional
        Rows to change; default all.
    persist : bool, optional
        As in :func:`inertia`.

    Returns
    -------
    dict of str to numpy.ndarray
        The new rows of ``body_mass`` and ``body_inertia`` (``body_ipos`` of the group is the model's).

    Raises
    ------
    NotAttachedError
        The rigid body tables are not attached (also a KeyError).
    InvalidArgumentError
        Bad shapes or bounds, no body, a body that is not a name or an id or is given twice, repeated
        ``env_ids``, or rows with no feasible change; nothing is written (also a ValueError).
    UnknownNameError
        An unknown body name (also a KeyError).
    OutOfRangeError
        A body id or a row of ``env_ids`` out of range (also an IndexError).
    InvalidTypeError
        ``env_ids`` is not a one-dimensional integer sequence (also a TypeError).
    """
    from neuron_sim.errors import InvalidArgumentError
    from neuron_sim.io.randomization.body_mass_redistribution.reference import body_mass_redistribution
    handle = _rigid(sim)
    model, dtype = sim._model, sim._data.dtype
    ids = _rows(sim, env_ids)
    columns = _elements(model, 'body', bodies, InvalidArgumentError)
    if not columns.size:
        raise InvalidArgumentError('redistribute: give at least one body')
    nenv, count = len(ids), len(columns)
    base = _baseline(model, dtype)
    masses = base['body_mass'][columns]
    change = _per_row('delta', delta, (count,), nenv, dtype)

    def given(name, value, shapes):
        try:
            array = np.array(value, dtype=dtype)
        except (TypeError, ValueError):
            raise InvalidArgumentError(f'redistribute: {name} must be numeric, got {value!r}') from None
        if array.shape not in shapes:
            expected = ' or '.join(str(shape) for shape in shapes)
            raise InvalidArgumentError(f'redistribute: {name} must have shape {expected}, got {array.shape}')
        return array

    def bound(name, value, default):
        if value is None:
            return np.full(count, default, dtype)
        return given(name, value, ((count,), (nenv, count)))

    low, high = bound('lower', lower, 0), bound('upper', upper, masses.sum())
    mask = np.asarray(preserve_com)
    if mask.dtype != np.bool_ or mask.shape not in ((), (3,)):
        raise InvalidArgumentError('redistribute: preserve_com is a bool or three bools (x, y, z)')
    if positions is not None:
        points = given('positions', positions, ((count, 3),))
        if not np.isfinite(points).all():
            raise InvalidArgumentError('redistribute: positions must be finite')
    elif mask.any():
        points = _reference_com(sim, columns).astype(dtype)
    else:
        points = base['body_ipos'][columns]
    try:
        result, bad = body_mass_redistribution(
            masses, points, base['body_inertia'][columns], group=np.zeros(count, np.int32), mass_delta=change,
            lower=low, upper=high, preserve_com=mask.reshape(1, 3) if mask.ndim else mask,
            selected=np.ones(nenv, dtype=bool))
    except ValueError as error:
        raise InvalidArgumentError(f'redistribute: {error}') from None
    _refuse_bad('redistribute', ids, bad, 'no feasible redistribution')
    values = {}
    for name in ('body_mass', 'body_ipos', 'body_inertia'):
        full = np.broadcast_to(base[name], (nenv, *base[name].shape)).copy()
        if name in result:
            full[:, columns] = result[name]
        values[name] = full
    # The group's bodies start from the model's values, their centres of mass too (``body_ipos`` stays the
    # model's): an earlier com draw on them is replaced, so the centre kept is the model's, before and after
    # a reset.
    rows = _commit(sim, handle, ids, columns, values, persist)
    return {name: rows[name] for name in ('body_mass', 'body_inertia')}


# -------------------------------------------------------------------------------------- material, stream


def _material_offsets(friction, solref, solimp, dtype, error, *, named=None, type_error=None):
    """The ``(10, 2)`` additive offset bounds of one material slot: friction (3), solref (2), solimp (5).

    ``named`` maps a field name to the label its messages start with (default the bare name); ``type_error``
    refuses bounds that are not numeric (default ``error``).
    """
    blocks = []
    for name, value in (('friction', friction), ('solref', solref), ('solimp', solimp)):
        width = _MATERIAL_WIDTH[name]
        if value is None:
            blocks.append(np.zeros((width, 2), dtype))
        else:
            blocks.append(_bounds(name if named is None else named(name), value, width, dtype, error,
                                  pair=name == 'friction', type_error=type_error))
    return np.concatenate(blocks)


def material(model_or_sim: Sim | Model, *, friction: Any = None, solref: Any = None, solimp: Any = None,
             geoms: Any = None, env_ids: Sequence[int] | np.ndarray | None = None, seed: int = 0, episode: Any = 0,
             channel: int = 0) -> dict[str, np.ndarray]:
    """Draw per-environment contact material tables; the Sim is not changed.

    The selected geoms share one draw per row: each gets the same additive offsets on top of its own model
    values. The results are clamped the way the step clamps them: friction at least 0, ``solref`` time
    constants at least twice the timestep, ``solimp`` impedances (dmin, dmax) and mid-point in
    ``[0.0001, 0.9999]``, ``solimp`` width at least 0 and power at least 1. Geoms that are not selected keep
    their model values exactly. To use the tables in the step, install them with :func:`apply_material`.

    Parameters
    ----------
    model_or_sim : Sim or Model
        Where the geoms and the timestep come from. With a Model, ``env_ids`` is required.
    friction : (lo, hi) or (3, 2), optional
        Additive offsets of sliding, torsional and rolling friction.
    solref : (2, 2), optional
        Additive offsets of the two ``solref`` entries.
    solimp : (5, 2), optional
        Additive offsets of the five ``solimp`` entries.
    geoms : sequence of str or int, optional
        Geom names or ids; default every geom. With contact ``Options(nonconvex=...)`` a geom covers every
        convex piece of its split mesh.
    env_ids : sequence of int, optional
        Environment identities (row indices of a Sim); default every row of the Sim.
    seed, channel : int, optional
        The stream key.
    episode : int or (len(env_ids),) ints, optional
        The episode of each row.

    Returns
    -------
    dict of str to numpy.ndarray
        ``geom_friction`` ``(len(env_ids), ngeom, 3)``, ``geom_solref`` ``(..., 2)`` and ``geom_solimp``
        ``(..., 5)``, in the Sim dtype (the model dtype for a Model).

    Raises
    ------
    InvalidArgumentError
        Nothing to draw, bad bounds, a geom that is not a name or an id or is given twice, repeated
        ``env_ids``, or with a Model ``env_ids`` that are not unique integers in ``[0, 2**32)`` (also a
        ValueError).
    UnknownNameError
        An unknown geom name (also a KeyError).
    OutOfRangeError
        A geom id out of range, or with a Sim a row of ``env_ids`` out of range (also an IndexError).
    InvalidTypeError
        ``model_or_sim`` is neither a Sim nor a Model, or with a Sim ``env_ids`` is not a one-dimensional
        integer sequence (also a TypeError).
    """
    from neuron_sim.errors import InvalidArgumentError, InvalidTypeError
    from neuron_sim.io.randomization.randomize_contact_material.reference import randomize_contact_material
    from neuron_sim.io.randomization.randomize_step.static import MATERIAL
    from neuron_sim.sim import Sim

    if friction is None and solref is None and solimp is None:
        raise InvalidArgumentError('material: give at least one of friction, solref and solimp')
    if isinstance(model_or_sim, Sim):
        model, dtype = model_or_sim._model, model_or_sim._data.dtype
        ids = _rows(model_or_sim, env_ids)
    elif isinstance(model_or_sim, Model):
        model, dtype = model_or_sim, np.dtype(model_or_sim.dtype)
        if env_ids is None:
            raise InvalidArgumentError('material: env_ids is required with a Model')
        ids = np.asarray(env_ids)
        if (ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu') or np.any(ids < 0) or np.any(ids > _UINT32)
                or np.unique(ids).size != ids.size):
            raise InvalidArgumentError('material: env_ids must be unique integers in [0, 2**32)')
    else:
        raise InvalidTypeError(f'material: expected a Sim or a Model, got {type(model_or_sim).__name__}')
    ngeom = int(model.ngeom)
    if not ngeom:
        raise InvalidArgumentError('material: the model has no geoms')
    seed = _uint32('seed', seed, InvalidArgumentError)
    channel = _uint32('channel', channel, InvalidArgumentError)
    episodes = _episodes(episode, len(ids), InvalidArgumentError)
    chosen = np.ones(ngeom, dtype=bool)
    if geoms is not None:
        chosen[:] = False
        # A name gives the first convex piece of a split mesh (contact Options(nonconvex=...)); every piece of
        # that MJCF geom shares the draw.
        from neuron_sim.contact.wiring.nonconvex_mesh import source_geoms, source_pieces
        picked = _elements(model, 'geom', geoms, InvalidArgumentError)
        chosen[source_pieces(model, source_geoms(model, picked))] = True
    offsets = _material_offsets(friction, solref, solimp, dtype, InvalidArgumentError)
    slots = 1 if chosen.all() else 2
    ranges = np.zeros((slots, 10, 2), dtype)
    ranges[0] = offsets
    base = {name: np.array(getattr(model, name), dtype=dtype) for name in MATERIAL}
    samples = _draw(seed, ids, episodes, channel, slots * 10, dtype).reshape(len(ids), slots, 10)
    ids32 = np.asarray(ids, np.uint32)
    try:
        result = randomize_contact_material(
            base['geom_friction'], base['geom_solref'], base['geom_solimp'],
            group=np.where(chosen, 0, 1).astype(np.int32), samples=samples, ranges=ranges, env_ids=ids32,
            selected=ids32, min_timeconst=np.asarray(2 * model.opt.timestep, dtype))
    except (ValueError, FloatingPointError) as error:
        raise InvalidArgumentError(f'material: {error}') from None
    for name in MATERIAL:
        result[name][:, ~chosen] = base[name][~chosen]
    return result


_ATTACH_MATERIAL = ('attach ns.randomize.Options with friction, solref or solimp; to carry material tables '
                    'without drawing, attach ns.randomize.Options(friction=(0, 0), on_reset=False)')


def apply_material(sim: Sim, tables: Mapping[str, Any], *, env_ids: Sequence[int] | np.ndarray | None = None,
                   persist: bool = True) -> None:
    """Install per-environment contact material tables, such as the result of :func:`material`, for the steps
    that follow.

    The tables are written into the record of the attached :class:`Options` for the rows ``env_ids``, cast to
    the Sim dtype and used as given (no clamping). The step reads them until those rows are drawn again by
    ``sim.solver('randomize').draw`` or by a reset with ``on_reset=True``. Every other row, and every table
    that is not given, keeps its current values. All tables are checked before anything is written.

    It needs :class:`Options` with a material range (``friction``, ``solref`` or ``solimp``) attached, since
    only then does the step read per-environment material. To carry tables without drawing any, attach
    ``ns.randomize.Options(friction=(0, 0), on_reset=False)``.

    Parameters
    ----------
    sim : Sim
        The simulation with the randomize switch attached.
    tables : mapping of str to array_like
        Any of ``'geom_friction'`` ``(len(env_ids), ngeom, 3)``, ``'geom_solref'`` ``(len(env_ids), ngeom, 2)``
        and ``'geom_solimp'`` ``(len(env_ids), ngeom, 5)``: one row per entry of ``env_ids``, finite.
    env_ids : sequence of int, optional
        Rows to write, unique; default every row.
    persist : bool, optional
        True (default): the written rows also become what ``sim.reset`` restores for those rows. A reset with
        ``Options(on_reset=True)`` draws new values over them anyway.

    Raises
    ------
    NotAttachedError
        No ``ns.randomize.Options`` is attached (also a KeyError).
    OptionsError
        The attached Options have no material range (also a ValueError).
    InvalidArgumentError
        No table, an unknown table name, values that are not numeric or not finite, or repeated ``env_ids``
        (also a ValueError).
    InvalidTypeError
        ``tables`` is not a mapping, or ``env_ids`` is not a one-dimensional integer sequence (also a
        TypeError).
    OutOfRangeError
        A row of ``env_ids`` is out of range (also an IndexError).
    ShapeError
        A table does not have the shape ``(len(env_ids), ngeom, width)`` (also a ValueError).

    Examples
    --------
    >>> sim = ns.Sim("robot.xml", nenv=64, options=[ns.randomize.Options(friction=(0, 0), on_reset=False)])
    >>> tables = ns.randomize.material(sim, friction=(-0.2, 0.2), seed=7)
    >>> ns.randomize.apply_material(sim, tables)
    """
    from neuron_sim.errors import InvalidArgumentError, InvalidTypeError, OptionsError, ShapeError

    handle = sim.solver('randomize')
    if not handle.options._material_randomized:
        raise OptionsError(f'apply_material: the attached randomize options have no material range; '
                           f'{_ATTACH_MATERIAL}')
    if not isinstance(tables, Mapping):
        raise InvalidTypeError(f'apply_material: tables must be a mapping of table name to array, '
                               f'got {type(tables).__name__}')
    known = tuple(f'geom_{name}' for name in _MATERIAL_WIDTH)
    if not tables:
        raise InvalidArgumentError(f'apply_material: give at least one of {", ".join(known)}')
    for name in tables:
        if name not in known:
            raise InvalidArgumentError(f'apply_material: unknown table {name!r}; known: {", ".join(known)}')
    ids = _rows(sim, env_ids)
    ngeom, dtype = int(sim._model.ngeom), np.dtype(sim._data.dtype)
    values = {}
    for name, value in tables.items():
        try:
            array = np.asarray(value, dtype=np.float64)
        except (TypeError, ValueError):
            raise InvalidArgumentError(f'apply_material: {name} must be numeric') from None
        shape = (len(ids), ngeom, _MATERIAL_WIDTH[name.removeprefix('geom_')])
        if array.shape != shape:
            raise ShapeError(f'apply_material: {name} must have shape {shape} (len(env_ids), ngeom, width), '
                             f'got {array.shape}')
        array = array.astype(dtype)
        if not np.isfinite(array).all():
            raise InvalidArgumentError(f'apply_material: {name} must be finite in {dtype}')
        values[name] = array
    record = handle._record()
    for name, value in values.items():
        record[_PREFIX + name][ids] = value
    handle._store(record)
    if persist:
        for name, value in values.items():
            sim._set_initial(attach.field(sim, 'randomize', _PREFIX + name), ids, value)


def stream(seed: int, env_ids: Any, episodes: Any, *, channel: int = 0, size: int = 1, counts: Any = None,
           dtype: Any = np.float64) -> tuple[np.ndarray, np.ndarray]:
    """Counter-based random numbers of each environment: ``size`` samples from each row's position ``counts``.

    Every draw of this module uses this stream. The key is ``(seed, channel)``, the address is
    ``(environment id, episode, sample position)``; equal addresses give equal numbers in any row order and on
    every device. To continue a row, pass the returned counts back; to restart it, give it a new episode
    and counts 0.

    Parameters
    ----------
    seed : int
        In ``[0, 2**32)``.
    env_ids : (E,) ints
        Environment identities in ``[0, 2**32)``.
    episodes : int or (E,) ints
        Episode of each row.
    channel : int, optional
        A second key in ``[0, 2**32)``; different channels give independent streams.
    size : int, optional
        Samples per row.
    counts : (E,) ints, optional
        Start position of each row; default 0.
    dtype : numpy.float32 or numpy.float64, optional
        Precision of the samples (24 or 32 random bits).

    Returns
    -------
    unit : numpy.ndarray
        ``(E, size)`` samples in ``[0, 1)``.
    next_counts : numpy.ndarray
        ``(E,)`` uint64 positions after the samples.

    Raises
    ------
    InvalidArgumentError
        ``seed``, ``channel``, ``env_ids``, ``episodes`` or ``counts`` not integers in range or of the wrong
        shape, or ``size`` negative (also a ValueError).
    InvalidTypeError
        ``size`` is not an integer, or ``dtype`` is not float32 or float64 (also a TypeError).
    """
    from numbers import Integral

    from neuron_sim.errors import InvalidArgumentError, InvalidTypeError
    from neuron_sim.io.randomization.env_random_stream.reference import env_random_stream
    seed = _uint32('stream: seed', seed, InvalidArgumentError)
    channel = _uint32('stream: channel', channel, InvalidArgumentError)
    if isinstance(size, (bool, np.bool_)) or not isinstance(size, Integral):
        raise InvalidTypeError(f'stream: size must be an integer, got {type(size).__name__}')
    if size < 0:
        raise InvalidArgumentError(f'stream: size must be nonnegative, got {size}')
    try:
        kind = np.dtype(dtype)
    except TypeError:
        kind = None
    # ``kind is None`` first: numpy compares None equal to float64 (``np.dtype(None)`` is float64).
    if kind is None or kind not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise InvalidTypeError('stream: dtype must be float32 or float64')
    ids = np.asarray(env_ids)
    if ids.ndim != 1 or (ids.size and (ids.dtype.kind not in 'iu')):
        raise InvalidArgumentError('stream: env_ids must be a vector of integers')
    if ids.size and (np.any(ids < 0) or np.any(ids > _UINT32)):
        raise InvalidArgumentError('stream: env_ids must be in [0, 2**32)')
    rows = _episodes(episodes, len(ids), InvalidArgumentError)
    if counts is None:
        start = np.zeros(len(ids), np.uint64)
    else:
        start = np.asarray(counts)
        if start.shape != ids.shape or (start.size and start.dtype.kind not in 'iu'):
            raise InvalidArgumentError(f'stream: counts must be ({len(ids)},) integers, one per row')
        if start.size and np.any(start < 0):
            raise InvalidArgumentError('stream: counts must be nonnegative')
        start = start.astype(np.uint64)
    try:
        _, unit, after = env_random_stream(seed, ids.astype(np.uint32), rows, channel, start, size=int(size),
                                           dtype=kind.type)
    except ValueError as error:
        raise InvalidArgumentError(f'stream: {error}') from None
    except TypeError as error:
        raise InvalidTypeError(f'stream: {error}') from None
    return unit, after


# --------------------------------------------------------------------------------------- the step switch


@dataclass(frozen=True, eq=False)
class Options:
    """Per-environment randomization drawn on the host and installed by the step program (topic ``'randomize'``).

    Every range is drawn independently per environment row. Body ranges apply to every body in ``bodies``
    and start from the model's values; material ranges are additive offsets shared by the geoms of one group.
    Drawn body values reach the mass matrix, the gravity and velocity bias and the joint motion axes. They also
    set ``xipos``, so ``xfrc_applied``, gravity compensation, fluid forces and the rigid load terms apply at the
    drawn centre of mass with the drawn mass; only ``ximat`` keeps the model's inertial frame. The subtree
    velocity sensors (``subtreelinvel``, ``subtreeangmom``) follow the drawn values on every device. Gravity
    compensation and fluid forces follow them on device ``"cpu"`` only: with a body range, a model that has
    either is refused on ``"simulator"`` and ``"trainium"``. A liquid coupled to the bodies (the sph-rigid
    link of ``ns.coupling.Options``) follows them on ``"cpu"`` and ``"simulator"``; on ``"trainium"`` that link
    is refused next to this switch, with any ranges. The cable-rigid, cloth-rigid and fem-rigid links (cable,
    cloth and FEM ``attach=``) keep their tie points on the bodies on ``"cpu"`` and ``"simulator"``; on
    ``"trainium"`` they are refused next to this switch. The cable slider path (``Options(link, slider=...)``
    of ``ns.coupling``) keeps its anchors on the bodies too and carries its inverse masses and inertias to the
    drawn ones. The render pose export and shadows (``ns.render.Options(poses=..., shadows=True)``) pose the
    cameras and lights that track a centre of mass from the drawn values, on every device.

    At attach every row draws episode 0. ``sim.solver('randomize')`` then reads the drawn values, draws new
    episodes, and saves or restores the random streams (:class:`Solver`). The values are topic state, so
    ``sim.save`` and ``sim.restore`` carry them.

    Composition: the switch replaces the centre-of-mass pass, so it cannot be attached together with
    ``ns.rigid.Options(body_override=True)`` (which replaces the same pass); ``Sim.attach`` refuses the pair
    with an OptionsError. With a material range it also commits the contact material of the step, so another
    attached topic that commits contact material is refused the same way.

    Parameters
    ----------
    mass : (lo, hi), optional
        Multiplicative scale of body masses, both positive.
    com : (lo, hi) or (3, 2), optional
        Additive offset of body centres of mass, metres, body frame. A body the model compiles as simple (a
        root body with its centre of mass at its origin) may move too: attaching gives the model the full
        mass-matrix layout (see ``ns.rigid.Options.body_override``).
    shape : (lo, hi) or (3, 2), optional
        Scale of the body mass distribution along the body-frame axes, positive; the inertia tensor follows.
    friction : (lo, hi) or (3, 2), optional
        Additive offsets of geom friction (sliding, torsional, rolling).
    solref : (2, 2), optional
        Additive offsets of geom ``solref``.
    solimp : (5, 2), optional
        Additive offsets of geom ``solimp``.
    bodies : sequence of str or int, optional
        Body names or ids the body ranges apply to; default every body but the world.
    groups : (ngeom,) ints, optional
        Group of each geom: geoms of one group share one material draw. Default one group for every geom.
        With contact ``Options(nonconvex=...)`` give one entry per MJCF geom (every convex piece takes the
        row of its geom) or one per piece.
    seed : int, optional
        Stream key in ``[0, 2**32)``; default 0.
    channel : int, optional
        Second stream key in ``[0, 2**32)``; default 0.
    on_reset : bool, optional
        True (default): every ``sim.reset`` draws a new episode for the rows it resets. False: a reset puts
        the record of the rows back to its reset values, episode 0 included, and draws nothing.

    Raises
    ------
    OptionsError
        Nothing to randomize, bounds of the wrong shape, not finite or not ordered, non-positive scales, or a
        seed or channel outside ``[0, 2**32)`` (also a ValueError); at attach, unknown bodies or body ids out of
        range, groups of the wrong shape, negative or not below the number of entries, a model with no geoms,
        or body ranges whose first draw gives a mass or inertia that is not finite or not positive in the Sim
        dtype (for example a ``com`` offset of ``1e20`` on a float32 Sim, whose square overflows). Every
        message starts with ``randomize Options.<field>:``.
    InvalidTypeError
        A value of the wrong type (also a TypeError): bounds that are not numeric, a seed or channel that is
        not one integer, an ``on_reset`` that is not a bool; at attach, ``bodies`` that is not a body name, an
        id or a sequence of them, or groups that are not integers.
    """

    mass: tuple | None = None
    com: tuple | None = None
    shape: tuple | None = None
    friction: tuple | None = None
    solref: tuple | None = None
    solimp: tuple | None = None
    bodies: tuple | None = None
    groups: Any = None
    seed: int = 0
    channel: int = 0
    on_reset: bool = True

    topic = 'randomize'

    def __post_init__(self):
        from neuron_sim.errors import InvalidTypeError, OptionsError
        if all(getattr(self, name) is None for name in _RANGES):
            raise OptionsError(f'{_label("mass")}: give at least one of mass, com, shape, friction, solref '
                               'and solimp')
        self._ranges(np.float64)
        _uint32(f'{_label("seed")}: seed', self.seed, OptionsError, InvalidTypeError)
        _uint32(f'{_label("channel")}: channel', self.channel, OptionsError, InvalidTypeError)
        if not isinstance(self.on_reset, (bool, np.bool_)):
            raise InvalidTypeError(f'{_label("on_reset")}: on_reset is a bool, got {self.on_reset!r}')

    def _given(self, names=_RANGES):
        """The first of ``names`` this switch sets (the first of them when none is set)."""
        return next((name for name in names if getattr(self, name) is not None), names[0])

    def _ranges(self, dtype):
        """The validated bounds as arrays of ``dtype``: mass ``(2,)``, com ``(3, 2)``, shape ``(3, 2)``, material
        offsets ``(10, 2)``."""
        from neuron_sim.errors import InvalidTypeError, OptionsError
        error, wrong = OptionsError, InvalidTypeError
        mass = _bounds(f'{_label("mass")}: mass', (1, 1) if self.mass is None else self.mass, None, dtype, error,
                       type_error=wrong)
        com = _bounds(f'{_label("com")}: com', (0, 0) if self.com is None else self.com, 3, dtype, error,
                      type_error=wrong)
        shape = _bounds(f'{_label("shape")}: shape', (1, 1) if self.shape is None else self.shape, 3, dtype, error,
                        type_error=wrong)
        if mass[0] <= 0:
            raise OptionsError(f'{_label("mass")}: mass scales must be positive')
        if np.any(shape[:, 0] <= 0):
            raise OptionsError(f'{_label("shape")}: shape scales must be positive')
        offsets = _material_offsets(self.friction, self.solref, self.solimp, dtype, error,
                                    named=lambda name: f'{_label(name)}: {name}',
                                    type_error=wrong)
        return mass, com, shape, offsets

    @property
    def _bodies_randomized(self):
        return any(getattr(self, name) is not None for name in ('mass', 'com', 'shape'))

    @property
    def _material_randomized(self):
        return any(getattr(self, name) is not None for name in ('friction', 'solref', 'solimp'))

    def _groups(self, model, ngeom):
        from neuron_sim.contact.wiring.nonconvex_mesh import decomposed, piece_table
        from neuron_sim.errors import InvalidTypeError, OptionsError
        if self.groups is None:
            return np.zeros(ngeom, np.int32)
        label = _label('groups')
        try:
            group = np.asarray(self.groups)
        except (TypeError, ValueError):
            raise InvalidTypeError(f'{label}: groups is a sequence of integers, got {self.groups!r}') from None
        sizes = {(ngeom,)}
        if decomposed(model):
            sizes.add((int(model.nsourcegeom),))
        shapes = ' or '.join(f'({size},)' for size, in sorted(sizes))
        if group.size and group.dtype.kind not in 'iu':
            raise InvalidTypeError(f'{label}: groups must be {shapes} integers, one per geom (MJCF geom or convex '
                                   f'piece), got dtype {group.dtype}')
        if group.shape not in sizes or np.any(group < 0):
            raise OptionsError(f'{label}: groups must be {shapes} nonnegative integers, one per geom (MJCF geom or '
                               'convex piece)')
        # At most one group per geom: a larger label would wrap in int32 or size the draw table by its value.
        over = np.flatnonzero(group >= group.size)
        if over.size:
            index = int(over[0])
            raise OptionsError(f'{label}: group {int(group[index])} of geom {index} is not below {group.size}; '
                               f'label the groups 0..n-1')
        return np.asarray(piece_table(model, group)).astype(np.int32)

    def config(self, sim: Sim) -> RandomizeConfig:
        """The randomization configuration this switch declares on ``sim``'s model.

        Material baselines are the model's geom tables with ``min_timeconst`` twice the timestep; body
        baselines are the model's mass, inertial offset and full central inertia tensor in the body frame;
        bodies outside ``bodies`` (all bodies when no body range is given) are held fixed.

        Parameters
        ----------
        sim : Sim
            The simulation the switch is attached to (or being attached to).

        Returns
        -------
        RandomizeConfig
            The configuration.

        Raises
        ------
        OptionsError
            The model has no geoms, or ``bodies`` or ``groups`` do not fit the model (also a ValueError).
        InvalidTypeError
            ``bodies`` or ``groups`` of the wrong type (also a TypeError).
        """
        from neuron_sim.errors import OptionsError
        from neuron_sim.io.randomization.randomize_step.static import MATERIAL
        from neuron_sim.io.randomization.randomize_step_adapter.static import RandomizeConfig
        model, dtype = sim._model, np.dtype(sim._data.dtype)
        ngeom = int(model.ngeom)
        if not ngeom:
            raise OptionsError(f'{_label(self._given())}: the model has no geoms')
        mass, com, shape, offsets = self._ranges(dtype)
        chosen = _body_mask(model, self.bodies, OptionsError, _label('bodies'))
        if not self._bodies_randomized:
            chosen[:] = False
        group = self._groups(model, ngeom)
        slots = int(group.max()) + 1
        material_offset = np.broadcast_to(offsets, (slots, 10, 2)).copy()
        mass_scale = np.where(chosen[:, None], mass, np.ones(2, dtype)).astype(dtype)
        shape_scale = np.where(chosen[:, None, None], shape, np.ones((3, 2), dtype)).astype(dtype)
        com_offset = np.where(chosen[:, None, None], com, np.zeros((3, 2), dtype)).astype(dtype)
        base = _baseline(model, dtype)
        try:
            return RandomizeConfig(
                material={**{name: np.array(getattr(model, name), dtype=dtype) for name in MATERIAL},
                          'group': group, 'min_timeconst': np.asarray(2 * model.opt.timestep, dtype)},
                inertia={**base, 'reference': base['body_ipos'].copy(), 'fixed': ~chosen},
                ranges={'material_offset': material_offset, 'mass_scale': mass_scale, 'shape_scale': shape_scale,
                        'com_offset': com_offset},
                seed=self.seed, channel=self.channel)
        except ValueError as error:
            raise OptionsError(f'{_label(self._config_field(str(error)))}: {error}') from None

    def _config_field(self, message):
        """The field a configuration refusal comes from, found from the table it names."""
        for table, names in (('mass_scale', ('mass',)), ('com_offset', ('com',)), ('shape_scale', ('shape',)),
                             ('material_offset', ('friction', 'solref', 'solimp')), ('group', ('groups',))):
            if table in message:
                return names[0] if len(names) == 1 else self._given(names)
        return self._given()

    def attach(self, sim: Sim) -> attach.Attachment:
        """Declare the draw and its body (and material) consumers; every row starts with episode 0.

        ``Sim(options=...)`` and ``Scene.build`` call this once; users do not call it themselves.

        Parameters
        ----------
        sim : Sim
            The simulation being built.

        Returns
        -------
        Attachment
            The :class:`Solver` handle, the step extensions that apply the draw, and the initial record of
            every row (episode 0, drawn and installed).

        Raises
        ------
        OptionsError
            The model has no geoms, the ranges do not fit the model, or the body ranges give a mass or inertia
            that is not finite or not positive in the Sim dtype at the first draw (also a ValueError).
        InvalidTypeError
            ``bodies`` or ``groups`` of the wrong type (also a TypeError).
        UnsupportedSettingError
            A body range on device ``"simulator"`` or ``"trainium"`` with a model that has gravity compensation
            or fluid forces: their kernels there take the model's body mass and inertia.
        """
        from neuron_sim.errors import OptionsError, UnsupportedSettingError
        from neuron_sim.io.randomization import step_randomization
        from neuron_sim.rigid.core.body_override_com_pos.static import record_consumers
        if any(getattr(self, name) is not None for name in ('mass', 'com', 'shape')):
            consumers = record_consumers(sim._model)
            if sim._device != 'reference' and consumers:
                device = {'sim': 'simulator', 'trn': 'trainium'}.get(sim._device, sim._device)
                raise UnsupportedSettingError(
                    f'{_label(self._given(_BODY_RANGES))}: this model has {" and ".join(consumers)}, whose kernels on device '
                    f'"{device}" take the model\'s body mass and inertia, not the drawn values; '
                    'use device "cpu", where they follow them')
        config = self.config(sim)
        nenv = sim._data.nenv
        try:
            packed = _packed_draw(config, np.arange(nenv), np.zeros(nenv, np.uint32))
            extensions = step_randomization.extensions(config, material=self._material_randomized)
        except ValueError as error:
            raise OptionsError(f'{_label(self._config_field(str(error)))}: {error}') from None
        bad = np.flatnonzero(packed[_PREFIX + 'bad'])
        if bad.size:
            # com and shape enter the inertia squared, so name the first of them that is set.
            raise OptionsError(f'{_label(self._given(("com", "shape", "mass")))}: the body ranges give a non-finite or non-positive mass or '
                               f'inertia in {np.dtype(sim._data.dtype).name} for env_ids {bad.tolist()}; '
                               'narrow the mass, com or shape range')
        initial = {**packed, _PREFIX + 'selected': np.zeros(nenv, bool), _PREFIX + 'apply': np.zeros(nenv, bool)}
        return attach.Attachment(solver=Solver(sim, self, config), extensions=tuple(extensions), initial=initial)


def _packed_draw(config, ids, episodes):
    """The packed record fields of a fresh draw for rows ``ids`` (identities = row indices), installed."""
    from neuron_sim.io.randomization.randomize_step.reference import randomize_step
    count = len(ids)
    every = np.ones(count, dtype=bool)
    result = randomize_step(material=config.material, inertia=config.inertia, ranges=config.ranges,
                            seed=config.seed, channel=config.channel, env_ids=np.asarray(ids, np.uint32),
                            episodes=episodes, counts=np.zeros(count, np.uint64), selected=every, apply=every)
    return config.pack(result)


def _unpacked_fields(config):
    """``{name: (tail shape, dtype)}`` of the record as :meth:`Solver.read` returns it."""
    fields = {}
    for spec in config.fields:
        name = spec.name.removeprefix(_PREFIX)
        if name in _PAIRS:
            fields[name] = ((), np.dtype(np.uint64))
        elif spec.kind == 'int':
            fields[name] = (tuple(spec.shape), np.dtype(np.uint32))
        elif spec.kind == 'bool':
            fields[name] = (tuple(spec.shape), np.dtype(np.bool_))
        else:
            fields[name] = (tuple(spec.shape), np.dtype(config.dtype))
    return MappingProxyType(fields)


class Solver(attach.Solver):
    """Handle of the attached randomization switch: ``sim.solver('randomize')``.

    The record of every row holds its stream address (``seed``, ``env_ids``, ``episodes``, ``channel``,
    ``counts``), the last draw (``words``, ``material_offset``, ``mass_scale``, ``shape_scale``,
    ``com_offset``) and the installed tables (``geom_friction``, ``geom_solref``, ``geom_solimp``,
    ``body_mass``, ``body_ipos``, ``body_inertia``, ``reference_inertia``), plus the flags ``selected``,
    ``apply``, ``applied`` and ``bad``. :meth:`read` returns them by those names, with unsigned integers as
    ``uint32`` and the counters as ``uint64``.

    The record is the only count of episodes: the next draw of a row is one more than the episode the record
    holds. With ``Options(on_reset=True)`` (the default), ``sim.reset`` reads that episode before it puts the
    record back to its attach-time values, so a reset row always moves on to a new episode. With
    ``on_reset=False`` a reset puts the record back to its reset values, episode 0 included, and draws
    nothing; a later :meth:`draw` without ``episode`` then draws episode 1 again after every reset, so pass
    ``episode=`` to get new values after a reset. A record restored row for row by ``sim.restore``,
    ``sim.set_state``, ``sim.fork`` or ``ns.load`` (no ``labels`` or ``selected`` that move a row) therefore
    continues exactly as the saved Sim would have. A saved row restored onto another row keeps its installed
    values and episode until its next draw, which uses the destination row's identity (each row's identity,
    ``env_ids``, is its row index), so it draws other values than the saved row would have.

    :meth:`Options.attach` makes the handle; users get it from ``sim.solver('randomize')``.

    Parameters
    ----------
    sim : Sim
        The simulation the switch is attached to.
    options : Options
        The attached switch.
    config : RandomizeConfig
        The configuration :meth:`Options.config` declared on the model.
    """

    topic = 'randomize'
    OPERATORS = MappingProxyType({})
    # Declared record fields that name the environment of a row. The step refuses two rows with one identity,
    # so a clone or a restore that moves a row onto another keeps the destination row's own value
    # (checkpoint_step_extension.identity_fields).
    IDENTITY = (_PREFIX + 'env_ids',)

    def __init__(self, sim, options, config):
        super().__init__(sim, options)
        self._config = config
        self.fields = _unpacked_fields(config)

    @property
    def config(self) -> RandomizeConfig:
        """The randomization configuration declared on the model."""
        return self._config

    def _record(self):
        """Full-batch copies of the packed record fields, by their declared names."""
        state = step_extension.read_state(self._sim, self.topic)
        return {spec.name: np.array(state[spec.name]) for spec in self._config.fields}

    def _unpacked(self, record=None):
        record = self._record() if record is None else record
        pairs = record[_PREFIX + 'counts'].view(np.uint32).astype(np.uint64)
        return self._config.unpack(record, env_ids=record[_PREFIX + 'env_ids'].view(np.uint32),
                                   episodes=record[_PREFIX + 'episodes'].view(np.uint32),
                                   counts=pairs[:, 0] | (pairs[:, 1] << np.uint64(32)))

    def _store(self, record):
        attach.write_state(self._sim, **attach.qualified(self._sim, self.topic, record))

    def _next_episodes(self, ids, record=None):
        """One more than the episode the record holds for rows ``ids`` (wrapping at ``2**32``)."""
        record = self._record() if record is None else record
        stored = record[_PREFIX + 'episodes'].view(np.uint32)[ids]
        return (stored.astype(np.uint64) + 1).astype(np.uint32)

    def draw(self, env_ids: Sequence[int] | np.ndarray | None = None, *, episode: Any = None) -> None:
        """Draw new values for the given rows and install them for the following steps.

        Parameters
        ----------
        env_ids : sequence of int, optional
            Rows to draw; default all.
        episode : int or (len(env_ids),) ints, optional
            The episode to draw. Default: one more than the episode the row's record holds, so calls
            without a reset in between give new values. With ``Options(on_reset=False)`` a reset puts the
            row's episode back to 0, so the default after a reset is episode 1 each time; pass ``episode``
            to get new values then. The draw is addressed by the row's own identity (its row index), also for a
            row whose record was restored or cloned from another row.

        Raises
        ------
        InvalidArgumentError
            Bad ``env_ids`` or ``episode``, or a draw whose body values are not finite or not positive in the
            Sim dtype; the message names the rows and nothing is written (also a ValueError).
        InvalidTypeError, OutOfRangeError
            Bad ``env_ids`` or ``episode``.
        """
        from neuron_sim.errors import InvalidArgumentError
        ids = _rows(self._sim, env_ids)
        record = self._record()
        if episode is None:
            episodes = self._next_episodes(ids, record)
        else:
            episodes = _episodes(episode, len(ids), InvalidArgumentError)
        packed = self._checked_draw(ids, episodes, "sim.solver('randomize').draw", 'nothing was written')
        self._install(ids, packed, record)

    def _checked_draw(self, ids, episodes, function, outcome):
        """The packed draw of rows ``ids`` for ``episodes``, refused when a row's body values are bad.

        Nothing is written. ``function`` and ``outcome`` name the caller and what was left alone in the
        ``InvalidArgumentError`` message.
        """
        from neuron_sim.errors import InvalidArgumentError
        packed = _packed_draw(self._config, ids, episodes)
        bad = np.asarray(packed[_PREFIX + 'bad'], dtype=bool)
        if bad.any():
            raise InvalidArgumentError(
                f'{function}: the body ranges give a non-finite or non-positive mass or '
                f'inertia in {np.dtype(self._config.dtype).name} for env_ids {ids[bad].tolist()} '
                f'(episodes {episodes[bad].tolist()}); {outcome}')
        return packed

    def _install(self, ids, packed, record=None):
        """Write a draw made by :meth:`_checked_draw` into the record rows ``ids``."""
        record = self._record() if record is None else record
        for name, value in packed.items():
            record[name][ids] = value
        record[_PREFIX + 'selected'][ids] = False
        record[_PREFIX + 'apply'][ids] = False
        self._store(record)

    def reset(self, env_ids: Sequence[int] | np.ndarray | None = None) -> None:
        """Draw a new episode for the given rows: the same as :meth:`draw` without ``episode``.

        Parameters
        ----------
        env_ids : sequence of int, optional
            Rows to draw; default all.

        Raises
        ------
        InvalidArgumentError, InvalidTypeError, OutOfRangeError
            Bad ``env_ids``.
        """
        self.draw(env_ids)

    def read(self, *fields: str, env_ids: Sequence[int] | np.ndarray | None = None) -> dict[str, np.ndarray]:
        """Return copies of record fields by name (default every field), rows ``env_ids`` (default all).

        Parameters
        ----------
        *fields : str
            Record field names (see the class docstring); none means every field.
        env_ids : sequence of int, optional
            Rows to read, in the order given; default all.

        Returns
        -------
        dict of str to numpy.ndarray
            One ``(len(env_ids), ...)`` copy per field.

        Raises
        ------
        FieldError
            Unknown field name; the message lists the fields (also a ValueError).
        """
        from neuron_sim.errors import FieldError, unknown
        names = tuple(dict.fromkeys(fields)) or tuple(self.fields)
        for name in names:
            if name not in self.fields:
                raise FieldError(unknown('randomize field', name, self.fields))
        ids = self._sim._env_ids(env_ids, explain=True)
        batch = self._unpacked()
        return {name: np.array(getattr(batch, name)[ids]) for name in names}

    def save(self, path: str | PathLike[str]) -> None:
        """Write the random streams of every row (address, progress and last draw) to an ``.npz`` file.

        The file holds named arrays only, no pickled objects, and the configuration it belongs to; it is
        written to ``path`` exactly as given.

        Parameters
        ----------
        path : str or os.PathLike
            The file to write.
        """
        from neuron_sim.io.randomization.randomization_restart import save_randomization
        from neuron_sim.io.randomization.randomize_step.static import STATE
        batch = self._unpacked()
        current = {name: getattr(batch, name) for name in STATE}
        archive = save_randomization(current, material=self._config.material, inertia=self._config.inertia,
                                     ranges=self._config.ranges)
        with open(os.fspath(path), 'wb') as handle:
            np.savez(handle, **archive)

    def restore(self, path: str | PathLike[str]) -> None:
        """Restore the rows saved by :meth:`save` into the rows with the same identity, and their episodes.

        The installed tables come back as saved; no random numbers are drawn. Rows the file does not hold keep
        their values.

        Parameters
        ----------
        path : str or os.PathLike
            A file written by :meth:`save` on a Sim with the same configuration.

        Raises
        ------
        StateError
            The file was not written by :meth:`save` (another kind of file, or a damaged one), belongs to
            another configuration, seed or channel, or holds unknown rows (also a ValueError). Nothing changes.
        FileNotFoundError
            The file does not exist.
        """
        import zipfile
        import zlib
        from neuron_sim.errors import StateError
        from neuron_sim.io.randomization.randomization_restart import restore_randomization
        from neuron_sim.io.randomization.randomize_step.static import STATE
        foreign = "randomize restore: the file was not written by sim.solver('randomize').save"
        try:
            archive = np.load(os.fspath(path), allow_pickle=False)
        except FileNotFoundError:
            raise
        except (ValueError, OSError, EOFError, zipfile.BadZipFile, zlib.error) as error:
            raise StateError(f'{foreign}: {error}') from None
        if not isinstance(archive, np.lib.npyio.NpzFile):
            raise StateError(f'{foreign}: it holds one array, not named arrays')
        try:
            with archive:
                arrays = {name: archive[name] for name in archive.files}
        except (ValueError, OSError, EOFError, zipfile.BadZipFile, zlib.error) as error:
            raise StateError(f'{foreign}: {error}') from None
        record = self._record()
        batch = self._unpacked(record)
        current = {name: getattr(batch, name) for name in STATE}
        try:
            restored = restore_randomization(arrays, material=self._config.material, inertia=self._config.inertia,
                                             ranges=self._config.ranges, current=current)
            packed = self._config.pack({**restored, 'applied': batch.applied, 'bad': batch.bad})
        except ValueError as error:
            raise StateError(f'randomize restore: {error}') from None
        record.update(packed)
        self._store(record)
