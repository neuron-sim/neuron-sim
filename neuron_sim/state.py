"""Save and restore the state of a Sim: to a file or to a State object in memory.

A saved state holds, for every environment of a Sim:

- the integration state of the rigid model: ``time``, ``qpos``, ``qvel``, ``act``, ``qacc_warmstart``,
  ``ctrl``, ``qfrc_applied``, ``xfrc_applied``, ``eq_active``, ``mocap_pos`` and ``mocap_quat``;
- the declared state of every attached topic (the fields its Options keep from one step to the next).

Everything else (positions of bodies, contacts, constraint forces, sensors) is rebuilt by ``forward`` when a
state is restored. Restoring needs a Sim built from the same model, with the same dtype and the same attached
Options: the file holds a digest of the model and of the Options, not the model itself. Steps taken after a
restore give bitwise the same results as steps taken after the save. This works on all three devices: "cpu",
"simulator" and "trainium". MuJoCo ``history`` and ``userdata`` are not covered; a Sim whose model has them
cannot be saved or restored. Render inputs (texture coordinates, materials) and the state of render terms
(exposure, temporal history) are not saved either: a restore keeps the Sim's own, so images rendered after a
restore can differ from those rendered after the save. Physics and topic state are not affected.

The file also records the structure of the model: the names of its bodies, joints, geoms, sites, tendons,
actuators, equalities, cameras and sensors, and how they connect. With ``remap=True``, ``restore`` uses it to
restore into a model whose named elements were re-ordered (the integration state only, no topic state).

The usual entry points are the Sim methods::

    sim.save("checkpoint.bin")          # to a file
    sim.restore("checkpoint.bin")
    state = sim.get_state()             # in memory
    sim.set_state(state)
    copy = ns.load("checkpoint.bin", like=sim)   # a new Sim with the saved state

File format: one JSON header line, then each field's bytes in header order (C order), then a 32-byte SHA-256
digest. ``State.save`` and ``Sim.save`` write version 3: its header holds the format version, the model digest,
the number of environments, the field list (name, dtype, shape), the declarations of the attached Options, the
row labels and the ``structure`` record of the model; the digest covers the header and the fields. Files of
versions 1 and 2 (no structure record; in version 1 the digest covers the fields only) are still read.
``State.save`` and ``Sim.save`` write the same bytes; either file can be read by ``Sim.restore`` and
``State.load``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from neuron_sim.sim import Sim

__all__ = ["State", "save", "restore", "get_state", "set_state", "load"]

PathLike = str | os.PathLike

_DIGEST_SIZE = hashlib.sha256().digest_size
_VERSIONS = (1, 2, 3)
_DTYPE_KINDS = "biuf"
_STATE_FILE = "state.bin"

_SAME_SETUP = ("the file must come from a Sim with the same model, the same dtype and the same attached "
               "Options")
_NOT_A_STATE = "the file was not written by Sim.save or State.save"
_DAMAGED = "the file is damaged or truncated; save it again"
_HISTORY = "MuJoCo history and userdata are not covered by saved states; remove them from the model"
_SAVE_IDS = "labels must hold one unique nonnegative integer per environment of the Sim"
_RESTORE_IDS = ("labels must hold one unique nonnegative integer per environment of this Sim, and every "
                "restored environment's identity must be in the file (pass selected to restore fewer rows)")
_SELECTED = "selected must be a boolean mask with one entry per environment of this Sim"
_REMAP = ("remap=True needs a file saved by this version, a model with the same named elements and the same "
          "connections in any order, and no topic state")


class State:
    """A snapshot of every environment of a Sim, held in memory.

    It holds the integration state of the rigid model plus the declared state of every attached topic, in the
    same format as the files ``Sim.save`` writes. A State is immutable: its arrays are read-only views of its
    payload. Get one with ``sim.get_state()`` or ``State.load(path)``; put it back with ``sim.set_state(state)``.
    Putting it back needs a Sim with the same model, the same dtype and the same attached Options.

    Parameters
    ----------
    payload : bytes
        The bytes of a state file (``to_bytes`` of another State, or the content of a file written by
        ``Sim.save`` or ``State.save``). ``bytearray`` and ``memoryview`` are accepted and copied.

    Raises
    ------
    InvalidTypeError
        ``payload`` is not bytes-like (also a TypeError).
    StateError
        ``payload`` is not a well-formed state: bad header, wrong length or wrong digest (also a ValueError).

    Examples
    --------
    >>> state = sim.get_state()
    >>> state.arrays["qpos"].shape
    (16, 28)
    >>> sim.step(100)
    >>> sim.set_state(state)          # back to where it was
    """

    __slots__ = ("_payload", "_nenv", "_layout", "_arrays")

    def __init__(self, payload: bytes | bytearray | memoryview) -> None:
        if not isinstance(payload, (bytes, bytearray, memoryview)):
            from neuron_sim.errors import InvalidTypeError

            raise InvalidTypeError(f"a State is built from bytes; got {type(payload).__name__}. "
                                   "Use sim.get_state() or State.load(path)")
        payload = bytes(payload)
        self._nenv, self._layout = _parse(payload)
        self._payload = payload
        self._arrays: Mapping[str, np.ndarray] | None = None

    @property
    def nenv(self) -> int:
        """Number of environments (rows) the state holds."""
        return self._nenv

    @property
    def fields(self) -> tuple[str, ...]:
        """Names of the saved fields, in file order."""
        return tuple(name for name, _, _, _ in self._layout)

    @property
    def arrays(self) -> Mapping[str, np.ndarray]:
        """Every saved field as a read-only array with the environment axis first, keyed by name.

        The arrays are views of the payload, decoded on first access. Copy one (``np.array(...)``) to change it.
        """
        if self._arrays is None:
            arrays = {}
            for name, dtype, shape, offset in self._layout:
                count = math.prod(shape)
                if count:
                    array = np.frombuffer(self._payload, dtype=dtype, count=count, offset=offset).reshape(shape)
                else:
                    array = np.empty(shape, dtype=dtype)
                array.flags.writeable = False
                arrays[name] = array
            self._arrays = MappingProxyType(arrays)
        return self._arrays

    def __getitem__(self, name: str) -> np.ndarray:
        """The read-only array of one saved field.

        Raises
        ------
        UnknownNameError
            ``name`` is not a saved field; the message lists the saved fields (also a KeyError).
        """
        arrays = self.arrays
        if not isinstance(name, str) or name not in arrays:
            from neuron_sim.errors import UnknownNameError, unknown

            raise UnknownNameError(unknown("state field", name, self.fields))
        return arrays[name]

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name in self.arrays

    def __iter__(self) -> Iterator[str]:
        return iter(self.fields)

    def to_bytes(self) -> bytes:
        """The payload: exactly the bytes of the state file ``save`` would write."""
        return self._payload

    @classmethod
    def from_bytes(cls, payload: bytes | bytearray | memoryview) -> State:
        """Build a State from the bytes of a state file.

        Parameters
        ----------
        payload : bytes, bytearray or memoryview
            The whole content of a state file, as ``State.to_bytes`` or ``Sim.save`` wrote it.

        Returns
        -------
        State
            The state.

        Raises
        ------
        InvalidTypeError
            ``payload`` is not bytes-like.
        StateError
            ``payload`` is not a well-formed state.
        """
        return cls(payload)

    def save(self, path: PathLike) -> None:
        """Write the state to a file; ``Sim.restore(path)`` and ``State.load(path)`` read it back.

        An existing file is replaced.

        Parameters
        ----------
        path : str or os.PathLike
            The file to write.
        """
        Path(path).write_bytes(self._payload)

    @classmethod
    def load(cls, path: PathLike) -> State:
        """Read a state file written by ``Sim.save`` or ``State.save``.

        Parameters
        ----------
        path : str or os.PathLike
            The file to read.

        Returns
        -------
        State
            The state.

        Raises
        ------
        FileNotFoundError
            ``path`` does not exist.
        StateError
            The file is not a well-formed state.
        """
        return cls(Path(path).read_bytes())

    def __repr__(self) -> str:
        return f"State(nenv={self._nenv}, fields={len(self._layout)})"


def _parse(payload: bytes) -> tuple[int, tuple[tuple[str, np.dtype, tuple[int, ...], int], ...]]:
    """Check a state payload; return nenv and, per field, (name, dtype, shape, byte offset in payload)."""
    from neuron_sim.errors import StateError

    def malformed(reason: str) -> StateError:
        return StateError(f"not a neuron_sim state file: {reason}")

    line, separator, rest = payload.partition(b"\n")
    if not separator:
        raise malformed("the header line is missing")
    try:
        header = json.loads(line.decode("utf-8"))
    except ValueError as error:
        raise malformed(f"the header is not JSON ({error})") from None
    if not isinstance(header, dict):
        raise malformed("the header is not a JSON object")
    version = header.get("version")
    if type(version) is not int or version not in _VERSIONS:
        raise malformed(f"unknown version {version!r}")
    if not isinstance(header.get("model"), str):
        raise malformed("the model digest is missing")
    nenv = header.get("nenv")
    if type(nenv) is not int or nenv < 0:
        raise malformed("nenv must be a nonnegative integer")
    fields = header.get("fields")
    if not isinstance(fields, list) or not fields:
        raise malformed("the field list is missing or empty")
    if version == 3 and not isinstance(header.get("structure"), dict):
        raise malformed("the structure record is missing")
    if version != 3 and "structure" in header:
        raise malformed(f"a version {version} header has no structure record")

    layout = []
    names = set()
    offset = len(line) + len(separator)
    for entry in fields:
        if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
            raise malformed("every field needs a name")
        name = entry["name"]
        if name in names:
            raise malformed(f"field {name!r} appears twice")
        names.add(name)
        try:
            dtype = np.dtype(entry["dtype"]) if isinstance(entry.get("dtype"), str) else None
        except (TypeError, ValueError):
            dtype = None
        if dtype is None or dtype.kind not in _DTYPE_KINDS:
            raise malformed(f"field {name!r} has an unknown dtype")
        shape = entry.get("shape")
        if (not isinstance(shape, list) or not shape
                or any(type(size) is not int or size < 0 for size in shape)):
            raise malformed(f"field {name!r} has an invalid shape")
        if shape[0] != nenv:
            raise malformed(f"field {name!r} does not have one row per environment")
        shape = tuple(shape)
        layout.append((name, dtype, shape, offset))
        offset += dtype.itemsize * math.prod(shape)

    if len(payload) != offset + _DIGEST_SIZE:
        raise malformed(f"expected {offset + _DIGEST_SIZE} bytes, got {len(payload)}")
    # Version 2 and 3 headers are covered by the digest as well; version 1 digests cover the arrays only.
    checksum = hashlib.sha256(line + separator if version >= 2 else b"")
    checksum.update(memoryview(payload)[len(line) + len(separator):offset])
    if checksum.digest() != payload[offset:]:
        raise malformed("the digest does not match the content")
    return nenv, tuple(layout)


def _hint(error: ValueError, *, restoring: bool) -> str:
    """What to do about a ValueError of the checkpoint functions."""
    text = str(error)
    if getattr(error, "remap", False):
        return _REMAP
    if "history" in text or "userdata" in text:
        return _HISTORY
    if "identit" in text:
        return _RESTORE_IDS if restoring else _SAVE_IDS
    if "selected" in text:
        return _SELECTED
    if "device" in text:
        return 'use device "cpu", "simulator" or "trainium"'
    if not restoring:
        return "this Sim cannot be saved"
    if "corrupt" in text:
        return _DAMAGED
    if isinstance(error, (json.JSONDecodeError, UnicodeDecodeError)) or "invalid archive header" in text:
        return _NOT_A_STATE
    return _SAME_SETUP


def _is_package_error(error: BaseException) -> bool:
    """True for errors the package already raises with their own class and help (they pass unchanged)."""
    from neuron_sim.errors import Error

    return isinstance(error, Error)


def _state_error(error: ValueError, *, restoring: bool) -> Exception:
    """The StateError that replaces a ValueError of the checkpoint functions."""
    from neuron_sim.errors import StateError

    text = str(error) or type(error).__name__
    return StateError(f"{text}; {_hint(error, restoring=restoring)}")


def save(sim: Sim, path: PathLike, *, labels: Sequence[int] | np.ndarray | None = None) -> None:
    """Save the state of every environment of ``sim`` to the file ``path``.

    What is saved: the integration state of the rigid model (``time``, ``qpos``, ``qvel``, ``act``,
    ``qacc_warmstart``, ``ctrl``, ``qfrc_applied``, ``xfrc_applied``, ``eq_active``, ``mocap_pos``,
    ``mocap_quat``) plus the declared state of every attached topic. Kinematics, contacts and sensors are not
    saved; ``restore`` rebuilds them. The file also records the structure of the model (see ``restore``,
    ``remap``). Works on "cpu", "simulator" and "trainium". MuJoCo ``history`` and ``userdata`` are not
    covered. An existing file is replaced.

    Parameters
    ----------
    sim : Sim
        The batch to save. It is not changed.
    path : str or os.PathLike
        Where to write the file.
    labels : sequence of int, optional
        Stable identities for the saved rows, one unique nonnegative integer per environment, in row order.
        They label rows; they do not select them (every row is saved). ``restore`` maps rows by these
        identities. Default: no identities, rows are matched by position. (Unlike the ``env_ids`` of
        ``read``, ``write`` and ``reset``, these are not row indices.)

    Raises
    ------
    StateError
        ``labels`` is not one unique nonnegative integer per environment, or the model has MuJoCo history or
        userdata (also a ValueError).
    """
    from neuron_sim.io.checkpoint import checkpoint_step_extension

    try:
        checkpoint_step_extension.save_state(sim, path, env_ids=labels, structure=True)
    except ValueError as error:
        if _is_package_error(error):
            raise
        raise _state_error(error, restoring=False) from error


def restore(sim: Sim, path: PathLike, *, labels: Sequence[int] | np.ndarray | None = None,
            selected: Sequence[bool] | np.ndarray | None = None, remap: bool = False) -> None:
    """Restore the environments of ``sim`` from a file written by ``Sim.save`` or ``State.save``.

    ``sim`` must be built from the same model, with the same dtype and the same attached Options as the Sim that
    was saved (the file holds a digest of both, not the model). Restored rows run ``forward``, so their
    kinematics, contacts and sensors match the saved state; steps taken afterwards give bitwise the same results
    as steps taken after the save. Rows that are not restored keep their state and are not recomputed. Nothing
    changes if the call raises. Works on "cpu", "simulator" and "trainium". MuJoCo ``history`` and ``userdata``
    are not covered. Render inputs and render term state are not in the file: the Sim keeps its own. The path
    traced frame of the render topic (``Options.pathtrace`` with ``every >= 1``) is marked stale for the
    restored rows: ``Camera.render(mode='pathtrace')`` renders anew, and their temporal history starts again.

    Parameters
    ----------
    sim : Sim
        The batch to restore into.
    path : str or os.PathLike
        The state file.
    labels : sequence of int, optional
        The identity of each row of ``sim``, one unique nonnegative integer per environment, in row order. Row
        ``i`` receives the saved row whose identity (the ``labels`` given to ``save``) is ``labels[i]``.
        Default: identities ``0 .. nenv - 1``; a file saved without identities is matched by position.
        A saved row restored onto another row keeps each row's own environment identity (cloth and FEM
        ``env_id``, the randomize record's ``env_ids``): the randomize values and episode come from the saved
        row, but the row's next draw (a reset with ``on_reset``, ``sim.solver('randomize').draw``) uses the
        destination row's identity, so it differs from the draw the saved Sim would have made.
    selected : sequence of bool, optional
        A ``(nenv,)`` boolean mask in row order: only rows where it is True are restored. Default: all rows.
        This, not ``labels``, chooses which rows change.
    remap : bool, optional
        Restore a file saved from a model whose bodies, joints, actuators and other named elements were
        re-ordered. Every element must still exist with the same name and the same connections; the saved
        columns are then put in the order of ``sim``'s model. Only the layout is compared, not physics
        parameters: a model that differs only in them (another timestep, say) restores with no re-ordering.
        Topic state cannot be remapped, so neither the file nor ``sim`` may hold any. The file must be version
        3 (written by this version). When the model is unchanged, ``remap`` makes no difference. Default False.

    Raises
    ------
    FileNotFoundError
        ``path`` does not exist.
    InvalidTypeError
        ``remap`` is not a bool (also a TypeError).
    StateError
        The file does not match ``sim`` (other model, dtype or Options; with ``remap``, other element names or
        connections), is damaged, or ``labels`` / ``selected`` do not fit (also a ValueError).
    """
    from neuron_sim.io.checkpoint import checkpoint_step_extension

    _check_remap(remap)
    try:
        checkpoint_step_extension.restore_state(sim, path, env_ids=labels, selected=selected, remap=bool(remap))
    except ValueError as error:
        if _is_package_error(error):
            raise
        raise _state_error(error, restoring=True) from error
    _stale_frames(sim, selected)
    sim._restored_hooks(selected)


def _stale_frames(sim: Sim, selected) -> None:
    """Mark the path traced frame store of the render topic stale for the restored rows (all when no mask).

    The restore changed the state without a step, so the latest frame shows the state before it; see
    ``Frames.stale``. Does nothing when the render topic is not attached.
    """
    render = getattr(sim, "_solvers", {}).get("render")
    frames = getattr(render, "pathtrace", None)
    if frames is None:
        return
    rows = None if selected is None else np.flatnonzero(np.asarray(selected, dtype=bool).reshape(-1))
    frames.stale(rows)


def _check_remap(remap: object) -> None:
    """Refuse a ``remap`` that is not a bool."""
    if not isinstance(remap, (bool, np.bool_)):
        from neuron_sim.errors import InvalidTypeError

        raise InvalidTypeError(f"remap must be True or False; got {type(remap).__name__}")


def get_state(sim: Sim) -> State:
    """Capture the state of every environment of ``sim`` in memory.

    The State holds the same content as a file written by ``save``: the integration state of the rigid model
    plus the declared state of every attached topic. ``set_state`` puts it back into a Sim with the same model,
    dtype and attached Options. Works on "cpu", "simulator" and "trainium". MuJoCo ``history`` and ``userdata``
    are not covered.

    Raises
    ------
    StateError
        The model has MuJoCo history or userdata (also a ValueError).
    """
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / _STATE_FILE
        save(sim, path)
        return State(path.read_bytes())


def set_state(sim: Sim, state: State, *, labels: Sequence[int] | np.ndarray | None = None,
              selected: Sequence[bool] | np.ndarray | None = None, remap: bool = False) -> None:
    """Put a State back into ``sim``.

    ``sim`` must be built from the same model, with the same dtype and the same attached Options as the Sim the
    state came from. ``labels`` and ``selected`` work as in ``restore``: ``labels`` gives the identity of each
    row of ``sim`` (a State from ``get_state`` has positional identities ``0 .. nenv - 1``), and ``selected`` is a
    ``(nenv,)`` boolean mask of the rows to restore. Restored rows run ``forward``; the others are untouched.
    ``remap=True`` puts a state of a model with re-ordered named elements back, as in ``restore``. Works on
    "cpu", "simulator" and "trainium". As with ``restore``, the path traced frame of the render topic is marked
    stale for the restored rows.

    Raises
    ------
    InvalidTypeError
        ``state`` is not a State, or ``remap`` is not a bool (also a TypeError).
    StateError
        The state does not match ``sim``, or ``labels`` / ``selected`` do not fit (also a ValueError).
    """
    if not isinstance(state, State):
        from neuron_sim.errors import InvalidTypeError

        raise InvalidTypeError("set_state takes a State from sim.get_state() or State.load(path); "
                               f"got {type(state).__name__}")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / _STATE_FILE
        path.write_bytes(state.to_bytes())
        restore(sim, path, labels=labels, selected=selected, remap=remap)


def load(path: PathLike, *, like: Sim) -> Sim:
    """A new Sim with the model, device, dtype and attached Options of ``like`` and the state saved in ``path``.

    ``like`` is not changed, and the new Sim shares no state storage with it: stepping or writing one never
    changes the other. The same as ``like.fork(path)``. The reset counts that reset policies see are not in
    the file; the new Sim starts from the counts of ``like`` (see ``Sim.reset``).

    Parameters
    ----------
    path : str or os.PathLike
        A file written by ``Sim.save`` or ``State.save`` from a Sim with the same model, dtype and attached
        Options as ``like``, and as many environments.
    like : Sim
        The Sim whose model, device, dtype, batch size and attached Options the new Sim takes.

    Raises
    ------
    InvalidTypeError
        ``like`` is not a Sim (also a TypeError).
    FileNotFoundError
        ``path`` does not exist.
    StateError
        The file does not match ``like`` or is damaged (also a ValueError).

    Examples
    --------
    >>> sim.save("checkpoint.bin")
    >>> branch = ns.load("checkpoint.bin", like=sim)
    >>> branch.step(100)                  # sim is unchanged
    """
    from neuron_sim.sim import Sim

    if not isinstance(like, Sim):
        from neuron_sim.errors import InvalidTypeError

        raise InvalidTypeError(f"load takes the Sim to copy the setup from as like=; got {type(like).__name__}")
    return like.fork(path)
