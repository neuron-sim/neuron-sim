"""Explicit cable frame binding for a public Sim.

The public route is sim.attach(ns.cable.Options(...)) and sim.solver('cable'), whose write binds
each next frame. enable(sim, target, bindings, **controls) is the lower-level function: it declares
the same advance on a Sim with nothing else attached and returns the Cable frame owner instead of a
solver handle. Call cable.prepare(new_target, **controls) before a sim.step() to bind a new grid or new
controls; a step that no prepare preceded binds the next frame from the last commit itself, on every device, as
the public route does (``Cable.before_step``, which ``Sim.step`` calls). A new grid owns its own payout lengths.
"""

from copy import copy, deepcopy
from functools import partial
from types import SimpleNamespace

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import plan, step_extension
from neuron_sim.runtime.device_names import canonical
from neuron_sim.runtime.layout import FieldSpec
# cable_step_entry builds NKI kernels, so it is imported by the functions that bind or unpack a frame: this module,
# cable_resident and their host helpers import on every device, without the toolchain.
from neuron_sim.cable.core import cable_resident as resident
from neuron_sim.cable.core import cable_step_state as schema

OPERATOR = Operator(
    name="step_cable",
    summary="Cable frame binding for a public Sim: enable the cable step, prepare frames and read snapshots.",
    reference=(),
    kernel=(),
    static=(),
    host=("extension", "Cable", "enable"),
    device_entry=None,
    status="chip",
    internal=False,
)


def _host_only(*args, **kwargs):
    raise NotImplementedError('cable: the selected step variants run on device "simulator" only')


def extension(model, *, device='sim', variants=None, state=()):
    """Declare only static capacities, not a batch or its controls; ``state`` adds further declared fields: the
    added step state of the selected operators. On trainium the resident program reads only those of the variants
    it takes (``cable_resident.VARIANTS``: ``cable_transported`` for ``transport``) and writes none: the batch
    carries the others for the host terms that do (``cable.solver._RESIDENT_ADDED`` says which)."""
    from neuron_sim.cable.core import cable_step_entry as entry
    device = canonical(device)
    dims = schema.dimensions(model)
    cables, size = int(dims.ncable), int(dims.capacity)
    if cables < 1 or size < 2:
        raise ValueError('expected at least one cable and two node slots')
    nodes = (cables, size)
    shapes = {'old_ids': (*nodes, 8), 'old': (*nodes, 15), 'new_ids': (*nodes, 8), 'initial': (*nodes, 15),
              'keys': (cables, 3), 'materials': (cables, 5), 'dt': nodes, 'masks': (*nodes, 2),
              'controls': (*nodes, 14), 'supports': (cables, 2, 4),
              'restored': (*nodes, 15), 'diagnostics': (*nodes, 15)}
    integers = {'old_ids', 'new_ids', 'keys', 'masks', 'supports'}
    extra = tuple(state)
    state = tuple(FieldSpec(name, shape, 'int' if name in integers else 'real', 'advance', name)
                  for name, shape in shapes.items())
    if device == 'trn':
        state = tuple(spec for spec in state if spec.name in resident.BINDING.reads)
        if variants:
            # only the variants the resident program takes (cable_resident.VARIANTS): it reads their added fields
            variants = resident.check_variants(variants)
            binding = resident.binding(variants)
            implementation = plan.Implementation(binding, _host_only, partial(entry.build, variants=variants),
                                                 build_resident=partial(resident.build_resident, variants=variants))
            return step_extension.StepExtension(binding, 'advance', state=state + extra,
                                                implementation=implementation)
        return step_extension.StepExtension(resident.BINDING, 'advance', state=state + extra)
    state += extra
    if variants:
        build = partial(entry.build, variants=dict(variants))
        binding = entry.binding(variants)
        implementation = plan.Implementation(binding, _host_only, build)
        return step_extension.StepExtension(binding, 'advance', state=state, implementation=implementation)
    return step_extension.StepExtension(entry.BINDING, 'advance', state=state)


def _inputs(sim, target, bindings, previous, controls):
    from neuron_sim.cable.core import cable_step_entry as entry
    if len(target['arc']) != sim._data.nenv:
        raise ValueError('cable environment count must match Sim')
    packed = entry.bind(sim._model, target, bindings, sim._model.opt.timestep, previous=previous, **controls)
    return {name: getattr(packed, name).copy() for name in entry.BINDING.reads}


# Batch fields that hold the bound frame: its identities (``new_ids``, ``supports``), its packed state
# (``initial``) and its payout (``controls``). They are declared step state, so Sim.clone, Sim.set_state,
# Sim.restore and ns.load move them with the row.
_IDS = ('new_ids', 'supports')
_BOUND = _IDS + ('initial', 'controls')


def _identity(digits):
    """Signed int64 identities from the three 21-bit digits of ``cable_remesh._digits`` (last axis)."""
    low, middle, high = np.moveaxis(np.asarray(digits).astype(np.int64), -1, 0)
    return low | (middle << 21) | (high << 42)


def _bound_target(template, new_ids, supports, initial=None, controls=None):
    """The bound frame's target, decoded from the batch fields that ``cable_step_entry.bind`` packed from it.

    Identities, reverse and fixed flags come from ``new_ids``, endpoints and moving supports from
    ``supports``; ``endpoint_fixed`` is the fixed flag of each endpoint node. With ``initial`` and ``controls``
    the node and segment state and the payout ``length`` come from the batch too, so every field ``bind``
    reads is the row's own; without them those fields are the template's (``entry.unpack`` replaces them).
    The step outputs, which ``bind`` does not read, and the dtypes come from ``template``. So a row copied or
    restored by the Sim carries its own bound grid, whatever the host-held target says.
    """
    node_id = _identity(new_ids[..., 4:7])
    fixed = new_ids[..., 7] != 0
    endpoint_id = _identity(supports[..., :3])
    hit = (node_id[..., None, :] == endpoint_id[..., None]) & (endpoint_id[..., None] >= 0)
    values = dict(cable_id=_identity(new_ids[..., 0, :3]), reverse=new_ids[..., 0, 3] != 0, node_id=node_id,
                  fixed=fixed, endpoint_id=endpoint_id, moving=supports[..., 3] != 0,
                  endpoint_fixed=(hit & fixed[..., None, :]).any(axis=-1))
    if initial is not None:
        segments = initial[..., :-1, :]
        values.update(arc=initial[..., 0], position=initial[..., 1:4], velocity=initial[..., 4:7],
                      reference_length=segments[..., 7], mass=segments[..., 8], momentum=segments[..., 9:12],
                      plastic_stretch=segments[..., 12], internal_extension=segments[..., 13],
                      temperature=segments[..., 14], length=controls[..., :-1, 10])
    result = {name: np.array(value, copy=True) for name, value in template.items()}
    result.update({name: np.array(value, dtype=template[name].dtype, order='C', copy=True)
                   for name, value in values.items()})
    return result


class Cable:
    """Per-Sim frame owner. Only the launcher commits restored and diagnostics.

    The bound frame is read back from the batch rows (``_bound``), not from the host-held target, so rows
    that ``Sim.clone``, ``Sim.set_state``, ``Sim.restore`` or ``ns.load`` replaced keep the grid they carry.
    On trainium the host-held target of the resident frames is used instead while no row can have been
    replaced since this owner bound it (``_held_target``), so binding a frame from it reads nothing back.

    The controls are held on the host, not in a saved state: after a restore, ``set_state``, fork or load
    (``restored_rows``), and after ``Sim.reset`` (``reset_rows``), the next step binds those rows with this owner's
    controls, on every device (``before_step``).
    """

    topic = 'cable'

    def __init__(self, sim, target, bindings, controls, frames=None):
        self._sim = sim
        self._frames = frames
        self._stored = step_extension.qualified_names(sim, 'cable')
        self._pending = self._commit()
        if frames is not None:
            self._hold()
            return
        self._bindings = bindings
        self._controls = deepcopy(controls)
        self._target = {name: value.copy() for name, value in target.items()}

    @property
    def _sim(self):
        return self._owner

    @_sim.setter
    def _sim(self, sim):
        """Bind the owner to ``sim``. Rebinding (``Sim.fork`` binds a copy to the branch) keeps whether the frame
        has advanced since the last bind: the pending commit becomes the branch's own array when it had not,
        and no array when it had, so the copy never holds the template's commit."""
        rebind = '_owner' in self.__dict__ and sim is not self._owner
        waiting = rebind and self._pending is self._commit()
        self._owner = sim
        if rebind:
            self._pending = self._commit() if waiting else None

    def __copy__(self):
        """A copy with its own frame state, so preparing frames on a ``Sim.fork`` branch never changes this one.

        ``Sim.fork`` binds the copy to the branch. The resident frames (trainium) are copied as well as the
        target and controls of the host path. Binding it keeps whether the frame had advanced (see ``_sim``).
        """
        clone = object.__new__(type(self))
        clone.__dict__.update(self.__dict__)
        if self._frames is not None:
            clone._frames = copy(self._frames)
        if '_target' in self.__dict__:
            clone._target = {name: value.copy() for name, value in self._target.items()}
        if '_controls' in self.__dict__:
            clone._controls = deepcopy(self._controls)
        return clone

    def _field(self, name):
        return self._stored.get(name, name)

    def _commit(self, data=None):
        """The commit array of ``data`` (default the owner's batch); its identity tells whether a step ran."""
        data = self._sim._data if data is None else data
        name = self._field('restored')
        return data.tensors[name] if self._frames is not None else getattr(data, name)

    def cloned(self, src, dst, previous):
        """Take in a ``Sim.clone`` that made rows ``dst`` copies of rows ``src`` (``previous``: the batch before).

        The host-held controls and target of those rows follow their source, so the next ``prepare`` binds a
        destination row with its source's settings. A frame that had not advanced before the copy still has not:
        the copy replaces the host batch arrays, so the pending commit becomes the new one.
        """
        if self._pending is self._commit(previous):
            self._pending = self._commit()
        if self._frames is not None:
            self._frames.cloned(src, dst)
            return
        self._controls = resident._copy_control_rows(self._controls, self._sim._data.nenv, src, dst)
        self._target = resident._copy_rows(self._target, src, dst)

    def restored_rows(self, rows):
        """Take in a restore, ``set_state``, fork or load of the rows ``rows`` ((env,) bool, or None for every row).

        A saved state carries each row's bound frame, its commit and the batch controls the frame was bound with,
        not the controls this owner keeps on the host. Those rows are bound with this owner's controls before their
        next step, so the same restore steps alike on every device whatever point the state was saved at: on the
        host path by the next :meth:`before_step`; on trainium here, with the restore (:meth:`rebind`, which reads
        the restored frame back from the device), so the resident step that follows reads nothing back and writes
        nothing.
        """
        nenv = self._sim._data.nenv
        rows = np.ones(nenv, bool) if rows is None else np.asarray(rows, bool).reshape(nenv)
        if self._frames is not None:
            self.rebind(rows)
            return
        marked = self.__dict__.get('_restored')
        self._restored = rows.copy() if marked is None else marked | rows

    def reset_rows(self, ids):
        """Take in a ``Sim.reset`` of the rows ``ids`` ((n,) int). The reset puts back each row's bound frame as
        ``Options`` (or ``enable``) bound it, with the controls of that first bind; the controls are this owner's,
        held on the host, as after a restore, so those rows are bound with this owner's controls before their first
        step after the reset, on every device: on the host path by the next :meth:`before_step`
        (:meth:`restored_rows`); on trainium here, with the reset, and only when this owner's controls are no longer
        those of the first bind (``Frames.seed_controls``): otherwise the reset frame already holds them. So the
        resident step after a reset reads nothing back and writes nothing. A reset of every row leaves the bound
        frame of every row the first one, whose target the host holds (``Frames.seed_target``)."""
        rows = np.zeros(self._sim._data.nenv, bool)
        rows[np.asarray(ids, np.intp).reshape(-1)] = True
        frames = self._frames
        if frames is None:
            self.restored_rows(rows)
            return
        if not frames.seeded_controls():
            self.rebind(rows)
        elif rows.all():
            frames._target = {name: value.copy() for name, value in frames.seed_target.items()}
            self._hold()

    @property
    def needs_before_step(self):
        """True when :meth:`before_step` may bind before a step, so ``Sim.step`` runs one step at a time: always on
        the host path, whose step reads the previous state the frame was bound with; on trainium, whose resident
        program reads its own last commit (a restore or a reset binds when it happens), only when the solver binds
        every step (``binds_every_step``)."""
        return self._frames is None or self.__dict__.get('_restored') is not None or self.binds_every_step

    @property
    def binds_every_step(self):
        """True when a frame is bound before every step that follows a step on trainium too, as on the host path:
        the solver sets it for ``Options(transport='material')``, whose bind writes the transported mass and
        momentum the resident program reads (``cable_transported``)."""
        return self.__dict__.get('_every_step', False)

    @binds_every_step.setter
    def binds_every_step(self, value):
        self._every_step = bool(value)

    def before_step(self, bind=None):
        """Bind before a step what no ``prepare`` bound; ``Sim.step`` calls this before every step.

        On the host path the rows that stepped since their frame was bound (:meth:`stepped`) get the next frame
        from their last commit, as ``prepare()`` binds it (``bind``: the function that binds, with the
        signature of :meth:`bind`; the solver handle passes its own, which also carries the added fields). After
        a restore (``restored_rows``) or a reset (``reset_rows``) every such row is bound with this owner's
        controls: a stepped row by that bind, a row bound and not yet stepped (saved so, or reset) by packing the
        controls of its bound frame again (:meth:`rebind`). On trainium the resident program goes on from its last
        commit by itself, which equals that bind, and a restore or a reset bound its rows with this owner's
        controls when it happened (:meth:`restored_rows`, :meth:`reset_rows`), so nothing binds here and the
        resident step reads nothing back. With
        :attr:`binds_every_step` a step since the last bind is followed by ``bind`` on trainium as on the host
        path (the rows :meth:`stepped` does not name are ``keep``, among them the reset rows, which keep the frame
        the reset bound).

        Returns
        -------
        bool
            True when a frame was bound.
        """
        restored = self.__dict__.pop('_restored', None)
        if restored is None and self._pending is self._commit():
            return False
        if self._frames is not None:
            if self.binds_every_step and self._pending is not self._commit():
                if restored is not None:
                    # first, so the rows the bind keeps (not stepped since a reset or a restore) keep their
                    # frame with this owner's controls
                    self.rebind(restored)
                (bind or self.bind)(None, {}, keep=~self.stepped() | self._seeded())
                return True
            if restored is None:
                return False
            self.rebind(restored)
            return True
        stepped = self.stepped()
        done = False
        if restored is not None and (restored & ~stepped).any():
            self.rebind(restored & ~stepped)
            done = True
        if stepped.any():
            if self._pending is self._commit():
                # a fork of a file saved after a step, made while the template waited for its step
                self._pending = None
            (bind or self.bind)(None, {}, keep=~stepped)
            done = True
        return done

    def rebind(self, rows):
        """Bind the bound frame again with this owner's controls, keeping its grid, its commit and whether it
        advanced: on the host path the rows ``rows`` ((env,) bool), whose packed controls are made again (the only
        bound field that depends on the controls); on trainium every row (the frames bind the whole batch, and a
        row bound so again is the frame it had)."""
        if self._frames is not None:
            fields = self._frames.prepare(self._last_target())
            self._held = None
            self._sim.write(**{self._field(name): value for name, value in fields.items()})
            self._hold()
            return
        from neuron_sim.cable.core import cable_step_entry as entry

        rows = np.asarray(rows, bool)
        model = self._sim._model
        packed = entry.bind(model, self._bound(), self._bindings, model.opt.timestep, **self._controls)
        name = self._field('controls')
        data = self._sim._data
        controls = np.array(getattr(data, name), copy=True)
        controls[rows] = packed.controls[rows]
        self._sim._data = data.replace(**{name: controls})

    def _require_advance(self):
        if self._pending is self._commit():
            raise RuntimeError('cable frame has not advanced')

    def _rows(self, *names):
        """The batch fields ``names`` (unqualified) of every row: device reads on trainium, views on the host."""
        if self._frames is not None:
            values = self._sim.read(*(self._field(name) for name in names))
            return {name: values[self._field(name)] for name in names}
        data = self._sim._data
        return {name: getattr(data, self._field(name)) for name in names}

    def _witness(self):
        """What changes when a row of the bound frame may have changed on the device: the Sim's recorder (a new
        one when the resident batch is replaced: restore, set_state, load, a fork branch) and its count of host
        writes of each bound field (``sim.write``, ``Sim.reset``, ``Sim.clone``; ``device.writes``)."""
        from neuron_sim.runtime import device as _device

        recorder = self._sim._recorder
        return recorder, tuple(_device.writes(recorder, self._field(name)) for name in _BOUND)

    def _hold(self):
        """Note that the device rows of the bound frame are those bound from ``self._frames._target``."""
        self._held = self._witness()

    def _held_target(self):
        """The host-held target of the resident frames while it is the bound frame of every row, else None."""
        held = self.__dict__.get('_held')
        if held is None or self._frames._target is None:
            return None
        recorder, counts = self._witness()
        return self._frames._target if held[0] is recorder and held[1] == counts else None

    def _last_target(self):
        """The target every row was last bound with: the host-held one (``_held_target``), else decoded from the
        batch rows (``_bound``, device reads)."""
        held = self._held_target() if self._frames is not None else None
        return held if held is not None else self._bound()

    def _bound(self, values=None, *, identities=False):
        """The target of the bound frame of every row, decoded from the batch (``_bound_target``): every field
        ``bind`` reads, or with ``identities`` only the identities, flags and endpoints (fields ``_IDS``)."""
        names = _IDS if identities else _BOUND
        values = self._rows(*names) if values is None else values
        template = self._frames._target if self._frames is not None else self._target
        return _bound_target(template, *(values[name] for name in names))

    @staticmethod
    def _fresh(restored, node_id):
        """(env,) bool: the rows that hold a cable node but no commit, so have not advanced since their frame was
        bound: before their first step, after ``Sim.reset``, or restored, set or loaded from a state saved so.

        A step writes the whole commit ``restored`` from the bound state, and a live node has a mass, so the
        commit of a row that advanced is never all zero; the host ``prepare`` clears it with each new frame.
        The mark is in the rows, so ``Sim.save``, ``Sim.restore``, ``Sim.set_state``, ``Sim.clone``,
        ``Sim.fork`` and ``ns.load`` carry it. The resident program (trainium) reads the commit as the next
        step's previous state, so there ``prepare`` keeps it and only rows whose commit is still zero are marked.
        """
        rows = len(restored)
        empty = ~np.asarray(restored).reshape(rows, -1).any(axis=1)
        return empty & (np.asarray(node_id) >= 0).reshape(rows, -1).any(axis=1)

    def _snapshot(self, strict):
        """The commit of every row, unpacked on the row's own grid. A row without a commit (``_fresh``) gives
        its bound frame; with ``strict`` it is refused when no row that holds a node has a commit."""
        from neuron_sim.cable.core import cable_step_entry as entry
        values = self._rows('restored', 'diagnostics', *_IDS)
        model = self._frames.model if self._frames is not None else self._sim._model
        ids = self._bound(values, identities=True)
        fresh = self._fresh(values['restored'], ids['node_id'])
        if not fresh.any():
            result = SimpleNamespace(**{name: values[name] for name in ('restored', 'diagnostics')})
            return entry.unpack(model, ids, result)
        held = (np.asarray(ids['node_id']) >= 0).reshape(len(fresh), -1).any(axis=1)
        if strict and not (held & ~fresh).any():
            raise RuntimeError('cable frame has not advanced')
        more = self._rows(*_BOUND)
        bound = self._bound(more)
        restored = np.array(values['restored'], copy=True)
        restored[fresh] = np.asarray(more['initial'])[fresh]     # a valid packed state for unpack's checks
        snapshot = entry.unpack(model, ids, SimpleNamespace(restored=restored, diagnostics=values['diagnostics']))
        for name, value in snapshot.items():
            value[fresh] = bound[name][fresh]
        return snapshot

    def _seeded(self):
        """``(env,)`` bool, trainium: the rows whose masks still carry the reset flag of the seed frame, so have not
        stepped since ``Sim.reset`` (or a restore of a state saved so); the resident program clears the flag at
        the step. On the host path such a row has no commit (:meth:`_fresh`), so :meth:`stepped` leaves it out."""
        masks = np.asarray(self._rows('masks')['masks'])
        return (masks[..., 1] != 0).reshape(len(masks), -1).any(axis=1)

    def stepped(self):
        """``(env,)`` bool: the rows that hold a cable node and have a commit, so stepped since their frame was
        bound (host path): the next step binds their next frame from that commit first (``Solver.before_step``).

        The mark is the one of :meth:`_fresh`, in the rows, so a row restored, set, loaded, cloned or forked from
        a state saved after a step without a bind is stepped from its commit too.
        """
        values = self._rows('restored', *_IDS)
        node_id = np.asarray(self._bound(values, identities=True)['node_id'])
        held = (node_id >= 0).reshape(len(node_id), -1).any(axis=1)
        return held & ~self._fresh(values['restored'], node_id)

    def read(self):
        """Return an independent cable snapshot after a successful step.

        Raises RuntimeError when the frame has not advanced: this batch has not stepped since this owner bound
        its frame, or no row that holds a node has a commit (``_fresh``). A row without a commit next to rows
        with one gives its bound frame.
        """
        self._require_advance()
        return self._snapshot(strict=True)

    def committed(self):
        """The commit of every row, a row without one giving its bound frame (``_fresh``); None when this batch
        has not stepped since this owner bound its frame, whose last commit the caller keeps."""
        if self._pending is self._commit():
            return None
        return self._snapshot(strict=False)

    def diverged(self):
        """``(env,)`` bool: the rows whose last commit holds a NaN or an Inf on a live cable
        (``cable_step_state.nonfinite_rows``); all False before the frame has advanced."""
        if self._pending is self._commit():
            return np.zeros(self._sim._data.nenv, bool)
        return schema.nonfinite_rows(self._snapshot(strict=False))

    def prepare(self, target=None, **controls):
        """Bind one new frame, retaining unspecified controls and the last commit (see :meth:`bind`)."""
        self.bind(target, controls)

    def bind(self, target, controls, keep=None):
        """Bind one new frame, retaining unspecified controls and the last commit.

        ``keep`` ((env,) bool) names rows whose bound frame, controls and commit stay as they are, as a diverged
        row's do: ``Solver.before_step`` keeps the rows that have not stepped since their bind. On trainium the
        frame fields of those rows are written back as the device holds them.

        A row whose last commit diverged (NaN or Inf, :meth:`diverged`) does not stop the other rows, and a
        ``target`` may hold that row as it is (a grid from :meth:`read`). The same rule holds on every device: a
        row of ``target`` that holds a NaN or an Inf while its last commit is finite is a user error, and the
        whole write is refused with a ValueError that names those environments; nothing is bound. On the host
        path a diverged row is kept as it is: its bound frame, its controls and its commit stay, so no frame is
        bound from invalid values. On trainium a diverged row is bound from the target it was last bound with
        (with the controls given), and the resident program, which reads the commit as the next step's previous
        state, goes on stepping it from its diverged commit, so it stays diverged. ``Sim.reset`` of that
        environment recovers it.

        The controls are checked first, on every device, as ``Options.attach`` checks them
        (``cable_step_entry.check_controls``): a ``min_length`` or ``max_length`` given alone is compared with the
        bound other one.

        Raises
        ------
        OptionsError
            A control is unknown (``previous`` among them), does not broadcast to its grid shape, or has a value
            outside its range; nothing is bound.
        ValueError
            A row of ``target`` holds a NaN or an Inf while its last commit is finite.
        """
        from neuron_sim.cable.core import cable_step_entry as entry
        frames = self._frames
        entry.check_controls(frames._target if frames is not None else self._target, controls,
                             kept=frames._controls if frames is not None else self._controls)
        if self._frames is not None:
            self._require_advance()
            if target is None:
                # The frame it was last bound with: read back only when a row may have been replaced since.
                target = self._last_target()
            else:
                # A row of the target that holds a NaN or an Inf on a live cable (the diverged row of a grid from
                # read) is bound from the target it was last bound with, which is finite. The commit is read from
                # the device only on this path, to refuse a non-finite row whose commit is finite.
                bad = schema.nonfinite_rows(target)
                if bad.any():
                    schema.refuse_nonfinite_target(bad & ~schema.nonfinite_rows(self._snapshot(strict=False)))
                    target = schema.with_rows(target, self._last_target(), bad)
            # A bind that refuses its frame (``endpoint mismatch``, a bad control) changes neither the frames nor
            # the device rows, so the hold stays. Once the bind succeeded the frames' host target is ahead of the
            # device rows until the write is done: a write that stops leaves it so, and the next frame is read
            # back from the device.
            fields = self._frames.prepare(target, **controls)
            kept = keep is not None and bool(np.any(keep))
            if kept:
                fields = schema.with_rows(fields, self._rows(*fields), np.asarray(keep, bool))
            self._held = None
            self._sim.write(**{self._field(name): value for name, value in fields.items()})
            if not kept:     # a kept row holds another frame than the host-held target: read it back next time
                self._hold()
            self._pending = self._commit()
            self.__dict__.pop('_restored', None)
            return
        previous = self.read()
        if target is None:
            target = previous
        bad = schema.nonfinite_rows(previous)
        schema.refuse_nonfinite_target(schema.nonfinite_rows(target) & ~bad)
        if keep is not None:
            bad = bad | keep
        if bad.any():
            # bind the diverged (and kept) rows from their own bound frame (finite), then put their batch rows back
            bound = self._bound()
            previous, target = (schema.with_rows(values, bound, bad) for values in (previous, target))
        settings = self._controls | deepcopy(controls)
        fields = _inputs(self._sim, target, self._bindings, previous, settings)
        self._target = {name: value.copy() for name, value in target.items()}
        self._controls = settings
        # The step writes the whole commit, so clearing it changes no step; it marks the rows as bound and not
        # yet advanced (``_fresh``) in the state that Sim.save and Sim.fork carry.
        name = self._field('restored')
        fields = {self._field(key): value for key, value in fields.items()}
        fields[name] = np.zeros_like(getattr(self._sim._data, name))
        if bad.any():
            data = self._sim._data
            fields = schema.with_rows(fields, {key: getattr(data, key) for key in fields}, bad)
        self._sim._data = self._sim._data.replace(**fields)
        self._pending = self._commit()
        self.__dict__.pop('_restored', None)


def enable(sim, target, bindings, **controls):
    """Enable a fresh sim batch with the model timestep and the resident cable advance's three sweeps.

    The controls are checked first, on every device (``cable_step_entry.check_controls``, an OptionsError).
    """
    from neuron_sim.cable.core import cable_step_entry as entry
    entry.check_controls(target, controls)
    if getattr(sim, '_adapter', None) is not None:
        if len(target['arc']) != sim._data.nenv:
            raise ValueError('cable environment count must match Sim')
        frames = resident.Frames(sim._model, target, bindings, **controls)
        step_extension.enable(sim, extension(sim._model, device=sim._device), **frames.seed)
        return _owned(sim, Cable(sim, target, bindings, controls, frames))
    if sim._device != 'sim':
        raise NotImplementedError('cable runs on devices "simulator" and "trainium" only')
    item = extension(sim._model)
    if max(1, len(bindings)) != schema.dimensions(sim._model).ncable:
        raise ValueError('material table size must match cable_ncable')
    fields = _inputs(sim, target, bindings, None, controls)
    step_extension.enable(sim, item, **fields)
    return _owned(sim, Cable(sim, target, deepcopy(dict(bindings)), controls))


def _owned(sim, cable):
    """``cable``, registered with ``sim`` so that ``Sim.step`` calls its ``before_step``, and ``Sim.clone``, the
    restores and ``Sim.fork`` tell it what they changed, as they do for a topic handle."""
    sim._step_hooks = [*sim.__dict__.get('_step_hooks', ()), cable]
    return cable
