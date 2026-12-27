"""Logical row and DOF ownership over the dense G=1 resident CG schedule."""

from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime import resident_plan as _resident_plan
from neuron_sim.solver.cg import solve_cg_resident_plan

OPERATOR = Operator(
    name="cg_active_workspace",
    summary="Bind logical row and DOF ownership to each stage of the resident CG schedule.",
    reference=(),
    kernel=(),
    static=(),
    host=("Access", "Stage", "Frame", "Workspace", "build"),
    device_entry=None,
    status="reference",
    internal=False,
    standalone=True,
)

_ROWS = {'Jaref', 'efc_force', 'efc_D', 'efc_aref', 'efc_active', 'efc_frictionloss', 'efc_J'}
_DOFS = {'qacc', 'qacc_smooth', 'qacc_warmstart', 'qfrc_smooth', 'qfrc_constraint', 'Ma', 'grad',
         'history', 'gradold', 'Mgradold', 'searchold', 'direction', 'qLDiagInv'}
_PHYSICAL = {'qacc', 'efc_force', 'qfrc_constraint'}
_PORTS = _ROWS | _DOFS


def _bits(name, values, shape):
    array = np.asarray(values)
    if array.shape != shape or array.dtype.kind not in 'biu' or not np.all((array == 0) | (array == 1)):
        raise ValueError(f'{name}: expected binary mask {shape}')
    return array.astype(bool)


@dataclass(frozen=True)
class Access:
    """One dense binding; valid is the logical range, not a DMA predicate.

    A row of efc_J denotes its entire DOF vector. Origin 0 is initialization,
    positive origins are accepted rounds (trial round for direction). A zero
    obligation is readable as zero, never as a previous occupant of the slot.
    """

    version: str
    slot: str
    valid: np.ndarray
    zero: np.ndarray
    origin: np.ndarray
    frame: object

    def owner(self, env, index):
        if env < 0 or index < 0 or not self.valid[env, index]:
            raise IndexError(f'{self.version}: outside valid range')
        return self.frame, self.version, env, index, int(self.origin[env]), bool(self.zero[env, index])

    def check(self, env, index, owner):
        if self.owner(env, index) != owner:
            raise ValueError(f'{self.version}: stale workspace owner')


@dataclass(frozen=True)
class Stage:
    name: str
    reads: MappingProxyType
    writes: MappingProxyType


@dataclass(frozen=True)
class Frame:
    stages: tuple[Stage, ...]
    exit: MappingProxyType
    nenv: int

    def check_forces(self, efc_force, qfrc_constraint):
        """Check mandatory clears, including zero-width public fields."""
        for key, values in (('efc_force', efc_force), ('qfrc_constraint', qfrc_constraint)):
            array = np.asarray(values)
            if key not in self.exit:
                if array.shape != (self.nenv, 0):
                    raise ValueError(f'{key}: expected empty field')
            else:
                mask = self.exit[key].zero
                if array.shape != mask.shape or np.any(array[mask] != 0):
                    raise ValueError(f'{key}: expected cleared force')


@dataclass(frozen=True)
class Workspace:
    """Rows are (efc_type, efc_id, local offset), never compacted by activity."""

    program: _resident_plan.Program
    rows: tuple[tuple[int, int, int], ...]
    nv: int
    rounds: int
    training: bool

    def frame(self, efc_active, entry_active, committed, next_active):
        """Bind observed device bits, never infer convergence from solver_niter.

        Masks use unpadded environments; round events have shape (rounds, nenv).
        Each call creates a fresh epoch even when the entire layout repeats.
        """
        active = np.asarray(efc_active)
        if active.ndim != 2 or not len(active):
            raise ValueError('efc_active: expected nonempty environment axis')
        nenv = len(active)
        active = _bits('efc_active', active, (nenv, len(self.rows)))
        live = _bits('entry_active', entry_active, (nenv,))
        accepted = _bits('committed', committed, (self.rounds, nenv))
        continuing = _bits('next_active', next_active, (self.rounds, nenv))
        constrained = active.any(axis=1) & bool(self.nv)
        if np.any(live & ~constrained) or (self.training and np.any(live != constrained)):
            raise ValueError('entry_active disagrees with constraint layout')
        epoch = object()
        initial = np.zeros(nenv, dtype=np.int32)
        origin = initial
        stages, definitions = [], {}
        all_lanes = np.ones(nenv, bool)
        cleared_rows = ~active if self.nv else np.ones_like(active)
        cleared_dofs = ~constrained[:, None]

        def access(port, version, lanes, source):
            width = len(self.rows) if port in _ROWS else self.nv
            valid = np.broadcast_to(lanes[:, None], (nenv, width))
            if port in _ROWS and port not in ('efc_active', 'efc_force'):
                valid = valid & active
            zero = np.broadcast_to(False, valid.shape)
            if port == 'efc_force':
                zero = cleared_rows
            elif port == 'qfrc_constraint':
                zero = np.broadcast_to(cleared_dofs, valid.shape)
            elif port == 'history':
                zero = valid
            for mask in (valid, zero, source):
                mask.setflags(write=False)
            return Access(version, self.program.slots.get(version, version), valid, zero, source, epoch)

        for number, leaf in enumerate(self.program.steps):
            iteration = leaf.kernel.segment == 'cg_iteration'
            reads, writes = {}, {}
            for port, version in leaf.inputs.items():
                if port not in _PORTS:
                    continue
                if version in definitions and port != 'qLDiagInv':
                    reads[port] = definitions[version]
                else:
                    lanes = live if iteration and port != 'efc_active' else all_lanes
                    reads[port] = access(port, version, lanes, initial)
            if iteration:
                commit, keep = accepted[number - 1], continuing[number - 1]
                possible = commit & (number < self.rounds)
                if np.any(commit & ~live) or np.any(keep & ~possible) or (self.training and np.any(keep != possible)):
                    raise ValueError(f'{leaf.path}: illegal commit or continuation')
                origin = np.where(commit, number, origin)
            else:
                keep = live if self.rounds else np.zeros_like(live)
            for port, version in leaf.outputs.items():
                if port not in _PORTS:
                    continue
                lanes, source = keep, origin
                if port in _PHYSICAL:
                    lanes = all_lanes
                elif port == 'direction':
                    lanes, source = live, np.full_like(initial, number)
                elif port == 'grad' and number == self.rounds and not self.training and number:
                    lanes = all_lanes
                writes[port] = definitions[version] = access(port, version, lanes, source)
            stages.append(Stage(leaf.path, MappingProxyType(reads), MappingProxyType(writes)))
            live = keep
        outputs = {key: definitions[value] for key, value in self.program.commits.items() if key in _PHYSICAL}
        return Frame(tuple(stages), MappingProxyType(outputs), nenv)


def build(model):
    """Use the production resident versions, slot checks and static row identities."""
    program = _resident_plan.build(model, solve_cg_resident_plan.build(model))
    layout = make_constraint_layout(model)
    rows = tuple((int(kind), int(obj), index - layout.starts[kind, obj])
                 for index, (kind, obj) in enumerate(zip(layout.efc_type, layout.efc_id, strict=True)))
    rounds = sum(leaf.kernel.segment == 'cg_iteration' for leaf in program.steps)
    return Workspace(program, rows, model.nv, rounds, model.opt.tolerance == 0)
