"""pgs_island_transfer in place of the whole PGS solve: mixed-row PGS per island, warm started by row identity.

Rows are the equality and limit rows (axis zero, aiming at the targets of the PGS solve,
J v + dt aref) followed by one block per contact (normal and two tangents from its frame, sliding
friction, aiming at zero relative velocity), each between two bodies in body space. A row's identity
is its slot for equality and limit rows and its candidate for contacts. The island history is kept as
the extra state ``pgs_island_row_id``, ``pgs_island_kind``, ``pgs_island_body_id``, ``pgs_island_valid``,
``pgs_island_frame`` and ``pgs_island_impulse`` (R = equality and limit rows + contacts); the PGS
histories are written empty. The model's moving bodies each have one free joint. The operator and the contact
rows (pgs_body_response) run on the Sim's device: their NumPy references on ``"cpu"``, their kernels on
``"simulator"`` and ``"trainium"``. The row kinds (``EQUALITY``, ``LIMIT``, ``CONTACT``) and the history record
(``IslandHistory``) are the operator's constants and record type, read from its reference module; no reference
function runs for them.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.runtime.layout import FieldSpec
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.solver.wiring import _kernel_ports, _pgs
from neuron_sim.types import ConstraintType, DisableBit


def _rows(model):
    return int(np.isin(make_constraint_layout(model).efc_type, _pgs.MIXED).sum()) + _pgs.contacts(model)


def _field(name, shape, kind='real'):
    return FieldSpec(name, shape, kind, 'solve', name)


STATE = (
    _field('pgs_island_row_id', (_rows,), 'int'),
    _field('pgs_island_kind', (_rows,), 'int'),
    _field('pgs_island_body_id', (_rows, 2), 'int'),
    _field('pgs_island_valid', (_rows,), 'bool'),
    _field('pgs_island_frame', (_rows, 3, 3)),
    _field('pgs_island_impulse', (_rows, 3)),
)


NAME = 'pgs_island_transfer'


def solve(device, cvel, inv_mass, inv_inertia, body_id, efc_J, bias, efc_active, row_id, kind, frame, friction,
          iterations, history=None):
    """The island history fields of this frame (row_id, kind, body_id, valid, frame, impulse) by the operator on
    ``device``: the NumPy reference on ``"reference"`` (cpu), the kernel on ``"sim"`` and ``"trn"``; the
    arguments are the reference's."""
    if device == 'reference':
        return tuple(ops.reference(NAME)(cvel, inv_mass, inv_inertia, body_id, efc_J, bias, efc_active, row_id, kind,
                                         frame, friction, iterations, history).history)
    rows = efc_active.shape[1]
    dtype = cvel.dtype
    ports = dict(cvel=cvel, inv_mass=inv_mass, inv_inertia=inv_inertia, body_id=body_id, efc_J=efc_J, bias=bias,
                 efc_active=efc_active, row_id=row_id, kind=kind, frame=frame, friction=friction)
    names = ('history_row_id', 'history_kind', 'history_body_id', 'history_valid', 'history_frame', 'history_impulse')
    if history is not None:
        ports.update(zip(names, history, strict=True))
    shapes = ((rows,), (rows,), (rows, 2), (rows,), (rows, 3, 3), (rows, 3))
    types = (np.intp, np.intp, np.intp, bool, dtype, dtype)
    out = _kernel_ports.per_env(NAME, device, ports, {name: (shape, kind) for name, shape, kind in
                                                      zip(names, shapes, types, strict=True)},
                                nbody=cvel.shape[1], rows=rows, iterations=int(iterations),
                                history_rows=0 if history is None else history[3].shape[1])
    return tuple(out[name] for name in names)


def check(model):
    """Refuse models whose rows this variant cannot solve."""
    _pgs.free_joint_model(model, "pgs_solve='island_transfer'")


def step(state, delta, *, device):
    """Solve hook of the PGS solve: generalized impulse (E,V) and the island history."""
    model, data = state.model, state.data
    equality, limit, contact = (ops.reference(NAME, name) for name in ('EQUALITY', 'LIMIT', 'CONTACT'))
    args, linear, angular = _pgs.free(state, delta)
    rows = np.flatnonzero(np.isin(data.efc_type[0], _pgs.MIXED))
    valid = args['valid']
    nenv, nrow, ncon = data.nenv, len(rows), valid.shape[1]
    active = data.efc_active[:, rows]
    body_id, pair = _pgs.endpoints(state, _pgs.body_rows(state, linear, angular, rows), active, rows)
    jac, _ = _pgs.contact_rows(args, device)
    ends = args['body_id']
    sides = np.stack([jac[np.arange(nenv)[:, None], np.arange(ncon), :, ends[..., side]] for side in range(2)],
                     axis=3)
    efc_J = np.zeros((nenv, nrow + ncon, 3, 2, 6), dtype=data.dtype)
    efc_J[:, :nrow, 0] = pair
    efc_J[:, nrow:] = sides
    bias = np.zeros((nenv, nrow + ncon, 3), dtype=data.dtype)
    bias[:, :nrow, 0] = -_pgs.targets(state, rows)
    kind = np.concatenate((np.broadcast_to(np.where(data.efc_type[:, rows] == ConstraintType.EQUALITY, equality, limit),
                                           (nenv, nrow)), np.full((nenv, ncon), contact)), axis=1)
    row_id = np.concatenate((np.broadcast_to(rows, (nenv, nrow)), args['contact_id']), axis=1)
    frame = np.concatenate((np.zeros((nenv, nrow, 3, 3), data.dtype), args['frame']), axis=1)
    friction = np.concatenate((np.zeros((nenv, nrow), data.dtype), args['friction'][..., 0]), axis=1)
    history = None
    if not model.opt.disableflags & DisableBit.WARMSTART:
        island = ops.reference(NAME, 'IslandHistory')
        history = island(*(getattr(data, spec.name) for spec in STATE))
    written = solve(device, args['cvel'], args['inv_mass'], args['inv_inertia'],
                    np.concatenate((body_id, ends), axis=1), efc_J, bias, np.concatenate((active, valid), axis=1),
                    row_id, kind, frame, friction, model.opt.iterations, history)
    solved = written[5]
    impulse = np.einsum('erv,er->ev', data.efc_J[:, rows], solved[:, :nrow, 0])
    wrench = np.einsum('ecrbk,ecr->ebk', jac, solved[:, nrow:])
    impulse += _pgs.generalized(linear, angular, wrench)
    extra = {spec.name: np.asarray(value).astype(getattr(data, spec.name).dtype)
             for spec, value in zip(STATE, written, strict=True)}
    return impulse, extra
