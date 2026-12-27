"""Frame-local tree components and resident, independently stopped Newton solves."""

import nki.language as nl
import numpy as np

from neuron_sim.runtime import layout_constraint
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives import matvec as _matvec
from neuron_sim.solver.core.solver_common import kernel as _solver
from neuron_sim.solver.newton.solve_newton import kernel as solve_newton
from neuron_sim.solver.linesearch.solver_linesearch import kernel as ls
from neuron_sim.primitives.support.static import mass_indices
from neuron_sim.types import Binding, ConstraintType, DisableBit, EqType, ObjType, SolverType

BINDING = Binding('newton_islands', solve_newton.BINDING.reads + ('contact_geom',), solve_newton.BINDING.writes)


def _start(cx, model, arena):
    smooth = ls._Tile(arena, cx.fields['qacc_smooth'])
    if model.opt.disableflags & DisableBit.WARMSTART:
        return smooth
    warm = ls._Tile(arena, cx.fields['qacc_warmstart'])
    costs = []
    for candidate in (warm, smooth):
        state = _solver.emit_init_context(cx, model, dict(cx.fields, qacc=candidate.tile))
        costs.append(arena.own(state.pop('cost')))
        for tile in state.values():
            cx.release(tile)
    return (costs[0] > costs[1]).where(smooth, warm)


def _incidence(cx, model, arena):
    """Use structural endpoints even when an active row has zero Jacobian."""
    layout = layout_constraint.make_constraint_layout(model)
    active = arena.own(cx.binary('copy', cx.fields['efc_active']))
    contact = np.flatnonzero(layout.efc_type >= ConstraintType.CONTACT_FRICTIONLESS)
    fixed = {}
    for row, (kind, owner) in enumerate(zip(layout.efc_type, layout.efc_id, strict=True)):
        if kind == ConstraintType.FRICTION_DOF:
            fixed[row] = (model.dof_treeid[owner],)
        elif kind == ConstraintType.LIMIT_JOINT:
            fixed[row] = (model.dof_treeid[model.jnt_dofadr[owner]],)
        elif kind == ConstraintType.EQUALITY and model.eq_type[owner] in (EqType.CONNECT, EqType.WELD):
            bodies = np.array([model.eq_obj1id[owner], model.eq_obj2id[owner]])
            if model.eq_objtype[owner] == ObjType.SITE:
                bodies = model.site_bodyid[bodies]
            fixed[row] = model.body_treeid[bodies]
    if len(contact):
        geom = arena.own(cx.binary('copy', cx.fields['contact_geom']))
    result = []
    for tree in range(model.ntree):
        mark = len(arena.temps)
        first = int(model.tree_dofadr[tree])
        width = int(model.tree_dofnum[tree])
        # Column by column: only whether the absolute sum is zero is read, and a sum of absolute values is zero
        # in any order exactly when every term is, so no nefc x width scratch tile is needed.
        jac = cx.fields['efc_J'].cols(first, width)
        magnitude = arena.own(cx.binary('abs', jac.cols(0)))
        for column in range(1, width):
            scratch = len(arena.temps)
            term = arena.own(cx.binary('abs', jac.cols(column)))
            cx.issue('add', magnitude.tile, magnitude.tile, term.tile)
            arena.trim(scratch)
        hits = ls._not(magnitude.op('le', 0.))
        for row, owners in fixed.items():
            target = hits.tile.rows(row, 1)
            cx.issue('fill', target, target, float(tree in owners))
        if len(contact):
            endpoints = geom.op('fill', 0.)
            for index in np.flatnonzero(model.body_treeid[model.geom_bodyid] == tree):
                same = abs(geom + -float(index)).op('le', 0.)
                cx.issue('copy_if', endpoints.tile, same.tile, same.tile)
            count = arena.temp(endpoints.tile.shape[0], 1)
            cx.issue('sum_cols', count.tile, endpoints.tile)
            attached = count.op('ge', 1.)
            for row in contact:
                cx.issue('copy', hits.tile.rows(int(row), 1), attached.tile.rows(int(layout.efc_id[row]), 1))
        result.append(hits * active)
        arena.trim(mark, (result[-1],))
    return result


def _closure(cx, arena, incident):
    """Boolean transitive closure; an inactive tree has an empty diagonal."""
    trees = range(len(incident))
    connected = [arena.temp(len(incident), 1) for tree in trees]
    for tree in trees:
        for other in range(tree + 1):
            mark = len(arena.temps)
            edge = (incident[tree] * incident[other]).total().op('ge', 1.)
            cx.issue('copy', connected[tree].tile.rows(other, 1), edge.tile)
            if tree != other:
                cx.issue('copy', connected[other].tile.rows(tree, 1), edge.tile)
            arena.trim(mark)
    for pivot in trees:
        for tree in trees:
            if tree != pivot:
                mark = len(arena.temps)
                path = connected[tree].part(pivot, 1) * connected[pivot]
                cx.issue('copy_if', connected[tree].tile, path.tile, path.tile)
                arena.trim(mark)
    return connected


def _owners(cx, arena, incident):
    """The lowest tree each constraint row is incident to, -1 for a row incident to none.

    Every tree a row touches lies in one component (the closure joins them), so the rows of a component are the
    rows whose lowest tree is one of its members: one rows x 1 tile stands in for the ntree incidence tiles."""
    owner = arena.temp(*incident[0].tile.shape)
    cx.issue('fill', owner.tile, owner.tile, -1.)
    for tree in reversed(range(len(incident))):
        mark = len(arena.temps)
        index = incident[tree].op('fill', float(tree))
        cx.issue('copy_if', owner.tile, index.tile, incident[tree].tile)
        arena.trim(mark)
    return owner


def _components(cx, model, arena, start):
    mark = len(arena.temps)
    incident = _incidence(cx, model, arena)
    connected = _closure(cx, arena, incident)
    owner = _owners(cx, arena, incident)
    # The incidence tiles and the copies of efc_active and contact_geom they were built from are not read
    # again: release them before the island solves, whose line search sets the SBUF peak.
    arena.trim(mark, (*connected, owner))
    friction_rows = layout_constraint.make_constraint_layout(model).nf
    output = cx.fields
    cx.issue('copy', output['qacc'], output['qacc_smooth'])
    cx.issue('fill', output['solver_niter'], output['solver_niter'], 0)
    complete = arena.temp(1, 1)
    cx.issue('fill', complete.tile, complete.tile, 1.)
    for root, component in enumerate(connected):
        mark = len(arena.temps)
        enabled = component.part(root, 1)
        if root:
            enabled = enabled * component.part(0, root).total().op('le', 0.)
        members = component * enabled
        dofs = arena.own(_conv.gather_static(cx, members.tile, model.dof_treeid))
        rows = arena.temp(*owner.tile.shape)
        cx.issue('fill', rows.tile, rows.tile, 0.)
        for tree in range(model.ntree):
            scratch = len(arena.temps)
            hit = members.part(tree, 1) * abs(owner + -float(tree)).op('le', 0.)
            cx.issue('copy_if', rows.tile, hit.tile, hit.tile)
            arena.trim(scratch)
        fields = dict(output, factor_mass=output['M'], efc_active=rows.tile,
                      qacc=cx.temp(model.nv, 1), solver_niter=cx.temp(1, 1, nl.int32))
        mass_mask = arena.own(_conv.gather_static(cx, dofs.tile, mass_indices(model)[0]))
        fields['M'] = mass_mask.where(ls._Tile(arena, output['M']), 0.).tile
        for name in ('qacc_smooth', 'qfrc_smooth'):
            fields[name] = dofs.where(ls._Tile(arena, output[name]), 0.).tile
        # efc_frictionloss is read only on the friction rows (ne to ne + nf); without them it is not masked.
        for name in ('efc_D', 'efc_aref', 'efc_frictionloss') if friction_rows else ('efc_D', 'efc_aref'):
            fields[name] = rows.where(ls._Tile(arena, output[name]), 0.).tile
        # The island solve borrows the whole efc_J: no masked copy. Every row the solve reads is gated by the
        # component's efc_active, efc_D, efc_aref and efc_frictionloss above, so a row outside the component
        # contributes exact zeros to J^T f, J^T D J and the line search; and a row inside it is nonzero only on
        # the component's dofs, because _incidence joins every tree a row's Jacobian (or its structural
        # endpoints) touches. A masked copy would hold a second nefc x nv tile, which on terrain contacts is
        # the largest tile in SBUF.
        solve_newton._initialize(cx, model, fields, dofs.where(start, 0.).tile)
        done = arena.own(cx.binary('copy', fields['done']))
        cx.issue('copy', fields['done'], ls._or(done, ls._not(enabled)).tile)
        solve_newton._iterations(cx, model, fields, early_exit=True)
        cx.issue('copy_if', output['qacc'], fields['qacc'], dofs.tile)
        longer = arena.own(cx.binary('greater', fields['solver_niter'], output['solver_niter']))
        cx.issue('copy_if', output['solver_niter'], fields['solver_niter'], longer.tile)
        cx.issue('copy', done.tile, fields['done'])
        cx.issue('mul', complete.tile, complete.tile, done.tile)
        if root == model.ntree - 1:
            mass_acc = _matvec.emit_mp(cx, model, output['M'], output['qacc'])
            solve_newton._finish(cx, model, dict(output, done=complete.tile, fri=fields['fri'], Ma=mass_acc))
            cx.release(mass_acc)
        solve_newton._release(cx, fields)
        arena.trim(mark)
    arena.trim(0)


def emit(cx, model, constants, *, device_loop=True):
    arena = ls._Arena(cx)
    start = _start(cx, model, arena)
    if model.ntree == 1:
        fields = dict(cx.fields)
        active = arena.own(cx.binary('copy', fields['efc_active'])).total().op('ge', 1.)
        initial = active.where(start, ls._Tile(arena, fields['qacc_smooth']))
        solve_newton._initialize(cx, model, fields, initial.tile)
        empty = ls._not(active)
        done = arena.own(cx.binary('copy', fields['done']))
        cx.issue('copy', fields['done'], ls._or(done, empty).tile)
        arena.trim(0)
        solve_newton._iterations(cx, model, fields, early_exit=True)
        solve_newton._finish(cx, model, fields)
        solve_newton._release(cx, fields)
    else:
        _components(cx, model, arena, start)
    return None, ()


def build(m, G=1):
    if m.opt.solver != SolverType.NEWTON or m.opt.disableflags & DisableBit.ISLAND or m.opt.noslip_iterations:
        raise NotImplementedError('requires island-enabled Newton without noslip')
    if layout_constraint.sbuf_bytes(m, G) > _conv.CAPACITY:
        raise _conv.CapacityError('island solve working set exceeds capacity')
    return m.cache((__name__, G), lambda: solve_newton._build(m, G, None, binding=BINDING, emitter=emit))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
