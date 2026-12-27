"""One assembly and device-loop solve per batch. Export rows only after the solve.

When the working set does not fit, the assembly outputs the solve does not touch are exported right after the
assembly instead, and the solve reuses their SBUF.

The Jacobian is both a resident solver operand and a public group output.
No solver input is reloaded from an assembly output in HBM.
"""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import layout, layout_constraint, layout_contact
from neuron_sim.solver.cg import cg_exit_diagnostics as _cg_exit_diagnostics, cg_precondition_gradient as _cg_precondition_gradient, cg_stop_trace as _cg_stop_trace, cg_box_budget_exit, cg_iteration
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives import matvec as _matvec, prim_recip
from neuron_sim.solver.core.solver_common import kernel as _solver
from neuron_sim.constraint.core.constraint_assemble import kernel as constraint_assemble
from neuron_sim.rigid.core.factor_m import kernel as factor_m
from neuron_sim.solver.cg.solve_cg import kernel as solve_cg
from neuron_sim.solver.newton import hessian_matrix_engine
from neuron_sim.solver.newton.solve_newton import kernel as solve_newton
from neuron_sim.solver.sleep.newton_islands import kernel as newton_islands
from neuron_sim.primitives.support.static import mass_indices
from neuron_sim.types import Binding, DisableBit, SolverType

OPERATOR = Operator(
    name="fused_constraint_solve",
    summary="One constraint assembly and device-loop solve per batch, with rows exported after the solve.",
    reference=(),
    kernel=("build", "ASSEMBLY", "SOLVE", "BINDING", "sbuf_bytes"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)

ASSEMBLY = constraint_assemble.BINDING
SOLVE = solve_cg.BINDING
BINDING = Binding('fused_constraint_solve',
                  tuple(key for key in dict.fromkeys(ASSEMBLY.reads + SOLVE.reads) if key not in ASSEMBLY.writes),
                  ASSEMBLY.writes + SOLVE.writes,
                  calls=(ASSEMBLY.segment, SOLVE.segment, solve_newton.BINDING.segment, newton_islands.BINDING.segment))


def _gate(cx, model, state, diagonal):
    scratch = _solver._Scratch(cx)
    trace = scratch.keep(_solver._sum(cx, diagonal))
    small = scratch.op('lt', trace, 1e-15)
    cx.issue('copy_if', trace, scratch.op('fill', trace, 1e-15), small)
    gradient = state['grad']
    scaled = scratch.keep(_cg_precondition_gradient.emit(cx, state['qLD'], state['qLDiagInv'], gradient))
    gap = scratch.keep(_solver._sum(cx, scratch.op('mul', gradient, scaled)))
    cx.issue('scale', gap, gap, .5)
    cx.issue('mul', gap, gap, scratch.keep(prim_recip.emit_recip(cx, trace)))
    active = state['entry_active']
    cx.issue('mul', active, active, scratch.op('ge', gap, float(model.opt.tolerance)))
    scratch.close()


def _cg(cx, model):
    cx.model = model
    state = dict(cx.fields)
    state.update(cg_box_budget_exit._initial(cx, model, state))
    state.update(qLD=cx.temp(model.nC, 1), qLDiagInv=cx.temp(model.nv, 1))
    factor_m.emit_factor(cx, model, state['M'], state['qLD'], state['qLDiagInv'])
    mode = 'validation' if model.opt.tolerance else 'training'
    if mode == 'validation':
        diagonal = _conv.gather_static(cx, state['M'], mass_indices(model)[2])
        _gate(cx, model, state, diagonal)
    for name in ('rounds', 'solver_niter', 'gradold', 'Mgradold', 'searchold'):
        integer = name in cg_iteration._BITS
        tile = state[name] = cx.temp(1 if integer else model.nv, 1, nl.int32 if integer else nl.float32)
        cx.issue('fill', tile, tile, 0 if integer else 0.)
    rounds = int(model.opt.iterations)
    start = len(cx.ops)
    before = cx.instructions.copy()
    if rounds:
        inputs = {name: state[name] for name in cg_iteration.BINDING.reads}
        result = cg_iteration.emit(cx, model, inputs, mode=mode)
        if rounds > 1:
            for name, tile in inputs.items():
                source = result.get('next_active' if name == 'entry_active' else name)
                if source is not None and all(tile.shape):
                    cx.issue('copy', tile, source)
        state.update(result)
    blocks = cg_box_budget_exit._blocks(tuple(cx.ops[start:]))
    for engine, count in before.items():
        cx.instructions[engine] = count + rounds * (cx.instructions[engine] - count)
    cx.ops[start:] = [('cg', rounds, blocks, None)]
    if mode == 'validation':
        continuing = state['entry_active']
        if rounds:
            stop = _cg_stop_trace.emit(cx, diagonal, state['grad'], state['improvement'], model.opt.tolerance)
            continuing = cx.binary('lt', stop, 1)
            cx.issue('mul', continuing, continuing, state['committed'])
        _cg_exit_diagnostics.emit(cx, model, mode, state['flags'], state['overflow_count'],
                                  cx.binary('lt', continuing, 1), state['solver_niter'])
    cx.fields.update({name: state[name] for name in SOLVE.writes})


def _run_cg(slots, rounds, blocks):
    def iteration(index):
        for count, body in blocks:
            if count == 1:
                cg_iteration.execute_ops(slots, body)
            else:
                cg_box_budget_exit._loop(slots, count, body)

    if rounds == 1:
        iteration(0)
    elif rounds > 1:
        nl.fori_loop(0, rounds, iteration, unroll=False)


def _execute(slots, ops, cg):
    if cg:
        for op in ops:
            if op[0] == 'cg':
                _run_cg(slots, op[1], op[2])
            else:
                cg_iteration.execute_ops(slots, (op,))
    else:
        solve_newton.execute_ops(slots, ops)


def _build(model, group, reserve=0, early=False):
    """Build the group kernel. With ``early``, the assembly outputs the solve does not read (``_early``) are
    stored to HBM right after the assembly and their slots given back to the solve; results are the same."""
    cx = _matvec.Workspace(group, reserve)
    rows = layout_constraint.make_constraint_layout(model).nefc_max
    if not rows:
        return _conv.Schedule(steps=())
    if model.opt.noslip_iterations or model.opt.solver not in (SolverType.CG, SolverType.NEWTON):
        raise NotImplementedError('expected CG or Newton without noslip')
    cg = model.opt.solver == SolverType.CG
    # A Newton model that keeps islands on (the MuJoCo default) solves island by island, as its plan does.
    islands = not cg and not model.opt.disableflags & DisableBit.ISLAND
    solver = newton_islands if islands else solve_newton
    assembly = constraint_assemble.build(model, group)
    inputs = {}
    for name, shape, dtype in zip(assembly.input_names, assembly.shapes, assembly.dtypes, strict=True):
        inputs[name] = cx.fields[name] = cx.temp(*shape[2:], dtype)
    widths = dict(efc_J=model.nv, efc_solref=2, efc_solimp=5)
    for name in ASSEMBLY.writes:
        cx.fields[name] = cx.temp(rows, widths.get(name, 1), nl.int32 if name == 'efc_active' else nl.float32)
    static = model.cast(np.float32)
    constants = constraint_assemble.constants(cx, static)
    constraint_assemble.emit(cx, static, constants)
    assembled = tuple(cx.ops)
    cx.ops.clear()
    for name in tuple(cx.fields):
        if name not in ASSEMBLY.writes and name not in solver.BINDING.reads:
            cx.release(cx.fields.pop(name))
    for key, value in constants.items():
        if key == 'friction':
            for _, _, tile in value:
                cx.release(tile)
        else:
            cx.release(value)
    stored = {name: cx.fields.pop(name) for name in _early(solver) if all(cx.fields[name].shape)} if early else {}
    for tile in stored.values():
        cx.release(tile)
    sizes = dict(M=(model.nC, 1), contact_friction=(layout_contact.make_contact_layout(model).ncon_max, 5),
                 flags=(1, 1), overflow_count=(1, layout._counter_count(model)), solver_niter=(1, 1),
                 efc_force=(rows, 1))
    first = len(inputs)
    for name in SOLVE.reads + (() if cg else SOLVE.writes):
        if name not in cx.fields:
            dtype = nl.int32 if name in ('flags', 'overflow_count', 'solver_niter') else nl.float32
            tile = cx.fields[name] = cx.temp(*sizes.get(name, (model.nv, 1)), dtype)
            if name in SOLVE.reads and all(tile.shape):
                inputs[name] = tile
    if cg:
        _cg(cx, model)
    else:
        solver.emit(cx, model, {})
    solve = tuple(cx.ops)
    outputs = {name: stored[name] if name in stored else cx.fields[name] for name in BINDING.writes
               if all((stored[name] if name in stored else cx.fields[name]).shape)}
    sources = tuple(tile.slot for tile in inputs.values())
    targets = tuple(tile.slot for tile in outputs.values())
    after_assembly = frozenset(position for position, name in enumerate(outputs) if name in stored)
    shapes, types = tuple(cx.shapes), tuple(cx.dtypes)
    _placement, offsets, _identity = hessian_matrix_engine.slot_allocation(cx)
    cx.instructions['DMA'] += len(sources) + len(targets)

    @nki.jit
    def kernel(arg0, arg1=None, arg2=None, arg3=None, arg4=None, arg5=None, arg6=None, arg7=None, arg8=None,
               arg9=None, arg10=None, arg11=None, arg12=None, arg13=None, arg14=None, arg15=None, arg16=None,
               arg17=None, arg18=None, arg19=None, arg20=None, arg21=None, arg22=None, arg23=None, arg24=None,
               arg25=None, arg26=None, arg27=None, arg28=None, arg29=None):
        args = (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11, arg12, arg13, arg14,
                arg15, arg16, arg17, arg18, arg19, arg20, arg21, arg22, arg23, arg24, arg25, arg26, arg27, arg28, arg29)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf,
                            address=None if offsets is None else (0, offsets[index])) if all(shape) else None
                 for index, shape in enumerate(shapes)]
        for index in range(first):
            nisa.dma_copy(dst=slots[sources[index]], src=args[index])
        result = [nl.ndarray(shapes[slot], types[slot], buffer=nl.shared_hbm) for slot in targets]
        constraint_assemble.execute_ops(slots, assembled)
        for position in sorted(after_assembly):
            nisa.dma_copy(dst=result[position], src=slots[targets[position]])
        for index in range(first, len(sources)):
            nisa.dma_copy(dst=slots[sources[index]], src=args[index])
        _execute(slots, solve, cg)
        for position, slot in enumerate(targets):
            if position not in after_assembly:
                nisa.dma_copy(dst=result[position], src=slots[slot])
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak, kernel,
                        tuple(shapes[slot] for slot in sources), tuple(types[slot] for slot in sources),
                        tuple(inputs), tuple(outputs))


def _early(solver):
    """Assembly outputs that the solve neither reads nor writes: efc_pos, efc_margin, efc_solref and the like."""
    return tuple(name for name in ASSEMBLY.writes
                 if name not in solver.BINDING.reads and name not in solver.BINDING.writes and name not in SOLVE.writes)


def _fitted(model, group):
    """Build; when the working set does not fit, store the outputs the solve does not touch right after the
    assembly; when only the slot placement overflows, rebuild with smaller product blocks.

    Product blocks are sized to the free live bytes, so a solve near capacity fills SBUF up to the live
    bound, and packing those slots can need a few more bytes than the live peak. Each retry keeps twice the
    last overflow out of the block room; the arithmetic is the same, only split into more blocks.
    """
    reserve, early, packing = 0, False, 0
    while True:
        try:
            return _build(model, group, reserve, early)
        except _conv.PackingError as error:
            if packing == 3:
                raise
            packing += 1
            reserve += 2 * error.excess
        except _conv.CapacityError:
            if early:
                raise
            early = True


def build(m, G=1):
    return m.cache((__name__, G), lambda: solve_newton._fit_line_search(lambda: _fitted(m, G)))


def sbuf_bytes(m, G=1):
    kernel = build(m, G)
    return kernel.sbuf_peak if isinstance(kernel, _conv.Kernel) else 0
