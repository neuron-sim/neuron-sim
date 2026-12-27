"""Batched Newton solve. Lower the resident emit stream with execute_ops.

build and emit take two options, both off by default: dense_inertia builds dense
inertia tiles once per solve, and matrix_engine_hessian (which implies it) moves
the Newton Hessian J^T D J to the matrix engine when the model allows it. The
tiles they need are built before the Newton loop and stay resident across it.
When chunk_size splits the loop into launches, every later launch builds them
again from M and efc_J, which each launch reads, so they are never carried.
With both off the emitted ops are the same as without the options.
"""

import functools

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.contact.core.contact_compact import kernel as _contact_compact
from neuron_sim.primitives import matvec as _matvec
from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.primitives.support.static import mass_indices
from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime import layout, layout_constraint, layout_contact
from neuron_sim.runtime.flags import bit, counter_index
from neuron_sim.solver.core.solver_common import kernel as _solver
from neuron_sim.solver.linesearch.solver_linesearch import kernel as ls
from neuron_sim.solver.newton import hessian_matrix_engine as _te
from neuron_sim.solver.newton import solve_newton_iter as iteration
from neuron_sim.solver.newton.solve_newton.static import BINDING
from neuron_sim.types import DisableBit, SolverType

_MAX_UNROLLED_OPS = 16_384
# Positional arguments a lowered launch takes (arg0 .. arg24 in _leaf).
_LEAF_ARGUMENTS = 25


def _flag(cx, flags, name, mask):
    updated = cx.temp(1, 1, nl.int32)
    cx.issue('or_mask', updated, flags, 1 << bit(name))
    cx.issue('copy_if', flags, updated, mask)
    cx.release(updated)


def _initialize(cx, model, fields, start=None):
    cx.issue('copy', fields['qacc'], fields['qacc_smooth'] if start is None else start)
    state = _solver.emit_init_context(cx, model, fields)
    if start is None and not model.opt.disableflags & DisableBit.WARMSTART:
        warm = _solver.emit_init_context(cx, model, dict(fields, qacc=fields['qacc_warmstart']))
        take = cx.binary('greater', state['cost'], warm['cost'])
        _solver._issue(cx, 'commit', fields['qacc'], fields['qacc_warmstart'], take.ref())
        for name, tile in warm.items():
            if all(tile.shape) and name != 'fri':
                _solver._issue(cx, 'commit', state[name], tile, take.ref())
            cx.release(tile)
        cx.release(take)
    fields.update(state)
    matrix = iteration.emit_hessian(cx, model, dict(fields, M=fields.get('factor_mass', fields['M'])))
    inverse, failed = _chol.emit_factor(cx, matrix)
    grad = cx.binary('sub', fields['Ma'], fields['qfrc_smooth'])
    cx.issue('sub', grad, grad, fields['qfrc_constraint'])
    mgrad = cx.binary('copy', grad)
    _chol.emit_solve(cx, matrix, inverse, mgrad)
    cx.release(matrix)
    cx.release(inverse)
    fields.update(grad=grad, Mgrad=mgrad, search=cx.binary('neg', mgrad))
    for name in ('prev_cost', 'alpha', 'improvement', 'done', 'not_spd'):
        fields[name] = cx.temp(1, 1, nl.int32 if name in iteration._INT else nl.float32)
    cx.issue('copy', fields['not_spd'], failed)
    _flag(cx, fields['flags'], 'SOLVER_NOT_SPD', failed)
    cx.release(failed)
    for name in ('solver_niter', 'done'):
        cx.issue('fill', fields[name], fields[name], 0)
    if model.opt.tolerance > 0 and model.opt.iterations != 1:
        arena = ls._Arena(cx)
        trace = arena.own(_conv.gather_static(cx, fields['M'], mass_indices(model)[2])).total()
        scale = trace.op('ge', 1e-15).where(trace, 1e-15).inv()
        gradient, direction = ls._Tile(arena, grad), ls._Tile(arena, mgrad)
        norm = scale * (gradient * gradient).total().sqrt()
        decrement = scale * 0.5 * (gradient * direction).total()
        tolerance = float(model.opt.tolerance)
        done = norm.op('lt', tolerance) * decrement.op('lt', tolerance)
        cx.issue('copy', fields['done'], done.tile)
        arena.trim(0)


def _finish(cx, model, fields):
    if model.opt.tolerance > 0:
        missed = cx.temp(1, 1, nl.int32)
        cx.issue('le', missed, fields['done'], 0.)
        _flag(cx, fields['flags'], 'SOLVER_NOT_CONVERGED', missed)
        count = fields['overflow_count'].cols(counter_index('solver_not_converged'))
        cx.ops.append(('compact_add_int32', count.ref(), count.ref(), missed.ref()))
        cx.instructions['GpSimd'] += 1
        cx.release(missed)
    jar = _matvec.emit_jv(cx, fields['efc_J'], fields['qacc'])
    if jar.shape[0]:
        cx.issue('sub', jar, jar, fields['efc_aref'])
    result = _solver.emit_update_constraint(cx, model, fields, jar, fields['Ma'], fields['fri'])
    for name, tile in result.items():
        if name in BINDING.writes and all(tile.shape):
            cx.issue('copy', cx.fields[name], tile)
        cx.release(tile)
    cx.release(jar)


def emit(cx, model, constants, *, device_loop=True, early_exit=False, dense_inertia=False,
         matrix_engine_hessian=False):
    """Emit the whole Newton solve on cx.fields; return (loop op index, carried slots).

    dense_inertia and matrix_engine_hessian build their tiles once, before the loop
    (see solve_newton_iter.emit_prepare). They are not carried slots: the ops that
    build them and their instruction counts are left in cx.prepare, so a chunked
    build repeats them at the start of every later launch.
    """
    fields = dict(cx.fields)
    first, before = len(cx.ops), cx.instructions.copy()
    prepared = iteration.emit_prepare(cx, model, fields, dense_inertia=dense_inertia,
                                      matrix_engine_hessian=matrix_engine_hessian)
    cx.prepare = (tuple(cx.ops[first:]),
                  {engine: cx.instructions[engine] - count for engine, count in before.items()})
    fields.update(prepared)
    _initialize(cx, model, fields)
    start, carry = _iterations(cx, model, fields, device_loop, early_exit=early_exit)
    _finish(cx, model, fields)
    _release(cx, fields)
    for tile in prepared.values():
        cx.release(tile)
    return start, carry


def _iterations(cx, model, fields, device_loop=True, *, early_exit=False):
    carry = tuple(fields[name].slot for name in ('qacc', 'Ma', 'Jaref', 'search', 'cost', 'gauss', 'fri', 'u',
                                                 'dm', 'flags', 'solver_niter', 'not_spd', 'done')
                  if all(fields[name].shape))
    flag = cx.temp(1, 1, nl.int32) if early_exit else None
    # Two int tiles for the line-search exit test; live through the whole iteration.
    live, ls_flag = cx.temp(1, 1, nl.int32), cx.temp(1, 1, nl.int32)
    start = len(cx.ops)
    before = cx.instructions.copy()
    resident = set(range(len(cx.shapes))) - cx.free
    iteration.emit_newton_iter(cx, model, fields)
    if 'factor_mass' in fields:
        _pad_hessian(cx.ops, start, fields['M'].slot, fields['factor_mass'].slot)
    rounds = int(model.opt.iterations)
    body = tuple(cx.ops[start:])
    if device_loop:
        body = _fold_search(body, int(model.opt.ls_iterations), (live.slot, ls_flag.slot))
        if any(item[0] == 'search' and item[3] is not True for item in body):
            # One exit test per round of the line search: a tensor_tensor, a partition reduce and a reduce.
            cx.instructions['Vector'] += 2
            cx.instructions['GpSimd'] += 1
    cx.release(live)
    cx.release(ls_flag)
    rolled = device_loop and (rounds > 8 or (rounds > 2 and rounds * len(body) > _MAX_UNROLLED_OPS))
    scratch = ()
    if not rolled and any(item[0] == 'search' for item in body):
        scratch = tuple((index, shape, cx.dtypes[index]) for index, shape in enumerate(cx.shapes)
                        if index not in resident and all(shape))
    if early_exit:
        cx.ops[start:] = [('island_loop', rounds, body, (fields['done'].slot, flag.slot))]
        cx.instructions['Vector'] += 2
        cx.instructions['GpSimd'] += 1
        cx.release(flag)
    else:
        cx.ops[start:] = [('newton', rounds, body, (rolled, scratch))]
    for engine, count in before.items():
        cx.instructions[engine] = count + rounds * (cx.instructions[engine] - count)
    return start, carry


def _pad_hessian(ops, start, mass, factor_mass):
    """Keep unrelated diagonal blocks SPD only in the CSR-to-Hessian copies.

    Matvecs and both trace reductions still see the masked mass. The extra
    blocks have zero RHS and no cross-tree entries, so their solution is zero.
    """
    for index in range(start, len(ops)):
        op, dest, source, arg = ops[index]
        if op == 'mv_transpose' and source[0] == mass:
            ops[index] = op, dest, (factor_mass, *source[1:]), arg


def _release(cx, fields):
    for name in iteration._STATE:
        if fields[name] is not cx.fields.get(name):
            cx.release(fields[name])


def _fold_search(ops, count, scratch=None):
    """Roll only byte-for-byte identical runs, including the SBUF slot assignments.

    When the run holds ``ls_live`` marks and ``scratch`` gives two ``(1, 1)`` int32 slots, the rolled block
    is shifted to end on a mark and the loop stops after a round in which no environment is still chasing
    or searching (``_search``). Rounds after that leave every output as it is, so results do not change.
    """
    if count > 8:
        positions = {}
        for index, op in enumerate(ops):
            if op[0] == 'copy_if':
                positions.setdefault(op, []).append(index)
        widths = {seq[2] - seq[1] for seq in positions.values() if len(seq) >= 4}
        for width in sorted(widths):
            if width * 4 > len(ops):
                continue
            start = end = len(ops) // 2
            while start and ops[start - 1] == ops[start + width - 1]:
                start -= 1
            while end + width < len(ops) and ops[end] == ops[end + width]:
                end += 1
            repeats = 1 + (end - start) // width
            control = True
            marks = [index for index in range(start + width - 1, min(start + 2 * width - 1, len(ops)))
                     if ops[index][0] == 'ls_live']
            if scratch is not None and marks:
                # The periodic run is ops[start:end + width]; take the first block that ends on a mark.
                shifted = marks[0] - width + 1
                if 1 + (end - shifted) // width >= 4:
                    start = shifted
                    repeats = 1 + (end - start) // width
                    mark = ops[start + width - 1]
                    control = (mark[1][0], mark[2][0], *scratch)
            if repeats >= 4:
                block = ops[start:start + width]
                return ops[:start] + (('search', repeats, block, control),) + ops[start + repeats * width:]
    return ops


def _round(slots, stream):
    for item in stream:
        if item[0] == 'search':
            _search(slots, item[1], item[2], item[3])
        else:
            iteration.execute_ops(slots, (item,))


def _search(slots, count, stream, control=True):
    if control is True:
        def body(index):
            iteration.execute_ops(slots, stream)

        nl.fori_loop(0, count, body, unroll=False)
        return
    chasing, searching, live, flag = (slots[index] for index in control)

    def step(remaining):
        iteration.execute_ops(slots, stream)
        nisa.tensor_tensor(dst=live, data1=chasing, data2=searching, op=nl.maximum, engine=nisa.vector_engine)
        nisa.tensor_partition_reduce(dst=flag[:1, :, :, :], data=live, op=nl.max)
        nisa.tensor_reduce(dst=flag[32:33, :1, :, :], data=flag[:1, :, :, :], axis=(1, 2, 3), op=nl.max,
                           engine=nisa.vector_engine)
        return (remaining - 1) * nisa.scalar_load(flag[32:33, :1, :, :])

    nl.while_loop(count, step)


def _loop(slots, rounds, stream, options):
    rolled, scratch = options

    def body(index):
        local = list(slots)
        for position, shape, dtype in scratch:
            local[position] = nl.ndarray(shape, dtype, buffer=nl.sbuf)
        _round(local, stream)

    if rolled:
        nl.fori_loop(0, rounds, body, unroll=False)
    else:
        for index in range(rounds):
            body(index)


def _island_loop(slots, rounds, stream, control):
    done, flag = slots[control[0]], slots[control[1]]

    def step(remaining):
        _round(slots, stream)
        nisa.tensor_partition_reduce(dst=flag[:1, :, :, :], data=done, op=nl.bitwise_and)
        nisa.tensor_reduce(dst=flag[32:33, :1, :, :], data=flag[:1, :, :, :], axis=(1, 2, 3), op=nl.min,
                           engine=nisa.vector_engine)
        finished = nisa.scalar_load(flag[32:33, :1, :, :])
        return (remaining - 1) * (1 - finished)

    nl.while_loop(rounds, step)


def execute_ops(slots, ops):
    for item in ops:
        if item[0] == 'newton':
            _loop(slots, item[1], item[2], item[3])
        elif item[0] == 'island_loop':
            _island_loop(slots, item[1], item[2], item[3])
        elif item[0] == 'compact_add_int32':
            _contact_compact.execute_ops(slots, (item,))
        else:
            iteration.execute_ops(slots, (item,))


def _leaf(shapes, types, peak, sources, targets, ops):
    @nki.jit
    def kernel(arg0, arg1, arg2, arg3=None, arg4=None, arg5=None, arg6=None, arg7=None, arg8=None, arg9=None,
               arg10=None, arg11=None, arg12=None, arg13=None, arg14=None, arg15=None, arg16=None, arg17=None,
               arg18=None, arg19=None, arg20=None, arg21=None, arg22=None, arg23=None, arg24=None):
        assert peak <= nl.tile_size.sbuf_fmax_bytes
        args = (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11, arg12, arg13, arg14,
                arg15, arg16, arg17, arg18, arg19, arg20, arg21, arg22, arg23, arg24)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) if all(shape) else None
                 for index, shape in enumerate(shapes)]
        for pos, index in enumerate(sources):
            nisa.dma_copy(dst=slots[index], src=args[pos])
        execute_ops(slots, ops)
        outputs = []
        for index in targets:
            out = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            outputs.append(out)
        return tuple(outputs)

    return kernel


class _Chunks(_conv.Kernel):
    def simulate_batch(self, *args):
        state = ()
        for leaf, positions in self.launches:
            state = leaf.simulate_batch(*(args[pos] for pos in positions), *state)
        return state

    def compile(self):
        leaves = {id(leaf): leaf for leaf, _ in self.launches}
        reports = [leaf.compile() for leaf in leaves.values()]
        return {'steps': reports, 'seconds': sum(report['seconds'] for report in reports)}


def _fit_line_search(build):
    """``build()``; when it does not fit in SBUF, ``build()`` again with the line search's rows without friction
    loss in 24-row pieces. In one piece they need full-length temporaries at every probe, which a large model's
    solve (the island solve or fused constraint solve of a terrain scene) cannot spare; the pieces give the same
    values in more ops."""
    try:
        return build()
    except _conv.CapacityError:
        with ls._plain_rows_in_blocks():
            return build()


def _build(model, group, chunk_size, *, binding=BINDING, emitter=emit):
    return _fit_line_search(lambda: _build_once(model, group, chunk_size, binding=binding, emitter=emitter))


def _build_once(model, group, chunk_size, *, binding, emitter):
    cx = _conv.Context(group)
    rows = layout_constraint.make_constraint_layout(model).nefc_max
    sizes = dict(M=(len(model.M_colind), 1), efc_J=(rows, model.nv),
                 contact_friction=(len(layout_contact.make_contact_layout(model).contact_dim), 5),
                 overflow_count=(1, layout._counter_count(model)))
    sizes.update(dict.fromkeys(('qacc', 'qacc_warmstart', 'qacc_smooth', 'qfrc_smooth', 'qfrc_constraint'),
                               (model.nv, 1)))
    sizes.update(dict.fromkeys(('efc_D', 'efc_active', 'efc_frictionloss', 'efc_aref', 'efc_force'), (rows, 1)))
    sizes['contact_geom'] = (sizes['contact_friction'][0], 2)
    integers = (*iteration._INT, 'overflow_count', 'contact_geom')
    for name in dict.fromkeys(binding.reads + binding.writes):
        cx.fields[name] = cx.temp(*sizes.get(name, (1, 1)), nl.int32 if name in integers else nl.float32)
    start, carry = emitter(cx, model, {}, device_loop=chunk_size is None)
    sources = tuple(key for key in binding.reads if all(cx.fields[key].shape))
    targets = tuple(key for key in binding.writes if all(cx.fields[key].shape))
    inputs = tuple(cx.fields[key].slot for key in sources)
    outputs = tuple(cx.fields[key].slot for key in targets)
    cx.instructions['DMA'] = len(inputs) + len(outputs)
    _check_arguments(inputs)
    peak = _te.sbuf_bound(cx)
    args = tuple(cx.shapes), tuple(cx.dtypes), peak
    function = None if chunk_size else _leaf(*args, inputs, outputs, tuple(cx.ops))
    cls = _Chunks if chunk_size else _conv.Kernel
    kernel = cls(binding.segment, binding.reads, binding.writes, group, cx.instructions, peak, function,
                 tuple(cx.shapes[index] for index in inputs),
                 tuple(np.int32 if key in integers else np.float32 for key in sources), sources, targets)
    if chunk_size:
        _, rounds, body, options = cx.ops[start]
        prepare, prepare_cost = getattr(cx, 'prepare', ((), {}))
        kernel.launches = []
        leaves = {}
        for offset in range(0, max(1, rounds), chunk_size):
            last = offset + chunk_size >= rounds
            positions = tuple(pos for pos, slot in enumerate(inputs) if not offset or slot not in carry)
            reads = tuple(inputs[pos] for pos in positions) + (carry if offset else ())
            _check_arguments(reads)
            writes = outputs if last else carry
            count = min(chunk_size, rounds - offset)
            key = not offset, count, last
            if key not in leaves:
                ops = list(prepare) if offset else cx.ops[:start]
                ops.append(('newton', count, body, options))
                if last:
                    ops.extend(cx.ops[start + 1:])
                function = _leaf(*args, reads, writes, tuple(ops))
                shapes = tuple(cx.shapes[index] for index in reads)
                dtypes = tuple(np.int32 if cx.dtypes[index] == nl.int32 else np.float32 for index in reads)
                leaves[key] = _conv.Kernel('newton_chunk', reads, writes, group, {}, peak, function, shapes, dtypes)
            kernel.launches.append((leaves[key], positions))
            if offset:
                kernel.instructions['DMA'] += len(reads) + len(carry)
                for engine, extra in prepare_cost.items():
                    kernel.instructions[engine] += extra
    return kernel


def _check_arguments(reads):
    if len(reads) > _LEAF_ARGUMENTS:
        raise NotImplementedError(f'a Newton launch takes at most {_LEAF_ARGUMENTS} inputs; this one needs '
                                  f'{len(reads)}')


def _build_with(m, G, chunk_size, dense_inertia, matrix_engine_hessian):
    emitter = functools.partial(emit, dense_inertia=dense_inertia, matrix_engine_hessian=matrix_engine_hessian)
    kernel = _build(m, G, chunk_size, emitter=emitter)
    kernel.dense_inertia = dense_inertia
    kernel.matrix_engine_hessian = matrix_engine_hessian and _te.applies(m)
    return kernel


def build(m, G=1, *, chunk_size=None, dense_inertia=False, matrix_engine_hessian=False):
    """Build the batched Newton solve for G environments per partition.

    chunk_size splits the Newton loop into launches of that many rounds.
    dense_inertia builds dense inertia tiles once per solve. matrix_engine_hessian
    implies it and moves J^T D J to the matrix engine when the model allows it.
    Both are off by default; the returned kernel's dense_inertia and
    matrix_engine_hessian attributes say what was emitted.
    """
    if m.opt.solver != SolverType.NEWTON:
        raise NotImplementedError('requires Newton solver')
    if chunk_size is not None and (type(chunk_size) is not int or chunk_size < 1):
        raise ValueError('chunk_size must be a positive integer')
    if type(dense_inertia) is not bool:
        raise TypeError('dense_inertia takes a boolean')
    if type(matrix_engine_hessian) is not bool:
        raise TypeError('matrix_engine_hessian takes a boolean')
    dense_inertia = dense_inertia or matrix_engine_hessian
    working = layout_constraint.sbuf_bytes(m, G)
    try:
        if working > _conv.CAPACITY:
            raise _conv.CapacityError('working set exceeds capacity')
        if not dense_inertia:
            return m.cache((__name__, G, chunk_size), lambda: _build_with(m, G, chunk_size, False, False))
        return m.cache((__name__, G, chunk_size, dense_inertia, matrix_engine_hessian),
                       lambda: _build_with(m, G, chunk_size, dense_inertia, matrix_engine_hessian))
    except _conv.CapacityError as exc:
        rows = layout_constraint.make_constraint_layout(m).nefc_max
        raise _conv.CapacityError(f'nv={m.nv}, nefc_max={rows}, G={G}, W={working}, available={_conv.CAPACITY}: '
                                  f'{exc}; use max_contact_points to reduce contact slots') from exc


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
