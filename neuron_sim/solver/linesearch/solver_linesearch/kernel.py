# Copyright 2021 DeepMind Technologies Limited
# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/solver.py, src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: batch axis and fixed masked iterations; batched PrimalEval and PrimalSearch.
"""Resident primal line search with one masked probe per budget slot."""

from contextlib import contextmanager
from contextvars import ContextVar

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.linesearch.linesearch_newton_candidate import kernel as _linesearch_newton_candidate
from neuron_sim.primitives import matvec as _matvec, prim_recip, prim_rsqrt
from neuron_sim.solver.core import dense_mass as _dense_mass
from neuron_sim.solver.core.solver_common import kernel as _solver
from neuron_sim.solver.core.solver_common.static import cone_rows
from neuron_sim.primitives.support.static import mass_indices
from neuron_sim.types import Binding

BINDING = Binding('_solver_linesearch', ('efc_J', 'M', 'efc_D', 'efc_active', 'efc_frictionloss', 'Jaref', 'qacc',
                                         'search', 'Ma', 'qfrc_smooth', 'cost', 'gauss', 'fri', 'u', 'dm'),
                  ('alpha', 'improvement', 'qacc', 'Ma', 'Jaref'))


def execute_ops(slots, ops):
    for op, dest, left, right in ops:
        if op == 'ls_expand':
            dst, src = _conv._view(slots, dest), _conv._view(slots, left)
            for axis in (2, 3):
                if dst.shape[axis] != src.shape[axis]:
                    src = src.broadcast(axis, dst.shape[axis])
            nisa.tensor_copy(dst=dst, src=src, engine=nisa.vector_engine)
        elif op == 'ls_live':
            continue
        elif op == 'ls_sum':
            dst = _conv._view(slots, dest).permute((0, 1, 3, 2))
            src = _conv._view(slots, left).permute((0, 1, 3, 2))
            nisa.tensor_reduce(dst=dst, data=src, op=nl.add, axis=(3,), engine=nisa.vector_engine)
        else:
            _solver.execute_ops(slots, ((op, dest, left, right),))


class _Tile:
    """Build-time expressions on the row and candidate axes; never mix environments."""

    def __init__(self, arena, tile):
        self.arena, self.tile = arena, tile

    def expand(self, rows, width):
        if (rows, width) == self.tile.shape:
            return self
        out = self.arena.temp(rows, width)
        _solver._issue(self.arena.cx, 'ls_expand', out.tile, self.tile)
        return out

    def op(self, name, other=None):
        left = self
        if isinstance(other, _Tile):
            shape = tuple(map(max, self.tile.shape, other.tile.shape))
            left, other = self.expand(*shape), other.expand(*shape).tile
        return self.arena.own(self.arena.cx.binary(name, left.tile, other))

    def __add__(self, other):
        return self.op('add' if isinstance(other, _Tile) else 'offset', other)

    def __sub__(self, other):
        return self.op('sub', other)

    def __mul__(self, other):
        return self.op('mul' if isinstance(other, _Tile) else 'scale', other)

    def __gt__(self, other):
        return self.op('greater', other)

    def __neg__(self):
        return self.op('neg')

    def __abs__(self):
        return self.op('abs')

    def inv(self):
        return self.arena.own(prim_recip.emit_recip(self.arena.cx, self.tile))

    def sqrt(self):
        safe = self.op('le', 0.).where(self.op('fill', 1.), self)
        root = self * self.arena.own(prim_rsqrt.emit_rsqrt(self.arena.cx, safe.tile))
        # rsqrt(inf) is 0, so x * rsqrt(x) is NaN at +inf; pass inf and NaN through as np.sqrt does.
        return self.op('lt', float('inf')).where(root, self)

    def total(self):
        if self.tile.shape[0] == 1:
            return self
        out = self.arena.temp(1, self.tile.shape[1])
        _solver._issue(self.arena.cx, 'ls_sum', out.tile, self.tile)
        return out

    def where(self, yes, no):
        shape = tuple(map(max, self.tile.shape, yes.tile.shape, no.tile.shape if isinstance(no, _Tile) else (1, 1)))
        other = no.expand(*shape).tile if isinstance(no, _Tile) else no
        return self.arena.own(self.arena.cx.select(self.expand(*shape).tile, yes.expand(*shape).tile, other))

    def part(self, start, count):
        return _Tile(self.arena, self.tile.rows(start, count))

    def col(self, index):
        return _Tile(self.arena, self.tile.cols(index))


class _Arena:
    def __init__(self, cx):
        self.cx, self.temps = cx, []

    def own(self, tile):
        self.temps.append(tile)
        return _Tile(self, tile)

    def temp(self, rows, width):
        return self.own(self.cx.temp(rows, width))

    def pack(self, columns):
        result = self.temp(columns[0].tile.shape[0], len(columns))
        for index, column in enumerate(columns):
            self.cx.issue('copy', result.tile.cols(index), column.tile)
        return result

    def trim(self, mark, keep=()):
        saved = {item.tile.slot for item in keep}
        for tile in self.temps[mark:]:
            if tile.slot not in saved:
                self.cx.release(tile)
        self.temps[mark:] = [tile for tile in self.temps[mark:] if tile.slot in saved]


def _square(value):
    return value * value


def _not(mask):
    return mask.op('le', 0.)


def _or(left, right):
    return (left + right).op('ge', 1.)


def _sign(value):
    return value.op('lt', 0.).where(value.op('fill', -1.), _not(value.op('le', 0.)))


def _guard_curvature(curve):
    return curve.op('le', 0.).where(curve.op('fill', 1e-15), curve)


_PLAIN_IN_ONE_PIECE = ContextVar('plain_rows_in_one_piece', default=True)


@contextmanager
def _plain_rows_in_blocks():
    """Emit the line searches of the block in 24-row pieces for the rows without friction loss, as before they
    ran in one piece: the same values, fewer full-length temporaries at every probe, more ops."""
    token = _PLAIN_IN_ONE_PIECE.set(False)
    try:
        yield
    finally:
        _PLAIN_IN_ONE_PIECE.reset(token)


def _prepare(arena, model, fields, jv, mv):
    layout = make_constraint_layout(model)
    search, jar, mass = (fields[key] for key in ('search', 'Jaref', 'efc_D'))
    base1 = (search * (fields['Ma'] - fields['qfrc_smooth'])).total()
    base2 = (search * mv).total() * 0.5
    first, second = base1, base2
    families, cones, merged = [], [], None
    rows = layout.nefc_max
    if rows:
        linear = (jv * jar) * mass
        quadratic = (_square(jv) * 0.5) * mass
        enabled = fields['efc_active']
        if layout.ne:
            mask = enabled.part(0, layout.ne)
            first = base1 + mask.where(linear.part(0, layout.ne), 0.).total()
            second = base2 + mask.where(quadratic.part(0, layout.ne), 0.).total()
        stop = rows - int(cone_rows(model).valid.sum())
        friction_end = layout.ne + layout.nf
        blocks = ((start, min(24, end-start), friction) for begin, end, friction in
                  ((layout.ne, friction_end, True), (friction_end, stop, False)) for start in range(begin, end, 24))
        for start, count, friction in blocks:
            entries = tuple(tile.part(start, count) for tile in (jar, jv, mass, enabled))
            loss_data = ()
            if friction:
                mark = len(arena.temps)
                loss = fields['efc_frictionloss'].part(start, count)
                residual, _, weight = entries[:3]
                safe = _not(abs(weight).op('le', 0.)).where(weight, 1e-15)
                bound = loss * safe.inv()
                radius = abs(residual)
                loss_data = loss, bound, radius, _not(bound > radius), _sign(residual)
                arena.trim(mark, loss_data)
            families.append((start, count, entries, loss_data))
        plain = [family for family in families if not family[3]]
        if plain and _PLAIN_IN_ONE_PIECE.get():
            # The rows without friction loss in one piece: their element-wise terms are the same whatever the
            # rows are cut into, and the step-free ones are made once here instead of at every probe. Each
            # 24-row block is still summed alone and added in order, so every cost keeps its rounding.
            begin, end = plain[0][0], plain[-1][0] + plain[-1][1]
            initial, velocity, weight, mask = (tile.part(begin, end - begin) for tile in (jar, jv, mass, enabled))
            merged = (begin, end - begin, initial, velocity, mask, tuple((start - begin, count) for start, count, *_
                                                                         in plain),
                      initial.op('lt', 0.), -_square(initial), weight * 0.5)
        for start, count, address, _, width in _solver._groups(model):
            mark = len(arena.temps)

            def gather(tile, axis, count=count, address=address, width=width):
                out = arena.temp(count, 1)
                _solver._issue(arena.cx, 'stride_copy', out.tile, tile.tile.rows(address + axis, (count-1)*width+1),
                               (1, width))
                return out

            fri, tangent = (fields[key].part(start, count) for key in ('fri', 'u'))
            velocity = [gather(jv, axis) * fri.col(axis) for axis in range(width)]
            def dot(items):
                return sum(items[1:], items[0])

            speed = dot([_square(item) for item in velocity[1:]])
            norm = speed.sqrt()
            nonzero = _not(speed.op('le', 0.))
            projection = dot([tangent.col(axis) * velocity[axis] for axis in range(1, width)])
            parallel = projection * nonzero.where(norm, 1.).inv()
            wedges = [_square(tangent.col(left)*velocity[right] - tangent.col(right)*velocity[left])
                      for left in range(1, width) for right in range(left+1, width)]
            perp = nonzero.where(dot(wedges) * nonzero.where(speed, 1.).inv(),
                                 dot([_square(tangent.col(axis)) for axis in range(1, width)]))
            length = (_square(parallel) + perp).sqrt()
            mu, normal = fri.col(0), tangent.col(0)
            edge = mu * normal + length
            bottom = normal.op('lt', 0.) * edge.op('le', 0.)
            middle = (mu * length > normal) * _not(bottom)
            def cone_sum(tile, width=width, gather=gather):
                return dot([gather(enabled, axis).where(gather(tile, axis), 0.) for axis in range(width)])

            cones.append((mu, normal, velocity[0], norm, speed, parallel, perp, length, edge, bottom, middle,
                          normal - mu*length, fields['dm'].part(start, count), gather(enabled, 0),
                          cone_sum(linear), cone_sum(quadratic), cone_sum((mass * 0.5) * _square(jar)),
                          address, count, width))
            arena.trim(mark, cones[-1][:-3])

    def evaluate(alpha):
        mark = len(arena.temps)
        cost = _square(alpha) * second + alpha * first
        slope = alpha.op('fill', 0.)
        extra_slope = extra_curve = alpha.op('fill', 0.)
        states = arena.temp(rows, alpha.tile.shape[1])
        if layout.ne:
            eq = states.part(0, layout.ne).tile
            arena.cx.issue('fill', eq, eq, 1.)
        for start, count, (initial, velocity, weight, mask), loss_data in families:
            if merged is not None and not loss_data:
                continue
            row_mark = len(arena.temps)
            move = alpha * velocity
            end = initial + move
            active = end.op('lt', 0.)
            if loss_data:
                loss, bound, radius0, outside0, sign0 = loss_data
                radius, sign = abs(end), _sign(end)
                outside = _not(bound > radius)
                active = _not(outside)
                radial = abs(sign - sign0).op('le', 0.).where(sign * move, radius - radius0)
                gap = bound - (radius > radius0).where(radius0, radius)
                bend = (weight * 0.5) * _square(gap)
                crossing = abs(outside - outside0)
                change = loss * radial + crossing.where(outside.where(-bend, bend), 0.)
                change = (active * _not(outside0)).where((weight * 0.5) * move * (initial + end), change)
                slope = slope + (mask * outside).where(loss * sign * velocity, 0.).total()
            else:
                change = initial.op('lt', 0.).where(active.where(move * (initial + end), -_square(initial)),
                                                    _square(active.where(end, 0.))) * (weight * 0.5)
            cost = cost + mask.where(change, 0.).total()
            arena.cx.issue('copy', states.part(start, count).tile, active.tile)
            arena.trim(row_mark, (cost, slope))
        if merged is not None:
            row_mark = len(arena.temps)
            begin, count, initial, velocity, mask, pieces, negative, loss, half_weight = merged
            move = alpha * velocity
            end = initial + move
            active = end.op('lt', 0.)
            change = negative.where(active.where(move * (initial + end), loss),
                                    _square(active.where(end, 0.))) * half_weight
            masked = mask.where(change, 0.)
            for offset, length in pieces:
                cost = cost + masked.part(offset, length).total()
            arena.cx.issue('copy', states.part(begin, count).tile, active.tile)
            arena.trim(row_mark, (cost, slope))

        for cone in cones:
            (mu, normal0, vn, norm, speed, parallel, perp, length0, edge0,
             bot0, mid0, delta0, dm, mask, lin, quad, offset, address, count, width) = cone
            cone_mark = len(arena.temps)
            normal = normal0 + alpha * vn
            along = parallel + alpha * norm
            tsq = _square(along) + perp
            length = tsq.sqrt()
            edge = mu * normal + length
            bottom = _or(tsq.op('le', 0.) * normal.op('lt', 0.), _not(tsq.op('le', 0.)) * edge.op('le', 0.))
            middle = _not(tsq.op('le', 0.)) * (mu * length > normal) * _not(edge.op('le', 0.)) * mask
            inv_len = middle.where(length, 1.).inv()
            delta = middle.where(normal - mu*length, 0.)
            delta1 = vn - mu * along * norm * inv_len
            det = perp * middle.where(tsq, 1.).inv() * speed
            dlength = alpha * norm * (parallel*2. + alpha*norm) * (middle*mid0).where(length + length0, 1.).inv()
            change = alpha * vn - mu * dlength
            mid_cost = mid0.where(change * (delta0*2. + change), _square(delta))
            dq = alpha * (lin + alpha * quad)
            cc = bottom.where(dq + _not(bot0).where(offset, 0.), -bot0.where(offset, 0.))
            cc = (bottom*mid0).where(dq + dm*0.5*_square(edge0), cc)
            cc = (middle*bot0).where(dq - dm*0.5*_square(edge), cc)
            exited = (_not(middle)*_not(bottom)*mid0).where(-_square(delta0), 0.)
            cc = cc + dm*0.5*(middle*_not(bot0)).where(mid_cost, exited)
            cost = cost + mask.where(cc, 0.).total()
            for axis in range(width):
                dst = states.part(address + axis, (count-1)*width+1).tile
                _solver._issue(arena.cx, 'stride_copy', dst, bottom.tile, (width, 1))
            extra_slope = extra_slope + middle.where(dm * delta * delta1, 0.).total()
            extra_curve = extra_curve + middle.where(dm * (_square(delta1) - mu*(normal*inv_len - mu)*det), 0.).total()
            arena.trim(cone_mark, (cost, extra_slope, extra_curve))
        first_deriv, half = base1, base2
        if rows:
            active = states * enabled
            first_deriv = base1 + active.where(linear, 0.).total()
            half = base2 + active.where(quadratic, 0.).total()
        deriv = first_deriv + slope + alpha*2.*half + extra_slope
        curve = extra_curve + half*2.
        guarded = _guard_curvature(curve)
        arena.trim(mark, (cost, deriv, guarded))
        return alpha, cost, deriv, guarded

    return evaluate


def emit_linesearch(cx, model, inputs, *, diagnostics=False, running=None, marks=False):
    """Borrow the resident input tiles; return whole caller-owned result tiles.

    ``running`` (a borrowed ``(1, 1)`` float tile, 1 or 0 per environment) leaves out the environments where
    it is 0: their search does not start and returns ``alpha`` 0, so the caller must discard their results.
    ``marks`` appends an ``ls_live`` op after every budget slot, naming the slot's ``chasing`` and
    ``searching`` masks. It emits no instruction; a rolled loop of slots reads it to stop once no
    environment is still searching (``solve_newton._fold_search``).
    """
    arena = _Arena(cx)
    fields = {key: _Tile(arena, tile) for key, tile in inputs.items()}
    search = fields['search']
    jv = arena.own(_matvec.emit_jv(cx, inputs['efc_J'], search.tile))
    mv = arena.own(_dense_mass.emit_mass_product(cx, model, inputs, search.tile))
    evaluate = _prepare(arena, model, fields, jv, mv)
    diag = arena.own(_conv.gather_static(cx, inputs['M'], mass_indices(model)[2])).total()
    trace = diag.op('ge', 1e-15).where(diag, 1e-15)
    norm = _square(search).total().sqrt()
    gtol = trace * norm * float(model.opt.tolerance) * float(model.opt.ls_tolerance)
    active = norm.op('ge', 1e-15)
    if running is not None:
        active = active * _Tile(arena, running)
    zero = fields['cost'].op('fill', 0.)
    one = zero.op('fill', 1.)

    def probe(alpha, valid, index):
        # The probe's index only feeds the diagnostics; without them points carry four tiles, not five.
        point = evaluate(valid.where(alpha, 0.))
        return (*point, index) if diagnostics else point

    def step(point):
        return arena.own(_linesearch_newton_candidate.emit(cx, point[0].tile, point[2].tile, point[3].tile))

    def choose(mask, yes, no):
        return tuple(mask.where(left, right) for left, right in zip(yes, no, strict=True))

    def opposite(left, right):
        return _or((zero > left[2]) * (right[2] > zero), (left[2] > zero) * (zero > right[2]))

    initial = probe(zero, active, zero)
    first = probe(step(initial), active, one)
    second = initial
    count = active * 2.
    stopped = (gtol > abs(first[2])) * _or(zero > first[1], _not(abs(first[0])))
    direction = (zero > first[2]).where(one, -1.)
    bracketed = opposite(initial, first)
    chasing = active * _not(stopped)
    searching = zero
    tried_l = tried_r = tier = streak = zero
    weight_l = weight_r = one
    homes = None
    if marks and model.opt.ls_iterations > 8:
        # Fixed tiles for the state carried between slots: with the same free slots at the start of every
        # slot, the slots emit the same ops and roll into one loop (solve_newton._fold_search rolls budgets
        # above 8 only, so smaller ones keep the plain form).
        state = (*first, *second, count, stopped, chasing, searching, tried_l, tried_r, weight_l, weight_r,
                 tier, streak)
        homes = tuple(arena.temp(*item.tile.shape) for item in state)
        for home, item in zip(homes, state, strict=True):
            cx.issue('copy', home.tile, item.tile)
        first, second = homes[:len(first)], homes[len(first):len(first) + len(second)]
        count, stopped, chasing, searching, tried_l, tried_r, weight_l, weight_r, tier, streak = homes[len(first) * 2:]
        # Slots 2 and 3 may also chase an interior step; a countdown makes that test the same ops in every slot.
        early_slots = zero.op('fill', 2.)
    mark = len(arena.temps)
    budget = max(2, model.opt.ls_iterations)
    for index in range(2, budget):
        signed = first[2] * direction
        same = zero > signed
        proposal = step(first)
        interior = _or((first[0] > proposal) * (proposal > zero), (zero > proposal) * (proposal > first[0]))
        if homes is None:
            may_chase = _or(_not(bracketed), interior) if index < 4 else _not(bracketed)
        else:
            # interior * 1 is interior and interior * 0 is 0, so this is the same mask as the two forms above.
            may_chase = _or(_not(bracketed), interior * early_slots.op('ge', 1.))
        advance = chasing * _not(signed > -gtol) * may_chase
        entering = chasing * _not(advance)
        second = choose(entering * bracketed * same, initial, second)
        ordered = second[0] > first[0]
        entering = entering * opposite(first, second)
        swap = entering * _not(ordered)
        lo, hi = choose(swap, second, first), choose(swap, first, second)
        tried_l = entering.where(_not(ordered), tried_l)
        tried_r = entering.where(ordered, tried_r)
        width = hi[0] - lo[0]
        mid = (lo[0] + hi[0]) * 0.5
        bracket = _or(entering, searching) * (mid > lo[0]) * (hi[0] > mid)
        valid = _or(advance, bracket)

        def inside(alpha, lo=lo, hi=hi):
            return (alpha > lo[0]) * (hi[0] > alpha)

        newton = _not(tier)
        other = step(second)
        alpha_l, alpha_r = swap.where(other, proposal), swap.where(proposal, other)
        valid_l = newton * _not(tried_l) * inside(alpha_l)
        valid_r = newton * _not(tried_r) * inside(alpha_r)
        from_l = valid_l * _not(valid_r * (-lo[2] > hi[2]))
        from_r = valid_r * _not(from_l)
        used_newton = _or(from_l, from_r)
        slope_l = weight_l * lo[2]
        denom = weight_r * hi[2] - slope_l
        safe = _not(denom.op('le', 1e-15))
        fraction = -slope_l * safe.where(denom, 1.).inv()
        fraction = fraction.op('lt', 0.1).where(one * 0.1, fraction)
        secant = lo[0] + fraction.op('lt', 0.9).where(fraction, 0.9) * width
        use_secant = tier.op('lt', 2.) * safe * inside(secant)
        fallback = use_secant.where(secant, mid)
        alpha = advance.where(proposal, from_l.where(alpha_l, from_r.where(alpha_r, fallback)))
        point = probe(alpha, valid, count)
        count = count + valid
        slope = point[2]
        small = gtol > abs(slope)
        monotone = (slope > lo[2]) * (hi[2] > slope)
        stop = bracket * _or(_or(small, _not(abs(slope))), _not(monotone) * _not(abs(alpha - mid)))
        commit = bracket * monotone * _not(stop)
        left, right = commit * (zero > slope), commit * _not(zero > slope)
        success = small * (zero > point[1])
        chasing = advance * _not(success)
        searching = bracket * _not(stop)
        stopped = _or(stopped, _or(stop, advance * success))
        first = choose(_or(advance, _or(stop, left)), point, lo)
        second = choose(advance, lo, choose(right, point, hi))
        tried_l = _or(tried_l, from_l) * _not(left)
        tried_r = _or(tried_r, from_r) * _not(right)

        def weight(old, moved, other):
            halve = other * _not(old.op('le', 1e-15))
            return moved.where(one, halve.where(old * 0.5, old))

        weight_l, weight_r = weight(weight_l, left, right), weight(weight_r, right, left)
        used_mid = _not(_or(used_newton, use_secant))
        reset = _or(used_mid, _not((second[0] - first[0]) > width * 0.5))
        streak = _not(reset) * (streak + used_newton)
        previous = from_l.where(-lo[2], hi[2])
        fast = _or(_or(from_l * right, from_r * left), _not(abs(slope) > previous * 0.5))
        next_tier = used_newton.where(_not(fast * streak.op('lt', 3.)), 2.)
        tier = (bracket * monotone).where(_not(reset) * next_tier, 2.)
        tier = chasing.where(zero, tier)
        streak = bracket * streak
        state = (*first, *second, count, stopped, chasing, searching, tried_l, tried_r, weight_l, weight_r,
                 tier, streak)
        if homes is not None:
            for home, item in zip(homes, state, strict=True):
                if item is not home:
                    cx.issue('copy', home.tile, item.tile)
            cx.issue('offset', early_slots.tile, early_slots.tile, -1.)
            state = homes
            first, second = homes[:len(first)], homes[len(first):len(first) + len(second)]
            (count, stopped, chasing, searching, tried_l, tried_r, weight_l, weight_r, tier,
             streak) = homes[len(first) * 2:]
        arena.trim(mark, state)
        if marks:
            # Once chasing and searching are 0 they stay 0, and every later slot leaves the outputs as they are.
            cx.ops.append(('ls_live', chasing.tile.ref(), searching.tile.ref(), None))

    same = chasing * (zero > first[2] * direction)
    exhausted = same * _not(bracketed)
    second = choose(same * bracketed, initial, second)
    tie = _not(abs(first[1] - second[1]))
    prefer_first = _not(abs(first[2]) > abs(second[2]))
    reverse = chasing * opposite(first, second) * (first[0] > second[0])
    prefer_first = reverse.where(abs(second[2]) > abs(first[2]), prefer_first)
    take = _or(_or(stopped, exhausted), _or(second[1] > first[1], tie * prefer_first))
    best = choose(take, first, second)
    accepted = active * _or(zero > best[1], exhausted)
    alpha = accepted.where(best[0], 0.)
    outputs = dict(alpha=alpha, improvement=accepted.where(-best[1], 0.))
    if diagnostics:
        outputs.update(neval=count, source_index=accepted.where(best[4], 0.))
    for key, direction in (('qacc', search), ('Ma', mv), ('Jaref', jv)):
        outputs[key] = fields[key] + direction*alpha if direction.tile.shape[0] else arena.temp(0, 1)
    arena.trim(0, outputs.values())
    return {key: value.tile for key, value in outputs.items()}


def build(model, G=1):
    try:
        return model.cache((__name__, G), lambda: _build(model, G))
    except _conv.CapacityError as exc:
        raise _conv.CapacityError(f'nv={model.nv}, nefc_max={make_constraint_layout(model).nefc_max}, '
                                  f'G={G}: {exc}; reduce G or max_contact_points') from exc


def _build(model, G, *, diagnostics=False):
    cx = _conv.Context(G)
    rows, dofs = make_constraint_layout(model).nefc_max, model.nv
    cones = len(cone_rows(model).slots)
    sizes = dict(efc_J=(rows, dofs), M=(len(model.M_colind), 1), efc_D=(rows, 1), efc_active=(rows, 1),
                 efc_frictionloss=(rows, 1), Jaref=(rows, 1), qacc=(dofs, 1), search=(dofs, 1), Ma=(dofs, 1),
                 qfrc_smooth=(dofs, 1), cost=(1, 1), gauss=(1, 1), fri=(cones, 6), u=(cones, 6), dm=(cones, 1))
    inputs = {key: cx.temp(*shape, nl.int32 if key == 'efc_active' else nl.float32) for key, shape in sizes.items()}
    outputs = emit_linesearch(cx, model, inputs, diagnostics=diagnostics)
    sources = tuple(key for key in inputs if all(inputs[key].shape))
    targets = tuple(key for key in outputs if all(outputs[key].shape))
    indices = tuple(inputs[key].slot for key in sources)
    dests = tuple(outputs[key].slot for key in targets)
    shapes, types, ops, peak = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops), cx.peak
    cx.instructions['DMA'] += len(indices) + len(dests)

    @nki.jit
    def kernel(arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7=None, arg8=None, arg9=None, arg10=None,
               arg11=None, arg12=None, arg13=None, arg14=None):
        assert peak <= nl.tile_size.sbuf_fmax_bytes
        args = (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11, arg12, arg13, arg14)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) if all(shape) else None
                 for index, shape in enumerate(shapes)]
        for pos, index in enumerate(indices):
            nisa.dma_copy(dst=slots[index], src=args[pos])
        execute_ops(slots, ops)
        results = []
        for index in dests:
            out = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            results.append(out)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, tuple(outputs), G, cx.instructions, peak, kernel,
                        tuple(shapes[index] for index in indices),
                        tuple(np.int32 if key == 'efc_active' else np.float32 for key in sources), sources, targets)
