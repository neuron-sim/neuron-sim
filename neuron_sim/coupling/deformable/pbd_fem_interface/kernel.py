"""Resident Jacobi projection between PBD material points and FEM faces, each tie scaled by its nodes' tie count."""

from collections import namedtuple
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_correction_gather import emit_count, emit_row_scale
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.coupling.deformable.pbd_fem_interface.static import BINDING

InterfaceStep = namedtuple('InterfaceStep', BINDING.writes)
_INPUTS = tuple(name for name in BINDING.reads if name not in ('pbd_nodes', 'fem_nodes', 'iterations'))
_MASKS = {'pbd_valid', 'fem_valid', 'interface_valid', 'previous_valid', 'warm_start',
          'active', 'responsive', 'history_valid'}
_HISTORY = {'pbd_anchor', 'fem_anchor', 'residual', 'multiplier_history', 'delta_multiplier'}
_SIDES = ('pbd', 'fem')


def _reciprocal(cx, value):
    return cx.binary('recip_exact', value)


def _xyz(cx, column):
    result = cx.temp(column.shape[0], 3)
    for axis in range(3):
        cx.issue('copy', result.cols(axis), column)
    return result


def _positive(cx, value):
    zero = cx.binary('fill', value, 0.)
    result = cx.binary('greater', value, zero)
    cx.release(zero)
    return result


def _prepare(cx, side, groups, active):
    fields = cx.fields
    position = fields[side + '_position']
    valid = fields[side + '_valid']
    mass = cx.select(valid, fields[side + '_inv_mass'], 0.)
    dynamic = _positive(cx, mass)
    cx.issue('fill', position, position, 0.)
    for axis in range(3):
        cx.issue('copy_if', position.cols(axis), fields[side + '_original'].cols(axis), valid)
        cx.issue('copy_if', position.cols(axis), fields[side + '_predicted'].cols(axis), dynamic)
    for indices in groups:
        present = conv.gather_static(cx, valid, indices)
        cx.issue('mul', active, active, present)
        cx.release(present)
    return mass, dynamic


def _material(cx, side, groups, active, mass):
    effective = cx.fields[side + '_inv_effective_mass']
    cx.issue('fill', effective, effective, 0.)
    members = []
    for local, indices in enumerate(groups):
        weight = cx.select(active, cx.fields[side + '_weights'].cols(local), 0.)
        response = conv.gather_static(cx, mass, indices)
        cx.issue('mul', response, response, weight)
        term = cx.binary('mul', weight, response)
        cx.issue('add', effective, effective, term)
        members.append((indices, _xyz(cx, weight), _xyz(cx, response)))
        for tile in (term, weight, response):
            cx.release(tile)
    cx.release(mass)
    return members


def _apply(cx, side, members, change):
    position = cx.fields[side + '_position']
    correction = cx.binary('fill', position, 0.)
    terms = [cx.binary('mul', response, change) for _, _, response in members]
    for slot in range(change.shape[0]):
        for (indices, _, _), term in zip(members, terms, strict=True):
            target = correction.rows(indices[slot], 1)
            cx.issue('add', target, target, term.rows(slot, 1))
    for term in terms:
        cx.release(term)
    magnitude = cx.binary('abs', correction)
    changed = _positive(cx, magnitude)
    cx.release(magnitude)
    cx.issue('add' if side == 'pbd' else 'sub', correction, position, correction)
    cx.issue('copy_if', position, correction, changed)
    cx.release(changed)
    cx.release(correction)


def _seed(cx, destination, solve, share):
    fields = cx.fields
    previous = fields['previous_multiplier']
    exponent = cx.binary('mask_bits', previous, 0x7f800000)
    finite = cx.binary('le', exponent, 2.**127)
    cx.release(exponent)
    reuse = cx.temp(finite.shape[0], 1)
    cx.issue('min_cols', reuse, finite)
    cx.release(finite)
    for name in ('previous_valid', 'warm_start'):
        enabled = cx.binary('ge', fields[name], 1)
        cx.issue('mul', reuse, reuse, enabled)
        cx.release(enabled)
    cx.issue('mul', reuse, reuse, solve)
    inverse = emit_recip(cx, fields['previous_timestep'], seed=_reciprocal, steps=0)
    cx.issue('mul', inverse, inverse, fields['timestep'])
    cx.issue('mul', inverse, inverse, inverse)
    cx.issue('scale', inverse, inverse, 0.5)            # half the force-preserving seed, as the reference
    for axis in range(3):
        cx.issue('copy_if', destination.cols(axis), previous.cols(axis), reuse)
        cx.issue('mul_rows', destination.cols(axis), destination.cols(axis), inverse)
        cx.issue('mul', destination.cols(axis), destination.cols(axis), share)
    cx.release(inverse)
    cx.release(reuse)


def emit(cx, model, constants):
    groups, rounds = model
    fields = cx.fields
    count = fields['active'].shape[0]
    active = cx.binary('ge', fields['interface_valid'], 1)
    states = {side: _prepare(cx, side, groups[side], active) for side in _SIDES}
    cx.issue('copy', fields['active'], active)
    members = {side: _material(cx, side, groups[side], active, states[side][0]) for side in _SIDES}
    sampling = _xyz(cx, active)
    cx.release(active)
    total = cx.binary('add', fields['pbd_inv_effective_mass'], fields['fem_inv_effective_mass'])
    solve = _positive(cx, total)
    cx.issue('copy', fields['responsive'], solve)
    history = fields['multiplier_history']
    current = history.rows(0, count)
    cx.issue('fill', current, current, 0.)
    step = fields['timestep']
    if rounds:
        cx.issue('copy', fields['history_valid'], solve)
        square = cx.binary('mul', step, step)
        inverse = emit_recip(cx, square, seed=_reciprocal, steps=0)
        cx.release(square)
        material = cx.select(solve, fields['compliance'], 0.)
        cx.issue('mul_rows', material, material, inverse)
        cx.release(inverse)
        cx.issue('add', total, total, material)
        scale = emit_recip_or(cx, total, solve, 0., seed=_reciprocal, steps=0)
        alpha = _xyz(cx, material)
        cx.issue('neg', scale, scale)
        # Responsive ties at each of their nodes. A round scales each tie's change by the reciprocal of the largest
        # count among its nodes on either side (the smaller of the two sides' reciprocals), for the multiplier and
        # the motion alike; the seed (half the last multiplier) moves all ties at once and takes the same fraction.
        shares = []
        for side in _SIDES:
            ties = cx.binary('fill', fields[side + '_inv_mass'], 0.)
            emit_count(cx, ties, solve, tuple(zip(*groups[side], strict=True)))
            shares.append(emit_row_scale(cx, ties, np.stack(groups[side], axis=1)))
            cx.release(ties)
        smaller = cx.binary('greater', shares[0], shares[1])
        cx.issue('copy_if', shares[0], shares[1], smaller)
        cx.release(smaller)
        cx.issue('mul', scale, scale, shares[0])
        cx.release(shares[1])
        factor = _xyz(cx, scale)
        solving = _xyz(cx, solve)
        cx.release(scale)
        cx.release(material)
        _seed(cx, current, solve, shares[0])
        cx.release(shares[0])
        for side in _SIDES:
            _apply(cx, side, members[side], current)
    else:
        cx.issue('fill', fields['history_valid'], fields['history_valid'], 0.)
    cx.release(total)
    cx.release(solve)
    for index in range(rounds + 1):
        offset = index * count
        anchors = []
        for side in _SIDES:
            anchor = fields[side + '_anchor'].rows(offset, count)
            sample = cx.binary('fill', anchor, 0.)
            for indices, weight, _ in members[side]:
                point = conv.gather_static(cx, fields[side + '_position'], indices)
                cx.issue('mul', point, point, weight)
                cx.issue('add', sample, sample, point)
                cx.release(point)
            cx.issue('fill', anchor, anchor, 0.)
            cx.issue('copy_if', anchor, sample, sampling)
            cx.release(sample)
            anchors.append(anchor)
        gap = fields['residual'].rows(offset, count)
        cx.issue('sub', gap, *anchors)
        if index < rounds:
            delta = fields['delta_multiplier'].rows(offset, count)
            change = cx.binary('mul', current, alpha)
            cx.issue('add', change, gap, change)
            cx.issue('mul', change, change, factor)
            cx.issue('fill', delta, delta, 0.)
            cx.issue('copy_if', delta, change, solving)
            cx.release(change)
            following = history.rows(offset + count, count)
            cx.issue('add', following, current, delta)
            current = following
            for side in _SIDES:
                _apply(cx, side, members[side], delta)
    cx.issue('copy', fields['multiplier'], current)
    cx.release(sampling)
    if rounds:
        cx.release(alpha)
        cx.release(factor)
        cx.release(solving)
    inverse = emit_recip(cx, step, seed=_reciprocal, steps=0)
    for side in _SIDES:
        for _, weight, response in members[side]:
            cx.release(weight)
            cx.release(response)
        dynamic = states[side][1]
        velocity = fields[side + '_velocity']
        cx.issue('fill', velocity, velocity, 0.)
        diff = cx.binary('sub', fields[side + '_position'], fields[side + '_original'])
        for axis in range(3):
            cx.issue('mul_rows', diff.cols(axis), diff.cols(axis), inverse)
            cx.issue('copy_if', velocity.cols(axis), diff.cols(axis), dynamic)
        cx.release(diff)
        cx.release(dynamic)
    cx.release(inverse)


def build(m, G=1):
    """Specialize only the shared incidence tables, dimensions and round count."""
    cx = conv.Context(G)
    outputs = tuple(name for name in BINDING.writes if name != 'delta_multiplier' or m.iterations)
    for name in (*_INPUTS, *outputs):
        shape = getattr(m, name).shape[1:]
        width = shape[-1] if len(shape) > 1 else 1
        rows = 1 if not shape else shape[0] * (shape[1] if len(shape) == 3 else 1)
        cx.fields[name] = cx.temp(rows, width, nl.int32 if name in _MASKS else nl.float32)
    emit(cx, (m.groups, m.iterations), ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    targets = tuple(cx.fields[name].slot for name in outputs)
    cx.instructions['DMA'] += len(_INPUTS) + len(outputs)
    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError(f'{cx.slot_bytes} bytes per partition')

    @nki.jit
    def project(dt, pbd_start, pbd_free, pbd_mass, pbd_valid, pbd_weights,
                fem_start, fem_free, fem_mass, fem_valid, fem_weights, compliance, enabled,
                previous, previous_valid, old_dt, warm):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (dt, pbd_start, pbd_free, pbd_mass, pbd_valid, pbd_weights,
                  fem_start, fem_free, fem_mass, fem_valid, fem_weights, compliance, enabled,
                  previous, previous_valid, old_dt, warm)
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = [nl.ndarray(shapes[slot], dtype=dtypes[slot], buffer=nl.shared_hbm) for slot in targets]
        for index, slot in enumerate(targets):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        return tuple(result)

    types = tuple(np.int32 if name in _MASKS else np.float32 for name in _INPUTS)
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       project, shapes[:len(types)], types, _INPUTS, outputs)


class _Batch(SimpleNamespace):
    dtype = np.float32

    def replace(self, **outputs):
        for name in BINDING.writes[4:]:
            field = outputs[name]
            outputs[name] = field[:, :, :self.count] if name in _HISTORY else field[:, :self.count]
        return InterfaceStep(**outputs)


def pack(timestep, pbd_original, pbd_predicted, pbd_inv_mass, pbd_valid, pbd_nodes, pbd_weights,
         fem_original, fem_predicted, fem_inv_mass, fem_valid, fem_nodes, fem_weights,
         compliance, interface_valid, iterations, previous_multiplier=None, previous_valid=None,
         previous_timestep=None, warm_start=False):
    values = locals()
    step = np.asarray(timestep, np.float32)
    if step.ndim or not np.isfinite(step) or step <= 0:
        raise ValueError('expected finite positive scalar timestep')
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    nenv, count = len(pbd_original), len(fem_nodes)
    shape = (nenv, count)
    data = _Batch(nenv=nenv, count=count, iterations=int(iterations), groups={},
                  timestep=np.broadcast_to(step, (nenv,)))

    def slots(value, *extra, mask=False):
        array = np.broadcast_to(np.asarray(value, None if mask else np.float32), (*shape, *extra))
        if mask and array.dtype != np.bool_:
            raise TypeError('expected boolean mask')
        return array if count else np.zeros((nenv, 1, *extra), array.dtype)

    data.interface_valid = slots(interface_valid, mask=True)
    data.warm_start = slots(warm_start, mask=True)
    data.compliance = slots(compliance)
    for side in _SIDES:
        nodes = values[side + '_nodes']
        valid = values[side + '_valid']
        mass = values[side + '_inv_mass']
        if valid.ndim != 2 or len(valid) != nenv or valid.dtype != np.bool_ or mass.shape != valid.shape:
            raise ValueError('expected per-node masses and boolean validity')
        if mass.dtype != np.float32 or not np.isfinite(mass[valid]).all() or (mass[valid] < 0).any():
            raise ValueError('expected finite nonnegative float32 inverse masses')
        for suffix in ('_original', '_predicted'):
            field = values[side + suffix]
            if field.shape != (*valid.shape, 3) or field.dtype != np.float32:
                raise TypeError('expected float32 positions (E,N,3)')
            setattr(data, side + suffix, field)
        setattr(data, side + '_valid', valid)
        setattr(data, side + '_inv_mass', mass)
        if nodes.ndim != 2 or len(nodes) != count or not nodes.shape[1] or nodes.dtype.kind not in 'iu':
            raise ValueError('expected integer node groups (C,K)')
        if side == 'fem' and nodes.shape[1] != 3:
            raise ValueError('expected triangular faces')
        rows = []
        for slot, row in enumerate(nodes):
            indices = tuple(map(int, row))
            if len(set(indices)) != len(row) or min(indices) < 0 or max(indices) >= valid.shape[1]:
                if data.interface_valid[:, slot].any():
                    raise ValueError('enabled groups require distinct in-range nodes')
                indices = (0,) * len(row)
            rows.append(indices)
        data.groups[side] = tuple(zip(*(rows or [(0,) * nodes.shape[1]]), strict=True))
        setattr(data, side + '_weights', slots(values[side + '_weights'], nodes.shape[1]))
        for suffix in ('_position', '_velocity'):
            setattr(data, side + suffix, np.empty((*valid.shape, 3), np.float32))
    if not iterations or previous_multiplier is None or not data.warm_start.any():
        previous_multiplier, previous_valid, previous_timestep = 0., False, step
    elif np.shape(previous_multiplier) != (*shape, 3) or np.shape(previous_valid) != shape:
        raise ValueError('expected previous multipliers and validity per interface')
    data.previous_multiplier = slots(previous_multiplier, 3)
    data.previous_valid = slots(previous_valid, mask=True)
    old = np.asarray(previous_timestep, np.float32)
    if old.ndim or not np.isfinite(old) or old <= 0:
        requested = data.previous_valid & data.warm_start & data.interface_valid
        if (requested & np.isfinite(data.previous_multiplier).all(axis=-1)).any():
            raise ValueError('expected positive previous timestep for warm starts')
        old = step
    data.previous_timestep = np.broadcast_to(old, (nenv,))
    for name in BINDING.writes[4:]:
        tail = (max(count, 1),)
        if name in _HISTORY:
            tail = (data.iterations + int(name != 'delta_multiplier'), *tail, 3)
        elif name == 'multiplier':
            tail = (*tail, 3)
        setattr(data, name, np.empty((nenv, *tail), bool if name in _MASKS else np.float32))
    return data


def pbd_fem_interface(timestep, pbd_original, pbd_predicted, pbd_inv_mass, pbd_valid, pbd_nodes, pbd_weights,
                      fem_original, fem_predicted, fem_inv_mass, fem_valid, fem_nodes, fem_weights,
                      compliance, interface_valid, iterations, previous_multiplier=None, previous_valid=None,
                      previous_timestep=None, warm_start=False):
    data = pack(**locals())
    return build(data).simulate(data)
