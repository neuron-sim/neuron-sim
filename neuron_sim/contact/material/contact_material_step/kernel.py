"""Slot-parallel material selection and normal restitution for assembled contacts."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.contact.material.contact_material_step.static import BINDING, PARAMS, candidate_pairs
from neuron_sim.contact.slots import contact_sensor_gather as gather
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.types import make_data_class

_Data = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))
_INT = {'contact_cand', 'contact_geom', 'contact_dim', 'pair_id', 'active', 'enabled'}
_WIDTH = dict(contact_geom=2, contact_pos=3, contact_frame=9, contact_friction=5,
              contact_solref=2, contact_solreffriction=2, contact_solimp=5)


def bind(model, data, *, geom_material, pair_override=None, enabled=True):
    """Bind runtime tables; -1 in the private override input means no override supplied."""
    if data.dtype != np.float32:
        raise TypeError('kernel simulation requires float32 Data')

    def table(values, count):
        values = np.asarray(values, np.float32)
        if values.shape not in ((count, 2), (data.nenv, count, 2)):
            raise ValueError(f'expected material table (..., {count}, 2)')
        if not np.isfinite(values).all() or (values < 0).any() or (values[..., 0] > 1).any():
            raise ValueError('expected restitution in [0,1] and nonnegative finite threshold')
        return np.broadcast_to(values, (data.nenv, count, 2))

    shape = data.contact_cand.shape
    fields = {name: getattr(data, name) for name in BINDING.reads[:-3]}
    fields['geom_material'] = table(geom_material, model.ngeom)
    fields['pair_override'] = (table(pair_override, model.npair) if pair_override is not None else
                               np.broadcast_to(np.float32(-1), (data.nenv, model.npair, 2)))
    fields['enabled'] = np.broadcast_to(np.asarray(enabled, np.bool_), shape)
    fields.update(pair_id=np.empty(shape, np.int32), active=np.empty(shape, np.bool_))
    for name in BINDING.writes[-4:]:
        fields[name] = np.empty(shape, np.float32)
    return _Data(data.nenv, data.dtype, **fields)


def _lower(slots, ops):
    for op, dest, left, right in ops:
        if op == 'match_geom':
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right), op=nl.equal, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, ((op, dest, left, right),))


def _identity(cx, candidates, outputs):
    fields = cx.fields
    cand, geom = fields['contact_cand'], fields['contact_geom']
    live = cx.binary('greater', fields['contact_includemargin'], fields['contact_dist'])
    present = cx.binary('ge', cand, 0)
    cx.issue('mul', live, live, present)
    cx.release(present)
    bounded = cx.binary('lt', cand, candidates.shape[0])
    cx.issue('mul', bounded, bounded, live)
    record, = gather.emit(cx, bounded, cand, candidates)
    matches = []
    for side in range(2):
        same = cx.temp(*geom.shape)
        for col in range(2):
            cx.ops.append(('match_geom', same.cols(col).ref(), geom.cols(col).ref(), record.cols(col ^ side).ref()))
            cx.instructions['Vector'] += 1
        matches.append(cx.binary('mul', same.cols(0), same.cols(1)))
        cx.release(same)
    active = outputs['active']
    cx.issue('add', active, *matches)
    cx.issue('mul', active, active, bounded)
    for tile in (*matches, bounded):
        cx.release(tile)
    for name, source in [('contact_cand', cand), ('contact_geom', geom), ('pair_id', record.cols(2)),
                         *((key, fields[key]) for key in PARAMS)]:
        target = outputs[name]
        cx.issue('fill', target, target, -1 if name in ('contact_cand', 'contact_geom', 'pair_id') else 0)
        if name == 'contact_cand':
            invalid = cx.temp(*cand.shape, nl.int32)
            cx.issue('fill', invalid, invalid, -2)
            cx.issue('copy_if', target, invalid, live)
            cx.release(invalid)
        for col in range(target.shape[1]):
            cx.issue('copy_if', target.cols(col), source.cols(col), active)
    cx.release(live)
    cx.release(record)


def _side(cx, metadata, active, geom):
    fields = cx.fields
    info, material = gather.emit(cx, active, geom, metadata, fields['geom_material'])
    velocity, = gather.emit(cx, active, info.cols(0), fields['cvel'])
    center, = gather.emit(cx, active, info.cols(1), fields['subtree_com'])
    offset = cx.binary('sub', fields['contact_pos'], center)
    cx.release(center)
    point = _math.emit_cross(cx, velocity.cols(0, 3), offset)
    cx.release(offset)
    cx.issue('add', point, point, velocity.cols(3, 3))
    cx.release(velocity)
    return info, material, point


def _mix(cx, rule, left, right, outputs):
    first, second = left[1], right[1]
    coefficient, threshold = outputs['restitution'], outputs['threshold']
    for col, target in enumerate((coefficient, threshold)):
        lhs, rhs = first.cols(col), second.cols(col)
        if not col and rule in ('mean', 'product'):
            cx.issue('mul' if rule == 'product' else 'add', target, lhs, rhs)
            if rule == 'mean':
                cx.issue('scale', target, target, .5)
        else:
            larger = cx.binary('greater', lhs, rhs)
            base, swap = (lhs, rhs) if not col and rule == 'min' else (rhs, lhs)
            cx.issue('copy', target, base)
            cx.issue('copy_if', target, swap, larger)
            cx.release(larger)
    for winner, other in ((left, right), (right, left)):
        higher = cx.binary('greater', winner[0].cols(2), other[0].cols(2))
        cx.issue('copy_if', coefficient, winner[1].cols(0), higher)
        cx.issue('copy_if', threshold, winner[1].cols(1), higher)
        cx.release(higher)
    if 'pair_override' in cx.fields:
        pair = outputs['pair_id']
        explicit = cx.binary('ge', pair, 0)
        override, = gather.emit(cx, explicit, pair, cx.fields['pair_override'])
        supplied = cx.binary('ge', override.cols(0), 0.)
        cx.issue('mul', explicit, explicit, supplied)
        cx.issue('copy_if', coefficient, override.cols(0), explicit)
        cx.issue('copy_if', threshold, override.cols(1), explicit)
        for tile in (supplied, explicit, override):
            cx.release(tile)


def emit(cx, constants, rule):
    """Borrow inputs and static tables; return owned output tiles in binding order."""
    candidates, metadata = constants
    rows = cx.fields['contact_cand'].shape[0]
    outputs = {name: cx.temp(rows, _WIDTH.get(name, 1), nl.int32 if name in _INT else nl.float32)
               for name in BINDING.writes}
    _identity(cx, candidates, outputs)
    active = outputs['active']
    left, right = (_side(cx, metadata, active, outputs['contact_geom'].cols(side)) for side in range(2))
    _mix(cx, rule, left, right, outputs)
    relative = cx.binary('sub', right[2], left[2])
    for tile in (*left, *right):
        cx.release(tile)
    speed = _math.emit_dot3(cx, relative, cx.fields['contact_frame'].cols(0, 3))
    cx.release(relative)
    normal = outputs['normal_velocity']
    cx.issue('fill', normal, normal, 0.)
    cx.issue('copy_if', normal, speed, active)
    cx.release(speed)
    approach = cx.binary('neg', normal)
    closing = cx.binary('greater', approach, outputs['threshold'])
    cx.issue('mul', closing, closing, cx.fields['enabled'])
    cx.issue('mul', approach, approach, outputs['restitution'])
    target = outputs['restitution_target']
    cx.issue('fill', target, target, 0.)
    cx.issue('copy_if', target, approach, closing)
    cx.release(approach)
    cx.release(closing)
    return tuple(outputs.values())


class _MaterialKernel(_conv.Kernel):
    def simulate(self, data):
        result = super().simulate(data)
        if (result.contact_cand == -2).any():
            raise ValueError('contact_geom does not match contact_cand')
        return result


def _build(model, group, rule):
    layout = make_contact_layout(model)
    rows = layout.ncon_max
    if not rows:
        return _conv.Schedule(())
    cx = _conv.Context(group)
    tables = dict(cvel=(model.nbody, 6), subtree_com=(model.nbody, 3), geom_material=(model.ngeom, 2),
                  pair_override=(model.npair, 2))
    for name in BINDING.reads:
        count, width = tables.get(name, (rows, _WIDTH.get(name, 1)))
        if count:
            cx.fields[name] = cx.temp(count, width, nl.int32 if name in _INT else nl.float32)
    names = tuple(cx.fields)
    pairs = candidate_pairs(model)
    candidates = np.concatenate((layout.pair_geom[pairs], layout.pair_id[pairs, None]), axis=1)
    body = model.geom_bodyid
    priorities = np.unique(model.geom_priority, return_inverse=True)[1]
    metadata = np.stack((body, model.body_rootid[body], priorities), axis=1)
    constants = tuple(cx.temp(len(table), 3, nl.int32) for table in (candidates, metadata))
    values = tuple(np.broadcast_to(table.astype(np.int32), cx.shapes[tile.slot]).copy()
                   for table, tile in zip((candidates, metadata), constants, strict=True))
    targets = tuple(tile.slot for tile in emit(cx, constants, rule))
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    inputs = len(names)
    cx.instructions['DMA'] = inputs + len(values) + len(targets)

    @nki.jit
    def kernel(cand, geom, dist, pos, frame, dim, margin, friction, solref, friction_ref, solimp,
               cvel, com, material, override, enabled=None):
        args = (cand, geom, dist, pos, frame, dim, margin, friction, solref, friction_ref, solimp,
                cvel, com, material, override, enabled)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(inputs):
            nisa.dma_copy(dst=slots[index], src=args[index])
        for index in range(2):
            nisa.dma_copy(dst=slots[inputs + index], src=_conv.shared_constant(values[index]))
        gather.execute_ops(slots, ops, _lower)
        results = tuple(nl.ndarray(shapes[slot], types[slot], buffer=nl.shared_hbm) for slot in targets)
        for index, slot in enumerate(targets):
            nisa.dma_copy(dst=results[index], src=slots[slot])
        return results

    return _MaterialKernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                           kernel, shapes[:inputs], tuple(np.dtype(dtype) for dtype in types[:inputs]), names)


def build(model, G=1, *, restitution_rule='mean'):
    """Specialize only the model, group width and equal-priority rule; empty layouts need no launch."""
    if restitution_rule not in ('mean', 'product', 'min', 'max'):
        raise ValueError(f'Unknown restitution mix rule: {restitution_rule!r}')
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')
    return model.cache((__name__, G, restitution_rule), lambda: _build(model, G, restitution_rule))


def run(model, data, *, geom_material, restitution_rule, pair_override=None, enabled=True, G=1):
    """Run the material segment on the simulator and return the material write set."""
    bound = bind(model, data, geom_material=geom_material, pair_override=pair_override, enabled=enabled)
    program = build(model, G, restitution_rule=restitution_rule)
    if isinstance(program, _conv.Kernel):
        bound = program.simulate(bound)
    return {name: getattr(bound, name) for name in BINDING.writes}
