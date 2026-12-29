"""Resident CRB, point Jacobians and two velocity states of Newton–Euler."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.constraint.core import efc_jac as _efc_jac
from neuron_sim.rigid.core.com_vel import kernel as com_vel
from neuron_sim.rigid.core.crb import kernel as crb
from neuron_sim.rigid.core.rne import kernel as rne
from neuron_sim.rigid.tendons.tendon_bias import kernel as tendon_bias
from neuron_sim.rigid.tendons.tendon_bias.static import tables as tendon_bias_tables
from neuron_sim.rigid.core.crb.static import indices
from neuron_sim.rigid.core.dynamics_query.static import BINDING as LEAF
from neuron_sim.rigid.core.dynamics_query.static import RESIDENT as BINDING
from neuron_sim.rigid.core.dynamics_query.static import body_records


def _spatial_armature(model):
    """True when a spatial tendon with armature adds a velocity bias (the step's tendon_bias segment)."""
    return bool(len(indices(model)[4])) and bool(len(tendon_bias_tables(model.cast(np.float32))[1]))


def emit(cx, model, constants):
    """Borrow COM and query inputs, return five owned output tiles.

    With a spatial tendon with armature, ``site_xpos`` and ``ten_J`` are also borrowed and the
    tendon-armature bias is added to the velocity bias, as the step adds it to ``qfrc_bias``.
    """
    fields = cx.fields
    width = model.nv
    pairs = [(0, body) for body in range(model.nbody)]
    jacp, jacr = _efc_jac.emit_pair(cx, model, fields['cdof'], fields['subtree_com'], fields['points'],
                                    pairs, contact_cand=fields['body_ids'])
    fields['crb'] = cx.temp(model.nbody, 10)
    fields['M'] = cx.temp(model.nC, 1)
    crb.emit(cx, model, constants)
    cx.release(fields.pop('crb'))
    rows, cols = indices(model)[:2]
    dense = cx.temp(width * width, 1)
    cx.issue('fill', dense, dense, 0.)
    _conv.scatter_static(cx, dense, rows * width + cols, fields['M'])
    lower = np.flatnonzero(rows != cols)
    if len(lower):
        values = _conv.gather_static(cx, fields['M'], lower)
        _conv.scatter_static(cx, dense, cols[lower] * width + rows[lower], values)
        cx.release(values)
    cx.release(fields.pop('M'))

    fields['cvel'] = cx.temp(model.nbody, 6)
    fields['cdof_dot'] = cx.temp(width, 6)
    fields['qfrc_bias'] = cx.temp(width, 1)
    com_vel.emit(cx, model, ())
    rne.emit(cx, model, ())
    if _spatial_armature(model):
        newton_euler = fields['qfrc_bias']
        tendon_bias.emit(cx, model, ())
        if fields['qfrc_bias'] is not newton_euler:
            cx.release(newton_euler)
    velocity_bias = fields.pop('qfrc_bias')
    speed = fields['qvel']
    fields['qvel'] = cx.temp(width, 1)
    for name in ('qvel', 'cdof_dot', 'cvel'):
        cx.issue('fill', fields[name], fields[name], 0.)
    fields['qfrc_bias'] = cx.temp(width, 1)
    rne.emit(cx, model, ())
    gravity = fields.pop('qfrc_bias')
    cx.issue('sub', velocity_bias, velocity_bias, gravity)
    for name in ('qvel', 'cdof_dot', 'cvel'):
        cx.release(fields.pop(name))
    fields['qvel'] = speed
    return jacp, jacr, dense, gravity, velocity_bias


def _build(model, group):
    cx = _conv.Context(group)
    simple, tendons = indices(model)[3:]
    count = 6 + bool(len(tendons)) + _spatial_armature(model)
    inputs = LEAF.reads[:count]
    sizes = ((model.nv, 6), (model.nbody, 3), (model.nbody, 10), (model.nv, 1), (1, 3), (1, 1),
             (model.ntendon, model.nv), (model.nsite, 3))
    for name, size in zip(inputs, sizes[:count], strict=True):
        cx.fields[name] = cx.temp(*size, dtype=nl.int32 if name == 'body_ids' else nl.float32)
    constants, arrays = {}, []
    for name, array in (('armature', model.dof_armature), ('simple', model.dof_M0[simple])):
        if len(array):
            tile = cx.temp(len(array), 1)
            constants[name] = tile
            arrays.append(np.broadcast_to(array.astype(np.float32)[:, None], cx.shapes[tile.slot]).copy())
    destinations = tuple(tile.slot for tile in emit(cx, model, constants))
    const_slots = tuple(tile.slot for tile in constants.values())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(arrays) + len(destinations)

    @nki.jit
    def kernel(cdof, subtree_com, cinert, qvel, points, body_ids, ten_J=None, site_xpos=None):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        args = (cdof, subtree_com, cinert, qvel, points, body_ids, ten_J, site_xpos)
        for index in range(len(inputs)):
            nisa.dma_copy(dst=slots[index], src=args[index])
        for index, slot in enumerate(const_slots):
            nisa.dma_copy(dst=slots[slot], src=_conv.shared_constant(arrays[index]))
        _efc_jac.execute_ops(slots, ops)
        results = []
        for slot in destinations:
            result = nl.ndarray(shapes[slot], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[slot])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(LEAF.segment, LEAF.reads, LEAF.writes, group, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], dtypes[:len(inputs)], input_names=inputs)


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))


def build_resident(model, G=1):
    """Kinematics, the step's centre-of-mass pass, tendons, then the query, on resident state.

    When the step uses per-environment body records (``static.body_records``), the centre-of-mass pass
    reads them as the step does, so mass, gravity and bias match the dynamics the step integrates. Its
    ``xipos`` output goes to a scratch value, since kinematics defines ``xipos`` in this plan.
    """
    from neuron_sim.runtime import layout
    from neuron_sim.runtime import plan as _plan
    from neuron_sim.runtime import resident_plan as _resident_plan
    from neuron_sim.rigid.core.body_override_com_pos import kernel as body_override_com_pos
    from neuron_sim.rigid.core.body_override_com_pos.static import OVERRIDES
    from neuron_sim.rigid.core.com_pos import kernel as com_pos
    from neuron_sim.rigid.core.kinematics import kernel as kinematics
    from neuron_sim.rigid.tendons.tendon import kernel as tendon

    if G != 1:
        raise ValueError('resident queries require G=1')
    records = body_records(model)
    if records is None:
        centre = (com_pos.build(model), {})
    else:
        centre = (body_override_com_pos.build(model), dict(zip(OVERRIDES, records[1], strict=True)))
    kernels = [(kinematics.build(model), {}), centre]
    if len(indices(model)[4]):
        kernels.append((tendon.build(model), {}))
    kernels.append((build(model), {}))
    known = set(layout.table(model)) | {spec.name for item in _plan.declarations(model)
                                        for spec in (*getattr(item, 'state', ()), *getattr(item, 'inputs', ()))}
    inputs, values, steps = {}, {}, []
    for kernel, renamed in kernels:
        reads = kernel.reads if kernel.input_names is None else kernel.input_names
        writes = kernel.writes if kernel.output_names is None else kernel.output_names
        sources = {name: renamed.get(name, name) for name in reads}
        # The record centre-of-mass pass also writes xipos, which kinematics already defines here and the
        # query does not read: keep that output in a scratch value.
        targets = {name: ('record_xipos' if kernel is centre[0] and name == 'xipos' else name) for name in writes}
        # A record port read from a batch field of another name is typed by that field.
        auxiliary = {port: field for port, field in renamed.items() if port != field and port not in known}
        inputs.update({name: name for name in sources.values() if name not in values})
        values.update((local, _resident_plan.Tensor((model.nbody, 3)) if local == 'record_xipos' else local)
                      for local in targets.values())
        steps.append(_resident_plan.Stage(kernel.segment, kernel, sources, targets, auxiliary=auxiliary))
    return _resident_plan.Plan(inputs, values, tuple(steps), {name: name for name in BINDING.writes})
