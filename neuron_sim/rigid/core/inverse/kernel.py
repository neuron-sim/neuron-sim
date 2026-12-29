"""Final inverse forces on resident environment tiles."""

from math import prod

import numpy as np
import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.runtime import layout
from neuron_sim.runtime import conv
from neuron_sim.rigid.integrators.integrate_implicit import kernel as implicit
from neuron_sim.primitives.matvec import emit_jv
from neuron_sim.primitives.vector_math.kernel import emit_mul_m
from neuron_sim.rigid.core.solve_m.kernel import emit_solve
from neuron_sim.rigid.core.factor_m.static import diagonal_addresses
from neuron_sim.rigid.integrators.integrate_implicit.static import implicit_tables
from neuron_sim.rigid.core.inverse.static import BINDING, CONSTRAINT_READS, check_options, constrained, euler_damping
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.solver.core.solver_common import kernel as objective
from neuron_sim.types import DisableBit, EnableBit, IntegratorType


def _mode(model):
    check_options(model)
    if model.opt.enableflags & EnableBit.INVDISCRETE:
        if model.opt.integrator == IntegratorType.EULER:
            return 'euler' if euler_damping(model) else None
        if model.opt.integrator == IntegratorType.IMPLICITFAST:
            return 'implicitfast'
        if model.opt.integrator == IntegratorType.RK4:
            raise RuntimeError('discrete inverse dynamics is not supported by RK4 integrator')
        raise NotImplementedError(f'inverse: integrator {model.opt.integrator}')
    return None


def _free_product(cx, block, lookup, scaled, step, force):
    body, dofs, addresses, rows, cols, deriv_addresses, deriv_rows, deriv_cols = block
    mass = cx.fields['M']
    matrix = cx.temp(36, 1)
    cx.issue('fill', matrix, matrix, 0.)
    for address, row, col in zip(addresses, rows, cols, strict=True):
        value = mass.rows(int(address), 1)
        cx.issue('copy', matrix.rows(int(6 * row + col), 1), value)
        if row != col:
            cx.issue('copy', matrix.rows(int(6 * col + row), 1), value)
    for address, row, col in zip(deriv_addresses, deriv_rows, deriv_cols, strict=True):
        entry = matrix.rows(int(6 * row + col), 1)
        cx.issue('sub', entry, entry, scaled.rows(lookup[int(address)], 1))
    upper, lower = implicit._bias(cx, body, dofs)
    for row, dof in enumerate(dofs):
        target = force.rows(int(dof), 1)
        for col, source in enumerate(dofs):
            entry = matrix.rows(6 * row + col, 1)
            if col >= 3:
                block_row = upper if row < 3 else lower
                delta = cx.binary('scale', block_row.cols(3 * (row % 3) + col - 3), step)
                cx.issue('add', entry, entry, delta)
                cx.release(delta)
            acceleration = cx.fields['qacc'].rows(int(source), 1)
            if col == 0:
                cx.issue('mul', target, entry, acceleration)
            else:
                term = cx.binary('mul', entry, acceleration)
                cx.issue('add', target, target, term)
                cx.release(term)
    for tile in (upper, lower, matrix):
        cx.release(tile)


def _constraint_force(cx, model, acceleration):
    """The constraint reaction at ``acceleration``, as the reference's ``constraint_force``: the solver
    objective's update of the forward pass's rows, a caller-owned tile. Needs ``constrained(model)``.

    The same instructions as the solver's ``emit_init_context``, without what does not enter the force
    (``objective=False``: cost, Gauss term, ``M qacc``, Newton cone Hessian), so neither ``M`` nor the smooth
    acceleration and force are read. ``acceleration``, ``efc_aref`` and ``contact_friction`` are released as
    soon as they are dead, before the update's working set is allocated.
    """
    fields = cx.fields
    jaref = emit_jv(cx, fields['efc_J'], acceleration)
    if jaref.shape[0]:
        cx.issue('sub', jaref, jaref, fields['efc_aref'])
    cx.release(acceleration)
    cx.release(fields['efc_aref'])
    fri = objective.emit_cone_friction(cx, model, fields)
    if 'contact_friction' in fields:
        cx.release(fields['contact_friction'])
    context = objective.emit_update_constraint(cx, model, fields, jaref, None, fri, objective=False)
    force = context.pop('qfrc_constraint')
    for tile in (jaref, fri, *context.values()):
        cx.release(tile)
    return force


def emit(cx, model, constants=()):
    """qfrc_inverse = qfrc_bias + M qacc' - qfrc_passive - qfrc_constraint, qacc' the continuous acceleration.

    With constraint rows, qfrc_constraint is the reaction at qacc' (``_constraint_force``), evaluated after the
    other terms are summed so that their tiles are free: every input but the rows and qacc' is released first
    (``M``, the factor, the bias and passive forces, ``qacc`` once converted); without rows it is the prepared
    field.
    """
    mode = _mode(model)
    if not model.nv:
        return
    fields = cx.fields
    mass, acceleration = fields['M'], fields['qacc']
    step = float(model.opt.timestep)
    rows = constrained(model)
    converted = None
    if mode == 'implicitfast':
        cx.model = model
        _, _, actuators, blocks = implicit_tables(model)
        coords = implicit._coordinates(model, blocks)
        scaled = implicit._derivative(cx, model, actuators, coords)
        cx.issue('scale', scaled, scaled, step)
        effective = cx.binary('sub', mass, scaled.rows(0, model.nC))
        rhs = emit_mul_m(cx, model, effective, acceleration)
        cx.release(effective)
        for block in blocks:
            _free_product(cx, block, coords[2], scaled, step, rhs)
        cx.release(scaled)
        emit_solve(cx, fields['qLD'], fields['qLDiagInv'], rhs, rhs)
        force = emit_mul_m(cx, model, mass, rhs)
        converted = rhs
    elif mode == 'euler':
        effective = cx.binary('copy', mass)
        for address, damping in zip(diagonal_addresses(model), model.dof_damping, strict=True):
            if damping:
                diagonal = effective.rows(int(address), 1)
                cx.issue('offset', diagonal, diagonal, step * float(damping))
        force = emit_mul_m(cx, model, effective, acceleration)
        cx.release(effective)
        if rows:
            # The reaction needs the continuous acceleration itself: M^-1 (M + h D) qacc.
            cx.model = model
            converted = cx.binary('copy', force)
            emit_solve(cx, fields['qLD'], fields['qLDiagInv'], converted, converted)
    else:
        force = emit_mul_m(cx, model, mass, acceleration)
    result = fields['qfrc_inverse']
    cx.issue('add', result, fields['qfrc_bias'], force)
    cx.release(force)
    cx.issue('sub', result, result, fields['qfrc_passive'])
    if rows:
        # The summed inputs are dead from here: their SBUF goes to the constraint rows' working set.
        for name, tile in fields.items():
            if name not in (*CONSTRAINT_READS, 'qfrc_inverse') and (name != 'qacc' or converted is not None):
                cx.release(tile)
        reaction = _constraint_force(cx, model, acceleration if converted is None else converted)
        cx.issue('sub', result, result, reaction)
        cx.release(reaction)
    else:
        cx.issue('sub', result, result, fields['qfrc_constraint'])
        if converted is not None:
            cx.release(converted)


# Bytes per partition the matrix-vector products of the constraint reaction leave free (``matvec._product`` sizes
# its scratch block to the room left): with many rows at G > 1 the products would otherwise fill SBUF to within
# one block of the limit. Blocks only split rows, so the result is the same.
_RESERVE = 16 * 1024


def _build(model, group):
    mode = _mode(model)
    cx = conv.Context(group)
    cx.reserve = _RESERVE
    specs = layout.table(model)
    needed = set(BINDING.reads[:5])
    sizes = {}
    if constrained(model):
        # The reaction at the requested acceleration replaces the forward pass's qfrc_constraint.
        needed.discard('qfrc_constraint')
        needed.update(CONSTRAINT_READS)
        rows = make_constraint_layout(model).nefc_max
        sizes.update(dict.fromkeys(('efc_aref', 'efc_D', 'efc_active', 'efc_frictionloss'), (rows, 1)))
        sizes.update(efc_J=(rows, model.nv), contact_friction=(len(make_contact_layout(model).contact_dim), 5))
        # Only the force is evaluated (``_constraint_force``): the solver's Gauss term reads these, the force does not.
        needed.difference_update(('qacc_smooth', 'qfrc_smooth'))
        if mode == 'euler':
            needed.update(('qLD', 'qLDiagInv'))
    if mode == 'implicitfast' and model.nv:
        _, _, actuators, blocks = implicit_tables(model)
        needed.update(('qLD', 'qLDiagInv'))
        if blocks:
            needed.update(('qvel', 'crb', 'subtree_com', 'xpos', 'xmat'))
        if actuators:
            needed.update(('ctrl', 'act', 'act_dot', 'actuator_moment', 'actuator_force', 'qfrc_actuator'))
        if not model.opt.disableflags & DisableBit.DAMPER and model.tendon_damping.any():
            needed.add('ten_J')
    inputs, dtypes = {}, []
    for name in BINDING.reads:
        if name not in needed:
            continue
        shape = layout.tile_shape(specs[name], model, group)
        if all(shape) and model.nv:
            inputs[name] = shape
            dtype = nl.int32 if name == 'efc_active' else nl.float32
            dtypes.append(np.int32 if name == 'efc_active' else np.float32)
            cx.fields[name] = cx.temp(*sizes.get(name, (shape[2], prod(shape[3:]))), dtype)
    sources = tuple(cx.fields[name].slot for name in inputs)
    output = cx.temp(max(1, model.nv), 1)
    cx.fields['qfrc_inverse'] = output
    emit(cx, model)
    if not model.nv:
        cx.issue('fill', output, output, 0.)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    destination = output.slot
    output_shape = shapes[destination][:3]
    count = len(inputs)
    cx.instructions['DMA'] += count + 1

    @nki.jit
    def inverse_kernel(first=None, second=None, third=None, fourth=None, fifth=None, sixth=None, seventh=None,
                       eighth=None, ninth=None, tenth=None, eleventh=None, twelfth=None, thirteenth=None,
                       fourteenth=None, fifteenth=None, sixteenth=None, seventeenth=None, eighteenth=None,
                       nineteenth=None, twentieth=None, twenty_first=None, twenty_second=None, twenty_third=None,
                       twenty_fourth=None, twenty_fifth=None, twenty_sixth=None, twenty_seventh=None):
        fields = (first, second, third, fourth, fifth, sixth, seventh, eighth, ninth, tenth, eleventh, twelfth,
                  thirteenth, fourteenth, fifteenth, sixteenth, seventeenth, eighteenth, nineteenth, twentieth,
                  twenty_first, twenty_second, twenty_third, twenty_fourth, twenty_fifth, twenty_sixth,
                  twenty_seventh)
        slots = [nl.ndarray(shape, dtype=types[index], buffer=nl.sbuf) if shape[2] and shape[3] else None
                 for index, shape in enumerate(shapes)]
        for index, slot in enumerate(sources):
            nisa.dma_copy(dst=slots[slot], src=fields[index].reshape(shapes[slot]))
        objective.execute_ops(slots, ops)
        result = nl.ndarray(output_shape, dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=slots[destination].reshape(output_shape))
        return result

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                       inverse_kernel, tuple(inputs.values()), tuple(dtypes), input_names=tuple(inputs),
                       output_names=BINDING.writes if model.nv else ('_empty',))


def build(m, G=1):
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')
    return m.cache((__name__, G), lambda: _build(m, G))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
