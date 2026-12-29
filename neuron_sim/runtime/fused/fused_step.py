"""One or more forward/advance pairs sharing one SBUF lifetime graph."""

from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import layout, plan
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.contact.core.contact_compact import kernel as compact
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives import matvec as _matvec
from neuron_sim.rigid.integrators import rk4_final_increment as _rk4_final_increment, rk4_finish_state as _rk4_finish_state, rk4_plan as _rk4_plan, rk4_warmstart_commit
from neuron_sim.rigid.integrators.rk4_stage_state import kernel as _rk4_stage_state
from neuron_sim.rigid.integrators.rk4_stage_time import kernel as _rk4_stage_time
from neuron_sim.rigid.tendons import tendon_path_from_pose as _tendon_path_from_pose, tendon_path_store as _tendon_path_store
from neuron_sim.actuation.core.actuation import kernel as actuation
from neuron_sim.runtime.diagnostics.check_state import kernel as check_state
from neuron_sim.constraint.core.constraint_assemble import kernel as constraint_assemble
from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble
from neuron_sim.rigid.integrators.integrate_euler import kernel as integrate_euler
from neuron_sim.rigid.integrators.integrate_rk4 import kernel as integrate_rk4
from neuron_sim.solver.sleep.newton_islands import kernel as newton_islands
from neuron_sim.sensors.contact.sensor_contact import kernel as sensor_contact
from neuron_sim.solver.newton import hessian_matrix_engine
from neuron_sim.solver.newton.solve_newton import kernel as solve_newton
from neuron_sim.rigid.tendons.tendon import kernel as tendon
from neuron_sim.runtime.fused import fused_collision as collision
from neuron_sim.runtime.fused import fused_constraint_solve as constraints
from neuron_sim.runtime.fused import fused_smooth as smooth
from neuron_sim.runtime.fused import integrate_finish_fused as finish
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.rigid.integrators.integrate_rk4.static import advance_tables, stage_model
from neuron_sim.types import Binding, JointType

OPERATOR = Operator(
    name="fused_step",
    summary="One or more forward/advance pairs sharing one SBUF lifetime graph.",
    reference=(),
    kernel=("build", "GROUPS", "BINDING", "sbuf_bytes", "max_envs_per_partition", "footprint", "matrix_engine_reason"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)

GROUPS = (smooth, collision, constraints, finish)
BINDING = Binding('fused_step', tuple(dict.fromkeys(field for module in GROUPS for field in module.BINDING.reads)),
                  tuple(dict.fromkeys(field for module in GROUPS for field in module.BINDING.writes)),
                  calls=tuple(module.BINDING.segment for module in (*GROUPS, newton_islands)))


_BALANCED = {'copy': 'gpsimd_copy', 'fill': 'gpsimd_fill'}
_LARGEST = 8


class _Step(_matvec.Workspace, integrate_euler.EulerContext):
    def __init__(self, model, group, *, convergence_exit=False, balance_engines=False, dense_inertia=False,
                 matrix_engine_hessian=False):
        super().__init__(group)
        self.convergence_exit = convergence_exit
        self.balance_engines = balance_engines
        self.dense_inertia = dense_inertia
        self.matrix_engine_hessian = matrix_engine_hessian
        self.exit_emitted = False
        self.dense_emitted = False
        self.matrix_emitted = False
        self.table = layout.table(model)
        self.base = model
        self.state, self.inputs, self.outputs = {}, {}, {}
        self.blocks_list, self.views, self.loads = [], [], []
        self.sources = []
        self.pinned = set()
        # Early stores (``_early_stores``): output name -> last block that touches it, and the stores issued,
        # as block index -> ((name, slot), ...).
        self.last_use = {}
        self.stores = {}
        # Field name -> the last block (index while it is built) that looked the field up.
        self.lookups = {}

    def field(self, name, read=True):
        self.lookups[name] = len(self.blocks_list)
        if name not in self.state and any(name == stored for items in self.stores.values() for stored, _ in items):
            raise ValueError(f'{name} is looked up after its early store')
        return self._field(name, read)

    def _field(self, name, read=True):
        if name not in self.state:
            spec = self.table[name]
            tail = layout.field_shapes(spec, self.base)[0]
            shape = (1, prod(tail)) if name == 'overflow_count' else (tail[0] if tail else 1, prod(tail[1:]))
            tile = self.state[name] = self.temp(*shape, nl.float32 if spec.kind == 'real' else nl.int32)
            if read and all(shape):
                self.sources.append((len(self.inputs), tile.slot))
                self.inputs[name] = tile.slot
                self.pinned.add(tile.slot)
        return self.state[name]

    def view(self, tile, shape):
        if tile.shape == shape:
            return tile
        if prod(shape) != prod(tile.shape):
            raise ValueError((tile.shape, shape))
        if all(shape):
            self.views.append((tile.slot, (128, self.G, *shape)))
        return _conv.Tile(tile.slot, 0, shape[0], 0, shape[1])

    def constant(self, value):
        tile = self.temp(*value.shape)
        self.loads.append((tile.slot, np.broadcast_to(value, self.shapes[tile.slot]).astype(np.float32)))
        self.instructions['DMA'] += 1
        return tile

    def flush(self, kind='plain'):
        blocks = self.blocks() if kind == 'advance' else ()
        ops = tuple(self.ops)
        if self.balance_engines and kind == 'plain':
            ops = _balance(ops, self.instructions)
            if any(op[0] in _BALANCED.values() for op in ops):
                kind = 'balanced'
        self.blocks_list.append((kind, tuple(self.sources), tuple(self.views), tuple(self.loads), ops, blocks))
        self.sources.clear()
        self.views.clear()
        self.loads.clear()
        self.ops.clear()
        self.native.clear()

    def commit(self, names):
        for name in names:
            tile = self.fields[name]
            if all(tile.shape):
                self.state[name] = tile
                self.outputs[name] = tile.slot
        if self.last_use:
            # Store each output that no later block touches and give its slot back.
            current = len(self.blocks_list) - 1
            for name, last in self.last_use.items():
                tile = self.state.get(name)
                if (last <= current and tile is not None and self.outputs.get(name) == tile.slot
                        and tile.slot not in self.pinned):
                    self.stores.setdefault(current, []).append((name, tile.slot))
                    del self.state[name]
        keep = self.pinned | {tile.slot for tile in self.state.values()}
        for slot, (_, _, rows, width) in enumerate(self.shapes):
            if slot not in keep and slot not in self.free and slot not in self.retired:
                self.release(_conv.Tile(slot, 0, rows, 0, width))
        self.fields = {}

    def dynamics(self, model, names):
        static = model.cast(np.float32)
        for name in names:
            module = smooth.MODULES.get(name) or smooth.SENSORS[name]
            leaf = module.build(model, self.G)
            reads, writes = _rk4_plan._inputs(leaf), _rk4_plan._outputs(leaf)
            paths = [key for key in writes if module is tendon and key in tendon.PATH_WRITES]
            for key in dict.fromkeys(reads + writes):
                if key not in paths and key != '_empty':
                    tile = self.field(key, key in reads)
                    self.fields[key] = self.view(tile, smooth._view_shape(module, key, tile.shape, leaf))
            constants = {key: self.constant(value) for key, value in smooth._coefficients(module, static).items()}
            # Each stage sees the model its own segment kernel emits with (sensor_pos_frame casts to float32).
            effective = (static if module in (smooth.kinematics, smooth.com_pos, smooth.passive,
                                              smooth.sensor_pos_frame) else model)
            module.emit(self, effective, tuple(constants.values()) if module is smooth.com_pos else constants)
            if paths:
                generated = dict(zip(tendon.PATH_WRITES, _tendon_path_from_pose.emit(self, static), strict=True))
                self.fields.update({key: generated[key] for key in paths})
            self.flush('paths' if paths else 'plain')
            self.commit(key for key in writes if key != '_empty')

    def contacts(self, model, batch):
        static = model.cast(np.float32)
        slots = make_contact_layout(static)
        self.fields = {key: self.field(key) for key in collision.BINDING.reads}
        self.fields['pair_hit'] = self.temp(slots.npair, 1, nl.int32)
        for key, width in (('cand_dist', 1), ('cand_pos', 3), ('cand_frame', 9)):
            tile = self.fields[key] = self.temp(slots.ncand, width)
            compact._fill(self, tile, CONTACT_INACTIVE_DIST if key == 'cand_dist' else 0.)
        contact_assemble._emit(self, static, contact_assemble._stages(static)[:-1], batch)
        self.flush('geometry')

        def store(name, tile, start):
            if name.startswith('contact_'):
                if not start:
                    self.fields[name] = self.temp(slots.ncon_max, tile.shape[1], self.dtypes[tile.slot])
                self.issue('copy', self.fields[name].rows(start, tile.shape[0]), tile)
                self.release(tile)

        collision._compact(self, slots, make_contact_params(static), store)
        self.flush('compact')
        self.commit(name for name in collision.BINDING.writes if name in self.fields)

    def solve(self, model, solver):
        if solver == 'qfrc_constraint':
            self.fields['qacc'] = self.binary('copy', self.field('qacc_smooth'))
            force = self.fields['qfrc_constraint'] = self.temp(model.nv, 1)
            self.issue('fill', force, force, 0.)
            self.flush()
            self.commit(('qacc', 'qfrc_constraint'))
            return
        leaf = constraint_assemble.build(model, self.G)
        self.fields = {key: self.view(self.field(key), shape[2:])
                       for key, shape in zip(leaf.input_names, leaf.shapes, strict=True)}
        for key in leaf.output_names:
            self.fields[key] = self.field(key, False)
        static = model.cast(np.float32)
        constraint_assemble.emit(self, static, constraint_assemble.constants(self, static))
        self.flush('assemble')
        self.commit(leaf.output_names)
        module = newton_islands if solver == 'newton_islands' else solve_newton
        binding = module.BINDING
        self.fields = {key: self.field(key) for key in binding.reads}
        if solver == 'solve_cg':
            constraints._cg(self, model)
        else:
            for key in binding.writes:
                self.fields[key] = self.field(key, False)
            options = {}
            if (module is solve_newton and self.convergence_exit and model.opt.tolerance > 0
                    and model.opt.iterations > 1):
                options['early_exit'] = True
                self.exit_emitted = True
            if module is solve_newton and (self.dense_inertia or self.matrix_engine_hessian):
                options['dense_inertia'] = True
                self.dense_emitted = True
                if self.matrix_engine_hessian and hessian_matrix_engine.applies(model):
                    options['matrix_engine_hessian'] = True
                    self.matrix_emitted = True
            module.emit(self, model, {}, **options)
        self.flush('cg' if solver == 'solve_cg' else 'newton')
        self.commit(binding.writes)

    def evaluate(self, model, groups, batch):
        dynamics, contacts, solve, suffix = groups
        self.dynamics(model, dynamics)
        if contacts:
            self.contacts(model, batch)
        self.solve(model, solve[-1])
        for name in suffix:
            module = finish.MODULES[name]
            if module is integrate_rk4:
                break
            leaf = module.build(model, self.G)
            reads, writes = _rk4_plan._inputs(leaf), _rk4_plan._outputs(leaf)
            self.fields = {key: self.field(key, key in reads) for key in dict.fromkeys(reads + writes)}
            if module is check_state:
                for key in check_state.BINDING.reads[:-1]:
                    tile = self.field(key)
                    self.fields[key] = self.view(tile, (1, prod(tile.shape)))
                module.emit(self, model, {})
                self.flush()
            elif name == suffix[-1]:
                constants = ()
                if module is integrate_euler and 'M' in reads:
                    constants = (self.constant(integrate_euler._damping(model).reshape(model.nv, 1)),)
                module.emit(self, model, constants)
                self.flush('advance')
            else:
                constants = {}
                if module is sensor_contact and 'contact_dist' in reads:
                    constants['candidates'] = self.constant(sensor_contact.candidate_table(model.cast(np.float32)))
                module.emit(self, model.cast(np.float32), constants)
                self.flush('post')
            self.commit(writes)
        self.end_phase()

    def row(self, name):
        tile = self.field(name)
        return self.view(tile, (1, prod(tile.shape)))

    def rk4(self, model, batch):
        scalar, projection = advance_tables(model)
        dynamics = stage_model(model)
        with plan.fused():
            groups = plan.fusion_groups(plan.build_plan(dynamics))
        if not groups:
            raise plan.UnsupportedPlanError('an RK4 stage contains an unsupported segment or extension')
        initial = tuple(self.row(name) for name in _rk4_plan.STATE)
        rates = tuple(self.temp(4, width) for width in (model.nv, model.nv, model.na))
        start, writes = self.state.copy(), self.outputs.copy()
        self.pinned.update(tile.slot for tile in (*start.values(), *rates))
        for index in range(4):
            velocity = self.row('qvel')
            tangent = self.binary('copy', velocity)
            if index:
                position = self.row('qpos')
                for kind, pos, dof in zip(model.jnt_type, model.jnt_qposadr, model.jnt_dofadr, strict=True):
                    if kind in (JointType.BALL, JointType.FREE):
                        shift = 3 if kind == JointType.FREE else 0
                        offset, column = int(pos) + shift, int(dof) + shift
                        rate = _rk4_plan._rotation_rate(self, initial[0].cols(offset, 4), position.cols(offset, 4),
                                                        velocity.cols(column, 3))
                        self.issue('copy', tangent.cols(column, 3), rate)
            for bank, value in zip(rates, (tangent, self.row('qacc'), self.row('act_dot')), strict=True):
                if bank.shape[1]:
                    self.issue('copy', bank.rows(index, 1), value)
            if index == 3:
                break
            step = model.opt.timestep * (.5 if index < 2 else 1.)
            stage = _rk4_stage_state.emit(self, model, *initial, *(bank.rows(index, 1) for bank in rates), step)
            self.flush()
            self.state = {key: tile for key, tile in start.items() if key not in writes or key in self.inputs}
            for key in ('flags', 'overflow_count'):
                if key not in start:
                    continue
                source = start[key]
                dest = self.state[key] = self.temp(*source.shape, nl.int32)
                self.issue('copy', dest, source)
            for key, value in zip(_rk4_plan.STATE, stage, strict=True):
                self.state[key] = self.temp(*start[key].shape)
                if value.shape[1]:
                    self.issue('copy', self.row(key), value)
            self.flush()
            self.commit(())
            self.evaluate(dynamics, groups, batch)
            initial = tuple(self.view(start[key], (1, prod(start[key].shape))) for key in _rk4_plan.STATE)
        final = _rk4_finish_state.emit(self, scalar, *initial[:3], *rates)
        clock = _rk4_stage_time.emit(self, initial[3], model.opt.timestep, 3)
        if projection is not None:
            lengths = self.view(start['actuator_length'], (1, model.nout))
            for address, output, period in zip(*projection, strict=True):
                actuation._wrap(self, final[2].cols(int(address)), lengths.cols(int(output)), float(period))
        updates = dict(zip(_rk4_plan.STATE, (*final, clock), strict=True))
        updates['qacc'] = _rk4_final_increment._reduce(self, rates[1], 1.)
        updates['qacc_warmstart'] = rk4_warmstart_commit.emit(self, model, rates[1])
        if model.na:
            updates['act_dot'] = self.state['act_dot']
        self.outputs = writes | {key: tile.slot for key, tile in updates.items() if all(tile.shape)}
        self.flush()


def _balance(ops, counts):
    """Move every second copy or fill of a plain block to the GpSimd engine.

    Only the 2nd, 4th, ... op among the block's copies and fills moves; each keeps its operands. Both forms
    are exact moves, so results do not change. ``counts`` (instructions per engine) is updated in place.
    Returns the ops as a tuple.
    """
    balanced, seen, moved = [], 0, 0
    for op in ops:
        name = op[0]
        if name in _BALANCED:
            seen += 1
            if seen % 2 == 0:
                _, dest, left, right = op
                op = (_BALANCED[name], dest, left, right)
                moved += 1
        balanced.append(op)
    counts['Vector'] -= moved
    counts['GpSimd'] += moved
    return tuple(balanced)


def _execute_balanced(slots, ops):
    """Lower a plain block whose moved copies and fills run on the GpSimd engine."""
    for op in ops:
        name, dest, left, right = op
        if name == 'gpsimd_copy':
            nisa.tensor_copy(dst=_conv._view(slots, dest), src=_conv._view(slots, left), engine=nisa.engine.gpsimd)
        elif name == 'gpsimd_fill':
            nisa.memset(dst=_conv._view(slots, dest), value=right, engine=nisa.engine.gpsimd)
        else:
            _conv.execute_ops(slots, (op,))


def _footprint(cx, count, size, offsets, identity):
    """Where the step's SBUF bytes go, per partition; ``identity`` is the ``nc_transpose`` identity, 0 or 512."""

    def nbytes(slot):
        return 4 * prod(cx.shapes[slot][1:])

    loaded = {slot for block in cx.blocks_list for slot, _value in block[3]}
    state = set(cx.inputs.values()) | set(cx.outputs.values())
    order = sorted((slot for slot in range(len(cx.shapes)) if nbytes(slot)), key=lambda slot: (-nbytes(slot), slot))
    return dict(envs_per_partition=cx.G, substeps=count, sbuf_bytes=size, identity_bytes=identity,
                capacity=_conv.CAPACITY, bytes_per_env=-(-size // cx.G), packed=offsets is not None,
                slots=len(cx.shapes), constants_bytes=sum(map(nbytes, loaded)), state_bytes=sum(map(nbytes, state)),
                largest=[(slot, cx.shapes[slot][2], cx.shapes[slot][3], nbytes(slot))
                         for slot in order[:_LARGEST]])


def _slots_named(item, found):
    """Add every int in ``item`` (nested tuples, lists, dicts) to ``found``: the slots a block may touch."""
    if isinstance(item, (bool, float, str)) or item is None:
        return
    if isinstance(item, (int, np.integer)):
        found.add(int(item))
    elif isinstance(item, dict):
        for value in item.values():
            _slots_named(value, found)
    elif isinstance(item, (tuple, list)):
        for value in item:
            _slots_named(value, found)


def _early_stores(cx):
    """``{output name: last block that may touch its slot}`` for the outputs that are not step inputs.

    Every int found in a block counts as a slot it touches, and a block that looks the field up counts as a
    use even when its ops leave the slot alone, so the last use is never too early. A build
    given this table (``_Step.last_use``) stores each such output to HBM after its last block and lets later
    temporaries take its slot; the arithmetic does not change.
    """
    touched = []
    for _kind, sources, views, loads, ops, blocks in cx.blocks_list:
        found = set()
        _slots_named((sources, views, [slot for slot, _ in loads], ops, blocks), found)
        touched.append(found)
    last = {}
    for name, slot in cx.outputs.items():
        if name in cx.inputs:
            continue
        uses = [index for index, found in enumerate(touched) if slot in found]
        last[name] = max(uses + [cx.lookups.get(name, 0)])
    return last


def _allocation(cx):
    """``(size, offsets, identity)`` of the step's SBUF per partition; see
    ``hessian_matrix_engine.slot_allocation``, which the group kernels share."""
    return hessian_matrix_engine.slot_allocation(cx)


def _lower(cx, count, unroll):
    size, offsets, identity = _allocation(cx)
    shapes, types = tuple(cx.shapes), tuple(cx.dtypes)
    sources, targets = tuple(cx.inputs.values()), tuple(cx.outputs.values())
    blocks = tuple(cx.blocks_list)
    stored = {name for items in cx.stores.values() for name, _slot in items}
    if stored and count > 1:
        raise ValueError('early stores need substeps=1')
    names = tuple(cx.outputs)
    early = {index: tuple((names.index(name), slot) for name, slot in items) for index, items in cx.stores.items()}
    carry = tuple((slot, cx.outputs[name]) for name, slot in cx.inputs.items()
                  if count > 1 and name in cx.outputs and slot != cx.outputs[name])
    cx.instructions['Vector'] += len(carry)
    for engine in cx.instructions:
        cx.instructions[engine] *= count
    cx.instructions['DMA'] += len(sources) + len(targets)
    if len(sources) > 24:
        raise NotImplementedError('too many step inputs')

    @nki.jit
    def step(arg0, arg1=None, arg2=None, arg3=None, arg4=None, arg5=None, arg6=None, arg7=None,
             arg8=None, arg9=None, arg10=None, arg11=None, arg12=None, arg13=None, arg14=None, arg15=None,
             arg16=None, arg17=None, arg18=None, arg19=None, arg20=None, arg21=None, arg22=None, arg23=None):
        args = (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11, arg12, arg13,
                arg14, arg15, arg16, arg17, arg18, arg19, arg20, arg21, arg22, arg23)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf,
                            address=None if offsets is None else (0, offsets[index])) if all(shape) else None
                 for index, shape in enumerate(shapes)]
        if count > 1:
            for number, slot in enumerate(sources):
                nisa.dma_copy(dst=slots[slot], src=args[number])
        results = [nl.ndarray(shapes[slot], types[slot], buffer=nl.shared_hbm) for slot in targets]

        def advance_step(index):
            for position_block, (kind, inputs, views, loads, ops, advance) in enumerate(blocks):
                for number, slot in inputs:
                    nisa.dma_copy(dst=slots[slot], src=args[number])
                for slot, value in loads:
                    nisa.dma_copy(dst=slots[slot], src=_conv.shared_constant(value))
                for slot, shape in views:
                    slots[slot] = slots[slot].reshape(shape)
                if kind == 'geometry':
                    contact_assemble.execute_ops(slots, ops)
                elif kind == 'compact':
                    compact._stream_ops(slots, ops, (), ())
                elif kind == 'assemble':
                    constraint_assemble.execute_ops(slots, ops)
                elif kind == 'cg' or kind == 'newton':
                    constraints._execute(slots, ops, kind == 'cg')
                elif kind == 'post':
                    sensor_contact.execute_ops(slots, ops)
                elif kind == 'advance':
                    integrate_euler.execute_blocks(slots, advance)
                elif kind == 'paths':
                    _tendon_path_store.execute_ops(slots, ops)
                elif kind == 'balanced':
                    _execute_balanced(slots, ops)
                else:
                    _conv.execute_ops(slots, ops)
                for slot, _shape in views:
                    slots[slot] = slots[slot].reshape(shapes[slot])
                for position, slot in early.get(position_block, ()):
                    nisa.dma_copy(dst=results[position], src=slots[slot])
            for destination, source in carry:
                nisa.tensor_copy(dst=slots[destination], src=slots[source])

        if count == 1:
            advance_step(0)
        else:
            nl.fori_loop(0, count, advance_step, unroll=unroll)
        for position, slot in enumerate(targets):
            if names[position] not in stored:
                nisa.dma_copy(dst=results[position], src=slots[slot])
        return tuple(results)

    kernel = _conv.Kernel(BINDING.segment, tuple(cx.inputs), tuple(cx.outputs), cx.G, cx.instructions, cx.peak,
                          step, tuple(shapes[slot] for slot in sources), tuple(types[slot] for slot in sources),
                          tuple(cx.inputs), tuple(cx.outputs))
    kernel.footprint = _footprint(cx, count, size, offsets, identity)
    kernel.footprint['early_stores'] = len(stored)
    kernel.last_use = _early_stores(cx)
    kernel.convergence_exit = cx.exit_emitted
    kernel.dense_inertia = cx.dense_emitted
    kernel.matrix_engine_hessian = cx.matrix_emitted
    return kernel


def _build(model, group, count, unroll, convergence_exit=False, balance_engines=False, *, dense_inertia=False,
           matrix_engine_hessian=False):
    with plan.fused():
        groups = plan.fusion_groups(plan.build_plan(model))
    if not groups:
        raise plan.UnsupportedPlanError('step contains an unsupported segment or extension')
    batch = next((family.pairs.stop - family.pairs.start for family in make_contact_layout(model).families
                  if family.name == 'box_box'), 1)
    reserve, packed, last_use = 0, None, None

    def early():
        # When G > 1 does not fit, store outputs early: their last blocks come from the G = 1 build, whose
        # blocks are the same. Not with substeps or RK4, which carry or copy the state.
        if group == 1 or count > 1 or groups[-1][-1] == 'integrate_rk4':
            return {}
        try:
            return _cached(model, 1, 1, False, convergence_exit, balance_engines, dense_inertia=dense_inertia,
                           matrix_engine_hessian=matrix_engine_hessian).last_use
        except _conv.CapacityError:
            return {}

    while True:
        try:
            context = _Step(model, group, convergence_exit=convergence_exit, balance_engines=balance_engines,
                            dense_inertia=dense_inertia, matrix_engine_hessian=matrix_engine_hessian)
            context.reserve = reserve
            context.last_use = dict(last_use or {})
            if count > 1:
                single = _cached(model, group, 1, False, convergence_exit, balance_engines,
                                 dense_inertia=dense_inertia, matrix_engine_hessian=matrix_engine_hessian)
                for name in single.reads:
                    context.field(name)
                context.sources.clear()
            context.evaluate(model, groups, batch)
            if groups[-1][-1] == 'integrate_rk4':
                context.rk4(model, batch)
        except _conv.CapacityError:
            if last_use is None:
                last_use = early()
                if last_use:
                    continue
            if batch == 1:
                raise
            batch = (batch + 1) // 2
            continue
        try:
            return _lower(context, count, unroll)
        except _conv.CapacityError:
            if last_use is None:
                last_use = early()
                if last_use:
                    continue
            if batch > 1:
                batch = (batch + 1) // 2
                continue
            # Every temporary fits, but the slots do not pack beside each other. Matrix-vector products size
            # their scratch to the room left (``matvec._product``): hold the overshoot back from them and build
            # again while that keeps shrinking the packed size. Their blocks only split rows, so results are
            # unchanged.
            size = context.allocation(compact=True)[0] + (hessian_matrix_engine.IDENTITY_BYTES
                                                         if context.instructions['Tensor'] else 0)
            if packed is not None and size >= packed:
                raise
            packed, reserve = size, reserve + size - _conv.CAPACITY


def _validate(G, K, unroll, convergence_exit, balance_engines, *, dense_inertia=False, matrix_engine_hessian=False):
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')
    plan.validate_substeps(K, unroll)
    if type(convergence_exit) is not bool:
        raise TypeError('convergence_exit takes a boolean')
    if type(balance_engines) is not bool:
        raise TypeError('balance_engines takes a boolean')
    if type(dense_inertia) is not bool:
        raise TypeError('dense_inertia takes a boolean')
    if type(matrix_engine_hessian) is not bool:
        raise TypeError('matrix_engine_hessian takes a boolean')


def _cached(m, G, K, unroll, convergence_exit, balance_engines, *, dense_inertia=False, matrix_engine_hessian=False):
    """The cached step build, without validation or the capacity hint of ``build``."""
    if dense_inertia or matrix_engine_hessian:
        key = (__name__, G, K, unroll, convergence_exit, balance_engines, dense_inertia, matrix_engine_hessian)
    elif convergence_exit or balance_engines:
        key = (__name__, G, K, unroll, convergence_exit, balance_engines)
    else:
        key = (__name__, G, K, unroll)
    return m.cache(key, lambda: _build(m, G, K, unroll, convergence_exit, balance_engines,
                                       dense_inertia=dense_inertia, matrix_engine_hessian=matrix_engine_hessian))


def _fits(m, G, K, unroll, convergence_exit, balance_engines, *, dense_inertia=False, matrix_engine_hessian=False):
    try:
        _cached(m, G, K, unroll, convergence_exit, balance_engines, dense_inertia=dense_inertia,
                matrix_engine_hessian=matrix_engine_hessian)
    except _conv.CapacityError:
        return False
    return True


def build(m, G=1, K=1, unroll=False, *, convergence_exit=False, balance_engines=False, dense_inertia=False,
          matrix_engine_hessian=False):
    """Build the whole fused step for ``G`` environments per partition and ``K`` substeps per launch.

    ``convergence_exit`` stops the Newton solve once every environment of the launch has converged; it applies
    when the solver is Newton, tolerance > 0 and iterations > 1. ``balance_engines`` issues every second copy
    and fill of the plain blocks on the GpSimd engine. Both are off by default and leave results unchanged.
    ``dense_inertia`` keeps dense copies of the mass matrix through the Newton solve, so each mass product is
    one row product and one row sum. ``matrix_engine_hessian`` implies ``dense_inertia`` and also builds the
    Newton Hessian on the matrix engine when the model has constraint rows, no elliptic cones and at most 128
    dofs; otherwise the Hessian stays on the Vector engine. These two are off by default, act only when the
    solver is Newton without islands, and keep results within the solver tolerances rather than bit-identical.
    The build is cached on the model. When ``G > 1`` does not fit SBUF, the error names the largest ``G``
    that fits.
    """
    _validate(G, K, unroll, convergence_exit, balance_engines, dense_inertia=dense_inertia,
              matrix_engine_hessian=matrix_engine_hessian)
    dense_inertia = dense_inertia or matrix_engine_hessian
    try:
        return _cached(m, G, K, unroll, convergence_exit, balance_engines, dense_inertia=dense_inertia,
                       matrix_engine_hessian=matrix_engine_hessian)
    except _conv.CapacityError as error:
        if G == 1:
            raise
        best = max_envs_per_partition(m, K, unroll, limit=G - 1, convergence_exit=convergence_exit,
                                      balance_engines=balance_engines, dense_inertia=dense_inertia,
                                      matrix_engine_hessian=matrix_engine_hessian)
        if best:
            hint = f'the largest that fits this step with substeps={K} is {best}'
        else:
            hint = f'this step does not fit even with envs_per_partition=1 and substeps={K}'
        raise _conv.CapacityError(f'envs_per_partition={G} does not fit SBUF ({error}); {hint}') from error


def sbuf_bytes(m, G=1, K=1, unroll=False, *, convergence_exit=False, balance_engines=False, dense_inertia=False,
               matrix_engine_hessian=False):
    """Peak live SBUF bytes per partition of the step built with the same arguments as ``build``."""
    return build(m, G, K, unroll, convergence_exit=convergence_exit, balance_engines=balance_engines,
                 dense_inertia=dense_inertia, matrix_engine_hessian=matrix_engine_hessian).sbuf_peak


def max_envs_per_partition(m, K=1, unroll=False, *, limit=8, convergence_exit=False, balance_engines=False,
                           dense_inertia=False, matrix_engine_hessian=False):
    """Return the largest environments-per-partition count, at most ``limit``, whose step fits SBUF.

    Every SBUF slot scales with the count, so fitting is monotone in it and a binary search finds the
    largest. Returns 0 when the step does not fit even with one environment per partition. Each count tried
    is built and cached on the model.
    """
    if type(limit) is not int or limit < 1:
        raise ValueError('limit must be a positive integer')
    _validate(1, K, unroll, convergence_exit, balance_engines, dense_inertia=dense_inertia,
              matrix_engine_hessian=matrix_engine_hessian)
    options = dict(dense_inertia=dense_inertia or matrix_engine_hessian, matrix_engine_hessian=matrix_engine_hessian)
    if not _fits(m, 1, K, unroll, convergence_exit, balance_engines, **options):
        return 0
    low, high = 1, limit
    while low < high:
        middle = (low + high + 1) // 2
        if _fits(m, middle, K, unroll, convergence_exit, balance_engines, **options):
            low = middle
        else:
            high = middle - 1
    return low


def footprint(m, G=1, K=1, unroll=False, *, convergence_exit=False, balance_engines=False, dense_inertia=False,
              matrix_engine_hessian=False):
    """Return where the step's SBUF bytes go, per partition, for the step built with the same arguments.

    Keys: ``envs_per_partition``, ``substeps``, ``sbuf_bytes`` (the slot allocation), ``identity_bytes``
    (the shared ``nc_transpose`` identity: 512 when the step uses the Tensor engine, else 0), ``capacity``
    (the build checks ``sbuf_bytes + identity_bytes <= capacity``), ``bytes_per_env``, ``packed`` (slots
    had to share space), ``slots``, ``constants_bytes`` (constant tables, copied once per environment),
    ``state_bytes`` (step inputs and outputs), ``largest`` (up to 8 ``(slot, rows, width, bytes)``
    entries, largest first) and ``early_stores`` (outputs stored to HBM right after their last block so their
    slots are reused; tried only when ``G > 1`` does not fit otherwise, with substeps 1 and no RK4).
    """
    return build(m, G, K, unroll, convergence_exit=convergence_exit, balance_engines=balance_engines,
                 dense_inertia=dense_inertia, matrix_engine_hessian=matrix_engine_hessian).footprint


def matrix_engine_reason(m):
    """Why ``matrix_engine_hessian`` cannot build the Newton Hessian of ``m`` on the matrix engine, or ``None``.

    The reason is one of: the model has no constraint rows, it has elliptic cones, or it has more than 128
    dofs. When it is not ``None`` the step keeps the Hessian on the Vector engine.
    """
    return hessian_matrix_engine.reason(m)
