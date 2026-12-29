"""One FEM step update: elastic loads or mixed material history, never both."""

from dataclasses import dataclass, replace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.ops.operator import Operator
from neuron_sim.fem.core.fem_green_strain import kernel as fem_green_strain
from neuron_sim.fem.core.fem_mass_load import kernel as fem_mass_load
from neuron_sim.fem.core.fem_nodal_step import kernel as fem_nodal_step
from neuron_sim.fem.material import fem_piola_transform
from neuron_sim.fem.material.fem_element_force import kernel as fem_element_force
from neuron_sim.fem.material.fem_plasticity import kernel as fem_plasticity
from neuron_sim.fem.material.fem_stvk_stress import kernel as fem_stvk_stress
from neuron_sim.fem.material.fem_viscoelastic import kernel as fem_viscoelastic
from neuron_sim.fem.material.fem_viscous_force import kernel as fem_viscous_force
from neuron_sim.primitives.vector_math.kernel import emit_mat_mat
from neuron_sim.runtime import layout
from neuron_sim.runtime.conv import Context, Kernel, LocalPlan, execute_ops, gather_static
from neuron_sim.fem.core.fem_deformation_gradient import _reference
from neuron_sim.fem.core import fem_step_state as state

OPERATOR = Operator(
    name="fem_step_entry",
    summary="One FEM step on the device, either elastic with body loads or mixed material history.",
    reference=(),
    kernel=("build", "BINDING", "HISTORY_BINDING", "StepKernel", "emit", "emit_history", "build_history"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)

BINDING = replace(state.BINDING, segment='fem_step_entry')
HISTORY_BINDING = state.HISTORY_BINDING


@dataclass(kw_only=True)
class StepKernel(Kernel):
    model: object

    def batches(self, data):
        state.validate(self.model, data)
        if self.segment == HISTORY_BINDING.segment:
            interval = state.batch_dt(data)
            if not np.isfinite(interval) or interval < 0:
                raise ValueError('expected finite nonnegative dt')
            if not np.isfinite(data.inv_mass).all() or (data.inv_mass < 0).any():
                raise ValueError('expected finite nonnegative inverse mass')
        else:
            density = data.density[data.valid]
            if not np.isfinite(density).all() or (density < 0).any():
                raise ValueError('expected finite nonnegative active density')
        yield from super().batches(data)

    def simulate(self, data):
        result = super().simulate(data)
        if self.segment == BINDING.segment:
            return result.replace(**{name: getattr(data, name).copy() for name in state.HISTORY})
        return result


def _clear_inactive(cx, valid, *forces):
    inactive = cx.binary('lt', valid, 1.)
    zero = cx.binary('fill', valid, 0.)
    for force in forces:
        for column in range(force.shape[1]):
            cx.issue('copy_if', force.cols(column), zero, inactive)
    cx.release(zero)
    cx.release(inactive)


def _execute(slots, ops, shapes, dtypes, copies, writes, lower=execute_ops):
    """Run ops on the SBUF slots and copy each output to a new HBM tensor as soon as it is final.

    copies holds (name, slot, stop) in the order the outputs were finished: the slot is copied after the
    first stop ops, before a later tile can reuse it. Returns the HBM tensors in writes order. lower runs a
    run of ops: ``conv.execute_ops``, or ``exchange_ops.kernel.execute_ops`` for the wide stages of
    ``fem_resident``, whose op stream also holds matrix-engine gathers and scatters.
    """
    fields, start = {}, 0
    for name, slot, stop in copies:
        stop = max(start, stop)
        lower(slots, ops[start:stop])
        start = stop
        field = nl.ndarray(shapes[slot], dtype=dtypes[slot], buffer=nl.shared_hbm)
        nisa.dma_copy(dst=field, src=slots[slot])
        fields[name] = field
    lower(slots, ops[start:])
    return tuple(fields[name] for name in writes)


def _check_elastic(model, data):
    """The checks ``StepKernel.batches`` makes on the elastic binding, for the staged simulator form."""
    state.validate(model, data)
    density = data.density[data.valid]
    if not np.isfinite(density).all() or (density < 0).any():
        raise ValueError('expected finite nonnegative active density')


def _run_program(program, data, launch):
    """Run the leaves of a ``resident_plan.Program`` in order on host ``data``; return ``data`` with its commits.

    One pass covers the ``128 / P`` environments of one launch (``program.partitions`` is P; 128 with P = 1).
    Each program input is laid out by its placement (``layout.Placement.spread``), the last pass padded with
    copies of environment 0; every leaf is launched with ``launch(kernel, *inputs)`` (the simulator's
    ``conv.LocalPlan`` launch) and its outputs feed the leaves after it, as the resident program's scratch values
    do on the chip. The committed values are joined back (``Placement.join``) into the fields they commit.
    """
    if data.dtype != np.float32:
        raise TypeError('kernel simulation requires float32 Data')
    envs = layout.envs_per_batch(1, program.partitions)
    inputs = tuple(name for name in program.specs if name not in program.slots)
    chunks = {name: [] for name in program.commits}
    for start in range(0, data.nenv, envs):
        rows = np.arange(start, start + envs)
        rows[rows >= data.nenv] = 0
        values = {}
        for name in inputs:
            spec = program.specs[name]
            values[name] = np.ascontiguousarray(spec.placement.spread(getattr(data, name)[rows]), dtype=spec.dtype)
        for leaf in program.steps:
            kernel = leaf.kernel
            args = tuple(values[leaf.inputs[port]].reshape(shape)
                         for port, shape in zip(kernel.reads, kernel.shapes, strict=True))
            outputs = launch(kernel, *args)
            if not isinstance(outputs, tuple):
                outputs = (outputs,)
            values.update((leaf.outputs[port], np.asarray(array))
                          for port, array in zip(kernel.writes, outputs, strict=True))
        for name, value in program.commits.items():
            host = getattr(data, name)
            joined = program.specs[value].placement.join(values[value], envs, host.shape[1:])
            chunks[name].append(joined.astype(host.dtype, copy=False))
    return data.replace(**{name: np.concatenate(parts)[:data.nenv] if parts else getattr(data, name).copy()
                           for name, parts in chunks.items()})


def _staged(model, program):
    """The simulator's form of the staged elastic step: a ``conv.LocalPlan`` that runs ``program``'s leaves.

    The simulator launches the same stage kernels as trainium (``fem_resident``): ``deform``, ``material``,
    ``reduce`` and ``advance`` (the streamed stages: ``stream_deform``, ``stream_material``, ``stream_load``,
    ``stream_reduce`` and ``stream_advance``), one launch of each per pass of :func:`_run_program`.
    """

    def run(data, launch):
        _check_elastic(model, data)
        result = _run_program(program, data, launch)
        return result.replace(**{name: getattr(data, name).copy() for name in state.HISTORY})

    return LocalPlan(run)


def emit(cx, tets, geometry, vertices, material, position, velocity, valid, fixed, dt, density, acceleration,
         *, out):
    """The elastic step: the operations of fem_elastic_step.emit on every output, ordered to free tiles early.

    Consumes every input tile. out(name, tile) receives each written field once it is final; the emitter never
    touches that tile again, so out may copy it to HBM and release it. Only independent operations change
    order, and the viscous nodal force, the element_valid copy and the bad_env flags, which no write reads,
    are not emitted, so every output has the bits of the fused kernel's.
    """
    names = {}

    def done(tile):
        if tile in names:
            out(names.pop(tile), tile)
        else:
            cx.release(tile)

    # Masses and body loads first: they are the last use of the corner positions, density and acceleration.
    volume, mass, nodal_mass, inverse, load, nodal_load, _, _ = fem_mass_load.emit(
        cx, tets, vertices, density, acceleration, valid, fixed, done=done, diagnostics=False)
    cx.release(volume)
    out('element_mass', mass)
    out('element_load', load)
    out('nodal_mass', nodal_mass)
    # Viscous stress up to its first Piola stress; its corner forces wait until the elastic stresses are out.
    lame_lambda, lame_mu, bulk, shear = (material.cols(index) for index in range(4))
    shape_gradients = geometry.cols(3, 9)
    gradient = fem_viscous_force._gradient(cx, position, tets, shape_gradients, valid)
    tangent = fem_viscous_force._gradient(cx, velocity, tets, shape_gradients, valid)
    rate = fem_viscous_force._rate(cx, gradient, tangent, done=done)
    viscous_second = fem_viscous_force._stress(cx, rate, bulk, shear, valid)
    cx.release(rate)
    viscous_first = emit_mat_mat(cx, gradient, viscous_second)
    cx.release(viscous_second)
    # Elastic stresses: each is copied out by the emitter that reads it last.
    strain = fem_green_strain.emit(cx, gradient, valid)
    names[strain] = 'strain'
    second = fem_stvk_stress.emit(cx, strain, lame_lambda, lame_mu, valid, done=done)
    cx.release(material)
    names[second] = 'second_piola'
    first = fem_piola_transform.emit(cx, gradient, second, valid, done=done)
    names[first] = 'first_piola'
    elastic = fem_element_force.emit(cx, first, valid, geometry, done=done)
    viscous = cx.temp(len(tets), 12)
    fem_viscous_force._corner_forces(cx, viscous, viscous_first, geometry)
    cx.release(viscous_first)
    cx.release(geometry)
    # The nodal update reads the sum before inactive rows are cleared, as the fused kernel does.
    combined = cx.binary('add', elastic, viscous)
    _clear_inactive(cx, valid, elastic, viscous)
    out('elastic_force', elastic)
    out('viscous_force', viscous)
    internal, total, moved, speed = fem_nodal_step.emit(cx, tets, combined, valid, nodal_load, inverse,
                                                        fixed, position, velocity, dt)
    for tile in (combined, valid, position, velocity, dt):
        cx.release(tile)
    for name, tile in (('inv_mass', inverse), ('nodal_load', nodal_load), ('internal_force', internal),
                       ('position', moved), ('velocity', speed)):
        out(name, tile)
    opposite = cx.binary('neg', total)
    reaction = cx.temp(*total.shape)
    cx.issue('fill', reaction, reaction, 0.)
    for axis in range(3):
        cx.issue('copy_if', reaction.cols(axis), opposite.cols(axis), fixed)
    cx.release(opposite)
    cx.release(fixed)
    out('total_force', total)
    out('reaction', reaction)


def emit_history(cx, tets, geometry, reference, material, plastic, position, velocity, valid, fixed,
                 dt, history, plastic_strain, equivalent, inv_mass):
    masks = [cx.temp(len(tets), 1, nl.int32) for _ in range(2)]
    reset = cx.temp(len(tets), 1, nl.int32)
    for mask in (*masks, reset):
        cx.issue('fill', mask, mask, 0.)
    for index, kind in enumerate(plastic):
        cx.issue('copy', masks[int(kind)].rows(index, 1), valid.rows(index, 1))
    params = tuple(material.cols(index) for index in range(4))
    tau = cx.select(masks[0], material.cols(4), 1.)
    interval = gather_static(cx, dt, tets[:, 0])
    _, _, updated, _, _, _, piola, viscous_force, _ = fem_viscoelastic.emit(
        cx, tets, geometry, position, history, *params, tau, interval, masks[0], reset)
    solid = fem_plasticity.FemPlasticity(*fem_plasticity.emit(
        cx, cx.binary('sub', position, reference), *params, plastic_strain,
        equivalent, masks[1], geometry.cols(0, 13), tets))
    stress = cx.binary('add', piola, solid.stress)
    force = cx.binary('add', viscous_force, solid.element_force)
    _clear_inactive(cx, valid, force)
    external = cx.binary('fill', position, 0.)
    internal, _, moved, speed = fem_nodal_step.emit(cx, tets, force, valid, external, inv_mass,
                                                    fixed, position, velocity, dt)
    return moved, speed, updated, solid.plastic_strain, solid.equivalent_plastic_strain, stress, force, internal


def _build(model, group, binding):
    tets = model.tets
    count, nodes = model.ntet, model.nnode
    if not count:
        raise ValueError('expected nonempty tetrahedral mesh')
    volume, inverse = _reference(model.reference, tets)
    gradients = inverse[:, :9]
    base = -gradients.reshape(count, 3, 3).sum(axis=1)
    geometry = np.concatenate((base, gradients, -volume[:, None]), axis=1)
    indices = model.material_index
    cx = Context(group)
    common = (cx.temp(nodes, 3), cx.temp(nodes, 3), cx.temp(count, 1, nl.int32),
              cx.temp(nodes, 1, nl.int32), cx.temp(nodes, 1))
    constants = []

    def constant(values):
        tile = cx.temp(*values.shape)
        constants.append(np.broadcast_to(values, cx.shapes[tile.slot]).copy())
        return tile

    copies = {}

    def out(name, tile):
        copies[name] = tile.slot, len(cx.ops)
        cx.release(tile)

    if binding == BINDING:
        inputs = (*common, cx.temp(count, 1), cx.temp(nodes, 3))
        coefficients = np.concatenate([getattr(model, name)[indices, None] for name in state.ELASTIC], axis=1)
        emit(cx, tets, constant(geometry), constant(model.reference[tets.T.ravel()]), constant(coefficients),
             *inputs, out=out)
    else:
        inputs = (*common, cx.temp(count, 9), cx.temp(count, 9), cx.temp(count, 1), cx.temp(nodes, 1))
        results = emit_history(cx, tets, constant(np.concatenate((geometry, inverse), axis=1)),
                               constant(model.reference), constant(model.parameters[indices]),
                               model.plastic[indices], *inputs)
        copies.update((name, (tile.slot, len(cx.ops))) for name, tile in zip(binding.writes, results, strict=True))
    if copies.keys() != set(binding.writes):
        raise ValueError(f'{binding.segment}: expected one copy per write')
    order = tuple((name, *copies[name]) for name in sorted(copies, key=lambda name: copies[name][1]))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(constants) + len(order)

    def launch(args):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=source)
        for index in range(len(constants)):
            nisa.dma_copy(dst=slots[len(args) + index], src=_conv.shared_constant(constants[index]))
        return _execute(slots, ops, shapes, dtypes, order, binding.writes)

    @nki.jit
    def elastic(position, velocity, valid, fixed, dt, density, acceleration):
        return launch((position, velocity, valid, fixed, dt, density, acceleration))

    @nki.jit
    def history_step(position, velocity, valid, fixed, dt, history, plastic_strain, equivalent, inv_mass):
        return launch((position, velocity, valid, fixed, dt, history, plastic_strain, equivalent, inv_mass))

    types = tuple(np.int32 if name in ('valid', 'fixed') else np.float32 for name in binding.reads)
    return StepKernel(binding.segment, binding.reads, binding.writes, group, cx.instructions, cx.slot_bytes,
                      elastic if binding == BINDING else history_step, shapes[:len(inputs)], types, model=model)


def build(m, G=1, *, history=False):
    """Specialize one independent state binding, with no captured Data.

    A model whose elastic step spans P > 1 partitions per environment (``layout.partitions``, set by
    ``step_fem`` for a mesh whose step does not fit one partition) gets the staged form instead of the fused
    kernel: a ``conv.LocalPlan`` that launches the four wide stage kernels of ``fem_resident`` in the
    simulator, the kernels trainium runs. The material history step has no wide form. The stages are built
    from ``m`` with the FEM advance as its only declaration (``step_fem._resident_program``, as on trainium),
    so a Sim that declares other topics next to FEM gets the same program. A model that carries stream blocks
    (``step_fem.STREAM_KEY``) gets the five streamed stages the same way.
    """
    binding = HISTORY_BINDING if history else BINDING
    partitions = layout.partitions(m)
    if partitions > 1:
        if history or G != 1:
            raise ValueError(f'{binding.segment}: a step of {partitions} partitions per environment needs G=1 and '
                             'the elastic binding; FEM material history keeps one partition per environment')
        from neuron_sim.fem.core import step_fem

        stream = m.stat.get(step_fem.STREAM_KEY)
        key = (__name__, 'staged', partitions) if stream is None else (__name__, 'staged', partitions, tuple(stream))
        return m.cache(key, lambda: _staged(m, step_fem._resident_program(m)))

    def factory():
        return _build(m, G, binding)

    return m.cache((__name__, binding.segment, G), factory) if hasattr(m, 'cache') else factory()


def build_history(m, G=1):
    return build(m, G, history=True)
