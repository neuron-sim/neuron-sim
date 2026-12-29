"""G=1 resident launches for the elastic step extension: four stages, or five streamed ones.

With one partition per environment (P = 1, every mesh whose step fits one SBUF partition) the stages are
today's: ``deform``, ``material``, ``reduce`` and ``advance`` on tiles of one environment per partition, the
corner gathers and the corner-to-node sums unrolled per element.

A model whose step spans P > 1 partitions per environment (``layout.partitions``; ``step_fem`` sets P = 128
for an elastic mesh whose step does not fit one partition) gets the wide stages. Every port is a ``"wide"``
field (element or node ``k`` in partition ``k % P`` of its environment, row ``k // P``; ``valid`` pads with 0),
the per-element and per-node maths are today's emitters on tiles of ``ceil(n / P)`` rows, and the two places
where elements meet nodes run on the matrix engine (``runtime.exchange_ops``):

- ``deform`` gathers the corner positions and velocities from the nodes (``emit_gather``, one per corner);
- ``reduce`` gathers the corner body loads and sums the corner masses, loads and element forces into the nodes
  (``emit_scatter``, the four corners as four terms).

``material`` and ``advance`` are today's emitters unchanged. The connectivity is static: the corner index
table (local slots, ``exchange_ops.static.index_table``, padded with ``NONE``) and the block schedules are
built on the host and loaded as constants, like the shape gradients. A gather reads one value per item and is
exact; a scatter sums in the matrix engine's order, so node sums agree with the one-partition stages to float32
rounding of the summation order, not bit for bit. With P < 128 several environments share an exchange block,
so each exchange source is cleaned first (``emit_clean``) and an environment with a non-finite source gets NaN
in every value of that exchange (``_poison``) rather than leaking into its neighbours. With P = 128 a
non-finite source makes the outputs of its blocks non-finite, within its own environment.

A mesh whose wide stages do not fit one partition either (``model.stat[step_fem.STREAM_KEY]`` holds the
``fem_stream_layout.Blocks``) gets the streamed stages: the same wide fields in HBM, walked through SBUF a few
rows at a time by ``nl.fori_loop`` (``fem_stream_layout`` plans the groups, windows and loop segments). Five
stages: ``stream_deform`` (element groups, node windows, the corner gathers), ``stream_material`` and
``stream_advance`` (today's emitters on groups of rows), ``stream_load`` (the element half of ``reduce``: the
corner accelerations gathered, element masses and loads) and ``stream_reduce`` (the node half, in node order:
each group of nodes sums the corner masses, loads and forces of an element window). Each stage builds one op
stream for one group and runs it once per group; its SBUF does not grow with the mesh. With finite inputs the
per-element values and the gathers equal the wide stages', and the node sums too up to the sign of a zero sum
(the extra blocks of a window's union schedule add exact zeros), as ``fem_stream_layout``'s host models show. A
NaN or an infinity in a node or element row reaches, through ``0 * NaN``, the outputs of every group whose union
schedule visits that row's block, so it can make values non-finite that the wide stages (which visit only the
blocks a row meets) leave finite; it stays inside its environment, which has the 128 partitions to itself.
"""

from dataclasses import dataclass, replace
from typing import NamedTuple
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import layout, plan
from neuron_sim.fem.core import step_fem
from neuron_sim.runtime import conv as _conv
from neuron_sim.fem.material.fem_element_force import kernel as fem_element_force
from neuron_sim.fem.core.fem_green_strain import kernel as fem_green_strain
from neuron_sim.fem.core.fem_mass_load import kernel as fem_mass_load
from neuron_sim.fem.material import fem_piola_transform
from neuron_sim.fem.core import fem_step_entry, fem_stream_layout, fem_wide_layout
from neuron_sim.fem.material.fem_stvk_stress import kernel as fem_stvk_stress
from neuron_sim.fem.material.fem_viscous_force import kernel as fem_viscous_force
from neuron_sim.runtime import resident_plan as resident
from neuron_sim.runtime.exchange_ops import kernel as exchange, static as exchange_static
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.vector_math.kernel import _release, emit_cross, emit_dot3, emit_mat_mat, emit_mat_t
from neuron_sim.fem.core.fem_deformation_gradient import _reference
from neuron_sim.fem.core import fem_step_state as state

OPERATOR = Operator(
    name="fem_resident",
    summary="Elastic FEM advance as four resident device launches on fields kept on device (wide and streamed forms written, not yet run).",
    reference=(),
    kernel=("build", "BINDING", "bind"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="resident",
)

BINDING = replace(fem_step_entry.BINDING, segment='fem_resident')


def _deform(cx, tets, position, velocity, valid, inverse, out):
    gradient = fem_viscous_force._gradient(cx, position, tets, inverse, valid)
    cx.release(position)
    out('gradient', gradient)
    tangent = fem_viscous_force._gradient(cx, velocity, tets, inverse, valid)
    for tile in (velocity, valid, inverse):
        cx.release(tile)
    out('gradient_rate', tangent)


def _material(cx, tets, gradient, tangent, valid, geometry, coefficients, out):
    """Viscous stress first, then the elastic chain: independent chains, so only the order of operations
    changes; each stress is copied out and released by the emitter that reads it last."""
    names = {}

    def done(tile):
        if tile in names:
            out(names.pop(tile), tile)
        else:
            cx.release(tile)

    lame_lambda, lame_mu, bulk, shear = (coefficients.cols(index) for index in range(4))
    rate = fem_viscous_force._rate(cx, gradient, tangent, done=done)
    stress = fem_viscous_force._stress(cx, rate, bulk, shear, valid)
    cx.release(rate)
    viscous_first = emit_mat_mat(cx, gradient, stress)
    cx.release(stress)
    strain = fem_green_strain.emit(cx, gradient, valid)
    names[strain] = 'strain'
    second = fem_stvk_stress.emit(cx, strain, lame_lambda, lame_mu, valid, done=done)
    cx.release(coefficients)
    names[second] = 'second_piola'
    first = fem_piola_transform.emit(cx, gradient, second, valid, done=done)
    names[first] = 'first_piola'
    elastic = fem_element_force.emit(cx, first, valid, geometry, done=done)
    viscous = fem_element_force.emit(cx, viscous_first, valid, geometry, done=done)
    cx.release(geometry)
    fem_step_entry._clear_inactive(cx, valid, elastic, viscous)
    cx.release(valid)
    out('elastic_force', elastic)
    out('viscous_force', viscous)


def _reduce(cx, tets, elastic, viscous, density, acceleration, valid, fixed, vertices):
    """Return the seven outputs, copied after the last operation; the element forces stay live."""
    volume, mass, nodal_mass, inverse, load, nodal_load, _, _ = fem_mass_load.emit(
        cx, tets, vertices, density, acceleration, valid, fixed, done=cx.release, diagnostics=False)
    cx.release(volume)
    local = cx.binary('add', elastic, viscous)
    internal = cx.binary('fill', nodal_load, 0.)
    for element, nodes in enumerate(tets.tolist()):
        for corner, node in enumerate(nodes):
            target = internal.rows(node, 1)
            cx.issue('add', target, target, local.rows(element, 1).cols(3 * corner, 3))
    cx.release(local)
    total = cx.binary('add', internal, nodal_load)
    return mass, load, inverse, nodal_mass, nodal_load, internal, total


def _advance(cx, tets, position, velocity, total, inverse, fixed, dt, out):
    opposite = cx.binary('neg', total)
    reaction = cx.binary('fill', total, 0.)
    for axis in range(3):
        cx.issue('copy_if', reaction.cols(axis), opposite.cols(axis), fixed)
    cx.release(opposite)
    out('reaction', reaction)
    magnitude = cx.binary('mask_bits', dt, 0x7fffffff)
    hold = cx.temp(*dt.shape, nl.int32)
    cx.issue('le', hold, magnitude, 0.)
    cx.release(magnitude)
    cx.issue('copy_if', hold, fixed, fixed)
    moved, speed = cx.temp(*position.shape), cx.temp(*velocity.shape)
    for axis in range(3):
        new_v, new_x = speed.cols(axis), moved.cols(axis)
        cx.issue('mul', new_v, inverse, total.cols(axis))
        cx.issue('mul', new_v, dt, new_v)
        cx.issue('add', new_v, velocity.cols(axis), new_v)
        cx.issue('mul', new_x, dt, new_v)
        cx.issue('add', new_x, position.cols(axis), new_x)
        cx.issue('copy_if', new_v, velocity.cols(axis), hold)
        cx.issue('copy_if', new_x, position.cols(axis), hold)
    out('position', moved)
    out('velocity', speed)


def _kernel(name, tets, specs, reads, writes, emit, constants, early, partitions=1):
    """One stage. An early emit takes out(port, tile) last and passes each output once it is final, to be copied
    out right there and released; any other emit returns its outputs, copied after the last operation.

    With ``partitions`` (P) above 1 the stage is wide: its ports are the wide fields of ``specs`` (each port tile
    holds ``ceil(n / P)`` rows), its constants are given already laid out, ``(128, rows, width)``, the op stream
    is lowered by ``exchange_ops.kernel.execute_ops`` and the kernel declares its placements. ``tets`` is what
    the emitters take as their mesh: the element table with P = 1, the exchange tables (:class:`_Layout`) else.
    """
    cx = _conv.Context(1, partitions)
    inputs = []
    for port in reads:
        spec = specs[port]
        dtype = nl.int32 if spec.dtype == np.int32 else nl.float32
        rows = spec.row_shape
        inputs.append(cx.temp(rows[0], prod(rows[1:]), dtype))
    tables = [cx.temp(*array.shape[-2:]) for array in constants]
    arrays = tuple((np.broadcast_to(array, cx.shapes[tile.slot]) if array.ndim == 2
                    else array.reshape(cx.shapes[tile.slot])).copy()
                   for tile, array in zip(tables, constants, strict=True))
    copies = {}

    def record(port, tile):
        if port not in writes or port in copies:
            raise ValueError(f'{name}: unexpected or repeated output {port}')
        if prod(tile.shape) != prod(specs[port].row_shape):
            raise ValueError(f'{name}: invalid output size for {port}')
        copies[port] = tile.slot, len(cx.ops)

    def out(port, tile):
        record(port, tile)
        cx.release(tile)

    if early:
        emit(cx, tets, *inputs, *tables, out)
    else:
        results = emit(cx, tets, *inputs, *tables)
        if len(results) != len(writes):
            raise ValueError(f'{name}: expected {len(writes)} outputs')
        for port, tile in zip(writes, results, strict=True):
            record(port, tile)
    if copies.keys() != set(writes):
        raise ValueError(f'{name}: expected one copy per output')
    order = tuple((port, *copies[port]) for port in sorted(copies, key=lambda port: copies[port][1]))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    moved = len(inputs) + len(tables) + len(order)
    # The wide exchange ops count their own DMAs (environment bases, partition masks).
    cx.instructions['DMA'] = moved if partitions == 1 else cx.instructions['DMA'] + moved
    lowering = {} if partitions == 1 else {'lower': exchange.execute_ops}

    def launch(args):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=source)
        for index in range(len(arrays)):
            nisa.dma_copy(dst=slots[len(args) + index], src=_conv.shared_constant(arrays[index]))
        return fem_step_entry._execute(slots, ops, shapes, dtypes, order, writes, **lowering)

    @nki.jit
    def three(first, second, third):
        return launch((first, second, third))

    @nki.jit
    def six(first, second, third, fourth, fifth, sixth):
        return launch((first, second, third, fourth, fifth, sixth))

    options, declared = {}, cx.slot_bytes
    if partitions > 1:
        ports = reads + writes
        options = dict(partitions=partitions, port_tiles=dict.fromkeys(ports, 'wide'),
                       port_fills={port: specs[port].placement.fill for port in ports
                                   if specs[port].placement.fill is not None})
        declared = _declared_bytes(name, cx)
    return _conv.Kernel('fem_' + name, reads, writes, 1, cx.instructions, declared,
                        {3: three, 6: six}[len(inputs)], shapes[:len(inputs)], tuple(specs[key].dtype for key in reads),
                        **options)


def _build(model):
    tets = model.tets
    volume, inverse = _reference(model.reference, tets)
    gradients = inverse[:, :9]
    base = -gradients.reshape(model.ntet, 3, 3).sum(axis=1)
    geometry = np.column_stack((base, gradients, -volume))
    material = np.column_stack([getattr(model, key)[model.material_index] for key in state.ELASTIC])
    ports = {field.name: resident.Tensor(layout.field_shapes(field, model)[0],
                                         np.float32 if field.kind == 'real' else np.int32)
             for field in step_fem.ELASTIC.state if field.name in BINDING.reads + BINDING.writes}
    ports.update(gradient=ports['strain'], gradient_rate=ports['strain'])
    specs = {key: ports[key] for key in BINDING.reads}
    current = {key: key for key in specs}
    steps, slots = [], {}

    def stage(name, reads, writes, emit, *constants, early=True):
        inputs = {key: current[key] for key in reads}
        outputs = {key: name + '/' + key for key in writes}
        for key, value in outputs.items():
            specs[value] = ports[key]
            slots[value] = value
        kernel = _kernel(name, tets, ports, reads, writes, emit, constants, early)
        auxiliary = {key: ports[key] for key in reads + writes}
        declaration = resident.Stage(name, kernel, inputs, outputs, auxiliary=auxiliary)
        steps.append(resident._leaf(declaration, model, name, inputs, outputs, specs))
        current.update(outputs)

    stage('deform', ('position', 'velocity', 'valid'), ('gradient', 'gradient_rate'), _deform, gradients)
    stage('material', ('gradient', 'gradient_rate', 'valid'),
          ('strain', 'second_piola', 'first_piola', 'elastic_force', 'viscous_force'), _material, geometry, material)
    stage('reduce', ('elastic_force', 'viscous_force', 'density', 'acceleration', 'valid', 'fixed'),
          ('element_mass', 'element_load', 'inv_mass', 'nodal_mass', 'nodal_load', 'internal_force', 'total_force'),
          _reduce, model.reference[tets.T.ravel()], early=False)
    stage('advance', ('position', 'velocity', 'total_force', 'inv_mass', 'fixed', 'dt'),
          ('position', 'velocity', 'reaction'), _advance)
    return resident.Program(tuple(steps), specs, slots, {key: current[key] for key in BINDING.writes})


def build(model, G=1):
    """Resolve extension-only ports explicitly: layout.table contains only base fields.

    A model of P > 1 partitions per environment (``layout.partitions``) gets the wide stages
    (:func:`_build_wide`), or, when it carries stream blocks (``model.stat[step_fem.STREAM_KEY]``, set for a mesh
    whose wide stages do not fit one partition), the streamed stages (:func:`_build_stream`); every other model
    gets today's stages, built as before.
    """
    if G != 1 or plan.declarations(model) != (step_fem.ELASTIC,):
        raise ValueError('expected G=1 and the elastic FEM advance')
    model = model.cast(np.float32)
    partitions = layout.partitions(model)
    if partitions > 1:
        blocks = model.stat.get(step_fem.STREAM_KEY)
        if blocks is not None:
            blocks = fem_stream_layout.Blocks(*blocks)
            return model.cache((__name__, G, 'stream', partitions, tuple(blocks)),
                               lambda: _build_stream(model, partitions, blocks))
        return model.cache((__name__, G, 'wide', partitions), lambda: _build_wide(model, partitions))
    return model.cache((__name__, G), lambda: _build(model))


def bind(model, data):
    """Bind once to already resident extension fields; run swaps all outputs atomically."""
    return resident.Bound(build(model), data)


# Wide stages: one environment over P partitions, elements and nodes meeting on the matrix engine.

_BLOCK = exchange_static.BLOCK


@dataclass(frozen=True, eq=False)
class _Layout:
    """The static exchange tables of one mesh at P partitions per environment, as the wide stages load them.

    mesh      the step-7 layout (``fem_wide_layout.FemWideLayout``) in mesh order: ``order="none"``, since the
              runtime stores every wide field in mesh order (``layout.Placement.spread``).
    corners   ``(128, tet_rows, 4)`` float32: ``mesh.corners`` (local node slots) laid out as a wide field of
              every environment of a launch and padded with ``NONE``; loaded as a constant.
    gather    ``mesh.gather``: per corner, the node blocks each element block reads.
    scatter   ``mesh.scatter``: per node block, the element blocks that add into it.
    """

    mesh: fem_wide_layout.FemWideLayout
    corners: np.ndarray

    @property
    def gather(self):
        return self.mesh.gather

    @property
    def scatter(self):
        return self.mesh.scatter

    @property
    def tet_rows(self):
        return self.mesh.tet_rows

    @property
    def node_rows(self):
        return self.mesh.node_rows


def _wide_constant(array, partitions, fill=None):
    """``(128, rows, width)``: the per-element table ``array`` ``(n, ...)`` laid out as a wide field of every one of
    the ``128 / P`` environments of a launch (``layout.Placement.spread``); padding holds ``fill``, or copies of
    element 0 when it is None (finite, so a padding element computes finite values)."""
    array = np.asarray(array, np.float32)
    envs = layout.envs_per_batch(1, partitions)
    spread = layout.Placement(partitions, 'wide', fill).spread(np.broadcast_to(array, (envs, *array.shape)))
    return np.ascontiguousarray(spread.reshape(_BLOCK, spread.shape[1], -1))


def _layout(tets, nnode, partitions):
    """The exchange tables of :class:`_Layout` for element table ``tets`` over ``nnode`` nodes.

    The mesh keeps its own element and node order (``fem_wide_layout.build(order="none")``): the stage ports are
    fields stored in mesh order, so a reordered layout would need the fields stored in its order.
    """
    mesh = fem_wide_layout.build(tets, nnode, partitions, order='none')
    return _Layout(mesh, _wide_constant(mesh.corners, partitions, exchange_static.NONE))


def _declared_bytes(name, cx):
    """SBUF bytes per partition a wide stage declares: every slot, plus the shared identity of ``nc_transpose``.

    The kernel declares every slot at launch (``Context.slot_bytes``), so a wide stage refuses on that sum.
    """
    transpose = any(operation[0] in exchange.TRANSPOSE_OPS for operation in cx.ops)
    declared = cx.slot_bytes + (exchange.IDENTITY_BYTES if transpose else 0)
    if declared > _conv.CAPACITY:
        raise _conv.CapacityError(f'fem_{name}: {declared} bytes/partition, the nc_transpose identity included, '
                                  f'exceeds {_conv.CAPACITY}')
    return declared


def _poison(cx, flag, tiles):
    """Write NaN over every value of ``tiles`` in an environment where any item of ``flag`` is set.

    ``flag`` is the ``(rows, 1)`` non-finite flag of an exchange source (``emit_clean``); its OR over the
    environment's partitions and rows (``emit_partition_or``) is spread over the rows of each tile and every
    column takes NaN where it is set.
    """
    env = exchange.emit_partition_or(cx, flag)
    for tile in tiles:
        spread = cx.temp(tile.shape[0], 1)
        cx.issue('fill', spread, spread, 1.)
        cx.issue('mul_rows', spread, spread, env)
        nan = cx.binary('fill', spread, float('nan'))
        for column in range(tile.shape[1]):
            cx.issue('copy_if', tile.cols(column), nan, spread)
        _release(cx, nan, spread)
    cx.release(env)


def _gather_corners(cx, xs, nodes, corners):
    """A new ``(tet_rows, 4 * width)`` tile: corner ``j`` of each element reads node ``corners[j]`` of ``nodes``.

    One matrix-engine gather per corner. With P < 128 the source is cleaned first and an environment with a
    non-finite node gets NaN at every corner.
    """
    width = nodes.shape[1]
    source, bad = nodes, None
    if cx.partitions < _BLOCK:
        source, bad = exchange.emit_clean(cx, nodes)
    vertices = cx.temp(corners.shape[0], 4 * width)
    for corner in range(4):
        exchange.emit_gather(cx, vertices.cols(width * corner, width), source, corners.cols(corner), xs.gather[corner])
    if bad is not None:
        cx.release(source)
        _poison(cx, bad, (vertices,))
        cx.release(bad)
    return vertices


def _scatter_corners(cx, xs, items, corners, width):
    """A new ``(node_rows, width)`` tile: each node sums the corner values of the elements that use it.

    ``items`` is ``(tet_rows, 4 * width)`` (corner ``j`` in columns ``width * j``), or ``(tet_rows, width)`` when
    every corner adds the same value. One matrix-engine scatter, the four corners as four terms. With P < 128
    the items are cleaned first and an environment with a non-finite item gets NaN at every node.
    """
    source, bad = items, None
    if cx.partitions < _BLOCK:
        source, bad = exchange.emit_clean(cx, items)
    terms = [(source.cols(width * corner, width) if items.shape[1] == 4 * width else source, corners.cols(corner))
             for corner in range(4)]
    total = cx.temp(xs.node_rows, width)
    exchange.emit_scatter(cx, total, terms, xs.scatter)
    if bad is not None:
        cx.release(source)
        _poison(cx, bad, (total,))
        cx.release(bad)
    return total


def _wide_gradient(cx, xs, nodes, corners, inverse, valid):
    """``fem_viscous_force._gradient`` with the corner values gathered on the matrix engine: the same operations
    on the gathered corners, inactive elements reading 0."""
    vertices = _gather_corners(cx, xs, nodes, corners)
    inactive = cx.binary('lt', valid, 1.)
    zero = cx.binary('fill', inactive, 0.)
    for column in range(12):
        cx.issue('copy_if', vertices.cols(column), zero, inactive)
    _release(cx, zero, inactive)
    edges = cx.temp(vertices.shape[0], 9)
    for offset in (0, 3, 6):
        cx.issue('sub', edges.cols(offset, 3), vertices.cols(offset + 3, 3), vertices.cols(0, 3))
    cx.release(vertices)
    moved = emit_mat_t(cx, edges)
    cx.release(edges)
    result = emit_mat_mat(cx, moved, inverse)
    cx.release(moved)
    return result


def _wide_deform(cx, xs, position, velocity, valid, corners, inverse, out):
    gradient = _wide_gradient(cx, xs, position, corners, inverse, valid)
    cx.release(position)
    out('gradient', gradient)
    tangent = _wide_gradient(cx, xs, velocity, corners, inverse, valid)
    for tile in (velocity, valid, corners, inverse):
        cx.release(tile)
    out('gradient_rate', tangent)


def _wide_volume(cx, vertices):
    """``fem_mass_load._volume`` on element rows whose twelve columns hold the four corners."""
    base = vertices.cols(0, 3)
    first, second, third = [cx.binary('sub', vertices.cols(3 * corner, 3), base) for corner in (1, 2, 3)]
    normal = emit_cross(cx, second, third)
    _release(cx, second, third)
    signed = emit_dot3(cx, first, normal)
    _release(cx, first, normal)
    volume = cx.binary('abs', signed)
    cx.release(signed)
    cx.issue('scale', volume, volume, 1. / 6.)
    return volume


def _wide_mass_load(cx, xs, vertices, corners, density, acceleration, valid, fixed):
    """``fem_mass_load.emit`` (``diagnostics=False``) with corners in columns and the node sums on the matrix
    engine. Consumes ``vertices``, ``density`` and ``acceleration``; returns volume, element mass, nodal mass,
    inverse mass, element load ``(tet_rows, 12)`` and nodal load. The element operations are the same.

    The element half (:func:`_corner_loads`) and the node half (:func:`_node_masses`) are also the streamed
    ``load`` and ``reduce`` stages; one after the other they are this op stream."""
    volume, mass, quarter, local = _corner_loads(cx, xs, vertices, corners, density, acceleration, valid)
    nodal_mass, nodal_load, inverse = _node_masses(cx, xs, quarter, local, corners, fixed)
    return volume, mass, nodal_mass, inverse, local, nodal_load


def _corner_loads(cx, xs, vertices, corners, density, acceleration, valid):
    """The element half of :func:`_wide_mass_load`: consumes ``vertices``, ``density`` and ``acceleration``;
    returns volume, element mass, quarter mass and element load ``(rows, 12)`` (the corner accelerations gathered
    on the matrix engine)."""
    volume = _wide_volume(cx, vertices)
    cx.release(vertices)
    zero = cx.binary('fill', volume, 0.)
    positive = cx.binary('greater', volume, zero)
    active = cx.select(valid, positive, 0.)
    cx.release(positive)
    mass = cx.select(active, density, 0.)
    cx.release(density)
    cx.issue('mul', mass, mass, volume)
    quarter = cx.binary('scale', mass, .25)
    local = _gather_corners(cx, xs, acceleration, corners)
    cx.release(acceleration)
    inactive = cx.binary('lt', active, 1.)
    for column in range(12):
        cx.issue('copy_if', local.cols(column), zero, inactive)
    _release(cx, inactive, active, zero)
    total = cx.binary('add', local.cols(0, 3), local.cols(3, 3))
    for corner in (2, 3):
        cx.issue('add', total, total, local.cols(3 * corner, 3))
    for corner in range(4):
        part = local.cols(3 * corner, 3)
        cx.issue('add', part, total, part)
        cx.issue('scale', part, part, .2)
        for axis in range(3):
            component = part.cols(axis)
            cx.issue('mul', component, component, quarter)
    cx.release(total)
    return volume, mass, quarter, local


def _node_masses(cx, xs, quarter, local, corners, fixed):
    """The node half of :func:`_wide_mass_load`: the quarter masses and the element loads summed into the nodes
    (``quarter`` is released after its sum), then the inverse mass; returns nodal mass, nodal load, inverse."""
    nodal_mass = _scatter_corners(cx, xs, quarter, corners, 1)
    cx.release(quarter)
    nodal_load = _scatter_corners(cx, xs, local, corners, 3)
    zero = cx.binary('fill', nodal_mass, 0.)
    movable = cx.binary('greater', nodal_mass, zero)
    cx.issue('copy_if', movable, zero, fixed)
    inverse = emit_recip_or(cx, nodal_mass, movable, 0.)
    _release(cx, zero, movable)
    return nodal_mass, nodal_load, inverse


def _wide_reduce(cx, xs, elastic, viscous, density, acceleration, valid, fixed, corners, vertices):
    """``_reduce`` with the node sums on the matrix engine; returns the seven outputs, copied after the last
    operation."""
    volume, mass, nodal_mass, inverse, load, nodal_load = _wide_mass_load(
        cx, xs, vertices, corners, density, acceleration, valid, fixed)
    cx.release(volume)
    local = cx.binary('add', elastic, viscous)
    internal = _scatter_corners(cx, xs, local, corners, 3)
    cx.release(local)
    total = cx.binary('add', internal, nodal_load)
    return mass, load, inverse, nodal_mass, nodal_load, internal, total


def _wide_tables(model):
    """The per-element mesh tables of the wide and streamed stages, in mesh order: shape gradients ``(T, 9)``,
    geometry ``(T, 13)`` (the base gradient, the shape gradients, minus the volume), material ``(T, 4)`` and
    corner coordinates ``(T, 12)``."""
    tets = model.tets
    volume, inverse = _reference(model.reference, tets)
    gradients = inverse[:, :9]
    base = -gradients.reshape(model.ntet, 3, 3).sum(axis=1)
    geometry = np.column_stack((base, gradients, -volume))
    material = np.column_stack([getattr(model, key)[model.material_index] for key in state.ELASTIC])
    vertices = model.reference[tets].reshape(model.ntet, 12)
    return gradients, geometry, material, vertices


def _wide_ports(model, partitions):
    """Every port of the wide and streamed stages as a placed ``resident_plan.Tensor``: a wide field (``valid``
    pads with 0), plus the two gradient scratch values shaped like ``strain``."""
    fills = step_fem._WIDE_FILLS
    ports = {field.name: resident.Tensor(layout.field_shapes(field, model)[0],
                                         np.float32 if field.kind == 'real' else np.int32,
                                         layout.Placement(partitions, 'wide', fills.get(field.name)))
             for field in step_fem.ELASTIC.state if field.name in BINDING.reads + BINDING.writes}
    ports.update(gradient=ports['strain'], gradient_rate=ports['strain'])
    return ports


def _build_wide(model, partitions):
    """The four stages at ``partitions`` (P > 1) partitions per environment: every port a wide field."""
    gradients, geometry, material, vertices = _wide_tables(model)
    xs = _layout(model.tets, model.nnode, partitions)
    ports = _wide_ports(model, partitions)
    specs = {key: ports[key] for key in BINDING.reads}
    current = {key: key for key in specs}
    steps, slots = [], {}

    def wide(array):
        return _wide_constant(array, partitions)

    def stage(name, reads, writes, emit, *constants, early=True):
        inputs = {key: current[key] for key in reads}
        outputs = {key: name + '/' + key for key in writes}
        for key, value in outputs.items():
            specs[value] = ports[key]
            slots[value] = value
        kernel = _kernel(name, xs, ports, reads, writes, emit, constants, early, partitions)
        auxiliary = {key: ports[key] for key in reads + writes}
        declaration = resident.Stage(name, kernel, inputs, outputs, auxiliary=auxiliary)
        steps.append(resident._leaf(declaration, model, name, inputs, outputs, specs))
        current.update(outputs)

    stage('deform', ('position', 'velocity', 'valid'), ('gradient', 'gradient_rate'), _wide_deform,
          xs.corners, wide(gradients))
    stage('material', ('gradient', 'gradient_rate', 'valid'),
          ('strain', 'second_piola', 'first_piola', 'elastic_force', 'viscous_force'), _material,
          wide(geometry), wide(material))
    stage('reduce', ('elastic_force', 'viscous_force', 'density', 'acceleration', 'valid', 'fixed'),
          ('element_mass', 'element_load', 'inv_mass', 'nodal_mass', 'nodal_load', 'internal_force', 'total_force'),
          _wide_reduce, xs.corners, wide(vertices), early=False)
    stage('advance', ('position', 'velocity', 'total_force', 'inv_mass', 'fixed', 'dt'),
          ('position', 'velocity', 'reaction'), _advance)
    return resident.Program(tuple(steps), specs, slots, {key: current[key] for key in BINDING.writes}, partitions)


# Streamed stages: the wide fields stay in HBM; each stage walks them through SBUF in groups of rows.

# The op that subtracts a group's base (``128 * row``, held in the group's counter tile) from the local slots of
# its corner table, in place: the slots then address the group's window (element pass) or its own node rows
# (node pass), and the exchange ops run on the group as on a small wide mesh.
_REBASE = 'fem_rebase'
_ROLES = ('target', 'window')


class _Window(NamedTuple):
    """What ``_gather_corners`` and ``_scatter_corners`` read of a group of a streamed pass (``_Layout``'s
    ``gather``, ``scatter`` and ``node_rows`` for one group): the union schedules relative to the group's window,
    and the target rows of a scatter (the pass's ``block``)."""

    gather: tuple
    scatter: tuple
    node_rows: int


def _rebase(cx, corners, counter):
    """Subtract the ``(1, 1)`` ``counter`` (``128 *`` the group's base row) from every slot of ``corners`` in
    place: one Vector instruction per row. ``NONE`` stays below every slot."""
    cx.ops.append((_REBASE, corners.ref(), corners.ref(), counter.ref()))
    cx.instructions['Vector'] += corners.shape[0]


def _lower_stream(slots, ops):
    """Lower a streamed stage's op stream: ``_REBASE`` here, every other op through
    ``exchange_ops.kernel.execute_ops`` (which hands the tile ops to ``conv.execute_ops``).

    ``_REBASE`` is one Vector ``tensor_scalar`` per row with the ``(128, 1)`` counter column as its per-partition
    operand, as ``exchange_ops.kernel`` subtracts each partition's environment base from its iota lanes."""
    for operation in ops:
        op, dest, left, right = operation
        if op != _REBASE:
            exchange.execute_ops(slots, (operation,))
            continue
        index, first, end, col, stop = dest
        source, start = left[0], left[1]
        counter, row = right[0], right[1]
        base = slots[counter][:, 0, row, right[3]:right[4]]
        for offset in range(end - first):
            lanes = slots[index][:, 0, first + offset, col:stop]
            nisa.tensor_scalar(dst=lanes, data=slots[source][:, 0, start + offset, left[3]:left[4]], op0=nl.subtract,
                               operand0=base, engine=nisa.vector_engine)


def _stream_deform(cx, xs, position, velocity, valid, corners, inverse, counter, out):
    """``_wide_deform`` on one group: ``position`` and ``velocity`` are the group's node window, the other tiles
    its element rows; the corner table is rebased to the window first."""
    _rebase(cx, corners, counter)
    _wide_deform(cx, xs, position, velocity, valid, corners, inverse, out)


def _stream_load(cx, xs, density, acceleration, valid, corners, vertices, counter, out):
    """The element half of ``_wide_reduce`` on one group (:func:`_corner_loads`): the corner accelerations
    gathered from the group's node window, then the element mass and load, copied out."""
    _rebase(cx, corners, counter)
    volume, mass, quarter, load = _corner_loads(cx, xs, vertices, corners, density, acceleration, valid)
    _release(cx, volume, quarter, valid, corners)
    out('element_mass', mass)
    out('element_load', load)


def _stream_reduce(cx, xs, mass, load, elastic, viscous, fixed, corners, counter, out):
    """The node half of ``_wide_reduce`` on one group of node rows: the quarter masses, element loads and element
    forces of the group's element window summed into its nodes (:func:`_node_masses`, ``_scatter_corners``),
    the corner table of the window rebased to the group's first node row. The quarter mass and the force sum are
    formed in place, with the operations of ``_wide_reduce``."""
    _rebase(cx, corners, counter)
    cx.issue('scale', mass, mass, .25)
    nodal_mass, nodal_load, inverse = _node_masses(cx, xs, mass, load, corners, fixed)
    cx.release(load)
    cx.issue('add', elastic, elastic, viscous)
    cx.release(viscous)
    internal = _scatter_corners(cx, xs, elastic, corners, 3)
    _release(cx, elastic, corners, fixed)
    total = cx.binary('add', internal, nodal_load)
    for port, tile in (('inv_mass', inverse), ('nodal_mass', nodal_mass), ('nodal_load', nodal_load),
                       ('internal_force', internal), ('total_force', total)):
        out(port, tile)


def _hbm_rows(tensor, first, count):
    """Rows ``first .. first + count - 1`` of a ``(128, 1, rows, width)`` HBM tensor: a static slice for an int,
    ``nl.ds`` for an offset that depends on the loop counter."""
    if isinstance(first, (int, np.integer)):
        return tensor[:, :, int(first):int(first) + count, :]
    return tensor[:, :, nl.ds(first, count), :]


def _affine(first, k, step):
    """``first + k * step``: the offset of a loop iteration (``first`` alone when ``step`` is 0)."""
    return first + k * step if step else first


def _stream_kernel(name, xs, stream, specs, reads, roles, writes, emit, constants, buffers):
    """One streamed stage: one op stream for one group of ``stream`` (a ``fem_stream_layout.StreamPass``), run
    for every group with ``nl.fori_loop`` over each segment.

    ``roles`` says, per read port, whether the group reads its own target rows (``"target"``, ``stream.block``
    rows) or its window of source rows (``"window"``, ``stream.window`` rows); ``constants`` are
    ``(table, role)`` pairs, each table ``(128, 1, rows, width)`` laid out like a wide field. An exchange pass adds
    a ``(1, 1)`` counter tile, ``128 *`` the group's base row, that the emitter subtracts from its corner table
    (:func:`_rebase`); the launch sets it at each segment start and steps it after each group. The emitter takes
    ``(cx, xs, *reads, *tables, [counter,] out)`` and passes each output to ``out`` once it is final; the output is
    copied to the group's rows of a new HBM tensor right there.

    With ``buffers`` 2 the stage keeps two sets of SBUF tiles and each loop iteration runs two groups, one on
    each set, so the next group's loads can overlap this group's operations. The kernel declares ``buffers``
    times the slot sum of one group, plus the transpose identity when it gathers (``sbuf_peak``), and refuses
    above one partition. Instruction counts are per launch: one group's times the groups, plus the counter starts
    and steps the launch runs.

    Not yet run anywhere: the mesh tables are embedded as kernel constants (``conv.shared_constant``, about 200
    bytes per tetrahedron over the three gathering stages and the two others) and sliced per group with ``nl.ds``
    inside the loop, which no other kernel of the repo does; ``test_compiled_streamed_stages_match_the_simulator``
    checks it on the trn2 compiler. If the compiler refuses it or the NEFF grows too large, the tables become HBM
    inputs, which needs constant inputs of a resident program (``runtime.resident_plan``).
    """
    if stream.kind != 'rows' and stream.window < 1:
        raise ValueError(f'{name}: an exchange pass needs a window')
    cx = _conv.Context(1, _BLOCK)
    sizes = {'target': stream.block, 'window': stream.window}
    inputs = []
    for port, role in zip(reads, roles, strict=True):
        spec = specs[port]
        inputs.append(cx.temp(sizes[role], prod(spec.row_shape[1:]), nl.int32 if spec.dtype == np.int32
                              else nl.float32))
    tables = [cx.temp(sizes[role], array.shape[-1]) for array, role in constants]
    counter = None if stream.kind == 'rows' else cx.temp(1, 1)
    copies = {}

    def out(port, tile):
        if port not in writes or port in copies:
            raise ValueError(f'{name}: unexpected or repeated output {port}')
        if tile.shape != (stream.block, prod(specs[port].row_shape[1:])):
            raise ValueError(f'{name}: invalid output shape for {port}: {tile.shape}')
        copies[port] = tile.slot, len(cx.ops)
        cx.release(tile)

    emit(cx, xs, *inputs, *tables, *(() if counter is None else (counter,)), out)
    if copies.keys() != set(writes):
        raise ValueError(f'{name}: expected one copy per output')
    order = tuple((port, *copies[port]) for port in sorted(copies, key=lambda port: copies[port][1]))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    loads = tuple(zip([tile.slot for tile in (*inputs, *tables)], (*roles, *(role for _, role in constants)),
                      strict=True))
    arrays = tuple(np.ascontiguousarray(array, dtype=np.float32) for array, _ in constants)
    stored = {port: (_BLOCK, 1, specs[port].row_shape[0], prod(specs[port].row_shape[1:])) for port in reads + writes}
    rebase = None if counter is None else counter.slot
    block, window = stream.block, stream.window

    def launch(args):
        results = {port: nl.ndarray(stored[port], dtype=nl.float32, buffer=nl.shared_hbm) for port in writes}
        sources = (*args, *(_conv.shared_constant(array) for array in arrays))
        sets = [[nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
                for _ in range(buffers)]

        def group(slots, target, low):
            for (slot, role), source in zip(loads, sources, strict=True):
                first, count = (target, block) if role == 'target' else (low, window)
                nisa.dma_copy(dst=slots[slot], src=_hbm_rows(source, first, count))
            start = 0
            for port, slot, stop in order:
                _lower_stream(slots, ops[start:max(start, stop)])
                start = max(start, stop)
                nisa.dma_copy(dst=_hbm_rows(results[port], target, block), src=slots[slot])
            _lower_stream(slots, ops[start:])

        def begin(slots, base):
            if rebase is not None:
                nisa.memset(dst=slots[rebase], value=float(_BLOCK * base), engine=nisa.vector_engine)

        def advance(slots, rows):
            if rebase is not None:
                nisa.tensor_scalar(dst=slots[rebase], data=slots[rebase], op0=nl.add, operand0=float(_BLOCK * rows),
                                   engine=nisa.vector_engine)

        for segment in stream.segments:
            base = stream.bases[segment.first] if rebase is not None else 0
            step = stream.base_stride(segment)
            if segment.count == 1:
                begin(sets[0], base)
                group(sets[0], segment.target, segment.low)
                continue
            for index, slots in enumerate(sets):
                begin(slots, base + index * step)

            def body(k, segment=segment, step=step):
                for index, slots in enumerate(sets):
                    group(slots, _affine(segment.target + index * block, k, buffers * block),
                          _affine(segment.low + index * segment.stride, k, buffers * segment.stride))
                    advance(slots, buffers * step)

            nl.fori_loop(0, segment.count // buffers, body, unroll=False)
            if segment.count % buffers:
                last = segment.count - 1
                group(sets[0], segment.target + last * block, segment.low + last * segment.stride)
        return tuple(results[port] for port in writes)

    @nki.jit
    def three(first, second, third):
        return launch((first, second, third))

    @nki.jit
    def five(first, second, third, fourth, fifth):
        return launch((first, second, third, fourth, fifth))

    @nki.jit
    def six(first, second, third, fourth, fifth, sixth):
        return launch((first, second, third, fourth, fifth, sixth))

    groups = stream.groups
    instructions = {engine: count * groups for engine, count in cx.instructions.items()}
    instructions['DMA'] = (len(loads) + len(order)) * groups
    if rebase is not None:                      # counter starts (one per buffer set in a loop) and loop steps
        instructions['Vector'] = instructions.get('Vector', 0) + sum(
            1 if segment.count == 1 else buffers + segment.count // buffers * buffers for segment in stream.segments)
    transpose = any(operation[0] in exchange.TRANSPOSE_OPS for operation in ops)
    declared = buffers * cx.slot_bytes + (exchange.IDENTITY_BYTES if transpose else 0)
    if declared > _conv.CAPACITY:
        raise _conv.CapacityError(f'fem_{name}: {declared} bytes/partition ({buffers} buffers of {cx.slot_bytes} '
                                  f'and the nc_transpose identity), exceeds {_conv.CAPACITY}')
    ports = reads + writes
    entry = {3: three, 5: five, 6: six}[len(reads)]
    return _conv.Kernel('fem_' + name, reads, writes, 1, instructions, declared, entry,
                        tuple(stored[port] for port in reads), tuple(specs[key].dtype for key in reads),
                        sbuf_estimate=buffers * cx.slot_bytes, live_peak=buffers * cx.peak, partitions=_BLOCK,
                        port_tiles=dict.fromkeys(ports, 'wide'),
                        port_fills={port: specs[port].placement.fill for port in ports
                                    if specs[port].placement.fill is not None})


def _table(array):
    """A per-element or per-node table as a streamed constant ``(128, 1, rows, width)``, laid out like a wide
    field (``_wide_constant``; padding copies element 0 unless it is already laid out)."""
    laid = array if array.ndim == 3 else _wide_constant(array, _BLOCK)
    return np.ascontiguousarray(laid.reshape(_BLOCK, 1, laid.shape[1], laid.shape[2]), dtype=np.float32)


def _build_stream(model, partitions, blocks):
    """The five streamed stages of one environment over the 128 partitions of a launch, every port a wide field
    stored in HBM as the wide stages store it; ``blocks`` (``fem_stream_layout.Blocks``) sets the groups."""
    if partitions != _BLOCK:
        raise ValueError(f'the streamed FEM stages need {_BLOCK} partitions per environment, got {partitions}')
    gradients, geometry, material, vertices = _wide_tables(model)
    stream = fem_stream_layout.mesh_plan(model.tets, model.nnode, blocks)      # checked; the builder's plan
    corners = _table(_wide_constant(stream.layout.corners, partitions, exchange_static.NONE))
    elements = _Window(stream.elements.schedules, (), stream.elements.block)
    nodes = _Window((), stream.nodes.schedules[0], stream.nodes.block)
    ports = _wide_ports(model, partitions)
    specs = {key: ports[key] for key in BINDING.reads}
    current = {key: key for key in specs}
    steps, slots = [], {}

    def stage(name, reads, roles, writes, emit, xs, walk, *constants):
        inputs = {key: current[key] for key in reads}
        outputs = {key: name + '/' + key for key in writes}
        for key, value in outputs.items():
            specs[value] = ports[key]
            slots[value] = value
        kernel = _stream_kernel(name, xs, walk, ports, reads, roles, writes, emit, constants, blocks.buffers)
        auxiliary = {key: ports[key] for key in reads + writes}
        declaration = resident.Stage(name, kernel, inputs, outputs, auxiliary=auxiliary)
        steps.append(resident._leaf(declaration, model, name, inputs, outputs, specs))
        current.update(outputs)

    target, window = _ROLES
    stage('stream_deform', ('position', 'velocity', 'valid'), (window, window, target), ('gradient', 'gradient_rate'),
          _stream_deform, elements, stream.elements, (corners, target), (_table(gradients), target))
    stage('stream_material', ('gradient', 'gradient_rate', 'valid'), (target,) * 3,
          ('strain', 'second_piola', 'first_piola', 'elastic_force', 'viscous_force'), _material, None,
          stream.material, (_table(geometry), target), (_table(material), target))
    stage('stream_load', ('density', 'acceleration', 'valid'), (target, window, target),
          ('element_mass', 'element_load'), _stream_load, elements, stream.elements, (corners, target),
          (_table(vertices), target))
    stage('stream_reduce', ('element_mass', 'element_load', 'elastic_force', 'viscous_force', 'fixed'),
          (window,) * 4 + (target,), ('inv_mass', 'nodal_mass', 'nodal_load', 'internal_force', 'total_force'),
          _stream_reduce, nodes, stream.nodes, (corners, window))
    stage('stream_advance', ('position', 'velocity', 'total_force', 'inv_mass', 'fixed', 'dt'), (target,) * 6,
          ('position', 'velocity', 'reaction'), _advance, None, stream.advance)
    return resident.Program(tuple(steps), specs, slots, {key: current[key] for key in BINDING.writes}, partitions)
