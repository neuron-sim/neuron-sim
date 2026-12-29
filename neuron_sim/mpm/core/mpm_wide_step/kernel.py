"""Wide elastic PIC step: the step of ``mpm_step_entry`` with one environment spread over ``P`` partitions.

``mpm_step_entry.kernel.build`` returns this kernel for a model whose MPM step spans ``P > 1`` partitions per
environment (``static.partitions``); a model with one partition per environment keeps today's kernel. It runs
the same stages in the same order on the same ports, so the simulator and trainium run one kernel for one model.

Layout. Every particle and grid node field is ``"wide"`` (``runtime.layout.Placement``): particle ``k`` in
partition ``k % P`` of its environment, row ``k // P``, grid node ``f`` likewise. The boundary planes are
``"replicated"``. A launch covers ``128 / P`` environments. Per-particle and per-node maths are the emitters of
today's step, run unchanged on the wide tiles.

Exchange between particles and nodes. A particle and its eight stencil nodes sit in different partitions, so
the transfers are the matrix-engine ops of ``runtime.exchange_ops``, run once per brick (``static.Bricks``) in two
runtime loops (``nl.fori_loop``, as the rolled node loops of today's step):

- particle to grid: per brick, the particle values of its bucket (mass, momentum and slot force per stencil
  node) are scattered and added into the window of node rows it reaches (``emit_scatter``, ``add=True``, one term
  per stencil node). Windows of neighbouring bricks overlap; the overlap is the halo, and both bricks add into
  it in brick order. The same iteration turns the stencil's node numbers into window slots and flags strays.
- grid to particle: per brick, each stencil node's velocity is read from the window (``emit_gather``).

The row ranges of a brick are affine in the brick number, so one loop body serves every brick. Each iteration
copies its rows of the whole tiles (``nl.ds`` row windows, as the rolled loops of the height-field kernels) into
fixed scratch tiles, runs the body on those, and copies the rows it changed back; the slots of the stencil nodes
in the window come from a per-brick offset carried in a one-value tile, as the node counter of today's rolled
loops. With one brick there is no loop and no copy: the body runs once on the whole tiles.

Numbers. The stencil (``node_index``, ``neighbor_valid``, ``weight``, ``weight_gradient``), the material
response, the slot forces and every per-particle value are the same bits as today's step: the lattice values
the stencil needs are read with exact one-hot gathers, and the grid-to-particle reads are exact. The node sums
(``grid_mass``, ``grid_momentum``, ``grid_force``) add the same values in another order (brick, stencil node,
item block, then the matrix engine inside one block), so they and everything computed from them agree with
today's step to float32 rounding, not bit for bit. The plane reactions are summed per partition and then over
the partitions.

Non-finite values. A 0/1 matmul turns one non-finite value into NaN for its whole block, so every exchange
source is cleaned first (``emit_clean``) and its flag travels as one more column. The flags are as coarse as
``emit_clean`` makes them, one per particle or node row:

- particle to grid: a particle with any non-finite item (mass, momentum or slot force at any of its stencil
  nodes) makes all three sums (``grid_mass``, ``grid_momentum``, ``grid_force``) NaN at every stencil node it
  reaches, where today's step keeps finite the sums that got only finite values (a NaN velocity leaves
  ``grid_mass`` finite there);
- grid to particle: a node with a non-finite velocity component reads as NaN in all three components, for every
  particle that reads it with a non-zero weight;
- the lattice nodes the stencil reads and the plane reactions are cleaned the same way: a non-finite value gives
  NaN in all three components of that corner or reaction.

Where today's step may hold an infinity, this step holds NaN. Other environments of the launch, and the nodes
and particles a non-finite value does not reach, are not touched. ``mpm_spatial_step.reference`` models the same
flags.

Not supported: fiber reinforcement (``NotImplementedError``) and ``G > 1``. A bucketed particle order is the
caller's contract (``static``); a particle outside its brick's window is flagged in ``abnormal`` and its exchange
with the nodes outside the window is lost.

Re-bucketing (``static.Bricks.rebucketed``: several bricks and ``mpm_rebucket``). The step keeps the bucket order
itself, and only this path changes; one brick, and several bricks without ``mpm_rebucket``, run the instructions
above. Before the stencil:

- homes: the base node of each particle (the stencil's own arithmetic, ``_base``) gives its home brick; an active
  particle homed in another brick at most ``band`` bricks from its bucket's is a mover (``_homes``);
- pairing: one runtime loop over the bricks ranks, in slot order, the movers homed in brick ``h`` (over the
  buckets around ``h``) and the empty slots (invalid particles) of bucket ``h``, with an exclusive prefix count on
  the matrix engine (``_rank``), and pairs them rank by rank through two scatters and two gathers (``_pairs``);
- move: one runtime loop gathers, per bucket, the fields of ``static.MOVED`` of the slots it takes (``_move``),
  each float field cleaned on its own; a slot that keeps its particle keeps its bits.

The stages then run as above on the moved particles, with the per-particle work of both transfers done one bucket
at a time inside the brick loops (``_bucket_to_grid``, ``_bucket_from_grid``) and the outputs computed there
written to HBM bucket by bucket (``store_rows``, a DMA at a runtime row offset). The step writes the moved fields
too. A stray it could not place (homed beyond the band, or no empty slot left in its home bucket) keeps its slot
and is flagged in ``abnormal``, as before. ``mpm_spatial_step.reference.step`` models the whole step.
"""

from collections import Counter
from contextlib import contextmanager
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime import layout as _layout
from neuron_sim.runtime.exchange_ops import kernel as _exchange
from neuron_sim.runtime.exchange_ops import static as _slots
from neuron_sim.mpm.core.mpm_step_entry import kernel as _entry
from neuron_sim.mpm.core.mpm_grid_update import kernel as mpm_grid_update
from neuron_sim.mpm.core.mpm_grid_update import static as _floor
from neuron_sim.mpm.domain.mpm_grid_boundary import kernel as mpm_grid_boundary
from neuron_sim.mpm.core.mpm_particle_advection import kernel as mpm_particle_advection
from neuron_sim.mpm.material.mpm_stress_scatter import kernel as mpm_stress_scatter
from neuron_sim.mpm.material.mpm_elastic_step import kernel as elastic
from neuron_sim.mpm.core.mpm_batch_state.kernel import _BatchKernel
from neuron_sim.mpm.core import mpm_step_state as state
from neuron_sim.mpm.core.mpm_wide_step import static
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.vector_math import kernel as _math

BINDING = _entry.BINDING
_BLOCK = _slots.BLOCK
_STENCIL = ('node_index', 'neighbor_valid', 'weight', 'weight_gradient')
_PLANES = mpm_grid_boundary.BINDING.reads[3:]
# Inputs loaded at first use, as in today's step.
_LATE = ('particle_mass', 'particle_velocity', 'deformation_gradient', 'reference_volume', 'lame_lambda',
         'shear_modulus', 'external_force') + _PLANES
# Per stencil node and particle, the values scattered to the node: mass, momentum (3), force (3), non-finite flag.
_SCATTERED = 8
# Per stencil node and particle, the values gathered from the node: velocity (3), non-finite flag.
_GATHERED = 4
# Kernel arguments (``build``'s ``nki.jit`` signature).
_ARGUMENTS = 32
# The inputs the step with re-bucketing never reads (it moves ``particle_id`` and the material moduli), and those
# it loads before its first stage.
_REBUCKET_UNREAD = ('env_id', 'volume_ratio')
_REBUCKET_EARLY = ('particle_valid', 'grid_position', 'particle_position')


class _Wide(_entry._Placed):
    """The first-fit placement of today's step, for tiles of one environment over ``partitions`` partitions."""

    def __init__(self, partitions):
        super().__init__(1)
        self.partitions = partitions


class _Loop:
    """The bricks of one runtime loop: the rows of whole tiles that each iteration works on."""

    def __init__(self, cx, count, outer):
        self.cx, self.count, self.outer = cx, count, outer
        self.views, self.scratch = [], []

    def view(self, tile, rows, step, mode='r'):
        """Rows ``b * step`` to ``b * step + rows - 1`` of the whole tile ``tile`` in brick ``b``, as a tile the
        emitters of the loop body use like any other.

        With more than one brick this is a scratch tile, acquired before the loop and released after it: each
        iteration copies the rows in first when ``mode`` has ``'r'`` and copies the scratch back when it has
        ``'w'``. With one brick it is ``tile`` itself. Declare every view before the body emits anything.
        """
        cx = self.cx
        shape = cx.shapes[tile.slot]
        if tile.ref()[1:] != (0, shape[2], 0, shape[3]):
            raise ValueError('a brick view needs a whole tile')
        if mode not in ('r', 'w', 'rw'):
            raise ValueError(f"a brick view is read ('r'), written ('w') or both ('rw'), got {mode!r}")
        if (self.count - 1) * step + rows > shape[2]:
            raise ValueError(f'the brick view of slot {tile.slot} leaves its tile')
        if self.count == 1:
            if rows != shape[2]:
                raise ValueError('with one brick a view is its whole tile')
            return tile
        if cx.ops:
            raise ValueError('declare the brick views before the loop body')
        body, cx.ops = cx.ops, self.outer
        try:
            scratch = cx.temp(rows, shape[3], cx.dtypes[tile.slot])
        finally:
            cx.ops = body
        self.views.append((scratch.slot, tile.slot, step, rows, mode))
        self.scratch.append(scratch)
        return scratch


@contextmanager
def _bricks(cx, count):
    """Collect the ops emitted inside into one ``brick_loop`` op that runs them once per brick.

    Tiles acquired inside are acquired and released in every iteration. The instruction counts of the body, and
    one Vector copy per view and direction, are counted ``count`` times. With one brick the ops are emitted in
    place and run once.
    """
    outer, before = cx.ops, dict(cx.instructions)
    loop = _Loop(cx, count, outer)
    if count == 1:
        yield loop
        return
    cx.ops = []
    try:
        yield loop
    finally:
        body, cx.ops = tuple(cx.ops), outer
    for engine, value in before.items():
        cx.instructions[engine] = value + (cx.instructions[engine] - value) * count
    cx.instructions['Vector'] += count * sum(len(mode) for *_, mode in loop.views)
    cx.ops.append(('brick_loop', None, body, (count, tuple(loop.views))))
    for tile in reversed(loop.scratch):
        cx.release(tile)


def _subtract(cx, tile, value):
    """``tile -= value`` with ``value`` a ``(1, 1)`` tile, broadcast over the rows and columns of ``tile``."""
    cx.ops.append(('sub_scalar', tile.ref(), tile.ref(), value.ref()))
    cx.instructions['Vector'] += 1


def _poison(cx, tile, flag, columns):
    """Set ``columns`` of ``tile`` to NaN in the rows whose column ``flag`` is at least 0.5."""
    hit = cx.binary('ge', tile.cols(flag), .5)
    nan = cx.temp(tile.shape[0], 1)
    cx.issue('fill', nan, nan, float('nan'))
    for column in columns:
        cx.issue('copy_if', tile.cols(column), nan, hit)
    cx.release(nan)
    cx.release(hit)


def _corners(cx, dims, partitions):
    """``(origin, (second x, second y, second z), last)``: lattice nodes in columns 0 to 2 of ``(1, 4)`` tiles,
    in every partition.

    Nodes 0, ``ny * nz``, ``nz``, 1 and the last node of the wide ``grid_position`` tile. Per node, its row of
    the tile is cleaned (``emit_clean``, as every exchange source) with the flag as column 3, and the node is read
    from it with an exact one-hot gather; a non-finite node reads as NaN. A finite node gives the bits today's
    step copies out of the lattice lines, whatever the other nodes of its row and the other environments hold.
    """
    table = cx.fields['grid_position']
    _, ny, nz = dims.grid_shape
    index = cx.temp(1, 1)
    picked = []
    for node in (0, ny * nz, nz, 1, dims.nnode - 1):
        slot = int(static.node_slots(node, partitions))
        row = cx.temp(1, 4)
        clean, bad = _exchange.emit_clean(cx, table.rows(slot // _BLOCK, 1))
        cx.issue('copy', row.cols(0, 3), clean)
        cx.issue('copy', row.cols(3), bad)
        cx.release(bad)
        cx.release(clean)
        cx.issue('fill', index, index, float(slot % _BLOCK))
        value = cx.temp(1, 4)
        _exchange.emit_gather(cx, value, row, index, schedule=((0,),), partitions=partitions)
        cx.release(row)
        _poison(cx, value, 3, range(3))
        picked.append(value)
    cx.release(index)
    origin, *seconds, last = picked
    return origin, tuple(seconds), last


def _stencil(cx, dims, corners, keep=False):
    """``mpm_step_entry`` stencil with the lattice values from ``_corners``: the same instructions per row.

    It consumes ``particle_valid`` and ``particle_position`` of ``cx.fields`` (and the corners); with ``keep`` the
    two input tiles stay live for the caller, which releases them.
    """
    origin, seconds, last = corners
    fields = cx.fields
    position = fields['particle_position']
    count = position.shape[0]
    local = cx.temp(*position.shape)
    ones = cx.temp(count, 1)
    cx.issue('fill', ones, ones, 1.)
    active = cx.temp(count, 1, nl.int32)
    cx.issue('copy', active, fields['particle_valid'])
    if not keep:
        cx.release(fields['particle_valid'])
    scales = []
    for axis in range(3):
        start = origin.cols(axis)
        step = cx.binary('sub', seconds[axis].cols(axis), start)
        inverse = emit_recip(cx, step, seed=lambda ctx, value: ctx.binary('recip_exact', value), steps=0)
        scales.append(inverse)
        cx.release(step)
        coord = local.cols(axis)
        cx.issue('mul_rows', coord, ones, start)
        cx.issue('sub', coord, position.cols(axis), coord)
        lower = cx.binary('ge', coord, 0.)
        cx.issue('mul', active, active, lower)
        cx.release(lower)
        cx.issue('mul_rows', coord, coord, inverse)
        gap = cx.binary('mul_rows', ones, last.cols(axis))
        cx.issue('sub', gap, gap, position.cols(axis))
        inside = cx.binary('ge', gap, 0.)
        cx.issue('mul', active, active, inside)
        cx.release(inside)
        endpoint = cx.binary('le', gap, 0.)
        end = cx.binary('fill', coord, float(dims.grid_shape[axis] - 1))
        cx.issue('copy_if', coord, end, endpoint)
        for tile in (gap, endpoint, end):
            cx.release(tile)
    cx.release(ones)
    for tile in (origin, *seconds, last):
        cx.release(tile)
    for axis in range(3):
        safe = cx.select(active, local.cols(axis), 0.)
        cx.issue('copy', local.cols(axis), safe)
        cx.release(safe)
    fields['particle_valid'] = active
    fields['particle_position'] = local
    elastic._stencil(cx, tuple((size, 0., 1., float(size - 1)) for size in dims.grid_shape))
    cx.release(active)
    cx.release(local)
    if not keep:
        cx.release(position)
    del fields['particle_position']
    for axis, inverse in enumerate(scales):
        for corner in range(8):
            slope = fields['weight_gradient'].cols(3 * corner + axis)
            cx.issue('mul_rows', slope, slope, inverse)
        cx.release(inverse)


def _local(cx, plan):
    """``(rows, 8)``: each stencil node's slot in the padded node tiles, ``NONE`` where the neighbor is not valid.

    The slot is ``128 * (f // P) + f % P + 128 * lead`` for node ``f`` (exact in float32 below 2**24); the brick
    loop subtracts ``128 * rows * b`` to make it a slot of brick ``b``'s window.
    """
    fields = cx.fields
    index, valid = fields['node_index'], fields['neighbor_valid']
    slots = cx.temp(*index.shape)
    cx.issue('copy', slots, index)
    if plan.partitions < _BLOCK:
        within = cx.temp(*index.shape, nl.int32)
        cx.issue('mask_bits', within, index, plan.partitions - 1)
        part = cx.temp(*index.shape)
        cx.issue('copy', part, within)
        cx.release(within)
        cx.issue('sub', slots, slots, part)
        cx.issue('scale', slots, slots, float(_BLOCK // plan.partitions))
        cx.issue('add', slots, slots, part)
        cx.release(part)
    if plan.lead:
        cx.issue('offset', slots, slots, float(_BLOCK * plan.lead))
    local = cx.select(valid, slots, _slots.NONE)
    cx.release(slots)
    return local


def _items(cx, ports):
    """``(rows, 8 * _SCATTERED)``: per stencil node the mass, momentum and slot force a particle adds to it.

    The deposit amounts are those of ``mpm_elastic_step._deposit`` and the forces those of
    ``mpm_stress_scatter``, made by the same instructions; ``piola``, ``tau``, ``material_valid`` and
    ``slot_force`` are copied out on the way, as in today's step.
    """
    fields = cx.fields
    rows = fields['node_index'].shape[0]
    items = cx.temp(rows, 8 * _SCATTERED)
    cx.issue('fill', items, items, 0.)
    for name in ('particle_mass', 'particle_velocity'):
        ports.load(name)
    active = fields['particle_valid']
    mass = cx.select(active, fields['particle_mass'], 0.)
    velocity = [cx.select(active, fields['particle_velocity'].cols(axis), 0.) for axis in range(3)]
    for slot in range(8):
        amount = items.cols(_SCATTERED * slot)
        cx.issue('mul', amount, fields['weight'].cols(slot), mass)
        for axis, speed in enumerate(velocity):
            cx.issue('mul', items.cols(_SCATTERED * slot + 1 + axis), amount, speed)
    for tile in (mass, *velocity):
        cx.release(tile)
    for name in ('particle_mass', 'particle_velocity'):
        ports.drop(name)

    material = ('deformation_gradient', 'lame_lambda', 'shear_modulus')
    for name in (*material, 'reference_volume'):
        ports.load(name)
    for name in ('piola', 'tau', 'material_valid'):
        ports.output(name)
    valid = mpm_stress_scatter._material(cx)
    ports.store('piola', release=True)
    ports.store('material_valid', release=True)
    for name in material:
        ports.drop(name)
    ports.output('slot_force')
    components = mpm_stress_scatter._slot_forces(cx, valid)
    ports.store('tau', release=True)
    forces = fields['slot_force']
    for slot in range(8):
        for axis in range(3):
            cx.issue('copy', items.cols(_SCATTERED * slot + 4 + axis), forces.cols(3 * slot + axis))
    ports.store('slot_force', release=True)
    ports.drop('reference_volume')
    for tile in components:
        cx.release(tile)
    return items


def _stray(cx, index, valid, flag, window):
    """``flag`` (int ``(rows, 1)``) = 1 for a particle with a valid stencil node outside ``[0, 128 * window)``."""
    inside = cx.binary('ge', index, 0.)
    below = cx.binary('lt', index, float(_BLOCK * window))
    cx.issue('mul', inside, inside, below)
    cx.release(below)
    cx.issue('scale', inside, inside, -1.)
    cx.issue('offset', inside, inside, 1.)
    cx.issue('mul', inside, inside, valid)
    total = cx.temp(index.shape[0], 1)
    cx.issue('sum_cols', total, inside)
    cx.release(inside)
    cx.issue('ge', flag, total, .5)
    cx.release(total)


def _to_grid(cx, plan, local, items, abnormal):
    """The particle-to-grid loop. Returns the padded ``(padded_rows, _SCATTERED)`` node sums.

    Per brick: the bucket's stencil slots become window slots (in place in ``local``), strays are flagged in
    ``abnormal``, the bucket's items are cleaned and scattered with ``add=True`` into the window.
    """
    partitions, rows, window, bucket = plan.partitions, plan.rows, plan.window, plan.particle_rows
    sums = cx.temp(plan.padded_rows, _SCATTERED)
    cx.issue('fill', sums, sums, 0.)
    offset = None
    if plan.count > 1:
        offset = cx.temp(1, 1)
        cx.issue('fill', offset, offset, 0.)
    with _bricks(cx, plan.count) as loop:
        index = loop.view(local, bucket, bucket, 'rw')
        values = loop.view(items, bucket, bucket)
        valid = loop.view(cx.fields['neighbor_valid'], bucket, bucket)
        flag = loop.view(abnormal, bucket, bucket, 'w')
        target = loop.view(sums, window, rows, 'rw')
        if offset is not None:
            _subtract(cx, index, offset)
            _stray(cx, index, valid, flag, window)
        clean, bad = _exchange.emit_clean(cx, values)
        for slot in range(8):
            cx.issue('copy', clean.cols(_SCATTERED * slot + _SCATTERED - 1), bad)
        terms = tuple((clean.cols(_SCATTERED * slot, _SCATTERED), index.cols(slot)) for slot in range(8))
        _exchange.emit_scatter(cx, target, terms, add=True, partitions=partitions)
        cx.release(bad)
        cx.release(clean)
        if offset is not None:
            cx.issue('offset', offset, offset, float(_BLOCK * rows))
    if offset is not None:
        cx.release(offset)
    _poison(cx, sums, _SCATTERED - 1, range(_SCATTERED - 1))
    return sums


def _from_grid(cx, plan, local):
    """The grid-to-particle loop. Returns ``(rows, 8 * _GATHERED)``: per stencil node its velocity and flag.

    ``local`` already holds window slots (``_to_grid``). A velocity read from a non-finite node is NaN.
    """
    partitions, rows, window, bucket = plan.partitions, plan.rows, plan.window, plan.particle_rows
    grid = cx.fields['grid_velocity']
    padded = cx.temp(plan.padded_rows, _GATHERED)
    cx.issue('fill', padded, padded, 0.)
    cx.issue('copy', padded.rows(plan.lead, plan.node_rows).cols(0, 3), grid)
    source, bad = _exchange.emit_clean(cx, padded)
    cx.release(padded)
    cx.issue('copy', source.cols(_GATHERED - 1), bad)
    cx.release(bad)
    nodal = cx.temp(local.shape[0], 8 * _GATHERED)
    with _bricks(cx, plan.count) as loop:
        index = loop.view(local, bucket, bucket)
        nodes = loop.view(source, window, rows)
        values = loop.view(nodal, bucket, bucket, 'w')
        for slot in range(8):
            _exchange.emit_gather(cx, values.cols(_GATHERED * slot, _GATHERED), nodes, index.cols(slot),
                                  partitions=partitions)
    cx.release(source)
    for slot in range(8):
        first = _GATHERED * slot
        _poison(cx, nodal, first + _GATHERED - 1, range(first, first + _GATHERED - 1))
    return nodal


def _reaction(cx, reaction, partitions):
    """Turn the per-partition plane reactions into the environment's total, in every partition of it."""
    zero = cx.temp(1, 1)
    cx.issue('fill', zero, zero, 0.)
    for plane in range(reaction.shape[0]):
        row = reaction.rows(plane, 1)
        clean, bad = _exchange.emit_clean(cx, row)
        part = cx.temp(1, 4)
        cx.issue('copy', part.cols(0, 3), clean)
        cx.issue('copy', part.cols(3), bad)
        cx.release(bad)
        cx.release(clean)
        total = cx.temp(1, 4)
        _exchange.emit_scatter(cx, total, ((part, zero),), schedule=((0,),), partitions=partitions)
        _exchange.emit_gather(cx, part, total, zero, schedule=((0,),), partitions=partitions)
        cx.release(total)
        _poison(cx, part, 3, range(3))
        cx.issue('copy', row, part.cols(0, 3))
        cx.release(part)
    cx.release(zero)


def _grid(cx, dims, ports, partitions, mass_floor=0.0):
    """Grid update and plane boundary, as ``mpm_step_entry._grid`` on the wide node tiles."""
    fields = cx.fields
    external = ports.load('external_force')
    force = cx.binary('add', fields['grid_force'], external)
    ports.drop('external_force')
    ports.drop('grid_force')
    free = ports.output('free_velocity')
    cx.fields = dict(fields, mass=fields['grid_mass'], momentum=fields['grid_momentum'], force=force, velocity=free)
    mpm_grid_update.emit(cx, mass_floor)
    cx.fields = fields
    cx.release(force)
    ports.drop('grid_momentum')
    velocity = ports.output('grid_velocity')
    impulse = ports.output('impulse')
    if dims.nplane:
        ports.output('reaction')
        for name in _PLANES:
            ports.load(name)
        momentum = cx.temp(*free.shape)
        for axis in range(3):
            cx.issue('mul', momentum.cols(axis), fields['grid_mass'], free.cols(axis))
        ports.store('free_velocity', release=True)
        position = ports.load('grid_position')
        cx.fields = dict(fields, position=position, mass=fields['grid_mass'], momentum=momentum, velocity=velocity)
        mpm_grid_boundary.emit(cx)
        cx.fields = fields
        cx.release(momentum)
        ports.drop('grid_position')
        for name in _PLANES:
            ports.drop(name)
        _reaction(cx, fields['reaction'], partitions)
        ports.store('reaction', release=True)
    else:
        cx.issue('copy', velocity, free)
        ports.store('free_velocity', release=True)
        cx.issue('fill', impulse, impulse, 0.)
    ports.store('impulse', release=True)
    ports.store('grid_velocity')
    ports.drop('grid_mass')


def _recover(cx, nodal):
    """``mpm_grid_to_particle.emit`` with the node velocities already read into ``nodal``.

    The values are the node velocity where the masked weight is non-zero and 0 elsewhere, as the zero padding
    row of today's gather gives, so the result is the same bits.
    """
    fields = cx.fields
    weight, particles, neighbors = fields['weight'], fields['particle_valid'], fields['neighbor_valid']
    velocity = fields['particle_velocity']
    count, width = weight.shape
    cx.issue('fill', velocity, velocity, 0.)
    effective = cx.select(neighbors, weight, 0.)
    masked = cx.temp(count, width)
    cx.issue('fill', masked, masked, 0.)
    for slot in range(width):
        cx.issue('copy_if', masked.cols(slot), effective.cols(slot), particles)
    cx.release(effective)
    magnitude = cx.binary('mask_bits', masked, 0x7fffffff)
    values = cx.temp(count, width)
    for axis in range(3):
        cx.issue('fill', values, values, 0.)
        for slot in range(width):
            cx.issue('copy_if', values.cols(slot), nodal.cols(_GATHERED * slot + axis), magnitude.cols(slot))
        cx.issue('mul', values, values, masked)
        component = velocity.cols(axis)
        for slot in range(width):
            cx.issue('add', component, component, values.cols(slot))
    for tile in (values, magnitude, masked):
        cx.release(tile)


def _velocity_gradient(cx, gradient, valid, nodal):
    """``mpm_deformation_update._accumulate`` with the node velocities already read into ``nodal``."""
    fields = cx.fields
    weights, particles, neighbors = fields['weight_gradient'], fields['particle_valid'], fields['neighbor_valid']
    count, width = neighbors.shape
    enabled = cx.temp(count, width, nl.int32)
    cx.issue('fill', enabled, enabled, 0)
    for slot in range(width):
        cx.issue('copy_if', enabled.cols(slot), neighbors.cols(slot), particles)
    used = cx.temp(count, width)
    cx.issue('fill', used, used, 0.)
    components = []
    for axis in range(3):
        component = cx.temp(count, width)
        cx.issue('fill', component, component, 0.)
        for slot in range(width):
            cx.issue('copy_if', component.cols(slot), weights.cols(3 * slot + axis), enabled.cols(slot))
        magnitude = cx.binary('mask_bits', component, 0x7fffffff)
        cx.issue('copy_if', used, magnitude, magnitude)
        for slot in range(width):
            cx.issue('copy_if', valid, particles, magnitude.cols(slot))
        cx.release(magnitude)
        components.append(component)
    cx.release(enabled)
    values = cx.temp(count, width)
    for row in range(3):
        cx.issue('fill', values, values, 0.)
        for slot in range(width):
            cx.issue('copy_if', values.cols(slot), nodal.cols(_GATHERED * slot + row), used.cols(slot))
        for col, component in enumerate(components):
            products = cx.binary('mul', values, component)
            target = gradient.cols(3 * row + col)
            for slot in range(width):
                cx.issue('add', target, target, products.cols(slot))
            cx.release(products)
    for tile in (values, used, *components):
        cx.release(tile)


def _deform(cx, nodal):
    """``mpm_deformation_update.emit`` with the node velocities already read into ``nodal``."""
    fields = cx.fields
    previous = fields['deformation_gradient']
    gradient, updated, ratio, valid, flipped = (fields[name] for name in (
        'velocity_gradient', 'deformation_gradient_new', 'volume_ratio', 'valid', 'flipped'))
    cx.issue('fill', gradient, gradient, 0.)
    cx.issue('fill', valid, valid, 0)
    cx.issue('copy', updated, previous)
    _velocity_gradient(cx, gradient, valid, nodal)
    step = fields['dt']
    increment = cx.temp(*gradient.shape)
    for col in range(9):
        target = increment.cols(col)
        cx.issue('mul_rows', target, gradient.cols(col), step)
        if col % 4 == 0:
            cx.issue('offset', target, target, 1.)
    candidate = _math.emit_mat_mat(cx, increment, previous)
    cx.release(increment)
    elapsed = cx.binary('mul_rows', valid, step)
    magnitude = cx.binary('mask_bits', elapsed, 0x7fffffff)
    moving = cx.select(valid, magnitude, 0.)
    cx.release(magnitude)
    cx.release(elapsed)
    for col in range(9):
        cx.issue('copy_if', updated.cols(col), candidate.cols(col), moving)
    cx.release(moving)
    cx.release(candidate)
    area = _math.emit_cross(cx, updated.cols(3, 3), updated.cols(6, 3))
    determinant = _math.emit_dot3(cx, updated.cols(0, 3), area)
    cx.issue('copy', ratio, determinant)
    cx.issue('lt', flipped, ratio, 0.)
    cx.release(determinant)
    cx.release(area)


def emit(cx, model, plan, ports, bricks):
    """Emit one wide step. ``ports`` loads inputs and stores outputs (``mpm_step_entry._Ports`` on the wide row
    tails); ``bricks`` is the model's ``static.Bricks``."""
    fields, dims = cx.fields, plan.dimensions
    partitions = bricks.partitions
    if not dims.nparticle:
        for name in state.CLEAR:
            if name in ports.outputs:
                tile = ports.output(name)
                cx.issue('fill', tile, tile, 0.)
                ports.store(name, release=True)
        return
    if bricks.rebucketed:
        _emit_rebucketed(cx, model, plan, ports, bricks)
        return
    for name in ('stress', 'pressure'):
        tile = ports.output(name)
        cx.issue('fill', tile, tile, 0.)
        ports.store(name, release=True)
    fields['dt'] = cx.temp(1, 1)
    fields['gravity'] = cx.temp(1, 3)
    cx.issue('fill', fields['dt'], fields['dt'], float(model.opt.timestep))
    for axis, value in enumerate(model.opt.gravity):
        component = fields['gravity'].cols(axis)
        cx.issue('fill', component, component, float(value))
    corners = _corners(cx, dims, partitions)
    ports.drop('grid_position')
    _stencil(cx, dims, corners)
    for name in _STENCIL:
        ports.store(name)

    local = _local(cx, bricks)
    abnormal = ports.output('abnormal')
    cx.issue('fill', abnormal, abnormal, 0)
    items = _items(cx, ports)
    sums = _to_grid(cx, bricks, local, items, abnormal)
    cx.release(items)
    ports.store('abnormal', release=True)
    nodes = sums.rows(bricks.lead, bricks.node_rows)
    for name, first, width in (('grid_mass', 0, 1), ('grid_momentum', 1, 3), ('grid_force', 4, 3)):
        cx.issue('copy', ports.output(name), nodes.cols(first, width))
    cx.release(sums)
    for name in ('grid_mass', 'grid_momentum', 'grid_force'):
        ports.store(name)

    _grid(cx, dims, ports, partitions, _floor.mass_floor(model))
    nodal = _from_grid(cx, bricks, local)
    cx.release(local)

    recovered = ports.output('particle_velocity_new')
    position = ports.load('particle_position')
    advanced = cx.temp(*position.shape)
    cx.fields = dict(fields, particle_velocity=recovered, position=position,
                     velocity_new=recovered, position_next=advanced)
    _recover(cx, nodal)
    mpm_particle_advection.emit(cx)
    cx.fields = fields
    ports.drop('particle_position')
    fields['particle_position'] = advanced
    ports.store('particle_position', release=True)
    velocity = ports.load('particle_velocity')
    for axis in range(3):
        cx.issue('copy_if', velocity.cols(axis), recovered.cols(axis), fields['particle_valid'])
    ports.store('particle_velocity', release=True)
    ports.store('particle_velocity_new', release=True)

    previous = ports.load('deformation_gradient')
    updated = cx.temp(*previous.shape)
    for name in ('velocity_gradient', 'volume_ratio', 'deformation_valid', 'flipped'):
        ports.output(name)
    cx.fields = dict(fields, deformation_gradient_new=updated, valid=fields['deformation_valid'])
    _deform(cx, nodal)
    cx.fields = fields
    cx.release(nodal)
    cx.release(previous)
    fields['deformation_gradient'] = updated
    for name in ('deformation_gradient', 'velocity_gradient', 'deformation_valid', 'flipped'):
        ports.store(name, release=True)
    ports.drop('weight')
    for name in ('node_index', 'neighbor_valid', 'weight_gradient', 'grid_velocity', 'particle_valid', 'dt', 'gravity'):
        ports.drop(name)
    volume = ports.output('volume')
    reference = ports.load('reference_volume')
    cx.issue('mul', volume, reference, fields['volume_ratio'])
    ports.drop('reference_volume')
    ports.store('volume', release=True)
    ports.store('volume_ratio', release=True)


# Bricks that keep their own bucket order (``static.Bricks.rebucketed``)
#
# The step of a model with ``mpm_rebucket`` and several bricks. Before the transfers it moves the particles that left
# their home brick to empty slots of their new home's bucket (``mpm_spatial_step.reference.rebucket`` models the
# pairing), so every later stage runs on particles in bucket order, and it writes the moved fields back. The
# per-particle working sets of the two transfers (the items and their cleaned copy, the stress, the gathered node
# velocities) live one bucket at a time inside the brick loops, and the per-particle outputs computed there go to
# HBM one bucket at a time (``store_rows``), so only the fields that several stages share stay whole in SBUF.

# The integer fields of ``static.MOVED``; each float field is cleaned on its own before the move gather and flagged
# in its own column.
_INTEGER = ('particle_valid', 'particle_id')
# The moved fields that stay whole in SBUF after the move; the others are written to HBM bucket by bucket.
_KEPT = ('particle_position', 'particle_velocity', 'deformation_gradient', 'particle_mass', 'reference_volume',
         'lame_lambda', 'shear_modulus', 'particle_valid')


def _moved_columns(widths):
    """``{name: (first, width, flag)}`` of the move stack: the moved fields side by side in ``static.MOVED`` order,
    then one flag column per float field (``flag`` None for an integer field); and the stack width."""
    columns, first = {}, 0
    for name in static.MOVED:
        columns[name] = [first, widths[name], None]
        first += widths[name]
    width = first
    for name in static.MOVED:
        if name not in _INTEGER:
            columns[name][2] = first
            first += 1
    return {name: tuple(value) for name, value in columns.items()}, width, first


def _row_constant(values):
    """``(128, 1, rows, 1)`` float32: one value per tile row, the same in every partition."""
    values = np.asarray(values, np.float32)
    return np.ascontiguousarray(np.broadcast_to(values[None, None, :, None], (_BLOCK, 1, len(values), 1)))


def _slot_constant(plan, pad):
    """``(128, 1, pad + rows + pad, 1)`` float32: ``k + 1`` for the particle slot ``k`` each entry holds inside its
    environment (``P * row + partition % P``), 0 in the ``pad`` rows before and after the particles."""
    rows = plan.count * plan.particle_rows
    slots = np.zeros((_BLOCK, 1, rows + 2 * pad, 1), np.float32)
    part = np.arange(_BLOCK) % plan.partitions
    slots[:, 0, pad:pad + rows, 0] = plan.partitions * np.arange(rows)[None, :] + part[:, None] + 1
    return slots


def _before(partitions):
    """``(128, 128)`` float32: 1.0 where partition ``p'`` (row) comes before partition ``p`` (column) in the same
    environment of ``partitions`` partitions; with it ``nc_matmul`` counts the flags before each partition."""
    lane = np.arange(_BLOCK)
    same = (lane[:, None] // partitions) == (lane[None, :] // partitions)
    return (same & (lane[:, None] < lane[None, :])).astype(np.float32)


def _constant(cx, tile, values):
    """Load the host array ``values`` (the tile's own shape) into ``tile``: one DMA."""
    cx.ops.append(('wide_const', tile.ref(), None, values))
    cx.instructions['DMA'] += 1


def _rank(cx, flag, partitions):
    """New ``(rows, 1)`` tile: per entry the number of set flags before it in slot order inside its environment.

    ``flag`` is a float32 ``(rows, 1)`` tile of 0.0 / 1.0 (borrowed); slot order is row by row, and inside one row
    the environment's partitions in order. Two DMAs load the 0/1 matrices :func:`_before` and
    ``exchange_ops.kernel.block_mask``; per chunk of at most 512 rows two ``nc_matmul`` (the flags before each
    partition in its row, and each row's total over the environment) and two PSUM copies; then two Vector adds per
    row carry the totals of the rows before. Every value is a whole number below 2**24, so the sums are exact.
    """
    rows = flag.shape[0]
    out = cx.temp(rows, 1)
    before = cx.temp(1, _BLOCK)
    mask = cx.temp(1, _BLOCK)
    totals = cx.temp(1, min(rows, _exchange.PSUM_BANK_FLOATS))
    carry = cx.temp(1, 1)
    cx.ops.append(('wide_rank', out.ref(), (flag.ref(), before.slot, mask.slot, totals.slot, carry.slot), partitions))
    chunks = -(-rows // _exchange.PSUM_BANK_FLOATS)
    cx.instructions['DMA'] += 2
    cx.instructions['Tensor'] += 2 * chunks
    cx.instructions['Vector'] += 1 + 2 * chunks + 2 * rows
    for tile in (carry, totals, mask, before):
        cx.release(tile)
    return out


def _exchange_slots(cx, values, partitions):
    """New ``(rows, 1)`` tile: the exchange slot ``128 * (k // P) + k % P`` of each environment-local particle
    index ``k`` in the float32 tile ``values`` (borrowed); exact below 2**24."""
    slots = cx.temp(*values.shape)
    cx.issue('copy', slots, values)
    if partitions < _BLOCK:
        whole = cx.temp(*values.shape, nl.int32)
        cx.issue('copy', whole, values)
        within = cx.temp(*values.shape, nl.int32)
        cx.issue('mask_bits', within, whole, partitions - 1)
        cx.release(whole)
        part = cx.temp(*values.shape)
        cx.issue('copy', part, within)
        cx.release(within)
        cx.issue('sub', slots, slots, part)
        cx.issue('scale', slots, slots, float(_BLOCK // partitions))
        cx.issue('add', slots, slots, part)
        cx.release(part)
    return slots


def _rank_index(cx, rank, flag, partitions):
    """New ``(rows, 1)`` index tile: the exchange slot of ``rank`` where ``flag`` is set, ``NONE`` elsewhere."""
    slots = _exchange_slots(cx, rank, partitions)
    index = cx.select(flag, slots, _slots.NONE)
    cx.release(slots)
    return index


def _store_rows(cx, ports, name, tile, step):
    """Inside a brick loop: copy ``tile`` (one bucket's rows of output ``name``) to rows ``brick * step`` on of the
    output in HBM. The output counts as stored."""
    shape = (_BLOCK, 1, tile.shape[0], *ports.layout[name][0][1:])
    cx.ops.append(('store_rows', tile.slot, shape, (ports.outputs[name], step)))
    cx.instructions['DMA'] += 1
    ports.stored.add(name)


def _base(cx, dims, corners, position, valid):
    """``(base, kept)``: the base node (float32) and the active flag (int32) of every particle, the values the
    stencil of ``_stencil`` computes for the same position, by the same instructions; nothing is consumed."""
    origin, seconds, last = corners
    count = position.shape[0]
    local = cx.temp(count, 3)
    ones = cx.temp(count, 1)
    cx.issue('fill', ones, ones, 1.)
    active = cx.temp(count, 1, nl.int32)
    cx.issue('copy', active, valid)
    for axis in range(3):
        start = origin.cols(axis)
        step = cx.binary('sub', seconds[axis].cols(axis), start)
        inverse = emit_recip(cx, step, seed=lambda ctx, value: ctx.binary('recip_exact', value), steps=0)
        cx.release(step)
        coord = local.cols(axis)
        cx.issue('mul_rows', coord, ones, start)
        cx.issue('sub', coord, position.cols(axis), coord)
        lower = cx.binary('ge', coord, 0.)
        cx.issue('mul', active, active, lower)
        cx.release(lower)
        cx.issue('mul_rows', coord, coord, inverse)
        cx.release(inverse)
        gap = cx.binary('mul_rows', ones, last.cols(axis))
        cx.issue('sub', gap, gap, position.cols(axis))
        inside = cx.binary('ge', gap, 0.)
        cx.issue('mul', active, active, inside)
        cx.release(inside)
        endpoint = cx.binary('le', gap, 0.)
        end = cx.binary('fill', coord, float(dims.grid_shape[axis] - 1))
        cx.issue('copy_if', coord, end, endpoint)
        for tile in (gap, endpoint, end):
            cx.release(tile)
    cx.release(ones)
    for axis in range(3):
        safe = cx.select(active, local.cols(axis), 0.)
        cx.issue('copy', local.cols(axis), safe)
        cx.release(safe)
    kept = cx.temp(count, 1, nl.int32)
    cx.issue('copy', kept, active)
    cx.release(active)
    for axis, size in enumerate(dims.grid_shape):
        for op, bound in (('ge', 0.), ('le', float(size - 1))):
            inside = cx.binary(op, local.cols(axis), bound)
            cx.issue('mul', kept, kept, inside)
            cx.release(inside)
    base = cx.binary('fill', kept, 0.)
    for axis, size in enumerate(dims.grid_shape):
        fraction = cx.select(kept, local.cols(axis), 0.)
        cell = cx.binary('fill', fraction, 0.)
        for split in range(1, size - 1):
            crossed = cx.binary('ge', fraction, float(split))
            cx.issue('add', cell, cell, crossed)
            cx.release(crossed)
        cx.issue('scale', base, base, float(size))
        cx.issue('add', base, base, cell)
        cx.release(cell)
        cx.release(fraction)
    cx.release(local)
    return base, kept


def _homes(cx, dims, plan, corners, position, valid):
    """New ``(rows, 1)`` tile: the home brick of each particle the step moves, -1 for every other particle.

    The step moves an active particle whose home brick (the brick starts at or below its base node, counted) is
    not its bucket's but lies at most ``plan.band`` bricks from it (``mpm_spatial_step.reference.rebucket``). The
    bucket of each row is a per-row constant.
    """
    base, kept = _base(cx, dims, corners, position, valid)
    rows, home_nodes = plan.particle_rows, plan.rows * plan.partitions
    count = position.shape[0]
    home = cx.binary('fill', base, 0.)
    for brick in range(1, plan.count):
        crossed = cx.binary('ge', base, float(brick * home_nodes))
        cx.issue('add', home, home, crossed)
        cx.release(crossed)
    cx.release(base)
    bucket = cx.temp(count, 1)
    _constant(cx, bucket, _row_constant(np.repeat(np.arange(plan.count), rows)))
    gap = cx.binary('sub', home, bucket)
    cx.release(bucket)
    mover = cx.temp(count, 1)
    cx.issue('copy', mover, kept)
    cx.release(kept)
    for op, bound in (('ge', -plan.band - .5), ('le', plan.band + .5)):
        near = cx.binary(op, gap, bound)
        cx.issue('mul', mover, mover, near)
        cx.release(near)
    away = cx.binary('mask_bits', gap, 0x7fffffff)
    cx.release(gap)
    cx.issue('ge', away, away, .5)
    cx.issue('mul', mover, mover, away)
    cx.release(away)
    flag = cx.binary('ge', mover, .5)
    cx.release(mover)
    target = cx.select(flag, home, -1.)
    cx.release(flag)
    cx.release(home)
    return target


def _pairs(cx, plan, target, valid):
    """New ``(rows, 1)`` tile: ``k + 1`` for the slot ``k`` whose particle each slot takes, 0 where it keeps its own.

    One runtime loop over the bricks: brick ``h`` ranks the movers homed in it over the ``band_rows`` rows of the
    buckets around its own and the empty slots of its own bucket, each in slot order; it scatters the slots of both
    into rank order (one table each), and each mover reads the empty slot of its rank and each empty slot the mover
    of its rank: every pair swaps. Movers beyond the empty slots read nothing and stay.
    """
    partitions, rows, band = plan.partitions, plan.particle_rows, plan.band_rows
    count = target.shape[0]
    pad = plan.band * rows
    padded = plan.padded_particle_rows
    empty = cx.temp(count, 1)
    cx.issue('copy', empty, valid)
    cx.issue('le', empty, empty, .5)
    homes = cx.temp(padded, 1)
    cx.issue('fill', homes, homes, -1.)
    cx.issue('copy', homes.rows(pad, count), target)
    numbers = cx.temp(padded, 1)
    _constant(cx, numbers, _slot_constant(plan, pad))
    taken = cx.temp(padded, 1)
    cx.issue('fill', taken, taken, 0.)
    given = cx.temp(count, 1)
    brick = cx.temp(1, 1)
    cx.issue('fill', brick, brick, 0.)
    with _bricks(cx, plan.count) as loop:
        near_homes = loop.view(homes, band, rows)
        near_numbers = loop.view(numbers, band, rows)
        near_taken = loop.view(taken, band, rows, 'rw')
        own_empty = loop.view(empty, rows, rows)
        own_given = loop.view(given, rows, rows, 'w')
        gap = cx.temp(band, 1)
        cx.issue('copy', gap, near_homes)
        _subtract(cx, gap, brick)
        mover = cx.binary('ge', gap, -.5)
        below = cx.binary('le', gap, .5)
        cx.issue('mul', mover, mover, below)
        cx.release(below)
        cx.release(gap)
        rank = _rank(cx, mover, partitions)
        movers = _rank_index(cx, rank, mover, partitions)
        cx.release(rank)
        rank = _rank(cx, own_empty, partitions)
        empties = _rank_index(cx, rank, own_empty, partitions)
        cx.release(rank)
        # No emit_clean on the four exchanges below, at any P: their sources are slot numbers, finite by
        # construction. ``near_numbers`` is the host constant of _slot_constant (whole numbers below 2**24),
        # ``free`` and ``coming`` are 0/1 matmuls of it, and the indices come from 0/1 compare flags (a NaN
        # home compares false, so it is never a mover). No source can hold NaN or infinity, so no environment
        # sharing a block can poison another; a clean would only add instructions.
        free = cx.temp(rows, 1)
        _exchange.emit_scatter(cx, free, ((near_numbers.rows(pad, rows), empties),), partitions=partitions)
        coming = cx.temp(rows, 1)
        _exchange.emit_scatter(cx, coming, ((near_numbers, movers),), partitions=partitions)
        partner = cx.temp(band, 1)
        _exchange.emit_gather(cx, partner, free, movers, partitions=partitions)
        cx.issue('copy_if', near_taken, partner, mover)
        _exchange.emit_gather(cx, own_given, coming, empties, partitions=partitions)
        for tile in (partner, coming, free, empties, movers, mover):
            cx.release(tile)
        cx.issue('offset', brick, brick, 1.)
    for tile in (brick, numbers, homes, empty):
        cx.release(tile)
    source = cx.temp(count, 1)
    cx.issue('copy', source, given)
    keep = cx.binary('le', given, .5)
    cx.issue('copy_if', source, taken.rows(pad, count), keep)
    for tile in (keep, given, taken):
        cx.release(tile)
    return source


def _move(cx, plan, ports, source):
    """Move the particles: the fields of ``static.MOVED`` in the new slot order, by one gather per bucket.

    Every moved input is loaded (``particle_position`` and ``particle_valid`` are already) and copied into one
    padded stack, ``band`` empty buckets before and after. Per brick the stack rows of the buckets around its own
    are cleaned field by field (each float field with its own flag column) and gathered into its bucket's rows at
    the slots ``source`` names; a slot that keeps its particle keeps its bits. The fields of ``_KEPT`` come out as
    whole tiles in ``cx.fields``; the others are written to HBM bucket by bucket.
    """
    fields, partitions, rows, band = cx.fields, plan.partitions, plan.particle_rows, plan.band_rows
    count = source.shape[0]
    pad = plan.band * rows
    widths = {name: prod(ports.layout[name][0][1:]) for name in static.MOVED}
    columns, width, stacked = _moved_columns(widths)
    stack = cx.temp(plan.padded_particle_rows, width)
    cx.issue('fill', stack, stack, 0.)
    for name in static.MOVED:
        first, size, _ = columns[name]
        tile = fields[name] if name in ('particle_position', 'particle_valid') else ports.load(name)
        cx.issue('copy', stack.rows(pad, count).cols(first, size), tile)
        ports.drop(name)
    moved = cx.binary('ge', source, .5)
    index = cx.binary('offset', source, -1.)
    local = _exchange_slots(cx, index, partitions)
    cx.release(index)
    cx.issue('offset', local, local, float(_BLOCK * pad))
    index = cx.select(moved, local, _slots.NONE)
    cx.release(local)
    for name in _KEPT:
        ports.output(name)
    offset = cx.temp(1, 1)
    cx.issue('fill', offset, offset, 0.)
    with _bricks(cx, plan.count) as loop:
        near = loop.view(stack, band, rows)
        slot = loop.view(index, rows, rows)
        flag = loop.view(moved, rows, rows)
        out = {name: loop.view(fields[name], rows, rows, 'w') for name in _KEPT}
        _subtract(cx, slot, offset)
        clean = cx.temp(band, stacked)
        for name in static.MOVED:
            first, size, column = columns[name]
            if column is None:
                cx.issue('copy', clean.cols(first, size), near.cols(first, size))
                continue
            values, bad = _exchange.emit_clean(cx, near.cols(first, size))
            cx.issue('copy', clean.cols(first, size), values)
            cx.issue('copy', clean.cols(column), bad)
            cx.release(bad)
            cx.release(values)
        got = cx.temp(rows, stacked)
        _exchange.emit_gather(cx, got, clean, slot, partitions=partitions)
        cx.release(clean)
        own = near.rows(pad, rows)
        for name in static.MOVED:
            first, size, column = columns[name]
            if column is not None:
                _poison(cx, got, column, range(first, first + size))
            if name in _INTEGER or name not in _KEPT:
                value = cx.temp(rows, size)
            else:
                value = out[name]
            cx.issue('copy', value, own.cols(first, size))
            for col in range(size):
                cx.issue('copy_if', value.cols(col), got.cols(first + col), flag)
            if name in _KEPT and name in _INTEGER:
                cx.issue('copy', out[name], value)
            if name not in _KEPT:
                written = value
                if name in _INTEGER:
                    written = cx.temp(rows, size, nl.int32)
                    cx.issue('copy', written, value)
                _store_rows(cx, ports, name, written, rows)
                if written is not value:
                    cx.release(written)
            if name in _INTEGER or name not in _KEPT:
                cx.release(value)
        cx.release(got)
        cx.issue('offset', offset, offset, float(_BLOCK * rows))
    for tile in (offset, index, moved, stack):
        cx.release(tile)


def _bucket_items(cx, ports, views, index, valid):
    """One bucket's ``(rows, 8 * _SCATTERED)`` items, as ``_items`` makes them for every particle, from the bucket's
    ``views``; ``piola``, ``material_valid``, ``tau`` and ``slot_force`` go to HBM for the bucket's rows."""
    fields = cx.fields
    rows = index.shape[0]
    items = cx.temp(rows, 8 * _SCATTERED)
    cx.issue('fill', items, items, 0.)
    active = views['particle_valid']
    mass = cx.select(active, views['particle_mass'], 0.)
    velocity = [cx.select(active, views['particle_velocity'].cols(axis), 0.) for axis in range(3)]
    for slot in range(8):
        amount = items.cols(_SCATTERED * slot)
        cx.issue('mul', amount, views['weight'].cols(slot), mass)
        for axis, speed in enumerate(velocity):
            cx.issue('mul', items.cols(_SCATTERED * slot + 1 + axis), amount, speed)
    for tile in (mass, *velocity):
        cx.release(tile)
    out = {'piola': cx.temp(rows, 9), 'tau': cx.temp(rows, 9), 'material_valid': cx.temp(rows, 1, nl.int32)}
    cx.fields = dict(fields, node_index=index, neighbor_valid=valid, **views, **out)
    material = mpm_stress_scatter._material(cx)
    _store_rows(cx, ports, 'piola', out['piola'], rows)
    cx.release(out['piola'])
    _store_rows(cx, ports, 'material_valid', out['material_valid'], rows)
    cx.release(out['material_valid'])
    forces = cx.fields['slot_force'] = cx.temp(rows, 24)
    components = mpm_stress_scatter._slot_forces(cx, material)
    _store_rows(cx, ports, 'tau', out['tau'], rows)
    cx.release(out['tau'])
    for slot in range(8):
        for axis in range(3):
            cx.issue('copy', items.cols(_SCATTERED * slot + 4 + axis), forces.cols(3 * slot + axis))
    _store_rows(cx, ports, 'slot_force', forces, rows)
    cx.release(forces)
    for tile in components:
        cx.release(tile)
    cx.fields = fields
    return items


# The whole per-particle tiles the brick loops read, by the name of the field they hold.
_TO_GRID = ('particle_valid', 'weight', 'weight_gradient', 'particle_mass', 'particle_velocity',
            'deformation_gradient', 'lame_lambda', 'shear_modulus', 'reference_volume')
_FROM_GRID = ('particle_valid', 'weight', 'neighbor_valid', 'weight_gradient', 'reference_volume')
_UPDATED = ('particle_position', 'particle_velocity', 'deformation_gradient')


def _bucket_to_grid(cx, plan, ports, local, abnormal):
    """The particle-to-grid loop with each bucket's items made in the loop. Returns the padded node sums.

    As ``_to_grid``, but the items (and the stress they hold) are made per bucket from views of the whole tiles,
    and the stress outputs leave per bucket.
    """
    fields, partitions, rows, window, bucket = cx.fields, plan.partitions, plan.rows, plan.window, plan.particle_rows
    sums = cx.temp(plan.padded_rows, _SCATTERED)
    cx.issue('fill', sums, sums, 0.)
    offset = cx.temp(1, 1)
    cx.issue('fill', offset, offset, 0.)
    with _bricks(cx, plan.count) as loop:
        index = loop.view(local, bucket, bucket, 'rw')
        valid = loop.view(fields['neighbor_valid'], bucket, bucket)
        flag = loop.view(abnormal, bucket, bucket, 'w')
        target = loop.view(sums, window, rows, 'rw')
        views = {name: loop.view(fields[name], bucket, bucket) for name in _TO_GRID}
        _subtract(cx, index, offset)
        _stray(cx, index, valid, flag, window)
        items = _bucket_items(cx, ports, views, index, valid)
        clean, bad = _exchange.emit_clean(cx, items)
        cx.release(items)
        for slot in range(8):
            cx.issue('copy', clean.cols(_SCATTERED * slot + _SCATTERED - 1), bad)
        terms = tuple((clean.cols(_SCATTERED * slot, _SCATTERED), index.cols(slot)) for slot in range(8))
        _exchange.emit_scatter(cx, target, terms, add=True, partitions=partitions)
        cx.release(bad)
        cx.release(clean)
        cx.issue('offset', offset, offset, float(_BLOCK * rows))
    cx.release(offset)
    _poison(cx, sums, _SCATTERED - 1, range(_SCATTERED - 1))
    return sums


def _bucket_from_grid(cx, plan, ports, local):
    """The grid-to-particle loop with the particle update in the loop.

    Per bucket: the stencil nodes' velocities are gathered (``_from_grid``), then the velocity is recovered, the
    position advanced and the deformation gradient updated in the whole tiles of ``_UPDATED``; the step's other
    per-particle outputs leave per bucket.
    """
    fields, partitions, rows, window, bucket = cx.fields, plan.partitions, plan.rows, plan.window, plan.particle_rows
    grid = fields['grid_velocity']
    padded = cx.temp(plan.padded_rows, _GATHERED)
    cx.issue('fill', padded, padded, 0.)
    cx.issue('copy', padded.rows(plan.lead, plan.node_rows).cols(0, 3), grid)
    source, bad = _exchange.emit_clean(cx, padded)
    cx.release(padded)
    cx.issue('copy', source.cols(_GATHERED - 1), bad)
    cx.release(bad)
    with _bricks(cx, plan.count) as loop:
        index = loop.view(local, bucket, bucket)
        nodes = loop.view(source, window, rows)
        views = {name: loop.view(fields[name], bucket, bucket) for name in _FROM_GRID}
        updated = {name: loop.view(fields[name], bucket, bucket, 'rw') for name in _UPDATED}
        nodal = cx.temp(bucket, 8 * _GATHERED)
        for slot in range(8):
            _exchange.emit_gather(cx, nodal.cols(_GATHERED * slot, _GATHERED), nodes, index.cols(slot),
                                  partitions=partitions)
        for slot in range(8):
            first = _GATHERED * slot
            _poison(cx, nodal, first + _GATHERED - 1, range(first, first + _GATHERED - 1))
        saved = cx.fields
        recovered = cx.temp(bucket, 3)
        cx.fields = dict(saved, **views, particle_velocity=recovered)
        _recover(cx, nodal)
        advanced = cx.temp(bucket, 3)
        cx.fields = dict(saved, particle_valid=views['particle_valid'], position=updated['particle_position'],
                         velocity_new=recovered, position_next=advanced)
        mpm_particle_advection.emit(cx)
        cx.issue('copy', updated['particle_position'], advanced)
        cx.release(advanced)
        for axis in range(3):
            cx.issue('copy_if', updated['particle_velocity'].cols(axis), recovered.cols(axis),
                     views['particle_valid'])
        _store_rows(cx, ports, 'particle_velocity_new', recovered, bucket)
        cx.release(recovered)
        out = {'deformation_gradient_new': cx.temp(bucket, 9), 'velocity_gradient': cx.temp(bucket, 9),
               'volume_ratio': cx.temp(bucket, 1), 'valid': cx.temp(bucket, 1, nl.int32),
               'flipped': cx.temp(bucket, 1, nl.int32)}
        cx.fields = dict(saved, **views, deformation_gradient=updated['deformation_gradient'], **out)
        _deform(cx, nodal)
        cx.fields = saved
        cx.release(nodal)
        cx.issue('copy', updated['deformation_gradient'], out['deformation_gradient_new'])
        cx.release(out['deformation_gradient_new'])
        for name, key in (('velocity_gradient', 'velocity_gradient'), ('deformation_valid', 'valid'),
                          ('flipped', 'flipped')):
            _store_rows(cx, ports, name, out[key], bucket)
            cx.release(out[key])
        volume = cx.binary('mul', views['reference_volume'], out['volume_ratio'])
        _store_rows(cx, ports, 'volume', volume, bucket)
        cx.release(volume)
        _store_rows(cx, ports, 'volume_ratio', out['volume_ratio'], bucket)
        cx.release(out['volume_ratio'])
    cx.release(source)


def _emit_rebucketed(cx, model, plan, ports, bricks):
    """Emit one step of a model whose bricks keep their own bucket order (``bricks.rebucketed``).

    ``ports`` has ``particle_valid``, ``grid_position`` and ``particle_position`` loaded. The stages: the outputs
    the elastic step clears; the lattice nodes; the strays and their homes (``_homes``); the pairing (``_pairs``)
    and the move (``_move``); the stencil of the moved particles; the particle-to-grid loop; the grid update and
    boundary; the grid-to-particle loop; the moved history out.
    """
    fields, dims = cx.fields, plan.dimensions
    partitions = bricks.partitions
    for name in ('stress', 'pressure'):
        tile = ports.output(name)
        cx.issue('fill', tile, tile, 0.)
        ports.store(name, release=True)
    fields['dt'] = cx.temp(1, 1)
    fields['gravity'] = cx.temp(1, 3)
    cx.issue('fill', fields['dt'], fields['dt'], float(model.opt.timestep))
    for axis, value in enumerate(model.opt.gravity):
        component = fields['gravity'].cols(axis)
        cx.issue('fill', component, component, float(value))
    corners = _corners(cx, dims, partitions)
    ports.drop('grid_position')
    target = _homes(cx, dims, bricks, corners, fields['particle_position'], fields['particle_valid'])
    source = _pairs(cx, bricks, target, fields['particle_valid'])
    cx.release(target)
    _move(cx, bricks, ports, source)
    cx.release(source)
    for name in ('particle_mass', 'reference_volume', 'lame_lambda', 'shear_modulus', 'particle_valid'):
        ports.store(name)
    valid, position = fields['particle_valid'], fields['particle_position']
    _stencil(cx, dims, corners, keep=True)
    cx.release(valid)
    fields['particle_position'] = position
    for name in _STENCIL:
        ports.store(name)

    local = _local(cx, bricks)
    abnormal = ports.output('abnormal')
    cx.issue('fill', abnormal, abnormal, 0)
    sums = _bucket_to_grid(cx, bricks, ports, local, abnormal)
    ports.store('abnormal', release=True)
    for name in ('particle_mass', 'lame_lambda', 'shear_modulus'):
        ports.drop(name)
    nodes = sums.rows(bricks.lead, bricks.node_rows)
    for name, first, width in (('grid_mass', 0, 1), ('grid_momentum', 1, 3), ('grid_force', 4, 3)):
        cx.issue('copy', ports.output(name), nodes.cols(first, width))
    cx.release(sums)
    for name in ('grid_mass', 'grid_momentum', 'grid_force'):
        ports.store(name)

    _grid(cx, dims, ports, partitions, _floor.mass_floor(model))
    _bucket_from_grid(cx, bricks, ports, local)
    cx.release(local)
    for name in _UPDATED:
        ports.store(name, release=True)
    for name in ('weight', 'node_index', 'neighbor_valid', 'weight_gradient', 'grid_velocity', 'particle_valid',
                 'reference_volume', 'dt', 'gravity'):
        ports.drop(name)


def _sub_scalar(slots, dest, left, right):
    dst, lhs, value = (_conv._view(slots, ref) for ref in (dest, left, right))
    rows, width = dst.shape[2], dst.shape[3]
    value = value.broadcast(2, rows) if rows > 1 else value
    value = value.broadcast(3, width) if width > 1 else value
    nisa.tensor_tensor(dst=dst, data1=lhs, data2=value, op=nl.subtract, engine=nisa.vector_engine)


def _wide_const(slots, dest, values):
    """Load a host array into a whole tile: one DMA from a shared constant."""
    tile = slots[dest[0]]
    nisa.dma_copy(dst=tile, src=_conv.shared_constant(np.ascontiguousarray(values, np.float32).reshape(tile.shape)))


def _wide_rank(slots, dest, left, partitions):
    """``dest`` = per entry the set flags before it in slot order inside its environment (see ``_rank``)."""
    (slot, first, end, col, _), before, mask, totals, carry = left
    out, start, out_col = dest[0], dest[1], dest[3]
    rows = end - first
    nisa.dma_copy(dst=slots[before][:, 0, 0, :], src=_conv.shared_constant(_before(partitions)))
    nisa.dma_copy(dst=slots[mask][:, 0, 0, :], src=_conv.shared_constant(_exchange.block_mask(partitions)))
    nisa.memset(dst=slots[carry], value=0., engine=nisa.vector_engine)
    for chunk in range(0, rows, _exchange.PSUM_BANK_FLOATS):
        size = min(_exchange.PSUM_BANK_FLOATS, rows - chunk)
        moving = slots[slot][:, 0, first + chunk:first + chunk + size, col]
        within = nl.ndarray((_BLOCK, size), nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=within, stationary=slots[before][:, 0, 0, :], moving=moving, accumulate=False)
        nisa.tensor_copy(dst=slots[out][:, 0, start + chunk:start + chunk + size, out_col], src=within,
                         engine=nisa.vector_engine)
        total = nl.ndarray((_BLOCK, size), nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=total, stationary=slots[mask][:, 0, 0, :], moving=moving, accumulate=False)
        nisa.tensor_copy(dst=slots[totals][:, 0, 0, 0:size], src=total, engine=nisa.vector_engine)
        for row in range(size):
            at = start + chunk + row
            entry = slots[out][:, :, at:at + 1, out_col:out_col + 1]
            nisa.tensor_tensor(dst=entry, data1=entry, data2=slots[carry], op=nl.add, engine=nisa.vector_engine)
            nisa.tensor_tensor(dst=slots[carry], data1=slots[carry], data2=slots[totals][:, :, :, row:row + 1],
                               op=nl.add, engine=nisa.vector_engine)


def _lower_store_rows(slots, slot, shape, target, results, brick):
    """Copy one bucket's rows of a tile to rows ``brick * step`` on of an output in HBM: one DMA."""
    port, step = target
    window = (slice(None), slice(None), nl.ds(brick * step, shape[2])) + (slice(None),) * (len(shape) - 3)
    nisa.dma_copy(dst=results[port][window], src=slots[slot].reshape(shape))


def _brick_loop(slots, operand, sources, results):
    """Run the body once per brick in a runtime loop: copy the rows of each read view into its scratch tile, run
    the body, copy each written scratch tile back to its rows."""
    body, (count, views) = operand

    def iteration(brick):
        for slot, parent, step, rows, mode in views:
            if 'r' in mode:
                nisa.tensor_copy(dst=slots[slot], src=slots[parent][:, :, nl.ds(brick * step, rows), :],
                                 engine=nisa.vector_engine)
        _ordered(slots, body, sources, results, brick)
        for slot, parent, step, rows, mode in views:
            if 'w' in mode:
                nisa.tensor_copy(dst=slots[parent][:, :, nl.ds(brick * step, rows), :], src=slots[slot],
                                 engine=nisa.vector_engine)

    nl.fori_loop(0, count, iteration, unroll=False)


def _ordered(slots, ops, sources, results, brick=None):
    """Run ``ops`` in program order. The trn2 compiler refuses a runtime loop (``brick_loop``) inside
    ``nl.no_reorder()``, so each straight run between loops is its own ordered region and each loop runs between
    them, in order with both by the data it reads and writes (as ``mpm_step_entry.kernel._segments``)."""
    run = []
    for instruction in ops:
        if instruction[0] != 'brick_loop':
            run.append(instruction)
            continue
        if run:
            with nl.no_reorder():
                _execute(slots, tuple(run), sources, results, brick)
            run = []
        _execute(slots, (instruction,), sources, results, brick)
    if run:
        with nl.no_reorder():
            _execute(slots, tuple(run), sources, results, brick)


def _execute(slots, ops, sources, results, brick=None):
    for instruction in ops:
        kind, dest, left, right = instruction
        if kind == 'brick_loop':
            _brick_loop(slots, (left, right), sources, results)
        elif kind == 'sub_scalar':
            _sub_scalar(slots, dest, left, right)
        elif kind == 'store_rows':
            _lower_store_rows(slots, dest, left, right, results, brick)
        elif kind == 'wide_const':
            _wide_const(slots, dest, right)
        elif kind == 'wide_rank':
            _wide_rank(slots, dest, left, right)
        elif kind in _exchange.OPS:
            _exchange.execute_ops(slots, (instruction,))
        else:
            _entry._execute(slots, (instruction,), sources, results)


def _tile(axes):
    """The kernel port tile of a field with ``axes`` (environment first)."""
    return 'wide' if axes[1:2] in (('particle',), ('node',)) else 'replicated'


def build(m, G=1):
    """The wide step for ``m``, whose MPM step spans ``static.partitions(m) > 1`` partitions per environment."""
    if G != 1:
        raise ValueError('the wide MPM step keeps one environment over several partitions; G must be 1')
    bricks = static.of(m)
    if bricks.partitions == 1:
        raise ValueError('the wide MPM step needs more than one partition per environment')
    stored = _layout.partitions(m)
    if stored != bricks.partitions:
        raise ValueError(f'the MPM step spans {bricks.partitions} partitions per environment ({static.PARTITIONS}), '
                         f'but the model stores its wide fields with {stored} ({_layout.PARTITIONS}); apply it '
                         f'with runtime.layout.with_partitions(model, {bricks.partitions})')
    return m.cache((__name__, bricks), lambda: _build(m, bricks))


def _build(model, bricks):
    plan = state.build(model, 1, np.float32)
    dims = plan.dimensions
    if plan.materials is not None:
        raise NotImplementedError('the wide MPM step does not support fiber reinforcement')
    if dims.nparticle and dims.nneighbor != 8:
        raise ValueError('trilinear PIC requires eight neighbors')
    partitions = bricks.partitions
    cx = _Wide(partitions)
    host = {name: (shape[1:], plan.dtypes[name]) for name, shape in plan.shapes.items()}
    tiles = {name: _tile(plan.axes[name]) for name in host}
    rows = {name: (_layout.Placement(partitions, tiles[name]).row_tail(tail) if tail else tail, dtype)
            for name, (tail, dtype) in host.items()}
    reads, writes = plan.binding.reads, plan.binding.writes
    unread = _REBUCKET_UNREAD if bricks.rebucketed else _entry.UNREAD
    inputs = tuple(name for name in reads if prod(host[name][0]) and name not in unread)
    if len(inputs) > _ARGUMENTS:
        raise ValueError(f'the wide MPM step takes at most {_ARGUMENTS} inputs, got {len(inputs)}')
    outputs = tuple(name for name in writes if prod(host[name][0]))
    ports = _entry._Ports(cx, rows, inputs, outputs)
    if bricks.rebucketed:
        ports.unchanged = set()
    early = _REBUCKET_EARLY if bricks.rebucketed else tuple(name for name in inputs if name not in _LATE)
    for name in inputs:
        if name in early and name not in ports.unchanged:
            ports.load(name)
    emit(cx, model, plan, ports, bricks)
    ports.finish()
    bound = cx.peak + _exchange.IDENTITY_BYTES
    if bound > _conv.CAPACITY:
        raise _conv.CapacityError(f'{bound} addressed bytes/partition, the nc_transpose identity included, exceeds '
                                  f'{_conv.CAPACITY}')
    passes = tuple((ports.outputs[name], ports.inputs[name]) for name in _entry.UNCHANGED if name in ports.unchanged)
    cx.instructions['DMA'] += len(passes)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    kinds = {np.dtype(np.float32): nl.float32}
    out_shapes = tuple((_BLOCK, 1, *rows[name][0]) for name in outputs)
    out_types = tuple(kinds.get(np.dtype(rows[name][1]), nl.int32) for name in outputs)
    in_shapes = tuple((_BLOCK, 1, *rows[name][0]) for name in inputs)

    @nki.jit
    def kernel(arg0=None, arg1=None, arg2=None, arg3=None, arg4=None, arg5=None, arg6=None, arg7=None,
               arg8=None, arg9=None, arg10=None, arg11=None, arg12=None, arg13=None, arg14=None, arg15=None,
               arg16=None, arg17=None, arg18=None, arg19=None, arg20=None, arg21=None, arg22=None, arg23=None,
               arg24=None, arg25=None, arg26=None, arg27=None, arg28=None, arg29=None, arg30=None, arg31=None):
        sources = (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11, arg12, arg13,
                   arg14, arg15, arg16, arg17, arg18, arg19, arg20, arg21, arg22, arg23, arg24, arg25,
                   arg26, arg27, arg28, arg29, arg30, arg31)
        results = [nl.ndarray(shape, out_types[port], buffer=nl.shared_hbm) for port, shape in enumerate(out_shapes)]
        for port, source in passes:
            nisa.dma_copy(dst=results[port], src=sources[source])
        slots = [None] * len(shapes)
        _ordered(slots, ops, sources, results)
        return tuple(results)

    dtypes = tuple(np.float32 if host[name][1] == np.float32 else np.int32 for name in inputs)
    port_tiles = {name: tiles[name] for name in inputs + outputs}
    port_fills = {'particle_valid': 0.} if 'particle_valid' in inputs else {}
    result = _BatchKernel(BINDING.segment, reads, writes, 1, cx.instructions, bound, kernel, in_shapes, dtypes,
                          inputs, outputs, partitions=partitions, port_tiles=port_tiles, port_fills=port_fills)
    result.sbuf_estimate = bound
    result.live_peak = cx.peak
    result.layout = host
    result.bricks = bricks
    result.op_kinds = Counter(op[0] for op in ops)
    return result
