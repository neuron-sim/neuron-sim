"""Streamed elastic PIC step: the wide step of ``mpm_wide_step`` with the particles left in HBM.

``mpm_step_entry.kernel.build`` returns this kernel for a model whose MPM step spans ``P > 1`` partitions per
environment and streams its particles (``static.streamed``); a wide model without the stream setting keeps the wide
kernel, and a model with one partition per environment keeps today's kernel. The ports, their placements and the
stored layout are the wide step's, so the simulator dispatch and the resident program run it unchanged.

What stays in SBUF for the whole step: the grid (the node sums, the grid update and plane boundary, the cleaned node
velocities), the five lattice nodes the stencil reads, ``dt`` and gravity. What does not: every particle field. The
particles are read from HBM and written back a block of rows at a time (``static.Stream``), in two runtime loops
(``nl.fori_loop``, rows addressed with ``nl.ds``):

1. Particle to grid. Per block: load the block's particles, compute the stencil and copy it out, the window slots,
   the deposit amounts and the stress and slot forces of ``mpm_wide_step`` (copied out: ``piola``, ``tau``,
   ``material_valid``, ``slot_force``, the cleared ``stress`` and ``pressure``, ``abnormal``), clean the items and
   scatter-add them into the block's window of the node sums (``emit_scatter``, ``add=True``).
2. The grid, once: the node sums copied out, the grid update and plane boundary of ``mpm_wide_step``.
3. Grid to particle. Per block: load the block's particles again, compute the stencil again (the same instructions
   on the same inputs: the same bits as the first loop copied out), gather the node velocities from the window
   (``emit_gather``), then the velocity recovery, advection, deformation update and volume of ``mpm_wide_step``, and
   copy the block's results out.

The step reads only its inputs from HBM, never its own outputs: the second loop recomputes the stencil instead of
reading back what the first loop wrote, so no HBM write has to be ordered before a read of it.

Double buffering. With ``buffers`` 2 the loops keep two sets of block tiles at two address ranges. Each iteration
loads the particles of both its blocks first, then works on one block and then the other, so the loads of the
second block can run while the first is computed. Both sets add into the same node sums in block order.

Numbers. Every per-particle value is computed by the wide step's emitters on the block's rows, so the stencil, the
material response, the slot forces and the grid-to-particle reads are the wide step's bits. The node sums add one
block after another: with several bricks a block is a bucket and the order is the wide step's, so the results are
the wide step's with the same bricks; with one brick the wide step adds every particle row in one chain, so the two
agree to float32 rounding (``mpm_stream_step.reference`` models the streamed order). Non-finite values are handled as
in the wide step: every exchange source is cleaned and its flag travels beside it.

Program order. The tiles are placed by address, so the ops run in ``nl.no_reorder()`` regions; the trn2 compiler
refuses a runtime loop inside one, so each straight run between the block loops is a region, each iteration (and
each block run outside a loop) is one, and the loops run between them (as ``mpm_wide_step``'s brick loops).

SBUF: the persistent tiles, then ``buffers`` copies of one block's working set above them (``sbuf_estimate``, the
transpose identity of the gathers included). Instructions: ``instructions`` counts every block (the work of a step),
``program_instructions`` what the program holds (the loop body once per tile set, plus the blocks run outside the
loop).

Not supported: fiber reinforcement (``NotImplementedError``) and ``G > 1``.
"""

from collections import Counter, namedtuple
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
from neuron_sim.mpm.core.mpm_grid_update import static as _floor
from neuron_sim.mpm.core.mpm_particle_advection import kernel as mpm_particle_advection
from neuron_sim.mpm.core.mpm_batch_state.kernel import _BatchKernel
from neuron_sim.mpm.core import mpm_step_state as state
from neuron_sim.mpm.core.mpm_wide_step import kernel as _wide
from neuron_sim.mpm.core.mpm_stream_step import static

BINDING = _entry.BINDING
_BLOCK = _slots.BLOCK
_SCATTERED, _GATHERED = _wide._SCATTERED, _wide._GATHERED
# Particle inputs each loop loads at the start of a block, before any work on it.
_TO_GRID = ('particle_valid', 'particle_position', 'particle_mass', 'particle_velocity', 'deformation_gradient',
            'lame_lambda', 'shear_modulus', 'reference_volume')
_FROM_GRID = ('particle_valid', 'particle_position', 'particle_velocity', 'deformation_gradient', 'reference_volume')
# One body of a loop: ``count`` blocks of ``rows`` rows from particle row ``first_row`` (block ``first_block``), run
# on ``sets`` tile sets ``span`` bytes apart; the first ``prefix`` ops of the body are its loads.
_Body = namedtuple('_Body', 'first_row first_block count rows sets prefix span views counter window_step')


class _Streamed(_wide._Wide):
    """The first-fit placement of the wide step, with a floor inside a block loop.

    Inside a loop body every tile goes at or above ``floor``, the end of the tiles live when the body began, so
    the body's tiles form one range that a second set of block tiles can repeat ``span`` bytes higher. Outside a
    body the placement is the wide step's. ``repeat`` counts the instructions of blocks that run a body the program
    already holds (``program_instructions`` = ``instructions`` - ``repeat``).
    """

    def __init__(self, partitions):
        super().__init__(partitions)
        self.inside = False
        self.floor = self.top = 0
        self.repeat = dict.fromkeys(self.instructions, 0)

    def temp(self, rows, width, dtype=nl.float32):
        if not self.inside:
            return super().temp(rows, width, dtype)
        shape = (128, self.G, rows, width)
        size = 4 * self.G * rows * width
        address = self.floor
        for begin, end in sorted(self.occupied.values()):
            if end <= address:
                continue
            if address + size <= begin:
                break
            address = end
        end = address + size
        if end > _conv.CAPACITY:
            raise _conv.CapacityError(f'{end} addressed bytes/partition exceeds {_conv.CAPACITY}')
        key = (address, shape, dtype)
        slot = self.lookup.get(key)
        if slot is None:
            slot = self.lookup[key] = len(self.shapes)
            self.shapes.append(shape)
            self.dtypes.append(dtype)
            self.addresses.append((0, address))
        else:
            self.free.remove(slot)
        self.occupied[slot] = address, end
        self.live += size
        self.peak = max(self.peak, end)
        self.top = max(self.top, end)
        self.ops.append(('acquire', slot, shape, (dtype, (0, address))))
        return _conv.Tile(slot, 0, rows, 0, width)


class _StreamPorts(_entry._Ports):
    """``mpm_step_entry._Ports`` with the particle fields streamed: inside a block a particle field is a tile of the
    block's rows, loaded from and stored to those rows of its HBM port; node and plane fields are whole tiles."""

    def __init__(self, cx, layout, inputs, outputs, particle, hbm):
        super().__init__(cx, layout, inputs, outputs)
        self.particle = frozenset(particle)
        self.hbm = hbm
        self.rows = None
        self.ready, self.block_stored = set(), set()

    def _tile(self, name):
        if name not in self.particle:
            return super()._tile(name)
        if self.rows is None:
            raise ValueError(f'{name}: a particle field is streamed one block at a time, only inside a block')
        dtype = self.layout[name][1]
        return self.cx.temp(self.rows, prod(self.hbm[name][3:]), nl.float32 if dtype == np.float32 else nl.int32)

    def load(self, name):
        """A particle field: the block's rows, or the tile :meth:`prefetch` loaded if it is still live."""
        if name not in self.particle:
            return super().load(name)
        if name in self.ready and name in self.fields:
            self.ready.discard(name)
            return self.fields[name]
        tile = self.fields[name] = self._tile(name)
        self.cx.ops.append(('stream_load', tile.slot, self.hbm[name], (self.inputs[name], self.rows)))
        self.cx.instructions['DMA'] += 1
        self.loaded.add(name)
        return tile

    def prefetch(self, names):
        """Load the block's rows of ``names`` now; a later :meth:`load` of one of them returns that tile."""
        for name in names:
            self.ready.discard(name)
            self.load(name)
            self.ready.add(name)

    def store(self, name, release=False):
        if name not in self.particle:
            return super().store(name, release)
        if name in self.outputs:
            if name in self.block_stored:
                raise ValueError(f'{name}: stored twice in one block')
            self.cx.ops.append(('stream_store', self.fields[name].slot, self.hbm[name],
                                (self.outputs[name], self.rows)))
            self.cx.instructions['DMA'] += 1
            self.block_stored.add(name)
            self.stored.add(name)
        if release:
            self.drop(name)
        return None

    def begin(self, rows):
        self.rows = rows
        self.ready.clear()
        self.block_stored = set()

    def end(self, check=True):
        live = sorted(name for name in self.fields if name in self.particle)
        self.rows = None
        self.ready.clear()
        if check and live:
            raise ValueError(f'a block ended with particle tiles still live: {live}')

    def finish(self):
        missing = [name for name in self.inputs if name in self.particle and name not in self.loaded
                   and name not in self.unchanged]
        missing += [name for name in self.outputs if name in self.particle and name not in self.stored
                    and name not in self.unchanged]
        if missing:
            raise ValueError(f'particle ports no block reads or writes: {missing}')
        super().finish()


class _Loop:
    """One loop over the blocks of a ``static.Stream``: its window tiles and offset counters, then its bodies."""

    def __init__(self, cx, ports, plan):
        self.cx, self.ports, self.plan = cx, ports, plan
        self.views, self.scratch = [], []
        self.counter, self.counters = None, ()

    def window(self, tile, mode):
        """The block's window of the padded node tile ``tile`` (``plan.bricks.padded_rows`` rows).

        With one brick the window is every node row: ``tile`` itself. With several, a scratch tile of
        ``plan.window`` rows, acquired now (before any body) and released by :meth:`close`; each block copies its
        window rows in when ``mode`` has ``'r'`` and back when it has ``'w'``.
        """
        cx, plan = self.cx, self.plan
        shape = cx.shapes[tile.slot]
        if tile.ref()[1:] != (0, shape[2], 0, shape[3]):
            raise ValueError('a window needs a whole tile')
        if mode not in ('r', 'w', 'rw'):
            raise ValueError(f"a window is read ('r'), written ('w') or both ('rw'), got {mode!r}")
        if shape[2] != plan.bricks.padded_rows:
            raise ValueError(f'a window is cut from a padded node tile of {plan.bricks.padded_rows} rows, got '
                             f'{shape[2]}')
        if cx.inside:
            raise ValueError('declare the windows before the loop bodies')
        if not plan.window_step:
            return tile
        scratch = cx.temp(plan.window, shape[3], cx.dtypes[tile.slot])
        self.views.append((scratch.slot, tile.slot, plan.window, mode))
        self.scratch.append(scratch)
        return scratch

    def offset(self):
        """A ``(1, 1)`` tile that holds ``128 * window_step * j`` in block ``j``: the first slot of its window in the
        padded node tiles. None with one brick (every window starts at 0). One tile per set, set at each block."""
        if not self.plan.window_step:
            return None
        if self.counter is None:
            tiles = tuple(self.cx.temp(1, 1) for _ in range(self.plan.sets))
            self.counter, self.counters = tiles[0], tiles
        return self.counter

    @contextmanager
    def body(self, first_row, rows, first_block, count, names):
        """Collect the ops emitted inside into one ``stream_loop`` op that runs them for ``count`` blocks of
        ``rows`` rows from particle row ``first_row``; ``names`` are loaded first (``_StreamPorts.prefetch``).

        Every tile acquired inside must be released inside. The instructions of the body, one Vector copy per
        window and direction and one counter step are counted once per block.
        """
        cx, ports, plan = self.cx, self.ports, self.plan
        outer, before = cx.ops, dict(cx.instructions)
        held = dict(cx.occupied)
        cx.ops = []
        cx.inside = True
        cx.floor = cx.top = max((end for _, end in cx.occupied.values()), default=0)
        ports.begin(rows)
        try:
            ports.prefetch(names)
            prefix = len(cx.ops)
            yield
        except BaseException:
            cx.ops, cx.inside, cx.floor = outer, False, 0
            ports.end(check=False)
            raise
        body, cx.ops = tuple(cx.ops), outer
        cx.inside = False
        ports.end()
        if cx.occupied != held:
            raise ValueError('a block must release every tile it acquires')
        span = cx.top - cx.floor
        sets = max(1, min(plan.sets, count))
        loops, leftover = divmod(count, sets)
        copies = (sets if loops else 0) + leftover
        cx.peak = max(cx.peak, cx.floor + sets * span)
        cx.floor = 0
        for engine, value in before.items():
            grown = cx.instructions[engine] - value
            cx.instructions[engine] += grown * (count - 1)
            cx.repeat[engine] += grown * (count - copies)
        if self.counter is not None:
            # A step after every block of the runtime loop, a set before it, a set before each block outside it.
            steps = loops * sets if loops > 1 else 0
            memsets = (sets if loops else 0) + leftover
            cx.instructions['Vector'] += steps + memsets
            cx.repeat['Vector'] += max(0, steps - sets)
        per_block = sum(len(mode) for *_, mode in self.views)
        cx.instructions['Vector'] += count * per_block
        cx.repeat['Vector'] += (count - copies) * per_block
        counter = None if self.counter is None else (self.counter.slot, tuple(tile.slot for tile in self.counters))
        cx.ops.append(('stream_loop', None, body, _Body(first_row, first_block, count, rows, sets, prefix, span,
                                                        tuple(self.views), counter, plan.window_step)))

    def close(self):
        """Release the window and counter tiles after the last body."""
        for tile in reversed((*self.scratch, *self.counters)):
            self.cx.release(tile)
        self.scratch, self.counters, self.counter = [], (), None


def _bodies(plan):
    """``(first_row, rows, first_block, count)`` of the bodies of one loop: the full blocks, then the tail."""
    out = [(0, plan.rows, 0, plan.blocks)]
    if plan.tail:
        out.append((plan.blocks * plan.rows, plan.tail, plan.blocks, 1))
    return out


def _stencil(cx, dims, corners):
    """``mpm_wide_step._stencil`` on the block, from copies of the lattice nodes (which it releases), so the
    nodes stay for the next block. The copies are exact: the stencil is the wide step's bits."""
    origin, seconds, last = corners
    copies = []
    for tile in (origin, *seconds, last):
        copy = cx.temp(*tile.shape)
        cx.issue('copy', copy, tile)
        copies.append(copy)
    _wide._stencil(cx, dims, (copies[0], tuple(copies[1:4]), copies[4]))


def _to_grid(cx, dims, bricks, ports, corners, target, offset):
    """One block of the particle-to-grid loop: its stencil, stress and items, scatter-added into ``target``, the
    block's window of the node sums."""
    fields = cx.fields
    for name in ('stress', 'pressure'):
        tile = ports.output(name)
        cx.issue('fill', tile, tile, 0.)
        ports.store(name, release=True)
    _stencil(cx, dims, corners)
    for name in _wide._STENCIL:
        ports.store(name)
    local = _wide._local(cx, bricks)
    abnormal = ports.output('abnormal')
    cx.issue('fill', abnormal, abnormal, 0)
    items = _wide._items(cx, ports)
    if offset is not None:
        _wide._subtract(cx, local, offset)
        _wide._stray(cx, local, fields['neighbor_valid'], abnormal, bricks.window)
    ports.store('abnormal', release=True)
    clean, bad = _exchange.emit_clean(cx, items)
    cx.release(items)
    for slot in range(8):
        cx.issue('copy', clean.cols(_SCATTERED * slot + _SCATTERED - 1), bad)
    terms = tuple((clean.cols(_SCATTERED * slot, _SCATTERED), local.cols(slot)) for slot in range(8))
    _exchange.emit_scatter(cx, target, terms, add=True, partitions=bricks.partitions)
    cx.release(bad)
    cx.release(clean)
    cx.release(local)
    for name in (*_wide._STENCIL, 'particle_valid'):
        ports.drop(name)


def _from_grid(cx, dims, bricks, ports, corners, nodes, offset):
    """One block of the grid-to-particle loop: the stencil again, the node velocities gathered from ``nodes`` (the
    block's window of the cleaned node velocities), then the particle update of the wide step, copied out."""
    fields = cx.fields
    _stencil(cx, dims, corners)
    local = _wide._local(cx, bricks)
    if offset is not None:
        _wide._subtract(cx, local, offset)
    nodal = cx.temp(local.shape[0], 8 * _GATHERED)
    for slot in range(8):
        _exchange.emit_gather(cx, nodal.cols(_GATHERED * slot, _GATHERED), nodes, local.cols(slot),
                              partitions=bricks.partitions)
    cx.release(local)
    for slot in range(8):
        first = _GATHERED * slot
        _wide._poison(cx, nodal, first + _GATHERED - 1, range(first, first + _GATHERED - 1))

    recovered = ports.output('particle_velocity_new')
    position = ports.load('particle_position')
    advanced = cx.temp(*position.shape)
    cx.fields = dict(fields, particle_velocity=recovered, position=position,
                     velocity_new=recovered, position_next=advanced)
    _wide._recover(cx, nodal)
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
    _wide._deform(cx, nodal)
    cx.fields = fields
    cx.release(nodal)
    cx.release(previous)
    fields['deformation_gradient'] = updated
    for name in ('deformation_gradient', 'velocity_gradient', 'deformation_valid', 'flipped'):
        ports.store(name, release=True)
    for name in (*_wide._STENCIL, 'particle_valid'):
        ports.drop(name)
    volume = ports.output('volume')
    reference = ports.load('reference_volume')
    cx.issue('mul', volume, reference, fields['volume_ratio'])
    ports.drop('reference_volume')
    ports.store('volume', release=True)
    ports.store('volume_ratio', release=True)


def emit(cx, model, plan, ports, stream):
    """Emit one streamed step. ``ports`` is a ``_StreamPorts``; ``stream`` the model's ``static.Stream``."""
    fields, dims = cx.fields, plan.dimensions
    bricks = stream.bricks
    partitions = bricks.partitions
    if not dims.nparticle:
        raise ValueError('the streamed MPM step needs at least one particle')
    fields['dt'] = cx.temp(1, 1)
    fields['gravity'] = cx.temp(1, 3)
    cx.issue('fill', fields['dt'], fields['dt'], float(model.opt.timestep))
    for axis, value in enumerate(model.opt.gravity):
        component = fields['gravity'].cols(axis)
        cx.issue('fill', component, component, float(value))
    corners = _wide._corners(cx, dims, partitions)
    ports.drop('grid_position')

    # 1. Particle to grid, block by block, into node sums that stay in SBUF.
    sums = cx.temp(bricks.padded_rows, _SCATTERED)
    cx.issue('fill', sums, sums, 0.)
    loop = _Loop(cx, ports, stream)
    target = loop.window(sums, 'rw')
    offset = loop.offset()
    for first_row, rows, first_block, count in _bodies(stream):
        with loop.body(first_row, rows, first_block, count, _TO_GRID):
            _to_grid(cx, dims, bricks, ports, corners, target, offset)
    loop.close()
    _wide._poison(cx, sums, _SCATTERED - 1, range(_SCATTERED - 1))
    nodes = sums.rows(bricks.lead, bricks.node_rows)
    for name, first, width in (('grid_mass', 0, 1), ('grid_momentum', 1, 3), ('grid_force', 4, 3)):
        cx.issue('copy', ports.output(name), nodes.cols(first, width))
    cx.release(sums)
    for name in ('grid_mass', 'grid_momentum', 'grid_force'):
        ports.store(name)

    # 2. The grid, once.
    _wide._grid(cx, dims, ports, partitions, _floor.mass_floor(model))
    padded = cx.temp(bricks.padded_rows, _GATHERED)
    cx.issue('fill', padded, padded, 0.)
    cx.issue('copy', padded.rows(bricks.lead, bricks.node_rows).cols(0, 3), fields['grid_velocity'])
    source, bad = _exchange.emit_clean(cx, padded)
    cx.release(padded)
    cx.issue('copy', source.cols(_GATHERED - 1), bad)
    cx.release(bad)
    ports.drop('grid_velocity')

    # 3. Grid to particle, block by block, from the cleaned node velocities.
    loop = _Loop(cx, ports, stream)
    window = loop.window(source, 'r')
    offset = loop.offset()
    for first_row, rows, first_block, count in _bodies(stream):
        with loop.body(first_row, rows, first_block, count, _FROM_GRID):
            _from_grid(cx, dims, bricks, ports, corners, window, offset)
    loop.close()
    cx.release(source)
    origin, seconds, last = corners
    for tile in (origin, *seconds, last):
        cx.release(tile)
    for name in ('dt', 'gravity'):
        ports.drop(name)


# Lowering


def _rows(start, rows):
    """Rows ``start`` to ``start + rows - 1``: a slice for a number, ``nl.ds`` for a loop-dependent offset."""
    if isinstance(start, (int, np.integer)):
        return slice(int(start), int(start) + rows)
    return nl.ds(start, rows)


def _affine(base, k, stride):
    """``base + k * stride`` for loop counter ``k``; ``base`` outside a runtime loop (``k`` None) or for stride 0."""
    return base if k is None or not stride else base + k * stride


class _Lower:
    """Lower an op stream of the streamed step; ``start`` is the first particle row of the block being lowered and
    ``offset`` the address offset of its tile set."""

    def __init__(self, sources, results):
        self.sources, self.results = sources, results
        self.start = self.offset = 0

    def run(self, slots, ops):
        """Run the step's ops in program order. The trn2 compiler refuses a runtime loop inside
        ``nl.no_reorder()`` ("no_reorder region cannot contain dynamic loops"), so each straight run between the
        ``stream_loop`` ops is its own ordered region and each loop runs between them, in order with both by the
        data it reads and writes (as ``mpm_wide_step.kernel._ordered``); every block of a loop is an ordered region
        of its own (:meth:`loop`)."""
        run = []
        for instruction in ops:
            if instruction[0] != 'stream_loop':
                run.append(instruction)
                continue
            if run:
                with nl.no_reorder():
                    self.straight(slots, run)
                run = []
            _, _, body, plan = instruction
            self.loop(slots, body, plan)
        if run:
            with nl.no_reorder():
                self.straight(slots, run)

    def straight(self, slots, ops):
        """Lower ``ops``, which hold no ``stream_loop``, in the caller's ordered region."""
        for instruction in ops:
            kind, dest, left, right = instruction
            if kind == 'stream_loop':
                raise ValueError('a stream_loop inside a loop body or an ordered region')
            elif kind == 'acquire':
                partition, address = right[1]
                slots[dest] = nl.ndarray(left, right[0], buffer=nl.sbuf, address=(partition, address + self.offset))
            elif kind == 'stream_load':
                port, rows = right
                flat = (*left[:3], prod(left[3:]))
                nisa.dma_copy(dst=slots[dest],
                              src=self.sources[port].reshape(flat)[:, :, _rows(self.start, rows), :])
            elif kind == 'stream_store':
                port, rows = right
                index = (slice(None), slice(None), _rows(self.start, rows)) + (slice(None),) * (len(left) - 3)
                nisa.dma_copy(dst=self.results[port][index], src=slots[dest].reshape((*left[:2], rows, *left[3:])))
            else:
                _wide._execute(slots, (instruction,), self.sources, self.results)

    def loop(self, slots, body, plan):
        """Run ``plan.count`` blocks of ``body``: ``plan.sets`` blocks per iteration of a runtime loop, one per tile
        set, their loads first; then the blocks left over, one at a time on set 0."""
        head, rest = body[:plan.prefix], body[plan.prefix:]
        loops, leftover = divmod(plan.count, plan.sets)
        owns = []
        for index in range(plan.sets):
            own = list(slots)
            if plan.counter is not None:
                own[plan.counter[0]] = slots[plan.counter[1][index]]
            owns.append(own)
        unit = float(_BLOCK * plan.window_step)

        def blocks(members, step):
            # One ordered region per iteration (or per block run outside the loop): no runtime loop inside it.
            with nl.no_reorder():
                for index, start, _ in members:
                    self.offset, self.start = index * plan.span, start
                    self.straight(owns[index], head)
                for index, start, window in members:
                    own = owns[index]
                    self.offset, self.start = index * plan.span, start
                    for scratch, parent, height, mode in plan.views:
                        if 'r' in mode:
                            nisa.tensor_copy(dst=own[scratch], src=own[parent][:, :, _rows(window, height), :],
                                             engine=nisa.vector_engine)
                    self.straight(own, rest)
                    for scratch, parent, height, mode in plan.views:
                        if 'w' in mode:
                            nisa.tensor_copy(dst=own[parent][:, :, _rows(window, height), :], src=own[scratch],
                                             engine=nisa.vector_engine)
                    if step and plan.counter is not None:
                        nisa.tensor_scalar(dst=own[plan.counter[0]], data=own[plan.counter[0]], op0=nl.add,
                                           operand0=step, engine=nisa.vector_engine)
            self.offset, self.start = 0, 0

        def members(k):
            return [(index, _affine(plan.first_row + index * plan.rows, k, plan.sets * plan.rows),
                     _affine((plan.first_block + index) * plan.window_step, k, plan.sets * plan.window_step))
                    for index in range(plan.sets)]

        if loops:
            if plan.counter is not None:
                with nl.no_reorder():
                    for index, own in enumerate(owns):
                        nisa.memset(dst=own[plan.counter[0]], value=unit * (plan.first_block + index),
                                    engine=nisa.vector_engine)
            if loops == 1:
                blocks(members(None), 0.)
            else:
                nl.fori_loop(0, loops, lambda k: blocks(members(k), unit * plan.sets), unroll=False)
        for extra in range(leftover):
            block = loops * plan.sets + extra
            if plan.counter is not None:
                with nl.no_reorder():
                    nisa.memset(dst=owns[0][plan.counter[0]], value=unit * (plan.first_block + block),
                                engine=nisa.vector_engine)
            blocks([(0, plan.first_row + block * plan.rows, (plan.first_block + block) * plan.window_step)], 0.)


def build(m, G=1):
    """The streamed step for ``m``, whose MPM step spans ``P > 1`` partitions and streams (``static.streamed``)."""
    if G != 1:
        raise ValueError('the streamed MPM step keeps one environment over several partitions; G must be 1')
    plan = static.of(m)
    stored = _layout.partitions(m)
    if stored != plan.partitions:
        raise ValueError(f'the MPM step spans {plan.partitions} partitions per environment, but the model stores its '
                         f'wide fields with {stored} ({_layout.PARTITIONS}); apply it with '
                         f'runtime.layout.with_partitions(model, {plan.partitions})')
    return m.cache((__name__, plan), lambda: _build(m, plan))


def _build(model, stream):
    static.check(stream)
    plan = state.build(model, 1, np.float32)
    dims = plan.dimensions
    if plan.materials is not None:
        raise NotImplementedError('the streamed MPM step does not support fiber reinforcement')
    if dims.nparticle and dims.nneighbor != 8:
        raise ValueError('trilinear PIC requires eight neighbors')
    partitions = stream.partitions
    cx = _Streamed(partitions)
    host = {name: (shape[1:], plan.dtypes[name]) for name, shape in plan.shapes.items()}
    tiles = {name: _wide._tile(plan.axes[name]) for name in host}
    rows = {name: (_layout.Placement(partitions, tiles[name]).row_tail(tail) if tail else tail, dtype)
            for name, (tail, dtype) in host.items()}
    reads, writes = plan.binding.reads, plan.binding.writes
    inputs = tuple(name for name in reads if prod(host[name][0]) and name not in _entry.UNREAD)
    if len(inputs) > _wide._ARGUMENTS:
        raise ValueError(f'the streamed MPM step takes at most {_wide._ARGUMENTS} inputs, got {len(inputs)}')
    outputs = tuple(name for name in writes if prod(host[name][0]))
    particle = {name for name in inputs + outputs if plan.axes[name][1:2] == ('particle',)}
    hbm = {name: (_BLOCK, 1, *rows[name][0]) for name in particle}
    ports = _StreamPorts(cx, rows, inputs, outputs, particle, hbm)
    for name in inputs:
        if name not in particle and name not in _wide._LATE and name not in ports.unchanged:
            ports.load(name)
    emit(cx, model, plan, ports, stream)
    ports.finish()
    bound = cx.peak + _exchange.IDENTITY_BYTES
    if bound > _conv.CAPACITY:
        raise _conv.CapacityError(f'{bound} addressed bytes/partition ({stream.sets} sets of block tiles and the '
                                  f'nc_transpose identity included) exceeds {_conv.CAPACITY}')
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
        _Lower(sources, results).run(slots, ops)
        return tuple(results)

    dtypes = tuple(np.float32 if host[name][1] == np.float32 else np.int32 for name in inputs)
    port_tiles = {name: tiles[name] for name in inputs + outputs}
    port_fills = {'particle_valid': 0.} if 'particle_valid' in inputs else {}
    result = _BatchKernel(BINDING.segment, reads, writes, 1, cx.instructions, bound, kernel, in_shapes, dtypes,
                          inputs, outputs, partitions=partitions, port_tiles=port_tiles, port_fills=port_fills)
    result.sbuf_estimate = bound
    result.live_peak = cx.peak
    result.layout = host
    result.bricks = stream.bricks
    result.stream = stream
    result.program_instructions = {engine: count - cx.repeat[engine] for engine, count in cx.instructions.items()}
    result.op_kinds = Counter(op[0] for op in ops)
    result.body_kinds = Counter(item[0] for op in ops if op[0] == 'stream_loop' for item in op[2])
    return result
