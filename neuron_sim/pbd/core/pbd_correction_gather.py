"""Gather prescribed PBD endpoint corrections in constraint order."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="pbd_correction_gather",
    summary="Per-particle sums and counts of the endpoint corrections of solvable pairs, in constraint order.",
    reference=(),
    kernel=("build", "BINDING", "emit", "emit_count", "emit_row_scale", "pbd_correction_gather"),
    static=(),
    host=(),
    device_entry="pbd_correction_gather",
    status="chip",
    internal=False,
)

BINDING = Binding('pbd_correction_gather', ('invmass', 'first', 'second', 'solvable'), ('total', 'count'))


def emit(cx, model, constants):
    """Inline a static (particle count, endpoints) topology into resident fields."""
    particles, endpoints = model
    fields = cx.fields
    total, count = fields['total'], fields['count']
    cx.issue('fill', total, total, 0.)
    cx.issue('fill', count, count, 0)
    if not len(endpoints):
        return

    owners = [[] for _ in range(particles)]
    for constraint, pair in enumerate(endpoints):
        for particle, name in zip(pair, ('first', 'second'), strict=True):
            if not 0 <= particle < particles:
                raise ValueError('particle index outside topology')
            owners[int(particle)].append((constraint, name))

    zero = cx.binary('fill', fields['invmass'], 0.)
    movable = cx.binary('greater', fields['invmass'], zero)
    cx.release(zero)
    active = cx.temp(1, 1, nl.int32)
    delta = cx.temp(1, 3)
    for particle, sources in enumerate(owners):
        target = total.rows(particle, 1)
        hits = count.rows(particle, 1)
        for constraint, name in sources:
            cx.issue('fill', active, active, 0)
            cx.issue('copy_if', active, fields['solvable'].rows(constraint, 1), movable.rows(particle, 1))
            cx.issue('add', hits, hits, active)
            source = fields[name].rows(constraint, 1)
            cx.issue('fill', delta, delta, 0.)
            for axis in range(3):
                cx.issue('copy_if', delta.cols(axis), source.cols(axis), active)
            cx.issue('add', target, target, delta)
    cx.release(delta)
    cx.release(active)
    cx.release(movable)


def emit_count(cx, count, solved, rows):
    """Add each row's ``solved`` flag (R, 1) float tile to the ``count`` (P, 1) float tile of every node of the row.

    ``rows`` is the static (R, k) node table of the rows, in row order. The count of a node is then the number of
    rows of one synchronous round that move it; :func:`emit_row_scale` turns the counts into row scales.
    """
    for row, nodes in enumerate(rows):
        flag = solved.rows(row, 1)
        for node in nodes:
            hits = count.rows(int(node), 1)
            cx.issue('add', hits, hits, flag)


def emit_row_scale(cx, count, rows):
    """Return the (R, 1) float tile ``1 / max(1, largest count among the row's nodes)`` of the static (R, k) ``rows``.

    A synchronous (Jacobi) round multiplies each row's multiplier change by its scale before it updates the
    multiplier and moves the nodes, so the applied correction and the multiplier stay consistent (XPBD compliance
    keeps its meaning, each row's momentum balances) while the scales at a node sum to at most one (the round
    converges). The NumPy references take ``pbd_row_scale(count[..., rows], dtype)``; the reciprocal is the
    correctly rounded one. ``count`` is left as is.
    """
    rows = np.asarray(rows)
    largest = cx.temp(len(rows), rows.shape[1])
    for column, nodes in enumerate(rows.T):
        for packed, body, length in conv._runs(nodes):
            cx.issue('copy', largest.rows(packed, length).cols(column), count.rows(body, length))
    cx.issue('neg', largest, largest)
    hits = cx.temp(len(rows), 1)
    cx.issue('min_cols', hits, largest)
    cx.release(largest)
    cx.issue('neg', hits, hits)
    none = cx.binary('le', hits, 0.)
    cx.issue('add', hits, hits, none)
    cx.release(none)
    scale = cx.binary('recip_exact', hits)
    cx.release(hits)
    return scale


def build(m, G=1):
    """Build for (nparticle, integer endpoints[C, 2]), independent of environment count."""
    particles, endpoints = m
    if endpoints.ndim != 2 or endpoints.shape[1] != 2 or endpoints.dtype.kind not in 'iu':
        raise ValueError('expected integer endpoints (C, 2)')
    constraints = len(endpoints)
    cx = conv.Context(G)
    reads = BINDING.reads if constraints else BINDING.reads[:1]
    cx.fields['invmass'] = cx.temp(particles, 1)
    if constraints:
        cx.fields['first'] = cx.temp(constraints, 3)
        cx.fields['second'] = cx.temp(constraints, 3)
        cx.fields['solvable'] = cx.temp(constraints, 1, nl.int32)
    cx.fields['total'] = cx.temp(particles, 3)
    cx.fields['count'] = cx.temp(particles, 1, nl.int32)
    emit(cx, m, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    inputs = len(reads)
    cx.instructions['DMA'] += inputs + 2

    @nki.jit
    def gather_kernel(invmass, first=None, second=None, solvable=None):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        args = (invmass, first, second, solvable)
        for index in range(inputs):
            nisa.dma_copy(dst=slots[index], src=args[index])
        conv.execute_ops(slots, ops)
        total = nl.ndarray(shapes[inputs], dtype=nl.float32, buffer=nl.shared_hbm)
        count = nl.ndarray(shapes[inputs + 1], dtype=nl.int32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=total, src=slots[inputs])
        nisa.dma_copy(dst=count, src=slots[inputs + 1])
        return total, count

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       gather_kernel, shapes[:inputs], (np.float32, np.float32, np.float32, np.int32)[:inputs],
                       input_names=reads)


def pbd_correction_gather(endpoints, invmass, first, second, solvable):
    """Simulate the gather on float32 frames, returning particle sums and int32 counts."""
    nenv, particles = invmass.shape
    shape = (nenv, len(endpoints))
    if first.shape != (*shape, 3) or second.shape != first.shape or solvable.shape != shape:
        raise ValueError('expected two (E, C, 3) corrections and (E, C) solvability')
    if solvable.dtype != np.bool_ or any(field.dtype != np.float32 for field in (invmass, first, second)):
        raise TypeError('expected float32 masses and corrections, boolean solvability')
    kernel = build((particles, endpoints))
    if not nenv or not particles:
        return np.empty((nenv, particles, 3), np.float32), np.empty(invmass.shape, np.int32)
    data = SimpleNamespace(nenv=nenv, invmass=invmass, first=first, second=second, solvable=solvable)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    totals, counts = zip(*batches, strict=True)
    return (np.concatenate(totals).reshape(-1, particles, 3)[:nenv],
            np.concatenate(counts).reshape(-1, particles)[:nenv])
