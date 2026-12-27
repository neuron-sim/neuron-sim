"""Replay post-deduplication candidate records, not cylinder poses."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import flags
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_compact import kernel as _contact_compact
from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="cylinder_overflow",
    summary="Compact recorded cylinder candidates into resident contacts and count overflow drops.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_cylinder_overflow', ('cand_dist', 'cand_pos', 'cand_frame', 'pair_hit', 'detected'),
                  tuple('contact_' + name for name in _contact_compact._WIDTH) + ('ncon', 'contact_overflow'))


def emit(cx, layout, params, detected):
    """Borrow one bit per candidate in layout order; update resident fields and diagnostics."""
    _contact_compact.emit_compact(cx, layout, params, validity=((range(layout.ncand), detected),))


def build(m, G=1):
    """Standalone replay: start diagnostics at zero to return this invocation's drops."""
    layout = make_contact_layout(m)
    if not layout.ncand:
        raise ValueError('record replay requires a nonempty candidate layout')
    cx = _conv.Context(G)
    sizes = ((layout.ncand, 1), (layout.ncand, 3), (layout.ncand, 9), (layout.npair, 1), (layout.ncand, 1))
    for name, shape in zip(BINDING.reads, sizes, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32 if name in ('pair_hit', 'detected') else nl.float32)
    for field, width in _contact_compact._WIDTH.items():
        if layout.ncon_max:
            name = 'contact_' + field
            cx.fields[name] = cx.temp(layout.ncon_max, width, nl.int32 if name in _contact_compact._INT else nl.float32)
    cx.fields['ncon'] = cx.temp(1, 1, nl.int32)
    for name, width in (('flags', 1), ('overflow_count', flags.counter_count())):
        tile = cx.fields[name] = cx.temp(1, width, nl.int32)
        cx.issue('fill', tile, tile, 0)
    emit(cx, layout, make_contact_params(m), cx.fields['detected'])
    drops = cx.temp(1, 1, nl.int32)
    cx.issue('copy', drops, cx.fields['overflow_count'].cols(flags.counter_index('contact_overflow')))
    cx.fields['contact_overflow'] = drops
    writes = tuple(name for name in BINDING.writes if name in cx.fields)
    ports = tuple(cx.fields[name].slot for name in writes)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(sizes) + len(ports)

    @nki.jit
    def replay(dist, pos, frame, hit, detected):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((dist, pos, frame, hit, detected)):
            nisa.dma_copy(dst=slots[index], src=source)
        _contact_compact.execute_ops(slots, ops)
        result = []
        for port in ports:
            dest = nl.ndarray(shapes[port], dtypes[port], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=dest, src=slots[port])
            result.append(dest)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, writes, G, cx.instructions, cx.peak,
                        replay, shapes[:len(sizes)], (np.float32,) * 3 + (np.int32,) * 2)
