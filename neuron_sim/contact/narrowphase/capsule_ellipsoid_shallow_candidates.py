"""One zero-detection-margin shallow branch, not a complete narrowphase segment."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.narrowphase import capsule_ellipsoid_record_store as store
from neuron_sim.contact.narrowphase import capsule_ellipsoid_shallow as shallow
from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.convex_ccd.convex.kernel import execute_ops
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.narrowphase.narrowphase_capsule_ellipsoid.static import BINDING
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="capsule_ellipsoid_shallow_candidates",
    summary="Shallow capsule-ellipsoid branch written into one resident candidate slot.",
    reference=(),
    kernel=("build", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def emit(cx, model, slots):
    """Borrow narrowphase_capsule_ellipsoid's resident fields; slots is the static, one-row pair interval."""
    model = model.cast('float32')
    layout = make_contact_layout(model)
    family = next((item for item in layout.families if item.name == 'capsule_ellipsoid'), None)
    if (family is None or slots.step not in (None, 1) or slots.start is None or slots.stop is None
            or slots.stop != slots.start + 1 or not family.slots.start <= slots.start < family.slots.stop):
        raise ValueError('Expected one capsule–ellipsoid candidate slot')
    params = make_contact_params(model)
    if params.margin[slots.start] + params.gap[slots.start] != 0:
        raise ValueError('Shallow branch requires zero detection margin')
    pair = tuple(map(int, layout.pair_geom[family.pairs.start + slots.start - family.slots.start]))
    inputs, sizes = [], []
    for geom in pair:
        size = cx.temp(1, 3)
        for col, value in enumerate(model.geom_size[geom]):
            cx.issue('fill', size.cols(col), size.cols(col), float(value))
        inputs.extend((cx.fields['geom_xpos'].rows(geom, 1), cx.fields['geom_xmat'].rows(geom, 1), size))
        sizes.append(size)
    record = shallow.emit(cx, *inputs)
    store.emit(cx, model, pair, record)
    for tile in (*sizes, *record):
        cx.release(tile)


def _build(model, slots, group):
    cx = _conv.Context(group)
    rows = make_contact_layout(model).ncand
    for name, shape in zip(BINDING.reads, ((model.ngeom, 3), (model.ngeom, 9), (rows, 1), (rows, 3), (rows, 9)),
                           strict=True):
        cx.fields[name] = cx.temp(*shape)
    emit(cx, model, slots)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    destinations = tuple(cx.fields[name].slot for name in BINDING.writes)

    @nki.jit
    def kernel(xpos, xmat, dist, pos, frame):
        tiles = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, field in enumerate((xpos, xmat, dist, pos, frame)):
            nisa.dma_copy(dst=tiles[index], src=field)
        execute_ops(tiles, ops)
        outputs = []
        for index in destinations:
            output = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=tiles[index])
            outputs.append(output)
        return tuple(outputs)

    count = len(BINDING.reads)
    cx.instructions['DMA'] += count + len(destinations)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                        kernel, shapes[:count])


def build(m, slots, G=1):
    return m.cache((__name__, slots.start, slots.stop, slots.step, G), lambda: _build(m, slots, G))
