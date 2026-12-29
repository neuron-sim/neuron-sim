"""Static contact assembly: resident geometry stages followed by one compaction."""

from collections import Counter
from dataclasses import dataclass
from functools import partial
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim import ops
from neuron_sim.ops import unit_of
from neuron_sim.runtime import flags
from neuron_sim.runtime.launcher import MissingSegment
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.contact.core.contact_compact import kernel as compact
from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.convex_ccd.convex import kernel as _convex
from neuron_sim.contact.core.broadphase import kernel as broadphase
from neuron_sim.contact.core.cone_geometry.static import dispatch
from neuron_sim.contact.core.contact_assemble.static import BINDING
from neuron_sim.contact.core.contact_params import make_contact_params

_POSE = BINDING.reads[:2]
_CAND = BINDING.writes[2:5]
_INT = compact._INT | {'broadphase_geom'}
_RESIDENT_FUSION_LIMIT = 16_384


def _stages(model):
    layout = make_contact_layout(model)
    stages = [broadphase]
    ordinary, cones = dispatch(model)
    for family in layout.families:
        if ordinary is not None and family.name not in ordinary:
            continue
        name = f'narrowphase_{family.name}'
        try:
            stages.append(ops.locate(name, 'kernel'))
        except ops.MissingOperator as error:
            if not error.concerns(name, 'kernel'):
                raise
            pair = tuple(map(int, layout.pair_geom[family.pairs.start]))
            raise MissingSegment(f'Missing {ops.label(name, "kernel")} for geom pair {pair}') from error
    if cones:
        from neuron_sim.contact.convex_ccd.narrowphase_cone import kernel as narrowphase_cone
        stages.append(narrowphase_cone)
    return (*stages, compact)


class _SplitContext(_conv.Context):
    """Retire hot scratch slots to bound quadratic dependency lists in the trn2 allocator dump."""

    def __init__(self, group):
        super().__init__(group)
        self.uses = Counter()

    def release(self, tile):
        super().release(tile)
        self.uses[tile.slot] += 1
        if self.uses[tile.slot] >= 64:
            self.free.remove(tile.slot)


def _emit(cx, model, stages, box_batch=None):
    for stage in stages:
        loads = []
        if stage is broadphase:
            for array in broadphase.coefficients(model):
                tile = cx.temp(*array.shape, nl.int32 if array.dtype.kind == 'i' else nl.float32)
                loads.append((tile, np.broadcast_to(array, cx.shapes[tile.slot]).copy()))
        elif hasattr(stage, 'prepare_constants'):
            constants, loads = stage.prepare_constants(cx, model)
        for tile, value in loads:
            cx.ops.append(('assembly_constant', tile.ref(), value, None))
            cx.instructions['DMA'] += 1
        start = len(cx.ops)
        if stage is broadphase:
            emitted = stage.emit(cx, model, tuple(tile for tile, _ in loads))
        elif stage is compact:
            emitted = compact.emit_compact(cx, make_contact_layout(model), make_contact_params(model))
        elif box_batch is not None and stage.BINDING.segment == 'narrowphase_box_box':
            emitted = stage.emit(cx, model, batch_pairs=box_batch)
        elif loads:
            emitted = stage.emit(cx, model, constants)
        else:
            emitted = stage.emit(cx, model)
        if len(cx.ops) > start:
            lower = getattr(stage, 'execute_ops', emitted if callable(emitted) else _convex.execute_ops)
            cx.ops[start:] = [('assembly_region', lower, tuple(cx.ops[start:]), None)]
        for tile, _ in loads:
            cx.release(tile)


def emit(cx, model):
    """Append assembly to a caller's resident fields; lower with execute_ops."""
    if make_contact_layout(model).ncand:
        _emit(cx, model, _stages(model))


def execute_ops(slots, ops):
    for instruction in ops:
        kind, dest, value, _ = instruction
        if kind == 'assembly_constant':
            if value.ndim == 4:
                nisa.dma_copy(dst=slots[dest[0]], src=_conv.shared_constant(value))
            else:
                nisa.dma_copy(dst=slots[dest[0]][:value.shape[0], 0, 0, :], src=_conv.shared_constant(value))
        elif kind == 'assembly_region':
            dest(slots, value)
        else:
            compact.execute_ops(slots, (instruction,), _convex.execute_ops)


def _part(model, group, stages, reads, writes, box_batch, *, resident=False):
    layout = make_contact_layout(model)
    dims = {'contact_' + key: (layout.ncon_max, width) for key, width in compact._WIDTH.items()}
    dims.update(geom_xpos=(model.ngeom, 3), geom_xmat=(model.ngeom, 9), cand_dist=(layout.ncand, 1),
                cand_pos=(layout.ncand, 3), cand_frame=(layout.ncand, 9), pair_hit=(layout.npair, 1),
                broadphase_geom=(layout.npair, 2), ncon=(1, 1), flags=(1, 1),
                overflow_count=(1, getattr(model, 'noverflow', max(1, flags.counter_count()))))
    cx = _SplitContext(group) if resident and len(stages) == 1 else _conv.Context(group)
    outputs = tuple(name for name in writes if all(dims[name]))
    inputs = tuple(name for name in reads if all(dims[name]))
    for name in dict.fromkeys((*inputs, *outputs)):
        cx.fields[name] = cx.temp(*dims[name], nl.int32 if name in _INT else nl.float32)
    if resident and not stages:
        compact._fill(cx, cx.fields['ncon'], 0)
    if resident and 'cand_dist' in outputs and 'cand_dist' not in inputs:
        for name in _CAND:
            compact._fill(cx, cx.fields[name], CONTACT_INACTIVE_DIST if name == 'cand_dist' else 0.)
    _emit(cx, model, stages, box_batch)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    count = len(inputs)
    result_slots = tuple(cx.fields[name].slot for name in outputs)
    cx.instructions['DMA'] += count + len(outputs)

    @nki.jit
    def kernel(first, second, third=None, fourth=None, fifth=None, sixth=None):
        args = (first, second, third, fourth, fifth, sixth)
        slots = [nl.ndarray(shapes[index], types[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(count):
            nisa.dma_copy(dst=slots[index], src=args[index])
        execute_ops(slots, ops)
        results = []
        for index in result_slots:
            out = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            results.append(out)
        return tuple(results)

    regions = tuple(unit_of(stage) for stage in stages)
    if resident and not stages:
        regions = ('clear_ncon',)
    budget = cx.peak
    if resident:
        budget = sum(16 * ((prod(shape[1:]) + 3) // 4) for shape in shapes)
    return ContactKernel('+'.join(regions), reads, writes, group, cx.instructions, budget, kernel, shapes[:count],
                         tuple(np.int32 if key in _INT else np.float32 for key in inputs), inputs, outputs,
                         regions)


@dataclass
class ContactKernel(_conv.Kernel):
    regions: tuple = ()


def _run(steps, group, data, launch):
    if data.dtype != np.float32:
        raise TypeError('kernel simulation requires float32 Data')
    if not steps or not data.nenv:
        return data
    chunks = {name: [] for name in BINDING.writes}
    batch = 128 * group
    for start in range(0, data.nenv, batch):
        valid = min(batch, data.nenv - start)
        indices = np.arange(start, start + batch)
        indices[valid:] = 0
        physical = {}
        for leaf in steps:
            args = []
            for name, shape, dtype in zip(leaf.input_names, leaf.shapes, leaf.dtypes, strict=True):
                if name not in physical:
                    physical[name] = np.ascontiguousarray(getattr(data, name)[indices], dtype=dtype).reshape(shape)
                args.append(physical[name])
            outputs = launch(leaf, *args)
            physical.update(zip(leaf.output_names, outputs, strict=True))
        for name in chunks:
            host = getattr(data, name)
            if name in physical:
                values = physical[name].reshape(batch, *host.shape[1:])[:valid]
                chunks[name].append(values.astype(host.dtype, copy=False))
    return data.replace(**{name: np.concatenate(parts) for name, parts in chunks.items() if parts})


@dataclass(frozen=True)
class Assembly(_conv.LocalPlan):
    steps: tuple
    G: int
    segment = BINDING.segment
    reads = BINDING.reads
    writes = BINDING.writes

    @property
    def info(self):
        return tuple(step.regions for step in self.steps)

    @property
    def instructions(self):
        counts = Counter()
        for step in self.steps:
            counts.update(step.instructions)
        return dict(counts)

    @property
    def sbuf_peak(self):
        return max((step.sbuf_peak for step in self.steps), default=0)

    def simulate(self, data):
        return self.run(data, _conv.Kernel.simulate_batch)

    def compile(self):
        reports = [step.compile() for step in self.steps]
        if len(reports) == 1:
            return reports[0]
        return {'steps': reports, 'seconds': sum(report['seconds'] for report in reports)}


def _build(model, group, *, resident=False):
    layout = make_contact_layout(model)
    stages = _stages(model)

    def part(stages, reads, writes):
        box_batch = next((family.pairs.stop - family.pairs.start for family in layout.families
                          if family.name == 'box_box' and any(stage.BINDING.segment == 'narrowphase_box_box'
                                                              for stage in stages)), None)
        while True:
            try:
                if resident:
                    return _part(model, group, stages, reads, writes, box_batch, resident=True)
                return _part(model, group, stages, reads, writes, box_batch)
            except _conv.CapacityError:
                if box_batch is None or box_batch == 1:
                    raise
                box_batch = (box_batch + 1) // 2

    def plan(*leaves):
        return Assembly(partial(_run, leaves, group), leaves, group)

    def fused(stages, reads, writes):
        """Bound compiler dependency-graph growth before requesting the allocation dump."""
        leaf = part(stages, reads, writes)
        if resident and len(stages) > 1 and sum(leaf.instructions.values()) > _RESIDENT_FUSION_LIMIT:
            raise _conv.CapacityError('resident fusion exceeds the compilation budget')
        return leaf

    if not layout.ncand:
        if resident:
            return plan(part((), BINDING.reads[2:], BINDING.writes[-3:]))
        return plan()
    if layout.ncand <= compact.BLOCK:
        try:
            return plan(fused(stages, BINDING.reads, BINDING.writes))
        except _conv.CapacityError:
            pass
    try:
        try:
            steps = [fused(stages[:-1], _POSE, BINDING.writes[:5])]
        except _conv.CapacityError:
            steps = [part((broadphase,), _POSE, broadphase.BINDING.writes)]
            for index, stage in enumerate(stages[1:-1]):
                reads = (*_POSE, *_CAND) if index or (not resident and len(stages) > 3) else _POSE
                steps.append(part((stage,), reads, _CAND))
        if layout.ncand > compact.BLOCK:
            leaf = compact.streamed(model, group)
            if resident:
                leaf.sbuf_peak = leaf.sbuf_estimate
            steps.append(ContactKernel(**vars(leaf), regions=('_contact_compact',)))
        else:
            steps.append(part((compact,), compact.BINDING.reads, compact.BINDING.writes))
        return plan(*steps)
    except _conv.CapacityError as error:
        raise _conv.CapacityError(f'G={group}, pairs={layout.npair}, candidates={layout.ncand}, '
                                  f'contacts={layout.ncon_max}: {error}') from error


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m.cast(np.float32), G))


def build_resident(m, G=1):
    from neuron_sim.contact.core import resident_contact_assemble as _resident_contact_assemble

    return _resident_contact_assemble.build(m, G)


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
