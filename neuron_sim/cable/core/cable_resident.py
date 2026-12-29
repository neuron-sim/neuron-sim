"""Resident cable advance with separate control and committed history ports."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.cable.core import cable_step_state as schema
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="cable_resident",
    summary="Resident cable advance with separate control and committed history ports.",
    reference=(),
    kernel=("build", "BINDING", "VARIANTS", "binding", "check_variants", "build_resident", "Frames"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="resident",
)

_FRAME = ('new_ids', 'initial', 'controls', 'supports')
_HISTORY = ('old_ids', 'restored', 'diagnostics', 'masks')
BINDING = Binding('cable_resident', (*_FRAME, 'keys', 'materials', 'dt', *_HISTORY), _HISTORY)


# The kernel builders import the toolchain (nki, the kernel runtime, cable_step_entry) when they run, so the
# frame owner and its row helpers import on every device: Sim.fork and Sim.clone use them without the toolchain.
def _handoff(cables, size):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv

    count = cables * size
    context = _conv.Context(1)
    context.temp(count, 14)
    context.temp(count, 15)
    context.temp(count, 8, nl.int32)
    context.temp(count, 8, nl.int32)
    context.temp(count, 15)
    context.temp(count, 15)
    context.temp(count, 8)
    context.temp(cables, 1)
    masks = context.temp(count, 2, nl.int32)
    context.issue('fill', masks.cols(0), masks.cols(0), 1.)
    context.issue('fill', masks.cols(1), masks.cols(1), 0.)
    shapes, types, ops = tuple(context.shapes), tuple(context.dtypes), tuple(context.ops)
    outputs = (0, 3, masks.slot)

    @nki.jit
    def kernel(controls, diagnostics, old_ids, new_ids, restored, initial):
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((controls, diagnostics, old_ids, new_ids, restored, initial)):
            nisa.dma_copy(dst=slots[index], src=source)
        command, history, old, new, state, target, matches, carry, _ = slots
        nisa.tensor_tensor(dst=matches[:, :, :, :7], data1=old[:, :, :, :7], data2=new[:, :, :, :7],
                           op=nl.equal, engine=nisa.vector_engine)
        nisa.tensor_tensor(dst=matches[:, :, :, 7:8], data1=state[:, :, :, :1], data2=target[:, :, :, :1],
                           op=nl.equal, engine=nisa.vector_engine)
        for cable in range(cables):
            start, end = cable * size, (cable + 1) * size
            same = carry[:, :, cable:cable + 1, :]
            nisa.tensor_reduce(dst=same, data=matches[:, :, start:end, :], axis=(2, 3), op=nl.min,
                               engine=nisa.vector_engine)
            nisa.tensor_copy_predicated(dst=command[:, :, start:end, 10:11], src=history[:, :, start:end, 9:10],
                                        predicate=same.view(nl.uint32).broadcast(2, size))
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    reads = ('controls', 'diagnostics', 'old_ids', 'new_ids', 'restored', 'initial')
    context.instructions['Vector'] += 2 + 2 * cables
    context.instructions['DMA'] = len(reads) + len(outputs)
    return _conv.Kernel('cable_handoff', reads, ('controls', 'old_ids', 'masks'), 1, context.instructions,
                        context.slot_bytes, kernel, shapes[:6], (np.float32,) * 2 + (np.int32,) * 2 + (np.float32,) * 2)


# Variant hooks the resident program takes: ``transport`` (``Options(transport='material')``), whose insert reads
# the transported mass and momentum of the bound grid (``cable_transported``, written by the host bind) in the grid
# restore and writes nothing.
VARIANTS = frozenset({'transport'})


def binding(variants=None):
    """The ports of the resident program of ``variants``: :data:`BINDING`, and the added fields the selected
    insert reads (``cable_step_entry.binding``)."""
    from neuron_sim.cable.core import cable_step_entry as entry

    extra = entry.binding(variants).reads[len(entry.BINDING.reads):]
    return BINDING if not extra else Binding(BINDING.segment, BINDING.reads + extra, BINDING.writes)


def check_variants(variants):
    """Refuse ``variants`` the resident program has no place for: a hook other than :data:`VARIANTS`, or an insert
    that keeps history or writes added fields."""
    variants = dict(variants or {})
    hooks = {name for name, value in variants.items() if name not in ('history', 'thermal', 'reads', 'writes')
             and value is not None}
    if hooks - VARIANTS or variants.get('history') or variants.get('thermal') or variants.get('writes'):
        raise NotImplementedError('cable: step variants are not in the resident cable program')
    return variants


def build_resident(model, G=1, *, variants=None):
    """Declare the two leaves in the launcher's extension field scope.

    ``variants`` (:func:`check_variants`) selects the inserts of the advance; the added fields they read are
    inputs of the program (:func:`binding`), stored per node slot."""
    from neuron_sim.runtime import resident_plan as resident
    from neuron_sim.cable.core import cable_step_entry as entry

    if G != 1:
        raise ValueError('cable resident batches require G=1')
    variants = check_variants(variants)
    advance = entry.build(model, variants=variants or None)
    dims = schema.dimensions(model)
    cables, size = int(dims.ncable), int(dims.capacity)
    nodes = (cables, size)
    identities = resident.Tensor((*nodes, 8), np.int32)
    state = resident.Tensor((*nodes, 15), np.float32)
    specs = {
        'old_ids': identities, 'new_ids': identities,
        'old': state, 'initial': state, 'restored': state, 'diagnostics': state,
        'keys': resident.Tensor((cables, 3), np.int32),
        'materials': resident.Tensor((cables, 5), np.float32),
        'dt': resident.Tensor(nodes, np.float32),
        'masks': resident.Tensor((*nodes, 2), np.int32),
        'controls': resident.Tensor((*nodes, 14), np.float32),
        'supports': resident.Tensor((cables, 2, 4), np.int32),
    }
    ports = binding(variants)
    for name in ports.reads[len(BINDING.reads):]:
        rows = (cables,) if name in entry.CABLES else nodes
        specs[name] = resident.Tensor((*rows, entry.WIDTHS[name]), np.float32)
    commits = {name: 'next_' + name for name in _HISTORY}
    versions = {**commits, 'controls': 'effective'}
    values = {version: specs[name] for name, version in versions.items()}
    steps = []
    for kernel in (_handoff(cables, size), advance):
        inputs = {name: name for name in kernel.reads}
        if kernel.segment == entry.BINDING.segment:
            inputs.update(old='restored', controls='effective')
        outputs = {name: versions[name] for name in kernel.writes}
        auxiliary = {'old': state} if 'old' in inputs else {}
        steps.append(resident.Stage(kernel.segment, kernel, inputs, outputs, auxiliary=auxiliary))
    return resident.Plan({name: specs[name] for name in ports.reads}, values, tuple(steps), commits)


def build(model):
    """Build a standalone Program without an extension field scope."""
    from neuron_sim.runtime import resident_plan as resident

    plan = build_resident(model)
    specs = plan.inputs | plan.values
    leaves = []
    for stage in plan.steps:
        auxiliary = {port: specs[name] for port, name in (stage.inputs | stage.outputs).items()}
        local = resident.Stage(stage.name, stage.target, stage.inputs, stage.outputs, auxiliary=auxiliary)
        leaves.append(resident._leaf(local, model, stage.name, stage.inputs, stage.outputs, specs))
    return resident.Program(tuple(leaves), specs, {name: name for name in plan.values}, plan.outputs)


# Controls that ``cable_step_entry.bind`` broadcasts to ``(env, cable, node, 3)``; the others go to
# ``(env, cable, node)`` or ``(env, cable, segment)``.
_VECTOR_CONTROLS = ('external_force', 'rest_position')


def _copy_rows(values, src, dst):
    """``values`` (a mapping of ``(env, ...)`` arrays) with rows ``dst`` set from rows ``src``, as new arrays."""
    result = {}
    for name, value in values.items():
        value = np.array(value, copy=True)
        value[dst] = value[src]
        result[name] = value
    return result


def _copy_control_rows(controls, nenv, src, dst):
    """``controls`` with rows ``dst`` of every per-row control set from rows ``src`` (``Sim.clone``).

    A control is per row when it has every axis of its broadcast shape, the environment axis included, and that
    axis has ``nenv`` entries; a control with fewer axes, or an environment axis of one, is shared by every row
    and kept as it is. Changed controls are new arrays, so copies of the owner keep theirs.
    """
    result = dict(controls)
    for name, value in controls.items():
        rank = 4 if name in _VECTOR_CONTROLS else 3
        array = np.asarray(value)
        if array.ndim == rank and array.shape[0] == nenv:
            array = array.copy()
            array[dst] = array[src]
            result[name] = array
    return result


class Frames:
    """Pack a seed once, then publish only frame inputs, never host history."""

    def __init__(self, model, target, bindings, **controls):
        if max(1, len(bindings)) != schema.dimensions(model).ncable:
            raise ValueError('material table size must match cable_ncable')
        self.model = model
        self.bindings = dict(bindings)
        self.nenv = len(target['arc'])
        self._controls = {}
        self._target = None
        self.seed = self.prepare(target, **controls)
        # what Sim.reset puts back: the seed frame, packed from this target with these controls
        self.seed_target, self.seed_controls = self._target, deepcopy(self._controls)

    def seeded_controls(self):
        """True when the controls frames are bound with now are those of the seed frame (:attr:`seed_controls`),
        value for value, so a row reset to the seed frame holds them."""
        if self._controls.keys() != self.seed_controls.keys():
            return False
        return all(np.shape(value) == np.shape(self.seed_controls[name])
                   and np.array_equal(np.asarray(value), np.asarray(self.seed_controls[name]))
                   for name, value in self._controls.items())

    def __copy__(self):
        """A copy with its own controls and target, so preparing one never changes the other's frames."""
        clone = object.__new__(type(self))
        clone.__dict__.update(self.__dict__)
        clone._controls = deepcopy(self._controls)
        if self._target is not None:
            clone._target = {name: value.copy() for name, value in self._target.items()}
        return clone

    def cloned(self, src, dst):
        """Copy the rows ``src`` of the controls and target onto rows ``dst`` (``Sim.clone``), so the next frame
        binds a destination row like its source."""
        self._controls = _copy_control_rows(self._controls, self.nenv, src, dst)
        if self._target is not None:
            self._target = _copy_rows(self._target, src, dst)

    def prepare(self, target=None, **controls):
        if target is None:
            target = self._target
        if len(target['arc']) != self.nenv:
            raise ValueError('cable environment count changed')
        if 'previous' in controls:
            raise ValueError('previous is resident history, not a control')
        from neuron_sim.cable.core import cable_step_entry as entry

        settings = self._controls | deepcopy(controls)
        packed = entry.bind(self.model, target, self.bindings, self.model.opt.timestep, **settings)
        fields = {name: getattr(packed, name).copy() for name in _FRAME}
        if self._target is None:
            initial = ('keys', 'materials', 'dt', 'old_ids', 'masks')
            fields.update({name: getattr(packed, name).copy() for name in initial})
            fields.update(restored=packed.old.copy(), diagnostics=np.zeros_like(packed.initial))
            fields['diagnostics'][..., 9] = packed.controls[..., 10]
        self._controls = settings
        self._target = {name: value.copy() for name, value in target.items()}
        return fields

    def read(self, restored, diagnostics):
        from neuron_sim.cable.core import cable_step_entry as entry

        return entry.unpack(self.model, self._target, SimpleNamespace(restored=restored, diagnostics=diagnostics))
