"""Device def-use graph for one Newton invocation, not a host iteration loop.

Round zero is the selected start. Each reference denotes a tile of independent
lanes, never a value read from Data. A zero guard preserves the corresponding
old tile (None for unwritten scratch). Released temporaries cannot be carried.
"""

from dataclasses import dataclass

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.solver.newton import solve_newton_iter as _solve_newton_iter
from neuron_sim.solver.linesearch.solver_linesearch import kernel as _solver_linesearch
from neuron_sim.solver.sleep.newton_islands import kernel as newton_islands
from neuron_sim.solver.newton.solve_newton import kernel as solve_newton
from neuron_sim.solver.core.solver_common.static import cone_rows
from neuron_sim.types import Binding, DisableBit, Model

OPERATOR = Operator(
    name="newton_iteration_bindings",
    summary="Static device def-use graph of one Newton solve invocation.",
    reference=(),
    kernel=(),
    static=(),
    host=("Version", "Event", "NewtonPlan", "build"),
    device_entry=None,
    status="reference",
    internal=False,
    standalone=True,
)


@dataclass(frozen=True)
class Version:
    invocation: object
    root: int | None
    round: int
    producer: str
    field: str


@dataclass(frozen=True)
class Event:
    op: str
    reads: tuple[Version, ...]
    writes: tuple[Version, ...]
    guard: Version | None = None
    release: tuple[Version, ...] = ()
    preserve: tuple[Version | None, ...] = ()


@dataclass(frozen=True)
class NewtonPlan:
    """Row ordinal identifies a source even when type and owner coincide.

    Cones map contact slots to coupled rows (without six-axis padding). `nv`
    is physical factor capacity; the device `dofs` mask is its effective domain.
    """

    binding: Binding
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    nv: int
    rows: tuple[tuple[int, int], ...]
    cones: tuple[tuple[int, tuple[int, ...]], ...]
    events: tuple[Event, ...]

    def validate(self, events):
        """Check a proposed lowering against this invocation's device edges."""
        for index, (expected, actual) in enumerate(zip(self.events, events, strict=True)):
            if actual != expected:
                raise ValueError(f'Newton event {index} ({expected.op}): invalid binding or lifetime')


_POINT = ('qacc', 'Ma', 'Jaref')
_REFRESH = ('efc_force', 'active', 'qfrc_constraint', 'gauss', 'cost', 'dm', 'u', 'h')
_LOCAL = ('M', 'efc_J', 'efc_D', 'efc_active', 'efc_aref', 'efc_frictionloss', 'qacc_smooth', 'qfrc_smooth')


def _group(model, invocation, root, inputs, cones, flags):
    events = []
    current = dict(inputs)
    point = 0
    absent = set(newton_islands.BINDING.reads) - inputs.keys()
    if 'efc_J' in absent:
        absent.update(('efc_force', 'active', 'Jaref'))
    if not cones:
        absent.update(('fri', 'dm', 'u', 'h', 'contact_friction'))

    def emit(op, reads, writes, *, release=()):
        sources = tuple(current[name] for name in reads if name not in absent)
        targets = tuple(Version(invocation, root, point, op, name) for name in writes if name not in absent)
        events.append(Event(op, sources, targets, release=tuple(current[name] for name in release)))
        current.update((value.field, value) for value in targets)
        for name in release:
            del current[name]

    island = root is not None
    padded = island and model.ntree > 1
    tolerance = model.opt.tolerance > 0
    rounds = int(model.opt.iterations)
    current['flags'] = flags
    if padded:
        current['factor_mass'] = inputs['M']
        emit('component', ('efc_active', 'efc_J', 'contact_geom'), ('enabled', 'rows', 'dofs'))
        emit('mask', (*_LOCAL, 'rows', 'dofs'), _LOCAL)
    elif island:
        emit('nonempty', ('efc_active',), ('enabled',))
    if cones:
        emit('friction', ('contact_friction',), ('fri',))
    warm = not model.opt.disableflags & DisableBit.WARMSTART
    start = ('qacc_smooth', 'qacc_warmstart') if warm else ('qacc_smooth',)
    if warm:
        start += ('take_warm',)
    if padded:
        start += ('dofs',)
    elif island:
        start += ('enabled',)
    emit('select_start', start, ('qacc',))
    emit('init_context', ('qacc', 'M', 'efc_J', 'efc_aref'), ('Ma', 'Jaref'))
    for point in range(rounds + 1):
        old = current.copy()
        if point:
            control = ('done', 'exit_loop') if island and point > 1 else ('done',)
            emit('running', control, ('running',))
            search = _solver_linesearch.BINDING
            emit('probe', search.reads, ('trials',))
            step = tuple(name for name in search.writes if name not in _POINT)
            emit('choose_step', ('trials',), step, release=('trials',))
            emit('adopt', (*_POINT, 'search', 'M', 'efc_J', 'alpha'), _POINT)
            emit('previous', ('cost',), ('prev_cost',))
        fixed = ('efc_active', 'efc_D', 'efc_J', 'efc_frictionloss', 'qfrc_smooth', 'qacc_smooth')
        emit('update_constraint', (*_POINT, *fixed, 'fri'), _REFRESH)
        mass = 'factor_mass' if padded else 'M'
        support = ('rows', 'dofs') if padded else ()
        emit('curvature', (mass, 'efc_J', 'efc_D', 'active', 'h', *support), ('H',))
        order = ('dofs',) if padded else ()
        emit('factor', ('H', *order), ('L', 'inv_diag', 'failed'), release=('H',))
        emit('gradient', ('Ma', 'qfrc_smooth', 'qfrc_constraint'), ('grad',))
        emit('solve', ('L', 'inv_diag', 'grad', *order), ('Mgrad',), release=('L', 'inv_diag'))
        emit('direction', ('Mgrad',), ('search',))
        if not point:
            check = ('M', 'grad', 'Mgrad') if tolerance and rounds != 1 else ()
            emit('initial_done', check + (('enabled',) if island else ()), ('done',))
            emit('initialize', ('flags', 'failed'), ('flags', 'not_spd', 'solver_niter'))
            continue
        if tolerance:
            emit('stop', ('alpha', 'improvement', 'M', 'grad', 'Mgrad'), ('done',))
        count = ('solver_niter', 'alpha') if tolerance and rounds != 1 else ('solver_niter',)
        emit('count', count, ('solver_niter',))
        emit('diagnostics', ('flags', 'not_spd', 'failed'), ('flags', 'not_spd'))
        state = tuple(name for name in _solve_newton_iter.BINDING.writes if current.get(name) != old.get(name))
        previous = tuple(old.get(name) for name in state)
        writes = tuple(Version(invocation, root, point, 'commit', name) for name in state)
        events.append(Event('commit', tuple(current[name] for name in state), writes, current['running'],
                            preserve=previous))
        current.update(zip(state, writes, strict=True))
        if island:
            emit('all_done', ('done',), ('exit_loop',))
    return events, current['flags']


def build(model: Model, segment: str | None = None, *, G=1) -> NewtonPlan:
    """Bind a formal segment build; call anew even when the kernel is cached."""
    if segment is None:
        segment = 'solve_newton' if model.opt.disableflags & DisableBit.ISLAND else 'newton_islands'
    modules = {module.BINDING.segment: module for module in (solve_newton, newton_islands)}
    if segment not in modules:
        raise ValueError(f'not a Newton segment: {segment}')
    module = modules[segment]
    kernel = module.build(model, G=G)
    binding = module.BINDING
    if (kernel.segment, kernel.reads, kernel.writes) != (binding.segment, binding.reads, binding.writes):
        raise ValueError('Newton kernel declaration mismatch')
    layout = make_constraint_layout(model)
    rows = tuple(zip(map(int, layout.efc_type), map(int, layout.efc_id), strict=True))
    groups = cone_rows(model)
    cones = tuple((int(slot), tuple(map(int, row[valid]))) for slot, row, valid in
                  zip(groups.slots, groups.rows, groups.valid, strict=True))
    invocation = object()
    inputs = {name: Version(invocation, None, -1, 'input', name) for name in kernel.input_names}
    roots = range(model.ntree) if module is newton_islands else (None,)
    events = []
    if not model.opt.disableflags & DisableBit.WARMSTART:
        names = (*_LOCAL, 'qacc_warmstart') + (('contact_friction',) if cones else ())
        sources = tuple(inputs[name] for name in names if name in inputs)
        op = 'warm_cost_le_smooth' if module is newton_islands else 'warm_cost_lt_smooth'
        inputs['take_warm'] = Version(invocation, None, 0, op, 'take_warm')
        events.append(Event(op, sources, (inputs['take_warm'],)))
    flags = inputs['flags']
    for root in roots:
        group, flags = _group(model, invocation, root, inputs, cones, flags)
        events.extend(group)
    return NewtonPlan(binding, kernel.input_names, kernel.output_names, model.nv, rows, cones, tuple(events))
