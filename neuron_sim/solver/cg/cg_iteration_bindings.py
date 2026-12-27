"""Static, group-local CG dataflow. References name device values, not storage slots."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.linesearch.solver_linesearch import kernel as _solver_linesearch
from neuron_sim.solver.cg import cg_iteration
from neuron_sim.solver.cg.solve_cg import kernel as solve_cg
from neuron_sim.types import Model

OPERATOR = Operator(
    name="cg_iteration_bindings",
    summary="Static group-local dataflow plan that binds the ports of the CG solve kernels.",
    reference=(),
    kernel=(),
    static=(),
    host=("Op", "Call", "Plan", "build"),
    device_entry=None,
    status="reference",
    internal=False,
    standalone=True,
)


@dataclass(frozen=True)
class Op:
    """Logical dependencies inside a round, not additional kernel launches.

    select reads (device mask, true source, false source). Probes denote the
    search workspace. Its last trial alpha is not necessarily the winner;
    neither reference is an extra DMA port.
    """

    name: str
    reads: tuple[str, ...]
    writes: tuple[str, ...]


@dataclass(frozen=True)
class Call:
    kernel: _conv.Kernel
    inputs: Mapping[str, str]
    outputs: Mapping[str, str]
    ops: tuple[Op, ...] = ()


@dataclass(frozen=True)
class Plan:
    mode: str
    start: Call
    rounds: tuple[Call, ...]
    diagnostics: Call | None
    writeback: Mapping[str, str]


def _round_ops(entry, out, prefix, mode):
    ops = []

    def emit(name, reads, *writes):
        ops.append(Op(name, tuple(reads), writes))

    pre = prefix + 'Mgrad'
    emit('precondition', (entry['qLD'], entry['qLDiagInv'], entry['grad']), pre)
    first, restart = prefix + 'first', prefix + 'restart'
    steepest, ordinary = prefix + 'steepest', prefix + 'ordinary'
    emit('first_round', (entry['rounds'],), first)
    emit('steepest', (pre,), steepest)
    emit('curvature_restart', (entry['grad'], entry['gradold'], entry['searchold']), restart)
    emit('conjugate', (entry['grad'], entry['gradold'], pre, entry['Mgradold'], entry['searchold']), ordinary)
    emit('select', (restart, steepest, ordinary), prefix + 'signed')
    emit('select', (first, steepest, prefix + 'signed'), out['direction'])

    line = dict(entry, search=out['direction'])
    probes = prefix + 'probes'
    emit('line_search', (line[key] for key in _solver_linesearch.BINDING.reads if key in line),
         probes, prefix + 'last_probe.alpha')
    point = {key: prefix + 'endpoint.' + key for key in _solver_linesearch.BINDING.writes}
    emit('choose_step', (probes,), point['alpha'], point['improvement'])
    emit('advance', (entry['qacc'], entry['Ma'], entry['Jaref'], entry['M'], entry['efc_J'],
                     out['direction'], point['alpha']), point['qacc'], point['Ma'], point['Jaref'])
    fresh = {key: prefix + 'endpoint.' + key for key in ('efc_force', 'qfrc_constraint', 'cost', 'gauss', 'u', 'dm')
             if key in out}
    constraints = ('efc_J', 'efc_D', 'efc_active', 'efc_frictionloss', 'fri', 'qfrc_smooth', 'qacc_smooth')
    emit('reevaluate', (point['qacc'], point['Ma'], point['Jaref'],
                        *(entry[key] for key in constraints if key in entry)), *fresh.values())
    point.update(fresh, grad=prefix + 'endpoint.grad', gradold=entry['grad'], Mgradold=pre, searchold=out['direction'])
    emit('gradient', (point['Ma'], entry['qfrc_smooth'], point['qfrc_constraint']), point['grad'])

    scheduled, nonzero = prefix + 'scheduled', prefix + 'nonzero'
    emit('within_budget', (entry['rounds'],), scheduled)
    emit('nonzero_step', (point['alpha'],), nonzero)
    emit('all', (scheduled, entry['entry_active'], nonzero), out['committed'])
    emit('increment_if', (entry['rounds'], scheduled), out['rounds'])
    emit('increment_if', (entry['solver_niter'], out['committed']), out['solver_niter'])
    emit('within_budget', (out['rounds'],), prefix + 'remaining')
    keep = [out['committed'], prefix + 'remaining']
    if mode == 'validation':
        emit('above_tolerance', (entry['M'], point['grad'], point['improvement']), prefix + 'continue')
        keep.append(prefix + 'continue')
    emit('all', keep, out['next_active'])
    for key, source in point.items():
        prior = 'zero' if key in ('alpha', 'improvement') else entry[key]
        emit('select', (out['committed'], source, prior), out[key])
    return tuple(ops)


def build(m: Model, G=1) -> Plan:
    """Bind the exact nonempty ports of solve_cg.build(m, G)'s cached leaves.

    Budget and tolerances belong to the built kernel. `zero` is a device
    constant; `empty.*` preserves a zero-size Data field without a DMA port.
    """
    _, leaves = solve_cg._plan_and_leaves(m, G)
    mode = 'training' if m.opt.tolerance == 0 else 'validation'
    state = {key: 'input.' + key for key in solve_cg.BINDING.reads}

    def bind(kernel, prefix):
        inputs = {key: state[key] for key in kernel.input_names}
        outputs = {key: prefix + key for key in kernel.output_names}
        ops = _round_ops(inputs, outputs, prefix, mode) if kernel.segment == cg_iteration.BINDING.segment else ()
        state.update(outputs)
        return Call(kernel, MappingProxyType(inputs), MappingProxyType(outputs), ops)

    start = bind(leaves[0], 'start.')
    for key in set(leaves[0].writes) - state.keys():
        state[key] = 'empty.' + key
    rounds = []
    diagnostics = None
    for kernel in leaves[1:]:
        if kernel.segment == 'cg_diagnostics':
            diagnostics = bind(kernel, 'diagnostics.')
            continue
        if kernel is not cg_iteration.build(m, G, mode=mode):
            raise ValueError(f'unexpected solve_cg leaf: {kernel.segment}')
        state.update(dict.fromkeys(('gradold', 'Mgradold', 'searchold'), state['history']))
        state['rounds'] = state['solver_niter']
        for index in range(m.opt.iterations):
            rounds.append(bind(kernel, f'round{index}.'))
            state['entry_active'] = state['next_active']
    writeback = {key: state[key] for key in solve_cg.BINDING.writes}
    return Plan(mode, start, tuple(rounds), diagnostics, MappingProxyType(writeback))
