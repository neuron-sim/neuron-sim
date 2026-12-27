"""One G=1 search and its constraint refresh, scoped to a solver iteration.

``plan(model)`` returns the resident plan of the search followed by its constraint refresh. ``build(model)``,
the kernel ``ns.ops.build("linesearch_resident", model)`` gives, is the solver_linesearch leaf alone: a launch
of it runs the search without the refresh.
"""

import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.resident_solver import resident_linesearch_args
from neuron_sim.solver.core.solver_common import kernel as _solver
from neuron_sim.solver.linesearch.solver_linesearch import kernel as _solver_linesearch
from neuron_sim.runtime.resident_plan import Plan, Stage, Tensor
from neuron_sim.types import Model, SolverType

OPERATOR = Operator(
    name="linesearch_resident",
    summary="Resident plan of one line search and its constraint refresh (plan); build is the line search leaf.",
    reference=(),
    kernel=("build", "BINDING", "plan"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    standalone=True,
)

BINDING = _solver_linesearch.BINDING


def build(model: Model):
    """Use the production leaf, including its model-specialized evaluation budget."""
    return _solver_linesearch.build(model, G=1)


def plan(model: Model) -> Plan:
    """Child ports are the current snapshot and direction, never solver history.

    M·p, J·p, endpoints and masked probes live only inside the search launch.
    For max(2, ls_iterations) slots the leaf folds each new valid probe into
    the retained endpoints before recycling scratch. Only the selected record
    crosses HBM; zero steps retain the entry point. Outer iteration masks and
    public commits belong to the parent, not to this child.
    """
    reads = build(model).input_names
    start = {name: name for name in ('qacc', 'Ma', 'Jaref', 'cost', 'gauss', 'fri', 'u', 'dm') if name in reads}
    direction = 'direction' if model.opt.solver == SolverType.CG else 'search'
    search = resident_linesearch_args.build(model, start=start, search=direction, result='selected')
    update = _solver.build(model, G=1, update_only=True)
    inputs = {name: search.auxiliary.get(port, port) for port, name in search.inputs.items()}
    inputs['qacc_smooth'] = 'qacc_smooth'
    values = {name: search.auxiliary.get(port, port) for port, name in search.outputs.items()}
    sources = {port: search.outputs.get(port, port) for port in update.input_names}
    outputs = {port: f'fresh_{port}' for port in update.output_names}
    auxiliary = {port: search.auxiliary[port] for port in (*sources, *outputs) if port in search.auxiliary}
    if 'active' in outputs:
        auxiliary['active'] = Tensor(inputs['Jaref'].shape, nl.int32)
    auxiliary['h'] = (Tensor((inputs['fri'].shape[0], 36))
                      if 'fri' in inputs and model.opt.solver == SolverType.NEWTON else Tensor(()))
    values.update({name: auxiliary.get(port, port) for port, name in outputs.items()})
    refresh = Stage('accepted', update, sources, outputs, model=model, auxiliary=auxiliary)
    return Plan(inputs, values, (search, refresh), {**search.outputs, **outputs})
