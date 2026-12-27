"""Bind one solver snapshot to the production G=1 resident line-search leaf."""

from collections.abc import Mapping

from neuron_sim.ops.operator import Operator
from neuron_sim.solver.linesearch.solver_linesearch import kernel as _solver_linesearch
from neuron_sim.runtime.resident_plan import Stage, Tensor
from neuron_sim.types import Model, SolverType

OPERATOR = Operator(
    name="resident_linesearch_args",
    summary="Bind one solver snapshot to the resident line-search leaf as a plan stage.",
    reference=(),
    kernel=(),
    static=(),
    host=("build",),
    device_entry=None,
    status="reference",
    internal=False,
    standalone=True,
)


def build(model: Model, *, start: Mapping[str, str], search: str, result: str) -> Stage:
    """Bind current context ports to SSA names and export ``result_<port>``.

    Public data fields keep their names. Supply only physical context ports:
    zero-width row and cone fields are absent. The specialized leaf owns the
    evaluation budget, M·search, J·search and all candidate scratch storage.
    """
    if model.opt.solver not in (SolverType.CG, SolverType.NEWTON):
        raise ValueError(f'unsupported line-search solver: {model.opt.solver}')
    kernel = _solver_linesearch.build(model)
    reads = kernel.input_names
    context = {'qacc', 'Ma', 'Jaref', 'cost', 'gauss', 'fri', 'u', 'dm'}.intersection(reads)
    if start.keys() != context:
        raise ValueError(f'line-search start requires {sorted(context)}')
    for name in (search, result, *start.values()):
        if not isinstance(name, str) or not name.isidentifier():
            raise ValueError(f'invalid line-search binding: {name!r}')

    sources = dict(start, search=search)
    inputs = {port: sources.get(port, port) for port in reads}
    outputs = {port: f'{result}_{port}' for port in kernel.output_names}
    if len(set(inputs.values())) != len(inputs) or set(inputs.values()) & set(outputs.values()):
        raise ValueError('line-search inputs and results require distinct versions')

    auxiliary = {port: Tensor(()) for port in ('alpha', 'improvement')}
    for port, shape, dtype in zip(reads, kernel.shapes, kernel.dtypes, strict=True):
        if port in ('cost', 'gauss'):
            auxiliary[port] = Tensor((), dtype)
        elif port in ('Ma', 'search', 'Jaref', 'dm', 'fri', 'u'):
            auxiliary[port] = Tensor(shape[2:] if port in ('fri', 'u') else shape[2:3], dtype)
    return Stage(result, kernel, inputs, outputs, model=model, auxiliary=auxiliary)
