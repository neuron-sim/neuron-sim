"""Immutable build-time options for the existing solver entry points."""

from dataclasses import dataclass
from typing import Literal

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.types import DisableBit, Model, SolverType

OPERATOR = Operator(
    name="solver_build_options",
    summary="Immutable build-time options for the existing solver entry points.",
    reference=(),
    kernel=(),
    static=(),
    host=("Mode", "Segment", "SolverBuildOptions", "make_solver_build_options"),
    device_entry=None,
    status="reference",
    internal=False,
    standalone=True,
)

Mode = Literal['training', 'validation']
Segment = Literal['solve_cg', 'cg_iteration', 'solve_newton', 'newton_islands']


@dataclass(frozen=True)
class SolverBuildOptions:
    segment: Segment
    solver: SolverType
    mode: Mode
    iterations: int
    ls_iterations: int
    tolerance: float
    ls_tolerance: float
    warmstart: bool
    chunk_size: int | None

    @property
    def ls_evaluations(self) -> int:
        """Per-search ceiling including the two unconditional initial probes."""
        return max(2, self.ls_iterations)

    @property
    def early_exit(self) -> bool:
        """Device loop exit, not a per-environment convergence mask."""
        return self.segment == 'newton_islands'

    @property
    def build_kwargs(self) -> dict[str, str | int]:
        """Extra keywords for build(model, G); model options stay on the model."""
        if self.segment == 'cg_iteration':
            return {'mode': self.mode}
        if self.chunk_size is not None:
            return {'chunk_size': self.chunk_size}
        return {}


def make_solver_build_options(model: Model, *, segment: Segment | None = None, mode: Mode | None = None,
                              chunk_size: int | None = None) -> SolverBuildOptions:
    """Default to the direct full solve. Pass the plan segment for island execution.

    Only the standalone CG round accepts a mode independent of tolerance.
    The full CG plan schedules no rounds for an empty constraint or DOF layout.
    """
    opt = model.opt
    if opt.solver not in (SolverType.CG, SolverType.NEWTON) or opt.noslip_iterations:
        raise NotImplementedError('requires CG or Newton without noslip')
    solver = SolverType(opt.solver)
    if segment is None:
        segment = 'solve_cg' if solver == SolverType.CG else 'solve_newton'
    allowed = ('solve_cg', 'cg_iteration') if solver == SolverType.CG else ('solve_newton', 'newton_islands')
    if segment not in allowed:
        raise ValueError(f'{segment} is not a {solver.name} entry point')
    if segment == 'newton_islands' and opt.disableflags & DisableBit.ISLAND:
        raise NotImplementedError('newton_islands requires islands enabled')
    if chunk_size is not None and (segment != 'solve_newton' or type(chunk_size) is not int or chunk_size < 1):
        raise ValueError('chunk_size must be a positive integer for solve_newton')

    default_mode = 'training' if opt.tolerance == 0 else 'validation'
    if mode is None:
        mode = default_mode
    elif mode not in ('training', 'validation') or (segment != 'cg_iteration' and mode != default_mode):
        raise ValueError(f'invalid mode for {segment} with tolerance={opt.tolerance}')

    iterations = opt.iterations
    if segment == 'solve_cg' and (not model.nv or not make_constraint_layout(model).nefc_max):
        iterations = 0
    return SolverBuildOptions(
        segment=segment, solver=solver, mode=mode, iterations=iterations, ls_iterations=opt.ls_iterations,
        tolerance=opt.tolerance, ls_tolerance=opt.ls_tolerance, warmstart=not opt.disableflags & DisableBit.WARMSTART,
        chunk_size=chunk_size,
    )
