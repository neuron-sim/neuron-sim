"""Primal solver state and constraint objective shared by the CG and Newton solvers."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="solver_common",
    summary="Primal solver state and constraint objective shared by the CG and Newton solvers.",
    reference=("Context", "init_context", "update_constraint", "rescale"),
    kernel=("build", "execute_ops", "emit_update_constraint", "emit_cone_friction", "emit_init_context"),
    static=("ConeRows", "cone_rows"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    reference_entry="init_context",
)
