"""Axial spring-dampers between maximal-coordinate rigid bodies."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="maximal_spring_link",
    summary="Resident spring loads and maximal-coordinate free motion, static incidence only.",
    reference=("SpringLinkResult", "run"),
    kernel=("build", "BINDING", "SpringLinkResult", "emit", "prepare", "collect", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="chip",
    internal=False,
)
