"""User loads only: the resident force-balance scan includes nonleaves and world."""

from dataclasses import replace

from neuron_sim.ops.operator import Operator
from neuron_sim.solver.postconstraint import post_leaf_force_balance as _post_leaf_force_balance

OPERATOR = Operator(
    name="nonleaf_postconstraint_force",
    summary="Internal body wrenches with user loads only, scanned over nonleaf bodies and the world.",
    reference=(),
    kernel=("build", "BINDING", "emit", "sbuf_bytes"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = replace(_post_leaf_force_balance.BINDING, segment='_nonleaf_postconstraint_force')

emit = _post_leaf_force_balance.emit


def build(model, G=1):
    return replace(_post_leaf_force_balance.build(model, G), segment=BINDING.segment)


def sbuf_bytes(model, G=1):
    return build(model, G).sbuf_peak
