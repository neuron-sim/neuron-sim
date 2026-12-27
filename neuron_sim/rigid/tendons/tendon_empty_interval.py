# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Changes: reuse the paired SBUF store.
"""Write half-open tendon intervals; an empty interval claims no point."""

from dataclasses import replace

from neuron_sim.ops.operator import Operator
from neuron_sim.rigid.tendons import tendon_path_store as _tendon_path_store

OPERATOR = Operator(
    name="tendon_empty_interval",
    summary="Write half-open tendon intervals where an empty interval claims no point.",
    reference=(),
    kernel=("build", "BINDING", "emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = replace(_tendon_path_store.BINDING, segment='_tendon_empty_interval')
emit = _tendon_path_store.emit
execute_ops = _tendon_path_store.execute_ops


def build(model, G=1, *, capacity=None):
    """Use the same six-port wrapper as the inlined store, without a second load."""
    def make_kernel():
        kernel = _tendon_path_store.build(model, G, capacity=capacity)
        return replace(kernel, segment=BINDING.segment)

    return model.cache((__name__, G, capacity), make_kernel)
