"""Static body traversal for post-constraint acceleration and internal force."""

from dataclasses import dataclass

from neuron_sim.ops.operator import Operator
from neuron_sim.types import Model

OPERATOR = Operator(
    name="postconstraint_tree",
    summary="Forward and reverse body traversal tables for post-constraint acceleration and internal force.",
    reference=(),
    kernel=(),
    static=(),
    host=("PostconstraintTree", "make_postconstraint_tree"),
    device_entry=None,
    status="reference",
    internal=False,
    standalone=True,
)


@dataclass(frozen=True)
class PostconstraintTree:
    """Edges are (source, destination); all other tables use body IDs.

    World (0) seeds forward traversal and only receives roots in reverse.
    fixed means no local DOFs. movable_ancestor excludes the body itself
    and is 0 when no ancestor has DOFs. Each subtree range includes its
    head, so siblings have disjoint ranges even under a fixed parent.
    """

    forward: tuple[tuple[int, int], ...]
    reverse: tuple[tuple[int, int], ...]
    fixed: tuple[bool, ...]
    movable_ancestor: tuple[int, ...]
    root: tuple[int, ...]
    subtree: tuple[range, ...]


def _build(model: Model) -> PostconstraintTree:
    """Use the compiled model's depth-first body numbering, including fixed links."""
    forward = tuple((int(model.body_parentid[body]), body) for body in range(1, model.nbody))
    reverse = tuple((body, parent) for parent, body in reversed(forward))
    fixed = tuple(int(count) == 0 for count in model.body_dofnum)
    ancestor = [0] * model.nbody
    for parent, body in forward:
        ancestor[body] = ancestor[parent] if fixed[parent] else parent

    stop = list(range(1, model.nbody + 1))
    for body, parent in reverse:
        stop[parent] = max(stop[parent], stop[body])
    subtree = tuple(range(body, end) for body, end in enumerate(stop))
    return PostconstraintTree(forward, reverse, fixed, tuple(ancestor), tuple(map(int, model.body_rootid)), subtree)


def make_postconstraint_tree(model: Model) -> PostconstraintTree:
    """Return the immutable traversal shared by all environments of this model."""
    return model.cache(__name__, lambda: _build(model))
