"""Static tendon declarations, indexed by tendon ID and absolute model wrap ID.

All ranges address model declarations, never the compact per-environment
point records. Contact points, ten_wrapadr, ten_wrapnum and ten_length are
outputs of the tendon kernel.
"""

from dataclasses import dataclass

from neuron_sim.ops.operator import Operator
from neuron_sim.types import Model, TendonType, WrapType

OPERATOR = Operator(
    name="tendon_path_index",
    summary="Static tendon declarations indexed by tendon ID and absolute model wrap ID.",
    reference=(),
    kernel=(),
    static=(),
    host=("PathItem", "Branch", "TendonPath", "TendonPathIndex", "build"),
    device_entry=None,
    status="reference",
    internal=False,
    standalone=True,
)


@dataclass(frozen=True, slots=True)
class PathItem:
    wrap_id: int
    wrap_type: WrapType
    wrap_objid: int
    wrap_prm: float

    @property
    def sidesite(self) -> int:
        if self.wrap_type in (WrapType.SPHERE, WrapType.CYLINDER):
            return int(self.wrap_prm)
        return -1


@dataclass(frozen=True, slots=True)
class Branch:
    """Non-pulley items; divisor is wrap_prm[pulley] or one if absent."""

    wraps: range
    pulley: int | None


@dataclass(frozen=True, slots=True)
class TendonPath:
    tendon_type: TendonType
    wraps: range
    branches: tuple[Branch, ...]


@dataclass(frozen=True, slots=True)
class TendonPathIndex:
    paths: tuple[TendonPath, ...]
    items: tuple[PathItem, ...]


def _branches(items, wraps):
    start = wraps.start
    pulley = None
    for slot in wraps:
        if items[slot].wrap_type == WrapType.PULLEY:
            if start < slot:
                yield Branch(range(start, slot), pulley)
            pulley = slot
            start = slot + 1
    if start < wraps.stop:
        yield Branch(range(start, wraps.stop), pulley)


def build(model: Model) -> TendonPathIndex:
    """Cache the immutable index on the loaded model, without reading Data."""
    def collect():
        items = tuple(
            PathItem(slot, WrapType(kind), int(objid), float(prm))
            for slot, (kind, objid, prm) in enumerate(
                zip(model.wrap_type, model.wrap_objid, model.wrap_prm, strict=True)
            )
        )
        paths = []
        for kind, adr, num in zip(model.tendon_type, model.tendon_adr, model.tendon_num, strict=True):
            wraps = range(int(adr), int(adr) + int(num))
            branches = tuple(_branches(items, wraps)) if kind == TendonType.SPATIAL else ()
            paths.append(TendonPath(TendonType(kind), wraps, branches))
        return TendonPathIndex(tuple(paths), items)

    return model.cache(__name__, collect)
