"""World-axis wrench bindings for rne_postconstraint, without evaluating loads."""

from dataclasses import dataclass

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import layout
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.solver.postconstraint.rne_postconstraint import kernel as rne_postconstraint
from neuron_sim.types import Model, ObjType, TendonType, WrapType

OPERATOR = Operator(
    name="postconstraint_wrench_frames",
    summary="World-axis wrench bindings of the post-constraint loads and tree transfers, without evaluating loads.",
    reference=(),
    kernel=(),
    static=(),
    host=("Port", "Point", "Application", "Transfer", "WrenchFrames", "build", "validate"),
    device_entry=None,
    status="reference",
    internal=False,
    standalone=True,
)


@dataclass(frozen=True)
class Port:
    field: str
    body: int
    order: str = 'torque:force'


@dataclass(frozen=True)
class Point:
    field: str
    body: int


@dataclass(frozen=True)
class Application:
    """One potential load. Shift once by application point minus reference.

    Contact geom selects matching sides of live slots, not a fixed slot.
    Tendon and wrap ids select the live path cursor (two points for a geom).
    Equality indices are (constraint id, side); anchors are body-local.
    User loads already include any point-to-body-COM moment.
    """

    source: str
    indices: tuple[int, ...]
    point_fields: tuple[str, ...]
    target: Port
    body_com: Point
    reference: Point
    local_anchor: tuple[float, ...] = ()
    shifts: int = 1


@dataclass(frozen=True)
class Transfer:
    """Accumulate read into target in the current scan, never old Data.

    Even at world, the incoming contribution keeps its tree's reference;
    the world sum has no single common moment origin.
    """

    read: Port
    target: Port
    reference: Point
    shifts: int = 0


@dataclass(frozen=True)
class WrenchFrames:
    reads: tuple[Port, ...]
    applications: tuple[Application, ...]
    transfers: tuple[Transfer, ...]
    device_fields: tuple[tuple[str, tuple[int, ...]], ...]
    axes: str = 'world'


def _applications(model, inputs):
    for body in range(1, model.nbody):
        yield 'user', (body,), ('xipos',), body, ()

    if 'contact_pos' in inputs:
        for geom in sorted(set(make_contact_layout(model).pair_geom.flat)):
            body = model.geom_bodyid[geom]
            if body:
                yield 'contact', (int(geom),), ('contact_geom', 'contact_pos'), int(body), ()

    constraints = make_constraint_layout(model)
    for family in constraints.families:
        if family.name not in ('equality_connect', 'equality_weld'):
            continue
        weld = family.name == 'equality_weld'
        for eq in constraints.efc_id[family.rows][::6 if weld else 3]:
            objects = model.eq_obj1id[eq], model.eq_obj2id[eq]
            for side, obj in enumerate(objects):
                if model.eq_objtype[eq] == ObjType.SITE:
                    body, anchor = model.site_bodyid[obj], model.site_pos[obj]
                else:
                    start = 3 * (1 - side if weld else side)
                    body, anchor = obj, model.eq_data[eq, start:start + 3]
                if body:
                    yield family.name, (int(eq), side), ('xpos', 'xmat'), int(body), tuple(map(float, anchor))

    for tendon, kind in enumerate(model.tendon_type):
        if kind != TendonType.SPATIAL:
            continue
        start = model.tendon_adr[tendon]
        for wrap in range(start, start + model.tendon_num[tendon]):
            if model.wrap_type[wrap] == WrapType.PULLEY:
                continue
            bodies = model.site_bodyid if model.wrap_type[wrap] == WrapType.SITE else model.geom_bodyid
            body = bodies[model.wrap_objid[wrap]]
            if body:
                fields = ('ten_wrapadr', 'ten_wrapnum', 'wrap_obj', 'wrap_xpos')
                yield 'tendon', (tendon, wrap), fields, int(body), ()


def build(model: Model) -> WrenchFrames:
    """Bind logical per-environment fields in kernel argument order, then outputs."""
    kernel = rne_postconstraint.build(model)
    inputs = kernel.input_names
    schema = layout.table(model)
    names = (*inputs, *kernel.writes)
    fields = tuple((name, layout.field_shapes(schema[name], model)[0]) for name in names)
    references = tuple(Point('subtree_com', int(root)) for root in model.body_rootid)
    reads = tuple(Port('xfrc_applied', body, 'force:torque') for body in range(1, model.nbody))
    applications = tuple(
        Application(source, indices, point_fields, Port('cfrc_ext', body), Point('xipos', body),
                    references[body], anchor)
        for source, indices, point_fields, body, anchor in _applications(model, inputs)
    )
    transfers = tuple(
        Transfer(Port('cfrc_int', child), Port('cfrc_int', int(model.body_parentid[child])), references[child])
        for child in range(model.nbody - 1, 0, -1)
    )
    return WrenchFrames(reads, applications, transfers, fields)


def validate(model: Model, frames: WrenchFrames) -> None:
    """Reject missing, duplicated or mispaired bindings against the formal model."""
    expected = build(model)
    for name in ('axes', 'device_fields', 'reads', 'applications', 'transfers'):
        if getattr(frames, name) != getattr(expected, name):
            raise ValueError(f'invalid rne_postconstraint {name}')
