"""Static load sources for rne_postconstraint, without evaluating any wrenches."""

from dataclasses import dataclass
from math import prod

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import layout
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.constraint.core.constraint_assemble.static import BINDING as ASSEMBLY
from neuron_sim.solver.postconstraint.rne_postconstraint.static import BINDING as POST
from neuron_sim.types import ConeType, ObjType

OPERATOR = Operator(
    name="postconstraint_load_ports",
    summary="Static table of the load sources that rne_postconstraint reads, without evaluating wrenches.",
    reference=(),
    kernel=(),
    static=(),
    host=("Read", "Body", "Endpoint", "LoadPort", "LoadPorts", "make_postconstraint_load_ports",
          "validate_postconstraint_load_ports"),
    device_entry=None,
    status="reference",
    internal=False,
    standalone=True,
)


@dataclass(frozen=True)
class Read:
    """Half-open rows and flattened columns, per environment for Data fields."""

    field: str
    start: int
    stop: int
    first: int
    limit: int


@dataclass(frozen=True)
class Body:
    body_id: int
    kind: str
    com: Read | None


@dataclass(frozen=True)
class Endpoint:
    """A contact target reads a geom ID indexing LoadPorts.geom_bodies."""

    sign: int
    target: Body | Read
    reads: tuple[Read, ...] = ()
    model_reads: tuple[Read, ...] = ()


@dataclass(frozen=True)
class LoadPort:
    """One claim on force rows; reads are shared by the ordered endpoints."""

    kind: str
    index: int
    force: Read
    ends: tuple[Endpoint, ...]
    reads: tuple[Read, ...] = ()
    contact_dim: int = 0
    model_reads: tuple[Read, ...] = ()


@dataclass(frozen=True)
class LoadPorts:
    sources: tuple[LoadPort, ...]
    geom_bodies: tuple[Body, ...]


def make_postconstraint_load_ports(model):
    """Describe logical reads, not padded tile transfers or current active loads.

    Contact requires nonnegative candidate and geom IDs and the first active
    bit. Equality uses one active bit per row. World has no accumulation, but
    its orientation still participates in welds. User loads are world-frame.
    """
    rows = make_constraint_layout(model)
    contacts = make_contact_layout(model)
    specs = layout.table(model)
    shapes = {}

    def read(name, start, count=1, first=0, limit=None):
        if name not in shapes:
            if name not in POST.reads or (name == 'efc_active' and name not in ASSEMBLY.writes):
                raise ValueError(f'undeclared load input: {name}')
            shapes[name] = layout.field_shapes(specs[name], model)[0]
        size, *tail = shapes[name]
        width = prod(tail)
        stop = start + count
        if limit is None:
            limit = width
        if not (0 <= start < stop <= size and 0 <= first < limit <= width):
            raise ValueError(f'invalid load read: {name} rows {start}:{stop}, columns {first}:{limit}')
        return Read(name, start, stop, first, limit)

    bodies = [Body(0, 'world', None)]
    for body in range(1, model.nbody):
        kind = 'fixed' if model.body_weldid[body] == 0 else 'dynamic'
        bodies.append(Body(body, kind, read('subtree_com', int(model.body_rootid[body]))))

    sources = []
    for family in rows.families:
        if family.name not in ('equality_connect', 'equality_weld'):
            continue
        weld = family.name == 'equality_weld'
        width = 6 if weld else 3
        for start in range(family.rows.start, family.rows.stop, width):
            index = int(rows.efc_id[start])
            site = model.eq_objtype[index] == ObjType.SITE
            ends = []
            for side, obj in enumerate((model.eq_obj1id[index], model.eq_obj2id[index])):
                obj = int(obj)
                body = int(model.site_bodyid[obj]) if site else obj
                pose, constants = [], []
                if body:
                    pose.extend((read('xpos', body), read('xmat', body)))
                    if site:
                        constants.append(Read('site_pos', obj, obj + 1, 0, 3))
                    else:
                        first = 3 * (1 - side if weld else side)
                        constants.append(Read('eq_data', index, index + 1, first, first + 3))
                if weld:
                    pose.append(read('xquat', body))
                    if site:
                        constants.append(Read('site_quat', obj, obj + 1, 0, 4))
                    elif not side:
                        constants.append(Read('eq_data', index, index + 1, 6, 10))
                ends.append(Endpoint((1, -1)[side], bodies[body], tuple(pose), tuple(constants)))
            scale = (Read('eq_data', index, index + 1, 10, 11),) if weld else ()
            sources.append(LoadPort('weld' if weld else 'connect', index, read('efc_force', start, width),
                                    tuple(ends), (read('efc_active', start, width),), model_reads=scale))

    for slot, address in enumerate(rows.contact_efc_address):
        if address < 0:
            continue
        start, dim = int(address), int(contacts.contact_dim[slot])
        pyramid = dim > 1 and model.opt.cone == ConeType.PYRAMIDAL
        width = 2 * (dim - 1) if pyramid else dim
        shared = [read('efc_active', start), read('contact_cand', slot), read('contact_pos', slot),
                  read('contact_frame', slot), read('contact_adhesion', slot)]
        if pyramid:
            shared.append(read('contact_friction', slot, limit=dim - 1))
        ends = tuple(Endpoint(sign, read('contact_geom', slot, first=side, limit=side + 1))
                     for side, sign in enumerate((-1, 1)))
        sources.append(LoadPort('contact', slot, read('efc_force', start, width), ends, tuple(shared), dim))

    for body in range(1, model.nbody):
        end = Endpoint(1, bodies[body], (read('xipos', body),))
        sources.append(LoadPort('user', body, read('xfrc_applied', body), (end,)))
    return LoadPorts(tuple(sources), tuple(bodies[body] for body in model.geom_bodyid))


def validate_postconstraint_load_ports(model, ports):
    """Check a supplied table against the model, allowing source reordering only."""
    expected = make_postconstraint_load_ports(model)
    if ports.geom_bodies != expected.geom_bodies:
        raise ValueError('incorrect contact body lookup')
    remaining = {(port.kind, port.index): port for port in expected.sources}
    for port in ports.sources:
        key = port.kind, port.index
        if key not in remaining:
            raise ValueError(f'duplicate or unknown load source: {key}')
        if port != remaining.pop(key):
            raise ValueError(f'incorrect load binding: {key}')
    if remaining:
        raise ValueError(f'missing load source: {next(iter(remaining))}')
