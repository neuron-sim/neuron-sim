"""Describe raw host Data, before get_data conversions or tile packing."""

import hashlib
import json
from functools import partial
from operator import index
from typing import NamedTuple

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import flags, layout
from neuron_sim.types import Data

OPERATOR = Operator(
    name="archive_schema",
    summary="Describe, fingerprint and compare the raw host Data layout that an archive was written with.",
    reference=(),
    kernel=(),
    static=(),
    host=("describe_layout", "layout_fingerprint", "Difference", "compare_layouts"),
    device_entry=None,
    status="reference",
    internal=False,
    standalone=True,
)

_BASE = frozenset(spec.name for spec in layout.FIELDS)
_OBJECTS = "body jnt geom site cam light tendon actuator sensor eq pair".split()
_INDICES = """
body_parentid body_weldid body_mocapid body_jntadr body_jntnum body_dofadr body_dofnum
jnt_type jnt_bodyid jnt_qposadr jnt_dofadr dof_bodyid dof_jntid dof_parentid
M_rowadr M_rownnz M_colind geom_bodyid geom_type geom_dataid geom_contype geom_conaffinity
geom_condim pair_geom1 pair_geom2 pair_dim exclude_signature site_bodyid site_type
cam_bodyid cam_targetbodyid cam_mode cam_resolution light_bodyid light_targetbodyid
tendon_adr tendon_num wrap_type wrap_objid eq_type eq_objtype eq_obj1id eq_obj2id
actuator_trntype actuator_trnid actuator_dyntype actuator_actadr actuator_actnum
actuator_ctrladr actuator_ctrlnum actuator_outadr actuator_outnum actuator_ctrlspec
sensor_type sensor_objtype sensor_objid sensor_reftype sensor_refid sensor_adr sensor_dim sensor_datatype
""".split()


def _topology(model):
    result = {name: getattr(model, name).tolist() for name in _INDICES}
    names = model.names.tobytes()
    for kind in _OBJECTS:
        addresses = getattr(model, f"name_{kind}adr")
        result[f"{kind}_names"] = [
            names[start:names.index(b"\0", start)].decode(errors="surrogateescape") for start in addresses
        ]
    return result


def _axis(dim):
    if isinstance(dim, str):
        return dim
    if isinstance(dim, partial):
        return {"function": _axis(dim.func), "args": list(dim.args), "kwargs": dict(sorted(dim.keywords.items()))}
    if not callable(dim):
        return index(dim)
    label = f"{dim.__module__}.{dim.__qualname__}"
    if dim.__name__ == "<lambda>":
        code = dim.__code__
        return {"function": label, "names": list(code.co_names), "constants": list(code.co_consts)}
    return {"function": label}


def describe_layout(model, nenv, dtype=np.float64, *, specs=None):
    """Return JSON data for a loader Model and a name -> FieldSpec table.

    The environment axis is shared by every field; shapes exclude it. Derived
    axes should use named functions or partials with JSON scalar arguments.
    """
    header = Data(nenv, dtype)
    types = {"real": header.dtype.name, "int": "int32", "bool": "bool"}
    table = layout.table(model) if specs is None else specs
    fields = {}
    for name, spec in sorted(table.items()):
        if not isinstance(name, str) or not name or name != spec.name:
            raise ValueError(f"invalid layout field: {name!r} != {spec.name!r}")
        shape, _ = layout.field_shapes(spec, model)
        fields[name] = {
            "kind": spec.kind,
            "dtype": types[spec.kind],
            "stage": spec.stage,
            "axes": [_axis(dim) for dim in spec.shape],
            "shape": list(shape),
            "extension": name not in _BASE,
        }
    bits, counters = flags._registry()
    if "flags" in fields:
        fields["flags"]["bits"] = bits
    if "overflow_count" in fields:
        fields["overflow_count"]["columns"] = counters
    return {"environment": {"axis": 0, "nenv": index(nenv)}, "fields": fields, "topology": _topology(model)}


def layout_fingerprint(description):
    """SHA-256 over canonical JSON; mapping order never defines slot order."""
    encoded = json.dumps(description, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


class Difference(NamedTuple):
    code: str
    path: str
    saved: object
    target: object


def compare_layouts(saved, target):
    """Return ordered differences; only an empty tuple means an exact match.

    Unknown means present only in the archive, missing means needed by the
    target. Report the first differing slot per topology table, not its dump.
    """
    differences = []
    for key in ("axis", "nenv"):
        old, new = saved["environment"][key], target["environment"][key]
        if old != new:
            differences.append(Difference("environment", f"environment.{key}", old, new))
    left, right = saved["fields"], target["fields"]
    for name in sorted(left.keys() | right.keys()):
        path = f"fields.{name}"
        old, new = left.get(name), right.get(name)
        if old is None or new is None:
            prefix = "missing" if old is None else "unknown"
            kind = "extension" if (old or new)["extension"] else "field"
            differences.append(Difference(f"{prefix}_{kind}", path, old, new))
            continue
        for key in sorted(old.keys() | new.keys()):
            if old.get(key) != new.get(key):
                differences.append(Difference(key, f"{path}.{key}", old.get(key), new.get(key)))
    left, right = saved["topology"], target["topology"]
    for name in sorted(left.keys() | right.keys()):
        old, new = left.get(name), right.get(name)
        if old == new:
            continue
        path = f"topology.{name}"
        if old is not None and new is not None:
            if len(old) != len(new):
                path, old, new = f"{path}.length", len(old), len(new)
            else:
                slot = next(pos for pos, value in enumerate(old) if value != new[pos])
                path, old, new = f"{path}[{slot}]", old[slot], new[slot]
        differences.append(Difference("topology", path, old, new))
    return tuple(differences)
