"""Host test fixtures. MuJoCo staging is separate from the loader."""

import copy
import json
import os
from pathlib import Path

import mujoco
import numpy as np

from neuron_sim import assets

_TEST_ASSETS = Path(os.environ.get("NEURON_SIM_TEST_ASSETS") or Path(__file__).resolve().parents[1] / "assets")


def model_path(name, index=0):
    """The XML file of a model by name or XML path, relative to cwd or the shipped model folder."""
    path = Path(name)
    if not path.is_file():
        root = assets.MODELS_DIR
        if path.suffix == ".xml":
            path = root / path
        else:
            registry = json.loads((root / "index.json").read_text())
            paths = registry["models"].get(name)
            path = root / (paths[index] if paths is not None else registry["props"][name])
    return str(path)


def model(name, index=0):
    """Compile a fresh model by name or XML path, relative to cwd or the shipped model folder."""
    return mujoco.MjModel.from_xml_path(model_path(name, index))


def states(mjm, nenv, seed=0):
    """Independent seeded states, with valid quaternion positions and limited controls."""
    rng = np.random.default_rng(seed)
    result = []
    for _ in range(nenv):
        source = mujoco.MjData(mjm)
        source.qvel[:] = rng.normal(size=mjm.nv)
        mujoco.mj_integratePos(mjm, source.qpos, source.qvel, mjm.opt.timestep)
        source.ctrl[:] = rng.uniform(-1, 1, mjm.nu)
        limited = mjm.actuator_ctrllimited.astype(bool)
        lo, hi = mjm.actuator_ctrlrange[limited].T
        source.ctrl[limited] = rng.uniform(lo, hi)
        source.act[:] = rng.uniform(0, 1, mjm.na)
        source.qfrc_applied[:] = rng.normal(size=mjm.nv)
        source.xfrc_applied[:] = rng.normal(size=source.xfrc_applied.shape)
        source.qacc_warmstart[:] = rng.normal(size=mjm.nv)
        source.time = rng.uniform()
        result.append(source)
    return result


def staged(mjm, sources, *stages):
    """Run ordered MuJoCo stage functions on copies, preserving the input snapshot."""
    result = [copy.copy(source) for source in sources]
    for stage in stages:
        run = getattr(mujoco, stage) if isinstance(stage, str) else stage
        for source in result:
            run(mjm, source)
    return result


def _family_rule(table, segment, model, field):
    prefix = "narrowphase_"
    if not segment.startswith(prefix):
        return None
    shapes = segment[len(prefix):].partition("@")[0].split("_")
    order = ("plane", "hfield", "sphere", "capsule", "ellipsoid", "cylinder", "box", "mesh")
    if len(shapes) != 2 or "convex" not in shapes or any(shape not in (*order, "convex") for shape in shapes):
        return None
    first, second = [("box", "mesh") if shape == "convex" else (shape,) for shape in shapes]
    pairs = {tuple(sorted((left, right), key=order.index)) for left in first for right in second}
    if shapes == ["convex", "convex"]:
        pairs.discard(("box", "box"))
    if len(pairs) < 2:
        return None
    members = []
    for left, right in pairs:
        rules = table.get(f"{prefix}{left}_{right}", {})
        entry = rules.get(model, {}).get(field) or rules.get("*", {}).get(field)
        if entry is not None:
            members.append(entry)
    if members:
        return {tier: max(member[tier] for member in members) for tier in ("floor", "float64", "float32", "kernel")
                if tier == "floor" or all(tier in member for member in members)}
    return None


def _entry(table, segment, model, field):
    narrowphase = segment.startswith("narrowphase")
    names = (field,)
    if narrowphase and field in ("cand_dist", "cand_pos", "cand_frame"):
        names += ("contact_" + field.removeprefix("cand_"),)
    for name in names:
        for key in dict.fromkeys((segment, segment.partition("@")[0])):
            for candidate in (model, "*"):
                entries = table.get(key, {}).get(candidate, {})
                if name in entries:
                    return entries[name]
        entry = _family_rule(table, segment, model, name)
        if entry is not None:
            return entry
    if narrowphase and field in ("contact_includemargin", "contact_friction", "contact_solref",
                                 "contact_solreffriction", "contact_solimp"):
        return {"floor": 1.0, "float64": 1e-09, "float32": 1.9073486e-06, "kernel": 1.9073486e-06}
    raise KeyError((segment, model, field))


def _comparison_entry(table, segment, model, field, reference):
    entry = _entry(table, segment, model, field)
    if field == "cand_pos" and segment.startswith("narrowphase"):
        return {**entry, "floor": max(entry["floor"], np.abs(reference).max(initial=0.))}
    return entry


def assert_fields(got, want, segment, model="*", dtype=np.float64):
    """Compare requested dense fields. For each field look up segment/model then
    segment/*; repeat for the bare segment if qualified with @. Missing real
    tolerances are errors. Integer and boolean reference fields compare exactly.
    """
    table = json.loads((_TEST_ASSETS / "tolerances.json").read_text())["segments"]
    for name, reference in want.items():
        actual, reference = np.asarray(got[name]), np.asarray(reference)
        assert actual.shape == reference.shape, name
        if reference.dtype.kind in "biu":
            assert actual.dtype.kind in "biu", name
            np.testing.assert_array_equal(actual, reference, err_msg=name)
            continue
        assert actual.dtype == np.dtype(dtype), name
        assert np.all(np.isfinite(actual)) and np.all(np.isfinite(reference)), name
        reference = reference.astype(np.float64)
        entry = _comparison_entry(table, segment, model, name, reference)
        error = np.abs(actual - reference) / (np.abs(reference) + entry["floor"])
        maximum = np.max(error, initial=0.)
        tolerance = entry[np.dtype(dtype).name]
        assert maximum <= tolerance, f"{name}: {maximum} > {tolerance}"
