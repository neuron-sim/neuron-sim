"""A kernel compared with its NumPy reference, and the check that the NKI simulator really ran.

kernel_vs_reference  every output array of a kernel run (float32, in the NKI simulator or on the chip) against the
                 NumPy reference's (float32), slot by slot, with the "kernel" tolerances; where the contact slots do
                 not match one by one the detection-boundary rule compares the contacts as a matched set.
SimWatch         a context manager around a device="sim" (or device="trn") run.  It counts executions of the NKI
                 simulator (simulate_kernel in nki/_simulator.py), records the kernels the simulator was given, and
                 notices any function of a reference module of the engine that executes meanwhile: a kernel that
                 gets its result by calling the NumPy reference does not pass.  Inside a chip module
                 (tests/support/chip_rerun.py) it counts and records the launches on the NeuronCore instead, and
                 the simulator must not execute at all.
instruction_count  the total instruction count of a kernel compiled for trn2, read from the compiler's report.

Importing this module sets the device target the simulator and the compiler read (trn2, one logical core) before
anything imports nki.
"""

from __future__ import annotations

import glob
import os
import sys

# The simulator and the compiler read these when nki is first used; set them before anything imports nki.
os.environ["NEURON_PLATFORM_TARGET_OVERRIDE"] = "trn2"
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "1")
os.environ["PATH"] = os.path.dirname(os.path.abspath(sys.executable)) + os.pathsep + os.environ.get("PATH", "")

import numpy as np

from tests.support.mujoco_reference import mjref

from tests.support.mujoco_reference import metrics
from tests.support.mujoco_reference import runner
from tests.support.mujoco_reference import segments as seglib
from tests.support.mujoco_reference.metrics import FieldResult
from tests.support.mujoco_reference.mjref import MissingPiece

TOOL_ID = 4


# --------------------------------------------------------------------------------------------------
# watching the simulator
# --------------------------------------------------------------------------------------------------


def _unit_role(package_dir, filename):
    """The role of one source file of the engine package: "reference", "kernel" or None.

    A unit with several role files is a directory whose files are named after their roles.  A unit with one role
    file is a single module; its role is read from the unit's operator declaration (a kernel role when it declares
    kernel names, otherwise a reference role when it declares reference names)."""
    if not filename.startswith(package_dir):
        return None
    base = os.path.basename(filename)
    if base == "reference.py":
        return "reference"
    if base == "kernel.py":
        return "kernel"
    if base in ("static.py", "host.py", "__init__.py") or not base.endswith(".py"):
        return None
    from neuron_sim import ops

    try:
        operator = ops.get(base[:-3])
    except LookupError:
        return None
    relative = os.path.relpath(filename, os.path.dirname(os.path.dirname(package_dir)))
    if operator.shape != "module" or relative != operator.module.replace(".", os.sep) + ".py":
        return None
    if operator.kernel:
        return "kernel"
    if operator.reference:
        return "reference"
    return None


class SimWatch:
    """Counts executions of the NKI simulator, records the kernels it was given, and notices any function
    of a reference module of the engine that executes while a `sim` run is in progress.

    Inside a chip module (``tests.support.chip_rerun.active()``: a unit's simulator tests run again with every
    launch on a NeuronCore) the device of the run is the core: ``sim_calls`` counts the launches that reached
    the core during the watch, ``kernels`` gets the function of each, and ``verdict`` is the chip verdict (a
    launch reached the core, the simulator never executed, no reference code ran, every kernel is defined in a
    kernel module). Outside one nothing changes.

    root: the directory that holds the `neuron_sim` package."""

    _patched = False
    captured = []      # (kernel object or function, args, kwargs) of every simulator call while watching
    active = None

    def __init__(self, root):
        self.package_dir = os.path.join(root, "neuron_sim") + os.sep
        self.simulated = 0      # executions of the NKI simulator itself
        self.chip = None        # the launch record of the chip module the watch runs in, or None
        self._launches = None   # (launches of that record when the watch began, when it ended or None)
        self.reference_hits = []
        self.kernels = []
        self.outside = []
        self._roles = {}

    def _role(self, filename):
        if filename not in self._roles:
            self._roles[filename] = _unit_role(self.package_dir, filename)
        return self._roles[filename]

    @property
    def sim_calls(self):
        """Kernel executions on the device of the run: the NKI simulator's, or inside a chip module the launches
        that reached the NeuronCore while watching."""
        if self.chip is None:
            return self.simulated
        start, end = self._launches
        return (self.chip.launches if end is None else end) - start

    @classmethod
    def _simulator_file(cls):
        try:
            import nki._simulator as sim
        except Exception as e:  # noqa: BLE001
            raise MissingPiece(
                f"NKI is not installed (import nki failed: {type(e).__name__}: {e}). The simulator checks need it."
            ) from e
        cls.sim_file = os.path.abspath(sim.__file__)

    @classmethod
    def patch(cls):
        """Wrap the simulator's kernel call once, so that every kernel given to it while watching is recorded."""
        if cls._patched:
            return
        try:
            import nki  # noqa: F401
            import nki._simulator as sim
            import nki.framework._simulate as fsim
        except Exception as e:  # noqa: BLE001
            raise MissingPiece(
                f"NKI is not installed (import nki failed: {type(e).__name__}: {e}). The simulator checks need it."
            ) from e
        cls.sim_file = os.path.abspath(sim.__file__)
        orig_call = fsim.SimulateKernel.__call__

        def call(self, *args, **kwargs):
            if cls.active is not None:
                cls.active.kernels.append((self, args, kwargs))
            return orig_call(self, *args, **kwargs)

        fsim.SimulateKernel.__call__ = call
        cls._patched = True

    def __enter__(self):
        from tests.support import chip_rerun

        self.chip = chip_rerun.active()
        if self.chip is None:
            self.patch()
        else:
            # The chip module replaces the simulator's kernel call for its duration; wrapping it here would be
            # lost at its teardown. Each launch enters nki.simulate (the chip module's router), so record there.
            import nki

            self._simulator_file()
            self._launches = (self.chip.launches, None)
            self._simulate = route = nki.simulate

            def observe(function):
                if SimWatch.active is self:
                    self.kernels.append((function, (), {}))
                return route(function)

            nki.simulate = observe
        mon = sys.monitoring
        if mon.get_tool(TOOL_ID) is None:
            mon.use_tool_id(TOOL_ID, "simulator-watch")
        mon.register_callback(TOOL_ID, mon.events.PY_START, self._on_start)
        mon.set_events(TOOL_ID, mon.events.PY_START)
        mon.restart_events()
        SimWatch.active = self
        return self

    def __exit__(self, *exc):
        mon = sys.monitoring
        mon.set_events(TOOL_ID, 0)
        mon.register_callback(TOOL_ID, mon.events.PY_START, None)
        SimWatch.active = None
        if self.chip is not None:
            import nki

            nki.simulate = self._simulate
            self._launches = (self._launches[0], self.chip.launches)
        return False

    def _on_start(self, code, offset):
        fn = code.co_filename
        if fn == self.sim_file and code.co_name == "simulate_kernel":
            self.simulated += 1
            return None
        if self._role(fn) == "reference" and code.co_name != "<module>":
            self.reference_hits.append(f"{os.path.relpath(fn, os.path.dirname(self.package_dir))}:{code.co_name}")
        return sys.monitoring.DISABLE

    def verdict(self, no_work=None):
        """The results of the watch for a device="sim" run, as a list of FieldResult.

        no_work: why this case legitimately has nothing for the simulator to run (the model switches contact
        off, so a collision operator has zero candidates and an empty plan). The outputs are still compared
        with the reference and with MuJoCo as for every case.

        Inside a chip module this is the chip verdict (see the class docstring)."""
        if self.chip is not None:
            return self._core_verdict(no_work)
        res = []
        if self.sim_calls == 0 and no_work:
            res.append(FieldResult("simulator", True, kind="structure", n=0,
                                   msg="the NKI simulator did not execute: " + no_work + "; there is nothing to compute "
                                       "here; the outputs are still compared with the reference and with MuJoCo"))
        elif self.sim_calls == 0:
            res.append(FieldResult("simulator", False, kind="structure",
                                   msg="the NKI simulator never executed during this device=\"sim\" run (simulate_kernel "
                                       "in nki/_simulator.py). A kernel has to run through nki.simulate(kernel)(...)."))
        else:
            res.append(FieldResult("simulator", True, kind="structure", n=self.sim_calls,
                                   msg=f"the NKI simulator executed {self.sim_calls} times"))
        if self.reference_hits:
            res.append(FieldResult("reference_not_called", False, kind="structure",
                                   msg="reference code executed during the sim run: "
                                       + ", ".join(sorted(set(self.reference_hits))[:4])
                                       + ". A kernel that passes by calling the reference does not pass."))
        else:
            res.append(FieldResult("reference_not_called", True, kind="structure",
                                   msg="no reference code executed during the sim run"))
        res.extend(self._kernel_source("simulator", "the simulator ran"))
        return res

    def _kernel_source(self, where, ran):
        """The kernel_source result: every kernel given to ``where`` is defined in a kernel module of neuron_sim."""
        for k, _, _ in self.kernels:
            f = os.path.abspath(getattr(getattr(k, "func", k), "__code__", None).co_filename)
            if self._role(f) != "kernel":
                self.outside.append(f)
        if self.sim_calls and not self.kernels:
            return [FieldResult("kernel_source", False, kind="structure",
                                msg=ran + ", but not through nki.simulate(kernel)(...), so the kernel could "
                                    "not be captured for compilation.")]
        if self.outside:
            return [FieldResult("kernel_source", False, kind="structure",
                                msg=f"a kernel given to the {where} is not defined in a kernel module of neuron_sim: "
                                    + ", ".join(sorted(set(self.outside))[:3]))]
        return []

    def _core_verdict(self, no_work=None):
        """``verdict`` inside a chip module: a launch reached the NeuronCore (or ``no_work`` says why there is
        nothing to launch), the NKI simulator never executed, no reference code ran, and every launched kernel is
        defined in a kernel module of neuron_sim."""
        res = []
        if self.sim_calls == 0 and no_work:
            res.append(FieldResult("core", True, kind="structure", n=0,
                                   msg="no kernel launched on the NeuronCore: " + no_work + "; there is nothing to "
                                       "compute here; the outputs are still compared with the reference and with MuJoCo"))
        elif self.sim_calls == 0:
            res.append(FieldResult("core", False, kind="structure",
                                   msg="no kernel launch of this run reached the NeuronCore (chip module, "
                                       "tests/support/chip_rerun.py)."))
        else:
            res.append(FieldResult("core", True, kind="structure", n=self.sim_calls,
                                   msg=f"{self.sim_calls} kernel launches reached the NeuronCore"))
        res.append(FieldResult("not_simulated", self.simulated == 0, kind="structure",
                               msg="the NKI simulator did not execute during the chip run" if not self.simulated else
                               f"the NKI simulator executed {self.simulated} times during this chip run: that is "
                               "simulation on the host, not a run on the chip."))
        res.append(FieldResult("reference_not_called", not self.reference_hits, kind="structure",
                               msg="no reference code executed during the chip run" if not self.reference_hits else
                               "reference code executed during the chip run: "
                               + ", ".join(sorted(set(self.reference_hits))[:4])
                               + ". A kernel that passes by calling the reference does not pass."))
        res.extend(self._kernel_source("NeuronCore", "kernels launched on the NeuronCore"))
        return res

    def chip_verdict(self):
        """For a device="trn" run: nothing may have fallen back to the simulator or to the reference."""
        res = []
        res.append(FieldResult("not_simulated", self.simulated == 0, kind="structure",
                               msg="the NKI simulator did not execute during the trn run" if self.simulated == 0 else
                               f"the NKI simulator executed {self.simulated} times during this device=\"trn\" run: that is "
                               "simulation on the host, not a run on the chip."))
        res.append(FieldResult("reference_not_called", not self.reference_hits, kind="structure",
                               msg="no reference code executed during the trn run" if not self.reference_hits else
                               "reference code executed during the trn run: "
                               + ", ".join(sorted(set(self.reference_hits))[:4])
                               + ". Falling back to the host does not pass."))
        return res


# --------------------------------------------------------------------------------------------------
# kernel against reference
# --------------------------------------------------------------------------------------------------


def direct_fields(seg, cand=False, undeclared=()):
    """The arrays compared slot by slot, kernel against reference.  cand: the segment writes candidate slots only
    (runner.candidate_only) -- its cand_dist, cand_pos, cand_frame instead of the contact slots.  undeclared: fields of
    seg.declared_only the engine's BINDING does not write (runner.undeclared_writes), not compared."""
    out = [f for f in seg.writes if f not in undeclared]
    if seg.contact:
        out += list(runner.CAND_FIELDS) if cand else ["contact_" + f for f in metrics.CONTACT_GEOM_FIELDS]
    if seg.rows:
        out += ["efc_" + f for f in seg.row_fields]
    return out


def kernel_vs_reference(case, got_k, got_t, tols, level="kernel"):
    """Kernel output against reference output: same layout on both sides, so every output array is compared slot
    by slot.  Returns a list of FieldResult named "kernel_vs_reference:<field>"."""
    tols = runner.case_tolerances(case, tols, level).for_model(case.model)
    res = []
    for f in direct_fields(case.seg, case.cand_only, case.undeclared):
        a, b = got_k.get(f), got_t.get(f)
        if a is None or b is None:
            res.append(FieldResult(f"kernel_vs_reference:{f}", False, kind="structure",
                                   msg=f"get_data of the {'kernel' if a is None else 'reference'} has no such field"))
            continue
        if f in seglib.PATH_POINT_FIELDS:   # only the points C wrote (segments.PATH_FIELDS)
            a, b = runner.path_view(case, f, a), runner.path_view(case, f, b)
        a, b = np.asarray(a), np.asarray(b)
        if f in mjref.INT_FIELDS:
            res.append(metrics.check_array(f"kernel_vs_reference:{f}", a, b, 0.0, 0.0, np.float32, exact_int=True))
            continue
        if not np.isfinite(b).all():
            res.append(FieldResult(f"kernel_vs_reference:{f}", False, kind="structure", msg="the reference output contains NaN or Inf"))
            continue
        if case.seg.name in seglib.SOLVE32_SEGMENTS:
            # Solver segments: kernel and reference are two float32 solvers; in another summation order they stop
            # at another iteration and land on another qacc, and the forces of that qacc differ by the constraint
            # stiffness (MuJoCo's own loop in float32, solver32: 22% of the solver cases differ kernel against
            # reference in another order).  Not compared slot by slot; the kernel is assessed by its outcome against
            # MuJoCo (the kernel-against-MuJoCo results, float32 rule with the solve32 widening), like the reference.
            if not np.isfinite(a).all():
                res.append(FieldResult(f"kernel_vs_reference:{f}", False, kind="structure", msg="the kernel output contains NaN or Inf"))
            continue
        floor, tol = tols.lookup(case.key, f, level)
        excused = []
        if f == "wrap_xpos" and a.shape == b.shape:   # both sides float32: twice the tangent-point allowance
            a, excused = runner.tangent_excuse(case, a, b.astype(np.float64), 2 * seglib.TANGENT_Q, floor, tol)
        ball = []
        if f in ("efc_pos", "efc_pos_imp") and case.seg.rows and a.shape == b.shape:
            a, ball = ball_limit_excused(case, got_t, a, b.astype(np.float64), floor, tol)
        res.append(metrics.check_array(f"kernel_vs_reference:{f}", a, b.astype(np.float64) if a.shape == b.shape else b,
                                       floor, tol, np.float32))
        if excused:
            res[-1].msg = runner.tangent_note(excused)
        if ball:
            res[-1].msg = (f"{len(ball)} ball-joint limit distances outside the table but within the angle-rounding "
                           "allowance (segments.BALL_POS_Q, x2 for kernel against reference): "
                           + ", ".join(f"env {e} slot {k}" for e, k in ball[:4]) + (" ..." if len(ball) > 4 else ""))
    if case.seg.contact and level in seglib.BOUNDARY_LEVELS:
        res = boundary_aligned(case, got_k, got_t, tols, level, res)
    return res


def ball_limit_excused(case, got_t, got, want, floor, tol):
    """A ball joint's limit row, kernel against reference: its distance is range - angle, so where the limit is just
    violated the angle's float32 rounding is all that is left (segments.BALL_POS_Q; metrics.efc_pos_allow, the same
    rule against C).  Each such slot may be off by 2 x BALL_POS_Q x eps32 x (1 + angle) on top of the table, the
    angle C's, from the environment's input qpos.  Example: an angle one float32 step (5.96e-8) from the
    reference's on a distance of 3.7e-4 is outside a 5.0e-5 relative bound without this allowance.
    Returns (got', [(env, slot)] the allowance let pass)."""
    typ, ids = got_t.get("efc_type"), got_t.get("efc_id")
    if typ is None or ids is None:
        return got, []
    nenv, mjm = case.nenv, case.mjm_e
    g = np.asarray(got)
    try:
        typ = np.asarray(typ).astype(np.int64).reshape(nenv, -1)
        ids = np.asarray(ids).astype(np.int64).reshape(nenv, -1)
        g2 = g.astype(np.float64).reshape(nenv, -1)
        w2 = np.asarray(want, dtype=np.float64).reshape(nenv, -1)
    except ValueError:
        return got, []
    if typ.shape != g2.shape:
        return got, []
    ball = int(mjref.mujoco.mjtJoint.mjJNT_BALL)
    allow = np.zeros_like(g2)
    for e, k in np.argwhere(typ == metrics._LIMIT_JOINT_ROW):
        j = int(ids[e, k])
        if not 0 <= j < mjm.njnt or int(mjm.jnt_type[j]) != ball:
            continue
        adr = int(mjm.jnt_qposadr[j])
        ang = float(mjref._ball_angle(np.asarray(case.inputs[e].qpos[adr:adr + 4]), np.float64))
        allow[e, k] = 2.0 * seglib.BALL_POS_Q * metrics.EPS32 * (1.0 + ang)
    if not allow.any():
        return got, []
    with np.errstate(invalid="ignore"):
        dif = g2 - w2
        moved = np.where(np.isfinite(dif) & (allow > 0), w2 + np.sign(dif) * np.maximum(np.abs(dif) - allow, 0.0), g2)
        before = np.abs(dif) / (np.abs(w2) + floor) > tol
        after = np.abs(moved - w2) / (np.abs(w2) + floor) > tol
    used = [(int(e), int(k)) for e, k in np.argwhere(before & ~after & np.isfinite(dif))]
    return moved.reshape(g.shape).astype(g.dtype), used


def _reference_contacts(got_t, nenv):
    """The reference's active contact slots, per environment, in the form match_contacts takes for MuJoCo's lists
    (plus 'slots': which reference slot each one is)."""
    d = np.asarray(got_t["contact_dist"], dtype=np.float64).reshape(nenv, -1)
    n = d.shape[1]
    inc = np.asarray(got_t["contact_includemargin"], dtype=np.float64).reshape(nenv, n)
    pos = np.asarray(got_t["contact_pos"], dtype=np.float64).reshape(nenv, n, 3)
    frame = np.asarray(got_t["contact_frame"], dtype=np.float64).reshape(nenv, n, 9)
    geom = np.asarray(got_t["contact_geom"]).astype(np.int64).reshape(nenv, n, 2)
    dim = np.asarray(got_t["contact_dim"]).astype(np.int64).reshape(nenv, n) if got_t.get("contact_dim") is not None \
        else np.zeros((nenv, n), dtype=np.int64)
    out = []
    for e in range(nenv):
        a = np.flatnonzero(d[e] < inc[e])
        out.append({"dist": d[e, a], "pos": pos[e, a], "frame": frame[e, a], "geom": geom[e, a],
                    "includemargin": inc[e, a], "dim": dim[e, a], "active": np.ones(len(a), dtype=bool), "slots": a})
    return out


def _reference_rows(got_t, ref, nenv, fields):
    """The reference's active constraint rows per environment, as match_rows takes MuJoCo's; a contact row's id is
    turned from the reference's slot into the index of that contact in `ref` (-1 when the slot is not active)."""
    typ = np.asarray(got_t["efc_type"]).astype(np.int64).reshape(nenv, -1)
    ids = np.asarray(got_t["efc_id"]).astype(np.int64).reshape(nenv, -1)
    act = np.asarray(got_t["efc_active"]).astype(bool).reshape(nenv, -1)
    arrs = {f: np.asarray(got_t["efc_" + f], dtype=np.float64) for f in dict.fromkeys(tuple(fields) + ("pos", "margin"))}
    out = []
    for e in range(nenv):
        rows = np.flatnonzero(act[e])
        where = {int(s): k for k, s in enumerate(ref[e]["slots"])}
        rid = [where.get(int(ids[e, r]), -1) if int(typ[e, r]) in mjref.CONTACT_TYPES else int(ids[e, r]) for r in rows]
        x = {"type": typ[e, rows], "id": np.asarray(rid, dtype=np.int64)}
        for f, a in arrs.items():
            x[f] = a[e][rows]
        out.append(x)
    return out


def boundary_aligned(case, got_k, got_t, tols, level, res):
    """The detection-boundary rule between a kernel and its reference (both float32).
    When the slot-by-slot comparison of the contacts fails, the contacts are matched as a set
    instead, every pair one to one (no patch comparison), and a contact one side has and the other lacks is
    excused when it is within the boundary band (metrics.boundary_reason, widened for a float32 reference).  The
    set result replaces the slot-by-slot contact (and, for segments with rows, row) results only when it passes
    AND excused at least one contact: a kernel that merely orders its slots differently is assessed as before.
    A candidate-only segment (case.cand_only): its candidate slots are compared again with only the excused slots
    left out (both sides' own slots: decoded contacts keep the candidate slot numbers).  The shallow-contact frame
    rule (metrics.shallow_frame) counts as an excuse too: a set match that passes only because a shallow contact's
    frame was left out replaces the slot-by-slot result the same way; so does the tangent-seed rule
    (metrics.seed_frame: kernel and reference normals on two sides of mju_makeFrame's |n_y| < 0.5 test, the kernel's
    tangents assessed against the reference's normal with the kernel's seed)."""
    cand = case.cand_only
    names = {"kernel_vs_reference:contact_" + f for f in metrics.CONTACT_GEOM_FIELDS}
    if cand:
        names |= {"kernel_vs_reference:" + f for f in runner.CAND_FIELDS}
    rows = case.seg.rows
    row_names = {"kernel_vs_reference:efc_" + f for f in (case.seg.row_fields if rows else ())}
    if all(r.ok for r in res if r.field in names | row_names):
        return res
    need = ["contact_" + f for f in ("dist", "pos", "frame", "geom", "includemargin")]
    if rows:
        need += ["efc_type", "efc_id", "efc_active"] + ["efc_" + f for f in case.seg.row_fields] + ["efc_pos", "efc_margin"]
    if any(got_t.get(f) is None or got_k.get(f) is None for f in need):
        return res
    mjm, nenv = case.mjm_r, case.nenv
    t = runner.case_tolerances(case, tols, level).for_model(case.model)
    ref = _reference_contacts(got_t, nenv)
    cm = metrics.match_contacts(mjm, ref, got_k, case.key, t, level, np.float32, family=case.seg.contact,
                                pointwise=True, ref32=True)
    new = list(cm.results)
    if rows:
        new += metrics.match_rows(mjm, _reference_rows(got_t, ref, nenv, case.seg.row_fields), ref, got_k, cm,
                                  case.key, t, level, np.float32, family=rows, fields=case.seg.row_fields)
    if not ((cm.boundary or cm.shallow or cm.seed) and all(r.ok for r in new)):
        return res
    for r in new:
        r.field = "kernel_vs_reference:" + r.field
        if r.field == "kernel_vs_reference:contact_set":
            r.msg = "slots do not match one by one; compared as a matched set instead (detection-boundary rule); " + r.msg
    if cand:
        new += _cand_excused(case, got_k, got_t, tols, level, ref, cm.boundary, cm.seed)
    return [r for r in res if r.field not in names | row_names] + new


def _cand_excused(case, got_k, got_t, tols, level, ref, boundary, seed=()):
    """Candidate slots kernel against reference, slot by slot, without the slots the boundary rule excused; a slot
    under the tangent-seed rule (metrics.seed_frame) has its cand_frame compared with the frame that rule chose."""
    skip = set()
    for e, side, i, _ in boundary:
        skip.add((int(e), int(i) if side == "engine" else int(ref[e]["slots"][int(i)])))
    reframe = {(int(e), int(ref[e]["slots"][int(i)])): alt for e, i, _, alt in seed}
    t = runner.case_tolerances(case, tols, level).for_model(case.model)
    out = []
    for f in runner.CAND_FIELDS:
        a = np.array(got_k[f], dtype=np.float64)
        b = np.asarray(got_t[f], dtype=np.float64)
        if a.shape == b.shape:          # a shape error is reported by check_array
            for e, s in skip:
                a[e, s] = b[e, s]
            if f == "cand_frame":
                b = b.copy()
                for (e, s), alt in reframe.items():
                    b[e, s] = alt.reshape(b[e, s].shape)
        floor, tol = t.lookup(case.key, f, level)
        r = metrics.check_array("kernel_vs_reference:" + f, a.astype(np.asarray(got_k[f]).dtype), b, floor, tol, np.float32)
        r.msg = (r.msg + "; " if r.msg else "") + f"{len(skip)} candidate slots excused by the detection-boundary rule are not compared" + (
            f"; tangent-seed rule: {len(reframe)}" if f == "cand_frame" and reframe else "")
        out.append(r)
    return out


def reference_contacts_superseded(case, results, vs_mj):
    """Which reference a kernel's contacts answer to: MuJoCo C, by
    the class rules (and the float32 replay, metrics.replay32_contacts).  The NumPy reference is a float32
    implementation too and may take another honest branch than C (a mirror witness point, z +0.00407 against C's
    -0.00407; a contact 1.5 eps32 L past the margin); a kernel then cannot match both.  So when every
    kernel-against-MuJoCo result of the case passes, a failing kernel-against-reference result of a contact field
    (contact_*, cand_*) is not counted: it is kept, passed, with its message, as a porting diagnostic.  Constraint
    rows and everything else still have to match the reference."""
    if not case.seg.contact or not vs_mj or not all(r.ok for r in vs_mj):
        return results
    names = {"kernel_vs_reference:contact_" + f for f in metrics.CONTACT_GEOM_FIELDS} | {"kernel_vs_reference:contact_set"}
    names |= {"kernel_vs_reference:" + f for f in runner.CAND_FIELDS}
    for r in results:
        if not r.ok and r.field in names:
            r.ok = True
            r.msg = ("not counted (the kernel answers to C: every kernel-against-MuJoCo result passes by the class rules, "
                     "and kernel and reference are two legitimate float32 branches); originally: "
                     + (r.msg or ""))
    return results


def instruction_count(art):
    """Total instruction count from the compiler's sg00/instruction_stats.txt (None when it cannot be read)."""
    total, found = 0, False
    for path in glob.glob(os.path.join(art, "**", "instruction_stats.txt"), recursive=True):
        for line in open(path, encoding="utf-8", errors="replace"):
            cells = [c.strip() for c in line.split("│")]
            if len(cells) >= 3 and cells[2].isdigit() and cells[1].lower() not in ("total", "sum"):
                total += int(cells[2])
                found = True
    return total if found else None
