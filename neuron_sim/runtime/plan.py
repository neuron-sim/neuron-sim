"""Static forward/integration schedule and its inclusive forward prefixes."""

from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from neuron_sim.runtime import layout
from neuron_sim.sensors.core.touch_sensor import host as touch_sensor
from neuron_sim.runtime.render_chain import RenderChain
from neuron_sim.sensors.core.range_scan import static as range_scan
from neuron_sim.sensors.core.sensor_schedule import static as sensor_schedule
from neuron_sim.rigid.core.acceleration.static import BINDING as ACCELERATION
from neuron_sim.rigid.core.com_pos.static import BINDING as COM_POS
from neuron_sim.solver.tgs.tgs_integrated_solve.static import BINDING as JOINT
from neuron_sim.types import Binding, DisableBit, EqType, IntegratorType, Model, SensorType, SolverType

EXTENSION_KEY = 'step_extension'
SOLVE_OUTPUTS = frozenset(('qacc', 'qfrc_constraint', 'efc_force', 'solver_niter', 'flags', 'overflow_count'))
MATERIAL_OUTPUTS = frozenset(('contact_includemargin', 'contact_friction', 'contact_solref',
                              'contact_solreffriction', 'contact_solimp', 'restitution_target',
                              'normal_velocity', 'restitution', 'threshold'))
DRIVE_OUTPUTS = frozenset(('actuator_force', 'qfrc_actuator', 'act_dot'))
INTEGRATED_OUTPUTS = frozenset(('qpos', 'qvel', 'time'))
# Optional output of a replace_com_pos item: the per-environment record centre of mass (body_override_com_pos).
COM_POS_EXTRA = frozenset(('xipos',))
DRIVE_PHASES = ('post_actuation', 'replace_actuation')
_FUSED = ContextVar('fused', default=False)


@contextmanager
def fused():
    """Opt into whole-step Trainium fusion for this execution context."""
    token = _FUSED.set(True)
    try:
        yield
    finally:
        _FUSED.reset(token)


def fusion_enabled() -> bool:
    return _FUSED.get()


SUBSTEPS = ContextVar('substeps', default=(1, False))


def validate_substeps(K, unroll):
    """Check the arguments of :func:`substeps`.

    A ``K`` that is not a positive integer raises :class:`~neuron_sim.errors.SettingError` (also a
    ValueError); an ``unroll`` that is not a boolean raises :class:`~neuron_sim.errors.InvalidTypeError` (also
    a TypeError).
    """
    from neuron_sim.errors import InvalidTypeError, SettingError

    if type(K) is not int or K < 1:
        raise SettingError('K must be a positive integer')
    if type(unroll) is not bool:
        raise InvalidTypeError('unroll must be a boolean')


@contextmanager
def substeps(K, *, unroll=False):
    """Group complete sim/trn steps; controls and applied forces stay fixed.

    Sim.read observes launch boundaries only. Split step calls for intervening
    observations or writes. Remainders use individual single-step launches.

    A ``K`` that is not a positive integer raises :class:`~neuron_sim.errors.SettingError` and an ``unroll``
    that is not a boolean raises :class:`~neuron_sim.errors.InvalidTypeError`. A model the fused step cannot
    run with ``K`` above 1 is refused at the step with :class:`~neuron_sim.errors.SettingError` or
    :class:`~neuron_sim.errors.UnsupportedSettingError`, the original error as the ``__cause__``.
    """
    validate_substeps(K, unroll)
    token = SUBSTEPS.set((K, unroll))
    try:
        yield
    finally:
        SUBSTEPS.reset(token)


RK4_LEAVES = 'rk4_leaves'
ACCELERATION_OUTPUTS = frozenset(ACCELERATION.writes)
JOINT_OUTPUTS = frozenset(JOINT.writes)


@dataclass(frozen=True)
class Implementation:
    """The code of a step extension's segment.

    ``run(model, data)`` is the host form, ``build`` and ``build_resident`` the device forms. With
    ``host=True`` a step on device ``"simulator"`` calls ``run`` on the host for this segment (the
    record says ``execution="host"``) instead of building a kernel; device ``"trainium"`` still needs
    ``build`` or ``build_resident``, unless ``host_trainium=True`` too: then a trainium step runs ``run`` on
    the host at the segment's place in the step, between the resident launches (``launcher._run_host_stage``).
    Its ports are copied from the resident batch as the step has left them so far (a ``uint64`` state field
    from its two 32-bit words), and the fields it writes are copied back into the resident batch
    (``device.write_field``) before the next segment reads them; the operators ``run`` calls launch their
    kernels on the NeuronCore as standalone launches. ``host_trainium`` needs ``host``. ``run`` is called
    with the model and the batch only: a step extension never calls forward.
    """

    binding: Binding
    run: Callable
    build: Callable
    build_resident: Callable | None = None
    simulate_config: str | None = None
    host: bool = False
    host_trainium: bool = False

    def __post_init__(self):
        if self.host_trainium and not self.host:
            raise ValueError(f'{self.binding.segment}: Implementation(host_trainium=True) needs host=True')

    @property
    def BINDING(self):
        return self.binding


@dataclass(frozen=True)
class StepExtension:
    """One declared stage of the step: its segment binding, phase and declared state.

    ``stored_as`` holds ``(port, field)`` pairs for ports whose batch field carries another name: the
    segment reads and writes ``port`` while the batch keeps it as ``field``. ``Sim.attach`` sets them
    when two topics declare a field of the same name (``step_extension.qualify``); the launcher maps
    the ports onto the fields on every device. An item may give a field as ``<topic>.<name>`` to read
    or write a field another topic declares; ``Sim.attach`` replaces it with the batch field that
    holds it (``<topic>_<name>`` when qualified, ``name`` otherwise) before the step is composed.
    """

    binding: Binding
    phase: Literal['pre_step', 'replace_com_pos', 'material', 'post_assembly', 'coupling',
                   'replace_acceleration', 'post_actuation', 'replace_actuation', 'solve',
                   'integrated', 'solve_integrate', 'advance']
    state: tuple[layout.FieldSpec, ...] = ()
    exclusive: str | None = None
    static_config: tuple[tuple[str, object], ...] = field(default=(), kw_only=True)
    implementation: Implementation | None = field(default=None, kw_only=True)
    stored_as: tuple[tuple[str, str], ...] = field(default=(), kw_only=True)


@dataclass(frozen=True)
class CarriedState(StepExtension):
    """Declared topic state that the step carries unchanged: no segment, no kernel, no launch.

    Its fields are allocated, read, written and reset like the state of any step extension, on every
    device; only host work outside the step (terms, tools, the topic's solver handle) changes them.
    The plan schedules nothing for it. Build one with ``step_extension.carried``.
    """


def declarations(model: Model) -> tuple[StepExtension | RenderChain, ...]:
    return getattr(model, 'stat', {}).get(EXTENSION_KEY, ())


def batch_field(item, port: str) -> str:
    """The batch field that holds ``port`` of a declared item (``port`` itself unless ``stored_as`` maps it)."""
    return dict(getattr(item, 'stored_as', ())).get(port, port)


def port_fields(model: Model, binding: Binding) -> dict:
    """``{port: field}`` of the declared step extension with ``binding``, for its ports stored under another name."""
    for item in declarations(model):
        if isinstance(item, StepExtension) and item.binding == binding:
            return dict(item.stored_as)
    return {}


def com_pass(items) -> StepExtension | None:
    """The item of ``items`` that replaces the centre-of-mass pass, or None.

    That is the pass of randomized body mass, centre of mass or inertia (``ns.randomize.Options``) or of
    ``ns.rigid.Options(body_override=...)``: it reads per-environment body records in place of the model's.
    """
    return next((item for item in items if isinstance(item, StepExtension) and item.phase == 'replace_com_pos'),
                None)


def com_records(item: StepExtension, reads, owner: str) -> tuple[str, ...]:
    """The ports of the centre-of-mass pass ``item`` that a refresh with ``reads`` must read as well.

    A pass that runs again outside the step (after integration, to publish poses or shadows) reads its body
    records by their port names, so ``owner`` (the name of that pass, for the message) refuses records the
    batch stores under another field name.

    Raises
    ------
    UnsupportedSettingError
        The pass stores a body record port under another batch field name (also a NotImplementedError).
    """
    extra = tuple(port for port in item.binding.reads if port not in reads)
    renamed = sorted(port for port, _ in item.stored_as if port in extra)
    if renamed:
        from neuron_sim.errors import UnsupportedSettingError

        raise UnsupportedSettingError(f'{owner}: the centre-of-mass pass {item.binding.segment!r} stores '
                                      f'{", ".join(renamed)} under another field name; the records are read by '
                                      'their port names')
    return extra


def forward_outputs(item: StepExtension):
    if item.phase == 'replace_com_pos':
        return (*COM_POS.writes, *(name for name in item.binding.writes if name in COM_POS_EXTRA))
    if item.phase == 'post_assembly':
        return ('efc_aref',)
    if item.phase == 'material':
        return MATERIAL_OUTPUTS
    if item.phase in DRIVE_PHASES:
        return DRIVE_OUTPUTS
    return SOLVE_OUTPUTS


@dataclass(frozen=True)
class Step:
    kind: Literal["segment", "copy", "zero", "extension", "render"]
    name: str
    stage: Literal["position", "velocity", "acceleration", "integrate"]
    group: str
    extension: StepExtension | None = None
    render: Binding | None = None
    outputs: tuple[str, ...] = ()


@dataclass
class Plan:
    steps: list[Step]
    activation_committed: bool = False
    fusion_candidate: bool = False
    cone_collision: bool = False
    rk4_model: Model | None = None


class UnsupportedPlanError(NotImplementedError):
    """The model needs segments that have not been connected yet."""


COLLISION_STEPS = [Step("segment", "contact_assemble", "position", "collision")]
NONCONVEX_ASSEMBLY = 'nonconvex_contacts'
FUSED_SENSORS = 'plan.acceleration_sensors'
CONSTRAINT_STEPS = [Step("segment", "constraint_assemble", "position", "constraints")]
SOLVE_STEPS: list[Step] = []
CG_STEPS = (Step("segment", "solve_cg", "acceleration", "constraints"),)
NEWTON_STEPS = (Step("segment", "solve_newton", "acceleration", "constraints"),)
ISLAND_STEPS = (Step("segment", "newton_islands", "acceleration", "constraints"),)

SENSOR_FAMILIES = {
    "sensor_pos_scalar": (
        "position",
        (SensorType.JOINTPOS, SensorType.TENDONPOS, SensorType.ACTUATORPOS,
         SensorType.BALLQUAT, SensorType.CLOCK, SensorType.SUBTREECOM),
    ),
    "sensor_pos_frame": (
        "position",
        (SensorType.MAGNETOMETER, SensorType.CAMPROJECTION, SensorType.FRAMEPOS,
         SensorType.FRAMEXAXIS, SensorType.FRAMEYAXIS, SensorType.FRAMEZAXIS, SensorType.FRAMEQUAT),
    ),
    "sensor_vel_scalar": (
        "velocity",
        (SensorType.JOINTVEL, SensorType.TENDONVEL, SensorType.ACTUATORVEL,
         SensorType.BALLANGVEL, SensorType.SUBTREELINVEL, SensorType.SUBTREEANGMOM),
    ),
    "sensor_vel_frame": (
        "velocity",
        (SensorType.VELOCIMETER, SensorType.GYRO, SensorType.FRAMELINVEL, SensorType.FRAMEANGVEL),
    ),
    "sensor_acc_scalar": (
        "acceleration", (SensorType.ACTUATORFRC, SensorType.JOINTACTFRC, SensorType.TENDONACTFRC),
    ),
    "sensor_acc_frame": (
        "acceleration",
        (SensorType.ACCELEROMETER, SensorType.FORCE, SensorType.TORQUE,
         SensorType.FRAMELINACC, SensorType.FRAMEANGACC),
    ),
    "sensor_contact": (None, (SensorType.CONTACT,)),
}

PLAN_SENSOR_FAMILIES = {**SENSOR_FAMILIES, **touch_sensor.FAMILIES,
                        range_scan.BINDING.segment: ('position', range_scan.BINDING.sensor_types)}


def _collision_possible(m: Model) -> bool:
    if m.opt.disableflags & DisableBit.CONTACT:
        return False
    if m.npair or getattr(m, "nflex", 0):
        return True
    if m.ngeom < 2:
        return False
    excluded = set(map(int, m.exclude_signature)) if m.nexclude else set()
    for geom1 in range(m.ngeom):
        body1 = int(m.geom_bodyid[geom1])
        weld1 = int(m.body_weldid[body1])
        for geom2 in range(geom1 + 1, m.ngeom):
            body2 = int(m.geom_bodyid[geom2])
            weld2 = int(m.body_weldid[body2])
            if weld1 == weld2 or not (m.body_dofnum[weld1] or m.body_dofnum[weld2]):
                continue
            if not m.opt.disableflags & DisableBit.FILTERPARENT and weld1 and weld2:
                if (weld1 == m.body_weldid[m.body_parentid[weld2]]
                        or weld2 == m.body_weldid[m.body_parentid[weld1]]):
                    continue
            signature = (min(body1, body2) << 16) + max(body1, body2)
            if signature in excluded:
                continue
            if ((m.geom_contype[geom1] & m.geom_conaffinity[geom2])
                    or (m.geom_contype[geom2] & m.geom_conaffinity[geom1])):
                return True
    return False


def _constraint_slots(m: Model, *, missing_solve: bool) -> tuple[bool, bool]:
    if m.opt.disableflags & DisableBit.CONSTRAINT:
        return False, False
    collision = _collision_possible(m)
    equality = not m.opt.disableflags & DisableBit.EQUALITY and m.neq > 0
    limits = not m.opt.disableflags & DisableBit.LIMIT and (
        (m.njnt > 0 and np.any(m.jnt_limited)) or (m.ntendon > 0 and np.any(m.tendon_limited))
    )
    friction = not m.opt.disableflags & DisableBit.FRICTIONLOSS and (
        (m.nv > 0 and np.any(m.dof_frictionloss > 0))
        or (m.ntendon > 0 and np.any(m.tendon_frictionloss > 0))
    )
    constrained = bool(collision or equality or limits or friction)
    missing = []
    if collision and not COLLISION_STEPS:
        missing.append("collision (COLLISION_STEPS)")
    if constrained and not CONSTRAINT_STEPS:
        missing.append("constraint assembly (CONSTRAINT_STEPS)")
    if missing_solve and constrained:
        missing.append("constraint solve (SOLVE_STEPS)")
        if m.opt.solver == SolverType.NEWTON:
            if m.opt.noslip_iterations:
                missing.append("Newton noslip correction")
    if missing:
        raise UnsupportedPlanError("Missing plan segments: " + ", ".join(missing))
    return collision, constrained


def _sensors(m: Model, families=SENSOR_FAMILIES) -> tuple[set[SensorType], dict[str, list[str]]]:
    """Schedule only the families implemented by the calling execution path."""
    stages = {"position": [], "velocity": [], "acceleration": []}
    sensor_types = set()
    if m.opt.disableflags & DisableBit.SENSOR or not m.nsensor:
        return sensor_types, stages
    supported = {sensor for _, sensors in families.values() for sensor in sensors}
    for value in m.sensor_type:
        try:
            sensor = SensorType(int(value))
        except ValueError:
            raise UnsupportedPlanError(f"Unsupported sensor type: {value}") from None
        if sensor not in supported:
            raise UnsupportedPlanError(f"Unsupported sensor type: {sensor.name}")
        sensor_types.add(sensor)
    for name, (stage, sensors) in families.items():
        if not sensor_types.intersection(sensors):
            continue
        if name == "sensor_contact":
            for needstage in set(m.sensor_needstage[m.sensor_type == SensorType.CONTACT]):
                if int(needstage) not in (1, 2, 3):
                    raise UnsupportedPlanError(f"Unsupported CONTACT sensor stage: {needstage}")
                stages[("position", "velocity", "acceleration")[int(needstage) - 1]].append(name)
        else:
            stages[stage].append(name)
    return sensor_types, stages


def _collision_steps(m: Model) -> list[Step]:
    """COLLISION_STEPS; a model with decomposed meshes (``geom_source``) assembles with nonconvex_contacts."""
    if 'geom_source' not in m.arrays:
        return COLLISION_STEPS
    return [Step('segment', NONCONVEX_ASSEMBLY, step.stage, step.group)
            if step.kind == 'segment' and step.name == 'contact_assemble' else step for step in COLLISION_STEPS]


def _fused_sensors(m: Model, steps: list[Step]) -> list[Step]:
    """Replace acceleration-stage segments with the fused segment the model names.

    ``m.stat[FUSED_SENSORS]`` is ``(segment, replaces)``: the segment takes the place of the first
    scheduled step named in ``replaces`` (acceleration sensor families and ``rne_postconstraint``),
    and the others named there are dropped. The model's ``prepare`` that sets it checks that the
    fused segment writes everything they wrote.
    """
    fused = getattr(m, 'stat', {}).get(FUSED_SENSORS)
    if fused is None:
        return steps
    name, replaces = fused
    places = [index for index, step in enumerate(steps) if step.kind == 'segment' and step.name in replaces]
    if not places:
        raise UnsupportedPlanError(f'{name}: the model schedules none of {", ".join(replaces)}')
    kept = [step for index, step in enumerate(steps) if index not in places]
    kept.insert(places[0], Step('segment', name, 'acceleration', 'sensors'))
    return kept


def build_plan(m: Model, *, through: Literal["constraint_assemble", "acceleration"] | None = None) -> Plan:
    """Build a model-specific schedule without reading any dynamic state.

    ``through="constraint_assemble"`` includes com_vel for connect/weld Jdot·v.
    ``through="acceleration"`` also computes qfrc_smooth and qacc_smooth, stopping
    immediately before the solver. Neither prefix requires a solver.
    Copy names use ``destination <- source``; zero names are destination fields.
    Groups label each forward stage, sensors, constraints, or integration only;
    they do not request execution or fusion.
    """
    sensor_types, sensors = _sensors(m, PLAN_SENSOR_FAMILIES)
    if SensorType.RANGEFINDER in sensor_types:
        try:
            range_scan.channels(m)
        except NotImplementedError as error:
            raise UnsupportedPlanError(str(error)) from error
    if through not in (None, "constraint_assemble", "acceleration"):
        raise UnsupportedPlanError(f"Unsupported plan endpoint: {through}")
    extensions = tuple(item for item in declarations(m)
                       if isinstance(item, StepExtension) and not isinstance(item, CarriedState))
    observation = next((item for item in extensions if item.binding == sensor_schedule.BINDING), None)
    material = any(item.phase == 'material' for item in extensions)
    phases = {item.phase for item in extensions}
    joint = 'solve_integrate' in phases
    integrated = any(item.phase == 'integrated' for item in extensions)
    actuator = next((item for item in extensions if item.phase in DRIVE_PHASES), None)
    if not (integrated or joint) and m.opt.integrator == IntegratorType.RK4 and any(
            item.phase == 'material' and 'restitution_target' in item.binding.reads for item in extensions):
        raise UnsupportedPlanError('RK4 material must rebuild rather than read a previous restitution_target')
    if not (integrated or joint) and m.opt.integrator == IntegratorType.RK4 and (actuator or 'coupling' in phases):
        raise UnsupportedPlanError('RK4 intermediate evaluations cannot dispatch coupling or drive extensions')
    drive = next((item for item in extensions if item.binding.segment == 'explicit_actuator'), None)
    if drive is not None:
        from neuron_sim.actuation.core.explicit_actuator.static import BINDING, KEY

        if KEY not in m.stat or drive.binding != BINDING or drive.phase != 'advance':
            raise ValueError('use step_explicit_actuator.configure for explicit drives')
    solver = next((item for item in extensions if item.phase == 'solve'), None)
    solve_steps = SOLVE_STEPS
    if solver is not None:
        if m.opt.integrator == IntegratorType.RK4:
            raise UnsupportedPlanError('RK4 intermediate solves do not support replacement solvers')
        solve_steps = (Step('extension', solver.binding.segment, 'acceleration', 'constraints', solver),)
    if not solve_steps and not m.opt.noslip_iterations:
        if m.opt.solver == SolverType.CG and m.opt.disableflags & DisableBit.ISLAND:
            solve_steps = CG_STEPS
        elif m.opt.solver == SolverType.NEWTON:
            solve_steps = NEWTON_STEPS if m.opt.disableflags & DisableBit.ISLAND else ISLAND_STEPS
    collision, constrained = _constraint_slots(m, missing_solve=through is None and not solve_steps and not joint)
    if 'post_assembly' in phases and not constrained:
        raise ValueError('post_assembly requires constraint assembly')
    if material and not collision:
        raise ValueError('material requires contact generation and constraint assembly')
    if actuator and not m.nu:
        raise ValueError('drive extension requires actuators')
    integrators = {
        IntegratorType.EULER: "integrate_euler",
        IntegratorType.RK4: "integrate_rk4",
        IntegratorType.IMPLICIT: "integrate_implicit",
        IntegratorType.IMPLICITFAST: "integrate_implicit",
    }
    if m.opt.integrator not in integrators:
        raise UnsupportedPlanError(f"Unsupported integrator: {m.opt.integrator}")
    steps = []

    def segment(name, stage, group=None):
        steps.append(Step("segment", name, stage, group or stage))

    def sensor_steps(stage):
        for name in sensors[stage]:
            segment(name, stage, "sensors")

    def phase_steps(phase, stage):
        for item in extensions:
            if item.phase == phase:
                steps.append(Step('extension', item.binding.segment, stage, phase, item))

    phase_steps('pre_step', 'position')
    segment("kinematics", "position")
    if 'replace_com_pos' in phases:
        phase_steps('replace_com_pos', 'position')
    else:
        segment("com_pos", "position")
    if m.ncam or m.nlight:
        segment("camlight", "position")
    if m.ntendon:
        segment("tendon", "position")
    segment("crb", "position")
    segment("factor_m", "position")
    if collision:
        steps.extend(_collision_steps(m))
    early_com_vel = material or (constrained and m.nv > 0 and not m.opt.disableflags & DisableBit.EQUALITY
                     and np.isin(m.eq_type, (EqType.CONNECT, EqType.WELD)).any())
    if early_com_vel:
        segment("com_vel", "position")
    phase_steps('material', 'position')
    if constrained:
        steps.extend(CONSTRAINT_STEPS)
        phase_steps('post_assembly', 'position')
    if through == "constraint_assemble":
        for index, step in enumerate(steps):
            if step.kind == "segment" and step.name == through:
                return Plan(steps[:index + 1])
        raise UnsupportedPlanError(f"Segment {through} is not in this plan")
    if m.nu:
        segment("transmission", "position")
    if observation and sensor_types:
        steps.append(Step('copy', 'sensordata <- sensor_raw', 'position', 'sensors'))
    sensor_steps("position")

    if m.ntendon or m.nu:
        segment("velocity", "velocity")
    if not early_com_vel:
        segment("com_vel", "velocity")
    segment("passive", "velocity")
    segment("rne", "velocity")
    if m.ntendon and np.any(m.tendon_armature > 0):
        segment("tendon_bias", "velocity")
    if sensor_types & {SensorType.SUBTREELINVEL, SensorType.SUBTREEANGMOM}:
        segment("subtree_vel", "velocity")
    sensor_steps("velocity")

    if m.nu:
        if drive is not None:
            segment(drive.binding.segment, 'acceleration')
            steps.append(Step('copy', 'saved_ctrl <- ctrl', 'acceleration', 'acceleration'))
            steps.append(Step('copy', 'ctrl <- explicit_ctrl', 'acceleration', 'acceleration'))
        if actuator and actuator.phase == 'replace_actuation':
            phase_steps('replace_actuation', 'acceleration')
        else:
            segment("actuation", "acceleration")
        if drive is not None:
            steps.append(Step('copy', 'ctrl <- saved_ctrl', 'acceleration', 'acceleration'))
        phase_steps('post_actuation', 'acceleration')
    phase_steps('coupling', 'acceleration')
    if 'replace_acceleration' in phases:
        phase_steps('replace_acceleration', 'acceleration')
    else:
        segment("acceleration", "acceleration")
    if through == "acceleration":
        return Plan(steps)
    if joint:
        phase_steps('solve_integrate', 'acceleration')
    elif constrained or solver is not None:
        steps.extend(solve_steps)
    else:
        steps.append(Step("copy", "qacc <- qacc_smooth", "acceleration", "constraints"))
        steps.append(Step("zero", "qfrc_constraint", "acceleration", "constraints"))
    tail = len(steps)
    if sensor_types.intersection(SENSOR_FAMILIES["sensor_acc_frame"][1]):
        segment("rne_postconstraint", "acceleration")
    sensor_steps("acceleration")
    steps[tail:] = _fused_sensors(m, steps[tail:])
    segment("check_state", "acceleration")
    if observation:
        steps.append(Step('copy', 'sensor_raw <- sensordata', 'integrate', 'sensors'))
    for chain in declarations(m):
        if isinstance(chain, RenderChain):
            for index, binding in enumerate(chain.bindings):
                outputs = chain.outputs if index == len(chain.bindings) - 1 else ()
                steps.append(Step('render', binding.segment, 'integrate', 'render', render=binding, outputs=outputs))
    if integrated:
        phase_steps('integrated', 'integrate')
    elif not joint:
        segment(integrators[m.opt.integrator], "integrate")
    if drive is not None:
        steps.append(Step('copy', 'explicit_history <- explicit_next', 'integrate', 'advance'))
    if extensions:
        scheduled = {step.name for step in steps if step.kind == 'segment'}
        scheduled.update(('actuation', 'com_pos', 'acceleration', *integrators.values()))
        for item in extensions:
            if item is drive:
                continue
            name = item.binding.segment
            if name in scheduled:
                raise ValueError(f'extension duplicates scheduled segment: {name}')
            if item.phase == 'advance':
                steps.append(Step('extension', name, 'integrate', 'advance', item))
                if item is observation:
                    steps.append(Step('copy', 'sensordata <- sensor_held', 'integrate', 'sensors'))
    schedule = Plan(steps, bool(actuator and 'act' in actuator.binding.writes),
                    rk4_model=m if getattr(m, 'stat', {}).get(RK4_LEAVES) else None)
    if fusion_enabled():
        schedule.fusion_candidate = bool(m.nv and not declarations(m))
        schedule.cone_collision = bool(collision and 'cone_axis' in m.arrays)
    return schedule


def forward_steps(plan: Plan) -> list[Step]:
    """Return the forward-only schedule, including the final state check."""
    steps = [Step('segment', 'acceleration', 'acceleration', 'acceleration')
             if step.group == 'replace_acceleration' else step for step in plan.steps
             if step.stage != 'integrate' and step.group not in ('pre_step', 'coupling')]
    if plan.rk4_model is not None:
        from neuron_sim.runtime.launcher import rk4_leaf

        return [rk4_leaf(plan.rk4_model, step.extension) if step.extension else step for step in steps]
    return steps


def fusion_groups(schedule):
    """Accept only a complete, reorderable forward and its integration suffix."""
    if not schedule.fusion_candidate or schedule.activation_committed or schedule.cone_collision:
        return ()
    from neuron_sim.runtime.fused import fused_smooth, integrate_finish_fused

    steps = schedule.steps
    constraints = tuple(step.name for step in steps if step.group == 'constraints')
    if constraints not in (('constraint_assemble', 'solve_newton'), ('constraint_assemble', 'solve_cg'),
                           ('constraint_assemble', 'newton_islands'), ('qacc <- qacc_smooth', 'qfrc_constraint')):
        return ()
    end = max(index for index, step in enumerate(steps) if step.group == 'constraints') + 1
    finish = tuple(step.name for step in steps[end:])
    if not finish or any(name not in integrate_finish_fused.MODULES for name in finish):
        return ()
    collision = tuple(step.name for step in steps if step.group == 'collision')
    if collision not in ((), ('contact_assemble',)):
        return ()
    moves = {'qacc <- qacc_smooth': 'copy', 'qfrc_constraint': 'zero'}
    if any(step.kind != moves.get(step.name, 'segment') for step in steps):
        return ()
    smooth = tuple(step.name for step in steps[:end] if step.group not in ('constraints', 'collision'))
    if not smooth or any(name not in fused_smooth.MODULES and name not in fused_smooth.SENSORS
                         for name in smooth):
        return ()
    return smooth, collision, constraints, finish


def whole_step_sensors(groups):
    """Smooth-phase sensor steps of ``fusion_groups`` that only the whole fused step evaluates."""
    from neuron_sim.runtime.fused import fused_smooth

    return tuple(name for name in groups[0] if name in fused_smooth.SENSORS)
