"""Options and solver handle of the rigid topic: integrator, per-environment body records, maximal bodies.

``Options.attach`` declares what the rigid step runs beyond the model's own pipeline: a model
integrator override, the per-environment body override of the centre-of-mass pass, and a separate
population of maximal-coordinate bodies advanced on the same clock. ``OPERATORS`` lists every public
operator of the topic with where it runs; an operator outside the step is called by name through ``ns.ops``.

``Options(terms=...)`` switches on the rows of ``OPERATORS`` marked ``before``, ``after`` or ``reset``;
their host glue is in ``neuron_sim.rigid.wiring``. Load terms run before every step and add a body
load to ``xfrc_applied``: ``disturbance_event``, ``disturbance_envelope``, ``impulse_envelope``,
``correlated_external_load``, ``body_drag_view`` (drag on body-mounted points in an affine flow),
``noninertial_frame_load`` (fictitious loads when the world frame accelerates and rotates) and
``spatial_load_regions`` (loads on body points inside moving box regions). A load term keeps its
history across steps in declared rigid state (``neuron_sim.rigid.wiring.term_state``), so each step
replaces its previous load and keeps every other change of ``xfrc_applied`` as the user's own load.
A load term computes its load from the poses and velocities the step starts from: the kinematics,
centre-of-mass and com_vel passes of the step run on the current state give them
(``launcher.kinematics``; the stored poses are those of the last step or forward, and zero after a reset),
so no ``sim.forward()`` is needed after construction or a reset; this costs those passes per load term
and step. Load terms run on every device (their history is state the step carries unchanged, with no
kernel); on ``"trainium"`` the passes run on the resident batch and write scratch storage of it, so the
state is left as it is there too. With one switched on, rigid adds
to the step and composes with the step items of other attached topics in one step; ``Sim.attach`` refuses
the combination only when two topics write the same field, replace the same pass of the step, or declare
a step field the step reads by name, with an OptionsError naming the topics. A plain ``sim.reset`` also
puts the term history of the reset environments back to its attach values, the
``correlated_external_load`` episode number and sample count included, so that term then draws the same
random loads again, those of its attach episode. Reset environments with
``sim.solver('rigid').reset(env_ids)`` instead to start a new random episode there: it restores the same
history and advances the episode number of each reset environment by one. ``resident_mocap_sequence``
plays a stored mocap trajectory back before every step, one sample per step, on device ``"simulator"``
only. ``disturbance_event``, ``spatial_load_regions`` and ``resident_mocap_sequence`` take their step index
from a carried counter ``<term>_step`` (steps since attach or the environment's last reset, 0 again after
either reset), not from the simulation time, so the index stays exact over long runs in float32.

Queries on the current state, ``sim.query(name, ...)``: ``dynamics_query`` (point Jacobians, mass
matrix, gravity and velocity bias), ``inverse`` (the generalized force of a given acceleration),
``task_effective_mass`` (effective mass along a direction at a body point, chosen joints locked) and
``task_constrained_response`` (mobility along a generalized direction under the active equality
constraints).

``neuron_sim.rigid.solver.model_overrides(model, nenv, dtype, names)`` returns the starting body tables of
``Options(body_override=True)``, one new writable copy per environment.
"""

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np

from neuron_sim.constraint.maximal import step_maximal_joint
from neuron_sim.constraint.maximal.maximal_joint_step.static import Joint
from neuron_sim.errors import InvalidTypeError, OptionsError
from neuron_sim.primitives.vector_math.reference import quat_to_mat
from neuron_sim.rigid.core.body_override_com_pos.static import OVERRIDES, record_consumers
from neuron_sim.rigid.wiring import body_drag_view as _body_drag_view
from neuron_sim.rigid.wiring import correlated_external_load as _correlated_external_load
from neuron_sim.rigid.wiring import disturbance_envelope as _disturbance_envelope
from neuron_sim.rigid.wiring import disturbance_event as _disturbance_event
from neuron_sim.rigid.wiring import dynamics_query as _dynamics_query
from neuron_sim.rigid.wiring import impulse_envelope as _impulse_envelope
from neuron_sim.rigid.wiring import inverse as _inverse
from neuron_sim.rigid.wiring import noninertial_frame_load as _noninertial_frame_load
from neuron_sim.rigid.wiring import resident_mocap_sequence as _resident_mocap_sequence
from neuron_sim.rigid.wiring import spatial_load_regions as _spatial_load_regions
from neuron_sim.rigid.wiring import task_constrained_response as _task_constrained_response
from neuron_sim.rigid.wiring import task_effective_mass as _task_effective_mass
from neuron_sim.rigid.wiring import term_state
from neuron_sim.runtime import attach, layout, step_extension
from neuron_sim.runtime.attach import Attachment, Stage
from neuron_sim.runtime.extension import step_physics_hooks
from neuron_sim.types import IntegratorType

__all__ = ['OPERATORS', 'Joint', 'MaximalBodies', 'Options', 'Solver', 'model_overrides']

_POSES = ('xpos', 'xquat', 'xipos')
_LOADED = {'sim': 'sim', 'xfrc_applied': 'data.xfrc_applied', 'device': 'device'}


def _term(name, *fields):
    """Ports of a load term: the simulation, ``xfrc_applied`` and its history fields ``<name>_<field>``."""
    state = {field: f'state.{name}_{field}' for field in fields}
    return {**_LOADED, **state}, {'xfrc_applied': 'data.xfrc_applied', **state}


_EVENT_READS, _EVENT_WRITES = _term('disturbance_event', 'user', 'load', 'step')
_ENVELOPE_READS, _ENVELOPE_WRITES = _term('disturbance_envelope', 'user', 'load')
_IMPULSE_READS, _IMPULSE_WRITES = _term('impulse_envelope', 'end', 'fraction', 'cancelled', 'missed', 'load')
_CORRELATED_READS, _CORRELATED_WRITES = _term('correlated_external_load', 'common', 'independent', 'count', 'load')
_REGIONS_READS, _REGIONS_WRITES = _term('spatial_load_regions', 'load', 'step')
_DRAG_READS, _DRAG_WRITES = _term('body_drag_view', 'load')
_FRAME_READS, _FRAME_WRITES = _term('noninertial_frame_load', 'load')

OPERATORS = {
    'acceleration': Stage('step'),
    'body_override_com_pos': Stage('step', option='body_override', value=True),
    'camlight': Stage('step'),
    'com_pos': Stage('step'),
    'com_vel': Stage('step'),
    'crb': Stage('step'),
    'factor_m': Stage('step'),
    'integrate_euler': Stage('step', option='integrator', value='euler'),
    'integrate_implicit': Stage('step', option='integrator', value='implicitfast'),
    'integrate_rk4': Stage('step', option='integrator', value='rk4'),
    'kinematics': Stage('step'),
    'passive': Stage('step'),
    'passive_fluid': Stage('step'),
    'passive_gravcomp': Stage('step'),
    'point_jdot_velocity': Stage('step'),
    'rne': Stage('step'),
    'solve_m': Stage('step'),
    'subtree_vel': Stage('step'),
    'tendon': Stage('step'),
    'tendon_bias': Stage('step'),
    'velocity': Stage('step'),
    'body_drag_view': Stage(
        'before', reads={**_DRAG_READS, 'rootid': 'model.body_rootid'}, writes=_DRAG_WRITES,
        constants=('body_id', 'local_pos', 'material_mat', 'linear', 'quadratic', 'flow_velocity', 'flow_gradient'),
        entry=term_state.at_step_start(_body_drag_view.entry, 'xpos', 'xmat', 'xipos', 'cvel', 'subtree_com')),
    'correlated_external_load': Stage(
        'before', reads={**_CORRELATED_READS, 'episode': 'state.correlated_external_load_episode',
                         'opt': 'model.opt'},
        writes=_CORRELATED_WRITES,
        constants=('tau', 'group_id', 'coefficient', 'scale', 'body_id', 'direction', 'local_pos', 'local', 'seed',
                   'channel'),
        entry=term_state.at_step_start(_correlated_external_load.entry, *_POSES)),
    'disturbance_envelope': Stage(
        'before', reads={**_ENVELOPE_READS, 'time': 'data.time', 'opt': 'model.opt'}, writes=_ENVELOPE_WRITES,
        constants=('start', 'stop', 'body_id', 'local_pos', 'local_end', 'force', 'torque', 'knots', 'values'),
        entry=term_state.at_step_start(_disturbance_envelope.entry, *_POSES)),
    'disturbance_event': Stage(
        'before', reads=_EVENT_READS, writes=_EVENT_WRITES,
        constants=('start', 'stop', 'body_id', 'local_pos', 'force', 'torque'),
        entry=term_state.at_step_start(_disturbance_event.entry, *_POSES)),
    'dynamics_query': Stage('query', reads={'sim': 'sim'}, constants=('body_ids', 'points'),
                            entry=_dynamics_query.run),
    'impulse_envelope': Stage(
        'before', reads={**_IMPULSE_READS, 'time': 'data.time', 'opt': 'model.opt'}, writes=_IMPULSE_WRITES,
        constants=('start', 'stop', 'body_id', 'impulse', 'local_pos', 'knots', 'heights'),
        entry=term_state.at_step_start(_impulse_envelope.entry, *_POSES)),
    'inverse': Stage('query', reads={'sim': 'sim'}, entry=_inverse.run),
    'noninertial_frame_load': Stage(
        'before', reads={**_FRAME_READS, 'rootid': 'model.body_rootid'},
        writes=_FRAME_WRITES, constants=('acceleration', 'omega', 'alpha'),
        entry=term_state.at_step_start(_noninertial_frame_load.entry, 'xipos', 'xmat', 'cvel', 'subtree_com',
                                       bodies=True)),
    'resident_mocap_sequence': Stage(
        'before', reads={'sim': 'sim', 'step': 'state.resident_mocap_sequence_step',
                         'pos_sequence': 'const.pos_sequence', 'quat_sequence': 'const.quat_sequence',
                         'body_ids': 'const.body_ids', 'device': 'device'},
        writes={'mocap_pos': 'data.mocap_pos', 'mocap_quat': 'data.mocap_quat',
                'step': 'state.resident_mocap_sequence_step'},
        constants=('pos_sequence', 'quat_sequence', 'body_ids'), entry=_resident_mocap_sequence.run),
    'rk4_external_inputs': Stage('standalone', reason='RK4 schedule description; not a step stage'),
    'rk4_stage_contact_accel': Stage(
        'standalone', reason='free-sphere contact RK4 program; the scheduled RK4 advance does not call it'),
    'rk4_stage_refresh': Stage('standalone', reason='RK4 schedule description; not a step stage'),
    'rk4_transient_contact_velocity': Stage(
        'standalone', reason='free-sphere contact RK4 program; the scheduled RK4 advance does not call it'),
    'rk4_warmstart_commit': Stage(
        'standalone',
        reason='free-sphere contact RK4 program; the scheduled RK4 advance uses only its warm-start emit'),
    'smooth_force_sources': Stage('standalone', reason='smooth-pass description; not a step stage'),
    'spatial_load_regions': Stage(
        'before', reads=_REGIONS_READS, writes=_REGIONS_WRITES,
        constants=('start', 'stop', 'region_pos', 'region_quat', 'inner', 'outer', 'local_force', 'body_id',
                   'local_pos'),
        entry=term_state.at_step_start(_spatial_load_regions.entry, *_POSES)),
    'task_constrained_response': Stage('query', reads={'sim': 'sim', 'device': 'device'}, constants=('direction',),
                                       entry=_task_constrained_response.run),
    'task_effective_mass': Stage('query', reads={'sim': 'sim', 'device': 'device'},
                                 constants=('body_ids', 'points', 'direction'), entry=_task_effective_mass.run),
    'tendon_path_index': Stage('standalone', reason='tendon port description; not a step stage'),
}

# The public device names of Sim._device values, for messages.
_DEVICE_NAMES = {'reference': 'cpu', 'sim': 'simulator', 'trn': 'trainium'}

_INTEGRATORS = {'euler': IntegratorType.EULER, 'implicitfast': IntegratorType.IMPLICITFAST,
                'rk4': IntegratorType.RK4}


@dataclass(frozen=True)
class MaximalBodies:
    """Initial state of a separate population of maximal-coordinate bodies.

    Arrays carry the environment axis first and broadcast to the shapes below; ``joints`` index this
    population only. Positions, velocities, loads and gravity are in world axes.

    Parameters
    ----------
    xpos : ndarray
        ``(nenv, nbody, 3)`` centre-of-mass positions; its shape sets the body count.
    xquat : array_like
        ``(nenv, nbody, 4)`` unit wxyz orientations, body to world.
    velocity, omega : array_like
        ``(nenv, nbody, 3)`` linear and angular velocities.
    mass : array_like
        ``(nenv, nbody)`` masses; negative values are refused and zero marks a fixed body.
    inertia : array_like
        ``(nenv, nbody, 3, 3)`` inertia tensors about the centre of mass in the body frame.
    joints : tuple
        The ordered :class:`Joint` records, or a ``Sweep`` of them. On device ``"trainium"`` the
        population needs at least one joint; ``joints=()`` (free motion only) runs on ``"cpu"`` and
        ``"simulator"`` and raises NotImplementedError on ``"trainium"``.
    beta : float or array_like
        Position correction factor of the joint projections, per environment.
    force, torque : float or array_like, optional
        ``(nenv, nbody, 3)`` external loads (default 0); torque is about the centre of mass.
    gravity : array_like, optional
        ``(3,)`` gravity; None (default) takes the model's.
    active : bool or array_like, optional
        ``(nenv, njoint)`` mask of the joints that are enforced (default all).
    fixed, kinematic : bool or array_like, optional
        ``(nenv, nbody)`` boolean masks of fixed and of kinematic (externally driven) bodies, which keep
        their given pose and velocities and do not respond to the joints; both default False.
    """

    xpos: np.ndarray
    xquat: np.ndarray
    velocity: np.ndarray
    omega: np.ndarray
    mass: np.ndarray
    inertia: np.ndarray
    joints: tuple
    beta: object
    force: object = 0.
    torque: object = 0.
    gravity: object = None
    active: object = True
    fixed: object = False
    kinematic: object = False


@dataclass(frozen=True)
class Options:
    """Rigid-step options.

    integrator     None keeps the model's integrator; ``"euler"``, ``"implicitfast"`` or ``"rk4"``
                   replaces it. Given to ``ns.Sim(..., options=...)``, ``ns.Scene(..., options=...)``
                   or ``scene.add_options(...)``, it replaces the integrator before the model is
                   checked, also when an option builds the model (contact ``Options(nonconvex=...)``),
                   so a model whose own integrator is ``implicit`` or ``discrete`` loads too;
                   ``sim.mjmodel`` keeps the model's own.
    maximal        a :class:`MaximalBodies` population advanced with the step.
    body_override  True declares per-environment ``body_mass``, ``body_ipos`` and ``body_inertia``
                   (a ``(3, 3)`` central inertia in the body frame) for the centre-of-mass pass, every
                   environment starting from the model's values; a mapping of those names gives initial
                   ``(nenv, nbody, ...)`` arrays, and a name it leaves out starts from the model's values.
                   The records set each body's mass, centre of mass and inertia in the mass matrix,
                   the gravity and velocity bias forces and the joint motion axes (``subtree_com``,
                   ``cinert``, ``cdof``), so ``M``, gravity and bias match a model recompiled with
                   those values. The centre-of-mass pass also sets ``xipos`` (``sim.read``) to the
                   record centre of mass, so ``xfrc_applied``, gravity compensation, fluid forces and
                   the rigid load terms apply their loads there; gravity compensation uses the record
                   mass, fluid forces the record mass and inertia (its principal axes when the record
                   rotates it), and ``noninertial_frame_load`` the record mass and inertia. Only
                   ``ximat`` keeps the model's inertial frame. The subtree velocity sensors
                   (``subtree_linvel``, ``subtree_angmom``) use the record mass, the subtree mass
                   summed from it and the record inertia, on every device. Gravity compensation and
                   fluid forces follow the records on device ``"cpu"`` only: attaching this option on
                   ``"simulator"`` or ``"trainium"`` to a model that has either raises
                   UnsupportedSettingError. The sph-rigid, cable-rigid, cloth-rigid and fem-rigid
                   links keep their samples and tie points on the bodies on ``"cpu"`` and
                   ``"simulator"`` and are refused next to the records on ``"trainium"``; the pbd-rigid
                   link (PBD ``attach=``) follows them on ``"cpu"`` and ``"simulator"`` and is refused
                   next to them on ``"trainium"``. The PGS and TGS solves
                   follow the records on every device (their kernels read the record mass and inertia
                   from ``cinert``). A body the model compiled as
                   simple (a root body with its centre of mass at its origin and an unrotated inertial
                   frame) has diagonal mass-matrix rows in the compiled model, so attaching this option
                   gives the whole model the full mass-matrix layout, as ``<body simple="false">`` on
                   every body would: ``M`` and ``qLD`` then hold more entries than ``sim.mjmodel.nC``.
                   Marking such bodies ``<body simple="false">`` in the model gives the same layout.
    terms          operator names (or ``ops.Use`` values) of the ``before``, ``after`` and ``reset``
                   rows of ``OPERATORS`` to run with every step or after a reset. Load terms, with the
                   constants each takes through ``ops.Use`` (event tables ``(N, ...)`` or
                   ``(nenv, N, ...)``):
                   ``disturbance_event``: start, stop (step indices), body_id, local_pos, force, torque;
                   ``disturbance_envelope``: start, stop (times), body_id, local_pos, local_end, force,
                   torque, knots, values (both None for rectangles);
                   ``impulse_envelope``: start, stop (times), body_id, impulse, local_pos, knots, heights;
                   ``correlated_external_load``: tau, group_id, coefficient, scale, body_id, direction,
                   local_pos, local, seed, channel;
                   ``body_drag_view``: body_id ``(P,)``, local_pos, material_mat, linear, quadratic
                   (per sample point), flow_velocity, flow_gradient (``(3,)``, ``(3, 3)`` or per
                   environment);
                   ``noninertial_frame_load``: acceleration, omega, alpha of the world frame in its own
                   axes (``(3,)`` or ``(nenv, 3)``);
                   ``spatial_load_regions``: start, stop (step indices), region_pos, region_quat, inner,
                   outer, local_force (per region), body_id, local_pos (per sample point).
                   Step indices count the steps since attach or the environment's last reset (the
                   term's ``<term>_step`` counter); they do not follow the simulation time.
                   A load term reads the poses and velocities the step starts from (a forward
                   pass on a copy of the state), not the stored ones of the last step.
                   Load terms run on devices ``"cpu"`` and ``"simulator"``.
                   Mocap playback: ``resident_mocap_sequence``: pos_sequence, quat_sequence
                   (``(nenv, samples, nmocap, ...)``), body_ids (None for mocap address order); device
                   ``"simulator"`` only.
                   Not terms: ``dynamics_query``, ``inverse``, ``task_effective_mass`` and
                   ``task_constrained_response`` are computed on request with ``sim.query(name, ...)``.
    """

    integrator: str | None = None
    maximal: MaximalBodies | None = None
    body_override: bool | Mapping = False
    terms: tuple = ()

    topic = 'rigid'

    def __post_init__(self):
        if self.integrator is not None and self.integrator not in _INTEGRATORS:
            raise OptionsError(f'rigid Options.integrator: integrator {self.integrator!r}; '
                               f'expected one of {", ".join(_INTEGRATORS)}')
        if self.maximal is not None and not isinstance(self.maximal, MaximalBodies):
            raise InvalidTypeError('rigid Options.maximal: maximal must be MaximalBodies')
        if isinstance(self.body_override, Mapping):
            unknown = sorted(set(self.body_override) - set(OVERRIDES))
            if unknown:
                raise OptionsError(f'rigid Options.body_override: body_override arrays are {", ".join(OVERRIDES)}; '
                                   f'unknown: {", ".join(unknown)}')
        elif not isinstance(self.body_override, bool):
            raise InvalidTypeError('rigid Options.body_override: body_override is a bool or a mapping of initial '
                                   'arrays')

    def _configure(self, model):
        if self.integrator is None:
            return model
        return replace(model, opt=replace(model.opt, integrator=_INTEGRATORS[self.integrator]))

    def attach(self, sim):
        """Build the rigid part of ``sim``; ``Sim.attach`` calls this.

        Parameters
        ----------
        sim : Sim
            The simulation being attached.

        Returns
        -------
        Attachment
            The rigid :class:`Solver` handle, the step extensions of the maximal bodies, the body
            override and the load terms, their initial arrays, and the integrator override.

        Raises
        ------
        ValueError
            ``maximal.xpos`` is not ``(nenv, nbody, 3)``, a maximal mass is negative, the maximal
            joints are invalid, a term is not a selectable row of ``OPERATORS`` or is named twice in
            ``terms``, or a ``body_override`` record is not physical (InvalidArgumentError: a value is not
            finite, a mass is negative, or an inertia is not symmetric or breaks the triangle inequality).
            An event or slot table of ``disturbance_event``, ``impulse_envelope`` or
            ``correlated_external_load`` that the operator refuses (``body_id`` not an integer (N,) or (nenv, N)
            table, tables of different lengths, a negative group on an active slot) raises an OptionsError
            naming the term and the constant (``term_state.CONSTANT_CHECKS``).
        NotImplementedError
            ``resident_mocap_sequence`` on a device other than ``"simulator"``, a load term on
            ``"trainium"``, or a ``maximal`` population without joints on ``"trainium"``; with
            ``integrator="implicitfast"``, a model whose velocity derivative that step cannot build (damped
            slack cables, fluid forces with passive forces on, and the other refusals of the loader's
            implicitfast check). A model loaded by the Sim with these Options was checked already; this covers
            an engine ``Model`` given to the Sim and Options attached later.
        UnsupportedSettingError
            ``body_override`` on a device other than ``"cpu"`` for a model with gravity compensation or
            fluid forces (also a NotImplementedError).
        """
        extensions, initial, declared, finish = [], {}, [], None
        if self.integrator == 'implicitfast':
            # The loader checks the integrator the constructor's Options name; an engine Model given to the Sim,
            # or Options attached later, reach the implicitfast step unchecked, so it is checked here.
            from neuron_sim.rigid.integrators.integrate_implicit.static import check_supported as check_implicit

            check_implicit(self._configure(sim._model))
        if self.maximal is not None:
            bodies = self.maximal
            if np.ndim(bodies.xpos) != 3 or np.shape(bodies.xpos)[::2] != (sim._data.nenv, 3):
                raise OptionsError(f'rigid Options.maximal: xpos must be (environment, body, 3) with environment '
                                   f'{sim._data.nenv}, got shape {np.shape(bodies.xpos)}')
            item = step_maximal_joint.extension(np.shape(bodies.xpos)[1], bodies.joints)
            gravity = bodies.gravity
            if gravity is None:
                gravity = sim._model.opt.gravity
            arrays = step_maximal_joint._arrays(sim._data, item, dict(
                xpos=bodies.xpos, xquat=bodies.xquat, velocity=bodies.velocity, omega=bodies.omega,
                mass=bodies.mass, inertia=bodies.inertia, force=bodies.force, torque=bodies.torque,
                gravity=gravity, beta=bodies.beta, active=bodies.active, fixed=bodies.fixed,
                kinematic=bodies.kinematic))
            if not (arrays[step_maximal_joint._port('mass')] >= 0).all():
                raise OptionsError('rigid Options.maximal: mass must be nonnegative')
            if sim._adapter:
                resident, constants = step_maximal_joint.resident_extension(
                    self._configure(sim._model), item, sim._data.nenv)
                extensions.append(resident)
                initial.update(arrays, **constants)
                fixed = (set(arrays) | set(constants)) - set(map(step_maximal_joint._port, step_maximal_joint._UPDATES))

                def finish(sim):
                    sim._data.spare['external'].difference_update(fixed)
            else:
                extensions.append(item)
                initial.update(arrays)
            declared.extend((spec, spec.name.removeprefix('maximal_')) for spec in item.state)
        if self.body_override is not False:
            consumers = record_consumers(sim._model)
            if sim._device != 'reference' and consumers:
                from neuron_sim.errors import UnsupportedSettingError

                raise UnsupportedSettingError(
                    f'rigid body_override: this model has {" and ".join(consumers)}, whose kernels on device '
                    f'"{_DEVICE_NAMES.get(sim._device, sim._device)}" take the model\'s body mass and inertia, '
                    'not the per-environment records; '
                    'use device "cpu", where they follow the records')
            item = step_physics_hooks.body_override()
            extensions.append(item)
            given = self.body_override if isinstance(self.body_override, Mapping) else {}
            _check_records(given, 'rigid Options.body_override: body_override', OptionsError)
            initial.update(model_overrides(sim._model, sim._data.nenv, sim._data.dtype, set(OVERRIDES) - set(given)))
            initial.update(given)
            declared.extend((spec, spec.name) for spec in item.state)
        resolved = attach.resolve(self.topic, OPERATORS, self.terms)
        repeated = [name for name, count in Counter(name for name, _, _ in resolved).items() if count > 1]
        if repeated:
            raise OptionsError(f'rigid Options.terms: term {", ".join(repeated)} is named twice; give one ops.Use '
                               'with all '
                               'its events (two copies would share one history and both run every step)')
        if sim._device != 'sim' and any(name == 'resident_mocap_sequence' for name, _, _ in resolved):
            raise NotImplementedError(f'rigid term resident_mocap_sequence: no entry on device {sim._device!r}; '
                                      'it runs on device "simulator"')
        # the event and slot tables are checked by name before they size the term state below
        for name, _, constants in resolved:
            if name in term_state.CONSTANT_CHECKS:
                term_state.CONSTANT_CHECKS[name](sim, self, constants)
        carried = [(name, constants) for name, _, constants in resolved if name in term_state.CARRIED]
        if carried:
            state = {}
            for name, constants in carried:
                state.update(term_state.CARRIED[name](sim._model, sim._data.nenv, sim._data.dtype, constants))
            item = term_state.extension(spec for spec, _ in state.values())
            extensions.append(item)
            initial.update((name, value) for name, (_, value) in state.items())
            declared.extend((spec, spec.name) for spec in item.state)
        kinds = {'real': np.dtype(sim._data.dtype), 'bool': np.dtype(np.bool_), 'uint32': np.dtype(np.uint32),
                 'uint64': np.dtype(np.uint64)}
        fields = {name: (layout.field_shapes(spec, sim._model)[0], kinds[spec.kind]) for spec, name in declared}
        direct = frozenset(name for spec, name in declared if spec.name == name)
        return Attachment(solver=Solver(sim, self, fields=fields, direct=direct), extensions=tuple(extensions),
                          initial=initial, prepare=None if self.integrator is None else self._configure,
                          finish=finish)


def _check_records(values, what, error=None):
    """Refuse per-environment body records that are not physical, before they reach any device.

    ``body_mass``, ``body_ipos`` and ``body_inertia`` must be finite; ``body_mass`` must be nonnegative;
    each ``body_inertia`` tensor must be symmetric and its principal moments must keep the triangle
    inequality (which also makes them nonnegative). Symmetry is held to ``32 * eps`` and the triangle
    inequality to ``64 * eps`` of the tensor's largest entry, the tolerances ``ns.randomize`` applies to
    the model's own records. A value that is not numeric or has an unexpected layout is left to the shape
    and dtype checks.

    Raises
    ------
    InvalidArgumentError
        A record is not physical; the message names the first bad environment and body (also a ValueError).
        ``error`` replaces it when given: ``OptionsError`` for ``Options.body_override``.
    """
    from neuron_sim.errors import InvalidArgumentError

    error = InvalidArgumentError if error is None else error

    for name in OVERRIDES:
        if name not in values:
            continue
        try:
            array = np.asarray(values[name])
            dtype = array.dtype if array.dtype.kind == 'f' else np.dtype(np.float64)
            array = np.asarray(array, np.float64)
        except (TypeError, ValueError):
            continue
        tail = {'body_mass': (), 'body_ipos': (3,), 'body_inertia': (3, 3)}[name]
        if array.ndim < len(tail) + 1 or array.shape[array.ndim - len(tail):] != tail:
            continue
        axes = tuple(range(array.ndim - len(tail), array.ndim))
        finite = np.isfinite(array).all(axis=axes) if axes else np.isfinite(array)
        bad, reason = ~finite, 'is not finite'
        if name == 'body_mass' and finite.all():
            bad, reason = array < 0, 'is negative'
        if name == 'body_inertia' and finite.all():
            tol = 32 * np.finfo(dtype).eps
            scale = np.max(np.abs(array), axis=(-2, -1), keepdims=True)
            unit = array / np.where(scale > 0, scale, 1)
            symmetric = (np.abs(unit - np.swapaxes(unit, -1, -2)) <= tol).all(axis=(-2, -1))
            moments = np.linalg.eigvalsh(0.5 * (unit + np.swapaxes(unit, -1, -2)))
            bad = (~symmetric | (moments[..., 2] > moments[..., 0] + moments[..., 1] + 2 * tol)
                   | (moments[..., 0] < -2 * tol))
            reason = 'is not symmetric or its principal moments break the triangle inequality'
        if not bad.any():
            continue
        where = [int(i) for i in np.argwhere(bad)[0]]
        place = f'env {where[0]} body {where[1]}' if len(where) == 2 else f'index {tuple(where)}'
        raise error(f'{what}: {name} of {place} {reason} ({int(bad.sum())} bad record(s)); '
                    'body records must be physical')


def model_overrides(model, nenv=1, dtype=np.float32, names=None):
    """The starting body tables of ``Options(body_override=True)``, one copy per environment.

    Parameters
    ----------
    model : Model
        The engine model whose ``body_mass``, ``body_ipos``, ``body_iquat`` and ``body_inertia`` are read.
    nenv : int, optional
        Number of environments (default 1).
    dtype : dtype, optional
        Floating dtype of the arrays (default float32).
    names : collection of str, optional
        The tables to return, out of ``body_mass``, ``body_ipos`` and ``body_inertia``; None (default)
        returns all three.

    Returns
    -------
    dict of str to ndarray
        ``body_mass`` ``(nenv, nbody)``, ``body_ipos`` ``(nenv, nbody, 3)`` and ``body_inertia``
        ``(nenv, nbody, 3, 3)``, the full central inertia tensor in the body frame. The arrays are new
        and writable.
    """
    if names is None:
        names = OVERRIDES
    dtype = np.dtype(dtype)
    values = {}
    if 'body_mass' in names:
        values['body_mass'] = np.asarray(model.body_mass, dtype)
    if 'body_ipos' in names:
        values['body_ipos'] = np.asarray(model.body_ipos, dtype)
    if 'body_inertia' in names:
        rotation = quat_to_mat(np.asarray(model.body_iquat, dtype))
        principal = np.asarray(model.body_inertia, dtype)
        values['body_inertia'] = (rotation * principal[..., None, :]) @ rotation.swapaxes(-1, -2)
    return {name: np.broadcast_to(value, (nenv, *value.shape)).astype(dtype) for name, value in values.items()}


class Solver(attach.Solver):
    """Handle of the attached rigid topic: maximal-body state, per-environment body records, load-term history.

    ``read`` and ``write`` take the maximal-body names without their batch prefix (``xpos``,
    ``force``, ...), the body-override names (``body_mass``, ``body_ipos``, ``body_inertia``) and the
    history fields of the switched-on load terms (``<term>_<field>``, ``neuron_sim.rigid.wiring.term_state``),
    the step counter ``<term>_step`` of the step-indexed terms included.
    Writes replace the whole batch; maximal bodies accept loads, ``beta`` and masks only. ``reset``
    restores the selected environments with their declared state, load-term history included, and
    adds one to their ``correlated_external_load_episode`` (a new random episode). ``check_configure``
    makes ``sim.configure`` refuse new term constants that change the event, slot or group count the term
    history was sized with at attach.

    ``Options.attach`` builds the handle; reach it with ``sim.solver('rigid')``.

    Parameters
    ----------
    sim : Sim
        The simulation the topic is attached to.
    options : Options
        The rigid options that were attached.
    fields : mapping, optional
        ``{name: (shape, dtype)}`` of the fields ``read`` and ``write`` accept.
    direct : collection of str, optional
        The field names stored under their own name in the batch (body overrides and load-term
        history); the others are maximal-body fields.
    """

    topic = 'rigid'
    OPERATORS = OPERATORS
    # {term: check(sim, options, constants)}: the constant checks of check_constants (attach and Sim.configure).
    CONSTANT_CHECKS = term_state.CONSTANT_CHECKS

    def __init__(self, sim, options, *, fields=None, direct=OVERRIDES):
        super().__init__(sim, options)
        self.fields = dict(fields or {})
        self._direct = frozenset(direct)

    def check_configure(self, name, current, constants):
        """Refuse new constants of an attached load term that would change the size of one of its term fields.

        ``Sim.configure`` calls it before it stores the new constants. The history of ``impulse_envelope``
        (one entry per event) and of ``correlated_external_load`` (one entry per slot and per group) is sized
        when the topic is attached (``term_state.TERM_SIZES``), so a new ``body_id`` or ``group_id`` must keep
        the event, slot and group count; a new value with the same count is accepted.

        Parameters
        ----------
        name : str
            Operator name of the term.
        current : mapping
            The term's constants in force.
        constants : mapping
            The new values given to ``sim.configure``.

        Raises
        ------
        OptionsError
            A new value changes the length of a term field.
        """
        merged = {**current, **constants}
        resized = []
        for field, (constant, unit, size) in term_state.TERM_SIZES.get(name, {}).items():
            if constant not in constants or field not in self.fields:
                continue
            try:
                new = size(merged)
            except (IndexError, TypeError, ValueError):
                # a value that cannot be sized is left to the operator's own checks at the step
                continue
            attached = int(self.fields[field][0][0])
            if new != attached:
                resized.append(f'{constant} gives {new} {unit}, attached with {attached}')
        if resized:
            from neuron_sim.errors import OptionsError

            raise OptionsError(f'{name}: {"; ".join(resized)}. The term history is sized when the topic is '
                               'attached; attach the term again with the new value')

    def _groups(self, names):
        unknown = sorted(set(names) - set(self.fields))
        if unknown:
            attached = ', '.join(self.fields) or 'none'
            raise ValueError(f'rigid solver: no field {", ".join(unknown)}; attached fields: {attached}')
        overrides = [name for name in names if name in self._direct]
        return [name for name in names if name not in self._direct], overrides

    def read(self, *fields, env_ids=None):
        """Return a copy of attached rigid fields.

        Parameters
        ----------
        *fields : str
            Field names out of ``self.fields``; none reads them all.
        env_ids : sequence of int, optional
            Environments to read; None (default) reads all.

        Returns
        -------
        dict of str to ndarray
            Each field, environment axis first.

        Raises
        ------
        ValueError
            A name is not an attached field.
        """
        names = fields or tuple(self.fields)
        maximal, overrides = self._groups(names)
        state = {}
        if maximal:
            state.update(step_maximal_joint.read_state(self._sim))
        if overrides:
            snapshot = step_extension.read_state(self._sim)
            state.update((name, snapshot[name]) for name in overrides)
        if env_ids is None:
            return {name: state[name] for name in names}
        ids = self._sim._env_ids(env_ids)
        return {name: state[name][ids] for name in names}

    def write(self, env_ids=None, **fields):
        """Replace attached rigid fields of the whole batch for the following steps.

        Parameters
        ----------
        env_ids : None
            Must be None: a write replaces every environment.
        **fields : ndarray
            New values by field name. Maximal bodies accept ``force``, ``torque``, ``gravity``,
            ``beta``, ``active``, ``fixed``, ``kinematic`` and ``lock`` only; body overrides and
            load-term history take arrays of the field's full shape and dtype.

        Raises
        ------
        NotImplementedError
            ``env_ids`` is given.
        ValueError
            A name is not an attached field, a maximal-body name is not an input, an array has
            the wrong shape or dtype, or a body record is not physical (InvalidArgumentError: a value is
            not finite, a mass is negative, or an inertia is not symmetric or breaks the triangle
            inequality); nothing is written then.
        TypeError
            A maximal-body mask is not boolean.
        """
        if env_ids is not None:
            raise NotImplementedError('rigid solver: write replaces the whole batch; env_ids is not available')
        maximal, overrides = self._groups(fields)
        _check_records({name: fields[name] for name in overrides if name in OVERRIDES}, 'rigid solver')
        # check every override and history array before the maximal inputs are stored, so a refused write
        # changes nothing (the maximal inputs are checked by set_inputs before it stores them)
        nenv = self._sim._data.nenv
        for name in overrides:
            tail, dtype = self.fields[name]
            shape, value = (nenv, *tail), fields[name]
            if not isinstance(value, np.ndarray) or value.shape != shape or value.dtype != dtype:
                raise ValueError(f'{name}: expected shape {shape} and dtype {np.dtype(dtype)}')
        if maximal:
            step_maximal_joint.set_inputs(self._sim, **{name: fields[name] for name in maximal})
        if overrides:
            attach.write_state(self._sim, **{name: fields[name] for name in overrides})

    def reset(self, env_ids=None):
        """Restore environments to their initial state, declared rigid state and load-term history included.

        Each reset environment also starts a new ``correlated_external_load`` episode: its episode number
        is the one before the reset plus one. A plain ``sim.reset`` restores the same history but puts the
        episode number back to its attach value, so that term repeats its attach episode.

        Parameters
        ----------
        env_ids : sequence of int, optional
            Environments to reset; None (default) resets all.
        """
        episodes = [name for name in term_state.EPISODES if name in self.fields]
        if episodes:
            numbers = self.read(*episodes)
        step_extension.reset(self._sim, env_ids)
        if episodes:
            ids = self._sim._env_ids(env_ids)
            for number in numbers.values():
                number[ids] += 1
            attach.write_state(self._sim, **numbers)
