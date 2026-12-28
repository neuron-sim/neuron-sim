"""History of the rigid load terms between steps, and the layout helpers their glue shares.

Every load term adds its load to ``xfrc_applied`` before each step. ``xfrc_applied`` persists across
steps, so a term that only added its load would add it again on every step. Each term therefore keeps
its previous contribution (and the history its operator feeds back) in declared rigid state, and
treats any other change of ``xfrc_applied`` between steps as an edit of the user's own load.

A load term computes its load from the poses and velocities the step itself starts from: before the
term runs, :func:`at_step_start` runs the passes of the step that place the bodies and give their
velocities (``launcher.kinematics``: kinematics, the centre-of-mass pass and com_vel, on the positions,
velocities, mocap poses and body records as they are now) and hands their fields to the term. The stored
poses of the simulation are those of the last step or forward (one step behind, or zero after a reset)
and are not used; the simulation state is left as it is. On cpu and the simulator the passes run on a copy
of the state; on trainium they run on the resident batch and write scratch storage of it, never its
published fields, so the terms run on every device.

``TERM_STATE`` maps a load term to ``fields(model, nenv, dtype, constants) -> {name: (FieldSpec, initial)}``;
``CARRIED`` is ``TERM_STATE`` plus the other terms with carried state (mocap playback). ``TERM_SIZES`` names the
term fields whose length a constant sets at attach (event, slot and group counts); ``sim.configure`` refuses a
new value that changes it.
:func:`extension` declares the fields of the switched-on terms as rigid state that the step carries
unchanged (``step_extension.carried``): only the terms write them, and no kernel runs for them.

The terms whose schedule is in step indices (``disturbance_event``, ``spatial_load_regions``,
``resident_mocap_sequence``) carry their own step counter ``<term>_step``, a ``uint64`` per environment
that starts at 0. The term reads it as the index of the coming step and stores it plus one
(:func:`step_count`). ``sim.reset`` and ``Solver.reset`` put it back to 0 with the rest of the history. The
index is not derived from the simulation time: time adds up in the Sim dtype, and in float32
``rint(time / timestep)`` is off by one after about 10^4 steps.
"""

import functools
import inspect

import numpy as np

from neuron_sim.runtime import attach, step_extension
from neuron_sim.runtime.layout import FieldSpec

__all__ = ['CARRIED', 'EPISODES', 'SEGMENT', 'TERM_SIZES', 'TERM_STATE', 'applied', 'at_step_start', 'body_tables', 'com_motion',
           'extension', 'per_env', 'records', 'start_poses', 'step_count']

SEGMENT = 'rigid_term_state'
EPISODES = ('correlated_external_load_episode',)


def applied(xfrc_applied, previous, load):
    """Replace a term's ``previous`` contribution to ``xfrc_applied`` with ``load``; return ``(total, load)``."""
    return xfrc_applied - previous + load, load


def start_poses(sim, names):
    """Fields ``names`` of the body poses and velocities the current state of ``sim`` gives, as the coming step
    starts from them (``launcher.kinematics``, the values a forward pass gives); ``sim`` is unchanged."""
    from neuron_sim.runtime import launcher

    return launcher.kinematics(sim._model, sim._data, names, device=sim._device)


def records(sim):
    """The per-environment body records the step of ``sim`` uses (``body_override_com_pos.static.records``), read
    from the resident batch on trainium; None when the step uses the model's."""
    from neuron_sim.rigid.core.body_override_com_pos.static import body_records, records as stored

    if not sim._adapter:
        return stored(sim._model, sim._data)
    found = body_records(sim._model, strict=False)
    if found is None:
        return None
    values = sim._read(*found[1])
    return tuple(values[name] for name in found[1])


def body_tables(sim):
    """Each environment's body mass ``(nenv, nbody)`` and central inertia in the body frame ``(nenv, nbody, 3, 3)``.

    With per-environment body records declared (``ns.rigid.Options(body_override=...)`` or ``ns.randomize``
    body mass, centre of mass or inertia), they are the records the step uses; otherwise the model's
    ``body_mass`` and ``body_inertia`` (rotated by ``body_iquat``), the same in every environment.
    """
    from neuron_sim.primitives.vector_math.reference import quat_to_mat

    model, data = sim._model, sim._data
    found = records(sim)
    if found is not None:
        return np.asarray(found[0], data.dtype), np.asarray(found[2], data.dtype)
    rotation = quat_to_mat(np.asarray(model.body_iquat, data.dtype))
    central = (rotation * np.asarray(model.body_inertia, data.dtype)[..., None, :]) @ rotation.swapaxes(-1, -2)
    return (np.broadcast_to(np.asarray(model.body_mass, data.dtype), (data.nenv, model.nbody)),
            np.broadcast_to(central, (data.nenv, *central.shape)))


def at_step_start(entry, *names, bodies=False):
    """``entry`` called with the fields ``names`` of the state the next step starts from (:func:`start_poses`).

    The returned function takes ``sim`` and the other parameters of ``entry``. Its signature says so
    (``sim`` and the parameters of ``entry`` other than ``names``), so the attach check sees which
    constants ``entry`` needs and refuses a missing one when the topic is attached, not at the first step.
    With ``bodies``, ``entry`` also gets ``body_mass`` and ``body_inertia`` from :func:`body_tables`
    (each environment's body records), and the signature leaves both out.
    """
    given = (*names, 'body_mass', 'body_inertia') if bodies else names

    @functools.wraps(entry)
    def run(*, sim, **arguments):
        if bodies:
            arguments['body_mass'], arguments['body_inertia'] = body_tables(sim)
        return entry(**start_poses(sim, names), **arguments)

    parameters = inspect.signature(entry).parameters.values()
    run.__signature__ = inspect.Signature(
        [inspect.Parameter('sim', inspect.Parameter.KEYWORD_ONLY)]
        + [parameter for parameter in parameters if parameter.name not in given and parameter.name != 'sim'])
    return run


def com_motion(cvel, subtree_com, xipos, rootid):
    """World linear velocity of each body's centre of mass and its world angular velocity, ``(nenv, nbody, 3)``.

    ``cvel`` holds angular then linear velocity at the centre of mass of the body's tree
    (``subtree_com`` of ``rootid``); the linear part is moved to ``xipos``.
    """
    angular = cvel[..., :3]
    linear = cvel[..., 3:] + np.cross(angular, xipos - subtree_com[:, rootid])
    return np.ascontiguousarray(linear), np.ascontiguousarray(angular)


def per_env(value, nenv, ndim, dtype=None):
    """``value`` as a ``(nenv, ...)`` array with ``ndim`` axes after the environment axis.

    A value given without the environment axis is the same in every environment.
    """
    array = np.asarray(value) if dtype is None else np.asarray(value, dtype)
    if array.ndim == ndim:
        array = np.broadcast_to(array, (nenv, *array.shape))
    return np.ascontiguousarray(array)


def step_count(step):
    """The step index of each environment and its counter after this step: ``(index, step + 1)``.

    ``step`` is a term's carried ``<term>_step`` counter ``(nenv,)``: the number of steps since attach or
    the environment's last reset. ``index`` is it as int64; the second value is the ``uint64`` counter
    the term stores for the next step.
    """
    step = np.asarray(step, np.uint64)
    return step.astype(np.int64), step + np.uint64(1)


def _field(name, shape, kind, nenv, dtype, value=0):
    kinds = {'real': np.dtype(dtype), 'bool': np.dtype(np.bool_), 'uint32': np.dtype(np.uint32),
             'uint64': np.dtype(np.uint64)}
    return name, (FieldSpec(name, shape, kind, 'pre_step', name), np.full((nenv, *shape), value, kinds[kind]))


def _slots(constants):
    return int(np.shape(constants['body_id'])[-1])


def _groups(constants):
    group_id = np.asarray(constants['group_id'])
    return int(max(group_id.max(), 0)) + 1 if group_id.size else 1


def _event(term):
    def fields(model, nenv, dtype, constants):
        return dict(_field(f'{term}_{part}', (model.nbody, 6), 'real', nenv, dtype) for part in ('user', 'load'))

    return fields


def _load(term):
    def fields(model, nenv, dtype, constants):
        return dict((_field(f'{term}_load', (model.nbody, 6), 'real', nenv, dtype),))

    return fields


def _impulse(model, nenv, dtype, constants):
    slots = _slots(constants)
    return dict((
        _field('impulse_envelope_end', (), 'real', nenv, dtype, -np.inf),
        _field('impulse_envelope_fraction', (slots,), 'real', nenv, dtype),
        _field('impulse_envelope_cancelled', (slots,), 'bool', nenv, dtype),
        _field('impulse_envelope_missed', (slots,), 'bool', nenv, dtype),
        _field('impulse_envelope_load', (model.nbody, 6), 'real', nenv, dtype),
    ))


def _correlated(model, nenv, dtype, constants):
    return dict((
        _field('correlated_external_load_common', (_groups(constants),), 'real', nenv, dtype),
        _field('correlated_external_load_independent', (_slots(constants),), 'real', nenv, dtype),
        _field('correlated_external_load_count', (), 'uint64', nenv, dtype),
        _field('correlated_external_load_episode', (), 'uint32', nenv, dtype),
        _field('correlated_external_load_load', (model.nbody, 6), 'real', nenv, dtype),
    ))


def _counted(term, fields=None):
    """``fields`` of ``term`` (none when None) plus its step counter ``<term>_step``, 0 at attach."""
    def counted(model, nenv, dtype, constants):
        found = {} if fields is None else fields(model, nenv, dtype, constants)
        found.update((_field(f'{term}_step', (), 'uint64', nenv, dtype),))
        return found

    return counted


TERM_STATE = {
    'disturbance_event': _counted('disturbance_event', _event('disturbance_event')),
    'disturbance_envelope': _event('disturbance_envelope'),
    'impulse_envelope': _impulse,
    'correlated_external_load': _correlated,
    'body_drag_view': _load('body_drag_view'),
    'noninertial_frame_load': _load('noninertial_frame_load'),
    'spatial_load_regions': _counted('spatial_load_regions', _load('spatial_load_regions')),
}

CARRIED = {**TERM_STATE, 'resident_mocap_sequence': _counted('resident_mocap_sequence')}

# {term: {field: (constant, unit, size(constants))}}: the term fields whose length the term's constants set at
# attach (axis 0 after the environment axis). ``Solver.check_configure`` refuses new constants that change it.
TERM_SIZES = {
    'impulse_envelope': {'impulse_envelope_fraction': ('body_id', 'events', _slots)},
    'correlated_external_load': {'correlated_external_load_common': ('group_id', 'groups', _groups),
                                 'correlated_external_load_independent': ('body_id', 'slots', _slots)},
}


def _refuse(term, name, message):
    from neuron_sim.errors import OptionsError

    raise OptionsError(f'rigid Options.terms: {term} {name}: {message}')


def _table(term, name, value, nenv, rule=None, *, integer=False):
    """An event or slot table given as (N,) (the same in every environment) or (nenv, N), checked as the term's
    entry and operator take it (``per_env``), returned as (nenv, N)."""
    array = attach.constant('rigid', term, name, value, rule, integer=integer, ndim=(1, 2))
    if array.ndim == 2 and len(array) != nenv:
        kind = 'integer ' if integer else ''
        _refuse(term, name, f'expected {kind}(N,) or ({nenv}, N), got shape {array.shape}')
    return np.broadcast_to(array, (nenv, array.shape[-1]))


def _one_shape(term, tables):
    """Refuse tables (from ``_table``) of different shapes: the operator takes one entry per event or slot."""
    shapes = {name: table.shape[1:] for name, table in tables.items()}
    if len(set(shapes.values())) > 1:
        given = ', '.join(f'{name} {shape[0]}' for name, shape in shapes.items())
        _refuse(term, ', '.join(shapes), f'expected one entry per event or slot in each; got {given}')


def _check_events(term, integer_times):
    """The check of an event term (``disturbance_event``: integer step bounds; ``impulse_envelope``: finite
    times): ``body_id``, ``start`` and ``stop`` are tables of one shape, ``body_id`` integer."""
    def check(sim, options, constants):
        nenv, tables = sim._data.nenv, {}
        if 'body_id' in constants:
            tables['body_id'] = _table(term, 'body_id', constants['body_id'], nenv, integer=True)
        for name in ('start', 'stop'):
            if name in constants:
                tables[name] = _table(term, name, constants[name], nenv,
                                      None if integer_times else attach.FINITE, integer=integer_times)
        _one_shape(term, tables)

    return check


def _check_correlated(sim, options, constants):
    """``correlated_external_load``: ``body_id`` and ``group_id`` integer tables, ``coefficient`` and ``scale``
    real tables, all of one shape; on the active slots (a body in 1..nbody-1 and a nonzero scale) the group is
    >= 0 and the coefficient within [-1, 1], as the operator requires there."""
    term, nenv, tables = 'correlated_external_load', sim._data.nenv, {}
    for name in ('body_id', 'group_id'):
        if name in constants:
            tables[name] = _table(term, name, constants[name], nenv, integer=True)
    for name in ('coefficient', 'scale'):
        if name in constants:
            tables[name] = _table(term, name, constants[name], nenv)
    _one_shape(term, tables)
    if 'body_id' not in tables or 'scale' not in tables:
        return
    active = (tables['body_id'] > 0) & (tables['body_id'] < sim._model.nbody) & (tables['scale'] != 0)
    if 'group_id' in tables:
        attach.constant('rigid', term, 'group_id', tables['group_id'], ('IDs >= 0 on the active slots',
                        lambda group: group >= 0), integer=True, where=active)
    if 'coefficient' in tables:
        attach.constant('rigid', term, 'coefficient', tables['coefficient'], ('values in [-1, 1] on the active '
                        'slots', lambda weight: np.abs(weight) <= 1), where=active)


# {term: check(sim, options, constants)}: the event and slot tables of the load terms, checked when the topic is
# attached (before the term state they size is built) and when Sim.configure changes them.
CONSTANT_CHECKS = {
    'disturbance_event': _check_events('disturbance_event', True),
    'impulse_envelope': _check_events('impulse_envelope', False),
    'correlated_external_load': _check_correlated,
}


def extension(specs):
    """One step extension that carries the given term fields through the step unchanged."""
    return step_extension.carried(SEGMENT, specs)
