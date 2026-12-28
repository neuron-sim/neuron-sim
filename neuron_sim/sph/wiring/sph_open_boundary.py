"""Outlets and inlets after every step: the ``after`` row of ``sph_open_boundary``.

``Options(inlets=...)`` gives the outlet ``planes``, the inlet ``samples`` and the birth ``rate``
and declares the state ``inlet_budget`` and ``inlet_cursor`` (E, I). Particles past a plane are
removed and free slots receive new particles copied from the samples, with fresh ids from
``next_id``. A new particle takes each of ``temperature``, ``smoothing_length``, ``material_id``
and ``material_params`` that the samples leave out from the first valid particle of its environment
in ``Options.state`` (``BIRTH_FIELDS``, ``template``), never from the slot it fills: a slot that a
tool emptied holds material -1 and zero smoothing length. A slot that receives a new particle
starts at ``generation`` 0 and a slot that is emptied and not refilled holds ``generation`` -1,
the value of a vacant slot. Born and emptied slots also start with zero periodic ``crossings``. The
particle fields (``pos``, ``vel``, ``mass``, ``valid``, ``particle_id``, ``generation``,
``crossings``, ``next_id``, every sampled field and, in born slots, the unsampled ``BIRTH_FIELDS``) are
written by the glue in one ``sim.solver('sph').write`` call, which checks particle identity; the row
writes ``inlet_budget`` and ``inlet_cursor``. The fluxes in and out are returned.

Declared per-particle term state that the operator does not carry is reset in the same write
(``wiring._carry``): a born particle starts with zero ledgers, the identity ``conformation`` and
``history_material`` -1; a slot emptied and not refilled holds zero (``history_material`` -1).
A valid particle the step leaves out (a non-finite position, velocity or mass, or a mass that is not
positive) is left out here as well (``run``): it keeps its slot and every field, is never removed, and
no new particle is born into its slot, while the other particles and environments are processed as usual.
Term state without a value for a new particle (``concentration``, ``component_mass``,
``enthalpy``, ``conductivity_tensor``) is refused by ``Options.attach``; ``sph_open_enthalpy``
carries ``concentration`` and its ledgers.
"""

from functools import partial

import numpy as np

from neuron_sim import ops
from neuron_sim.sph.wiring import _carry

__all__ = ['BIRTH_FIELDS', 'PARTICLE', 'commit', 'entry', 'records', 'run', 'strays', 'template']

PARTICLE = ('pos', 'vel', 'mass', 'valid', 'particle_id')

# Per-particle step fields every present particle needs; a new particle takes each one its inlet
# samples leave out from ``template``.
BIRTH_FIELDS = ('temperature', 'smoothing_length', 'material_id', 'material_params')


def template(initial):
    """``BIRTH_FIELDS`` of the first valid particle of every environment of the snapshot ``initial``, as copies.

    Returns ``{name: (E, ...)}``. An environment without a valid particle gives the values of its
    slot 0; ``Options.attach`` refuses inlet samples that leave a field out in that case.
    """
    valid = np.asarray(initial.valid, bool)
    rows, first = np.arange(len(valid)), valid.argmax(axis=1)
    return {name: np.array(np.asarray(getattr(initial, name))[rows, first]) for name in BIRTH_FIELDS}


def strays(state):
    """(E, N) valid particles the step leaves out: a non-finite ``pos``, ``vel`` or ``mass``, or ``mass <= 0``."""
    pos, vel, mass = (np.asarray(state[name]) for name in ('pos', 'vel', 'mass'))
    live = np.isfinite(pos).all(axis=-1) & np.isfinite(vel).all(axis=-1) & np.isfinite(mass) & (mass > 0)
    return np.asarray(state['valid'], bool) & ~live


def run(operator, state, planes, samples, rate, dt, budget, cursor, next_id, *, device, **options):
    """The open-boundary operator ``operator`` on ``state`` on ``device`` (the Sim's: on ``"cpu"`` its NumPy
    reference, on ``"simulator"`` and ``"trainium"`` its kernel), leaving out the ``strays`` particles.

    Without such a particle this is one call for the batch. Otherwise the batch is processed one environment
    at a time, each on a view without its stray slots, and the results are scattered back: a stray slot keeps
    its state, is not removed and receives no new particle. Free slots are still filled in ascending order, so
    an environment without a stray particle gets exactly the batch result.
    """
    launch = partial(ops.run, operator, device=device)
    stray = strays(state)
    if not stray.any():
        return launch(state, planes, samples, rate, dt, budget, cursor, next_id, **options)
    nenv, capacity = stray.shape
    budget = np.asarray(budget)
    rate = np.broadcast_to(np.asarray(rate), budget.shape)
    dt = np.broadcast_to(np.asarray(dt), (nenv,))
    cursor, next_id = np.asarray(cursor), np.asarray(next_id)
    rows = []
    for env in range(nenv):
        keep = np.flatnonzero(~stray[env])
        view = {name: np.asarray(field)[env:env + 1, keep] for name, field in state.items()}
        rows.append((keep, launch(view, planes, {name: np.asarray(record)[env:env + 1]
                                                 for name, record in samples.items()},
                                  rate[env:env + 1], dt[env:env + 1], budget[env:env + 1],
                                  cursor[env:env + 1], next_id[env:env + 1], **options)))
    first = rows[0][1]
    result = {}
    for key, value in first.items():
        if key == 'state':
            continue
        value = np.asarray(value)
        if key in ('removed', 'inlet'):
            full = np.full((nenv, capacity), -1 if key == 'inlet' else 0, value.dtype)
            for env, (keep, row) in enumerate(rows):
                full[env, keep] = np.asarray(row[key])[0]
            result[key] = full
        else:
            result[key] = np.concatenate([np.asarray(row[key]) for _, row in rows])
    updated = {}
    for name in first['state']:
        field = np.array(state[name], copy=True)
        for env, (keep, row) in enumerate(rows):
            field[env, keep] = np.asarray(row['state'][name])[0]
        updated[name] = field
    result['state'] = updated
    return result


def records(samples, state):
    """Inlet samples in the dtype of the matching state field."""
    return {name: np.asarray(value, state[name].dtype) for name, value in samples.items()}


def commit(solver, result, names):
    """Write the particle fields ``names``, ``generation`` and ``next_id`` of an open-boundary result; cursor as int32.

    A slot born this call (``result['inlet'] >= 0``) starts at generation 0; a slot removed and not
    refilled gets -1; every other slot keeps its generation. Inlet samples that carry
    ``generation`` are written as sampled. A born slot takes each of ``BIRTH_FIELDS`` missing from
    ``result['state']`` from ``solver.inlet_defaults`` (``template`` of ``Options.state``), so it
    never keeps the material or smoothing length of the slot it fills. Born and emptied slots get
    zero ``crossings``, so a new particle does not inherit the periodic box count of the old one.
    Declared per-particle term fields not in ``result['state']`` are reset in born and emptied slots
    (``wiring._carry``).
    """
    updated = {name: result['state'][name] for name in names}
    born = result['inlet'] >= 0
    emptied = np.asarray(result['removed'], bool) & ~born
    if 'generation' not in updated:
        generation = solver.read('generation')['generation']
        updated['generation'] = np.where(born, 0, np.where(emptied, -1, generation)).astype(generation.dtype)
    if 'crossings' not in updated and (born.any() or emptied.any()):
        crossings = solver.read('crossings')['crossings']
        updated['crossings'] = np.where((born | emptied)[..., None], 0, crossings).astype(crossings.dtype)
    unsampled = [name for name in BIRTH_FIELDS if name not in result['state']]
    if unsampled and born.any():
        current, defaults = solver.read(*unsampled), solver.inlet_defaults
        for name in unsampled:
            field = current[name]
            mask = born.reshape(born.shape + (1,) * (field.ndim - 2))
            updated[name] = np.where(mask, np.expand_dims(defaults[name], 1), field).astype(field.dtype)
    terms = _carry.declared(solver, skip=result['state'].keys())
    if terms and (born.any() or emptied.any()):
        updated.update(_carry.renew(_carry.vacate(solver.read(*terms), emptied), born))
    solver.write(**updated, next_id=result['next_id'])
    result['cursor'] = result['cursor'].astype(np.int32)
    return result


def entry(sim, budget, cursor, dt):
    """Remove outflow and add inflow for one step ``dt`` (E,) on the particles the step left; one call for the batch."""
    solver = sim.solver('sph')
    inlets = solver.options.inlets
    samples = dict(inlets['samples'])
    booked = sorted(samples.keys() & {'heat_capacity', 'concentration'})
    if booked:
        raise ValueError(f'sph_open_boundary: inlet samples {", ".join(booked)} are carried by sph_open_enthalpy')
    names = PARTICLE + tuple(name for name in samples if name not in PARTICLE)
    state = solver.read(*names)
    next_id = solver.read('next_id')['next_id']
    result = run('sph_open_boundary', state, inlets['planes'], records(samples, state), inlets['rate'], dt, budget,
                 cursor.astype(np.int64), next_id, device=sim._device)
    return commit(solver, result, names)
