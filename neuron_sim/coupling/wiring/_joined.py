"""Shared pieces of the terms of joined links: the state of the attached cable, cloth, PBD and MPM topics.

The cable side is the last committed cable snapshot. A cable node is named by its flat slot (cable * capacity +
node) or, for one cable, by its live slots in slot order. Nodal inverse masses come from the bound frame,
moved onto the committed grid by node identity; loads go to the bound frame for the coming step. The cable
node temperature is the cable's own ``cable_node_temperature``, the cloth temperature the cloth's own
``cloth_temperature`` and the PBD temperature the carried PBD field ``thermal_temperature``. The MPM side is the
attached frame; the environments whose grids share an origin and a spacing go to an MPM operator in one call.
Operators that take MPM grid nodes or stencils get the trilinear stencil of the frame's grid at the current
positions, and a grid formed from the particles by the MPM particle-grid transfer that starts the MPM step.
An environment whose cable diverged passes through every joined term with the cable unchanged (:func:`diverged`).
"""

from collections.abc import Mapping

import numpy as np

from neuron_sim import ops
from neuron_sim.runtime import attach
from neuron_sim.runtime.plan import StepExtension, declarations


def flat(array):
    """A cable grid field (env, cable, node, ...) as (env, cable * node, ...)."""
    array = np.asarray(array)
    return array.reshape(array.shape[0], -1, *array.shape[3:])


def attached(solver):
    """The link of the attached coupling ``solver`` that has a coupling step, as ``'a-b'`` for an error
    message; a coupling whose links all join attached topics has none."""
    return '-'.join(solver.pair) if solver.pair else 'only links that join attached topics'


def committed(sim):
    """The last committed snapshot of the attached cable, every field."""
    return sim.solver('cable').committed()


def live(snapshot):
    """(env, cable * capacity) bool: the flat slots that hold a node."""
    return flat(snapshot['node_id']) >= 0


def diverged(sim):
    """(env,) bool: the environments whose cable diverged (``sim.solver('cable').diverged()``: a NaN or an Inf
    in the last commit or in an added cable field such as ``cable_node_temperature``).

    Every joined term with the cable passes such an environment through unchanged: its operator sees a finite
    stand-in for that row (:func:`stand_in`) with every cable node held, the other topic of the row keeps its
    values (:func:`keep`), the cable of the row keeps its temperatures and takes no load, and a term whose state
    or rigid load the link keeps keeps its state and adds no load. When every environment diverged the term does
    not run. ``Sim.reset`` of the environment recovers it.
    """
    return np.asarray(sim.solver('cable').diverged(), bool)


def stand_in(value, bad):
    """A finite stand-in for the rows ``bad`` ((env,) bool) of ``value`` (an array with the environment axis
    first, or a mapping of such arrays): a copy whose rows ``bad`` are the first row not in ``bad``. The operators
    refuse a non-finite input for the whole batch; what they compute on a stand-in row is not used. ``value``
    itself when no row is bad. Needs a row not in ``bad``."""
    bad = np.asarray(bad, bool)
    if not bad.any():
        return value
    if isinstance(value, Mapping):
        return {name: stand_in(item, bad) for name, item in value.items()}
    value = np.array(value, copy=True)
    value[bad] = value[np.flatnonzero(~bad)[0]]
    return value


def keep(new, old, bad):
    """``new`` with the rows ``bad`` ((env,) bool) taken from ``old`` (environment axis first, or a scalar such as
    0), in the dtype of ``new``; ``new`` itself when no row is bad."""
    bad = np.asarray(bad, bool)
    if not bad.any():
        return new
    new = np.array(new, copy=True)
    old = np.broadcast_to(np.asarray(old, new.dtype), new.shape)
    new[bad] = old[bad]
    return new


def check_slots(what, snapshot, slots, active=True):
    """Refuse flat cable node slots outside the grid, or without a node in an environment where ``active``
    ((env, row) or broadcast) holds. ``slots`` is (row, k) or (env, row, k)."""
    mask = live(snapshot)
    slots = np.asarray(slots)
    if slots.dtype.kind not in 'iu' or np.any(slots < 0) or np.any(slots >= mask.shape[1]):
        raise ValueError(f'{what}: cable node slots must be integers below ncable * capacity ({mask.shape[1]})')
    nenv = len(mask)
    slots = np.broadcast_to(slots, (nenv, *slots.shape[-2:]))
    used = np.broadcast_to(active, slots.shape[:2])
    held = mask[np.arange(nenv)[:, None, None], slots].all(axis=-1)
    if np.any(used & ~held):
        env, row = np.argwhere(used & ~held)[0]
        raise ValueError(f'{what}: row {row} of environment {env} names a cable slot that holds no node')


def inverse_mass(sim, snapshot):
    """(env, cable, node) nodal inverse masses of the bound frame on the grid of ``snapshot``; zero where the
    bound frame holds no node of the same identity."""
    solver = sim.solver('cable')
    name = attach.field(sim, 'cable', 'controls')
    # on trainium the bound frame is in the resident batch: copied from the device, as the cable's ``load`` does
    controls = sim.read(name)[name] if sim._adapter else getattr(sim._data, name)
    out = np.zeros(snapshot['node_id'].shape, controls.dtype)
    return solver.remap(controls[..., 0], solver.bound_ids(), snapshot['node_id'], out)


def load(sim, snapshot, force):
    """Add nodal ``force`` (env, cable, node, 3) on the grid of ``snapshot`` to the bound frame, for the coming
    step only."""
    sim.solver('cable').load(snapshot['node_id'], force=np.asarray(force, np.float32))


def chain(snapshot, cable):
    """The live node slots of cable slot ``cable`` in slot order, (env, capacity), padded with the last live
    slot, and the live count per environment."""
    ids = np.asarray(snapshot['node_id'])
    if not 0 <= int(cable) < ids.shape[1]:
        raise ValueError(f'cable slot {cable} outside the grid ({ids.shape[1]} cables)')
    ids = ids[:, int(cable)]
    count = (ids >= 0).sum(axis=1)
    order = np.argsort(ids < 0, axis=1, kind='stable')
    index = np.minimum(np.arange(ids.shape[1]), np.maximum(count - 1, 0)[:, None])
    return np.take_along_axis(order, index, axis=1), count


def node_temperature(sim, what):
    """(env, cable, node) node temperatures the attached cable keeps."""
    solver = sim.solver('cable')
    if 'cable_node_temperature' not in solver.fields:
        raise ValueError(f'{what}: the cable keeps node temperatures (cable_node_temperature) only with one of its '
                         'thermal terms switched on; attach ns.cable.Options(terms=...) with such a term and '
                         "state={'cable_node_temperature': ...}")
    return solver.read('cable_node_temperature')['cable_node_temperature']


def write_node_temperature(sim, temperature):
    attach.write_state(sim, **attach.qualified(sim, 'cable', {'cable_node_temperature': temperature}))


def cloth_temperature(sim, what):
    """(env, node) temperatures the attached cloth keeps."""
    solver = sim.solver('cloth')
    if 'cloth_temperature' not in solver.fields:
        raise ValueError(f'{what}: the cloth keeps cloth_temperature only with one of its thermal terms switched on; '
                         "attach ns.cloth.Options(terms=...) with such a term and fields={'cloth_temperature': ...}")
    return solver.read('cloth_temperature')['cloth_temperature']


def cloth_force(sim, what):
    """The cloth's ``cloth_applied_force`` accumulator of the coming step."""
    solver = sim.solver('cloth')
    if 'cloth_applied_force' not in solver.fields:
        raise ValueError(f'{what}: the cloth takes added node forces (cloth_applied_force) only with one of its load '
                         'terms switched on; attach ns.cloth.Options(terms=...) with such a term')
    return solver.read('cloth_applied_force')['cloth_applied_force']


def cloth_present(state):
    """(env, node) bool: the cloth node slots below each environment's live ``count``."""
    return np.arange(state['position'].shape[1]) < np.asarray(state['count']).reshape(-1, 1)


def declared(sim, topic, name, stage=None):
    """Whether the step declares the state field ``name`` of ``topic`` (under its batch name, :func:`attach.field`).
    Usable from a ``finish`` of ``Sim.attach``, before the topics' handles are reachable.

    A name only one topic declares is not qualified, so another topic's field of that name would match; with
    ``stage`` only a field whose ``FieldSpec.stage`` is ``stage`` counts (every MPM frame field has stage
    ``'mpm'``, so an FEM ``temperature`` is not taken for the MPM one)."""
    stored = attach.field(sim, topic, name)
    return any(spec.name == stored and (stage is None or spec.stage == stage)
               for item in declarations(sim._model) if isinstance(item, StepExtension) for spec in item.state)


def _refuse(what, needs, how):
    from neuron_sim.errors import OptionsError

    raise OptionsError(f'coupling Options.terms: {what} needs {needs}; {how}')


def check_cable_temperature(sim, what):
    """Refuse joined term ``what`` at attach when the attached cable keeps no node temperatures
    (``cable_node_temperature``), which :func:`node_temperature` reads at every step."""
    if not declared(sim, 'cable', 'cable_node_temperature'):
        _refuse(what, 'the cable node temperatures (cable_node_temperature)',
                'attach ns.cable.Options(terms=...) with one of its thermal terms and '
                "state={'cable_node_temperature': ...}")


def check_cloth_temperature(sim, what):
    """Refuse joined term ``what`` at attach when the attached cloth keeps no ``cloth_temperature``, which
    :func:`cloth_temperature` reads at every step."""
    if not declared(sim, 'cloth', 'cloth_temperature'):
        _refuse(what, 'the cloth temperatures (cloth_temperature)',
                "attach ns.cloth.Options(terms=...) with one of its thermal terms and fields={'cloth_temperature': ...}")


def check_cloth_force(sim, what):
    """Refuse joined term ``what`` at attach when the attached cloth takes no added node forces
    (``cloth_applied_force``), which :func:`cloth_force` reads and the term adds to at every step."""
    if not declared(sim, 'cloth', 'cloth_applied_force'):
        _refuse(what, 'the cloth added node forces (cloth_applied_force)',
                'attach ns.cloth.Options(terms=...) with one of its load terms (cloth_mass_load with zero density '
                'keeps the field and adds no load)')


def check_mpm_temperature(sim, what):
    """Refuse joined term ``what`` at attach when the attached MPM frame keeps no particle ``temperature`` (an
    added field), which :func:`mpm_frame` reads at every step."""
    if not declared(sim, 'mpm', 'temperature', stage='mpm'):
        _refuse(what, 'the MPM particle temperatures (the added field temperature)',
                'attach ns.mpm.Options(terms=...) with a term that keeps it (mpm_heat_transfer, for one) and give '
                "its initial values in added={'temperature': ...}")


def check_pbd_temperature(sim, what):
    """Refuse joined term ``what`` at attach when the attached PBD carries no node temperatures
    (``thermal_temperature``), which :func:`pbd_temperature` reads after every step."""
    if not declared(sim, 'pbd', 'pbd_thermal_temperature'):
        from neuron_sim.errors import OptionsError

        raise OptionsError(f'coupling Options.terms: {what} needs the PBD node temperatures; give them as '
                           "ns.pbd.Options(carried={'thermal_temperature': ...}). The PBD bodies of a Scene carry "
                           f'none, so {what} does not run in a Scene')


def check_fem_temperature(sim, what):
    """Refuse joined term ``what``, which writes the FEM ``temperature`` after every step, when the attached FEM
    runs ``fem_phase_enthalpy``: that term keeps the temperature in the enthalpy and refuses a temperature
    written alone."""
    from neuron_sim.errors import OptionsError
    from neuron_sim.fem.solver import carries_enthalpy

    if carries_enthalpy(sim._model):
        raise OptionsError(f'coupling Options.terms: {what} writes the FEM temperature after every step, but the FEM '
                           'runs fem_phase_enthalpy, which recovers the temperature from its enthalpy and would '
                           f'overwrite that heat; remove {what} or fem_phase_enthalpy')


def pbd_temperature(sim, what):
    """(env, node) temperatures of the attached PBD nodes."""
    solver = sim.solver('pbd')
    if 'thermal_temperature' not in solver.fields:
        raise ValueError(f'{what}: give the PBD node temperatures as ns.pbd.Options(carried='
                         "{'thermal_temperature': ...})")
    return solver.read('thermal_temperature')['thermal_temperature']


def mpm_frame(sim, what, *names):
    """Fields of the attached MPM frame by name; an added field the frame does not keep is refused."""
    solver = sim.solver('mpm')
    missing = [name for name in names if name not in solver.fields]
    if missing:
        raise ValueError(f'{what}: the MPM frame keeps {", ".join(missing)} only as an added field; attach '
                         'ns.mpm.Options(terms=...) with a term that needs it and give its initial values in '
                         'added={...}')
    return solver.read(*names)


def mpm_grids(sim, grid_position):
    """The node counts of the attached MPM grid and ``(rows, origin, spacing)`` for each set of environments
    whose grids share an origin and a spacing, as tuples of Python numbers."""
    from neuron_sim.mpm.wiring import _thermal

    _, shape = _thermal.grid(sim, grid_position.dtype)
    nenv = len(grid_position)
    geometry = np.array([np.concatenate(_thermal.geometry(grid_position, shape, row)) for row in range(nenv)],
                        grid_position.dtype).reshape(nenv, 6)
    _, group = np.unique(geometry, axis=0, return_inverse=True)
    group = group.reshape(-1)
    groups = []
    for index in range(group.max(initial=-1) + 1):
        rows = np.flatnonzero(group == index)
        groups.append((rows, tuple(map(float, geometry[rows[0], :3])), tuple(map(float, geometry[rows[0], 3:]))))
    return tuple(map(int, shape)), groups


def mpm_material(sim, shape):
    """(env, particle) material index of the attached MPM frame: its added ``material_id``, or 0 for every
    particle when the frame keeps none."""
    solver = sim.solver('mpm')
    if 'material_id' in solver.fields:
        return solver.read('material_id')['material_id']
    return np.zeros(shape, np.int32)


def mpm_stencil(position, valid, origin, spacing, shape):
    """Node index, weight and slot mask of the trilinear stencil of ``position`` (env, point, 3) on one grid."""
    from neuron_sim.mpm.core.mpm_affine_transfer.reference import _stencil

    node, weight, _, _ = _stencil(position, valid, origin, spacing, shape)
    return node.astype(np.int32), weight, weight > 0


def mpm_grid(frame, rows, origin, spacing, shape):
    """Grid mass (env, node) and momentum (env, node, 3) that the particles of the environments ``rows`` deposit
    on their grid, as the particle-grid transfer at the start of the MPM step forms them."""
    mass, momentum = ops.reference('mpm_particle_grid')(
        frame['particle_position'][rows], frame['particle_mass'][rows], frame['particle_velocity'][rows],
        frame['particle_valid'][rows], origin, spacing, shape)
    return mass.reshape(len(rows), -1), momentum.reshape(len(rows), -1, 3)


def mpm_gather(grid_velocity, node, weight, mask, valid, velocity, device):
    """Particle velocities gathered from ``grid_velocity`` by the MPM grid-particle transfer; a particle
    without a stencil weight on the grid keeps its ``velocity``.

    The transfer runs on ``device`` (the Sim's): on ``'reference'`` the NumPy reference of
    ``mpm_grid_to_particle``, on ``'sim'`` and ``'trn'`` its kernel, which has no array-level entry: it is built for
    the grid's node count and the stencil's sizes and launched port by port (:func:`_launch_gather`).
    """
    if device == 'reference':
        gathered = ops.reference('mpm_grid_to_particle')(grid_velocity, node, weight, valid, mask)
    else:
        gathered = _launch_gather(grid_velocity, node, weight, valid, mask, device)
    supported = valid & (mask & (weight > 0)).any(axis=-1)
    return np.where(supported[..., None], gathered, velocity)


def _launch_gather(grid_velocity, node_index, weight, particle_valid, neighbor_valid, device):
    """``mpm_grid_to_particle`` on ``device``: its kernel built for (node, particle, neighbor) sizes and launched with
    ``ops.launch`` on the ports the kernel reads; (env, particle, 3) in the dtype of ``grid_velocity``."""
    from neuron_sim.ops import adapters

    grid_velocity = np.asarray(grid_velocity)
    nenv, nparticle, nneighbor = np.shape(weight)
    if not nenv or not nparticle:
        return np.zeros((nenv, nparticle, 3), grid_velocity.dtype)
    kernel = ops.build('mpm_grid_to_particle', nnode=int(grid_velocity.shape[1]), nparticle=int(nparticle),
                       nneighbor=int(nneighbor))
    ports = dict(grid_velocity=grid_velocity, node_index=node_index, weight=weight, particle_valid=particle_valid,
                 neighbor_valid=neighbor_valid)
    reads, _ = adapters.port_names(kernel)
    result = ops.launch(kernel, device=device, **{name: ports[name] for name in reads})['particle_velocity']
    return result.reshape(nenv, nparticle, 3).astype(grid_velocity.dtype)


def fluid_density(fluid, smoothing_length, device):
    """The fluid density the SPH terms of joined links take, (env, particle) in the dtype of ``fluid['pos']``.

    ``fluid`` holds the SPH ``pos``, ``mass``, ``density`` and ``valid``. A row takes the stored density of its
    last SPH step. A row in which a live particle (valid, finite position, finite positive mass) has no
    positive density has had no SPH step since it was attached or reset (the density is zero then); it takes
    the fluid-only density at the current positions with ``smoothing_length``, as the stepped sph-cloth link
    computes it. A valid particle the step leaves out (non-finite position, or a mass that is not finite and
    positive) always has zero stored density and does not make its row stale; a recomputed row leaves out a
    particle with a non-finite position, as the step does.
    """
    pos = np.asarray(fluid['pos'])
    mass = np.asarray(fluid['mass'])
    dtype = pos.dtype
    density = np.asarray(fluid['density'], dtype)
    valid = np.asarray(fluid['valid'], bool)
    placed = np.isfinite(pos).all(axis=-1)
    live = valid & placed & np.isfinite(mass) & (mass > 0)
    stale = np.any(live & ~(density > 0), axis=1)
    if not stale.any():
        return density
    from neuron_sim.coupling.wiring import _carried

    density = density.copy()
    present = valid & placed
    density[stale] = _carried.fluid_density(np.where((valid & ~placed)[..., None], 0, pos)[stale].astype(dtype, copy=False),
                                            mass[stale], present[stale], smoothing_length, device=device)
    return density


def output(result, name):
    """One output of an operator call: a field of the result, or its entry where the call returns a mapping."""
    return result[name] if isinstance(result, Mapping) else getattr(result, name)


def real(value, shape, dtype):
    """``value`` broadcast to ``shape`` in ``dtype``, as a new array."""
    return np.array(np.broadcast_to(np.asarray(value, dtype), shape))


def mask(value, shape):
    """Boolean ``value`` broadcast to ``shape``, as a new array."""
    value = np.asarray(value)
    if value.dtype != np.bool_:
        raise TypeError('expected a boolean mask')
    return np.array(np.broadcast_to(value, shape))
