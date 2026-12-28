"""Per-plane boundary reactions of the last MPM step: ``sim.query('mpm_boundary_reactions', ...)``.

The step projects the grid velocity on its boundary planes one plane after the other, in plane order,
and keeps only the velocity before the first plane (``free_velocity``) and after the last one
(``grid_velocity``). The operator needs the velocity on both sides of each plane, so this glue
repeats the step's own ``mpm_grid_boundary`` call with one plane enabled at a time, starting from
``free_velocity``; the last snapshot is the velocity after the boundary (the step's
``grid_velocity`` when no velocity term follows the boundary). Impulses, power and moments are then
attributed to particles and materials on the step's stencil. The material of a particle is the
added field ``material_id`` when the frame carries it, else 0. The query is refused after a step
that applied the boundary otherwise: a grid solve with one field per phase (``mpm_multimaterial``,
``mpm_phase_exchange``, ``mpm_porosity_evolution``: the boundary acts on each phase field) or the
velocity term ``mpm_viscous_stress`` (it projects the velocity on the planes a second time). Both operators run on
the Sim's device: their NumPy references on ``'cpu'``; on ``'simulator'`` and ``'trainium'`` their kernels, built for
the grid, the planes and the frame's capacities, launched port by port.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.mpm.wiring import _ports

__all__ = ['run', 'snapshots']


def _name(item):
    return ops.get(item.name if isinstance(item, ops.Use) else item).name


def _refuse_options(options):
    """Refuse the options under which the step did not apply the boundary once to ``free_velocity``."""
    solve = _name(options.grid_solve)
    if solve != 'mpm_grid_update':
        raise NotImplementedError(f'mpm_boundary_reactions: not after grid_solve={solve!r}, which applies the '
                                  'boundary to each phase field; the single free_velocity does not hold them')
    if 'mpm_viscous_stress' in (_name(item) for item in options.velocity_terms):
        raise NotImplementedError("mpm_boundary_reactions: not with velocity_terms 'mpm_viscous_stress', which "
                                  'projects the velocity on the planes a second time')


def _boundary(device):
    """``mpm_grid_boundary`` on ``device``, returning its velocity: the NumPy reference on ``'reference'``, the
    kernel (built for the grid and the planes) on a device."""
    if device == 'reference':
        return lambda *inputs: ops.reference('mpm_grid_boundary')(*inputs)[1]

    def launch(*inputs):
        grid_mass, normal = inputs[1], inputs[4]
        sizes = dict(nnode=grid_mass.shape[1], nplane=normal.shape[-2])
        return _ports.call('mpm_grid_boundary', device, len(grid_mass), sizes, *inputs,
                           velocity=(inputs[2].shape, grid_mass.dtype)).velocity
    return launch


def snapshots(grid_position, grid_mass, free_velocity, point, normal, wall_velocity, distance, friction, enabled,
              device='reference'):
    """Return the grid velocity before and after each plane, both (nenv, nplane, nnode, 3); ``mpm_grid_boundary``
    runs on ``device`` (the Sim's device code)."""
    nplane = normal.shape[-2]
    if not nplane:
        empty = np.zeros((len(grid_mass), 0, *free_velocity.shape[1:]), free_velocity.dtype)
        return empty, empty.copy()
    boundary = _boundary(device)
    velocity = free_velocity
    before, after = [], []
    for plane in range(nplane):
        alone = enabled & (np.arange(nplane) == plane)
        before.append(velocity)
        velocity = boundary(grid_position, grid_mass, grid_mass[..., None] * velocity, point, normal, wall_velocity,
                            distance, friction, alone)
        after.append(velocity)
    return np.stack(before, axis=1), np.stack(after, axis=1)


def run(sim, opt, grid_position, grid_mass, free_velocity, point, normal, wall_velocity, distance, friction,
        enabled, particle_mass, node_index, weight, particle_valid, neighbor_valid, reference=None):
    """Return the operator's ``Reactions``, every field starting with (nenv, nplane).

    ``reference`` is the point moments are taken about, broadcast to (nenv, nplane, 3); the origin
    when omitted.
    """
    solver = sim.solver('mpm')
    _refuse_options(solver.options)
    if 'material_id' in solver.fields:
        material = solver.read('material_id')['material_id']
    else:
        material = np.zeros(particle_valid.shape, np.int32)
    nmaterial = int(material[particle_valid].max(initial=0)) + 1
    device = sim._device
    before, after = snapshots(grid_position, grid_mass, free_velocity, point, normal, wall_velocity, distance,
                              friction, enabled, device)
    dtype = grid_mass.dtype
    if reference is None:
        reference = np.zeros(3, dtype)
    inputs = (grid_position, grid_mass, before, after, wall_velocity[:, :, None, :], np.asarray(reference, dtype),
              dtype.type(opt.timestep), particle_mass, material, node_index, weight, particle_valid, neighbor_valid)
    if device == 'reference':
        return ops.reference('mpm_boundary_reactions')(*inputs, nmaterial)
    return _reactions(device, inputs, nmaterial)


def _reactions(device, inputs, nmaterial):
    """The operator's kernel on ``device`` (built for the frame's capacities, the planes and ``nmaterial``), its
    outputs returned as the reference's ``Reactions``."""
    grid_mass, before, node_index = inputs[1], inputs[2], inputs[9]
    nenv, nplane, nnode = before.shape[:3]
    nparticle, nneighbor = node_index.shape[1:]
    kernel = ops.build('mpm_boundary_reactions', nnode=nnode, nparticle=nparticle, nneighbor=nneighbor,
                       nmaterial=nmaterial, nboundary=nplane)
    dtype, lead = grid_mass.dtype, (nenv, nplane)
    shapes = dict(node_impulse=(nnode, 3), particle_impulse=(nparticle, 3), material_impulse=(nmaterial, 3),
                  unassigned_impulse=(nnode, 3), particle_power=(nparticle,), material_power=(nmaterial,),
                  unassigned_power=(nnode,), reaction_impulse=(3,), force=(3,), torque=(3,), power=())
    # the kernel takes the reference's arrays and broadcasts the wall velocities, reference points and dt itself
    result = _ports.own_batches(kernel, device, nenv, dict(zip(kernel.reads, inputs, strict=True)),
                                **{name: ((*lead, *tail), dtype) for name, tail in shapes.items()})
    Reactions = ops.reference('mpm_boundary_reactions', 'Reactions')
    return Reactions(*(result[name] for name in Reactions._fields))
