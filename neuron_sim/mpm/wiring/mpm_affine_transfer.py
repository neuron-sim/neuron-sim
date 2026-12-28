"""Affine (APIC) particle-grid transfer: ``Options(transfer='mpm_affine_transfer')``.

It keeps the stages of the advance and replaces two transfers. After the deposit, the grid mass and
momentum come from the operator's ``particle_to_grid``, which carries each particle's affine velocity
(the frame's ``affine``, at the start of the step) to the nodes of its trilinear stencil; the stress,
the grid solve and the boundary then run on them. At the gather, the operator's ``grid_to_particle``
fits each active particle's velocity and affine velocity to the final grid velocity (nodes of mass
above the smallest normal number, ``mpm_grid_update.static.held``); the velocity is advected and
committed as ``particle_velocity_new`` and ``particle_velocity``, the affine velocity is committed as
``affine``. The trilinear stencil of the step (``node_index``, ``weight``, ``weight_gradient``) and the
gradient stage are unchanged. Grid geometry is read from ``grid_position`` per environment.

Both transfers run on the Sim's device (``Step.device``): on ``"cpu"`` the NumPy references, on
``"simulator"`` the operator's kernel, built once per grid geometry and call (the deposit with
``build(grid)``, whose grid mass and momentum are kept, the fit with ``build(grid, reconstruct=True)``) and
launched with ``ops.launch`` on the step's stencil. The other stages of the host advance run their
references on every device.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.mpm.wiring import _thermal

__all__ = ['CONSTANTS', 'OPTIONAL', 'READS', 'run']

CONSTANTS = ()
OPTIONAL = {}
READS = ()


def _geometry(step, row):
    shape = np.asarray(step.layout.grid_shape)
    return (*_thermal.geometry(step.frame.grid_position, shape, row), shape)


def _groups(step):
    """``(rows, origin, spacing, shape)`` for each distinct grid geometry of the batch, rows in order."""
    groups = {}
    for row in range(len(step.frame.grid_position)):
        origin, spacing, shape = _geometry(step, row)
        key = (origin.tobytes(), spacing.tobytes())
        groups.setdefault(key, ([], origin, spacing, shape))[0].append(row)
    return [(np.asarray(rows), origin, spacing, shape) for rows, origin, spacing, shape in groups.values()]


def _launch(step, reconstruct, **fields):
    """Launch the operator's kernel on the step's stencil, one build per grid geometry; ``{output port: array}``
    with the environment axis first, in the batch's row order."""
    from neuron_sim.mpm.core.mpm_particle_to_grid import Grid

    frame = step.frame
    nparticle, nneighbor = frame.weight.shape[1:]
    stencil = {'particle_position': frame.particle_position, 'particle_valid': step.active,
               'node_index': frame.node_index, 'weight': frame.weight, 'neighbor_valid': frame.neighbor_valid}
    outputs = {}
    for rows, origin, spacing, shape in _groups(step):
        kernel = ops.build('mpm_affine_transfer', Grid(nparticle, tuple(origin), tuple(spacing), tuple(shape)),
                           reconstruct=reconstruct, nneighbor=int(nneighbor))
        ports = {name: value[rows] for name, value in {**stencil, **fields}.items()}
        for name, value in ops.launch(kernel, device=step.device, **ports).items():
            outputs.setdefault(name, np.zeros((len(frame.grid_position), *value.shape[1:]), value.dtype))[rows] = value
    return outputs


def run(step):
    frame = step.frame
    if step.device != 'reference':
        nenv = len(frame.particle_mass)
        result = _launch(step, False, particle_mass=frame.particle_mass, particle_velocity=frame.particle_velocity,
                         particle_affine=frame.affine.reshape(nenv, -1, 9))
        step.set(grid_mass=result['grid_mass'].reshape(frame.grid_mass.shape).astype(frame.grid_mass.dtype),
                 grid_momentum=result['grid_momentum'].reshape(frame.grid_momentum.shape).astype(
                     frame.grid_momentum.dtype))
        step.gather = _gather
        return
    scatter = ops.reference('mpm_affine_transfer', 'particle_to_grid')
    mass, momentum = np.zeros_like(frame.grid_mass), np.zeros_like(frame.grid_momentum)
    for row in range(len(mass)):
        rows = slice(row, row + 1)
        grid_mass, grid_momentum = scatter(
            frame.particle_position[rows], frame.particle_mass[rows], frame.particle_velocity[rows],
            frame.affine[rows], step.active[rows], *_geometry(step, row))
        mass[row], momentum[row] = grid_mass[0], grid_momentum[0]
    step.set(grid_mass=mass, grid_momentum=momentum)
    step.gather = _gather


def _gather(step):
    """Particle velocity (returned) and affine velocity (written to ``affine``) from the final grid velocity."""
    frame = step.frame
    if step.device != 'reference':
        result = _launch(step, True, grid_mass=frame.grid_mass, grid_velocity=step.velocity)
        velocity = result['particle_velocity_new'].reshape(frame.particle_velocity.shape)
        affine = result['particle_affine_new'].reshape(frame.affine.shape)
        velocity, affine = velocity.astype(frame.particle_velocity.dtype), affine.astype(frame.affine.dtype)
    else:
        fit = ops.reference('mpm_affine_transfer', 'grid_to_particle')
        velocity, affine = np.zeros_like(frame.particle_velocity), np.zeros_like(frame.affine)
        for row in range(len(velocity)):
            rows = slice(row, row + 1)
            recovered, slope = fit(frame.particle_position[rows], frame.grid_mass[rows], step.velocity[rows],
                                   step.active[rows], *_geometry(step, row))
            velocity[row], affine[row] = recovered[0], slope[0]
    step.set(affine=np.where(step.active[..., None, None], affine, frame.affine))
    return velocity
