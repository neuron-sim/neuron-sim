"""Quadratic APIC on a grid that moves with a rigid frame as the whole step:
``Options(transfer=ops.Use('mpm_moving_grid', velocity=..., omega=...))``.

The grid has the shape and spacing of ``grid_position``; its node (0, 0, 0) sits at the added state
``frame_origin`` and its axes turn with ``frame_quat`` (initially the frame's ``grid_position``
origin and the identity, so the grid starts where ``grid_position`` puts it). The frame moves with
the constant ``velocity`` and angular velocity ``omega`` (world, (3,) shared or (nenv, 3)), as
``neuron_sim.mpm.wiring._transfers.frames`` says; a frame written with ``sim.solver('mpm').write``
between steps moves the grid there. The operator transfers the particles in the frame at the start
of the step with a 27-slot quadratic stencil (the model's ``mpm_nneighbor`` must be 27), fits their
velocity and affine velocity to the grid (no force, no gravity, no boundary plane), advances them in
the grid's axes and places them with the frame at the end of the step, which becomes
``frame_origin`` and ``frame_quat``. Committed as ``neuron_sim.mpm.wiring._transfers.commit``
says: the stencil, the grid fields (momentum and velocity relative to the moving nodes, in the
grid's axes), the world velocity, ``affine`` and positions; F is not advanced. ``grid_position`` is
not moved. The local fields and ``status`` are not kept.

On ``'simulator'`` and ``'trainium'`` the operator's kernel runs (built once per grid spacing, launched on the
environments of that spacing with ``ops.launch``); on ``'cpu'`` its NumPy reference.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.mpm.wiring import _transfers

__all__ = ['CONSTANTS', 'NEIGHBORS', 'OPTIONAL', 'READS', 'WHOLE', 'run']

CONSTANTS = ('velocity', 'omega')
OPTIONAL = {}
READS = ()
WHOLE = True
NEIGHBORS = 27

_FIELDS = ('node_index', 'neighbor_valid', 'weight', 'updated', 'grid_mass', 'grid_momentum', 'grid_velocity',
           'particle_velocity_new', 'particle_affine_new', 'particle_position')


def launch(step, name, start, stop, ports, names):
    """``{name: (nenv, ...) array}`` of the output ports ``names`` of the kernel of ``name`` (``mpm_moving_grid`` or
    ``mpm_moving_domain``) on the step's device, one build per grid spacing.

    ``ports`` are the particle input ports, environment axis first; the frames at the start and end of the step
    (``start``, ``stop``: the operators' ``Frame``, nenv rows) and dt are added. Stencil outputs keep the kernel's
    slot count; the grid, particle and flag outputs take the frame's shapes.
    """
    from neuron_sim.mpm.domain.mpm_moving_grid.kernel import Grid, pack_frame

    frame = step.frame
    nenv, nparticle = frame.particle_valid.shape
    groups = {}
    for row in range(nenv):
        _, spacing, shape = _transfers.geometry(step, row)
        spacing = np.asarray(spacing, np.float32)
        groups.setdefault(spacing.tobytes(), (spacing, shape, []))[2].append(row)
    tails = {'grid_mass': frame.grid_mass.shape[1:], 'grid_momentum': frame.grid_momentum.shape[1:],
             'grid_velocity': frame.grid_momentum.shape[1:], 'updated': (nparticle,),
             'particle_velocity_new': (nparticle, 3), 'particle_position': (nparticle, 3),
             'particle_affine_new': (nparticle, 3, 3)}
    outputs = {}
    for spacing, shape, rows in groups.values():
        rows = np.asarray(rows)
        grid = Grid(nparticle, tuple(map(float, np.broadcast_to(spacing, (3,)))), tuple(map(int, shape)))
        kernel = ops.build(name, grid)
        given = {port: value[rows] for port, value in ports.items()}
        given.update(frame=pack_frame(type(start)(*(value[rows] for value in start)), len(rows)),
                     frame_out=pack_frame(type(stop)(*(value[rows] for value in stop)), len(rows)),
                     dt=np.full((len(rows), 1), step.dt, np.float32))
        result = ops.launch(kernel, device=step.device, **given)
        for field in names:
            value = np.asarray(result[field])
            value = value.reshape(len(rows), *tails.get(field, (nparticle, -1)))
            outputs.setdefault(field, np.zeros((nenv, *value.shape[1:]), value.dtype))[rows] = value
    for field in ('neighbor_valid', 'updated'):
        if field in outputs:
            outputs[field] = outputs[field] != 0
    return outputs


def run(step, velocity, omega):
    """Return the frame at the end of the step."""
    frame = step.frame
    start, stop = _transfers.frames(step, velocity, omega)
    if step.device != 'reference':
        result = launch(step, 'mpm_moving_grid', start, stop, {
            'position': frame.particle_position, 'mass': frame.particle_mass, 'velocity': frame.particle_velocity,
            'affine': frame.affine, 'valid': frame.particle_valid}, _FIELDS)
        return _transfers.commit(step, result, result['updated'], affine=result['particle_affine_new'],
                                 frame_origin=stop.origin, frame_quat=stop.quat)
    transfer = ops.reference('mpm_moving_grid')

    def call(row, rows):
        _, spacing, shape = _transfers.geometry(step, row)
        return transfer(frame.particle_position[rows], frame.particle_mass[rows], frame.particle_velocity[rows],
                        frame.affine[rows], frame.particle_valid[rows], type(start)(*(value[rows] for value in start)),
                        type(stop)(*(value[rows] for value in stop)), spacing, shape, step.dt)

    result = _transfers.per_environment(step, call, _FIELDS)
    return _transfers.commit(step, result, result['updated'], affine=result['particle_affine_new'],
                             frame_origin=stop.origin, frame_quat=stop.quat)
