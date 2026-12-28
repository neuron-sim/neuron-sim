"""Least-squares velocity gradient as the gradient stage: ``Options(gradient='mpm_gradient_fit')``.

It takes the place of ``mpm_deformation_update``. A local affine velocity is fitted, around each
particle's position at the start of the step, to the final grid velocity of its stencil nodes
(``grid_position``, ``weight``); F is advanced with I + dt L. ``volume_ratio`` (J), ``flipped``
(J < 0) and ``volume`` come from ``mpm_deformation_update`` called with dt = 0 on the fitted F, which
keeps F and returns its determinant. ``deformation_valid`` is the operator's translation support.
The fit residual is not kept.
"""

from neuron_sim.mpm.wiring import _ports

__all__ = ['CONSTANTS', 'OPTIONAL', 'READS', 'run']

CONSTANTS = ()
OPTIONAL = {}
READS = ()


def run(step):
    """Return ``(velocity_gradient, deformation_gradient, volume_ratio, deformation_valid, flipped)``."""
    frame = step.frame
    fit = _ports.stage(
        step, 'mpm_gradient_fit', (
            frame.particle_position, frame.grid_position, step.velocity, frame.node_index, frame.weight,
            frame.deformation_gradient, step.dt, step.active, frame.neighbor_valid),
        velocity_gradient=frame.velocity_gradient, deformation_gradient=frame.deformation_gradient,
        valid=frame.deformation_valid)
    _, _, ratio, _, flipped = _ports.stage(
        step, 'mpm_deformation_update', (
            step.velocity, frame.node_index, frame.weight_gradient, fit.deformation_gradient, 0, step.active,
            frame.neighbor_valid),
        volume_ratio=frame.volume_ratio, flipped=frame.flipped)
    return fit.velocity_gradient, fit.deformation_gradient, ratio, fit.valid, flipped
