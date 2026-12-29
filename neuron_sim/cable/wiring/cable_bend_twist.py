"""Coupled bending and torsion of the committed cable chains, evaluated as a query: strains, moments, energies
and restoring couples of every hinge for the material directors of the segments."""

import numpy as np

from neuron_sim import ops
from neuron_sim.cable.wiring import _frames

_NODES = ('hinge_valid', 'strain', 'moment', 'energy', 'hinge_torque', 'node_torque', 'reaction')


def run(sim, device, stiffness, rest_strain=0):
    """``stiffness`` (3, 3) symmetric and ``rest_strain`` (3,) (two curvatures and the twist) are shared by
    all hinges. The directors are the added step field ``cable_material`` when a selected operator keeps it,
    otherwise the transported directors of the committed pose (``cable_frame_transport``). Returns the node
    outputs on the cable grid of the committed snapshot and ``edge_torque`` per segment (on its lower slot);
    slots outside the live chains are zero."""
    solver = sim.solver('cable')
    snapshot = solver.committed()
    groups = solver.chains(snapshot)
    position = snapshot['position']
    if 'cable_material' in solver.fields:
        stored = solver.read('cable_material')['cable_material']
        material = solver.remap(stored, solver.bound_ids(), snapshot['node_id'], np.zeros_like(stored))
    else:
        material = _frames.directors(snapshot, groups, position.dtype, device)
    grid = position.shape[:-1]
    out = {}
    for group in groups:
        if not len(group.edges):
            continue
        result = ops.run('cable_bend_twist', group.nodes(position), group.edges, group.segments(material),
                         stiffness, rest_strain, group.nodes(snapshot['fixed']), device=device)._asdict()
        for name in (*_NODES, 'edge_torque'):
            value = np.asarray(result[name])
            group.place(out.setdefault(name, np.zeros(grid + value.shape[2:], value.dtype)), value,
                        segment=name == 'edge_torque')
    return out
