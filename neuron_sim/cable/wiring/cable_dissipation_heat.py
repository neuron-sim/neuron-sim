"""Heat of the axial damping of the committed cable chains: one step of ``cable_node_temperature``."""

from neuron_sim import ops
from neuron_sim.cable.wiring import _thermal


def run(sim, device, temperature, expansion, reference_temperature, heat_capacity):
    """Every segment is the spring-damper of the stiffness and damping controls of the stepped frame around
    its reference length; ``expansion``, ``reference_temperature`` and node ``heat_capacity`` (J/K) are
    shared by all cables. Returns the new temperature, the heat per node, the dissipated power and the
    thermal reference length per segment on the cable grid (the reference length is not fed back)."""
    dt = _thermal.timestep(sim)
    controls = _thermal.controls(sim)
    out, _ = _thermal.advance(sim, temperature, lambda group, snapshot, nodes: ops.run(
        'cable_dissipation_heat', group.nodes(snapshot['position']), group.nodes(snapshot['velocity']),
        group.edges, group.segments(snapshot['reference_length']), group.segments(controls[..., 8]),
        group.segments(controls[..., 9]), expansion, nodes, reference_temperature, heat_capacity, dt,
        group.nodes(snapshot['fixed']), device=device),
        nodes=('node_heat',), segments=('dissipation_power', 'reference_length'))
    return out
