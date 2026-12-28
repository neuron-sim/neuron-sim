"""``Options(velocity_terms=(ops.Use('mpm_porous_region', ...),))``: drag in a box around the grid."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.mpm.wiring.test_advance import DT, _active, _run, _values

REGION = dict(
    center=np.array([[.5, .25, .25]], np.float32), half_extent=np.full((1, 3), 10, np.float32),
    rotation=np.eye(3, dtype=np.float32)[None], region_velocity=np.zeros((1, 3), np.float32),
    drag=np.array([[2, 4, 8]], np.float32), enabled=np.array([True]))


def test_mpm_porous_region_term():
    values = _values()
    result = _run(values, velocity_terms=(ops.Use('mpm_porous_region', **REGION),))
    mass = result['grid_mass']
    tables = [np.ascontiguousarray(np.broadcast_to(value, (len(mass), *value.shape))) for value in REGION.values()]
    _, velocity, _, _, _, _ = ops.reference('mpm_porous_region')(
        result['grid_position'], mass, mass[..., None] * result['free_velocity'], *tables, np.float32(0), DT,
        result['node_index'], result['weight'], _active(result), result['neighbor_valid'])
    assert np.any(velocity != result['free_velocity'])
    assert_array_equal(result['grid_velocity'], velocity)


def test_a_diverged_environment_takes_no_drag(device='reference'):
    """An environment with a NaN grid velocity at an occupied node keeps its velocity; the other gets the same
    drag as without it. ``tests.mpm.wiring.test_step_ports_on_device`` runs it with the kernel on the simulator."""
    from types import SimpleNamespace

    from neuron_sim.mpm.wiring import mpm_porous_region as glue

    result = _run(_values())
    frame = SimpleNamespace(**{name: result[name] for name in (
        'grid_mass', 'grid_position', 'node_index', 'weight', 'neighbor_valid')})

    def dragged(velocity):
        step = SimpleNamespace(frame=frame, velocity=velocity.copy(), time=np.zeros(2, np.float32), dt=DT,
                               active=_active(result), device=device, nnode=result['grid_mass'].shape[1])
        glue.run(step, **REGION)
        return step.velocity

    clean = dragged(result['free_velocity'])
    assert np.any(clean != result['free_velocity'])
    velocity = result['free_velocity'].copy()
    node = np.flatnonzero(result['grid_mass'][1] > 0)[0]
    velocity[1, node] = [np.nan, np.inf, 0]
    out = dragged(velocity)
    assert_array_equal(out[0], clean[0])
    assert out[1].tobytes() == velocity[1].tobytes()
