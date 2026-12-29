"""A cloth without seams tied to a rigid body through the public API runs the cloth-rigid link on every device.

Every sheet ``add_deformable`` makes has no seam. Until 2026-12-29 the link's trainium program refused such a sheet
when the Sim was built (``ValueError``: "expected positive face, seam, body and attachment capacities"), and the
simulator ran the exchange kernel with one disabled stand-in seam. Now the exchange kernel of a sheet without
seams has no seam ports (``cloth_rigid_exchange.kernel._ports``), the trainium boundary takes no seam command, and
the simulator and trainium run that same kernel.

- The scene: a square sheet (``add_deformable``, ``weight=False``) whose middle column is tied to a free box with
  ``attach=``; the box falls and spins and drags the sheet. After every step the trainium code
  (``tests.support.simulated_trainium``) gives the simulator's bits in every port.
- Against cpu: after the first step every port on the simulator is within the one-step bound of
  ``test_cloth_rigid_step_behaviour`` (16 float32 eps of 1 + |cpu|). After every step the cloth positions and
  velocities are within the cloth trajectory bound of ``tests/api/deformables/test_trainium_materials.py``
  (``_close``: a velocity is scaled by the positions it is taken from over the step) and ``qpos``, ``qvel`` within
  the one-step bound. The one-step bound does not carry over steps for the link forces and the cloth velocity: a
  half-ulp difference of a tie point (positions about 1) becomes a spring force difference of stiffness times
  6e-8, and a node velocity difference of that over the node mass times dt, about 250 times larger per step on
  this sheet (measured: about 90 eps of 1 + |cpu| in velocity after the second step).
- 21 x 21 vertices also runs: a sheet above 20 x 20 keeps its tables in HBM (``cloth_batch_state.Table``).

``tests/chip/coupling/test_cloth_rigid_seamless.py`` runs the same scene on a NeuronCore against cpu.
"""

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

import neuron_sim as ns
from neuron_sim import deformables as nd
from neuron_sim.runtime import step_extension
from tests.api.deformables.test_trainium_materials import _close as trajectory
from tests.coupling.cloth_rigid.test_cloth_rigid_sheet_sizes import close

SPACING = 0.05
NENV = 2


def scene(device, vertices):
    """The sheet of ``vertices`` x ``vertices`` vertices tied along its middle column to a falling, spinning box."""
    size = SPACING * (vertices - 1)
    built = ns.Scene(dt=1e-3)
    built.add_box((0.1, 0.1, 0.1), name='crate', pos=(0.0, 0.0, 0.8), mass=1.0)
    body = built.add_deformable(
        'cloth', nd.Sheet((size, size)), name='sheet',
        material=nd.Cloth(youngs_modulus=50.0, bending_stiffness=1e-6, damping=1e-3), pos=(0.0, 0.0, 1.0),
        resolution=SPACING, weight=False, attach=[(lambda points: np.abs(points[:, 0]) < SPACING / 4, 'crate')])
    assert body.count == vertices * vertices
    sim = built.build(nenv=NENV, device=device)
    qvel = np.zeros((NENV, 6), np.float32)
    qvel[:, 0] = [.5, -.25]
    qvel[:, 3:] = [[1.5, -.75, .5], [-.5, 2., .25]]
    sim.write(qvel=qvel)
    return sim


def frame(sim):
    """The link state and the rigid state after a step, as host arrays."""
    values = step_extension.read_state(sim) | sim.read('qpos', 'qvel', 'qfrc_actuator', 'time')
    return {name: np.asarray(value).copy() for name, value in values.items()}


def frames(device, vertices, steps):
    sim = scene(device, vertices)
    mesh, _ = sim._model.stat['cloth_step_entry']
    assert mesh.nseam == 0
    result = []
    for _ in range(steps):
        sim.step()
        result.append(frame(sim))
    return result


def against_cpu(actual, cpu, vertices):
    """The frames ``actual`` of a device against cpu's, with the bounds of the module docstring."""
    close({name: actual[0][name] for name in cpu[0]}, cpu[0])
    before = frame(scene('cpu', vertices))['cloth_position']
    for expected, value in zip(cpu, actual, strict=True):
        trajectory({name: value['cloth_' + name] for name in ('position', 'velocity')},
                   {name: expected['cloth_' + name] for name in ('position', 'velocity')},
                   before.astype(np.float64))
        close({name: value[name] for name in ('qpos', 'qvel')}, {name: expected[name] for name in ('qpos', 'qvel')})
        before = expected['cloth_position']


def check(vertices, steps):
    from tests.support.simulated_trainium import trainium

    cpu = frames('cpu', vertices, steps)
    simulator = frames('simulator', vertices, steps)
    with trainium() as runtime:
        device = frames('trainium', vertices, steps)
    assert {'cloth_faces', 'cloth_rigid_exchange', 'resident_cloth_commit'} <= set(runtime.executed)
    for actual, chip in zip(simulator, device, strict=True):
        # trainium also keeps its packed material ports (cloth_material, cloth_dt, ...)
        assert actual.keys() <= chip.keys()
        for name, value in actual.items():
            equal(chip[name], value, err_msg=name)
    against_cpu(simulator, cpu, vertices)
    first, last = cpu[0], cpu[-1]
    # the box drags the sheet: the tied nodes move and the links stay found
    assert (last['exchange_active_id'] >= 0).all()
    assert not np.array_equal(first['cloth_position'], last['cloth_position'])


@pytest.mark.simulator
def test_seamless_sheet_on_every_device():
    check(5, 6)


@pytest.mark.simulator
def test_seamless_sheet_above_20x20():
    check(21, 2)


@pytest.mark.simulator
def test_seamless_exchange_has_no_seam_ports():
    from neuron_sim.coupling.cloth_rigid import cloth_rigid_resident
    from neuron_sim.coupling.cloth_rigid.cloth_rigid_exchange import kernel as exchange

    seamless = exchange.build((25, 32, 0, 2, 3))
    assert 'seam_id' not in seamless.reads and 'seam_active' not in seamless.reads
    assert seamless.reads == tuple(name for name in exchange.BINDING.reads if not name.startswith('seam_'))
    sim = scene('cpu', 5)
    mesh, _ = sim._model.stat['cloth_step_entry']
    links = frame(sim)['exchange_active'].shape[1]
    plan = cloth_rigid_resident.build(mesh, sim._model.nbody, links)
    link = next(stage for stage in plan.steps if stage.name == 'exchange')
    assert not any('seam' in port for port in link.inputs if port != 'exchange_attachment_seam')
    with pytest.raises(ValueError, match='positive'):
        exchange.build((25, 32, 0, 0, 3))
