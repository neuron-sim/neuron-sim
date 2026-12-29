"""The cable glue that ran ``cable_frame_transport``'s NumPy reference at run time (2026-12-28 wiring audit,
docs/design/wiring-audit-pbd-cable.md).

``sim.query('cable_bend_twist', ...)`` on a cable that keeps no ``cable_material`` field (no rotational term or
bending variant selected) takes the directors of the committed pose from ``cable_frame_transport``
(``wiring/_frames.directors``). That call ran the operator's NumPy reference on every device; it now runs on the
Sim's device, so on the simulator the operator builds its kernel, its reference is never called, and every call is
on ``'sim'`` (``tests.support.wiring_device.routed``). The last call is the kernel's result (the same call made
again gives it bit for bit) and the reference on the same inputs agrees with it within 16 float32 eps of
1 + |reference|, the bound of ``tests/cable/core/test_cable_frame_transport.py``. The query's couples then match
the NumPy reference of ``cable_bend_twist`` on the reference directors within the bound of the query's own test
(``tests/cable/wiring/test_cable_bend_twist.py``: 64 float32 eps of 1 + the largest magnitude).

The initial ``cable_material`` field made at attach stays on the host (``_frames.directors`` with its default
device): it is setup, run once when the Sim attaches the cable.
"""

import numpy as np
import pytest

from neuron_sim import ops
from tests.cable.wiring.test_cable_bend_twist import REST, STIFFNESS
from tests.cable.wiring.test_cable_buoyancy import close, placed
from tests.cable.wiring.test_cable_heat import heated
from tests.support import wiring_device

pytestmark = pytest.mark.simulator


def test_bend_twist_directors_run_the_frame_transport_kernel():
    from neuron_sim.cable.solver import chains
    from neuron_sim.cable.wiring import _frames

    sim, target, _ = heated(state={})
    assert 'cable_material' not in sim.solver('cable').fields
    with wiring_device.routed(['cable_frame_transport', 'cable_bend_twist']) as record:
        got = sim.query('cable_bend_twist', stiffness=STIFFNESS, rest_strain=REST)
    assert len(record.calls['cable_frame_transport']) == sum(len(group.edges) > 0 for group in chains(target))
    wiring_device.agree('cable_frame_transport', record.last('cable_frame_transport'))
    material = _frames.directors(target, chains(target), np.float32)          # the reference directors
    reference = ops.reference('cable_bend_twist')
    want = placed(target, lambda group: reference(
        group.nodes(target['position']), group.edges, group.segments(material), STIFFNESS, REST,
        group.nodes(target['fixed'])), nodes=('strain', 'energy', 'node_torque'), segments=('edge_torque',))
    assert np.any(want['node_torque'] != 0)
    for name, value in want.items():
        close(got[name], value)
