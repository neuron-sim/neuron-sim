"""Trainium: the sphere-ellipsoid segment against the NumPy reference and MuJoCo C, with the simulator test's checks.

``test_sphere_center_near_ellipsoid_surface_on_the_simulator`` runs the segment kernel with ``device='sim'``;
inside ``executor.using('trn')`` its launches go to the NeuronCore.

Known failure on trn2 (2026-12-27), so the operator stays 'simulator': at both margins the EPA contact of the
second environment comes back with cand_frame[1, 0, 1] (normal, y) = -0.0106071 and cand_frame[1, 1, 2] =
-0.0106068 against the reference's -0.0106277 and -0.0106274: 2.06e-5 off where the check allows 2e-5. The
first environment's frame agrees to 2e-6; depth and position pass in both.
"""

import pytest

from tests.contact.narrowphase import test_ellipsoid_pair_margin as simulated

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('margin', [0., simulated.MARGIN])
def test_sphere_center_near_ellipsoid_surface_on_trainium(monkeypatch, margin):
    from neuron_sim.runtime import executor
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    with executor.using('trn'):
        simulated.test_sphere_center_near_ellipsoid_surface_on_the_simulator(margin)
