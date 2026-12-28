"""The MPM after terms that launch their operator on the Sim's device (2026-12-28), with every launch on the
NeuronCore: the simulator cases of ``tests.mpm.wiring.test_after_terms_on_device`` (combined_heat_boundary,
contact_heat_network, convective_heat, gap_conductance, radiative_boundary, source_boundary_path, species_partition,
species_transport, thermal_boundary, thermal_subcycle: the kernel builds, no NumPy reference call, the written field
is the kernel's result).
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.mpm.wiring.test_after_terms_on_device'))
