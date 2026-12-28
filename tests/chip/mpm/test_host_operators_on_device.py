"""The MPM tools, queries and after terms that launch their operator on the Sim's device (2026-12-28), with every
launch on the NeuronCore: the simulator cases of ``tests.mpm.wiring.test_host_operators_on_device`` (the tools
affine_resample, cell_resample, material_coarsen, joint_resample, particle_refine, frame_remesh, fiber_remesh,
history_remap and thermal_remesh; the queries grid_transfer, angular_ledger and boundary_reactions; the after terms
inlet_spawn, thermal_inlet, open_port, recirculation, phase_enthalpy, moving_heat and volume_projection: the kernel
builds, no NumPy reference call, frame and result agree with the cpu Sim within the kernel tests' bound).
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.mpm.wiring.test_host_operators_on_device'))
