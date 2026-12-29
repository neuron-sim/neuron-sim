"""The PBD terms and advance variants whose glue built its input records from the NumPy reference role run on the
simulator without it (2026-12-28 wiring audit, docs/design/wiring-audit-pbd-cable.md).

Before the audit fourteen glue sites in ``neuron_sim/pbd/wiring`` made the operator's input records (``HingeHistory``,
``LoadHistory``, ``Chain``, ``Refinement``, ``EdgeHistory``, ``ZipHistory``, ``FrameHistory``, ``AxialCreepHistory``,
``TransferHistory``, ``ChainState``, ``RateGroup``) and read ``KEEP_FORCE`` with ``ops.reference(name, record)``, on
every device: the device path imported and used the reference role. The records now live in each operator's static
role (``<unit>/static.py``, re-exported by the reference) and the glue reads them with ``ops.locate(name, 'static')``.

Each case replays the Sim of one cpu wiring test (``tests/pbd/wiring/test_<name>.py``, which checks the cpu result
against the reference) on ``device='sim'`` in float32, the simulator's only dtype (``wiring_device.single``). In the
repeat:

- ``ops.reference`` is never called (the glue reads no record, constant or function of a reference role);
- no function of any NumPy reference module runs (``kernel_contract_checks.simulator_only``, the strict witness);
- the operator goes through ``ops.run`` on ``'sim'`` and builds its kernel (``wiring_device.routed``);
- the operator's last call is the kernel's result (the same call made again gives the same arrays) and the NumPy
  reference on the same inputs agrees with it within 16 float32 eps of 1 + |reference| (``wiring_device.agree``),
  the bound of the operators' own kernel tests.

``pbd_multirate`` has no array-level device entry: its glue builds the kernel per group layout and launches it with
``ops.launch`` (``wiring/pbd_multirate.py::_launch``); its case checks the build and the launches instead, and the
committed state against the cpu Sim.
"""

import importlib
from unittest import mock

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.pbd import solver as pbd_solver
from tests.support import wiring_device

# operator: the cpu test in tests/pbd/wiring/test_<operator>.py whose Sim the case replays
CASES = {
    'pbd_axial_creep': 'test_axial_creep_continues_the_step',
    'pbd_chain_collapse': 'test_chain_collapse_continues_the_step',
    'pbd_compliance_switch': 'test_compliance_switch_is_the_frame_advance',
    'pbd_edge_flip': 'test_edge_flip_continues_the_step',
    'pbd_edge_refine': 'test_edge_refine_continues_the_step',
    'pbd_hinge_plastic': 'test_hinge_plastic_continues_the_step',
    'pbd_mass_transfer': 'test_mass_transfer_continues_the_step',
    'pbd_release_energy': 'test_release_energy_settles_before_the_frame_step',
    'pbd_travelling_mass': 'test_travelling_mass_continues_the_step',
    'pbd_zip_front': 'test_zip_front_continues_the_step',
}
MULTIRATE = 'test_multirate_is_the_mixed_advance_over_two_steps'


def transcript(name, test):
    """The Sim of ``tests/pbd/wiring/test_<name>.py::<test>`` that uses ``name``."""
    function = getattr(importlib.import_module(f'tests.pbd.wiring.test_{name}'), test)
    made = wiring_device.record(function, {'pbd': pbd_solver.Solver})
    found = [item for item in made if name in item.names] or made
    assert found, f'{test} made no Sim'
    return found[0]


def _refused(*args, **kwargs):
    raise AssertionError(f'the glue called ops.reference{args}')


@pytest.mark.simulator
@pytest.mark.parametrize('name', sorted(CASES))
def test_glue_runs_the_kernel_without_the_reference_role(name):
    from tests.support.kernel_contract_checks import simulator_only

    sim, calls = wiring_device.rebuild(transcript(name, CASES[name]), 'sim', float32=True)
    with wiring_device.routed([name]) as record, mock.patch.object(ops, 'reference', _refused), simulator_only():
        wiring_device.repeat(sim, calls)
    wiring_device.agree(name, record.last(name))


@pytest.mark.simulator
def test_multirate_builds_and_launches_its_kernel():
    """``pbd_multirate`` (port-only): the glue builds the kernel for the group layout and launches it on ``'sim'``;
    neither ``ops.reference`` nor any NumPy reference runs. The two steps of the cpu test give the committed
    positions, velocities and group history of the cpu Sim within 64 float32 eps of 1 + |cpu| (two steps of two
    iterations, the bound ``tests/pbd/scheduling/test_pbd_multirate.py`` uses for its kernel against the
    reference over a step)."""
    from neuron_sim.pbd.scheduling.pbd_multirate import kernel as unit
    from tests.support.kernel_contract_checks import simulator_only

    found = transcript('pbd_multirate', MULTIRATE)
    sim, calls = wiring_device.rebuild(found, 'sim', float32=True)
    cpu, cpu_calls = wiring_device.rebuild(found, 'reference', float32=True)
    devices = []

    def launch(kernel, /, launch=ops.launch, **kwargs):
        devices.append(kwargs['device'])
        return launch(kernel, **kwargs)

    with (mock.patch.object(unit, 'build', wraps=unit.build) as build, mock.patch.object(ops, 'launch', launch),
          mock.patch.object(ops, 'reference', _refused), simulator_only()):
        wiring_device.repeat(sim, calls)
    steps = sum(call[1] for call in calls if call[0] == 'step')
    assert build.call_count >= 1 and devices == ['sim'] * steps, (build.call_count, devices)
    wiring_device.repeat(cpu, cpu_calls)
    names = ('position', 'velocity', 'rate_tick', 'rate_elapsed', 'rate_id', 'rate_rest', 'rate_scale',
             'rate_multiplier')
    got, want = sim.solver('pbd').read(*names), cpu.solver('pbd').read(*names)
    for field in names:
        if want[field].dtype.kind != 'f':
            np.testing.assert_array_equal(got[field], want[field], err_msg=field)
            continue
        error = np.abs(got[field].astype(float) - want[field]) / (64 * wiring_device.EPS * (1 + np.abs(want[field])))
        assert error.max(initial=0) <= 1, (field, error.max())


def test_no_glue_reads_a_reference_role():
    """No ``ops.reference`` call is left in ``neuron_sim/pbd/wiring`` except the cpu branch of ``pbd_multirate``
    (``_reference``, run only when the Sim's device is cpu)."""
    import pathlib
    import re

    root = pathlib.Path(pbd_solver.__file__).parent / 'wiring'
    found = sorted((path.name, match) for path in root.glob('*.py')
                   for match in re.findall(r"ops\.reference\(([^)]*)\)", path.read_text()))
    assert found == [('pbd_multirate.py', "'pbd_multirate', 'RateHistory'")], found
