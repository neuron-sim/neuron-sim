"""Status words of ``ns.ops``: host code with no kernel, and a kernel with no reference, do not read as
"reference only".

A ``"reference"`` unit whose invocation is ``"host"`` reads ``"host code, no kernel"`` in ``op.verified`` and on
the catalogue pages; a ``"reference"`` unit with a kernel and no reference reads ``"kernel not verified, no
reference"``; every other unit reads the words of its status. Only the manifest is read.
"""

import neuron_sim as ns
from neuron_sim.ops.operator import _HOST_CODE, _KERNEL_ONLY, _VERIFIED


def _words(operator):
    if operator.status == 'reference' and operator.invocation == 'host':
        return _HOST_CODE
    if operator.status == 'reference' and operator.kernel and not operator.reference:
        return _KERNEL_ONLY
    return _VERIFIED[operator.status]


def test_host_units_without_a_kernel_read_host_code():
    for name in ('rk4_external_inputs', 'rk4_stage_refresh', 'smooth_force_sources', 'tendon_path_index'):
        operator = ns.ops.get(name)
        assert operator.status == 'reference' and operator.invocation == 'host'
        assert operator.verified == _HOST_CODE == 'host code, no kernel'


def test_kernel_units_without_a_reference_do_not_read_reference_only():
    for name in ('hfield_prism_features', 'dense_mass', 'hessian_matrix_engine'):
        operator = ns.ops.get(name)
        assert operator.status == 'reference' and operator.kernel and not operator.reference
        assert operator.verified == _KERNEL_ONLY == 'kernel not verified, no reference'


def test_every_other_unit_reads_its_status_words():
    for operator in (ns.ops.get(name) for name in ns.ops.list(internal=True)):
        assert operator.verified == _words(operator)
