"""Trainium: inverse dynamics with constraint rows on a NeuronCore.

The trainium cases of tests/rigid/wiring/test_inverse.py on device "trainium": the passes of the forward pass that
the constraint rows come from (collision, contact material, constraint assembly and its row extensions, with the
smooth passes) run on the resident state, then the inverse kernel evaluates the rows' reaction at the requested
acceleration. The answer is MuJoCo's inverse dynamics within the inverse tolerance (with a randomizing or
contact-material topic, which MuJoCo does not model, the cpu device's); the Sim holds the same tensors with the
same values afterwards and a second query returns the same answer; a step after a query is the step without it,
bit for bit. The inverse kernel also compiles for the core at one and four environments per partition (at four
the 211-row ``constraints`` model holds 196,576 of the 212,984 bytes of a partition live).

Written before a chip run: none of these cases has run on a NeuronCore yet. The same checks pass on
``tests.support.simulated_trainium`` (the trainium code with its launches in the NKI simulator), bit for bit
the simulator's answers.
"""

import pytest

from tests.rigid.core.test_inverse import MODELS
from tests.rigid.wiring.test_inverse import (TRAINIUM_CASES, TRAINIUM_IDS, check_on_trainium,
                                             check_steps_around_a_query)

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('name,cone,topic', TRAINIUM_CASES, ids=TRAINIUM_IDS)
def test_inverse_with_constraint_rows_on_trainium(name, cone, topic):
    check_on_trainium(name, cone, topic)


def test_a_query_between_steps_changes_nothing_on_trainium():
    check_steps_around_a_query('trn')


@pytest.mark.parametrize('name', MODELS)
@pytest.mark.parametrize('group', [1, 4])
def test_inverse_kernel_compiles_within_sbuf(name, group):
    from neuron_sim.runtime import conv
    from tests.support import kernel_contract_checks as _testing

    assert 0 < _testing.check_capacity('inverse', name, group, device='trn') <= conv.CAPACITY
