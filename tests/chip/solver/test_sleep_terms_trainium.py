"""The sleep before terms on a NeuronCore, with the sleep advance resident on the device.

Each term's simulator scenario (tests/solver/wiring/test_<term>.py) runs on a ``device="trainium"`` Sim: the term
reads the sleep fields from the resident batch, launches its kernel on the core and writes its fields back; the
plain sleep advance steps as its resident program with the term's state carried. The fields agree with the cpu
Sim within 16 float32 eps of 1 + |value|, the bound of the kernel tests (``tests.solver.wiring._sleep_device``).

Written before a chip run: verified on the simulated trainium runtime only
(tests/solver/wiring/test_sleep_terms_trainium.py).
"""

from importlib import import_module

import pytest

from tests.solver.wiring.test_sleep_terms_trainium import TERMS, on_trainium

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('term', TERMS)
def test_sleep_term_on_trainium(term, monkeypatch):
    on_trainium(monkeypatch)
    getattr(import_module(f'tests.solver.wiring.test_{term}'), f'test_{term}_on_simulator')()
