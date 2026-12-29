"""Trainium: a USD stage without a moving degree of freedom (every body fixed) loads and steps on a NeuronCore and
matches cpu (``fixed_stage`` of tests/io/usd/test_usd_compile_for.py). load_usd refused it on the kernel devices
until 2026-12-28.

Written before a chip run: this case has not run on a NeuronCore yet.
"""

import pytest

from tests.io.usd.test_usd_compile_for import fixed_stage

pytestmark = pytest.mark.chip


def test_fixed_stage_on_trainium():
    fixed_stage('trainium')
