"""Fifty public PBD steps on Trainium against the float32 reference.

The check of tests/pbd/core/test_pbd_step_trajectory.py with every PBD step on the NeuronCore: the default
``PbdCloth`` sheet (mode ``'mixed'``) and a ``PbdElastic`` bar in mode ``'distance'`` stay within the single-value
bound plus what one ulp of rounding per step carries through the reference, at every one of the fifty steps.
"""

import pytest

from tests.pbd.core.test_pbd_step_trajectory import device_step, trajectory

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('kind', ['cloth', 'distance'])
def test_chip_trajectory(kind):
    trajectory(kind, 'trainium', device_step('chip'))
