"""The two collection and setup hooks of the chip modules that rerun a unit's simulator tests (tests/support/chip_rerun.py).

Both act in a ``--chip`` run only. A conftest hook sees every item and fixture of the session, and outside a chip run
nothing here may reach the toolchain; ``tests.support.chip_rerun`` imports it only inside a chip module.
"""

import pytest

from tests.support import chip_rerun


def pytest_collection_modifyitems(config, items):
    if config.getoption('--chip'):
        chip_rerun.select(items)


@pytest.hookimpl(wrapper=True)
def pytest_fixture_setup(fixturedef, request):
    if not request.config.getoption('--chip'):
        return (yield)
    with chip_rerun.fixture_setup(fixturedef.argname):
        return (yield)
