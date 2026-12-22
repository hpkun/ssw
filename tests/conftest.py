import pytest

from ssw.environment import load_environment


@pytest.fixture(scope="module")
def env():
    return load_environment()
