import pytest
import tempfile
import os


@pytest.fixture
def temp_dir():
    with tempfile.TemporaryDirectory() as d:
        yield d
