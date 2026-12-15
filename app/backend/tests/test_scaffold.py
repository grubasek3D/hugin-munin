import pytest

import hugin


@pytest.mark.unit
def test_package_imports() -> None:
    assert hugin.__doc__
