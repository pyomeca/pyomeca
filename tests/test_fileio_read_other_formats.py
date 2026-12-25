import numpy as np
import pytest

from pyomeca import Analogs, Markers

from ._constants import (
    ANALOGS_CSV,
    ANALOGS_MOT,
    ANALOGS_STO,
    EXPECTED_VALUES,
    MARKERS_TRC,
)
from .utils import is_expected_array


def test_read_sto():
    is_expected_array(Analogs.from_sto(ANALOGS_STO), **EXPECTED_VALUES[62])
    with pytest.raises(IndexError):
        Analogs.from_sto(ANALOGS_CSV)


def test_read_mot():
    is_expected_array(Analogs.from_mot(ANALOGS_MOT), **EXPECTED_VALUES[63])


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        ({}, [[1, 2, 3], [4, 5, 6]]),
        ({"end_header": 3}, [[1, 2, 3], [4, 5, 6]]),
        ({"end_header": 3, "first_row": 6}, [[2, 3], [5, 6]]),
    ],
)
def test_read_mot_with_empty_line_in_header(tmp_path, kwargs, expected):
    path = tmp_path / "kinematics.mot"
    path.write_text(
        "Coordinates\nversion=1\n\nendheader\n"
        "time\tq1\tq2\n0.00\t1\t4\n0.01\t2\t5\n0.02\t3\t6\n"
    )

    data = Analogs.from_mot(path, pandas_kwargs={"sep": "\t"}, **kwargs)

    assert list(data.channel.values) == ["q1", "q2"]
    np.testing.assert_array_equal(data.values, expected)


def test_read_trc():
    is_expected_array(Markers.from_trc(MARKERS_TRC), **EXPECTED_VALUES[64])
