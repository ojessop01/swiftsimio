"""Test reading the statistics files written by SWIFT."""

import pytest
import numpy as np
import unyt as u
from swiftsimio.statistics import SWIFTStatisticsFile


@pytest.mark.parametrize("n_rows", (0, 1, 2))
@pytest.mark.parametrize(
    "names", ("# Step       Time", "#   Step     Time", "#            Time")
)
def test_statistics_file(names, n_rows, tmp_path):
    """
    Check that we can read files with different headers and numbers of rows.

    The names start after a single space in SFR.txt, and after many in statistics.txt. In
    SFR.txt from before May 2024 there is no name for the first column.
    """
    testfile = tmp_path / "SFR.txt"
    rows = ["     0     1.5e-05\n", "     1     2.5e-05\n"]
    testfile.write_text(
        "# (0)  Simulation step\n"
        "#      Unit = dimensionless\n"
        "# (1)  Time since Big Bang\n"
        "#      Unit = 9.778131e+05 Myr\n"
        f"{names}\n" + "".join(rows[:n_rows])
    )
    data = SWIFTStatisticsFile(str(testfile))
    assert data.header_snake_case_names == ["step", "time"]
    assert np.array_equal(data.step.value, [0, 1][:n_rows])
    assert np.allclose(data.time.value, [1.5e-5, 2.5e-5][:n_rows])
    assert data.time.units.dimensions == u.dimensions.time
