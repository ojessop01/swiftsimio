"""Test reading the statistics files written by SWIFT."""

import pytest
import numpy as np
import unyt as u
from swiftsimio.statistics import SWIFTStatisticsFile


@pytest.mark.parametrize("n_rows", (0, 1, 2))
@pytest.mark.parametrize("header_start", ("# ", "#   "))
def test_statistics_file(header_start, n_rows, tmp_path):
    """Check that we can read files with different spacing and number of rows."""
    # SFR.txt has a single space before the first name and statistics.txt has many
    testfile = tmp_path / "SFR.txt"
    rows = ["     0     1.5e-05\n", "     1     2.5e-05\n"]
    testfile.write_text(
        "# (0)  Simulation step\n"
        "#      Unit = dimensionless\n"
        "# (1)  Time since Big Bang\n"
        "#      Unit = 9.778131e+05 Myr\n"
        f"{header_start}Step       Time\n" + "".join(rows[:n_rows])
    )
    data = SWIFTStatisticsFile(str(testfile))
    assert data.header_snake_case_names == ["step", "time"]
    assert np.array_equal(data.step.value, [0, 1][:n_rows])
    assert np.allclose(data.time.value, [1.5e-5, 2.5e-5][:n_rows])
    assert data.time.units.dimensions == u.dimensions.time
