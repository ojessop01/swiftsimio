"""Tests the utilities for the visualisation tools."""

import pytest
from swiftsimio.visualisation.tools.cmaps import (
    LinearSegmentedCmap2D,
    LinearSegmentedCmap2DHSV,
)
import numpy as np
from swiftsimio.visualisation._vistools import _get_projection_field
from swiftsimio import load


def test_basic_linear_2d():
    """Just check that we don't crash when creating a 2D color map."""
    x = LinearSegmentedCmap2D(
        colors=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]],
        coordinates=[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
    )

    x.color_map_grid

    return


def test_apply_to_data_2d():
    """Just check that we don't crash when creating a non-linear 2D color map."""
    bower = LinearSegmentedCmap2D(
        colors=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]],
        coordinates=[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
    )

    bower_hsv = LinearSegmentedCmap2DHSV(
        colors=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]],
        coordinates=[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
    )

    def vertical_func(x: np.array) -> np.array:
        """Sample function to applied vertically."""
        return abs(1.0 - 2.0 * x)

    def horizontal_func(y: np.array) -> np.array:
        """Sample function applied horizontally."""
        return y**2

    raster_at = np.linspace(0, 1, 1024)

    x, y = np.meshgrid(horizontal_func(raster_at), vertical_func(raster_at))

    bower(x, y)
    bower_hsv(x, y)

    return


def test_get_projection_field(cosmological_volume_only_single):
    """
    Check that we get the data that we asked for.

    Covers both regular field and namedcolumn cases.
    """
    sd = load(cosmological_volume_only_single)
    expected_dataset = sd.gas.masses
    obtained_dataset = _get_projection_field(sd.gas, "masses")
    assert np.allclose(expected_dataset, obtained_dataset)
    expected_namedcolumn = sd.gas.element_mass_fractions.carbon
    obtained_namedcolumn = _get_projection_field(
        sd.gas, "element_mass_fractions.carbon"
    )
    assert np.allclose(expected_namedcolumn, obtained_namedcolumn)


def test_cmap_list_input_and_orientation():
    """List input works and colours are looked up as [vertical, horizontal]."""
    from swiftsimio.visualisation.tools.cmaps import bower

    # list/tuple input for both axes
    out = bower([0.1, 0.5], (0.2, 0.8))
    assert out.shape == (2, 4)
    # bower is green at (horizontal=1, vertical=0) and blue at (0, 1)
    green = bower(np.array([1.0]), np.array([0.0]))[0]
    blue = bower(np.array([0.0]), np.array([1.0]))[0]
    assert np.argmax(green[:3]) == 1
    assert np.argmax(blue[:3]) == 2


def test_cmap_no_nan_far_from_control_points():
    """Pixels out of reach of every control point are not NaN."""
    cmap = LinearSegmentedCmap2D(
        colors=[[1.0, 0.0, 0.0]], coordinates=[[0.0, 0.0]], name="single"
    )
    assert not np.isnan(cmap.color_map_grid).any()
    cmap_hsv = LinearSegmentedCmap2DHSV(
        colors=[[1.0, 0.0, 0.0]], coordinates=[[0.0, 0.0]], name="single_hsv"
    )
    assert not np.isnan(cmap_hsv.color_map_grid).any()


def test_image_cmap_rgb(tmp_path):
    """An RGB image (no alpha channel) can be used as a colour map."""
    pytest.importorskip("PIL")
    from PIL import Image
    from swiftsimio.visualisation.tools.cmaps import ImageCmap2D

    filename = tmp_path / "rgb.png"
    Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8)).save(filename)
    out = ImageCmap2D(str(filename))(np.array([0.5]), np.array([0.5]))
    assert out.shape == (1, 4)
    assert out[0, 3] == 1.0
