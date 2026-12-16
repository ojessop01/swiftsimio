"""Tests the rotation matrix calculations."""

import warnings
import pytest
from swiftsimio.visualisation.rotation import rotation_matrix_from_vector
import numpy as np


def test_basic_rotation_with_vector():
    """Tests to see if the expected rotation matrix rotates given vectors."""
    # Note original direction is set to be 0.0, 0.0, 1.0
    test_vectors = 2.0 * (np.random.rand(300).reshape((100, 3)) - 0.5)

    for test_vector in test_vectors:
        for index, direction in enumerate(["x", "y", "z"]):
            rotation_matrix = rotation_matrix_from_vector(test_vector, direction)

            rotated_vector = np.matmul(
                rotation_matrix, test_vector / np.linalg.norm(test_vector)
            )

            expected_vector = np.array([0, 0, 0], dtype=np.float64)
            expected_vector[index] = 1.0

            assert np.isclose(expected_vector, rotated_vector).all()


@pytest.mark.parametrize("axis", ["x", "y", "z"])
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_rotation_collinear_vectors(axis, sign):
    """Aligned and anti-aligned vectors give proper rotations (det = +1)."""
    index = {"x": 0, "y": 1, "z": 2}[axis]
    vector = np.zeros(3)
    vector[index] = sign
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rotation_matrix = rotation_matrix_from_vector(vector, axis)
    assert np.isclose(np.linalg.det(rotation_matrix), 1.0)
    expected = np.zeros(3)
    expected[index] = 1.0
    assert np.allclose(rotation_matrix @ vector, expected)
    if sign > 0:
        assert np.allclose(rotation_matrix, np.identity(3))
