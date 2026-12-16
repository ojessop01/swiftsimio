"""Tests for the accelerated functions."""

from swiftsimio.accelerated import (
    ranges_from_array,
    read_ranges_from_file,
    index_dataset,
    list_of_strings_to_arrays,
)

import numpy as np

from .helper import create_in_memory_hdf5


def test_ranges_from_array():
    """Tests ranges from array using the example given."""
    my_array = np.array([0, 1, 2, 3, 5, 6, 7, 9, 11, 12, 13], dtype=int)

    out = np.array([[0, 4], [5, 8], [9, 10], [11, 14]])
    result = ranges_from_array(my_array)
    assert (result == out).all()
    assert result.dtype == np.dtype("int")

    return


def test_ranges_from_array_non_contiguous():
    """Tests the ranges from array funciton with no contiguous input."""
    my_array = np.array([77, 34483, 234582, 123412341324], dtype=int)

    out = np.array(
        [[77, 78], [34483, 34484], [234582, 234583], [123412341324, 123412341325]]
    )

    assert (ranges_from_array(my_array) == out).all()


def test_ranges_from_array_empty():
    """Tests the ranges from array function when the array is empty."""
    my_array = np.array([])

    out = np.array([[0, 0]])
    result = ranges_from_array(my_array)
    assert (result == out).all()
    assert result.dtype == np.dtype("int")


def test_read_ranges_from_file():
    """Test reading ranges from file using a numpy array as a pseudo-dataset."""
    # In memory hdf5 file
    file_handle = create_in_memory_hdf5()
    handle = file_handle.create_dataset("test", data=np.arange(1000))
    ranges = np.array([[77, 79], [81, 81], [88, 98], [204, 204]])
    output_size = 2 + 10
    output_type = type(handle[0])

    expected = np.array([77, 78, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97])
    out = read_ranges_from_file(handle, ranges, output_size, output_type)

    assert (out == expected).all()

    file_handle.close()


def test_index_dataset():
    """Tests index_dataset using a numpy array to approximate a dataset."""
    memfile = create_in_memory_hdf5()
    data = memfile.create_dataset("test", data=np.arange(1000))
    mask = np.unique(np.random.randint(0, 1000, 100))

    true = data[list(mask)]

    assert (index_dataset(data, mask) == true).all()

    memfile.close()


def test_index_dataset_h5py():
    """Tests the index_dataset function on a real HDF5 dataset."""
    memfile = create_in_memory_hdf5()

    data = np.arange(100000)
    mask = np.unique(np.random.randint(0, 100000, 10000))

    dataset = memfile.create_dataset("Test", data=data)

    assert (index_dataset(dataset, mask) == data[mask]).all()

    memfile.close()


def test_list_of_strings_to_arrays():
    """Tests list_of_strings_to_arrays."""
    lines = ["    0     0.0000    1.0e-3    14.0", "    7     3.0000    1.0e-3    14.0"]

    expected_output = [
        np.array([0, 7], dtype=np.int64),
        np.array([0, 3], dtype=np.float64),
        np.array([1e-3, 1e-3], dtype=np.float64),
        np.array([14, 14], dtype=np.float64),
    ]

    output = list_of_strings_to_arrays(lines)

    for expected, real in zip(expected_output, output):
        assert expected.dtype == real.dtype
        assert (expected == real).all()

    return


def test_ranges_from_array_duplicates():
    """Duplicate sorted indices do not produce overlapping ranges."""
    my_array = np.array([5, 5, 6, 10, 10], dtype=int)
    assert np.array_equal(ranges_from_array(my_array), np.array([[5, 7], [10, 11]]))


def test_index_dataset_empty_and_multidim():
    """index_dataset supports empty and 2D/3D datasets."""
    memfile = create_in_memory_hdf5()
    try:
        empty_dset = memfile.create_dataset(
            "empty", data=np.empty((0, 3), dtype=np.float32)
        )
        out_empty = index_dataset(empty_dset, np.array([], dtype=int))
        assert out_empty.shape == (0, 3)
        assert out_empty.dtype == np.float32

        data_3d = np.arange(60, dtype=np.float64).reshape((10, 2, 3))
        dset_3d = memfile.create_dataset("d3", data=data_3d, chunks=(4, 2, 3))
        idx = np.array([1, 2, 7], dtype=int)
        assert np.array_equal(index_dataset(dset_3d, idx), data_3d[idx])
    finally:
        memfile.close()


def test_list_of_strings_to_arrays_edge_cases():
    """list_of_strings_to_arrays handles empty input, uppercase E, and mixed int/float."""
    assert list_of_strings_to_arrays([]) == []
    lines = ["0 1E-3 2", "1 2.5 3.5"]
    out = list_of_strings_to_arrays(lines)
    assert out[0].dtype == np.int64 and np.array_equal(out[0], [0, 1])
    assert out[1].dtype == np.float64 and np.allclose(out[1], [1e-3, 2.5])
    assert out[2].dtype == np.float64 and np.allclose(out[2], [2.0, 3.5])
