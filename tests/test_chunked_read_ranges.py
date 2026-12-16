"""Test reading subsets from a chunked HDF5 file."""

import h5py
import numpy as np
import swiftsimio
from swiftsimio.accelerated import (
    get_chunk_ranges,
    extract_ranges_from_chunks,
    expand_ranges,
    read_ranges_from_file_chunked,
)
from .helper import create_in_memory_hdf5


def test_get_chunk_ranges():
    """
    Test converting ranges to chunked equivalents.

    If the chunk is length 5, then any range should expand to cover
    the interval of 5 elements of chunks that it touches. Duplicate ranges
    should be removed and consecutive ranges should be merged in the result.
    """
    ranges = np.array([[0, 2], [2, 4], [11, 17], [21, 23], [24, 25]])
    chunk_size = 5
    length = 25

    correct_chunk_ranges = np.array([[0, 5], [10, 25]])
    chunk_ranges = get_chunk_ranges(ranges, chunk_size, length)

    assert np.array_equal(chunk_ranges, correct_chunk_ranges)

    return


def test_expand_chunked_ranges():
    """
    Check the range-to-chunk step of handling chunked ranges.

    If the chunk is length 5, then any range should expand to cover
    the interval of 5 elements of chunks that it touches.
    """
    length = 15
    chunk_size = 5
    data = np.arange(length, dtype=np.int32)
    ranges = np.array([[0, 2], [2, 4], [7, 8], [10, 15]])
    chunk_ranges = get_chunk_ranges(ranges, chunk_size, length)

    correct_extraction = np.array([0, 1, 2, 3, 7, 10, 11, 12, 13, 14])
    extracted = extract_ranges_from_chunks(data, chunk_ranges, ranges)

    assert np.array_equal(extracted, correct_extraction)

    return


def test_expand_ranges():
    """Check the conversion from ranges to an array of indices."""
    ranges = np.array([[0, 2], [2, 4], [7, 8], [10, 10]])

    correct_expansion = np.array([0, 1, 2, 3, 7])
    expanded_ranges = expand_ranges(ranges)

    assert np.array_equal(expanded_ranges, correct_expansion)

    return


def test_unsorted_and_nested_chunked_ranges():
    """Unsorted or nested ranges should produce valid chunks and exact reads."""
    ranges = np.array([[10, 20], [0, 10]])
    chunk_ranges = get_chunk_ranges(ranges, chunk_size=5, array_length=20)
    assert np.array_equal(chunk_ranges, np.array([[0, 20]]))

    nested = np.array([[0, 12], [2, 4]])
    assert np.array_equal(
        get_chunk_ranges(nested, chunk_size=5, array_length=20),
        np.array([[0, 15]]),
    )

    with create_in_memory_hdf5() as f:
        dset = f.create_dataset(
            "data", data=np.arange(20, dtype=np.float64), chunks=(5,)
        )
        out = read_ranges_from_file_chunked(
            dset, ranges, output_shape=20, output_type=np.float64
        )
        assert np.array_equal(
            out, np.concatenate([np.arange(10, 20), np.arange(0, 10)])
        )


def test_mask_mpi_tied_offsets_chunked_read(tmp_path):
    """Empty cells in PartType0 must not leave PartType1 cell offsets unsorted."""
    snap = tmp_path / "mpi_tied_offsets.hdf5"
    with h5py.File(snap, "w") as f:
        h = f.create_group("Header")
        h.attrs["BoxSize"] = np.array([10.0, 10.0, 10.0])
        h.attrs["NumPart_ThisFile"] = np.array([0, 20, 0, 0, 0, 0], dtype=np.int64)
        h.attrs["NumPart_Total"] = np.array([0, 20, 0, 0, 0, 0], dtype=np.int64)
        h.attrs["NumPart_Total_HighWord"] = np.zeros(6, dtype=np.int64)
        h.attrs["NumFilesPerSnapshot"] = np.array([1])
        h.attrs["Scale-factor"] = np.array([1.0])
        h.attrs["Redshift"] = np.array([0.0])
        h.attrs["Time"] = np.array([1.0])
        h.attrs["Dimension"] = np.array([3])
        h.attrs["RunName"] = b"test"

        u = f.create_group("Units")
        u.attrs["Unit mass in cgs (U_M)"] = np.array([1.98841e43])
        u.attrs["Unit length in cgs (U_L)"] = np.array([3.08567758e24])
        u.attrs["Unit time in cgs (U_t)"] = np.array([3.08567758e19])
        u.attrs["Unit current in cgs (U_I)"] = np.array([1.0])
        u.attrs["Unit temperature in cgs (U_T)"] = np.array([1.0])

        c = f.create_group("Cells")
        cm = c.create_group("Meta-data")
        cm.attrs["dimension"] = np.array([2, 1, 1])
        cm.attrs["nr_cells"] = np.array([2])
        cm.attrs["size"] = np.array([5.0, 10.0, 10.0])
        c.create_dataset("Centres", data=np.array([[2.5, 5.0, 5.0], [7.5, 5.0, 5.0]]))
        cnt = c.create_group("Counts")
        cnt.create_dataset("PartType0", data=np.array([0, 0], dtype=np.int64))
        cnt.create_dataset("PartType1", data=np.array([10, 10], dtype=np.int64))
        off = c.create_group("OffsetsInFile")
        off.create_dataset("PartType0", data=np.array([0, 0], dtype=np.int64))
        off.create_dataset("PartType1", data=np.array([10, 0], dtype=np.int64))

        p0 = f.create_group("PartType0")
        p0_m = p0.create_dataset("Masses", data=np.zeros(0, dtype=np.float64))
        for k, v in [
            ("U_M exponent", [1.0]),
            ("U_L exponent", [0.0]),
            ("U_t exponent", [0.0]),
            ("U_I exponent", [0.0]),
            ("U_T exponent", [0.0]),
            ("a-scale exponent", [0.0]),
            ("h-scale exponent", [0.0]),
            (
                "Conversion factor to CGS (not including cosmological corrections)",
                [1.0],
            ),
            (
                "Conversion factor to physical CGS (including cosmological corrections)",
                [1.0],
            ),
            ("Description", b"Masses"),
            ("Expression for physical CGS units", b"1"),
            ("Value stored as physical", [1]),
            ("Property can be converted to comoving", [1]),
        ]:
            p0_m.attrs[k] = v

        p1 = f.create_group("PartType1")
        p1_m = p1.create_dataset(
            "Masses", data=np.arange(20, dtype=np.float64), chunks=(5,)
        )
        for k, v in p0_m.attrs.items():
            p1_m.attrs[k] = v

    m = swiftsimio.mask(snap)
    m.constrain_spatial(
        [[0 * m.metadata.boxsize[0], m.metadata.boxsize[0]], None, None]
    )
    data = swiftsimio.load(snap, mask=m)
    assert np.array_equal(
        data.dark_matter.masses.to_value(), np.arange(20, dtype=np.float64)
    )
    counts, offsets = m._get_masked_counts_offsets()
    assert np.array_equal(counts["dark_matter"], np.array([10, 10]))
    assert np.array_equal(offsets["dark_matter"], np.array([0, 10]))
