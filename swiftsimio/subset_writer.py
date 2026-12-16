"""Functions for reading a subset of a SWIFT dataset and writing it to a new file."""

from swiftsimio.masks import SWIFTMask
from swiftsimio.accelerated import read_ranges_from_file
from swiftsimio._file_utils import is_dataset, is_soft_link
import swiftsimio.metadata as metadata

import h5py
import numpy as np


def _get_swift_name(name: str) -> str:
    """
    Return the particle type name used in SWIFT.

    Parameters
    ----------
    name : str
        Swiftsimio particle name (e.g. ``"gas"``).

    Returns
    -------
    str
        SWIFT particle type corresponding to ``name`` (e.g. ``"PartType0"``).
    """
    part_type_names = [
        k for k, v in metadata.particle_types.particle_name_underscores.items()
    ]
    part_types = [
        v for k, v in metadata.particle_types.particle_name_underscores.items()
    ]
    return part_type_names[part_types.index(name)]


def _get_dataset_mask(mask: SWIFTMask, dataset_name: str) -> np.ndarray | None:
    """
    Return appropriate mask for given dataset.

    Parameters
    ----------
    mask : SWIFTMask
        The mask used to define subset that is written to new snapshot.

    dataset_name : str
        The name of the dataset we're interested in. This is the name from the
        hdf5 file (i.e. "PartType0", rather than "gas").

    Returns
    -------
    np.ndarray
        Mask for the appropriate dataset.
    """
    if mask.metadata.shared_cell_counts:
        return getattr(mask, "_shared", None)
    elif "PartType" in dataset_name:
        part_type = dataset_name.lstrip("/").split("/")[0]
        mask_name = metadata.particle_types.particle_name_underscores[part_type]
        return getattr(mask, f"{mask_name}", None)
    else:
        return None


def _get_dataset_size(mask: SWIFTMask, dataset_name: str) -> int | None:
    """
    Return appropriate mask size for given dataset.

    Parameters
    ----------
    mask : SWIFTMask
        The mask used to define subset that is written to new snapshot.

    dataset_name : str
        The name of the dataset we're interested in. This is the name from the
        hdf5 file (i.e. ``"PartType0"``, rather than ``"gas"``).

    Returns
    -------
    int
        Size of the requested dataset.
    """
    if mask.metadata.shared_cell_counts:
        return getattr(mask, "_shared_size", None)
    elif "PartType" in dataset_name:
        part_type = dataset_name.lstrip("/").split("/")[0]
        mask_name = metadata.particle_types.particle_name_underscores[part_type]
        return getattr(mask, f"{mask_name}_size", None)
    else:
        return None


def _find_datasets(
    input_file: h5py.File,
    dataset_names: list[str] = [],
    path: str | None = None,
    recurse: bool = False,
) -> list[str]:
    """
    Recursively find all of the datasets in the snapshot and write them to a list.

    Parameters
    ----------
    input_file : h5py.File
        HDF5 file handle for snapshot.

    dataset_names : list, optional
        Names of datasets found in the snapshot.

    path : str, optional
        The path to the current location in the snapshot.

    recurse : bool
        Whether this is a recursive call.

    Returns
    -------
    list of str
        Names of datasets in ``path`` in ``input_file``.
    """
    if not recurse:
        dataset_names = []
    if path is not None:
        keys = input_file[path].keys()
    else:
        keys = input_file.keys()
        path = ""

    for key in keys:
        subpath = f"{path}/{key}"
        if is_dataset(input_file[subpath]):
            dataset_names.append(subpath)
        elif input_file[subpath].keys() is not None:
            _find_datasets(input_file, dataset_names, subpath, recurse=True)

    return dataset_names


def _find_links(
    input_file: h5py.File,
    link_names: list | None = None,
    link_paths: list | None = None,
    path: str | None = None,
    recurse: bool = False,
) -> tuple[list[str], list[str]]:
    """
    Recursively find all of the links in the snapshot and write them to a list.

    Parameters
    ----------
    input_file : h5py.File
        HDF5 file handle for snapshot.

    link_names : list, optional
        Names of links found in the snapshot.

    link_paths : list, optional
        Paths where links found in the snapshot point to.

    path : str, optional
        The path to the current location in the snapshot.

    recurse : bool, optional
        Internal flag indicating a recursive call.

    Returns
    -------
    list of str
        List of the names in ``input_file``.

    list of str
        List of the paths in ``input_file``.
    """
    if not recurse:
        link_names = []
        link_paths = []

    if path is not None:
        keys = input_file[path].keys()
    else:
        keys = input_file.keys()
        path = ""

    for key in keys:
        subpath = f"{path}/{key}"
        dataset = input_file.get(subpath, getlink=True)
        if is_soft_link(dataset):
            link_names.append(subpath.lstrip("/"))
            link_paths.append(dataset.path)
        elif getattr(input_file[subpath], "keys", lambda: None)() is not None:
            # has `keys` so it's not a Dataset
            _find_links(input_file, link_names, link_paths, subpath, recurse=True)

    return link_names, link_paths


def _update_metadata_counts(
    infile: h5py.File, outfile: h5py.File, mask: SWIFTMask
) -> None:
    """
    Recalculate the cell particle counts and offsets from particles present in the subset.

    Parameters
    ----------
    infile : h5py.File
        File handle for input snapshot.

    outfile : h5py.File
        File handle for output subset of snapshot.

    mask : SWIFTMask
        The mask being used to define the subset.
    """
    offsets_path = (
        "Cells/OffsetsInFile" if "Cells/OffsetsInFile" in infile else "Cells/Offsets"
    )
    outfile.create_group("Cells")
    outfile.create_group("Cells/Counts")
    outfile.create_group(offsets_path)

    # Get the particle counts and offsets in the cells
    particle_counts, particle_offsets = mask._get_masked_counts_offsets()

    # Loop over each particle type in the cells and update their counts
    counts_dsets = _find_datasets(infile, path="/Cells/Counts")
    for part_type in particle_counts:
        for dset in counts_dsets:
            if mask.metadata.shared_cell_counts:
                outfile[dset] = particle_counts[part_type]
            elif _get_swift_name(part_type) in dset:
                outfile[dset] = particle_counts[part_type]

    # Loop over each particle type in the cells and update their offsets
    offsets_dsets = _find_datasets(infile, path=offsets_path)
    for part_type in particle_offsets:
        for dset in offsets_dsets:
            if mask.metadata.shared_cell_counts:
                outfile[dset] = particle_offsets[part_type]
            elif _get_swift_name(part_type) in dset:
                outfile[dset] = particle_offsets[part_type]

    # Copy the cell centres and metadata
    infile.copy("/Cells/Centres", outfile, name="/Cells/Centres")
    outfile["/Cells/Centres"][...] = outfile["/Cells/Centres"][...][mask.cell_sort,]
    infile.copy("/Cells/Meta-data", outfile, name="/Cells/Meta-data")
    if (
        "MinPositions" in infile["/Cells"].keys()
        and "MaxPositions" in infile["/Cells"].keys()
    ):
        infile.copy("/Cells/MinPositions", outfile, name="/Cells/MinPositions")
        infile.copy("/Cells/MaxPositions", outfile, name="/Cells/MaxPositions")
        for k, v in outfile["/Cells/MinPositions"].items():
            outfile[f"/Cells/MinPositions/{k}"][...] = v[...][mask.cell_sort,]
        for k, v in outfile["/Cells/MaxPositions"].items():
            outfile[f"/Cells/MaxPositions/{k}"][...] = v[...][mask.cell_sort,]


def _write_metadata(
    infile: h5py.File, outfile: h5py.File, links_list: list[str], mask: SWIFTMask
) -> None:
    """
    Copy over all the metadata from snapshot to output file.

    We modify the ``OutputType`` and ``NumPart_ThisFile`` attributes in ``Header`` for
    snapshots, and ``OutputType`` and ``NumSubhalos_ThisFile`` for SOAP files.

    Parameters
    ----------
    infile : h5py.File
        HDF5 file handle for input snapshot.

    outfile : h5py.File
        HDF5 file handle for output subset.

    links_list : list
        Names of links found in the snapshot.

    mask : SWIFTMask
        The mask being used to define subset.
    """
    _update_metadata_counts(infile, outfile, mask)

    skip_set = (
        {link.lstrip("/") for link in links_list}
        | {"Cells"}
        | {group.split("/")[0] for group in mask.metadata.present_groups}
    )
    for field in infile.keys():
        if field not in skip_set:
            # HDF5<14 can segfault for these groups when infile.copy() is called
            # due to the arrays of strings stored in the attributes
            output_type = infile[field].attrs.get("OutputType", "FullVolume")
            if hasattr(output_type, "decode"):
                output_type = output_type.decode()
            if field in ["Header", "Parameters"]:
                header = outfile.create_group(field)
                for k, v in infile[field].attrs.items():
                    if k == "OutputType":
                        v = {
                            "FullVolume": "VolumeSubset",
                            "SOAP": "SOAPSubset",
                            "FOF": "FOFSubset",
                            "VolumeSubset": "VolumeSubset",
                            "SOAPSubset": "SOAPSubset",
                            "FOFSubset": "FOFSubset",
                        }[output_type]
                    elif k == "NumPart_ThisFile" and output_type in [
                        "FullVolume",
                        "VolumeSubset",
                    ]:
                        v = [
                            0
                            if old_count == 0
                            else _get_dataset_size(mask, f"PartType{ptype}")
                            for ptype, old_count in enumerate(
                                infile["Header"].attrs["NumPart_ThisFile"]
                            )
                        ]
                    elif k == "NumSubhalos_ThisFile" and output_type in [
                        "SOAP",
                        "SOAPSubset",
                    ]:
                        v = [_get_dataset_size(mask, "_shared")]
                    elif k == "NumGroup_ThisFile" and output_type in [
                        "FOF",
                        "FOFSubset",
                    ]:
                        v = [_get_dataset_size(mask, "_shared")]
                    header.attrs[k] = v
            else:
                infile.copy(field, outfile)


def _write_datasubset(
    infile: h5py.File,
    outfile: h5py.File,
    mask: SWIFTMask,
    dataset_names: list[str],
    links_list: list[str],
) -> None:
    """
    Write subset of all datasets contained in snapshot according to specified mask.

    Parameters
    ----------
    infile : h5py.File
        HDF5 file handle for input snapshot.

    outfile : h5py.File
        HDF5 file handle for output subset.

    mask : SWIFTMask
        The mask used to define the subset.

    dataset_names : list
        Names of datasets found in the snapshot.

    links_list : list
        Names of links found in the snapshot.
    """
    skip_links = {link.lstrip("/") for link in links_list}
    skip_segments = {"Cells", "SubgridScheme", "PartTypeNames"}
    if mask is not None:
        for name in dataset_names:
            stripped = name.lstrip("/")
            if (
                stripped in skip_links
                or any(seg in skip_segments for seg in stripped.split("/"))
                or any(stripped.startswith(f"{link}/") for link in skip_links)
            ):
                continue

            # get output dtype and shape (preserving all trailing dimensions)
            dset = infile[name]
            output_type = dset.dtype
            mask_size = _get_dataset_size(mask, name)
            output_shape = (mask_size, *dset.shape[1:])

            if (dataset_mask := _get_dataset_mask(mask, name)) is None:
                raise RuntimeError(f"Could not find mask for dataset `{name}`.")
            subset = read_ranges_from_file(
                dset,
                dataset_mask,
                output_shape=output_shape,
                output_type=output_type,
            )

            # Write the subset
            outfile.create_dataset(name, data=subset)
            for attr_name, attr_value in infile[name].attrs.items():
                outfile[name].attrs.create(attr_name, attr_value)


def _connect_links(
    outfile: h5py.File, links_list: list[str], paths_list: list[str]
) -> None:
    """
    Connect up the links to the appropriate paths.

    Parameters
    ----------
    outfile : h5py.File
        File containing the hdf5 subset.

    links_list : list of str
        List of names of soft links.

    paths_list : list of str
        List of paths specifying how to link each soft link.
    """
    for i in range(len(links_list)):
        outfile[links_list[i]] = h5py.SoftLink(paths_list[i])


def write_subset(
    output_file: str, mask: SWIFTMask, allow_unconstrained: bool = False
) -> None:
    """
    Write subset of data according to specified mask to new data file.

    Parameters
    ----------
    output_file : str
        Path to output file for data subset.

    mask : SWIFTMask
        The mask used to define subset that is written to new snapshot.

    allow_unconstrained : bool
        Set to ``True`` to allow a mask with no constraints applied, this would normally
        result in a full copy of the data to a new file.

    Raises
    ------
    ValueError
        If the ``mask`` has no constraints applied, unless ``allow_unconstrained`` is set
        to ``True``.
    """
    if not mask.constrained and not allow_unconstrained:
        raise ValueError(
            "Mask does not have any constraint applied, this will result in a full copy "
            "(not subset) of the data and is probably unintentional. Apply a mask "
            "constraint first, or override this error with `allow_unconstrained=True`."
        )
    # Open the files
    mask.convert_masks_to_ranges()
    infile: h5py.File
    with mask.metadata.open_file() as infile, h5py.File(output_file, "w") as outfile:
        # Write metadata and data subset
        list_of_links, list_of_link_paths = _find_links(infile)
        _write_metadata(infile, outfile, list_of_links, mask)
        _write_datasubset(infile, outfile, mask, _find_datasets(infile), list_of_links)
        _connect_links(outfile, list_of_links, list_of_link_paths)
