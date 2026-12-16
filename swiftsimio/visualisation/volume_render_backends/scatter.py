"""
Basic volume render for SPH data.

Takes the 3D positions of the particles and projects them onto a grid.
"""

import numpy as np
from swiftsimio.accelerated import jit, NUM_THREADS, prange
from swiftsimio.visualisation.slice_backends.sph import kernel, kernel_gamma


@jit(nopython=True, fastmath=True)
def scatter(
    x: np.float64,
    y: np.float64,
    z: np.float64,
    m: np.float32,
    h: np.float32,
    res: int,
    box_x: np.float64 = 0.0,
    box_y: np.float64 = 0.0,
    box_z: np.float64 = 0.0,
) -> np.ndarray:
    """
    Create a weighted voxel grid.

    Computes contributions to a voxel grid from particles with positions
    (`x`,`y`,`z`) with smoothing lengths `h` weighted by quantities `m`.
    This includes periodic boundary effects.

    Parameters
    ----------
    x : np.ndarray[np.float64]
        Array of x-positions of the particles. Must be bounded by [0, 1].

    y : np.ndarray[np.float64]
        Array of y-positions of the particles. Must be bounded by [0, 1].

    z : np.ndarray[np.float64]
        Array of z-positions of the particles. Must be bounded by [0, 1].

    m : np.ndarray[np.float32]
        Array of masses (or otherwise weights) of the particles.

    h : np.ndarray[np.float32]
        Array of smoothing lengths of the particles.

    res : int
        The number of voxels along one axis, i.e. this returns a cube
        of res * res * res.

    box_x : np.float64
        Box size in x, in the same rescaled length units as x, y and z.
        Used for periodic wrapping.

    box_y : np.float64
        Box size in y, in the same rescaled length units as x, y and z.
        Used for periodic wrapping.

    box_z : np.float64
        Box size in z, in the same rescaled length units as x, y and z.
        Used for periodic wrapping.

    Returns
    -------
    np.ndarray[np.float32, np.float32, np.float32]
        Voxel grid of quantity.

    See Also
    --------
    scatter_parallel
        Parallel implementation of this function.

    slice_scatter
        Create scatter plot of a slice of data.

    slice_scatter_parallel
        Create scatter plot of a slice of data in parallel.

    Notes
    -----
    Explicitly defining the types in this function allows for a 25-50% performance
    improvement. In our testing, using numpy floats and integers is also an improvement
    over using the numba np.ones.
    """
    # Output np.array for our image
    image = np.zeros((res, res, res), dtype=np.float32)
    maximal_array_index = np.int32(res) - 1

    # Change that integer to a float, we know that our x, y are bounded
    # by [0, 1].
    float_res = np.float32(res)
    pixel_width = 1.0 / float_res

    # We need this for combining with the x_pos and y_pos variables.
    float_res_64 = np.float64(res)

    # If the kernel width is smaller than this, we drop to just PIC method
    drop_to_single_cell = pixel_width * np.sqrt(3.0) / 2.0

    # Pre-calculate this constant for use with the above
    inverse_cell_volume = float_res * float_res * float_res

    if box_x == 0.0:
        xshift_min = 0
        xshift_max = 1
    else:
        xshift_min = -1  # x_min is always at x=0
        xshift_max = int(np.ceil(1 / box_x) + 1)  # tile the box to cover [0, 1]
    if box_y == 0.0:
        yshift_min = 0
        yshift_max = 1
    else:
        yshift_min = -1  # y_min is always at y=0
        yshift_max = int(np.ceil(1 / box_y) + 1)  # tile the box to cover [0, 1]
    if box_z == 0.0:
        zshift_min = 0
        zshift_max = 1
    else:
        zshift_min = -1  # z_min is always at z=0
        zshift_max = int(np.ceil(1 / box_z) + 1)  # tile the box to cover [0, 1]

    for x_pos_original, y_pos_original, z_pos_original, mass, hsml in zip(
        x, y, z, m, h
    ):
        # loop over periodic copies of the particle
        for xshift in range(xshift_min, xshift_max):
            for yshift in range(yshift_min, yshift_max):
                for zshift in range(zshift_min, zshift_max):
                    x_pos = x_pos_original + xshift * box_x
                    y_pos = y_pos_original + yshift * box_y
                    z_pos = z_pos_original + zshift * box_z

                    # Calculate the cell that this particle; use the 64 bit version of the
                    # resolution as this is the same type as the positions
                    particle_cell_x = np.int32(np.floor(float_res_64 * x_pos))
                    particle_cell_y = np.int32(np.floor(float_res_64 * y_pos))
                    particle_cell_z = np.int32(np.floor(float_res_64 * z_pos))

                    # SWIFT stores hsml as the FWHM.
                    kernel_width = kernel_gamma * hsml

                    # The number of cells that this kernel spans
                    cells_spanned = np.int32(1.0 + kernel_width * float_res)

                    if (
                        particle_cell_x + cells_spanned < 0
                        or particle_cell_x - cells_spanned > maximal_array_index
                        or particle_cell_y + cells_spanned < 0
                        or particle_cell_y - cells_spanned > maximal_array_index
                        or particle_cell_z + cells_spanned < 0
                        or particle_cell_z - cells_spanned > maximal_array_index
                    ):
                        # Can happily skip this particle
                        continue

                    if kernel_width < drop_to_single_cell:
                        # Easygame, gg
                        if (
                            particle_cell_x >= 0
                            and particle_cell_x <= maximal_array_index
                            and particle_cell_y >= 0
                            and particle_cell_y <= maximal_array_index
                            and particle_cell_z >= 0
                            and particle_cell_z <= maximal_array_index
                        ):
                            image[
                                particle_cell_x, particle_cell_y, particle_cell_z
                            ] += mass * inverse_cell_volume
                    else:
                        # Now we loop over the square of cells that the kernel lives in
                        for cell_x in range(
                            # Ensure that the lowest x value is 0, otherwise we segfault
                            max(0, particle_cell_x - cells_spanned),
                            # Ensure that the highest x value lies within the np.array
                            # bounds, otherwise we'll segfault (oops).
                            min(
                                particle_cell_x + cells_spanned + 1,
                                maximal_array_index + 1,
                            ),
                        ):
                            # The distance in x to our new favourite cell -- remember that
                            # our x, y are all in a box of [0, 1]; calculate the distance
                            # to the cell centre
                            distance_x = (
                                np.float32(cell_x) + 0.5
                            ) * pixel_width - np.float32(x_pos)
                            distance_x_2 = distance_x * distance_x
                            for cell_y in range(
                                max(0, particle_cell_y - cells_spanned),
                                min(
                                    particle_cell_y + cells_spanned + 1,
                                    maximal_array_index + 1,
                                ),
                            ):
                                distance_y = (
                                    np.float32(cell_y) + 0.5
                                ) * pixel_width - np.float32(y_pos)
                                distance_y_2 = distance_y * distance_y
                                for cell_z in range(
                                    max(0, particle_cell_z - cells_spanned),
                                    min(
                                        particle_cell_z + cells_spanned + 1,
                                        maximal_array_index + 1,
                                    ),
                                ):
                                    distance_z = (
                                        np.float32(cell_z) + 0.5
                                    ) * pixel_width - np.float32(z_pos)
                                    distance_z_2 = distance_z * distance_z

                                    r = np.sqrt(
                                        distance_x_2 + distance_y_2 + distance_z_2
                                    )

                                    kernel_eval = kernel(r, kernel_width)

                                    image[cell_x, cell_y, cell_z] += mass * kernel_eval

    return image


@jit(nopython=True, fastmath=True, parallel=True)
def _block_reach(
    x: np.float64,
    h: np.float32,
    res: int,
    block_size: int,
    box_x: np.float64 = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Find the range of voxels along x that each block of particles can reach.

    Block ``b`` holds the particles ``b * block_size`` to ``(b + 1) * block_size - 1``.
    Particles in snapshots are stored cell by cell, so the particles of a block are
    close together and the range is usually small.

    Parameters
    ----------
    x : np.ndarray[np.float64]
        Array of x-positions of the particles. Must be bounded by [0, 1].

    h : np.ndarray[np.float32]
        Array of smoothing lengths of the particles.

    res : int
        The number of voxels along one axis.

    block_size : int
        The number of particles in each block.

    box_x : np.float64
        Box size in x, in the same rescaled length units as x. Used for periodic
        wrapping.

    Returns
    -------
    first_cell : np.ndarray[np.int32]
        The lowest voxel along x that any particle of each block (or any of its
        periodic copies) can reach.

    last_cell : np.ndarray[np.int32]
        The highest such voxel. ``first_cell > last_cell`` if the block reaches no
        voxel of the grid.
    """
    float_res = np.float32(res)
    float_res_64 = np.float64(res)
    maximal_array_index = np.int32(res) - 1

    if box_x == 0.0:
        xshift_min = 0
        xshift_max = 1
    else:
        xshift_min = -1  # x_min is always at x=0
        xshift_max = int(np.ceil(1 / box_x) + 1)  # tile the box to cover [0, 1]

    number_of_blocks = (x.size + block_size - 1) // block_size
    first_cell = np.empty(number_of_blocks, dtype=np.int32)
    last_cell = np.empty(number_of_blocks, dtype=np.int32)

    for block in prange(number_of_blocks):
        first = np.int32(res)
        last = np.int32(-1)
        for particle in range(
            block * block_size, min((block + 1) * block_size, x.size)
        ):
            # The same quantities as in scatter
            kernel_width = kernel_gamma * h[particle]
            cells_spanned = np.int32(1.0 + kernel_width * float_res)
            for xshift in range(xshift_min, xshift_max):
                particle_cell_x = np.int32(
                    np.floor(float_res_64 * (x[particle] + xshift * box_x))
                )
                first_reached = max(0, particle_cell_x - cells_spanned)
                last_reached = min(maximal_array_index, particle_cell_x + cells_spanned)
                if first_reached > last_reached:
                    # This periodic copy does not reach the grid
                    continue
                first = min(first, first_reached)
                last = max(last, last_reached)
        first_cell[block] = first
        last_cell[block] = last

    return first_cell, last_cell


@jit(nopython=True, fastmath=True)
def _scatter_slab(
    image: np.ndarray,
    x: np.float64,
    y: np.float64,
    z: np.float64,
    m: np.float32,
    h: np.float32,
    res: int,
    first_cell_x: int,
    last_cell_x: int,
    block_first_cell: np.ndarray,
    block_last_cell: np.ndarray,
    block_size: int,
    box_x: np.float64 = 0.0,
    box_y: np.float64 = 0.0,
    box_z: np.float64 = 0.0,
) -> None:
    """
    Add the contributions of some particles to one slab of a voxel grid.

    Only the voxels with ``first_cell_x <= cell_x < last_cell_x`` are written to.
    The particles are taken in order, and blocks of particles that cannot reach
    the slab are skipped, so each of these voxels receives the same contributions,
    in the same order, as it would from :func:`scatter`.

    Parameters
    ----------
    image : np.ndarray[np.float32, np.float32, np.float32]
        Voxel grid of shape ``(res, res, res)`` to add the contributions to.

    x : np.ndarray[np.float64]
        Array of x-positions of the particles. Must be bounded by [0, 1].

    y : np.ndarray[np.float64]
        Array of y-positions of the particles. Must be bounded by [0, 1].

    z : np.ndarray[np.float64]
        Array of z-positions of the particles. Must be bounded by [0, 1].

    m : np.ndarray[np.float32]
        Array of masses (or otherwise weights) of the particles.

    h : np.ndarray[np.float32]
        Array of smoothing lengths of the particles.

    res : int
        The number of voxels along one axis.

    first_cell_x : int
        The first voxel along x in the slab.

    last_cell_x : int
        One past the last voxel along x in the slab.

    block_first_cell : np.ndarray[np.int32]
        The lowest voxel along x that each block of particles can reach (see
        :func:`_block_reach`).

    block_last_cell : np.ndarray[np.int32]
        The highest voxel along x that each block of particles can reach.

    block_size : int
        The number of particles in each block.

    box_x : np.float64
        Box size in x, in the same rescaled length units as x, y and z.
        Used for periodic wrapping.

    box_y : np.float64
        Box size in y, in the same rescaled length units as x, y and z.
        Used for periodic wrapping.

    box_z : np.float64
        Box size in z, in the same rescaled length units as x, y and z.
        Used for periodic wrapping.
    """
    maximal_array_index = np.int32(res) - 1

    # The same quantities as in scatter
    float_res = np.float32(res)
    pixel_width = 1.0 / float_res
    float_res_64 = np.float64(res)
    drop_to_single_cell = pixel_width * np.sqrt(3.0) / 2.0
    inverse_cell_volume = float_res * float_res * float_res

    if box_x == 0.0:
        xshift_min = 0
        xshift_max = 1
    else:
        xshift_min = -1  # x_min is always at x=0
        xshift_max = int(np.ceil(1 / box_x) + 1)  # tile the box to cover [0, 1]
    if box_y == 0.0:
        yshift_min = 0
        yshift_max = 1
    else:
        yshift_min = -1  # y_min is always at y=0
        yshift_max = int(np.ceil(1 / box_y) + 1)  # tile the box to cover [0, 1]
    if box_z == 0.0:
        zshift_min = 0
        zshift_max = 1
    else:
        zshift_min = -1  # z_min is always at z=0
        zshift_max = int(np.ceil(1 / box_z) + 1)  # tile the box to cover [0, 1]

    for block in range(block_first_cell.size):
        if (
            block_last_cell[block] < first_cell_x
            or block_first_cell[block] >= last_cell_x
        ):
            # No particle of this block reaches the slab
            continue
        for particle in range(
            block * block_size, min((block + 1) * block_size, x.size)
        ):
            mass = m[particle]
            hsml = h[particle]

            # SWIFT stores hsml as the FWHM.
            kernel_width = kernel_gamma * hsml

            # The number of cells that this kernel spans
            cells_spanned = np.int32(1.0 + kernel_width * float_res)

            # loop over periodic copies of the particle, skipping a copy as soon
            # as one of its coordinates shows that it cannot reach the slab
            for xshift in range(xshift_min, xshift_max):
                x_pos = x[particle] + xshift * box_x
                particle_cell_x = np.int32(np.floor(float_res_64 * x_pos))
                if (
                    particle_cell_x + cells_spanned < first_cell_x
                    or particle_cell_x - cells_spanned > last_cell_x - 1
                ):
                    continue
                for yshift in range(yshift_min, yshift_max):
                    y_pos = y[particle] + yshift * box_y
                    particle_cell_y = np.int32(np.floor(float_res_64 * y_pos))
                    if (
                        particle_cell_y + cells_spanned < 0
                        or particle_cell_y - cells_spanned > maximal_array_index
                    ):
                        continue
                    for zshift in range(zshift_min, zshift_max):
                        z_pos = z[particle] + zshift * box_z
                        particle_cell_z = np.int32(np.floor(float_res_64 * z_pos))
                        if (
                            particle_cell_z + cells_spanned < 0
                            or particle_cell_z - cells_spanned > maximal_array_index
                        ):
                            continue

                        if kernel_width < drop_to_single_cell:
                            if (
                                particle_cell_x >= first_cell_x
                                and particle_cell_x < last_cell_x
                                and particle_cell_y >= 0
                                and particle_cell_y <= maximal_array_index
                                and particle_cell_z >= 0
                                and particle_cell_z <= maximal_array_index
                            ):
                                image[
                                    particle_cell_x, particle_cell_y, particle_cell_z
                                ] += mass * inverse_cell_volume
                        else:
                            # Only the cells of the kernel that lie in the slab
                            for cell_x in range(
                                max(first_cell_x, particle_cell_x - cells_spanned),
                                min(particle_cell_x + cells_spanned + 1, last_cell_x),
                            ):
                                distance_x = (
                                    np.float32(cell_x) + 0.5
                                ) * pixel_width - np.float32(x_pos)
                                distance_x_2 = distance_x * distance_x
                                for cell_y in range(
                                    max(0, particle_cell_y - cells_spanned),
                                    min(
                                        particle_cell_y + cells_spanned + 1,
                                        maximal_array_index + 1,
                                    ),
                                ):
                                    distance_y = (
                                        np.float32(cell_y) + 0.5
                                    ) * pixel_width - np.float32(y_pos)
                                    distance_y_2 = distance_y * distance_y
                                    for cell_z in range(
                                        max(0, particle_cell_z - cells_spanned),
                                        min(
                                            particle_cell_z + cells_spanned + 1,
                                            maximal_array_index + 1,
                                        ),
                                    ):
                                        distance_z = (
                                            np.float32(cell_z) + 0.5
                                        ) * pixel_width - np.float32(z_pos)
                                        distance_z_2 = distance_z * distance_z

                                        r = np.sqrt(
                                            distance_x_2 + distance_y_2 + distance_z_2
                                        )

                                        kernel_eval = kernel(r, kernel_width)

                                        image[cell_x, cell_y, cell_z] += (
                                            mass * kernel_eval
                                        )

    return


@jit(nopython=True, fastmath=True, parallel=True)
def scatter_parallel(
    x: np.float64,
    y: np.float64,
    z: np.float64,
    m: np.float32,
    h: np.float32,
    res: int,
    box_x: np.float64 = 0.0,
    box_y: np.float64 = 0.0,
    box_z: np.float64 = 0.0,
) -> np.ndarray:
    """
    Parallel implementation of scatter.

    Compute contributions to a voxel grid from particles with positions
    (`x`,`y`,`z`) with smoothing lengths `h` weighted by quantities `m`.
    This includes periodic boundary effects.

    Parameters
    ----------
    x : np.array of np.float64
        Array of x-positions of the particles. Must be bounded by [0, 1].

    y : np.array of np.float64
        Array of y-positions of the particles. Must be bounded by [0, 1].

    z : np.array of np.float64
        Array of z-positions of the particles. Must be bounded by [0, 1].

    m : np.array of np.float32
        Array of masses (or otherwise weights) of the particles.

    h : np.array of np.float32
        Array of smoothing lengths of the particles.

    res : int
        The number of voxels along one axis, i.e. this returns a cube
        of res * res * res.

    box_x : np.float64
        Box size in x, in the same rescaled length units as x, y and z.
        Used for periodic wrapping.

    box_y : np.float64
        Box size in y, in the same rescaled length units as x, y and z.
        Used for periodic wrapping.

    box_z : np.float64
        Box size in z, in the same rescaled length units as x, y and z.
        Used for periodic wrapping.

    Returns
    -------
    np.ndarray of np.float32
        Voxel grid of quantity.

    See Also
    --------
    scatter
        Create voxel grid of quantity.

    slice_scatter
        Create scatter plot of a slice of data.

    slice_scatter_parallel
        Create scatter plot of a slice of data in parallel.

    Notes
    -----
    The grid is split into one slab of voxel planes along x per thread, and each
    thread writes only to the voxels of its own slab, so no copies of the grid are
    needed and the memory used does not depend on the number of threads. Each
    thread goes through the particles in order, skipping blocks of particles that
    cannot reach its slab, so each voxel receives the same contributions in the
    same order as in :func:`scatter` and the result is identical to it.
    """
    image = np.zeros((res, res, res), dtype=np.float32)

    # The range of voxels along x that each block of particles can reach, so that
    # each thread can skip the blocks that do not reach its slab
    block_size = 4096
    block_first_cell, block_last_cell = _block_reach(x, h, res, block_size, box_x)

    for thread in prange(NUM_THREADS):
        _scatter_slab(
            image,
            x,
            y,
            z,
            m,
            h,
            res,
            (res * thread) // NUM_THREADS,
            (res * (thread + 1)) // NUM_THREADS,
            block_first_cell,
            block_last_cell,
            block_size,
            box_x,
            box_y,
            box_z,
        )

    return image
