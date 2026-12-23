"""
Basic volume render for SPH data.

Takes the 3D positions of the particles and projects them onto a grid.
"""

import numpy as np
from swiftsimio.accelerated import jit, NUM_THREADS, prange
from swiftsimio.visualisation.slice_backends.sph import kernel, kernel_gamma

BLOCK_SIZE = 256  # particles in each block that scatter_parallel can skip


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


@jit(nopython=True, fastmath=True)
def _periodic_copies(box: np.float64) -> tuple[int, int]:
    """
    Get the range of periodic copies that covers [0, 1], as in scatter.

    Parameters
    ----------
    box : np.float64
        Box size along one axis, or 0 if it is not periodic.

    Returns
    -------
    tuple[int, int]
        The first copy, and one past the last copy.
    """
    if box == 0.0:
        return 0, 1
    return -1, int(np.ceil(1 / box) + 1)


@jit(nopython=True, fastmath=True)
def _cells_reached(
    position: np.float64, kernel_width: np.float64, res: int, start: int, stop: int
) -> tuple[int, int]:
    """
    Get the range of cells along one axis that a particle contributes to.

    Parameters
    ----------
    position : np.float64
        Position of the particle along the axis.

    kernel_width : np.float64
        Radius at which the kernel of the particle drops to zero.

    res : int
        The number of cells along the axis.

    start : int
        The first cell to consider.

    stop : int
        One past the last cell to consider.

    Returns
    -------
    tuple[int, int]
        The first cell, and one past the last cell.
    """
    if kernel_width < 1.0 / res * np.sqrt(3.0) / 2.0:
        # Small enough that scatter uses a single cell
        first = int(np.floor(res * position))
        last = first + 1
    else:
        # Cells with their centre inside the kernel. scatter calculates distances
        # from the 32 bit position, so do the same here.
        centre = np.float32(position)
        first = int(np.ceil((centre - kernel_width) * res - 0.5))
        last = int(np.floor((centre + kernel_width) * res - 0.5)) + 1
    return max(first, start), min(last, stop)


@jit(nopython=True, fastmath=True, parallel=True)
def _block_ranges(
    x: np.float64, h: np.float32, res: int, box_x: np.float64
) -> np.ndarray:
    """
    Get the range of cells along one axis that each block of particles reaches.

    Parameters
    ----------
    x : np.ndarray[np.float64]
        Array of positions of the particles along the axis.

    h : np.ndarray[np.float32]
        Array of smoothing lengths of the particles.

    res : int
        The number of cells along the axis.

    box_x : np.float64
        Box size along the axis. Used for periodic wrapping.

    Returns
    -------
    np.ndarray[np.int32]
        The first cell, and one past the last cell, for each block.
    """
    number_of_blocks = (x.size + BLOCK_SIZE - 1) // BLOCK_SIZE
    ranges = np.empty((number_of_blocks, 2), dtype=np.int32)
    shift_min, shift_max = _periodic_copies(box_x)

    for block in prange(number_of_blocks):
        start, stop = res, 0
        for i in range(block * BLOCK_SIZE, min((block + 1) * BLOCK_SIZE, x.size)):
            for shift in range(shift_min, shift_max):
                first, last = _cells_reached(
                    x[i] + shift * box_x, kernel_gamma * h[i], res, 0, res
                )
                if first < last:
                    start = min(start, first)
                    stop = max(stop, last)
        ranges[block, 0] = start
        ranges[block, 1] = stop

    return ranges


@jit(nopython=True, fastmath=True)
def _scatter_tile(
    image: np.ndarray,
    x: np.float64,
    y: np.float64,
    z: np.float64,
    m: np.float32,
    h: np.float32,
    x_start: int,
    x_stop: int,
    y_start: int,
    y_stop: int,
    box_x: np.float64,
    box_y: np.float64,
    box_z: np.float64,
) -> None:
    """
    Do the same as scatter, but only for the cells in one tile of an existing image.

    Parameters
    ----------
    image : np.ndarray[np.float32, np.float32, np.float32]
        Voxel grid to add the particles to.

    x, y, z : np.ndarray[np.float64]
        Arrays of positions of the particles.

    m : np.ndarray[np.float32]
        Array of masses (or otherwise weights) of the particles.

    h : np.ndarray[np.float32]
        Array of smoothing lengths of the particles.

    x_start, x_stop : int
        The first cell of the tile in x, and one past the last.

    y_start, y_stop : int
        The first cell of the tile in y, and one past the last.

    box_x, box_y, box_z : np.float64
        Box size along each axis. Used for periodic wrapping.
    """
    res = image.shape[2]
    float_res = np.float32(res)
    pixel_width = 1.0 / float_res
    drop_to_single_cell = pixel_width * np.sqrt(3.0) / 2.0
    inverse_cell_volume = float_res * float_res * float_res

    xshift_min, xshift_max = _periodic_copies(box_x)
    yshift_min, yshift_max = _periodic_copies(box_y)
    zshift_min, zshift_max = _periodic_copies(box_z)

    for x_pos_original, y_pos_original, z_pos_original, mass, hsml in zip(
        x, y, z, m, h
    ):
        kernel_width = kernel_gamma * hsml

        # loop over periodic copies of the particle, skipping those that miss the tile
        for xshift in range(xshift_min, xshift_max):
            x_pos = x_pos_original + xshift * box_x
            x_first, x_last = _cells_reached(x_pos, kernel_width, res, x_start, x_stop)
            if x_first >= x_last:
                continue
            for yshift in range(yshift_min, yshift_max):
                y_pos = y_pos_original + yshift * box_y
                y_first, y_last = _cells_reached(
                    y_pos, kernel_width, res, y_start, y_stop
                )
                if y_first >= y_last:
                    continue
                for zshift in range(zshift_min, zshift_max):
                    z_pos = z_pos_original + zshift * box_z
                    z_first, z_last = _cells_reached(z_pos, kernel_width, res, 0, res)
                    if z_first >= z_last:
                        continue

                    if kernel_width < drop_to_single_cell:
                        image[x_first, y_first, z_first] += mass * inverse_cell_volume
                        continue

                    for cell_x in range(x_first, x_last):
                        distance_x = (
                            np.float32(cell_x) + 0.5
                        ) * pixel_width - np.float32(x_pos)
                        distance_x_2 = distance_x * distance_x
                        for cell_y in range(y_first, y_last):
                            distance_y = (
                                np.float32(cell_y) + 0.5
                            ) * pixel_width - np.float32(y_pos)
                            distance_xy_2 = distance_x_2 + distance_y * distance_y
                            if distance_xy_2 > kernel_width * kernel_width:
                                continue
                            # Looping over a slice from 0 lets numba vectorise this
                            column = image[cell_x, cell_y, z_first:z_last]
                            for i in range(column.size):
                                distance_z = (
                                    np.float32(np.int32(z_first + i)) + 0.5
                                ) * pixel_width - np.float32(z_pos)
                                r = np.sqrt(distance_xy_2 + distance_z * distance_z)
                                column[i] += mass * kernel(r, kernel_width)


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
    This ignores boundary effects.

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
    Each thread fills its own tiles of the grid (square in x and y, and the full
    length in z), so the threads can share one grid. Particles are taken in order in
    every tile, so the result is identical to that of scatter. Blocks of particles
    that do not reach a tile are skipped, which works best if neighbouring particles
    are close together in the arrays, as they are in snapshots.
    """
    output = np.zeros((res, res, res), dtype=np.float32)

    x_ranges = _block_ranges(x, h, res, box_x)
    y_ranges = _block_ranges(y, h, res, box_y)

    # At most 32 cells wide, and small enough to have at least 4 tiles per thread
    tile_size = max(1, min(32, res // int(np.ceil(np.sqrt(4 * NUM_THREADS)))))
    tiles_per_side = (res + tile_size - 1) // tile_size

    for thread in prange(NUM_THREADS):
        # Deal the tiles out in turn, to spread dense regions over the threads
        for tile in range(thread, tiles_per_side**2, NUM_THREADS):
            x_start = (tile // tiles_per_side) * tile_size
            y_start = (tile % tiles_per_side) * tile_size
            x_stop = min(x_start + tile_size, res)
            y_stop = min(y_start + tile_size, res)

            for block in range(x_ranges.shape[0]):
                if (
                    x_ranges[block, 0] < x_stop
                    and x_ranges[block, 1] > x_start
                    and y_ranges[block, 0] < y_stop
                    and y_ranges[block, 1] > y_start
                ):
                    i = slice(block * BLOCK_SIZE, (block + 1) * BLOCK_SIZE)
                    _scatter_tile(
                        output,
                        x[i],
                        y[i],
                        z[i],
                        m[i],
                        h[i],
                        x_start,
                        x_stop,
                        y_start,
                        y_stop,
                        box_x,
                        box_y,
                        box_z,
                    )

    return output
