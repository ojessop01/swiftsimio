"""
Nested multi-resolution volume render backend for SPH data.

Particles whose smoothing kernels span many voxels at the target resolution
are scattered onto successively coarser sub-grids and then trilinearly
upsampled back to the target resolution.  This bounds the per-particle work
regardless of smoothing length, giving large speedups for simulations with
wide kernel-size distributions (e.g. zoom-in runs or IGM particles).

Notes
-----
Algorithm:

1. For each particle compute how many finest-grid cells its compact-support
   kernel spans::

       support_cells = kernel_gamma * h * res

2. Assign particle to level ``L`` where::

       L = clip(ceil(log2(support_cells / ntarget)), 0, nlevels)

   Level 0 is the finest grid (``res``); level ``L`` uses a grid of size
   ``res // 2**L``.  At their assigned level every kernel has a support
   radius of at most ``ntarget`` cells, bounding the number of voxels visited
   per particle.

3. Scatter each level's particles onto their coarse grid.

4. Collapse the hierarchy coarse-to-fine: trilinearly upsample each coarse
   grid and accumulate it into the next finer grid.

5. Return the finest grid.

The algorithm follows a novel Sparse Multi-Scale Grid algorithm
(as described in Benitez-Llambay 2025, doi:10.3847/2515-5172/addab2)
to place particles on a grid using an Adaptive Mesh Refinement (AMR)
approach.

Resolution constraints: ``res`` must be even and divisible by ``2**nlevels``
so that each level has an integer grid size.  With the default ``nlevels=4``
this requires ``res`` to be a multiple of 16.
"""

from math import ceil, floor, sqrt

import numpy as np
from numpy.typing import NDArray

from numba import get_num_threads, njit, prange

from swiftsimio.visualisation.nested_grids import (
    assign_levels,
    prepare_particle_arrays,
    validate_hierarchy,
)
from swiftsimio.visualisation.slice_backends.sph import (
    kernel_gamma,
    kernel_constant,
)
from swiftsimio.visualisation.volume_render_backends.scatter import (
    BLOCK_SIZE,
    _periodic_copies,
)

# Number of cells along z that are deposited together. A fixed number of cells can be
# vectorised even if the kernel is small; numba does not vectorise groups of 8.
GROUP_SIZE = 16


@njit(
    fastmath=True,
    cache=True,
    nogil=True,
    boundscheck=False,
    error_model="numpy",
    inline="always",
)
def _deposit_cells(
    destination: NDArray[np.float32],
    first_cell: int,
    number_of_cells: int,
    dz_first: np.float32,
    dx_dy_2: np.float32,
    inverse_radius_cells: np.float32,
    weighted_prefactor: np.float32,
) -> None:
    """
    Add the kernel of one particle to consecutive cells along z.

    Parameters
    ----------
    destination : np.ndarray[float32]
        Flat output array.
    first_cell : int
        Index of the first cell in ``destination``.
    number_of_cells : int
        Number of cells to add to.
    dz_first : float32
        Distance along z from the particle to the centre of the first cell, in cells.
    dx_dy_2 : float32
        Squared distance in x and y from the particle to the cells.
    inverse_radius_cells : float32
        One over the kernel support radius, in cells.
    weighted_prefactor : float32
        Amplitude of the kernel, including the mass of the particle.
    """
    # Wendland-C2: W(r,H) = (21/2π) H⁻³ (1 - r/H)⁴ (1 + 4r/H), and zero if r > H
    for i in range(number_of_cells):
        dz = dz_first + np.float32(np.int32(i))
        ratio = sqrt(dx_dy_2 + dz * dz) * inverse_radius_cells
        one_minus_ratio = max(np.float32(1.0) - ratio, np.float32(0.0))
        one_minus_ratio_2 = one_minus_ratio * one_minus_ratio
        # An unsigned index cannot be negative. Checking for that stops vectorisation.
        destination[np.uint64(first_cell + i)] += (
            weighted_prefactor
            * one_minus_ratio_2
            * one_minus_ratio_2
            * (np.float32(1.0) + np.float32(4.0) * ratio)
        )


@njit(
    fastmath=True,
    cache=True,
    nogil=True,
    boundscheck=False,
    error_model="numpy",
    inline="always",
)
def _deposit_particle_flat(
    destination: NDArray[np.float32],
    level_offset: int,
    level_res: int,
    x_pos: np.float64,
    y_pos: np.float64,
    z_pos: np.float64,
    mass: np.float32,
    kernel_width: np.float32,
    level: int,
    tile_x_start: int,
    tile_x_stop: int,
    tile_y_start: int,
    tile_y_stop: int,
    bounds_min: NDArray[np.int32],
    bounds_max: NDArray[np.int32],
) -> None:
    """
    Deposit one particle onto the flat destination array at the given level.

    The destination is a flat (1-D) view shared across all levels; ``level_offset``
    locates the start of this level's sub-array.  Bounds arrays track the
    bounding box of occupied coarse cells so that the collapse step only
    visits cells that were actually written.

    Kernel distances are evaluated in cell-space coordinates.

    Parameters
    ----------
    destination : np.ndarray[float32]
        Flat output array (finest or coarse, depending on level).
    level_offset : int64
        Index of the first cell belonging to this level in ``destination``.
    level_res : int32
        Number of cells along one axis at this level.
    x_pos : float64
        Particle x coordinate in [0, 1].
    y_pos : float64
        Particle y coordinate in [0, 1].
    z_pos : float64
        Particle z coordinate in [0, 1].
    mass : float32
        Mass or weight of the particle.
    kernel_width : float32
        ``kernel_gamma * hsml``, the kernel support radius.
    level : int32
        Hierarchy level of this particle.
    tile_x_start, tile_x_stop : int
        First x cell to write to at this level, and one past the last.
    tile_y_start, tile_y_stop : int
        First y cell to write to at this level, and one past the last.
    bounds_min : np.ndarray[int32, shape=(nlevels+1, 3)]
        Per-level bounding-box minimum cell indices (updated in-place).
    bounds_max : np.ndarray[int32, shape=(nlevels+1, 3)]
        Per-level bounding-box maximum cell indices (updated in-place).
    """
    # Positions scaled to cell-index space; float64 for accurate index derivation.
    scaled_x_64 = np.float64(level_res) * x_pos
    scaled_y_64 = np.float64(level_res) * y_pos
    scaled_z_64 = np.float64(level_res) * z_pos

    # Kernel radius in cells; float64 for an accurate bounding box.
    radius_cells_64 = np.float64(kernel_width) * np.float64(level_res)
    radius_cells_f32 = np.float32(radius_cells_64)
    maximal_index = level_res - 1

    # Sub-pixel fast path: kernel radius below half a cell diagonal (sqrt(3)/2),
    # matching the scatter backend. Deposit the full particle weight into the
    # containing cell to preserve mass.
    if radius_cells_f32 < np.float32(0.8660254037844386):
        px = np.int32(floor(scaled_x_64))
        py = np.int32(floor(scaled_y_64))
        pz = np.int32(floor(scaled_z_64))
        if (
            tile_x_start <= px < tile_x_stop
            and tile_y_start <= py < tile_y_stop
            and 0 <= pz <= maximal_index
        ):
            flat_cell = level_offset + (px * level_res + py) * level_res + pz
            float_res = np.float32(level_res)
            destination[flat_cell] += mass * float_res * float_res * float_res
            if level != 0:
                if px < bounds_min[level, 0]:
                    bounds_min[level, 0] = px
                if py < bounds_min[level, 1]:
                    bounds_min[level, 1] = py
                if pz < bounds_min[level, 2]:
                    bounds_min[level, 2] = pz
                if px > bounds_max[level, 0]:
                    bounds_max[level, 0] = px
                if py > bounds_max[level, 1]:
                    bounds_max[level, 1] = py
                if pz > bounds_max[level, 2]:
                    bounds_max[level, 2] = pz
        return

    # Exact kernel bounding box in cell space.  Cell i has its centre at
    # i + 0.5; we include cells where that centre falls strictly inside the
    # kernel compact support.  Float64 avoids the asymmetric rounding produced
    # by the previous (particle_cell ± cells_spanned) approach.
    x_start = np.int32(floor(scaled_x_64 - radius_cells_64 - 0.5)) + 1
    x_stop = np.int32(ceil(scaled_x_64 + radius_cells_64 - 0.5))
    if x_start < 0:
        x_start = 0
    if x_stop > level_res:
        x_stop = level_res

    y_start = np.int32(floor(scaled_y_64 - radius_cells_64 - 0.5)) + 1
    y_stop = np.int32(ceil(scaled_y_64 + radius_cells_64 - 0.5))
    if y_start < 0:
        y_start = 0
    if y_stop > level_res:
        y_stop = level_res

    z_start = np.int32(floor(scaled_z_64 - radius_cells_64 - 0.5)) + 1
    z_stop = np.int32(ceil(scaled_z_64 + radius_cells_64 - 0.5))
    if z_start < 0:
        z_start = 0
    if z_stop > level_res:
        z_stop = level_res

    x_start = max(x_start, tile_x_start)
    x_stop = min(x_stop, tile_x_stop)
    y_start = max(y_start, tile_y_start)
    y_stop = min(y_stop, tile_y_stop)

    if x_start >= x_stop or y_start >= y_stop or z_start >= z_stop:
        return

    if level != 0:
        if x_start < bounds_min[level, 0]:
            bounds_min[level, 0] = x_start
        if y_start < bounds_min[level, 1]:
            bounds_min[level, 1] = y_start
        if z_start < bounds_min[level, 2]:
            bounds_min[level, 2] = z_start
        if x_stop - 1 > bounds_max[level, 0]:
            bounds_max[level, 0] = x_stop - 1
        if y_stop - 1 > bounds_max[level, 1]:
            bounds_max[level, 1] = y_stop - 1
        if z_stop - 1 > bounds_max[level, 2]:
            bounds_max[level, 2] = z_stop - 1

    inverse_radius_cells = np.float32(1.0) / radius_cells_f32
    inverse_kernel_width = np.float32(1.0) / kernel_width
    weighted_prefactor = (
        mass
        * np.float32(kernel_constant)
        * inverse_kernel_width
        * inverse_kernel_width
        * inverse_kernel_width
    )

    # Round the number of cells along z up to whole groups. The extra cells lie
    # outside the kernel, so nothing is added to them.
    z_cells = -(-(z_stop - z_start) // GROUP_SIZE) * GROUP_SIZE
    z_cells = min(z_cells, level_res)
    z_start = min(z_start, level_res - z_cells)
    dz_start = np.float32(np.float64(z_start) + 0.5 - scaled_z_64)

    for cell_x in range(x_start, x_stop):
        dx = np.float32(np.float64(cell_x) + 0.5 - scaled_x_64)
        for cell_y in range(y_start, y_stop):
            dy = np.float32(np.float64(cell_y) + 0.5 - scaled_y_64)
            dx_dy_2 = dx * dx + dy * dy
            if dx_dy_2 >= radius_cells_f32 * radius_cells_f32:
                continue
            column = level_offset + (cell_x * level_res + cell_y) * level_res + z_start
            for group in range(0, z_cells, GROUP_SIZE):
                if z_cells - group >= GROUP_SIZE:
                    _deposit_cells(
                        destination,
                        column + group,
                        GROUP_SIZE,
                        dz_start + np.float32(group),
                        dx_dy_2,
                        inverse_radius_cells,
                        weighted_prefactor,
                    )
                else:
                    # Only for grids that are not a whole number of groups across
                    _deposit_cells(
                        destination,
                        column + group,
                        z_cells - group,
                        dz_start + np.float32(group),
                        dx_dy_2,
                        inverse_radius_cells,
                        weighted_prefactor,
                    )


@njit(fastmath=True, cache=True, nogil=True, boundscheck=False, error_model="numpy")
def _scatter_particles(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    z: NDArray[np.float64],
    m: NDArray[np.float32],
    h: NDArray[np.float32],
    level_index: NDArray[np.int8],
    level_offsets: NDArray[np.int64],
    level_resolutions: NDArray[np.int32],
    finest: NDArray[np.float32],
    coarse: NDArray[np.float32],
    box_x: np.float64,
    box_y: np.float64,
    box_z: np.float64,
    x_start: int,
    x_stop: int,
    y_start: int,
    y_stop: int,
    bounds_min: NDArray[np.int32],
    bounds_max: NDArray[np.int32],
) -> None:
    """
    Scatter all particles onto their assigned hierarchy levels.

    Iterates once over all particles, dispatching each to either the finest
    grid (level 0) or the shared coarse flat-array (levels 1+).

    Periodic wrapping is handled by depositing each particle once per image
    whose kernel support overlaps [0, 1].  When a box dimension is 0.0 the
    shift range collapses to a single image, so both periodic and
    non-periodic cases are handled by the same loop.

    Parameters
    ----------
    x : np.ndarray[float64]
        Particle x-positions in [0, 1].
    y : np.ndarray[float64]
        Particle y-positions in [0, 1].
    z : np.ndarray[float64]
        Particle z-positions in [0, 1].
    m : np.ndarray[float32]
        Particle masses or weights.
    h : np.ndarray[float32]
        Particle smoothing lengths.
    level_index : np.ndarray[int8]
        Pre-assigned hierarchy level per particle; -1 = skip.
    level_offsets : np.ndarray[int64]
        Flat-array start index of each level.
    level_resolutions : np.ndarray[int32]
        Cell count per axis at each level.
    finest : np.ndarray[float32]
        Flat level-0 accumulator of size ``res**3``.
    coarse : np.ndarray[float32]
        Flat accumulator for levels 1+ (total coarse cells).
    box_x : float64
        Box size in x; 0.0 means no wrapping in x.
    box_y : float64
        Box size in y; 0.0 means no wrapping in y.
    box_z : float64
        Box size in z; 0.0 means no wrapping in z.
    x_start, x_stop : int
        First x cell of the finest grid to write to, and one past the last. Must be
        multiples of the size of the coarsest cells.
    y_start, y_stop : int
        First y cell of the finest grid to write to, and one past the last.
    bounds_min : np.ndarray[int32, shape=(nlevels+1, 3)]
        Per-level bounding-box minimum (updated in-place).
    bounds_max : np.ndarray[int32, shape=(nlevels+1, 3)]
        Per-level bounding-box maximum (updated in-place).
    """
    finest_cells = finest.size

    res = np.float64(level_resolutions[0])
    xshift_min, xshift_max = _periodic_copies(box_x)
    yshift_min, yshift_max = _periodic_copies(box_y)
    zshift_min, zshift_max = _periodic_copies(box_z)

    for particle in range(h.size):
        level = np.int32(level_index[particle])
        if level < 0:
            continue

        if level == 0:
            destination = finest
            level_offset = np.int64(0)
        else:
            destination = coarse
            level_offset = level_offsets[level] - finest_cells

        level_res = level_resolutions[level]
        original_x = x[particle]
        original_y = y[particle]
        original_z = z[particle]

        # SWIFT stores hsml as the FWHM.
        kernel_width = np.float32(kernel_gamma) * h[particle]

        # Only deposit the periodic images whose kernel overlaps the tile
        radius = np.float64(kernel_width) * res
        for xshift in range(xshift_min, xshift_max):
            x_pos = original_x + xshift * box_x
            if res * x_pos + radius < x_start or res * x_pos - radius > x_stop:
                continue
            for yshift in range(yshift_min, yshift_max):
                y_pos = original_y + yshift * box_y
                if res * y_pos + radius < y_start or res * y_pos - radius > y_stop:
                    continue
                for zshift in range(zshift_min, zshift_max):
                    z_pos = original_z + zshift * box_z
                    if res * z_pos + radius < 0 or res * z_pos - radius > res:
                        continue
                    _deposit_particle_flat(
                        destination,
                        level_offset,
                        level_res,
                        x_pos,
                        y_pos,
                        z_pos,
                        m[particle],
                        kernel_width,
                        level,
                        x_start >> level,
                        x_stop >> level,
                        y_start >> level,
                        y_stop >> level,
                        bounds_min,
                        bounds_max,
                    )


def _collapse(
    finest: NDArray[np.float32],
    coarse: NDArray[np.float32],
    level_offsets: NDArray[np.int64],
    level_resolutions: NDArray[np.int32],
    nlevels: np.int32,
    bounds_min: NDArray[np.int32],
    bounds_max: NDArray[np.int32],
) -> None:
    """
    Trilinearly upsample each coarse level and accumulate into the next finer one.

    Works coarse-to-fine (highest level first) so each upsampled contribution
    is ready before it is needed by the next collapse step.  Only the
    bounding box of occupied coarse cells is visited, keeping the work
    proportional to the number of particles rather than the grid volume.

    The trilinear weights follow the stencil used by scatter.py:
    an even fine cell at index ``2i`` draws 3/4 from coarse cell ``i`` and
    1/4 from coarse cell ``i-1``; an odd fine cell at ``2i+1`` draws 3/4
    from ``i`` and 1/4 from ``i+1``.

    Parameters
    ----------
    finest : np.ndarray[float32]
        Flat level-0 accumulator (modified in-place).
    coarse : np.ndarray[float32]
        Flat accumulator for levels 1+ (read and modified in-place).
    level_offsets : np.ndarray[int64]
        Start index of each level in the flat arrays.
    level_resolutions : np.ndarray[int32]
        Cell count per axis at each level.
    nlevels : int
        Deepest occupied level (collapse stops here).
    bounds_min : np.ndarray[int32, shape=(nlevels+1, 3)]
        Per-level bounding-box minimum populated during scatter.
    bounds_max : np.ndarray[int32, shape=(nlevels+1, 3)]
        Per-level bounding-box maximum populated during scatter.
    """
    finest_cells = finest.size

    for level in range(nlevels, 0, -1):
        # Skip levels that received no particles (bounds_max stays at -1).
        if bounds_max[level, 0] < 0:
            continue

        coarse_res = level_resolutions[level]
        fine_res = level_resolutions[level - 1]
        coarse_max = coarse_res - 1
        coarse_plane = coarse_res * coarse_res
        fine_plane = fine_res * fine_res
        source_offset = level_offsets[level] - finest_cells

        if level == 1:
            destination = finest
            destination_offset = 0
        else:
            destination = coarse
            destination_offset = level_offsets[level - 1] - finest_cells

        # One occupied coarse cell can influence fine indices 2*i-1 through
        # 2*i+2. Restricting to this box is exact because all cells outside
        # the tracked source box are known to be zero.
        fine_x_start = (bounds_min[level, 0] << 1) - 1
        fine_y_start = (bounds_min[level, 1] << 1) - 1
        fine_z_start = (bounds_min[level, 2] << 1) - 1
        fine_x_stop = (bounds_max[level, 0] << 1) + 3
        fine_y_stop = (bounds_max[level, 1] << 1) + 3
        fine_z_stop = (bounds_max[level, 2] << 1) + 3
        if fine_x_start < 0:
            fine_x_start = 0
        if fine_y_start < 0:
            fine_y_start = 0
        if fine_z_start < 0:
            fine_z_start = 0
        if fine_x_stop > fine_res:
            fine_x_stop = fine_res
        if fine_y_stop > fine_res:
            fine_y_stop = fine_res
        if fine_z_stop > fine_res:
            fine_z_stop = fine_res

        pair_z_start = fine_z_start >> 1
        pair_z_stop = (fine_z_stop + 1) >> 1

        # Each x-plane of the finer grid is only written by one iteration
        for fine_x in prange(fine_x_start, fine_x_stop):
            coarse_x0 = (fine_x - 1) >> 1
            coarse_x1 = coarse_x0 + 1
            weight_x1 = np.float32(0.75) if (fine_x & 1) == 0 else np.float32(0.25)
            weight_x0 = np.float32(1.0) - weight_x1
            if coarse_x0 < 0:
                coarse_x0 = 0
            if coarse_x1 > coarse_max:
                coarse_x1 = coarse_max

            x0_base = source_offset + coarse_x0 * coarse_plane
            x1_base = source_offset + coarse_x1 * coarse_plane
            fine_x_base = destination_offset + fine_x * fine_plane

            for fine_y in range(fine_y_start, fine_y_stop):
                coarse_y0 = (fine_y - 1) >> 1
                coarse_y1 = coarse_y0 + 1
                weight_y1 = np.float32(0.75) if (fine_y & 1) == 0 else np.float32(0.25)
                weight_y0 = np.float32(1.0) - weight_y1
                if coarse_y0 < 0:
                    coarse_y0 = 0
                if coarse_y1 > coarse_max:
                    coarse_y1 = coarse_max

                base_00 = x0_base + coarse_y0 * coarse_res
                base_01 = x0_base + coarse_y1 * coarse_res
                base_10 = x1_base + coarse_y0 * coarse_res
                base_11 = x1_base + coarse_y1 * coarse_res
                output_base = fine_x_base + fine_y * fine_res

                # Two adjacent fine z cells share the middle coarse sample.
                # Bilinear xy interpolation is performed once per z-plane (left,
                # centre, right), then the two fine z outputs are derived with two
                # FMA-friendly operations.  This reduces multiplications vs the
                # previous corner-by-corner approach.
                for coarse_z in range(pair_z_start, pair_z_stop):
                    left_z = coarse_z - 1
                    if left_z < 0:
                        left_z = 0
                    right_z = coarse_z + 1
                    if right_z > coarse_max:
                        right_z = coarse_max

                    xy_l_x0 = (
                        weight_y0 * coarse[base_00 + left_z]
                        + weight_y1 * coarse[base_01 + left_z]
                    )
                    xy_l_x1 = (
                        weight_y0 * coarse[base_10 + left_z]
                        + weight_y1 * coarse[base_11 + left_z]
                    )
                    xy_l = weight_x0 * xy_l_x0 + weight_x1 * xy_l_x1

                    xy_c_x0 = (
                        weight_y0 * coarse[base_00 + coarse_z]
                        + weight_y1 * coarse[base_01 + coarse_z]
                    )
                    xy_c_x1 = (
                        weight_y0 * coarse[base_10 + coarse_z]
                        + weight_y1 * coarse[base_11 + coarse_z]
                    )
                    xy_c = weight_x0 * xy_c_x0 + weight_x1 * xy_c_x1

                    xy_r_x0 = (
                        weight_y0 * coarse[base_00 + right_z]
                        + weight_y1 * coarse[base_01 + right_z]
                    )
                    xy_r_x1 = (
                        weight_y0 * coarse[base_10 + right_z]
                        + weight_y1 * coarse[base_11 + right_z]
                    )
                    xy_r = weight_x0 * xy_r_x0 + weight_x1 * xy_r_x1

                    fine_z = coarse_z << 1
                    destination[output_base + fine_z] += xy_c + np.float32(0.25) * (
                        xy_l - xy_c
                    )
                    destination[output_base + fine_z + 1] += xy_c + np.float32(0.25) * (
                        xy_r - xy_c
                    )

        # Bounds are only consumed by the next collapse. Level zero is final.
        if level > 1:
            if fine_x_start < bounds_min[level - 1, 0]:
                bounds_min[level - 1, 0] = fine_x_start
            if fine_y_start < bounds_min[level - 1, 1]:
                bounds_min[level - 1, 1] = fine_y_start
            if fine_z_start < bounds_min[level - 1, 2]:
                bounds_min[level - 1, 2] = fine_z_start
            if fine_x_stop - 1 > bounds_max[level - 1, 0]:
                bounds_max[level - 1, 0] = fine_x_stop - 1
            if fine_y_stop - 1 > bounds_max[level - 1, 1]:
                bounds_max[level - 1, 1] = fine_y_stop - 1
            if fine_z_stop - 1 > bounds_max[level - 1, 2]:
                bounds_max[level - 1, 2] = fine_z_stop - 1


# prange is the same as range unless compiled with parallel=True
_collapse_serial_flat = njit(
    fastmath=True, cache=True, nogil=True, boundscheck=False, error_model="numpy"
)(_collapse)
_collapse_parallel_flat = njit(
    fastmath=True, boundscheck=False, error_model="numpy", parallel=True
)(_collapse)


@njit(cache=True, fastmath=True, nogil=True)
def _build_hierarchy_layout(res: int, nlevels: int) -> tuple:
    """
    Build flattened hierarchy metadata.

    Computes the per-level resolution and flat-array offsets used by the scatter
    and collapse kernels.  Each level
    ``L`` has resolution ``res >> L``; level 0 is the finest grid.

    Parameters
    ----------
    res : int
        Finest-grid resolution (cells per axis).
    nlevels : int
        Number of coarsening levels (deepest level has resolution ``res >> nlevels``).

    Returns
    -------
    level_offsets : np.ndarray[int64, shape=(nlevels+1,)]
        Cumulative flat-array start index for each level.
    level_resolutions : np.ndarray[int32, shape=(nlevels+1,)]
        Cell count per axis at each level.
    total_cells : int
        Total number of cells across all levels.
    """
    level_resolutions = np.empty(nlevels + 1, dtype=np.int32)
    level_offsets = np.empty(nlevels + 1, dtype=np.int64)
    total_cells = 0

    for level in range(nlevels + 1):
        level_res = res >> level
        level_resolutions[level] = level_res
        level_offsets[level] = total_cells
        total_cells += level_res * level_res * level_res

    return level_offsets, level_resolutions, total_cells


# ---------------------------------------------------------------------------
# Parallel scatter: split the grids into tiles in x and y, and let each thread
# fill its own tiles on every level of one shared hierarchy.
# ---------------------------------------------------------------------------


@njit(fastmath=True, cache=True, nogil=True, boundscheck=False, error_model="numpy")
def _scatter_serial_impl(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    z: NDArray[np.float64],
    m: NDArray[np.float32],
    h: NDArray[np.float32],
    res: int,
    box_x: np.float64,
    box_y: np.float64,
    box_z: np.float64,
    ntarget: int,
    nlevels: int,
) -> np.ndarray:
    """
    Run the complete serial nested scatter pipeline.

    JIT-callable wrapper around the full assign → scatter → collapse pipeline.

    Parameters
    ----------
    x : np.ndarray[float64]
        Particle x-positions, in [0, 1].
    y : np.ndarray[float64]
        Particle y-positions, in [0, 1].
    z : np.ndarray[float64]
        Particle z-positions, in [0, 1].
    m : np.ndarray[float32]
        Particle masses or weights.
    h : np.ndarray[float32]
        Smoothing lengths.
    res : int
        Finest-grid resolution (cells per axis).
    box_x : float64
        Periodic box size in x; 0.0 disables wrapping on that axis.
    box_y : float64
        Periodic box size in y; 0.0 disables wrapping on that axis.
    box_z : float64
        Periodic box size in z; 0.0 disables wrapping on that axis.
    ntarget : int
        Target kernel support radius, in cells, at the assigned level.
    nlevels : int
        Maximum hierarchy depth.

    Returns
    -------
    np.ndarray[float32, shape=(res, res, res)]
        Voxel grid of the projected quantity.
    """
    level_index, active_nlevels_val = assign_levels(
        h, m, res, ntarget, nlevels, kernel_gamma
    )
    active_nlevels = np.int32(active_nlevels_val)

    level_offsets, level_resolutions, total_cells = _build_hierarchy_layout(
        res, active_nlevels
    )

    finest_cells = np.int64(res) * np.int64(res) * np.int64(res)
    finest = np.zeros(finest_cells, dtype=np.float32)
    n_coarse = total_cells - finest_cells
    coarse = np.zeros(
        n_coarse if n_coarse > np.int64(0) else np.int64(1), dtype=np.float32
    )

    bounds_min = np.empty((active_nlevels + 1, 3), dtype=np.int32)
    bounds_max = np.full((active_nlevels + 1, 3), np.int32(-1), dtype=np.int32)
    for level in range(active_nlevels + 1):
        lr = level_resolutions[level]
        bounds_min[level, 0] = lr
        bounds_min[level, 1] = lr
        bounds_min[level, 2] = lr

    _scatter_particles(
        x,
        y,
        z,
        m,
        h,
        level_index,
        level_offsets,
        level_resolutions,
        finest,
        coarse,
        box_x,
        box_y,
        box_z,
        0,
        res,
        0,
        res,
        bounds_min,
        bounds_max,
    )

    _collapse_serial_flat(
        finest,
        coarse,
        level_offsets,
        level_resolutions,
        active_nlevels,
        bounds_min,
        bounds_max,
    )
    return finest.reshape((res, res, res))


@njit(fastmath=True, parallel=True)
def _block_ranges(
    x: NDArray[np.float64],
    h: NDArray[np.float32],
    level_index: NDArray[np.int8],
    level_resolutions: NDArray[np.int32],
    box_x: np.float64,
) -> np.ndarray:
    """
    Get the range of cells along one axis that each block of particles reaches.

    Parameters
    ----------
    x : np.ndarray[float64]
        Particle positions along the axis, in [0, 1].
    h : np.ndarray[float32]
        Particle smoothing lengths.
    level_index : np.ndarray[int8]
        Hierarchy level per particle; -1 = skip.
    level_resolutions : np.ndarray[int32]
        Cell count per axis at each level.
    box_x : float64
        Periodic box size along the axis; 0.0 disables wrapping.

    Returns
    -------
    np.ndarray[int32, shape=(number_of_blocks, 2)]
        First cell of the finest grid, and one past the last, for each block.
    """
    res = level_resolutions[0]
    number_of_blocks = (x.size + BLOCK_SIZE - 1) // BLOCK_SIZE
    ranges = np.empty((number_of_blocks, 2), dtype=np.int32)
    shift_min, shift_max = _periodic_copies(box_x)

    for block in prange(number_of_blocks):
        start, stop = res, 0
        for i in range(block * BLOCK_SIZE, min((block + 1) * BLOCK_SIZE, x.size)):
            level = level_index[i]
            if level < 0:
                continue
            level_res = np.float64(level_resolutions[level])
            radius_cells = np.float64(np.float32(kernel_gamma) * h[i]) * level_res
            for shift in range(shift_min, shift_max):
                # Every cell of the particle's own level that its kernel overlaps
                position = level_res * (x[i] + shift * box_x)
                first = max(int(floor(position - radius_cells)) << level, 0)
                last = min((int(floor(position + radius_cells)) + 1) << level, res)
                if first < last:
                    start = min(start, first)
                    stop = max(stop, last)
        ranges[block, 0] = start
        ranges[block, 1] = stop

    return ranges


@njit(fastmath=True, parallel=True)
def _assign_tiles(
    x_ranges: NDArray[np.int32],
    y_ranges: NDArray[np.int32],
    tile_size: int,
    tiles_per_side: int,
    number_of_threads: int,
) -> np.ndarray:
    """
    Share the tiles between the threads, so that all threads have similar work.

    The work in a tile is estimated by the number of blocks that reach it. The tiles
    are taken in order of decreasing work, and each is given to the thread that has
    the least work so far.

    Parameters
    ----------
    x_ranges : np.ndarray[int32, shape=(number_of_blocks, 2)]
        Range of x cells that each block reaches (see :func:`_block_ranges`).
    y_ranges : np.ndarray[int32, shape=(number_of_blocks, 2)]
        Range of y cells that each block reaches.
    tile_size : int
        Number of cells along each side of a tile.
    tiles_per_side : int
        Number of tiles along x and along y.
    number_of_threads : int
        Number of threads.

    Returns
    -------
    np.ndarray[int64]
        The thread that each tile belongs to.
    """
    work = np.zeros(tiles_per_side**2, dtype=np.int64)
    for tile in prange(work.size):
        x_start = (tile // tiles_per_side) * tile_size
        y_start = (tile % tiles_per_side) * tile_size
        blocks = 0
        for block in range(x_ranges.shape[0]):
            blocks += (
                (x_ranges[block, 0] < x_start + tile_size)
                & (x_ranges[block, 1] > x_start)
                & (y_ranges[block, 0] < y_start + tile_size)
                & (y_ranges[block, 1] > y_start)
            )
        work[tile] = blocks

    owner = np.empty(work.size, dtype=np.int64)
    work_of_thread = np.zeros(number_of_threads, dtype=np.int64)
    for tile in np.argsort(-work):
        owner[tile] = np.argmin(work_of_thread)
        work_of_thread[owner[tile]] += work[tile]

    return owner


@njit(fastmath=True, parallel=True)
def _scatter_parallel_impl(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    z: NDArray[np.float64],
    m: NDArray[np.float32],
    h: NDArray[np.float32],
    res: int,
    box_x: np.float64 = np.float64(0.0),
    box_y: np.float64 = np.float64(0.0),
    box_z: np.float64 = np.float64(0.0),
    ntarget: int = 6,
    nlevels: int = 4,
) -> np.ndarray:
    """
    Parallel nested multi-resolution scatter.

    All threads share one hierarchy. It is split into tiles in x and y, whose
    edges line up on every level, and each thread deposits particles onto its own
    tiles. Blocks of particles that do not reach a tile are skipped. Particles are
    taken in order in every tile, so the result is identical to the serial one.

    The levels are collapsed after all of the particles have been deposited,
    because the upsampling reads coarse cells from neighbouring tiles.

    Parameters
    ----------
    x : np.ndarray[float64]
        Particle x-positions; contiguous, in [0, 1].
    y : np.ndarray[float64]
        Particle y-positions; contiguous, in [0, 1].
    z : np.ndarray[float64]
        Particle z-positions; contiguous, in [0, 1].
    m : np.ndarray[float32]
        Contiguous particle masses or weights.
    h : np.ndarray[float32]
        Contiguous particle smoothing lengths.
    res : int
        Finest-grid resolution (cells per axis).
    box_x : float64
        Periodic box size in x; 0.0 disables wrapping on that axis.
    box_y : float64
        Periodic box size in y; 0.0 disables wrapping on that axis.
    box_z : float64
        Periodic box size in z; 0.0 disables wrapping on that axis.
    ntarget : int
        Target kernel support radius, in cells.
    nlevels : int
        Maximum hierarchy depth.

    Returns
    -------
    np.ndarray[float32, shape=(res, res, res)]
        Voxel grid of the projected quantity.

    See Also
    --------
    scatter : Serial implementation.
    """
    number_of_threads = get_num_threads()

    level_index = np.empty(h.size, dtype=np.int8)
    deepest = np.zeros(number_of_threads, dtype=np.int32)
    for thread in prange(number_of_threads):
        i = slice(
            thread * h.size // number_of_threads,
            (thread + 1) * h.size // number_of_threads,
        )
        level_index[i], deepest[thread] = assign_levels(
            h[i], m[i], res, ntarget, nlevels, kernel_gamma
        )
    active_nlevels = deepest.max()

    level_offsets, level_resolutions, total_cells = _build_hierarchy_layout(
        res, active_nlevels
    )
    finest_cells = level_offsets[1] if active_nlevels > 0 else total_cells
    finest = np.zeros(finest_cells, dtype=np.float32)
    coarse = np.zeros(max(total_cells - finest_cells, 1), dtype=np.float32)

    # Each thread keeps track of the cells that it writes to
    bounds_min = np.full((number_of_threads, active_nlevels + 1, 3), np.int32(res))
    bounds_max = np.full((number_of_threads, active_nlevels + 1, 3), np.int32(-1))

    x_ranges = _block_ranges(x, h, level_index, level_resolutions, box_x)
    y_ranges = _block_ranges(y, h, level_index, level_resolutions, box_y)

    # At most 64 cells wide, and small enough to have at least 4 tiles per thread,
    # but always a whole number of the coarsest cells
    tile_size = min(64, res // int(ceil(sqrt(4 * number_of_threads))))
    coarsest_cell = 1 << active_nlevels
    tile_size = max(1, -(-tile_size // coarsest_cell)) * coarsest_cell
    tiles_per_side = (res + tile_size - 1) // tile_size
    owner = _assign_tiles(
        x_ranges, y_ranges, tile_size, tiles_per_side, number_of_threads
    )

    for thread in prange(number_of_threads):
        for tile in np.flatnonzero(owner == thread):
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
                    _scatter_particles(
                        x[i],
                        y[i],
                        z[i],
                        m[i],
                        h[i],
                        level_index[i],
                        level_offsets,
                        level_resolutions,
                        finest,
                        coarse,
                        box_x,
                        box_y,
                        box_z,
                        x_start,
                        x_stop,
                        y_start,
                        y_stop,
                        bounds_min[thread],
                        bounds_max[thread],
                    )

    for thread in range(1, number_of_threads):
        bounds_min[0] = np.minimum(bounds_min[0], bounds_min[thread])
        bounds_max[0] = np.maximum(bounds_max[0], bounds_max[thread])

    _collapse_parallel_flat(
        finest,
        coarse,
        level_offsets,
        level_resolutions,
        active_nlevels,
        bounds_min[0],
        bounds_max[0],
    )
    return finest.reshape((res, res, res))


def _prepare(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    z: NDArray[np.float64],
    m: NDArray[np.float32],
    h: NDArray[np.float32],
    res: int,
    ntarget: int,
    nlevels: int,
) -> tuple:
    """
    Validate all inputs and return typed, contiguous arrays with scalar config.

    Positions (x, y, z) are promoted to float64 to avoid rounding errors in
    cell-index arithmetic at high resolution.  Masses and smoothing lengths
    (m, h) are cast to float32 to match the Numba kernel signatures.

    Parameters
    ----------
    x : array-like
        Particle x-positions; must be 1-D with equal length.
    y : array-like
        Particle y-positions; must be 1-D with equal length.
    z : array-like
        Particle z-positions; must be 1-D with equal length.
    m : array-like
        Particle masses or weights; must be 1-D with equal length.
    h : array-like
        Particle smoothing lengths; must be 1-D with equal length.
    res : int-like
        Finest-grid resolution (cells per axis).
    ntarget : int-like
        Target kernel support radius, in cells.
    nlevels : int-like
        Maximum hierarchy depth.

    Returns
    -------
    x : np.ndarray[float64]
        Contiguous x-position array.
    y : np.ndarray[float64]
        Contiguous y-position array.
    z : np.ndarray[float64]
        Contiguous z-position array.
    m : np.ndarray[float32]
        Contiguous mass array.
    h : np.ndarray[float32]
        Contiguous smoothing-length array.
    res : int
        Finest-grid resolution (cells per axis).
    ntarget : int
        Target kernel support radius, in cells.
    nlevels : int
        Maximum hierarchy depth.
    """
    res, ntarget, nlevels = validate_hierarchy(res, ntarget, nlevels)
    x, y, z, m, h = prepare_particle_arrays({"x": x, "y": y, "z": z}, m, h)
    return x, y, z, m, h, res, ntarget, nlevels


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def scatter(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    z: NDArray[np.float64],
    m: NDArray[np.float32],
    h: NDArray[np.float32],
    res: int,
    box_x: np.float64 = np.float64(0.0),
    box_y: np.float64 = np.float64(0.0),
    box_z: np.float64 = np.float64(0.0),
    ntarget: int = 6,
    nlevels: int = 4,
) -> np.ndarray:
    """
    Create a weighted voxel grid using nested multi-resolution scatter.

    Particle inputs must be one-dimensional arrays with identical lengths.
    They are converted to contiguous float32/float64 arrays before entering Numba.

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
        The number of voxels along one axis, i.e. this returns a cube of
        ``res * res * res``. Must be divisible by ``2**nlevels``.

    box_x : np.float64
        Box size in x, in the same rescaled length units as x, y and z.
        Used for periodic wrapping. Set to 0.0 to disable wrapping in x.

    box_y : np.float64
        Box size in y, in the same rescaled length units as x, y and z.
        Used for periodic wrapping. Set to 0.0 to disable wrapping in y.

    box_z : np.float64
        Box size in z, in the same rescaled length units as x, y and z.
        Used for periodic wrapping. Set to 0.0 to disable wrapping in z.

    ntarget : int
        Target kernel support radius, in voxels, at its assigned level.
        Controls the accuracy/speed trade-off. Default is ``6``.

    nlevels : int
        Maximum number of coarsening levels in the hierarchy. Default is ``4``.

    Returns
    -------
    np.ndarray[np.float32, shape=(res, res, res)]
        Voxel grid of the projected quantity.

    See Also
    --------
    scatter_parallel : Parallel implementation of this function.
    """
    x, y, z, m, h, res, ntarget, nlevels = _prepare(
        x, y, z, m, h, res, ntarget, nlevels
    )
    return _scatter_serial_impl(
        x,
        y,
        z,
        m,
        h,
        res,
        np.float64(box_x),
        np.float64(box_y),
        np.float64(box_z),
        ntarget,
        nlevels,
    )


def scatter_parallel(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    z: NDArray[np.float64],
    m: NDArray[np.float32],
    h: NDArray[np.float32],
    res: int,
    box_x: np.float64 = np.float64(0.0),
    box_y: np.float64 = np.float64(0.0),
    box_z: np.float64 = np.float64(0.0),
    ntarget: int = 6,
    nlevels: int = 4,
) -> np.ndarray:
    """
    Create a weighted voxel grid using nested multi-resolution scatter in parallel.

    Uses the serial implementation when only one Numba thread is active, otherwise
    each thread fills its own part of the grid.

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
        The number of voxels along one axis, i.e. this returns a cube of
        ``res * res * res``. Must be divisible by ``2**nlevels``.

    box_x : np.float64
        Box size in x, in the same rescaled length units as x, y and z.
        Used for periodic wrapping. Set to 0.0 to disable wrapping in x.

    box_y : np.float64
        Box size in y, in the same rescaled length units as x, y and z.
        Used for periodic wrapping. Set to 0.0 to disable wrapping in y.

    box_z : np.float64
        Box size in z, in the same rescaled length units as x, y and z.
        Used for periodic wrapping. Set to 0.0 to disable wrapping in z.

    ntarget : int
        Target kernel support radius, in voxels, at its assigned level.
        Controls the accuracy/speed trade-off. Default is ``6``.

    nlevels : int
        Maximum number of coarsening levels in the hierarchy. Default is ``4``.

    Returns
    -------
    np.ndarray[np.float32, shape=(res, res, res)]
        Voxel grid of the projected quantity.

    See Also
    --------
    scatter : Serial implementation of this function.
    """
    x, y, z, m, h, res, ntarget, nlevels = _prepare(
        x, y, z, m, h, res, ntarget, nlevels
    )
    box_x = np.float64(box_x)
    box_y = np.float64(box_y)
    box_z = np.float64(box_z)

    if get_num_threads() == 1:
        return _scatter_serial_impl(
            x, y, z, m, h, res, box_x, box_y, box_z, ntarget, nlevels
        )

    return _scatter_parallel_impl(
        x, y, z, m, h, res, box_x, box_y, box_z, ntarget, nlevels
    )
