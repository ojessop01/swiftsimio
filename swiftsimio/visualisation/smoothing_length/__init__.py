"""Tools for smoothing length generation."""

import numpy as np
from .sph import get_hsml as _sph_get_hsml
from .nearest_neighbours import get_hsml as _nearest_neighbours_get_hsml
from .generate import generate_smoothing_lengths

__all__ = [
    "generate_smoothing_lengths",
    "backends_get_hsml",
]

backends_get_hsml = {
    # the histogram backend ignores smoothing lengths, provide zeros with length
    # units so that we don't depend on (or need to convert) any other field
    "histogram": lambda data: np.zeros_like(data.coordinates[:, 0]),
    "sph": _sph_get_hsml,
    "nearest_neighbours": _nearest_neighbours_get_hsml,
}
