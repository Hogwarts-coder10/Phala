# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from phala import _core


class FeatureExtractor:
    """Base Python wrapper around C++20 state feature extractors."""

    _cpp: _core.CppFeatureExtractor

    @property
    def state_dim(self) -> int:
        return int(self._cpp.state_dim)

    @property
    def num_features(self) -> int:
        return int(self._cpp.num_features)

    @property
    def is_sparse(self) -> bool:
        return bool(self._cpp.is_sparse)

    def transform(self, state: npt.ArrayLike) -> npt.NDArray[np.float64]:
        vec = [float(x) for x in np.asarray(state, dtype=np.float64).ravel()]
        return np.asarray(self._cpp.transform(vec), dtype=np.float64)


class TileCoding(FeatureExtractor):
    """Sutton & Barto asymmetric multi-tiling grid discretizer."""

    def __init__(
        self,
        low: Sequence[float],
        high: Sequence[float],
        tiles_per_dim: Sequence[int],
        num_tilings: int = 8,
    ) -> None:
        self._cpp = _core.CppTileCoding(
            [float(x) for x in low],
            [float(x) for x in high],
            [int(k) for k in tiles_per_dim],
            int(num_tilings),
        )

    @property
    def num_tilings(self) -> int:
        return int(self._cpp.num_tilings)

    @property
    def tiles_per_dim(self) -> list[int]:
        return [int(k) for k in self._cpp.tiles_per_dim]

    def active_tiles(self, state: npt.ArrayLike) -> npt.NDArray[np.int64]:
        vec = [float(x) for x in np.asarray(state, dtype=np.float64).ravel()]
        return np.asarray(self._cpp.active_tiles(vec), dtype=np.int64)


class RBFFeatures(FeatureExtractor):
    """Gaussian Radial Basis Function (RBF) grid feature extractor."""

    def __init__(
        self,
        low: Sequence[float],
        high: Sequence[float],
        centers_per_dim: Sequence[int],
        sigma: float = 0.25,
        include_bias: bool = True,
    ) -> None:
        self._cpp = _core.CppRBFFeatures(
            [float(x) for x in low],
            [float(x) for x in high],
            [int(c) for c in centers_per_dim],
            float(sigma),
            bool(include_bias),
        )

    @property
    def sigma(self) -> float:
        return float(self._cpp.sigma)

    @property
    def include_bias(self) -> bool:
        return bool(self._cpp.include_bias)

    @property
    def num_centers(self) -> int:
        return int(self._cpp.num_centers)

