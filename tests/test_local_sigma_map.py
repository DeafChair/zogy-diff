"""The vectorised ``_local_sigma_map`` must equal the block loop it replaced.

That map feeds ``_aperture_response_plane``, which proposes the candidates, so a
drift here is a candidate-set change and not a cosmetic one.  The loop is kept
verbatim as the oracle.

Measured 2026-10-08 (cProfile, one production pair): the loop made 8,064
``robust_std`` calls per pair, each with two ``nanmedian`` passes over its tile,
and sat at the top of the pair's self-time table.
"""
from __future__ import annotations

import numpy as np
import pytest

from zogy_diff.preprocess import robust_std
from zogy_diff.zogy_candidates import _local_sigma_map


def block_loop(image: np.ndarray, valid: np.ndarray, block: int = 32) -> np.ndarray:
    """The original implementation, kept verbatim as the oracle."""
    h, w = image.shape
    ny = (h + block - 1) // block
    nx = (w + block - 1) // block
    coarse = np.full((ny, nx), np.nan, dtype=np.float64)
    for iy in range(ny):
        y0, y1 = iy * block, min(h, (iy + 1) * block)
        for ix in range(nx):
            x0, x1 = ix * block, min(w, (ix + 1) * block)
            tile = image[y0:y1, x0:x1]
            mask = valid[y0:y1, x0:x1] & np.isfinite(tile)
            count = int(np.count_nonzero(mask))
            if count < max(16, block):
                continue
            values = tile[mask]
            sigma = float(robust_std(values))
            if not np.isfinite(sigma) or sigma <= 1.0e-12:
                sigma = float(np.std(values))
            if np.isfinite(sigma) and sigma > 1.0e-12:
                coarse[iy, ix] = sigma
    finite = coarse[np.isfinite(coarse)]
    if finite.size == 0:
        return np.ones_like(image, dtype=np.float32)
    fallback = float(np.median(finite))
    coarse = np.where(np.isfinite(coarse), coarse, fallback)
    ys = (np.arange(ny) + 0.5) * block
    xs = (np.arange(nx) + 0.5) * block
    grid_y = np.clip(np.arange(h), 0, h - 1).astype(np.float64)
    grid_x = np.clip(np.arange(w), 0, w - 1).astype(np.float64)
    row = np.empty((ny, w), dtype=np.float64)
    for iy in range(ny):
        row[iy] = np.interp(grid_x, xs, coarse[iy])
    full = np.empty((h, w), dtype=np.float64)
    for ix in range(w):
        full[:, ix] = np.interp(grid_y, ys, row[:, ix])
    return np.maximum(full, 1.0e-6).astype(np.float32)


def _field(shape, seed=7, *, noise=3.0, gradient=0.0):
    rng = np.random.default_rng(seed)
    image = rng.normal(0.0, noise, size=shape).astype(np.float32)
    if gradient:
        yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
        image += (gradient * (yy + xx)).astype(np.float32)
    return image


@pytest.mark.parametrize(
    "shape,block",
    [
        ((320, 320), 32),          # exact multiple of the block
        ((250, 193), 32),          # ragged edges
        ((64, 64), 32),            # a single block
        ((200, 200), 16),          # different block size
    ],
)
def test_matches_the_block_loop(shape, block) -> None:
    image = _field(shape)
    valid = np.ones(shape, dtype=bool)
    got = _local_sigma_map(image, valid, block=block)
    want = block_loop(image, valid, block=block)
    assert got.shape == want.shape
    assert got.dtype == want.dtype
    np.testing.assert_array_equal(got, want)


def test_matches_with_a_gradient_and_masked_region() -> None:
    """A non-stationary field is the case this estimator exists for."""
    shape = (300, 260)
    image = _field(shape, seed=11, noise=2.0, gradient=0.05)
    valid = np.ones(shape, dtype=bool)
    valid[:40, :] = False
    valid[:, -30:] = False
    got = _local_sigma_map(image, valid, block=32)
    want = block_loop(image, valid, block=32)
    np.testing.assert_array_equal(got, want)


def test_matches_with_degenerate_blocks() -> None:
    """Constant tiles drive the MAD to zero, which is the std fallback path."""
    shape = (128, 128)
    image = np.zeros(shape, dtype=np.float32)
    rng = np.random.default_rng(3)
    image[64:, 64:] = rng.normal(0.0, 5.0, size=(64, 64)).astype(np.float32)
    valid = np.ones(shape, dtype=bool)
    got = _local_sigma_map(image, valid, block=32)
    want = block_loop(image, valid, block=32)
    np.testing.assert_array_equal(got, want)


def test_matches_with_nan_holes() -> None:
    shape = (160, 160)
    image = _field(shape, seed=5)
    image[10:40, 10:40] = np.nan
    valid = np.isfinite(image).copy()
    got = _local_sigma_map(image, valid, block=32)
    want = block_loop(image, valid, block=32)
    np.testing.assert_array_equal(got, want)


def test_all_invalid_returns_ones() -> None:
    shape = (96, 96)
    image = np.full(shape, np.nan, dtype=np.float32)
    valid = np.zeros(shape, dtype=bool)
    got = _local_sigma_map(image, valid, block=32)
    assert np.allclose(got, 1.0)


def test_scales_to_a_full_frame() -> None:
    """The production size.  The oracle loop takes seconds here; the vectorised
    path must still agree exactly."""
    shape = (2050, 2027)
    image = _field(shape, seed=17, noise=2.5, gradient=0.002)
    valid = np.ones(shape, dtype=bool)
    got = _local_sigma_map(image, valid, block=32)
    want = block_loop(image, valid, block=32)
    np.testing.assert_array_equal(got, want)
