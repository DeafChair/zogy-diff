"""Artifact masks for candidate extraction.

``stripe_mask`` is a port of the SCANN StageA long-stripe mask: a morphological
close/open along the horizontal and vertical axes, followed by a per-component
gap split so that two unrelated strong blobs which happen to line up are not
bridged into a fake trail.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import (
    binary_closing,
    binary_dilation,
    binary_opening,
    find_objects,
    label,
)


def stripe_mask(
    score: np.ndarray,
    abs_thresh: float = 4.5,
    kernel_len: int = 25,
    min_len: int = 25,
    dilate: int = 5,
    max_gap_px: int = 16,
) -> np.ndarray:
    """Mask long horizontal/vertical stripes in a score image.

    The closing bridges broken line segments, the opening removes blobs that
    are not part of a long stripe, then only components spanning at least
    ``min_len`` pixels are kept and dilated.

    The closing with ``kernel_len`` can also bridge two *unrelated* strong
    blobs that line up along H/V (e.g. a bright point source and a single-pixel
    residual of a saturated star about one kernel apart).  The bridged pair
    then passes ``min_len`` and a genuine source gets masked away.  A real
    satellite/plane trail is a nearly continuous line of strong pixels
    (observed max gap 10-14 px), while such bridges have a gap of
    ``kernel_len - 1`` or more.  Components are therefore split at strong-pixel
    gaps larger than ``max_gap_px`` and only sub-segments whose strong-pixel
    spans still reach ``min_len`` are masked; long real trails keep their full
    coverage, isolated source+residual pairs are left unmasked.
    """
    arr = np.asarray(score, dtype=float)
    strong = np.abs(arr) > max(1.0, float(abs_thresh))
    k = max(5, int(kernel_len))
    kh = np.zeros((1, k), dtype=bool)
    kh[0, :] = True
    kv = np.zeros((k, 1), dtype=bool)
    kv[:, 0] = True
    mh = binary_opening(binary_closing(strong, structure=kh), structure=kh)
    mv = binary_opening(binary_closing(strong, structure=kv), structure=kv)
    sm = mh | mv
    lab, _ = label(sm)
    out = np.zeros(arr.shape, dtype=bool)
    gap_limit = max(1, int(max_gap_px))
    run_min = max(5, int(min_len))
    for index, window in enumerate(find_objects(lab), start=1):
        if window is None:
            continue
        inside = lab[window] == index
        ys, xs = np.nonzero(inside)
        if ys.size == 0:
            continue
        bh = int(ys.max()) - int(ys.min()) + 1
        bw = int(xs.max()) - int(xs.min()) + 1
        if max(bw, bh) < max(5, int(min_len)):
            continue
        # Inside the bounding box, strong[window] is the same pixel set as
        # strong[component] on the full frame.
        strong_inside = strong[window]
        vertical = bh >= bw
        positions = np.sort(
            np.unique(ys[strong_inside[inside]] if vertical else xs[strong_inside[inside]])
        )
        if positions.size >= 2:
            split_points = np.where(np.diff(positions) > gap_limit)[0]
            runs = np.split(positions, split_points + 1)
        else:
            runs = [positions]
        for run in runs:
            span = int(run.max()) - int(run.min()) + 1
            if span < run_min:
                continue
            if vertical:
                band_mask = np.zeros(inside.shape[0], dtype=bool)
                band_mask[int(run.min()):int(run.max()) + 1] = True
                out[window] |= inside & band_mask[:, None]
            else:
                band_mask = np.zeros(inside.shape[1], dtype=bool)
                band_mask[int(run.min()):int(run.max()) + 1] = True
                out[window] |= inside & band_mask[None, :]
    if np.any(out) and dilate > 0:
        out = binary_dilation(out, iterations=max(1, int(dilate)))
    return out
