from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
from scipy.ndimage import gaussian_filter, median_filter, binary_dilation

try:
    import sep  # type: ignore
    SEP_AVAILABLE = True
except Exception:
    sep = None
    SEP_AVAILABLE = False


@dataclass
class BackgroundResult:
    subtracted: np.ndarray
    background: np.ndarray
    rms: float


def robust_std(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float32)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return 1.0
    med = float(np.nanmedian(x))
    mad = float(np.nanmedian(np.abs(x - med)))
    if not np.isfinite(mad) or mad <= 0:
        s = float(np.nanstd(x))
        return s if np.isfinite(s) and s > 0 else 1.0
    return float(1.4826 * mad + 1e-6)


def replace_nonfinite(a: np.ndarray, value: Optional[float] = None) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    out = a.copy()
    m = np.isfinite(out)
    if value is None:
        value = float(np.nanmedian(out[m])) if np.any(m) else 0.0
    out[~m] = value
    return out


def make_valid_mask(a: np.ndarray, saturation_quantile: float = 99.95, edge: int = 20) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    valid = np.isfinite(a) & (a > 0)
    if np.any(valid):
        sat = float(np.nanpercentile(a[valid], saturation_quantile))
        valid &= a < sat
    if edge > 0:
        valid[:edge, :] = False
        valid[-edge:, :] = False
        valid[:, :edge] = False
        valid[:, -edge:] = False
    return valid


def estimate_background(
    a: np.ndarray,
    box_size: int = 128,
    filter_size: int = 3,
    mask: Optional[np.ndarray] = None,
) -> BackgroundResult:
    original = np.asarray(a, dtype=np.float32)
    invalid = ~np.isfinite(original)
    arr = replace_nonfinite(original)
    effective_mask = invalid.copy()
    if mask is not None:
        supplied = np.asarray(mask, dtype=bool)
        if supplied.shape != arr.shape:
            raise ValueError("background mask must have the same shape as the image")
        effective_mask |= supplied
    if SEP_AVAILABLE:
        try:
            # SEP accepts native float32. Keeping the full image in float64
            # doubled peak RAM and made large ZOGY frames fail or swap heavily.
            b = sep.Background(
                np.ascontiguousarray(arr, dtype=np.float32),
                mask=np.ascontiguousarray(effective_mask, dtype=bool),
                bw=box_size,
                bh=box_size,
                fw=filter_size,
                fh=filter_size,
            )
            back = b.back().astype(np.float32)
            sub = arr.astype(np.float32) - back
            return BackgroundResult(subtracted=sub, background=back, rms=float(b.globalrms) + 1e-6)
        except Exception:
            pass
    # Fast fallback when SEP is unavailable.  Avoid huge median_filter kernels on
    # 2004x1336 HMT frames: they can take minutes on Windows.  A clipped broad
    # Gaussian is not as good as SEP, but it is stable and fast, and it removes
    # the M31 diffuse background well enough for the internal baseline.
    usable = ~effective_mask
    vals = arr[usable]
    if vals.size:
        lo, hi = np.nanpercentile(vals, [1.0, 99.0])
        work = np.clip(arr, lo, hi)
    else:
        work = arr
    sigma = max(10.0, box_size / 4.0)
    if np.any(effective_mask) and np.any(usable):
        # Normalized convolution prevents masked stars from becoming dark holes
        # in the broad Gaussian fallback when SEP is unavailable.
        weights = usable.astype(np.float32)
        numerator = gaussian_filter(work.astype(np.float32) * weights, sigma=sigma, mode="nearest")
        denominator = gaussian_filter(weights, sigma=sigma, mode="nearest")
        fill = float(np.median(vals))
        back = np.where(denominator > 1.0e-4, numerator / np.maximum(denominator, 1.0e-4), fill)
    else:
        back = gaussian_filter(work.astype(np.float32), sigma=sigma, mode="nearest")
    back = np.asarray(back, dtype=np.float32)
    sub = arr.astype(np.float32) - back
    return BackgroundResult(subtracted=sub, background=back, rms=robust_std(sub[usable]))


def local_robust_sigma_map(
    values: np.ndarray,
    valid: np.ndarray,
    *,
    factor: int = 64,
    floor: float,
    ceiling: float,
) -> np.ndarray:
    """Per-block robust sigma, bilinearly interpolated back to full resolution.

    A single whole-frame noise scalar is wrong by ~43x inside the M31 bulge
    (measured on 20260917: global 5.7 ADU vs 29.7 ADU core pixel noise), so a
    uniform ``threshold_sigma * noise`` threshold marked 38% of a 280x280 nuclear
    box as "source".  The 24 px display mesh then had almost no surviving
    background pixels in the core, degenerated into interpolation across the
    mask edges, left the bulge under-flattened, and the residual dome went on to
    consume the entire display range.  Scaling the threshold with the local
    residual instead keeps the mask where it belongs (compact stars) in both the
    quiet outskirts and the bright core.
    """
    from scipy import ndimage

    arr = np.asarray(values, dtype=np.float32)
    mask = np.asarray(valid, dtype=bool) & np.isfinite(arr)
    factor = max(8, int(factor))
    height, width = arr.shape
    hh, ww = (height // factor) * factor, (width // factor) * factor
    if hh < factor or ww < factor:
        return np.full(arr.shape, float(floor), dtype=np.float32)
    blocks = arr[:hh, :ww].reshape(hh // factor, factor, ww // factor, factor)
    blocks = blocks.transpose(0, 2, 1, 3).reshape(hh // factor, ww // factor, factor * factor)
    block_mask = mask[:hh, :ww].reshape(hh // factor, factor, ww // factor, factor)
    block_mask = block_mask.transpose(0, 2, 1, 3).reshape(hh // factor, ww // factor, factor * factor)
    counts = block_mask.sum(axis=2)
    good = counts >= max(16, (factor * factor) // 4)
    if not np.any(good):
        return np.full(arr.shape, float(floor), dtype=np.float32)
    filled = np.where(block_mask, blocks, np.nan)
    with np.errstate(invalid="ignore"):
        median = np.nanmedian(filled, axis=2)
        mad = np.nanmedian(np.abs(filled - median[:, :, None]), axis=2) * 1.4826
    median = np.where(good, median, np.nan)
    mad = np.where(good & np.isfinite(mad), mad, np.nan)
    # Fill gaps with the frame-wide value before smoothing so zoom() never
    # propagates NaN into the threshold map.
    fallback = float(np.nanmedian(mad)) if np.any(np.isfinite(mad)) else float(floor)
    mad = np.where(np.isfinite(mad), mad, fallback)
    mad = ndimage.median_filter(mad, size=3, mode="nearest")
    up = ndimage.zoom(mad, factor, order=1)
    out = np.full(arr.shape, fallback, dtype=np.float32)
    out[:hh, :ww] = up[:hh, :ww]
    if hh < height:
        out[hh:, :] = out[hh - 1:hh, :]
    if ww < width:
        out[:, ww:] = out[:, ww - 1:ww]
    return np.clip(out, float(floor), float(ceiling)).astype(np.float32)


def _block_mean_2d(img: np.ndarray, factor: int) -> np.ndarray:
    """Antialiased downsample by block averaging (striding would alias)."""
    h, w = img.shape
    hh, ww = (h // factor) * factor, (w // factor) * factor
    view = np.asarray(img[:hh, :ww]).reshape(hh // factor, factor, ww // factor, factor)
    return view.mean(axis=(1, 3))


def _block_any_2d(img: np.ndarray, factor: int) -> np.ndarray:
    """A downsampled validity mask: a grid cell is usable only if all of it is."""
    h, w = img.shape
    hh, ww = (h // factor) * factor, (w // factor) * factor
    view = np.asarray(img[:hh, :ww], dtype=bool).reshape(
        hh // factor, factor, ww // factor, factor)
    return view.any(axis=(1, 3))


def _upsample_nearest_2d(small: np.ndarray, shape: tuple[int, int], factor: int) -> np.ndarray:
    """Nearest-neighbour expansion back onto the full grid, zero outside."""
    out = np.zeros(shape, dtype=bool)
    if factor <= 1:
        out[: small.shape[0], : small.shape[1]] = small
        return out
    rows = min(small.shape[0] * factor, shape[0])
    cols = min(small.shape[1] * factor, shape[1])
    out[:rows, :cols] = np.repeat(np.repeat(small, factor, axis=0), factor, axis=1)[:rows, :cols]
    return out


def make_background_source_mask(
    a: np.ndarray,
    coarse_background: np.ndarray,
    *,
    threshold_sigma: float = 2.8,
    dilation: int = 4,
    max_mask_fraction: float = 0.55,
    detect_downsample: int = 1,
) -> tuple[np.ndarray, int, float]:
    """Mask compact celestial structure before estimating a display pseudo-flat.

    The detector grid must remain visible to the fine background estimator, so
    source detection is performed on a compact high-pass residual rather than
    directly thresholding the broad science image.  The returned mask is for
    display calibration only; it is not a candidate-detection mask.

    ``detect_downsample`` runs the SEP pass on a block-averaged 1/N grid, which is
    where nearly all of this function's cost sits: measured 2026-10-08 on a real
    M31 core frame, sep.extract costs 9.81 s at full resolution, 0.71 s at N=2 and
    0.04 s at N=4, and the resulting pseudo-flat IMAGE differs by 0.015% at the
    median and 0.42% at p99.

    It is nonetheless **off by default (1)**, because this helper is shared: the
    display pseudo-flat, ``pseudoflat_detect.build_local_detection_plane`` and
    ``pseudoflat_channel`` all reach it through ``flatten_fine_mesh``, so a mask
    change is a potential candidate-set change and not a cosmetic one.  Turning it
    on is safe only for a caller whose output is an image, and only once that
    caller's candidate list has been shown to be unchanged -- the 0.015% image
    figure is not that proof.
    """
    original = np.asarray(a, dtype=np.float32)
    arr = replace_nonfinite(original)
    coarse = np.asarray(coarse_background, dtype=np.float32)
    if coarse.shape != arr.shape:
        raise ValueError("coarse background must have the same shape as the image")

    invalid = ~np.isfinite(original)
    residual = arr - coarse
    compact = gaussian_filter(residual, sigma=1.0, mode="nearest")
    compact -= gaussian_filter(residual, sigma=6.0, mode="nearest")
    noise = max(robust_std(compact[~invalid]), 1.0e-6)
    # Spatially varying threshold: the bulge's own structure noise is far above
    # the frame-wide value, and a single scalar turns the whole core into "source".
    noise_map = local_robust_sigma_map(
        compact, ~invalid, floor=noise, ceiling=50.0 * noise
    )
    source_count = 0
    detected = np.zeros(arr.shape, dtype=bool)

    detect_factor = max(1, min(8, int(detect_downsample)))
    grid_compact = compact
    grid_noise = noise_map
    grid_invalid = invalid
    if detect_factor > 1:
        grid_compact = _block_mean_2d(compact, detect_factor)
        grid_noise = _block_mean_2d(noise_map, detect_factor)
        grid_invalid = _block_any_2d(invalid, detect_factor)
    grid_minarea = max(1, int(round(5.0 / float(detect_factor * detect_factor))))

    if SEP_AVAILABLE:
        try:
            objects, segmentation = sep.extract(
                np.ascontiguousarray(grid_compact, dtype=np.float32),
                float(threshold_sigma),
                err=np.ascontiguousarray(grid_noise, dtype=np.float32),
                mask=np.ascontiguousarray(grid_invalid, dtype=bool),
                minarea=grid_minarea,
                deblend_nthresh=16,
                deblend_cont=0.01,
                clean=True,
                clean_param=1.0,
                segmentation_map=True,
            )
            grid_detected = np.asarray(segmentation > 0, dtype=bool)
            detected = _upsample_nearest_2d(grid_detected, arr.shape, detect_factor)
            source_count = int(len(objects))
        except Exception:
            detected = _upsample_nearest_2d(
                np.asarray(grid_compact > float(threshold_sigma) * grid_noise, dtype=bool),
                arr.shape, detect_factor,
            )
    else:
        detected = np.asarray(grid_compact > float(threshold_sigma) * grid_noise, dtype=bool)
        if detect_factor > 1:
            detected = _upsample_nearest_2d(detected, arr.shape, detect_factor)

    finite_values = arr[~invalid]
    if finite_values.size:
        detected |= arr >= float(np.percentile(finite_values, 99.95))
    if dilation > 0:
        detected = binary_dilation(detected, iterations=int(dilation))
    mask = invalid | detected

    # A pathological mask would make most fine-grid boxes interpolation-only.
    # Retain only the strongest compact structures instead of silently
    # manufacturing a pseudo-flat from insufficient background pixels.
    if float(np.mean(mask)) > float(max_mask_fraction):
        strong = compact > max(4.5, float(threshold_sigma) + 1.5) * noise_map
        if finite_values.size:
            strong |= arr >= float(np.percentile(finite_values, 99.98))
        if dilation > 0:
            strong = binary_dilation(strong, iterations=max(2, int(dilation) // 2))
        mask = invalid | strong

    return np.asarray(mask, dtype=bool), source_count, float(noise)


def estimate_background_gpu(
    a: np.ndarray,
    box_size: int = 128,
    filter_size: int = 3,
    mask: Optional[np.ndarray] = None,
) -> BackgroundResult:
    """CuPy SEP-like mesh background estimator (bilinear mesh interpolation)."""
    from .gpu import get_cupy

    cp = get_cupy("background")
    if cp is None:
        raise RuntimeError("CuPy is unavailable for background estimation")
    from cupyx.scipy.ndimage import map_coordinates, median_filter as cp_median_filter

    original = np.asarray(a, dtype=np.float32)
    invalid = ~np.isfinite(original)
    arr_cpu = replace_nonfinite(original)
    effective_mask = invalid.copy()
    if mask is not None:
        effective_mask |= np.asarray(mask, dtype=bool)
    arr = cp.asarray(arr_cpu, dtype=cp.float64)
    m = cp.asarray(effective_mask, dtype=bool)
    h, w = arr.shape
    bs = max(8, int(box_size))
    ny = int(np.ceil(h / bs))
    nx = int(np.ceil(w / bs))
    ph, pw = ny * bs, nx * bs
    arr_p = cp.pad(arr, ((0, ph - h), (0, pw - w)), mode="edge")
    m_p = cp.pad(m, ((0, ph - h), (0, pw - w)), mode="edge")
    blocks = arr_p.reshape(ny, bs, nx, bs).transpose(0, 2, 1, 3).reshape(ny * nx, bs * bs)
    mblocks = m_p.reshape(ny, bs, nx, bs).transpose(0, 2, 1, 3).reshape(ny * nx, bs * bs)
    vals = cp.where(mblocks, cp.nan, blocks)
    med = cp.nanmedian(vals, axis=1).reshape(ny, nx)
    valid_frac = (bs * bs - mblocks.sum(axis=1)).reshape(ny, nx) / float(bs * bs)
    gmed = float(cp.nanmedian(arr[~m])) if bool(cp.any(~m)) else 0.0
    med = cp.where(valid_frac >= 0.25, med, gmed)
    if filter_size > 1:
        med = cp_median_filter(med, size=int(filter_size), mode="nearest")
    p0 = bs / 2.0 - 0.5
    # ``(index - p0) / bs`` is ALREADY a mesh index in block units: block k spans
    # pixels [k*bs, (k+1)*bs) and is centred on k*bs + p0, so pixel p0 maps to 0
    # and pixel (ny-1)*bs + p0 maps to ny-1.  Multiplying that by (ny - 1) again
    # sent every pixel past the last mesh cell, where the clip pinned it: for
    # box=24 on a 2064 px frame the factor turned the target's index 43.7 into
    # 3717 and clipped it to 85, i.e. **98.3% of rows sampled the mesh's bottom
    # row**.  The "background model" then became a near-constant pedestal
    # (measured 6036 ADU against a 20469/5831 ADU core/sky frame), so subtracting
    # it removed 0% of the M31 bulge instead of 100% -- and any
    # background-box override became a no-op, which is why the
    # flattened-ZOGY experiment read as "flattening changes nothing".
    yy_idx = cp.zeros(ph, dtype=cp.float64) if ny <= 1 else cp.clip(
        (cp.arange(ph, dtype=cp.float64) - p0) / bs, 0.0, ny - 1.0,
    )
    xx_idx = cp.zeros(pw, dtype=cp.float64) if nx <= 1 else cp.clip(
        (cp.arange(pw, dtype=cp.float64) - p0) / bs, 0.0, nx - 1.0,
    )
    coords = cp.empty((2, ph, pw), dtype=cp.float64)
    coords[0] = cp.broadcast_to(yy_idx[:, None], (ph, pw))
    coords[1] = cp.broadcast_to(xx_idx[None, :], (ph, pw))
    back_p = map_coordinates(med, coords, order=1, mode="nearest")
    back = back_p[:h, :w]
    sub = arr - back
    rms = robust_std(cp.asnumpy(sub[~m]))
    return BackgroundResult(
        subtracted=cp.asnumpy(sub).astype(np.float32),
        background=cp.asnumpy(back).astype(np.float32),
        rms=float(rms),
    )


def make_background_source_mask_gpu(
    a: np.ndarray,
    coarse_background: np.ndarray,
    *,
    threshold_sigma: float = 2.8,
    dilation: int = 4,
    max_mask_fraction: float = 0.55,
) -> tuple[np.ndarray, int, float]:
    """CuPy version of the compact-source mask used before the fine pass.

    The threshold is spatially varying, exactly as in the CPU mask: the compact
    residual's own scatter climbs by ~43x inside the M31 bulge, so a single
    whole-frame scalar declares the entire core "source".  This function used to
    do precisely that, and it is not a small effect -- measured on the 20260918
    M31_300s frame, the scalar mask claimed **56.3% of the 400 px disc around the
    target** where the CPU mask claims 13.9%.  The fine pass then had almost no
    surviving background pixels in the core, degenerated into interpolation
    across the mask edge, and left the bulge under-flattened.

    Known, documented divergence: the CPU mask uses SEP object segmentation when
    available (``minarea=5`` plus cleaning, ~8.4 s on a 2064x2048 frame); this
    path uses the plain ``threshold_sigma * noise_map`` cut, which is what the
    CPU mask itself falls back to without SEP.  That is the whole of the GPU
    path's speed advantage -- not the estimators, which cost 0.12 s on CPU.
    """
    from .gpu import get_cupy

    cp = get_cupy("background")
    if cp is None:
        raise RuntimeError("CuPy is unavailable for background source masking")
    from cupyx.scipy.ndimage import binary_dilation, gaussian_filter

    original = np.asarray(a, dtype=np.float32)
    invalid = ~np.isfinite(original)
    arr_cpu = replace_nonfinite(original)
    arr = cp.asarray(arr_cpu, dtype=cp.float64)
    coarse = cp.asarray(coarse_background, dtype=cp.float64)
    inv = cp.asarray(invalid, dtype=bool)
    residual = arr - coarse
    compact = gaussian_filter(residual, sigma=1.0, mode="nearest") - gaussian_filter(residual, sigma=6.0, mode="nearest")
    noise = max(robust_std(cp.asnumpy(compact[~inv])), 1.0e-6)
    # Built by the same CPU helper the reference mask uses, so the two cannot
    # drift apart; it is a blocked MAD plus a bilinear upsample, 0.24 s.
    noise_map = cp.asarray(
        local_robust_sigma_map(
            cp.asnumpy(compact), ~invalid, floor=noise, ceiling=50.0 * noise,
        ),
        dtype=cp.float64,
    )
    detected = compact > float(threshold_sigma) * noise_map
    finite_vals = cp.asarray(arr_cpu[~invalid], dtype=cp.float64)
    if finite_vals.size:
        detected |= arr >= float(cp.percentile(finite_vals, 99.95))
    if dilation > 0:
        detected = binary_dilation(detected, iterations=int(dilation), brute_force=True)
    mask = inv | detected
    if float(cp.mean(mask)) > float(max_mask_fraction):
        strong = compact > max(4.5, float(threshold_sigma) + 1.5) * noise_map
        if finite_vals.size:
            strong |= arr >= float(cp.percentile(finite_vals, 99.98))
        if dilation > 0:
            strong = binary_dilation(
                strong,
                iterations=max(2, int(dilation) // 2),
                brute_force=True,
            )
        mask = inv | strong
    return (
        cp.asnumpy(mask).astype(bool),
        int(cp.count_nonzero(detected)),
        float(noise),
    )


def subtract_background_model(
    a: np.ndarray,
    box_size: int = 256,
    filter_size: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Coarse -> source mask -> fine background, GPU with CPU fallback."""
    from .gpu import get_cupy

    cp = get_cupy("background")
    if cp is not None:
        try:
            coarse = estimate_background_gpu(a, box_size=box_size, filter_size=filter_size)
            mask, _count, _noise = make_background_source_mask_gpu(
                a,
                coarse.background,
                threshold_sigma=2.8,
                dilation=4,
            )
            fine = estimate_background_gpu(a, box_size=box_size, filter_size=filter_size, mask=mask)
            output = (fine.subtracted, fine.background)
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()
            return output
        except Exception:
            # Release a failed large-frame background attempt before ZOGY or
            # the CPU fallback starts; otherwise CuPy's pool keeps the OOM
            # allocation pressure alive for the rest of the pair.
            try:
                cp.get_default_memory_pool().free_all_blocks()
                cp.get_default_pinned_memory_pool().free_all_blocks()
            except Exception:
                pass
    coarse = estimate_background(a, box_size=box_size, filter_size=filter_size)
    mask, _count, _noise = make_background_source_mask(
        a,
        coarse.background,
        threshold_sigma=2.8,
        dilation=4,
    )
    fine = estimate_background(a, box_size=box_size, filter_size=filter_size, mask=mask)
    return fine.subtracted, fine.background


def highpass(a: np.ndarray, sigma: float = 8.0, mask_bright: bool = True) -> np.ndarray:
    arr = replace_nonfinite(a)
    low = gaussian_filter(arr, sigma=sigma)
    hp = arr - low
    if mask_bright:
        try:
            thr = np.nanpercentile(arr, 99.8)
            hp[arr >= thr] = 0.0
        except Exception:
            pass
    hp -= np.nanmedian(hp)
    s = robust_std(hp)
    return (hp / s).astype(np.float32)


def photometric_match(ref: np.ndarray, sci: np.ndarray, mask: Optional[np.ndarray] = None, max_points: int = 300_000) -> tuple[float, float]:
    """Fit sci ~= scale * ref + offset on robustly sampled pixels."""
    r = replace_nonfinite(ref)
    s = replace_nonfinite(sci)
    if mask is None:
        mask = make_valid_mask(r) & make_valid_mask(s)
    else:
        mask = mask.astype(bool) & np.isfinite(r) & np.isfinite(s)
    y, x = np.where(mask)
    if y.size < 1000:
        return 1.0, float(np.nanmedian(s) - np.nanmedian(r))
    if y.size > max_points:
        idx = np.linspace(0, y.size - 1, max_points).astype(int)
        y = y[idx]
        x = x[idx]
    rv = r[y, x].astype(np.float64)
    sv = s[y, x].astype(np.float64)
    # reject extremes: saturated stars and background holes
    lo_r, hi_r = np.nanpercentile(rv, [2, 98])
    lo_s, hi_s = np.nanpercentile(sv, [2, 98])
    good = (rv > lo_r) & (rv < hi_r) & (sv > lo_s) & (sv < hi_s)
    rv, sv = rv[good], sv[good]
    if rv.size < 1000:
        return 1.0, float(np.nanmedian(s) - np.nanmedian(r))
    A = np.vstack([rv, np.ones_like(rv)]).T
    scale, offset = np.linalg.lstsq(A, sv, rcond=None)[0]
    if not np.isfinite(scale) or scale <= 0:
        scale = float(np.nanmedian(sv) / (np.nanmedian(rv) + 1e-6))
    if not np.isfinite(offset):
        offset = 0.0
    return float(scale), float(offset)


# ---------------------------------------------------------------------------
# Stack-member photometry (rolling chain, history reference, NEW coadd)
#
# Every stack in this project puts its members onto the anchor frame's scale
# with ``normalized = scale * arr + offset``.  All three call sites used to do
# that with the same two-step rule: take the star-aperture scale when it is
# available, otherwise the pixel-wise least-squares fit of ``photometric_match``
# -- and take the offset from that same fit (or from a full-frame median in the
# star branch).  Both offset estimators are dominated by the *galaxy* rather
# than by the sky:
#
#   * the least-squares fit regresses all 2-98% pixels, so on M31 the bulge
#     gradient is the strongest signal in the fit and the slope/intercept trade
#     off against each other;
#   * a full-frame median of an M31 field is the bulge, not the sky.
#
# Measured 2026-09-24 on the M31CORE 30 s rolling chain: two dawn frames whose
# sky sat at 1099 ADU joined an anchor at 2606 ADU (the true offset therefore is
# +1507).  The star-aperture scale was unavailable (18 matched pairs < 20), the
# least-squares fallback returned offset = -3079, and the two members were
# written with a sky of -1977 ADU.  The stacked versions v003/v004 then had
# median -903 / -1372 ADU with 0.06% / 0.01% positive pixels -- i.e. no sky at
# all.  Consequences: the Station pseudo-flat refuses a frame with < 95%
# positive pixels, so both pairs could never render (and never cache), and the
# detection input for that field was a stack without a pedestal.
#
# The rule below therefore anchors the offset on a *sky* statistic and never
# lets the galaxy set it.  ``photometric_match`` is still evaluated, but only as
# a recorded diagnostic: a disagreement between it and the sky-anchored answer
# is evidence about the frame, not something to apply blindly.
# ---------------------------------------------------------------------------

MEMBER_MATCHING_VERSION = "member-match-v2-sky-anchored"
MEMBER_SKY_CLIP_SIGMA = 3.0
MEMBER_SKY_CLIP_ITERATIONS = 4
#: The overlap must carry enough pixels for the sky statistic to mean anything.
#: On a real 2048x2064 frame this is 0.02% of the array, i.e. far below any
#: genuine overlap; the floor only refuses frames that overlap in a corner.
#: Small synthetic frames (unit tests) scale it down so the guard measures the
#: same thing at any frame size.
MEMBER_MIN_OVERLAP_PIXELS = 1000
# The matched frame may not move the pedestal by more than this factor away from
# the anchor's.  The anchor is the reference the whole stack is registered to,
# so a member that needs a bigger correction is a different photometric state,
# not a member.
MEMBER_SKY_RATIO_LIMITS = (0.5, 2.0)


def sky_level(
    values: np.ndarray,
    valid: np.ndarray | None = None,
    *,
    clip_sigma: float = MEMBER_SKY_CLIP_SIGMA,
    iterations: int = MEMBER_SKY_CLIP_ITERATIONS,
) -> float:
    """Robust night-sky pedestal of a frame, in ADU (``nan`` when unusable).

    Iteratively sigma-clipped median.  A plain median is not a sky estimate on
    an M31 frame: the bulge is a large fraction of the pixels, so the median
    tracks the galaxy instead of the sky, which is exactly how a member with a
    genuinely different sky level gets "matched" onto the wrong pedestal.
    """
    data = np.asarray(values, dtype=np.float64)
    mask = np.isfinite(data)
    if valid is not None:
        mask = mask & np.asarray(valid, dtype=bool)
    sample = data[mask]
    if sample.size < 100:
        return float("nan")
    centre = float(np.median(sample))
    for _ in range(max(1, int(iterations))):
        deviation = np.abs(sample - centre)
        sigma = 1.4826 * float(np.median(deviation))
        if not np.isfinite(sigma) or sigma <= 0:
            break
        keep = deviation <= float(clip_sigma) * sigma
        if not np.any(keep) or int(np.count_nonzero(keep)) == sample.size:
            break
        sample = sample[keep]
        centre = float(np.median(sample))
    return centre


@dataclass
class MemberMatch:
    """Result of matching one stack member onto the anchor's photometric scale.

    ``scale``/``offset`` are what the caller applies.  ``accepted`` is False when
    the match cannot be trusted; ``reason`` then says why and the caller is
    expected to reject the frame from the stack (recording it) instead of
    averaging a frame whose sky it just destroyed.
    """

    accepted: bool
    reason: str
    scale: float
    offset: float
    scale_source: str
    scale_stars: int
    anchor_sky: float
    member_sky: float
    matched_sky: float
    pixel_scale: float
    pixel_offset: float

    def as_metadata(self) -> dict[str, float | str | int | bool]:
        return {
            "matching_version": MEMBER_MATCHING_VERSION,
            "photometric_scale": float(self.scale),
            "photometric_offset": float(self.offset),
            "scale_source": str(self.scale_source),
            "scale_stars": int(self.scale_stars),
            "pixel_scale_diagnostic": float(self.pixel_scale),
            "pixel_offset_diagnostic": float(self.pixel_offset),
            "anchor_sky_adu": float(self.anchor_sky),
            "member_sky_adu": float(self.member_sky),
            "matched_sky_adu": float(self.matched_sky),
        }


def match_member_photometry(
    arr: np.ndarray,
    anchor: np.ndarray,
    valid: np.ndarray | None = None,
    *,
    star_scale: float | None = None,
    scale_stars: int = 0,
    scale_range: tuple[float, float] = (0.7, 1.4),
    sky_ratio_limits: tuple[float, float] = MEMBER_SKY_RATIO_LIMITS,
) -> MemberMatch:
    """``scale``/``offset`` putting one stack member on the anchor's scale.

    ``normalized = scale * arr + offset`` brings ``arr`` (the member, already
    aligned to the anchor grid) onto the anchor's photometric state.

    The scale comes from matched stellar aperture fluxes when they exist -- the
    only estimator that survives a galaxy gradient -- and otherwise from the
    instrument prior that a coadded member shares the anchor's filter, exposure
    and optics, i.e. 1.0.  The *offset* is always the sky difference
    (``anchor_sky - scale * member_sky``), which preserves the pedestal by
    construction.  ``photometric_match`` runs only to be reported.
    """
    member = np.asarray(arr, dtype=np.float32)
    reference = np.asarray(anchor, dtype=np.float32)
    if member.shape != reference.shape:
        return MemberMatch(
            False, f"member shape {member.shape} != anchor shape {reference.shape}",
            1.0, 0.0, "rejected", int(scale_stars),
            float("nan"), float("nan"), float("nan"), float("nan"), float("nan"),
        )
    mask = np.isfinite(member) & np.isfinite(reference)
    if valid is not None:
        mask = mask & np.asarray(valid, dtype=bool)
    min_overlap = min(MEMBER_MIN_OVERLAP_PIXELS, max(64, int(mask.size) // 4))
    if np.count_nonzero(mask) < min_overlap:
        return MemberMatch(
            False,
            f"member/anchor overlap has fewer than {min_overlap} shared pixels",
            1.0, 0.0, "rejected", int(scale_stars),
            float("nan"), float("nan"), float("nan"), float("nan"), float("nan"),
        )

    pixel_scale, pixel_offset = photometric_match(member, reference, mask)
    low, high = (float(bound) for bound in scale_range)
    if star_scale is not None and np.isfinite(star_scale) and low <= float(star_scale) <= high:
        scale = float(star_scale)
        scale_source = "stars"
    else:
        scale = 1.0
        scale_source = "unity"

    anchor_sky = sky_level(reference, mask)
    member_sky = sky_level(member, mask)
    if not np.isfinite(anchor_sky) or anchor_sky <= 0:
        return MemberMatch(
            False, f"anchor sky level is not a positive pedestal ({anchor_sky:.4g} ADU)",
            scale, 0.0, "rejected", int(scale_stars),
            anchor_sky, member_sky, float("nan"), float(pixel_scale), float(pixel_offset),
        )
    if not np.isfinite(member_sky):
        return MemberMatch(
            False, "member sky level could not be measured over the overlap",
            scale, 0.0, "rejected", int(scale_stars),
            anchor_sky, member_sky, float("nan"), float(pixel_scale), float(pixel_offset),
        )
    if member_sky <= 0:
        # A calibrated science frame always carries a positive sky pedestal
        # (measured 2026-09-24 on this system: 1099-50798 ADU).  A member whose
        # sky is <= 0 lost its pedestal upstream -- a background-subtracted or
        # mis-matched stack, e.g. the M31CORE exp30s rolling v003/v004 frames
        # whose sky sits at -903/-1372 ADU.  Sky-anchoring would "repair" it by
        # adding a huge offset, hiding a broken input behind a plausible image;
        # rejecting it says what actually happened.
        return MemberMatch(
            False,
            (
                f"member sky level is not a positive pedestal "
                f"({member_sky:.4g} ADU); the frame lost its sky before stacking"
            ),
            scale, 0.0, "rejected", int(scale_stars),
            anchor_sky, member_sky, float("nan"), float(pixel_scale), float(pixel_offset),
        )
    offset = float(anchor_sky - scale * member_sky)
    normalized = member * scale + offset
    matched_sky = sky_level(normalized, mask)
    if not np.isfinite(matched_sky) or matched_sky <= 0:
        return MemberMatch(
            False,
            f"sky-anchored match leaves no pedestal ({matched_sky:.4g} ADU)",
            scale, offset, "rejected", int(scale_stars),
            anchor_sky, member_sky, matched_sky, float(pixel_scale), float(pixel_offset),
        )
    ratio_low, ratio_high = (float(bound) for bound in sky_ratio_limits)
    ratio = float(matched_sky / anchor_sky)
    if not (ratio_low <= ratio <= ratio_high):
        return MemberMatch(
            False,
            (
                f"matched sky {matched_sky:.4g} ADU is {ratio:.3f}x the anchor sky "
                f"{anchor_sky:.4g} ADU (allowed {ratio_low}-{ratio_high}x)"
            ),
            scale, offset, "rejected", int(scale_stars),
            anchor_sky, member_sky, matched_sky, float(pixel_scale), float(pixel_offset),
        )
    return MemberMatch(
        True, "", scale, offset, scale_source, int(scale_stars),
        anchor_sky, member_sky, matched_sky, float(pixel_scale), float(pixel_offset),
    )


def zscale_limits(a: np.ndarray, contrast: float = 0.25, samples: int = 20000) -> tuple[float, float]:
    arr = np.asarray(a, dtype=np.float32)
    vals = arr[np.isfinite(arr)]
    if vals.size == 0:
        return 0.0, 1.0
    if vals.size > samples:
        vals = vals[np.linspace(0, vals.size - 1, samples).astype(int)]
    vals = np.sort(vals)
    n = vals.size
    if n < 10:
        return float(np.nanmin(vals)), float(np.nanmax(vals) + 1e-6)
    x = np.arange(n, dtype=np.float32)
    y = vals.astype(np.float32)
    lo, hi = np.nanpercentile(y, [5, 95])
    good = (y >= lo) & (y <= hi)
    if good.sum() < 10:
        return float(lo), float(hi + 1e-6)
    slope, intercept = np.polyfit(x[good], y[good], 1)
    center = (n - 1) / 2
    median = float(np.nanmedian(y))
    vmin = median + (1 - center) * slope / max(contrast, 1e-3)
    vmax = median + (n - center) * slope / max(contrast, 1e-3)
    p1, p99 = np.nanpercentile(y, [0.5, 99.5])
    vmin = max(float(vmin), float(p1))
    vmax = min(float(vmax), float(p99))
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
        vmin, vmax = float(p1), float(p99)
    if vmax <= vmin:
        vmax = vmin + 1.0
    return vmin, vmax


def normalize_for_display(a: np.ndarray, mode: str = "zscale", symmetric: bool = False) -> np.ndarray:
    arr = replace_nonfinite(a)
    if symmetric:
        lim = float(np.nanpercentile(np.abs(arr - np.nanmedian(arr)), 99.0))
        lim = lim if np.isfinite(lim) and lim > 0 else robust_std(arr) * 5
        vmin, vmax = -lim, lim
        arr = arr - np.nanmedian(arr)
    elif mode == "percentile":
        vmin, vmax = np.nanpercentile(arr, [1, 99.5])
    else:
        vmin, vmax = zscale_limits(arr)
    out = (arr - vmin) / (vmax - vmin + 1e-6)
    return np.clip(out, 0, 1).astype(np.float32)
