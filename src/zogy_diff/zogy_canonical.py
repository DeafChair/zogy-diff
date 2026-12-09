from __future__ import annotations

"""Canonical ZOGY core used by M31-HMTProject.

The Fourier-space equations follow Zackay, Ofek & Gal-Yam (2016),
Eqs. 13--17.  The source-noise correction is evaluated from the linear
response kernels of the score image, matching the construction used by the
reference ProperImage implementation.

Conventions
-----------
* ``ref`` and ``new`` are background-subtracted, aligned images in ADU.
* ``beta = F_n / F_r`` is the NEW/REF photometric zero-point ratio.
* PSFs are real, centred kernels and must have unit sum.
* Positive D/S/Scorr means a source is brighter in NEW.

The tile function also evaluates the full optimal-PSF-photometry block of
the paper: the score-to-flux conversion ``F_S``, the minimum-variance point
source flux ``alpha = S / F_S`` and its error (Eqs. 41--43), plus the
optional flux-ratio (``beta``) uncertainty variance term ``V_fratio``
(cf. the pmvreeswijk/ZOGY pipeline), which is added to the score variance.
"""

from dataclasses import dataclass
import os
import numpy as np


def _env_local_noise_map(default: bool) -> bool:
    """Allow ``ZOGY_LOCAL_NOISE_MAP=1`` to switch the local sigma-map ``v_bg``.

    The local form is mathematically the correct generalisation (it collapses to
    the constant form exactly when the maps are constant -- verified to 0.4% on
    uniform noise), and it demonstrably repairs the pathological case: with a 20x
    noise gradient across a tile the constant form leaves the score plane with
    robust std 6.12 while the map brings it to 0.89.

    It is nevertheless OFF BY DEFAULT, because on real NEXT pairs it did NOT pay
    off (measured 2026-09-19, both with the production background model):

        0917 300s : nucleus/quiet score ratio 1.162 -> 1.672, candidates 13 -> 16
        0918 20s  : nucleus/quiet score ratio 1.053 -> 1.134, candidates  4 -> 4

    i.e. the per-block sigma measures structure as well as noise, so the map is
    noisier than the tile scalar it replaces and the cross-frame normalisation
    gets worse, not better.  The knob is kept so the question stays answerable
    per pair instead of being decided once by assertion.
    """
    raw = os.environ.get("ZOGY_LOCAL_NOISE_MAP", "").strip().lower()
    if not raw:
        return bool(default)
    return raw not in {"0", "false", "no", "off"}


@dataclass
class CanonicalZogyTileResult:
    D: np.ndarray
    PD_full: np.ndarray
    PD_stamp: np.ndarray
    S: np.ndarray
    Scorr: np.ndarray
    variance_background: np.ndarray
    variance_source: np.ndarray
    variance_astrometric: np.ndarray
    variance_total: np.ndarray
    PR: np.ndarray
    PN: np.ndarray
    F_D: float
    sigma_ref: float
    sigma_new: float
    beta: float
    notes: str
    # Optimal PSF photometry (Zackay et al. 2016, Eqs. 41-43) and the
    # flux-ratio-uncertainty variance term (V_fratio).
    F_S: float = 0.0
    alpha: np.ndarray | None = None
    alpha_std: np.ndarray | None = None
    variance_fratio: np.ndarray | None = None
    # Local-noise diagnostics.  ``variance_background_mode`` is "constant" for
    # the original one-scalar-per-tile behaviour and "local_map" when the
    # background variance was propagated from the per-block sigma maps.
    variance_background_mode: str = "constant"
    sigma_ref_map_p10: float = 0.0
    sigma_ref_map_p50: float = 0.0
    sigma_ref_map_p90: float = 0.0
    sigma_new_map_p10: float = 0.0
    sigma_new_map_p50: float = 0.0
    sigma_new_map_p90: float = 0.0
    v_bg_map_p10: float = 0.0
    v_bg_map_p50: float = 0.0
    v_bg_map_p90: float = 0.0


def _finite_float(a: np.ndarray) -> np.ndarray:
    x = np.asarray(a, dtype=np.float64)
    out = x.copy()
    good = np.isfinite(out)
    fill = float(np.nanmedian(out[good])) if np.any(good) else 0.0
    out[~good] = fill
    return out


def _sigma_clip_std(values: np.ndarray, iterations: int = 4, clip: float = 3.5) -> float:
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size < 32:
        s = float(np.nanstd(v)) if v.size else 1.0
        return s if np.isfinite(s) and s > 0 else 1.0
    for _ in range(max(1, int(iterations))):
        med = float(np.nanmedian(v))
        mad = float(np.nanmedian(np.abs(v - med)))
        sig = 1.4826 * mad
        if not np.isfinite(sig) or sig <= 0:
            sig = float(np.nanstd(v))
        if not np.isfinite(sig) or sig <= 0:
            return 1.0
        keep = np.abs(v - med) <= clip * sig
        if np.count_nonzero(keep) < 32 or np.count_nonzero(keep) == v.size:
            break
        v = v[keep]
    s = float(np.nanstd(v, ddof=1)) if v.size > 1 else float(np.nanstd(v))
    return s if np.isfinite(s) and s > 0 else 1.0


def blocked_sigma_map(
    residual: np.ndarray,
    cov: np.ndarray,
    *,
    block: int = 64,
    floor_ratio: float = 0.20,
    ceiling_ratio: float = 20.0,
) -> tuple[np.ndarray, dict[str, float]]:
    """Robust per-block sigma map of a residual tile, bilinearly upsampled.

    ZOGY assumes stationary white noise, so the canonical implementation uses one
    clipped sigma per tile.  In a galaxy core that single scalar cannot be right
    anywhere: the bulge's own residual structure is far above the frame value
    inside the core and far below it in the outskirts.  The score scale therefore
    varies across the tile (Zackay et al. 2016 Eq. 25's ``V`` term absorbs the
    background variance, which is exactly the quantity that is not stationary).

    Blocks are measured with a sigma-clipped MAD, then median-filtered and
    bilinearly upsampled, so the returned map is smooth and free of ringing.
    Blocky-but-honest is preferred over smooth-but-wrong: the map is used to
    weight noise, never to filter image structure.

    The map is clipped to ``[floor_ratio, ceiling_ratio] * global_sigma`` so a
    pathological block (all masked, or a saturated clump) cannot drive the
    variance to zero or to infinity.
    """
    from scipy import ndimage

    arr = np.asarray(residual, dtype=np.float64)
    valid = np.asarray(cov, dtype=bool) & np.isfinite(arr)
    global_sigma = max(float(_sigma_clip_std(arr[valid])), 1e-8)
    height, width = arr.shape
    block = max(8, int(block))
    hh, ww = (height // block) * block, (width // block) * block
    if hh < block or ww < block:
        return (
            np.full(arr.shape, global_sigma, dtype=np.float64),
            {"global_sigma": global_sigma, "blocks_used": 0.0,
             "map_p10": global_sigma, "map_p50": global_sigma, "map_p90": global_sigma},
        )

    blocks = arr[:hh, :ww].reshape(hh // block, block, ww // block, block)
    blocks = blocks.transpose(0, 2, 1, 3).reshape(hh // block, ww // block, block * block)
    block_cov = valid[:hh, :ww].reshape(hh // block, block, ww // block, block)
    block_cov = block_cov.transpose(0, 2, 1, 3).reshape(hh // block, ww // block, block * block)
    counts = block_cov.sum(axis=2)
    good = counts >= max(16, (block * block) // 4)

    filled = np.where(block_cov, blocks, np.nan)
    with np.errstate(invalid="ignore"):
        med = np.nanmedian(filled, axis=2)
        mad = np.nanmedian(np.abs(filled - med[:, :, None]), axis=2) * 1.4826
    mad = np.where(good & np.isfinite(mad), mad, np.nan)

    blocks_used = int(np.count_nonzero(np.isfinite(mad)))

    def _fill_nan(values: np.ndarray, fallback: float) -> np.ndarray:
        values = np.array(values, dtype=np.float64)
        missing = ~np.isfinite(values)
        if np.any(missing) and not np.all(missing):
            # Nearest-valid fill via an index transform; avoids inventing a
            # value at the frame edge when no block succeeded at all.
            idx = ndimage.distance_transform_edt(
                missing, return_distances=False, return_indices=True
            )
            values = values[tuple(idx)]
        values[~np.isfinite(values)] = fallback
        return values

    mad = _fill_nan(mad, global_sigma)
    mad = ndimage.median_filter(mad, size=3, mode="nearest")
    up = ndimage.zoom(mad, block, order=1)
    out = np.full(arr.shape, global_sigma, dtype=np.float64)
    out[:hh, :ww] = up[:hh, :ww]
    if hh < height:
        out[hh:, :] = out[hh - 1:hh, :]
    if ww < width:
        out[:, ww:] = out[:, ww - 1:ww]

    out = np.clip(out, floor_ratio * global_sigma, ceiling_ratio * global_sigma)
    finite = out[np.isfinite(out)]
    stats = {
        "global_sigma": global_sigma,
        "blocks_used": float(blocks_used),
        "map_p10": float(np.percentile(finite, 10.0)) if finite.size else global_sigma,
        "map_p50": float(np.percentile(finite, 50.0)) if finite.size else global_sigma,
        "map_p90": float(np.percentile(finite, 90.0)) if finite.size else global_sigma,
    }
    return out.astype(np.float64), stats


def normalize_psf(psf: np.ndarray) -> np.ndarray:
    p = _finite_float(psf)
    p[p < 0] = 0.0
    total = float(np.sum(p))
    if not np.isfinite(total) or total <= 0:
        p[:] = 0.0
        p[p.shape[0] // 2, p.shape[1] // 2] = 1.0
    else:
        p /= total
    return p


def psf_to_otf(psf: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Convert a centred PSF stamp to its optical transfer function."""
    p = normalize_psf(psf)
    h, w = shape
    ph, pw = p.shape
    if ph > h or pw > w:
        y0 = max(0, ph // 2 - h // 2)
        x0 = max(0, pw // 2 - w // 2)
        p = p[y0:y0 + min(ph, h), x0:x0 + min(pw, w)]
        p = normalize_psf(p)
        ph, pw = p.shape
    work = np.zeros(shape, dtype=np.float64)
    work[:ph, :pw] = p
    work = np.roll(work, -(ph // 2), axis=0)
    work = np.roll(work, -(pw // 2), axis=1)
    return np.fft.fft2(work)


def centred_stamp(image_at_origin: np.ndarray, size: int = 31) -> np.ndarray:
    """Return a centred odd-sized stamp from a periodic PSF image."""
    size = max(3, int(size) | 1)
    c = np.fft.fftshift(np.real(image_at_origin))
    h, w = c.shape
    r = size // 2
    cy, cx = h // 2, w // 2
    out = np.zeros((size, size), dtype=np.float64)
    y0, y1 = max(0, cy-r), min(h, cy+r+1)
    x0, x1 = max(0, cx-r), min(w, cx+r+1)
    dy0, dx0 = r-(cy-y0), r-(cx-x0)
    out[dy0:dy0+(y1-y0), dx0:dx0+(x1-x0)] = c[y0:y1, x0:x1]
    # P_D may contain legitimate signed sidelobes.  v0.6.4 clipped them in the
    # diagnostic stamp, producing misleading donut plots.  Preserve signs and
    # normalize by the signed integral when possible.
    total = float(np.sum(out))
    if np.isfinite(total) and abs(total) > 1e-12:
        out /= total
    return out


def _circular_convolve_variance(var_map: np.ndarray, kernel_origin: np.ndarray) -> np.ndarray:
    """Circular convolution used on a padded tile.

    ``kernel_origin`` is the inverse FFT of a transfer function, hence its
    zero-lag sample is at array origin.  Padding/tapering is handled by caller.
    """
    v = np.maximum(_finite_float(var_map), 0.0)
    k2 = np.real(kernel_origin) ** 2
    out = np.real(np.fft.ifft2(np.fft.fft2(v) * np.fft.fft2(k2)))
    out[~np.isfinite(out)] = 0.0
    out[out < 0] = 0.0
    return out


def canonical_zogy_tile(
    ref: np.ndarray,
    new: np.ndarray,
    coverage: np.ndarray,
    psf_ref: np.ndarray,
    psf_new: np.ndarray,
    beta: float,
    *,
    gain_ref: float = 1.0,
    gain_new: float = 1.0,
    astrometric_rms_ref_px: float = 0.0,
    astrometric_rms_new_px: float = 0.0,
    fratio_uncertainty: float = 0.0,
    pd_stamp_size: int = 31,
    local_noise_map: bool = False,
    noise_block: int = 64,
) -> CanonicalZogyTileResult:
    """Evaluate canonical ZOGY D, P_D, S, source-noise-corrected S_corr and
    the optimal PSF photometry alpha = S/F_S with its error (Eqs. 41-43).

    ``fratio_uncertainty`` is the absolute uncertainty of the flux ratio
    ``beta = F_n / F_r``.  When > 0 the extra score variance
    ``V_fratio = conv((R * sigma_beta)^2, k_r^2)`` (reference frame scaled by
    ``F_n = beta`` carries the ratio error) is included in S_corr and in the
    photometric error ``alpha_std``.
    """
    r = _finite_float(ref)
    n = _finite_float(new)
    local_noise_map = _env_local_noise_map(local_noise_map)
    cov = np.asarray(coverage, dtype=bool) & np.isfinite(r) & np.isfinite(n)
    if r.shape != n.shape or cov.shape != r.shape:
        raise ValueError("ref, new and coverage must have identical shapes")
    if np.count_nonzero(cov) < 128:
        raise ValueError("too few valid pixels for canonical ZOGY")

    beta = float(beta)
    if not np.isfinite(beta) or beta <= 0:
        raise ValueError(f"invalid beta={beta}")
    gain_ref = float(gain_ref) if np.isfinite(gain_ref) and gain_ref > 0 else 1.0
    gain_new = float(gain_new) if np.isfinite(gain_new) and gain_new > 0 else 1.0
    astrometric_rms_ref_px = float(astrometric_rms_ref_px) if np.isfinite(astrometric_rms_ref_px) and astrometric_rms_ref_px > 0 else 0.0
    astrometric_rms_new_px = float(astrometric_rms_new_px) if np.isfinite(astrometric_rms_new_px) and astrometric_rms_new_px > 0 else 0.0
    fratio_uncertainty = float(fratio_uncertainty) if np.isfinite(fratio_uncertainty) and fratio_uncertainty > 0 else 0.0

    # Gamma (local pedestal difference) is removed before the Fourier solution.
    r = r - float(np.nanmedian(r[cov]))
    n = n - float(np.nanmedian(n[cov]))
    r[~cov] = 0.0
    n[~cov] = 0.0

    sigma_r = _sigma_clip_std(r[cov])
    sigma_n = _sigma_clip_std(n[cov])
    sigma_r = max(float(sigma_r), 1e-8)
    sigma_n = max(float(sigma_n), 1e-8)

    PR_stamp = normalize_psf(psf_ref)
    PN_stamp = normalize_psf(psf_new)
    shape = r.shape
    PR = psf_to_otf(PR_stamp, shape)
    PN = psf_to_otf(PN_stamp, shape)
    R = np.fft.fft2(r)
    N = np.fft.fft2(n)

    # Choose F_r=1 and F_n=beta. This preserves the measured NEW/REF scale.
    F_r = 1.0
    F_n = beta
    denom2 = (sigma_n**2) * (F_r**2) * np.abs(PR)**2 + (sigma_r**2) * (F_n**2) * np.abs(PN)**2
    max_den = float(np.nanmax(denom2)) if denom2.size else 1.0
    tiny = max(max_den * 1e-24, np.finfo(np.float64).tiny)
    denom = np.sqrt(np.maximum(denom2, tiny))

    # Zackay et al. (2016), Eq. 13.
    D_hat = (F_r * PR * N - F_n * PN * R) / denom
    D = np.real(np.fft.ifft2(D_hat))

    # Eqs. 14 and 15. At zero frequency P_D sums to one by construction.
    F_D = (F_r * F_n) / np.sqrt((sigma_n**2) * (F_r**2) + (sigma_r**2) * (F_n**2))
    PD_hat = (F_r * F_n * PR * PN) / (F_D * denom)
    PD_full = np.real(np.fft.ifft2(PD_hat))
    PD_stamp = centred_stamp(PD_full, size=pd_stamp_size)

    # Eqs. 16--17: D cross-correlated with its own PSF.
    S_hat = F_D * D_hat * np.conj(PD_hat)
    S = np.real(np.fft.ifft2(S_hat))

    # Linear response kernels of S to N and R. Their squared kernels propagate
    # pixel-dependent Poisson variance exactly for the adopted linear statistic.
    K_N_hat = F_D * F_r * PR * np.conj(PD_hat) / denom
    K_R_hat = -F_D * F_n * PN * np.conj(PD_hat) / denom
    k_n = np.real(np.fft.ifft2(K_N_hat))
    k_r = np.real(np.fft.ifft2(K_R_hat))

    # Background (sky + residual-structure) variance.
    #
    # The original implementation wrote ONE number over the whole tile:
    #     v_bg = sigma_n**2 * sum(k_n**2) + sigma_r**2 * sum(k_r**2)
    # which is only valid for stationary noise.  In the M31 core it is wrong by
    # an order of magnitude in both directions (measured on 20260918: the score
    # plane's frame-wide robust std is 2.11 while its quiet blocks sit at 0.95),
    # so the 7.5 threshold does not mean the same thing in the core as in the
    # outskirts and compact point sources are scored against a variance nobody
    # measured.
    #
    # For spatially varying white noise the exact propagation is a CONVOLUTION
    # of the local variance map with the squared response kernel, not a product:
    #     v_bg(x) = sum_u k_n(u)^2 * sigma_n(x-u)^2 + sum_u k_r(u)^2 * sigma_r(x-u)^2
    # With constant maps this collapses to the old expression exactly
    # (conv(c, k^2) = c * sum(k^2)), so it is a strict generalisation and the
    # uniform-noise limit is bit-for-bit the previous behaviour.
    sigma_r_map, sigma_r_stats = blocked_sigma_map(r, cov, block=noise_block)
    sigma_n_map, sigma_n_stats = blocked_sigma_map(n, cov, block=noise_block)
    if local_noise_map:
        v_bg = _circular_convolve_variance(sigma_n_map ** 2, k_n) + _circular_convolve_variance(
            sigma_r_map ** 2, k_r
        )
        v_bg_mode = "local_map"
    else:
        v_bg_scalar = (sigma_n**2) * float(np.sum(k_n**2)) + (sigma_r**2) * float(np.sum(k_r**2))
        v_bg = np.full(shape, max(v_bg_scalar, np.finfo(np.float64).tiny), dtype=np.float64)
        v_bg_mode = "constant"
    v_bg = np.maximum(v_bg, np.finfo(np.float64).tiny)
    v_bg_finite = v_bg[np.isfinite(v_bg)]
    v_bg_p10 = float(np.percentile(v_bg_finite, 10.0)) if v_bg_finite.size else 0.0
    v_bg_p50 = float(np.percentile(v_bg_finite, 50.0)) if v_bg_finite.size else 0.0
    v_bg_p90 = float(np.percentile(v_bg_finite, 90.0)) if v_bg_finite.size else 0.0

    # Extra source Poisson variance in ADU^2. Sky/read noise is already in
    # sigma_n/sigma_r and therefore must not be counted a second time here.
    var_src_n = np.maximum(n, 0.0) / gain_new
    var_src_r = np.maximum(r, 0.0) / gain_ref
    v_src = _circular_convolve_variance(var_src_n, k_n) + _circular_convolve_variance(var_src_r, k_r)

    # Simple ZOGY registration-noise correction.  A small coordinate error
    # perturbs each image by delta_x*dI/dx + delta_y*dI/dy.  Because S is a
    # linear statistic, propagate those derivatives after the corresponding
    # score-response kernels.  The supplied RMS values are two-axis RMS values,
    # so divide by sqrt(2) to obtain the per-axis sigma.
    score_from_new = np.real(np.fft.ifft2(K_N_hat * N))
    score_from_ref = np.real(np.fft.ifft2(K_R_hat * R))
    gy_n, gx_n = np.gradient(score_from_new)
    gy_r, gx_r = np.gradient(score_from_ref)
    sig_n_axis = astrometric_rms_new_px / np.sqrt(2.0)
    sig_r_axis = astrometric_rms_ref_px / np.sqrt(2.0)
    v_ast = (
        (sig_n_axis ** 2) * (gx_n ** 2 + gy_n ** 2)
        + (sig_r_axis ** 2) * (gx_r ** 2 + gy_r ** 2)
    )
    v_ast[~np.isfinite(v_ast)] = 0.0
    v_ast[v_ast < 0] = 0.0

    # Flux-ratio (beta) uncertainty term V_fratio.  The reference frame enters
    # the score scaled by F_n = beta, so an uncertainty sigma_beta adds
    # (R * sigma_beta)^2 to the reference variance, propagated through the
    # reference response kernel k_r (cf. pmvreeswijk/ZOGY).
    v_fratio = np.zeros(shape, dtype=np.float64)
    if fratio_uncertainty > 0:
        v_fratio = _circular_convolve_variance((r * fratio_uncertainty) ** 2, k_r)

    v_total = np.maximum(v_bg + v_src + v_fratio + v_ast, np.finfo(np.float64).tiny)
    Scorr = S / np.sqrt(v_total)

    # Optimal PSF photometry of the score image (Eqs. 41-43): alpha = S / F_S
    # is the minimum-variance point-source flux in the NEW frame, alpha_std its
    # error (background + source + flux-ratio noise, not astrometric).
    F_S = 0.0
    alpha = np.zeros(shape, dtype=np.float64)
    alpha_std = np.zeros(shape, dtype=np.float64)
    F_S_raw = (F_n ** 2) * (F_r ** 2) * float(
        np.sum((np.abs(PN) ** 2 * np.abs(PR) ** 2) / np.maximum(denom2, tiny))
    ) / float(r.size)
    if np.isfinite(F_S_raw) and F_S_raw > 0:
        F_S = F_S_raw
        alpha = S / F_S
        alpha_std = np.sqrt(np.maximum(v_bg + v_src + v_fratio, 0.0)) / F_S

    for arr in (D, S, Scorr, alpha, alpha_std, v_bg, v_src, v_fratio, v_ast, v_total):
        arr[~cov] = 0.0
        arr[~np.isfinite(arr)] = 0.0

    notes = (
        f"canonical_zogy eq13-17,25-33,41-43 beta={beta:.8g} sigma_ref={sigma_r:.6g} "
        f"sigma_new={sigma_n:.6g} F_D={F_D:.8g} gain_ref={gain_ref:.6g} "
        f"gain_new={gain_new:.6g} ast_rms_ref={astrometric_rms_ref_px:.6g} "
        f"ast_rms_new={astrometric_rms_new_px:.6g} fratio_unc={fratio_uncertainty:.4g} "
        f"F_S={F_S:.8g} pd_sum={float(np.sum(PD_stamp)):.8g}"
    )
    return CanonicalZogyTileResult(
        D=D.astype(np.float32),
        PD_full=PD_full.astype(np.float32),
        PD_stamp=PD_stamp.astype(np.float32),
        S=S.astype(np.float32),
        Scorr=Scorr.astype(np.float32),
        variance_background=v_bg.astype(np.float32),
        variance_source=v_src.astype(np.float32),
        variance_astrometric=v_ast.astype(np.float32),
        variance_total=v_total.astype(np.float32),
        variance_fratio=v_fratio.astype(np.float32),
        PR=PR_stamp.astype(np.float32),
        PN=PN_stamp.astype(np.float32),
        F_D=float(F_D),
        sigma_ref=float(sigma_r),
        sigma_new=float(sigma_n),
        beta=float(beta),
        F_S=float(F_S),
        alpha=alpha.astype(np.float32),
        alpha_std=alpha_std.astype(np.float32),
        notes=notes,
        variance_background_mode=v_bg_mode,
        sigma_ref_map_p10=float(sigma_r_stats["map_p10"]),
        sigma_ref_map_p50=float(sigma_r_stats["map_p50"]),
        sigma_ref_map_p90=float(sigma_r_stats["map_p90"]),
        sigma_new_map_p10=float(sigma_n_stats["map_p10"]),
        sigma_new_map_p50=float(sigma_n_stats["map_p50"]),
        sigma_new_map_p90=float(sigma_n_stats["map_p90"]),
        v_bg_map_p10=v_bg_p10,
        v_bg_map_p50=v_bg_p50,
        v_bg_map_p90=v_bg_p90,
    )


def _finite_float_gpu(cp, a):
    x = cp.asarray(a, dtype=cp.float64)
    out = x.copy()
    good = cp.isfinite(out)
    fill = float(cp.nanmedian(out[good])) if bool(cp.any(good)) else 0.0
    out[~good] = fill
    return out


def _sigma_clip_std_gpu(cp, values) -> float:
    v = cp.asarray(values, dtype=cp.float64)
    v = v[cp.isfinite(v)]
    if v.size < 32:
        s = float(cp.nanstd(v)) if v.size else 1.0
        return s if np.isfinite(s) and s > 0 else 1.0
    for _ in range(4):
        med = float(cp.nanmedian(v))
        mad = float(cp.nanmedian(cp.abs(v - med)))
        sig = 1.4826 * mad
        if not np.isfinite(sig) or sig <= 0:
            sig = float(cp.nanstd(v))
        if not np.isfinite(sig) or sig <= 0:
            return 1.0
        keep = cp.abs(v - med) <= 3.5 * sig
        nkeep = int(cp.count_nonzero(keep))
        if nkeep < 32 or nkeep == v.size:
            break
        v = v[keep]
    s = float(cp.nanstd(v, ddof=1)) if v.size > 1 else float(cp.nanstd(v))
    return s if np.isfinite(s) and s > 0 else 1.0


def _normalize_psf_gpu(cp, psf):
    p = _finite_float_gpu(cp, psf)
    p[p < 0] = 0.0
    total = float(cp.sum(p))
    if not np.isfinite(total) or total <= 0:
        p[:] = 0.0
        p[p.shape[0] // 2, p.shape[1] // 2] = 1.0
    else:
        p /= total
    return p


def _psf_to_otf_gpu(cp, psf, shape: tuple[int, int]):
    p = _normalize_psf_gpu(cp, psf)
    h, w = shape
    ph, pw = p.shape
    if ph > h or pw > w:
        y0 = max(0, ph // 2 - h // 2)
        x0 = max(0, pw // 2 - w // 2)
        p = p[y0:y0 + min(ph, h), x0:x0 + min(pw, w)]
        p = _normalize_psf_gpu(cp, p)
        ph, pw = p.shape
    work = cp.zeros(shape, dtype=cp.float64)
    work[:ph, :pw] = p
    work = cp.roll(work, -(ph // 2), axis=0)
    work = cp.roll(work, -(pw // 2), axis=1)
    return cp.fft.fft2(work)


def _centred_stamp_gpu(cp, image_at_origin, size: int = 31):
    size = max(3, int(size) | 1)
    c = cp.fft.fftshift(cp.real(image_at_origin))
    h, w = c.shape
    r = size // 2
    cy, cx = h // 2, w // 2
    out = cp.zeros((size, size), dtype=cp.float64)
    y0, y1 = max(0, cy - r), min(h, cy + r + 1)
    x0, x1 = max(0, cx - r), min(w, cx + r + 1)
    dy0, dx0 = r - (cy - y0), r - (cx - x0)
    out[dy0:dy0 + (y1 - y0), dx0:dx0 + (x1 - x0)] = c[y0:y1, x0:x1]
    total = float(cp.sum(out))
    if np.isfinite(total) and abs(total) > 1e-12:
        out /= total
    return out


def _circ_convolve_gpu(cp, var_map, kernel_origin):
    v = cp.maximum(_finite_float_gpu(cp, var_map), 0.0)
    k2 = cp.real(kernel_origin) ** 2
    out = cp.real(cp.fft.ifft2(cp.fft.fft2(v) * cp.fft.fft2(k2)))
    out[~cp.isfinite(out)] = 0.0
    out[out < 0] = 0.0
    return out


def canonical_zogy_tile_gpu(
    ref: np.ndarray,
    new: np.ndarray,
    coverage: np.ndarray,
    psf_ref: np.ndarray,
    psf_new: np.ndarray,
    beta: float,
    *,
    gain_ref: float = 1.0,
    gain_new: float = 1.0,
    astrometric_rms_ref_px: float = 0.0,
    astrometric_rms_new_px: float = 0.0,
    fratio_uncertainty: float = 0.0,
    pd_stamp_size: int = 31,
    local_noise_map: bool = False,
    noise_block: int = 64,
) -> CanonicalZogyTileResult:
    """CuPy port of canonical ZOGY; numerically equivalent to the CPU path."""
    from .gpu import get_cupy

    cp = get_cupy("zogy")
    if cp is None:
        raise RuntimeError("CuPy is unavailable for ZOGY")
    r = _finite_float_gpu(cp, ref)
    n = _finite_float_gpu(cp, new)
    local_noise_map = _env_local_noise_map(local_noise_map)
    cov = cp.asarray(coverage, dtype=bool) & cp.isfinite(r) & cp.isfinite(n)
    if r.shape != n.shape or cov.shape != r.shape:
        raise ValueError("ref, new and coverage must have identical shapes")
    if int(cp.count_nonzero(cov)) < 128:
        raise ValueError("too few valid pixels for canonical ZOGY")
    beta = float(beta)
    if not np.isfinite(beta) or beta <= 0:
        raise ValueError(f"invalid beta={beta}")
    gain_ref = float(gain_ref) if np.isfinite(gain_ref) and gain_ref > 0 else 1.0
    gain_new = float(gain_new) if np.isfinite(gain_new) and gain_new > 0 else 1.0
    astrometric_rms_ref_px = float(astrometric_rms_ref_px) if np.isfinite(astrometric_rms_ref_px) and astrometric_rms_ref_px > 0 else 0.0
    astrometric_rms_new_px = float(astrometric_rms_new_px) if np.isfinite(astrometric_rms_new_px) and astrometric_rms_new_px > 0 else 0.0
    fratio_uncertainty = float(fratio_uncertainty) if np.isfinite(fratio_uncertainty) and fratio_uncertainty > 0 else 0.0

    r = r - float(cp.nanmedian(r[cov]))
    n = n - float(cp.nanmedian(n[cov]))
    r[~cov] = 0.0
    n[~cov] = 0.0
    sigma_r = max(float(_sigma_clip_std_gpu(cp, r[cov])), 1e-8)
    sigma_n = max(float(_sigma_clip_std_gpu(cp, n[cov])), 1e-8)
    PR_stamp = _normalize_psf_gpu(cp, psf_ref)
    PN_stamp = _normalize_psf_gpu(cp, psf_new)
    shape = r.shape
    PR = _psf_to_otf_gpu(cp, PR_stamp, shape)
    PN = _psf_to_otf_gpu(cp, PN_stamp, shape)
    R = cp.fft.fft2(r)
    N = cp.fft.fft2(n)
    F_r, F_n = 1.0, beta
    denom2 = (sigma_n ** 2) * (F_r ** 2) * cp.abs(PR) ** 2 + (sigma_r ** 2) * (F_n ** 2) * cp.abs(PN) ** 2
    max_den = float(cp.nanmax(denom2)) if denom2.size else 1.0
    tiny = max(max_den * 1e-24, float(cp.finfo(cp.float64).tiny))
    denom = cp.sqrt(cp.maximum(denom2, tiny))
    D_hat = (F_r * PR * N - F_n * PN * R) / denom
    D = cp.real(cp.fft.ifft2(D_hat))
    F_D = float((F_r * F_n) / cp.sqrt((sigma_n ** 2) * (F_r ** 2) + (sigma_r ** 2) * (F_n ** 2)))
    PD_hat = (F_r * F_n * PR * PN) / (F_D * denom)
    PD_full = cp.real(cp.fft.ifft2(PD_hat))
    PD_stamp = _centred_stamp_gpu(cp, PD_full, size=pd_stamp_size)
    S_hat = F_D * D_hat * cp.conj(PD_hat)
    S = cp.real(cp.fft.ifft2(S_hat))
    K_N_hat = F_D * F_r * PR * cp.conj(PD_hat) / denom
    K_R_hat = -F_D * F_n * PN * cp.conj(PD_hat) / denom
    k_n = cp.real(cp.fft.ifft2(K_N_hat))
    k_r = cp.real(cp.fft.ifft2(K_R_hat))
    # See the CPU path for the derivation.  The sigma maps are computed on the
    # host (same helper, same numbers) and uploaded, so the two backends cannot
    # drift apart; only the convolution runs on the device.
    #
    # The map is offset-invariant (it uses a clipped MAD around the median), so
    # it does not need the gamma removal the GPU path applies to r/n above.
    cov_host = (
        np.asarray(coverage, dtype=bool)
        & np.isfinite(np.asarray(ref, dtype=np.float64))
        & np.isfinite(np.asarray(new, dtype=np.float64))
    )
    sigma_r_map_host, sigma_r_stats = blocked_sigma_map(ref, cov_host, block=noise_block)
    sigma_n_map_host, sigma_n_stats = blocked_sigma_map(new, cov_host, block=noise_block)
    if local_noise_map:
        v_bg = _circ_convolve_gpu(
            cp, cp.asarray(sigma_n_map_host, dtype=cp.float64) ** 2, k_n
        ) + _circ_convolve_gpu(
            cp, cp.asarray(sigma_r_map_host, dtype=cp.float64) ** 2, k_r
        )
        v_bg_mode = "local_map"
    else:
        v_bg_scalar = max(
            (sigma_n ** 2) * float(cp.sum(k_n ** 2)) + (sigma_r ** 2) * float(cp.sum(k_r ** 2)),
            float(cp.finfo(cp.float64).tiny),
        )
        v_bg = cp.full(shape, v_bg_scalar, dtype=cp.float64)
        v_bg_mode = "constant"
    v_bg = cp.maximum(v_bg, float(cp.finfo(cp.float64).tiny))
    v_bg_host = cp.asnumpy(v_bg)
    v_bg_finite = v_bg_host[np.isfinite(v_bg_host)]
    v_bg_p10 = float(np.percentile(v_bg_finite, 10.0)) if v_bg_finite.size else 0.0
    v_bg_p50 = float(np.percentile(v_bg_finite, 50.0)) if v_bg_finite.size else 0.0
    v_bg_p90 = float(np.percentile(v_bg_finite, 90.0)) if v_bg_finite.size else 0.0
    var_src_n = cp.maximum(n, 0.0) / gain_new
    var_src_r = cp.maximum(r, 0.0) / gain_ref
    v_src = _circ_convolve_gpu(cp, var_src_n, k_n) + _circ_convolve_gpu(cp, var_src_r, k_r)
    score_from_new = cp.real(cp.fft.ifft2(K_N_hat * N))
    score_from_ref = cp.real(cp.fft.ifft2(K_R_hat * R))
    gy_n, gx_n = cp.gradient(score_from_new)
    gy_r, gx_r = cp.gradient(score_from_ref)
    sig_n_axis = astrometric_rms_new_px / np.sqrt(2.0)
    sig_r_axis = astrometric_rms_ref_px / np.sqrt(2.0)
    v_ast = (
        (sig_n_axis ** 2) * (gx_n ** 2 + gy_n ** 2)
        + (sig_r_axis ** 2) * (gx_r ** 2 + gy_r ** 2)
    )
    v_ast[~cp.isfinite(v_ast)] = 0.0
    v_ast[v_ast < 0] = 0.0
    v_fratio = cp.zeros(shape, dtype=cp.float64)
    if fratio_uncertainty > 0:
        v_fratio = _circ_convolve_gpu(cp, (r * fratio_uncertainty) ** 2, k_r)
    v_total = cp.maximum(v_bg + v_src + v_fratio + v_ast, float(cp.finfo(cp.float64).tiny))
    Scorr = S / cp.sqrt(v_total)
    F_S = 0.0
    alpha = cp.zeros(shape, dtype=cp.float64)
    alpha_std = cp.zeros(shape, dtype=cp.float64)
    F_S_raw = (F_n ** 2) * (F_r ** 2) * float(
        cp.sum((cp.abs(PN) ** 2 * cp.abs(PR) ** 2) / cp.maximum(denom2, tiny))
    ) / float(r.size)
    if np.isfinite(F_S_raw) and F_S_raw > 0:
        F_S = F_S_raw
        alpha = S / F_S
        alpha_std = cp.sqrt(cp.maximum(v_bg + v_src + v_fratio, 0.0)) / F_S
    for arr in (D, S, Scorr, alpha, alpha_std, v_bg, v_src, v_fratio, v_ast, v_total):
        arr[~cov] = 0.0
        arr[~cp.isfinite(arr)] = 0.0
    cp.cuda.Stream.null.synchronize()
    notes = (
        f"canonical_zogy eq13-17,25-33,41-43 backend=gpu beta={beta:.8g} sigma_ref={sigma_r:.6g} "
        f"sigma_new={sigma_n:.6g} F_D={F_D:.8g} gain_ref={gain_ref:.6g} "
        f"gain_new={gain_new:.6g} ast_rms_ref={astrometric_rms_ref_px:.6g} "
        f"ast_rms_new={astrometric_rms_new_px:.6g} fratio_unc={fratio_uncertainty:.4g} "
        f"F_S={F_S:.8g} pd_sum={float(cp.sum(PD_stamp)):.8g}"
    )
    return CanonicalZogyTileResult(
        D=cp.asnumpy(D).astype(np.float32),
        PD_full=cp.asnumpy(PD_full).astype(np.float32),
        PD_stamp=cp.asnumpy(PD_stamp).astype(np.float32),
        S=cp.asnumpy(S).astype(np.float32),
        Scorr=cp.asnumpy(Scorr).astype(np.float32),
        variance_background=cp.asnumpy(v_bg).astype(np.float32),
        variance_source=cp.asnumpy(v_src).astype(np.float32),
        variance_astrometric=cp.asnumpy(v_ast).astype(np.float32),
        variance_total=cp.asnumpy(v_total).astype(np.float32),
        variance_fratio=cp.asnumpy(v_fratio).astype(np.float32),
        PR=cp.asnumpy(PR_stamp).astype(np.float32),
        PN=cp.asnumpy(PN_stamp).astype(np.float32),
        F_D=float(F_D),
        sigma_ref=float(sigma_r),
        sigma_new=float(sigma_n),
        beta=float(beta),
        F_S=float(F_S),
        alpha=cp.asnumpy(alpha).astype(np.float32),
        alpha_std=cp.asnumpy(alpha_std).astype(np.float32),
        notes=notes,
        variance_background_mode=v_bg_mode,
        sigma_ref_map_p10=float(sigma_r_stats["map_p10"]),
        sigma_ref_map_p50=float(sigma_r_stats["map_p50"]),
        sigma_ref_map_p90=float(sigma_r_stats["map_p90"]),
        sigma_new_map_p10=float(sigma_n_stats["map_p10"]),
        sigma_new_map_p50=float(sigma_n_stats["map_p50"]),
        sigma_new_map_p90=float(sigma_n_stats["map_p90"]),
        v_bg_map_p10=v_bg_p10,
        v_bg_map_p50=v_bg_p50,
        v_bg_map_p90=v_bg_p90,
    )


def canonical_zogy_tile_auto(
    ref: np.ndarray,
    new: np.ndarray,
    coverage: np.ndarray,
    psf_ref: np.ndarray,
    psf_new: np.ndarray,
    beta: float,
    **kwargs,
) -> CanonicalZogyTileResult:
    """GPU-accelerated canonical ZOGY with automatic CPU fallback."""
    try:
        return canonical_zogy_tile_gpu(
            ref, new, coverage, psf_ref, psf_new, beta, **kwargs,
        )
    except Exception:
        return canonical_zogy_tile(
            ref, new, coverage, psf_ref, psf_new, beta, **kwargs,
        )


def fit_beta_gamma_zogy(
    ref: np.ndarray,
    new: np.ndarray,
    coverage: np.ndarray,
    psf_ref: np.ndarray,
    psf_new: np.ndarray,
    beta0: float,
    *,
    max_fractional_change: float = 0.35,
    border: int = 16,
    fit_size: int = 192,
) -> tuple[float, float, float, str]:
    """Fit local beta and gamma using the paper's proper-difference L1 step.

    The public reference implementation minimizes the L1 norm of the proper
    difference while varying the relative zero point (and optionally shift).
    Here the geometric shift has already been solved by the alignment stage, so
    beta and the additive pedestal gamma are fitted.  A deterministic two-pass
    grid is used instead of a long generic optimizer so 40 HMT patches remain
    practical on Windows.
    """
    r0 = _finite_float(ref)
    n0 = _finite_float(new)
    cov0 = np.asarray(coverage, dtype=bool) & np.isfinite(r0) & np.isfinite(n0)
    if r0.shape != n0.shape or cov0.shape != r0.shape or np.count_nonzero(cov0) < 512:
        return float(beta0), 0.0, float("nan"), "beta_fit=skipped_too_few_pixels"
    beta0 = float(beta0)
    if not np.isfinite(beta0) or beta0 <= 0:
        beta0 = 1.0

    # Use a central calibration crop. The equation is unchanged; this only
    # avoids evaluating dozens of full 384x384 inverse FFTs per patch.
    h, w = r0.shape
    fs = max(96, min(int(fit_size), h, w))
    y0 = max(0, (h - fs) // 2); x0 = max(0, (w - fs) // 2)
    r = r0[y0:y0+fs, x0:x0+fs].copy()
    n = n0[y0:y0+fs, x0:x0+fs].copy()
    cov = cov0[y0:y0+fs, x0:x0+fs].copy()
    if np.count_nonzero(cov) < 512:
        r, n, cov = r0.copy(), n0.copy(), cov0.copy()

    r[~cov] = 0.0; n[~cov] = 0.0
    sigma_r = max(_sigma_clip_std(r[cov]), 1e-8)
    sigma_n = max(_sigma_clip_std(n[cov]), 1e-8)
    PR = psf_to_otf(psf_ref, r.shape)
    PN = psf_to_otf(psf_new, n.shape)
    R = np.fft.fft2(r); N = np.fft.fft2(n)
    A = PR * N
    B = PN * R
    C = sigma_n**2 * np.abs(PR)**2
    E = sigma_r**2 * np.abs(PN)**2

    fit_mask = cov.copy()
    b = max(0, min(int(border), min(r.shape) // 4))
    if b:
        fit_mask[:b, :] = False; fit_mask[-b:, :] = False
        fit_mask[:, :b] = False; fit_mask[:, -b:] = False
    if np.count_nonzero(fit_mask) < 512:
        fit_mask = cov

    def evaluate(beta: float) -> tuple[float, float]:
        beta = float(beta)
        denom2 = C + beta**2 * E
        tiny = max(float(np.max(denom2)) * 1e-24, np.finfo(np.float64).tiny)
        d = np.real(np.fft.ifft2((A - beta * B) / np.sqrt(np.maximum(denom2, tiny))))
        vals = d[fit_mask]
        gamma_d = float(np.median(vals))
        return float(np.mean(np.abs(vals - gamma_d))), gamma_d

    frac = float(np.clip(max_fractional_change, 0.05, 0.8))
    lo = max(0.1, beta0 * (1.0 - frac))
    hi = min(10.0, beta0 * (1.0 + frac))
    initial_cost, initial_gamma_d = evaluate(beta0)

    coarse = np.linspace(lo, hi, 7)
    coarse_cost = np.asarray([evaluate(float(x))[0] for x in coarse])
    k = int(np.argmin(coarse_cost))
    left = coarse[max(0, k-1)]; right = coarse[min(len(coarse)-1, k+1)]
    fine = np.linspace(left, right, 7)
    fine_eval = [evaluate(float(x)) for x in fine]
    costs = np.asarray([x[0] for x in fine_eval])
    k2 = int(np.argmin(costs))
    beta_fit = float(fine[k2])
    fitted_cost, fitted_gamma_d = fine_eval[k2]

    denom0 = np.sqrt(sigma_n**2 + sigma_r**2 * beta_fit**2)
    gamma_adu = float(fitted_gamma_d * denom0)
    improvement = (initial_cost - fitted_cost) / max(initial_cost, 1e-12)
    if improvement < 1e-4:
        gamma0 = float(initial_gamma_d * np.sqrt(sigma_n**2 + sigma_r**2 * beta0**2))
        return beta0, gamma0, initial_cost, (
            f"beta_fit=no_material_improvement beta0={beta0:.8g} beta={beta_fit:.8g} "
            f"cost0={initial_cost:.6g} cost={fitted_cost:.6g}"
        )
    return beta_fit, gamma_adu, initial_cost, (
        f"beta_fit=ok beta0={beta0:.8g} beta={beta_fit:.8g} gamma={gamma_adu:.6g} "
        f"cost0={initial_cost:.6g} cost={fitted_cost:.6g} improve={improvement:.5g}"
    )
