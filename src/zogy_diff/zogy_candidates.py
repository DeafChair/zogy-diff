from __future__ import annotations

"""MHP-native candidate extraction from scientific ZOGY arrays.

This detector operates directly on calibrated, registered floating-point
Scorr/DIFF/NEW/REF arrays.  It does not depend on SCANN's rendered A/B/C
contract and it intentionally does not perform AI scoring.

Evidence, not verdicts (2026-09-23)
-----------------------------------
The detector used to carry 23 numeric veto gates spread over six mutually
exclusive decision paths (``new_support`` / ``difference_confirmed`` /
``crowded_core_rescue`` / ``mask_rescue`` plus morphology and dipole screens).
Every one of them was added to close a specific false positive, and each fix
that followed added another rescue corridor with four or five numbers of its
own -- ``core_rescue_*`` exists because the main gate over-rejected in the
crowded M31 core, ``mask_rescue_*`` because a line-artifact bridge swallowed a
17.9-sigma real source (TNS 2026aabo), ``difference_confirmed_*`` because NEW
flux support kept failing on genuinely visible sources.

The result was a machine that decided *for* the observer, and the observer's
actual constraint is the opposite: review capacity was never the scarce
resource, recall is.  SCANN runs 220,000 candidates a night and that is fine,
because a long list you can sort is not a problem -- a short list that silently
dropped the real source is.

So the numbers stay, the decisions go:

* ``threshold`` is the **one** recall gate.  It decides what is looked at.
* The data-quality mask (saturation / impulse / boundary / prealign) is not a
  threshold but a statement about the detector, so it stays hard.
* Every other number is still computed, still exported as a column, and is
  summarised per row in ``veto_reasons``.  It no longer removes the row.

Nothing is deleted.  ``veto_policy="legacy"`` restores the historical
hard-reject behaviour verbatim, which is what makes the change A/B-testable and
rollbackable with a single string.
"""

from dataclasses import dataclass, asdict, replace
from typing import Any, Mapping

import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter
from scipy.special import ndtr as _NORMAL_CDF

from .candidates import Candidate
from .preprocess import robust_std

#: ``max(|Z_1| .. |Z_n|)`` moments, keyed by n.  See :func:`_extreme_moments`.
_EXTREME_CACHE: dict[int, tuple[float, float]] = {}


def _trapezoid(y: np.ndarray, x: np.ndarray) -> float:
    fn = getattr(np, "trapezoid", None) or np.trapz  # NumPy 2 renamed trapz
    return float(fn(y, x))


@dataclass(frozen=True)
class ZogyCandidateConfig:
    edge_margin_px: int = 16
    min_distance_px: int = 6
    aperture_radius_px: float = 3.0
    annulus_inner_px: float = 5.0
    annulus_outer_px: float = 9.0
    support_aperture_radius_px: float = 6.0
    support_annulus_inner_px: float = 8.0
    support_annulus_outer_px: float = 12.0
    new_aperture_snr_min: float = 3.0
    delta_aperture_snr_min: float = 4.0
    diff_aperture_snr_min: float = 4.0
    delta_peak_snr_min: float = 2.5
    diff_confirmed_snr_min: float = 10.0
    core_rescue_score_snr_min: float = 10.0
    core_rescue_delta_snr_min: float = 6.0
    core_rescue_diff_snr_min: float = 6.0
    core_rescue_delta_peak_snr_min: float = 3.5
    diff_confirmed_dipole_ratio_max: float = 0.80
    core_rescue_dipole_ratio_max: float = 0.80
    min_positive_core_pixels: int = 3
    max_positive_core_pixels: int = 45
    max_core_concentration: float = 0.82
    max_ellipticity: float = 0.65
    min_fwhm_px: float = 1.0
    max_fwhm_px: float = 8.0
    dipole_search_radius_px: float = 9.0
    dipole_core_exclusion_px: float = 1.5
    dipole_negative_ratio_max: float = 0.65
    artifact_dilate_px: int = 2
    artifact_diff_confirmed_radius_px: int = 1
    mask_rescue_enable: bool = True
    mask_rescue_score_snr_min: float = 10.0
    mask_rescue_delta_snr_min: float = 6.0
    mask_rescue_diff_snr_min: float = 6.0
    mask_rescue_delta_peak_snr_min: float = 3.5
    mask_rescue_dipole_ratio_max: float = 0.80
    mask_rescue_require_line_only: bool = True

    #: Which independent planes may propose a candidate, comma separated.
    #: ``"score,diff"`` (default) is a UNION: a local maximum of either plane
    #: above ``threshold`` is proposed.  This is the single recall gate of the
    #: pipeline, and it is one RULE rather than one number applied to one map.
    #:
    #: Only DETECTION planes may propose.  SCORE is the ZOGY matched filter and
    #: ``diff`` is a proper-image difference; both have a noise model that makes
    #: a sigma floor mean something.  ``delta`` (NEW minus the photometrically
    #: matched REF) is a *photometric* difference with no PSF matching, so in a
    #: crowded field it carries the whole PSF-mismatch residual surface and its
    #: evidence column ``new_delta_aperture_snr`` is the right place for it.
    #: Measured on 20260922, per pair: score 117, diff 451, delta 2400 proposals
    #: out of a union of 2755 -- 87% of the list came from the one plane that is
    #: not a detector.  Adding it to the proposal layer costs review effort and
    #: buys no recall that ``diff`` does not already deliver.
    #:
    #: Narrow this (e.g. ``"score"``) only to reproduce the historical
    #: single-plane behaviour for an A/B; the 20260922 transient was proposed by
    #: 1 of the 22 pairs that covered it when only SCORE was consulted, while its
    #: proper-DIFF aperture reached 10.2 sigma.
    proposal_planes: str = "score,diff"

    #: What the numeric gates above are allowed to do.
    #:
    #: ``"floor"`` (default) -- they are *measurements*.  Each one is computed,
    #: exported as a ``gate_*`` column and named in ``veto_reasons`` when it
    #: fails, but the row is still delivered.  The only things that can remove a
    #: proposal are ``threshold`` (the recall floor) and the data-quality mask.
    #:
    #: ``"legacy"`` -- the historical behaviour, byte for byte: the same numbers
    #: hard-reject through the same six decision paths.  Kept so the pipeline can
    #: be A/B tested and rolled back without touching code again.
    veto_policy: str = "floor"

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any] | None) -> "ZogyCandidateConfig":
        values = values or {}
        aliases = {
            "veto_policy": ("mhp_zogy_veto_policy",),
            "proposal_planes": ("mhp_zogy_proposal_planes",),
            "edge_margin_px": ("mhp_zogy_edge_margin_px",),
            "min_distance_px": ("mhp_zogy_min_distance_px",),
            "support_aperture_radius_px": ("mhp_zogy_support_aperture_radius_px",),
            "support_annulus_inner_px": ("mhp_zogy_support_annulus_inner_px",),
            "support_annulus_outer_px": ("mhp_zogy_support_annulus_outer_px",),
            "new_aperture_snr_min": ("mhp_zogy_new_aperture_snr_min",),
            "delta_aperture_snr_min": ("mhp_zogy_delta_aperture_snr_min",),
            "diff_aperture_snr_min": ("mhp_zogy_diff_aperture_snr_min",),
            "delta_peak_snr_min": ("mhp_zogy_delta_peak_snr_min",),
            "diff_confirmed_snr_min": ("mhp_zogy_diff_confirmed_snr_min",),
            "diff_confirmed_dipole_ratio_max": ("mhp_zogy_diff_confirmed_dipole_ratio_max",),
            "core_rescue_score_snr_min": ("mhp_zogy_core_rescue_score_snr_min",),
            "core_rescue_delta_snr_min": ("mhp_zogy_core_rescue_delta_snr_min",),
            "core_rescue_diff_snr_min": ("mhp_zogy_core_rescue_diff_snr_min",),
            "core_rescue_delta_peak_snr_min": ("mhp_zogy_core_rescue_delta_peak_snr_min",),
            "core_rescue_dipole_ratio_max": ("mhp_zogy_core_rescue_dipole_ratio_max",),
            "max_ellipticity": ("mhp_zogy_max_ellipticity",),
            "dipole_negative_ratio_max": ("mhp_zogy_dipole_ratio_max",),
            "artifact_diff_confirmed_radius_px": ("mhp_zogy_artifact_diff_confirmed_radius_px",),
            "mask_rescue_enable": ("mhp_zogy_mask_rescue_enable",),
            "mask_rescue_score_snr_min": ("mhp_zogy_mask_rescue_score_snr_min",),
            "mask_rescue_delta_snr_min": ("mhp_zogy_mask_rescue_delta_snr_min",),
            "mask_rescue_diff_snr_min": ("mhp_zogy_mask_rescue_diff_snr_min",),
            "mask_rescue_delta_peak_snr_min": ("mhp_zogy_mask_rescue_delta_peak_snr_min",),
            "mask_rescue_dipole_ratio_max": ("mhp_zogy_mask_rescue_dipole_ratio_max",),
            "mask_rescue_require_line_only": ("mhp_zogy_mask_rescue_require_line_only",),
        }
        kwargs: dict[str, Any] = {}
        defaults = asdict(cls())
        for field_name, keys in aliases.items():
            # Accept the plain field name as well as the environment-style alias.
            # Without this, ``ZogyCandidateConfig.from_mapping({"veto_policy": ...})``
            # silently kept the default, which is how a rollback switch that looks
            # wired can be inert.
            for key in (field_name, *keys):
                if key not in values or values[key] in {None, ""}:
                    continue
                current = defaults[field_name]
                try:
                    if isinstance(current, bool):
                        kwargs[field_name] = str(values[key]).strip().lower() in {"1", "true", "yes", "on"}
                    elif isinstance(current, str):
                        kwargs[field_name] = str(values[key]).strip()
                    elif isinstance(current, int):
                        kwargs[field_name] = int(round(float(values[key])))
                    else:
                        kwargs[field_name] = float(values[key])
                except (TypeError, ValueError):
                    pass
                break
        return cls(**kwargs)


def _aperture_stats(
    image: np.ndarray,
    y: int,
    x: int,
    cfg: ZogyCandidateConfig,
) -> dict[str, float | int | np.ndarray]:
    radius = int(np.ceil(cfg.annulus_outer_px))
    y0, y1 = y - radius, y + radius + 1
    x0, x1 = x - radius, x + radius + 1
    cut = np.asarray(image[y0:y1, x0:x1], dtype=np.float64)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    rr = np.hypot(yy - float(y), xx - float(x))
    core_mask = rr <= cfg.aperture_radius_px
    annulus_mask = (rr >= cfg.annulus_inner_px) & (rr <= cfg.annulus_outer_px)
    finite_ring = annulus_mask & np.isfinite(cut)
    ring = cut[finite_ring]
    background = float(np.nanmedian(ring)) if ring.size else 0.0
    sigma = float(robust_std(ring)) if ring.size else 0.0
    if not np.isfinite(sigma) or sigma <= 1.0e-12:
        sigma = float(np.nanstd(ring)) if ring.size else 0.0
    sigma = max(sigma, 1.0e-12)
    core = cut[core_mask & np.isfinite(cut)] - background
    n_core = max(int(core.size), 1)
    aperture_flux = float(np.nansum(core))
    aperture_snr = aperture_flux / (sigma * np.sqrt(float(n_core)))
    peak = float(np.nanmax(core)) if core.size else float("-inf")
    peak_snr = peak / sigma
    return {
        "cut": cut,
        "rr": rr,
        "core_mask": core_mask,
        "annulus_mask": annulus_mask,
        "background": background,
        "sigma": sigma,
        "aperture_flux": aperture_flux,
        "aperture_snr": float(aperture_snr),
        "peak": peak,
        "peak_snr": float(peak_snr),
        "n_core": n_core,
    }


def _shape_metrics(stats: dict[str, float | int | np.ndarray], cfg: ZogyCandidateConfig) -> dict[str, float | int | bool]:
    cut = np.asarray(stats["cut"], dtype=np.float64)
    rr = np.asarray(stats["rr"], dtype=np.float64)
    background = float(stats["background"])
    sigma = float(stats["sigma"])
    signal = np.maximum(cut - background, 0.0)
    shape_mask = (rr <= cfg.aperture_radius_px + 1.0) & np.isfinite(signal)
    weights = np.where(shape_mask, signal, 0.0)
    peak = float(np.nanmax(weights)) if np.any(shape_mask) else 0.0
    floor = max(2.0 * sigma, 0.08 * peak, 1.0e-12)
    positive_core_pixels = int(np.count_nonzero((rr <= cfg.aperture_radius_px) & (weights >= floor)))
    total = float(np.sum(weights))
    centre_flux = float(np.sum(weights[rr <= 1.0]))
    concentration = centre_flux / max(total, 1.0e-12)

    if total <= 0:
        return {
            "positive_core_pixels": positive_core_pixels,
            "concentration": concentration,
            "fwhm_px": 0.0,
            "ellipticity": 1.0,
            "point_source": False,
        }
    yy, xx = np.indices(weights.shape, dtype=np.float64)
    cx = float(np.sum(xx * weights) / total)
    cy = float(np.sum(yy * weights) / total)
    dx = xx - cx
    dy = yy - cy
    cxx = float(np.sum(weights * dx * dx) / total)
    cyy = float(np.sum(weights * dy * dy) / total)
    cxy = float(np.sum(weights * dx * dy) / total)
    eig = np.linalg.eigvalsh(np.asarray([[cyy, cxy], [cxy, cxx]], dtype=np.float64))
    minor = max(float(eig[0]), 1.0e-6)
    major = max(float(eig[-1]), minor)
    ellipticity = 1.0 - np.sqrt(minor / major)
    sigma_px = np.sqrt(0.5 * (major + minor))
    fwhm_px = 2.354820045 * sigma_px
    point_source = bool(
        cfg.min_positive_core_pixels <= positive_core_pixels <= cfg.max_positive_core_pixels
        and concentration <= cfg.max_core_concentration
        and ellipticity <= cfg.max_ellipticity
        and cfg.min_fwhm_px <= fwhm_px <= cfg.max_fwhm_px
    )
    return {
        "positive_core_pixels": positive_core_pixels,
        "concentration": float(concentration),
        "fwhm_px": float(fwhm_px),
        "ellipticity": float(ellipticity),
        "point_source": point_source,
    }


def _extreme_moments(n: int) -> tuple[float, float]:
    """Mean and standard deviation of ``max(|Z_1| .. |Z_n|)``, Z iid N(0, 1).

    Exact, by quadrature on ``P(max <= t) = (2*Phi(t) - 1) ** n``::

        E[X]   = int_0^inf (1 - F(t)) dt
        E[X^2] = int_0^inf 2 t (1 - F(t)) dt

    This is what makes a negative-lobe test *mean* something.  The previous
    statistic divided the most negative annulus pixel by the positive core
    peak with no noise normalisation at all, so for a broad PSF the annulus
    extreme always won: a perfect injected source with a 3.2 sigma core peak
    passed only 34.8% of the time (probe_dipole_gate_mc.py).
    """
    n = max(2, int(n))
    cached = _EXTREME_CACHE.get(n)
    if cached is not None:
        return cached
    t = np.linspace(0.0, 12.0, 6001)
    survival = 1.0 - np.power(np.clip(2.0 * _NORMAL_CDF(t) - 1.0, 0.0, 1.0), float(n))
    mean = _trapezoid(survival, t)
    second = _trapezoid(2.0 * t * survival, t)
    sd = float(np.sqrt(max(second - mean * mean, 1.0e-12)))
    _EXTREME_CACHE[n] = (mean, sd)
    return mean, sd


def _dipole_vector(stats: dict[str, float | int | np.ndarray], cfg: ZogyCandidateConfig) -> dict[str, float | bool]:
    """Opposite-lobe evidence as a measured VECTOR, not a verdict.

    Returns (all exported as columns, none of them able to remove a row):

    ``negative_peak_sigma``   most negative search-region pixel, in local noise
    ``negative_excess_sigma`` the same number minus the extreme value expected
                              from that many noise pixels, in units of its own
                              spread -- i.e. "is this lobe more than noise?"
    ``separation_px``         distance from the positive core centroid to the
                              negative-lobe centroid.  A real subtraction dipole
                              has its lobes 1-2 px apart; the 20260922 target's
                              "negative lobe" sat 7.2 px away, which is one dark
                              noise pixel and not a lobe at all.
    ``angle_deg``             that separation's direction, so the same angle
                              recurring across nights names a system residual
    ``flux_ratio``            |integrated negative| / integrated positive over a
                              single common region -- flux against flux, unlike
                              the old single-pixel-against-peak ratio
    """
    cut = np.asarray(stats["cut"], dtype=np.float64)
    rr = np.asarray(stats["rr"], dtype=np.float64)
    background = float(stats["background"])
    residual = cut - background

    core = rr <= cfg.aperture_radius_px
    search = rr <= cfg.dipole_search_radius_px
    ring = (rr >= cfg.dipole_core_exclusion_px) & (rr <= cfg.dipole_search_radius_px)
    finite = np.isfinite(residual)

    ring_values = residual[ring & finite]
    sigma = float(robust_std(ring_values)) if ring_values.size else 0.0
    if not np.isfinite(sigma) or sigma <= 1.0e-12:
        sigma = float(np.nanstd(ring_values)) if ring_values.size else 1.0e-12
    sigma = max(sigma, 1.0e-12)

    positive_region = core & finite
    positive_peak = float(np.max(residual[positive_region])) if np.any(positive_region) else 0.0

    # The negative extreme is taken over the SAME annulus the historical gate
    # used, so ``legacy_ratio`` stays a byte-for-byte A/B baseline.
    ring_values_only = residual[ring & finite]
    negative_peak = abs(float(np.min(ring_values_only))) if ring_values_only.size else 0.0
    negative_peak_sigma = negative_peak / sigma

    n_search = max(2, int(np.count_nonzero(ring & finite)))
    expected, spread = _extreme_moments(n_search)
    negative_excess_sigma = (negative_peak_sigma - expected) / max(spread, 1.0e-12)

    # Flux ratio uses one common region for both signs: flux against flux.
    search_values = residual[search & finite]
    positive_flux = float(np.sum(np.clip(search_values, 0.0, None))) if search_values.size else 0.0
    negative_flux = float(-np.sum(np.clip(search_values, None, 0.0))) if search_values.size else 0.0
    flux_ratio = negative_flux / max(positive_flux, 1.0e-12)
    legacy_ratio = negative_peak / max(positive_peak, 1.0e-12)

    yy, xx = np.indices(residual.shape, dtype=np.float64)
    separation = 0.0
    angle = 0.0
    # Peak-to-peak: "the darkest pixel is N px away at angle A".  The centroid of
    # the negative cluster is less discriminating -- for a broad PSF it lands
    # partway between the two lobes -- and the whole point of this column is to
    # let a human tell one dark noise pixel 7 px away from a real lobe 2 px away
    # in one glance.
    core_region = core & finite
    search_region = search & finite
    if np.any(core_region) and np.any(search_region):
        peak_index = int(np.argmax(np.where(core_region, residual, -np.inf)))
        trough_index = int(np.argmin(np.where(search_region, residual, np.inf)))
        py, px = np.unravel_index(peak_index, residual.shape)
        ty, tx = np.unravel_index(trough_index, residual.shape)
        dy, dx = float(ty - py), float(tx - px)
        separation = float(np.hypot(dy, dx))
        angle = float(np.degrees(np.arctan2(dy, dx)))
    return {
        "positive_peak": positive_peak,
        "negative_peak": negative_peak,
        "negative_peak_sigma": float(negative_peak_sigma),
        "negative_excess_sigma": float(negative_excess_sigma),
        "negative_lobe_pixels": int(np.count_nonzero((residual < -2.0 * sigma) & ring & finite)),
        "separation_px": float(separation),
        "angle_deg": float(angle),
        "flux_ratio": float(flux_ratio),
        #: Historical single-pixel-against-peak ratio.  Kept ONLY so
        #: ``veto_policy="legacy"`` can reproduce the old decision exactly for
        #: A/B; the probe was that this number is not a statistic (it compares a
        #: 244-pixel extreme with a 29-pixel extreme), so nothing keys off it.
        "legacy_ratio": float(legacy_ratio),
        "ring_sigma": float(sigma),
        "ring_pixels": int(n_search),
    }


def _local_sigma_map(image: np.ndarray, valid: np.ndarray, block: int = 32) -> np.ndarray:
    """Block-wise robust noise map, upsampled to full resolution.

    Needed because the DIFF / NEW-REF / NEW planes are in FLUX units while
    SCORE is already in sigma.  A common proposal floor over several planes can
    only exist if every plane is first expressed in its own noise.  A global
    sigma would be wrong for the same reason the old detector was wrong: M31's
    core is not the same noise environment as its outskirts.

    The block loop that used to sit here called ``robust_std`` once per block:
    8,064 calls per pair on a 2050x2027 plane at ``block=32``, each doing two
    ``nanmedian`` passes over its own tile, which cProfile put at the top of the
    pair's self-time table.  ``robust_std`` is a plain MAD estimator with no
    sigma clipping, so the same number comes out of one ``nanmedian`` pair over a
    reshaped block axis.  Equivalence is asserted block for block against the
    loop in ``tests/test_local_sigma_map.py``.
    """
    image = np.asarray(image, dtype=np.float32)
    mask = np.asarray(valid, dtype=bool) & np.isfinite(image)
    h, w = image.shape
    ny = (h + block - 1) // block
    nx = (w + block - 1) // block
    min_count = max(16, block)

    padded = np.full((ny * block, nx * block), np.nan, dtype=np.float32)
    padded[:h, :w] = image
    pmask = np.zeros((ny * block, nx * block), dtype=bool)
    pmask[:h, :w] = mask

    shape4 = (ny, block, nx, block)
    blocks = padded.reshape(shape4).transpose(0, 2, 1, 3).reshape(ny, nx, block * block)
    bmask = pmask.reshape(shape4).transpose(0, 2, 1, 3).reshape(ny, nx, block * block)
    counts = bmask.sum(axis=2)
    good = counts >= min_count
    filled = np.where(bmask, blocks, np.nan)
    with np.errstate(invalid="ignore"):
        med = np.nanmedian(filled, axis=2)
        # float32 - float64 upcasts, exactly as ``x - float(nanmedian(x))`` did.
        mad = np.nanmedian(np.abs(filled - med[:, :, None]), axis=2)
    # ``robust_std`` works in float64 from here on: it does
    # ``float(1.4826 * float(nanmedian(...)) + 1e-6)`` while ``mad`` above is a
    # float32 array, so the cast is what keeps this equal to the loop rather than
    # merely close (float32 arithmetic drifts in the 7th digit).
    sigma = 1.4826 * mad.astype(np.float64) + 1e-6
    # ``robust_std`` falls back to the plain population std when the MAD is
    # degenerate, and to 1.0 when even that is unusable.
    degenerate = good & (~np.isfinite(mad) | (mad <= 0.0))
    if np.any(degenerate):
        with np.errstate(invalid="ignore"):
            spread = np.nanstd(filled, axis=2)
        spread = np.where(
            np.isfinite(spread) & (spread > 0.0), spread, 1.0
        ).astype(np.float64)
        sigma = np.where(degenerate, spread, sigma)
    coarse = np.where(good & np.isfinite(sigma) & (sigma > 1.0e-12), sigma, np.nan)
    finite = coarse[np.isfinite(coarse)]
    if finite.size == 0:
        return np.ones_like(image, dtype=np.float32)
    fallback = float(np.median(finite))
    coarse = np.where(np.isfinite(coarse), coarse, fallback)
    # Bilinear upsample of the block centres.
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


def _aperture_response_plane(
    plane: np.ndarray,
    valid: np.ndarray,
    radius_px: float,
    highpass_sigma: float = 3.0,
    block: int = 32,
) -> np.ndarray:
    """Matched-filter response of a FLUX plane, in sigma.

    The proposal statistic used to be a per-pixel local maximum.  That is the
    right statistic only when the source is narrower than a pixel, and it is why
    the 20260922 transient was invisible in this plane even at 9.7 sigma of
    matched-filter significance:

        proper-DIFF aperture S/N (r = 3 px) ....... 9.70 sigma
        proper-DIFF single-pixel peak ............. 3.87 sigma
        peak / local noise ........................ 3.35 sigma

    The source has FWHM 4.19 px, so its flux is spread over ~29 pixels and its
    per-pixel peak can never reach a 5-sigma per-pixel floor.  No choice of
    high-pass scale or plane union fixes that, because the statistic itself is
    wrong for an extended PSF.

    The fix is to ask the question the matched filter asks: how much flux is in
    an aperture, against the noise of that flux.  A box filter gives the aperture
    sum in O(N) via a separable convolution, and dividing by
    ``sigma_local * sqrt(n_pixels)`` turns it into sigma of that sum -- the same
    quantity ``_aperture_stats`` reports for a candidate, so the proposal floor
    and the evidence column finally mean the same thing.
    """
    from scipy.ndimage import gaussian_filter, uniform_filter

    working = np.where(valid, plane, 0.0).astype(np.float32)
    if highpass_sigma > 0:
        working = (working - gaussian_filter(working, sigma=float(highpass_sigma), mode="nearest")).astype(np.float32)
    size = max(3, int(2 * round(float(radius_px)) + 1))
    n_pixels = float(size * size)
    flux = uniform_filter(working, size=size, mode="nearest") * n_pixels
    coverage = uniform_filter(valid.astype(np.float32), size=size, mode="nearest")
    n_eff = np.maximum(coverage * n_pixels, 1.0)
    sigma_map = _local_sigma_map(working, valid, block=block)
    return (flux / (sigma_map * np.sqrt(n_eff))).astype(np.float32)


def _dipole_metrics(
    stats: dict[str, float | int | np.ndarray], cfg: ZogyCandidateConfig
) -> dict[str, float | bool]:
    """Deprecated shim: the opposite-lobe vector plus the two legacy keys.

    Callers written against the old boolean API keep working and keep reading
    the *same numbers they always read* (``dipole_ratio`` is ``legacy_ratio``,
    the single-pixel-against-peak ratio).  New code should read
    ``negative_excess_sigma`` / ``separation_px`` / ``flux_ratio`` from
    :func:`_dipole_vector`, which are the quantities that actually mean
    something.  Nothing in the detector keys off either legacy key.
    """
    vector = _dipole_vector(stats, cfg)
    legacy = dict(vector)
    legacy["dipole_ratio"] = float(vector["legacy_ratio"])
    legacy["dipole_like"] = bool(
        float(vector["positive_peak"]) > 0
        and float(vector["legacy_ratio"]) >= cfg.dipole_negative_ratio_max
    )
    return legacy


def _evidence_sigma(score_snr: float, delta_snr: float, diff_snr: float) -> float:
    """Total independent evidence for one proposal, in units of sigma.

    The SCORE peak, the NEW-minus-REF forced aperture and the proper-difference
    forced aperture are three independent measurements of the same claim, so
    their significances add.  This is the rank key, and it deliberately contains
    no fitted weight: a ranking that cannot be explained to a human in one
    sentence is another threshold wearing a disguise.  A weight, once added,
    would be tuned, and then it would be a gate again.
    """
    return float(score_snr) + float(delta_snr) + float(diff_snr)


def _ridge_angle(suspicion: np.ndarray, y: int, x: int, radius: int = 10) -> float:
    """Orientation of the suspicion ridge near ``(y, x)``, in degrees [0, 180).

    ``NaN`` when fewer than six ridge pixels lie in the window, i.e. there is no
    ridge to be aligned with.  This is the number that replaces the boolean
    ``artifact_hit``: a candidate 0.4 px from a ridge running at the same angle
    as its own elongation is a different object from one 20 px from anything,
    and only the pair (distance, angle) says which.
    """
    h, w = suspicion.shape
    y0, y1 = max(0, y - radius), min(h, y + radius + 1)
    x0, x1 = max(0, x - radius), min(w, x + radius + 1)
    window = np.asarray(suspicion[y0:y1, x0:x1], dtype=bool)
    if int(np.count_nonzero(window)) < 6:
        return float("nan")
    yy, xx = np.nonzero(window)
    dy = yy.astype(np.float64) - float(yy.mean())
    dx = xx.astype(np.float64) - float(xx.mean())
    cyy = float(np.mean(dy * dy))
    cxx = float(np.mean(dx * dx))
    cxy = float(np.mean(dx * dy))
    try:
        _, vectors = np.linalg.eigh(np.asarray([[cyy, cxy], [cxy, cxx]], dtype=np.float64))
    except np.linalg.LinAlgError:
        return float("nan")
    vy, vx = float(vectors[0, -1]), float(vectors[1, -1])
    if not (np.isfinite(vy) and np.isfinite(vx)) or (vy == 0.0 and vx == 0.0):
        return float("nan")
    return float(np.degrees(np.arctan2(vy, vx)) % 180.0)


def extract_zogy_candidates(
    *,
    score: np.ndarray,
    diff: np.ndarray,
    ref: np.ndarray,
    new: np.ndarray,
    mask: np.ndarray,
    line_mask: np.ndarray | None = None,
    threshold: float = 8.0,
    max_candidates: int = 0,
    photometric_scale: float = 1.0,
    photometric_offset: float = 0.0,
    config: ZogyCandidateConfig | Mapping[str, Any] | None = None,
    diagnostics: dict[str, object] | None = None,
) -> list[Candidate]:
    """Collect every SCORE proposal with its full supporting evidence.

    A positive SCORE local maximum above ``threshold`` is the only thing that is
    *required*.  Everything else -- forced-aperture NEW support, the NEW-minus-REF
    rise, the proper-difference aperture, point-source morphology, a balanced
    negative lobe, artifact-mask overlap -- is measured and reported per row.

    Under ``veto_policy="floor"`` (default) a row is delivered even when those
    measurements disagree with the detection; the disagreement is written into
    ``veto_reasons`` and the row is ranked lower.  Under ``veto_policy="legacy"``
    the same measurements hard-reject exactly as they always did.

    ``line_mask`` marks only the *line* artifact layers (satellite/plane
    stripe, linear trail, SCANN long-stripe); detector defects (saturation,
    impulse repair, boundary, prealign) are data quality and are removed from
    the proposal plane entirely, so they can never be proposed.  ``line`` hits
    are only *suspicion* -- the mask was built from the same score map it
    guards, and a bridge between a real source and a nearby residual must not
    silently swallow the source (TNS 2026aabo, 17.9 sigma, was lost that way).

    Ordering: rows are sorted by ``rank_score`` (total independent evidence in
    sigma, see :func:`_evidence_sigma`) and truncated to ``max_candidates``.
    The truncation is a review *budget*, not a detection gate, and it is flagged
    in ``zogy_export_limit_reached``.
    """
    cfg = config if isinstance(config, ZogyCandidateConfig) else ZogyCandidateConfig.from_mapping(config)
    arrays = [np.asarray(value, dtype=np.float32) for value in (score, diff, ref, new)]
    if len({value.shape for value in arrays}) != 1:
        raise ValueError("ZOGY SCORE/DIFF/REF/NEW arrays must have identical shapes")
    sc, proper_diff, template, science = arrays
    valid = np.asarray(mask, dtype=bool)
    if valid.shape != sc.shape:
        raise ValueError("ZOGY candidate mask must have the same shape as SCORE")
    valid &= np.isfinite(sc) & np.isfinite(proper_diff) & np.isfinite(template) & np.isfinite(science)
    line_only = np.zeros_like(valid)
    if line_mask is not None:
        line_only = np.asarray(line_mask, dtype=bool)
        if line_only.shape != sc.shape:
            raise ValueError("ZOGY line_mask must have the same shape as SCORE")
        line_only &= np.isfinite(sc) & np.isfinite(proper_diff) & np.isfinite(template) & np.isfinite(science)
    h, w = sc.shape
    edge = max(
        int(cfg.edge_margin_px),
        int(np.ceil(max(cfg.annulus_outer_px, cfg.support_annulus_outer_px))) + 1,
    )
    valid[:edge, :] = False
    valid[-edge:, :] = False
    valid[:, :edge] = False
    valid[:, -edge:] = False
    line_only[:edge, :] = False
    line_only[-edge:, :] = False
    line_only[:, :edge] = False
    line_only[:, -edge:] = False

    artifact = ~valid.copy()
    # Line-layer masks are suspicion, not the truth: a source sitting on a
    # bridged stripe must still be *proposed* (TNS 2026aabo, 17.9 sigma, was
    # lost by a mask built from the plane it then filtered).  Suspicion no
    # longer removes anything from the proposal plane; only the instrument mask
    # does, and that was already applied by the caller.
    proposal_valid = valid | line_only

    matched_ref = template * float(photometric_scale) + float(photometric_offset)
    delta = science - matched_ref

    # ------------------------------------------------------------------
    # Proposal layer: UNION over independent detection planes (P2).
    #
    # The recall gate used to look at ONE plane -- the standardised SCORE map --
    # so a source whose SCORE peak sat at 2.9-4.6 sigma was never proposed even
    # when its proper-DIFF aperture reached 10.2 sigma in the same pair.  On
    # 20260922 that was 21 of the 22 pairs covering ICRS 00:42:13.93 +41:16:35.6.
    #
    # One RULE now, not four numbers: a pixel is proposed when ANY plane's
    # local maximum reaches the floor.  Every plane is first divided by its own
    # block-wise robust noise so the floor means the same thing in each.
    # ------------------------------------------------------------------
    nms_size = max(3, 2 * int(cfg.min_distance_px) + 1)
    planes: dict[str, np.ndarray] = {
        # SCORE is already the pipeline's own matched filter (the plane named in
        # ``score_plane``), used as shipped.
        "score": np.where(proposal_valid, sc, -np.inf).astype(np.float32),
        # A flux plane needs the same treatment: aperture (matched-filter)
        # response, not per-pixel peaks.  See _aperture_response_plane.
        "diff": np.where(
            proposal_valid,
            _aperture_response_plane(proper_diff, proposal_valid, cfg.aperture_radius_px),
            -np.inf,
        ).astype(np.float32),
        "delta": np.where(
            proposal_valid,
            _aperture_response_plane(delta, proposal_valid, cfg.aperture_radius_px),
            -np.inf,
        ).astype(np.float32),
    }
    if str(cfg.proposal_planes or "").strip():
        keep = {name.strip() for name in str(cfg.proposal_planes).split(",") if name.strip()}
        planes = {name: plane for name, plane in planes.items() if name in keep}

    plane_counts: dict[str, int] = {}
    #: A pixel can be proposed by several planes at once; record ALL of them.
    #: "proposed by score+diff" is a stronger witness than either alone, and the
    #: old single-plane gate destroyed exactly this kind of evidence.
    best: dict[tuple[int, int], tuple[float, set[str]]] = {}
    for name, plane in planes.items():
        local_max = maximum_filter(plane, size=nms_size, mode="nearest")
        py, px = np.where(proposal_valid & (plane == local_max) & (plane >= float(threshold)))
        plane_counts[name] = int(py.size)
        for yv, xv, value in zip(py.tolist(), px.tolist(), plane[py, px].tolist()):
            key = (int(yv), int(xv))
            entry = best.get(key)
            if entry is None:
                best[key] = (float(value), {name})
            else:
                entry[1].add(name)
                if float(value) > entry[0]:
                    best[key] = (float(value), entry[1])
    ordered = sorted(best.items(), key=lambda item: -item[1][0])
    ys = np.asarray([key[0] for key, _ in ordered], dtype=int)
    xs = np.asarray([key[1] for key, _ in ordered], dtype=int)
    proposed_by: dict[tuple[int, int], str] = {
        key: "+".join(sorted(meta[1])) for key, meta in ordered
    }
    #: ``"legacy"`` restores the historical hard-reject chain verbatim.
    legacy_veto = str(cfg.veto_policy or "floor").strip().lower() == "legacy"
    counts: dict[str, int] = {
        "zogy_score_proposals": int(len(ys)),
        "zogy_proposals_evaluated": 0,
        "zogy_proposals_union": int(len(ys)),
    }
    for plane_name, plane_count in plane_counts.items():
        counts[f"zogy_plane_proposals_{plane_name}"] = int(plane_count)
    counts.update({
        # Each ``*_rejected`` counter answers "how many rows would this gate
        # remove?".  Under veto_policy="legacy" it really removes them; under
        # the default "floor" policy it only annotates them.  The number is the
        # cost of the gate either way, which is the whole point of keeping it.
        "zogy_artifact_rejected": 0,
        "zogy_artifact_rescued": 0,
        "zogy_new_support_rejected": 0,
        "zogy_delta_support_rejected": 0,
        "zogy_diff_support_rejected": 0,
        "zogy_morphology_rejected": 0,
        "zogy_dipole_rejected": 0,
        "zogy_distance_rejected": 0,
        "zogy_difference_confirmed_accepted": 0,
        "zogy_core_rescue_accepted": 0,
        "zogy_accepted": 0,
        "zogy_clean_accepted": 0,
        "zogy_evidence_only": 0,
        "zogy_rank_truncated": 0,
    })
    scored: list[Candidate] = []
    # O(1) duplicate screen.  Proposals already survived a maximum_filter of the
    # same radius, so this is a safety net rather than a working gate -- but it
    # is a safety net that must not cost O(n^2) now that n is a few thousand per
    # pair rather than a few dozen.
    cell = max(1.0, float(cfg.min_distance_px))
    occupied: dict[tuple[int, int], list[tuple[float, float]]] = {}

    def _too_close(px: float, py: float) -> bool:
        gx, gy = int(px // cell), int(py // cell)
        for ox in (gx - 1, gx, gx + 1):
            for oy in (gy - 1, gy, gy + 1):
                for qx, qy in occupied.get((ox, oy), ()):
                    if (qx - px) ** 2 + (qy - py) ** 2 < cell ** 2:
                        return True
        return False

    support_cfg = replace(
        cfg,
        aperture_radius_px=cfg.support_aperture_radius_px,
        annulus_inner_px=cfg.support_annulus_inner_px,
        annulus_outer_px=cfg.support_annulus_outer_px,
    )
    # Euclidean distance to the nearest suspicion-ridge pixel, computed once per
    # pair.  A suspicion layer is never an exclusion; this is how its proximity
    # reaches the operator as a number instead of a boolean.
    ridge_distance = (
        distance_transform_edt(~line_only).astype(np.float32)
        if bool(np.any(line_only))
        else np.full(sc.shape, np.inf, dtype=np.float32)
    )
    for yv, xv in zip(ys.tolist(), xs.tolist()):
        y, x = int(yv), int(xv)
        if _too_close(float(x), float(y)):
            counts["zogy_distance_rejected"] += 1
            continue
        counts["zogy_proposals_evaluated"] += 1

        # ---- measurements (never conditional on any gate below) -------------
        new_stats = _aperture_stats(science, y, x, support_cfg)
        delta_stats = _aperture_stats(delta, y, x, support_cfg)
        diff_stats = _aperture_stats(proper_diff, y, x, cfg)
        score_snr = float(sc[y, x])
        new_snr = float(new_stats["aperture_snr"])
        new_peak_snr = float(new_stats["peak_snr"])
        delta_snr = float(delta_stats["aperture_snr"])
        delta_peak_snr = float(delta_stats["peak_snr"])
        diff_snr = float(diff_stats["aperture_snr"])
        diff_peak_snr = float(diff_stats["peak_snr"])
        new_supported = new_snr >= cfg.new_aperture_snr_min
        difference_confirmed = bool(
            not new_supported
            and diff_snr >= cfg.diff_confirmed_snr_min
            and delta_snr >= cfg.delta_aperture_snr_min
            and delta_peak_snr >= cfg.delta_peak_snr_min
        )
        core_rescue = bool(
            not new_supported
            and not difference_confirmed
            and score_snr >= max(float(threshold), cfg.core_rescue_score_snr_min)
            and delta_snr >= cfg.core_rescue_delta_snr_min
            and delta_peak_snr >= cfg.core_rescue_delta_peak_snr_min
            and diff_snr >= cfg.core_rescue_diff_snr_min
        )
        shape = _shape_metrics(diff_stats, cfg)
        dipole = _dipole_vector(diff_stats, cfg)
        dipole_limit = cfg.dipole_negative_ratio_max
        if difference_confirmed:
            dipole_limit = cfg.diff_confirmed_dipole_ratio_max
        elif core_rescue:
            dipole_limit = cfg.core_rescue_dipole_ratio_max
        # Legacy verdict only (exact reproduction of the old gate for A/B).
        # The production path reads the dipole VECTOR columns instead.
        dipole_like = bool(dipole["positive_peak"] > 0 and float(dipole["legacy_ratio"]) >= dipole_limit)
        #: Distance from this proposal to the nearest suspicion ridge (stripe /
        #: trail / coherent dipole) and that ridge's orientation.  The suspicion
        #: layers no longer remove rows, so this pair of numbers replaces a
        #: boolean ``artifact_hit`` that threw away the only usable information:
        #: "0.4 px from a ridge" and "20 px from anything" are different facts.
        ridge_distance_px = float(ridge_distance[y, x])
        ridge_angle_deg = _ridge_angle(line_only, y, x, radius=10)
        #: How many ridge pixels sit inside the artifact dilation radius.
        artifact_radius = max(1, int(cfg.artifact_dilate_px))
        artifact_neighborhood = artifact[
            y - artifact_radius:y + artifact_radius + 1,
            x - artifact_radius:x + artifact_radius + 1,
        ]
        artifact_hit = bool(np.any(artifact_neighborhood))
        line_neighborhood = line_only[
            y - artifact_radius:y + artifact_radius + 1,
            x - artifact_radius:x + artifact_radius + 1,
        ]
        ridge_pixels = int(np.count_nonzero(line_neighborhood))

        artifact_radius = (
            cfg.artifact_diff_confirmed_radius_px
            if (difference_confirmed or core_rescue)
            else cfg.artifact_dilate_px
        )
        artifact_radius = max(1, int(artifact_radius))
        artifact_neighborhood = artifact[
            y - artifact_radius:y + artifact_radius + 1,
            x - artifact_radius:x + artifact_radius + 1,
        ]
        artifact_hit = bool(np.any(artifact_neighborhood))

        # ---- per-gate verdicts, exported as columns -------------------------
        # These are the historical numbers, kept so the A/B baseline and the
        # gate ledger can both name them.  Under veto_policy="floor" they are
        # labels; nothing here can remove a row.
        gate_new_supported = bool(new_supported)
        gate_delta_ok = bool(delta_snr >= cfg.delta_aperture_snr_min and delta_peak_snr >= cfg.delta_peak_snr_min)
        gate_diff_ok = bool(diff_snr >= cfg.diff_aperture_snr_min)
        gate_point_source = bool(shape["point_source"])
        gate_dipole_ok = bool(not dipole_like)
        gate_artifact_free = bool(not artifact_hit)
        veto_reasons: list[str] = []
        if not (new_supported or difference_confirmed or core_rescue):
            veto_reasons.append("no_new_or_diff_support")
        if not gate_delta_ok:
            veto_reasons.append("delta_below_floor")
        if not gate_diff_ok:
            veto_reasons.append("diff_below_floor")
        if not gate_point_source:
            veto_reasons.append("morphology")
        if not gate_dipole_ok:
            veto_reasons.append("legacy_dipole")
        if not gate_artifact_free:
            veto_reasons.append("artifact_mask")

        # Cost accounting for whichever gate fires first, in the historical
        # order of the chain, so the report keeps naming a number the operator
        # can recognise.
        if not (new_supported or difference_confirmed or core_rescue):
            counts["zogy_new_support_rejected"] += 1
        elif not gate_delta_ok:
            counts["zogy_delta_support_rejected"] += 1
        elif not gate_diff_ok:
            counts["zogy_diff_support_rejected"] += 1
        elif not gate_point_source:
            counts["zogy_morphology_rejected"] += 1
        elif not gate_dipole_ok:
            counts["zogy_dipole_rejected"] += 1
        elif not gate_artifact_free:
            counts["zogy_artifact_rejected"] += 1

        if legacy_veto and veto_reasons:
            continue
        if core_rescue:
            counts["zogy_core_rescue_accepted"] += 1
        elif difference_confirmed:
            counts["zogy_difference_confirmed_accepted"] += 1

        rank_score = _evidence_sigma(score_snr, delta_snr, diff_snr)
        scored.append(Candidate(
            id=len(scored) + 1,
            x=float(x),
            y=float(y),
            snr=score_snr,
            flux=float(diff_stats["aperture_flux"]),
            local_median=float(diff_stats["background"]),
            negative_ring=-float(dipole["negative_peak"]),
            note="",
            positive_core_pixels=int(shape["positive_core_pixels"]),
            sharpness=float(shape["concentration"]),
            morphology="psf-like" if gate_point_source else "extended",
            raw_snr=score_snr,
            calibrated_snr=score_snr,
            detection_channel="mhp_zogy",
            proposed_by=proposed_by.get((y, x), ""),
            detector_status="accepted" if not veto_reasons else "evidence_only",
            detector_source=(
                "scorr+delta+proper_diff+crowded_core_rescue"
                if core_rescue
                else (
                    "scorr+delta+proper_diff+difference_confirmed"
                    if difference_confirmed
                    else "scorr+new_flux+delta+proper_diff"
                )
            ),
            # Compatibility aliases for reports produced before this split.
            stagea_status="accepted" if not veto_reasons else "evidence_only",
            stagea_source=(
                "a_score+bc_positive+crowded_core_rescue"
                if core_rescue
                else (
                    "a_score+bc_positive+difference_confirmed"
                    if difference_confirmed
                    else "a_score+new_flux+bc_positive"
                )
            ),
            new_aperture_snr=new_snr,
            new_peak_snr=new_peak_snr,
            new_delta_aperture_snr=delta_snr,
            new_delta_peak_snr=delta_peak_snr,
            new_delta_aperture_flux=float(delta_stats["aperture_flux"]),
            diff_aperture_snr=diff_snr,
            diff_peak_snr=diff_peak_snr,
            diff_aperture_flux=float(diff_stats["aperture_flux"]),
            psf_fwhm_px=float(shape["fwhm_px"]),
            ellipticity=float(shape["ellipticity"]),
            dipole_ratio=float(dipole["legacy_ratio"]),
            artifact_hit=bool(artifact_hit),
            # ---- opposite-lobe VECTOR (P1) ----------------------------------
            dipole_negative_sigma=float(dipole["negative_peak_sigma"]),
            dipole_negative_excess=float(dipole["negative_excess_sigma"]),
            dipole_separation_px=float(dipole["separation_px"]),
            dipole_angle_deg=float(dipole["angle_deg"]),
            dipole_flux_ratio=float(dipole["flux_ratio"]),
            dipole_lobe_pixels=int(dipole["negative_lobe_pixels"]),
            # ---- suspicion geometry (P1) ------------------------------------
            trail_distance_px=float(ridge_distance_px),
            trail_angle_deg=float(ridge_angle_deg),
            trail_pixels=int(ridge_pixels),
            rank_score=float(rank_score),
            gate_new_supported=gate_new_supported,
            gate_delta_ok=gate_delta_ok,
            gate_diff_ok=gate_diff_ok,
            gate_point_source=gate_point_source,
            gate_dipole_ok=gate_dipole_ok,
            gate_artifact_free=gate_artifact_free,
            gate_mask_rescued=False,
            veto_count=len(veto_reasons),
            veto_reasons=";".join(veto_reasons),
            rescue_path=(
                "core_rescue" if core_rescue
                else "difference_confirmed" if difference_confirmed
                else "new_support" if new_supported
                else "floor_only"
            ),
        ))
        occupied.setdefault((int(float(x) // cell), int(float(y) // cell)), []).append((float(x), float(y)))

    # ---- one ranker, no thresholds -----------------------------------------
    # ``max_candidates <= 0`` means NO CAP.  That is the default: a cap is a
    # budget, a budget on the number of rows is a budget on recall, and SCANN
    # already paid for that lesson (>0.5 recall 17->76, missed detections
    # 68%->0% once TOPK_CHEAP stopped truncating).  Ordering decides what the
    # operator reads first; it must never decide what exists.  If a caller
    # passes a positive cap anyway, the rows it removed are counted.
    limit = int(max_candidates)
    scored.sort(key=lambda item: (
        -float(item.rank_score or 0.0),   # most total evidence first
        int(item.veto_count or 0),        # then fewest failed gates
        -float(item.snr or 0.0),          # then strongest SCORE peak
        float(item.x), float(item.y),     # then stable
    ))
    if limit > 0:
        truncated = max(0, len(scored) - limit)
        ranked = scored[:limit]
    else:
        truncated = 0
        ranked = scored
    for index, candidate in enumerate(ranked, 1):
        candidate.id = index
        candidate.rank = index

    counts["zogy_accepted"] = int(len(ranked))
    counts["zogy_evidence_only"] = int(sum(1 for c in ranked if int(c.veto_count or 0) > 0))
    counts["zogy_clean_accepted"] = int(len(ranked) - counts["zogy_evidence_only"])
    counts["zogy_rank_truncated"] = int(truncated)
    counts["zogy_export_limit_reached"] = bool(truncated > 0)
    if diagnostics is not None:
        diagnostics.update(counts)
        diagnostics.update({
            "candidate_engine": "mhp_zogy_point_source_v2_evidence",
            "zogy_veto_policy": str(cfg.veto_policy or "floor"),
            "zogy_candidate_config": asdict(cfg),
            "zogy_candidate_contract": (
                "every SCORE local maximum above the proposal floor, with NEW / NEW-REF / "
                "proper-DIFF aperture significance, morphology, dipole and artifact-mask "
                "overlap exported as columns; veto_reasons names the historic gates that "
                "would have removed the row"
            ),
            "zogy_rank_contract": "rank_score = score_sigma + delta_sigma + diff_sigma (three independent measurements; no fitted weight)",
        })
    return ranked
