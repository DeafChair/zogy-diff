from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional
import csv
import numpy as np
from scipy.ndimage import maximum_filter

from .preprocess import robust_std
from .spatial_index import RadiusGrid


@dataclass
class Candidate:
    id: int
    x: float
    y: float
    snr: float
    flux: float
    local_median: float
    negative_ring: float
    note: str = ""
    positive_core_pixels: int = 0
    sharpness: float = 0.0
    morphology: str = ""
    raw_snr: float = 0.0
    calibrated_snr: float = 0.0
    detection_channel: str = "calibrated"
    # Which DETECTION ALGORITHM proposed this candidate.  ``detection_channel``
    # above says which score plane INSIDE the ZOGY chain matched (raw vs
    # calibrated); this says which discovery channel proposed the candidate at
    # all, so the pseudo-flat discovery channel can be reported side by side with
    # ZOGY without deduplicating them.  Values: "zogy", "pseudo_flat".
    discovery_channel: str = "zogy"
    ra_deg: float | None = None
    dec_deg: float | None = None
    detector_status: str = ""
    detector_source: str = ""
    # Deprecated wire-format aliases kept while old reports remain readable.
    stagea_status: str = ""
    stagea_source: str = ""
    new_aperture_snr: float | None = None
    new_delta_aperture_snr: float | None = None
    new_delta_peak_snr: float | None = None
    diff_aperture_snr: float | None = None
    psf_fwhm_px: float | None = None
    ellipticity: float | None = None
    dipole_ratio: float | None = None
    artifact_hit: bool = False
    # ------------------------------------------------------------------
    # Evidence columns (2026-09-23).  The NEXT detector no longer decides for
    # the observer: every numeric gate that used to delete a row is exported
    # here instead, so a list of 10^5 rows stays sortable and reviewable.
    # ``veto_reasons`` is empty exactly when the row would also have passed the
    # historical hard-reject chain; otherwise it names the gates that failed.
    # ------------------------------------------------------------------
    rank: int = 0                      # 1-based position in ``rank_score`` order
    rank_score: float | None = None    # score + delta + diff significance, in sigma
    new_peak_snr: float | None = None
    new_delta_aperture_flux: float | None = None
    diff_peak_snr: float | None = None
    diff_aperture_flux: float | None = None
    gate_new_supported: bool = False
    gate_delta_ok: bool = False
    gate_diff_ok: bool = False
    gate_point_source: bool = False
    gate_dipole_ok: bool = False
    gate_artifact_free: bool = False
    gate_mask_rescued: bool = False
    veto_count: int = 0
    veto_reasons: str = ""
    rescue_path: str = ""
    # ------------------------------------------------------------------
    # Opposite-lobe VECTOR (P1, 2026-09-23).  ``dipole_ratio`` above is the
    # historical single-pixel-against-peak ratio: it compares a 244-pixel
    # annulus extreme against a 29-pixel core extreme, so for a broad PSF the
    # annulus always wins -- a perfect injected source with a 3.2 sigma core
    # peak passed only 34.8% of the time (STATION/tools/probe_dipole_gate_mc.py).
    # These replace it as the thing a human reads, and none can remove a row.
    # ------------------------------------------------------------------
    dipole_negative_sigma: float | None = None   # |most negative annulus pixel| / ring sigma
    dipole_negative_excess: float | None = None  # ... minus the extreme expected from that many pixels
    dipole_separation_px: float | None = None    # core centroid -> negative-lobe centroid
    dipole_angle_deg: float | None = None        # that direction; same angle across nights == system residual
    dipole_flux_ratio: float | None = None       # |integrated negative| / integrated positive, common region
    dipole_lobe_pixels: int = 0                  # annulus pixels beyond -2 sigma
    # ------------------------------------------------------------------
    # Suspicion geometry (P1).  Stripe/trail layers are read off the score map,
    # so they may not exclude a candidate; they report how close one is and how
    # it is oriented: "0.4 px from a ridge at 90 deg" vs "20 px from anything".
    # ------------------------------------------------------------------
    trail_distance_px: float | None = None
    trail_angle_deg: float | None = None
    trail_pixels: int = 0
    #: Which independent detection plane proposed this row ("score" / "diff" /
    #: "delta").  One RULE proposes (a union over planes); this records which
    #: witness spoke, because "proposed by the proper-difference plane at 10.2
    #: sigma while SCORE only reached 3.1" is the fact the old single-plane gate
    #: destroyed.
    proposed_by: str = ""


def detect_candidates(
    score: np.ndarray,
    diff: np.ndarray,
    mask: Optional[np.ndarray] = None,
    threshold: float = 5.0,
    min_distance: int = 5,
    max_candidates: int = 0,
    edge: int = 0,
    diagnostics: Optional[dict[str, object]] = None,
    raw_score: Optional[np.ndarray] = None,
) -> list[Candidate]:
    """Fast permissive candidate extraction.

    This is intentionally NOT the final science filter.  It is just a quick
    proposal generator for later SCANN AI / human review.  No edge mask is used
    by default because M31 frame boundaries can be scientifically important.

    ``max_candidates <= 0`` means **no cap**, the same convention as
    :func:`extract_zogy_candidates`.  It used to mean "return nothing", which is
    the opposite, and the two functions are called side by side: the pseudo-flat
    discovery channel passes the pair's budget straight through, so the day the
    budget became 0 the discovery channel silently started returning no
    candidates at all.  One convention, documented in both places.
    """
    sc = np.asarray(score, dtype=np.float32).copy()
    sc[~np.isfinite(sc)] = 0.0
    raw_sc = sc.copy() if raw_score is None else np.asarray(raw_score, dtype=np.float32).copy()
    if raw_sc.shape != sc.shape:
        raise ValueError("raw_score must have the same shape as score")
    raw_sc[~np.isfinite(raw_sc)] = 0.0
    if mask is not None:
        sc[~mask.astype(bool)] = 0.0
        raw_sc[~mask.astype(bool)] = 0.0
    if edge > 0:
        sc[:edge, :] = 0; sc[-edge:, :] = 0; sc[:, :edge] = 0; sc[:, -edge:] = 0
        raw_sc[:edge, :] = 0; raw_sc[-edge:, :] = 0
        raw_sc[:, :edge] = 0; raw_sc[:, -edge:] = 0
    # A cap is a review budget, never a detection gate (SCANN: TOPK_CHEAP 10**9,
    # >0.5 recall 17 -> 76, missed detections 68% -> 0%).  ``capacity`` is the
    # loop bound; 0 means unbounded.
    capacity = int(max_candidates) if int(max_candidates) > 0 else 1 << 62

    size = max(3, int(min_distance) * 2 + 1)
    mf = maximum_filter(sc, size=size, mode="nearest")
    raw_mf = maximum_filter(raw_sc, size=size, mode="nearest")
    peak_mask = ((sc == mf) & (sc >= float(threshold))) | (
        (raw_sc == raw_mf) & (raw_sc >= float(threshold))
    )
    ys, xs = np.where(peak_mask)
    if ys.size == 0:
        if diagnostics is not None:
            diagnostics.update({
                "candidate_peak_proposals": 0,
                "candidate_shape_scan_limit": int(min(int(capacity) * 8, 1 << 62)),
                "candidate_shape_scan_truncated": False,
                "candidate_shape_evaluated": 0,
                "candidate_impulse_rejected": 0,
                "candidate_dipole_flagged": 0,
                "candidate_export_limit_reached": False,
            })
        return []
    calibrated_vals = sc[ys, xs]
    raw_vals = raw_sc[ys, xs]
    vals = np.maximum(calibrated_vals, raw_vals)
    proposal_count = int(vals.size)
    # Shape rejection must happen before the export limit.  v0.8.3 selected the
    # top 500 first, so high-S/N single-pixel residuals could crowd genuine
    # PSF-shaped candidates out of the CSV entirely.
    scan_limit = max(int(capacity) * 8, 2000)
    if vals.size > scan_limit:
        idx = np.argpartition(vals, -scan_limit)[-scan_limit:]
        ys, xs, vals = ys[idx], xs[idx], vals[idx]
        calibrated_vals, raw_vals = calibrated_vals[idx], raw_vals[idx]
    order = np.argsort(vals)[::-1]
    ys, xs, vals = ys[order], xs[order], vals[order]
    calibrated_vals, raw_vals = calibrated_vals[order], raw_vals[order]

    out: list[Candidate] = []
    h, w = sc.shape
    diff_std = robust_std(diff)
    impulse_rejected = 0
    dipole_flagged = 0
    evaluated = 0
    # Rejecting a proposal that sits within ``min_distance`` of an accepted one is
    # a local predicate, so a grid answers it exactly; the scan it replaces ran
    # 11,996,167 comparisons on one 20261007 pair (cProfile: 10.3 s of the pair).
    accepted = RadiusGrid(float(min_distance))
    for y, x, val, calibrated_val, raw_val in zip(ys, xs, vals, calibrated_vals, raw_vals):
        if accepted.conflicts(float(x), float(y)):
            continue
        evaluated += 1
        y0, y1 = max(0, int(y) - 8), min(h, int(y) + 9)
        x0, x1 = max(0, int(x) - 8), min(w, int(x) + 9)
        cut = diff[y0:y1, x0:x1]
        yy, xx = np.mgrid[y0:y1, x0:x1]
        rr = np.sqrt((yy - y) ** 2 + (xx - x) ** 2)
        core = cut[rr <= 3]
        ring = cut[(rr >= 5) & (rr <= 8)]
        neg_ring = float(np.nanmin(ring)) if ring.size else 0.0
        flux = float(np.nansum(core)) if core.size else 0.0
        med = float(np.nanmedian(ring)) if ring.size else 0.0
        ring_sigma = robust_std(ring) if ring.size else diff_std
        positive = np.maximum(np.asarray(core, dtype=float) - med, 0.0)
        peak = float(np.nanmax(positive)) if positive.size else 0.0
        positive_flux = float(np.nansum(positive))
        pixel_floor = max(2.0 * float(ring_sigma), 0.03 * peak, 1.0e-12)
        positive_core_pixels = int(np.count_nonzero(positive >= pixel_floor))
        sharpness = float(peak / max(positive_flux, 1.0e-12))
        impulse_like = bool(positive_core_pixels <= 2 and sharpness >= 0.72)
        if impulse_like:
            impulse_rejected += 1
            continue
        note = ""
        if neg_ring < -abs(float(val)) * diff_std * 0.8:
            note = "dipole-like"
            dipole_flagged += 1
        morphology = "psf-like" if positive_core_pixels >= 4 and sharpness <= 0.60 else "compact"
        raw_hit = bool(float(raw_val) >= float(threshold))
        calibrated_hit = bool(float(calibrated_val) >= float(threshold))
        channel = "both" if raw_hit and calibrated_hit else ("raw" if raw_hit else "calibrated")
        out.append(Candidate(
            id=len(out) + 1, x=float(x), y=float(y), snr=float(val),
            flux=flux, local_median=med, negative_ring=neg_ring, note=note,
            positive_core_pixels=positive_core_pixels,
            sharpness=sharpness, morphology=morphology,
            raw_snr=float(raw_val), calibrated_snr=float(calibrated_val),
            detection_channel=channel,
        ))
        accepted.add(float(x), float(y))
        if len(out) >= capacity:
            break
    if diagnostics is not None:
        diagnostics.update({
            "candidate_peak_proposals": proposal_count,
            "candidate_shape_scan_limit": int(scan_limit),
            "candidate_shape_scan_truncated": bool(proposal_count > int(scan_limit)),
            "candidate_shape_evaluated": int(evaluated),
            "candidate_impulse_rejected": int(impulse_rejected),
            "candidate_dipole_flagged": int(dipole_flagged),
            "candidate_export_limit_reached": bool(int(max_candidates) > 0 and len(out) >= int(max_candidates)),
            "candidate_raw_only_exported": int(sum(c.detection_channel == "raw" for c in out)),
            "candidate_calibrated_only_exported": int(sum(c.detection_channel == "calibrated" for c in out)),
            "candidate_both_channels_exported": int(sum(c.detection_channel == "both" for c in out)),
        })
    return out


def write_candidates_csv(path: str | Path, candidates: list[Candidate]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "id", "x", "y", "snr", "flux", "local_median", "negative_ring", "note",
            "positive_core_pixels", "sharpness", "morphology",
            "raw_snr", "calibrated_snr", "detection_channel", "discovery_channel",
            "ra_deg", "dec_deg",
            "detector_status", "detector_source", "stagea_status", "stagea_source", "new_aperture_snr",
            "new_delta_aperture_snr", "new_delta_peak_snr", "diff_aperture_snr",
            "psf_fwhm_px", "ellipticity", "dipole_ratio", "artifact_hit",
            # Evidence columns, in reading order: rank, then the raw
            # measurements, then the per-gate verdicts, then the summary.
            "rank", "rank_score",
            "new_peak_snr", "new_delta_aperture_flux",
            "diff_peak_snr", "diff_aperture_flux",
            "gate_new_supported", "gate_delta_ok", "gate_diff_ok",
            "gate_point_source", "gate_dipole_ok", "gate_artifact_free",
            "gate_mask_rescued",
            "veto_count", "veto_reasons", "rescue_path",
            # Opposite-lobe vector + suspicion geometry.
            "dipole_negative_sigma", "dipole_negative_excess",
            "dipole_separation_px", "dipole_angle_deg",
            "dipole_flux_ratio", "dipole_lobe_pixels",
            "trail_distance_px", "trail_angle_deg", "trail_pixels",
            "proposed_by",
        ])
        writer.writeheader()
        for c in candidates:
            writer.writerow(asdict(c))
