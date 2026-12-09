from __future__ import annotations

import unittest

import numpy as np

from zogy_diff.zogy_candidates import (
    ZogyCandidateConfig,
    _dipole_vector,
    _extreme_moments,
    _ridge_angle,
    extract_zogy_candidates,
)

FLOOR = {"veto_policy": "floor"}
LEGACY = {"veto_policy": "legacy"}


def _gaussian(shape: tuple[int, int], x: float, y: float, amplitude: float, sigma: float = 1.4) -> np.ndarray:
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    return amplitude * np.exp(-0.5 * ((xx - x) ** 2 + (yy - y) ** 2) / sigma**2)


class EvidencePolicyTests(unittest.TestCase):
    """The default policy measures; it does not decide."""

    def test_accepts_psf_source_with_positive_new_support(self):
        rng = np.random.default_rng(12)
        shape = (101, 101)
        ref = rng.normal(0.0, 1.0, shape).astype(np.float32)
        source = _gaussian(shape, 53, 47, 35.0).astype(np.float32)
        new = ref + source + rng.normal(0.0, 0.4, shape).astype(np.float32)
        diff = source + rng.normal(0.0, 0.5, shape).astype(np.float32)
        score = _gaussian(shape, 53, 47, 12.0, 1.2).astype(np.float32)
        diagnostics: dict[str, object] = {}
        candidates = extract_zogy_candidates(
            score=score, diff=diff, ref=ref, new=new,
            mask=np.ones(shape, dtype=bool), threshold=8.0, max_candidates=10,
            diagnostics=diagnostics, config=FLOOR,
        )
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0].detection_channel, "mhp_zogy")
        self.assertEqual(candidates[0].detector_status, "accepted")
        self.assertGreater(float(candidates[0].new_delta_aperture_snr or 0), 4.0)
        self.assertEqual(diagnostics["zogy_accepted"], 1)
        self.assertEqual(diagnostics["candidate_engine"], "mhp_zogy_point_source_v2_evidence")

    def test_floor_policy_delivers_what_the_gates_would_have_deleted(self):
        """A SCORE peak with no physical support is now a ROW, not a deletion.

        This is the whole point of the rework: the operator sees the row and its
        ``veto_reasons`` and decides, instead of the machine deleting it and
        leaving no trace.
        """
        shape = (101, 101)
        score = np.zeros(shape, dtype=np.float32)
        score[50, 50] = 20.0
        diagnostics: dict[str, object] = {}
        candidates = extract_zogy_candidates(
            score=score, diff=np.zeros(shape, np.float32),
            ref=np.zeros(shape, np.float32), new=np.zeros(shape, np.float32),
            mask=np.ones(shape, dtype=bool), diagnostics=diagnostics, config=FLOOR,
        )
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0].detector_status, "evidence_only")
        self.assertIn("no_new_or_diff_support", candidates[0].veto_reasons)
        self.assertGreaterEqual(int(candidates[0].veto_count or 0), 1)
        # ... and the cost of that gate is still reported.
        self.assertEqual(diagnostics["zogy_new_support_rejected"], 1)

    def test_legacy_policy_restores_the_old_hard_reject(self):
        shape = (101, 101)
        score = np.zeros(shape, dtype=np.float32)
        score[50, 50] = 20.0
        diagnostics: dict[str, object] = {}
        candidates = extract_zogy_candidates(
            score=score, diff=np.zeros(shape, np.float32),
            ref=np.zeros(shape, np.float32), new=np.zeros(shape, np.float32),
            mask=np.ones(shape, dtype=bool), diagnostics=diagnostics, config=LEGACY,
        )
        self.assertEqual(candidates, [])
        self.assertEqual(diagnostics["zogy_new_support_rejected"], 1)

    def test_legacy_crowded_core_rescue_still_fires(self):
        rng = np.random.default_rng(31)
        shape = (101, 101)
        ref = rng.normal(0.0, 20.0, shape).astype(np.float32)
        source = _gaussian(shape, 51, 49, 42.0).astype(np.float32)
        new = ref + source
        diff = _gaussian(shape, 51, 49, 1.9) + rng.normal(0.0, 0.35, shape).astype(np.float32)
        score = _gaussian(shape, 51, 49, 13.0, 1.2).astype(np.float32)
        diagnostics: dict[str, object] = {}
        candidates = extract_zogy_candidates(
            score=score, diff=diff, ref=ref, new=new,
            mask=np.ones(shape, dtype=bool), diagnostics=diagnostics, config=LEGACY,
        )
        self.assertEqual(len(candidates), 1)
        self.assertIn("crowded_core_rescue", candidates[0].detector_source)
        self.assertEqual(diagnostics["zogy_core_rescue_accepted"], 1)

    def test_legacy_dipole_reject_is_preserved_for_ab(self):
        rng = np.random.default_rng(18)
        shape = (121, 121)
        ref = rng.normal(0.0, 0.5, shape).astype(np.float32)
        positive = _gaussian(shape, 60, 60, 40.0).astype(np.float32)
        negative = _gaussian(shape, 66, 60, 35.0).astype(np.float32)
        residual = positive - negative
        score = _gaussian(shape, 60, 60, 14.0, 1.2).astype(np.float32)
        diagnostics: dict[str, object] = {}
        candidates = extract_zogy_candidates(
            score=score, diff=residual, ref=ref, new=ref + residual,
            mask=np.ones(shape, dtype=bool), diagnostics=diagnostics, config=LEGACY,
        )
        self.assertEqual(candidates, [])
        self.assertEqual(diagnostics["zogy_dipole_rejected"], 1)


class InstrumentMaskTests(unittest.TestCase):
    """Only instrument state removes a candidate; suspicion is a column."""

    def test_line_suspicion_no_longer_deletes_the_source(self):
        """Regression for TNS 2026aabo (17.9 sigma, M31_13 20260830).

        The line layer used to be built from the score map and then used to
        filter that same map, so a real source bridged by a stripe deleted
        itself.  It must now be delivered, with its distance to the ridge.
        """
        rng = np.random.default_rng(41)
        shape = (121, 121)
        ref = rng.normal(0.0, 0.5, shape).astype(np.float32)
        source = _gaussian(shape, 60, 60, 35.0).astype(np.float32)
        new = ref + source
        diff = source + rng.normal(0.0, 0.2, shape).astype(np.float32)
        score = _gaussian(shape, 60, 60, 16.0, 1.2).astype(np.float32)
        # Suspicion field covers the whole core; the hard mask does not.
        suspicion = np.zeros(shape, dtype=bool)
        suspicion[58:63, 58:63] = True
        hard = np.ones(shape, dtype=bool)
        diagnostics: dict[str, object] = {}
        candidates = extract_zogy_candidates(
            score=score, diff=diff, ref=ref, new=new,
            mask=hard, line_mask=suspicion, diagnostics=diagnostics, config=FLOOR,
        )
        self.assertEqual(len(candidates), 1)
        distance = candidates[0].trail_distance_px
        self.assertIsNotNone(distance)
        self.assertLessEqual(float(distance), 1.0)
        self.assertGreater(int(candidates[0].trail_pixels or 0), 0)
        self.assertEqual(candidates[0].detector_status, "accepted")

    def test_hard_mask_still_removes_detector_defects(self):
        """Saturation / impulse repair stay hard -- they describe the detector."""
        rng = np.random.default_rng(43)
        shape = (121, 121)
        ref = rng.normal(0.0, 0.5, shape).astype(np.float32)
        source = _gaussian(shape, 60, 60, 35.0).astype(np.float32)
        new = ref + source
        diff = source + rng.normal(0.0, 0.2, shape).astype(np.float32)
        score = _gaussian(shape, 60, 60, 16.0, 1.2).astype(np.float32)
        hard = np.ones(shape, dtype=bool)
        hard[50:71, 50:71] = False          # instrument defect footprint
        diagnostics: dict[str, object] = {}
        candidates = extract_zogy_candidates(
            score=score, diff=diff, ref=ref, new=new,
            mask=hard, line_mask=np.zeros(shape, dtype=bool), diagnostics=diagnostics,
            config=FLOOR,
        )
        self.assertEqual(candidates, [])
        self.assertEqual(diagnostics["zogy_score_proposals"], 0)

    def test_stripe_mask_gap_split_keeps_real_trail(self):
        from zogy_diff.masks import stripe_mask
        shape = (160, 160)
        score = np.zeros(shape, dtype=np.float32)
        score[40, 30:130] = 6.0
        trail_mask = stripe_mask(score)
        self.assertTrue(bool(trail_mask[40, 80]))
        score2 = np.zeros(shape, dtype=np.float32)
        score2[50:60, 80] = 6.0
        score2[50:60, 81] = 6.0
        score2[84, 80] = 5.0
        score2[84, 81] = 5.0
        bridged = stripe_mask(score2)
        self.assertFalse(bool(bridged[55, 80]))
        self.assertFalse(bool(bridged[84, 80]))


class DipoleVectorTests(unittest.TestCase):
    """T8: the opposite-lobe measurement must separate a lobe from a lone pixel."""

    def _stats(self, image: np.ndarray):
        from zogy_diff.zogy_candidates import _aperture_stats
        return _aperture_stats(
            image, image.shape[0] // 2, image.shape[1] // 2, ZogyCandidateConfig()
        )

    def test_extreme_moments_match_the_analytic_value(self):
        # P(max <= t) = (2*Phi(t) - 1)^n; for n = 244 the median of max|Z| is the
        # t with 2*Phi(t) - 1 = 0.5 ** (1/244) -> 2.985, mean ~3.03.
        mean, spread = _extreme_moments(244)
        self.assertAlmostEqual(mean, 3.03, delta=0.06)
        self.assertGreater(spread, 0.2)
        self.assertLess(spread, 0.6)
        mean_small, _ = _extreme_moments(29)
        self.assertLess(mean_small, mean)

    def test_real_dipole_is_close_and_balanced(self):
        shape = (41, 41)
        positive = _gaussian(shape, 20, 20, 30.0, 1.2)
        negative = _gaussian(shape, 22, 20, 30.0, 1.2)
        stats = self._stats((positive - negative).astype(np.float64))
        vector = _dipole_vector(stats, ZogyCandidateConfig())
        self.assertLessEqual(float(vector["separation_px"]), 2.5)
        self.assertGreater(float(vector["flux_ratio"]), 0.3)

    def test_lone_dark_noise_pixel_is_far_and_unbalanced(self):
        rng = np.random.default_rng(7)
        shape = (41, 41)
        image = _gaussian(shape, 20, 20, 25.0, 1.2) + rng.normal(0.0, 1.0, shape)
        image[14, 26] -= 4.0            # one dark pixel, several px away
        stats = self._stats(image.astype(np.float64))
        vector = _dipole_vector(stats, ZogyCandidateConfig())
        self.assertGreater(float(vector["separation_px"]), 3.0)

    def test_negative_excess_is_null_centred_on_pure_noise(self):
        """The statistic has a null distribution, which the old ratio did not."""
        rng = np.random.default_rng(11)
        shape = (41, 41)
        excess = []
        for _ in range(300):
            stats = self._stats(rng.normal(0.0, 1.0, shape))
            excess.append(float(_dipole_vector(stats, ZogyCandidateConfig())["negative_excess_sigma"]))
        excess = np.asarray(excess)
        self.assertLess(abs(float(excess.mean())), 1.0)


class RidgeGeometryTests(unittest.TestCase):
    def test_ridge_angle_matches_the_line_it_is_given(self):
        suspicion = np.zeros((61, 61), dtype=bool)
        suspicion[30, 10:51] = True          # horizontal ridge
        angle = _ridge_angle(suspicion, 30, 30, radius=10)
        self.assertTrue(np.isfinite(angle))
        self.assertLess(min(abs(angle), abs(angle - 180.0)), 5.0)

    def test_ridge_angle_is_nan_without_a_ridge(self):
        suspicion = np.zeros((61, 61), dtype=bool)
        self.assertTrue(np.isnan(_ridge_angle(suspicion, 30, 30, radius=10)))


if __name__ == "__main__":
    unittest.main()
