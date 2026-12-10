# zogy-diff

**English** · [简体中文](README.md)

Canonical **ZOGY** difference imaging (Zackay, Ofek & Gal-Yam 2016) with the
full optimal-PSF photometry block, plus an evidence-preserving candidate
extractor.

The implementation evaluates the Fourier-space equations of the paper
(Eqs. 13-17) and the source-noise correction from the linear response kernels,
then also returns the quantities most implementations stop short of:

- the score-to-flux conversion `F_S`,
- the minimum-variance point-source flux `alpha = S / F_S` and its error
  `alpha_std` (Eqs. 41-43),
- the optional flux-ratio uncertainty variance term `V_fratio`.

Both a NumPy CPU path and a CuPy GPU path are provided; the GPU path falls back
to the CPU when CuPy or a CUDA device is unavailable, and a bootstrap failure is
reported once per component instead of being swallowed.

## Install

```bash
pip install -e .
# optional extras
pip install -e ".[gpu]"      # CuPy GPU path
pip install -e ".[detect]"   # SEP source detection
pip install -e ".[test]"     # pytest
```

Python 3.10+, `numpy` and `scipy` are required.

## Quick start

```python
import numpy as np
from zogy_diff import canonical_zogy_tile, extract_zogy_candidates

# Background-subtracted, registered images in ADU. PSF stamps are centred
# kernels (they are normalised to unit sum internally).
ref, new = ..., ...
coverage = np.ones_like(ref, dtype=bool)
psf_ref, psf_new = ..., ...
beta = 1.0  # NEW/REF photometric zero-point ratio F_n / F_r

zogy = canonical_zogy_tile(ref, new, coverage, psf_ref, psf_new, beta)

# zogy.D       proper difference image
# zogy.Scorr   source-noise-corrected detection score
# zogy.alpha   optimal-PSF flux, zogy.alpha_std its 1-sigma error

candidates = extract_zogy_candidates(
    score=zogy.Scorr,
    diff=zogy.D,
    ref=ref,
    new=new,
    mask=coverage,
    threshold=8.0,
)
```

`canonical_zogy_tile_auto(...)` picks the GPU path when one is enabled and
available. `fit_beta_gamma_zogy(...)` estimates the flux ratio and the local
pedestal difference from the images themselves.

## Candidate extraction: evidence, not verdicts

A positive `SCORE` local maximum above `threshold` is the **only** thing the
detector requires. Everything else -- forced-aperture NEW support, the
NEW-minus-REF rise, the proper-difference aperture, point-source morphology, a
balanced negative lobe, artifact-mask overlap -- is measured and reported on
every row.

With the default `veto_policy="floor"` a proposal is still delivered when those
measurements disagree with the detection: the disagreement lands in
`veto_reasons`, the row is ranked lower, and the observer decides.
`veto_policy="legacy"` restores the historical hard-reject behaviour, which
makes the change A/B-testable and rollbackable with one string.

The data-quality mask (saturation, impulse repair, boundary, pre-alignment) is
a statement about the detector, so it stays hard: those pixels are never
proposed. Line artifacts (satellite or plane trails, long stripes) are only
*suspicion* and are reported, never used to silently delete a source.

## GPU switches

The GPU path is optional. Environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `ZOGY_GPU` | `1` (auto) | master switch |
| `ZOGY_GPU_ZOGY` | `1` | ZOGY tile FFTs via CuPy |
| `ZOGY_GPU_BACKGROUND` | `0` | background model via CuPy |
| `ZOGY_CUDA_ROOT` | temp dir | where the CuPy bootstrap publishes CUDA DLLs |

Every path falls back to the CPU when the device or library is missing, and a
bootstrap failure is reported once per component instead of being swallowed.

## Tests

```bash
pytest
```

The suite covers the candidate policy (floor vs legacy), the vectorised local
sigma map against a verbatim block-loop oracle, and the ZOGY numerics.

## Provenance

Extracted from the MHP/SCANN transient-survey pipeline. The package contains
no observatory-specific configuration, credentials or data; the regression
fixture that depended on survey data products was deliberately left out.

## Citation

If you use this code, please cite the method paper:

```bibtex
@article{Zackay2016,
  author = {Zackay, Barak and Ofek, Eran O. and Gal-Yam, Avishay},
  title = {Proper Image Subtraction---Optimal Transient Detection, Photometry, and Hypothesis Testing},
  journal = {The Astrophysical Journal},
  volume = {830},
  number = {1},
  pages = {27},
  year = {2016},
  doi = {10.3847/0004-637X/830/1/27}
}
```

## License

MIT. See [LICENSE](LICENSE).
