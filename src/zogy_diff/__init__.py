"""zogy-diff: canonical ZOGY difference imaging and candidate extraction."""

from .zogy_canonical import (
    CanonicalZogyTileResult,
    canonical_zogy_tile,
    canonical_zogy_tile_auto,
    fit_beta_gamma_zogy,
)
from .zogy_candidates import ZogyCandidateConfig, extract_zogy_candidates

__version__ = "0.1.0"

__all__ = [
    "CanonicalZogyTileResult",
    "ZogyCandidateConfig",
    "canonical_zogy_tile",
    "canonical_zogy_tile_auto",
    "extract_zogy_candidates",
    "fit_beta_gamma_zogy",
]
