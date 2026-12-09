"""Constant-time radius rejection for candidate de-duplication.

Why this exists
---------------
Both the ZOGY candidate extractor and the pseudo-flat discovery channel scanned
their proposals in descending significance and dropped any point that fell within
``min_distance`` of an already-accepted point.  The obvious spelling of that rule

    if any((x - px) ** 2 + (y - py) ** 2 < r2 for px, py in accepted):
        continue

is quadratic in the number of accepted points.  Measured with cProfile on one
production M31 pair (20261007, M31CORE v002 vs the fixed reference): the
generator in ``candidates.py`` ran **11,996,167** iterations and cost 10.3 s of
the pair's wall clock, and the identical loop in ``pseudoflat_channel.py`` walks
the same proposals again.

The rule itself is a local predicate -- two points further apart than
``min_distance`` in either axis cannot be within ``min_distance`` of each other --
so bucketing accepted points into a grid of ``min_distance`` cells and testing the
nine surrounding cells answers exactly the same question.  Ordering is preserved
because callers still scan proposals in descending significance and consult only
already-accepted points, so the accepted set is identical point for point.
"""
from __future__ import annotations

import math


class RadiusGrid:
    """Remembers accepted points and answers "is one within ``radius``?".

    Coordinates are pixel positions and are not assumed to be integral, so the
    grid uses ``floor`` rather than integer division.
    """

    __slots__ = ("_cell", "_radius_sq", "_cells")

    def __init__(self, radius: float) -> None:
        radius = float(radius)
        if not math.isfinite(radius) or radius <= 0.0:
            # A non-positive radius means "no rejection at all" in the callers'
            # original comparison (``d2 < 0`` is never true), so keep the grid
            # from dividing by zero while preserving that verdict.
            radius = 0.0
        self._cell = radius
        self._radius_sq = radius * radius
        self._cells: dict[tuple[int, int], list[tuple[float, float]]] = {}

    def add(self, x: float, y: float) -> None:
        """Record a point as accepted."""
        if self._cell <= 0.0:
            return
        key = (math.floor(float(x) / self._cell), math.floor(float(y) / self._cell))
        self._cells.setdefault(key, []).append((float(x), float(y)))

    def conflicts(self, x: float, y: float) -> bool:
        """True when an accepted point lies strictly inside ``radius``."""
        if self._radius_sq <= 0.0:
            return False
        cell = self._cell
        gx = math.floor(float(x) / cell)
        gy = math.floor(float(y) / cell)
        radius_sq = self._radius_sq
        cells = self._cells
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for px, py in cells.get((gx + dx, gy + dy), ()):
                    if (px - x) ** 2 + (py - y) ** 2 < radius_sq:
                        return True
        return False
