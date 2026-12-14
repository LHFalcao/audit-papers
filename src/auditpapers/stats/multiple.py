"""Corrections for multiple comparisons: adjusted p-values for holm, bonferroni or none.

SciPy (read at 1.18) has no function for either: `false_discovery_control` controls the
false discovery rate, which is another thing. They are written here and checked against a
published worked example in the tests (ADR-042).

Holm (step-down): with the m values sorted upwards, the adjusted value of the i-th is the
largest of ``min((m - j + 1) * p(j), 1)`` over j <= i. Bonferroni: ``min(m * p, 1)``. A
hypothesis is rejected at a level when its adjusted value is below it.
"""

from __future__ import annotations

import math
from numbers import Real

CORRECTIONS = ("holm", "bonferroni", "none")


def adjust(p_values, correction: str) -> list[float]:
    """The adjusted p-values, in the order given."""
    if correction not in CORRECTIONS:
        raise ValueError(f"unknown correction '{correction}': this code has {', '.join(CORRECTIONS)}")
    values = list(p_values)
    for value in values:
        if isinstance(value, bool) or not isinstance(value, Real) or math.isnan(value) or not 0 <= value <= 1:
            raise ValueError(f"not a p-value: {value!r}")
    values = [float(value) for value in values]
    m = len(values)
    if correction == "none":
        return values
    if correction == "bonferroni":
        return [min(m * value, 1.0) for value in values]
    adjusted, largest = [0.0] * m, 0.0
    for place, index in enumerate(sorted(range(m), key=lambda i: values[i])):
        largest = max(largest, min((m - place) * values[index], 1.0))
        adjusted[index] = largest
    return adjusted
