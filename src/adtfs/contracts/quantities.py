"""Scalar summaries shared by the contracts: Gaussian summaries, Monte Carlo estimates and datum-tagged heights.

Heights always carry their datum. The plank bottom lies one plank thickness below the reference plane (plank top), so
``h_plank_bottom = h_reference_plane - t_pl`` with ``t_pl`` = 5 mm new / 4 mm minimum in F2/F3 and 10 mm / 9 mm in F1
(KB ``vehicle-02``, ``vehicle-03``; ``docs/equations.md`` §0).
"""

from __future__ import annotations

import math
from typing import Self

from pydantic import NonNegativeFloat, PositiveInt, model_validator

from adtfs.contracts.base import ContractModel, OpenProbability, Probability
from adtfs.contracts.enums import Datum

__all__ = [
    "DatumHeight",
    "GaussianSummary",
    "HeightEstimate",
    "Interval",
    "MonteCarloEstimate",
    "ProbabilityEstimate",
    "convert_height_datum",
]


def convert_height_datum(value_m: float, source: Datum, target: Datum, plank_thickness_m: float) -> float:
    """Convert a height above the road between datums.

    Args:
        value_m: Height of the car datum above the road in ``source`` datum [m].
        source: Datum of ``value_m``.
        target: Requested datum.
        plank_thickness_m: Current plank thickness t_pl (new thickness minus wear) [m], strictly positive.

    Returns:
        The same physical height expressed in ``target`` datum [m].
    """
    if not math.isfinite(plank_thickness_m) or plank_thickness_m <= 0.0:
        raise ValueError(f"plank thickness must be finite and > 0 m, got {plank_thickness_m!r}")
    if not math.isfinite(value_m):
        raise ValueError(f"height must be finite, got {value_m!r}")
    source, target = Datum(source), Datum(target)
    if source == target:
        return value_m
    if source == Datum.REFERENCE_PLANE:
        return value_m - plank_thickness_m
    return value_m + plank_thickness_m


class GaussianSummary(ContractModel):
    """Mean and standard deviation of a scalar posterior or prior, both in the quantity's SI unit."""

    mean: float
    """Mean, in the unit of the quantity."""
    sigma: NonNegativeFloat
    """Standard deviation (>= 0), in the unit of the quantity."""


class Interval(ContractModel):
    """Closed interval [lower, upper] in the unit of the quantity."""

    lower: float
    """Lower bound, in the unit of the quantity."""
    upper: float
    """Upper bound (>= lower), in the unit of the quantity."""

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.lower > self.upper:
            raise ValueError(f"interval lower {self.lower} exceeds upper {self.upper}")
        return self


class MonteCarloEstimate(ContractModel):
    """Monte Carlo posterior expectation with its Monte Carlo standard error, in the quantity's SI unit."""

    value: float
    """Monte Carlo estimate, in the unit of the quantity."""
    mc_standard_error: NonNegativeFloat
    """Monte Carlo standard error of ``value`` (>= 0), in the unit of the quantity."""
    n_samples: PositiveInt
    """Number of Monte Carlo (posterior) samples behind the estimate."""


class ProbabilityEstimate(ContractModel):
    """Monte Carlo estimate of a probability with its Monte Carlo standard error (dimensionless)."""

    value: Probability
    """Estimated probability in [0, 1]."""
    mc_standard_error: NonNegativeFloat
    """Monte Carlo standard error of ``value`` (>= 0)."""
    n_samples: PositiveInt
    """Number of Monte Carlo (posterior) samples behind the estimate."""


class DatumHeight(ContractModel):
    """A height of a car datum above the road with an explicit datum, for thresholds and scenario values."""

    value_m: float
    """Height above the road [m]; negative values mean the datum is below the undeflected road surface."""
    datum: Datum
    """Datum the height is measured from."""

    def to_datum(self, target: Datum, plank_thickness_m: float) -> DatumHeight:
        """Return the same physical height expressed in ``target`` datum, given plank thickness t_pl [m]."""
        converted = convert_height_datum(self.value_m, self.datum, target, plank_thickness_m)
        return DatumHeight(value_m=converted, datum=target)


class HeightEstimate(ContractModel):
    """Posterior summary of a ride height or plank clearance with explicit datum."""

    mean_m: float
    """Posterior mean height above the road [m]; negative clearance means contact compression."""
    sigma_m: NonNegativeFloat
    """Posterior standard deviation [m]."""
    datum: Datum
    """Datum the height is measured from."""
    credible_level: OpenProbability | None = None
    """Credible level of ``lower_m``/``upper_m`` (for example 0.9); ``None`` when no band is given."""
    lower_m: float | None = None
    """Lower credible bound [m]."""
    upper_m: float | None = None
    """Upper credible bound [m]."""

    @model_validator(mode="after")
    def _band(self) -> Self:
        band = (self.credible_level, self.lower_m, self.upper_m)
        if any(item is None for item in band) and any(item is not None for item in band):
            raise ValueError("credible_level, lower_m and upper_m must be given together")
        if self.lower_m is not None and self.upper_m is not None and not self.lower_m <= self.upper_m:
            raise ValueError("credible band must satisfy lower_m <= upper_m")
        return self

    def to_datum(self, target: Datum, plank_thickness_m: float, plank_thickness_sigma_m: float = 0.0) -> HeightEstimate:
        """Return the estimate in ``target`` datum.

        A known plank thickness shifts mean and band. A thickness uncertainty ``plank_thickness_sigma_m`` [m] is added
        in quadrature to ``sigma_m`` when the datum changes; the credible band is then dropped because it can no longer
        be shifted exactly.
        """
        if not math.isfinite(plank_thickness_sigma_m) or plank_thickness_sigma_m < 0.0:
            raise ValueError("plank thickness sigma must be finite and >= 0 m")
        if Datum(target) == self.datum:
            return self
        mean = convert_height_datum(self.mean_m, self.datum, target, plank_thickness_m)
        sigma = math.hypot(self.sigma_m, plank_thickness_sigma_m)
        if plank_thickness_sigma_m > 0.0 or self.lower_m is None or self.upper_m is None:
            return HeightEstimate(mean_m=mean, sigma_m=sigma, datum=target)
        return HeightEstimate(
            mean_m=mean,
            sigma_m=sigma,
            datum=target,
            credible_level=self.credible_level,
            lower_m=convert_height_datum(self.lower_m, self.datum, target, plank_thickness_m),
            upper_m=convert_height_datum(self.upper_m, self.datum, target, plank_thickness_m),
        )
