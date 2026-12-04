"""Prior distributions for pack parameters, as a discriminated union on ``kind``.

A prior is expressed in the SI unit of the parameter that owns it; :class:`LogNormal` stores the mean and standard
deviation of ``ln(x)`` with ``x`` in that unit. Constructors validate their parameters; :meth:`mean`, :meth:`variance`,
:meth:`std` and :meth:`support` return closed-form summaries used by datum conversions, uncertainty propagation (for
example plank-thickness uncertainty in plank clearance) and pack audits. Sampling and densities belong to the
estimation layer, not to the contracts.

Priors used by the design (``docs/equations.md`` §2 and §5) include log-uniform hazard constants
(c0 ~ logU(1e-4, 0.1), kappa_env ~ logU(1, 100)), uniform lag constants and a spike-and-slab prior on the loop width
Delta, where Delta = 0 and Delta > 0 are nested model classes with prior mass ``pi0`` on the spike.
"""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Annotated, Final, Literal, Self

from pydantic import Field, PositiveFloat, TypeAdapter, model_validator

from adtfs.contracts.base import ContractModel, OpenProbability

__all__ = [
    "PRIOR_ADAPTER",
    "TRUNCATED_NORMAL_MIN_MASS",
    "Fixed",
    "LogNormal",
    "LogUniform",
    "Normal",
    "Prior",
    "SlabPrior",
    "SpikeAndSlab",
    "TruncatedNormal",
    "Uniform",
]

TRUNCATED_NORMAL_MIN_MASS: Final[float] = 1e-6
"""Minimum probability mass of the untruncated normal inside the truncation bounds; less is an authoring error."""

_LOG_MEAN_EXPONENT_MAX: Final[float] = 700.0
_STANDARD_NORMAL: Final = NormalDist()


def _standard_normal_mass(alpha: float, beta: float) -> float:
    """P(alpha < Z < beta) for Z ~ N(0, 1), evaluated in the tail that keeps the subtraction accurate."""
    if alpha > 0.0:
        return _STANDARD_NORMAL.cdf(-alpha) - _STANDARD_NORMAL.cdf(-beta)
    return _STANDARD_NORMAL.cdf(beta) - _STANDARD_NORMAL.cdf(alpha)


def _x_pdf(x: float) -> float:
    """x * phi(x) for the standard normal, with the limit 0 at +/- infinity."""
    return 0.0 if math.isinf(x) else x * _STANDARD_NORMAL.pdf(x)


class Fixed(ContractModel):
    """Degenerate prior: a point mass at ``value`` (the parameter is treated as known)."""

    kind: Literal["fixed"] = "fixed"
    """Discriminator."""
    value: float
    """Point value, in the parameter's SI unit."""

    def mean(self) -> float:
        """Mean of the prior, in the parameter's unit."""
        return self.value

    def variance(self) -> float:
        """Variance (0 for a point mass), in the parameter's unit squared."""
        return 0.0

    def std(self) -> float:
        """Standard deviation, in the parameter's unit."""
        return 0.0

    def support(self) -> tuple[float, float]:
        """Closed support (lower, upper), in the parameter's unit."""
        return (self.value, self.value)


class Normal(ContractModel):
    """Gaussian prior N(mu, sigma^2)."""

    kind: Literal["normal"] = "normal"
    """Discriminator."""
    mu: float
    """Mean, in the parameter's SI unit."""
    sigma: PositiveFloat
    """Standard deviation (> 0), in the parameter's SI unit."""

    def mean(self) -> float:
        """Mean of the prior, in the parameter's unit."""
        return self.mu

    def variance(self) -> float:
        """Variance sigma^2, in the parameter's unit squared."""
        return self.sigma * self.sigma

    def std(self) -> float:
        """Standard deviation sigma, in the parameter's unit."""
        return self.sigma

    def support(self) -> tuple[float, float]:
        """Support (lower, upper), in the parameter's unit."""
        return (-math.inf, math.inf)


class LogNormal(ContractModel):
    """Log-normal prior: ln(x) ~ N(mu_log, sigma_log^2) with x in the parameter's SI unit; support (0, inf)."""

    kind: Literal["lognormal"] = "lognormal"
    """Discriminator."""
    mu_log: float
    """Mean of ln(x), with x in the parameter's SI unit (dimensionless)."""
    sigma_log: PositiveFloat
    """Standard deviation of ln(x) (> 0, dimensionless)."""

    @model_validator(mode="after")
    def _finite_mean(self) -> Self:
        if self.mu_log + 0.5 * self.sigma_log**2 > _LOG_MEAN_EXPONENT_MAX:
            raise ValueError("log-normal mean overflows a float64; rescale the parameter or its unit")
        return self

    def mean(self) -> float:
        """Mean exp(mu_log + sigma_log^2 / 2), in the parameter's unit."""
        return math.exp(self.mu_log + 0.5 * self.sigma_log**2)

    def median(self) -> float:
        """Median exp(mu_log), in the parameter's unit."""
        return math.exp(self.mu_log)

    def variance(self) -> float:
        """Variance (exp(sigma_log^2) - 1) exp(2 mu_log + sigma_log^2), in the parameter's unit squared (inf on
        float64 overflow)."""
        try:
            return math.expm1(self.sigma_log**2) * math.exp(2.0 * self.mu_log + self.sigma_log**2)
        except OverflowError:
            return math.inf

    def std(self) -> float:
        """Standard deviation, in the parameter's unit."""
        return math.sqrt(self.variance())

    def support(self) -> tuple[float, float]:
        """Support (lower, upper), in the parameter's unit."""
        return (0.0, math.inf)


class Uniform(ContractModel):
    """Uniform prior on [lower, upper]."""

    kind: Literal["uniform"] = "uniform"
    """Discriminator."""
    lower: float
    """Lower bound, in the parameter's SI unit."""
    upper: float
    """Upper bound (> lower), in the parameter's SI unit."""

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if not self.lower < self.upper:
            raise ValueError(f"uniform prior needs lower < upper, got [{self.lower}, {self.upper}]")
        if not math.isfinite(self.upper - self.lower):
            raise ValueError("uniform prior width overflows a float64")
        return self

    def mean(self) -> float:
        """Mean (lower + upper) / 2, in the parameter's unit."""
        return 0.5 * self.lower + 0.5 * self.upper

    def variance(self) -> float:
        """Variance (upper - lower)^2 / 12, in the parameter's unit squared."""
        width = self.upper - self.lower
        return width * width / 12.0

    def std(self) -> float:
        """Standard deviation (upper - lower) / sqrt(12), in the parameter's unit."""
        return (self.upper - self.lower) / math.sqrt(12.0)

    def support(self) -> tuple[float, float]:
        """Closed support (lower, upper), in the parameter's unit."""
        return (self.lower, self.upper)


class LogUniform(ContractModel):
    """Log-uniform prior on [lower, upper] with 0 < lower < upper (density proportional to 1/x)."""

    kind: Literal["loguniform"] = "loguniform"
    """Discriminator."""
    lower: PositiveFloat
    """Lower bound (> 0), in the parameter's SI unit."""
    upper: PositiveFloat
    """Upper bound (> lower), in the parameter's SI unit."""

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if not self.lower < self.upper:
            raise ValueError(f"log-uniform prior needs 0 < lower < upper, got [{self.lower}, {self.upper}]")
        return self

    def mean(self) -> float:
        """Mean (upper - lower) / ln(upper / lower), in the parameter's unit."""
        return (self.upper - self.lower) / (math.log(self.upper) - math.log(self.lower))

    def variance(self) -> float:
        """Variance E[x^2] - mean^2 with E[x^2] = (upper^2 - lower^2) / (2 ln(upper / lower)), in the unit squared."""
        log_ratio = math.log(self.upper) - math.log(self.lower)
        mean = (self.upper - self.lower) / log_ratio
        return max(mean * (0.5 * (self.upper + self.lower) - mean), 0.0)

    def std(self) -> float:
        """Standard deviation, in the parameter's unit."""
        return math.sqrt(self.variance())

    def support(self) -> tuple[float, float]:
        """Closed support (lower, upper), in the parameter's unit."""
        return (self.lower, self.upper)


class TruncatedNormal(ContractModel):
    """Normal N(mu, sigma^2) truncated to [lower, upper]; at least one bound is required.

    The truncation interval must hold at least :data:`TRUNCATED_NORMAL_MIN_MASS` of the untruncated normal.
    """

    kind: Literal["truncated_normal"] = "truncated_normal"
    """Discriminator."""
    mu: float
    """Location of the untruncated normal, in the parameter's SI unit."""
    sigma: PositiveFloat
    """Scale (> 0) of the untruncated normal, in the parameter's SI unit."""
    lower: float | None = None
    """Lower truncation bound, in the parameter's SI unit; ``None`` means unbounded below."""
    upper: float | None = None
    """Upper truncation bound, in the parameter's SI unit; ``None`` means unbounded above."""

    @model_validator(mode="after")
    def _bounds(self) -> Self:
        if self.lower is None and self.upper is None:
            raise ValueError("truncated normal needs at least one bound; use Normal for an untruncated prior")
        if self.lower is not None and self.upper is not None and not self.lower < self.upper:
            raise ValueError(f"truncated normal needs lower < upper, got [{self.lower}, {self.upper}]")
        mass = self.mass()
        if not mass >= TRUNCATED_NORMAL_MIN_MASS:
            raise ValueError(
                f"truncation bounds keep only {mass:.3g} of the normal's mass (< {TRUNCATED_NORMAL_MIN_MASS:g})"
            )
        return self

    def _standardized_bounds(self) -> tuple[float, float]:
        alpha = -math.inf if self.lower is None else (self.lower - self.mu) / self.sigma
        beta = math.inf if self.upper is None else (self.upper - self.mu) / self.sigma
        return alpha, beta

    def mass(self) -> float:
        """Probability mass of the untruncated normal inside the bounds (dimensionless)."""
        alpha, beta = self._standardized_bounds()
        return _standard_normal_mass(alpha, beta)

    def mean(self) -> float:
        """Mean mu + sigma (phi(alpha) - phi(beta)) / Z, in the parameter's unit."""
        alpha, beta = self._standardized_bounds()
        numerator = _STANDARD_NORMAL.pdf(alpha) - _STANDARD_NORMAL.pdf(beta)
        mean = self.mu + self.sigma * numerator / self.mass()
        low, high = self.support()
        return min(max(mean, low), high)

    def variance(self) -> float:
        """Variance sigma^2 [1 + (alpha phi(alpha) - beta phi(beta)) / Z - ((phi(alpha) - phi(beta)) / Z)^2], in the
        parameter's unit squared, clipped to [0, (upper - lower)^2 / 4]."""
        alpha, beta = self._standardized_bounds()
        mass = self.mass()
        shift = (_STANDARD_NORMAL.pdf(alpha) - _STANDARD_NORMAL.pdf(beta)) / mass
        factor = 1.0 + (_x_pdf(alpha) - _x_pdf(beta)) / mass - shift * shift
        variance = max(self.sigma * self.sigma * factor, 0.0)
        low, high = self.support()
        return min(variance, 0.25 * (high - low) ** 2)

    def std(self) -> float:
        """Standard deviation, in the parameter's unit."""
        return math.sqrt(self.variance())

    def support(self) -> tuple[float, float]:
        """Support (lower, upper), in the parameter's unit."""
        return (
            -math.inf if self.lower is None else self.lower,
            math.inf if self.upper is None else self.upper,
        )


SlabPrior = Annotated[Normal | LogNormal | Uniform | LogUniform | TruncatedNormal, Field(discriminator="kind")]
"""Continuous priors allowed as the slab of :class:`SpikeAndSlab` (no point masses, no nesting)."""


class SpikeAndSlab(ContractModel):
    """Mixture of a point mass at ``spike_value`` (probability ``pi0``) and a continuous slab (probability 1 - pi0).

    Used for nested model classes such as loop width Delta = 0 versus Delta > 0 (``docs/equations.md`` §5).
    """

    kind: Literal["spike_and_slab"] = "spike_and_slab"
    """Discriminator."""
    pi0: OpenProbability
    """Prior probability of the spike, strictly inside (0, 1)."""
    spike_value: float = 0.0
    """Location of the point mass, in the parameter's SI unit."""
    slab: SlabPrior
    """Continuous slab prior, in the parameter's SI unit."""

    def mean(self) -> float:
        """Mixture mean pi0 * spike_value + (1 - pi0) * mean(slab), in the parameter's unit."""
        return self.pi0 * self.spike_value + (1.0 - self.pi0) * self.slab.mean()

    def variance(self) -> float:
        """Mixture variance pi0 (1 - pi0) (spike_value - mean(slab))^2 + (1 - pi0) var(slab), in the unit squared."""
        gap = self.spike_value - self.slab.mean()
        return self.pi0 * (1.0 - self.pi0) * gap * gap + (1.0 - self.pi0) * self.slab.variance()

    def std(self) -> float:
        """Standard deviation, in the parameter's unit."""
        return math.sqrt(self.variance())

    def support(self) -> tuple[float, float]:
        """Support (lower, upper) of the mixture, in the parameter's unit."""
        low, high = self.slab.support()
        return (min(low, self.spike_value), max(high, self.spike_value))


Prior = Annotated[
    Fixed | Normal | LogNormal | Uniform | LogUniform | TruncatedNormal | SpikeAndSlab,
    Field(discriminator="kind"),
]
"""Discriminated union of every prior family, keyed by ``kind``."""

PRIOR_ADAPTER: Final[
    TypeAdapter[Fixed | Normal | LogNormal | Uniform | LogUniform | TruncatedNormal | SpikeAndSlab]
] = TypeAdapter(Prior)
"""Validates and serializes a bare prior (for example from a YAML fragment) and exports its JSON schema."""
