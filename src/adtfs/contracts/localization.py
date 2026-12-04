"""Localization posterior spec: layout and metadata of a stored arc-length posterior (L1b, ``docs/architecture.md`` §2).

T0 localization projects public positions onto the track twin; team logs carry no GPS (F2 TR Art. 8.4.2 as verified in
``docs/architecture.md`` "Revision notes" item 5) and localize by wheel-speed odometry (s_dot = v_ws (1 + eps_R)), lap
beacon resets and map-matching of the a_y / v^2 curvature and elevation signature (HMM or particle filter over s).
Public event positions carry at least +/-10-20 m uncertainty (KB ``telemetry-12``). Map-matching can be ambiguous on
symmetric circuits and an unknown start is uniform over the lap, so the posterior may be multimodal: it is stored as a
single Gaussian, a Gaussian mixture or a weighted particle cloud summarized by modes.

Arc length s is circular on [0, lap_length_m). Posterior Parquet columns, one row per epoch:

- ``t_ns`` (int64 UTC ns); ``s_mean_m`` (circular mean); ``sigma_s_m``; ``s_lower_m`` and ``s_upper_m`` (credible
  bounds at ``credible_level``; ``s_lower_m > s_upper_m`` means the interval wraps across the start line);
  ``n_modes`` (int64) and ``ambiguous`` (bool: more than one mode above ``mode_weight_floor``);
- with ``rolling_radius_bias``: ``eps_r_mean`` and ``eps_r_sigma`` (dimensionless);
- for ``particles``: ``ess`` (effective sample size);
- for ``gaussian_mixture`` and ``particles``: ``mode_<k>_weight``, ``mode_<k>_s_m`` and ``mode_<k>_sigma_m`` for
  k < ``max_modes`` (null when fewer modes are present).

``sigma_s_m`` is the circular standard deviation of the whole posterior, (L / 2 pi) sqrt(-2 ln R) with R the mean
resultant length of the posterior on the lap circle, so multimodal ambiguity inflates it; G2 calibrates it (coverage
0.85-0.95, ``docs/validation_gates.md``). Stored particle clouds use a separate long table with columns ``t_ns``,
``particle_index`` (int64), ``s_m``, ``log_weight`` and, with ``rolling_radius_bias``, ``eps_r``.
"""

from __future__ import annotations

from typing import Final, Literal, Self

from pydantic import Field, PositiveFloat, PositiveInt, model_validator

from adtfs.contracts.base import ContractDocument, Identifier, NonEmptyStr, OpenProbability
from adtfs.contracts.enums import (
    ArcLengthInitialization,
    DataTier,
    EvidenceGrade,
    LocalizationRepresentation,
    LocalizationSource,
    PosteriorKind,
    TimeGrid,
    check_grade_within_tier,
)
from adtfs.contracts.parameters import ensure_unique_values

__all__ = ["LOCALIZATION_SUMMARY_COLUMNS", "PARTICLE_COLUMNS", "LocalizationPosterior"]

LOCALIZATION_SUMMARY_COLUMNS: Final[tuple[tuple[str, str], ...]] = (
    ("t_ns", "int64"),
    ("s_mean_m", "float64"),
    ("sigma_s_m", "float64"),
    ("s_lower_m", "float64"),
    ("s_upper_m", "float64"),
    ("n_modes", "int64"),
    ("ambiguous", "bool"),
)
"""Summary columns present for every representation, ``(name, dtype)`` in order."""

PARTICLE_COLUMNS: Final[tuple[tuple[str, str], ...]] = (
    ("t_ns", "int64"),
    ("particle_index", "int64"),
    ("s_m", "float64"),
    ("log_weight", "float64"),
)
"""Columns of a stored particle table, ``(name, dtype)`` in order (``eps_r`` follows with rolling-radius bias)."""


class LocalizationPosterior(ContractDocument):
    """Sidecar describing a stored arc-length localization posterior for one session and car."""

    session_id: NonEmptyStr
    """Session identifier of the input stream frame."""
    circuit_id: Identifier
    """Circuit identifier of the track twin the arc length refers to."""
    lap_length_m: PositiveFloat
    """Reference-line lap length L [m]; s is circular on [0, L)."""
    data_tier: DataTier
    """Observation tier of the inputs."""
    synthetic: bool
    """True when the inputs are synthetic (truth-simulator or otherwise generated) data."""
    grade: EvidenceGrade
    """Evidence grade of the posterior (capped by the tier; synthetic data never claims grade A)."""
    posterior: PosteriorKind
    """Causal filtered or smoothed posterior."""
    time_grid: TimeGrid
    """Native asynchronous sample times or a uniform grid."""
    uniform_rate_hz: PositiveFloat | None = None
    """Rate of the uniform grid [Hz]; required for ``uniform`` and forbidden otherwise."""
    time_column: Literal["t_ns"] = "t_ns"
    """Time column (int64 UTC nanoseconds)."""
    localization_sources: tuple[LocalizationSource, ...] = Field(min_length=1)
    """Localization operators that fed the posterior; unique."""
    initialization: ArcLengthInitialization
    """Known start or unknown start (prior uniform over the lap)."""
    representation: LocalizationRepresentation
    """Stored representation: single Gaussian, Gaussian mixture or particles."""
    max_modes: PositiveInt = 1
    """Number of stored mode column groups; exactly 1 for ``gaussian``."""
    mode_weight_floor: OpenProbability | None = None
    """Weight below which a mode is not counted in ``n_modes``; required for mixtures and particles, forbidden for a
    single Gaussian."""
    n_particles: PositiveInt | None = None
    """Particle count; required for ``particles`` (at least ``max_modes``) and forbidden otherwise."""
    particles_stored: bool = False
    """True when the full weighted particle cloud is stored in a separate table (``particles`` only)."""
    credible_level: OpenProbability
    """Credible level of ``s_lower_m`` / ``s_upper_m`` (e.g. 0.9)."""
    rolling_radius_bias: bool = False
    """True when the odometry rolling-radius bias eps_r is estimated and stored (requires wheel-speed localization)."""
    notes: str = ""
    """Free-text notes."""

    @model_validator(mode="after")
    def _consistency(self) -> Self:
        check_grade_within_tier(self.grade, self.data_tier, self.synthetic)
        ensure_unique_values((source.value for source in self.localization_sources), "localization sources")
        if (self.time_grid is TimeGrid.UNIFORM) != (self.uniform_rate_hz is not None):
            raise ValueError("uniform_rate_hz is required for a uniform grid and forbidden for native time stamps")
        representation = self.representation
        if representation is LocalizationRepresentation.GAUSSIAN:
            if self.max_modes != 1 or self.mode_weight_floor is not None:
                raise ValueError("a single-Gaussian posterior has max_modes 1 and no mode_weight_floor")
            if self.initialization is ArcLengthInitialization.UNKNOWN_START:
                raise ValueError(
                    "an unknown start is uniform over the lap and cannot be stored as a single Gaussian; use "
                    "gaussian_mixture or particles"
                )
        elif self.mode_weight_floor is None:
            raise ValueError(f"a {representation} posterior needs mode_weight_floor")
        if (representation is LocalizationRepresentation.PARTICLES) != (self.n_particles is not None):
            raise ValueError("n_particles is required for, and only for, a particle posterior")
        if self.n_particles is not None and self.n_particles < self.max_modes:
            raise ValueError("n_particles must be at least max_modes")
        if self.particles_stored and representation is not LocalizationRepresentation.PARTICLES:
            raise ValueError("particles_stored is only meaningful for a particle posterior")
        if self.rolling_radius_bias and LocalizationSource.WHEEL_SPEED not in self.localization_sources:
            raise ValueError("the rolling-radius bias eps_r requires wheel_speed localization")
        return self

    @property
    def multimodal(self) -> bool:
        """True when the representation can hold more than one mode."""
        return self.representation is not LocalizationRepresentation.GAUSSIAN

    def expected_columns(self) -> tuple[tuple[str, str], ...]:
        """Ordered ``(column, dtype)`` pairs of the posterior table."""
        columns = list(LOCALIZATION_SUMMARY_COLUMNS)
        if self.rolling_radius_bias:
            columns += [("eps_r_mean", "float64"), ("eps_r_sigma", "float64")]
        if self.representation is LocalizationRepresentation.PARTICLES:
            columns.append(("ess", "float64"))
        if self.multimodal:
            for k in range(self.max_modes):
                columns += [(f"mode_{k}_{stem}", "float64") for stem in ("weight", "s_m", "sigma_m")]
        return tuple(columns)

    def expected_particle_columns(self) -> tuple[tuple[str, str], ...]:
        """Ordered ``(column, dtype)`` pairs of the stored particle table; empty when particles are not stored."""
        if not self.particles_stored:
            return ()
        extra = (("eps_r", "float64"),) if self.rolling_radius_bias else ()
        return (*PARTICLE_COLUMNS, *extra)
