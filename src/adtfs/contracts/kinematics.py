"""Kinematic posterior spec: layout and metadata of the stored L2 posterior (``docs/equations.md`` §1).

State k = [s, v, a, j, b_ax, b_ay, b_nz]: arc length, speed, longitudinal acceleration, jerk (Ornstein-Uhlenbeck) and
OU input-bias states. Team logs localized by wheel-speed odometry add the rolling-radius bias state ``eps_r``
(s_dot = v_ws (1 + eps_R)). Derived loads a_y = v^2 kappa_h and n_z = g cos(gamma) + v^2 kappa_v are stored with their
delta-method sigma. The posterior is evaluated at native asynchronous time stamps or on a uniform grid; public streams
are uneven with ~40 ms quantized intervals (KB ``telemetry-07``), so the filter always uses actual dt. Content above the
input Nyquist frequency (~1.85 Hz at ~3.7 Hz, KB ``telemetry-06``, ``telemetry-24``) is model-generated.

Posterior Parquet columns: ``t_ns``; ``<state>_mean`` per state; packed lower-triangular covariance
``cov_<i>_<j>`` (row-major, i >= j); ``<load>_mean`` and ``<load>_sigma`` per derived load.
"""

from __future__ import annotations

from typing import Final, Literal, Self

from pydantic import Field, PositiveFloat, model_validator

from adtfs.contracts.base import ContractDocument, ContractModel, Identifier, NonEmptyStr, SIUnit
from adtfs.contracts.enums import (
    DataTier,
    EvidenceGrade,
    LocalizationSource,
    PosteriorKind,
    TimeGrid,
    check_grade_within_tier,
)
from adtfs.contracts.parameters import ensure_unique_values
from adtfs.contracts.quantities import GaussianSummary

__all__ = [
    "BASE_KINEMATIC_STATE",
    "DERIVED_LOADS",
    "ROLLING_RADIUS_BIAS_STATE",
    "KinematicPosteriorSpec",
    "StateComponent",
]

BASE_KINEMATIC_STATE: Final[tuple[tuple[str, str], ...]] = (
    ("s", "m"),
    ("v", "m/s"),
    ("a", "m/s^2"),
    ("j", "m/s^3"),
    ("b_ax", "m/s^2"),
    ("b_ay", "m/s^2"),
    ("b_nz", "m/s^2"),
)
"""Base kinematic state components (name, SI unit) in filter order."""

ROLLING_RADIUS_BIAS_STATE: Final[tuple[str, str]] = ("eps_r", "1")
"""Optional odometry rolling-radius bias state (dimensionless), only with wheel-speed localization."""

DERIVED_LOADS: Final[tuple[tuple[str, str], ...]] = (("a_y", "m/s^2"), ("n_z", "m/s^2"))
"""Derived loads (name, SI unit): lateral acceleration v^2 kappa_h and normal load g cos(gamma) + v^2 kappa_v."""


class StateComponent(ContractModel):
    """Name and SI unit of one stored posterior component."""

    name: Identifier
    """Component name (column stem)."""
    unit: SIUnit
    """SI unit."""


class KinematicPosteriorSpec(ContractDocument):
    """Sidecar describing a stored kinematic posterior for one session and car."""

    session_id: NonEmptyStr
    """Session identifier of the input stream frame."""
    data_tier: DataTier
    """Observation tier of the inputs."""
    synthetic: bool
    """True when the inputs are synthetic (truth-simulator or otherwise generated) data."""
    grade: EvidenceGrade
    """Evidence grade of the posterior (capped by the tier; synthetic data never claims grade A)."""
    posterior: PosteriorKind
    """Causal filtered or smoothed (RTS) posterior."""
    time_grid: TimeGrid
    """Native asynchronous sample times or a uniform grid."""
    uniform_rate_hz: PositiveFloat | None = None
    """Rate of the uniform grid [Hz]; required for ``uniform`` and forbidden otherwise."""
    time_column: Literal["t_ns"] = "t_ns"
    """Time column (int64 UTC nanoseconds)."""
    state: tuple[StateComponent, ...] = Field(min_length=len(BASE_KINEMATIC_STATE))
    """Stored state components: the base state in order, optionally followed by ``eps_r``."""
    derived_loads: tuple[StateComponent, ...]
    """Derived loads: exactly ``a_y`` and ``n_z`` in m/s^2."""
    covariance_layout: Literal["packed_lower_row_major"] = "packed_lower_row_major"
    """Covariance storage: lower triangle, row-major, columns ``cov_<i>_<j>`` with i >= j."""
    localization_sources: tuple[LocalizationSource, ...] = Field(min_length=1)
    """Localization operators that fed the arc-length measurements."""
    input_nyquist_hz: PositiveFloat | None
    """Nyquist frequency of the kinematic inputs [Hz]; ``None`` for prior-predictive (simulated) kinematics."""
    car_position_offset_s: GaussianSummary | None = None
    """Estimated time offset between car and position streams [s] (public F1 inputs)."""
    notes: str = ""
    """Free-text notes."""

    @model_validator(mode="after")
    def _consistency(self) -> Self:
        check_grade_within_tier(self.grade, self.data_tier, self.synthetic)
        ensure_unique_values((loc.value for loc in self.localization_sources), "localization sources")
        stored = tuple((component.name, component.unit) for component in self.state)
        base = len(BASE_KINEMATIC_STATE)
        if stored[:base] != BASE_KINEMATIC_STATE:
            raise ValueError(f"state must start with the base kinematic state {BASE_KINEMATIC_STATE}")
        extra = stored[base:]
        if extra not in ((), (ROLLING_RADIUS_BIAS_STATE,)):
            raise ValueError(f"only {ROLLING_RADIUS_BIAS_STATE} may follow the base state")
        if extra and LocalizationSource.WHEEL_SPEED not in self.localization_sources:
            raise ValueError("the rolling-radius bias state requires wheel_speed localization")
        if tuple((load.name, load.unit) for load in self.derived_loads) != DERIVED_LOADS:
            raise ValueError(f"derived_loads must be exactly {DERIVED_LOADS}")
        if (self.time_grid is TimeGrid.UNIFORM) != (self.uniform_rate_hz is not None):
            raise ValueError("uniform_rate_hz is required for a uniform grid and forbidden for native time stamps")
        return self

    @property
    def state_dimension(self) -> int:
        """Number of state components n."""
        return len(self.state)

    def covariance_columns(self) -> tuple[str, ...]:
        """Packed covariance column names ``cov_<i>_<j>`` (i >= j, row-major), n (n + 1) / 2 of them."""
        n = self.state_dimension
        return tuple(f"cov_{i}_{j}" for i in range(n) for j in range(i + 1))

    def column_names(self) -> tuple[str, ...]:
        """All posterior Parquet columns in order."""
        means = tuple(f"{component.name}_mean" for component in self.state)
        loads = tuple(f"{load.name}_{suffix}" for load in self.derived_loads for suffix in ("mean", "sigma"))
        return (self.time_column, *means, *self.covariance_columns(), *loads)
