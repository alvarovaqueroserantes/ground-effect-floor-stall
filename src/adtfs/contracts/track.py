"""Track-twin lookup result at one arc length: geometry, curvature, grade, widths, kerbs, bumps, roughness and sigma.

Sign conventions (``docs/equations.md`` §1-2):

- ``x_m``, ``y_m``: circuit-local planar coordinates of the reference line; ``z_m``: elevation, positive up [m].
- ``kappa_h_per_m``: horizontal curvature, positive for left turns, so a_y = v^2 kappa_h is positive to the left
  (ISO 8855 y left).
- ``kappa_v_per_m``: vertical curvature, positive in sags (compression), so n_z = g cos(gamma) + v^2 kappa_v; normal
  acceleration on a curved surface is kappa_n v^2 (KB ``track-10``); source figures must be mapped to
  compression-positive (KB ``track-11``).
- ``grade_rad``: road grade angle gamma, positive uphill in the direction of increasing s.
- Widths are distances from the reference line to the left and right track edges (TUMFTM ``w_tr_left_m``,
  ``w_tr_right_m``; KB ``track-01``).

Excitation layers:

- kerbs: FIM baselines (0 to +25 mm sawtooth and 0/-25 mm blocks, 0.8 m blocks, 1 m wide, 12 m ramps; KB ``track-15``)
  with a wider unverified height prior (KB ``track-16``);
- bumps: located raised-cosine bumps b = (A/2)(1 - cos(2 pi (s - s_k) / L_k));
- roughness: ISO 8608 G_d(n) = G_d(n0) (n/n0)^-w with n0 = 0.1 cycles/m (KB ``track-17``); the waviness w differs from
  the default 2 on real roads (KB ``track-18``).

Bump maps belong to a surface epoch because resurfacing changes them (KB ``track-22``).
"""

from __future__ import annotations

from typing import Final, Self

from pydantic import NonNegativeFloat, PositiveFloat, model_validator

from adtfs.contracts.base import ContractDocument, ContractModel, Identifier, NonEmptyStr, Probability
from adtfs.contracts.enums import KerbProfile, TrackSide
from adtfs.contracts.parameters import ensure_unique_values
from adtfs.contracts.quantities import GaussianSummary

__all__ = [
    "ISO8608_REFERENCE_SPATIAL_FREQUENCY_PER_M",
    "BumpFeature",
    "KerbSegment",
    "RoughnessParameters",
    "TrackLookupResult",
]

ISO8608_REFERENCE_SPATIAL_FREQUENCY_PER_M: Final[float] = 0.1
"""ISO 8608 reference spatial frequency n0 = 0.1 cycles/m (KB ``track-17``)."""


def _check_interval(owner: str, start: float, end: float, lap_length_m: float | None) -> None:
    if lap_length_m is not None and (start > lap_length_m or end > lap_length_m):
        raise ValueError(f"{owner}: s bounds exceed the lap length {lap_length_m} m")
    if start == end:
        raise ValueError(f"{owner}: empty s interval")
    if start > end and lap_length_m is None:
        raise ValueError(f"{owner}: s_start > s_end is only allowed across the start line when lap_length_m is known")


class KerbSegment(ContractModel):
    """A kerb on one side of the track over an arc-length interval; ``s_start_m > s_end_m`` wraps across the line."""

    segment_id: Identifier
    """Kerb segment id, unique within the circuit epoch."""
    side: TrackSide
    """Track side of the kerb."""
    s_start_m: NonNegativeFloat
    """Arc length where the kerb starts [m]."""
    s_end_m: NonNegativeFloat
    """Arc length where the kerb ends [m]."""
    s_sigma_m: NonNegativeFloat = 0.0
    """Standard deviation of the kerb location along s [m]."""
    profile: KerbProfile
    """Kerb profile family."""
    height_m: GaussianSummary
    """Kerb height amplitude [m], positive magnitude (negative kerbs drop by this amount)."""
    block_pitch_m: PositiveFloat | None = None
    """Block length of ripple kerbs [m] (0.8 m for FIM baselines)."""
    width_m: PositiveFloat | None = None
    """Kerb width [m] (1 m for FIM baselines)."""
    ramp_length_m: NonNegativeFloat | None = None
    """End-ramp length [m] (12 m for FIM baselines)."""
    use_probability: Probability
    """Probability pi_k(s) that a car uses the kerb on a lap (u_k ~ Bernoulli(pi_k))."""
    lap_length_m: PositiveFloat | None = None
    """Lap length [m], required for kerbs that wrap across the start line."""

    @model_validator(mode="after")
    def _interval(self) -> Self:
        if self.height_m.mean < 0.0:
            raise ValueError(f"kerb {self.segment_id!r}: height amplitude must be a non-negative magnitude")
        _check_interval(f"kerb {self.segment_id!r}", self.s_start_m, self.s_end_m, self.lap_length_m)
        return self


class BumpFeature(ContractModel):
    """A located raised-cosine bump b(s) = (A/2)(1 - cos(2 pi (s - s_k)/L_k)) for s_k <= s <= s_k + L_k."""

    bump_id: Identifier
    """Bump id, unique within the circuit epoch."""
    s_start_m: NonNegativeFloat
    """Arc length s_k where the bump starts [m]."""
    s_start_sigma_m: NonNegativeFloat = 0.0
    """Standard deviation of s_k [m]."""
    length_m: GaussianSummary
    """Bump length L_k [m]."""
    amplitude_m: GaussianSummary
    """Peak amplitude A [m]; negative for a dip."""

    @model_validator(mode="after")
    def _length(self) -> Self:
        if not self.length_m.mean > 0.0:
            raise ValueError(f"bump {self.bump_id!r}: length must be positive")
        return self


class RoughnessParameters(ContractModel):
    """ISO 8608 displacement PSD parameters of the residual stationary roughness.

    The reference spatial frequency is fixed at n0 = :data:`ISO8608_REFERENCE_SPATIAL_FREQUENCY_PER_M` = 0.1 cycles/m.
    """

    gd_n0_m3: GaussianSummary
    """Displacement PSD level G_d(n0) [m^3]; mean must be positive."""
    waviness: GaussianSummary
    """Waviness exponent w (dimensionless); mean must be positive."""

    @model_validator(mode="after")
    def _positive(self) -> Self:
        if not self.gd_n0_m3.mean > 0.0 or not self.waviness.mean > 0.0:
            raise ValueError("roughness G_d(n0) and waviness must have positive means")
        return self


class TrackLookupResult(ContractDocument):
    """Track-twin lookup at arc length ``s_m`` for one circuit surface epoch; every estimate carries its sigma."""

    circuit_id: Identifier
    """Circuit identifier."""
    surface_epoch: NonEmptyStr
    """Surface epoch (e.g. resurfacing year) the excitation layers belong to."""
    lap_length_m: PositiveFloat
    """Reference-line lap length [m]."""
    s_m: NonNegativeFloat
    """Queried arc length along the reference line [m], in [0, lap_length_m)."""
    x_m: GaussianSummary
    """Reference-line x coordinate in the circuit frame [m]."""
    y_m: GaussianSummary
    """Reference-line y coordinate in the circuit frame [m]."""
    z_m: GaussianSummary
    """Elevation, positive up [m]."""
    kappa_h_per_m: GaussianSummary
    """Horizontal curvature, positive for left turns [1/m]."""
    kappa_v_per_m: GaussianSummary
    """Vertical curvature, positive in sags (compression) [1/m]."""
    grade_rad: GaussianSummary
    """Road grade angle, positive uphill [rad]."""
    width_left_m: GaussianSummary
    """Distance from the reference line to the left track edge [m]."""
    width_right_m: GaussianSummary
    """Distance from the reference line to the right track edge [m]."""
    kerbs: tuple[KerbSegment, ...] = ()
    """Kerb segments covering ``s_m`` (or inside the lookup window)."""
    bumps: tuple[BumpFeature, ...] = ()
    """Located bumps covering ``s_m`` (or inside the lookup window)."""
    roughness: RoughnessParameters
    """Residual stationary roughness parameters at ``s_m``."""

    @model_validator(mode="after")
    def _consistency(self) -> Self:
        if not self.s_m < self.lap_length_m:
            raise ValueError("s_m must lie in [0, lap_length_m)")
        if self.width_left_m.mean < 0.0 or self.width_right_m.mean < 0.0:
            raise ValueError("track widths are non-negative distances")
        ensure_unique_values((kerb.segment_id for kerb in self.kerbs), "kerb segment ids")
        ensure_unique_values((bump.bump_id for bump in self.bumps), "bump ids")
        for kerb in self.kerbs:
            if kerb.s_start_m > self.lap_length_m or kerb.s_end_m > self.lap_length_m:
                raise ValueError(f"kerb {kerb.segment_id!r} lies beyond the lap length")
            if kerb.lap_length_m is not None and kerb.lap_length_m != self.lap_length_m:
                raise ValueError(f"kerb {kerb.segment_id!r} was located on a different lap length")
        return self
