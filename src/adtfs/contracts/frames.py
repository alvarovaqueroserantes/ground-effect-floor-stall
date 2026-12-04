"""Coordinate frames used by the contracts.

Internal frame: ISO 8855 vehicle axes, x forward, y left, z up (``CLAUDE.md``). FIA regulation frame: X rearward,
Y to the car's right, Z up with Z = 0 on the reference plane (F2 TR Art. 2.13.1, as verified in
``docs/architecture.md`` §5 item 12). FIA X is measured from a named transverse datum plane (``XA``, ``XF``, ``XR``);
regulations quote positions such as "XF=480 to XR=-434" (KB ``vehicle-03``). The conversion is
``x = x0 - X``, ``y = -Y``, ``z = Z``, where ``x0`` is the ISO x coordinate of the datum plane.

The audited F2/F3 texts do not define where X_F and X_R originate. ADR-0015 assumes the front and rear axle centre
lines until a Dallara manual or the FIA confirms them, so a datum placement is a :class:`ParameterSpec` with a status
and a prior, never a bare float. Positions that depend on an assumed placement carry at least its uncertainty
(:func:`check_position_uncertainty`).
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, Final, Self

from pydantic import model_validator

from adtfs.contracts.base import ContractModel, NonEmptyStr
from adtfs.contracts.enums import FiaLongitudinalDatum, ParameterStatus
from adtfs.contracts.parameters import ParameterSpec
from adtfs.contracts.priors import Normal

__all__ = [
    "FIA_DATUM_ASSUMPTION_ADR",
    "FIA_DATUM_ASSUMPTION_MIN_SIGMA_M",
    "FiaFrameConversion",
    "FiaPoint",
    "IsoPoint",
    "check_position_uncertainty",
    "datum_origin_parameter_name",
]

FIA_DATUM_ASSUMPTION_ADR: Final[str] = "ADR-0015"
"""ADR that assumes the X_F / X_R origins at the front and rear axle centre lines."""
FIA_DATUM_ASSUMPTION_MIN_SIGMA_M: Final[float] = 0.05
"""Minimum 1-sigma longitudinal uncertainty [m] of every position citing ADR-0015 (decision 2: +/-50 mm, 1 sigma)."""

_SIGMA_TOLERANCE_M: Final[float] = 1e-12
_ASSUMPTION_STATUSES: Final[frozenset[ParameterStatus]] = frozenset(
    {ParameterStatus.ESTIMATED, ParameterStatus.PLACEHOLDER}
)
_LEGACY_ORIGIN_FIELDS: Final[tuple[str, ...]] = ("xa_origin_x_m", "xf_origin_x_m", "xr_origin_x_m")


def datum_origin_parameter_name(datum: FiaLongitudinalDatum) -> str:
    """Required parameter name of the ISO x placement of ``datum``, e.g. ``xf_origin_x``."""
    return f"{FiaLongitudinalDatum(datum).value.lower()}_origin_x"


def check_position_uncertainty(spec: ParameterSpec, owner: str) -> None:
    """Raise ``ValueError`` when a longitudinal position spec understates its assumption-dependent uncertainty.

    - the position is a length in ``m`` without a vertical datum;
    - an ``estimated`` or ``placeholder`` position carries a non-degenerate prior;
    - a position citing :data:`FIA_DATUM_ASSUMPTION_ADR` is ``estimated`` with a Normal prior whose sigma is at least
      :data:`FIA_DATUM_ASSUMPTION_MIN_SIGMA_M` (ADR-0015 decision 2).
    """
    if spec.unit != "m" or spec.datum is not None:
        raise ValueError(f"{owner}: a longitudinal position is a length in 'm' without a vertical datum")
    if spec.status in _ASSUMPTION_STATUSES and spec.is_point_mass:
        raise ValueError(
            f"{owner}: an {spec.status} position must carry a non-degenerate prior, not an exact value "
            f"(ADR-0015 decision 2)"
        )
    if FIA_DATUM_ASSUMPTION_ADR in spec.adr_refs:
        prior = spec.effective_prior
        if spec.status is not ParameterStatus.ESTIMATED:
            raise ValueError(f"{owner}: a position citing {FIA_DATUM_ASSUMPTION_ADR} must have status 'estimated'")
        if not isinstance(prior, Normal) or prior.sigma < FIA_DATUM_ASSUMPTION_MIN_SIGMA_M - _SIGMA_TOLERANCE_M:
            raise ValueError(
                f"{owner}: a position citing {FIA_DATUM_ASSUMPTION_ADR} needs a Normal prior with sigma >= "
                f"{FIA_DATUM_ASSUMPTION_MIN_SIGMA_M} m"
            )


class IsoPoint(ContractModel):
    """Point in the ISO 8855 vehicle frame (x forward, y left, z up), metres."""

    x_m: float
    """Longitudinal coordinate, positive forward [m]."""
    y_m: float
    """Lateral coordinate, positive to the left [m]."""
    z_m: float
    """Vertical coordinate, positive up; z = 0 on the reference plane [m]."""


class FiaPoint(ContractModel):
    """Point in the FIA regulation frame (X rearward, Y to the car's right, Z up), metres."""

    x_datum: FiaLongitudinalDatum
    """Transverse datum plane from which ``x_m`` is measured."""
    x_m: float
    """FIA X coordinate from ``x_datum``, positive rearward [m]."""
    y_m: float
    """FIA Y coordinate, positive to the car's right [m]."""
    z_m: float = 0.0
    """FIA Z coordinate above the reference plane [m]."""


class FiaFrameConversion(ContractModel):
    """Placement of the FIA datum planes in the ISO 8855 frame of a vehicle pack.

    Each placed datum is a parameter named ``xa_origin_x``, ``xf_origin_x`` or ``xr_origin_x`` holding the ISO x
    coordinate [m] of the plane with its status, prior and sources. Conversions use the nominal placement; consumers
    that propagate uncertainty sample the placement prior once per datum (positions measured from one datum share its
    error).
    """

    origin_description: NonEmptyStr
    """Where the ISO origin lies, e.g. front wheel centre-line plane x car centre plane x reference plane, and which
    datum origins are assumed."""
    xa_origin: ParameterSpec | None = None
    """ISO x placement of the FIA ``XA`` datum plane [m] (name ``xa_origin_x``); ``None`` when not placed."""
    xf_origin: ParameterSpec | None = None
    """ISO x placement of the FIA ``XF`` datum plane [m] (name ``xf_origin_x``); ``None`` when not placed."""
    xr_origin: ParameterSpec | None = None
    """ISO x placement of the FIA ``XR`` datum plane [m] (name ``xr_origin_x``); ``None`` when not placed."""

    @model_validator(mode="before")
    @classmethod
    def _legacy_fields(cls, data: Any) -> Any:
        if isinstance(data, dict):
            legacy = sorted(key for key in data if key in _LEGACY_ORIGIN_FIELDS)
            if legacy:
                raise ValueError(
                    f"{', '.join(legacy)} were replaced in contracts 1.1.0 by xa_origin / xf_origin / xr_origin "
                    "parameter specs with status and prior (ADR-0015)"
                )
        return data

    @model_validator(mode="after")
    def _placements(self) -> Self:
        placements = list(self.iter_origin_parameters())
        if not placements:
            raise ValueError("at least one FIA datum plane must be placed in the ISO frame")
        for datum, spec in placements:
            expected = datum_origin_parameter_name(datum)
            if spec.name != expected:
                raise ValueError(f"the {datum} placement must be named {expected!r}, got {spec.name!r}")
            check_position_uncertainty(spec, f"FIA datum placement {expected!r}")
        return self

    def iter_origin_parameters(self) -> Iterator[tuple[FiaLongitudinalDatum, ParameterSpec]]:
        """Yield ``(datum, spec)`` for every placed datum plane in XA, XF, XR order."""
        for datum, spec in (
            (FiaLongitudinalDatum.XA, self.xa_origin),
            (FiaLongitudinalDatum.XF, self.xf_origin),
            (FiaLongitudinalDatum.XR, self.xr_origin),
        ):
            if spec is not None:
                yield datum, spec

    def origin_spec(self, datum: FiaLongitudinalDatum) -> ParameterSpec:
        """Placement parameter of the FIA datum plane ``datum``; ``KeyError`` when the pack does not place it."""
        for placed, spec in self.iter_origin_parameters():
            if placed is FiaLongitudinalDatum(datum):
                return spec
        raise KeyError(f"FIA datum {datum} is not placed in this pack's ISO frame")

    def origin_x_m(self, datum: FiaLongitudinalDatum) -> float:
        """Nominal ISO x coordinate [m] of the FIA datum plane ``datum``; ``KeyError`` when not placed."""
        return self.origin_spec(datum).nominal

    def _nominal_or_none(self, datum: FiaLongitudinalDatum) -> float | None:
        return self.origin_x_m(datum) if self.has_datum(datum) else None

    @property
    def xa_origin_x_m(self) -> float | None:
        """Nominal ISO x of the ``XA`` datum plane [m], or ``None`` when not placed."""
        return self._nominal_or_none(FiaLongitudinalDatum.XA)

    @property
    def xf_origin_x_m(self) -> float | None:
        """Nominal ISO x of the ``XF`` datum plane [m], or ``None`` when not placed."""
        return self._nominal_or_none(FiaLongitudinalDatum.XF)

    @property
    def xr_origin_x_m(self) -> float | None:
        """Nominal ISO x of the ``XR`` datum plane [m], or ``None`` when not placed."""
        return self._nominal_or_none(FiaLongitudinalDatum.XR)

    def has_datum(self, datum: FiaLongitudinalDatum) -> bool:
        """Return True when ``datum`` is placed in the ISO frame."""
        return any(placed is FiaLongitudinalDatum(datum) for placed, _ in self.iter_origin_parameters())

    def to_iso(self, point: FiaPoint) -> IsoPoint:
        """Convert an FIA point to ISO 8855 at the nominal datum placement: ``x = x0 - X``, ``y = -Y``, ``z = Z``."""
        x0 = self.origin_x_m(point.x_datum)
        return IsoPoint(x_m=x0 - point.x_m, y_m=0.0 - point.y_m, z_m=point.z_m)
