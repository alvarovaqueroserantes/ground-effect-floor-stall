"""Vehicle pack: versioned parameters, priors, plank geometry and legal setup space of one car and regulation issue.

Packs are the only place vehicle constants live (``configs/vehicles/*.yaml``; ``docs/architecture.md`` "Repository
layout"). Primary packs are the Dallara F2 2024 and F3 2025; F1 packs are a validation bench only; the GP2/F2-2018 pack
is a diagnostic reference (``CLAUDE.md`` "Mission"; ADR-0006). Regulation constants are per series and per issue and
must not be copied between series: the F2/F3 plank is 5 +/- 0.5 mm new and 4 mm minimum, the F1 plank 10 +/- 0.2 mm and
9 mm (KB ``vehicle-02``, ``vehicle-03``); mass limits change between issues (KB ``vehicle-06``; ``vehicle-04``,
unchecked).

Heights in a pack are stored against the reference plane (plank top); plank clearance is ``RH - t_pl``
(``docs/equations.md`` §0). FIA drawing coordinates are stored with their datum plane and converted to ISO 8855 through
:class:`~adtfs.contracts.frames.FiaFrameConversion`. Datum placements and the ISO longitudinal positions of the
designated plank holes are parameters with status and prior (ADR-0015), and they are part of
:meth:`VehiclePack.iter_parameters`, so G1 completeness counts them.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from datetime import date
from typing import Annotated, Any, Final, Literal, Self

from pydantic import Field, PositiveFloat, StringConstraints, model_validator

from adtfs.contracts.base import (
    AdrRef,
    ContractDocument,
    ContractModel,
    Identifier,
    KBFactId,
    NonEmptyStr,
    SemVer,
)
from adtfs.contracts.enums import STRONG_PARAMETER_STATUSES, Datum, PackRole, Series
from adtfs.contracts.frames import (
    FIA_DATUM_ASSUMPTION_ADR,
    FiaFrameConversion,
    FiaPoint,
    IsoPoint,
    check_position_uncertainty,
)
from adtfs.contracts.parameters import ParameterSpec, ensure_unique_names, ensure_unique_values
from adtfs.contracts.quantities import GaussianSummary, HeightEstimate
from adtfs.contracts.setup_space import SetupSpace

__all__ = [
    "HOLE_POSITION_SUFFIX",
    "PARAMETER_GROUPS",
    "PLANK_THICKNESS_MIN",
    "PLANK_THICKNESS_NEW",
    "POSITION_PARAMETER_GROUPS",
    "WHEELBASE",
    "AssumptionCheck",
    "PlankGroup",
    "PlankHole",
    "VehiclePack",
]

PLANK_THICKNESS_NEW: Final[str] = "plank_thickness_new"
"""Required plank-group parameter: thickness of a new plank [m]."""
PLANK_THICKNESS_MIN: Final[str] = "plank_thickness_min"
"""Required plank-group parameter: minimum legal thickness after wear [m]."""
WHEELBASE: Final[str] = "wheelbase"
"""Well-known geometry parameter: wheelbase [m]; compared with the FIA datum placement by an assumption-tagged check."""
HOLE_POSITION_SUFFIX: Final[str] = "_iso_x"
"""Suffix of a plank hole's longitudinal position parameter name: ``<hole_id>_iso_x``."""

PARAMETER_GROUPS: Final[tuple[str, ...]] = (
    "mass_inertia",
    "geometry",
    "plank",
    "suspension",
    "tyres",
    "aero_maps",
    "floor_geometry",
    "hysteresis_priors",
    "envelopes",
)
"""Parameter groups of a vehicle pack, in canonical order."""

POSITION_PARAMETER_GROUPS: Final[tuple[str, ...]] = ("fia_frame", "plank_holes")
"""Pseudo-groups of :meth:`VehiclePack.iter_parameters` holding datum placements and plank-hole ISO x positions."""

_POSITION_TOLERANCE_M: Final[float] = 1e-6
_HOLE_ID_MAX_LENGTH: Final[int] = 64 - len(HOLE_POSITION_SUFFIX)

HoleId = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]*$", max_length=_HOLE_ID_MAX_LENGTH)]
"""Plank hole id: a snake_case identifier short enough to carry the ``_iso_x`` position suffix."""


class PlankHole(ContractModel):
    """A designated plank hole with independent purpose flags (KB ``vehicle-03``; M1 regulation audit).

    The purposes are not exclusive: in the F2 2025 and F3 2025 texts the 80/82 mm holes both support the reference
    plane and are wear-measurement positions, whereas the F2 2024 text checks wear only at the 50 mm holes
    (``validation/reports/audit_regs_results_dem.json``, ``plank_assembly``). ``position`` holds the regulation
    coordinates relative to their datum plane; ``longitudinal_position`` is the hole centre's ISO x [m] with status and
    prior, because it inherits the uncertainty of the assumed datum placement (ADR-0015).
    """

    hole_id: HoleId
    """Hole id, unique within the pack."""
    reference_plane_support: bool
    """True when the hole locates or supports the reference plane (thickness reference/measurement hole)."""
    wear_measurement: bool
    """True when the minimum plank thickness after wear is checked at this hole (per-hole wear constraint)."""
    position: FiaPoint
    """Hole centre in the FIA frame as written in the regulation [m]."""
    longitudinal_position: ParameterSpec
    """ISO x of the hole centre [m], named ``<hole_id>_iso_x``, with status and prior; its nominal value equals the
    conversion of ``position`` at the nominal datum placement."""
    diameter_m: PositiveFloat
    """Hole diameter [m]."""
    regulation_ref: NonEmptyStr
    """Regulation article defining the hole."""
    kb_fact_ids: tuple[KBFactId, ...] = ()
    """Knowledge-base fact ids supporting the hole definition."""

    @model_validator(mode="before")
    @classmethod
    def _legacy_role(cls, data: Any) -> Any:
        if isinstance(data, dict) and "role" in data:
            raise ValueError(
                "PlankHole.role was replaced in contracts 1.1.0 by the independent flags reference_plane_support and "
                "wear_measurement"
            )
        return data

    @model_validator(mode="after")
    def _consistency(self) -> Self:
        owner = f"plank hole {self.hole_id!r}"
        if not (self.reference_plane_support or self.wear_measurement):
            raise ValueError(f"{owner}: a designated hole supports the reference plane, measures wear, or both")
        expected = f"{self.hole_id}{HOLE_POSITION_SUFFIX}"
        if self.longitudinal_position.name != expected:
            raise ValueError(f"{owner}: longitudinal_position must be named {expected!r}")
        check_position_uncertainty(self.longitudinal_position, f"{owner} longitudinal_position")
        return self


class PlankGroup(ContractModel):
    """Plank parameters plus designated holes. Must define ``plank_thickness_new`` and ``plank_thickness_min`` in m."""

    parameters: tuple[ParameterSpec, ...] = Field(min_length=2)
    """Plank parameters, including the required thickness parameters."""
    holes: tuple[PlankHole, ...] = ()
    """Designated plank holes used for per-hole clearance, contact and wear."""

    @model_validator(mode="after")
    def _required(self) -> Self:
        ensure_unique_names(self.parameters, "plank parameter names")
        ensure_unique_values((hole.hole_id for hole in self.holes), "plank hole ids")
        by_name = {spec.name: spec for spec in self.parameters}
        for name in (PLANK_THICKNESS_NEW, PLANK_THICKNESS_MIN):
            spec = by_name.get(name)
            if spec is None:
                raise ValueError(f"plank group must define {name!r}")
            if spec.unit != "m":
                raise ValueError(f"{name!r} must be in 'm'")
            if not spec.nominal > 0.0:
                raise ValueError(f"{name!r} must be positive")
        if not by_name[PLANK_THICKNESS_MIN].nominal < by_name[PLANK_THICKNESS_NEW].nominal:
            raise ValueError("plank_thickness_min must be smaller than plank_thickness_new")
        return self

    def _spec(self, name: str) -> ParameterSpec:
        for spec in self.parameters:
            if spec.name == name:
                return spec
        raise KeyError(name)  # unreachable after validation

    @property
    def thickness_new_m(self) -> float:
        """Nominal (prior mean) thickness of a new plank [m]."""
        return self._spec(PLANK_THICKNESS_NEW).nominal

    @property
    def thickness_new_sigma_m(self) -> float:
        """Prior standard deviation of the new-plank thickness [m] (0.29 mm for U(4.5, 5.5) mm)."""
        return self._spec(PLANK_THICKNESS_NEW).sigma

    @property
    def thickness_min_m(self) -> float:
        """Nominal minimum legal plank thickness after wear [m]."""
        return self._spec(PLANK_THICKNESS_MIN).nominal

    @property
    def thickness_min_sigma_m(self) -> float:
        """Prior standard deviation of the minimum legal thickness [m] (0 for a regulation value)."""
        return self._spec(PLANK_THICKNESS_MIN).sigma

    def wear_allowance(self) -> GaussianSummary:
        """Legal wear allowance t_new - t_min [m]: mean and standard deviation, thickness priors independent."""
        return GaussianSummary(
            mean=self.thickness_new_m - self.thickness_min_m,
            sigma=math.hypot(self.thickness_new_sigma_m, self.thickness_min_sigma_m),
        )

    def wear_allowance_bounds_m(self) -> tuple[float, float]:
        """Bounds of the legal wear allowance [m] from the prior supports (0.5 to 1.5 mm for U(4.5, 5.5) - 4 mm)."""
        new_low, new_high = self._spec(PLANK_THICKNESS_NEW).effective_prior.support()
        min_low, min_high = self._spec(PLANK_THICKNESS_MIN).effective_prior.support()
        return (new_low - min_high, new_high - min_low)

    def holes_for_wear(self) -> tuple[PlankHole, ...]:
        """Holes at which the minimum thickness after wear is checked."""
        return tuple(hole for hole in self.holes if hole.wear_measurement)


class AssumptionCheck(ContractModel):
    """Outcome of a check that holds only under a documented assumption; failures are reported, never raised."""

    check_id: Identifier
    """Check identifier."""
    assumption: NonEmptyStr
    """The assumption under which the check must hold."""
    adr_refs: tuple[AdrRef, ...] = Field(min_length=1)
    """ADRs that record the assumption."""
    applicable: bool
    """False when the pack lacks the quantities the check needs."""
    passed: bool | None
    """Check outcome; ``None`` when not applicable."""
    residual_m: float | None = None
    """Signed residual of the checked identity at nominal values [m]; ``None`` when not applicable."""
    residual_sigma_m: float | None = None
    """Prior standard deviation of the residual, inputs independent [m]; ``None`` when not applicable."""
    detail: NonEmptyStr
    """Human-readable explanation."""


class VehiclePack(ContractDocument):
    """Versioned vehicle pack for one car, season and regulation issue, in the ISO 8855 frame and reference-plane datum.

    Parameter names are unique across all groups, datum placements and hole positions. Series and role are consistent:
    F1 packs are validation benches and GP2 packs are diagnostic references (``CLAUDE.md`` "Mission"; ADR-0006). Hole
    positions measured from a datum plane never claim more certainty than the datum placement (ADR-0015).
    """

    pack_id: Identifier
    """Pack id, e.g. ``f2_2024``."""
    series: Series
    """Racing series."""
    season: int = Field(ge=1950, le=2100)
    """Season the car raced in."""
    role: PackRole
    """Role of the pack in validation and decisions."""
    regulation_issue: NonEmptyStr
    """Regulation document and issue, e.g. ``FIA F2 Technical Regulations 2025 Issue 3``."""
    regulation_date: date | None
    """Publication date of the regulation issue; explicitly ``null`` only for diagnostic reference packs whose
    regulation issue is not identified (never a placeholder date)."""
    frame: Literal["ISO8855"] = "ISO8855"
    """Coordinate frame of all pack coordinates: ISO 8855 (x forward, y left, z up)."""
    fia_frame: FiaFrameConversion
    """Placement of the FIA datum planes in the ISO frame (x = x0 - X, y = -Y, z = Z) with status and prior."""
    datum: Literal[Datum.REFERENCE_PLANE] = Datum.REFERENCE_PLANE
    """Vertical datum of pack heights: always the reference plane (plank top)."""
    mass_inertia: tuple[ParameterSpec, ...]
    """Masses [kg], inertias [kg*m^2] and centre-of-gravity positions [m]."""
    geometry: tuple[ParameterSpec, ...]
    """Wheelbase, tracks, suspension and aero reference points [m]."""
    plank: PlankGroup
    """Plank thickness parameters and designated holes."""
    suspension: tuple[ParameterSpec, ...]
    """Spring, packer, bump-rubber, damper and anti-roll parameters (rates N/m, gaps m, damping N*s/m)."""
    tyres: tuple[ParameterSpec, ...]
    """Tyre stiffness k_t1 [N/m] and k_t2 [N/m^2], unloaded radius R0 [m] and growth coefficient c_g [s^2/m]."""
    aero_maps: tuple[ParameterSpec, ...]
    """Front wing, rear wing, body and drag map coefficients (dimensionless or m^2)."""
    floor_geometry: tuple[ParameterSpec, ...]
    """Lumped floor closure geometry and loss coefficients (tunnel lengths and widths m, areas m^2, ratios 1)."""
    hysteresis_priors: tuple[ParameterSpec, ...]
    """Hybrid floor-state priors: thresholds, loop width, hazard and lag constants (``docs/equations.md`` §5)."""
    envelopes: tuple[ParameterSpec, ...]
    """Physical hard bounds and soft promotional envelopes (accelerations m/s^2, speeds m/s)."""
    setup_space: SetupSpace
    """Legal setup levers and discrete catalogues."""
    version: SemVer
    """Semantic version of the pack content, independent of the contract version."""
    notes: str = ""
    """Free-text notes."""

    @model_validator(mode="after")
    def _consistency(self) -> Self:
        if self.series is Series.F1 and self.role is not PackRole.VALIDATION_BENCH:
            raise ValueError("F1 packs are a validation bench only (role 'validation_bench')")
        if self.series is Series.GP2 and self.role is not PackRole.REFERENCE_DIAGNOSTIC:
            raise ValueError("GP2 packs are diagnostic references only (role 'reference_diagnostic')")
        if self.regulation_date is None and self.role is not PackRole.REFERENCE_DIAGNOSTIC:
            raise ValueError("regulation_date may be null only for reference_diagnostic packs")
        ensure_unique_names((spec for _, spec in self.iter_parameters()), f"parameter names in pack {self.pack_id!r}")
        for hole in self.plank.holes:
            self._check_hole_against_datum(hole)
        wheelbase = self.find_parameter(WHEELBASE)
        if wheelbase is not None and wheelbase.unit != "m":
            raise ValueError("wheelbase must be in 'm'")
        return self

    def _check_hole_against_datum(self, hole: PlankHole) -> None:
        owner = f"plank hole {hole.hole_id!r}"
        datum = hole.position.x_datum
        if not self.fia_frame.has_datum(datum):
            raise ValueError(f"{owner} uses datum {datum} not placed in fia_frame")
        origin = self.fia_frame.origin_spec(datum)
        position = hole.longitudinal_position
        expected_x = self.fia_frame.to_iso(hole.position).x_m
        if abs(position.nominal - expected_x) > _POSITION_TOLERANCE_M:
            raise ValueError(
                f"{owner}: longitudinal_position nominal {position.nominal} m differs from the converted regulation "
                f"position {expected_x} m"
            )
        if position.status in STRONG_PARAMETER_STATUSES and origin.status not in STRONG_PARAMETER_STATUSES:
            raise ValueError(
                f"{owner}: position status {position.status} is stronger than the {origin.status} placement of {datum}"
            )
        if position.sigma < origin.sigma * (1.0 - 1e-9):
            raise ValueError(
                f"{owner}: position sigma {position.sigma} m is below the {datum} placement sigma {origin.sigma} m"
            )
        missing = sorted(set(origin.adr_refs) - set(position.adr_refs))
        if missing:
            raise ValueError(f"{owner}: the position depends on the {datum} placement; cite {', '.join(missing)}")

    def parameter_groups(self) -> dict[str, tuple[ParameterSpec, ...]]:
        """The nine parameter groups by name, in :data:`PARAMETER_GROUPS` order (positions excluded)."""
        return {
            "mass_inertia": self.mass_inertia,
            "geometry": self.geometry,
            "plank": self.plank.parameters,
            "suspension": self.suspension,
            "tyres": self.tyres,
            "aero_maps": self.aero_maps,
            "floor_geometry": self.floor_geometry,
            "hysteresis_priors": self.hysteresis_priors,
            "envelopes": self.envelopes,
        }

    def iter_position_parameters(self) -> Iterator[tuple[str, ParameterSpec]]:
        """Yield ``("fia_frame", spec)`` per datum placement and ``("plank_holes", spec)`` per hole ISO x position."""
        for _, spec in self.fia_frame.iter_origin_parameters():
            yield "fia_frame", spec
        for hole in self.plank.holes:
            yield "plank_holes", hole.longitudinal_position

    def iter_parameters(self) -> Iterator[tuple[str, ParameterSpec]]:
        """Yield ``(group, spec)`` for every pack parameter: the nine groups, then datum placements and hole positions
        (groups ``fia_frame`` and ``plank_holes``). Catalogue entry properties are excluded."""
        for group, specs in self.parameter_groups().items():
            for spec in specs:
                yield group, spec
        yield from self.iter_position_parameters()

    def iter_catalogue_parameters(self) -> Iterator[tuple[str, str, ParameterSpec]]:
        """Yield ``(catalogue_id, entry_id, spec)`` for every catalogue entry property."""
        for catalogue in self.setup_space.catalogues:
            for entry in catalogue.entries:
                for spec in entry.properties:
                    yield catalogue.catalogue_id, entry.entry_id, spec

    def find_parameter(self, name: str) -> ParameterSpec | None:
        """Return the pack parameter ``name`` (groups, datum placements, hole positions) or ``None``."""
        for _, spec in self.iter_parameters():
            if spec.name == name:
                return spec
        return None

    def parameter(self, name: str) -> ParameterSpec:
        """Return the pack parameter ``name``; ``KeyError`` when absent."""
        spec = self.find_parameter(name)
        if spec is None:
            raise KeyError(f"pack {self.pack_id!r} has no parameter {name!r}")
        return spec

    def plank_hole_positions_iso(self) -> dict[str, IsoPoint]:
        """Nominal ISO 8855 positions of the designated plank holes, keyed by hole id [m]."""
        return {hole.hole_id: self.fia_frame.to_iso(hole.position) for hole in self.plank.holes}

    def datum_assumption_checks(self) -> tuple[AssumptionCheck, ...]:
        """Assumption-tagged datum checks; failures are reported here and never rejected by validation.

        ``xr_is_xf_minus_wheelbase``: under ADR-0015 the X_R origin is the rear axle centre line, so the nominal XR
        placement equals XF - wheelbase.
        """
        assumption = "X_F and X_R originate at the front and rear axle centre lines, so XR = XF - wheelbase"
        wheelbase = self.find_parameter(WHEELBASE)
        xf, xr = self.fia_frame.xf_origin, self.fia_frame.xr_origin
        if wheelbase is None or xf is None or xr is None:
            missing = [name for name, item in (("wheelbase", wheelbase), ("XF", xf), ("XR", xr)) if item is None]
            return (
                AssumptionCheck(
                    check_id="xr_is_xf_minus_wheelbase",
                    assumption=assumption,
                    adr_refs=(FIA_DATUM_ASSUMPTION_ADR,),
                    applicable=False,
                    passed=None,
                    detail=f"not applicable: pack does not define {', '.join(missing)}",
                ),
            )
        residual = xr.nominal - (xf.nominal - wheelbase.nominal)
        sigma = math.sqrt(xr.sigma**2 + xf.sigma**2 + wheelbase.sigma**2)
        passed = abs(residual) <= _POSITION_TOLERANCE_M
        return (
            AssumptionCheck(
                check_id="xr_is_xf_minus_wheelbase",
                assumption=assumption,
                adr_refs=(FIA_DATUM_ASSUMPTION_ADR,),
                applicable=True,
                passed=passed,
                residual_m=residual,
                residual_sigma_m=sigma,
                detail=(
                    f"XR placed at {xr.nominal} m, XF - wheelbase = {xf.nominal - wheelbase.nominal} m "
                    f"(residual {residual:+.6g} m, prior sigma {sigma:.3g} m)"
                ),
            ),
        )

    def plank_clearance(
        self, ride_height: HeightEstimate, wear_m: float = 0.0, wear_sigma_m: float = 0.0
    ) -> HeightEstimate:
        """Plank clearance c_pl = RH - t_pl(w) at the plank bottom datum, with t_pl(w) = t_new - w [m].

        The new-plank thickness is uncertain (F2/F3: U(4.5, 5.5) mm, sigma 0.29 mm; KB ``vehicle-03``), so its prior
        standard deviation and ``wear_sigma_m`` are added in quadrature to the ride-height sigma (first-order Gaussian
        propagation, thickness independent of ride height); the credible band is then dropped. ``wear_m`` must be
        >= 0 and keep the nominal plank thicker than zero; legality against ``plank_thickness_min`` is the caller's
        check. A ride height already at the plank bottom datum is returned unchanged.
        """
        if not (math.isfinite(wear_m) and wear_m >= 0.0):
            raise ValueError(f"plank wear must be finite and >= 0 m, got {wear_m!r}")
        if not (math.isfinite(wear_sigma_m) and wear_sigma_m >= 0.0):
            raise ValueError(f"plank wear sigma must be finite and >= 0 m, got {wear_sigma_m!r}")
        thickness = self.plank.thickness_new_m - wear_m
        thickness_sigma = math.hypot(self.plank.thickness_new_sigma_m, wear_sigma_m)
        return ride_height.to_datum(
            Datum.PLANK_BOTTOM, plank_thickness_m=thickness, plank_thickness_sigma_m=thickness_sigma
        )
