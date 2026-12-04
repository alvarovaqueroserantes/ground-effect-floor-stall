"""Builders of valid contract payloads for the contracts unit tests.

Payloads are plain JSON-like dicts so tests can mutate a deep copy for negative cases. Regulation and official values
cite knowledge-base fact ids; every other number is explicitly synthetic or a placeholder. Problem-statement scenario
values are deliberately not used (``CLAUDE.md``: they live only in scenario configs).
"""

from __future__ import annotations

import copy
from typing import Any

from adtfs.contracts import (
    AttributionRecord,
    ChannelMap,
    ChannelSpec,
    CircularityRegistry,
    EventRecord,
    FixCard,
    KBFactRegistry,
    KinematicPosteriorSpec,
    LocalizationPosterior,
    ModelSpec,
    ParameterSpec,
    ParetoReport,
    PosteriorStore,
    ProvenanceRecord,
    ScenarioConfig,
    StreamFrameSpec,
    StreamOutput,
    StreamState,
    SynthWorld,
    TrackLookupResult,
    VehiclePack,
)

Payload = dict[str, Any]

T_NS = 1_700_000_000_000_000_000
"""Synthetic UTC time stamp (2023-11-14T22:13:20Z) used by event and stream payloads."""

F2_REG = "FIA F2 Technical Regulations 2025 Issue 3"
ADR_DATUM = "ADR-0015"
DATUM_SIGMA_M = 0.05
"""ADR-0015 decision 2: +/-50 mm (1 sigma) longitudinal uncertainty of assumption-dependent positions."""


def synthetic_parameter(name: str = "synthetic_gain", **overrides: Any) -> Payload:
    """A calibrated synthetic parameter whose source is a (synthetic) calibration record, not a KB claim."""
    payload: Payload = {
        "name": name,
        "unit": "1",
        "value": 1.0,
        "calibration_ref": "validation/reports/synthetic_calibration.json",
        "status": "calibrated",
        "provenance_class": "measured",
        "ground_condition": "not_applicable",
        "notes": "synthetic unit-test parameter",
    }
    payload.update(overrides)
    return payload


def _placeholder(name: str, unit: str, value: float, notes: str) -> Payload:
    return {
        "name": name,
        "unit": unit,
        "value": value,
        "status": "placeholder",
        "provenance_class": "placeholder",
        "ground_condition": "not_applicable",
        "notes": notes,
    }


def datum_origin(datum: str, mu: float, *, kb_fact_ids: tuple[str, ...] = ()) -> Payload:
    """ISO x placement of an FIA datum plane assumed by ADR-0015: estimated, Normal prior with sigma 0.05 m."""
    return {
        "name": f"{datum.lower()}_origin_x",
        "unit": "m",
        "prior": {"kind": "normal", "mu": mu, "sigma": DATUM_SIGMA_M},
        "kb_fact_ids": list(kb_fact_ids),
        "adr_refs": [ADR_DATUM],
        "status": "estimated",
        "provenance_class": "literature_estimate",
        "ground_condition": "not_applicable",
        "notes": f"{datum} origin assumed at the axle centre line (ADR-0015)",
    }


def _hole(hole_id: str, *, reference: bool, x_m: float, y_m: float, diameter_m: float) -> Payload:
    # F2 2025 designated holes (XF, Y): 80 mm at (1080, +/-90) and (2580, 0) support the reference plane and measure
    # wear; 50 mm at (630, 0), (1830, +/-100), (2310, 0) measure wear (docs/equations.md §0; KB vehicle-03; M1
    # regulation audit plank_assembly/f2_2025_iss3). Every 2025 designated hole is a wear-measurement hole.
    wear = True
    return {
        "hole_id": hole_id,
        "reference_plane_support": reference,
        "wear_measurement": wear,
        "position": {"x_datum": "XF", "x_m": x_m, "y_m": y_m},
        "longitudinal_position": {
            "name": f"{hole_id}_iso_x",
            "unit": "m",
            "prior": {"kind": "normal", "mu": -x_m, "sigma": DATUM_SIGMA_M},
            "kb_fact_ids": ["vehicle-03"],
            "regulation_ref": f"{F2_REG} Art. 3.2.2",
            "adr_refs": [ADR_DATUM],
            "status": "estimated",
            "provenance_class": "regulation",
            "ground_condition": "not_applicable",
            "notes": "regulation X from XF is exact; the XF origin is assumed (ADR-0015)",
        },
        "diameter_m": diameter_m,
        "regulation_ref": f"{F2_REG} Art. 3.2.2",
        "kb_fact_ids": ["vehicle-03"],
    }


def f2_pack_payload() -> Payload:
    """F2-like pack: regulation/official values cite KB ids; setup catalogues and hysteresis ranges are placeholders."""
    manual_missing = "Dallara F2 2024 user manual catalogue not supplied; synthetic placeholder value"
    return {
        "pack_id": "f2_2024_test",
        "series": "F2",
        "season": 2024,
        "role": "primary",
        "regulation_issue": F2_REG,
        "regulation_date": "2025-03-24",
        "fia_frame": {
            "origin_description": "front wheel centre-line plane (XF = 0 assumed, ADR-0015) x car centre plane x "
            "reference plane",
            "xf_origin": datum_origin("XF", 0.0),
            # XR (rear wheel centre line, assumed) one wheelbase behind XF; wheelbase 3135 mm (KB vehicle-05).
            "xr_origin": datum_origin("XR", -3.135, kb_fact_ids=("vehicle-05",)),
        },
        "mass_inertia": [
            # F2 2025 minimum mass 788 kg with driver, without fuel (KB vehicle-04, verdict unchecked).
            {
                "name": "mass_min_with_driver_no_fuel",
                "unit": "kg",
                "value": 788.0,
                "kb_fact_ids": ["vehicle-04"],
                "regulation_ref": f"{F2_REG}, minimum mass",
                "status": "fixed_by_regulation",
                "provenance_class": "regulation",
                "ground_condition": "not_applicable",
            }
        ],
        "geometry": [
            {
                "name": "wheelbase",
                "unit": "m",
                "value": 3.135,
                "kb_fact_ids": ["vehicle-05"],
                "status": "official",
                "provenance_class": "official_spec",
                "ground_condition": "not_applicable",
            }
        ],
        "plank": {
            "parameters": [
                {
                    "name": "plank_thickness_new",
                    "unit": "m",
                    "prior": {"kind": "uniform", "lower": 0.0045, "upper": 0.0055},
                    "kb_fact_ids": ["vehicle-03"],
                    "regulation_ref": f"{F2_REG} Art. 3.2.2",
                    "status": "fixed_by_regulation",
                    "provenance_class": "regulation",
                    "ground_condition": "not_applicable",
                },
                {
                    "name": "plank_thickness_min",
                    "unit": "m",
                    "value": 0.004,
                    "kb_fact_ids": ["vehicle-03"],
                    "regulation_ref": f"{F2_REG} Art. 3.2.2",
                    "status": "fixed_by_regulation",
                    "provenance_class": "regulation",
                    "ground_condition": "not_applicable",
                },
            ],
            "holes": [
                _hole("hole_80_xf1080_right", reference=True, x_m=1.080, y_m=0.090, diameter_m=0.080),
                _hole("hole_80_xf1080_left", reference=True, x_m=1.080, y_m=-0.090, diameter_m=0.080),
                _hole("hole_80_xf2580_centre", reference=True, x_m=2.580, y_m=0.0, diameter_m=0.080),
                _hole("hole_50_xf630_centre", reference=False, x_m=0.630, y_m=0.0, diameter_m=0.050),
                _hole("hole_50_xf1830_right", reference=False, x_m=1.830, y_m=0.100, diameter_m=0.050),
                _hole("hole_50_xf1830_left", reference=False, x_m=1.830, y_m=-0.100, diameter_m=0.050),
                _hole("hole_50_xf2310_centre", reference=False, x_m=2.310, y_m=0.0, diameter_m=0.050),
            ],
        },
        "suspension": [],
        "tyres": [],
        "aero_maps": [
            {
                "name": "floor_downforce_share",
                "unit": "1",
                "prior": {"kind": "uniform", "lower": 0.4, "upper": 0.7},
                "kb_fact_ids": ["aero-06"],
                "status": "estimated",
                "provenance_class": "literature_estimate",
                "ground_condition": "unknown",
                "notes": "synthetic range; CFD-derived literature value whose ground simulation is not reported",
            }
        ],
        "floor_geometry": [],
        "hysteresis_priors": [
            {
                "name": "intrinsic_hazard_c0",
                "unit": "1",
                "prior": {"kind": "loguniform", "lower": 1e-4, "upper": 0.1},
                "kb_fact_ids": ["hysteresis-05"],
                "status": "estimated",
                "provenance_class": "literature_estimate",
                "ground_condition": "moving",
                "notes": "design prior c0 ~ logU(1e-4, 0.1) per convective time (docs/equations.md §5)",
            },
            {
                "name": "loop_width_delta_l",
                "unit": "1",
                "prior": {
                    "kind": "spike_and_slab",
                    "pi0": 0.5,
                    "slab": {"kind": "loguniform", "lower": 0.05, "upper": 1.0},
                },
                "status": "placeholder",
                "provenance_class": "placeholder",
                "ground_condition": "not_applicable",
                "notes": "synthetic slab range pending M6 loop-width evidence",
            },
        ],
        "envelopes": [],
        "setup_space": {
            "levers": [
                {
                    "name": "front_torsion_bar",
                    "kind": "torsion_bar",
                    "axle": "front",
                    "unit": "1",
                    "domain": {"kind": "catalogue", "catalogue_id": "front_torsion_bars"},
                    "baseline": "tb_placeholder_a",
                    "status": "placeholder",
                    "provenance_class": "placeholder",
                    "kb_fact_ids": ["vehicle-07"],
                    "regulation_ref": f"{F2_REG} Art. 10.3",
                    "notes": manual_missing,
                },
                {
                    "name": "rear_packer_gap",
                    "kind": "packer_gap",
                    "axle": "rear",
                    "unit": "m",
                    "domain": {"kind": "continuous", "lower": 0.0, "upper": 0.02, "step": 0.0005},
                    "baseline": 0.005,
                    "status": "placeholder",
                    "provenance_class": "placeholder",
                    "kb_fact_ids": ["vehicle-07"],
                    "notes": manual_missing,
                },
                {
                    "name": "rear_damper_bump_clicks",
                    "kind": "damper_clicks",
                    "axle": "rear",
                    "unit": "1",
                    "domain": {"kind": "integer", "lower": 0, "upper": 10},
                    "baseline": 5,
                    "status": "placeholder",
                    "provenance_class": "placeholder",
                    "notes": manual_missing,
                },
            ],
            "catalogues": [
                {
                    "catalogue_id": "front_torsion_bars",
                    "lever_kind": "torsion_bar",
                    "entries": [
                        {
                            "entry_id": "tb_placeholder_a",
                            "properties": [_placeholder("rate", "N/m", 100000.0, manual_missing)],
                        },
                        {
                            "entry_id": "tb_placeholder_b",
                            "properties": [_placeholder("rate", "N/m", 120000.0, manual_missing)],
                        },
                    ],
                    "status": "placeholder",
                    "provenance_class": "placeholder",
                    "notes": manual_missing,
                }
            ],
        },
        "version": "0.1.0",
    }


def fastf1_channel_map_payload() -> Payload:
    """FastF1 native streams: car ~240 ms and pos ~220 ms (KB telemetry-04), km/h and 1/10 m units (KB telemetry-03)."""
    car_rate_hz = 1.0 / 0.240
    pos_rate_hz = 1.0 / 0.220
    return {
        "map_id": "fastf1_native_test",
        "profile": "fastf1_native",
        "time": {"source_name": "Date", "unit": "ns", "reference": "utc_epoch"},
        "channels": [
            {
                "canonical_name": "speed",
                "source_name": "Speed",
                "source_label": "car",
                "unit": "m/s",
                "source_unit": "km/h",
                "scale": 1.0 / 3.6,
                "nominal_rate_hz": car_rate_hz,
            },
            {
                "canonical_name": "brake_on",
                "source_name": "Brake",
                "source_label": "car",
                "unit": "1",
                "discrete": True,
                "nominal_rate_hz": car_rate_hz,
            },
            {
                "canonical_name": "x",
                "source_name": "X",
                "source_label": "pos",
                "unit": "m",
                "source_unit": "1/10 m",
                "scale": 0.1,
                "nominal_rate_hz": pos_rate_hz,
            },
            {
                "canonical_name": "y",
                "source_name": "Y",
                "source_label": "pos",
                "unit": "m",
                "source_unit": "1/10 m",
                "scale": 0.1,
                "nominal_rate_hz": pos_rate_hz,
            },
        ],
        "localization_sources": [{"source": "gps", "channels": ["x", "y"]}],
        "research_only": True,
    }


def marelli_channel_map_payload() -> Payload:
    """Synthetic Marelli-style team export: no GPS; channel names, rates and installation are synthetic."""
    synthetic = "synthetic test channel; real names, rates and installation pending a team sample export"
    return {
        "map_id": "marelli_wintax_test",
        "profile": "marelli_wintax",
        "time": {"source_name": "Time", "unit": "s", "reference": "session_relative"},
        "channels": [
            {
                "canonical_name": "damper_fl",
                "source_name": "DAMPER_FL",
                "source_label": "logger",
                "unit": "m",
                "source_unit": "mm",
                "scale": 0.001,
                "nominal_rate_hz": 200.0,
                "sensor": {
                    "sensor_type": "damper_potentiometer",
                    "corner": "fl",
                    "location_iso_m": {"x_m": -0.2, "y_m": 0.3, "z_m": 0.4},
                    "motion_ratio": 0.8,
                    "approval_ref": "synthetic approval reference",
                    "notes": synthetic,
                },
                "notes": synthetic,
            },
            {
                "canonical_name": "wheel_speed_fl",
                "source_name": "WSPD_FL",
                "source_label": "logger",
                "unit": "m/s",
                "nominal_rate_hz": 100.0,
                "sensor": {"sensor_type": "wheel_speed", "corner": "fl", "notes": synthetic},
            },
            {
                "canonical_name": "lap_beacon",
                "source_name": "BEACON",
                "source_label": "logger",
                "unit": "1",
                "discrete": True,
                "nominal_rate_hz": 100.0,
            },
        ],
        "localization_sources": [
            {"source": "wheel_speed", "channels": ["wheel_speed_fl"]},
            {"source": "beacon", "channels": ["lap_beacon"]},
            {"source": "map_matching"},
        ],
        "research_only": False,
    }


def stream_frame_payload() -> Payload:
    """FastF1-native stream frame of the OpenF1 sample session named in KB telemetry-07 (2023 CountryC Q, car 55).

    The cadence entries are synthetic median intervals, deliberately slower than the nominal 240/220 ms (ADR-0012).
    """
    return {
        "source_labels": ["car", "pos"],
        "channels": [
            {"name": "speed", "unit": "m/s", "source_label": "car"},
            {"name": "brake_on", "unit": "1", "source_label": "car", "discrete": True},
            {"name": "x", "unit": "m", "source_label": "pos"},
        ],
        "session": {
            "session_id": "f1_2023_countryc_q_55",
            "series": "F1",
            "season": 2023,
            "event_name": "CountryC Grand Prix",
            "session_name": "Qualifying",
            "circuit_id": "marina_bay",
            "driver_ref": "55",
            "data_tier": "T0",
            "channel_profile": "fastf1_native",
            "channel_map_id": "fastf1_native_test",
            "start_utc": "2023-09-16T13:00:00Z",
            "end_utc": "2023-09-16T14:00:00Z",
            "source_files": [{"file_name": "car_data.parquet", "sha256": "0" * 64}],
            "research_only": True,
        },
        "source_cadence": [
            {"source_label": "car", "median_interval_s": 0.265, "n_intervals": 12000},
            {"source_label": "pos", "median_interval_s": 0.258, "n_intervals": 12500},
        ],
    }


def provenance_payload() -> Payload:
    """Synthetic sidecar of a file served through a redirect to the Hugging Face LFS CDN (decision D1)."""
    return {
        "file_name": "synthetic_stint.ld",
        "source_url": "https://huggingface.co/datasets/example/synthetic/resolve/main/synthetic_stint.ld",
        "licence": "CC-BY-4.0",
        "retrieved_utc": "2026-09-14T08:00:00Z",
        "sha256": "a" * 64,
        "size_bytes": 1234,
        "research_only": False,
        "notes": "redirect host chain: huggingface.co -> us.aws.cdn.hf.co",
        "final_host": "us.aws.cdn.hf.co",
    }


def ingest_provenance_payload() -> Payload:
    """Synthetic sidecar with the informational extras written by the FastF1 ingest tool."""
    return {
        "file_name": "car_01.parquet",
        "source_url": "https://livetiming.formula1.com/static/synthetic",
        "licence": "F1 data rights unclear - research only",
        "retrieved_utc": "2026-09-14T09:00:00+00:00",
        "sha256": "b" * 64,
        "size_bytes": 987654,
        "research_only": True,
        "notes": "synthetic test sidecar",
        "source": "fastf1 live timing",
        "generated_utc": "2026-09-14T09:01:02.123456+00:00",
        "tool": "adtfs-ingest 0.1.0",
    }


def _gauss(mean: float, sigma: float) -> Payload:
    return {"mean": mean, "sigma": sigma}


def track_lookup_payload() -> Payload:
    """Synthetic lookup on a 7004 m lap (Spa lap length, KB track-13) with a FIM-baseline kerb (KB track-15)."""
    return {
        "circuit_id": "spa",
        "surface_epoch": "2022",
        "lap_length_m": 7004.0,
        "s_m": 1234.5,
        "x_m": _gauss(-812.3, 1.5),
        "y_m": _gauss(415.9, 1.5),
        "z_m": _gauss(12.4, 0.8),
        "kappa_h_per_m": _gauss(0.004, 0.0005),
        "kappa_v_per_m": _gauss(0.0012, 0.0004),
        "grade_rad": _gauss(0.05, 0.01),
        "width_left_m": _gauss(6.0, 0.5),
        "width_right_m": _gauss(6.5, 0.5),
        "kerbs": [
            {
                "segment_id": "kerb_t5_right",
                "side": "right",
                "s_start_m": 1220.0,
                "s_end_m": 1260.0,
                "s_sigma_m": 5.0,
                "profile": "positive_sawtooth",
                "height_m": _gauss(0.025, 0.0),
                "block_pitch_m": 0.8,
                "width_m": 1.0,
                "ramp_length_m": 12.0,
                "use_probability": 0.3,
                "lap_length_m": 7004.0,
            }
        ],
        "bumps": [
            {
                "bump_id": "bump_synthetic_1",
                "s_start_m": 1230.0,
                "s_start_sigma_m": 2.0,
                "length_m": _gauss(4.0, 1.0),
                "amplitude_m": _gauss(0.004, 0.002),
            }
        ],
        "roughness": {"gd_n0_m3": _gauss(8e-6, 4e-6), "waviness": _gauss(2.6, 0.35)},
    }


def localization_payload() -> Payload:
    """Synthetic GPS-free team-log localization: particle filter with an unknown start and multimodal support."""
    return {
        "session_id": "synthetic_session",
        "circuit_id": "synthetic_circuit",
        "lap_length_m": 4697.0,
        "data_tier": "T1",
        "synthetic": True,
        "grade": "B",
        "posterior": "filtered",
        "time_grid": "native_asynchronous",
        "localization_sources": ["wheel_speed", "beacon", "map_matching"],
        "initialization": "unknown_start",
        "representation": "particles",
        "max_modes": 3,
        "mode_weight_floor": 0.05,
        "n_particles": 2000,
        "particles_stored": True,
        "credible_level": 0.9,
        "rolling_radius_bias": True,
    }


def kinematic_spec_payload() -> Payload:
    """Smoothed T0 kinematic posterior at native time stamps; Nyquist ~1.85 Hz at ~3.7 Hz (KB telemetry-06)."""
    base = [
        ("s", "m"),
        ("v", "m/s"),
        ("a", "m/s^2"),
        ("j", "m/s^3"),
        ("b_ax", "m/s^2"),
        ("b_ay", "m/s^2"),
        ("b_nz", "m/s^2"),
    ]
    return {
        "session_id": "f1_2023_countryc_q_55",
        "data_tier": "T0",
        "synthetic": False,
        "grade": "C",
        "posterior": "smoothed",
        "time_grid": "native_asynchronous",
        "state": [{"name": name, "unit": unit} for name, unit in base],
        "derived_loads": [{"name": "a_y", "unit": "m/s^2"}, {"name": "n_z", "unit": "m/s^2"}],
        "localization_sources": ["gps"],
        "input_nyquist_hz": 1.85,
        "car_position_offset_s": _gauss(0.03, 0.01),
    }


def model_spec_payload() -> Payload:
    return {
        "model_id": "rm7_relay_ar",
        "pack_id": "f2_2024_test",
        "vehicle_model": "RM7",
        "floor_variant": "incompressible",
        "hysteresis_class": "relay_lag_hazard",
        "loop_width": "positive",
        "stall_coordinate": "AR",
    }


def _mc(value: float, se: float = 0.01, n: int = 400) -> Payload:
    return {"value": value, "mc_standard_error": se, "n_samples": n}


def stream_output_payload() -> Payload:
    """Synthetic T1 tick with a margin decomposition satisfying margin - reference = sum(terms) + residual."""
    return {
        "session_id": "synthetic_session",
        "model_id": "rm7_relay_ar",
        "tick_index": 0,
        "t_ns": T_NS,
        "data_tier": "T1",
        "synthetic": True,
        "grade": "B",
        "frh": {"mean_m": 0.030, "sigma_m": 0.0012, "datum": "reference_plane"},
        "rrh": {"mean_m": 0.055, "sigma_m": 0.0015, "datum": "reference_plane"},
        "regions": [
            {"region": "L", "p_stalled": 0.10, "expected_loss_n": 35.0, "event_state": "quiet"},
            {"region": "R", "p_stalled": 0.55, "expected_loss_n": 180.0, "event_state": "onset_pending"},
            {"region": "F", "p_stalled": 0.02, "expected_loss_n": 4.0, "event_state": "quiet"},
        ],
        "iota_b": [
            {"band": "below_1_hz", "iota": 0.8},
            {"band": "from_1_to_3_hz", "iota": 0.4},
            {"band": "above_3_hz", "iota": 0.05},
        ],
        "input_nyquist_hz": 50.0,
        "nis": 1.2,
        "nis_flag": False,
        "margin_decomposition": [
            {
                "region": "R",
                "coordinate": "AR",
                "unit": "1",
                "margin": 0.4,
                "reference_margin": 0.9,
                "terms": [
                    {"channel": "aero_load_reference", "contribution": -0.3},
                    {"channel": "kerb_input_off", "contribution": -0.15},
                ],
                "residual": -0.05,
            }
        ],
    }


def _time_posterior(mean_ns: int, half_width_ns: int = 40_000_000) -> Payload:
    return {
        "mean_t_ns": mean_ns,
        "sigma_s": 0.02,
        "lower_t_ns": mean_ns - half_width_ns,
        "upper_t_ns": mean_ns + half_width_ns,
    }


def event_record_payload() -> Payload:
    """Synthetic smoothed T1 kerb-triggered event with consistent hysteresis-cost efficiency."""
    return {
        "event_id": "evt_0001",
        "session_id": "synthetic_session",
        "model_id": "rm7_relay_ar",
        "lap": 12,
        "regions": ["R"],
        "event_class": "kerb",
        "class_probabilities": [
            {"event_class": "kerb", "probability": 0.7},
            {"event_class": "bump", "probability": 0.2},
            {"event_class": "unexplained", "probability": 0.1},
        ],
        "onset": _time_posterior(T_NS),
        "offset": _time_posterior(T_NS + 300_000_000),
        "s_interval": {"s_start_m": 1225.0, "s_end_m": 1250.0, "sigma_s_m": 3.0, "lap_length_m": 7004.0},
        "severity_impulse_ns": _mc(150.0, 5.0),
        "hysteresis_cost": {
            "total": _mc(60.0, 2.0),
            "memory": _mc(30.0, 1.5),
            "lag": _mc(20.0, 1.0),
            "intrinsic": _mc(10.0, 0.8),
            "efficiency_residual": 0.0,
        },
        "min_plank_clearance": {"mean_m": 0.001, "sigma_m": 0.0008, "datum": "plank_bottom"},
        "plank_contact_energy_j": _mc(2.5, 0.3),
        "hole_wear": [{"hole_id": "hole_50_xf2310_centre", "wear_depth_m": _mc(1e-6, 2e-7)}],
        "data_tier": "T1",
        "synthetic": True,
        "grade": "B",
        "in_band_branch_prior_driven": False,
        "provisional": False,
    }


def attribution_payload() -> Payload:
    """Synthetic attribution; the stored efficiency residual is recomputed from the stored values."""
    shapley = {"kerb_input_off": 0.55, "aero_load_reference": 0.2, "static_ride_height_nominal": 0.12}
    factual, all_reference = 0.92, 0.05
    residual = abs(sum(shapley.values()) - (factual - all_reference))
    channels: list[Payload] = [
        {
            "channel": "kerb_input_off",
            "shapley_value": _mc(shapley["kerb_input_off"]),
            "probability_of_necessity": _mc(0.8, 0.02),
        },
        {"channel": "aero_load_reference", "shapley_value": _mc(shapley["aero_load_reference"])},
        {
            "channel": "static_ride_height_nominal",
            "shapley_value": _mc(shapley["static_ride_height_nominal"]),
            "prior_driven": True,
            "sobol_total_index": 0.3,
        },
    ]
    return {
        "event_id": "evt_0001",
        "baseline": "trigger",
        "outcome": "event_probability",
        "outcome_unit": "1",
        "outcome_factual": _mc(factual),
        "outcome_all_reference": _mc(all_reference),
        "channels": channels,
        "efficiency_residual": residual,
        "n_posterior_samples": 400,
        "data_tier": "T1",
        "synthetic": True,
        "grade": "B",
        "provisional": False,
    }


def fix_card_payload() -> Payload:
    return {
        "fix_id": "fix_evt_0001",
        "event_id": "evt_0001",
        "pack_id": "f2_2024_test",
        "lever": "rear_packer_gap",
        "lever_kind": "packer_gap",
        "from_setting": {"lever": "rear_packer_gap", "value": 0.005},
        "to_setting": {"lever": "rear_packer_gap", "value": 0.0065},
        "delta": 0.0015,
        "delta_unit": "m",
        "predicted_effect": {
            "event_probability_before": _mc(0.92),
            "event_probability_after": _mc(0.30, 0.02),
            "severity_change_ns": _mc(-90.0, 6.0),
            "min_clearance_change_m": _mc(0.0012, 0.0002),
            "mean_downforce_change_n": _mc(-40.0, 5.0),
        },
        "legality": "legal_placeholder_catalogue",
        "data_tier": "T1",
        "synthetic": True,
        "grade": "B",
        "provisional": False,
    }


def _candidate(candidate_id: str, gap: float, downforce: float, cvar: float, p_pareto: float) -> Payload:
    return {
        "candidate_id": candidate_id,
        "settings": [
            {"lever": "rear_packer_gap", "value": gap},
            {"lever": "front_torsion_bar", "entry_id": "tb_placeholder_a"},
        ],
        "objective_values": [
            {"kind": "mean_downforce", "estimate": _mc(downforce, 10.0, 1000)},
            {"kind": "cvar_stall_severity", "estimate": _mc(cvar, 3.0, 1000)},
        ],
        "p_pareto": _mc(p_pareto, 0.012, 1000),
        "wear": [{"hole_id": "hole_50_xf2310_centre", "probability_below_minimum": _mc(0.01, 0.003, 1000)}],
        "legality": "legal_placeholder_catalogue",
    }


def pareto_report_payload() -> Payload:
    """Synthetic grade-D Pareto report on the placeholder catalogue; kerb advice suppressed."""
    return {
        "report_id": "pareto_spa_test",
        "pack_id": "f2_2024_test",
        "model_id": "rm7_relay_ar",
        "circuit_id": "spa",
        "objectives": [{"kind": "mean_downforce", "unit": "N"}, {"kind": "cvar_stall_severity", "unit": "N*s"}],
        "cvar_alpha": 0.9,
        "wear_violation_epsilon": 0.05,
        "candidates": [
            _candidate("cand_a", 0.005, 9000.0, 80.0, 0.7),
            _candidate("cand_b", 0.007, 8800.0, 40.0, 0.6),
        ],
        "memoryless_comparison": {
            "baseline_model_id": "static_map_b0",
            "candidates": [
                {"candidate_id": "cand_a", "p_pareto": _mc(0.9, 0.01, 1000), "cvar_stall_severity_ns": _mc(10.0)},
                {"candidate_id": "cand_b", "p_pareto": _mc(0.3, 0.01, 1000), "cvar_stall_severity_ns": _mc(9.0)},
            ],
        },
        "data_tier": "T0",
        "synthetic": False,
        "grade": "D",
        "kerb_advice_suppressed": True,
        "catalogue_placeholder": True,
        "n_posterior_samples": 1000,
    }


def scenario_payload() -> Payload:
    """Synthetic floor-stall what-if with both datum variants (not the problem-statement values)."""
    synthetic = "synthetic unit-test thresholds"
    return {
        "scenario_id": "synthetic_what_if",
        "kind": "floor_stall_what_if",
        "title": "Synthetic relay loop",
        "version": "0.1.0",
        "source": "tests/unit/contracts synthetic values",
        "stall_coordinate": "h_hat",
        "ride_height_locations": ["rear_axle"],
        "applies_to_packs": ["f2_2024_test"],
        "variants": [
            {
                "variant_id": "reference_plane",
                "datum": "reference_plane",
                "floor_stall_enabled": True,
                "thresholds": {
                    "stall_onset": {"value_m": 0.011, "datum": "reference_plane"},
                    "reattachment": {"value_m": 0.017, "datum": "reference_plane"},
                },
                "downforce_loss_fraction_max": 0.2,
                "hysteresis_class": "relay_lag_hazard",
                "loop_width_class": "positive",
                "notes": synthetic,
            },
            {
                "variant_id": "plank_bottom",
                "datum": "plank_bottom",
                "floor_stall_enabled": True,
                "thresholds": {
                    "stall_onset": {"value_m": 0.006, "datum": "plank_bottom"},
                    "reattachment": {"value_m": 0.012, "datum": "plank_bottom"},
                },
                "downforce_loss_fraction_max": 0.2,
                "hysteresis_class": "relay_lag_hazard",
                "loop_width_class": "positive",
                "notes": synthetic,
            },
        ],
    }


def _evidence(item_id: str, role: str, **overrides: Any) -> Payload:
    payload: Payload = {
        "item_id": item_id,
        "role": role,
        "dataset_key": f"{item_id}_dataset",
        "subset_key": "all",
        "description": "synthetic evidence item",
        "source": "synthetic source",
        "ground_condition": "not_applicable",
        "dimension": "not_applicable",
        "consumers": ["doc:synthetic"],
    }
    payload.update(overrides)
    return payload


def circularity_payload() -> Payload:
    """Synthetic evidence registry covering every role, a 2D rate item and a scope restriction."""
    return {
        "version": "0.1.0",
        "description": "synthetic evidence registry",
        "items": [
            _evidence("regulation_prior", "prior", kb_fact_ids=["vehicle-03"], consumers=["pack:f2_2024_test.*"]),
            _evidence(
                "two_d_rate_constants",
                "prior",
                ground_condition="not_applicable",
                dimension="2D",
                consumers=["pack:*.lag_constant_separation"],
            ),
            _evidence(
                "held_out_angles",
                "validation",
                ground_condition="moving",
                dimension="3D",
                consumers=["gate:G6 held-out angle test"],
            ),
            _evidence("venue_cases", "plausibility", applies_to_packs=["f2_2024_test"], dimension="full_scale"),
            _evidence("circular_check", "labelled_circular", circular_with=["regulation_prior"]),
            _evidence("what_if_values", "scenario_only", consumers=["scenario:synthetic_what_if"]),
        ],
        "scope_restrictions": [
            {
                "restriction_id": "no_loop_limits_in_packs",
                "kb_fact_ids": ["hysteresis-05"],
                "parameter_name_markers": ["loop_width"],
                "reason": "synthetic restriction (ADR-0007 decision 4)",
            }
        ],
    }


def kb_registry_payload() -> Payload:
    """Synthetic KB fact registry with one cited fact."""
    return {
        "knowledge_base": "docs/knowledge_base.md",
        "knowledge_base_sha256": "c" * 64,
        "generated_by": "uv run python -m adtfs.core.packs write-kb-facts",
        "facts": {
            "vehicle-03": {
                "verdict": "confirmed",
                "confidence": "high",
                "critical": True,
                "topic": "vehicle",
                "section": "Synthetic section",
                "line": 10,
                "cited_by": ["pack:f2_2024_test"],
            }
        },
    }


def deep(payload: Payload) -> Payload:
    """Deep copy for mutation in negative tests."""
    return copy.deepcopy(payload)


def examples() -> dict[str, tuple[type[Any], Payload]]:
    """Valid payloads keyed by case name: every exported model, plus second variants of some documents."""
    channel_map = fastf1_channel_map_payload()
    return {
        "VehiclePack": (VehiclePack, f2_pack_payload()),
        "ParameterSpec": (ParameterSpec, synthetic_parameter()),
        "ChannelSpec": (ChannelSpec, channel_map["channels"][0]),
        "ChannelMap": (ChannelMap, channel_map),
        "ChannelMap_marelli": (ChannelMap, marelli_channel_map_payload()),
        "StreamFrameSpec": (StreamFrameSpec, stream_frame_payload()),
        "ProvenanceRecord": (ProvenanceRecord, provenance_payload()),
        "ProvenanceRecord_ingest": (ProvenanceRecord, ingest_provenance_payload()),
        "TrackLookupResult": (TrackLookupResult, track_lookup_payload()),
        "LocalizationPosterior": (LocalizationPosterior, localization_payload()),
        "KinematicPosteriorSpec": (KinematicPosteriorSpec, kinematic_spec_payload()),
        "ModelSpec": (ModelSpec, model_spec_payload()),
        "StreamOutput": (StreamOutput, stream_output_payload()),
        "EventRecord": (EventRecord, event_record_payload()),
        "AttributionRecord": (AttributionRecord, attribution_payload()),
        "FixCard": (FixCard, fix_card_payload()),
        "ParetoReport": (ParetoReport, pareto_report_payload()),
        "ScenarioConfig": (ScenarioConfig, scenario_payload()),
        "CircularityRegistry": (CircularityRegistry, circularity_payload()),
        "KBFactRegistry": (KBFactRegistry, kb_registry_payload()),
        "StreamState": (StreamState, {"session_id": "synthetic_session", "model_id": "rm7_relay_ar"}),
        "PosteriorStore": (
            PosteriorStore,
            {"store_id": "synthetic_store", "model_id": "rm7_relay_ar", "pack_id": "f2_2024_test"},
        ),
        "SynthWorld": (SynthWorld, {"world_id": "synthetic_world", "config_sha256": "d" * 64}),
    }
