"""Parquet contract written by the FastF1 ingest tool (read by ``adtfs.data.fastf1_store`` in the main environment).

Every Parquet file carries the key-value metadata ``adtfs.schema`` (one of the ``*_SCHEMA_ID`` values below) and
``adtfs.ingest`` (JSON with the per-file ingest statistics). Units are SI except where the column name says otherwise.
Sourced constants cite knowledge-base fact ids (``docs/knowledge_base.md``).
"""

from __future__ import annotations

from typing import Final

TOOL_NAME: Final = "adtfs-ingest-fastf1"
SOURCE_LABEL: Final = "FastF1 3.8.3 / Formula 1 live timing"
LICENCE_LABEL: Final = "LicenseRef-F1-timing-data-rights-unclear"  # docs/license_register.md section 3.1
LICENCE_NOTE: Final = "F1 timing data rights unclear; research only (KB telemetry-17)"
LEGACY_LICENCE_LABELS: Final = frozenset({"F1 data rights unclear - research only"})
"""Prose labels written before the register's ``LicenseRef`` identifier was adopted (relabelled in place)."""
JOLPICA_LICENCE_LABEL: Final = "LicenseRef-Jolpica-F1-data-unverified"  # docs/license_register.md section 3.1
SCHEDULE_URL_PREFIX: Final = "https://raw.githubusercontent.com/theOehrly/f1schedule/"
"""FastF1 3.8.3 default event-schedule backend (docs/data_sources.md row "FastF1 event-schedule data")."""
LIVETIMING_BASE_URL: Final = "https://livetiming.formula1.com"

CAR_SCHEMA_ID: Final = "adtfs.fastf1.car.v1"
POS_SCHEMA_ID: Final = "adtfs.fastf1.pos.v1"
LAPS_SCHEMA_ID: Final = "adtfs.fastf1.laps.v1"
MANIFEST_SCHEMA_ID: Final = "adtfs.fastf1.session_manifest.v1"
META_SCHEMA_KEY: Final = b"adtfs.schema"
META_INGEST_KEY: Final = b"adtfs.ingest"

KPH_TO_MPS: Final = 1.0 / 3.6  # Speed is km/h in 1 km/h steps (telemetry-03)
POSITION_UNIT_M: Final = 0.1  # X/Y/Z are integers in 1/10 m from 2020 (telemetry-03, telemetry-04)
THROTTLE_MAX_PCT: Final = 100  # 0-100 %, 104 = error/unavailable (telemetry-03)
GEAR_MIN: Final = 0
GEAR_MAX: Final = 8  # nGear 0-8 (telemetry-06)
BRAKE_OFF_RAW: Final = 0
BRAKE_ON_RAW: Final = 100  # raw brake is 0 or 100 (telemetry-06); any other raw code is invalid

CAR_COLUMNS: Final = (
    "t_ns",
    "session_time_ns",
    "speed_mps",
    "rpm",
    "n_gear",
    "throttle_pct",
    "brake",
    "brake_raw",
    "drs",
    "speed_measured",
    "rpm_measured",
    "gear_measured",
    "throttle_measured",
    "brake_measured",
    "drs_measured",
)
POS_COLUMNS: Final = ("t_ns", "session_time_ns", "x_m", "y_m", "z_m", "status", "xyz_measured")
LAPS_COLUMNS: Final = (
    "driver_number",
    "driver",
    "team",
    "lap_number",
    "stint",
    "lap_start_date_ns",
    "lap_start_session_time_ns",
    "lap_end_session_time_ns",
    "lap_time_ns",
    "sector1_time_ns",
    "sector2_time_ns",
    "sector3_time_ns",
    "sector1_session_time_ns",
    "sector2_session_time_ns",
    "sector3_session_time_ns",
    "pit_in_session_time_ns",
    "pit_out_session_time_ns",
    "track_status",
    "is_accurate",
    "deleted",
    "deleted_reason",
    "fastf1_generated",
    "compound",
    "tyre_life_laps",
    "fresh_tyre",
    "is_personal_best",
    "position",
    "speed_i1_kph",
    "speed_i2_kph",
    "speed_fl_kph",
    "speed_st_kph",
)
