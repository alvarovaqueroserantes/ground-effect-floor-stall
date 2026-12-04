"""Synthetic test inputs: a small MoTeC .ld file written with ldparser and an ACTI-like stint with known conventions."""

from __future__ import annotations

import datetime
import math
import struct
from dataclasses import dataclass
from pathlib import Path

import ldparser
import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
G0 = 9.80665
RADIUS_MM = 280.0
RIDE_HEIGHT_STATIC_MM = {"F": 30.0, "R": 60.0}
TRAVEL_SLOPE = -0.9
RADIUS_SLOPE = 1.2


@dataclass(frozen=True)
class SyntheticChannel:
    name: str
    short_name: str
    unit: str
    frequency_hz: int
    values: FloatArray
    dtype: type[np.generic]
    shift: int = 0
    mul: int = 1
    scale: int = 1
    dec: int = 0


def write_ld(path: Path, channels: list[SyntheticChannel], *, driver: str = "") -> None:
    """Write ``channels`` to ``path`` through ldparser's own writer."""
    head_size = struct.calcsize(ldparser.ldHead.fmt)
    event_size = struct.calcsize(ldparser.ldEvent.fmt)
    chan_size = struct.calcsize(ldparser.ldChan.fmt)
    meta_ptr = head_size + event_size
    data_ptr = meta_ptr + len(channels) * chan_size
    event = ldparser.ldEvent("TESTEVENT", "HOTLAP", "synthetic file", 0, None)
    head = ldparser.ldHead(
        meta_ptr,
        data_ptr,
        head_size,
        event,
        driver,
        "test_vehicle",
        "test_venue",
        datetime.datetime(2024, 2, 29, 15, 31, 0),
        "synthetic",
    )
    chans = []
    previous, current = 0, meta_ptr
    for index, spec in enumerate(channels):
        following = current + chan_size if index < len(channels) - 1 else 0
        chan = ldparser.ldChan(
            None,
            current,
            previous,
            following,
            data_ptr,
            len(spec.values),
            spec.dtype,
            spec.frequency_hz,
            spec.shift,
            spec.mul,
            spec.scale,
            spec.dec,
            spec.name,
            spec.short_name,
            spec.unit,
        )
        chan._data = np.asarray(spec.values, dtype=np.float64)
        data_ptr += len(spec.values) * np.dtype(spec.dtype).itemsize
        previous, current = current, following
        chans.append(chan)
    ldparser.ldData(head, chans).write(str(path))


def hold(values: FloatArray, factor: int) -> FloatArray:
    """Sample-and-hold: keep every ``factor``-th sample and repeat it (ACTI writes 100 Hz rows from ~50 Hz updates)."""
    held = np.repeat(values[::factor], factor)[: len(values)]
    result: FloatArray = held.astype(np.float64)
    return result


def acti_like_stint(laps: int = 4, lap_length_m: float = 2400.0, seed: int = 7) -> dict[str, FloatArray]:
    """Columns of an ACTI-style 100 Hz log with known truth.

    World: right-handed, Z up; the lap is clockwise overall but contains left and right turns. ACTI-style signs:
    lateral and longitudinal acceleration ISO-like, yaw rate positive clockwise, pitch positive nose-up and roll
    positive left side up, both world-referenced (grade and bank included); suspension travel positive in compression.
    """
    rng = np.random.default_rng(seed)
    ds = 0.25
    s_lap = np.arange(0.0, lap_length_m, ds)
    heading = -2.0 * math.pi * s_lap / lap_length_m + 1.0 * np.sin(4.0 * math.pi * s_lap / lap_length_m)
    curvature = np.gradient(heading, ds)
    x_lap = np.cumsum(np.cos(heading)) * ds
    y_lap = np.cumsum(np.sin(heading)) * ds
    # long crest plus short undulations (30 m wavelength) that load the tyres measurably when driven over
    z_lap = 6.0 * np.sin(2.0 * math.pi * s_lap / lap_length_m) + 0.03 * np.sin(2.0 * math.pi * s_lap / 30.0)
    grade = np.gradient(z_lap, ds)
    bank_deg = 2.0 * np.cos(6.0 * math.pi * s_lap / lap_length_m)

    columns: dict[str, list[FloatArray]] = {}
    lap_clock_offset = 0.0
    for lap in range(laps):
        speed_scale = 1.0 - 0.08 * lap
        v_s = speed_scale * (45.0 + 12.0 * np.cos(4.0 * math.pi * s_lap / lap_length_m + 0.5))
        dt_s = ds / v_s
        t_lap = np.cumsum(dt_s)
        t_grid = np.arange(0.0, t_lap[-1], 0.01)
        s_grid = np.interp(t_grid, t_lap, s_lap)

        def at(values: FloatArray, s: FloatArray = s_grid) -> FloatArray:
            return np.interp(s, s_lap, values)

        v = at(v_s)
        kappa = at(curvature)
        a_y = v**2 * kappa
        a_x = np.gradient(v, 0.01)
        r_iso = v * kappa
        z = at(z_lap)
        a_z = np.gradient(np.gradient(z, 0.01), 0.01)
        mass_load = 2000.0 + 0.25 * v**2
        lateral = 350.0 * a_y / G0 * 4.0
        longitudinal = 300.0 * a_x / G0 * 4.0
        vertical = 800.0 * a_z / G0
        loads = {
            "FL": mass_load - lateral / 4 - longitudinal / 4 + vertical,
            "FR": mass_load + lateral / 4 - longitudinal / 4 + vertical,
            "RL": mass_load - lateral / 4 + longitudinal / 4 + vertical,
            "RR": mass_load + lateral / 4 + longitudinal / 4 + vertical,
        }
        travel = {c: loads[c] / 150.0 for c in loads}
        dive = 0.5 * (travel["FL"] + travel["FR"]) - 0.5 * (travel["RL"] + travel["RR"])
        susp_roll = 0.5 * (travel["FR"] + travel["RR"]) - 0.5 * (travel["FL"] + travel["RL"])
        pitch_acti = np.degrees(np.arctan(at(grade))) - 0.05 * dive
        roll_acti = at(bank_deg) + 0.08 * susp_roll

        def noisy(values: FloatArray, sigma: float) -> FloatArray:
            return values + rng.normal(0.0, sigma, len(values))

        lap_values = {
            "Lap Time": t_grid + 0.01 + lap_clock_offset * 0.0,
            "Ground Speed": v * 3.6,
            "Car Coord X": at(x_lap),
            "Car Coord Y": at(y_lap),
            "Car Coord Z": z,
            "Chassis Velocity X": v,
            "Chassis Velocity Y": noisy(np.zeros_like(v), 0.05),
            "Chassis Velocity Z": noisy(np.zeros_like(v), 0.01),
            "CG Accel Longitudinal": noisy(a_x / G0, 0.01),
            "CG Accel Lateral": noisy(a_y / G0, 0.01),
            "CG Accel Vertical": noisy(a_z / G0, 0.01),
            "Chassis Yaw Rate": noisy(-np.degrees(r_iso), 0.2),
            "Chassis Pitch Angle": noisy(pitch_acti, 0.01),
            "Chassis Roll Angle": noisy(roll_acti, 0.01),
            "Chassis Pitch Rate": np.gradient(pitch_acti, 0.01),
            "Chassis Roll Rate": np.gradient(roll_acti, 0.01),
            "Steering Angle": noisy(-np.degrees(kappa * 3.0) * 12.0, 0.5),
            "CG Height": 280.0 - 0.004 * v**2,
            "Num Tires Off Track": np.zeros_like(v),
            "In Pit": np.zeros_like(v),
        }
        for corner in ("FL", "FR", "RL", "RR"):
            lap_values[f"Tire Load {corner}"] = noisy(loads[corner], 5.0)
            lap_values[f"Suspension Travel {corner}"] = noisy(travel[corner], 0.02)
            lap_values[f"Max Sus Travel {corner}"] = np.full_like(v, 80.0)
            lap_values[f"Tire Loaded Radius {corner}"] = noisy(RADIUS_MM - loads[corner] / 250.0, 0.3)
        # Ride height per axle (left equals right, as in the ACTI export): a known linear geometric map of mean axle
        # travel and mean axle loaded radius plus a small independent residual.
        for axle, (left, right) in {"F": ("FL", "FR"), "R": ("RL", "RR")}.items():
            mean_travel = 0.5 * (lap_values[f"Suspension Travel {left}"] + lap_values[f"Suspension Travel {right}"])
            mean_radius = 0.5 * (lap_values[f"Tire Loaded Radius {left}"] + lap_values[f"Tire Loaded Radius {right}"])
            height = noisy(
                RIDE_HEIGHT_STATIC_MM[axle] + TRAVEL_SLOPE * mean_travel + RADIUS_SLOPE * (mean_radius - RADIUS_MM),
                0.05,
            )
            lap_values[f"Ride Height {left}"] = height
            lap_values[f"Ride Height {right}"] = height.copy()
        for name, values in lap_values.items():
            columns.setdefault(name, []).append(values)
        lap_clock_offset += t_grid[-1]
    stitched = {name: np.concatenate(parts) for name, parts in columns.items()}
    return {name: hold(values, 2) for name, values in stitched.items()}
