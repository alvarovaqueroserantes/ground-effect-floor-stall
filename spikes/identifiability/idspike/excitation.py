"""Synthetic gap programs and T2-like / T1-like observation operators for the model-class recovery spike.

A record is one realization of a fixed four-part program (all gaps in metres, time step 0.5 ms):

A. slow and medium up/down sweeps through the whole prior band (quasi-static loop vs rate-dependent loop);
B. sinusoidal heave at reduced frequencies k = pi f L_nom / U in {0.02, 0.1, 0.3} plus a small-amplitude burst
   (minor loops);
C. kerb-like raised-cosine dips (depth 6-14 mm, 30-80 ms) on a high baseline;
D. holds inside the band approached from above (upper-branch survival, intrinsic hazard) and from below after a dip
   (branch memory).

The observation tiers are spike assumptions, not sourced constants:

* **T2-like**: 1 kHz, gap measured (white 0.1 mm), load noise 1 % of the attached level.
* **T1-like**: 200 Hz, gap estimated from the program without the road roughness the floor sees, plus an OU bias
  (0.8 mm, 2 s) and white noise (0.3 mm); load noise 3 %. The gap error RMS (~0.9 mm) is inside the G4 T1 ride-height
  limit of 1.5 mm (``docs/validation_gates.md``); the roughness scale follows the low class-A range of ``track-17``.

Noise streams: the OU gap bias, the white gap noise and the load noise are drawn from three independent generators
(:class:`NoiseStreams`). Tiers that share a ``noise_stream`` name (T1 and T1_nobias) receive identical white-noise and
load-noise draws, so T1_nobias is the T1 record with only the OU bias removed (paired design).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, filtfilt, lfilter, savgol_filter

from idspike.common import MM

DT_TRUTH = 5.0e-4  # truth integration step [s]
L_NOMINAL = 1.0  # nominal floor reference length known to the experimenter [m] (prior 0.5-1.5 m, equations.md)
H_REF = 20.0 * MM  # reference gap for the linear branch maps [m]


@dataclass(frozen=True)
class TierSpec:
    """Observation tier definition."""

    name: str
    fs: float
    gap_white_sd: float
    gap_bias_sd: float
    gap_bias_tau: float
    gap_sees_roughness: bool
    load_noise_frac: float
    drive_lowpass_hz: float | None
    deriv_window_s: float
    switch_width: float
    noise_stream: str  # tiers with the same name share white gap noise and load noise draws


T2 = TierSpec(
    name="T2",
    fs=1000.0,
    gap_white_sd=0.1 * MM,
    gap_bias_sd=0.0,
    gap_bias_tau=2.0,
    gap_sees_roughness=True,
    load_noise_frac=0.01,
    drive_lowpass_hz=None,
    deriv_window_s=0.031,
    switch_width=0.15 * MM,
    noise_stream="T2",
)
T1 = TierSpec(
    name="T1",
    fs=200.0,
    gap_white_sd=0.3 * MM,
    gap_bias_sd=0.8 * MM,
    gap_bias_tau=2.0,
    gap_sees_roughness=False,
    load_noise_frac=0.03,
    drive_lowpass_hz=25.0,
    deriv_window_s=0.045,
    switch_width=0.4 * MM,
    noise_stream="T1",
)
T1_NOBIAS = TierSpec(
    name="T1_nobias",
    fs=200.0,
    gap_white_sd=0.3 * MM,
    gap_bias_sd=0.0,
    gap_bias_tau=2.0,
    gap_sees_roughness=False,
    load_noise_frac=0.03,
    drive_lowpass_hz=25.0,
    deriv_window_s=0.045,
    switch_width=0.4 * MM,
    noise_stream="T1",
)  # paired sensitivity: the T1 record without the slow gap-estimate bias
TIERS = {"T2": T2, "T1": T1, "T1_nobias": T1_NOBIAS}


@dataclass
class GapProgram:
    """Truth-rate gap program (metres) with its components."""

    t: np.ndarray
    h_program: np.ndarray
    roughness: np.ndarray
    segment: np.ndarray  # 0 sweeps, 1 heave, 2 kerbs, 3 holds

    @property
    def h_true(self) -> np.ndarray:
        return np.asarray(self.h_program + self.roughness, dtype=np.float64)


class _Builder:
    """Piecewise-linear baseline knots plus additive oscillation and dip components."""

    def __init__(self, h0: float) -> None:
        self.knots_t: list[float] = [0.0]
        self.knots_h: list[float] = [h0]
        self.bursts: list[tuple[float, float, float, float]] = []  # (t0, duration, amplitude, frequency)
        self.dips: list[tuple[float, float, float]] = []  # (t_centre, duration, depth)
        self.segments: list[tuple[float, int]] = [(0.0, 0)]

    @property
    def now(self) -> float:
        return self.knots_t[-1]

    @property
    def level(self) -> float:
        return self.knots_h[-1]

    def ramp(self, target: float, duration: float) -> None:
        self.knots_t.append(self.now + duration)
        self.knots_h.append(target)

    def ramp_rate(self, target: float, rate: float) -> None:
        self.ramp(target, abs(target - self.level) / rate)

    def hold(self, duration: float) -> None:
        self.ramp(self.level, duration)

    def burst(self, amplitude: float, frequency: float, cycles: float) -> None:
        duration = cycles / frequency
        self.bursts.append((self.now, duration, amplitude, frequency))
        self.hold(duration)

    def dip(self, depth: float, duration: float, spacing: float) -> None:
        self.dips.append((self.now + 0.5 * spacing, duration, depth))
        self.hold(spacing)

    def mark(self, segment: int) -> None:
        self.segments.append((self.now, segment))


def _ou_series(rng: np.random.Generator, n: int, dt: float, sd: float, tau: float) -> np.ndarray:
    """Stationary Ornstein-Uhlenbeck samples with exact discretization (x_k = a x_{k-1} + sd sqrt(1-a^2) e_k)."""
    if sd <= 0.0:
        return np.zeros(n)
    a = float(np.exp(-dt / tau))
    innov = rng.standard_normal(n) * sd * np.sqrt(1.0 - a * a)
    x0 = rng.standard_normal() * sd
    out, _ = lfilter([1.0], [1.0, -a], innov, zi=np.array([a * x0]))
    return np.asarray(out, dtype=np.float64)


def build_program(rng: np.random.Generator, speed: float, roughness_sd: float = 0.25 * MM) -> GapProgram:
    """Draw one realization of the four-part gap program at the truth time step."""
    b = _Builder(30.0 * MM)
    # A. sweeps (slow ~3 mm/s, medium ~8 mm/s) over 6-34 mm
    r_slow = rng.uniform(2.5, 3.5) * MM
    r_med = rng.uniform(6.0, 10.0) * MM
    b.hold(1.0)
    for rate in (r_slow, r_med):
        b.ramp_rate(rng.uniform(5.0, 7.0) * MM, rate)
        b.hold(1.0)
        b.ramp_rate(rng.uniform(33.0, 35.0) * MM, rate)
        b.hold(1.0)
    # B. heave bursts at reduced frequencies k = pi f L / U
    b.mark(1)
    b.ramp(rng.uniform(17.0, 21.0) * MM, 1.0)
    for k_red, cycles in ((0.02, 2.0), (0.1, 5.0), (0.3, 10.0)):
        f = k_red * speed / (np.pi * L_NOMINAL)
        b.burst(9.0 * MM, f, cycles)
        b.hold(0.3)
    b.ramp(rng.uniform(14.0, 24.0) * MM, 0.5)
    f_small = 0.1 * speed / (np.pi * L_NOMINAL)
    b.burst(3.0 * MM, f_small, 5.0)
    b.ramp(30.0 * MM, 0.5)
    b.hold(0.5)
    # C. kerb-like dips on a high baseline
    b.mark(2)
    b.ramp(rng.uniform(25.0, 29.0) * MM, 0.5)
    for _ in range(6):
        b.dip(rng.uniform(6.0, 14.0) * MM, rng.uniform(0.03, 0.08), rng.uniform(1.0, 1.5))
    # D. holds inside the band from above and from below
    b.mark(3)
    levels = rng.permutation(np.array([15.0, 20.0, 25.0])) + rng.uniform(-1.5, 1.5, size=3)
    for level_mm in levels:
        level = float(level_mm) * MM
        b.ramp(32.0 * MM, 0.6)
        b.hold(0.4)
        b.ramp(level, 1.0)
        b.hold(1.2)
        b.ramp(32.0 * MM, 0.6)
        b.hold(0.4)
        b.ramp(7.0 * MM, 0.3)
        b.hold(0.3)
        b.ramp(level, 0.5)
        b.hold(1.2)
    b.ramp(32.0 * MM, 0.6)
    b.hold(0.5)

    n = int(np.ceil(b.now / DT_TRUTH)) + 1
    t = np.arange(n) * DT_TRUTH
    baseline = np.interp(t, np.asarray(b.knots_t), np.asarray(b.knots_h))
    baseline = gaussian_filter1d(baseline, sigma=0.03 / DT_TRUTH, mode="nearest")
    osc = np.zeros(n)
    for t0, duration, amplitude, frequency in b.bursts:
        i0 = int(t0 / DT_TRUTH)
        i1 = min(n, int((t0 + duration) / DT_TRUTH))
        tau = t[i0:i1] - t0
        taper = np.minimum(1.0, np.minimum(tau, duration - tau) / 0.25)
        envelope = 0.5 * (1.0 - np.cos(np.pi * np.clip(taper, 0.0, 1.0)))
        osc[i0:i1] += amplitude * envelope * np.sin(2.0 * np.pi * frequency * tau)
    for tc, duration, depth in b.dips:
        i0 = max(0, int((tc - 0.5 * duration) / DT_TRUTH))
        i1 = min(n, int((tc + 0.5 * duration) / DT_TRUTH) + 1)
        phase = (t[i0:i1] - (tc - 0.5 * duration)) / duration
        osc[i0:i1] -= depth * 0.5 * (1.0 - np.cos(2.0 * np.pi * np.clip(phase, 0.0, 1.0)))
    segment = np.zeros(n, dtype=np.int8)
    for t_start, seg in b.segments:
        segment[t >= t_start] = seg
    # Road roughness under the floor: two cascaded OU stages (smooth, ~5 Hz corner), scaled to roughness_sd.
    rough = _ou_series(rng, n, DT_TRUTH, 1.0, 0.03)
    a = float(np.exp(-DT_TRUTH / 0.03))
    rough2, _ = lfilter([1.0 - a], [1.0, -a], rough, zi=np.array([a * rough[0]]))
    rough2 = np.asarray(rough2, dtype=np.float64)
    rough2 *= roughness_sd / max(float(np.std(rough2)), 1e-12)
    return GapProgram(t=t, h_program=baseline + osc, roughness=rough2, segment=segment)


def decimate_mean(signal: np.ndarray, factor: int) -> np.ndarray:
    """Block-average decimation (crude anti-alias) by an integer factor."""
    m = signal.shape[0] // factor
    return signal[: m * factor].reshape(m, factor).mean(axis=1)


@dataclass
class NoiseStreams:
    """Independent generators for the OU gap bias, the white gap noise and the load noise of one record."""

    gap_bias: np.random.Generator
    gap_white: np.random.Generator
    load: np.random.Generator

    @classmethod
    def from_keys(cls, seed: int, *keys: int) -> NoiseStreams:
        """Three child streams of ``SeedSequence(seed, spawn_key=(*keys, i))`` for i = 0 (bias), 1 (gap), 2 (load)."""

        def child(i: int) -> np.random.Generator:
            return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(*keys, i)))

        return cls(child(0), child(1), child(2))

    @classmethod
    def from_generator(cls, rng: np.random.Generator) -> NoiseStreams:
        """Three independent child streams spawned from one generator (tests and ad-hoc use)."""
        a, b, c = rng.spawn(3)
        return cls(a, b, c)


@dataclass
class Observation:
    """Tier-level observed record plus the candidate drive signals."""

    tier: str
    dt: float
    speed: float
    h_obs: np.ndarray
    h_drive: np.ndarray
    hdot_drive: np.ndarray
    dh: np.ndarray
    y: np.ndarray
    y_clean: np.ndarray
    segment: np.ndarray
    gap_error_rms: float


def observe(
    program: GapProgram,
    load_clean: np.ndarray,
    tier: TierSpec,
    *,
    speed: float,
    load_scale: float,
    streams: NoiseStreams,
) -> Observation:
    """Apply a tier's sampling and noise model to truth-rate gap and load signals.

    The OU bias, white gap noise and load noise come from separate streams, so two tiers observed with identically
    seeded streams differ only in the noise terms whose settings differ (e.g. T1 vs T1_nobias: the OU bias only).
    """
    factor = round(1.0 / (tier.fs * DT_TRUTH))
    dt = factor * DT_TRUTH
    h_true = decimate_mean(program.h_true, factor)
    gap_basis = h_true if tier.gap_sees_roughness else decimate_mean(program.h_program, factor)
    n = h_true.shape[0]
    bias = _ou_series(streams.gap_bias, n, dt, tier.gap_bias_sd, tier.gap_bias_tau)
    h_obs = gap_basis + bias + streams.gap_white.standard_normal(n) * tier.gap_white_sd
    y_clean = decimate_mean(load_clean, factor)
    y = y_clean + streams.load.standard_normal(n) * tier.load_noise_frac * load_scale
    if tier.drive_lowpass_hz is not None:
        bb, aa = butter(4, tier.drive_lowpass_hz / (0.5 * tier.fs))
        h_drive = filtfilt(bb, aa, h_obs)
    else:
        h_drive = h_obs.copy()
    window = round(tier.deriv_window_s / dt) | 1
    hdot = savgol_filter(h_obs, window_length=max(window, 5), polyorder=2, deriv=1, delta=dt)
    segment = program.segment[: n * factor : factor]
    return Observation(
        tier=tier.name,
        dt=dt,
        speed=speed,
        h_obs=h_obs,
        h_drive=np.ascontiguousarray(h_drive),
        hdot_drive=np.ascontiguousarray(hdot),
        dh=np.ascontiguousarray(H_REF - h_drive),
        y=y,
        y_clean=y_clean,
        segment=segment,
        gap_error_rms=float(np.sqrt(np.mean((h_obs - h_true) ** 2))),
    )
