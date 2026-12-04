"""Model-class recovery experiment: truth worlds, candidate fitting, selection by BIC and held-out error.

For each (truth class, replicate) a truth world is drawn from spike priors and simulated on two independent program
realizations (training and held-out, different speeds). Each tier observes both records; three candidate classes are
fitted to the training record by maximum likelihood (Latin-hypercube screening, multi-start bounded Nelder-Mead,
polish restart) with the linear branch map profiled out (variable projection). Selection uses BIC on the training
record and open-loop (gap-driven) RMSE on the held-out record.

Like-for-like scoring (orchestrator decision D8): every candidate class is scored with the same likelihood type, the
open-loop Gaussian profile likelihood of its gap-driven expected attachment (the relay uses its mean-field E[X]). The
two-mode relay filter, which re-synchronizes the relay mode with the observed load at every sample, is evaluated only
as a diagnostic at the fitted relay optimum; it never enters selection. Start budgets are symmetric: every class gets
the same blind first pass and a refinement pass from its own optimum plus exactly two seeds from each other class,
each class with its own random stream.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm, qmc

from idspike.common import MM
from idspike.excitation import (
    DT_TRUTH,
    H_REF,
    L_NOMINAL,
    TIERS,
    NoiseStreams,
    Observation,
    TierSpec,
    build_program,
    observe,
)
from idspike.floor_models import (
    CLASS_GK,
    CLASS_PREISACH,
    CLASS_RELAY,
    CLASSES,
    gaussian_profile_loglik,
    gk_candidate,
    load_coefficient,
    map_least_squares,
    preisach_candidate,
    relay_filter,
    relay_meanfield,
    simulate_gk_truth,
    simulate_preisach_truth,
    simulate_relay_truth,
    two_mode_least_squares,
)

LAMBDA_SWITCH = 500.0  # soft-relay switching rate for candidates [1/s]
N_CANDIDATE_RELAYS = 12
N_TRUTH_RELAYS = 12
LOGISTIC_PER_NORMAL_SD = math.sqrt(2.0 * math.pi) / 4.0  # logistic width with the same centre slope as Phi(x/sd)
LIKELIHOOD = "open_loop_gaussian_profile"  # the one likelihood type used to score every candidate class
SEEDS_PER_OTHER_CLASS = 2  # cross seeds each class receives from each other class in the refinement pass
NOISE_STREAMS = tuple(dict.fromkeys(t.noise_stream for t in TIERS.values()))  # ("T2", "T1")


# ----------------------------------------------------------------------------------------------------------------------
# Truth worlds
# ----------------------------------------------------------------------------------------------------------------------
@dataclass
class TruthWorld:
    """One synthetic floor with a fixed truth class and parameters (SI units)."""

    cls: str
    floor_length: float
    loss: float
    c_a0: float
    c_a1: float
    speed_train: float
    speed_test: float
    params: dict[str, float]
    thresholds_s: np.ndarray = field(default_factory=lambda: np.zeros(0))
    thresholds_r: np.ndarray = field(default_factory=lambda: np.zeros(0))
    weights: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def summary(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "class": self.cls,
            "floor_length_m": self.floor_length,
            "loss_fraction": self.loss,
            "c_a0_m2": self.c_a0,
            "c_a1_m2_per_m": self.c_a1,
            "speed_train_mps": self.speed_train,
            "speed_test_mps": self.speed_test,
        }
        out.update(self.params)
        return out


def sample_truth(cls: str, rng: np.random.Generator) -> TruthWorld:
    """Draw a truth world from the spike priors (KB ids in the module and report docs)."""
    floor_length = rng.uniform(0.5, 1.5)  # L_f prior 0.5-1.5 m (docs/equations.md section 0)
    loss = rng.uniform(0.10, 0.40)  # stall loss prior 10-40 % (aero-20)
    c_a0 = rng.uniform(1.0, 1.4)
    c_a1 = rng.uniform(5.0, 25.0)
    speeds = rng.uniform(45.0, 75.0, size=2)
    world = TruthWorld(cls, floor_length, loss, c_a0, c_a1, float(speeds[0]), float(speeds[1]), {})
    c_sep = rng.uniform(1.0, 4.0)  # lag constants c in [1, 8], tau_att >= tau_sep (equations.md section 5)
    c_att = rng.uniform(c_sep, 8.0)
    if cls == CLASS_GK:
        world.params = {
            "h_c_mm": rng.uniform(14.0, 24.0),
            "sigma_w_mm": math.exp(rng.uniform(math.log(0.4), math.log(2.0))),
            "c1": rng.uniform(1.0, 8.0),  # tau1 in convective times (hysteresis-02: 4.24 c/U for airfoils)
            "c2": rng.uniform(0.5, 8.0),
        }
    elif cls == CLASS_RELAY:
        c0 = 10.0 ** rng.uniform(-4.0, -1.0)  # c0 ~ logU(1e-4, 0.1) (ADR-0004)
        kappa = 10.0 ** rng.uniform(0.0, 2.0)  # kappa_env ~ logU(1, 100) (ADR-0004)
        world.params = {
            "h_s_mm": rng.uniform(12.0, 20.0),
            "delta_mm": rng.uniform(3.0, 8.0),
            "c_sep": c_sep,
            "c_att": c_att,
            "c0": c0,
            "kappa_env": kappa,
        }
    elif cls == CLASS_PREISACH:
        h_s = rng.uniform(12.0, 20.0)
        delta = rng.uniform(3.0, 8.0)
        spread = rng.uniform(0.8, 3.0)
        z = np.sort(rng.standard_normal(N_TRUTH_RELAYS))
        world.thresholds_s = (h_s + spread * z) * MM
        world.thresholds_r = world.thresholds_s + delta * rng.uniform(0.85, 1.15, size=N_TRUTH_RELAYS) * MM
        world.weights = rng.dirichlet(np.full(N_TRUTH_RELAYS, 8.0))
        world.params = {
            "h_s_mm": h_s,
            "delta_mm": delta,
            "spread_mm": spread,
            "c_sep": c_sep,
            "c_att": c_att,
            "n_relays": float(N_TRUTH_RELAYS),
        }
    else:
        raise ValueError(f"unknown class {cls}")
    return world


def simulate_world(
    world: TruthWorld, h: np.ndarray, speed: float, rng: np.random.Generator
) -> tuple[np.ndarray, dict[str, float]]:
    """Simulate truth attachment and speed-normalized load for a truth-rate gap trace."""
    p = world.params
    conv = world.floor_length / speed
    diag: dict[str, float] = {}
    if world.cls == CLASS_GK:
        hdot = np.gradient(h, DT_TRUTH)
        x = simulate_gk_truth(h, hdot, DT_TRUTH, p["h_c_mm"] * MM, p["sigma_w_mm"] * MM, p["c1"] * conv, p["c2"] * conv)
    elif world.cls == CLASS_RELAY:
        h_s = p["h_s_mm"] * MM
        h_r = h_s + p["delta_mm"] * MM
        lam0 = p["c0"] * p["kappa_env"] / conv
        x, mode, n_hazard = simulate_relay_truth(
            h, DT_TRUTH, h_s, h_r, p["c_sep"] * conv, p["c_att"] * conv, lam0, rng.random(int(h.shape[0]))
        )
        exposure = float(np.sum((mode == 1) & (h >= h_s) & (h <= h_r)) * DT_TRUTH)
        diag = {
            "lambda0_per_s": lam0,
            "hazard_stalls": float(n_hazard),
            "attached_in_band_time_s": exposure,
            "expected_hazard_stalls": lam0 * exposure,
        }
    else:
        x = simulate_preisach_truth(
            h, DT_TRUTH, world.thresholds_s, world.thresholds_r, world.weights, p["c_sep"] * conv, p["c_att"] * conv
        )
        diag = {"partial_fraction": float(np.mean((x > 0.05) & (x < 0.95)))}
    load = load_coefficient(h, x, world.c_a0, world.c_a1, world.loss, H_REF)
    diag["attached_fraction"] = float(np.mean(x > 0.5))
    return load, diag


# ----------------------------------------------------------------------------------------------------------------------
# Candidate parameterizations
# ----------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ParamSpec:
    name: str
    lo: float
    hi: float
    log: bool


CANDIDATE_SPECS: dict[str, tuple[ParamSpec, ...]] = {
    CLASS_GK: (
        ParamSpec("h_c_mm", 5.0, 35.0, False),
        ParamSpec("width_mm", 0.1, 6.0, True),
        ParamSpec("c1", 0.3, 20.0, True),
        ParamSpec("c2", 0.0, 20.0, False),
    ),
    CLASS_RELAY: (
        ParamSpec("h_s_mm", 5.0, 35.0, False),
        ParamSpec("delta_mm", 0.2, 15.0, True),
        ParamSpec("c_sep", 0.3, 20.0, True),
        ParamSpec("r_att", 1.0, 8.0, True),
        ParamSpec("log10_c0k", -6.0, 1.0, False),  # c0 kappa_env <= 10 (ADR-0004 prior bounds)
    ),
    CLASS_PREISACH: (
        ParamSpec("h_s_mm", 5.0, 35.0, False),
        ParamSpec("delta_mm", 0.2, 15.0, True),
        ParamSpec("spread_mm", 0.05, 6.0, True),
        ParamSpec("c_sep", 0.3, 20.0, True),
        ParamSpec("r_att", 1.0, 8.0, True),
    ),
}
MAP_PARAMS = 4  # (b0, b1, d0, d1) profiled
NOISE_PARAMS = 1
PREISACH_Z = norm.ppf((np.arange(N_CANDIDATE_RELAYS) + 0.5) / N_CANDIDATE_RELAYS)


def n_parameters(cls: str) -> int:
    return len(CANDIDATE_SPECS[cls]) + MAP_PARAMS + NOISE_PARAMS


def unit_to_physical(u: np.ndarray, specs: tuple[ParamSpec, ...]) -> np.ndarray:
    out = np.empty(len(specs))
    for i, s in enumerate(specs):
        ui = min(max(float(u[i]), 0.0), 1.0)
        if s.log:
            out[i] = math.exp(math.log(s.lo) + ui * (math.log(s.hi) - math.log(s.lo)))
        else:
            out[i] = s.lo + ui * (s.hi - s.lo)
    return out


def physical_to_unit(theta: np.ndarray, specs: tuple[ParamSpec, ...]) -> np.ndarray:
    out = np.empty(len(specs))
    for i, s in enumerate(specs):
        v = min(max(float(theta[i]), s.lo), s.hi)
        if s.log:
            out[i] = (math.log(v) - math.log(s.lo)) / (math.log(s.hi) - math.log(s.lo))
        else:
            out[i] = (v - s.lo) / (s.hi - s.lo)
    return out


@dataclass
class Workspace:
    """Preallocated buffers for one observation record."""

    x: np.ndarray
    post: np.ndarray
    xa: np.ndarray
    xs: np.ndarray

    @classmethod
    def for_obs(cls, obs: Observation) -> Workspace:
        n = obs.y.shape[0]
        return cls(np.empty(n), np.empty(n), np.empty(n), np.empty(n))


def attachment_trace(
    cls: str,
    theta: np.ndarray,
    obs: Observation,
    tier: TierSpec,
    ws: Workspace,
    *,
    lambda_switch: float = LAMBDA_SWITCH,
) -> np.ndarray:
    """Open-loop attachment (or its expectation) of a candidate driven by the observed gap."""
    conv = L_NOMINAL / obs.speed
    if cls == CLASS_GK:
        gk_candidate(
            obs.h_drive, obs.hdot_drive, obs.dt, theta[0] * MM, theta[1] * MM, theta[2] * conv, theta[3] * conv, ws.x
        )
    elif cls == CLASS_RELAY:
        h_s = theta[0] * MM
        tau_sep = theta[2] * conv
        relay_meanfield(
            obs.h_drive,
            obs.dt,
            h_s,
            h_s + theta[1] * MM,
            tier.switch_width,
            lambda_switch,
            10.0 ** theta[4] / conv,
            tau_sep,
            tau_sep * theta[3],
            ws.x,
        )
    else:
        hs = (theta[0] + theta[2] * PREISACH_Z) * MM
        tau_sep = theta[3] * conv
        preisach_candidate(
            obs.h_drive,
            obs.dt,
            hs,
            hs + theta[1] * MM,
            tier.switch_width,
            lambda_switch,
            tau_sep,
            tau_sep * theta[4],
            ws.x,
        )
    return ws.x


def negative_loglik(
    cls: str,
    theta: np.ndarray,
    obs: Observation,
    tier: TierSpec,
    ws: Workspace,
    *,
    lambda_switch: float = LAMBDA_SWITCH,
) -> tuple[float, np.ndarray, float]:
    """Open-loop negative log-likelihood of the training record, with the fitted branch map and noise sd.

    The same likelihood type for every class: the candidate's gap-driven attachment trace (expected attachment for the
    stochastic relay) enters the profiled linear branch map, and the residuals are scored as iid Gaussian with the
    variance profiled out. ``lambda_switch`` is the soft-relay switching rate of the relay and Preisach candidates.
    """
    n = obs.y.shape[0]
    x = attachment_trace(cls, theta, obs, tier, ws, lambda_switch=lambda_switch)
    beta, rss = map_least_squares(obs.y, obs.dh, x)
    sigma = math.sqrt(max(rss / n, 1e-300))
    return -gaussian_profile_loglik(rss, n), beta, sigma


def relay_filtered_negll(
    theta: np.ndarray,
    obs: Observation,
    tier: TierSpec,
    ws: Workspace,
    *,
    em_iterations: int,
    em_tol: float,
    lambda_switch: float = LAMBDA_SWITCH,
) -> float:
    """Diagnostic only: relay negative log-likelihood by the closed-loop two-mode filter with an EM-refined map.

    The filter updates the mode posterior from the observed load at every sample, a latent-state correction that the
    open-loop GK and Preisach scores do not get. It is reported next to the open-loop score to quantify the asymmetry
    of the superseded design and is never used for selection.
    """
    n = obs.y.shape[0]
    x = attachment_trace(CLASS_RELAY, theta, obs, tier, ws, lambda_switch=lambda_switch)
    beta, rss = map_least_squares(obs.y, obs.dh, x)
    sigma = math.sqrt(max(rss / n, 1e-300))
    conv = L_NOMINAL / obs.speed
    h_s = theta[0] * MM
    h_r = h_s + theta[1] * MM
    tau_sep = theta[2] * conv
    tau_att = tau_sep * theta[3]
    lam0 = 10.0 ** theta[4] / conv
    best_ll = -math.inf
    for it in range(em_iterations + 1):
        ll = relay_filter(
            obs.h_drive,
            obs.dh,
            obs.y,
            obs.dt,
            h_s,
            h_r,
            tier.switch_width,
            lambda_switch,
            lam0,
            tau_sep,
            tau_att,
            beta,
            sigma,
            ws.post,
            ws.xa,
            ws.xs,
        )
        gain = ll - best_ll
        best_ll = max(best_ll, ll)
        if it == em_iterations or (em_tol >= 0.0 and gain < em_tol):
            break
        beta, sigma = two_mode_least_squares(obs.y, obs.dh, ws.post, ws.xa, ws.xs)
    return -best_ll


def predict_load(
    cls: str,
    theta: np.ndarray,
    beta: np.ndarray,
    obs: Observation,
    tier: TierSpec,
    *,
    lambda_switch: float = LAMBDA_SWITCH,
) -> np.ndarray:
    """Open-loop load prediction for a record (held-out criterion)."""
    ws = Workspace.for_obs(obs)
    x = attachment_trace(cls, theta, obs, tier, ws, lambda_switch=lambda_switch)
    return np.asarray(beta[0] + beta[1] * obs.dh + x * (beta[2] + beta[3] * obs.dh))


def truth_in_candidate_space(world: TruthWorld) -> np.ndarray:
    """Map truth parameters into the parameterization of the matching candidate class (optimizer diagnostics)."""
    p = world.params
    scale = world.floor_length / L_NOMINAL
    if world.cls == CLASS_GK:
        return np.array(
            [p["h_c_mm"], p["sigma_w_mm"] * LOGISTIC_PER_NORMAL_SD, p["c1"] * scale, p["c2"] * scale], dtype=np.float64
        )
    if world.cls == CLASS_RELAY:
        return np.array(
            [
                p["h_s_mm"],
                p["delta_mm"],
                p["c_sep"] * scale,
                p["c_att"] / p["c_sep"],
                math.log10(p["c0"] * p["kappa_env"] / scale),
            ],
            dtype=np.float64,
        )
    w = world.weights
    hs_mm = world.thresholds_s / MM
    mean_hs = float(np.sum(w * hs_mm))
    spread = float(np.sqrt(np.sum(w * (hs_mm - mean_hs) ** 2)))
    delta = float(np.sum(w * (world.thresholds_r - world.thresholds_s)) / MM)
    return np.array([mean_hs, delta, spread, p["c_sep"] * scale, p["c_att"] / p["c_sep"]], dtype=np.float64)


# ----------------------------------------------------------------------------------------------------------------------
# Fitting
# ----------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class FitSettings:
    n_screen: int = 48
    n_starts: int = 4
    maxfev: int = 350
    polish_maxfev: int = 200
    refine_maxfev: int = 200
    n_topup: int = 16  # Latin-hypercube top-up screen of every refinement pass (equal for all classes)
    simplex_step: float = 0.08
    min_start_distance: float = 0.15
    diagnostic_em_iterations: int = 40  # relay filter diagnostic only (never used for selection)
    diagnostic_em_tol: float = 0.05
    lambda_switch: float = LAMBDA_SWITCH  # soft-relay switching rate of the relay and Preisach candidates


@dataclass
class FitResult:
    cls: str
    theta: np.ndarray
    beta: np.ndarray
    sigma: float
    negll: float
    bic: float
    n_evals: int
    start_negll: list[float]
    seconds: float
    passes: int = 1
    starts_per_pass: list[int] = field(default_factory=list)
    seeds_per_pass: list[int] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        specs = CANDIDATE_SPECS[self.cls]
        return {
            "params": {s.name: float(v) for s, v in zip(specs, self.theta, strict=True)},
            "beta": [float(b) for b in self.beta],
            "sigma": self.sigma,
            "negll": self.negll,
            "bic": self.bic,
            "likelihood": LIKELIHOOD,
            "n_evals": self.n_evals,
            "start_negll": self.start_negll,
            "starts_per_pass": self.starts_per_pass,
            "cross_seeds_per_pass": self.seeds_per_pass,
            "seconds": self.seconds,
            "passes": self.passes,
        }


def _initial_simplex(u0: np.ndarray, step: float) -> np.ndarray:
    d = u0.shape[0]
    simplex = np.tile(u0, (d + 1, 1))
    for i in range(d):
        simplex[i + 1, i] = u0[i] + step if u0[i] + step <= 1.0 else u0[i] - step
    return simplex


def fit_candidate(
    cls: str,
    obs: Observation,
    tier: TierSpec,
    rng: np.random.Generator,
    *,
    settings: FitSettings | None = None,
    seeds: list[np.ndarray] | None = None,
    previous: FitResult | None = None,
) -> FitResult:
    """Maximum-likelihood fit of one candidate class.

    First pass (``previous`` is None): Latin-hypercube screening plus optional data-derived ``seeds`` (physical units)
    select ``n_starts`` distinct starts for bounded Nelder-Mead; the best local optimum gets a polish restart.
    Refinement pass (``previous`` given): the previous optimum is the first start, then the seeds in order of their
    likelihood, then a fixed-size Latin-hypercube top-up screen, until 1 + len(seeds) distinct starts are chosen. The
    top-up keeps the number of starts equal across classes when seeds coincide; the result is never worse than
    ``previous``.
    """
    settings = settings or FitSettings()
    specs = CANDIDATE_SPECS[cls]
    d = len(specs)
    ws = Workspace.for_obs(obs)
    counter = [0]
    t0 = time.perf_counter()

    def objective(u: np.ndarray) -> float:
        counter[0] += 1
        value = negative_loglik(cls, unit_to_physical(u, specs), obs, tier, ws, lambda_switch=settings.lambda_switch)[0]
        return value if math.isfinite(value) else 1.0e30

    seed_units = [physical_to_unit(s, specs) for s in (seeds or [])]
    n_seeds = len(seed_units)
    sampler = qmc.LatinHypercube(d=d, seed=rng)
    if previous is not None:
        groups = [[physical_to_unit(previous.theta, specs)], seed_units, list(sampler.random(settings.n_topup))]
        n_starts = 1 + n_seeds
        maxfev = settings.refine_maxfev
    else:
        groups = [seed_units + list(sampler.random(settings.n_screen))]
        n_starts = settings.n_starts
        maxfev = settings.maxfev
    starts: list[np.ndarray] = []
    best_u = groups[0][0]
    best_val = math.inf
    for group in groups:
        vals = np.array([objective(u) for u in group])
        for idx in np.argsort(vals):
            if vals[idx] < best_val:
                best_val, best_u = float(vals[idx]), group[idx]
            if len(starts) < n_starts and all(
                np.linalg.norm(group[idx] - s) >= settings.min_start_distance for s in starts
            ):
                starts.append(group[idx])
    bounds = [(0.0, 1.0)] * d
    start_vals: list[float] = []
    for u0 in starts:
        res = minimize(
            objective,
            u0,
            method="Nelder-Mead",
            bounds=bounds,
            options={
                "maxfev": maxfev,
                "xatol": 2e-3,
                "fatol": 0.02,
                "initial_simplex": _initial_simplex(u0, settings.simplex_step),
            },
        )
        start_vals.append(float(res.fun))
        if res.fun < best_val:
            best_val = float(res.fun)
            best_u = np.asarray(res.x)
    polish = minimize(
        objective,
        best_u,
        method="Nelder-Mead",
        bounds=bounds,
        options={
            "maxfev": settings.polish_maxfev,
            "xatol": 5e-4,
            "fatol": 0.01,
            "initial_simplex": _initial_simplex(best_u, 0.25 * settings.simplex_step),
        },
    )
    if polish.fun < best_val:
        best_u = np.asarray(polish.x)
    theta = unit_to_physical(best_u, specs)
    negll, beta, sigma = negative_loglik(cls, theta, obs, tier, ws, lambda_switch=settings.lambda_switch)
    n = obs.y.shape[0]
    result = FitResult(
        cls=cls,
        theta=theta,
        beta=np.asarray(beta),
        sigma=float(sigma),
        negll=float(negll),
        bic=float(2.0 * negll + n_parameters(cls) * math.log(n)),
        n_evals=counter[0],
        start_negll=start_vals,
        seconds=time.perf_counter() - t0,
        starts_per_pass=[len(starts)],
        seeds_per_pass=[n_seeds],
    )
    if previous is None:
        return result
    result.passes = previous.passes + 1
    result.n_evals += previous.n_evals
    result.seconds += previous.seconds
    result.start_negll = previous.start_negll + start_vals
    result.starts_per_pass = previous.starts_per_pass + result.starts_per_pass
    result.seeds_per_pass = previous.seeds_per_pass + result.seeds_per_pass
    if previous.negll <= result.negll:
        previous.passes = result.passes
        previous.n_evals = result.n_evals
        previous.seconds = result.seconds
        previous.start_negll = result.start_negll
        previous.starts_per_pass = result.starts_per_pass
        previous.seeds_per_pass = result.seeds_per_pass
        return previous
    return result


def cross_seeds(target: str, fits: dict[str, FitResult]) -> list[np.ndarray]:
    """Data-derived starting points for ``target`` from the optima of the other candidate classes (no truth used).

    Every class receives exactly ``SEEDS_PER_OTHER_CLASS`` seeds from each other class present in ``fits``.
    """
    seeds: list[np.ndarray] = []
    gk = fits.get(CLASS_GK)
    relay = fits.get(CLASS_RELAY)
    preisach = fits.get(CLASS_PREISACH)
    if target == CLASS_GK:
        for f in (relay, preisach):
            if f is not None:
                h_s, delta = f.theta[0], f.theta[1]
                c_sep = f.theta[2] if f.cls == CLASS_RELAY else f.theta[3]
                for h_c in (h_s, h_s + delta):
                    seeds.append(np.array([h_c, 0.5, c_sep, 1.0]))
    elif target == CLASS_RELAY:
        if preisach is not None:
            base = preisach.theta
            for log_haz in (-4.0, -1.0):
                seeds.append(np.array([base[0], base[1], base[3], base[4], log_haz]))
        if gk is not None:
            h_c, c1 = gk.theta[0], gk.theta[2]
            seeds.append(np.array([h_c - 3.0, 5.0, c1, 1.5, -2.0]))
            seeds.append(np.array([h_c - 0.5, 1.0, c1, 1.0, 0.5]))
    elif target == CLASS_PREISACH:
        if relay is not None:
            base = relay.theta
            for spread in (0.3, 1.5):
                seeds.append(np.array([base[0], base[1], spread, base[2], base[3]]))
        if gk is not None:
            h_c, width, c1 = gk.theta[0], gk.theta[1], gk.theta[2]
            seeds.append(np.array([h_c - 2.5, 5.0, max(width, 0.5), c1, 1.5]))
            seeds.append(np.array([h_c - 0.3, 0.3, max(width, 0.3), c1, 1.0]))
    return seeds


# ----------------------------------------------------------------------------------------------------------------------
# Loop existence (static hysteresis) labels
# ----------------------------------------------------------------------------------------------------------------------
QUASI_STATIC_RATE = 3.0 * MM  # reference slow sweep rate [m/s] for upper-branch survival
LOOP_SURVIVAL_MIN = 0.05
LOOP_WIDTH_MIN_MM = 1.0


def upper_branch_survival(lam0: float, delta_mm: float) -> float:
    """Probability that the attached branch survives a quasi-static downward traversal of the band."""
    return math.exp(-lam0 * delta_mm * MM / QUASI_STATIC_RATE)


def truth_has_loop(world: TruthWorld) -> tuple[bool, float]:
    """(static loop expressed, upper-branch survival) for a truth world at its training speed."""
    p = world.params
    if world.cls == CLASS_GK:
        return False, 0.0
    if world.cls == CLASS_PREISACH:
        return True, 1.0
    lam0 = p["c0"] * p["kappa_env"] * world.speed_train / world.floor_length
    survival = upper_branch_survival(lam0, p["delta_mm"])
    return survival >= LOOP_SURVIVAL_MIN, survival


def fit_has_loop(fit: FitResult, speed: float) -> tuple[bool, float]:
    """(static loop expressed, upper-branch survival) implied by a fitted candidate."""
    if fit.cls == CLASS_GK:
        return False, 0.0
    delta = float(fit.theta[1])
    if fit.cls == CLASS_PREISACH:
        return delta >= LOOP_WIDTH_MIN_MM, 1.0
    lam0 = 10.0 ** float(fit.theta[4]) * speed / L_NOMINAL
    survival = upper_branch_survival(lam0, delta)
    return (survival >= LOOP_SURVIVAL_MIN and delta >= LOOP_WIDTH_MIN_MM), survival


# ----------------------------------------------------------------------------------------------------------------------
# One replicate
# ----------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Job:
    truth_class: str
    replicate: int
    tiers: tuple[str, ...]
    seed: int
    settings: FitSettings = field(default_factory=FitSettings)


def _rng(seed: int, *keys: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=keys))


def fit_all(
    obs: Observation, tier: TierSpec, rngs: dict[str, np.random.Generator], settings: FitSettings
) -> dict[str, FitResult]:
    """Fit all candidates with symmetric budgets.

    Pass 1: every class is fitted blind (no cross seeds) from its own random stream ``rngs[cls]``. Pass 2: every class
    is refined from its own pass-1 optimum plus ``SEEDS_PER_OTHER_CLASS`` seeds from each other class's pass-1 optimum
    (a frozen snapshot, so the class order does not matter).
    """
    first = {cls: fit_candidate(cls, obs, tier, rngs[cls], settings=settings) for cls in CLASSES}
    fits: dict[str, FitResult] = {}
    for cls in CLASSES:
        others = {c: f for c, f in first.items() if c != cls}
        fits[cls] = fit_candidate(
            cls, obs, tier, rngs[cls], settings=settings, seeds=cross_seeds(cls, others), previous=first[cls]
        )
    return fits


def residual_lag1_autocorrelation(y: np.ndarray, pred: np.ndarray) -> float:
    r = y - pred
    r = r - r.mean()
    denom = float(np.dot(r, r))
    return float(np.dot(r[1:], r[:-1]) / denom) if denom > 0.0 else 0.0


def observation_streams(job: Job, class_idx: int, tier: TierSpec, record: int) -> NoiseStreams:
    """Noise streams of one record; keyed by the tier's noise stream, so T1 and T1_nobias share their draws."""
    return NoiseStreams.from_keys(job.seed, class_idx, job.replicate, 3, NOISE_STREAMS.index(tier.noise_stream), record)


def fit_streams(job: Job, class_idx: int, tier: TierSpec) -> dict[str, np.random.Generator]:
    """One optimizer stream per candidate class, shared by tiers with the same noise stream (paired design)."""
    stream_idx = NOISE_STREAMS.index(tier.noise_stream)
    return {cls: _rng(job.seed, class_idx, job.replicate, 4, stream_idx, i) for i, cls in enumerate(CLASSES)}


def run_job(job: Job) -> dict[str, Any]:
    """Simulate one truth world, observe it at each tier and fit all candidate classes."""
    t_start = time.perf_counter()
    class_idx = CLASSES.index(job.truth_class)
    world = sample_truth(job.truth_class, _rng(job.seed, class_idx, job.replicate, 0))
    prog_rng = _rng(job.seed, class_idx, job.replicate, 1)
    program_train = build_program(prog_rng, world.speed_train)
    program_test = build_program(prog_rng, world.speed_test)
    sim_rng = _rng(job.seed, class_idx, job.replicate, 2)
    load_train, diag_train = simulate_world(world, program_train.h_true, world.speed_train, sim_rng)
    load_test, diag_test = simulate_world(world, program_test.h_true, world.speed_test, sim_rng)
    oracle_theta = truth_in_candidate_space(world)
    loop_truth, survival_truth = truth_has_loop(world)
    record: dict[str, Any] = {
        "truth_class": job.truth_class,
        "replicate": job.replicate,
        "truth": world.summary(),
        "truth_loop": loop_truth,
        "truth_upper_branch_survival": survival_truth,
        "truth_diagnostics_train": diag_train,
        "truth_diagnostics_test": diag_test,
        "duration_train_s": float(program_train.t[-1]),
        "tiers": {},
    }
    for tier_name in job.tiers:
        tier = TIERS[tier_name]
        obs_train = observe(
            program_train,
            load_train,
            tier,
            speed=world.speed_train,
            load_scale=world.c_a0,
            streams=observation_streams(job, class_idx, tier, 0),
        )
        obs_test = observe(
            program_test,
            load_test,
            tier,
            speed=world.speed_test,
            load_scale=world.c_a0,
            streams=observation_streams(job, class_idx, tier, 1),
        )
        fits = fit_all(obs_train, tier, fit_streams(job, class_idx, tier), job.settings)
        heldout: dict[str, float] = {}
        loops: dict[str, dict[str, float | bool]] = {}
        acf: dict[str, float] = {}
        for cls, fit in fits.items():
            pred_test = predict_load(cls, fit.theta, fit.beta, obs_test, tier, lambda_switch=job.settings.lambda_switch)
            heldout[cls] = float(np.sqrt(np.mean((pred_test - obs_test.y) ** 2)))
            has_loop, survival = fit_has_loop(fit, world.speed_train)
            loops[cls] = {"loop": has_loop, "upper_branch_survival": survival}
            pred_train = predict_load(
                cls, fit.theta, fit.beta, obs_train, tier, lambda_switch=job.settings.lambda_switch
            )
            acf[cls] = residual_lag1_autocorrelation(obs_train.y, pred_train)
        ws = Workspace.for_obs(obs_train)
        oracle_negll = negative_loglik(
            job.truth_class, oracle_theta, obs_train, tier, ws, lambda_switch=job.settings.lambda_switch
        )[0]
        relay_filtered = relay_filtered_negll(
            fits[CLASS_RELAY].theta,
            obs_train,
            tier,
            ws,
            em_iterations=job.settings.diagnostic_em_iterations,
            em_tol=job.settings.diagnostic_em_tol,
            lambda_switch=job.settings.lambda_switch,
        )
        true_fit = fits[job.truth_class]
        sel_bic = min(CLASSES, key=lambda c: fits[c].bic)
        sel_heldout = min(CLASSES, key=lambda c: heldout[c])
        bic_sorted = sorted(fits[c].bic for c in CLASSES)
        ho_sorted = sorted(heldout.values())
        record["tiers"][tier_name] = {
            "n_train": int(obs_train.y.shape[0]),
            "n_test": int(obs_test.y.shape[0]),
            "gap_error_rms_mm": obs_train.gap_error_rms / MM,
            "noise_floor_rmse": float(np.sqrt(np.mean((obs_test.y - obs_test.y_clean) ** 2))),
            "fits": {cls: fit.summary() for cls, fit in fits.items()},
            "heldout_rmse": heldout,
            "fit_loop": loops,
            "open_loop_residual_lag1_acf_train": acf,
            "selected_bic": sel_bic,
            "selected_heldout": sel_heldout,
            "bic_margin": float(bic_sorted[1] - bic_sorted[0]),
            "heldout_relative_margin": float((ho_sorted[1] - ho_sorted[0]) / ho_sorted[0]),
            "delta_bic_true_minus_best_other": float(
                true_fit.bic - min(fits[c].bic for c in CLASSES if c != job.truth_class)
            ),
            "oracle_negll_true_class": float(oracle_negll),
            "optimizer_shortfall": float(true_fit.negll - oracle_negll),
            "diagnostic_relay_filtered_negll_at_fit": float(relay_filtered),
            "diagnostic_relay_openloop_minus_filtered_negll_at_fit": float(fits[CLASS_RELAY].negll - relay_filtered),
        }
    record["seconds"] = time.perf_counter() - t_start
    return record
