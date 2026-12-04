"""Native NVIDIA Warp D2Q9 BGK lid-driven cavity for the M1 CFD toolchain smoke test.

Discretisation (lattice units, dx = dt = 1, c_s^2 = 1/3):

- D2Q9 lattice with single-relaxation-time BGK collision (the LBM family named in ``docs/equations.md`` section 8).
- ``n x n`` fluid nodes at cell centres. Halfway bounce-back walls sit half a link outside the outermost nodes, so the
  cavity side is ``L = n`` and node ``(i, j)`` lies at ``((i + 0.5) / n, (j + 0.5) / n)`` in units of ``L``.
- The lid (``y = L``) moves with ``u_w = (u_lid, 0)``. Ladd's moving-wall term ``2 w_k rho_0 (c_k . u_w) / c_s^2`` with
  ``rho_0 = 1`` is added to the populations reflected from it.
- Top-corner treatment (:data:`CORNER_TREATMENTS`). A diagonal link of a top-corner node either crosses the lid at
  ``x = dx`` (or ``L - dx``) or crosses the corner point itself, where the lid velocity jumps to the side-wall velocity:

  - ``"lid"`` (M1 smoke default until 2026-09-16): both diagonal links of a corner node carry the lid term. Every top
    node then gains and loses the same mass, but the corner point is treated as moving;
  - ``"stationary_link"``: the link through the corner point is a stationary bounce-back; the other diagonal keeps the
    lid term. The two corner nodes then carry an equal and opposite mass exchange of ``u_lid / 6`` per step, so total
    mass is conserved but not the mass of each corner node;
  - ``"stationary_node"``: both diagonal links of the corner nodes are stationary bounce-backs (the corner nodes belong
    to the side walls, as in the XLB cavity example that removes the edges from the lid indices). Every node conserves
    mass.

  The choice is recorded in the report; the grid-convergence study in ``scripts/run_warp_cavity.py`` compares all three.
- Populations can be stored shifted, ``g_k = f_k - w_k rho_offset`` with ``rho_offset = 1``, which reduces float32
  round-off; ``rho_offset = 0`` runs the kernel on plain ``f_k``. The update is identical in both forms.
- One fused kernel per step pulls post-collision populations from the neighbours (or reflects them at walls), computes
  the moments and writes the new post-collision populations into the second copy.

Reynolds number ``Re = u_lid L / nu`` with ``nu = (tau - 1/2) / 3``. ``docs/equations.md`` section 8 caps the lattice
Mach number at 0.1; :class:`CavityCase` rejects ``u_lid / c_s`` above that cap unless explicitly allowed.
"""

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import warp as wp

Precision = Literal["float32", "float64"]
CornerTreatment = Literal["lid", "stationary_link", "stationary_node"]
FloatArray = npt.NDArray[np.float64]

Q = 9
CX: tuple[int, ...] = (0, 1, 0, -1, 0, 1, -1, -1, 1)
CY: tuple[int, ...] = (0, 0, 1, 0, -1, 1, 1, -1, -1)
WEIGHTS: tuple[float, ...] = (4 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 36, 1 / 36, 1 / 36, 1 / 36)
OPPOSITE: tuple[int, ...] = (0, 3, 4, 1, 2, 7, 8, 5, 6)
CS2 = 1.0 / 3.0
MACH_CAP = 0.1  # docs/equations.md section 8: Ma_lat <= 0.1

# (scale of the lid term on the corner-point link, scale on the other diagonal link of a corner node)
CORNER_TREATMENTS: dict[str, tuple[float, float]] = {
    "lid": (1.0, 1.0),
    "stationary_link": (0.0, 1.0),
    "stationary_node": (0.0, 0.0),
}

_KERNELS: dict[str, Any] = {}


def _build_step_kernel(precision: Precision) -> Any:
    real = wp.float32 if precision == "float32" else wp.float64

    @wp.kernel(module="unique")  # type: ignore[untyped-decorator]
    def stream_collide(  # noqa: PLR0917 (Warp kernels take positional arguments only)
        src: wp.array3d(dtype=real),  # type: ignore[valid-type]
        dst: wp.array3d(dtype=real),  # type: ignore[valid-type]
        nx: wp.int32,
        ny: wp.int32,
        omega: real,  # type: ignore[valid-type]
        u_lid: real,  # type: ignore[valid-type]
        rho_offset: real,  # type: ignore[valid-type]
        corner_link_scale: real,  # type: ignore[valid-type]
        corner_node_scale: real,  # type: ignore[valid-type]
    ) -> None:
        i, j = wp.tid()  # type: ignore[misc]
        wall_l = i == 0
        wall_r = i == nx - 1
        wall_b = j == 0
        wall_t = j == ny - 1
        lid = u_lid / real(6.0)  # 2 w_k (c_k . u_w) / c_s^2 for a diagonal link, |c_k . u_w| = u_lid

        g0 = src[i, j, 0]
        g1 = src[i, j, 3]
        if not wall_l:
            g1 = src[i - 1, j, 1]
        g2 = src[i, j, 4]
        if not wall_b:
            g2 = src[i, j - 1, 2]
        g3 = src[i, j, 1]
        if not wall_r:
            g3 = src[i + 1, j, 3]
        g4 = src[i, j, 2]  # lid reflection: c_4 . u_w = 0
        if not wall_t:
            g4 = src[i, j + 1, 4]
        g5 = src[i, j, 7]
        if not (wall_l or wall_b):
            g5 = src[i - 1, j - 1, 5]
        g6 = src[i, j, 8]
        if not (wall_r or wall_b):
            g6 = src[i + 1, j - 1, 6]
        g7 = src[i, j, 5]
        if wall_t:
            # c_7 = (-1, -1) arrives through the link c_5 = (1, 1): the corner point at the top-right node, the lid at
            # x = dx at the top-left node
            scale7 = real(1.0)
            if wall_r:
                scale7 = corner_link_scale
            elif wall_l:
                scale7 = corner_node_scale
            g7 = g7 - scale7 * lid
        elif not wall_r:
            g7 = src[i + 1, j + 1, 7]
        g8 = src[i, j, 6]
        if wall_t:
            # c_8 = (1, -1) arrives through the link c_6 = (-1, 1): the corner point at the top-left node
            scale8 = real(1.0)
            if wall_l:
                scale8 = corner_link_scale
            elif wall_r:
                scale8 = corner_node_scale
            g8 = g8 + scale8 * lid
        elif not wall_l:
            g8 = src[i - 1, j + 1, 8]

        drho = g0 + g1 + g2 + g3 + g4 + g5 + g6 + g7 + g8
        rho = drho + rho_offset
        ux = (g1 - g3 + g5 - g6 - g7 + g8) / rho
        uy = (g2 - g4 + g5 + g6 - g7 - g8) / rho
        usq = real(1.5) * (ux * ux + uy * uy)
        keep = real(1.0) - omega
        w0 = omega * real(4.0) / real(9.0)
        ws = omega / real(9.0)
        wd = omega / real(36.0)
        three = real(3.0)
        half9 = real(4.5)

        dst[i, j, 0] = keep * g0 + w0 * (drho - rho * usq)
        cu = ux
        dst[i, j, 1] = keep * g1 + ws * (drho + rho * (three * cu + half9 * cu * cu - usq))
        cu = uy
        dst[i, j, 2] = keep * g2 + ws * (drho + rho * (three * cu + half9 * cu * cu - usq))
        cu = -ux
        dst[i, j, 3] = keep * g3 + ws * (drho + rho * (three * cu + half9 * cu * cu - usq))
        cu = -uy
        dst[i, j, 4] = keep * g4 + ws * (drho + rho * (three * cu + half9 * cu * cu - usq))
        cu = ux + uy
        dst[i, j, 5] = keep * g5 + wd * (drho + rho * (three * cu + half9 * cu * cu - usq))
        cu = -ux + uy
        dst[i, j, 6] = keep * g6 + wd * (drho + rho * (three * cu + half9 * cu * cu - usq))
        cu = -ux - uy
        dst[i, j, 7] = keep * g7 + wd * (drho + rho * (three * cu + half9 * cu * cu - usq))
        cu = ux - uy
        dst[i, j, 8] = keep * g8 + wd * (drho + rho * (three * cu + half9 * cu * cu - usq))

    return stream_collide


def step_kernel(precision: Precision) -> Any:
    """Return (and cache) the fused stream-collide kernel for ``precision``."""
    if precision not in _KERNELS:
        _KERNELS[precision] = _build_step_kernel(precision)
    return _KERNELS[precision]


def warp_dtype(precision: Precision) -> Any:
    return wp.float32 if precision == "float32" else wp.float64


def numpy_dtype(precision: Precision) -> type[np.floating[Any]]:
    return np.float32 if precision == "float32" else np.float64


@dataclass(frozen=True)
class CavityCase:
    """One lid-driven cavity run; all quantities in lattice units.

    Convergence: the velocity residual (see :func:`velocity_residual`) must stay below ``tolerance`` and, when
    ``iterative_tolerance`` is set, the estimated remaining change of the velocity field
    (:func:`iterative_error_estimate`) must stay below ``iterative_tolerance``, both for ``consecutive_checks`` checks
    after ``min_steps``.
    """

    n: int
    reynolds: float = 100.0
    u_lid: float = 0.05
    precision: Precision = "float32"
    shifted: bool = True
    corner: CornerTreatment = "stationary_link"
    check_interval: int = 2000
    tolerance: float = 2e-9
    iterative_tolerance: float | None = None
    ratio_window: int = 5
    consecutive_checks: int = 3
    min_steps: int = 10_000
    max_steps: int = 3_000_000
    use_cuda_graph: bool = True
    device: str = "cuda:0"
    allow_high_mach: bool = False

    def __post_init__(self) -> None:
        if self.n < 5 or self.n % 2 == 0:
            raise ValueError("n must be odd and >= 5 so that the vertical centreline passes through a node column")
        if self.consecutive_checks < 1:
            raise ValueError("consecutive_checks must be >= 1")
        if self.ratio_window < 1:
            raise ValueError("ratio_window must be >= 1")
        if self.check_interval < 2 or self.check_interval % 2:
            raise ValueError("check_interval must be even (the CUDA graph advances two steps per replay)")
        if self.corner not in CORNER_TREATMENTS:
            raise ValueError(f"unknown corner treatment {self.corner!r}; expected one of {sorted(CORNER_TREATMENTS)}")
        if self.tau <= 0.5:
            raise ValueError(f"tau = {self.tau} must exceed 0.5")
        if self.mach > MACH_CAP and not self.allow_high_mach:
            raise ValueError(f"lattice Mach {self.mach:.3f} exceeds the docs/equations.md cap {MACH_CAP}")

    @property
    def nu(self) -> float:
        return self.u_lid * self.n / self.reynolds

    @property
    def tau(self) -> float:
        return self.nu / CS2 + 0.5

    @property
    def omega(self) -> float:
        return 1.0 / self.tau

    @property
    def mach(self) -> float:
        return self.u_lid / math.sqrt(CS2)

    @property
    def rho_offset(self) -> float:
        return 1.0 if self.shifted else 0.0

    @property
    def corner_scales(self) -> tuple[float, float]:
        return CORNER_TREATMENTS[self.corner]

    def as_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "reynolds": self.reynolds,
            "u_lid": self.u_lid,
            "precision": self.precision,
            "shifted_populations": self.shifted,
            "corner": self.corner,
            "corner_link_scale": self.corner_scales[0],
            "corner_node_scale": self.corner_scales[1],
            "check_interval": self.check_interval,
            "tolerance": self.tolerance,
            "residual_definition": "max(|u^n - u^(n-K)|) / (u_lid K), max over nodes and both velocity components, "
            "K = check_interval",
            "iterative_tolerance": self.iterative_tolerance,
            "iterative_error_definition": "r_k K rho / (1 - rho) with rho = (r_k / r_(k-m))^(1/m), m = ratio_window: "
            "remaining max-norm change of u/u_lid if the residual keeps decaying geometrically",
            "ratio_window": self.ratio_window,
            "consecutive_checks": self.consecutive_checks,
            "min_steps": self.min_steps,
            "max_steps": self.max_steps,
            "use_cuda_graph": self.use_cuda_graph,
            "device": self.device,
            "nu": self.nu,
            "tau": self.tau,
            "omega": self.omega,
            "mach": self.mach,
        }


@dataclass(frozen=True)
class CheckRecord:
    """State at one convergence check."""

    step: int
    residual: float
    decay_ratio: float
    iterative_error: float
    u_min_nodes: float
    mass_rel_drift: float
    elapsed_s: float


@dataclass
class CavityRun:
    """Outcome of :func:`run_cavity`."""

    case: CavityCase
    steps: int
    converged: bool
    stop_reason: str
    checks: list[CheckRecord]
    rho: FloatArray
    ux: FloatArray
    uy: FloatArray
    mass_initial: float
    mass_final: float
    mass_max_abs_rel_drift: float
    compile_s: float
    capture_s: float
    stepping_s: float
    host_check_s: float
    total_s: float
    cooldowns: list[dict[str, Any]] = field(default_factory=list)
    stepping_windows: list[tuple[float, float]] = field(default_factory=list)  # time.monotonic() start and end

    @property
    def cells(self) -> int:
        return self.case.n * self.case.n

    @property
    def mlups_stepping(self) -> float:
        return self.cells * self.steps / self.stepping_s / 1e6 if self.stepping_s > 0 else float("nan")

    @property
    def mlups_wall(self) -> float:
        return self.cells * self.steps / self.total_s / 1e6 if self.total_s > 0 else float("nan")

    @property
    def mass_rel_drift(self) -> float:
        return self.checks[-1].mass_rel_drift if self.checks else 0.0


def initial_populations(case: CavityCase) -> npt.NDArray[Any]:
    """Fluid at rest with unit density, in stored (shifted or plain) form."""
    dtype = numpy_dtype(case.precision)
    if case.shifted:
        return np.zeros((case.n, case.n, Q), dtype=dtype)
    return np.broadcast_to(np.asarray(WEIGHTS, dtype=dtype), (case.n, case.n, Q)).copy()


def moments(populations: npt.NDArray[Any], rho_offset: float) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Density and velocity (float64) from stored populations of shape ``(nx, ny, 9)``."""
    g = populations.astype(np.float64)
    rho = g.sum(axis=2) + rho_offset
    jx = g @ np.asarray(CX, dtype=np.float64)
    jy = g @ np.asarray(CY, dtype=np.float64)
    return rho, jx / rho, jy / rho


def population_sum(populations: npt.NDArray[Any]) -> float:
    """Sum of the stored populations, accumulated in float64.

    For shifted storage this is the total density deviation. Mass drift is computed from differences of this sum before
    the ``n^2 rho_offset`` constant is added, so float64 changes far below the resolution of ``n^2`` are not lost.
    """
    return float(np.sum(populations, dtype=np.float64))


def total_mass(populations: npt.NDArray[Any], rho_offset: float) -> float:
    """Total mass of stored populations (float64)."""
    nx, ny, _ = populations.shape
    return float(population_sum(populations) + nx * ny * rho_offset)


def velocity_residual(
    ux: FloatArray, uy: FloatArray, ux_prev: FloatArray, uy_prev: FloatArray, *, u_lid: float, interval: int
) -> float:
    """Max-norm velocity change per step between two checks, relative to the lid speed."""
    change = max(float(np.max(np.abs(ux - ux_prev))), float(np.max(np.abs(uy - uy_prev))))
    return change / (u_lid * interval)


def iterative_error_estimate(residuals: Sequence[float], *, interval: int, window: int) -> tuple[float, float]:
    """Decay ratio per check and estimated remaining max-norm change of ``u / u_lid``.

    With residuals ``r_k`` (change per step divided by ``u_lid``) at checks ``K`` steps apart, the per-check decay ratio
    is ``rho = (r_k / r_(k-m))^(1/m)`` over ``m = window`` checks. If the residual keeps decaying geometrically, the
    field still changes by ``r_k K (rho + rho^2 + ...) = r_k K rho / (1 - rho)``. Returns ``(nan, inf)`` when the
    history is too short or not positive and ``(rho, inf)`` when the residual is not decaying.
    """
    if len(residuals) <= window:
        return float("nan"), float("inf")
    now, then = residuals[-1], residuals[-1 - window]
    if not (math.isfinite(now) and math.isfinite(then)) or now <= 0.0 or then <= 0.0:
        return float("nan"), float("inf")
    ratio = (now / then) ** (1.0 / window)
    if ratio >= 1.0:
        return ratio, float("inf")
    return ratio, now * interval * ratio / (1.0 - ratio)


def centreline_u_min(ux: FloatArray, u_lid: float) -> float:
    """Minimum node value of u/u_lid on the vertical centreline column."""
    return float(np.min(ux[(ux.shape[0] - 1) // 2, :])) / u_lid


def kernel_inputs(case: CavityCase, src: Any, dst: Any) -> list[Any]:
    """Positional inputs of :func:`step_kernel` for one ``src -> dst`` step."""
    link, node = case.corner_scales
    return [src, dst, case.n, case.n, case.omega, case.u_lid, case.rho_offset, link, node]


class _Stepper:
    """Advances the two population copies by an even number of steps, with or without a CUDA graph."""

    def __init__(self, case: CavityCase, a: Any, b: Any, device: Any) -> None:
        self._case = case
        self._a = a
        self._b = b
        self._device = device
        self._kernel = step_kernel(case.precision)
        self._inputs_ab = kernel_inputs(case, a, b)
        self._inputs_ba = kernel_inputs(case, b, a)
        self._graph: Any = None

    def _launch_pair(self) -> None:
        dim = (self._case.n, self._case.n)
        wp.launch(self._kernel, dim=dim, inputs=self._inputs_ab, device=self._device)
        wp.launch(self._kernel, dim=dim, inputs=self._inputs_ba, device=self._device)

    def capture(self) -> None:
        with wp.ScopedCapture(device=self._device) as capture:
            self._launch_pair()
        self._graph = capture.graph

    def advance(self, steps: int) -> None:
        pairs = steps // 2
        if self._graph is not None:
            for _ in range(pairs):
                wp.capture_launch(self._graph)
        else:
            for _ in range(pairs):
                self._launch_pair()


def compile_kernel(precision: Precision, device: str = "cuda:0") -> float:
    """Compile (or load from the kernel cache) the step kernel on a tiny grid; return the wall time."""
    wp.init()  # type: ignore[no-untyped-call]
    dev = wp.get_device(device)
    start = time.perf_counter()
    probe = CavityCase(n=5, precision=precision, device=device, min_steps=0, use_cuda_graph=False)
    host = initial_populations(probe)
    a: Any = wp.array(host, dtype=warp_dtype(precision), device=dev)
    b = wp.zeros_like(a)
    _Stepper(probe, a, b, dev).advance(2)
    wp.synchronize_device(dev)
    return time.perf_counter() - start


def run_cavity(
    case: CavityCase,
    *,
    fixed_steps: int | None = None,
    on_check: Callable[[CheckRecord], None] | None = None,
    maybe_cooldown: Callable[[], dict[str, Any] | None] | None = None,
) -> CavityRun:
    """Run the cavity to the convergence criteria (or exactly ``fixed_steps`` steps, for throughput runs).

    ``maybe_cooldown`` is called after every check; it may pause (GPU idle from this job's side) and returns an event
    record when it did. The populations stay on the GPU during a pause, which is this spike's checkpoint.
    """
    wall_start = time.perf_counter()
    compile_s = compile_kernel(case.precision, case.device)
    device = wp.get_device(case.device)
    host = initial_populations(case)
    initial_device: Any = wp.array(host, dtype=warp_dtype(case.precision), device=device)
    a: Any = wp.empty_like(initial_device)
    b: Any = wp.empty_like(initial_device)
    wp.copy(a, initial_device)
    wp.copy(b, initial_device)
    stepper = _Stepper(case, a, b, device)

    capture_s = 0.0
    if case.use_cuda_graph:
        capture_start = time.perf_counter()
        stepper.capture()
        wp.synchronize_device(device)
        wp.copy(a, initial_device)  # graph capture may execute the kernels once; restart from the initial state
        wp.copy(b, initial_device)
        wp.synchronize_device(device)
        capture_s = time.perf_counter() - capture_start

    sum_initial = population_sum(host)
    mass_initial = sum_initial + case.n * case.n * case.rho_offset
    target = case.max_steps if fixed_steps is None else fixed_steps
    if target % 2:
        raise ValueError("the number of steps must be even")
    interval = case.check_interval if fixed_steps is None else target
    steps = 0
    stepping_s = 0.0
    host_check_s = 0.0
    checks: list[CheckRecord] = []
    residuals: list[float] = []
    cooldowns: list[dict[str, Any]] = []
    windows: list[tuple[float, float]] = []
    ux_prev: FloatArray | None = None
    uy_prev: FloatArray | None = None
    converged = False
    below = 0
    stop_reason = "max_steps"
    max_drift = 0.0
    rho = ux = uy = np.zeros((case.n, case.n))
    loop_start = time.perf_counter()
    while steps < target:
        chunk = min(interval, target - steps)
        wp.synchronize_device(device)
        window_start = time.monotonic()
        t0 = time.perf_counter()
        stepper.advance(chunk)
        wp.synchronize_device(device)
        stepping_s += time.perf_counter() - t0
        windows.append((window_start, time.monotonic()))
        steps += chunk

        t1 = time.perf_counter()
        populations = a.numpy()
        rho, ux, uy = moments(populations, case.rho_offset)
        drift = (population_sum(populations) - sum_initial) / mass_initial
        max_drift = max(max_drift, abs(drift))
        if ux_prev is None or uy_prev is None:
            residual = float("inf")
        else:
            residual = velocity_residual(ux, uy, ux_prev, uy_prev, u_lid=case.u_lid, interval=chunk)
        residuals.append(residual)
        ratio, remaining = iterative_error_estimate(residuals, interval=chunk, window=case.ratio_window)
        ux_prev, uy_prev = ux, uy
        record = CheckRecord(
            step=steps,
            residual=residual,
            decay_ratio=ratio,
            iterative_error=remaining,
            u_min_nodes=centreline_u_min(ux, case.u_lid),
            mass_rel_drift=drift,
            elapsed_s=time.perf_counter() - loop_start,
        )
        checks.append(record)
        host_check_s += time.perf_counter() - t1
        if on_check is not None:
            on_check(record)
        if not np.isfinite(ux).all() or not np.isfinite(rho).all():
            stop_reason = "non_finite"
            break
        satisfied = residual < case.tolerance and (
            case.iterative_tolerance is None or remaining <= case.iterative_tolerance
        )
        below = below + 1 if satisfied else 0
        if fixed_steps is None and steps >= case.min_steps and below >= case.consecutive_checks:
            converged = True
            stop_reason = "converged"
            break
        if maybe_cooldown is not None and (event := maybe_cooldown()) is not None:
            cooldowns.append(event)
    if fixed_steps is not None and stop_reason == "max_steps":
        stop_reason = "fixed_steps"

    final_populations = a.numpy()
    return CavityRun(
        case=case,
        steps=steps,
        converged=converged,
        stop_reason=stop_reason,
        checks=checks,
        rho=rho,
        ux=ux,
        uy=uy,
        mass_initial=mass_initial,
        mass_final=mass_initial + (population_sum(final_populations) - sum_initial),
        mass_max_abs_rel_drift=max_drift,
        compile_s=compile_s,
        capture_s=capture_s,
        stepping_s=stepping_s,
        host_check_s=host_check_s,
        total_s=time.perf_counter() - wall_start,
        cooldowns=cooldowns,
        stepping_windows=windows,
    )


@dataclass(frozen=True)
class PerStepDrift:
    """True per-step mass drift of a short run (population sum read back after every single step)."""

    steps: int
    max_abs_rel_change_per_step: float
    final_rel_drift: float
    max_abs_rel_drift: float


def per_step_mass_drift(case: CavityCase, steps: int) -> PerStepDrift:
    """Advance one step at a time without a CUDA graph and read the population sum after every step."""
    compile_kernel(case.precision, case.device)
    device = wp.get_device(case.device)
    host = initial_populations(case)
    a: Any = wp.array(host, dtype=warp_dtype(case.precision), device=device)
    b: Any = wp.array(host, dtype=warp_dtype(case.precision), device=device)
    kernel = step_kernel(case.precision)
    dim = (case.n, case.n)
    sum_initial = population_sum(host)
    mass_initial = sum_initial + case.n * case.n * case.rho_offset
    previous = 0.0
    max_change = 0.0
    max_drift = 0.0
    src, dst = a, b
    for _ in range(steps):
        wp.launch(kernel, dim=dim, inputs=kernel_inputs(case, src, dst), device=device)
        drift = (population_sum(dst.numpy()) - sum_initial) / mass_initial
        max_change = max(max_change, abs(drift - previous))
        max_drift = max(max_drift, abs(drift))
        previous = drift
        src, dst = dst, src
    return PerStepDrift(
        steps=steps, max_abs_rel_change_per_step=max_change, final_rel_drift=previous, max_abs_rel_drift=max_drift
    )
