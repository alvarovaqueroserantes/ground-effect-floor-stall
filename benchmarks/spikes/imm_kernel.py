"""Allocation-free numba prototype tick of the streaming shared-covariance IMM (M1 latency spike, lane ``latency``).

The tick has the *shapes and operation counts* of the planned streaming filter (``docs/architecture.md`` "CPU kernel",
``docs/equations.md`` §3, §5, §6, ADR-0001, ADR-0002); its physics is a synthetic RM7-like stand-in, not a validated
vehicle model, and nothing here is estimator code for later milestones.

Per tick:

1. Mode prediction for 3 floor regions x 2 modes: stall-coordinate moments from the mode-conditioned means and the
   shared covariance, 5-point Gauss-Hermite averages of the A->S and S->A hazards (switching, intrinsic, Rice terms),
   mode-probability prediction, offset mixing, convective attachment lag.
2. Gonzalez discrete-gradient step of a 14-state port-Hamiltonian model (heave, pitch, roll, 4 unsprung masses and
   momenta) with smooth packers, tyres, anti-roll bars, asymmetric dampers and implicit midpoint aero; Newton with a
   dense 14x14 LU (partial pivoting) on preallocated buffers, at most 6 corrections (or exactly 6 in the worst-case
   variant).
3. Transition matrix Phi = 2 A^-1 - I from the final LU; offsets delta_r <- Phi delta_r + dt dF_r g_r; covariance
   P <- Phi P Phi^T + Q.
4. Three sequential scalar Joseph updates (two damper pots, one pushrod load) with per-region innovation differences,
   log-likelihood ratios, mode-probability updates and CUSUM accumulation.
5. Cholesky positive-definiteness check (diagonal jitter on failure) and emitted outputs.

Every function is ``@njit(cache=True, nogil=True, fastmath=False)``, float64, and writes only into caller-provided
arrays. On Windows, per-tick durations use QueryPerformanceCounter deltas; other platforms retain raw RDTSCP deltas.
RDTSCP alone is not a full serialization barrier. The paced-deadline diagnostic remains TSC-based.

The *composite worst-case tick* (:func:`tick_composite`, section at the end of the module) stacks the planned cost
multipliers of ``docs/architecture.md`` "CPU kernel" on top of the prototype: two mechanical copies every tick, two
substeps per copy, 8 forced Newton corrections per substep, a forced step-halving (bisection) fallback of depth 3 on
every correction, per-hole plank contact for the 7 designated F2 holes inside the Newton step (``vehicle-03``;
``docs/equations.md`` §0, §3), and cost placeholders at the planned sizes for the parts the prototype omits: exact
kinematic predict with OU biases and 3 scalar updates (7 states, §1), road shaping filters (§2), 11 dense scalar
mechanical updates (assumed dense T2 channel set), wear accumulators, iota_b table lookups, the event state machine and
an Aumann-Shapley margin decomposition (§6, §7). The placeholders do the planned amount of arithmetic; their numbers are
not physics, and their outputs are not fed back into the mechanical filter.
"""

from __future__ import annotations

import ctypes
import math
import sys

import numpy as np
from llvmlite import binding as llvm
from llvmlite import ir
from numba import njit, types
from numba.core import cgutils
from numba.extending import intrinsic

# ------------------------------------------------------------------------------------------------------------ sizes
NQ = 7
NX = 14
NREG = 3
NCORNER = 4
NMEAS = 3
NGH = 5
MAX_NEWTON = 6

# State indices: q = [z, theta, phi, zu_FL, zu_FR, zu_RL, zu_RR], p = momenta in the same order.
IZ = 0
ITH = 1
IPH = 2
IZU = 3
IP = 7

# Parameter vector indices (see benchmarks.spikes.imm_scenario.build_params for values and provenance).
P_DT = 0
P_MS = 1
P_IYY = 2
P_IXX = 3
P_MU = 4
P_G = 5
P_KW = 6  # 6..9 wheel rates per corner
P_KP = 10
P_KP2 = 11
P_GAPP = 12
P_EPSP = 13
P_KT1 = 14
P_KT2 = 15
P_EPST = 16
P_DT0 = 17  # 17..20 static tyre compression per corner
P_DEL0 = 21  # 21..24 suspension preload deflection per corner
P_KARBF = 25
P_KARBR = 26
P_CB1 = 27
P_CB2 = 28
P_VKB = 29
P_CR1 = 30
P_CR2 = 31
P_VKR = 32
P_CPARZ = 33
P_CPARTH = 34
P_CPARPH = 35
P_CTYRE = 36
P_RHO = 37
P_H0R = 38  # 38..40 static region gaps (L, R, F)
P_CZA = 41  # 41..43 attached C_zA at h_ref per region
P_HREF = 44
P_HOFF = 45
P_HMIN = 46
P_LOSS = 47  # 47..49 stall loss fraction per region
P_HPITCH = 50
P_HROLL = 51
P_HS = 52  # 52..54 stall gap per region (zeta_s0 = -h_s)
P_BAND = 55
P_WS = 56
P_LSW = 57
P_C0 = 58
P_KENV = 59
P_LF = 60
P_BTH = 61
P_BPH = 62
P_BRE = 63
P_V0 = 64
P_SZR = 65
P_SZDR = 66
P_CATT = 67
P_CSEP = 68
P_RM = 69  # 69..71 measurement noise variances
P_QD = 72  # 72..85 process noise diagonal
P_XS = 86  # 86..99 state scales (Newton residual scaling and discrete-gradient metric W = 1/scale^2)
P_TOL = 100
P_JIT = 101
P_CUSUM = 102
P_H0RR = 103  # static rear ride height at the rear reference point
P_MUMIN = 104
N_PAR = 105

# Geometry matrix rows (columns are the 7 q entries): corner deflection rows, region gap rows, rear RH row.
G_CORNER = 0  # 0..3
G_REGION = 4  # 4..6
G_REAR = 7
N_GEO = 8

# Input row columns.
I_V = 0
I_AX = 1
I_AY = 2
I_ZR = 3  # 3..6 road height under each wheel
I_Y = 7  # 7..9 measurements: damper pot FL, damper pot RR, pushrod load FL
I_PK = 10  # kerb-branch prior probability
I_KR = 11  # 11..14 extra road height of the kerb branch
N_IN = 15

# Filter scalar state.
S_X = 0  # 0..13 mean
S_DXP = 14  # 14..27 previous increment (Newton initial guess)
S_MU = 28  # 28..30 P(stalled) per region
S_XATT = 31  # 31..33 lagged attachment per region
S_LLR = 34  # 34..36 accumulated log-likelihood ratio S vs A
S_CUS = 37  # 37..39 CUSUM
S_DF = 40  # 40..42 last attached-minus-stalled force per region
S_FR = 43  # 43..45 last region force
S_NIS = 46
S_LOGLIK = 47
S_W = 48  # branch weight (kerb variant)
N_ST = 50

# Vector work rows (length NX each).
V_XN = 0
V_XM = 1
V_DX = 2
V_G = 3
V_GM = 4
V_F = 5
V_D = 6
V_FX = 7
V_H = 8
V_U = 9
V_K = 10
V_TMP = 11
V_CORN = 12  # corner scratch: [0..3] deflection, [4..7] spring force, [8..11] suspension velocity
V_REG = 13  # region scratch: [0..2] gap, [3..5] force, [6..8] dF, [9..11] dF/dh
V_AUX = 14
V_AUX2 = 15
N_VEC = 16

# Matrix work buffers (NX x NX each).
M_A = 0
M_PHI = 1
M_TMP = 2
M_K = 3
M_R = 4
M_FQ = 5
M_L = 6
M_RT = 7  # tangent damping (Jacobian)
N_MAT = 8

# Counters.
C_TICKS = 0
C_SOLVES = 1
C_HIST = 2  # 2..8: histogram of Newton corrections per mechanical update (0..6)
C_NONCONV = 9
C_CHOLFAIL = 10
C_LUFAIL = 11
C_MECH = 12
N_CNT = 16

# Emitted outputs.
E_RHF = 0
E_SRHF = 1
E_RHR = 2
E_SRHR = 3
E_MU = 4  # 4..6
E_LOSS = 7
E_NIS = 8
E_CUSMAX = 9
N_EMIT = 10

GH_NODES = np.array([-2.0201828704560856, -0.9585724646138185, 0.0, 0.9585724646138185, 2.0201828704560856])
GH_WEIGHTS = np.array(
    [0.01995324205904591, 0.3936193231522412, 0.9453087204829419, 0.3936193231522412, 0.01995324205904591]
)
SQRT_PI = math.sqrt(math.pi)
SQRT2 = math.sqrt(2.0)
TWO_PI = 2.0 * math.pi
TINY = 1e-300

QPC_AVAILABLE = sys.platform == "win32"
QPC_COUNTER_FREQUENCY = 0
QPC_TICKS_PER_NS = 0.0
TICK_TIMER_NAME = "RDTSCP"
_QPC_DLL: ctypes.CDLL | None = None
if QPC_AVAILABLE:
    _QPC_DLL = ctypes.WinDLL("kernel32", use_last_error=True)
    _QPC_FUNCTION = _QPC_DLL.QueryPerformanceCounter
    _QPC_FUNCTION.argtypes = [ctypes.POINTER(ctypes.c_longlong)]
    _QPC_FUNCTION.restype = ctypes.c_int
    _QPF_FUNCTION = _QPC_DLL.QueryPerformanceFrequency
    _QPF_FUNCTION.argtypes = [ctypes.POINTER(ctypes.c_longlong)]
    _QPF_FUNCTION.restype = ctypes.c_int
    _QPC_FREQUENCY = ctypes.c_longlong()
    if not _QPF_FUNCTION(ctypes.byref(_QPC_FREQUENCY)) or _QPC_FREQUENCY.value <= 0:
        raise RuntimeError("QueryPerformanceFrequency failed or returned an invalid frequency")
    _QPC_ADDRESS = ctypes.cast(_QPC_FUNCTION, ctypes.c_void_p).value
    if _QPC_ADDRESS is None:
        raise RuntimeError("could not resolve QueryPerformanceCounter")
    llvm.add_symbol("imm_kernel_query_performance_counter", _QPC_ADDRESS)
    QPC_COUNTER_FREQUENCY = int(_QPC_FREQUENCY.value)
    QPC_TICKS_PER_NS = QPC_COUNTER_FREQUENCY / 1e9
    TICK_TIMER_NAME = "QueryPerformanceCounter"


@intrinsic
def rdtsc(typingctx: object) -> tuple[types.Type, object]:
    """Read the non-serializing x86 TSC; used only while polling paced deadlines."""
    sig = types.uint64()

    def codegen(context: object, builder: ir.IRBuilder, signature: object, args: object) -> ir.Value:
        fnty = ir.FunctionType(ir.IntType(64), [])
        fn = cgutils.get_or_insert_function(builder.module, fnty, "llvm.x86.rdtsc")
        return builder.call(fn, [])

    return sig, codegen


@intrinsic
def rdtscp(typingctx: object) -> tuple[types.Type, object]:
    """Read TSC with RDTSCP; on its own this is not a full serialization barrier."""
    sig = types.uint64()

    def codegen(context: object, builder: ir.IRBuilder, signature: object, args: object) -> ir.Value:
        i32 = ir.IntType(32)
        i64 = ir.IntType(64)
        result_type = ir.LiteralStructType((i64, i32))
        function = cgutils.get_or_insert_function(builder.module, ir.FunctionType(result_type, []), "llvm.x86.rdtscp")
        result = builder.call(function, [])
        return builder.extract_value(result, 0)

    return sig, codegen


if QPC_AVAILABLE:

    @intrinsic
    def query_performance_counter(typingctx: object) -> tuple[types.Type, object]:
        """Read Windows QPC through a relocatable external symbol registered at module import."""
        sig = types.uint64()

        def codegen(context: object, builder: ir.IRBuilder, signature: object, args: object) -> ir.Value:
            i32 = ir.IntType(32)
            i64 = ir.IntType(64)
            fnty = ir.FunctionType(i32, [i64.as_pointer()])
            fn = cgutils.get_or_insert_function(builder.module, fnty, "imm_kernel_query_performance_counter")
            output = builder.alloca(i64)
            success = builder.call(fn, [output])
            counter = builder.load(output)
            failed = builder.icmp_unsigned("==", success, ir.Constant(i32, 0))
            return builder.select(failed, ir.Constant(i64, 0), counter)

        return sig, codegen

    @njit(cache=True, nogil=True, fastmath=False, inline="always")
    def tick_timer() -> np.uint64:
        """Per-tick Windows high-resolution performance-counter value."""
        return query_performance_counter()

else:

    @njit(cache=True, nogil=True, fastmath=False, inline="always")
    def tick_timer() -> np.uint64:
        """Per-tick RDTSCP fallback on non-Windows platforms."""
        return rdtscp()


@njit(cache=True, nogil=True, fastmath=False)
def timer_read_loop(count: int) -> np.uint64:
    """Accumulate ``count`` selected per-tick timer reads for an amortized cost diagnostic."""
    acc = np.uint64(0)
    for _ in range(count):
        acc ^= tick_timer()
    return acc


@njit(cache=True, nogil=True, fastmath=False)
def timer_read_control_loop(count: int) -> np.uint64:
    """Matched loop control: same accumulator type and XOR, without reading the timer."""
    acc = np.uint64(0)
    for i in range(count):
        acc ^= np.uint64(i + 1)
    return acc


@njit(cache=True, nogil=True, fastmath=False)
def read_tsc() -> np.uint64:
    """Current TSC value (used from Python for TSC-to-nanosecond calibration)."""
    return rdtscp()


@intrinsic
def cpu_pause(typingctx: object) -> tuple[types.Type, object]:
    """x86 PAUSE instruction (``llvm.x86.sse2.pause``)."""
    sig = types.none()

    def codegen(context: object, builder: ir.IRBuilder, signature: object, args: object) -> object:
        fnty = ir.FunctionType(ir.VoidType(), [])
        fn = cgutils.get_or_insert_function(builder.module, fnty, "llvm.x86.sse2.pause")
        builder.call(fn, [])
        return context.get_dummy_value()  # type: ignore[attr-defined]

    return sig, codegen


@njit(cache=True, nogil=True, fastmath=False)
def spin_until(flag: np.ndarray) -> int:
    """Spin with PAUSE until flag[0] != 0 (occupies an SMT sibling in the diagnostic guard variant)."""
    count = 0
    while flag[0] == 0:
        cpu_pause()
        count += 1
    return count


# ------------------------------------------------------------------------------------------------ scalar primitives


@njit(cache=True, nogil=True, fastmath=False)
def smooth_ramp(u: float, eps: float) -> tuple[float, float]:
    """r(u) = (u + sqrt(u^2 + eps^2)) / 2 and dr/du, cancellation-free for u < 0."""
    s = math.sqrt(u * u + eps * eps)
    r = 0.5 * (u + s) if u >= 0.0 else 0.5 * eps * eps / (s - u)
    return r, 0.5 * (1.0 + u / s)


@njit(cache=True, nogil=True, fastmath=False)
def ramp_potential(u: float, eps: float, k1: float, k2: float) -> float:
    """Antiderivative of k1 r(u) + k2 r(u)^2 (closed form, so the discrete gradient sees exact energy differences)."""
    e2 = eps * eps
    s = math.sqrt(u * u + e2)
    ups = u + s if u >= 0.0 else e2 / (s - u)
    i1 = 0.5 * (0.5 * u * u + 0.5 * (u * s + e2 * math.log(ups)))
    i2 = 0.25 * (2.0 * u * u * u / 3.0 + e2 * u + 2.0 * s * s * s / 3.0)
    return k1 * i1 + k2 * i2


@njit(cache=True, nogil=True, fastmath=False)
def sigmoid(z: float) -> float:
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


@njit(cache=True, nogil=True, fastmath=False)
def damper_secant(v: float, par: np.ndarray) -> float:
    """Secant coefficient F_d(v)/v >= 0 of a monotone asymmetric piecewise-linear damper (v > 0 is bump)."""
    if v >= 0.0:
        c1 = par[P_CB1]
        c2 = par[P_CB2]
        vk = par[P_VKB]
        av = v
    else:
        c1 = par[P_CR1]
        c2 = par[P_CR2]
        vk = par[P_VKR]
        av = -v
    if av <= vk:
        return c1
    return (c1 * vk + c2 * (av - vk)) / av


@njit(cache=True, nogil=True, fastmath=False)
def damper_tangent(v: float, par: np.ndarray) -> float:
    """Tangent coefficient dF_d/dv of the same damper (used in the Newton Jacobian)."""
    if v >= 0.0:
        return par[P_CB1] if v <= par[P_VKB] else par[P_CB2]
    return par[P_CR1] if -v <= par[P_VKR] else par[P_CR2]


@njit(cache=True, nogil=True, fastmath=False)
def mass_of(i: int, par: np.ndarray) -> float:
    if i == IZ:
        return par[P_MS]
    if i == ITH:
        return par[P_IYY]
    if i == IPH:
        return par[P_IXX]
    return par[P_MU]


# ---------------------------------------------------------------------------------------------------- linear algebra


@njit(cache=True, nogil=True, fastmath=False)
def lu_factor(a: np.ndarray, piv: np.ndarray, n: int) -> bool:
    """In-place LU with partial pivoting of the leading n x n block; False if a pivot is exactly zero."""
    for k in range(n):
        p = k
        best = abs(a[k, k])
        for i in range(k + 1, n):
            val = abs(a[i, k])
            if val > best:
                best = val
                p = i
        piv[k] = p
        if best == 0.0:
            return False
        if p != k:
            for j in range(n):
                tmp = a[k, j]
                a[k, j] = a[p, j]
                a[p, j] = tmp
        inv = 1.0 / a[k, k]
        for i in range(k + 1, n):
            a[i, k] *= inv
            f = a[i, k]
            if f != 0.0:
                for j in range(k + 1, n):
                    a[i, j] -= f * a[k, j]
    return True


@njit(cache=True, nogil=True, fastmath=False)
def lu_solve(lu: np.ndarray, piv: np.ndarray, b: np.ndarray, n: int) -> None:
    """Solve (LU) x = b in place for a factorization from :func:`lu_factor`."""
    for k in range(n):
        p = piv[k]
        if p != k:
            tmp = b[k]
            b[k] = b[p]
            b[p] = tmp
    for i in range(n):
        acc = b[i]
        for j in range(i):
            acc -= lu[i, j] * b[j]
        b[i] = acc
    for i in range(n - 1, -1, -1):
        acc = b[i]
        for j in range(i + 1, n):
            acc -= lu[i, j] * b[j]
        b[i] = acc / lu[i, i]


@njit(cache=True, nogil=True, fastmath=False)
def cholesky_ok(p: np.ndarray, lmat: np.ndarray, n: int) -> bool:
    """Cholesky factorization of P into lmat; False when P is not numerically positive definite."""
    for j in range(n):
        acc = p[j, j]
        for k in range(j):
            acc -= lmat[j, k] * lmat[j, k]
        if not acc > 0.0:
            return False
        d = math.sqrt(acc)
        lmat[j, j] = d
        for i in range(j + 1, n):
            acc = p[i, j]
            for k in range(j):
                acc -= lmat[i, k] * lmat[j, k]
            lmat[i, j] = acc / d
    return True


@njit(cache=True, nogil=True, fastmath=False)
def quad_form(p: np.ndarray, v: np.ndarray, n: int) -> float:
    """v^T P v with a dense loop."""
    total = 0.0
    for i in range(n):
        acc = 0.0
        for j in range(n):
            acc += p[i, j] * v[j]
        total += v[i] * acc
    return total


@njit(cache=True, nogil=True, fastmath=False)
def joseph_scalar(p: np.ndarray, h: np.ndarray, r: float, u: np.ndarray, k: np.ndarray, n: int) -> float:  # noqa: PLR0917
    """Joseph-form scalar update P <- (I - k h) P (I - k h)^T + k r k^T with k = P h / S; returns S.

    For symmetric P and any gain k the Joseph form expands exactly to P - k u^T - u k^T + (h u + r) k k^T with
    u = P h, which is evaluated here in O(n^2) and is symmetric by construction.
    """
    for i in range(n):
        acc = 0.0
        for j in range(n):
            acc += p[i, j] * h[j]
        u[i] = acc
    s = r
    for i in range(n):
        s += h[i] * u[i]
    for i in range(n):
        k[i] = u[i] / s
    for i in range(n):
        for j in range(i, n):
            val = p[i, j] - k[i] * u[j] - u[i] * k[j] + s * k[i] * k[j]
            p[i, j] = val
            p[j, i] = val
    return s


# ------------------------------------------------------------------------------------------------------ mechanics


@njit(cache=True, nogil=True, fastmath=False)
def corner_deflections(q: np.ndarray, par: np.ndarray, geo: np.ndarray, out: np.ndarray, base: int) -> None:
    """Suspension compression delta_i = D_i q + delta0_i into out[base + i]."""
    for i in range(NCORNER):
        acc = par[P_DEL0 + i]
        for j in range(NQ):
            acc += geo[G_CORNER + i, j] * q[j]
        out[base + i] = acc


@njit(cache=True, nogil=True, fastmath=False)
def spring_force(delta: float, i: int, par: np.ndarray) -> tuple[float, float]:
    """Wheel-rate spring plus smooth packer force and its tangent stiffness for corner i."""
    r, dr = smooth_ramp(delta - par[P_GAPP], par[P_EPSP])
    force = par[P_KW + i] * delta + par[P_KP] * r + par[P_KP2] * r * r
    stiffness = par[P_KW + i] + (par[P_KP] + 2.0 * par[P_KP2] * r) * dr
    return force, stiffness


@njit(cache=True, nogil=True, fastmath=False)
def energy_difference(  # noqa: PLR0917 (numba kernel: positional preallocated buffers)
    x: np.ndarray, xn: np.ndarray, row: np.ndarray, road_sign: float, par: np.ndarray, geo: np.ndarray, vec: np.ndarray
) -> float:
    """H(xn) - H(x) in difference form (kinetic, springs, packers, anti-roll bars, tyres, gravity)."""
    dh = 0.0
    for i in range(NQ):
        dp = xn[IP + i] - x[IP + i]
        sp = xn[IP + i] + x[IP + i]
        dh += 0.5 * dp * sp / mass_of(i, par)
    corner_deflections(x, par, geo, vec[V_AUX], 0)
    corner_deflections(xn, par, geo, vec[V_AUX2], 0)
    for i in range(NCORNER):
        d0 = vec[V_AUX, i]
        d1 = vec[V_AUX2, i]
        dh += 0.5 * par[P_KW + i] * (d1 - d0) * (d1 + d0)
        dh += ramp_potential(d1 - par[P_GAPP], par[P_EPSP], par[P_KP], par[P_KP2]) - ramp_potential(
            d0 - par[P_GAPP], par[P_EPSP], par[P_KP], par[P_KP2]
        )
        road = row[I_ZR + i] + road_sign * row[I_KR + i]
        t0 = par[P_DT0 + i] + road - x[IZU + i]
        t1 = par[P_DT0 + i] + road - xn[IZU + i]
        dh += ramp_potential(t1, par[P_EPST], par[P_KT1], par[P_KT2]) - ramp_potential(
            t0, par[P_EPST], par[P_KT1], par[P_KT2]
        )
    a0 = vec[V_AUX, 0] - vec[V_AUX, 1]
    a1 = vec[V_AUX2, 0] - vec[V_AUX2, 1]
    dh += 0.5 * par[P_KARBF] * (a1 - a0) * (a1 + a0)
    a0 = vec[V_AUX, 2] - vec[V_AUX, 3]
    a1 = vec[V_AUX2, 2] - vec[V_AUX2, 3]
    dh += 0.5 * par[P_KARBR] * (a1 - a0) * (a1 + a0)
    dz = xn[IZ] - x[IZ]
    dzu = 0.0
    for i in range(NCORNER):
        dzu += xn[IZU + i] - x[IZU + i]
    dh += par[P_G] * (par[P_MS] * dz + par[P_MU] * dzu)
    return dh


@njit(cache=True, nogil=True, fastmath=False)
def gradient_and_linearization(  # noqa: PLR0917 (numba kernel: positional preallocated buffers)
    xm: np.ndarray,
    row: np.ndarray,
    road_sign: float,
    attach: np.ndarray,
    par: np.ndarray,
    geo: np.ndarray,
    vec: np.ndarray,
    mat: np.ndarray,
) -> None:
    """At the midpoint: grad H into vec[V_GM], stiffness K, damping R_pp, external forces f and their Jacobian F_q."""
    kmat = mat[M_K]
    rmat = mat[M_R]
    rtan = mat[M_RT]
    fq = mat[M_FQ]
    for a in range(NQ):
        for b in range(NQ):
            kmat[a, b] = 0.0
            rmat[a, b] = 0.0
            rtan[a, b] = 0.0
            fq[a, b] = 0.0
    corn = vec[V_CORN]
    corner_deflections(xm, par, geo, corn, 0)
    grad = vec[V_GM]
    for i in range(NX):
        grad[i] = 0.0
    # Suspension springs, packers and anti-roll bars.
    arb_f = par[P_KARBF] * (corn[0] - corn[1])
    arb_r = par[P_KARBR] * (corn[2] - corn[3])
    for i in range(NCORNER):
        force, stiff = spring_force(corn[i], i, par)
        if i == 0:
            force += arb_f
        elif i == 1:
            force -= arb_f
        elif i == 2:
            force += arb_r
        else:
            force -= arb_r
        corn[4 + i] = force
        for a in range(NQ):
            dia = geo[G_CORNER + i, a]
            if dia != 0.0:
                grad[a] += force * dia
                for b in range(NQ):
                    kmat[a, b] += stiff * dia * geo[G_CORNER + i, b]
    for axle in range(2):
        il = 2 * axle
        ir = il + 1
        karb = par[P_KARBF] if axle == 0 else par[P_KARBR]
        for a in range(NQ):
            da = geo[G_CORNER + il, a] - geo[G_CORNER + ir, a]
            if da != 0.0:
                for b in range(NQ):
                    kmat[a, b] += karb * da * (geo[G_CORNER + il, b] - geo[G_CORNER + ir, b])
    # Tyres and gravity.
    for i in range(NCORNER):
        road = row[I_ZR + i] + road_sign * row[I_KR + i]
        rt, drt = smooth_ramp(par[P_DT0 + i] + road - xm[IZU + i], par[P_EPST])
        tyre_force = par[P_KT1] * rt + par[P_KT2] * rt * rt
        grad[IZU + i] -= tyre_force
        kmat[IZU + i, IZU + i] += (par[P_KT1] + 2.0 * par[P_KT2] * rt) * drt
    grad[IZ] += par[P_G] * par[P_MS]
    for i in range(NCORNER):
        grad[IZU + i] += par[P_G] * par[P_MU]
    # Velocity part of the gradient and damping at the midpoint velocity.
    for i in range(NQ):
        vec[V_AUX, i] = xm[IP + i] / mass_of(i, par)
        grad[IP + i] = vec[V_AUX, i]
    for i in range(NCORNER):
        vel = 0.0
        for a in range(NQ):
            vel += geo[G_CORNER + i, a] * vec[V_AUX, a]
        corn[8 + i] = vel
        coef = damper_secant(vel, par)
        ctan = damper_tangent(vel, par)
        for a in range(NQ):
            dia = geo[G_CORNER + i, a]
            if dia != 0.0:
                for b in range(NQ):
                    rmat[a, b] += coef * dia * geo[G_CORNER + i, b]
                    rtan[a, b] += ctan * dia * geo[G_CORNER + i, b]
    for dmat in (rmat, rtan):
        dmat[IZ, IZ] += par[P_CPARZ]
        dmat[ITH, ITH] += par[P_CPARTH]
        dmat[IPH, IPH] += par[P_CPARPH]
        for i in range(NCORNER):
            dmat[IZU + i, IZU + i] += par[P_CTYRE]
    # External forces: implicit midpoint aero per region and inertial pitch/roll ports.
    fx = vec[V_FX]
    for i in range(NX):
        fx[i] = 0.0
    reg = vec[V_REG]
    speed = row[I_V]
    qdyn = 0.5 * par[P_RHO] * speed * speed
    for r in range(NREG):
        gap = par[P_H0R + r]
        for a in range(NQ):
            gap += geo[G_REGION + r, a] * xm[a]
        rr, drr = smooth_ramp(gap - par[P_HMIN], 0.1 * par[P_HMIN])
        heff = par[P_HMIN] + rr
        denom = heff + par[P_HOFF]
        shape = (par[P_HREF] + par[P_HOFF]) / denom
        dshape = -shape / denom * drr
        f_att = qdyn * par[P_CZA + r] * shape
        loss = par[P_LOSS + r]
        mix = 1.0 - loss * (1.0 - attach[r])
        force = f_att * mix
        dforce = qdyn * par[P_CZA + r] * dshape * mix
        reg[r] = gap
        reg[3 + r] = force
        reg[6 + r] = loss * f_att
        reg[9 + r] = dforce
        for a in range(NQ):
            gra = geo[G_REGION + r, a]
            if gra != 0.0:
                fx[a] -= force * gra
                for b in range(NQ):
                    fq[a, b] -= dforce * gra * geo[G_REGION + r, b]
    fx[ITH] -= par[P_MS] * row[I_AX] * par[P_HPITCH]
    fx[IPH] += par[P_MS] * row[I_AY] * par[P_HROLL]


@njit(cache=True, nogil=True, fastmath=False)
def gonzalez_step(  # noqa: PLR0917 (numba kernel: positional preallocated buffers)
    x: np.ndarray,
    dx_prev: np.ndarray,
    row: np.ndarray,
    road_sign: float,
    attach: np.ndarray,
    par: np.ndarray,
    geo: np.ndarray,
    vec: np.ndarray,
    mat: np.ndarray,
    piv: np.ndarray,
    cnt: np.ndarray,
    fixed_iters: bool,
) -> int:
    """One discrete-gradient step; the new state is left in vec[V_XN] and the final LU of A in mat[M_A].

    Returns the number of Newton corrections (0..6). Each pass evaluates the residual and factors the Jacobian
    A = I - dt/2 L(x_mid); the loop stops on the scaled residual tolerance unless ``fixed_iters`` forces 6 corrections.
    """
    dt = par[P_DT]
    half = 0.5 * dt
    xn = vec[V_XN]
    xm = vec[V_XM]
    ddx = vec[V_DX]
    g = vec[V_G]
    res = vec[V_F]
    corr = vec[V_D]
    amat = mat[M_A]
    for i in range(NX):
        xn[i] = x[i] + dx_prev[i]
    corrections = 0
    converged = False
    for it in range(MAX_NEWTON + 1):
        for i in range(NX):
            xm[i] = 0.5 * (x[i] + xn[i])
            ddx[i] = xn[i] - x[i]
        gradient_and_linearization(xm, row, road_sign, attach, par, geo, vec, mat)
        gm = vec[V_GM]
        fx = vec[V_FX]
        # Gonzalez correction term with metric W = diag(1 / scale^2).
        wnorm = 0.0
        gdot = 0.0
        for i in range(NX):
            sc = par[P_XS + i]
            wnorm += ddx[i] * ddx[i] / (sc * sc)
            gdot += gm[i] * ddx[i]
        coef = 0.0
        if wnorm > 1e-30:
            coef = (energy_difference(x, xn, row, road_sign, par, geo, vec) - gdot) / wnorm
        for i in range(NX):
            sc = par[P_XS + i]
            g[i] = gm[i] + coef * ddx[i] / (sc * sc)
        # Residual F = dx - dt [(J - R) g + f].
        rmat = mat[M_R]
        worst = 0.0
        for i in range(NQ):
            res[i] = ddx[i] - dt * g[IP + i]
            rg = 0.0
            for j in range(NQ):
                rg += rmat[i, j] * g[IP + j]
            res[IP + i] = ddx[IP + i] - dt * (-g[i] - rg + fx[i])
        for i in range(NX):
            scaled = abs(res[i]) / par[P_XS + i]
            worst = max(worst, scaled)
        # Jacobian A = I - dt/2 [[0, M^-1], [-K + F_q, -R_tan M^-1]] (damper tangent, not secant).
        kmat = mat[M_K]
        fq = mat[M_FQ]
        rtan = mat[M_RT]
        for i in range(NX):
            for j in range(NX):
                amat[i, j] = 0.0
            amat[i, i] = 1.0
        for i in range(NQ):
            minv = 1.0 / mass_of(i, par)
            amat[i, IP + i] = -half * minv
            for j in range(NQ):
                amat[IP + i, j] = half * (kmat[i, j] - fq[i, j])
                amat[IP + i, IP + j] += half * rtan[i, j] / mass_of(j, par)
        if not lu_factor(amat, piv, NX):
            cnt[C_LUFAIL] += 1
            break
        if not fixed_iters and worst <= par[P_TOL]:
            converged = True
            break
        if it == MAX_NEWTON:
            break
        for i in range(NX):
            corr[i] = -res[i]
        lu_solve(amat, piv, corr, NX)
        for i in range(NX):
            xn[i] += corr[i]
        corrections += 1
    if not converged and not fixed_iters:
        cnt[C_NONCONV] += 1
    cnt[C_SOLVES] += corrections
    cnt[C_HIST + corrections] += 1
    cnt[C_MECH] += 1
    return corrections


# -------------------------------------------------------------------------------------------------- filter pieces


@njit(cache=True, nogil=True, fastmath=False)
def predict_modes(  # noqa: PLR0917 (numba kernel: positional preallocated buffers)
    row: np.ndarray, st: np.ndarray, p: np.ndarray, off: np.ndarray, par: np.ndarray, geo: np.ndarray, vec: np.ndarray
) -> None:
    """Gauss-Hermite hazard averages, mode-probability prediction, offset mixing and attachment lag per region."""
    dt = par[P_DT]
    speed = max(row[I_V], 1.0)
    lam0 = par[P_C0] * par[P_KENV] * speed / par[P_LF]
    rice_pref = par[P_SZDR] / (TWO_PI * par[P_SZR])
    zeta_shift = par[P_BTH] * st[S_X + ITH] - par[P_BPH] * abs(st[S_X + IPH]) + par[P_BRE] * math.log(speed / par[P_V0])
    cvec = vec[V_TMP]
    for r in range(NREG):
        mu = st[S_MU + r]
        # Stall coordinate zeta = -gap; c = d zeta / d x (dense 14-vector).
        for i in range(NX):
            cvec[i] = 0.0
        for a in range(NQ):
            cvec[a] = -geo[G_REGION + r, a]
        var = quad_form(p, cvec, NX)
        sd = math.sqrt(max(var, 0.0))
        mean_bar = -par[P_H0R + r]
        dmean = 0.0
        for i in range(NX):
            mean_bar += cvec[i] * st[S_X + i]
            dmean += cvec[i] * off[r, i]
        zeta_s = -par[P_HS + r] + zeta_shift
        zeta_r = zeta_s - par[P_BAND]
        ws = par[P_WS]
        mean_att = mean_bar - mu * dmean
        mean_stl = mean_bar + (1.0 - mu) * dmean
        pi_as = 0.0
        pi_sa = 0.0
        for k in range(NGH):
            node = SQRT2 * sd * GH_NODES[k]
            z_a = mean_att + node
            band = sigmoid((z_a - zeta_r) / ws) * sigmoid((zeta_s - z_a) / ws)
            t_rice = (zeta_s - z_a) / par[P_SZR]
            rice = rice_pref * math.exp(-0.5 * t_rice * t_rice)
            lam_as = par[P_LSW] * sigmoid((z_a - zeta_s) / ws) + (lam0 + rice) * band
            pi_as += GH_WEIGHTS[k] * -math.expm1(-lam_as * dt)
            z_s = mean_stl + node
            lam_sa = par[P_LSW] * sigmoid((zeta_r - z_s) / ws)
            pi_sa += GH_WEIGHTS[k] * -math.expm1(-lam_sa * dt)
        pi_as /= SQRT_PI
        pi_sa /= SQRT_PI
        mu_a = 1.0 - mu
        mu_pred = mu_a * pi_as + mu * (1.0 - pi_sa)
        mu_pred = min(max(mu_pred, par[P_MUMIN]), 1.0 - par[P_MUMIN])
        scale = mu_a * mu * ((1.0 - pi_sa - pi_as) / mu_pred - (pi_sa - (1.0 - pi_as)) / (1.0 - mu_pred))
        for i in range(NX):
            off[r, i] *= scale
        st[S_MU + r] = mu_pred
        target = 1.0 - mu_pred
        c_lag = par[P_CATT] if target > st[S_XATT + r] else par[P_CSEP]
        tau = c_lag * par[P_LF] / speed
        st[S_XATT + r] = target + (st[S_XATT + r] - target) * math.exp(-dt / tau)


@njit(cache=True, nogil=True, fastmath=False)
def mech_update(  # noqa: PLR0917 (numba kernel: positional preallocated buffers)
    row: np.ndarray,
    road_sign: float,
    st: np.ndarray,
    p: np.ndarray,
    off: np.ndarray,
    par: np.ndarray,
    geo: np.ndarray,
    vec: np.ndarray,
    mat: np.ndarray,
    piv: np.ndarray,
    cnt: np.ndarray,
    fixed_iters: bool,
) -> float:
    """Mechanical predict, offset and covariance propagation, 3 Joseph updates, Cholesky check; returns log-lik."""
    dt = par[P_DT]
    # Rows V_H, V_U and V_K are not touched by gonzalez_step, so they carry its inputs.
    prior_mean = vec[V_H]
    attach = vec[V_U]
    dx_prev = vec[V_K]
    for i in range(NX):
        prior_mean[i] = st[S_X + i]
        dx_prev[i] = st[S_DXP + i]
    for r in range(NREG):
        attach[r] = st[S_XATT + r]
    gonzalez_step(prior_mean, dx_prev, row, road_sign, attach, par, geo, vec, mat, piv, cnt, fixed_iters)
    xn = vec[V_XN]
    reg = vec[V_REG]
    for i in range(NX):
        st[S_DXP + i] = xn[i] - prior_mean[i]
        st[S_X + i] = xn[i]
    for r in range(NREG):
        st[S_DF + r] = reg[6 + r]
        st[S_FR + r] = reg[3 + r]
    # Phi = 2 A^-1 - I, column by column from the final LU.
    amat = mat[M_A]
    phi = mat[M_PHI]
    col = vec[V_TMP]
    for j in range(NX):
        for i in range(NX):
            col[i] = 0.0
        col[j] = 1.0
        lu_solve(amat, piv, col, NX)
        for i in range(NX):
            phi[i, j] = 2.0 * col[i]
        phi[j, j] -= 1.0
    # Offsets: delta_r <- Phi delta_r + dt dF_r g_r (force difference enters the momentum rows).
    tmpv = vec[V_D]
    for r in range(NREG):
        for i in range(NX):
            acc = 0.0
            for j in range(NX):
                acc += phi[i, j] * off[r, j]
            tmpv[i] = acc
        for i in range(NX):
            off[r, i] = tmpv[i]
        for a in range(NQ):
            off[r, IP + a] += dt * st[S_DF + r] * geo[G_REGION + r, a]
    # Covariance: P <- Phi P Phi^T + Q.
    tmp = mat[M_TMP]
    for i in range(NX):
        for j in range(NX):
            acc = 0.0
            for k in range(NX):
                acc += phi[i, k] * p[k, j]
            tmp[i, j] = acc
    for i in range(NX):
        for j in range(i, NX):
            acc = 0.0
            for k in range(NX):
                acc += tmp[i, k] * phi[j, k]
            if i == j:
                acc += par[P_QD + i]
            p[i, j] = acc
            p[j, i] = acc
    # Three sequential scalar Joseph updates.
    h = vec[V_H]
    u = vec[V_U]
    gain = vec[V_K]
    corn = vec[V_CORN]
    loglik = 0.0
    nis = 0.0
    for m in range(NMEAS):
        for i in range(NX):
            h[i] = 0.0
        corner_deflections(st, par, geo, corn, 0)  # S_X == 0: the first NQ entries of st are q
        if m == 0:
            for a in range(NQ):
                h[a] = geo[G_CORNER + 0, a]
            ypred = corn[0]
        elif m == 1:
            for a in range(NQ):
                h[a] = geo[G_CORNER + 3, a]
            ypred = corn[3]
        else:
            force, stiff = spring_force(corn[0], 0, par)
            for a in range(NQ):
                h[a] = stiff * geo[G_CORNER + 0, a]
            ypred = force
        s = joseph_scalar(p, h, par[P_RM + m], u, gain, NX)
        innov = row[I_Y + m] - ypred
        for i in range(NX):
            st[S_X + i] += gain[i] * innov
        nis += innov * innov / s
        loglik += -0.5 * (innov * innov / s + math.log(TWO_PI * s))
        for r in range(NREG):
            mu = st[S_MU + r]
            dproj = 0.0
            for i in range(NX):
                dproj += h[i] * off[r, i]
            nu_a = innov + mu * dproj
            nu_s = innov - (1.0 - mu) * dproj
            ell = (nu_a * nu_a - nu_s * nu_s) / (2.0 * s)
            for i in range(NX):
                off[r, i] -= gain[i] * dproj
            st[S_LLR + r] += ell
            st[S_CUS + r] = max(0.0, st[S_CUS + r] + ell - par[P_CUSUM])
            logit = math.log(mu / (1.0 - mu)) + ell
            mu_new = sigmoid(logit)
            mu_new = min(max(mu_new, par[P_MUMIN]), 1.0 - par[P_MUMIN])
            shift = mu_new - mu
            for i in range(NX):
                st[S_X + i] += shift * off[r, i]
            st[S_MU + r] = mu_new
    st[S_NIS] = nis
    st[S_LOGLIK] = loglik
    # Positive-definiteness check with diagonal jitter on failure.
    if not cholesky_ok(p, mat[M_L], NX):
        cnt[C_CHOLFAIL] += 1
        trace = 0.0
        for i in range(NX):
            trace += p[i, i]
        for i in range(NX):
            p[i, i] += par[P_JIT] * trace / NX
    return loglik


@njit(cache=True, nogil=True, fastmath=False)
def emit_outputs(  # noqa: PLR0917 (numba kernel: positional preallocated buffers)
    st: np.ndarray, p: np.ndarray, par: np.ndarray, geo: np.ndarray, vec: np.ndarray, emit: np.ndarray
) -> None:
    """Front/rear ride heights with 1-sigma, per-region P(S), expected loss, NIS and max CUSUM."""
    cvec = vec[V_TMP]
    for i in range(NX):
        cvec[i] = 0.0
    rhf = par[P_H0R + 2]
    for a in range(NQ):
        cvec[a] = geo[G_REGION + 2, a]
        rhf += cvec[a] * st[S_X + a]
    emit[E_RHF] = rhf
    emit[E_SRHF] = math.sqrt(max(quad_form(p, cvec, NX), 0.0))
    rhr = par[P_H0RR]
    for a in range(NQ):
        cvec[a] = geo[G_REAR, a]
        rhr += cvec[a] * st[S_X + a]
    emit[E_RHR] = rhr
    emit[E_SRHR] = math.sqrt(max(quad_form(p, cvec, NX), 0.0))
    loss = 0.0
    cmax = 0.0
    for r in range(NREG):
        emit[E_MU + r] = st[S_MU + r]
        loss += st[S_MU + r] * st[S_DF + r]
        cmax = max(cmax, st[S_CUS + r])
    emit[E_LOSS] = loss
    emit[E_NIS] = st[S_NIS]
    emit[E_CUSMAX] = cmax


@njit(cache=True, nogil=True, fastmath=False)
def tick(  # noqa: PLR0917 (numba kernel: positional preallocated buffers)
    row: np.ndarray,
    st: np.ndarray,
    p: np.ndarray,
    off: np.ndarray,
    par: np.ndarray,
    geo: np.ndarray,
    vec: np.ndarray,
    mat: np.ndarray,
    piv: np.ndarray,
    cnt: np.ndarray,
    emit: np.ndarray,
    fixed_iters: bool,
) -> None:
    """One streaming tick (single mechanical copy)."""
    predict_modes(row, st, p, off, par, geo, vec)
    mech_update(row, 0.0, st, p, off, par, geo, vec, mat, piv, cnt, fixed_iters)
    emit_outputs(st, p, par, geo, vec, emit)
    cnt[C_TICKS] += 1


@njit(cache=True, nogil=True, fastmath=False)
def tick_kerb(  # noqa: PLR0917 (numba kernel: positional preallocated buffers)
    row: np.ndarray,
    st: np.ndarray,
    p: np.ndarray,
    off: np.ndarray,
    st2: np.ndarray,
    p2: np.ndarray,
    off2: np.ndarray,
    par: np.ndarray,
    geo: np.ndarray,
    vec: np.ndarray,
    mat: np.ndarray,
    piv: np.ndarray,
    cnt: np.ndarray,
    emit: np.ndarray,
    fixed_iters: bool,
) -> None:
    """Kerb-zone tick: two mechanical copies (no kerb / kerb strike) updated and moment-matched every tick."""
    predict_modes(row, st, p, off, par, geo, vec)
    for i in range(N_ST):
        st2[i] = st[i]
    for i in range(NX):
        for j in range(NX):
            p2[i, j] = p[i, j]
    for r in range(NREG):
        for i in range(NX):
            off2[r, i] = off[r, i]
    prior = min(max(row[I_PK], 1e-6), 1.0 - 1e-6)
    ll1 = mech_update(row, 0.0, st, p, off, par, geo, vec, mat, piv, cnt, fixed_iters)
    ll2 = mech_update(row, 1.0, st2, p2, off2, par, geo, vec, mat, piv, cnt, fixed_iters)
    a1 = math.log(1.0 - prior) + ll1
    a2 = math.log(prior) + ll2
    top = max(a1, a2)
    w2 = math.exp(a2 - top) / (math.exp(a1 - top) + math.exp(a2 - top))
    w1 = 1.0 - w2
    d = vec[V_TMP]
    for i in range(NX):
        xm = w1 * st[S_X + i] + w2 * st2[S_X + i]
        d[i] = st[S_X + i] - xm
        vec[V_D, i] = st2[S_X + i] - xm
        st[S_X + i] = xm
    for i in range(NX):
        for j in range(i, NX):
            val = w1 * (p[i, j] + d[i] * d[j]) + w2 * (p2[i, j] + vec[V_D, i] * vec[V_D, j])
            p[i, j] = val
            p[j, i] = val
    for r in range(NREG):
        st[S_MU + r] = w1 * st[S_MU + r] + w2 * st2[S_MU + r]
        for i in range(NX):
            off[r, i] = w1 * off[r, i] + w2 * off2[r, i]
    for i in range(NX):
        st[S_DXP + i] = w1 * st[S_DXP + i] + w2 * st2[S_DXP + i]
    st[S_W] = w2
    emit_outputs(st, p, par, geo, vec, emit)
    cnt[C_TICKS] += 1


# --------------------------------------------------------------------------------------------------- chunk runners


@njit(cache=True, nogil=True, fastmath=False)
def run_timed(  # noqa: PLR0917 (numba kernel: positional preallocated buffers)
    rows: np.ndarray,
    row0: int,
    n_ticks: int,
    st: np.ndarray,
    p: np.ndarray,
    off: np.ndarray,
    st2: np.ndarray,
    p2: np.ndarray,
    off2: np.ndarray,
    par: np.ndarray,
    geo: np.ndarray,
    vec: np.ndarray,
    mat: np.ndarray,
    piv: np.ndarray,
    cnt: np.ndarray,
    emit: np.ndarray,
    fixed_iters: bool,
    kerb: bool,
    durations: np.ndarray,
    dur0: int,
) -> int:
    """Run ``n_ticks`` ticks from input row ``row0`` (wrapping), storing per-tick TSC durations; returns next row."""
    n_rows = rows.shape[0]
    r = row0
    for k in range(n_ticks):
        t0 = tick_timer()
        if kerb:
            tick_kerb(rows[r], st, p, off, st2, p2, off2, par, geo, vec, mat, piv, cnt, emit, fixed_iters)
        else:
            tick(rows[r], st, p, off, par, geo, vec, mat, piv, cnt, emit, fixed_iters)
        t1 = tick_timer()
        durations[dur0 + k] = t1 - t0
        r += 1
        if r == n_rows:
            r = 0
    return r


@njit(cache=True, nogil=True, fastmath=False)
def run_paced(  # noqa: PLR0917 (numba kernel: positional preallocated buffers)
    rows: np.ndarray,
    row0: int,
    n_ticks: int,
    st: np.ndarray,
    p: np.ndarray,
    off: np.ndarray,
    par: np.ndarray,
    geo: np.ndarray,
    vec: np.ndarray,
    mat: np.ndarray,
    piv: np.ndarray,
    cnt: np.ndarray,
    emit: np.ndarray,
    tsc_start: float,
    tsc_period: float,
    k0: int,
    start_late: np.ndarray,
    emit_late: np.ndarray,
    out0: int,
) -> int:
    """Busy-wait paced ticks: tick k is released at tsc_start + (k0 + k) * tsc_period; lateness in TSC units."""
    n_rows = rows.shape[0]
    r = row0
    for k in range(n_ticks):
        deadline = np.uint64(tsc_start + (k0 + k) * tsc_period)
        now = rdtsc()
        while now < deadline:
            now = rdtsc()
        now = rdtscp()
        tick(rows[r], st, p, off, par, geo, vec, mat, piv, cnt, emit, False)
        done = rdtscp()
        start_late[out0 + k] = np.int64(now - deadline)
        emit_late[out0 + k] = np.int64(done - deadline)
        r += 1
        if r == n_rows:
            r = 0
    return r


# =====================================================================================================================
# composite worst-case tick (planned cost multipliers stacked; see the module docstring)
# =====================================================================================================================

MAX_NEWTON_PLAN = 8  # docs/architecture.md "CPU kernel" step 4; docs/equations.md section 3
BISECTION_DEPTH_PLAN = 3  # docs/architecture.md "CPU kernel" step 4
KERB_SUBSTEPS_PLAN = 2  # docs/architecture.md "CPU kernel": up to two substeps in kerb zones
NHOLE = 7  # F2 designated plank holes: three 80 mm and four 50 mm (vehicle-03; docs/equations.md section 0)
NK = 7  # kinematic state [s, v, a, j, b_ax, b_ay, b_nz] (docs/equations.md section 1)
NMEAS_DENSE = 11  # assumed dense T2 channel set: 4 damper pots, 4 pushrod loads, 3 laser gaps (spike assumption)
NRF = 4  # road shaping filter sections, one per wheel (docs/equations.md section 2)
N_AS_CHANNELS = 4  # margin decomposition channels: pitch shift, roll shift, Reynolds shift, heave/attitude term

# Composite parameter vector.
CP_KC = 0  # contact stiffness
CP_EPSC = 1  # contact smoothing width
CP_TPL = 2  # plank thickness
CP_DDB = 3  # contact dead band
CP_KA = 4  # wear coefficient k_A
CP_HM = 5  # plank hardness H_m
CP_HX = 6  # 6..12 hole x (m, ISO 8855, from the CG)
CP_HY = 13  # 13..19 hole y
CP_HAREA = 20  # 20..26 hole area
CP_HRH0 = 27  # 27..33 static ride height at the hole (reference plane)
CP_TAUJ = 34
CP_QJ = 35
CP_TAUB = 36
CP_QB = 37
CP_RKV = 38
CP_RKAX = 39
CP_RKNZ = 40
CP_RF = 41  # 41..45 biquad b0, b1, b2, a1, a2
CP_DS = 46  # iota_b table grid spacing (m)
CP_EVON = 47
CP_EVOFF = 48
CP_EVMIN = 49  # minimum event duration (ticks)
CP_SIGLOC = 50
CP_SIGT = 51
CP_RMD = 52  # 52..62 dense measurement noise variances
CP_FDSTEP = 63  # finite-difference step of the margin decomposition
N_CPAR = 64

# Composite state vector.
CS_K = 0  # 0..6 kinematic mean
CS_RF = 7  # 7..14 road filter states (two per section)
CS_RFOUT = 15  # 15..18 filtered road inputs
CS_WEAR = 19  # 19..25 wear depth per hole
CS_EVON = 26  # 26..28 event active per region
CS_EVDUR = 29  # 29..31 event duration (ticks)
CS_EVSEV = 32  # 32..34 event severity integral
CS_EVCNT = 35  # 35..37 closed events per region
CS_EVSIGS = 38  # 38..40 localization sigma
CS_IOTA = 41  # 41..43 iota_b per region
CS_MARGIN = 44  # 44..46 stall margin per region
CS_AS = 47  # 47..58 Aumann-Shapley contributions (3 regions x 4 channels)
CS_HF = 59  # 59..65 merged hole forces
N_CST = 66

# Composite vector work rows (length NX each).
CV_XT = 0
CV_XMT = 1
CV_DXT = 2
CV_GT = 3
CV_RT = 4
CV_HF = 5  # hole forces of the latest contact evaluation (first NHOLE entries)
CV_HF1 = 6
CV_HF2 = 7
CV_KH = 8
CV_KU = 9
CV_KK = 10
CV_X0 = 11
CV_DXG = 12
N_CVEC = 13

# Kinematic matrices (NK x NK).
KM_P = 0
KM_PHI = 1
KM_TMP = 2
N_KMAT = 3

# Composite counters.
CC_HIST = 0  # 0..8: Newton corrections per Gonzalez substep
CC_NONCONV = 9
CC_LUFAIL = 10
CC_TRIALS = 11  # bisection trial residual evaluations
CC_SHRINK = 12  # corrections applied with a halved step
CC_SUBSTEPS = 13
CC_CONTACT = 14  # hole evaluations after the merge with contact force > 1 N
CC_EVENTS = 15
CC_CHOLFAIL = 16
CC_MECH = 17
CC_TICKS = 18
N_CCNT = 24

GL_NODES = np.array([0.06943184420297371, 0.33000947820757187, 0.6699905217924281, 0.9305681557970262])
GL_WEIGHTS = np.array([0.17392742256872679, 0.3260725774312732, 0.3260725774312732, 0.17392742256872679])


@njit(cache=True, nogil=True, fastmath=False)
def hole_clearance(x: np.ndarray, i: int, cpar: np.ndarray) -> float:
    """Plank clearance c_pl = RH(x_h, y_h) - t_pl at hole i (docs/equations.md section 0)."""
    return cpar[CP_HRH0 + i] + x[IZ] - cpar[CP_HX + i] * x[ITH] + cpar[CP_HY + i] * x[IPH] - cpar[CP_TPL]


@njit(cache=True, nogil=True, fastmath=False)
def contact_terms(xm: np.ndarray, cpar: np.ndarray, vec: np.ndarray, mat: np.ndarray, forces: np.ndarray) -> None:
    """Smooth one-sided plank contact per hole at the midpoint: adds to grad H and K; F_c,i into ``forces``.

    V_c = k_c R(-c_pl - d_db) with R' = r (smooth ramp), so dV/dq = -F_c dc/dq with dc/dq = (1, -x_h, y_h) on
    (z, theta, phi) and d2V/dq2 = k_c r' dc dc^T.
    """
    grad = vec[V_GM]
    kmat = mat[M_K]
    for i in range(NHOLE):
        hx = cpar[CP_HX + i]
        hy = cpar[CP_HY + i]
        r, dr = smooth_ramp(-hole_clearance(xm, i, cpar) - cpar[CP_DDB], cpar[CP_EPSC])
        force = cpar[CP_KC] * r
        forces[i] = force
        dc = (1.0, -hx, hy)
        for a in range(3):
            grad[a] -= force * dc[a]
        stiff = cpar[CP_KC] * dr
        for a in range(3):
            for b in range(3):
                kmat[a, b] += stiff * dc[a] * dc[b]


@njit(cache=True, nogil=True, fastmath=False)
def contact_energy_difference(x: np.ndarray, xn: np.ndarray, cpar: np.ndarray) -> float:
    """V_c(xn) - V_c(x) summed over the holes (closed-form potential)."""
    dh = 0.0
    for i in range(NHOLE):
        u1 = -hole_clearance(xn, i, cpar) - cpar[CP_DDB]
        u0 = -hole_clearance(x, i, cpar) - cpar[CP_DDB]
        dh += ramp_potential(u1, cpar[CP_EPSC], cpar[CP_KC], 0.0) - ramp_potential(u0, cpar[CP_EPSC], cpar[CP_KC], 0.0)
    return dh


@njit(cache=True, nogil=True, fastmath=False)
def residual_composite(  # noqa: PLR0917 (numba kernel: positional preallocated buffers)
    x: np.ndarray,
    xn: np.ndarray,
    xm: np.ndarray,
    ddx: np.ndarray,
    g: np.ndarray,
    res: np.ndarray,
    row: np.ndarray,
    road_sign: float,
    attach: np.ndarray,
    par: np.ndarray,
    cpar: np.ndarray,
    geo: np.ndarray,
    vec: np.ndarray,
    mat: np.ndarray,
    forces: np.ndarray,
    dt: float,
) -> float:
    """Discrete-gradient residual (with contact) at the candidate ``xn``; linearization left in ``mat``; max scaled."""
    for i in range(NX):
        xm[i] = 0.5 * (x[i] + xn[i])
        ddx[i] = xn[i] - x[i]
    gradient_and_linearization(xm, row, road_sign, attach, par, geo, vec, mat)
    contact_terms(xm, cpar, vec, mat, forces)
    gm = vec[V_GM]
    fx = vec[V_FX]
    wnorm = 0.0
    gdot = 0.0
    for i in range(NX):
        sc = par[P_XS + i]
        wnorm += ddx[i] * ddx[i] / (sc * sc)
        gdot += gm[i] * ddx[i]
    coef = 0.0
    if wnorm > 1e-30:
        dh = energy_difference(x, xn, row, road_sign, par, geo, vec) + contact_energy_difference(x, xn, cpar)
        coef = (dh - gdot) / wnorm
    for i in range(NX):
        sc = par[P_XS + i]
        g[i] = gm[i] + coef * ddx[i] / (sc * sc)
    rmat = mat[M_R]
    for i in range(NQ):
        res[i] = ddx[i] - dt * g[IP + i]
        rg = 0.0
        for j in range(NQ):
            rg += rmat[i, j] * g[IP + j]
        res[IP + i] = ddx[IP + i] - dt * (-g[i] - rg + fx[i])
    worst = 0.0
    for i in range(NX):
        worst = max(worst, abs(res[i]) / par[P_XS + i])
    return worst


@njit(cache=True, nogil=True, fastmath=False)
def gonzalez_step_composite(  # noqa: PLR0917 (numba kernel: positional preallocated buffers)
    x: np.ndarray,
    dx_guess: np.ndarray,
    row: np.ndarray,
    road_sign: float,
    attach: np.ndarray,
    par: np.ndarray,
    cpar: np.ndarray,
    geo: np.ndarray,
    vec: np.ndarray,
    mat: np.ndarray,
    piv: np.ndarray,
    cvec: np.ndarray,
    ccnt: np.ndarray,
    dt: float,
    n_fixed: int,
    max_newton: int,
    bisect_depth: int,
    force_bisect: bool,
) -> int:
    """Discrete-gradient step of length ``dt`` with contact, Newton and a step-halving fallback.

    ``n_fixed > 0`` forces exactly that many corrections; otherwise Newton stops on the scaled tolerance (at most
    ``max_newton`` corrections). After each correction the fallback evaluates the residual at step fractions 1, 1/2,
    ... 1/2^depth and applies the first fraction that lowers the scaled residual (the smallest when none does); with
    ``force_bisect`` every fraction is evaluated even when the full step already lowers it (worst-case cost). The final
    state is in vec[V_XN], the LU of the Jacobian at that state in mat[M_A] and its hole forces in cvec[CV_HF].
    """
    half = 0.5 * dt
    xn = vec[V_XN]
    res = vec[V_F]
    corr = vec[V_D]
    amat = mat[M_A]
    forces = cvec[CV_HF]
    xt = cvec[CV_XT]
    for i in range(NX):
        xn[i] = x[i] + dx_guess[i]
    corrections = 0
    converged = False
    for it in range(max_newton + 1):
        worst = residual_composite(
            x, xn, vec[V_XM], vec[V_DX], vec[V_G], res, row, road_sign, attach, par, cpar, geo, vec, mat, forces, dt
        )
        kmat = mat[M_K]
        fq = mat[M_FQ]
        rtan = mat[M_RT]
        for i in range(NX):
            for j in range(NX):
                amat[i, j] = 0.0
            amat[i, i] = 1.0
        for i in range(NQ):
            minv = 1.0 / mass_of(i, par)
            amat[i, IP + i] = -half * minv
            for j in range(NQ):
                amat[IP + i, j] = half * (kmat[i, j] - fq[i, j])
                amat[IP + i, IP + j] += half * rtan[i, j] / mass_of(j, par)
        if not lu_factor(amat, piv, NX):
            ccnt[CC_LUFAIL] += 1
            break
        if n_fixed > 0:
            if corrections >= n_fixed:
                break
        elif worst <= par[P_TOL]:
            converged = True
            break
        if it == max_newton:
            break
        for i in range(NX):
            corr[i] = -res[i]
        lu_solve(amat, piv, corr, NX)
        step = 1.0
        if bisect_depth > 0:
            accepted = -1.0
            alpha = 1.0
            smallest = 1.0
            for _ in range(bisect_depth + 1):
                for i in range(NX):
                    xt[i] = xn[i] + alpha * corr[i]
                trial = residual_composite(
                    x, xt, cvec[CV_XMT], cvec[CV_DXT], cvec[CV_GT], cvec[CV_RT], row, road_sign, attach, par, cpar,
                    geo, vec, mat, forces, dt,
                )  # fmt: skip
                ccnt[CC_TRIALS] += 1
                smallest = alpha
                if accepted < 0.0 and trial < worst:
                    accepted = alpha
                    if not force_bisect:
                        break
                alpha *= 0.5
            step = accepted if accepted > 0.0 else smallest
            if step < 1.0:
                ccnt[CC_SHRINK] += 1
        for i in range(NX):
            xn[i] += step * corr[i]
        corrections += 1
    if not converged and n_fixed == 0:
        ccnt[CC_NONCONV] += 1
    ccnt[CC_HIST + corrections] += 1
    return corrections


@njit(cache=True, nogil=True, fastmath=False)
def mode_scalar_update(  # noqa: PLR0917 (numba kernel: positional preallocated buffers)
    h: np.ndarray,
    ypred: float,
    y: float,
    r_var: float,
    st: np.ndarray,
    p: np.ndarray,
    off: np.ndarray,
    par: np.ndarray,
    u: np.ndarray,
    gain: np.ndarray,
) -> float:
    """One scalar Joseph update with per-region innovation differences, LLR, CUSUM and mode update; returns NIS."""
    s = joseph_scalar(p, h, r_var, u, gain, NX)
    innov = y - ypred
    for i in range(NX):
        st[S_X + i] += gain[i] * innov
    for r in range(NREG):
        mu = st[S_MU + r]
        dproj = 0.0
        for i in range(NX):
            dproj += h[i] * off[r, i]
        nu_a = innov + mu * dproj
        nu_s = innov - (1.0 - mu) * dproj
        ell = (nu_a * nu_a - nu_s * nu_s) / (2.0 * s)
        for i in range(NX):
            off[r, i] -= gain[i] * dproj
        st[S_LLR + r] += ell
        st[S_CUS + r] = max(0.0, st[S_CUS + r] + ell - par[P_CUSUM])
        mu_new = sigmoid(math.log(mu / (1.0 - mu)) + ell)
        mu_new = min(max(mu_new, par[P_MUMIN]), 1.0 - par[P_MUMIN])
        shift = mu_new - mu
        for i in range(NX):
            st[S_X + i] += shift * off[r, i]
        st[S_MU + r] = mu_new
    st[S_LOGLIK] += -0.5 * (innov * innov / s + math.log(TWO_PI * s))
    return innov * innov / s


@njit(cache=True, nogil=True, fastmath=False)
def mech_update_composite(  # noqa: PLR0917 (numba kernel: positional preallocated buffers)
    row: np.ndarray,
    yx_row: np.ndarray,
    road_sign: float,
    st: np.ndarray,
    p: np.ndarray,
    off: np.ndarray,
    par: np.ndarray,
    cpar: np.ndarray,
    geo: np.ndarray,
    vec: np.ndarray,
    mat: np.ndarray,
    piv: np.ndarray,
    cvec: np.ndarray,
    ccnt: np.ndarray,
    n_sub: int,
    n_fixed: int,
    max_newton: int,
    bisect_depth: int,
    force_bisect: bool,
    n_meas: int,
    forces_out: np.ndarray,
) -> float:
    """Mechanical copy: ``n_sub`` substeps (step, Phi, offsets, covariance), ``n_meas`` scalar updates, Cholesky."""
    dt = par[P_DT]
    h_sub = dt / n_sub
    tick_start = vec[V_H]
    attach = vec[V_U]
    x0 = cvec[CV_X0]
    dxg = cvec[CV_DXG]
    for i in range(NX):
        tick_start[i] = st[S_X + i]
    for r in range(NREG):
        attach[r] = st[S_XATT + r]
    amat = mat[M_A]
    phi = mat[M_PHI]
    tmp = mat[M_TMP]
    col = vec[V_TMP]
    tmpv = vec[V_D]
    for _ in range(n_sub):
        for i in range(NX):
            x0[i] = st[S_X + i]
            dxg[i] = st[S_DXP + i] / n_sub
        gonzalez_step_composite(
            x0, dxg, row, road_sign, attach, par, cpar, geo, vec, mat, piv, cvec, ccnt, h_sub, n_fixed, max_newton,
            bisect_depth, force_bisect,
        )  # fmt: skip
        ccnt[CC_SUBSTEPS] += 1
        xn = vec[V_XN]
        reg = vec[V_REG]
        for i in range(NX):
            st[S_X + i] = xn[i]
        for r in range(NREG):
            st[S_DF + r] = reg[6 + r]
            st[S_FR + r] = reg[3 + r]
        for i in range(NHOLE):
            forces_out[i] = cvec[CV_HF, i]
        for j in range(NX):
            for i in range(NX):
                col[i] = 0.0
            col[j] = 1.0
            lu_solve(amat, piv, col, NX)
            for i in range(NX):
                phi[i, j] = 2.0 * col[i]
            phi[j, j] -= 1.0
        for r in range(NREG):
            for i in range(NX):
                acc = 0.0
                for j in range(NX):
                    acc += phi[i, j] * off[r, j]
                tmpv[i] = acc
            for i in range(NX):
                off[r, i] = tmpv[i]
            for a in range(NQ):
                off[r, IP + a] += h_sub * st[S_DF + r] * geo[G_REGION + r, a]
        for i in range(NX):
            for j in range(NX):
                acc = 0.0
                for k in range(NX):
                    acc += phi[i, k] * p[k, j]
                tmp[i, j] = acc
        for i in range(NX):
            for j in range(i, NX):
                acc = 0.0
                for k in range(NX):
                    acc += tmp[i, k] * phi[j, k]
                if i == j:
                    acc += par[P_QD + i] / n_sub
                p[i, j] = acc
                p[j, i] = acc
    for i in range(NX):
        st[S_DXP + i] = st[S_X + i] - tick_start[i]
    h = vec[V_H]
    u = vec[V_U]
    gain = vec[V_K]
    corn = vec[V_CORN]
    st[S_LOGLIK] = 0.0
    nis = 0.0
    for m in range(n_meas):
        for i in range(NX):
            h[i] = 0.0
        corner_deflections(st, par, geo, corn, 0)
        if m < NCORNER:
            for a in range(NQ):
                h[a] = geo[G_CORNER + m, a]
            ypred = corn[m]
        elif m < 2 * NCORNER:
            c = m - NCORNER
            force, stiff = spring_force(corn[c], c, par)
            for a in range(NQ):
                h[a] = stiff * geo[G_CORNER + c, a]
            ypred = force
        else:
            r = m - 2 * NCORNER
            ypred = par[P_H0R + r]
            for a in range(NQ):
                h[a] = geo[G_REGION + r, a]
                ypred += geo[G_REGION + r, a] * st[S_X + a]
        nis += mode_scalar_update(h, ypred, yx_row[m], cpar[CP_RMD + m], st, p, off, par, u, gain)
    st[S_NIS] = nis
    if not cholesky_ok(p, mat[M_L], NX):
        ccnt[CC_CHOLFAIL] += 1
        trace = 0.0
        for i in range(NX):
            trace += p[i, i]
        for i in range(NX):
            p[i, i] += par[P_JIT] * trace / NX
    ccnt[CC_MECH] += 1
    return st[S_LOGLIK]


@njit(cache=True, nogil=True, fastmath=False)
def kinematic_step(  # noqa: PLR0917 (numba kernel: positional preallocated buffers)
    row: np.ndarray, cst: np.ndarray, kmat: np.ndarray, cvec: np.ndarray, cpar: np.ndarray, dt: float
) -> None:
    """Placeholder at the planned size: OU-jerk and OU-bias transition, dense 7x7 covariance, 3 scalar updates.

    Phi is the exact transition of the jerk/bias chain; Q is a rank-one jerk injection plus bias diagonals (a cost
    placeholder for the exact Van Loan Q of docs/equations.md section 1).
    """
    phi = kmat[KM_PHI]
    p = kmat[KM_P]
    tmp = kmat[KM_TMP]
    tau = cpar[CP_TAUJ]
    e = math.exp(-dt / tau)
    eb = math.exp(-dt / cpar[CP_TAUB])
    for i in range(NK):
        for j in range(NK):
            phi[i, j] = 0.0
        phi[i, i] = 1.0
    phi[0, 1] = dt
    phi[0, 2] = 0.5 * dt * dt
    phi[0, 3] = tau * (0.5 * dt * dt - tau * dt + tau * tau * (1.0 - e))
    phi[1, 2] = dt
    phi[1, 3] = tau * (dt - tau * (1.0 - e))
    phi[2, 3] = tau * (1.0 - e)
    phi[3, 3] = e
    for i in range(4, NK):
        phi[i, i] = eb
    xk = cvec[CV_KU]
    for i in range(NK):
        acc = 0.0
        for j in range(NK):
            acc += phi[i, j] * cst[CS_K + j]
        xk[i] = acc
    for i in range(NK):
        cst[CS_K + i] = xk[i]
    for i in range(NK):
        for j in range(NK):
            acc = 0.0
            for k in range(NK):
                acc += phi[i, k] * p[k, j]
            tmp[i, j] = acc
    qj = cpar[CP_QJ] * (1.0 - e * e)
    qb = cpar[CP_QB] * (1.0 - eb * eb)
    for i in range(NK):
        for j in range(i, NK):
            acc = 0.0
            for k in range(NK):
                acc += tmp[i, k] * phi[j, k]
            acc += qj * phi[i, 3] * phi[j, 3]
            if i == j and i >= 4:
                acc += qb
            p[i, j] = acc
            p[j, i] = acc
    h = cvec[CV_KH]
    u = cvec[CV_KU]
    gain = cvec[CV_KK]
    for m in range(3):
        for i in range(NX):
            h[i] = 0.0
        if m == 0:
            h[1] = 1.0
            y = row[I_V]
            r_var = cpar[CP_RKV]
        elif m == 1:
            h[2] = 1.0
            h[4] = 1.0
            y = row[I_AX]
            r_var = cpar[CP_RKAX]
        else:
            h[6] = 1.0
            y = 0.0
            r_var = cpar[CP_RKNZ]
        ypred = 0.0
        for i in range(NK):
            ypred += h[i] * cst[CS_K + i]
        joseph_scalar(p, h, r_var, u, gain, NK)
        innov = y - ypred
        for i in range(NK):
            cst[CS_K + i] += gain[i] * innov


@njit(cache=True, nogil=True, fastmath=False)
def road_filters(row: np.ndarray, cst: np.ndarray, cpar: np.ndarray) -> None:
    """Placeholder: one transposed direct-form-II biquad per wheel on the road input."""
    b0 = cpar[CP_RF]
    b1 = cpar[CP_RF + 1]
    b2 = cpar[CP_RF + 2]
    a1 = cpar[CP_RF + 3]
    a2 = cpar[CP_RF + 4]
    for i in range(NRF):
        x_in = row[I_ZR + i]
        s1 = cst[CS_RF + 2 * i]
        s2 = cst[CS_RF + 2 * i + 1]
        y = b0 * x_in + s1
        cst[CS_RF + 2 * i] = b1 * x_in - a1 * y + s2
        cst[CS_RF + 2 * i + 1] = b2 * x_in - a2 * y
        cst[CS_RFOUT + i] = y


@njit(cache=True, nogil=True, fastmath=False)
def iota_lookup(cst: np.ndarray, table: np.ndarray, cpar: np.ndarray) -> None:
    """Placeholder: iota_b per region by linear interpolation on a lap-periodic s-grid table."""
    n_grid = table.shape[1]
    ds = cpar[CP_DS]
    lap = n_grid * ds
    s = cst[CS_K] - lap * math.floor(cst[CS_K] / lap)
    position = s / ds
    idx = int(position)
    frac = position - idx
    idx = idx % n_grid
    nxt = (idx + 1) % n_grid
    for r in range(NREG):
        cst[CS_IOTA + r] = (1.0 - frac) * table[r, idx] + frac * table[r, nxt]


@njit(cache=True, nogil=True, fastmath=False)
def events_update(  # noqa: PLR0917 (numba kernel: positional preallocated buffers)
    row: np.ndarray, st: np.ndarray, cst: np.ndarray, par: np.ndarray, cpar: np.ndarray, ccnt: np.ndarray
) -> None:
    """Placeholder: onset P(S) >= on, offset below off after a minimum duration; severity and localization sigma."""
    dt = par[P_DT]
    speed = row[I_V]
    for r in range(NREG):
        mu = st[S_MU + r]
        if cst[CS_EVON + r] == 0.0:
            if mu >= cpar[CP_EVON]:
                cst[CS_EVON + r] = 1.0
                cst[CS_EVDUR + r] = 0.0
                cst[CS_EVSEV + r] = 0.0
        else:
            cst[CS_EVDUR + r] += 1.0
            cst[CS_EVSEV + r] += mu * st[S_DF + r] * dt
            if mu < cpar[CP_EVOFF] and cst[CS_EVDUR + r] >= cpar[CP_EVMIN]:
                cst[CS_EVON + r] = 0.0
                cst[CS_EVCNT + r] += 1.0
                ccnt[CC_EVENTS] += 1
        sig_loc = cpar[CP_SIGLOC]
        sig_t = cpar[CP_SIGT]
        cst[CS_EVSIGS + r] = math.sqrt(sig_loc * sig_loc + speed * speed * sig_t * sig_t)


@njit(cache=True, nogil=True, fastmath=False)
def tick_switch_probability(v0: float, v1: float, v2: float, v3: float, r: int, par: np.ndarray) -> float:  # noqa: PLR0917
    """A->S switching probability of one tick at the mean stall coordinate for the given channel shifts."""
    zeta_s = -par[P_HS + r] + v0 + v1 + v2
    mean = -par[P_H0R + r] + v3
    lam = par[P_LSW] * sigmoid((mean - zeta_s) / par[P_WS])
    return -math.expm1(-lam * par[P_DT])


@njit(cache=True, nogil=True, fastmath=False)
def margin_decomposition(  # noqa: PLR0917 (numba kernel: positional preallocated buffers)
    row: np.ndarray, st: np.ndarray, cst: np.ndarray, par: np.ndarray, cpar: np.ndarray, geo: np.ndarray
) -> None:
    """Placeholder: stall margin per region and a 4-node Gauss-Legendre Aumann-Shapley split over 4 channels."""
    speed = max(row[I_V], 1.0)
    d = cpar[CP_FDSTEP]
    for r in range(NREG):
        c0 = par[P_BTH] * st[S_X + ITH]
        c1 = -par[P_BPH] * abs(st[S_X + IPH])
        c2 = par[P_BRE] * math.log(speed / par[P_V0])
        c3 = 0.0
        for a in range(NQ):
            c3 -= geo[G_REGION + r, a] * st[S_X + a]
        cst[CS_MARGIN + r] = (-par[P_HS + r] + c0 + c1 + c2) - (-par[P_H0R + r] + c3)
        channels = (c0, c1, c2, c3)
        for ch in range(N_AS_CHANNELS):
            acc = 0.0
            for q in range(4):
                t = GL_NODES[q]
                v0 = t * c0
                v1 = t * c1
                v2 = t * c2
                v3 = t * c3
                if ch == 0:
                    diff = tick_switch_probability(v0 + d, v1, v2, v3, r, par) - tick_switch_probability(
                        v0 - d, v1, v2, v3, r, par
                    )
                elif ch == 1:
                    diff = tick_switch_probability(v0, v1 + d, v2, v3, r, par) - tick_switch_probability(
                        v0, v1 - d, v2, v3, r, par
                    )
                elif ch == 2:
                    diff = tick_switch_probability(v0, v1, v2 + d, v3, r, par) - tick_switch_probability(
                        v0, v1, v2 - d, v3, r, par
                    )
                else:
                    diff = tick_switch_probability(v0, v1, v2, v3 + d, r, par) - tick_switch_probability(
                        v0, v1, v2, v3 - d, r, par
                    )
                acc += GL_WEIGHTS[q] * diff / (2.0 * d)
            cst[CS_AS + N_AS_CHANNELS * r + ch] = channels[ch] * acc


@njit(cache=True, nogil=True, fastmath=False)
def tick_composite(  # noqa: PLR0917 (numba kernel: positional preallocated buffers)
    row: np.ndarray,
    yx_row: np.ndarray,
    st: np.ndarray,
    p: np.ndarray,
    off: np.ndarray,
    st2: np.ndarray,
    p2: np.ndarray,
    off2: np.ndarray,
    par: np.ndarray,
    geo: np.ndarray,
    vec: np.ndarray,
    mat: np.ndarray,
    piv: np.ndarray,
    emit: np.ndarray,
    cpar: np.ndarray,
    cst: np.ndarray,
    cvec: np.ndarray,
    kmat: np.ndarray,
    table: np.ndarray,
    ccnt: np.ndarray,
    n_sub: int,
    n_fixed: int,
    max_newton: int,
    bisect_depth: int,
    force_bisect: bool,
    n_meas: int,
) -> None:
    """Composite worst-case tick: kinematics, road filters, modes, two copies, merge, wear, lookups, events."""
    dt = par[P_DT]
    kinematic_step(row, cst, kmat, cvec, cpar, dt)
    road_filters(row, cst, cpar)
    predict_modes(row, st, p, off, par, geo, vec)
    for i in range(N_ST):
        st2[i] = st[i]
    for i in range(NX):
        for j in range(NX):
            p2[i, j] = p[i, j]
    for r in range(NREG):
        for i in range(NX):
            off2[r, i] = off[r, i]
    prior = min(max(row[I_PK], 1e-6), 1.0 - 1e-6)
    ll1 = mech_update_composite(
        row, yx_row, 0.0, st, p, off, par, cpar, geo, vec, mat, piv, cvec, ccnt, n_sub, n_fixed, max_newton,
        bisect_depth, force_bisect, n_meas, cvec[CV_HF1],
    )  # fmt: skip
    ll2 = mech_update_composite(
        row, yx_row, 1.0, st2, p2, off2, par, cpar, geo, vec, mat, piv, cvec, ccnt, n_sub, n_fixed, max_newton,
        bisect_depth, force_bisect, n_meas, cvec[CV_HF2],
    )  # fmt: skip
    a1 = math.log(1.0 - prior) + ll1
    a2 = math.log(prior) + ll2
    top = max(a1, a2)
    w2 = math.exp(a2 - top) / (math.exp(a1 - top) + math.exp(a2 - top))
    w1 = 1.0 - w2
    d = vec[V_TMP]
    for i in range(NX):
        xm = w1 * st[S_X + i] + w2 * st2[S_X + i]
        d[i] = st[S_X + i] - xm
        vec[V_D, i] = st2[S_X + i] - xm
        st[S_X + i] = xm
    for i in range(NX):
        for j in range(i, NX):
            val = w1 * (p[i, j] + d[i] * d[j]) + w2 * (p2[i, j] + vec[V_D, i] * vec[V_D, j])
            p[i, j] = val
            p[j, i] = val
    for r in range(NREG):
        st[S_MU + r] = w1 * st[S_MU + r] + w2 * st2[S_MU + r]
        for i in range(NX):
            off[r, i] = w1 * off[r, i] + w2 * off2[r, i]
    for i in range(NX):
        st[S_DXP + i] = w1 * st[S_DXP + i] + w2 * st2[S_DXP + i]
    st[S_W] = w2
    speed = row[I_V]
    for i in range(NHOLE):
        force = w1 * cvec[CV_HF1, i] + w2 * cvec[CV_HF2, i]
        cst[CS_HF + i] = force
        cst[CS_WEAR + i] += cpar[CP_KA] * force * speed / (cpar[CP_HM] * cpar[CP_HAREA + i]) * dt
        if force > 1.0:
            ccnt[CC_CONTACT] += 1
    iota_lookup(cst, table, cpar)
    events_update(row, st, cst, par, cpar, ccnt)
    margin_decomposition(row, st, cst, par, cpar, geo)
    emit_outputs(st, p, par, geo, vec, emit)
    ccnt[CC_TICKS] += 1


@njit(cache=True, nogil=True, fastmath=False)
def run_timed_composite(  # noqa: PLR0917 (numba kernel: positional preallocated buffers)
    rows: np.ndarray,
    yx: np.ndarray,
    row0: int,
    n_ticks: int,
    st: np.ndarray,
    p: np.ndarray,
    off: np.ndarray,
    st2: np.ndarray,
    p2: np.ndarray,
    off2: np.ndarray,
    par: np.ndarray,
    geo: np.ndarray,
    vec: np.ndarray,
    mat: np.ndarray,
    piv: np.ndarray,
    emit: np.ndarray,
    cpar: np.ndarray,
    cst: np.ndarray,
    cvec: np.ndarray,
    kmat: np.ndarray,
    table: np.ndarray,
    ccnt: np.ndarray,
    n_sub: int,
    n_fixed: int,
    max_newton: int,
    bisect_depth: int,
    force_bisect: bool,
    n_meas: int,
    durations: np.ndarray,
    dur0: int,
) -> int:
    """Run ``n_ticks`` composite ticks from input row ``row0`` (wrapping) with per-tick TSC durations."""
    n_rows = rows.shape[0]
    r = row0
    for k in range(n_ticks):
        t0 = tick_timer()
        tick_composite(
            rows[r], yx[r], st, p, off, st2, p2, off2, par, geo, vec, mat, piv, emit, cpar, cst, cvec, kmat, table,
            ccnt, n_sub, n_fixed, max_newton, bisect_depth, force_bisect, n_meas,
        )  # fmt: skip
        t1 = tick_timer()
        durations[dur0 + k] = t1 - t0
        r += 1
        if r == n_rows:
            r = 0
    return r
