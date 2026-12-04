# AD-TFS equations (math core)

Source: final design panel revision 2. Symbols in SI units unless stated.

## 0. Conventions
- **Frame:** ISO 8855. Pitch θ>0 is nose-down; roll φ>0 lifts the left side. FIA coordinates are converted per ADR 12. SI units internally, mm in reports.
- **Datum:** reference plane. In F2/F3 this is the bottom of the sprung part, excluding the plank.
- **Ride height:** RH(x,y,t) = RH⁰(x,y) + z_b − xθ + yφ − z_r.
- **Plank clearance:** c_pl = RH(x_pl, y_pl) − t_pl(w).
  - t_pl = 5 mm new / 4 mm minimum in F2/F3; 10 / 9 mm in F1.
  - F2 designated holes (XF, Y): 80 mm holes at (1080, ±90) and (2580, 0); 50 mm holes at (630, 0), (1830, ±100), (2310, 0).
- **Scenario configs carry `datum: reference_plane | plank_bottom`.** In F2/F3 the two differ by 5 mm.
- **Symbols:** U or v = speed; q = ½ρU²; L_f = floor or diffuser reference length (prior 0.5–1.5 m).

## 1. Kinematics (L2)
- **State:** k = [s, v, a, j, b_ax, b_ay, b_nz]. Jerk is Ornstein–Uhlenbeck (OU). Φ and Q are exact (Van Loan) at native asynchronous timestamps.
- **Input-error states:** b_* are OU biases (correlation time 0.5–5 s) passed to the mechanical filter. At T0 this avoids treating time-correlated input error as white noise.
- **Measurements:**
  - Speed: σ_v² = (0.278/√12)² + (aσ_t)² + σ_m².
  - Position: σ_s² = σ_reg² + (vσ_t)², with σ_t ∈ [20, 50] ms and the car–position offset found by cross-correlation.
- **Bounds:**
  - Hard, physical only: v ≥ 0; |a_y| ≤ μ_max(g + F_z,max/m); a_x within tyre and brake limits.
  - Promotional envelopes (F3 ±2.6 g, −1.9 g) are soft priors and diagnostics.
- **Derived loads:** a_y = v²κ_h and n_z = g·cosγ + v²κ_v (delta method). Lap hierarchy: v_ℓ(s) = v̄(s) + δ_ℓ(s).
- **GPS-free localization:**
  - Odometry: ṡ = v_ws(1 + ε_R) with a rolling-radius bias state.
  - Resets at lap beacon or transponder crossings.
  - HMM map-matching of the observed (a_y/v², grade signature) against κ_h(s), κ_v(s).
  - Output σ_s(t).

## 2. Track excitation
- **Road input:** z_r = u_k·z_kerb + Σb_k + z_rough.
- **Kerbs (FIM baseline):**
  - Positive: 0→+25 mm sawtooth on 0.8 m blocks.
  - Negative: 0/−25 mm blocks.
  - Width 1 m, 12 m ramps. Height prior 25–100 mm; use u_k ~ Bernoulli(π_k(s)).
- **Bumps:** b = (A/2)(1 − cos 2π(s−s_k)/L_k).
- **Roughness (ISO 8608):** G_d(n₀) ~ logU(1, 32)·10⁻⁶ m³ and w ~ U(2, 3.2), realized with rational shaping filters. Tyre enveloping and wheelbase delay are included.
- **Bump hotspot seeding:** none for venues used as plausibility cases.

## 3. Vehicle (port-Hamiltonian)
- **Energy:** H = ½pᵀM(q)⁻¹p + ΣV_s + V_arb + ΣV_t + V_c.
- **Squeeze added mass (torsion analogy, Poisson problem on the underfloor):**
  - m_a = c_ma·ρ·β(L/w)·L·w³ / (4·h_eff), with β → 1/3 as L/w → ∞ and β(2.5) ≈ 0.249.
  - h_eff is the area-harmonic-mean tunnel gap. c_ma ∈ [0.5, 1.3] covers edge sealing and leakage.
  - Example (L=3 m, w=1.2 m, h_eff=10 mm): ≈39 kg. The longitudinal-escape form ρwL³/(12h) would give 324 kg and is rejected.
  - Prior Π_m = m_a/m_s ∈ [0.01, 0.1]; the resulting heave-frequency sensitivity is reported.
- **Suspension:** F_s = k_w·δ + ⟨δ − g_p⟩₊(k_p + k_p2⟨δ − g_p⟩₊) for packers and bump rubbers. The filter uses softplus with 0.2 mm width; the truth simulator uses hard contact plus Bouc–Wen.
- **Tyre:** F_t = k_t1⟨δ_t⟩₊ + k_t2⟨δ_t⟩₊², V_t = ½k_t1⟨δ_t⟩₊² + ⅓k_t2⟨δ_t⟩₊³, with δ_t = R₀ + c_g·v² + z_r − z_u.
- **Dampers:** monotone, asymmetric bump/rebound piecewise-linear curves with F_d(v)·v ≥ 0.
- **Plank contact:** F_c,i = k_c⟨−c_pl,i − δ_db⟩₊ at each designated hole region. Wear depth per hole: ẇ_i = k_A·F_c,i·v / (H_m·A_i). Legality: at least 4 mm at the hole periphery (interpretation of Art. 3.2.2e to be confirmed).
- **Ports:** aero station forces at the midpoint state; M_y = −m_s·a_x·(h_cg − h_pc); M_x = m_s·a_y·(h_cg − h_rc); road-normal load; road displacement.
- **Dynamics:** ẋ = (J − R)∇H + G·u, with R ⪰ 0.
- **Gonzalez discrete gradient:**
  - ∇̄H = ∇H(x̄) + [(H(x′) − H(x) − ∇H(x̄)ᵀΔx) / (ΔxᵀWΔx)]·WΔx.
  - Step: x′ − x = Δt(J − R̄)∇̄H + ΔtGū.
  - Exact identity: H(x′,t′) − H(x,t) = −Δt∇̄HᵀR̄∇̄H + Δt·ȳᵀū + ΔH_t + e_N, where ΔH_t is the explicit time-varying port.
  - Newton stops at scaled residual ≤ 1e−13, max 8 iterations, bisection fallback. |e_N| is logged. Energy terms are accumulated with Kahan summation.
- **Porpoising screens:**
  - **P1, smooth:** c_aero(ω) = −(∂D/∂h)τ₁/(1 + ω²τ₁²) and Λ = c_mech + c_aero(ω_n) < 0. This requires ∂D/∂h > 0. Divergence occurs when −∂D/∂h > k_mech.
  - **P2, relay-hysteresis pumped:** a full band traversal injects W = (D̄_A − D̄_S)(h_r − h_s) > 0 into heave, even when ∂D/∂h < 0 on both branches.
    - Describing-function limit cycle: A² ≈ W/(π·c_eff·ω), valid if A ≥ (h_r − h_s)/2 and the mean gap lies in the band.
    - It is stable because W is constant while dissipation grows as A².
    - The in-band intrinsic hazard shortens effective loop area (screen uses E[W]).

## 4. Aero (lumped closure per tunnel j ∈ {L, R})
**Incompressible default:**
- Continuity: Q(x) = Q_t − ∫(w·∂h/∂t − q_e)dx′, with u(x) = Q/A.
- Normalized terms: a = A_t/A_e, b = (Q_edge,d − Q_sq,d)/(A_eU).
- Throat speed: [1 + K_t − η_D(1 − a²)]û_t² + 2η_D·a·b·û_t + η_D·b² − (1 − C_pb) = 0 (positive root; no root means reversal, flagged).
- Pressures: upstream C_p = 1 − (1 + K)û²; diffuser C_p = C_p,t + η_D(û_t² − û²).
- **Branch ordering:** with b = 0, η_att ≥ η_sep and C_pb,att ≤ C_pb,sep imply C_p,A(x) ≤ C_p,S(x) pointwise, hence F_A ≥ F_S. Proof sketch: C_p = 1 − (1 − C_pb)·g with ∂g/∂η = D₀(r² − a²)/den² ≥ 0. For b ≠ 0 the clamp ⟨·⟩₊ may activate; activity is logged.

**Compressible variant (switchable, replaces Prandtl–Glauert):**
- Isentropic quasi-1D stations with stagnation-pressure loss ratios π_in(K_t) and π_D(η_D).
- Invariant: ṁ(x) = ρuA telescoping with squeeze and edge mass sources.
- Exit static pressure equals base pressure; throat Mach from a bracketed scalar Newton (≤ 6 iterations).
- Reduces to the incompressible quadratic as M∞ → 0 (unit test). Flag M_t > 0.7. Ablation B7 compares the two.

**Other components:**
- Front wing: C_zA·Φ(h/c), peak at h/c ∈ [0.08, 0.11].
- Rear wing: configurations per user manual (Art. 3.3.2), including DRS.
- Drag: C_xA₀ + k_iC_zA².

## 5. Hybrid floor state (r ∈ {L, R, F}; modes A, S)
- **Orientation:** ζ = AR = A_e/A_t − τ₂·(d/dt)AR, or ζ = −ĥ_t with ĥ_t the gap at a named station on a named datum. Stall when ζ > ζ_s, reattach when ζ < ζ_r = ζ_s − Δ.
- **Stall threshold:** ζ_s = ζ_s0 + β_θθ_rake − β_φ|φ| + β_Re·ln(Re/Re₀).
  - θ_rake, φ and ln(Re/Re₀) are measured from the reference attitude (static ride heights, zero roll, Re₀), so ζ_s = ζ_s0 there.
  - Soft priors: β_θ ~ N(μ>0, σ) with prior P(β_θ < 0) ≈ 0.1; β_φ ≥ 0.
  - Report posterior P(β_θ > 0).
- **Gap coordinate in height terms (ADR-0018):** the threshold is stored as a height h_s0 with an explicit datum and station, and ζ_s0 = −h_s0.
  - h_s = h_s0 − β_θθ_rake + β_φ|φ| − β_Re·ln(Re/Re₀). Stall when ĥ_t < h_s; reattach when ĥ_t > h_r = h_s + Δ.
  - β_θ > 0 lowers h_s (rake delays stall); β_φ ≥ 0 raises h_s (roll brings stall earlier).
- **Attached at the reference attitude by construction (ADR-0018):** h_s0 = RH_static(station) − m_h on the same datum, and ζ_s0 = AR_ref + m_AR for the area ratio, with margin priors m_h, m_AR supported on strictly positive values. Thresholds never carry free priors of their own.
- **Loop width:** Δ = 0 and Δ > 0 are nested model classes. Evidence by bridge sampling on DE-MCz output with prior π₀. Sensitivity: continuous shrinkage prior, reporting P(Δ > ε).
- **Hazards:** λ_AS = λ_sw·S((ζ − ζ_s)/w_s) + (λ₀ + ν⁺)·B and λ_SA = λ_sw·S((ζ_r − ζ)/w_s).
- **Intrinsic hazard:** λ₀ = c₀·κ_env·U/L_f.
  - c₀ ~ logU(1e−4, 0.1) per convective time. Bound: quasi-static tunnel sweeps held the upper branch across a band traversal of about 5–10 convective times.
  - κ_env ~ logU(1, 100) for track disturbance.
  - Identifiability of c₀, κ_env, Δ, ν⁺, τ is tabulated per tier (Fisher and Sobol).
- **Rice term, residual roughness only:** ν⁺ = (1/2π)(σ_ζ̇/σ_ζ)exp(−(ζ_s − ζ)²/2σ_ζ²), from lookup tables in v.
- **Lag:** X⁺ = X* + (X − X*)e^(−Δt/τ), with τ_att = c_att·L_f/U ≥ τ_sep = c_sep·L_f/U and c ∈ [1, 8] (transfer unvalidated).
- **Limits:** relay and GK-like models. Preisach bank H2 as ablation.
- **Unknown in-band history:** initialize on the low branch.

## 6. Estimation
- **Streaming shared-covariance IMM:**
  - Common N(x̄, P) for n = 14 (RM7) or 8 (RM4).
  - Per region, offset δx_r = E[x | m_r = S] − E[x | m_r = A], propagated by δx⁺ = Φδx + G·ΔF_r·Δt, and reset/mixed on transitions (Gauss–Hermite on ζ).
  - Conditional mean: x̄ + Σ_r(1[m_r = S] − μ_r)·δx_r.
  - Scalar innovations: ν_{m,i} = y_i − H_i(x̄ + offset_m).
  - Log-likelihood ratios accumulate across ticks. Joseph updates on the common P.
  - Monitor: windowed GLR/CUSUM on the load residual over 50–200 ms.
- **Offline:**
  - IMM-RTS over all 8 joint L×R×F modes with full covariances.
  - Factorized RBPF only if the factorization test passes (event records identical in schema).
  - Event-window RBPF-FFBSi with hard contact.
- **Calibration:** hierarchical; DE-MCz on GPU-batched likelihoods; bridge-sampling evidence.
- **SBC:** randomized PIT ranks (ties with point masses broken at random).
- **Information ratio:** ι_b = 1 − Var_post,b / Var_prior,b, tabulated offline.

## 7. Events, attribution, decisions
- **Events:** onset when P(S) ≥ 0.5, offset below 0.3, minimum duration 2τ_sep. Localization σ_s² = σ_loc² + v²σ_t². Severity I = ∫(F_A − F)dt. Per-hole wear depth.
- **Porpoising classes:**
  - P1: Λ < 0 on a non-decaying 3–8 Hz envelope.
  - P2: ∮F_aero·dh > dissipated energy per cycle on sampled mode paths, with repeated A↔S switching and a non-decaying envelope.
- **Switching noise:** integrated-hazard unit-exponential clocks E_i per region, abducted from the smoothed posterior and shared across all interventions.
- **Hysteresis cost** (Shapley over three mechanism replacements):
  - Memory: the S→A threshold ζ_r is replaced by ζ_s, keeping the A→S hazard including λ₀.
  - Lag: τ → 0.
  - Intrinsic: λ₀ → 0.
- **Shapley channels** (≤ 8, on the time-unrolled DAG; each is an intervention on an exogenous input or a named mechanism replacement):
  - q_ref in the vertical aero port, stall feedback intact;
  - do(a_x = ref) in the pitch port;
  - do(a_y = ref);
  - do(v²κ_v = ref);
  - do(u_k = 0);
  - do(b_k = 0);
  - do(z_rough = 0);
  - do(RH⁰ = nominal).
  - φ_c = Σ|S|!(|C| − |S| − 1)!/|C|!·[v(S∪c) − v(S)]. Efficiency is exact; values are Monte Carlo posterior expectations with MC standard error.
  - Two baselines: operating point and trigger. PN_c as a counterfactual with shared clocks.
- **Online:** Aumann–Shapley margin decomposition only (provisional).
- **Decisions:** J_DF = E[mean F_z], J_R = CVaR₀.₉(I). Constraints: P(min_i t_pl,i < 4 mm) ≤ ε and legal ranges. Outputs P(Pareto) and EVSI.

## 8. CFD kernel (background)
- LBM D2Q9/D3Q19, KBC or BGK+Smagorinsky, Ma_lat ≤ 0.1.
- Body frame with analytic ground and Bouzidi links, u_w = (U, −ż_g); far field (U, −ż); F_phys = F_LBM + ρV_b·z̈.
- Branch observables: circulation asymmetry Γ_L/Γ_R and C_L bimodality from hold tests.

## 9. Nondimensional groups
h/d, h/(dθ_d), AR, k = ωL/2U, t* = tU/L_f, S_q, Π_m, Re_L ~ 1e7, Re_h ~ 1e5, M_t, Π_K = (∂D/∂h)/k_heave, Π_W = W/(π·c·ω·Δh²), n_z/g, Π_q.

## 10. Invariant ledger
**Exact (round-off or logged solver tolerance):**
- X ∈ [0, 1]; μ on the simplex; P positive definite (Cholesky check, jitter on failure).
- F non-decreasing in X and F ≥ F_S; F_A ≥ F_S when b = 0 (clamp activity logged otherwise).
- Front/rear force partition by station integration.
- Station volumetric (incompressible) or ρuA (compressible) flux telescoping within the lumped network.
- F_t, F_c ≥ 0 and F_c = 0 at c_pl > 0; F_d·v ≥ 0; v ≥ 0.
- Discrete energy identity with ΔH_t and logged e_N.
- Shapley efficiency.

**Conditional:** non-increasing total pressure for monotone u(x) (property-tested).

**Closures, not laws:** base-pressure energy balance, η_D, K, edge and squeeze injection, added mass, thresholds, loss depth, tyre and road priors, content above Nyquist.