# AD-TFS design panel record



Three independent designs, three expert judges, synthesis, critic and revision.



# Design: FloorTwin-ROM: an energy-consistent hybrid reduced-order twin for transient floor stall (AD-TFS) [lens: physics-first]

## Pitch

FloorTwin-ROM links ~4 Hz public kinematics, or 100-1000 Hz team logs, to floor aerodynamics without any learned black box. The chain runs: multi-lap track digital twin, asynchronous kinematic smoother, a port-Hamiltonian 7-DOF vehicle solved with an energy-exact discrete-gradient integrator, a lumped Venturi-diffuser floor model, and a bistable, convectively relaxing flow-attachment state with a Markov stall hazard. Several properties hold by construction, to round-off: discrete mass conservation, total pressure that never increases along the floor, downforce that cannot rise during a stall, state bounds within [0,1], and exact energy accounting of the aerodynamic work done on the car. Only four small bounded closures are calibrated, from the team's own laptop CFD and digitized literature: diffuser efficiency, base pressure, stall thresholds and relaxation constants. Each stall event is then located along the lap, classified, and explained by exact contribution decompositions and counterfactual reruns. Those reruns name the setup change that would have prevented it. The streaming kernel is allocation-free numba float64 on one CPU core. Measured building blocks on this laptop suggest a full 1 kHz tick of about 10-50 µs. GPU batches in PyTorch handle ensembles, calibration and the setup optimizer.

## Architecture

# Architecture (physics-first lens)

## 0. Design stance
- **Structure comes from physics; data only calibrates bounded closures.** The time dynamics contain no neural network. The learned or calibrated parts are a few monotone, bounded closures in nondimensional variables. A tiny monotone MLP is allowed only if a decision gate shows the parametric forms fall short.
- **Observability-aware claims.** Every output carries its data level: **L-A** public 3.7 Hz, **L-B** simulator 25-60 Hz, **L-C** team logger 100-1000 Hz. Output content above the input Nyquist frequency is tagged `model-generated`.
- **F2-2024 and F3-2025 config packs are primary.** F1-2022 and F1-2023+ packs are used only as a methodology bench, with explicit transfer caveats.

## 1. Layered system
```mermaid
flowchart LR
  subgraph Ingest
    FF1[FastF1 raw car/pos] --> STORE[(Parquet store: int64 UTC ns, per-channel provenance)]
    OF1[OpenF1 REST] --> STORE
    MOTEC[MoTeC CSV team logs] --> STORE
    ACG[AssettoCorsaGym F317] --> STORE
    SYN[Synthetic twin + synthetic MoTeC] --> STORE
  end
  STORE --> TT[Track twin builder: registration, periodic splines, z(s), kappa_h, kappa_v, kerbs, ISO 8608 roughness, bumps]
  STORE --> KIN[Async CT Kalman/RTS/FFBS on s,v,a,j]
  TT --> LOAD[Load and excitation layer]
  KIN --> LOAD
  LOAD --> CORE
  subgraph CORE[Coupled ROM core, 1 kHz]
    VEH[pH 7-DOF vehicle + tyres + packers + plank contact] <--> AERO[Lumped Venturi floor x2 + front wing + body]
    AERO <--> HYS[Hybrid attachment states X_r and stall probabilities p_r]
  end
  CORE --> OBS[Team-data GPB1/IMM-EKF observer, L-C only]
  CORE --> EVT[Event engine: detect, localize, classify, attribute, counterfactual fix]
  EVT --> OUT[Streaming API, lap reports, dashboard, optimizer, report, video]
  CFD[Laptop CFD: XLB-Warp LBM, OpenFOAM URANS] --> CAL[Closure calibration and identifiability]
  LIT[Digitized literature curves] --> CAL
  CAL --> CORE
  CORE --> GPU[Torch batched twin: ensembles, Sobol, calibration, NSGA-II]
```

## 2. How the four mandate questions are resolved
**Q1: macro telemetry to high-frequency spatial ride heights, without sensors.**
1. Build the track twin once per venue and surface epoch. Fuse many public F1 laps into $x(s),y(s),z(s)$, which gives $\kappa_h,\kappa_v$ and grade. Add parametric kerb, bump and roughness layers as priors keyed to $s$.
2. Smooth the native, asynchronous speed and position samples with a continuous-time constant-jerk Kalman/RTS filter, and draw trajectory samples with FFBS.
3. Compute loads from $v$, $a_x$, $a_y=v^2\kappa_h$ and $a_n=v^2\kappa_v$, together with the coupled aero load.
4. Integrate the port-Hamiltonian 7-DOF vehicle with an energy-exact scheme. The spatial gap field is $h(x,y,t)=h_0(x,y)+z_b-x\theta+y\phi-z_{road}(x,y)$, evaluated at the throat, the exit, the plank holes and each corner.
5. Push uncertainty through priors × road realizations × kinematic posterior samples. On public data the result is a **distribution** of ride heights and a stall probability, never a pseudo-measurement. With team data (L-C), the same model runs inside an observer that fuses laser ride height, damper potentiometers, IMU and pushrod strain gauges.

**Q2: flow-separation memory.** Each region (left diffuser, right diffuser, front floor/strake) carries a hybrid state:
- a two-state continuous-time Markov mode (attached or stalled);
- separate thresholds $AR_r<AR_s$ in area-ratio space, corrected for rake and roll. These give quasi-static bistability, which is rate-independent;
- a continuous attachment fraction $X\in[0,1]$ that relaxes with convective time constants $\tau_{sep}<\tau_{att}\propto L/U$;
- a boundary-layer lag $\tau_2$ that delays both transitions and so widens the loop as frequency rises;
- a separation hazard inside the band equal to the Rice level-crossing rate of unresolved gap fluctuations. This encodes the Southampton finding that the upper branch is unstable while the stalled branch absorbs.

The scheme reduces to the classical two-threshold relay in the deterministic limit. The hysteresis width is a parameter that may be zero.

**Q3: conservation and bounds.** The guarantees are built into the parameterization (§6 of the math core). Exact to round-off: discrete mass conservation, non-increasing total pressure, $C_p<1$, downforce monotone in $X$, $X,p\in[0,1]$, dissipative dampers, discrete energy balance with the aero treated as a port, $v\ge0$ with $s=\int v$, one-sided tyre and plank forces, and partition of unity when splitting forces. Approximate and gated: fidelity to Navier-Stokes, threshold and loss magnitudes, content above Nyquist, tyre and road priors.

**Q4: isolate, pinpoint and explain stalls.**
- Events are intervals where $p_r$ crosses a threshold (with detector hysteresis), located to $s\pm\sigma_s$ and mapped to corner and kerb IDs.
- Severity is the downforce-deficit impulse $\int(F(X{=}1)-F(X))dt$.
- Causes are split exactly with Aumann-Shapley integrated gradients over the input channels (aero load, pitch from braking, roll, vertical curvature, kerb, bump, roughness, static setup), with a completeness check.
- Counterfactual `do()` reruns with common random numbers measure necessity, and a bisection search finds the smallest setup change that removes the event.
- Porpoising is labelled separately, using the exact aero work per cycle together with the dominant frequency.

## 3. Model ladder (Occam-gated promotion)
| Rung | Content | Promoted only if |
|---|---|---|
| ROM-0 | quasi-static RH + static map + relay | baseline |
| ROM-1 | 4-DOF pH + lumped Venturi + bistable relaxation | reproduces static loop; G3/G4 pass |
| ROM-2 | + Markov/Rice hazard, L/R diffuser split, front-floor state | better event Brier/F1 ≥10% on twin |
| ROM-3 | + $\tau_2$ lag, squeeze-number pumping, squeeze added mass | better heave-CFD phase/loop-area agreement |
| ROM-4 | 7-DOF, tyre growth $R(v)$, plank contact and wear, floor-edge flex mode | better RH chain on AssettoCorsaGym and twin |

## 4. Execution modes
- **S1 streaming-public:** causal KF plus a deterministic core. The Rice-hazard uses spectral roughness, and the kerb latent is handled by branch-and-merge.
- **S2 streaming-team:** GPB1/IMM-EKF.
- **O1 offline replay:** RTS smoother.
- **O2 GPU ensembles:** FFBS × priors × roughness.
- **O3 attribution and counterfactuals.**
- **O4 calibration, identifiability and Sobol analysis.**
- **O5 setup optimizer.**

## 5. Environment facts verified during planning (read-only probes)
- `python` on PATH is **3.11.9** without NumPy. The scientific stack is on `py -3.13` (3.13.5, numba 0.62.1, NumPy 2.3.5 work together). Bootstrap must call `py -3.13` explicitly.
- No MSVC, `cl.exe`, uv, TeX, Typst or ffmpeg is installed. The WSL2 Ubuntu distro is stopped, and docker-desktop is running.
- numba probes, unpinned at normal priority: allocation-free 3×(14×14) LU at p50 3.2 µs / p99 8.7 µs / max 195 µs; allocating `np.linalg.solve` at max 660 µs. A 3-region hysteresis + Venturi kernel at p50 0.4 µs / p99 1.0 µs. First JIT compile about 9 s.
- Design consequences: zero allocations in the hot path, `cache=True` plus explicit warmup, and the loop runs inside numba.

## 6. Critical Files for Implementation
- <home>\Documents\GitHub\ground-effect-floor-stall-problem-statement-main\src\adtfs\core\step_numba.py
- <home>\Documents\GitHub\ground-effect-floor-stall-problem-statement-main\src\adtfs\aero\venturi.py
- <home>\Documents\GitHub\ground-effect-floor-stall-problem-statement-main\src\adtfs\aero\hysteresis.py
- <home>\Documents\GitHub\ground-effect-floor-stall-problem-statement-main\src\adtfs\vehicle\ph_model.py
- <home>\Documents\GitHub\ground-effect-floor-stall-problem-statement-main\configs\vehicles\f2_2024.yaml


## Math core

# Math core

## 1. Conventions
- Axes follow ISO 8855: $x$ forward, $y$ left, $z$ up. Pitch $\theta>0$ is nose-down; roll $\phi>0$ lifts the left side.
- Ride-height datum is the **reference plane (plank top)**. Plank clearance is $g_{pl}=h-t_{pl}$, with $t_{pl}$ = 5 mm new and 4 mm legal minimum in F2/F3, and 10/9 mm in F1. Every threshold stores its datum, so the 16/22 mm example is never ambiguous.
- Local gap: $h(x,y,t)=h_0(x,y)+z_b-x\theta+y\phi+g_{geo}(x)-z_{road}(s+x,d+y)$.
- Units are SI throughout. Kinematics and physics run in float64.

## 2. Kinematic estimator (L-A)
**State and process.** $\mathbf{k}=[s,v,a,j]^T$, $\dot{\mathbf{k}}=F\mathbf{k}+[0,0,0,1]^Tw$, $w\sim\mathcal N(0,q_j)$. The transition $\Phi(\Delta t)=e^{F\Delta t}$ and noise $Q_d$ are exact in closed form. The throttle/brake regime switches $q_j$.

**Measurements at native timestamps.**
- Speed: $z_v=v+\varepsilon_v$ with $\sigma_v^2=(0.2778/\sqrt{12})^2+\sigma_{mod}^2$ (1 km/h quantization).
- Position projected onto the reference line: $z_s=\Pi(x,y)+\varepsilon_s$ with $\sigma_s^2=\sigma_{reg}^2+(v\,\sigma_t)^2$ and timing jitter $\sigma_t\in[20,50]$ ms. The car-to-position time offset is estimated per session by cross-correlation.

**Constraints and derived quantities.**
- Projections onto $v\ge0$ and $a\in[a_{min}(v),a_{max}(v)]$ come from the pack (F3: $a_y\le2.6g$, $a_x\ge-1.9g$).
- Offline: RTS smoothing, and FFBS for trajectory samples.
- Derived: $a_y=v^2\kappa_h/(1-d\kappa_h)$, $a_n=v^2\kappa_v$, specific $a_x=a+g\sin\theta_g$.

## 3. Track excitation
- Road input per wheel track: $z_r=z_{kerb}+z_{bump}+z_{rough}$.
- Roughness PSD (ISO 8608): $G_d(n)=G_d(n_0)(n/n_0)^{-w}$ with $n_0=0.1$ cyc/m. The temporal PSD is $G(f)=G_d(f/v)/v$.
- Priors: $G_d(n_0)\sim\log\mathcal U(1,32)\times10^{-6}\,\mathrm{m^3}$ (class A); up to class B for street circuits; $w\sim\mathcal U(2,3.2)$.
- Kerbs: bevel, sawtooth (FIM baseline 25 mm × 0.8 m pitch), negative, or sausage. Height priors are 25-100 mm (≤150 mm for sausage kerbs), with $P_{on}(s\mid d,\sigma_d\ge2\,\mathrm m)$.
- Bumps: $b_k=A_k\,[1-\cos(2\pi(s-s_k)/L_k)]/2$.
- The tyre enveloping filter is a moving average over the contact length $l_{cp}$.

## 4. Port-Hamiltonian vehicle (ROM-4)
**Coordinates and energy.** $q=[z_b,\theta,\phi,z_{u1..4}]$, $p=M\dot q$, and
$$H=\tfrac12p^TM^{-1}p+\sum_i V_{s,i}(\delta_{s,i})+V_{arb}+\sum_i V_{t,i}(\delta_{t,i})+V_{c}(g_{pl}).$$

**Element laws.**
- Suspension, compression positive: $\delta_{s,i}=z_{u,i}-(z_b-x_i\theta+y_i\phi)$.
- Springs with packer/bump rubber: $F=k_w\delta+\langle\delta-g_p\rangle_+(k_p+k_{p2}\langle\delta-g_p\rangle_+)$.
- Tyre: $\delta_t=R_0+c_gv^2+z_r-z_u$ and $F_t=\langle k_{t1}\delta_t+k_{t2}\delta_t^2\rangle_+$. The tyre is one-sided (lift-off allowed), and $k_{t}$ has a speed/pressure prior.
- Plank contact: $F_c=k_c\langle -g_{pl}-\delta_{db}\rangle_+$ (dead band $\delta_{db}$), plus Archard wear $\dot V_w=k_wF_c|v|/H$.
- Dampers: bump/rebound bilinear $F_d(\dot\delta)$ with softplus slopes, so $F_d\dot\delta\ge0$.

**Dynamics.**
$$\dot x=(J-R(x))\nabla H+G(x)u,\qquad R\succeq0.$$
The ports $u$ are:
- aero forces and moments at the floor, wing and body stations;
- load-transfer moments $M_y=-m_sa_x(h_s-h_{pc})$ and $M_x=m_sa_y(h_s-h_{rc})$, with anti-dive/anti-squat terms in $h_{pc}$;
- road-frame gravity plus curvature, $m(g\cos\theta_g+v^2\kappa_v)$;
- road displacement.

Passivity follows: $\dot H=-\nabla H^TR\nabla H+y^Tu$.

**Discrete gradient (Itoh-Abe/AVF) step.**
$$x_{n+1}-x_n=\Delta t\,(J-\bar R)\,\bar\nabla H(x_n,x_{n+1})+\Delta t\,G\bar u$$
Hence $H_{n+1}-H_n=-\Delta t\,\bar\nabla H^T\bar R\bar\nabla H+\Delta t\,\bar y^T\bar u$ **exactly**. The aero work $W_{aero}=\sum_n \bar F_{aero}\cdot\Delta h$ is therefore accounted exactly per step. The step uses Newton with an analytic Jacobian (tolerance 1e-12, at most 6 iterations), falling back to Δt bisection to depth 3.

**Quasi-static template (docs and initialization).** $RH_{ax}\approx RH_{0}-\big(k_{w}^{-1}+k_t^{-1}\big)\Delta F_{z,ax}+c_gv^2$.

## 5. Aero
### 5.1 Lumped Venturi-diffuser tunnel $j\in\{L,R\}$
**Geometry.**
- Throat and exit gaps: $h_t=h(x_t,y_j)$, $h_e=h(x_e,y_j)+g_e$.
- Area ratio $AR=\max(1,\,w_eh_e/(w_th_t))$, with $q=\tfrac12\rho U^2$.

**Losses and closures.**
- Inlet-to-throat loss: $K_t=K_{in}(X_F)+C_f(Re_h)\,L_{it}/(2\bar h)$, with $K_{in}$ non-increasing in $X_F$.
- Diffuser efficiency: $\eta_D=\eta_{sep}+X_D\big(\eta_{att}(AR,\theta,Re_h)-\eta_{sep}\big)$, with $0\le\eta_{sep}\le\eta_{att}\le1$.
- Base pressure: $C_{p,b}=C_{p,b}^{sep}+X_D(C_{p,b}^{att}-C_{p,b}^{sep})$, with $C_{p,b}^{att}\le C_{p,b}^{sep}\le0$.

**Throat velocity.**
$$\Big(\frac{u_t}{U}\Big)^2=\frac{1-C_{p,b}}{D},\quad D=(1+K_t)-\eta_D(1-AR^{-2})\ \ge K_t+AR^{-2}>0.$$

**Pressure distribution**, with $a(x)=A(x)/A_t$ and $K(x)=K_t\,\frac{x-x_i}{x_t-x_i}$.
- Upstream of the throat: $C_p(x)=1-(1+K(x))\,a^{-2}(u_t/U)^2$.
- Diffuser: $C_p(x)=1-(u_t/U)^2\big[(1+K_t)-\eta_D(1-a^{-2})\big]$. At the exit this gives $C_p(x_e)=C_{p,b}$.

**Forces.** $F_j=q\!\int\!-C_p\,w\,dx$. The front and rear split follows from moments: $F_f+F_r=F$ exactly.

**Front wing and body.**
- Front wing: $C_zA_{fw}\,\Phi(h_{fw}/c)$, unimodal with peak $\xi_c\in[0.08,0.11]$.
- Rear wing: $C_zA_{rw}$, with DRS state.
- Drag: $C_xA=C_xA_0+k_iC_zA^2$.

### 5.2 Rate effects (ROM-3; each switchable and ablated)
1. **Squeeze-number pumping.** $F\leftarrow F\,g_{sq}$ with $g_{sq}=1+\beta\tanh(-\kappa_{sq}S_q/\beta)$, $S_q=\dot h_tL_{sq}/(Uh_t)$ and $\beta<1$. The factor is positive and independent of $X$. Its structure comes from linearized continuity; the sign of $\kappa_{sq}$ is calibrated from heave CFD.
2. **Squeeze added mass.** $T_{sq}=\tfrac12m_a(h)\dot h^2$ with $m_a=c_{ma}\rho wL^3/[12(h+h_{leak})]$, $c_{ma}\in[0,1]$, placed inside $H$, which keeps it energy-consistent. This is the high-$k$ regime of Molina & Zhang.
3. **Boundary-layer lag.** $AR_{eff}=AR-\tau_2\dot{AR}$ with $\tau_2\in[0,c_2L/U]$, which delays both transitions.
4. **Optional tunnel inertance.** $I\dot Q=\Delta p-\text{losses}$ with $I=\rho\sum\Delta x/A$, using an implicit step so that $Q\ge0$.

## 6. Hybrid attachment state (per region $r$)
**Normal form (theory, smooth calibration).**
$$\tau\dot X=-\kappa X(X-1)(X-\sigma),\qquad \sigma=\frac{AR_{eff}-AR_r}{AR_s-AR_r}.$$
The flow is attached-only for $\sigma\le0$, bistable for $0<\sigma<1$ (separatrix at $X=\sigma$), and stalled-only for $\sigma\ge1$.

**Thresholds.** $AR_s=AR_{s0}+\beta_\theta\theta_{rake}+\beta_\phi|\phi|+\beta_{Re}\ln(Re/Re_0)$ and $AR_r=AR_s-\mathrm{softplus}(\Delta)$. The prior $\beta_\theta>0$ follows Kekus: rake suppresses stall. The width may be zero (Ruhrmann & Zhang: no loop at 5-10°).

**Stall probability.** A two-state continuous-time Markov chain with $p=P(\text{stalled})$:
$$p_{n+1}=p_\infty+(p_n-p_\infty)e^{-(r_s+r_a)\Delta t},\quad p_\infty=\frac{r_s}{r_s+r_a}.$$

**Rates.** $r_s=r_\infty S(\sigma-1)+P_s\,\nu^+(AR_s)$ and $r_a=r_\infty S(-\sigma)+P_a\,\nu^-(AR_r)$. The Rice level-crossing rate is
$$\nu^\pm=\frac{1}{2\pi}\frac{\sigma_{\dot A}}{\sigma_A}\exp\!\Big(-\frac{(AR_{thr}-AR_{eff})^2}{2\sigma_A^2}\Big).$$
Here $\sigma_A^2=\int|H_{AR}(f;v)|^2|1+i2\pi f\tau|^{-2}G(f)\,df$: road PSD through the vehicle transfer function, low-pass filtered by the relaxation time. Because $\tau_{att}\gg\tau_{sep}$, reattachment inside the band is nearly absorbing, as observed at Southampton. In explicit-roughness ensembles, $\sigma_A$ covers only sub-grid unsteadiness.

**Attachment fraction update (exact, bound-preserving).** $T=1-p_{n+1}$; $\tau=\tau_{att}=c_{att}L/U$ if $T>X_n$, otherwise $\tau_{sep}=c_{sep}L/U$; then $X_{n+1}=T+(X_n-T)e^{-\Delta t/\tau}$. The deterministic limit is the relay with relaxation. For gradient calibration, the smooth basin selector is $T=\mathrm{sigmoid}((X-\sigma)/\varepsilon)$ with $\varepsilon$ annealed.

**Kerb latent.** Branch-and-merge: $p=P_{on}p_{on}+(1-P_{on})p_{off}$, collapsed by moment matching when the branches reconverge.

## 7. Nondimensional groups
| Group | Definition | Role |
|---|---|---|
| $AR$ | $A_e/A_t$ | stall coordinate |
| $\theta_{rake}$, $\phi y_t/h_t$ | rake, roll asymmetry | threshold shifts |
| $Re_L$, $Re_h$ | $UL/\nu\sim10^7$, $Uh/\nu\sim10^5$ | friction, weak threshold term |
| $k$, $St$ | $\omega L/2U$, $fL/U$ | rate regime |
| $t^*$ | $tU/L$ | $c_{sep},c_{att},c_2$ |
| $S_q$ | $\dot hL/(Uh)$ | squeeze pumping |
| $\Pi_m$ | $m_a/m_s$ | added mass |
| $\Pi_q$ | $qC_zA/(mg)$ | aero load ratio |
| $\Pi_\kappa$ | $v^2\kappa_v/g$ | compression |
| $\Pi_K$ | $(\partial F_{down}/\partial h)/k_{heave}$ | aero stiffness ratio; softening if <0 |
| $M$ | $U/a\le0.27$ | incompressible (<4% on $q$) |

## 8. Guarantees
- **T1 (bounds):** $X,p\in[0,1]$, because every update is a convex combination or a Markov exponential.
- **T2 (stall monotonicity):**
  - Upstream: $\partial(-C_p)/\partial X_D\ge0$ because $D$ decreases and $(1-C_{p,b})$ increases.
  - Diffuser: $\partial(N/D)/\partial\eta_D=(1+K_t)(n_e-n_x)/D^2\ge0$ with $n_x=1-a^{-2}\le n_e=1-AR^{-2}$.
  - Front state: $\partial(-C_p)/\partial K_t<0$ at every station.
  - Hence $F$ is non-decreasing in $X$, and $\Delta F_{stall}\ge0$.
- **T3 (second law):** $C_{p0}(x)=1-(u_t/U)^2[K_t+(1-\eta_D)(1-a^{-2})]$ is non-increasing along $x$, and $C_p<1$.
- **T4 (mass):** station fluxes telescope, $Q_N=Q_0-\sum\dot V_k+\sum q_{e,k}\Delta x_k$, exactly.
- **T5 (energy):** the discrete energy balance above holds exactly, and the dampers dissipate.
- **T6 (kinematics):** $s=\int v$ is exact in $\Phi$, and $v\ge0$ by projection.
- **Approximate only:** Navier-Stokes fidelity, closure accuracy, and anything above Nyquist.

## 9. Team-data observer (L-C)
- GPB1/IMM with 2 modes sharing an EKF over $n\approx18$ states: 14 vehicle states plus RH offsets, tyre growth and fuel mass.
- Measurements: laser RH (dropouts over kerbs), damper potentiometers via motion ratio, IMU (including gravity), and pushrod strain gauges, which the F2 regulations allow.
- Mode probabilities are the posterior stall probabilities. Downforce from pushrod loads against laser RH gives a **measured** hysteresis loop for calibrating $AR_s,AR_r$.

## 10. Attribution and porpoising
**Aumann-Shapley attribution.**
$$A_c=\Delta u_c\!\int_0^1\!\frac{\partial AR_{eff}(t_{on})}{\partial u_c}\big(u^0+\alpha\Delta u\big)d\alpha,\qquad \textstyle\sum_cA_c=AR_{eff}(u)-AR_{eff}(u^0).$$
Integration uses 32-point Gauss-Legendre and runs through the differentiable torch twin. The continuous precursor $AR_{eff}$ is attributed, not the discontinuous relay.

**Necessity.** $PN_c=P(\neg E\mid do(c{=}0))$ over common random numbers. A setup fix is the smallest $\Delta$ found by bisection.

**Porpoising.**
- Criteria: $W_{aero}$ per cycle exceeds damper dissipation, the dominant heave/pitch frequency lies in 3-8 Hz, and the amplitude is non-decaying.
- Floquet multipliers come from shooting on the ROM.


## Data strategy

# Data strategy (only knowledge-base sources or self-generated data)

## 1. Reality baseline
- Public F1 telemetry: car_data and location at about 3.7-4.5 Hz on separate irregular clocks. Speed is integer km/h, Brake is 0/100, X/Y/Z are in 0.1 m. There are no accelerations and no ride heights.
- No public F2/F3 car telemetry exists.
- The problem statement's "100-200 Hz with Ax/Ay" is false for public data. Those rates are real only for team MoTeC logs.

## 2. Sources and roles
| Source | Licence / terms | Role | Level |
|---|---|---|---|
| FastF1 3.8.3 raw `car_data`/`pos_data` (2018+; units checked pre-2020) | MIT library; data rights unclear | track-twin geometry and elevation (multi-lap), F1 kinematic bench, lap-time closure | L-A, research only |
| OpenF1 REST (2023+, ≤30 req/min) | CC BY-NC-SA 4.0 | timestamp and speed cross-check | research only |
| TUMFTM racetrack-database | LGPL-3.0 (data) | centerline/width priors, 25 tracks | geometry |
| OSM `highway=raceway` | ODbL | centerlines for Baku, Jeddah, Imola, Monaco | geometry |
| Copernicus GLO-30 | per DEM terms; **only if downloadable without account creation** | long-wavelength elevation check | optional |
| AssettoCorsaGym HF, **Dallara F317 subset only** (Barcelona, Red Bull Ring, Monza; 25 Hz; SuspensionTravel, wheel load, CG height) | CC BY 4.0 | **ride-height chain ground truth** (vertical dynamics, not stall) | L-B |
| RACECAR (IMU 125 Hz vs GNSS) | CC BY-NC 4.0 | optional acceleration-derivation check | research only |
| FIA F1/F2/F3 Technical Regulations PDFs; official F2/F3 car pages; FIM circuit standards | public documents | pack constants and bounds, kerb baseline | config |
| Literature (Zhang/Senior/Ruhrmann loop, Senior & Zhang regimes, Kekus rake maps, Gadola GP2 map and porpoising metrics, Ayancik & Mulleners GK, Oxford ORA tyre/RH laws, Symonds 4.8-5.4 Hz) | cite; store only digitized numbers with provenance | nondimensional priors and pattern gates | calibration |
| **Self-generated:** twin experiments (1 kHz truth), laptop CFD (XLB-Warp LBM, OpenFOAM ESI URANS), lap simulations, synthetic MoTeC CSVs | own | V&V backbone, closure calibration | all |
| Team MoTeC CSV (lasers ~770 Hz, damper potentiometers, IMU, pushrod gauges) | NDA, user-supplied | full calibration and validation | L-C, future |
| F1 25 UDP / iRacing IBT / rF2 shared memory | user's licences + manual driving | adapters specified only; no stall physics in these sims | optional |

## 3. F2/F3 at the core
- **Config packs** (`configs/vehicles/*.yaml`, pydantic-validated, semantic-versioned, hashed):
  - Regulation constants: F2 wheelbase 3.135 m; plank 5±0.5 mm with 4 mm minimum; 788 kg (F2), 722→725 kg (F3, issue-versioned).
  - Bounds: F3 ±2.6 g lateral, −1.9 g braking, 300 km/h; F2 335 km/h at Monza with DRS.
  - Setup-freedom catalogue per Art. 10.3: springs/torsion bars, packers, bump rubbers, damper clicks, ARB, wing options; heave element flagged `unknown`.
  - Every uncertain parameter carries `{dist, low, high, status: prior|calibrated, source: KB-id}`.
- **Kinematics** come from a QSS forward-backward lap simulation with pack aero on the F1-derived track twin (support races run on the same circuits).
  - $C_xA/P$ is anchored by top speeds; $\mu$ and $C_zA$ by the F3 g-limits.
  - If archived F2/F3 lap or speed-trap values prove accessible (verified in M6, licence recorded), or the user supplies them, they tighten the priors. Otherwise they stay as priors.
- **GP2/F2 map consistency constraint (weak, older car):** the attached-flow map must show no steady stall in FRH 0-30 mm × RRH 30-60 mm.
- **Transfer caveats** are recorded per venue: rubber, lines, kerb use, weather.

## 4. Track twin pipeline (per venue × surface epoch)
- Clean laps are registered by similarity transform plus ICP to TUMFTM/OSM or a consensus line, then projected to Frenet coordinates.
- Periodic penalized splines fit $x,y,z(s)$ with GCV-chosen smoothing (λ ≈ 50-100 m for $z$). Bootstrap uncertainty is kept.
- Tables are on Δs = 0.5 m.
- Kerb segments are seeded from `circuit_info` corner distances as priors. Bump hotspots are seeded by venue and epoch (COTA pre-2022; Baku 2022). Roughness uses class priors.
- Pilot venues: Spa, Silverstone, Monza, Catalunya, Spielberg, Sakhir, Hungaroring. F1 bench venues: COTA 2023 and Baku 2022.

## 5. Storage and provenance
- Canonical Parquet (pyarrow) per stream, keyed by `t_ns` int64 UTC. Each channel has a `provenance` value in {measured, interpolated, estimated, synthetic, model-generated} and quality flags.
- A data-completeness registry, a licence register (`docs/registers/licenses.yaml`) and a data register (`data/registry.yaml`).
- Raw data, CFD fields and caches are git-ignored. Small derived datasets under 10 MB are tracked together with their provenance.
- Env note: FastF1 needs pandas<3, so the project venv pins pandas 2.x and all numerics go through NumPy/pyarrow.

## 6. Identifiability (explicit deliverable)
- Fisher-information and profile-likelihood tables per data level, computed on twin experiments.
- Expected outcome: at L-A, ride-height parameters are **not identifiable**. They are propagated as priors, and Sobol total indices show which ones drive stall risk, which tells a team what to measure. At L-C (lasers + pushrod gauges), thresholds, loss depth and tyre stiffness become identifiable.


## Validation

# Verification & validation (quantitative gates)

Gate outputs are written to `reports/gates/<gate>.json`. A milestone commits only if all its gates pass.

| Gate | Test | Acceptance |
|---|---|---|
| G0 env | `py -3.13` venv; torch sm_120 CUDA; numba JIT; FastF1 import; Warp CPU/CUDA | all smoke tests green |
| G2 invariants | hypothesis, 1e6 random sequences each | 0 violations of $X,p\in[0,1]$, $\partial F/\partial X\ge-10^{-12}|F|$, $C_p<1$, $C_{p0}$ non-increasing, $F_d\dot\delta\ge0$, $v\ge0$; mass residual ≤1e-12 rel; energy residual ≤1e-9·max(H,1 J) per step; partition residual ≤1e-12 |
| G3 analytic | static deflection; modal frequencies from free response vs eigenvalues; undamped no-aero drift over 1e6 steps; quarter-car RMS vs $\int|H|^2G$ (64 realizations); pitch vs load-transfer formula | ≤1e-6; ≤0.5%; ≤1e-8 rel; ≤3%; ≤1% |
| G4 convergence | kerb strike at 60 m/s, Δt 1 ms vs 0.125 ms | RH peak ≤0.1 mm; onset ≤1 ms |
| G5 equivalence | numba vs torch float64 (10 s scenarios); GPU float32 vs float64 | ≤1e-9 m and identical events; ≤1e-5 m, identical events in ≥99.9% of members |
| G6 track | Spa z-range 102.2 m; COTA 41 m; lateral scatter; Eau Rouge $v^2\kappa_v$ at 290-306 km/h | ±5%; ±10%; median ≤3 m; within 1.7-3.0 g (convention stated) |
| G7 kinematics | AssettoCorsaGym F317 downsampled to 3.7 Hz with 40 ms-quantized jitter, 1 km/h and 0.1 m quantization; FastF1 lap-time closure; FastF1 vs OpenF1 | speed RMSE ≤0.6 m/s; $a_x$ (1 Hz band) RMSE ≤1.0 m/s²; s RMS ≤5 m; 90% interval coverage 85-95%; closure median ≤30 ms; cross-source ≤1.5 km/h |
| G8 lap sim | F1 pack on F1 data (method check); F3 bounds; F2 Monza top speed | lap time ±2%, speed RMSE ≤10 km/h; 100% within ±2.6 g/−1.9 g (+5%); 335±5 km/h |
| G9 CFD ladder | Ghia Re 100/1000 $u_{min}$; DFG 2D-2; unconfined cylinder Re 100 | ±2%; $c_{D,max}$ 3.22 ±2%, St 0.3019 ±2%, $c_{L,max}$ ±5%; $C_d$ 1.33 ±5%, St 0.164 ±3% |
| G10 closures | fit to Zhang/Senior/Ruhrmann 17° loop; 5°/10° no-loop; lumped Venturi vs own 2D CFD; heave CFD; F1-2022-like pack porpoising | loop edges ±0.01 h/d, branch $C_L$ RMSE ≤0.08; fitted width ≤0.005; throat $C_p$ RMSE ≤0.10, peak location ±10%, loss depth ±25%; loop-area vs $k$ Spearman ≥0.8, phase ±15° at k={0.1, 0.3, 1}; onset 160-250 km/h at 4-7 Hz |
| G11 ride height | twin (a) known parameters, public-rate; (b) prior-drawn parameters; (c) team-rate with pots+IMU (lasers withheld); AssettoCorsaGym train tracks A,B → test C | (a) ≤0.5 mm RMSE (<1.5 Hz); (b) see G12; (c) full-band ≤1.0 mm, events ≤10 ms; suspension travel r ≥0.8 and RMSE ≥20% better than quasi-static baseline |
| G12 uncertainty | coverage and PIT on twin (b) | 50/90% coverage within ±5 pp; KS p>0.01 |
| G13 events | synthetic truth with injected causes | team-rate: precision ≥0.95, recall ≥0.90 (±20 ms, ≤2 m), cause top-1 ≥0.85, ≤1 false event per 10 no-stall laps; public-rate zone level (±25 m): precision ≥0.80, recall ≥0.70, Brier ≥30% better than per-corner climatology, ECE ≤0.10, cause top-1 ≥0.70; Aumann-Shapley residual ≤1%; single-cause removal eliminates event ≥95%; spectral-hazard vs explicit-ensemble $p$ within ±0.05 |
| G14 ablations | ROM ladder rungs; −bistability (GK lag only), −lag (relay only), −hazard, −L/R split, −squeeze, cubic map + Gadola decay | promote only if targeted metric improves ≥10% or a capability test needs it; GK-only must fail the static-loop test |
| G15 OOD | unseen track, +10% speed, setup outside calibration range, F2→F3 pack transfer | ROM error ratio OOD/ID ≤1.5; event-F1 drop ≤0.10 |
| G16 plausibility (F1 bench, research only) | 2022→2023 packs (floor edge +15 mm, throat +10 mm) at identical kinematics; COTA 2023; Baku 2022; tyre/jounce ratio; F3 vs F2 | stall exposure lower in ≥80% of venues; plank-contact energy in top quartile; porpoising indicator elevated on the final straight; ratio ≥3 in porpoising; F3 events ≤ F2 events at nominal setup |
| G17 latency | see realtime section | tick p99 ≤250 µs, p99.9 ≤500 µs, max ≤1 ms, 0 hot-path allocations |
| G18 optimizer | NSGA-II front | 100% legal; re-simulated objectives within 2 MC standard errors; ΔHV <1% over 20 generations; stall risk monotone in static RRH (property) |
| G19 deliverables | offline HTML (0 network requests), report build, claim tracing, video | ≤25 MB; 0 unresolved refs; 100% of numbers traced to metrics JSON or KB id; ≤5 min with self-made assets; English-only lint |
| G20 audit | loop-until-dry; clean-clone reproduction of non-CFD gates | 2 consecutive rounds with 0 confirmed medium-or-higher bugs |

## Black-box baselines (same twin data, same splits)
- GRU seq2seq; LRU/S5 diagonal recurrence; TCN.
- Deep-Dynamics-style GRU plus bounded coefficients over a static map with a relay.
- XGBoost static map.
- Reported for each: RH RMSE, event F1, **physical-violation rate** (downforce rising during stall, penetration below the contact bound, energy created within oscillation cycles), OOD ratio and latency. The physics-first ROM must show 0 violations.

## Real-world evidence rules
- F1 events such as the COTA 2023 plank DSQs, Baku 2022 porpoising and Eau Rouge compression are **plausibility** checks with confounders, never proof.
- The 16/22 mm and 30% figures are a scenario pack used only in unit and what-if tests, marked unverified.


## Real-time

# Real-time design

## Definition
"Per-sample latency" is the wall time of **one 1 kHz model tick**: ingest any measurements with timestamps inside the tick, propagate, and emit RH, $X_r$, $p_r$, $\Delta F$ and event flags.
- At 3.7 Hz, one public sample spans about 270 ticks of real time.
- Faster-than-real-time replay is reported as ticks per second.

## CPU streaming kernel (default path)
- `numba.njit(cache=True, nogil=True, fastmath=False, boundscheck=False)`, float64 throughout.
- The whole loop over a buffered chunk runs inside numba, so there is no per-tick Python dispatch.
- All arrays are preallocated in a flat state layout (≈64 doubles):
  - kinematic state + covariance: 4 + 10
  - vehicle $q,p$: 14
  - floor $X,p$ for 3 regions: 6
  - roughness shaping filters: 8
  - tyre envelope: 4
  - event and porpoising accumulators: ~13
  - wear: 2
  - optional tunnel $Q_{L,R}$: 2
- Parameters ≈300 doubles. Closures are exported as coefficient arrays (tiny MLP weights, if promoted).
- Allocation-free LU on 14×14, analytic Jacobian, Newton ≤6 iterations with Δt bisection (depth 3), so worst-case cost is bounded and logged.
- Aero and hysteresis use Lie splitting with the step's midpoint configuration. $X$ is frozen during the Newton solve and updated exactly afterwards ($\tau\ge5$ ms ≫ Δt; checked by G4).
- Kerb latent: branch-and-merge; at most 2-4 vehicle copies, only inside kerb zones.
- Team mode adds a GPB1 EKF (n≈18, measurement updates at native rates).

## Latency budget
Estimates are scaled from probes measured on this laptop at normal priority, unpinned:
- allocation-free 3×(14×14) LU: p50 3.2 µs, p99 8.7 µs
- hysteresis + Venturi kernel: p50 0.4 µs, p99 1.0 µs

| Component | Estimate |
|---|---|
| kinematic predict/update, s-table lookups | 1-2 µs |
| road layers, loads | 1 µs |
| aero (2 tunnels + wing), hysteresis ×3 | 1-2 µs |
| pH Newton step (residual, Jacobian, 3 LU) | 8-25 µs |
| events, diagnostics | <1 µs |
| **tick total** | **p50 ≈ 12-30 µs; p99 ≈ 50 µs; kerb branching ×2-4** |
| team EKF (18³ covariance) | +10-30 µs |

## GPU batched path (offline)
- The torch twin reuses the same equations: ensembles (FFBS × priors × roughness), Sobol analysis, counterfactuals, calibration by multiple shooting, and NSGA-II.
- `torch.compile` via `triton-windows` 3.4.x (pinned to torch 2.8). CUDA graphs require static shapes and branch-free `torch.where` relaxations.
- float64 on GPU by default if throughput is ≥5e6 member-steps/s. Otherwise float32 with float64 spot re-checks on CPU (G5).
- bf16 autocast is used only for black-box baselines and any tiny MLP closure. Physics never runs under autocast.
- If torch misses the throughput target, a Warp fused kernel is the fallback (decision in M3).
- Memory is set with `torch.cuda.set_per_process_memory_fraction(0.8)`, and `max_memory_allocated` is logged.

## Measurement protocol (`adtfs bench stream`)
- Process: single process at HIGH_PRIORITY_CLASS, affinity pinned to one Zen 5 performance core (recorded), `NUMBA_NUM_THREADS=1`, no other agents running (exclusive benchmark window), on AC power.
- JIT: cold compile time and cache hit reported separately; ≥1e4 warm-up ticks discarded.
- Inputs: ≥1e6 ticks from recorded public-rate and team-rate lap inputs, with per-chunk `perf_counter_ns` plus an in-kernel tick counter. Reported: p50/p90/p99/p99.9/max, jitter, and throughput.
- Allocation check: numba NRT allocation stats show 0 allocations per tick.
- Pacing test: 10 min at 1 kHz with deadline misses counted (target 0 misses >1 ms).
- Metadata: power plan, timer resolution, CPU frequency, background load, and NVML temperature/power/throttle reasons for GPU runs. Runs with active HwThermalSlowdown or SwPowerCap are rejected.

## Thermal and duty cycling (78 W cap, not software-adjustable)
- An NVML monitor polls every 30 s.
- If a thermal throttle reason persists across 2 samples, or temperature is ≥87 °C, the job checkpoints, cools for 10 min and resumes.
- Job manifests make every GPU campaign resumable.


## Roadmap

# Milestone roadmap

Commits are local only, English, Conventional Commits, and include a gate evidence line. **No push** until the user asks.

| M | Scope | Depends | Gates → commit |
|---|---|---|---|
| **M0 Bootstrap** | `git init`; add origin; one fetch authenticated **only for that command** with the personal account's token (resolve the personal login with the user's `gh` skill; `gh auth token --user <login>` passed as `git -c http.extraheader=… fetch origin main`, token never persisted; global account untouched); `git checkout -b main --track origin/main` so the later push is a fast-forward; leave the empty `Dimensionless` file untracked (ask user). Install uv (official installer); create a `py -3.13` venv with pandas 2.x, torch 2.8.0+cu129 via explicit index, triton-windows 3.4, numba, pyarrow, pydantic, hypothesis, fastf1 3.8.3, warp-lang 1.17; extras groups; `core.longpaths`; CLAUDE.md with ownership map | – | G0 → `chore: bootstrap repository, locked environment and smoke tests` |
| **M1 Spec freeze** | `docs/theory/*` (all equations with IDs, units, datums, sign conventions); state-layout spec; pydantic pack schemas; F2-2024, F3-2025, F1-2022, F1-2023 packs with priors and KB citations; data, licence and observability registers; ADRs; interface stubs with failing tests | M0 | physics-review sign-off + completeness critic → `docs: freeze physics specification, config packs and interfaces` |
| **M2 Numba physics kernels** | pH 7/4-DOF + discrete gradient; tyre, packers, dampers, plank contact; lumped Venturi + wing; hybrid hysteresis (runtime + normal form + Markov/Rice); GK, washout and Preisach baselines | M1 | G2, G3, G4 → one commit per module |
| **M3 Torch twin** | batched, differentiable implementation; smooth relaxations; float64/float32 equivalence; throughput decision (torch vs Warp) | M2 | G5 → `feat(core): batched differentiable twin with equivalence suite` |
| **M4 Ingestion + track twin** (parallel with M2) | FastF1/OpenF1 raw pulls (rate-limited, cached); MoTeC and AssettoCorsaGym loaders (schema drift); pilot venues; kerbs, roughness, bumps | M1 | G6 → `feat(track): multi-lap track digital twin for pilot venues` |
| **M5 Kinematics** (parallel) | async CT-KF/RTS/FFBS, jitter handling, envelope projection | M1, M4 | G7 → commit |
| **M6 Lap sim + F2/F3 synthesis** | QSS lap sim; F2/F3 kinematics on twins; check whether public F2/F3 timing is accessible | M4, M2 aero | G8 → commit |
| **M7 CFD campaign** (background from M2 to M9) | Warp native smoke; XLB in WSL2; ladder; 2D diffuser/inverted-body up/down sweeps (5-20°) with restarts; heave k = 0.05-1 and ramps; optional small 3D 17° body; 10-20 OpenFOAM ESI Docker cross-checks; nightly duty cycling | M0 | G9 → commit code + reduced nondimensional datasets |
| **M8 Closure calibration** | fit $\eta_{att}$, $C_{p,b}$, thresholds, $c_{sep}$, $c_{att}$, $c_2$, $\kappa_{sq}$, $c_{ma}$; digitized literature; MLP decision gate; identifiability tables | M3, M7 | G10 → commit |
| **M9 Integrated estimation** | S1/O1/O2 pipelines; twin experiments a/b/c; AssettoCorsaGym test; Sobol analysis; GPB1 observer | M5, M6, M8 | G11, G12 → commit |
| **M10 Events** | detection, localization, classification, Aumann-Shapley, counterfactual fixes, porpoising, plank wear, AOM-proxy (F1 only) | M9 | G13 → commit |
| **M11 Baselines/ablations/OOD** | black-box and grey-box baselines (bf16 training), ROM ladder | M9 | G14, G15 → commit |
| **M12 F1 plausibility bench** | 2022→2023 natural experiment, COTA 2023, Baku 2022, Spa | M10 | G16 → commit |
| **M13 Runtime hardening** | streaming engine, pacing, bench harness, NVML | M10 | G17 → commit |
| **M14 Setup optimizer** | mixed-integer NSGA-II (pymoo) over static RH, springs/torsion bars, packers, bump rubbers, clicks, ARB. Objectives: E[mean downforce] or E[lap time] vs CVaR₀.₉ of stall deficit impulse, with a plank-wear constraint. Robust over posterior; critical-segment dynamics on GPU; full-lap re-simulation of the front | M10, M3 | G18 → commit |
| **M15 Deliverables** (parallel) | (a) self-contained HTML dashboard (inline JS, decimated JSON): p_stall track map, RH bands, per-event loops, attribution table, Pareto explorer, provenance panel → published as private Artifact; (b) LaTeX report built with Tectonic (Docker texlive fallback), numbers templated from metrics JSON; (c) optimizer CLI + section; (d) Manim CE video (PyAV, captions, self-generated visuals) | M11-M14 | G19 → one commit per deliverable |
| **M16 Final audit** | loop-until-dry bug hunts, completeness critic, clean-clone reproduction, local tag `v0.1.0` | all | G20 → `chore(release): v0.1.0 audit` (still no push) |

**Critical path:** M0→M1→M2→M3→M8→M9→M10. M4-M7 run in parallel from M1 to shorten wall time.


## Orchestration

# Claude Code multi-agent orchestration

## Roles
- **Orchestrator (lead):** owns `main`, dispatch, integration, gates, commits and ADRs. Never implements features directly on `main`.
- **Spec/test authors:** write interface stubs and failing unit, property and equivalence tests from `docs/theory` before any implementation (spec-driven TDD).
- **Implementers:** one module each, in isolated worktrees: `git worktree add ..\adtfs-wt\<M>-<module> -b wt/<M>-<module>`. Each is confined to its module paths by the CLAUDE.md ownership map, with its own `NUMBA_CACHE_DIR`.
- **Physics reviewer (adversarial, fresh context, never an author):**
  - checks dimensional analysis, datums and sign conventions, proofs T1-T6, limit cases ($h\to0$, $U\to0$, width→0, $\tau\to0$, $AR\to1$) and literature consistency;
  - files blocking or non-blocking findings with equation IDs;
  - loops author fix → re-review up to 3 rounds, then escalates to the lead with an ADR.
- **Numerics red team:** hypothesis fuzzing (NaN/Inf, dt jitter, data gaps, extreme speeds, contact chatter, branch explosion) delivered as failing tests.
- **Data engineer:** rate limits, caching, completeness tracking, licence register.
- **GPU campaign owner:** the only agent allowed to launch GPU jobs. Uses a file-lock queue, NVML monitoring, checkpoint/resume.
- **Benchmark agent:** exclusive machine windows, with all other agents paused.
- **Bug hunters, completeness critic, claim verifier;** report, dashboard and video authors.

## Fan-out waves
| Wave | Parallel worktrees (≤6 concurrent CPU agents) |
|---|---|
| W0 | M0 (1 agent); M1: theory docs / config packs + priors / interfaces + tests (3), then review loop |
| W1 | vehicle-pH, venturi-aero, hysteresis, ingestion, track-twin, kinematics, runtime-harness + CI; GPU owner starts the CFD ladder (M7) |
| W2 | coupled step and streaming engine; torch twin + equivalence; lap sim; CFD production |
| W3 | closure calibration; twin experiments and uncertainty; team observer |
| W4 | events and attribution; baselines/ablations/OOD; F1 plausibility bench |
| W5 | optimizer; dashboard; report; video; latency hardening (exclusive) |
| W6 | audit loops |

## Test-gated integration
1. The agent runs `scripts/gate.ps1 -Module <m>` in its worktree: ruff, mypy strict for the package, and the module's unit, property and equivalence tests.
2. The physics reviewer signs off.
3. The integrator rebases onto `main` and runs the fast suite (`pytest -m "not slow and not gpu and not data"`, <10 min).
4. Merge with `--no-ff`.
5. At the milestone, the lead runs the milestone gates, including slow/data/gpu-marked tests, writes `reports/gates/M*.json`, and commits with an evidence line and the attribution footer.

A failing gate blocks the commit, and the fix goes back to the owning worktree.

## Loop-until-dry bug hunts
- Each round runs 3-5 independent hunters, each with its own lens:
  - numerics and conservation
  - time bases and ingestion
  - config, units and versioning
  - events and attribution
  - runtime and concurrency
- Every finding needs a reproducing failing test. The lead triages, and owners fix.
- Stop after 2 consecutive rounds with 0 confirmed medium-or-higher defects, maximum 6 rounds.

## Completeness critic (at M1, M9, M12, M15, M16)
The checklist covers:
- Q1-Q4 answered with evidence
- every deliverable (a)-(d) present
- every gate executed
- every parameter has a prior, provenance and status
- observability tags present
- licence register complete (no FluidX3D, no vendored GPL, OpenF1 data research-only)
- English-only lint
- no remote push

## Claim verifier
Every number in the report or dashboard must trace to a metrics JSON or a KB id. Untraced numbers block G19.

## Safety rails
- Downloads only from official sources: PyPI, the PyTorch index, the FastF1 and OpenF1 APIs, the TUMFTM GitHub, Hugging Face, FIA/FIM PDFs, Docker Hub opencfd images, and the Tectonic releases.
- No account creation. Copernicus data is skipped if it requires login.
- Credentials are used only for the single M0 fetch.


## Repository layout

ground-effect-floor-stall-problem-statement/   (local repo based on origin/main)
├── README.md                      (extends existing)
├── CLAUDE.md                      (agent rules, ownership map, gates, no-push rule)
├── pyproject.toml / uv.lock / .python-version (3.13)
├── configs/
│   ├── vehicles/ f2_2024.yaml  f3_2025.yaml  f1_2022.yaml  f1_2023.yaml  ac_f317_validation.yaml
│   ├── tracks/   <venue>_<epoch>.yaml   (kerb segments, bump hotspots, roughness priors)
│   ├── scenarios/ problem_statement_16_22mm.yaml  (unverified what-if)
│   └── runs/
├── docs/
│   ├── problem_statement/ instructions.md  sources.md   (moved via git mv after user OK)
│   ├── theory/ conventions.md kinematics.md track.md vehicle_ph.md aero_venturi.md hysteresis.md guarantees.md attribution.md nondim.md
│   ├── registers/ data.yaml licenses.yaml observability.md identifiability.md
│   ├── adr/  vv_plan.md  env_report.md
├── src/adtfs/
│   ├── config/      schema.py priors.py packs.py hashing.py
│   ├── ingest/      fastf1_raw.py openf1_rest.py motec_csv.py assetto_gym.py synthetic_motec.py schema.py store.py completeness.py
│   ├── track/       registration.py reference_line.py elevation.py kerbs.py roughness.py bumps.py twin.py
│   ├── kinematics/  ct_kalman.py rts_ffbs.py timing.py envelope.py
│   ├── vehicle/     ph_model.py integrators.py tyre.py suspension.py contact.py loads.py
│   ├── aero/        venturi.py front_wing.py body.py closures.py hysteresis.py hazard.py rate_effects.py baselines_maps.py
│   ├── core/        state_layout.py step_numba.py step_torch.py stream.py equivalence.py
│   ├── estimation/  observer_gpb.py ensemble.py calibration.py identifiability.py sensitivity.py
│   ├── lapsim/      qss.py f2f3_synthesis.py
│   ├── events/      detect.py localize.py classify.py attribution.py counterfactual.py porpoising.py plank_wear.py aom_proxy.py
│   ├── optimize/    setup_space.py objectives.py nsga.py robust.py
│   ├── runtime/     bench.py pacing.py nvml_monitor.py duty_cycle.py checkpoint.py gpu_lock.py
│   ├── cfd/         xlb_cases/ warp_lbm_fallback/ openfoam_templates/ postprocess.py digitized/
│   ├── baselines/   gru.py lru.py tcn.py deep_dynamics_style.py xgb_map.py
│   ├── viz/         dashboard/ figures.py loops.py
│   ├── report/      latex/ build.py templating.py
│   └── video/       scenes/ render.py
├── tests/  unit/ property/ equivalence/ integration/ validation/ benchmarks/   (markers: slow gpu data cfd)
├── scripts/ bootstrap.ps1 gate.ps1 fetch_data.py run_campaign.py run_gates.py
├── reports/ gates/ metrics/ figures/        (small, tracked)
├── data/   README.md registry.yaml  raw/ interim/ processed/   (raw..processed git-ignored)
├── artifacts/                               (git-ignored)
└── .github/workflows/ci.yml                 (CPU-only; present locally, not pushed)

## Novelty claims

- To our knowledge, and not found in the prior-art scan: one reduced-order twin that reconstructs virtual ride heights from ~4 Hz public or team kinematics and couples them to an explicit hybrid floor-attachment state (bistable thresholds plus convective relaxation). The coupling sits inside a port-Hamiltonian vehicle model integrated with an energy-exact discrete-gradient scheme, which makes the aerodynamic work per step and per porpoising cycle exactly auditable. Prior art covers only pieces: GK in ground effect (Jacuzzi & Granlund 2020), relay-hysteresis porpoising, Gadola decay maps, and the Bauer et al. minimal model.
- A stall-probability law in which transitions inside the hysteresis band are Rice level-crossing rates of the unresolved gap fluctuation. The fluctuation is computed from the ISO 8608 road PSD through the vehicle transfer function and low-pass filtered by the flow's own separation or reattachment time. This turns the Southampton evidence (unstable high-downforce branch, absorbing stalled branch) into calibrated probabilities with an exact bound-preserving update, and recovers the deterministic relay as a limit.
- A lumped Venturi-diffuser floor model whose parameterization provably conserves mass discretely, never increases total pressure, and makes downforce non-decreasing in the attachment state (stall can only reduce downforce). These are theorems of the model structure, not soft penalties.
- Separation of rate-dependent floor aerodynamics into three first-principles terms mapped to Molina & Zhang's reduced-frequency regimes: an energy-consistent squeeze-flow added mass scaling as 1/h, a squeeze-number pumping modulation, and a bounded boundary-layer lag. This replaces a single lumped GK stall-delay constant.
- Stall thresholds expressed in area-ratio, rake and roll coordinates, so they transfer across F1-2022, F1-2023, F2-2024 and F3-2025 geometry packs. The F1 2022→2023 floor change (+15 mm edge, +10 mm throat) is used as a pre-registered natural-experiment falsification test.
- Causal, setup-actionable explanation of every stall event: an Aumann-Shapley decomposition with a completeness check across load and track channels, counterfactual do-interventions with common random numbers, and a minimal-setup-change search. All run on a structural causal model of track → vehicle → floor → downforce feedback.
- An observability-graded virtual-sensor pipeline (FFBS trajectory sampling, a model-generated tag above Nyquist, identifiability tables per data level). A team-data path uses pushrod strain gauges and laser ride heights, allowed under F2 Art. 8.4, to measure the hysteresis loop directly and turn prior-predictive risk into calibrated detection.

## Risks

- No public F2/F3 ride-height, downforce or stall data exists, so absolute F2/F3 outputs cannot be validated before team data arrives. → Base V&V on twin experiments with known truth, the AssettoCorsaGym F317 ride-height chain, literature nondimensional pattern gates and own CFD. Label every F2/F3 output as prior-predictive with uncertainty. Ship a MoTeC/GPB1 observer path validated on synthetic MoTeC exports.
- The lumped quasi-1D floor model cannot resolve 3D edge-vortex breakdown, the actual stall mechanism, so closures may misplace thresholds or the rake sign. → Put the mechanism in bounded closures in AR/rake/roll coordinates with Kekus-informed sign priors. Run a small 3D LBM 17° bluff-body mechanism test. Keep a Gadola cubic-map + hysteresis baseline and ablations. Promote rungs only through gates.
- The hysteresis may not exist for the F2/F3 floors (F3 built for low ride-height sensitivity, F2 'no porpoising expected'), which inflates false events. → Allow width → 0 and loss → 0 in priors. Report events per lap by pack. Keep no-stall control-lap false-positive gates. Treat F3 as a low-event plausibility check.
- Ride-height parameters (tyre stiffness and growth, packer gaps, CzA split) are unidentifiable at 3.7 Hz. → Propagate priors with Sobol total indices. Publish identifiability tables. Make no point-estimate claims at L-A. Recommend measurements to teams.
- The numba and torch implementations drift apart. → Single equation IDs in docs/theory, an equivalence suite in the fast CI marker (≤1e-9 in float64), and red-team fuzzing on both.
- Windows scheduling jitter breaks max-latency gates; the planning probe showed rare 0.2-0.66 ms outliers. → Loop inside numba, no allocations, high priority, pinned performance core, exclusive benchmark windows, report p99.9/max honestly. A deadline-miss pacing test decides compliance.
- Toolchain friction on Windows: XLB is Linux-only, WSL2 GPU passthrough is untested, no MSVC, and PATH python is 3.11. → Call py -3.13 explicitly. Smoke-test Warp natively. Run XLB in WSL2 with a native Warp D2Q9 fallback. Keep OpenFOAM in Docker exchanging files only. Skip CPU Inductor.
- The GPU campaign throttles under the 78 W cap and an 8 GB VRAM limit. → NVML duty cycling, checkpoint/resume manifests, 2D-first campaign, cap 3D runs at ≤45M cells, GPU file-lock queue.
- Licensing: OpenF1 is NC, FastF1 data rights are unclear, RACECAR is NC, FIA and live-timing content is owned by third parties. → Licence register with research-only flags, no redistribution of raw data, and a commercial path that relies on team-owned data. Legal review is flagged to the user.
- Kerb geometry, kerb use and bump maps are unknown, and they dominate kerb-triggered stall predictions. → Parametric kerb priors (FIM baseline plus wide ranges), probabilistic lateral offset with branch-and-merge, sensitivity analysis, and per-venue epoch tables that team data can update.
- FastF1 or OpenF1 API changes, missing sessions or rate limits stall ingestion. → Pinned versions, one-time bulk cache to Parquet, completeness registry, graceful skip, OpenF1 cross-source fallback.
- Hysteresis discontinuities destroy gradients in calibration and attribution. → Smooth sigmoid basin relaxation with annealing for calibration, attribution on the continuous precursor AR_eff, and multiple shooting segments.
- Parallel agents conflict on shared interfaces or corrupt shared state (numba caches, GPU). → Interfaces frozen at M1, ownership map, per-worktree NUMBA_CACHE_DIR, GPU lock, integrator-only merges, reviewer sign-off.
- Report and video toolchains are absent (no TeX or ffmpeg). → Tectonic from official releases with a Docker texlive fallback. Manim CE through PyAV, which needs no system ffmpeg. Matplotlib animation as a fallback.
- Over-claiming the problem statement figures (100-200 Hz, 16/22 mm, 30% loss). → Contradiction table in the docs and report, scenario pack marked unverified, claim verifier gate G19.

## Honest limitations

- On public data (~3.7 Hz, Nyquist ~1.85 Hz), kerb, bump and porpoising dynamics are not observed. They are generated by the model from track priors, so stall output is a zone-level probability localized to about ±20 m, not sample-accurate detection.
- F2-2024 and F3-2025 absolute ride heights, downforce, thresholds, loss depth and time constants are prior-predictive until team logs with lasers, damper potentiometers or pushrod gauges exist. The 16/22 mm and 30% figures stay unverified what-ifs.
- The conservation guarantees apply to the reduced model's own equations (discrete mass, total pressure, mechanical energy with the aero port). They do not make the model Navier-Stokes-accurate.
- The lumped floor model represents 3D edge-vortex breakdown only phenomenologically through bounded closures. Asymmetric and partial stall is limited to a left/right split plus a front-floor state.
- Laptop CFD is low-Re (about 1e4-1e5 resolved), mostly 2D, with small 3D mechanism runs. It calibrates nondimensional trends and loop shapes, not F2 floor loads at Re about 1e7.
- The only ride-height ground truth before team data is simulator data (AssettoCorsaGym F317 at 25 Hz: an older non-ground-effect F3 car with no stall physics) plus self-generated twins, which carries a risk of circular validation.
- Literature hysteresis evidence is model-scale, quasi-static and specific to certain geometries (no loop at 5-10° diffusers). Whether an F2/F3 floor is bistable at all is an open question the system cannot answer from public data.
- Kerb profiles, kerb use, bump maps and roughness class for each circuit are priors; stall-risk rankings at kerbs are sensitive to them.
- The F2/F3 kinematics are synthesized from a lap simulation on F1-derived track twins, which carries transfer error (rubber, lines, weather) unless public F2/F3 timing or team data constrains it.
- The setup optimizer uses placeholder spring, torsion-bar, packer and damper catalogues until the Dallara user manuals are supplied, so its Pareto fronts illustrate the method rather than giving operational setups.
- Sub-millisecond latency applies to the deterministic streaming kernel on CPU. Ensembles, attribution counterfactuals and optimization run offline, and Windows tail latency cannot be strictly guaranteed.
- The F1 plausibility checks (COTA 2023, Baku 2022, the 2022→2023 natural experiment) are confounded observational evidence, and the public F1 data is limited to non-commercial or research use.


---


# Design: AD-TFS-DE: laptop-scale transient ground-effect CFD data engine distilled into a bifurcation-preserving streaming student [lens: data-engine-first]

## Pitch

No public dataset, sim or open paper contains transient floor-stall hysteresis. Public F1 feeds run at about 3.7 Hz and have no ride height. Sim aero maps are single-valued (F1 22 was built so the diffuser never stalls). The Southampton loop data are quasi-static, model-scale and paywalled. AD-TFS-DE therefore produces its own ground truth and then distils it.

- **CFD data engine.** An in-house GPU lattice-Boltzmann engine on NVIDIA Warp. The body is fixed on the lattice and the ground plane moves analytically (belt, heave and pitch), with interpolated moving-wall boundaries so ride height changes smoothly instead of in whole-cell steps. Esoteric-pull in-place streaming with FP16 storage cuts D3Q27 memory from 233 to 71 bytes per cell, which fits roughly 60–80 M cells in 8 GB.
- **Validation.** The engine must pass a benchmark ladder and then reproduce the Southampton 17° diffuser-body regimes. It runs quasi-static up/down sweeps, bistability hold tests, heave and pitch at several reduced frequencies, and impulse perturbations.
- **Teachers.** Probabilistic POD/latent-dynamics teachers compress hundreds of 2D cases and a few long 3D campaigns. The engine also *measures the attachment state directly* as the reversed-wall-shear fraction of the diffuser.
- **Student.** The teachers are distilled into a tiny student:
  - a contraction-stable bistable attachment state per tunnel, of the form f(X)(X−g) with fold thresholds, convective lag and disturbance-triggered collapse;
  - a floor-load head built on quasi-1D continuity and Bernoulli;
  - a port-Hamiltonian Dallara F2-2024 / F3-2025 ride model with an exact discrete energy balance;
  - inputs from a telemetry-derived track digital twin.
- **Runtime.** The student runs at tens of microseconds per 1 kHz step on one CPU core, and its bounds hold by construction. It localizes stall and bottoming events with honest ±10–25 m uncertainty from public data. It explains each event by interventional Shapley attribution over excitation channels plus a per-event hysteresis cost, and it drives a robust Pareto setup optimizer.

The CFD runs at model-scale Reynolds numbers (Re_W up to about 6e5) while the real floor sits at Re_L ≈ 1e7. That transfer is carried as calibrated nondimensional priors with uncertainty, never as asserted millimetres. The 16/22 mm and 30% figures from the problem statement are test scenarios only.

## Architecture

## 0. Design stance (data-engine-first)
The scarce asset is **ground truth for transient hysteresis**. The verified knowledge base shows:
- Public telemetry is about 3.7 Hz and asynchronous, with no ride-height or acceleration channels.
- There is no public F2/F3 car telemetry.
- Sims make poor stall ground truth: F1 22's diffuser "doesn't stall", and rF2 diffuser maps are single-valued polynomials.
- The only quantitative loop evidence is quasi-static and at model scale: a 17° diffuser body with a b/c band near h/d ≈ 0.17–0.22, C_L ≈ 1.9 vs 1.3–1.45, no loop at 5–10°, and an upper branch that is unstable to disturbances.

AD-TFS-DE therefore **manufactures**, **validates** and **distils** that ground truth. It runs on three planes:

| Plane | Device | Timescale | Products |
|---|---|---|---|
| Data plane | RTX 5070 Laptop (Warp), CPU | hours to weeks (duty-cycled) | CFD campaigns, track twin, synthetic truth |
| Learning plane | GPU (torch 2.8 cu129, bf16 only for NN parts) | minutes to hours | teachers, distilled student, calibration posteriors |
| Streaming plane | CPU (numba; ONNX Runtime CPU parity path) | about 10–100 µs per step | FRH/RRH, floor-gap field, X, loads, P(stall), events, attributions |

Every artifact crossing a plane is versioned. It carries a SHA-256 hash, a data card and a licence tag.

## 1. Block diagram
```
FastF1 3.8.3 (venv-ingest, pandas<3) / OpenF1 REST ─► raw car & pos Parquet (separate streams, int64 ns, measured-mask)
        │                                              └─► completeness ledger
        ├─► Track Digital Twin: x,y,z(s), κ(s), κ_v(s), grade, kerb/bump/roughness layers, surface epoch
        └─► Async continuous-time KF + RTS on [s,v,a,j] + σ   (F1 = kinematic proxy & methodology bench)
F2-2024 / F3-2025 config packs (+F1 packs, validation only) ─► QSS lap synthesis on twin ─► F2/F3 kinematic priors
Team MoTeC/CSV adapter (future) ─► measured RH lasers / damper pots / IMU  (virtual → measured upgrade)

GELBM data engine (Warp kernels; XLB 0.3.2 reference; OpenFOAM ESI URANS cross-check in Docker)
   validation ladder ─► campaigns C1–C6 ─► CFD store (forces, floor Cp maps, reversed-shear fraction X_CFD, vortex metrics)
CFD store ─► Teacher T1 (POD + structured latent-dynamics ensemble) [+ T2 FNO field surrogate for visuals]
Teacher + CFD ─► Distillation (trajectory + loop-metric + X_CFD losses; hard constraints structural) ─► Student
Student = {port-Hamiltonian ride model, bistable attachment states X_L/X_R, quasi-1D floor-load head, bound layers}
Streaming engine (numba, 1 kHz model clock, s-indexed LUTs) ─► outputs + event store
Event store ─► interventional Shapley attribution + hysteresis cost ─► dashboard / report / optimizer / video
```

## 2. Components
| Component | Responsibility | Key technology |
|---|---|---|
| `ingest` | Raw native streams only. Throttle>100 set to NaN. Units ÷10, ÷3.6. Dedup on Date. Speed-vs-position unit and offset checks | FastF1 in an isolated venv, OpenF1 REST at ≤30 req/min, Parquet |
| `track` | Multi-lap reference line, elevation fusion, curvature, kerb/bump/roughness layers per season epoch | scipy splines, TUMFTM (LGPL, data only), FIM kerb baseline, ISO 8608 |
| `kinematics` | Asynchronous KF/RTS on irregular Δt with timing-jitter inflation; constrained projection to envelopes | numpy/numba, Van Loan discretization |
| `lapsim` | QSS lap synthesis for F2/F3 using config-pack priors, calibrated to a few public timing scalars | numpy, torch batch |
| `vehicle` | 4-DOF (public mode) / 7-DOF (team mode) port-Hamiltonian ride model; tyre, packer, plank contact; floor-gap probes | numba discrete-gradient integrator |
| `gelbm` | D2Q9/D3Q27 LBM: KBC or regularized-BGK+Smagorinsky, EDM forcing, moving-ground interpolated BC, momentum exchange, esoteric pull + FP16 | NVIDIA Warp kernels, launched in chunks under the Windows TDR limit |
| `cfdref` | XLB 0.3.2 Warp reference runs; OpenFOAM ESI v2512 URANS 2D cross-checks | XLB (Apache-2.0), Docker container (file exchange only) |
| `teacher` | POD modes of floor Cp; probabilistic structured latent dynamics; optional FNO | torch, neuraloperator (MIT) |
| `student` | Attachment state, branch maps, quasi-1D head, bound layers; numba + ONNX export and parity | torch → weights → numba; torch.onnx dynamo |
| `stream` | Per-sample engine, UKF/ensemble, event detector | numba nogil |
| `explain` | Shapley over excitation groups, hysteresis cost, margin decomposition | batched student rollouts |
| `optimize` | Robust Pareto over the F2/F3 setup catalogue | Warp/numba batch, NSGA-II (pymoo Apache-2.0 or in-house) |
| `deliver` | Self-contained HTML dashboard, Typst PDF report, Manim video | plotly (inline JS), typst (PyPI, Apache-2.0), manim 0.21 (MIT, bundled PyAV) |

## 3. How the four mandate questions are resolved (equations in the math core)
**Q1. Macro telemetry to high-frequency spatial ride heights without sensors.** This is a physics chain, not a regression.
1. Build a **track digital twin** keyed by arc length *s*. Excitation that telemetry cannot observe (kerbs, bumps, roughness, vertical curvature) is taken from priors keyed to *s*, never from the telemetry.
2. Run an **asynchronous KF/RTS** on native 3.7 Hz samples. It yields v(s), a_lon, a_lat = v²κ, a_n = v²κ_v + g cos γ, all with σ.
3. For F2/F3, generate kinematics by **QSS synthesis** on the same twin, because no F2/F3 telemetry exists.
4. Drive a **port-Hamiltonian ride model** with those inputs plus road displacements at each tyre (wheelbase delay L/v). Aero loads are coupled implicitly through the student aero model.
5. Output ride heights at the regulation datum (FRH, RRH; plank-top reference plane) and a **floor-gap field** h(x,y,t) at probe points: left and right tunnel throats, diffuser inlets, plank holes.
6. Propagate parameter and road uncertainty with a 16-member ensemble or UKF. Label content above about 1.85 Hz as *model-generated*.
7. When team logs with lasers arrive, the same observer assimilates them and virtual sensors become measured ones.

**Q2. Memory of separation and re-attachment.** Each floor region has an explicit state X_j ∈ [0,1]. It evolves by a **contraction-stable structured ODE** τ Ẋ = −(X − g(X,u)), in the form f(X)(X−g) with f<0. Here g is a steep sigmoid about a separatrix set by the normalized gap margin between the stall threshold h_s and the re-attach threshold h_s+Δ.
- This gives **rate-independent bistability**: both branches are stable inside the band, as in the Southampton loop.
- It adds **rate-dependent convective lag** τ ∝ L_f/U and a Goman–Khrabrov-style stall delay h_eff = h − τ₂ḣ.
- It adds **disturbance-triggered collapse**, since the literature reports the upper branch is unstable to disturbances.
- It nests Goman–Khrabrov (Δ→0) and relay/Preisach (τ→0, multiple regions) as special cases.
- The exact exponential update keeps X in [0,1] for any Δt.
- The CFD engine *observes* X directly as 1 − (reversed-shear fraction of the diffuser), so the memory state is supervised, not merely latent.

**Q3. Conservation and physical bounds.** Guarantees are hard, by construction:
- X ∈ [0,1] via a convex-combination update.
- Stall can never increase downforce: C_L = C_L,sep + X·softplus(ΔC_L).
- Front/rear load partition of unity: sigmoid balance.
- Exact mass flux in the quasi-1D floor head, including the squeeze-film term.
- Finite suction below the ideal diffuser recovery ceiling: η ≤ 1.
- Exact discrete energy balance of the mechanical subsystem (discrete-gradient integrator, R ⪰ 0).
- One-sided tyre and plank contact forces.
- Constrained kinematic projections: v ≥ 0, acceleration envelopes per pack.

Navier–Stokes is enforced only in the data engine. There LBM collision conserves mass and momentum locally, and residuals are gated. Section M11 of the math core lists which invariants are exact and which approximate.

**Q4. Isolating stall events and explaining why.**
- Events are hysteresis-aware crossings of the attachment state with a minimum convective persistence, plus plank-contact and model-inferred porpoising classes.
- Each event is localized as an *s*-interval from the kinematic posterior: ±10–25 m in public mode, ±20 ms timing in team mode.
- **Why** is answered by **interventional Shapley attribution**. The student is re-run on the event window with excitation groups switched on or off: static setup, aero squat, braking pitch, roll, elevation compression, kerb, bump, roughness. Efficiency is exact.
- A **hysteresis cost** compares the event with a memoryless counterfactual, which shows how much downforce was lost *because the floor did not re-attach*.
- A streaming-cheap additive gap-margin decomposition gives the instant explanation.

## 4. Environments and devices
- `.venv` core: Python 3.13, torch 2.8.0+cu129, numba 0.62, onnxruntime 1.22 CPU, pydantic 2, hypothesis, plotly, typst, manim.
- `.venv-ingest`: fastf1==3.8.3 with pandas 2.x. It writes only Parquet.
- `.venv-cfd`: warp-lang 1.17, xlb 0.3.2 with CPU jax, pyvista.
- WSL2 fallback if XLB or Warp fail natively.
- OpenFOAM ESI in Docker. GPL tools exchange files only and are never imported.

GPU jobs are serialized through a file-lock scheduler with NVML throttle monitoring and checkpoint/resume. CPU agents work in parallel.

## Math core

## M1. Frames, symbols, nondimensional groups
Car speed $U$ [m/s], air density $\rho=1.2$ kg/m³, reference area $S$ [m²], dynamic pressure $q=\tfrac12\rho U^2$.

Floor length $L_f$ [m]. Reference gap scale $\ell_{ref}$ [m]:
- Southampton body: $d=W/2$.
- F2/F3: tunnel half-width. This is a prior in the config pack.

Heave $z$ (up positive), pitch $\theta$ (nose-up positive), roll $\varphi$ [rad]. Ride height $h$ [m] is measured at the reference plane (plank top). Clearance is $h-t_{plank}$, with $t_{plank}=5$ mm for F2/F3.

| Group | Definition | Role |
|---|---|---|
| Normalized gap | $\hat h=h/\ell_{ref}$ | threshold coordinate (literature loop at $h/d\approx0.17$–$0.22$ for 17°) |
| Diffuser scaling | $h/(\ell_{ref}\,\theta_d)$ | max downforce at about 0.7 across angles |
| Reduced frequency | $k=\pi f L_f/U$ | quasi-steady, incidence and added-mass regimes |
| Reduced heave rate | $\dot h/U$ | rate-dependent lag |
| Convective time | $\hat t=tU/L_f$ | time constants $\tau=c\,L_f/U$ |
| Reynolds | $Re_W=UW/\nu$, $Re_L=UL/\nu$ | CFD $\le 6\times10^5$ vs F2 about $10^7$ (explicit gap) |
| Effective diffuser angle | $\theta_{eff}=\theta_d+\alpha_{rake}$, $\alpha_{rake}=(h_r-h_f)/L_{wb}$ | rake lowers the critical height |
| Area ratio | $AR=A_{exit}/A_{throat}$ | ideal recovery $1-AR^{-2}$ |
| Load ratio | $\lambda_a=qSC_L/(mg)$ | aero squat severity |
| Aero stiffness ratio | $\Pi_k=-(\partial D/\partial h)/k_{heave}$ | porpoising susceptibility |
| Lattice Mach | $Ma=u_{lat}/c_s$ | kept ≤ 0.1 |

## M2. Track twin and kinematic estimator
The reference line $\mathbf r(s)=[x,y,z](s)$ is a periodic smoothing spline fused from many laps. From it:

$$\kappa=\frac{x'y''-y'x''}{(x'^2+y'^2)^{3/2}},\qquad \gamma=\arctan z',\qquad \kappa_v=\frac{z''}{(1+z'^2)^{3/2}}$$

The per-lap state is $\mathbf x=[s,v,a,j]^\top$ with $\dot s=v$, $\dot v=a$, $\dot a=j$, $\dot j=-j/\tau_j+w$ (Singer model). It is discretized exactly on irregular $\Delta t_k$ by the Van Loan method.

Measurements at native timestamps:
- Speed: $y_v=v+\epsilon$ with $\sigma_v^2=(0.278/\sqrt{12})^2+(a\,\sigma_t)^2$ and $\sigma_t\in[20,50]$ ms.
- Position: $y_s=\Pi_{ref}(\mathbf p_k)+\epsilon$ with $\sigma_s^2=\sigma_{GPS}^2+(v\sigma_t)^2$.

An RTS smoother produces the posterior on a uniform grid. Derived signals:

$$a_{lat}=v^2\kappa,\qquad a_n=v^2\kappa_v+g\cos\gamma,\qquad a_{lon}=a$$

The posterior is projected onto $v\ge0$ and $a\in[a_{min},a_{max}]$ (F3 pack: $|a_{lat}|\lesssim2.6g$, braking $\gtrsim-1.9g$, with margins).

## M3. Road excitation (keyed by $s$, per wheel track)
Front and rear wheels see the road at $s_f=s+x_f$ and $s_r=s-x_r$, which creates the wheelbase delay. Road height:

$$z_{road}=z_{kerb}+\sum_k b_k+z_{rough}$$

- **Kerbs:** square or triangle wave, amplitude $A\in[25,100]$ mm (FIM ±25 mm verified baseline), block pitch 0.8 m, 12 m ramps. They are weighted by $P_{kerb}(s)$ from the lateral posterior.
- **Localized bumps:** $b_k=\tfrac{A_k}{2}(1-\cos\tfrac{2\pi(s-s_k)}{L_k})$ on $[s_k,s_k+L_k]$.
- **Roughness:** PSD $G_d(n)=G_d(n_0)(n/n_0)^{-w}$ with $n_0=0.1$ cyc/m, $G_d(n_0)\in[1,32]\times10^{-6}$ m³ (class A), $w\sim U(2,3.2)$.

## M4. Ride model (port-Hamiltonian)
Coordinates are $\mathbf q=[z,\theta,(\varphi),z_{u,i}]$ (4-DOF public mode, 7-DOF team mode) and momenta $\mathbf p=M\dot{\mathbf q}$.

Deflections:
- Suspension: $\delta_{s,i}=z+x_i\theta+y_i\varphi-z_{u,i}$
- Tyre: $\delta_{t,i}=z_{u,i}-z_{road,i}$

Energy:

$$H=\tfrac12\mathbf p^\top M^{-1}\mathbf p+\sum_i V_{s,i}(\delta_{s,i})+\sum_i V_{t,i}(\delta_{t,i})+\sum m\,g_n(s)\,z$$

with $g_n=g\cos\gamma+v^2\kappa_v$. Force laws:
- Spring with packer (compression $\delta<0$): $F_s=k_w\delta-k_p\max(0,-\delta-g_p)$, with the wheel rate and packer gap taken from the catalogue.
- Tyre: $F_t=k_t(v,p)\max(0,-\delta_t+\delta_{t0})\ge0$, with $k_t=k_{t0}+a_pp+b_vv^2$ and radius growth $R(v)=R_0+c_vv^2$.
- Dampers: piecewise-linear $c(\dot\delta)$, giving dissipation $R\succeq0$.

Dynamics and power balance:

$$\dot{\mathbf x}=(J-R)\nabla H+G\mathbf u,\qquad \dot H=-\nabla H^\top R\nabla H+\mathbf y^\top\mathbf u$$

The inputs $\mathbf u=[D_f,D_r,F_D z_D,\;m a_{lon}h_{cg}(1-\epsilon_{ad}),\;m a_{lat}h_{rc},\;\dot z_{road}]$ include anti-dive and anti-squat fractions.

**Discrete gradient (Gonzalez):**

$$\mathbf x_{k+1}=\mathbf x_k+\Delta t\,(J-\bar R)\,\bar\nabla H(\mathbf x_k,\mathbf x_{k+1})+\Delta t\,G\bar{\mathbf u}$$

$$\Rightarrow\; H_{k+1}-H_k=-\Delta t\,\bar\nabla H^\top\bar R\,\bar\nabla H+\Delta t\,\bar{\mathbf y}^\top\bar{\mathbf u}$$

This energy balance is exact. The piecewise-quadratic potentials give a closed-form $\bar\nabla H$. The step uses 3 fixed Newton iterations with the residual logged.

**Plank contact:** $F_c=k_c\max(0,\delta_{db}-h_{plank})$, with $k_c$ prior about $10^6$ N/m after a dead band. Wear proxy: $E_c=\int F_c|\dot h|\,dt$.

**Floor-gap field** at probe points $(x_p,y_p)$:

$$h_p(t)=h_{0,p}+z+x_p\theta+y_p\varphi-z_{road}(s+x_p,y_p)$$

## M5. Aero model
Downforce and balance:

$$D=qS\Big[C_{L,sep}(\hat h_f,\hat h_r,\hat\varphi)+\sum_j w_jX_j\,\Delta C_{L,j}\Big],\qquad \Delta C_{L,j}=\mathrm{softplus}(\cdot)\ge0$$

$$AB=AB_{min}+(AB_{max}-AB_{min})\,\sigma(\cdot),\qquad D_f=AB\,D,\quad D_r=(1-AB)\,D$$

The branch maps start from the Gadola 10-term bivariate cubic in $(FRH,RRH)$ as a prior, plus a bounded monotone residual fitted to the CFD and teacher branches.

**Quasi-1D conservation head** (per tunnel; floor-suction component). Continuity with gap $h(x,t)$ and width $b(x)$:

$$\partial_t(bh)+\partial_x(bhu)=0\;\Rightarrow\;Q(x,t)=Q_t(t)-\int_{x_t}^{x}b\,\partial_th\,dx'$$

The squeeze-film flux is exact. With inlet loss $K\ge0$, diffuser efficiency $\eta\in[0,1]$ and base pressure $C_{p,b}\le0$:

$$\bar u_t^2=\frac{1-C_{p,b}}{(1+K)-\eta(1-AR^{-2})},\qquad C_{p,t}=1-(1+K)\bar u_t^2$$

The attachment state sets the efficiency: $\eta_j=\eta_{sep}+X_j(\eta_{att}-\eta_{sep})$ with $0\le\eta_{sep}\le\eta_{att}\le1$. The denominator is at least $1+K-(1-AR^{-2})>0$, so suction stays finite. Recovery never exceeds the ideal $1-AR^{-2}$.

The head supplies structured features. Final loads are the branch maps times a tanh-bounded correction. An ablation decides how much weight the head gets.

## M6. Attachment state (student core)
For each region $j\in\{L,R\}$:

$$h_{eff,j}=h_j-\tau_2\dot h_j,\quad \tau_2=c_2\tfrac{L_f}{U},\;c_2\in[0,4]$$

$$\Delta_j=\mathrm{softplus}(\delta_j)+\epsilon_\Delta\quad(\text{width may shrink toward }0)$$

$$h_{s,j}=\ell_{ref}\big[\hat h_{s0}-\beta_\alpha\alpha_{rake}-\beta_\varphi\hat\varphi_j+\beta_U\ln(Re/Re_0)\big]$$

The coefficients $\beta$ are sign-constrained. The thresholds sit at $h_s$ and $h_s+\Delta$.

$$\xi_j=\frac{h_{eff,j}-h_{s,j}}{\Delta_j},\qquad s_j=\mathrm{clip}\Big(1-\xi_j+\gamma\frac{D_j}{1+D_j}+\kappa_{LR}(X_j-X_{k}),-\tfrac12,\tfrac32\Big)$$

$$g_j=\sigma\big(\beta(X_j-s_j)\big),\;\beta\ge6,\qquad \dot X_j=-\frac{X_j-g_j}{\tau_j},\qquad \tau_j=c_{st|ra}\frac{L_f}{U},\;c\in[1,8]$$

Here $D_j$ is the band-passed (5–60 Hz) RMS of $\ddot h_j$ over an exponential window. The prior on $c$ is centred on 4.24, the Goman–Khrabrov time constant of Ayancik & Mulleners.

This is the Griss Salas & King form $F=f(X)(X-g)$ with $f=-1/\tau<0$. Equilibria satisfy $X^*=g(X^*)$ and are stable iff $\partial_Xg<1$.
- Inside the band, $\partial_Xg(s)=\beta/4>1$ makes the middle root unstable, so the model is bistable.
- For $\xi\ge1$, $g\approx1$: re-attach.
- For $\xi\le0$, $g\approx0$: stall.

**Limits:**
- $\Delta\to0$ gives Goman–Khrabrov: $\tau_1\dot X+X=X_0(h-\tau_2\dot h)$, a rate-only loop.
- $\tau\to0$ gives a relay with thresholds $h_s$ and $h_s+\Delta$.
- Many regions with distributed thresholds give a discrete Preisach model.

**Exact update:**

$$X_{k+1}=g_k+(X_k-g_k)\,e^{-\Delta t/\tau_k}\in[0,1]$$

**Initialization:** with unknown history inside the band, set $X_0=0$ (the literature reports the tunnel always settles on the low branch).

Stalled-branch buffeting is an OU process in $C_L$ with an $St\approx0.2$ band. It is used only for uncertainty and leaves the mean unchanged.

## M7. Data engine (lattice Boltzmann)
$$f_i(\mathbf x+\mathbf c_i\Delta t,t+\Delta t)=f_i+\Omega_i(f)+F_i,\qquad \rho=\sum f_i,\;\rho\mathbf u=\sum\mathbf c_if_i+\tfrac12\mathbf F\Delta t,\qquad \nu=c_s^2(\tau-\tfrac12)\Delta t$$

- **Collision:** KBC on D2Q9/D3Q27. Fallback: regularized BGK with $\nu_t=(C_s\Delta)^2|\bar S|$.
- **Forcing (exact difference method):** $F_i=f_i^{eq}(\rho,\mathbf u+\mathbf F\Delta t/\rho)-f_i^{eq}(\rho,\mathbf u)$.
- **Body-fixed non-inertial frame:** $\mathbf F/\rho=-\mathbf a_0-2\boldsymbol\Omega\times\mathbf u-\dot{\boldsymbol\Omega}\times\mathbf r-\boldsymbol\Omega\times(\boldsymbol\Omega\times\mathbf r)$. For pure heave the uniform term is removed analytically: $\mathbf F_{phys}=\mathbf F_{LBM}+\rho V_b\ddot z\,\hat{\mathbf z}$.

**Moving ground plane.** The plane is $z_g(x,t)=z_{g0}(t)+x\tan\alpha(t)$, and each link's wall fraction $q$ is computed analytically every step. The interpolated moving-wall bounce-back is:

$$q<\tfrac12:\;f_{\bar i}=2qf_i^*(\mathbf x_f)+(1-2q)f_i^*(\mathbf x_f-\mathbf c_i)-2w_i\rho\frac{\mathbf c_i\cdot\mathbf u_w}{c_s^2}$$

$$q\ge\tfrac12:\;f_{\bar i}=\frac{f_i^*}{2q}+\frac{2q-1}{2q}f_{\bar i}^*-\frac{w_i\rho}{q}\frac{\mathbf c_i\cdot\mathbf u_w}{c_s^2}$$

with $\mathbf u_w=(U,-\dot z_g)$ in the body frame. Newly uncovered nodes are refilled with equilibrium at extrapolated $(\rho,\mathbf u)$ plus the neighbouring non-equilibrium part. The mass correction is logged.

**Body.** The body is fixed with precomputed SDF $q$, so there is no re-voxelization noise. Force is by momentum exchange:

$$\mathbf F=\sum_{links}\big[(\mathbf c_i-\mathbf u_w)f_i^*-(\mathbf c_{\bar i}-\mathbf u_w)f_{\bar i}\big]$$

The Galilean-invariant form is used for all moving walls.

**Observed attachment state:** $X_{CFD}=1-A_{\tau_w<0}/A_{diffuser}$ (reversed wall-shear area fraction), plus vortex-core circulation $\Gamma\approx\omega S$.

**Memory per node** (Lehmann 2022):

| Scheme | Formula | D3Q27 | D2Q9 |
|---|---|---|---|
| Two-copy FP32 | $8q+4d+5$ | 233 B | 85 B |
| FP16 storage (or esoteric pull FP32) | $4q+4d+5$ | 125 B | 49 B |
| Esoteric pull + FP16 | $2q+4d+5$ | 71 B | 31 B |

FP16 stores shifted populations $f_i-w_i$.

## M8. Teacher and distillation
**POD:** $C_p(\mathbf x,t)\approx\bar C_p+\sum_{k\le K}a_k(t)\phi_k(\mathbf x)$ with $K\le16$ and at least 99% energy.

**Teacher T1:** an ensemble of $M=5$ latent models, $\dot{\mathbf z}=f_\psi(\mathbf z)\odot(\mathbf z-g_\psi(\mathbf z,\mathbf u))$ with $f_\psi<0$ and latent dimension 8–16. Inputs are $\mathbf u=[\hat h_f,\hat h_r,\dot h/U,\alpha,\hat\varphi,\ln Re]$. Outputs are $a_k$, $C_L$, $C_D$ and $X_{CFD}$.

**Student loss:**

$$\mathcal L=\lambda_1\|C_L^S-C_L^T\|^2+\lambda_2\sum(\hat h^S_{fold}-\hat h^{CFD}_{fold})^2+\lambda_3\frac{|A^S_{loop}(k)-A^T_{loop}(k)|}{A^T_{loop}}+\lambda_4\|C_{L,branch}^S-C_{L,branch}^{CFD}\|^2+\lambda_5\,\mathrm{BCE}(X^S,X_{CFD})$$

Hard constraints are structural, never penalties.

## M9. Observer and uncertainty
The augmented state is $\tilde{\mathbf x}=[\mathbf x_{ride},X_L,X_R,\boldsymbol\vartheta]$, where $\boldsymbol\vartheta$ holds slowly drifting parameters (static ride-height offset, $b_v$, fuel mass) as random walks. The filter is a UKF with $n\approx24$ and $2n+1$ sigma points, or a 16-member ensemble with systematic resampling.
- **Team mode:** laser ride height (with dropout mask), damper pots and IMU as measurements.
- **Public mode:** the kinematic posterior and road layers enter as uncertain inputs, with priors from the config pack.

## M10. Events and attribution
**Stall event:** $\bar X=\sum w_jX_j$ crosses 0.5 downward, $\Delta D/D\ge3\%$, and the state persists at least $L_f/U$. The event ends when $\bar X>0.9$.
- **Bottoming:** $F_c>0$.
- **Porpoising-like:** 3–8 Hz band energy in $z,\theta$ with at least 3 stall cycles, labelled *model-inferred*.

**Localization:** $s_e=s(t_e)$ with $\sigma_{s_e}^2=\sigma_{s,kin}^2+v^2\sigma_{t_e}^2$, reported as a 90% HPD interval.

**Interventional Shapley.** The groups are $G$ = {static setup, aero squat, longitudinal transfer, lateral/roll, elevation $v^2\kappa_v$, kerb, bump, roughness}, so $|G|=8$. Severity is $J=\int_{win}(1-\bar X)\,qS\,\overline{\Delta C_L}\,dt$ [N·s], and $v(S)$ is the severity with only the groups in $S$ active:

$$\phi_g=\sum_{S\subseteq G\setminus g}\frac{|S|!(|G|-|S|-1)!}{|G|!}\big[v(S\cup g)-v(S)\big],\qquad \sum_g\phi_g=v(G)-v(\emptyset)$$

This takes 256 batched rollouts per event.

**Hysteresis cost:** $C_{hyst}=J-J_{\Delta\to0,\tau\to0}$.

**Streaming explanation:** $h_{eff}-h_s=\sum_g\Delta h_g+r_{nl}$, which is exact for the linearized ride model.

## M11. Invariant ledger
| Invariant | Status | Mechanism |
|---|---|---|
| $X\in[0,1]$ | exact | convex exponential update |
| Stall never increases downforce | exact | $\Delta C_L=\mathrm{softplus}\ge0$ |
| $D_f+D_r=D$ | exact | partition of unity |
| Channel mass flux incl. squeeze film | exact (reduced model) | flux-form continuity |
| Suction ≤ ideal recovery, finite | exact | $\eta\le1$ structure |
| Mechanical discrete energy balance | exact to Newton tolerance | discrete gradient, $R\succeq0$ |
| $F_t,F_c\ge0$; $v\ge0$ | exact | one-sided laws, projection |
| LBM local mass/momentum | exact to round-off (closed domain) | collision invariants |
| LBM global mass with moving refill | approximate, gated | logged correction |
| Navier–Stokes in student | approximate | inherited via data only |
| Model-scale → F2 thresholds | approximate, priors | nondimensional transfer + UQ |

## Data strategy

## D1. Principles
1. Only sources from the knowledge base, or data the system generates itself.
2. **Never compute physics on interpolated or merged public samples.** Keep the native car and pos streams, use Date as int64 UTC ns, and keep a per-channel measured/estimated mask of our own. FastF1's Source flag is not trusted.
3. Every dataset has a card: source, licence, SHA-256, units, surface epoch, and known defects.
4. Licence register:
   - OpenF1 (CC BY-NC-SA) and RACECAR (NC): research only.
   - FluidX3D: excluded, non-commercial licence.
   - GPL tools (OpenFOAM, fluidfoam): external, file exchange only.
   - TUMFTM (LGPL): data used unmodified with attribution.
   - Literature figures digitized for internal validation only; never redistributed.

## D2. Public telemetry (F1 as kinematic proxy and methodology bench)
- **FastF1 3.8.3** (MIT code; unofficial data, rights unclear) for 2020+ seasons (1/10 m units documented) at circuits shared with the F2/F3 calendar. Bulk-downloaded once, rate-limited to 200/h Jolpica and 500/h other APIs, into a Parquet store, with a completeness ledger.
- **OpenF1** (2023+, ≤30 req/min) as a cross-check of timestamps and rates from the pandas-3 environment.
- **Reality encoded in all models:** about 3.7 Hz, dt 60–820 ms, car_data on a 40 ms grid, integer km/h, binary brake, no accelerations or ride height, ±10 m lap-overlay error. Nyquist is about 1.85 Hz, and one sample covers about 21 m at 300 km/h.

## D3. Track digital twin (per venue and season)
- **Centreline:** TUMFTM centreline where available, otherwise OSM highway=raceway, refined by similarity plus ICP registration of at least 10–15 clean laps. Resampled to ds = 1–2 m.
- **Elevation:** FastF1 Z averaged over laps and sessions in the *s* domain, with Copernicus GLO-30 as a long-wave prior only. Totals checked against known values (Spa 102.2 m, COTA 41 m). $\kappa_v$ is computed once offline and never differentiated online.
- **Kerbs:** zones seeded from circuit_info corner distances and refined by speed minima. The FIM ±25 mm profile is the baseline, with height prior 25–100 mm. Kerb use is probabilistic, since lateral σ is a few metres at best.
- **Bumps:** hotspots seeded from documented venues and epochs (COTA pre/post 2022, Baku 2022, Las Vegas 2023 drain covers) and learned from repeated same-*s* anomalies.
- **Roughness:** ISO 8608 class A prior, w ∈ [2, 3.2].

## D4. F2/F3 kinematic synthesis
A QSS lap simulation runs on the twin with the F2-2024 and F3-2025 config packs:
- Mass: 788 kg for F2; 722 → 725 kg for F3 by regulation issue. Plus a fuel model.
- Wheelbase: 3135 mm for F2.
- $C_LA$, balance and tyre μ as wide priors.

Calibration uses only a few public scalars from FIA F2/F3 timing pages: fastest lap, sector times and speed trap. They are entered manually with citation and date. The output is a posterior ensemble of v(s) and a(s) per circuit. The F3 envelope (±2.6 g lateral, −1.9 g braking) is a hard check. F1 FastF1 kinematics at the same venue give shape priors (braking points, apex speeds), scaled by the pack. The transfer caveat is logged.

## D5. CFD data engine campaigns (self-generated ground truth)
| ID | Case | Lattice / cells | Protocols | Est. GPU-h |
|---|---|---|---|---|
| C0 | Validation ladder: Ghia cavity, DFG 2D-2, cylinder Re=100, Taylor–Green decay, Couette/Stokes with moving wall at fractional q, sphere (vs XLB) | D2Q9 ≤ 4 M; D3Q27 ≤ 20 M | convergence studies | ≈ 6 |
| C1 | 2D inverted single-element wing over moving ground, c = 200–300 cells | D2Q9 EP-FP16 (31 B) ≈ 6–10 M | h/c 0.05–0.5 up/down sweeps; heave k = 0.02–1.0 | ≈ 25 |
| C2 | Quasi-2D diffuser slab (17°, 10°) | D2Q9 ≈ 8 M | ride-height sweeps, holds, heave, ramps, impulses | ≈ 25 |
| C3 | 3D Southampton-type body: L/W = 4.3, 17° diffuser over ≈ 41% L, endplates, **full width (no symmetry plane, because stall is asymmetric)**, d = W/2 = 50 cells (gap about 10 cells in the band) | D3Q27 EP-FP16 (71 B) ≈ 55–80 M, ≤ 6 GB | quasi-static down/up h/W 0.032–0.19; bistability holds ≥ 100 L/U from both branches at 3 heights; heave k ∈ {0.05, 0.2, 0.6}; impulse perturbations inside the band | ≈ 150 |
| C4 | Same body, 10° control (no loop expected) | as C3 | sweep only | ≈ 40 |
| C5 | 17° with rake ±1° and roll 1–2° | as C3 | sweeps | ≈ 60 |
| C6 | Re ladder at coarse resolution: Re_W 1e4 (resolved), 5e4 (LES), 2e5–6e5 (wall-modelled LES) | D3Q27 ≈ 25 M | sweep | ≈ 40 |
| C7 | OpenFOAM ESI v2512 2D URANS k-ω SST cross-checks | 1–2e5 cells, 10 CPU cores | matched C1/C2 cases | CPU only |

**Tiers.** The MVP is C0 + C1 + C2 + C3 down/up sweep (≈ 120 GPU-h). The full campaign is about 350 GPU-h, which is 4–7 weeks of overnight duty cycling (approved compute).

**Throughput.** It is estimated from memory bandwidth at about 1.5–2.5 k MLUPS for D3Q27 KBC. This is an assumption to be benchmarked at M5. For example, 55 M cells, L = 430 cells and u_lat = 0.05 give about 250 s per L/U.

**Per-case storage:**
- forces every step, decimated;
- floor Cp maps at ≥ 20 samples per L/U;
- $X_{CFD}$ (reversed-shear fraction, per side);
- vortex-core circulation and position;
- probe velocities;
- checkpoints every 15 min (HDF5/Zarr).

Conversion of 3D snapshots to 2D floor maps keeps storage under about 200 GB.

## D6. Ground truth per layer
| Layer | Ground truth | Status |
|---|---|---|
| Kinematics | official lap times; s-closure vs reference length; OpenF1 braking sample (4.0–4.4 g); TracingInsights as a weak baseline only | public, F1 |
| Track elevation / κ_v | known elevation totals; Eau Rouge vertical 1.7–3 g band (sign convention explicit) | documented, F1 venue |
| Ride height (low frequency) | **Truth-Sim twin experiments** (primary, self-generated); AssettoCorsaGym Dallara F317 (CC BY 4.0, 25 Hz SuspensionTravel / CG height, selective download, schema-drift-tolerant loader) | available |
| Ride height (optional, user-assisted) | F1 25 Motion Ex aero heights at a 60 Hz menu rate; iRacing IBT (Dallara F3, SF23) with the 360 Hz shock option | needs user licences and manual sessions; protocol documented |
| Aero map vs ride height (non-hysteretic) | rF2/LMU downforce channels (optional); Gadola GP2 map shape | optional |
| Stall hysteresis | **own CFD (C1–C6)** + digitized Zhang/Toet/Zerihan 2006 Figs. 13/15 and Porcar Fig. 4 (internal) | self-generated + literature |
| Real F2/F3 stall events | none public; team MoTeC with lasers (Izze-class, 770 Hz) needed | future |

## D7. Model-scale → F2/F3 transfer
Thresholds and loops transfer in nondimensional form: $\hat h_s$, $\hat\Delta$, jump $\Delta C_L/C_L$, $c_{st}$, $c_{ra}$, $c_2$, all as functions of $\theta_{eff}$, roll and ln Re.

The F2/F3 millimetres come from:

$$h_s^{mm}=\kappa_h\,\ell_{ref,F2}\,\hat h_s$$

with priors:
- $\kappa_h\sim$ LogNormal(0, 0.35)
- $\ell_{ref,F2}$ over a geometry-informed range
- floor share of downforce ∈ [0.4, 0.7]
- underbody loss fraction ∈ [0.10, 0.40], with width allowed to reach 0
- F3 prior with smaller $\Delta C_L$, reflecting the design's "very low ride height sensitivity"
- F2 prior penalizing porpoising at nominal setups, per design intent

The Re-ladder trend (C6) sets the prior on $\beta_U$. The posterior tightens only with team data. The problem statement's 16/22 mm and 30% are scenario fixtures in tests.

## D8. Truth-Sim (anti-circularity generator)
Synthetic truth is generated with structurally *different* models from the student:
- teacher T1 latent dynamics (not the student cell);
- a 7-DOF model with nonlinear tyres, floor flex, fuel burn, tyre growth and damper hysteresis (Bouc–Wen, parameters within literature constraints);
- stochastic road realizations;
- ±30% parameter misspecification relative to the student's priors.

Truth-Sim output is degraded to public-like streams: asynchronous car/pos at a mean 255/288 ms, 40 ms clock quantization, integer units, binary brake, dropouts and ±σ_t jitter. Team-like variants at 25, 60, 200 Hz and 1 kHz are also produced, with laser dropouts over kerbs. These give the error-versus-rate honesty curve.

## Validation

## V1. CFD numerics (gate before any campaign)
| Gate | Test | Pass criterion |
|---|---|---|
| G1 | Ghia cavity Re=100 / 1000 | $u_{min}$ within 2% (−0.21090 @ y=0.4531; −0.38289 @ y=0.1719), location within 1 cell |
| G2 | DFG 2D-2 (Re=100) | St within 2% of 0.3019; $c_{D,max}$ within 2% of 3.22; $c_{L,max}$ within 5% of 0.986 |
| G3 | Unconfined cylinder Re=100 | St within 3% of 0.164; Cd within 5% of 1.33; Cl' within 10% of 0.33 |
| G4 | Taylor–Green decay | KE decay-rate error < 1%; observed order 1.8–2.2 |
| G5 | Moving wall at fractional q (Couette / Stokes second problem) | profile L2 error < 1%; order ≥ 1.8 in q-sweep |
| G6 | Mass conservation | closed periodic box: $|\Delta M|/M<10^{-6}$ (FP32) over 1e5 steps; moving-ground refill: drift < 1e-4 per heave cycle after correction |
| G7 | Force closure | momentum-exchange force vs control-volume momentum balance within 2% (time-averaged) |
| G8 | Precision | EP-FP16 vs two-copy FP32 on G2/G3 and a 3D sphere: forces within 1%, St within 0.5% |
| G9 | Engine cross-check | gelbm vs XLB 0.3.2 on sphere and cavity: forces within 2% |
| G10 | Grid convergence | 2D ground-effect cases GCI < 5% on mean C_L; 3D three-level trend reported, GCI < 10% or flagged under-resolved |
| G11 | Independent solver | OpenFOAM URANS vs gelbm on 2 matched 2D cases: mean C_L within 15%, St within 10%, onset height within 20% (declared RANS-in-separation caveat) |

## V2. Data-engine physics (literature consistency; reported honestly, not faked)
- **Regimes:** C_L(h) must be non-monotone, with enhancement, plateau and reduction regimes for 17°. The maximum downforce must lie within h/(dθ) ∈ [0.5, 0.9] (literature about 0.7).
- **Loop existence protocol.** Two distinct statistically stationary states at the same h must persist at least 100 L/U when started from the down-sweep and up-sweep checkpoints. Their mean C_L must differ by more than 5× the pooled standard error.
  - **If the loop exists:** band within h/d ∈ [0.12, 0.30], jump 15–45% of body C_L, and the upper branch collapses under an impulse perturbation of ≤ 2% U.
  - **If not reproduced** at the achievable Re, the result is reported and the student prior allows Δ→0. The program continues on lag-only dynamics with literature-informed priors.
- **Control:** the 10° body must show no loop (width < 1 standard error).
- **Rate dependence:** loop area must increase with k at moderate clearance, consistent in trend with Molina & Zhang / Jacuzzi & Granlund.
- **Re ladder:** report the trend of band location with Re_W. Transfer $\beta_U$ is set from it.

## V3. Teacher
- Held-out CFD runs: C_L and C_D R² ≥ 0.95.
- POD with K ≤ 16 captures ≥ 99% energy.
- X_CFD prediction AUROC ≥ 0.95.
- Ensemble calibration: 90% interval coverage 85–95% and NLL below a single model.

## V4. Student (distillation)
| Gate | Criterion |
|---|---|
| S1 hard bounds | 0 violations in 1e7 hypothesis-generated steps: X ∉ [0,1], stall-increases-downforce, NaN/Inf, negative contact force, mechanical discrete energy error > 1e-9 relative |
| S2 quasi-static loop | fold heights within ±0.01 h/d or ±10% of band width; branch C_L RMSE ≤ 5% |
| S3 dynamics (in-distribution k) | C_L(t) nRMSE ≤ 10% vs CFD; loop-area error ≤ 20% |
| S4 OOD k (2× training max) | nRMSE ≤ 20%, zero bound violations |
| S5 X supervision | BCE-calibrated, Brier ≤ 0.08 vs X_CFD |
| S6 parity | numba vs ONNX vs torch ≤ 1e-6 absolute over 1e5 steps |

## V5. Kinematics and twin
- Lap time from the smoothed s(t) within 0.1% of the official time.
- s-closure within 0.2% of reference length.
- Estimated braking peaks on the OpenF1 sample window within the 3.5–5 g band.
- F1 $a_{lat}$ p94 within 45–65 m/s².
- Twin elevation totals within 10% of Spa 102.2 m and COTA 41 m.
- Eau Rouge implied $a_n$ within 1.5–3.2 g at 290–306 km/h.

## V6. Ride-height reconstruction
| Gate | Setting | Criterion |
|---|---|---|
| R1 | Truth-Sim, F2 pack, public-like 3.7 Hz, true parameters | FRH/RRH < 1 Hz RMSE ≤ 2 mm, bias ≤ 1 mm |
| R2 | same, misspecified parameters with priors | 90% interval coverage 85–95%; segment-minimum RH RMSE ≤ 3 mm |
| R3 | Truth-Sim team-like 200 Hz with lasers (dropouts) | broadband RMSE ≤ 1.5 mm |
| R4 | AssettoCorsaGym F317 downsampled to 3.7 Hz | suspension-travel low-frequency R² ≥ 0.7 (provisional until channel semantics verified) |
| R5 | error-vs-rate curve (3.7/10/25/60/200 Hz) | published; monotone improvement |

## V7. Events and attribution
| Gate | Setting | Criterion |
|---|---|---|
| E1 | public mode (Truth-Sim) | stall precision ≥ 0.85, recall ≥ 0.80, localization tolerance ±25 m; bottoming precision ≥ 0.80, recall ≥ 0.70 |
| E2 | team mode 200 Hz | stall precision ≥ 0.95, recall ≥ 0.95, timing tolerance ±20 ms |
| E3 | calibration | P(stall) ECE ≤ 0.05 |
| E4 | attribution (single injected cause) | top-1 group correct ≥ 90%; Shapley efficiency residual < 1e-9 |
| E5 | hysteresis cost | ≥ 0 on memoryless-dominated synthetic cases; matches injected truth within 15% |

## V8. Latency (numba CPU, one thread, 1 kHz model step)
| Gate | Criterion |
|---|---|
| L1 | single member p99 ≤ 50 µs |
| L2 | 16-member ensemble p99 ≤ 0.2 ms, p99.9 ≤ 0.5 ms, max ≤ 1 ms (post-warm-up, ≥ 1e5 samples) |
| L3 | ONNX CPU path p99 ≤ 0.5 ms |
| L4 | whole-lap batch (≈ 1e5 steps × 64 members) ≤ 5 s on GPU or CPU-parallel |

## V9. Plausibility against documented evidence (qualitative, pass/fail)
1. **F1-2022 pack with a decay-map aero:** reproduces porpoising in the 4–7 Hz band with onset in 160–260 km/h when static RH is low; raising RH removes it (Gadola trend).
2. **F2-2024 pack:** no porpoising at nominal legal setups (design intent).
3. **F3-2025 pack:** stall exposure smaller than F2 at equal margin.
4. **COTA 2023 (F1 bench):** plank-contact energy ranks higher than a smooth-venue baseline.
5. **Baku 2022:** elevated model-inferred oscillation on the final sector.
6. **Regulation natural experiment:** F1-2023 floor (+15 mm edge, +10 mm throat) lowers predicted stall exposure vs the 2022 pack on identical kinematics.

All of these are labelled plausibility checks, not validation of stall truth.

## V10. Ablations and baselines (same data, same splits)
**Baselines:**
- B0 quasi-static map (no memory)
- B1 Goman–Khrabrov lag only
- B2 relay only
- B3 GRU black box
- B4 Deep-Dynamics-style GRU + Physics Guard
- B5 TCN
- B6 pure-PyTorch diagonal SSM (LRU-style)
- B7 teacher T1 used directly (latency)

**Student ablations:**
- no disturbance hazard
- no rate term τ₂
- no L/R split
- no convective scaling
- quasi-1D head off
- soft penalties instead of hard structure (count violations)
- EP-FP16 data vs FP32 data

**Metrics:** S2–S4, OOD degradation, bound-violation count, latency p99.

**Expected claim to test:** black boxes match in-distribution but violate bounds or fold structure out of distribution.

## V11. Out-of-distribution tests
- held-out reduced frequencies
- held-out rake and roll
- held-out diffuser angle (train 10/17°, test 15°)
- held-out Re level
- held-out circuits
- telemetry degradation (2× jitter, 20% dropouts)
- F3 pack with F2-trained student
- setup extrapolation beyond the catalogue (must flag, not predict silently)

## V12. Deliverables acceptance
- **Dashboard:** single HTML file ≤ 15 MB, no network requests, loads offline, includes all 4 required views.
- **Report:** Typst PDF builds reproducibly from `make report`; every number traceable to an artifact hash.
- **Video:** 1080p, only self-generated visuals, reproducible build.
- **Optimizer:** Pareto front with 90% bands, validated against 20 re-simulated fronts (hypervolume within 5%).

## Real-time

## R1. What "sub-millisecond per sample" means here
Public telemetry arrives about every 270 ms, so latency is not the bottleneck when replaying public data. The binding case is a **1 kHz model clock**, used by the internal integrator and by team loggers at 100–1000 Hz. That clock is the unit of the latency budget. Team logs at 200 Hz run 5 substeps per sample.

## R2. Streaming path (default: CPU, numba)
- **Kernel.** `@njit(cache=True, fastmath=False, nogil=True)` with signature `step(state[:,:], inp[:], lut_row[:], params[:], out[:,:])`. The GIL is released and the kernel uses a single thread. It is pinned via `NUMBA_NUM_THREADS=1` and `torch.set_num_threads(1)` to avoid oversubscription.
- **State per member (float64, contiguous):**

| Block | Size |
|---|---|
| 4-DOF ride: z, θ, z_uf, z_ur + momenta (public mode) | 8 (14 in 7-DOF team mode) |
| X_L, X_R | 2 |
| ḣ filters L/R | 2 |
| disturbance RMS filters L/R | 2 |
| slow parameters (static RH offset, b_v, fuel) | 3 |
| causal KF [s, v, a, j] (streaming variant of the RTS) | 4 |

  That is about 21 floats. A 16-member ensemble uses 336 floats plus about 150 parameters, which fits in L1 cache.
- **Integrators:**
  - Ride: discrete-gradient implicit step with 3 fixed Newton iterations, closed form for piecewise quadratics.
  - Attachment: exact exponential update.
  - Filters: exact first-order discretization.

  With no adaptive steps, cost per step is deterministic.
- **LUTs.** Track quantities are precomputed per venue and epoch on a 1 m s-grid: κ, κ_v, grade, kerb params, bump map and a roughness realization. Linear interpolation is O(1). Wheelbase delay uses a ring buffer of $z_{road}$ at the front axle.
- **Precision.** float64 throughout the kernel (cost negligible; avoids stiffness and threshold rounding issues). The learned maps g, branch residuals and the balance sigmoid are exported as tiny MLPs (2×16, SiLU) with baked weights, hand-unrolled in numba.
- **Aero coupling.** Downforce depends on RH, and RH depends on downforce. The step solves this implicitly inside the same Newton loop, with no separate fixed-point iteration.
- **Estimated cost** (an assumption to measure): single member about 5–20 µs; 16 members about 80–300 µs.

## R3. Parity and deployment paths
- **ONNX:** a single-step cell with explicit state I/O and no Loop/Scan/If, exported via `torch.onnx.export(dynamo=True)` (the 2.8 exporter with `dynamo=True`). Run on ORT CPU with intra_op=1 and bounded spinning, as a portable parity reference. The GPU ORT CUDA-graph path is not used because of the CUDA 12/13 DLL-mixing risk.
- **Torch reference:** used for training and gradient checks. TorchScript is not used (deprecated).
- **Parity gate:** ≤ 1e-6 absolute across all three paths.

## R4. GPU batch path (optimizer, attribution, ensembles, whole-season replay)
- **Warp kernels,** one thread per (setup, member, lap). The time loop is inside the kernel, launched in chunks of ≤ 250 steps so each launch stays well under the Windows WDDM TDR limit of about 2 s. The alternative is numba `prange` over members on 10 physical cores.
- Attribution uses 256 rollouts per event, batched. A 4 s window at 1 kHz is about 1e6 member-steps, done in milliseconds on GPU.
- The LBM engine uses the same chunked-launch discipline: one LBM step is about 25–60 ms on 55–80 M cells.

## R5. Latency measurement harness (`bench/latency.py`)
1. **Warm-up:** ≥ 2,000 steps plus JIT cache load; discard.
2. **Timing:** `time.perf_counter_ns()` around each step with no allocation inside the loop. Collect ≥ 1e5 samples per configuration.
3. **Report:** p50, p90, p99, p99.9, max, jitter and a histogram.
4. **Metadata:** CPU model, power mode (AC vs battery), Windows power plan, timer resolution (`time.get_clock_info`), process priority (psutil HIGH_PRIORITY_CLASS), background load, numba version.
5. **GPU runs:** also log NVML temperature, power and clock-event reasons, and **reject runs with SwPowerCap or HwThermalSlowdown active**. Call `torch.cuda.synchronize()` or `wp.synchronize()` before stop stamps.
6. **Pacing:** a replay at 1 kHz measures both compute latency and deadline-miss rate (target 0 misses at p99.9).
7. **CI:** latency is advisory only (shared runners); the gate runs locally at each milestone.

## R6. Thermal and memory practice (training and CFD)
- `set_per_process_memory_fraction(0.8)`; peak memory logged per epoch.
- bf16 autocast only for neural blocks. Physics residuals and thresholds stay in float32/64.
- NVML poll every 30–60 s. A duty-cycle controller pauses when HwThermalSlowdown is sustained for > 60 s. Checkpoints every 15 min and on SIGINT. GPU jobs are serialized through a lock queue.

## Roadmap

## Milestones, gates and commit points
Commits are local only, one per validated milestone. **No push** until the user asks.

| # | Milestone | Scope | Acceptance gate | Commit message (prefix) | Parallel lanes |
|---|---|---|---|---|---|
| M0 | Bootstrap | Git history based on origin/main (see orchestration); `pyproject` (src layout); three venvs; uv installed; licence register; ADR-000..004; CI skeleton (CPU-only, `-m "not gpu"`); GPU smoke test (warp-lang on sm_120 natively, XLB import, torch CUDA) | `pytest -q` green; smoke JSON archived; decision recorded on XLB native vs WSL2 | `chore(bootstrap): ...` | 1 (sequential) |
| M1 | Foundations | Units/frames lib; config packs F2-2024, F3-2025 (primary), F1-2022/2023+ (validation) with prior ranges and KB citation IDs; time-series schema; dataset cards; hypothesis strategies | schema and unit property tests; every pack field carries a prior and provenance | `feat(config): ...` | 2 |
| M2 | Ingestion + track twin | FastF1/OpenF1 raw stores; unit and offset checks; reference lines for ≥ 6 shared F1/F2 venues; elevation, κ, κ_v; kerb/bump/roughness layers; MoTeC/CSV adapter; AssettoCorsaGym F317 loader | V5 twin gates; completeness ledger; no interpolated sample used in physics (static check) | `feat(ingest,track): ...` | 4 |
| M3 | Kinematics + F2/F3 synthesis | Async KF/RTS; constraint projection; QSS lap sim; calibration to public F2/F3 scalars | V5 kinematics gates; F3 envelope checks | `feat(kinematics,lapsim): ...` | 2 |
| M4 | Vehicle + Truth-Sim | 4/7-DOF pH model, discrete gradient, contact; UKF/ensemble; Truth-Sim generator and telemetry degrader; plausibility V9.1–2 with decay-map aero | energy balance ≤ 1e-9; R1–R3 on decay-map aero; V9.1 trend reproduced | `feat(vehicle,truthsim): ...` | 3 |
| M5 | GELBM core + ladder | Warp D2Q9/D3Q27 kernels (two-copy FP32 → FP16 → esoteric pull), KBC/RBGK-LES, EDM forcing, moving-ground interpolated BC, refill, momentum exchange, checkpointing, NVML duty cycling; XLB reference runs; throughput benchmark | G1–G9 pass; measured MLUPS and max cells recorded; campaign plan re-sized from measurements | `feat(gelbm): ...` | 3 (one GPU user at a time) |
| M6 | Campaigns (long-running, background) | C1, C2, then C3 MVP, then C4–C6; C7 OpenFOAM in Docker; dataset cards | G10–G11; V2 protocol executed and results recorded (loop found or not) | `data(cfd): campaign Cx ...` per campaign | GPU queue + 2 CPU lanes |
| M7 | Teachers | POD; T1 ensemble; optional T2 FNO for visuals | V3 | `feat(teacher): ...` | 2 |
| M8 | Student distillation | Attachment model, branch maps, quasi-1D head, bound layers; numba + ONNX export; latency harness | S1–S6, L1–L3 | `feat(student): ...` | 3 |
| M9 | Coupled AD-TFS | Streaming engine, observer, event detector, attribution, hysteresis cost; F2/F3 transfer priors; F1 bench runs | R1–R5, E1–E5, V9, V11 | `feat(stream,explain): ...` | 3 |
| M10 | Setup optimizer | Catalogue-bounded decision space; robust objectives (mean downforce or lap-time proxy vs CVaR stall exposure); NSGA-II; memoryless-map comparison | V12 optimizer gate; baseline comparison documented | `feat(optimize): ...` | 2 |
| M11 | Deliverables | Dashboard HTML (track map by P(stall), RH traces, loops, event table); Typst report; Manim video | V12; completeness critic sign-off | `docs(deliverables): ...` | 3 |
| M12 | Hardening + V&V release | Bug hunts until dry; adversarial physics review; ablations/baselines V10; final V&V report; tag `v1.0.0-local` | all gates green or documented waivers with rationale | `release: v1.0.0-local ...` | 4 |

## Critical path and calendar (estimates)
- **Critical path:** M0 → M1 → M5 → M6 (C3 MVP) → M7 → M8 → M9.
- M2–M4 run in parallel with M5–M6, so CPU lanes never wait on the GPU.
- **Agent effort:** about 25–40 agent-days total.
- **GPU calendar:** about 120 GPU-h (MVP) to about 350 GPU-h (full) of duty-cycled overnight use.
- **Fallback if M6 finds no loop at the achievable Re:** the student ships with literature-informed priors (width allowed to reach 0), and the report states this prominently.
- **Early de-risking at M5:** if esoteric pull + interpolated BC proves infeasible, fall back to two-copy FP16 (125 B/cell D3Q27, about 45 M cells) and shrink C3 to d = 40 cells.

## Critical Files for Implementation
Planned paths; none exist yet (greenfield):
- <home>\Documents\GitHub\ground-effect-floor-stall-problem-statement-main\src\adtfs\gelbm\kernels_d3q27.py
- <home>\Documents\GitHub\ground-effect-floor-stall-problem-statement-main\src\adtfs\gelbm\boundaries\moving_ground.py
- <home>\Documents\GitHub\ground-effect-floor-stall-problem-statement-main\src\adtfs\student\attachment.py
- <home>\Documents\GitHub\ground-effect-floor-stall-problem-statement-main\src\adtfs\vehicle\ride_ph.py
- <home>\Documents\GitHub\ground-effect-floor-stall-problem-statement-main\src\adtfs\stream\engine.py
- <home>\Documents\GitHub\ground-effect-floor-stall-problem-statement-main\configs\vehicles\f2_2024.yaml

## Orchestration

## O1. Git bootstrap (M0, single agent)
Target remote: private repo `alvarovaqueroserantes/ground-effect-floor-stall-problem-statement`, branch `main`, containing only README.md. The global gh/git account is not switched.

1. `git init -b main`, then `git config core.longpaths true`.
2. `git remote add origin https://github.com/alvarovaqueroserantes/ground-effect-floor-stall-problem-statement.git`
3. Run one scoped fetch through a per-command credential helper, so the token never touches global config:
   `git -c credential.helper= -c "credential.helper=!f(){ echo username=x-access-token; echo password=$(gh auth token --user alvarovaqueroserantes); }; f" fetch origin main`
4. `git reset origin/main` (mixed; working tree untouched), then `git checkout -- README.md`. Local commits now fast-forward from the remote's Initial commit.
5. `instructions.md` and `sources.md` are committed under `docs/problem/`. The empty file `Dimensionless` (0 bytes, likely accidental) goes into `.git/info/exclude` pending user confirmation.
6. Never push. A pre-push hook aborts with "push requires explicit user approval".

Every commit message ends with the attribution line required by the session.

## O2. Roles
| Role | Count | Duties |
|---|---|---|
| Orchestrator | 1 | Owns the roadmap, dependency DAG, integration branch, GPU queue and milestone gates; only role that commits to `main` |
| Lane implementers | 2–4 per milestone | Each works in its own git worktree and branch, with tests first |
| GPU campaign runner | 1 (exclusive GPU lock) | Runs LBM/teacher jobs; checkpoint/resume; NVML duty cycling; posts results to the artifact store |
| Adversarial physics reviewer | 2 (independent) | Checks units, sign conventions (RH datum, SAE vs body axes), nondimensional scaling, conservation ledger, causality leakage, Re-transfer claims, overclaiming |
| Test/bug hunter | 2 | Hypothesis fuzzing, mutation testing on physics kernels, differential tests (numba vs ONNX vs torch; gelbm vs XLB) |
| Completeness critic | 1 | Maps requirements (Q1–Q4, user decisions 1–6, deliverables a–d) to evidence (artifact hash, test, doc section); blocks release on gaps |
| Licence/provenance auditor | 1 (part-time) | Licence register and dataset cards; flags NC/GPL contamination |

## O3. Worktrees and lanes
- **Location:** `<home>\Documents\GitHub\adtfs-wt\<milestone>-<lane>` (short path), created with `git worktree add <path> -b lane/<milestone>-<lane> main`.
- **Lanes per milestone:**
  - M2: ingest-fastf1, ingest-openf1-motec, track-geometry, track-excitation
  - M4: vehicle-ph, truthsim, observer
  - M5: kernels-core, boundaries-forcing, validation-ladder
  - M8: attachment-model, aero-heads, export-bench
  - M9: stream-engine, events-attribution, transfer-calibration
  - M11: dashboard, report, video
- **Interfaces first.** The orchestrator commits typed Protocols and pydantic schemas (`src/adtfs/interfaces/`) plus golden fixtures before fan-out, so lanes integrate against contracts.
- **GPU exclusivity.** A lock file `artifacts/.gpu.lock` holds job id, PID and start time. Only the campaign-runner lane acquires it. Other lanes use CPU or tiny CPU fallbacks in tests.

## O4. Test-gated integration protocol
1. **Lane done** when `pytest -m "not gpu and not slow"` is green in the worktree, ruff and mypy are clean, and lane-specific gates pass (e.g., G1–G9 for the kernels lane with the gpu marker, run by the GPU runner).
2. **Rebase and merge.** The lane rebases on `main`; the orchestrator runs the full suite plus contract tests in a clean worktree; fast-forward merge only.
3. **Milestone gate.** The orchestrator runs the milestone's gate script (`scripts/gates/Mx.py`) and writes `reports/gates/Mx.json` (metrics, thresholds, artifact hashes). Commit only on pass.
4. **Waivers** require a written rationale in `docs/adr/`, reviewer approval and a visible flag in the report.

## O5. Adversarial physics-review loop (per milestone M4–M10)
1. Two reviewers independently receive the diff, gate report and ledger. Each must produce ≥ 1 falsification attempt, e.g.:
   - flip a sign convention and check tests fail;
   - inject non-physical inputs (negative U, h < 0, dt jitter spikes);
   - check dimensional homogeneity with a units fuzzer;
   - try to create energy in the pH integrator;
   - check the streaming path uses no future samples (causality test feeds truncated futures and compares).
2. Findings are triaged Critical / Major / Minor. The implementer fixes, adds a regression test, and review repeats.
3. **Exit** when both reviewers report no Critical/Major findings in a round.
4. Claims in docs, report and dashboard are cross-checked against the knowledge-base verdicts. Anything tagged unverifiable or refuted must not appear as fact.

## O6. Loop-until-dry bug hunts (M8, M9, M12)
- Each round: hypothesis property suites with increased example counts; mutation testing on `student/`, `vehicle/`, `gelbm/boundaries` (mutmut or cosmic-ray, CPU); differential tests; long-rollout soak (1e7 steps) for NaN/drift; Windows-specific checks (paths, TDR chunking, timer resolution).
- **Stop** after two consecutive rounds with no new defect and a mutation score ≥ 80% on the core kernels.

## O7. Completeness critic (continuous, blocking at M11/M12)
- Maintains `docs/traceability.md`: requirement → design section → code module → test id → gate metric → artifact hash.
- Required coverage:
  - the four mandate questions;
  - latency claims backed by bench JSON;
  - every uncertain parameter has a prior and is calibrated or propagated;
  - every data source has licence and provenance;
  - all four deliverables;
  - English-only artifacts (a language lint over docs, comments and commits).

## O8. Long-running campaign management
- Campaigns run as resumable jobs: `adtfs-cfd run configs/campaigns/C3.yaml`, with a checkpoint every 15 min and a manifest of completed protocol segments.
- The runner posts progress to `reports/campaigns/*.json`. The orchestrator re-plans if measured MLUPS diverges > 30% from the estimate.
- Thermal policy: pause on sustained HwThermalSlowdown; prefer AC power and night hours; log every NVML clock-event reason.

## O9. Human checkpoints (not decided by agents)
1. Confirm handling of the empty `Dimensionless` file.
2. Legal/licence stance before any commercial use of FastF1/OpenF1-derived artifacts.
3. Optional user-recorded F1 25 / iRacing validation sessions (protocol in `docs/validation/sim_recording.md`).
4. Explicit instruction before any `git push` or Artifact publication of the dashboard.

## Repository layout

ground-effect-floor-stall-problem-statement/        (local git; based on origin/main; no push)
├── README.md
├── pyproject.toml                    # src layout; extras: core, cfd, ingest, deliver; pytest markers gpu/slow
├── uv.lock
├── LICENSES.md                        # licence register (allowed / reference-only / excluded)
├── .github/workflows/ci.yml           # ubuntu-latest CPU-only: ruff, mypy, pytest -m "not gpu and not slow"
├── configs/
│   ├── vehicles/{f2_2024,f3_2025,f1_2022,f1_2023plus}.yaml   # priors + provenance ids + regulation issue
│   ├── tracks/<venue>/<season>.yaml   # surface epoch, kerb zones, bump seeds
│   ├── campaigns/{C0..C7}.yaml        # LBM/URANS case definitions and budgets
│   └── runtime/{stream,bench}.yaml
├── src/adtfs/
│   ├── interfaces/                    # Protocols + pydantic schemas (contracts first)
│   ├── units/                         # frames, sign conventions, unit checks
│   ├── ingest/{fastf1_export.py,openf1_client.py,motec_csv.py,acgym_loader.py,schema.py}
│   ├── track/{reference_line.py,elevation.py,curvature.py,kerbs.py,roughness.py,bumps.py,twin.py}
│   ├── kinematics/{async_kf.py,rts.py,constraints.py}
│   ├── lapsim/{qss.py,calibrate.py}
│   ├── vehicle/{ride_ph.py,discrete_gradient.py,tyre.py,contact.py,floor_probes.py,observer_ukf.py,ensemble.py}
│   ├── truthsim/{generator.py,degrade.py}
│   ├── gelbm/
│   │   ├── lattices.py  collision_kbc.py  collision_rbgk_les.py  forcing_edm.py
│   │   ├── kernels_d2q9.py  kernels_d3q27.py  streaming_esoteric.py  precision_fp16.py
│   │   ├── boundaries/{moving_ground.py,body_ibb.py,inlet_outlet.py,refill.py}
│   │   ├── forces_mem.py  diagnostics.py  checkpoint.py  duty_cycle_nvml.py  runner.py
│   │   └── geometry/{southampton_body.py,wing2d.py,sdf.py}
│   ├── cfdref/{xlb_cases.py,openfoam_cases.py,io_fluidfoam_bridge.md}
│   ├── teacher/{pod.py,latent_dynamics.py,fno_field.py,datasets.py}
│   ├── student/{attachment.py,branch_maps.py,quasi1d_head.py,bounds.py,distill.py,export_numba.py,export_onnx.py}
│   ├── stream/{engine.py,luts.py,events.py}
│   ├── explain/{shapley.py,hysteresis_cost.py,margin_decomp.py}
│   ├── optimize/{catalogue.py,objectives.py,nsga2.py,robust.py}
│   ├── deliver/{dashboard/,report/,video/}
│   └── cli.py                         # adtfs ingest|twin|cfd|teach|distill|stream|explain|optimize|report
├── tests/
│   ├── unit/  property/  contracts/  differential/  regression/
│   ├── gpu/  (marker gpu)   slow/  (marker slow)
│   └── fixtures/                      # small Parquet laps, tiny LBM grids, golden outputs
├── bench/{latency.py,mlups.py,nvml_logger.py}
├── scripts/gates/{M0..M12}.py
├── data/            (gitignored)  raw/ interim/ processed/ with manifests + dataset cards
├── artifacts/       (gitignored)  cfd/ teachers/ students/ checkpoints/  (+ .gpu.lock)
├── reports/{gates/,campaigns/,bench/,vv/}
├── notebooks/       (exploration only; never imported)
└── docs/
    ├── problem/{instructions.md,sources.md}
    ├── adr/  architecture.md  math_core.md  data_cards/  traceability.md
    ├── validation/{vv_plan.md,sim_recording.md}
    └── site/ (Zensical or mkdocs-material 9.7)

## Novelty claims

- A laptop-scale (8 GB, 78 W) transient ground-effect CFD data engine designed around stall hysteresis. It uses a body-fixed lattice with an analytic heaving and pitching moving-ground plane, interpolated moving-wall boundaries so ride height changes smoothly without staircase force noise, non-inertial-frame forcing, and esoteric-pull plus FP16 storage (71 bytes per D3Q27 cell). Its protocols (up/down sweeps, two-branch hold tests, impulse perturbation of the upper branch, reduced-frequency heave) are built to test rate-independent bistability rather than steady maps. No open pipeline doing this was found in the prior-art scan.
- Direct supervision of the aerodynamic memory state. The attachment variable is measured in CFD as one minus the reversed-wall-shear area fraction of the diffuser, per side, so the hysteresis state is a supervised physical quantity instead of a latent guess.
- Bifurcation-preserving distillation. A CFD-trained probabilistic teacher is distilled into a contraction-stable structured ODE of the form f(X)(X-g) whose equilibrium map carries explicit fold thresholds, band width, convective-time lag and disturbance-triggered collapse. Losses target fold locations, loop areas versus reduced frequency and branch levels, and boundedness holds exactly under any time step. The model nests Goman-Khrabrov and relay/Preisach models as limits instead of choosing one.
- A single streaming estimator that jointly reconstructs virtual FRH/RRH and a spatial floor-gap field from about 3.7 Hz public kinematics, a track digital twin and F2/F3 config-pack priors, together with a hysteretic floor state. Mechanical energy balance is exact in discrete time (port-Hamiltonian discrete gradient), floor mass flux is conservation-structured, and the run costs tens of microseconds per 1 kHz step on a CPU core.
- Causal explanation of stall events by interventional Shapley attribution over physically meaningful excitation groups (static setup, aero squat, pitch transfer, roll, elevation compression, kerb, bump, roughness), computed through the physics student with exact efficiency. A per-event hysteresis cost quantifies downforce lost only because the floor did not re-attach.
- Honesty by construction. Outputs carry observability labels (content above the telemetry Nyquist is marked model-generated), error-versus-sampling-rate curves come from a structurally different Truth-Sim to avoid circular validation, and all model-scale to F2/F3 transfers are explicit nondimensional priors with Re-ladder evidence.
- A hysteresis-aware robust Pareto setup optimizer over the discrete F2/F3 setup catalogue (springs and torsion bars, packers, bump rubbers, damper clicks, static ride heights). It is benchmarked against the same optimization using a memoryless steady map, to show where steady maps recommend setups that are unsafe once aerodynamic memory is included.

## Risks

- The achievable LBM Reynolds number (Re_W up to about 6e5 with wall-modelled LES, resolved only near 1e4-5e4) and limited gap resolution (about 10 cells in the band) may not reproduce the Southampton bistable loop, or may place it at the wrong h/d. → Run the Re ladder (C6) and a three-level grid study, cross-check with OpenFOAM URANS, and apply the loop-existence protocol with explicit pass/fail. The student prior allows band width to reach zero, so the program continues on lag-only dynamics with literature priors, and the report states the negative result prominently.
- Esoteric-pull in-place streaming may be incompatible or buggy with interpolated moving-wall bounce-back, which needs neighbour post-collision populations. → Implement in stages: two-copy FP32, then FP16, then esoteric pull with a sparse boundary-link pre-pass cache (as Lehmann shows for free-surface extensions). Gate each stage by differential tests against the previous one (G8). Fall back to two-copy FP16 (125 B per D3Q27 cell) with the C3 domain shrunk to d = 40 cells.
- Warp or XLB may fail natively on Windows or Blackwell (sm_120); XLB hard-depends on jax, and its HybridBC is Warp-only and not implemented in 2D. → Run a smoke test at M0. The production engine is in-house Warp kernels (2D and 3D Bouzidi implemented by us); XLB serves only as a reference. WSL2 Ubuntu or Docker is the fallback. Taichi is avoided because of Blackwell illegal-address issues.
- Thermal throttling or power capping at 78 W stretches a 120-350 GPU-hour campaign, or corrupts runs. → NVML clock-event monitoring, automatic pause and resume, checkpoints every 15 minutes, overnight AC-powered scheduling, and an MVP tier (C0-C3 sweep) that unblocks the critical path early. Campaigns are re-sized from the MLUPS measured at M5.
- Windows WDDM TDR (about 2 s) kills long GPU kernel launches during batched rollouts or large LBM steps. → Chunk kernel launches (≤ 250 time steps per launch; one LBM step ≈ 25-60 ms). Registry TDR changes are not planned; if ever needed, the user decides.
- Circular validation: the synthetic truth used for ride-height and event gates could share structure with the student and inflate scores. → Truth-Sim uses teacher dynamics, a 7-DOF model with nonlinear tyres, floor flex, Bouc-Wen damper hysteresis, fuel and tyre growth, stochastic roads and ±30% parameter misspecification. It is complemented by AssettoCorsaGym F317 data, optional user-recorded sim logs, and plausibility checks against documented events.
- Model-scale nondimensional thresholds do not transfer to the Dallara F2/F3 floor (different geometry, Re about 1e7, rotating wheels, front-wing wake), so millimetre predictions could be wrong by several mm. → Transfer is only through priors (κ_h, ℓ_ref, floor share, loss fraction) with credible intervals shown everywhere. Stall outputs are relative and probabilistic. A team-data calibration mode updates the posterior, and the 16/22 mm values stay scenario fixtures only.
- Public telemetry cannot observe kerb, bump or heave dynamics (Nyquist about 1.85 Hz, about 21 m per sample, ±10 m lap overlay), so event localization may be misread as sample-accurate. → Report s-intervals with HPD bounds (±10-25 m), label high-frequency content as model-generated, publish error-versus-rate curves, and require team mode for sample-accurate claims.
- Licensing: OpenF1 data is CC BY-NC-SA, FastF1 data rights are unclear, RACECAR is NC, FluidX3D is non-commercial, and OpenFOAM/fluidfoam are GPL. Any of these could contaminate a commercial Campos-type deliverable. → Licence register with CI checks. GPL tools run as external processes exchanging files only. FluidX3D is excluded and NC data is used for research only. Operational use for a team is gated on team-owned data and legal review (human checkpoint).
- A diffuser-only 2D/3D canonical body misses mechanisms of real ground-effect floors (Venturi tunnels, strakes, plank, edge sealing, wheel wakes), where literature shows rake and edge leakage can suppress stall entirely. → Make rake, roll and edge-leakage parameters explicit student inputs with priors (Kekus trends), run a rake/roll campaign (C5), keep the F3 low-sensitivity prior, and state the gap; the pipeline accepts team CFD or aero maps directly.
- Distillation overfits to CFD protocols and fails out of distribution (new reduced frequencies, combined heave-pitch-roll, kerb impulses outside training). → Structural stability and hard bounds (no divergence possible), dedicated OOD gates S4/V11, teacher-ensemble disagreement exposed as uncertainty, and impulse-perturbation protocols included in training data.
- The pandas 3 vs FastF1 (pandas<3) conflict, and a CUDA 12/13 DLL mix if onnxruntime-gpu is installed next to torch cu129. → Separate ingestion venv writing Parquet only. ONNX Runtime CPU only in the core venv; no onnxruntime-gpu. torch stays at 2.8.0+cu129 unless an ADR approves a coordinated cu130 upgrade with the matching triton-windows.
- Multi-agent integration drift: parallel lanes diverge on sign conventions (ride-height datum, SAE axes) or units, producing subtle physics errors. → Contracts-first interfaces, a units and frames library with property tests, golden fixtures, adversarial physics-review rounds per milestone, and a single orchestrator owning main with fast-forward merges only.
- The dashboard artifact exceeds size limits or pulls external resources, and the paper-style report needs LaTeX, which is not installed. → Inline, decimated data with a ≤ 15 MB budget and no network requests. Reports are built with the Typst Python binding (Apache-2.0, Windows wheels); video with Manim CE 0.21 (bundled PyAV, no external ffmpeg) using Typst or mathtext for equations.

## Honest limitations

- The CFD ground truth is model-scale and moderate-Reynolds (Re_W at most about 6e5, resolved LES only near 1e4-5e4) on canonical bodies, not the Dallara F2/F3 floor at Re_L about 1e7. It constrains mechanism, loop shape, time constants in convective units and nondimensional thresholds, not absolute F2/F3 millimetres or newtons.
- There is no public F2/F3 ride-height, stall or telemetry data. Real-car stall predictions cannot be validated without team logger data (laser ride heights, damper pots, IMU); until then they are uncertainty-quantified hypotheses plus plausibility checks.
- From public feeds (about 3.7 Hz, asynchronous, integer units, binary brake) the system cannot observe kerb strikes, bumps, heave or porpoising. Any content above about 1.85 Hz is produced by the physics model and road priors, and event locations carry ±10-25 m uncertainty.
- The problem statement's 100-200 Hz public telemetry, 16 mm stall / 22 mm re-attachment and up to 30% downforce loss are not supported by accessible evidence. They appear only as test scenarios; the literature loss figure (about one third) refers to an isolated diffuser body.
- The Southampton loop evidence is quasi-static, from one bluff-body family, and only for steep diffusers (15-20 degrees). Whether the frozen F2/F3 floor has a static loop at all is unknown, and rake or edge leakage may suppress it.
- Two-dimensional cases cannot represent the edge-vortex breakdown thought to cause diffuser hysteresis. Only a few 3D configurations fit in the compute budget, so coverage of rake, roll and yaw combinations is sparse.
- The student enforces reduced-order conservation (channel mass flux, energy balance, bounds) exactly, but not the Navier-Stokes equations. Momentum and turbulence fidelity are inherited only through the CFD data and are approximate.
- F2/F3 kinematics are synthesized with a quasi-steady lap simulation calibrated to a few public timing scalars, so driver-specific lines, kerb use and transient manoeuvres are represented only statistically.
- Track kerb heights, bump maps and roughness are priors (the FIM profile is verified; FIA car-kerb dimensions are not). Surface changes between seasons and street-circuit hazards are only partially captured.
- Latency figures are estimates until the benchmark harness runs on this laptop. Under WDDM and laptop power management, GPU streaming is expected to be slower and noisier than the CPU path, which is why the CPU path is the default.
- The sim datasets used for ride-height validation (AssettoCorsaGym 25 Hz, optional F1 25 / iRacing logs) have single-valued or undocumented floor aerodynamics. They validate ride-height reconstruction only, never hysteresis, and optional recordings require the user's game licences and manual sessions.
- The F1 regulation natural experiment and the COTA/Baku cases are qualitative plausibility checks on a different car class; they do not validate F2/F3 stall behaviour.
- Interventional Shapley attributions explain the model's causal structure, not verified real-world causation; attributions inherit every modelling error in the student and the road priors.


---


# Design: AD-TFS PRISM: Probabilistic Ride-height Inference and Stall Mechanics [lens: estimation-first]

## Pitch

PRISM treats floor stall as a hidden state to be estimated, not a flag to be triggered. A single physics state-space model links track-anchored excitation, ride dynamics, a bounded underfloor flow network and a stochastic hybrid attached/stalled floor state. That model runs as a sub-millisecond CPU filter and, offline, as a GPU smoother, calibrator and counterfactual engine. Every output is a posterior carrying an evidence grade, from A (laser ride heights) down to D (F2/F3 prior-predictive only). This covers virtual FRH/RRH and floor-edge heights, stall probability per floor side, downforce-loss bands, and the s-interval and onset-time posterior of each event. Each event is attributed with Shapley counterfactuals over named causes (aero squat, braking dive, roll, vertical compression, kerb, bump, static offsets), so the terms add up exactly to the observed stall margin. Setups for the Dallara F2 2024 and F3 2025 are ranked by their probability of lying on the downforce-versus-stall-risk Pareto front, together with the next measurement that would most reduce decision regret. Where the data cannot see (public F1 feeds at about 3.7 Hz, no public F2/F3 ride heights), the system says so quantitatively.

## Architecture

# PRISM architecture (estimation-first)

## 1. Design stance
- **Posterior outputs only.** Every quantity is reported as mean, credible band and an **evidence grade**:
  - **A**: laser ride heights present.
  - **B**: logger IMU and damper pots.
  - **C**: public kinematics at ~3.7 Hz plus priors.
  - **D**: prior-predictive only, which is the case for F2/F3 until team data exists.
- **One model family with swappable observation operators** for data tiers T0 (public F1), T1 (sim or team logger), T2 (laser ride heights). Team MoTeC CSV turns virtual sensors into measured ones with no retraining.
- **Two execution speeds.** A fast path runs a CPU streaming IMM filter under 1 ms per step. A slow path handles smoothing, calibration, counterfactual attribution, decisions and the CFD campaign offline, mostly on GPU.
- **Vehicle packs.** F2-2024 and F3-2025 are the defaults everywhere; F1-2022 and F1-2023+ serve only as the validation bench. All 16/22 mm and 30% figures live in scenario configs, never in code.

## 2. Layers and data flow
```
L0 ingest+provenance --> L1 track twin --> L2 kinematic estimator (async CT-KF/RTS)
        |                                        | V, a_x, a_y=V^2 kappa, n_z  (+sigma)
        v                                        v
 config packs/priors --> L3 physics (RM4/RM7 ride, aero map, q1D underfloor, floor hybrid state)
                                                 v
                          L4 estimation: streaming IMM-EKF | offline IMM-RTS/RBPF | calibration | SBC
                                                 v
                          L5 events: onset/offset posteriors, taxonomy, SCM Shapley attribution
                                                 v
                          L6 decisions: robust Pareto, P(Pareto membership), CVaR risk, EVSI
                                                 v
                          L7 products: streaming API, static dashboard, report PDF, video
S1 CFD (LBM + URANS) --> dimensionless loops --> L4 model selection --> floor priors
S2 truth simulator (structurally different) --> synthetic T0/T1/T2 worlds --> gates L2..L6
```

| Layer | Core responsibility | Key interface (pydantic contract) |
|---|---|---|
| L0 | FastF1 (isolated venv), OpenF1, AssettoCorsaGym, MoTeC CSV, CFD archives; Parquet with int64 UTC ns and a per-channel measured/estimated mask | `StreamFrame`, `ProvenanceRecord` |
| L1 | Multi-lap reference line, $\kappa(s)$, $z(s)$, $\kappa_v(s)$, kerb/bump templates, ISO 8608 roughness priors, surface epochs | `TrackTwin.lookup(s)` returning values with $\sigma$ |
| L2 | Asynchronous jerk-state Kalman filter plus RTS smoother; hierarchical lap-invariant/lap-specific speed model | `KinematicPosterior` |
| L3 | RM4 (pitch plane) and RM7 (full car) inference models; aero map; underfloor network; floor hybrid state; QSS lap sim for F2/F3 kinematics | `VehicleParams`, `ModelSpec` |
| L4 | IMM-EKF streaming; IMM-RTS and event-windowed RBPF smoother; DE-MCz calibration; model selection; SBC; provenance bands | `StreamState`, `PosteriorStore` |
| L5 | Probabilistic events, classification, counterfactual Shapley, PN/PS, English explanations | `EventRecord`, `AttributionRecord` |
| L6 | Setup space (F2 Art. 10.3 freedoms), risk measures, multi-fidelity Monte Carlo, EVSI, per-corner kerb policy | `SetupCandidate`, `ParetoReport` |
| L7 | numba runtime, latency harness, dashboard/report/video builders | `StreamOutput` |

## 3. Mandate answers
**Q1: Ride heights without sensors.** This is Bayesian state estimation with an explicit information budget:
1. Low-frequency loads that telemetry can observe ($q=\tfrac12\rho V^2$, $a_x$, $a_y=V^2\kappa$, $n_z=g\cos\theta_r+V^2\kappa_v$) drive a ride model through a bounded quasi-static/dynamic aero–suspension coupling.
2. Content above about 1.9 Hz, the Nyquist limit of public feeds, is generated by s-anchored excitation priors (kerbs, bumps, roughness) and is labelled **model-generated** by per-band information ratios $\iota_b$.
3. Multi-lap stacking resolves the lap-invariant speed profile $\bar V(s)$ at metre scale; lap-specific deviations stay at the ~21 m per-sample limit.
4. Outputs are mapped onto floor stations (FRH, RRH, left/right diffuser-throat edges) and onto a 1–2 m s-grid.
5. T1/T2 channels add observation operators, so the same posterior contracts as data improves.

**Q2: Separation memory.** Each floor side carries a continuous-time Markov-switching mode $m\in\{A,S\}$ with hazards that depend on continuous state:
- the thresholds are a pair $h_s<h_r$ modulated by rake, roll and speed;
- a disturbance hazard acts inside the band, reproducing the unstable high branch reported by Zhang, Toet and Zerihan;
- the mode is coupled to a Goman-Khrabrov convective lag $X$.

In the zero-noise limit it is a Preisach relay (rate-independent loop). With zero band width it reduces to GK (rate-dependent loop). Whether a static loop exists is itself estimated from self-generated CFD, using a spike-and-slab prior on $\Delta h$. Stall probability is the IMM mode marginal.

**Q3: Physics by construction.** Exact invariants come from parameterisation, closed-form updates and projections (table below). Approximate ones are validated with gates. Online Navier-Stokes conservation is explicitly not claimed: it lives only in the offline CFD, where residuals are measured.

**Q4: Pinpointing stalls and why they happen.**
- Events come from smoothed mode-probability paths with probability hysteresis, giving onset-time and s-interval posteriors.
- A taxonomy assigns K kerb, B bump, C vertical compression, D braking dive, R roll, A aero squat, G grounding-coupled, P porpoising-type, U unexplained.
- Causes are exact Shapley decompositions of do-interventions on the physics SCM, using posterior-abducted noise, at two baselines: operating point (why the car was low) and trigger (what tipped it).
- An online first-order attribution is shown immediately and marked provisional.

## 4. Invariants
| Invariant | Status | Mechanism |
|---|---|---|
| $X\in[0,1]$; mode probabilities $\ge0$ and summing to 1 | exact | convex exponential update; renormalised IMM |
| Stall never increases downforce; $0\le\ell\le\ell_{max}$ | exact | $\eta_d=\eta_{sep}+X(\eta_{att}-\eta_{sep})$ with sigmoid-bounded efficiencies |
| Front/rear load partition $F_{zf}+F_{zr}=F_z$ | exact | balance in (0,1), residual defined as the complement |
| Lumped underfloor mass balance | exact (machine precision) | algebraic network closure |
| No total-pressure gain, bounded suction, real-valued velocities | exact | $K\ge0$, $\eta\le\eta_{max}<1$ |
| Damper dissipation $\ge0$; plank wear non-decreasing | exact | monotone odd damper curves; non-negative wear increments |
| Covariance positive semi-definite | exact | Joseph form, symmetric eigenvalue floor |
| $V\ge0$; acceleration envelopes; plank clearance $\ge-\delta_{max}$ | exact | truncated moment matching and projection |
| Shapley efficiency (terms sum to the margin change) | exact | full coalition enumeration, $k\le8$ |
| Discrete passivity | exact offline (discrete gradient); bounded drift online (symplectic Euler) | gate-tested |
| Loop shape, thresholds, loss depth, tyre/road models, calibration | approximate | SBC, CFD, AC-gym and synthetic gates |

## 5. Key decisions and rejected alternatives
- **ADR-01** Streaming core is a numba IMM-EKF with SymPy-generated Jacobians. UKF is the accuracy reference; particle filters run offline only.
- **ADR-02** No online Navier-Stokes PINN or neural operator. The KB puts field operators at 10 ms or more per evaluation and places PINNs at low Re with no memory. CFD is used only to shape priors and to decide the model class.
- **ADR-03** Floor memory is a stochastic hybrid (relay/Preisach plus GK lag). Pure GK is rejected (it has no static loop); a deterministic relay is rejected (no calibrated probability).
- **ADR-04** Hard constraints through parameterisation and projection. Soft penalties are allowed only when training optional residual networks.
- **ADR-05** The truth simulator is structurally different from the inference model (no inverse crime). Independent-physics validation comes from AssettoCorsaGym F317.
- **ADR-06** FastF1 runs in an isolated pandas<3 venv and writes Parquet. OpenF1 is a cross-check only. OpenF1/RACECAR-derived outputs are tagged research-only.
- **ADR-07** CFD uses XLB-Warp in WSL2 if the smoke test passes, otherwise a native Warp D2Q9 kernel. Taichi and FluidX3D are excluded (Blackwell issues; licence).
- **ADR-08** Decisions use multi-fidelity Monte Carlo with common random numbers, not Bayesian optimisation, because the F2/F3 setup catalogue is small and discrete.
- **ADR-09** Main receives one squash commit per validated milestone. Worktree branches are transient. No push.


## Math core

# Governing equations

## 0. Conventions
- **Units and frame:** SI internally, mm in reports. ISO 8855 body frame: $x$ forward, $y$ left, $z$ up. Pitch $\theta>0$ is nose-down; roll $\phi>0$ is right side down.
- **Datum:** the FIA reference plane (plank top).
- **Symbols:** arc length $s$ [m], speed $V$ [m/s], $q=\tfrac12\rho V^2$ [Pa].

Ride height at body station $(x,y)$ and plank clearance:
$$RH(x,y,t)=RH^0(x,y)+z_b-x\,\theta+y\,\phi-z_r(s+x,y,t),\qquad c_{pl}=RH(x,0)-t_{pl}(w)$$
with $t_{pl}=5$ mm new and 4 mm minimum for F2/F3, 10 mm and 9 mm for F1.

## 1. Kinematic estimator (layer L2)
State $\xi=[s,V,a_x,j]^T$ with jerk as an Ornstein-Uhlenbeck process:
$$d\xi=F\xi\,dt+G\,dW,\qquad \dot j=-j/\tau_j+w$$
Exact $\Phi(\Delta t)$ and $Q(\Delta t)$ (Van Loan) are evaluated at the native, asynchronous timestamps.

Measurement models:
- **Speed:** $y_V=V+\varepsilon_V$, $\sigma_V^2=\Delta_V^2/12+\sigma_m^2$, $\Delta_V=0.278$ m/s.
- **Map-matched position:** $y_s=s+\varepsilon_s$, $\sigma_s^2=\sigma_{GPS}^2+V^2\sigma_t^2$, $\sigma_t\in[20,50]$ ms (timing jitter).

Bounds: $V\ge0$ and $a_x\in[a_{min},a_{max}]_{pack}$, enforced by truncated moment matching.

Derived loads (delta-method variance, including $\sigma_\kappa(s)$):
$$a_y=V^2\kappa(s),\qquad n_z=g\cos\theta_r(s)+V^2\kappa_v(s)$$

Lap hierarchy: $V_\ell(s)=\bar V(s)+\delta_\ell(s)$, where $\bar V$ is a fine B-spline pooled over laps and $\delta_\ell\sim\mathcal{GP}(0,k_{SE})$ with length scale $\ell_s\in[50,200]$ m.

## 2. Track excitation (per wheel track $i$)
$$z_i(s)=u_kA_k\Pi_k(s)\,\mathrm{sq}\!\left(\tfrac{s-s_k}{p_k}\right)+\sum_b\tfrac{A_b}{2}\left(1-\cos\tfrac{2\pi(s-s_b)}{L_b}\right)+z_{rough,i}(s)$$
- **Kerb use:** $u_k\sim\mathrm{Bernoulli}(\pi_k)$.
- **Kerb profile:** FIM baseline $A_k=25$ mm, $p_k=0.8$ m; prior range 25–100 mm.
- **Roughness (ISO 8608):** $G_d(n)=G_d(n_0)(n/n_0)^{-w}$ with $n_0=0.1$ cycles/m. For $w=2$ the time-domain SDE is
$$dz=-2\pi n_1Vz\,dt+\pi n_0\sqrt{2G_d(n_0)V}\,dW_t$$
  Rational shaping filters handle $w\in[2,3.2]$.

## 3. Ride dynamics
**RM7** coordinates: $q=[z_b,\theta,\phi,z_{u,c}]$ for $c\in\{FL,FR,RL,RR\}$. RM4 is the pitch-plane subset.

Suspension deflection, force and tyre force:
$$\delta_c=z_{u,c}-(z_b-x_c\theta+y_c\phi)$$
$$F_{s,c}=k_{w,c}\delta_c+k_{p,c}\,\mathrm{sp}_\beta(\delta_c-g_c)^{n_p}+\mathrm{sgn}(\dot\delta_c)\,\gamma_c(|\dot\delta_c|)+F_{arb,c},\qquad \gamma_c\ge0\ \text{nondecreasing}$$
$$F_{t,c}=k_t(p)\,\zeta_c+k_{t2}\zeta_c^2\ \ (\zeta_c>0),\qquad \zeta_c=\zeta_c^0+z_{r,c}-z_{u,c}+c_RV^2$$

Equations of motion, with $\Delta F=F-F^0$ measured from static equilibrium:
$$m_s\ddot z_b=\sum_c\Delta F_{s,c}-F_z-m_s\left[g(\cos\theta_r-1)+V^2\kappa_v\right]$$
$$I_{yy}\ddot\theta=-\sum_c x_c\Delta F_{s,c}+x_fF_{zf}+x_rF_{zr}-m_sa_xh_{pc}$$
$$I_{xx}\ddot\phi=\sum_c y_c\Delta F_{s,c}+m_sa_y(h_{cg}-h_{rc})+\Delta M_{x,aero}$$
$$m_{u,c}\ddot z_{u,c}=\Delta F_{t,c}-\Delta F_{s,c}-m_{u,c}\left[g(\cos\theta_r-1)+V^2\kappa_v\right]$$

Plank contact force $F_{pl}=k_{pl}\,\mathrm{sp}(-c_{pl}-d_0)$, with projection $c_{pl}\ge-\delta_{max}$.

Port-Hamiltonian form: $\dot x=(J-R)\nabla H+Bu$ with $R\succeq0$, so $\dot H\le y^Tu$.

**Quasi-static squat.** Solve $h=h_0-C\,[F_z(h,V)+\Delta F_{in}]$. Static divergence occurs when $k_{aero}=-\partial F_z/\partial h>k_{mech}=1/C$.

**Lagged aero damping.** With $F_{up}=-k_ah_f$ and $\tau_1\dot h_f+h_f=h$:
$$c_{aero}(\omega)=-\frac{k_a\tau_1}{1+\omega^2\tau_1^2}$$
In the reduction/stall regime $k_a>0$, so aero damping is negative. The porpoising indicator is $\Lambda=c_{mech}+c_{aero}(\omega_n)<0$.

**Truth simulator (not used for inference).** Relative to RM7 it adds:
- chassis twist and floor-edge flex degrees of freedom;
- Bouc-Wen bump rubbers and Maxwell damper lag;
- anti-dive geometry;
- a spanwise 16-relay Preisach floor with Langevin intermittency;
- front-wing ground effect;
- a coherent left/right road with wheelbase delay;
- sensor artefacts;
- a discrete-gradient integrator at 5 kHz.

## 4. Aero model
**Non-floor coefficients** use the GP2/F2 cubic form:
$$C_{ZS,nf}=\sum_{k=1}^{10}a_k\varphi_k,\qquad \varphi=[F^3,R^3,F^2R,FR^2,F^2,R^2,FR,F,R,1]$$
with $F$ = FRH, $R$ = RRH; aero balance $AB=\sigma(\sum b_k\varphi_k)$; $C_{DS}$ uses the same form.

**Underfloor quasi-1D network** (per side), with $A_t=w_th_t$ and $A_e=w_eh_e$:
- Mass: $Q_{in}=U_tA_t+Q_{edge}+Q_{sq}$, squeeze flux $Q_{sq}=-A_{pl}\dot h_m$, exit $U_eA_e=U_tA_t-Q_{edge,d}$.
- Throat velocity: $(U_t/U)^2=\dfrac{1-C_{p,b}}{1+K_{in}-\eta_d(1-r_e^2)}$, with $r_e=U_e/U_t$, $K_{in}\ge0$, $0\le\eta_d\le\eta_{max}<1$.
- Recovery efficiency: $\eta_d=\eta_{sep}+X(\eta_{att}(h_t)-\eta_{sep})$, where $\eta_{att}=\eta_0\left(1-e^{-(h_t/\delta_{bl})^m}\right)$. The viscous-blockage term makes the map non-monotone.
- Floor load: $F_{fl}=q\sum_jA_j(-C_{p,j})$.
- Loss fraction: $\ell=1-F_z(X)/F_z(1)\in[0,\ell_{max}]$, with prior $\ell_{max}=\lambda_{fl}L_{max}$, $\lambda_{fl}\in[0.3,0.7]$, $L_{max}\in[0.1,0.4]$. A 30% car-level loss sits in the tail of this prior.
- Axle split: $F_{zf}=AB_{att}F_{att}-w_{fl}\Delta F_{loss}$, $F_{zr}=F_z-F_{zf}$.

## 5. Floor-state hysteresis (per side $i$)
Mode $m_i\in\{A,S\}$ (attached, stalled). Effective gap $\tilde h_i=h_{e,i}-\tau_2\dot h_{e,i}$, so compression delays stall.

Thresholds:
$$h_{s,i}=h_{s0}+\beta_r(\varrho-\varrho_0)+\beta_\phi\phi\,\mathrm{sgn}_i+\beta_V\ln(V/V_0),\qquad h_{r,i}=h_{s,i}+\Delta h$$
with $\Delta h\ge0$ under a spike-and-slab prior $P(\Delta h=0)=\pi_0$.

Hazards and switching probability:
$$\lambda_{AS}=\lambda_{sw}\,\sigma\!\left(\tfrac{h_s-\tilde h}{w}\right)+\lambda_d\,\sigma\!\left(\tfrac{e-e_c}{w_e}\right)\sigma\!\left(\tfrac{\tilde h-h_s}{w}\right)\sigma\!\left(\tfrac{h_r-\tilde h}{w}\right)$$
$$\lambda_{SA}=\lambda_{sw}\,\sigma\!\left(\tfrac{\tilde h-h_r}{w}\right),\qquad P(A\to S\mid\Delta t)=1-e^{-\lambda_{AS}\Delta t}$$

Attachment lag:
$$X^+=X^*+(X-X^*)e^{-\Delta t/\tau_1},\qquad X^*=\mathbb 1[m=A],\qquad \tau_1=c_\tau L_{ref}/V$$
with separate $c_\tau$ for attach and separate (GK anchor: 4.24 convective times).

Limiting cases:
- $w\to0$, $\lambda_{sw}\to\infty$, $\lambda_d\to0$: Preisach hysteron.
- $\Delta h\to0$: Goman-Khrabrov with a step $X_0$.
- Preisach bank: $X^*=\sum_k\mu_k\mathbb 1[m_k=A]$ with $\mu\ge0$, $\sum\mu=1$.

Output: $p_{stall,i}(t)=P(m_i=S\mid y_{1:t})$.

## 6. Observation operators
- **T0:** $y_V$, $y_s$ (asynchronous).
- **T1:** IMU $a_z=\ddot z+$ lever-arm terms $+n_z+b_{a_z}+\varepsilon$ (bias as random walk); damper pots $i_d\delta_c+\varepsilon$; $a_x$, $a_y$; wheel speeds.
- **T2:** laser ride height $RH(x_l,y_l)+\varepsilon$ with Bernoulli dropouts that rise over kerbs and Student-t outliers.
- **MoTeC:** a YAML channel map selects the operators.

## 7. Filtering and smoothing
**IMM-EKF** with $M=4$ joint side modes (RM7) or $M=2$ (RM4).
- Mode transitions: $\Pi_{jk}=\mathbb E_{\mathcal N(\tilde h;\mu_j,P_j)}[\cdot]$, computed by 7-point Gauss-Hermite quadrature.
- Mixture likelihood: $p(y_k\mid y_{1:k-1},\theta)=\sum_j\mu_k^j\,\mathcal N(\nu_k^j;0,S_k^j)$.

**Offline:** IMM-RTS smoother, backward sampling of mode and state paths, event-windowed RBPF-FFBSi on GPU.

**Abduction** of process noise from sampled path $j$: $w_k^{(j)}=G^+\left(x_{k+1}^{(j)}-f(x_k^{(j)},u_k)\right)$.

## 8. Calibration, model selection, SBC
Hierarchical posterior:
$$p(\theta_{car},\theta_{sess},\theta_{lap}\mid D)\propto p(\theta_{car})\prod p(\theta_{sess}\mid\theta_{car})\prod p(y_{lap}\mid\theta)\,p(\theta_{lap})$$
- **Sampler:** DE-MCz population MCMC over GPU-batched filters; accept when split-$\hat R<1.01$ and ESS $>400$.
- **Model classes:** H0 lag-only, H1 relay + lag, H2 Preisach + lag, compared by leave-one-motion-out log predictive density; report $P(\Delta h>\epsilon\mid CFD)$.
- **SBC** rank histograms (Talts et al. 2018).
- **Contraction per data tier:** $r_j=1-\mathrm{Var}_{post}/\mathrm{Var}_{prior}$.

## 9. Information provenance
$$\iota_b(t)=1-\frac{\mathrm{Var}_{post,b}(t)}{\mathrm{Var}_{prior,b}(t)},\qquad b\in\{<1\text{ Hz},\ 1\text{–}3\text{ Hz},\ >3\text{ Hz}\}$$

## 10. Events
- Onset when $p\ge0.5$; offset when $p<0.3$; minimum duration $2\tau_1$.
- Onset time $t_{on}$ and location $s_{on}$ posteriors come from the sampled paths.
- Loss severity $I_{loss}=\int\ell F_{z,att}\,dt$ [N·s]; grounding energy $E_g=\int F_{pl}|\dot c_{pl}|\,dt$.

## 11. Causal attribution (physics SCM)
Cause channels $C$: aero squat, braking dive, roll, vertical compression ($V^2\kappa_v$), kerb, bump, roughness, static offsets (fuel, tyre growth, plank contact).

Each channel is intervened on as $do(c=c_{ref})$ at its structural term. The outcome is $Y=\int\lambda_{AS}\,dt$ or the margin $\min(\tilde h-h_s)$.

$$\varphi_c=\sum_{S\subseteq C\setminus c}\frac{|S|!(|C|-|S|-1)!}{|C|!}\left[v(S\cup c)-v(S)\right],\qquad v(S)=\mathbb E_{post}\left[Y(do(C\setminus S=ref))\right]$$
Efficiency holds exactly: $\sum\varphi_c=Y_{fact}-Y_{all\,ref}$.
- **Baselines:** operating point (garage static state) and trigger (pre-event window).
- **Probability of necessity:** $PN_c=P(Y_{do(c=ref)}=0\mid Y=1,D)$.
- **Online provisional attribution:** $\varphi_c\approx J_c(u_c-u_{c,ref})$, exact when the model is linear.

## 12. Decisions
Objectives:
- $J_{DF}(u)=\mathbb E_{\theta,\omega}\left[\bar F_z(u)/\bar F_{z,ref}\right]$
- $J_R(u)=\mathbb E[N_{stall}]$ or $\mathrm{CVaR}_{0.9}(I_{loss})$

Constraints: $P(E_g>E_{lim})\le\epsilon_g$; legal ride-height bands.

Outputs:
- $P(u\in\mathcal P)$ by posterior resampling with common random numbers.
- $EVSI(e)=\mathbb E_{y_e}\left[\max_u\mathbb E[U\mid D,y_e]\right]-\max_u\mathbb E[U\mid D]$, with $U=J_{DF}-\gamma J_R$.

## 13. Nondimensional groups
| Group | Definition | Use |
|---|---|---|
| Gap ratio | $h/d$, $h/(d\,\theta_{diff})$ | CFD-to-car threshold transfer |
| Loop width | $\Delta h/h_{ref}$ | spike-and-slab target |
| Reduced frequency | $k=\omega L/(2V)$ | GK regime; kerb vs heave |
| Convective lag | $\tau_1V/L$ | prior $c_\tau$ |
| Strouhal | $St=fL/V$ | unsteady load checks |
| Reynolds | $Re_L=VL/\nu$ | ~$10^7$ car vs $10^4$–$10^6$ CFD |
| Vertical load factor | $n_z/g$ | compression cause channel |
| Aero-to-mechanical stiffness | $K=k_{aero}/k_{mech}$ | static divergence when $K>1$ |

## 14. CFD kernel
- **Solver:** D2Q9 (and D3Q27 as stretch) LBM with KBC or BGK + Smagorinsky collision.
- **Forces:** momentum exchange $F=\sum(f_i+f_{\bar i})c_i$ plus moving-wall correction.
- **Boundaries:** interpolated bounce-back with node refill; moving ground at $U_\infty$.
- **Resolution:** $Ma\le0.1$; at least 20 cells across the minimum gap.
- **Outputs:** $C_L(h/d,\dot h,k,\theta_{diff})$ from quasi-static up/down sweeps, heave oscillation cases and kerb ramps.


## Data strategy

# Data strategy

## Tier ladder (only sources in the KB or generated by the system)
| Tier | Source | Licence | Role | Verified facts used |
|---|---|---|---|---|
| T0 | FastF1 3.8.3 native `car_data`/`pos_data` (isolated venv, pandas<3) | MIT code; data rights unclear | Kinematics and track twin; F1 validation bench | car ~240 ms, pos ~220 ms; integer km/h; 0.1 m XYZ; binary brake |
| T0 | OpenF1 REST, 2023+ | CC BY-NC-SA | Cross-check of timestamps and units; research-only | ~3.7 Hz; ≤30 requests/min |
| T1-indep | AssettoCorsaGym Dallara F317 (community mod), human laps | CC BY 4.0 | Independent-physics test of the ride-height estimator | BRN 247, RBR 142, MNZ 117 laps; 25 Hz; recorded via ACTI in MoTeC format; the paper lists world XYZ, speed, accelX/Y, pitch/roll, cgHeight, SuspensionTravel, damper pots, wheel loads, loaded radius. **M1 must confirm which channels the human CSVs actually contain.** |
| T1/T2-synth | Truth-simulator worlds (self-generated) | own | Ground truth for all estimation, event, attribution and decision gates | known parameters, stalls, causes |
| CFD | Self-generated LBM (XLB/Warp) plus OpenFOAM URANS cross-check | own; GPL tool kept external | Hysteresis model class and dimensionless priors | ladder benchmarks from KB |
| Priors | FIA F2/F3/F1 technical regulations (issue-versioned), official F2/F3 car pages, Oxford ride-height/tyre/aero polynomials, Perantoni parameters, Gadola 2022 (CC BY), F308 manual structure | per source | Config packs | plank 5/4 mm; 788 kg; 722→725 kg; 3135 mm wheelbase; F3 ±2.6 g / −1.9 g |
| Track | TUMFTM racetrack-database (LGPL data), OSM raceway, Copernicus GLO-30, FIM 2022 kerbs, Appendix O | per source | Reference line, elevation prior, kerb template, geometric bounds | ±25 mm kerbs; 5 m spacing; <4 m LE90 |
| Optional research-only | RACECAR IMU (CC BY-NC) | NC | Check of accelerations derived from low-rate GNSS | 125 Hz IMU |
| Future | Team MoTeC CSV (Campos-type); Izze-class lasers | team NDA | Grades A/B for F2/F3 | 770 Hz, 30–300 mm |

## Anchor circuits
Barcelona, Red Bull Ring and Monza are shared by TUMFTM, AssettoCorsaGym and FastF1, and are F1/F2/F3 venues (M1 confirms the actual F2/F3 rounds). Add Spa for elevation and Eau Rouge vertical load. Add COTA 2023 and Baku 2022 as consistency cases only, because they already informed the priors.

## Storage and schema
- **Layout:** `ADTFS_DATA_ROOT/{raw,interim,processed}/{source}/{season}/{event}/{session}/{driver}/{stream}.parquet`.
- **Columns:** `t_ns` (int64 UTC), float64 SI channels, per-channel `is_measured`.
- **Sidecar provenance JSON:** URL, licence, retrieval time, package version, SHA-256.
- **CFD fields:** HDF5; only dimensionless summaries go into git.
- **Location:** data lives outside the repo and is shared read-only across worktrees.

## Processing rules
1. Never feed `get_telemetry` or merged or interpolated samples into physics.
2. Drop duplicate `Date` values; set throttle >100 to NaN; keep brake and gear as events.
3. At ingest, check units and time offset by comparing $|\Delta xy|/\Delta t$ with speed and by cross-correlation.
4. Localise events by map-matching to $s$, never by integrated distance.
5. Record completeness per session; missing sessions are logged, never fatal.

## F2/F3 path (grade D until team data exists)
- A QSS g-g-V lap simulation on the shared track twin, bounded by the official envelopes: F3 ±2.6 g lateral, −1.9 g braking, ~300 km/h; F2 top speed 335 km/h with Monza aero and DRS.
- Lap-to-lap driver dispersion comes from F1 FastF1 statistics, inflated, with a transfer caveat.
- Calibration against official F2/F3 lap, sector and speed-trap timing is optional and happens only if M1 confirms official archives. Nothing depends on it.
- Priors encode design intent: F3 gets a larger $P(\Delta h=0)$ and lower loss priors; F2 gets moderate priors.

## Priors
Every parameter carries: distribution, bounds, units, KB fact IDs, verdict, confidence grade, and identifiability flag per tier.

Examples:
- tyre radial stiffness 150–400 kN/m (Oxford ~250–285 N/mm anchor);
- $h_{cg}$ 0.25–0.35 m;
- $C_LA$ 2–4.5 m², F2 unknown;
- $c_\tau$ 1–8;
- $L_{max}$ 0.1–0.4;
- $\lambda_{fl}$ 0.3–0.7;
- $\Delta h$ spike-and-slab;
- diffuser length $L_{ref}$ 0.5–1.5 m (no KB source, so deliberately wide).

A 16/22 mm scenario is shipped as a config only.

## Splits and leakage control
- **Circuit-level holdout:** AssettoCorsaGym train BRN, validate RBR, test MNZ; for FastF1, the twin is built at a held-out circuit.
- **Synthetic worlds:** disjoint seed ranges.
- **CFD:** leave-one-motion-type-out.
- **Circularity registry:** `configs/provenance/circularity.yaml` lists evidence used for priors versus evidence used for validation. A CI test fails on any overlap.

## Budgets
- FastF1: ≤500 calls/h spread over hours, cached raw.
- AssettoCorsaGym: download only the F317 × {BRN, RBR, MNZ} human CSVs after listing files via the HF API (full dataset ~120 GB).
- Data volume target: ≤60 GB on disk.


## Validation

# Verification and validation

## Which ground truth validates which layer
| Layer | Ground truth | Metric | Circularity |
|---|---|---|---|
| L1 twin | TUMFTM centrelines; Spa 102.2 m and COTA 41 m elevation; AssettoCorsaGym laser-scanned-track XYZ at BRN/RBR/MNZ; Eau Rouge 1.7–3 g | RMS offset, elevation error, $n_z$ band overlap | independent |
| L2 kinematics | Official lap times; held-out native samples; RACECAR IMU (research-only); TracingInsights (sanity only) | lap-time error, CRPS, 90% coverage, NIS | independent |
| L3/L4 ride height | Truth simulator (structurally different); AssettoCorsaGym F317 cgHeight, SuspensionTravel, pitch, damper pots | RMSE of dynamic component, CRPS, coverage | independent physics |
| Floor model | Self-generated LBM/URANS; digitised Zhang-Toet-Zerihan loop (h/d 0.17–0.22, CL ~1.9 vs 1.3–1.45) | model-class recovery, predictive coverage | loop digitised for validation only |
| Calibration | SBC on truth-simulator worlds | rank uniformity, coverage | none |
| Events/attribution | Truth simulator with true Shapley vectors | F1, AUROC, top-k, L1 distance | none |
| Decisions | Truth-simulator worlds with known $\theta^*$ | risk calibration, hypervolume regret | none |
| Real F2/F3 | **None public.** Reported as prior-predictive (grade D) | — | not claimable |

## Pre-registered gates
Gates are frozen before evaluation. Changes require an ADR plus critic review.

| Gate | Criterion |
|---|---|
| G-inv | 0 violations in $10^7$ fuzzed steps for $X\in[0,1]$, $\sum\mu=1$, PSD covariance, $\ell\le\ell_{max}$. Mass and partition residuals ≤1e-12 relative. Offline discrete energy residual ≤1e-9 H_ref. Online free-vibration energy drift ≤1% over 60 s. numba vs torch vs numpy max difference ≤1e-9 (float64). |
| G-lint | No literal 16/22 mm or 0.30 loss outside configs and tests; English-only check; licence register complete; circularity registry has no overlap |
| G2 | Registration RMS <3 m against TUMFTM. Elevation totals within ±10%. Eau Rouge $\max n_z$ in [1.5, 3.2] g. Held-out speed 90% coverage in [0.87, 0.93]. Lap-time error p95 <0.15 s with bias <0.05 s. |
| G3 | RM7 F1-2022 heave/pitch modes in 3–8 Hz. Relay recovered as $w\to0$ and GK as $\Delta h\to0$. Stall never increases downforce (property). F3 lap sim within ±2.6 g / −1.9 g. Gadola plausibility (onset 190–240 km/h, 4.5–7.5 Hz; +5/+10 mm raises onset; +10/+20 mm removes it), or N/A if the CC BY text is unobtainable. |
| G4 synth | T2: FRH/RRH RMSE ≤0.8 mm. T1: ≤1.5 mm, coverage 0.85–0.95, mode Brier skill ≥0.6. T0 with known setup: RMSE below 1 Hz ≤3 mm, coverage 0.85–0.95, CRPS ≥30% better than prior-predictive; unknown-setup variant reported only. |
| G4 AC-gym | Full-model CRPS ≤0.8 × the quasi-static template on MNZ; coverage 0.80–0.95; OOD degradation (BRN→MNZ) no worse than the black-box baseline |
| G4 SBC | ≥90% of parameters pass χ² rank uniformity (20 bins, Bonferroni, N=300, L=99) |
| G5 CFD | Ghia $u_{min}$ within 2% (−0.21090 at Re 100, −0.38289 at Re 1000). DFG 2D-2: $c_{D,max}$ 3.22 ±2%, St 0.30188 ±2%. Cylinder Re 100: Cd 1.33 ±5%, St 0.164 ±3%. Mass drift ≤1e-6 per sweep. Switching heights change <5% across two resolutions. LBM vs URANS switching heights within ±10%. |
| G6 | Model-class recovery ≥90% over 500 synthetic replicates; held-out-rate predictive coverage 0.85–0.95; evidence statement published whichever class wins |
| G7 | T1: event F1 ≥0.90 (±50 ms). T0: zone AUROC ≥0.80. Top-1 cause ≥0.90 (T1); top-2 ≥0.85 (T0). L1 distance to true Shapley ≤0.25 (T1). Efficiency residual ≤1e-9. Factual replay bit-identical. Online attribution top-1 agreement ≥0.80. Detection latency at T1: median ≤60 ms, p90 ≤150 ms. |
| G7 null | Non-stalling floor world: false events ≤0.05 per lap (T1); mean zone $p_{stall}\le0.05$ (T0) |
| G8 | Realised risk under $\theta^*$ within the stated bound in ≥90% of 100 worlds. Hypervolume regret ≤5% (T1), reported for T0. MC standard error of front metrics <2%. Full F2 grid runs in <2 h on the laptop GPU. |
| G9 OOD | Coverage ≥0.80 at nominal 0.90 under every perturbation; NIS detector flags ≥90% of injected mismatches with ≤5% false alarms; non-floor downforce loss misattributed to floor stall ≤10% |
| G10 | CPU streaming RM7/M=4: p99 ≤0.5 ms, p99.9 ≤0.8 ms, max ≤1.0 ms over $10^6$ steps. RM4 p99 ≤0.1 ms. Zero steady-state allocations. |

## Ablations
Metrics throughout: CRPS, coverage, event F1, attribution accuracy, OOD degradation, decision regret.

| Baseline | What it tests |
|---|---|
| B1 GRU/TCN black box (trained on truth-sim and AC data) | Value of physics structure |
| B2 GRU + Deep-Dynamics-style physics guard | Prior art with bounded coefficients |
| B3 static aero map with Gadola decay (no memory) | Value of hysteresis memory |
| B4 GK lag only | Value of static bistability |
| B5 deterministic relay | Value of calibrated probabilities (Brier, log score) |
| B6 point-estimate parameters | Value of uncertainty propagation (coverage, regret) |
| B7 TracingInsights accelerations | Kinematic estimator vs moving averages |
| B8 FastF1 merged/interpolated telemetry | Native asynchronous estimator vs merged input |
| B9 IMM-UKF and particle filter | Accuracy/latency trade-off of the EKF core |

We report honestly where black boxes win in-distribution.

## OOD suite
- Sampling: 3.7→2 Hz; jitter 20→80 ms; 30% dropout; 2 s gaps; car/pos offset ±200 ms.
- Circuit and pack shift: F2↔F3; F1-2022→2023 edge +15 mm.
- Kerb map ±20 m and 2× height; unmodelled bump; resurfacing epoch.
- Truth physics: Preisach floor, floor flex, tyre stiffness −30%.
- Parameters outside the prior 95% interval.
- Gust or dirty-air loss.
- Speed extrapolation.

## Physical plausibility checks
Symonds porpoising 4.8–5.4 Hz and pitch ≤7 Hz (F1-2022 pack); Gadola trends; tyre deflection greater than suspension jounce under porpoising; Eau Rouge band; plank legality.

Consistency-only (already used for priors): COTA 2023 and Baku 2022 grounding; AOM proxy (formula not public).

## Governance
- Gate scripts write JSON under `validation/reports/`.
- Report text may quote only numbers present in those JSON files; the claims critic enforces this.
- Failures get ≤3 fix rounds, then an explicit waiver ADR that is shown to the user.


## Real-time

# Real-time design

## Execution split
- **CPU streaming path (fast):** numba `@njit(cache=True, nogil=True, fastmath=False)`, float64, single thread per car, preallocated buffers, no Python objects in the loop.
- **GPU batch path (slow):** torch 2.8 cu129 for RBPF smoothing, DE-MCz calibration, attribution coalitions, Pareto Monte Carlo and training ablation baselines. It uses float32 dynamics with float64 accumulators; bf16 only for optional neural nets (none in core).
- CUDA graphs and ONNX are unnecessary: the streaming path contains no neural network. If an ablation adopts a residual net, it is exported as a single-step ONNX cell (ORT CPU, `intra_op=1`) and must re-pass G10.

## Clocks
- A fixed model clock with $\Delta t_m=1$ ms (configurable 0.5–2 ms) runs predict steps.
- Measurements update at their native timestamps: T0 ~3.7 Hz, T1 200–1000 Hz, T2 770 Hz.
- The kinematic filter is cascaded ahead of the vertical filter; its uncertainty enters as input noise.

## State size (RM7, T1)
- Continuous states $n=21$: 14 mechanical, $X_L$, $X_R$, 2 road-shaping, 3 IMU biases.
- $M=4$ joint floor modes.
- Memory is $M(n+n^2)\cdot8$ B ≈ 15 kB, which fits in L1/L2 cache.
- RM4 for T0: $n=10$, $M=2$.

## Per-step algorithm
1. Kinematic prediction with exact $\Phi$ and $Q$.
2. Hazard transition matrix by 7-point Gauss-Hermite on $\tilde h$ per mode.
3. IMM mixing.
4. Per-mode EKF prediction with SymPy-generated sparse Jacobians.
5. Mechanics by semi-implicit symplectic Euler with implicit linear damping. Substeps are event-driven when a packer or the plank is in contact or $\omega\Delta t>0.5$, capped at 4, so worst-case cost stays deterministic.
6. Exact exponential updates for $X$ and the Ornstein-Uhlenbeck road states.
7. Measurement update (Joseph form) when data arrives.
8. Mode likelihoods and renormalisation.
9. Outputs: FRH/RRH/edge heights (mean, σ), $p_{stall}$ per side, $\mathbb E[\ell]$, $\iota$, NIS flag, event state machine, provisional attribution.

**Estimated cost:** ~1.2e5 floating-point operations per RM7 step, i.e. 30–80 µs typical and ≤320 µs with 4 substeps. This is an estimate to be measured. External reference: a TUM 3D-EKF runs in 161 µs on an automotive AutoBox (arXiv 2408.14885). RM4 is estimated at ≤10 µs.

**Posterior bank mode (optional):** K=4 posterior-sample filters mixed as a model average, each run sequentially or in its own thread. It is gated separately.

## Latency measurement protocol
- **Harness:** `benchmarks/latency.py`. JIT warm-up with ≥200 discarded steps.
- **Streams:** ≥1e6 steps replaying real T0, AssettoCorsaGym T1 and synthetic worst cases (contact active, repeated mode switching near threshold, dense T2 updates).
- **Two measurement levels:**
  - per-call `perf_counter_ns` around `step()` from Python, which includes dispatch and is conservative;
  - an in-numba batched loop, reported as a mean.
- **Statistics:** p50, p90, p99, p99.9, max and jitter (p99 − p50), plus histograms.
- **Environment logged:** HIGH_PRIORITY_CLASS, pinned thread, `NUMBA_NUM_THREADS=1`, Windows timer resolution, power mode, AC vs battery, HAGS state, CPU frequency (psutil).
- **Isolation:** GPU jobs are paused during benchmarks, and a GPU lock prevents contention.
- **GPU batch benchmarks:** steps/s and ms per lap, with NVML (nvidia-ml-py) temperature, power and throttle reasons; runs flagged SwPowerCap or HwThermalSlowdown are discarded.
- **Acceptance (G10):** p99 ≤0.5 ms, p99.9 ≤0.8 ms, max ≤1 ms; zero allocations in steady state; float32 vs float64 GPU path agrees to ≤1e-4 mm in ride height.

## Honest framing
Sub-millisecond latency is trivial against 3.7 Hz public input. It matters for replaying team logger data at 1 kHz and for throughput of offline studies. "Why" is delivered in two stages: a first-order attribution in microseconds (provisional), then exact counterfactual Shapley within seconds per event on GPU (64 posterior paths × 256 coalitions × 3 s windows).


## Roadmap

# Milestone roadmap

Main receives exactly **one squash commit per validated milestone**. Every commit message ends with `Co-Authored-By: Claude Opus 5 <user-b64709@example.com>`. Nothing is pushed until the user asks.

| M | Goal | Parallel lanes (worktrees) | Gate | Commit (C#) |
|---|---|---|---|---|
| M0 | Bootstrap: `git init`; one scoped fetch of origin/main; local main descends from the Initial commit; uv project (Py3.13, torch cu129 index); ruff, mypy, pytest, hypothesis; ADR-00; licence register; English copy of the source list; `instructions.md` copied to `docs/`. The empty `Dimensionless` file and the Spanish `sources.md` stay excluded and are reported to the user. | orchestrator only | venv CUDA and numba smoke tests; `git merge-base --is-ancestor origin/main main` | `chore(repo): bootstrap AD-TFS PRISM on origin/main with uv project and governance` |
| M1 | Contracts and data audit | (a) FastF1 ingestion venv plus OpenF1 client; (b) AssettoCorsaGym listing, channel audit, selective download; (c) config packs F2-2024 / F3-2025 / F1, priors, provenance and circularity registries; (d) toolchain smoke tests: Warp native, XLB in WSL2, OpenFOAM Docker, Manim/Typst | ≥4 circuits × ≥10 clean laps, completeness ≥95%; unit ratio 1.00±0.03; AC channels confirmed or fallback ADR; G-lint | `feat(data): versioned F2/F3 packs, provenance registry and audited ingestion` |
| M2 | Track twin and kinematics | (a) registration, elevation, kerb/roughness priors; (b) async jerk-state KF/RTS and hierarchical laps; (c) QSS lap sim for F2/F3 | G2 | `feat(track,kinematics): multi-lap track twin and calibrated asynchronous kinematic smoother` |
| M3 | Physics family | (a) RM4/RM7 port-Hamiltonian models; (b) aero map, underfloor network, floor hybrid state; (c) truth simulator plus T0/T1/T2 observation generators and scenario library. **In parallel:** M5a CFD ladder starts on GPU. | G3, G-inv | `feat(physics): bounded underfloor and floor-state models with no-inverse-crime truth simulator` |
| M4 | Estimation core | (a) numba IMM-EKF and SR-UKF reference; (b) IMM-RTS, event-windowed RBPF, DE-MCz, SBC, provenance bands. **In parallel:** M5b overnight CFD sweeps. | G4 (synthetic, AC gym, SBC), provisional G10 | `feat(estimation): IMM streaming filter, smoother and SBC-validated calibration` |
| M5 | CFD campaign | (a) LBM ladder; (b) 2D diffuser up/down sweeps at 5/10/15/17/20°, heave at k = 0.05–1, kerb ramps; (c) 10–20 URANS cross-checks; (d) 3D D3Q27 showcase (stretch) | G5 | `feat(cfd): validated LBM ladder and ground-effect hysteresis dataset` |
| M6 | Evidence-decided hysteresis | serial | G6 | `feat(hysteresis): Bayesian floor-state model selection and dimensionless priors` |
| M7 | Events and attribution | (a) extraction and taxonomy; (b) SCM counterfactual Shapley, PN/PS, explanations | G7, G7-null | `feat(events): probabilistic stall events with counterfactual Shapley attribution` |
| M8 | Decisions | (a) setup space, risk measures, multi-fidelity robust Pareto; (b) EVSI and per-corner kerb policy | G8 | `feat(decision): risk-calibrated setup Pareto fronts and value of information` |
| M9 | Studies | fan-out per circuit (BRN, RBR, MNZ, SPA, COTA-2023, BAK-2022): F1 bench plus F2/F3 prior-predictive runs; ablation agent; OOD agent | G9; ablation table complete; circularity audit | `feat(studies): F1 bench, F2/F3 prior-predictive studies, ablations and OOD suite` |
| M10 | Runtime hardening (can run alongside M9) | streaming API, replay tool, benchmark harness | G10 final | `perf(runtime): sub-millisecond streaming runtime with reproducible latency benchmarks` |
| M11 | Deliverables | (a) static dashboard Artifact (inline D3/Canvas, <5 MB, no network calls); (b) Typst report PDF (reportlab fallback); (c) setup optimizer report; (d) Manim CE video with self-generated visuals only (Remotion fallback) | Deterministic builds; every figure traced to an artifact hash; claims critic passes | `docs(deliverables): dashboard, technical report, optimizer report and explanatory video` |
| M12 | Release audit | loop-until-dry bug hunt; completeness and honesty critics; `docs/mandate_trace.yaml` all green; local tag `v0.1.0-rc` | All gates green or waived with ADR | `chore(release): final audit and v0.1.0-rc` |

**Dependencies:** M0→M1→M2→M3→M4→(M6 needs M5)→M7→M8→M9→M11→M12. M5 runs alongside M3–M4. M10 runs alongside M9.

**MVP cut lines** (drop in this order if time runs short):
- 3D LBM
- RBPF (the IMM-RTS path remains)
- Preisach bank H2 (H0/H1 remain)
- EVSI (the Pareto front remains)
- Remotion (Manim remains)


## Orchestration

# Claude Code multi-agent orchestration

## Roles
- **Orchestrator (single):** owns `contracts/`, `validation/gates/`, the ADRs, integration branches, the GPU schedule, squash commits and milestone summaries for the user. Writes glue code only.
- **Builders:** one per lane, each in its own git worktree at `..\adtfs-wt\m{N}-{lane}` on a transient branch `m{N}/{lane}`. Tests come first, derived from the gate spec. `contracts/` and `validation/gates/` are read-only for builders; a pre-merge diff check enforces it.
- **Adversarial reviewers**, each in a fresh context:
  - *Physics*: units, ISO sign conventions, static equilibrium, limiting cases (V→0, λ→0, w→0, Δh→0), mirror symmetry, energy, conservation.
  - *Statistics*: SBC correctness, leakage, circularity, calibration claims.
  - *Performance*: allocations, p99, thermal contamination.
  - Findings arrive as **failing tests**, never prose alone.
- **Bug hunters:** 3–5 per round, each with a different strategy: hypothesis fuzzing, numba/torch/numpy differential tests, hostile inputs (NaN, duplicate timestamps, gaps, negative dt, extreme speeds), and mutation of invariant code.
- **Critics:**
  - *Completeness*: maps mandate Q1–Q4, user decisions 1–6 and deliverables to evidence in `docs/mandate_trace.yaml`.
  - *Claims/honesty*: every number in docs, dashboard or video must match a gate JSON; banned phrasing includes any F2 validation claim, 100–200 Hz public telemetry, or 30% as fact.
- **Data steward:** licences, rate limits, download allowlist, provenance sidecars.

## Per-milestone loop (Workflow script with resume)
1. Orchestrator freezes contracts and gate specs (SHA-256 recorded in the milestone log) and writes lane briefs. Each brief contains: KB fact IDs, interfaces, acceptance tests, forbidden actions.
2. Fan-out builders in parallel; each lane runs `uv sync --frozen` and `uv run pytest -m "not gpu"` locally.
3. Integrate lanes into `int/m{N}` with no-ff merges; run the full CPU suite, GPU-marked tests and the gate scripts.
4. Reviewers run in parallel on `int/m{N}` → failing tests → fix agents → repeat.
5. **Loop-until-dry:** stop after 2 consecutive rounds with 0 new root-cause defects, or after 6 rounds (escalate). Critical modules need ≥90% branch coverage.
6. Gates pass → squash-merge into main as milestone commit C{N}; delete transient branches and worktrees. Gates fail → ≤3 fix rounds, then a waiver ADR reviewed by the honesty critic and surfaced to the user.
7. The completeness critic updates the mandate trace; the orchestrator posts a milestone summary.

## Compute and background jobs
- **GPU lease:** a file lock `ADTFS_DATA_ROOT/.gpu.lock`, so only one GPU job runs at a time (8 GB).
- **Schedule:** CFD and long Monte Carlo overnight via `run_in_background`, watched with Monitor until-loops.
- **Robustness:** checkpoint every 10 min; resume scripts.
- **Thermal/power:** NVML logging; pause 5 min on persistent HwThermalSlowdown or ≥85 °C; halve batch size on repeat.
- **Latency benchmarks** run only in quiet windows with the GPU idle.
- **Environments:** WSL2/Docker only for XLB and OpenFOAM, keeping I/O on ext4 and copying summaries back; separate uv projects for FastF1 ingestion and video.

## Git and safety rules
- **M0 fetch:** `git -c credential.helper= -c "credential.helper=!f(){ echo username=x-access-token; echo password=$(gh auth token --user <personal-login>); }; f" fetch origin main`. The login is resolved with the `gh` account skill. The token is never echoed, stored or put in the remote URL. Global gh and git accounts stay untouched.
- **Author identity:** repo-local only, set to the user's personal identity.
- **Never:** push, force-push, change global config, write outside the repo/data/worktree roots, or download from non-allowlisted domains.
- **Allowlist:** pypi.org, download.pytorch.org, github.com official orgs, huggingface.co/datasets/dasgringuen, livetiming via FastF1, api.openf1.org, fia.com, arxiv.org, mdpi-res.com, ora.ox.ac.uk.
- **Content:** no copyrighted footage or logos; generic procedurally drawn car.
- **Language:** English for all artifacts, enforced by lint.


## Repository layout

ground-effect-floor-stall-problem-statement/
  README.md  pyproject.toml  uv.lock  CITATION.cff  .gitignore  .github/workflows/ci.yml (local only)
  contracts/                      # frozen pydantic models + JSON schemas per milestone
  configs/
    vehicles/{f2_2024,f3_2025,f1_2022,f1_2023plus}.yaml   # constants + priors (issue-versioned)
    regulations/  tracks/<circuit>/{kerbs,bumps,surface_epochs}.yaml
    scenarios/{stall_16_22mm.yaml,null_floor.yaml}  provenance/{kb_facts.yaml,circularity.yaml}
  tools/ingest_fastf1/            # separate uv project: fastf1==3.8.3, pandas<3 -> Parquet
  src/adtfs/
    core/        units.py schemas.py provenance.py rng.py config.py logging.py
    data/        openf1.py motec.py acgym.py racecar.py store.py audit.py
    track/       registration.py reference_line.py elevation.py kerbs.py roughness.py twin.py
    kinematics/  ct_kalman.py map_matching.py hierarchy.py derive.py bounds.py
    lapsim/      qss.py envelopes.py driver_variability.py
    vehicle/     params.py ride_rm4.py ride_rm7.py tyre.py springs.py aero_map.py underfloor_q1d.py
                 floor_state.py preisach.py contact.py jacobians_codegen.py
    truthsim/    model.py integrators.py sensors.py scenarios.py
    estimation/  imm_ekf.py sr_ukf.py imm_rts.py rbpf.py calibration/ model_selection.py sbc.py provenance_bands.py
    events/      detect.py taxonomy.py attribution.py counterfactual.py explain.py
    decision/    setup_space.py risk.py pareto.py voi.py kerb_policy.py
    cfd/         lbm_warp/ xlb_cases/ openfoam_cases/ benchmarks/ campaigns.py postprocess.py
    runtime/     streaming.py replay.py nvml_monitor.py
    viz/         dashboard/ figures.py
    report/      typst/ build.py
    cli.py
  video/                          # separate uv project (Manim CE) or remotion/ fallback
  tests/  unit/ property/ differential/ integration/ regression/ gpu/  conftest.py
  validation/  gates/g*.py  reports/*.json  ablations/  ood/  plausibility/
  benchmarks/  latency.py  gpu_throughput.py
  docs/  architecture.md equations.md data_provenance.md license_register.md mandate_trace.yaml
         adr/ milestones/ problem_statement/instructions.md references/curated_sources.md
  # data and artifacts live outside the repo at ADTFS_DATA_ROOT (gitignored)

## Novelty claims

- Stochastic hybrid floor-attachment state for ground-effect floors. Each floor side carries a continuous-time Markov switching mode with state-dependent hazards: a stall/reattach threshold pair modulated by rake, roll and speed, plus a disturbance hazard inside the band, coupled to a Goman-Khrabrov convective lag. It reduces to a Preisach relay with zero noise and to GK with zero band width, and is estimated jointly with virtual ride heights by an IMM filter to give calibrated stall probabilities. Acknowledged prior art: GK in ground effect (Jacuzzi and Granlund 2020), relay porpoising simulations, Gadola 2022, Bauer 2025, the stochastic bistable airfoil stall model of Boujo et al. 2025, and IMM filters with state-dependent transitions (Seah and Hwang 2009). The claim is the combination and the probabilistic floor-stall application; no prior art was found in the KB scan or targeted search.
- Counterfactual causal attribution of individual floor-stall events. The ride model is treated as a structural causal model, noise paths are abducted from posterior smoother samples, and an exact Shapley decomposition runs over physically named cause channels (aero squat, braking dive, roll, vertical compression, kerb, bump, roughness, static offsets). It reports probabilities of necessity and two explicit baselines, operating point versus trigger. Causal Shapley values (Heskes et al. 2020) and general physical counterfactual attribution already exist; applying them to vehicle aero and ride events was not found.
- Nyquist-honest virtual ride-height sensing. Every output carries per-frequency-band posterior-to-prior variance ratios and an evidence grade, so high-frequency content generated by the model is never presented as measured. A single state-space model with swappable observation operators upgrades from about 3.7 Hz public kinematics to logger or laser data without retraining.
- Evidence-decided bistability. A spike-and-slab prior on the hysteresis loop width, plus leave-one-motion-out model selection (lag-only vs relay plus lag vs Preisach) on self-generated moving-boundary LBM CFD of the canonical diffuser body, with a check that the procedure recovers known classes. Whether the floor has a static loop becomes a posterior probability rather than an assumption.
- Risk-calibrated setup decisions for frozen-aero spec series. For each F2/F3 setup-catalogue candidate and per-corner kerb policy, the system estimates its probability of Pareto membership under parameter uncertainty (common random numbers, CVaR stall risk, grounding-energy constraint) and ranks candidate measurements by expected value of sample information.
- A tiered, no-inverse-crime validation standard for sensorless motorsport virtual sensors. It combines SBC-validated calibration, a structurally different truth simulator with ground-truth Shapley vectors, independent-physics F317 simulator data at F2/F3 venues, and a circularity registry that stops evidence used for priors from also counting as validation.

## Risks

- Vertical dynamics and stall parameters are not identifiable from public ~3.7 Hz data, so posteriors equal priors and optimizer recommendations are prior-driven. → Publish posterior contraction per parameter and tier; show evidence grades; add a known-setup scenario; run EVSI to specify which team measurement fixes it; present F2/F3 outputs as scenario analysis until grade B or better.
- Inverse crime: the estimator validated on data from its own model looks falsely accurate. → Structurally different truth simulator (twist, floor flex, Bouc-Wen, Preisach, Langevin floor, coherent road); independent AssettoCorsaGym F317 physics; OOD misspecification suite.
- IMM-EKF Gaussian approximation fails near threshold crossings (bimodal ride-height posteriors). → Gauss-Hermite expected transitions; SR-UKF and event-windowed RBPF references; NIS monitoring; offline events use smoothed sampled paths; ablation B9.
- The sub-ms p99 budget is missed on Windows because of scheduler and dispatch jitter. → RM4 fallback; capped substeps; in-numba batch loop; high priority and pinned thread; T1 updates decimated to the model clock; GPU idle during streaming.
- CFD toolchain on Blackwell and Windows: XLB is Linux-only, Taichi is broken, WSL2 GPU passthrough is uncertain. → M1 smoke tests; ADR choosing XLB in WSL2 or a native custom Warp D2Q9 kernel; OpenFOAM Docker cross-check; Taichi and FluidX3D excluded.
- 2D and low-Re LBM does not reproduce 3D edge-vortex breakdown hysteresis, or shows none. → Treat CFD as model-class evidence with a spike-and-slab prior that can shrink the loop width to zero; publish null results; 3D D3Q27 showcase as stretch; no mm thresholds transferred without wide priors.
- AssettoCorsaGym human CSVs lack the needed channels, or F317 files are missing for some tracks. → Audit the file listing and a sample before bulk download; schema-drift-tolerant loader; fall back to synthetic T1 and document the reduced independent validation.
- FastF1 pandas<3 conflict, live-timing endpoint changes or missing sessions. → Isolated uv ingestion venv pinned to fastf1 3.8.3; raw cache; completeness tracking; OpenF1 REST cross-check for 2023+ sessions.
- Licensing: OpenF1 and RACECAR are non-commercial, FastF1 data rights are unclear, GPL tools are involved. → Licence register; research-only tags on derived outputs; GPL tools used as external processes; commercial F2/F3 use routed through team-owned data.
- Shapley attribution is sensitive to baseline choice and correlated channels. → Two explicit baselines; interventions on structural terms, never on speed itself; exact enumeration with common random numbers; sensitivity table; unexplained channel driven by innovation outliers.
- Circular validation, where evidence that shaped priors (COTA, Baku, Gadola trends) is reused as proof. → Circularity registry checked in CI; such items marked consistency-only in reports and never counted as gates.
- Multi-agent integration conflicts and gate erosion under autonomy. → Frozen contracts and gate specs with hashes; builders cannot edit them; squash commits only after JSON gates pass; waivers need an ADR, critic review and user visibility.
- GPU thermal throttling or VRAM contention corrupts long campaigns or benchmarks. → GPU lease lock; NVML throttle-reason logging; checkpoint and resume; duty cycling; benchmarks invalidated when throttle flags are set.
- Deliverable scope (dashboard, PDF, video) crowds out core validation. → Deliverables scheduled after gates; generated from versioned artifacts; MVP cut lines; Typst and Manim with reportlab and Remotion fallbacks.

## Honest limitations

- No public F2 or F3 telemetry or ride-height data exists, so all F2/F3 stall outputs are prior-predictive (grade D) until team logger data is provided.
- Public F1 feeds run at about 3.7 Hz with no vertical channels; ride-height content above about 1.9 Hz is model-generated, and stall localisation from public data is zone-level, roughly plus or minus 20 m.
- The 16 mm stall, 22 mm reattachment and 30 percent loss figures are unverified scenario parameters; the priors put a 30 percent car-level loss in the tail.
- Stall thresholds, loss depth, floor share and lag constants stay prior-dominated without stalls observed in logger or laser data; AssettoCorsaGym F317 is a community mod with no floor-stall hysteresis.
- Self-generated CFD is model-scale (Re about 1e4 to 1e6), mostly 2D and uses a canonical body, so it informs mechanism and model class but not absolute F2 millimetre thresholds or losses.
- The underfloor model is a lumped quasi-1D network: mass balance and bounds are exact for the network, but Navier-Stokes conservation is not enforced online.
- Kerb geometry beyond the FIM 25 mm profile is unknown, and lateral kerb usage is unobservable in public data, so kerb causes are probabilistic.
- Causal attributions are model-relative; unmodelled effects such as tyre temperature, wind, dirty air and floor flex can only appear in an unexplained channel.
- The streaming filter uses Gaussian mode-conditioned approximations; exact posteriors near switching come only from offline smoothing.
- Sub-millisecond latency covers the reduced-order filter; smoothing, calibration, attribution and Pareto studies run offline in seconds to hours.
- Public F1 data exists only as a methodology bench with transfer caveats, and outputs derived from OpenF1 or RACECAR are non-commercial.
- Gadola 2022 parameters and Ruhrmann and Zhang loop limits may remain inaccessible, in which case those plausibility checks are marked not applicable rather than passed.


---


# Judges

## Judge `feasibility` (prefers `physics-first`)

Feasibility-lens verdict, based on read-only probes of this laptop plus source checks.

(1) ENVIRONMENT, verified 2026-09-14.
- 'python' on PATH is 3.11.9. 'py -3.13' (3.13.5) has numpy, scipy, numba, torch, pandas, pyarrow, pydantic, plotly and onnxruntime.
- Not installed: warp, jax, fastf1, hypothesis, pymoo, manim, typst. uv, tectonic and nvcc are absent.
- WSL: docker-desktop is running; Ubuntu is stopped.
- nvidia-smi: 8151 MiB, compute capability 12.0. power.limit is N/A (default 80 W, max 115 W), so the power limit cannot be set from software.
- The folder holds only instructions.md, sources.md and the empty 'Dimensionless' file. README.md exists only on origin/main, so either bootstrap recipe (checkout --track, or reset then checkout) works without untracked-file conflicts.

(2) MEASURED LATENCY. In-memory numba, normal priority, unpinned, machine shared with other work.
- Dense allocation-free IMM-EKF core (n=21, M=4, 3 measurements): p50 105 us, p90 171 us, p99 473 us, p99.9 1.25 ms, max 11.1 ms. 357 of 200k calls exceeded 1 ms. This is before mixing, hazard quadrature or substeps.
- 14x14 LU: p50 2.0 us, p99 20 us, p99.9 140 us, max 1.55 ms.
- The physics-first deterministic tick (a few LUs plus closed-form aero) is the credible sub-ms path.
- PRISM's RM7/M=4 G10 gate is at real risk.
- Every 'max <= 1 ms' gate (physics-first G17, data-engine L2, PRISM G10) depends on Windows scheduling luck. Replace them with p99/p99.9 plus a paced deadline-miss rate at HIGH priority on a pinned core (realtime-19/20/29).

(3) DATA. All three designs mis-scope the shared ride-height ground truth.
- AssettoCorsaGym F317 human laps (BRN 247 / RBR 142 / MNZ 117) are raw MoTeC .ld (~21.5 MB per stint), .ldx and .pkl (~34 MB), not CSV.
- The repo's motec_loader keeps 24 channels resampled 50 Hz -> 25 Hz. SuspensionTravel, damper potentiometers, cgHeight, pitch and roll are only in the .ld.
- The bundled .ld reader credits GPL-3.0 gotzl/ldparser. A clean-room or externally invoked .ld parser plus a channel audit must move into M1.
- Check whether an AC rideHeight channel was recorded (inferred, unverified).
- Do not unpickle the .pkl files; unpickling runs code from the file.

(4) TOOLCHAIN.
- XLB '0.3.2' does not exist. PyPI latest is 0.3.1 (Jan 2026), requiring jax>=0.8 and warp>=1.10; it is Linux-only.
- Manim 0.21.0 bundles PyAV (av>=15), so no system ffmpeg is needed. MathTex still needs LaTeX, so render equations through typst (0.15 abi3 win wheel exists) or mathtext.
- Two-copy D3Q19 at 45M cells (~7.6 GB) will OOM on 8151 MiB. Cap 3D XLB at about 25-30M cells.

RANKING.

PHYSICS-FIRST is the most buildable.
- Its environment facts come from probes, and its kernel is deterministic and allocation-free.
- Its reduced-order bounds are provable. I re-derived T2/T3: d(N/D)/d(eta) = (1+K)(n_e - n_x)/D^2 >= 0, and D >= K + AR^-2 > 0.
- CFD runs in the background with fallbacks, and offline compute is mostly forward simulation.
- Weaknesses are all in verification. Its ride-height, coverage and event gates use data from its own ROM (inverse crime). The Rice hazard linearizes exactly where stalls occur (packers, kerbs). The F2 floor geometry its AR thresholds need is not public.

ESTIMATION-FIRST (PRISM) has the best verification design and the best de-risking order.
- Strengths: a structurally different truth simulator, a circularity registry in CI, a null world, circuit holdout, and M1 audits first.
- It carries two pieces this laptop cannot run as specified: a frozen SBC gate (N=300 hierarchical DE-MCz runs) and a heavy IMM streaming core.
- Its kerb Bernoulli inputs are moment-matched online.
- Its 2D-LBM model-class decision cannot see 3D vortex breakdown.

DATA-ENGINE-FIRST is the least feasible.
- It puts a custom D3Q27 esoteric-pull/FP16/moving-IBB LBM and a 120-350 GPU-h campaign on the critical path.
- The C3 body resolves the loop band with ~10 gap cells, in a domain that violates the cfd-25 blockage limits.
- At the achievable Re, either the boundary layer fills the gap or a wall model decides separation (cfd-23/24).
- It supervises the memory state with reversed-wall-shear area, which mislabels the high-downforce plateau (aero-02, src-aero-20).
- Likely outcome: weeks of GPU time for a null or non-transferable loop, ending on the same literature priors.

RECOMMENDED SYNTHESIS.
- From physics-first (backbone): numba tick, Venturi head, pH vehicle, ROM ladder, claim verifier, and the G7 AC-gym kinematic test.
- From PRISM:
  - M1 data and toolchain audit, including .ld parsing.
  - The truth simulator, circularity registry and null world.
  - Evidence grades and per-band information ratios.
  - Spike-and-slab prior on Delta_h, and joint L/R modes.
  - Operating-point vs trigger Shapley baselines.
  - SBC scaled down to RM4 short windows (N~100) or made amortized; EVSI as a stretch goal.
- From data-engine-first:
  - The Truth-Sim degrader and error-vs-rate curve.
  - The loop-existence protocol and analytic moving ground, run as a 2D-first background CFD lane that never gates the student.
  - The hysteresis-cost metric, the memoryless-map optimizer baseline, and the pre-push hook.
- Milestone order: environment and data audits; then kernels, truth-sim and kinematics in parallel; closures from literature (CFD refines them later); events; optimizer; deliverables.

CRITICAL FILES for implementation (planned, greenfield), under <home>\Documents\GitHub\ground-effect-floor-stall-problem-statement-main:
- src\adtfs\core\step_numba.py
- src\adtfs\aero\venturi.py
- src\adtfs\aero\hysteresis.py
- src\adtfs\vehicle\ph_model.py
- src\adtfs\ingest\assetto_gym_ld.py
- src\adtfs\truthsim\generator.py
- configs\vehicles\f2_2024.yaml

### physics-first — rigor 8, feasibility 6.5, innovation 7.5, coverage 9, V&V 6.5 (total 37.5/50)

**Fatal flaws**

- Inverse crime in the decisive physical gates. G11(a)-(c), G12 and G13 score ride-height RMSE, 50/90% coverage and event precision/recall/cause top-1 on 'twin' data generated by the same pH vehicle, Venturi head, hybrid hysteresis and Rice hazard. These gates can pass with wrong floor physics. There is no structurally different truth simulator and no circularity registry, and the G16 plausibility cases (COTA 2023, Baku 2022, 2022->2023) are also prior sources.

- The only independent ride-height truth is mis-scoped as an AssettoCorsaGym 'schema-drift CSV' loader (groundtruth-13). Checked on HF: human F317 stints (BRN 247 / RBR 142 / MNZ 117 laps) are raw MoTeC .ld (~21.5 MB), .ldx and .pkl (~34 MB). The repo's motec_loader keeps only 24 channels resampled from 50 Hz to 25 Hz: speed, world_position_x/y, accelX/Y, slip, yaw and similar. SuspensionTravel, damper pots, cgHeight, pitch and roll exist only in the .ld, and the bundled reader credits GPL-3.0 gotzl/ldparser. Without a clean-room .ld parser and a channel audit, G11's independent check and part of G7 silently collapse.

- The stall coordinates (area ratio, rake, roll) need F2/F3 floor geometry that is not public: throat/exit gaps and widths, x-stations, h0(x,y) and edge sealing. The only open F2-family map shows no steady stall down to FRH = 0 mm (aero-07). The claimed cross-pack transferable thresholds and the G16 natural experiment (+15 mm edge / +10 mm throat lowering stall exposure) are therefore direct consequences of invented geometry, not falsifiable predictions.

- The Rice level-crossing stall hazard assumes stationary Gaussian roughness passed through a linear H_AR(f;v). Stalls happen during packer and bump-rubber engagement, kerb square waves and localized bumps, which are non-Gaussian, non-stationary and strongly nonlinear (track-18). P_s, P_a and sigma_A cannot be identified at L-A, so the hazard can dominate public-data stall probabilities while remaining effectively unconstrained.

- Hard gates that will block milestone commits. G5 requires numba vs torch agreement <=1e-9 m with identical events through Newton iterations, contact kinks and relay thresholds, where operation-order round-off flips crossings. G17 requires max <=1 ms on Windows; a probe here measured a 14x14 LU at p50 2 us but max 1.55 ms, and 357/200k IMM-EKF calls exceeded 1 ms. The 3D cap of 45M cells in two-copy D3Q19 (~7.6 GB) will OOM on 8151 MiB under WDDM.

**Ideas to graft**

- Deterministic, allocation-free numba float64 tick with the whole loop inside numba and a flat state of ~64 doubles. Bootstrap must call 'py -3.13' explicitly (re-verified: PATH python is 3.11.9). This is the only latency budget backed by measured probes, and my LU probe matches its p50.

- Lumped Venturi-diffuser head with provable structure. D >= K_t + AR^-2 > 0 keeps suction finite. Downforce is non-decreasing in X; I re-derived d(N/D)/d(eta_D) = (1+K_t)(n_e - n_x)/D^2 >= 0. Total pressure is non-increasing, station mass flux telescopes, and the closures eta_D and C_pb are bounded interpolations in X.

- Port-Hamiltonian 4/7-DOF vehicle with a discrete-gradient integrator and aero as a port. Aero work per cycle vs damper dissipation becomes an auditable porpoising criterion. It keeps explicit datums (plank top; t_pl 5/4 mm F2/F3, 10/9 mm F1), one-sided tyre and plank contact, and Archard plank wear.

- Occam-gated ROM ladder (ROM-0..ROM-4) with promotion thresholds, including 'GK-only must fail the static-loop test'.

- G7 as an executable kinematic test. AssettoCorsaGym world position and speed are downsampled to 3.7 Hz with 40 ms-quantized jitter, 1 km/h and 0.1 m quantization. Add FastF1 lap-time closure and a FastF1-vs-OpenF1 cross-source check.

- Streaming kerb latent via branch-and-merge: 2-4 vehicle copies, only inside kerb zones.

- G19 claim verifier (every number traced to metrics JSON or a KB id), a paced 1 kHz deadline-miss test, numba NRT allocation counting, and exclusive benchmark windows.

- Minimal counterfactual setup-fix search by bisection with common random numbers, and a CVaR0.9 stall-deficit objective under a plank-wear constraint.

### data-engine-first — rigor 6, feasibility 4, innovation 8, coverage 8, V&V 7 (total 33.0/50)

**Fatal flaws**

- Critical path M0->M1->M5->M6->M7->M8->M9 gates distillation of the only runtime model on two things: a from-scratch Warp D3Q27 LBM (KBC, esoteric pull, FP16 shifted DDFs, interpolated moving-ground bounce-back with refill, non-inertial forcing), then 120-350 GPU-h of duty-cycled campaigns (4-7 weeks at the 80 W default limit). The design's own fallback ('no loop -> literature priors') is where the other designs start, so this is a likely multi-week dead end.

- C3 cannot reproduce the target flow. The loop band h/d 0.17-0.22 at d = 50 cells gives ~9-11 gap cells. At resolved Re_W ~1e4 the diffuser-inlet laminar boundary layer (delta ~8 cells) fills the gap, which is the viscous loss-of-downforce regime, not the Re~1e6 Southampton regime. At Re_W ~6e5 the first cell is at y+ ~240, and an equilibrium wall model that cannot capture pressure-gradient separation decides the stall (cfd-23, cfd-24). The CFD 'ground truth' will be empty or physically wrong.

- The domain budget contradicts cfd-25. A body 430 cells long and 100 cells wide in 55-80M cells forces ~10-15% blockage and truncated upstream and wake regions, which shift base pressure and stall heights. A three-level grid study (G10) cannot fit in 8 GB. Also, 'XLB 0.3.2' does not exist: PyPI latest is 0.3.1 (Jan 2026), it requires jax>=0.8, and it is Linux-only per cfd-05.

- The memory state is supervised with the wrong observable. X_CFD = 1 - reversed-wall-shear area fraction flags the peak-downforce plateau as partly stalled, because a separation bubble exists there (aero-02, src-aero-20), whereas the documented stall is edge-vortex burst and asymmetry. Wall-shear sign is also the least reliable LBM output at ~10-cell gaps with bounce-back walls and wall models. Through C_L = C_L,sep + X*dC_L the student would under-predict high-branch downforce.

- Even a successful campaign leaves F2/F3 millimetres prior-driven (kappa_h ~ LogNormal(0, 0.35), unknown l_ref, floor share 0.4-0.7). The dominant cost buys no F2/F3 identifiability, and the 2D C1/C2 slabs cannot contain the 3D vortex-breakdown mechanism.

**Ideas to graft**

- Structurally different Truth-Sim (7-DOF, nonlinear tyres, floor flex, Bouc-Wen, fuel and tyre growth, +/-30% misspecification) plus a telemetry degrader: async car/pos at mean 255/288 ms, 40 ms clock quantization, integer km/h, binary brake, dropouts. Publish an error-vs-rate curve at 3.7/10/25/60/200 Hz.

- CFD loop-existence protocol as a background, non-gating lane: two-branch holds >=100 L/U restarted from down-sweep and up-sweep checkpoints, an impulse perturbation of the upper branch, a 10-degree no-loop control, and null results reported explicitly.

- Body-fixed lattice with an analytic moving ground plane for heave and pitch. The link fraction q is closed-form for a plane, so the body needs no re-voxelization. Kernel launches are chunked under the WDDM TDR limit.

- Contraction-stable attachment ODE tau*dX/dt = -(X - g) with an exact exponential update bounded in [0,1]. It nests GK (Delta->0) and relay/Preisach (tau->0). Initialize X0 = 0 inside the band after data gaps.

- Interventional Shapley over 8 excitation groups (256 batched rollouts, exact efficiency), plus a per-event 'hysteresis cost' vs a memoryless counterfactual.

- Setup optimizer benchmarked against the same NSGA-II on a memoryless steady map, to show where steady maps recommend setups that become unsafe once memory is modelled.

- Pre-push hook that aborts pushes; licence register checked in CI; GPL tools by file exchange only; FluidX3D excluded.

- Design-intent priors: smaller dC_L prior for F3, porpoising penalty for F2 at nominal setups.

### estimation-first — rigor 7.5, feasibility 6, innovation 8, coverage 9, V&V 8.5 (total 39.0/50)

**Fatal flaws**

- The pre-registered SBC gate cannot be computed on this laptop. It specifies N=300 replicates and L=99 draws, each a hierarchical DE-MCz run with split-R-hat<1.01 and ESS>400 over filter likelihoods. My rough estimate is hundreds to thousands of device-hours even with RM4 and short windows, and torch-batched per-step filters are kernel-launch-bound (realtime-05/06). Gates are frozen and waivers need ADRs, so autonomous agents can burn weeks. Amortized or small-N SBC is required.

- Streaming gate G10 is likely to fail as specified. A measured allocation-free numba IMM-EKF core here (n=21, M=4, dense, 3 measurements, Joseph form) gave p50 105 us, p99 473 us, p99.9 1.25 ms and max 11 ms. That excludes IMM mixing (M^2 covariance spreads), 7-point Gauss-Hermite hazards and up to 4 contact substeps, against gates of p99 <=0.5 ms, p99.9 <=0.8 ms and max <=1.0 ms.

- Kerb use u_k ~ Bernoulli(pi_k) enters an EKF whose modes cover floor attachment only. Online, the kerb input is moment-matched to a Gaussian, which distorts exceedance probabilities at kerb strikes, the headline curb use case. Correct bimodality exists only in the offline RBPF.

- The bistability model class (G6, spike-and-slab Delta_h) is decided from 2D D2Q9 diffuser slabs, which cannot represent the 3D edge-vortex burst and asymmetry behind the documented loop (src-aero-01/04, hysteresis-05). Model-class recovery on synthetic replicates validates the procedure, not its physical relevance, so the floor can be assigned a confident but wrong memory class.

**Ideas to graft**

- M1 audits before any modelling. Include an AssettoCorsaGym channel audit extended to raw .ld parsing (the .pkl lacks vertical channels), native Warp smoke, XLB in WSL2, OpenFOAM in Docker, Manim/Typst smoke, and FastF1 unit/offset checks.

- No-inverse-crime truth simulator: chassis twist, floor flex, Bouc-Wen bump rubbers, Maxwell damper lag, a 16-relay Preisach floor with Langevin intermittency, coherent L/R road, sensor artefacts, 5 kHz discrete gradient. Pair it with a circularity registry enforced in CI.

- G7-null world: a non-stalling floor with false events <=0.05 per lap and mean zone p_stall <=0.05. Add a circuit-level holdout: BRN train, RBR validate, MNZ test.

- Evidence grades A-D and per-band information ratios iota_b (<1 Hz, 1-3 Hz, >3 Hz) on every output, so model-generated high-frequency content is quantified and never shown as measured.

- Spike-and-slab prior on loop width with P(Delta_h=0)=pi0, joint L/R floor modes, and an in-band disturbance hazard that reproduces the unstable high-downforce branch (hysteresis-05).

- Lagged aero-damping diagnostic c_aero(w) = -k_a*tau/(1+w^2*tau^2): the porpoising indicator Lambda = c_mech + c_aero < 0, and static divergence when k_aero/k_mech > 1.

- Shapley attribution at two explicit baselines (operating point vs trigger) with probabilities of necessity. Report P(Pareto membership) under parameter uncertainty and use EVSI to rank which team measurement to buy.

- Pre-registered gate specs hashed at milestone start. Waivers need an ADR, critic review and user visibility, and MVP cut lines are ordered in advance.

## Judge `impact` (prefers `estimation-first`)

From the pit wall, all three designs are prior-predictive for the F2-2024/F3-2025 until team logs exist. There is no public F2/F3 telemetry (telemetry-22/23, vehicle-08, groundtruth-18), the public F1 feed runs at about 3.7 Hz (telemetry-06/07), and the 16/22 mm and 30% figures are unverified (aero-20). So the winner is not the design with the most sophisticated floor physics. It is the one that (1) states honestly what it knows, (2) turns that into setup, driving and measurement decisions, and (3) validates without fooling itself.

Estimation-first (PRISM) wins on all three counts:
- Evidence grades and band-wise information ratios make uncertainty legible to a skeptical engineer.
- Two-baseline counterfactual Shapley with probability of necessity separates 'car too low' (setup) from 'kerb tipped it' (driving line), and has an explicit unexplained channel.
- EVSI turns grade D into a concrete plan of what to log next, and per-corner kerb policy plus P(Pareto membership) map directly onto decisions.
- Its verification is the only one free of inverse crime: a structurally different truth simulator, SBC, a circularity registry, a null-floor world, independent F317 physics at F2/F3 venues, and pre-registered hashed gates.

PRISM's weaknesses must be fixed in the final plan:
- Do not update the loop-width prior from 2D CFD.
- Make SBC amortized or reduced-model so it cannot stall the critical path.
- Withhold kerb and setup advice below grade B.

Physics-first is the most feasible and most physically structured, with measured latency probes, provable Venturi monotonicity, the Rice roughness-to-hazard link, pH aero-work porpoising diagnostics, a per-event minimal-setup-fix card, and a pushrod-gauge/laser team observer. Its stall validation, however, is circular and its natural-experiment test is tautological. Graft its floor and vehicle ROM, fix card, Rice hazard and team observer into PRISM.

Data-engine-first asks the scientifically right question (does a static bistable loop exist?) and has excellent ideas: hold/impulse loop protocol, X supervised from reversed shear, hysteresis cost, memoryless-vs-memory optimizer comparison. But it puts a from-scratch research LBM with 2.5-cell hysteresis bands and unvalidated separation wall models on the critical path. Its canonical bluff-body result then reaches Dallara millimetres only through a fudge prior. Keep it as a bounded, off-critical-path 3D mechanism study feeding PRISM's model selection.

### physics-first — rigor 8, feasibility 8, innovation 8, coverage 9, V&V 6.5 (total 39.5/50)

**Fatal flaws**

- Inverse crime in the core claim. The stall-detection, uncertainty and attribution gates (G11a/b, G12, G13) are scored on twin experiments generated by the same ROM family, with injected causes. Precision, recall and cause-accuracy will be inflated and say nothing about whether the detector finds real stalls. The only independent truth is AssettoCorsaGym F317 (groundtruth-12), which covers the ride-height chain and has no floor-stall physics.

- G16 is tautological but is sold as a pre-registered falsification test. Putting the 2023 floor-edge +15 mm and throat +10 mm (vehicle-11) into the pack lowers modeled stall exposure by construction. No public measurement of 2022 vs 2023 stall exposure exists to compare against, so the test cannot fail.

- X relaxes toward T = 1 - p, where p is a Markov stall probability that also carries road-ensemble and epistemic uncertainty. On a single measured team lap this produces a physically non-existent half-attached floor. Because downforce is nonlinear in X through D(eta_D), downforce and deficit impulses are Jensen-biased near the thresholds, which is exactly where packer and ride-height decisions are made.

- Thresholds live in area-ratio coordinates that need h0(x,y), throat and exit widths, and the exit gap of the Dallara F2-2024 and F3-2025 tunnels. None of these is public (vehicle-20; aero-07 gives only GP2 percentages). The provable Venturi structure therefore rests on unconstrained geometry priors, and the per-event 'minimal setup fix' in mm is a prior artifact until team aero maps or lasers arrive.

- The Rice level-crossing in-band hazard assumes a stationary Gaussian gap process driven by a class-A roughness prior that has no measured racetrack PSD behind it (track-17/18). Real triggers are localized, non-stationary defects (track-18, track-22), so venue risk rankings built on this hazard are prior-driven. G5 (numba vs torch float64 within 1e-9 m and identical events through contact switching near the separatrix) may be unattainable on GPU and block M3.

**Ideas to graft**

- Allocation-free numba hot loop sized from measured probes on this laptop (3x14x14 LU p50 3.2 us, p99 8.7 us), and an explicit py -3.13 bootstrap because PATH python is 3.11 without NumPy

- Lumped Venturi-diffuser closure with provable monotonicity: stall can never raise downforce, total pressure is non-increasing, and denominator D >= K_t + AR^-2 > 0

- Stall thresholds in area-ratio/rake/roll coordinates, with a sign-constrained Kekus rake prior and a hysteresis width allowed to reach zero

- Rice level-crossing in-band hazard: ISO 8608 PSD passed through the vehicle transfer function and low-passed by the relaxation time, turning venue roughness class into stall risk

- Port-Hamiltonian discrete-gradient vehicle model with exact aero work per cycle, used as a porpoising classifier (aero work > damper dissipation, 3-8 Hz, Floquet multipliers)

- Per-event 'fix card': a counterfactual do() search with common random numbers for the smallest static RH or packer-gap change that removes the event

- Team-mode GPB1/IMM observer fusing F2-legal pushrod strain gauges (Art. 8.4) with laser RH, so the downforce-vs-RH hysteresis loop is measured directly

- Identifiability and Sobol tables per data level, delivered to the team as a 'what to log' document

- Ride-height datum stored with every threshold (plank top: 5 mm F2/F3, 10 mm F1), plus Archard plank-wear accumulation at the rear holes against the 4 mm legality limit (vehicle-21)

### data-engine-first — rigor 7, feasibility 4, innovation 8, coverage 8, V&V 7 (total 34.0/50)

**Fatal flaws**

- The critical path M5->M6->M7->M8->M9 hinges on a from-scratch Warp D3Q27 LBM that stacks esoteric-pull in-place streaming, FP16, Bouzidi moving-wall boundaries with refill, KBC and non-inertial forcing on Windows/Blackwell. The design's own risk list admits that esoteric pull conflicts with interpolated BCs that need neighbour post-collision populations. A single boundary-force bug corrupts forces exactly in the hysteresis band, and any schedule slip blocks the student, event engine, optimizer and every deliverable.

- The resolution cannot support 'ground truth'. With d = W/2 = 50 cells, the Southampton loop (h/d 0.17-0.22, hysteresis-05) sits at 8.5-11 cells of gap, so the whole bistable band spans about 2.5 lattice cells and the floor and belt boundary layers are sub-cell. At Re_W up to 6e5, the wall models are unvalidated for pressure-gradient separation (cfd-23 verifier, cfd-24). Loop existence, fold heights and branch C_L become grid and wall-model artifacts, and G10's 'GCI < 10% or flagged under-resolved' escape lets them through.

- The transfer gap defeats the investment. Rake and edge leakage can suppress diffuser stall entirely (src-aero-07/08), the F3 was designed for low ride-height sensitivity (vehicle-06), and the F2 floor is deliberately not overdriven (vehicle-20). A 17-degree bluff-body loop reaches F2 millimetres only through kappa_h ~ LogNormal(0,0.35) and ell_ref priors, so 150-350 GPU-h does not shrink the dominant F2/F3 uncertainty. Before team data, operational value equals that of the cheaper designs.

- The quasi-1D conservation head is only a feature source whose weight an ablation decides. Delivered downforce comes from branch maps times a tanh correction, so the advertised exact channel mass-flux invariant need not constrain the numbers a race engineer sees.

- In public mode the disturbance-triggered collapse uses a 5-60 Hz RMS of h-double-dot that is entirely model-generated from road priors (telemetry-24, Nyquist about 1.85 Hz). P(stall) therefore carries injected prior noise, and the interventional Shapley share given to kerb/bump/roughness mostly reflects assumed excitation. Streaming latencies are unmeasured estimates.

**Ideas to graft**

- Loop-existence protocol: two-branch hold tests of at least 100 L/U at the same height, an impulse perturbation of the upper branch, and a 10-degree no-loop control. Run it as a bounded, off-critical-path 3D mechanism study on XLB in WSL2, not a production engine

- Supervise the attachment state from CFD per side as 1 minus the reversed-wall-shear area fraction of the diffuser

- Per-event hysteresis cost (severity minus the memoryless counterfactual): downforce lost only because the floor did not re-attach, which justifies packer or static-RH changes

- Run the setup optimizer twice, hysteresis-aware and with a memoryless steady map, and flag setups the steady map calls safe but memory makes unsafe (the problem statement's core claim, made testable)

- Error-vs-sampling-rate curve from a degraded Truth-Sim (3.7/10/25/60/200 Hz/1 kHz), telling the team what logging rate the question needs

- Initialize X on the low (stalled) branch whenever history is unknown inside the band (hysteresis-05 verifier)

- Truth-Sim with +/-30% parameter misspecification, Bouc-Wen bump rubbers, floor flex, fuel burn and tyre growth

- Chunked Warp kernel launches under the WDDM TDR limit, and bytes-per-cell sizing tables (233/125/71 B for D3Q27) for campaign planning

### estimation-first — rigor 7.5, feasibility 6.5, innovation 8.5, coverage 9, V&V 9 (total 40.5/50)

**Fatal flaws**

- Model-class selection (H0 lag-only / H1 relay / H2 Preisach) and the spike-and-slab P(dh > 0) are updated from mostly 2D D2Q9 CFD, with 3D only a stretch goal. Diffuser hysteresis is a 3D edge-vortex breakdown and asymmetric-burst phenomenon (src-aero-01/04, hysteresis-05). A 2D null result would shrink the F2/F3 loop-width prior toward zero for the wrong reason and systematically under-predict stall. CFD evidence must be conditioned on dimensionality, or a 3D mechanism case made mandatory before G6.

- Heavy statistical compute sits on the critical path. G4-SBC needs N = 300 replicate DE-MCz calibrations (split-R-hat < 1.01, ESS > 400) through batched IMM filters, G6 needs 500 model-recovery replicates, and EVSI is a nested Monte Carlo. On an 8 GB / 78 W throttling laptop that is plausibly weeks, and an incomplete SBC blocks M4 and everything downstream unless amortized or reduced-model SBC is allowed.

- The streaming filter is a Gaussian mode-conditioned IMM-EKF, where the hazard switches across a narrow sigmoid on h-tilde and ride-height posteriors become bimodal at packer and plank contact. Streaming p_stall can be over-confident exactly at threshold crossings. G7 tolerates only 0.80 top-1 agreement between online provisional and offline Shapley attribution, so explanations can flip between the pit wall and the debrief, which destroys engineer trust.

- In public mode every F2/F3 decision output (P(Pareto membership), per-corner kerb policy) is grade D and prior-driven (telemetry-22/23, vehicle-08). Without a hard rule withholding kerb-policy and setup recommendations below grade B, prior artifacts would reach drivers as driving-line advice.

- Online mechanics use semi-implicit symplectic Euler with only bounded energy drift, while the porpoising indicator relies on damping and energy balance. Streaming porpoising flags can therefore be integrator artifacts; exact discrete passivity exists only offline.

**Ideas to graft**

- Evidence grade (A lasers / B IMU+pots / C public / D prior-only) on every output, plus per-frequency-band posterior/prior information ratios, so model-generated content above Nyquist is never shown as measured

- Two-baseline counterfactual Shapley (operating point vs trigger) with probability of necessity and an explicit 'unexplained' channel driven by innovation outliers; this separates a setup-too-low cause from a kerb trigger

- EVSI ranking of the next measurement or test (lasers, pushrod gauges, straight-line RH sweep, kerb test) by decision regret, which turns grade D into a concrete data-acquisition plan for the team

- Per-candidate probability of Pareto membership under posterior resampling with common random numbers, CVaR stall risk and a grounding-energy constraint, plus per-corner kerb-use policy

- Structurally different truth simulator (twist, floor flex, Bouc-Wen, 16-relay Preisach with Langevin intermittency, coherent road, 5 kHz discrete gradient) plus a CI-checked circularity registry

- Null-floor world false-event gate and an OOD test capping misattribution of non-floor downforce loss (gust, dirty air) to floor stall at 10%

- Anchor circuits shared by TUMFTM, AssettoCorsaGym F317, FastF1 and the F2/F3 calendar (Barcelona, Red Bull Ring, Monza) with circuit-level holdout; AC-gym channels audited before bulk download

- Analytic lagged-aero damping c_aero(w) = -k_a tau1/(1 + w^2 tau1^2) and porpoising index Lambda = c_mech + c_aero(w_n) < 0 as a cheap setup-screening metric

- Spike-and-slab prior on loop width with model-class recovery checks, so the existence of a static loop becomes a posterior, not an assumption

- Frozen, SHA-256-hashed gate specs that builders cannot edit, and a report quoting only numbers present in gate JSON

## Judge `physical-rigor` (prefers `physics-first`)

I scored these as a ground-effect aerodynamicist. I re-derived the core equations of all three designs and re-read the diffuser section of the primary review (Zhang, Toet & Zerihan 2006, Appl. Mech. Rev. 59, pp. 40-42). That review establishes the following:
- The 17-degree loop sits at h/d ~ 0.17-0.21 on a 3D bluff body (L/W 4.3, Re_W up to 6.4e5, moving ground).
- Ramp separation is already present on the high-downforce branch, from h/d ~ 0.35.
- The stall is the breakdown of one edge vortex, with asymmetric reversal.
- The upper branch falls to the low curve under any disturbance, and tunnel start-up inside the loop settles on the low curve.
- Reynolds number did not shift the critical height.
- Low-angle diffusers show no loop.
- Peak downforce collapses at h/(d*theta) ~ 0.7.

Physics-first has the most rigorous and self-consistent core. Its Venturi closed forms, monotonicity and total-pressure theorems, port-Hamiltonian discrete-gradient ride model, 1/h squeeze added mass, and ISO 8608/Rice spectral hazard all check out dimensionally and algebraically. Its area-ratio stall coordinate is physically backed: the h/(d*theta) collapse implies a near-constant AR ~ 6 at peak, matching the AR < 6 rule. Its errors are real but fixable: the mean-field X = 1 - p coupling, a Rice-only in-band hazard, cosmetic mass and pumping guarantees, a structural rake-sign mismatch, and closures fitted to 2D CFD.

Estimation-first has the soundest hybrid-state formulation (mode-conditioned IMM, band-uniform A->S hazard) and the strongest V&V governance. Physically it is thinner: no added-mass regime, an undefined disturbance energy, and a headline 'evidence-decided bistability' built on 2D CFD, which cannot contain the 3D edge-vortex mechanism.

Data-engine-first understands the experiment best: geometry matched to Table 2, a full-width asymmetric domain, hold tests, impulses, a 10-degree control, and low-branch initialization. But its supervised memory label (reversed-shear fraction) contradicts the review, and its 50-cell half-width lattice puts the whole loop band within ~2 cells. It also has a dimensional error in the collapse term and unspecified far-field heave BCs, all on a very high-risk GPU-numerics critical path.

Recommended plan: use the physics-first ROM as the backbone and graft in the following.
- From estimation-first: IMM mode conditioning, the band-uniform hazard, iota_b information bands, the structurally different truth simulator, the SBC, null-world and misattribution gates, and the circularity registry.
- From data-engine-first: the 3D full-width CFD protocol as background prior evidence only. Fix it with a vortex- or branch-based attachment observable and (U, -dz/dt) far-field boundary conditions.
- A diffuser-angle holdout test: fit 17 degrees, predict 5-20 degrees.
- Explicit throat-compressibility accounting (local Mach ~ 0.4-0.5 at 335 km/h). The problem statement's 'choke' is vortex-breakdown and viscous blockage, not compressible choking.

### physics-first — rigor 7.5, feasibility 6, innovation 8, coverage 9, V&V 6.5 (total 37.0/50)

**Fatal flaws**

- Mean-field hysteresis coupling. X relaxes toward T = 1 - p, where p is a stall probability, and X drives eta_D, C_p,b, downforce and the heave/pitch ports. Because (u_t/U)^2 = (1 - C_p,b(X))/D(eta_D(X)) is nonlinear in X, F(1 - p) is not equal to p*F_stalled + (1 - p)*F_attached. Any intermediate p creates half-stalled downforce states that never physically occur, biases the deficit-impulse severity, and smears the switching-driven limit cycles that porpoising detection needs. It needs mode-conditioned states (IMM) or a sampled mode per ensemble member.

- The in-band collapse law is only partly faithful to the evidence. With the Rice level-crossing hazard, the high-downforce branch fails only when unresolved gap fluctuations geometrically reach AR_s. The primary review (hysteresis-05; Zhang/Toet/Zerihan 2006 sec. 5.4, re-read) says the upper branch drops to the low curve under any disturbance anywhere in the b/c band, and that the b/c flow is itself unsteady. On smooth asphalt deep inside the band this ROM would keep the floor attached indefinitely. A band-uniform intrinsic A->S hazard is missing.

- Two 'exact by construction' guarantees are partly cosmetic. (1) T4 telescopes station fluxes, but every pressure station uses the single throat velocity u_t/a(x), so squeeze (dV/dt) and edge (q_e) fluxes never reach the pressure field. (2) The multiplicative pumping factor g_sq (up to 1 + beta on integrated force) side-steps the T3 total-pressure bound. In addition, tyre growth c_g*v^2 and input-dependent road/squeeze-mass terms make H time-dependent, so the discrete energy identity needs an explicit dH/dt port term to be exact.

- Rake response has the wrong structural sign. Nose-down rake lowers h_t and raises AR, which increases throat suction and moves the tunnel toward AR_s. Kekus-Kumor & Angland measured the opposite: a lower throat suction peak, less in-diffuser recovery demand, and stall suppression (src-aero-07). Correctness therefore rests entirely on an uncalibrated beta_theta, and the axle balance shift with rake is wrong, which would mis-rank static FRH/RRH in the optimizer. The AR coordinate also needs Dallara tunnel throat/exit geometry, which is not public, so the claimed cross-pack transfer cannot be verified.

- The mechanism is calibrated in the wrong dimensionality. Throat Cp, loss depth and heave loop area/phase are fitted to 2D CFD, where edge vortices, the documented cause of the loop (src-aero-01/04), cannot exist, and the 3D run is only optional. G10 is a fit-quality gate against the same digitized loop it calibrates on, not a prediction. G16's 2022->2023 'falsification' is tautological, because raising floor geometry at identical kinematics must lower stall exposure in any gap-threshold model, and in reality teams re-lowered static heights. The G11a/G13 twin tests reuse the ROM's own structure (inverse crime).

**Ideas to graft**

- Lumped Venturi-diffuser tunnel with closed forms I re-derived and verified. (u_t/U)^2 = (1 - C_p,b)/D with D >= K_t + AR^-2 > 0 gives finite suction. d(N/D)/d(eta_D) = (1 + K_t)(n_e - n_x)/D^2 >= 0 makes 'stall can only reduce downforce' a theorem. The total-pressure coefficient 1 - (u_t/U)^2 [K_t + (1 - eta_D)(1 - a^-2)] is non-increasing along x. The friction term K_t ~ C_f*L/(2h) reproduces the viscous region-d blockage at very low heights.

- Area ratio as the stall coordinate, with rake/roll/Re shifts and a softplus width that can reach zero. This is physically supported: the review's collapse of peak downforce at h/(d*theta) ~ 0.7 (Fig. 15) implies AR ~ 1 + L_o*tan(theta)/(0.7*d*theta), which is nearly angle-independent. My estimate for the Southampton body (L/W 4.3, diffuser 41% of L, d = half-width) is AR ~ 6 at peak and ~6.1-7.3 across the 17-degree loop, consistent with the Southampton 'AR < 6 relatively safe' rule (src-aero-15). Add a diffuser-angle holdout test: fit 17 degrees, predict the 5/10/15/20-degree curves and the presence or absence of a loop.

- Port-Hamiltonian 7-DOF ride model with an AVF/Itoh-Abe discrete gradient that treats aero as a port. This gives auditable aero work per step and per cycle, and a physically grounded porpoising criterion: aero work per cycle exceeds damper dissipation, 3-8 Hz band, Floquet multipliers from shooting.

- Three separated rate effects mapped to the Molina & Zhang reduced-frequency regimes, each switchable and ablated. (1) Squeeze added mass m_a = c*rho*w*L^3/[12(h + h_leak)] inside H; this is the correct inviscid squeeze result for a channel open at both ends, and it captures the high-k regime where downforce tracks vertical acceleration. (2) Squeeze-number pumping. (3) A bounded boundary-layer lag tau_2 on AR_eff.

- Road-PSD-driven switching hazard: sigma_A^2 = integral of |H_AR|^2 |1 + i*2*pi*f*tau|^-2 G(f) df, with G(f) = G_d(f/v)/v (conversion verified). Keep it for sub-grid roughness, alongside a band-uniform intrinsic hazard.

- Datum discipline (reference plane, per-series plank thickness, datum stored with every threshold). Front-wing ground-effect term with its peak at h/c 0.08-0.11 (hysteresis-07). Left/right diffuser plus front-floor/strake regions for asymmetric stall.

- Occam-gated ROM ladder in which a GK-only lag must fail the static-loop test. Physical-violation rate as a metric for black-box baselines. Aumann-Shapley attribution on the continuous precursor AR_eff, plus a search for the minimal setup change that removes the event.

### data-engine-first — rigor 5.5, feasibility 3.5, innovation 8.5, coverage 8.5, V&V 6.5 (total 32.5/50)

**Fatal flaws**

- The supervision target for the memory state is wrong. X_CFD = 1 - (reversed-wall-shear area fraction) contradicts the primary review the campaign is designed against. For the 17-degree body, ramp separation starts at h/d ~ 0.35, and maximum downforce occurs 'due to large scale separation on the ramp surface'. The actual stall is edge-vortex breakdown, with one vortex lost and asymmetric reversal (src-aero-01, src-aero-20, hysteresis-05). This label would call the high-downforce plateau partly stalled, and the lambda_5 BCE loss and gate S5 would then teach and certify the wrong state. Replace it with branch identity from hold tests, a vortex circulation or axial-velocity asymmetry, or C_L normalized between branch envelopes.

- The 'ground truth' will be resolution-controlled. C3 uses d = W/2 = 50 cells, so the 17-degree loop (h/d ~ 0.17-0.21) sits in a ~9-10-cell gap and the entire hysteresis band (delta h/d ~ 0.04) spans about 2 lattice cells. The floor boundary layer at the diffuser inlet (delta ~ 0.1d at Re_W 6.4e5, my estimate) gets ~5 cells at y+ ~ 250, under an LBM wall model unvalidated for pressure-gradient separation (cfd-23/cfd-24 verifier notes). Fold heights, which are the lambda_2 distillation targets, will move with grid refinement by more than the band width. The V2 acceptance window h/d in [0.12, 0.30] is ~4x wider than the loop itself, so a pass demonstrates nothing, yet the student inherits the numerical folds.

- The critical path runs through heavy in-house numerics R&D. Warp D3Q27 KBC, esoteric-pull in-place streaming with FP16, and Bouzidi moving-wall links must coexist, even though Bouzidi needs neighbour post-collision populations that esoteric pull overwrites. Add refill, non-inertial forcing, WMLES, and 120-350 GPU-h at a 78 W cap. Any failure or slip blocks teacher, student and streaming (M7-M9), and the fallback reduces the product to literature priors only after most of the effort is spent.

- Heave boundary conditions are under-specified. In the body-fixed frame only the ground plane moves, and the uniform fictitious force is removed analytically, but nothing imposes the far-field vertical velocity (U, -dz/dt) at the open boundaries. If far-field fluid is at rest relative to the body, the heave-induced effective incidence, which dominates Molina & Zhang's medium-k regime (aero-17 verifier), is lost or distorted. The rate-dependent loop-area targets (lambda_3, gates S3/S4) would then be wrong.

- Equation-level errors in the student and ride model. (1) gamma*D/(1 + D) adds 1 to D, which is an RMS of d^2h/dt^2 in m/s^2, so it is dimensionally inconsistent. (2) 'Contraction-stable' contradicts the intended bistability, since a contracting system has a unique equilibrium. (3) With beta = 6, bistability exists only for s ~ 0.3-0.7, so h_s and h_s + Delta are not the fold heights their priors assume. (4) The plank law k_c*max(0, delta_db - h_plank) produces contact force at positive clearance. (5) Energy exactness is claimed with 3 fixed Newton iterations. (6) The quasi-1D conservation head is only an input feature, since loads come from branch maps times a tanh correction, so its mass-flux and recovery-ceiling guarantees do not constrain outputs.

**Ideas to graft**

- A 3D CFD protocol built to test rate-independent bistability rather than steady maps: a full-width domain with no symmetry plane (the stall is asymmetric), quasi-static up/down sweeps, holds of at least 100 L/U starting from both branches, small impulse perturbations of the upper branch, a 10-degree no-loop control, rake/roll sweeps and a Re ladder. The geometry matches the original experiments; I verified this against Zhang et al. 2006 Table 2 (L/W 4.3, h/W 0.032-0.19, Re_W 3.2-6.4e5, moving ground). Run it as background prior evidence, not on the critical path.

- A body-fixed lattice with an analytically moving ground and interpolated moving-wall links. This avoids the staircase re-voxelization force noise that would otherwise sit across a band only a few mm wide (cfd-04 verifier). Add far-field (U, -dz/dt) boundary conditions for heave.

- A statistical loop-existence protocol: two stationary states at the same h whose mean C_L differs by more than 5 pooled standard errors. It includes an explicit null-result pathway and a prior that lets the band width reach zero.

- Initialize X to the low branch whenever history is unknown inside the band; verified against the review, which reports that tunnel start-up inside the loop always settles on the lower curve. Model stalled-branch buffeting as an OU process near St ~ 0.2 for uncertainty, since regions b/c/d are unsteady.

- A per-event hysteresis cost: event severity minus that of a memoryless counterfactual, i.e. the downforce lost only because the floor did not re-attach. Combined with interventional Shapley over excitation groups (setup, squat, pitch, roll, v^2*kappa_v, kerb, bump, roughness), this is directly actionable for a team.

- A structurally different Truth-Sim (7-DOF, Bouc-Wen dampers, floor flex, tyre growth, +/-30% misspecification) plus a telemetry degrader: asynchronous 255/288 ms streams, 40 ms clock quantization, integer units, binary brake. Use it to publish error-versus-sample-rate curves.

- Explicit model-scale to F2 transfer: h_s[mm] = kappa_h * l_ref * h_hat_s, with a lognormal kappa_h, floor share in [0.4, 0.7] and underbody loss in [0.10, 0.40], so millimetre thresholds are never asserted as facts.

### estimation-first — rigor 7, feasibility 5.5, innovation 8, coverage 9, V&V 8 (total 37.5/50)

**Fatal flaws**

- Model-class evidence comes from the wrong flow. 'Evidence-decided bistability' rests mostly on 2D D2Q9 diffuser sweeps, and 3D is a stretch goal that is also the first MVP cut. The documented loop is a 3D phenomenon: edge-vortex breakdown in which one vortex disappears and the flow becomes asymmetric (src-aero-01/04, hysteresis-05; review secs. 5.3.1 and 5.6). Vortex entrainment is exactly what keeps steep diffusers attached where plane ducts separate above ~7 degrees (src-aero-15). 2D ramps at 15-20 degrees will be largely separated at every height and can invert the 3D angle trend (no loop at 5-10 degrees, loop at 15-20 degrees). The spike-and-slab posterior P(delta h > eps | CFD) and the dimensionless priors would then be physically misinformed. 2D LES also exaggerates coherent shedding.

- G5 requires LBM and URANS k-omega SST switching heights to agree within +/-10%. RANS is unreliable precisely in separated, low-ride-height diffuser flow (src-solvers-13; the Rijns DDES verifier note), so the gate can fail because of the reference's own error, or pass without validating anything.

- The mechanism that makes the upper branch unstable is left unspecified, and a key rate regime is missing. The disturbance 'energy' e and threshold e_c in lambda_AS have no definition, units, frequency band, or derivation from road and vehicle states. The underfloor network has no high-k added-mass regime, where downforce tracks vertical acceleration (aero-17 verifier); it has only the tau_2 lag and a squeeze flux. Kerb strikes at 37-75 Hz block frequency sit in exactly that regime, so kerb-triggered transients will be mis-modelled.

- The core estimator is likely infeasible as specified and fragile where it matters. SBC at N = 300 full hierarchical DE-MCz calibrations (ESS > 400, split-Rhat < 1.01), each with batched IMM filters as the likelihood, is very likely beyond an 8 GB laptop GPU. The streaming IMM-EKF linearizes across non-smooth packer/plank contact and sub-mm threshold crossings, where ride-height posteriors turn bimodal. Stall-onset probabilities are therefore least reliable at the moment they matter.

**Ideas to graft**

- A mode-conditioned hybrid floor state inside an IMM. Each attached/stalled mode carries its own lagged X and ride state, and transition probabilities are state-dependent, computed by Gauss-Hermite quadrature. This removes the mean-field X = 1 - p error, makes stall probability a proper mode marginal, and allows asymmetric stall through M = 4 joint left/right modes.

- A band-uniform disturbance hazard applied only to attached->stalled transitions inside [h_s, h_r], with deterministic hazards outside the band. This is the most faithful encoding of the evidence that the upper branch is unstable to disturbances while the lower branch absorbs. Pair it with a spike-and-slab prior on loop width.

- Linear porpoising diagnostics, which I re-derived and verified. Lagged-aero damping is c_aero(omega) = -k_a*tau_1/(1 + omega^2*tau_1^2), with the porpoising criterion Lambda = c_mech + c_aero(omega_n) < 0. Static divergence occurs when k_aero = -dF_z/dh exceeds k_mech.

- Per-frequency-band information ratios iota_b = 1 - Var_post/Var_prior, with evidence grades A-D, so ride-height content above ~1.85 Hz from public data is never presented as measured (telemetry-24).

- A hierarchical multi-lap speed model (lap-invariant B-spline plus GP lap deviations) that super-resolves the mean profile by stacking asynchronous samples. Also the exact ISO 8608 w = 2 roughness SDE dz = -2*pi*n_1*V*z dt + pi*n_0*sqrt(2*G_d(n_0)*V) dW; I verified the derivation.

- A structurally different truth simulator: chassis twist, floor-edge flex, Bouc-Wen bump rubbers, Maxwell damper lag, a spanwise 16-relay Preisach floor with Langevin intermittency, front-wing ground effect, a coherent left/right road with wheelbase delay, and a 5 kHz discrete gradient.

- Pre-registered statistical V&V: simulation-based calibration (SBC), model-class recovery on synthetic replicates, a null non-stalling world with a false-event budget, an OOD test that non-floor downforce loss (dirty air, gusts) is not misattributed to floor stall (<= 10%), and a circularity registry in CI that separates prior-shaping evidence from validation evidence.

- A loss prior l_max = lambda_fl * L_max with lambda_fl in [0.3, 0.7] and L_max in [0.1, 0.4], which places a 30% car-level loss in the tail. This is consistent with hysteresis-06 (about a third of an isolated diffuser body's downforce) and the verifier note that the diffuser supplies at most about a third of the car's downforce.

# First synthesis (pre-critic) — revision notes

How each judge's fatal flaw was fixed:

**Physics-first flaws**
- **Mean-field X = 1−p.** Replaced with mode-conditioned X and a mixture of forces. Force is linear in X within each mode path, and severity and porpoising are computed on sampled mode paths. B5 is kept as an ablation.
- **Rice-only in-band hazard.** Added a band-uniform intrinsic hazard λ₀ = c₀U/L_f. Rice now covers residual stationary roughness only; kerbs, bumps and packers are explicit states.
- **Cosmetic guarantees.**
  - Pressure now uses u(x) = Q(x)/A(x), including squeeze and edge flux.
  - Pumping enters via flux, not a multiplicative factor.
  - The energy identity carries an explicit ΔH_t port and is exact to Newton tolerance, which is logged.
  - The total-pressure theorem is marked conditional on monotone u(x) and property-tested.
- **Rake sign.** Sign-constrained rake shift, Kekus sign gate, GP2 balance-trend gate, and model selection of the AR vs ĥ coordinate via a held-out angle test.
- **2D calibration of a 3D mechanism.** 2D is restricted to rate effects; loop width is updatable only from 3D evidence that passes 2-grid criteria. G10-style fit quality is replaced by holdout prediction, and G16 is reclassified as consistency only.
- **Inverse crime and circular gates.** Truth simulator, circularity registry, null world.
- **AC-gym mis-scoped as CSV.** M1 .ld audit, external converter, no unpickling.
- **Hard gates.** G5 equivalence is defined on smooth segments with event tolerance windows. The max latency gate is replaced by p99/p99.9 plus a deadline-miss rate. The 3D cap is ≤30M cells.

**Data-engine-first flaws**
- **Reversed-shear label.** Replaced by branch identity from hold tests, vortex circulation asymmetry and normalized C_L; reversed shear is a diagnostic only.
- **Resolution, wall model, blockage.** CFD removed from the critical path; 3D probe is qualitative unless grid criteria pass.
- **From-scratch esoteric-pull LBM.** Dropped; XLB 0.3.1 in WSL2 (not the nonexistent 0.3.2), with a Warp D2Q9 fallback.
- **Heave boundary conditions.** Far field and inlet set to (U, −ż) in the body frame, plus F_phys correction.
- **Equation errors.**
  - Plank contact law now gives zero force at positive clearance.
  - Dimensional hazard inputs made nondimensional.
  - Bistability comes from discrete modes, not a mislabeled contraction.
  - Energy exactness tied to logged Newton tolerance.
  - The quasi-1D head now produces the floor loads.
- **Prior-driven attributions.** Grade flags, Sobol sensitivity of attributions to excitation priors, kerb advice withheld below grade B.

**Estimation-first flaws**
- **2D model-class evidence.** Dimensionality-conditioned evidence registry.
- **URANS switching-height gate.** URANS compared on attached-flow quantities only.
- **Undefined disturbance energy and missing added mass.** Defined λ₀ and Rice terms; squeeze added mass placed in H.
- **Infeasible SBC.** Tiered SBC, model-class recovery N=100, EVSI via reweighting as a stretch goal.
- **IMM latency and nonsmooth contact.** Shared-covariance GPB1, smoothed contact in the filter, offline RBPF, measured-risk RM4 fallback.
- **Kerb moment matching.** Branch-and-merge.
- **Attribution flips.** Online output is the margin decomposition only; flips must be flagged ambiguous.
- **Grade-D decisions.** Scenario framing, kerb policy gated.
- **Online symplectic drift.** Discrete gradient used online too.

**Additions from judges**
- Throat compressibility term; clarification that "choke" means vortex breakdown and viscous blockage.
- Diffuser-angle holdout test.
- Environment facts verified: PATH python 3.11.9 vs py -3.13; no uv/tectonic/nvcc; GPU power limit N/A; gh keyring holds alvarovaqueroserantes (inactive); folder contains only instructions.md (English), sources.md (Spanish) and an empty Dimensionless file.

# Critic

**Verdict:** The plan is honest and technically literate. It gets the telemetry reality right (≈3.7 Hz, no accelerations, no public F2/F3 data), treats 16/22 mm and 30% as scenarios, and de-risks the right unknowns at M1. It is not ready to execute. Eight defects are blocking. (1) The G2 registration gate is contradicted by the KB, because 3 m is the gap between racing line and centerline, not a registration error. (2) The porpoising criterion (Λ<0 and ∂D/∂h>0) excludes the hysteresis-pumped limit cycle that the floor model is built around. (3) The streaming GPB1 design cannot learn the in-band floor branch from data: per-tick evidence is micrometres, so μ collapses to the hazard prior. The offline IMM also drops the front region. (4) The no-push rule is not enforced: the hook is inert without core.hooksPath, there is no pushurl guard, and G0 tests by pushing. (5) The team-data path assumes MoTeC, GPS and live streaming, all contradicted by F2 TR Art. 8.4 and 8.6 and the official F2/F3 pages (Marelli loggers, no GPS, no telemetry). (6) AC-gym 'ride-height truth' is unsupported by the verified channel lists (cgHeight, suspension travel and damper pots only; the loader keeps no vertical channels), and its gate cannot discriminate. (7) The instructions.md CUDA/AMP requirement is waived without trace. (8) GP2-era and fixed-ground trends are hard-gated onto the F2-2024 pack. None of these needs re-architecture; each is a local correction to a gate, an estimator detail, an ingestion profile or governance. The should-fix items (added-mass geometry, compressibility, tolerance consistency, truth-simulator independence, counterfactual definitions, legal setup space) are needed before any result can be trusted. Recommend one revision pass before M0, with these fixes written into the hashed gate specs. Most relevant local files: <home>\Documents\GitHub\ground-effect-floor-stall-problem-statement-main\instructions.md and <home>\Documents\GitHub\ground-effect-floor-stall-problem-statement-main\sources.md.

## must_fix

- **G2 'Registration RMS <3 m vs TUMFTM' is ill-posed and contradicted by the knowledge base (KB).**
  - why: The track twin is built from registered driven laps, i.e. a racing line. KB track-08 and its verifier note say the 3.07±0.61 m figure is the difference between the expert racing line and the centerline, not a registration or GPS error. A correct twin should therefore sit about 3 m from the TUMFTM centerline, so the gate will fail on roughly half the circuits, or pass only if the line is pulled toward the centerline. That biases κ_h and a_y = v²κ_h. G1's unit check '|Δxy|/Δt ÷ speed' is also written per sample pair, and telemetry-09 shows per-pair speeds of 394 and 232 km/h on a ~280 km/h straight.
  - fix: Replace G2 registration with: (a) ≥99% of registered samples inside the TUMFTM w_left/w_right boundaries plus a σ margin; (b) lap-to-lap lateral scatter of registered laps, median and p95; (c) similarity-transform residual on the boundary polygon; (d) closure of s against lap length. Compute the unit ratio over ≥1 km windows (position-derived distance vs ∫speed dt), never per pair.

- **The porpoising criterion contradicts the plan's own hysteretic floor model.**
  - why: The linear screen says porpoising 'requires ∂D/∂h > 0' with Λ<0, and offline confirmation requires Λ<0 AND aero work per cycle > dissipation. A stall-on-compression / reattach-on-extension loop pumps net energy into heave of (D_A − D_S)(h_r − h_s) > 0 per cycle, even when both branches have ∂D/∂h < 0 and Λ>0. That relay limit cycle (KB hysteresis-23: 4.03 Hz from a relay band) is the mechanism the novelty rests on. The conjunction therefore systematically suppresses the 'porpoising-type' event class and biases G7 and the plausibility results.
  - fix: Split into two classes. (i) Smooth negative aero damping: Λ<0. (ii) Hysteresis-pumped limit cycle, detected on sampled mode paths by per-cycle energy balance (∮F_aero dh > dissipated energy), a non-decaying 3–8 Hz band envelope, and repeated A↔S switching. Add a describing-function screen for the relay term, plus a truth-sim gate that injects each class separately and scores recall per class.

- **The streaming GPB1 design as specified cannot infer the in-band floor branch from data, and the offline IMM drops the front region.**
  - why: There is one mechanical Gaussian, driven by the mixture force E[F] with Var[F] folded into Q, collapsed every tick. A ~3 kN branch difference on a ~700 kg car shifts heave by ½(ΔF/m)Δt² ≈ 2 µm in a 1 ms tick, far below damper-pot or laser noise. Per-tick mode likelihood ratios are therefore ≈1, and μ reduces to the hazard prior at the estimated ζ. Inside the band, where ζ does not decide the branch, the online stall probability carries no information from data. G4 (Brier ≥0.6) and G7 (F1 ≥0.90, median latency ≤60 ms) can still pass in truth worlds where the mode is nearly determined by ζ. Separately, offline IMM uses M=4 (L×R) while the floor state has three regions (L, R, F), i.e. 8 joint modes, so online and offline event records are not comparable.
  - fix: Carry mode-conditioned mean offsets for the heave/pitch/roll subspace (shared covariance, as in the kerb two-copy branch), or run a windowed GLR/CUSUM on the load residual, so evidence accumulates across ticks. Add gates at T1 and T2 on in-band branch identification: Brier skill conditional on ζ inside the band, relative to a ζ-only hazard baseline. Make offline IMM cover L×R×F (M=8), or justify and test a factorization.

- **The no-push rule (user decision 2) is not enforced, and G0 invites a real push attempt.**
  - why: Execution runs with permission prompts skipped. `.githooks/pre-push` does nothing unless `core.hooksPath` is set, and the bootstrap never sets it. `--no-verify` bypasses it anyway. 'G0: pre-push hook blocks push' implies testing with an actual `git push` against an authenticated private remote. A Windows checkout of README.md can also create CRLF churn in the first milestone commit.
  - fix: In M0: `git config core.hooksPath .githooks` and `git remote set-url --push origin DISABLED_NO_PUSH`, which keeps fetch working but makes pushes impossible. Verify with `git remote -v` and by running the hook script directly and asserting a non-zero exit. Never call `git push` in any gate. Add `.gitattributes` (`* text=auto eol=lf`) before the first commit, and state in CLAUDE.md that `--no-verify` and pushurl changes are forbidden.

- **The team-data upgrade path assumes MoTeC CSV, GPS-based arc length and a live 1 kHz stream. Primary F2/F3 sources contradict all three.**
  - why: F2 2025 TR Issue 3 (read directly):
- Art. 8.4.1 forbids wireless data transmission beyond the listed exceptions.
- Art. 8.6.2: voice radio 'must not transmit or receive other data'.
- Art. 8.4.2: no GPS other than the Promoter marshalling unit.
- Art. 8.4.6: data kept 'in the format described in the F2 system user manual'.
- Art. 8.4.7: no additional logging device.
The official F2 car page says 'Marelli including data logging system'. The F3 page says 'Data logger equipment from Marelli' and 'High speed data acquisition system but no telemetry'. Team logs therefore arrive after the session, as Marelli/WinTAX-type exports without GPS. S-team has no live stream, and 'only the observation operators change' is false for localization.
  - fix: Build a format-agnostic importer: a YAML channel map with units, signs, rates and sensor-installation metadata, with a Marelli/WinTAX export profile and MoTeC CSV as one more profile. Add a GPS-free localization operator: wheel-speed odometry, lap beacon/transponder, and map-matching of a_y/v² curvature and elevation signature to the twin, with its own σ_s gate on the truth simulator. Record in docs/mandate_trace.yaml that F2/F3 regulations prevent live streaming, so S-team means replay/throughput. Verify the equivalent F3 TR articles at M1.

- **AssettoCorsaGym is treated as independent ride-height truth, but the verified files do not support that, and the G4 AC-gym gate cannot discriminate.**
  - why: Verified during this review:
- plugins/sensors_par/structures.py has cgHeight, SuspensionTravel, per-wheel damper potentiometers, pitch, roll and wheel loads, but no ride-height field.
- The MIT AssettoCorsaEnv/motec_loader.py keeps 24 channels (speed, world position, accelX/Y, slips, yaw, local velocity, gear, steer, brake), none of them vertical. It checks the .ld at 50±2 Hz and downsamples to 25 Hz.
- Its motec_ldparser.py credits GPL-3.0 gotzl/ldparser.
- A BRN F317 stint folder holds .ld 21.5 MB, .ldx 1 kB, .pkl 33.9 MB and a 278 B laps_info.csv.
Whether the .ld contains vertical channels is unknown. FRH/RRH could only be derived from cgHeight plus pitch using assumed F317 geometry, so the truth is not independent. In the gate, 'CRPS ≤0.8× quasi-static template' names no variable, band or template, and 'suspension-travel r ≥0.8' would be met by a v²-only aero-squat model.
  - fix: Rename the target to suspension-travel / damper-pot / CG-height truth, and remove the ride-height-truth claims from limitations and novelty. Define per-band targets (<1 Hz, 1–3 Hz, >3 Hz) scored as skill vs a v²·C_zA static-squat baseline and vs the prior predictive. At M1, if the .ld lacks the channels, convert the .pkl inside a network-less, read-only Docker sandbox after a static pickle scan, before falling back to the synthetic-only ADR. Treat the AC-gym loader as GPL-tainted reference only.

- **The plan silently deviates from an explicit instructions.md requirement on CUDA and mixed precision.**
  - why: instructions.md §1: the build 'must explicitly write all model training loops, tensor layers, and inference scripts to leverage local CUDA acceleration ... mixed-precision operations via torch.cuda.amp'. The plan runs streaming inference on CPU numba, keeps GPU paths in float32/float64, and uses bf16 'only for black-box baselines'. The choice is defensible (KB realtime-05/06/29), but it appears in no ADR, no 'Decisions for user' entry and no mandate_trace entry. G10 also benchmarks no CUDA streaming comparator. torch.cuda.amp is deprecated in favour of torch.amp.
  - fix: Add an ADR and a user-decision item. Add a CUDA streaming variant to G10 (torch.compile reduce-overhead CUDA graphs, or ORT CUDA EP with IOBinding) and report p50/p99 against numba, so the deviation is justified by measurement. Use `torch.amp.autocast('cuda', dtype=torch.bfloat16)` for all learned components, and document float32/float64 physics as a justified exception.

- **Two G3 plausibility gates would hard-code aero trends from the wrong car or wrong test conditions into the primary F2-2024 pack.**
  - why: The 'GP2 gate' (attached branch has no steady stall on FRH 0–30 / RRH 30–60 mm; balance moves forward as FRH falls) comes from Gadola's GP2/pre-2024 F2 map: 3.12 m wheelbase, flat-floor-and-diffuser generation. The F2-2024 car is a Venturi-tunnel floor morphed from an F1-2022 baseline (KB vehicle-20). Enforcing 'no steady stall' in exactly the ride-height window under study biases both the attached branch and the loss prior. The 'Kekus sign gate' comes from fixed-ground tunnel tests, and the KB verifier (Ma et al. 2026) notes that stationary ground can reverse attitude sensitivities.
  - fix: Apply the GP2 trend gate only to an explicit GP2/F2-2018 reference pack, or report it as a diagnostic. For F2-2024 and F3-2025 use weak priors tagged with provenance class (moving vs fixed ground) plus a sensitivity analysis. Keep rake sign as a soft prior on β_θ and report the posterior sign probability instead of a pass/fail gate.

## should_fix

- **The squeeze added-mass closure uses the wrong escape length, and the rate effects it depends on are calibrated in 2D.**
  - why: m_a = c_ma·ρ·w·L³/[12(h+h_leak)] is the inviscid squeeze result for outflow along the floor length L only. Real tunnels leak through their edges, the short dimension, which gives m_a ∝ ρ·L·w³/(12h). Example with L≈3 m, w≈1.2 m, h=10–20 mm:
- L³ form: ~160–320 kg, a large fraction of sprung mass.
- Lateral-escape form: ~26–52 kg.
The L³ value would dominate the predicted heave frequency and porpoising behaviour. The plan bans 2D evidence for loop width, yet calibrates 'rate effects (added mass, lag)' in 2D, where lateral escape does not exist. Kekus shows edge leakage changes floor behaviour qualitatively.
  - fix: Use an added-mass closure based on escape path and aspect ratio, with a bounded and reported prior on Π_m = m_a/m_s. Tag 2D rate constants as dimension-conditioned in the evidence registry, and require a 3D or analytic correction before they enter a vehicle pack. Report heave-frequency sensitivity to c_ma in G3.

- **The compressibility term is inconsistent with the Venturi model and its invariants.**
  - why: C_p,t ← C_p,t/√(1−M_t²) applies Prandtl–Glauert with the local throat Mach number. Prandtl–Glauert is a freestream-Mach correction for thin external bodies. Internal quasi-1D compressible flow follows isentropic area–Mach relations and conserves ρuA. With the switch on, the ledger's 'exact station volumetric flux' and the incompressible energy balance to base pressure no longer describe the same flow.
  - fix: Choose one approach and make B7 compare them:
- implement isentropic quasi-1D relations with η_D losses and restate the invariant as ρuA telescoping; or
- apply a freestream-Mach Göthert-type correction consistently to all C_p.

- **Several numerical gate tolerances contradict each other or the zero-allocation budget.**
  - why: - G-inv allows an energy-identity residual of 1e-9·H per step. Over 1e6 steps that permits ~1e-3·H of drift, yet G3 demands ≤1e-8 cumulative drift.
- The Newton tolerance of 1e-12 has no stated units (state norm or energy).
- Itoh–Abe is only first-order accurate, which matters for kerb inputs at 37.5–75 Hz with 1 ms steps.
- A per-tick 'eigenvalue floor' needs an eigendecomposition, which allocates in numba and is missing from the latency budget.
- G5 closed-box mass drift ≤1e-6 is doubtful in float32 LBM.
  - fix: - State tolerance units and derive the cumulative-drift bound from the per-step bound, or use compensated summation.
- Use a symmetrized Itoh–Abe or an AVF/Gonzalez discrete gradient where accuracy matters.
- Replace the eigenvalue floor with a Cholesky check plus jitter on failure.
- Run the LBM mass-drift test in float64 or with a per-step tolerance.

- **The latency and thermal protocol is underspecified for this laptop.**
  - why: - 'Deadline misses >1 ms' does not say whether it means compute time or wall-clock lateness. Windows timer granularity fails paced lateness regardless of compute unless busy-wait pacing is used.
- The Ryzen AI 9 365 mixes Zen 5 and Zen 5c cores, and the pinned core is unspecified.
- The quoted building-block timings were unpinned.
- The plan says 80 W; the machine probe says 78 W.
- A fixed 87 °C cool-down trigger may equal the GPU's normal thermal target, causing perpetual checkpoint/cool-down cycles.
  - fix: - Define latency as arrival-to-emit per tick under busy-wait pacing, and report compute time separately.
- Pin to a Zen 5 core with its SMT sibling idle, and record core type, HAGS state and timer resolution.
- Treat planning-phase timings as non-evidence.
- Trigger cool-down on persistent NVML HwThermalSlowdown/SwThermalSlowdown (e.g. >60 s), not on a fixed temperature.
- Correct the power figure to 78 W.

- **Synthetic gate results can be tuned, and some checks are circular.**
  - why: - The G4/G7/G8 thresholds (event F1 ≥0.90, AUROC ≥0.80, top-1 cause ≥0.90) depend on how hard the truth world is.
- The truth simulator is built in M3, in parallel with the physics family, with no separation of authorship.
- It includes a 'Preisach+Langevin floor', which is also a candidate class (B3/H2) in model-class recovery.
- COTA-2023 and Baku-2022 bump hotspots are seeded from the same disqualification and porpoising reports later used as plausibility checks.
- 'F3 events ≤ F2' is built into the priors.
  - fix: - Give truth-simulator ownership to the red team.
- Hash truth-world configs (event rates, share of in-band hazard-triggered stalls, kerb priors) before estimator tuning, and report difficulty metrics next to every score.
- Also run model-class recovery with truth classes outside the candidate set.
- Drop venue hotspot seeding, or label the check circular, whenever a venue is used as a plausibility case.

- **Priors and inference for the hybrid floor state are incomplete.**
  - why: - λ₀ = c₀U/L_f has no prior range. With c₀ ~ 1 the attached branch collapses within ~L_f/U ≈ 15 ms inside the band, which erases the downward loop. Quasi-static tunnel sweeps, by contrast, held the upper branch through the band.
- c₀, Δ, ν⁺ and τ are confounded.
- The hazard formulas assume the AR orientation (stall when ζ>ζ_s). The ĥ candidate needs ζ = −ĥ, otherwise its signs invert.
- DE-MCz cannot mix across the spike at Δ=0.
- SBC ranks for a parameter with a point mass need randomization.
  - fix: - Give c₀ a prior bounded by quiet-tunnel evidence, with a Fisher/identifiability table per tier for c₀, Δ, ν⁺ and τ.
- State the sign convention for each ζ candidate.
- Estimate P(Δ=0) with a product-space/RJ sampler or bridge-sampled Bayes factors, or use a continuous shrinkage prior with threshold ε.
- Use randomized PIT ranks in SBC.

- **The counterfactual quantities are not well defined.**
  - why: - C_h = I − I(Δ→0, τ→0) removes loop memory and reattachment lag, and also all in-band intrinsic collapses, because the band vanishes. It is therefore not 'loss only because the floor did not reattach'.
- The Shapley channel 'aero squat' is endogenous and cyclic (downforce → ride height → floor state → downforce), so do(aero squat = ref) is undefined.
- PN depends on how the switching noise is abducted, which is unspecified.
  - fix: - Define separate counterfactuals: memory-only (ζ_r→ζ_s with hazard mass preserved), lag-only (τ→0) and intrinsic (λ₀→0).
- Express every Shapley channel as an intervention on an exogenous input or a named mechanism replacement on the time-unrolled DAG, e.g. aero load evaluated at reference speed with the stall feedback intact.
- Specify switching noise as integrated-hazard exponential clocks shared across interventions.

- **Several equations and conventions need correcting.**
  - why: - F_t = ⟨k_t1·δ + k_t2·δ²⟩₊ gives non-zero force while airborne for δ < −k_t1/k_t2 and is inconsistent with V_t.
- Calling dampers 'odd' contradicts bump/rebound asymmetry.
- Front/rear load is defined twice (station forces and a separate AB sigmoid), so the pitch moment is ambiguous.
- Q1 claims implicit aero coupling, but the kernel computes aero forces before the Newton step.
- FIM kerbs are 0→+25 mm or 0→−25 mm, not ±25 mm.
- The 16/22 mm scenario has no datum; reference plane and plank bottom differ by 5 mm in F2/F3.
  - fix: - Use F_t = k_t1⟨δ⟩₊ + k_t2⟨δ⟩₊² with the matching potential.
- Require F_d(v)·v ≥ 0 with monotone, asymmetric curves.
- Make station integration the single source of the pitching moment and use AB only as a calibration prior.
- State whether aero coupling is explicit or implicit.
- Fix the kerb profile sign.
- Add a `datum:` field to the scenario configs.

- **The setup optimizer is not reconciled with the user's request or with F2/F3 setup freedoms.**
  - why: - Decision 4(c) asks for a heave-spring axis. F2 TR Art. 10.3 allows only supplier springs and torsion bars, damper adjustment and valves, and 'solid packers, metal wool washers and bump rubbers'; Belleville washers and extra coil springs are banned. The official car page lists twin dampers with front torsion bars and rear springs, and no third element.
- Wear is constrained by a global Archard volume, but legality is plank thickness at designated holes (KB: 3.7 mm at the rearmost hole in the DSQ case).
- Tyre pressure (minimums, Art. 10.4.3e), ARB and wing configuration are legal levers that are not in the space.
  - fix: - In the mandate trace, map 'heave spring' to spring/torsion-bar rate plus packer and bump-rubber gap, flagged for confirmation against the Dallara manual.
- Model wear depth per designated hole.
- Add tyre pressure (≥ minimum), ARB and wing level as decision variables or as explicit exclusions.

- **Public calibration sources for F2/F3 kinematics are weak or missing.**
  - why: - The only F2 source listed is live timing, which is not archived.
- No F3 timing source is listed, although F3-2025 is a primary pack.
- Promotional envelopes (F3 ±2.6 g / −1.9 g) are used as hard truncation bounds (+5%) in the filter and in G3.
  - fix: - At M1, audit the archived official results and classification pages of both series (best laps and sectors per event) as QSS calibration targets.
- Treat promotional envelopes as soft priors or diagnostics, and keep hard bounds only for physical limits.

- **The 3D CFD probe could update the loop-width prior on weak evidence, and it has no compute budget.**
  - why: - Both grids are under-resolved: ~7–10 cells across the gap, Re ~2–3e5 at Ma_lat 0.1, with KBC dissipation.
- 12M→30M cells is only a ~1.36× linear refinement, and agreement between two under-resolved grids is not convergence.
- A Δ measured on a Southampton bluff body has no mapping to F2 ζ units.
- At ~1.5–3 GLUPS a 30M-cell run costs ~4–9 min per flow-through, so each quasi-static up/down sweep is ~5–15 GPU-hours per grid and angle.
  - fix: - Count the probe only if it also reproduces the 17° literature loop location (h/d ≈0.17–0.22) and the 10° no-loop control.
- Restrict any update to a canonical-body Δ, with an explicit transfer step, or none, for F2/F3 packs.
- Pre-register a GPU-hour budget and stop rule, plus a disk budget for field output.

- **Several gates cannot be measured or passed as written.**
  - why: - G9 requires coverage ≥0.80 'for every perturbation', including parameters outside the prior 95% interval and unmodelled bumps. No Bayesian model can guarantee that.
- G6 model-class recovery does not name its evidence tier, and recovery is impossible at T0.
- G4 'T0 CRPS ≥30% better than prior-predictive' does not define the prior predictive (with or without kinematics).
- G12 mutation testing on numba kernels recompiles for every mutant.
  - fix: - Make OOD gates 'detected by NIS (≥90%) or covered (≥0.80)'.
- Run G6 at T2 and T1, and report T0 as non-identifiable.
- Define the prior predictive precisely.
- Run mutation tests with NUMBA_DISABLE_JIT=1 on short fixtures.

- **T0 streaming inputs and the online information ratio are handled inconsistently.**
  - why: - At T0 the mechanical filter has no mechanical measurements. It is driven by kinematic inputs whose errors are strongly time-correlated, and folding them in as white process noise understates low-frequency ride-height error.
- The causal streaming path cannot use the RTS/FFBS smoother.
- ι_b is emitted every tick but has no online definition.
  - fix: - Augment the state with input-error states (e.g. OU bias on a_x, a_y and n_z), or propagate sigma points over the kinematic filter output.
- Serve ι_b from tier- and speed-indexed lookup tables computed offline.

- **The download allowlist is incomplete, and one listed source URL is blocked.**
  - why: - Installs and data pulls need hosts that are not listed: files.pythonhosted.org, objects.githubusercontent.com and raw.githubusercontent.com, the Hugging Face LFS/Xet CDN, FastF1 back-ends (livetiming.formula1.com, api.jolpi.ca), overpass-api.de for OSM, a no-account Copernicus DEM mirror, Docker registry hosts, and Ubuntu mirrors inside WSL.
- The Gadola link resolves through doi.org to www.mdpi.com, which returned 403 to automated fetches in the KB.
  - fix: - List these CDN and back-end hosts in the allowlist, each with its purpose.
- Use the mdpi-res.com article_deploy PDF path for Gadola et al. 2022.

## Overclaims

- 'Structurally guaranteed Venturi floor' with exact mass flux and energy: the energy balance to base pressure, with η_D and lateral edge/squeeze injection, is a lumped closure, not a conservation law. Enabling compressibility also breaks the volumetric-flux invariant.

- The invariant ledger lists 'F_S ≤ F ≤ F_A' as exact. When the ⟨F_A−F_S⟩₊ clamp is active, F = F_S > F_A. Only 'stall never raises model downforce' holds.

- Novelty 7 claims validation 'without inverse crime'. The truth simulator is written by the same team, shares the track and excitation priors, and contains a candidate model class (Preisach).

- 'Evidence decides whether a static loop exists': the held-out angle test uses 4 qualitative labels plus one peak-position range. The primary papers and the body geometry are inaccessible, and the outcome is largely fixed by the parameterization (a constant Δ in the ĥ coordinate cannot predict no loop at 5°/10°).

- 'Team MoTeC CSV upgrades virtual sensors with no retraining' by swapping observation operators: F2/F3 loggers are Marelli, record no GPS and have no telemetry, so ingestion and localization differ materially.

- Sub-millisecond streaming is presented as operational for S-team. F2 TR Art. 8.4.1/8.6.2 and the F3 official page ('no telemetry') rule out live streams, so for the target series the figure is replay throughput.

- 'The only independent ride-height truth ... is a community Dallara F317 simulation': AssettoCorsaGym has no ride-height channel, and any FRH/RRH derived from it depends on assumed geometry.

- 'Exact causal Shapley': only efficiency is exact. The values are Monte Carlo posterior expectations under model-defined interventions, and one channel (aero squat) is endogenous.

- '2D restricted to rate effects' is presented as safe, but squeeze, added mass and edge pumping depend strongly on 3D edge leakage.

- The in-band online stall probability is presented as a calibrated posterior. With GPB1 as specified it is essentially the hazard prior at the estimated ζ.

- The mandate's instantaneous 'why' is claimed as answered. Online the plan gives only a provisional margin decomposition; final causes need offline smoothing.

- The 3D probe 'may update the loop-width prior' for F2/F3 floors, yet no transfer exists from bluff-body Δ to F2 ζ units.

- 'Porpoising confirmed offline' uses a criterion that excludes the hysteresis-pumped mechanism.

## Missing

- Source #8 in <home>\Documents\GitHub\ground-effect-floor-stall-problem-statement-main\sources.md ('Comprehensive Research Compendium: Transient Underfloor Aerodynamics and SciML Surrogate Modeling', an internal NotebookLM document) was never obtained or covered by any sweep; ask the user to export it. The mandate trace should also note that sources.md contains no FastF1 or Deep Dynamics URLs, although instructions.md says it does.

- Mandate-trace entries for the explicit instructions.md requirements: CUDA training/inference with AMP; 'begin codebase compilation now' versus the plan-first process; the MoTeC and 100–200 Hz premises.

- A GPS-free localization observation operator for team logs (odometry, beacon/transponder, curvature and elevation map-matching), with its own accuracy gate.

- A Marelli/WinTAX export profile and a generic channel-map schema covering units, signs, rates and the sensor installation metadata required by F2 Art. 8.4.7.

- The datum for the 16/22 mm scenario (reference plane or plank bottom, which differ by 5 mm in F2/F3).

- A prior range and identifiability analysis for the intrinsic in-band hazard coefficient c₀, and trans-dimensional sampling for P(Δ=0).

- A T1/T2 gate on in-band branch identification against a ζ-only baseline.

- GPU-hour budgets and stop rules for the M5 3D probe, SBC and attribution campaigns, plus a disk budget for CFD fields and checkpoints within the 60 GB data root.

- Per-hole plank wear depth, tyre pressure, ARB and wing configuration in the setup space, and an explicit statement that no independent heave spring exists (pending the Dallara manual).

- Archived official F2 and F3 results/timing pages as QSS calibration sources (F3 has no source at all today).

- A definition of 'CI' for a repository that must never be pushed, e.g. a local pre-commit or gate runner instead of GitHub Actions.

- Core-type selection (Zen 5 vs Zen 5c), HAGS state and timer resolution in the latency protocol.

- Verification of the private HTML Artifact publishing path and its size limits before fixing the 15 MB G11 budget.

- A sandboxed, network-less conversion path for AC-gym .pkl files, plus a licence note that the MIT AC-gym loader embeds GPL-3.0-derived motec_ldparser.py.