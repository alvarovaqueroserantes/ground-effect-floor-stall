# AD-TFS references

This is the English bibliography for AD-TFS PRISM-ROM, in three sections:

1. **Curated sources.** The 44 entries of `sources.md`, rewritten as English citations. `sources.md` is the user's list, kept unchanged in Spanish as a problem input (lead-engineer override 3 in `docs/architecture.md`).
2. **Gaps.** What is missing from that list.
3. **Additional verified references.** The main primary sources that the verified knowledge base (`docs/knowledge_base.md`, "KB") and the design rely on beyond `sources.md`.

This file lists references only and authorizes no download. Hosts, licences, sizes and download rules are set in `docs/data_sources.md`.

## Conventions

**KB ids.** Ids such as `src-aero-03` or `vehicle-15` point to facts in `docs/knowledge_base.md`. Each fact there carries a verdict tag: confirmed, corrected, unverifiable or unchecked. None of the ids cited here is tagged REFUTED.

**Sweeps.** The KB reviewed `sources.md` in four sweeps. The relevance scores (n/5) below are the sweeps' own.

| Sweep | Topic | KB section |
|---|---|---|
| A | Ground-effect aerodynamics | `src-aero` |
| B | Post-stall hysteresis, FSI and solvers | `src-solvers` |
| C | Neural operators and aero surrogates | `src-operators` |
| D | PINNs and physics-ML platforms | `src-pinns` |

**Access status**, as recorded during planning (2026-09-13/14). No block or paywall was ever bypassed.

| Status | Meaning |
|---|---|
| Accessible | Read in full or in detail |
| Accessible via mirror | Listed URL blocked; the same document was read from the named copy |
| Abstract only | Only an abstract, record or metadata page was read |
| Paywalled | Publisher paywall or login (HTTP 403); any substitute used is named |
| Inaccessible | Blocked (HTTP 403 bot check, DNS failure or fetch limit); no copy was read |
| Duplicate | Same work as another entry |

**Numbering caveat.** Only sweeps A–D use `sources.md` numbering.
- The KB topic sections (`telemetry`, `groundtruth`, `aero`, `cfd`, `oss`) each have a subsection titled "Curated sources (sources.md)".
- Those subsections number each research agent's own sources, so their numbers do not match `sources.md`.
- Example: `#1` in the `telemetry` section is the FastF1 releases API, but `sources.md` #1 is GTF-Net.

## 1. Curated sources (`sources.md` #1–#44)

`sources.md` lists the 44 sources of the NotebookLM notebook "Vehicle Aerodynamic Prediction with Geometry-Aware Triplane Field Networks". These are 40 distinct works, because four entries are repeats:

| Entry | Repeats |
|---|---|
| #34 | #33 |
| #39 | #20 |
| #41 | #16 |
| #42 | #24 |

The original numbering is kept below.

### 1.1 Ground-effect aerodynamics

| # | Reference | Access (sweep) | Relevance to AD-TFS (KB ids) |
|---|---|---|---|
| 5 | P. Kekus, *Aerodynamics and Experimental Optimisation of Automotive Underbody Diffusers in the Presence of Rake*, PhD thesis, University of Southampton, 2021 (ePrints 454321). <https://eprints.soton.ac.uk/454321/1/PK_Thesis.pdf> | Accessible (A); full PDF read. The separate `aero` topic pass hit a bot check (`aero-16`). Licence not stated on retrieval. | 5/5. Quasi-static wind-tunnel maps over ride height, rake and diffuser angle. Rake and missing end plates can suppress stall, so hysteresis width must be allowed to reach zero. Priors are in the fixed-ground provenance class (`docs/data_sources.md`). (`src-aero-05`, `src-aero-06`, `src-aero-08`, `src-aero-10`) |
| 13 | Ma, Li, Zhang, Zou & Massaro, "Effects of Wheel-Ground Conditions on Racing Car Aerodynamics Under Ride-Height-Related Attitude Variations", *Applied Sciences* 16(2):874, 2026. <https://www.mdpi.com/2076-3417/16/2/874> | Accessible via mirror (A). www.mdpi.com returned HTTP 403; read from <https://mdpi-res.com/d_attachment/applsci/applsci-16-00874/article_deploy/applsci-16-00874.pdf>. Gold open access per OpenAlex; CC BY expected, not verified. | 3/5. RANS full-car pitch and roll sweeps under three wheel/ground conditions. Stationary ground can reverse attitude sensitivities, so aero priors need moving-ground provenance. (`src-aero-17`, `src-aero-18`, `aero-13`) |
| 21 | Pininfarina magazine, "Ground Effect Aerodynamics in Automotive Design". <https://pininfarina.it/magazine/ground-effect-aerodynamics-vehicle-design> | Accessible (A). | 1/5. Qualitative only. Supports keeping a margin to the stall boundary rather than chasing peak downforce. (Sweep A notes; no fact id.) |
| 22 | Wikipedia, "Ground effect (cars)". <https://en.wikipedia.org/wiki/Ground_effect_(cars)> | Accessible (A). | 2/5. Qualitative porpoising mechanism. Ground contact causes near-total loss, so bottoming is a separate regime. (`src-aero-19`) |
| 23 | "Ground effect of an inverted double element wing diffuser on a sedan car", *Heliyon*, 2024 (PMC11031749, doi:10.1016/j.heliyon.2024.e29435). <https://pmc.ncbi.nlm.nih.gov/articles/PMC11031749/> | Accessible via mirror (A). The page failed DNS through the fetch tool; full text read through the PubMed Central full-text API. Open access; CC variant not verified. | 2/5. Steady RANS road-car study with no hysteresis. Only confirms that rear-wheel wake ingestion degrades diffuser flow. (`src-aero-22`) |
| 31 | Porcar, Toet & Gamez-Montero, "Study of the Effect of Vertical Airfoil Endplates on Diffusers in Vehicle Aerodynamics", *Designs* 5(3):45, 2021. <https://www.mdpi.com/2411-9660/5/3/45> | Accessible via mirror (A). www.mdpi.com returned HTTP 403; read in full from <https://mdpi-res.com/d_attachment/designs/designs-05-00045/article_deploy/designs-05-00045.pdf>. CC BY 4.0, stated in the article. | 4/5. Main open source for the four-regime diffuser curve. Reprints the bluff-body hysteresis loop of Zhang, Senior & Ruhrmann (2004) and gives reduced-order Cp relations. Its numbers serve only as non-dimensional priors. (`src-aero-01`, `src-aero-03`, `src-aero-11`–`src-aero-14`, `src-aero-23`) |
| 33 | A. B. Bianchi, "Unsteady Aerodynamic Performance and Stability of Open-Wheel Race Car Underfloors", TechRxiv preprint (PDF link). <https://www.techrxiv.org/doi/pdf/10.36227/techrxiv.176306407.76585557> | Inaccessible (A). HTTP 403 from a Cloudflare-style block; the CloudFront PDF mirror failed DNS. No copy read. | 0/5 (unread). Crossref metadata only: independent author, posted 13 Nov 2025, not peer reviewed. Abstract claims are unverified and unused. It might contain the missing dynamic floor-stall time scales. (`aero-15`) |
| 34 | Same preprint as #33, DOI landing page, subtitled "A Hybrid DES/DDES Investigation of Ground-Effect Dynamics". <https://www.techrxiv.org/doi/10.36227/techrxiv.176306407.76585557> | Duplicate of #33; inaccessible (HTTP 403). | See #33. |
| 36 | DRIVER61, "Why Red Bull's F1 Car Design Makes it So Hard to Drive". <https://driver61.com/motorsport-engineering/why-red-bulls-f1-car-design-makes-it-so-hard-to-drive/> | Accessible (A). | 2/5. Qualitative journalism with no numbers. Claims that stalled flow does not reattach immediately. (Sweep A notes; no fact id.) |
| 37 | W. Toet, "Willem Toet explains motorsport diffusers", *Race Tech Magazine*, 8 Aug 2017. <https://www.racetechmag.com/2017/08/willem-toet-explains-motorsport-diffusers/> | Accessible (A). | 4/5. Describes the flow states as ride height falls. Hysteresis: once a vortex bursts, flow returns only when the car rises above the burst ride height. Which vortex bursts first depends on small differences such as dynamic roll. Gives area-ratio and angle design limits. (`src-aero-02`, `src-aero-04`, `src-aero-09`, `src-aero-15`, `src-aero-16`, `src-aero-20`) |

### 1.2 Post-stall hysteresis and FSI

| # | Reference | Access (sweep) | Relevance to AD-TFS (KB ids) |
|---|---|---|---|
| 2 | NASA, *Aeronautical Engineering: A Continuing Bibliography with Indexes (Supplement 264)*, NASA SP-7037(264), April 1991 (NTRS 19910014784). <https://ntrs.nasa.gov/api/citations/19910014784/downloads/19910014784.pdf?attachment=true> | Accessible via the NTRS full-text endpoint (A): <https://ntrs.nasa.gov/api/citations/19910014784/downloads/19910014784.txt>. US Government work; public use permitted per NTRS. | 1/5. A bibliography of abstracts with no race-car content. Gives only generic pointers to vortex-burst lag and dynamic-stall hysteresis. (`src-aero-21`) |
| 3 | Sanchez, Kline, Thomas, Variyar, Righi, Economon, Alonso, Palacios, Dimitriadis & Terrapon, "Assessment of the fluid-structure interaction capabilities for aeronautical applications of the open-source solver SU2", ECCOMAS Congress 2016, pp. 1498–1529. <https://files.eccomasproceedia.org/papers/eccomas-congress-2016/6597.pdf?mtime=20170308161946> | Accessible (B). ECCOMAS proceedings. | 2/5. Partitioned FSI with conservative load transfer. RANS is unreliable in separated flow. Offline data generation only. (`src-solvers-11`–`src-solvers-14`) |
| 4 | Abramov, Goman, Khrabrov & Soemarwoto, "Aerodynamic Modeling for Poststall Flight Simulation of a Transport Airplane", *Journal of Aircraft* 56(4), 2019, doi:10.2514/1.C034790. <https://arc.aiaa.org/doi/10.2514/1.C034790> | Paywalled (B). HTTP 403 on abstract, full text and PDF; no NTRS or author preprint found (`src-solvers-08`). Two open substitutes were used: the same group's ICAS 2012 paper 770, <https://www.icas.org/icas_archive/ICAS2012/PAPERS/770.PDF>, and Ayancik & Mulleners, arXiv:2110.08516, <https://arxiv.org/pdf/2110.08516>. | 5/5, via the substitutes. Provides the Goman–Khrabrov attachment-state model and a washout-filter stall term. A single-valued GK model gives only rate-dependent loops, so a bistable component is needed. (`src-solvers-01`–`src-solvers-10`, `src-solvers-19`, `src-solvers-20`) |
| 12 | SU2 tutorial, "Dynamic Fluid-Structure Interaction (FSI) using the Python wrapper and a Nastran structural model". <https://su2code.github.io/tutorials/Dynamic_FSI_Python/> | Accessible (B). Page licence not checked. | 2/5. Offline FSI recipe that needs a Linux toolchain (WSL2 or Docker). Not needed for the core build. (`src-solvers-15`) |
| 14 | D. Thomas, *Efficient and flexible implementation of an interfacing Python-based tool for numerical simulations of fluid-structure interaction problems*, PhD thesis, University of Liège, 2021. <https://orbi.uliege.be/bitstream/2268/252830/1/Phd_thesis_David_THOMAS_manuscript_final.pdf> | Abstract only (B). The PDF exceeded the 10 MB fetch limit; the ORBi record <https://orbi.uliege.be/handle/2268/252830> was read. | 1/5. Describes CUPyDO (Apache-2.0; the canonical repository moved to gitlab.uliege.be/am-dept/CUPyDO). Optional offline coupling only. (`src-solvers-16`) |

### 1.3 Neural operators and surrogates

| # | Reference | Access (sweep) | Relevance to AD-TFS (KB ids) |
|---|---|---|---|
| 1 | "A Geometry-Aware Triplane Field Network for Vehicle Aerodynamic Prediction" (GTF-Net), arXiv:2606.07724v1. <https://arxiv.org/html/2606.07724v1> | Accessible (C). Code available only on request. | 2/5. Steady surface-field surrogate on DrivAerNet++. Geometry conditioning adds nothing for a frozen floor; its local CNN branch helps with sharp gradients. (`src-operators-10`, `src-operators-11`) |
| 11 | "DoMINO: A Decomposable Multi-scale Iterative Neural Operator for Modeling Large Scale Engineering Simulations" (NVIDIA), arXiv:2501.13350v1. <https://arxiv.org/html/2501.13350v1> | Accessible (C). Implemented in NVIDIA PhysicsNeMo (Apache-2.0). | 2/5. Steady, time-averaged DrivAerML field model with large relative errors on secondary fields. At most an offline teacher. (`src-operators-07`, `src-operators-21`) |
| 16 | "Faster by Design: Interactive Aerodynamics via Neural Surrogates Trained on Expert-Validated CFD" (GIST; IBM with Dallara), arXiv:2604.18491v1. <https://arxiv.org/html/2604.18491v1> | Accessible (C). Paper CC BY-SA 4.0. The LMP2 dataset is proprietary; code and data are not public. | 4/5. The only curated source with a ground-effect race-car underfloor and attitude map points. It is steady RANS with too few attitudes to locate a stall boundary, and it is not a data source. (`src-operators-01`–`src-operators-04`) |
| 17 | "Fourier Neural Operator with Learned Deformations for PDEs on General Geometries" (Geo-FNO), NeurIPS 2024 poster page. <https://neurips.cc/virtual/2024/poster/98327> | Accessible (C). The KB fact cites arXiv:2207.05209, <https://arxiv.org/abs/2207.05209>. Metadata issue: the underlying paper is the JMLR 2023 Geo-FNO article. | 2/5. Plain FNO on a floor-aligned grid could serve as an offline teacher. About 0.01 s per sample, not sub-millisecond. (`src-operators-14`) |
| 18 | Dai et al., "Fourier neural operator with boundary conditions for efficient prediction of steady airfoil flows", *Applied Mathematics and Mechanics (English Edition)* 44(11):2019–2038, 2023, doi:10.1007/s10483-023-3050-9. <https://www.amm.shu.edu.cn/EN/10.1007/s10483-023-3050-9> | Abstract only (C). The Springer full text redirects to a login page. | 1/5. Contributes only the idea of a separate boundary-condition branch; no quantitative results available. (`src-operators-15`) |
| 19 | Duthe, Abdallah, Barber & Chatzi, "Graph Neural Networks for Aerodynamic Flow Reconstruction from Sparse Sensing" (OpenReview PDF). <https://openreview.net/pdf/673240bc98b1eae3fb77e8273d3a69ca1c63f991.pdf> | Accessible via mirror (C). The OpenReview PDF was blocked by a bot check; the same paper was read on arXiv:2301.03228, <https://arxiv.org/abs/2301.03228>. | 3/5. Reconstructs flow fields from surface pressure. Detached flow was not always reconstructed, so stall cases need separate validation. (`src-operators-16`) |
| 20 | "Geometry-Informed Neural Operator for Large-Scale 3D PDEs" (GINO), NeurIPS 2023 proceedings PDF. <https://proceedings.neurips.cc/paper_files/paper/2023/file/70518ea42831f02afc3a2828993935ad-Paper-Conference.pdf> | Accessible (C), through the arXiv version (#39), which the sweep records and cites. | 2/5. About 0.1 s inference, trained on a 32 GB GPU. At most an offline aero-map densifier. (`src-operators-05`, `src-operators-06`, `src-operators-19`, `cfd-20`) |
| 24 | "MultiScale MeshGraphNets", arXiv:2210.00612v1 (alphaXiv page). <https://www.alphaxiv.org/abs/2210.00612v1> | Accessible (C). | 2/5. Multigrid (V-cycle) message passing; higher-fidelity labels improve coarse surrogates. Relevant only if team transient CFD exists. (`src-operators-18`) |
| 28 | "NeuralCFD: Deep Learning on High-Fidelity Automotive Aerodynamics Simulations", arXiv:2502.09692v1. Later versions were retitled AB-UPT (TMLR 2025). <https://arxiv.org/html/2502.09692v1> | Accessible (C). | 3/5. Vorticity is divergence-free by construction (curl of the predicted velocity), which is a template for hard constraints. Latency 34–69 ms. (`src-operators-08`, `src-operators-09`, `src-operators-19`) |
| 38 | "Learning Mesh-Based Simulation with Graph Networks" (MeshGraphNets, ICLR 2021), arXiv:2010.03409. <https://arxiv.org/abs/2010.03409> | Accessible (C). | 2/5. The only curated model family that learns transient rollouts. Its noise-injection rollout training transfers to recurrent floor-state models. (`src-operators-17`, `cfd-22`) |
| 39 | GINO, arXiv:2309.00583. <https://arxiv.org/abs/2309.00583> | Duplicate of #20; this is the copy the KB cites. | See #20. |
| 40 | "DrivAerNet++: A Large-Scale Multimodal Car Dataset with Computational Fluid Dynamics Simulations and Deep Learning Benchmarks", arXiv:2406.09624. <https://arxiv.org/abs/2406.09624> | Accessible (C). Data CC BY-NC 4.0; code MIT. | 1/5. Road cars at a single attitude, with no stall labels and non-commercial data. (`src-operators-12`, `src-operators-13`) |
| 41 | GIST, arXiv:2604.18491 (abstract page). <https://arxiv.org/abs/2604.18491> | Duplicate of #16. `src-operators-02` cites this URL. | See #16. |
| 42 | "MultiScale MeshGraphNets", Semantic Scholar record. <https://www.semanticscholar.org/paper/MultiScale-MeshGraphNets-Fortunato-Pfaff/b6841ed68e0e6d9cabeb28e9dfca22ffa853f30f> | Duplicate of #24; the KB has no separate access record. | See #24. |

### 1.4 PINNs and physics-ML platforms

| # | Reference | Access (sweep) | Relevance to AD-TFS (KB ids) |
|---|---|---|---|
| 7 | Sai Siddharth S, "CLE Navier-Stokes Equation Convergence via Dual-Optimizer Strategy (L-BFGS & Adam) in Physics-Informed Neural Networks (PINNs)", *IJERT* 13(07), July 2024. `sources.md` and the URL spell the optimizer "LFGBS". <https://www.ijert.org/cle-navier-stokes-equation-convergence-via-dual-optimizer-strategy-lfgbs-adam-in-physics-informed-neural-networks-pinns> | Accessible (D). | 1/5. Weak evidence: no Reynolds number, error or baseline reported. Supports only the Adam-then-L-BFGS practice; do not cite it for accuracy. (Sweep D notes; `src-pinns-23`) |
| 9 | Lu, Meng, Mao & Karniadakis, "DeepXDE: A Deep Learning Library for Solving Differential Equations", *SIAM Review*, doi:10.1137/19M1274067. <https://epubs.siam.org/doi/10.1137/19M1274067> | Accessible via mirror (D). The SIAM page returned HTTP 403; the author preprint arXiv:1907.04502, <https://arxiv.org/abs/1907.04502>, was read. | 3/5. PINN error decomposition and residual-based adaptive refinement. The authors state that PINNs are slower than FEM for many forward problems. (`src-pinns-24`) |
| 10 | "DeepXDE: A deep learning library for solving differential equations", NeurIPS 2019 ML4PS workshop paper. <https://ml4physicalsciences.github.io/2019/files/NeurIPS_ML4PS_2019_2.pdf> | Accessible (D). The DeepXDE library is LGPL-2.1 (`src-pinns-17`). | 3/5. In a PINN, physics is only a soft penalty. The proven strength is offline inverse identification of low-dimensional parameters. (`src-pinns-01`, `src-pinns-16`, `src-pinns-22`) |
| 25 | AeroEd, "NVIDIA PhysicsNeMo — Tools & Platforms" (synthesis page). <https://www.aeroed.ai/synthesis/tools-and-platforms/nvidia-physicsnemo/> | Accessible (D). | 2/5. Secondary page. Its speed-up and error claims are unsourced and must not be carried into the plan. (`src-pinns-20`) |
| 26 | NVIDIA, "AI For Science Framework: Modulus", slide deck in the SimNet 21.06 lineage. `sources.md` lists it as "NVIDIA SimNet 21.06: AI-based simulation platform". <https://indico.ihep.ac.cn/event/17357/sessions/3811/attachments/62339/72133/AI%20For%20Science%20Framework%20modulus.pdf> | Accessible (D); read page by page as images. | 3/5. Its speed-ups come from amortized training over a parameter space. Historical material: cite current PhysicsNeMo docs for decisions. (`src-pinns-14`, `src-pinns-19`) |
| 27 | NeurIPS 2024 ML4CFD Competition (Machine Learning for Physical Simulation Challenge), NVIDIA resources page. <https://ml-for-physical-simulation-challenge.irt-systemx.fr/airfoil-challenge-neurips2024/nvidia_resources/> | Accessible (D); the main challenge page was also read. | 2/5. Its multi-criteria scoring is a template for acceptance tests. Explicit conservation checks must be added, because its "physics compliance" score covers only the drag and lift coefficients. (`src-pinns-21` and its verifier note) |
| 29 | Tay, Liao-Yang, Luo, Chen, Chen, Yang, See & Khoo, "Optimization of Two-Element Airfoils Using Nvidia Modulus, a Physics-Informed Neural Network Solver", *Journal of Aircraft* 63(3):950–958, doi:10.2514/1.C038303. <https://arc.aiaa.org/doi/10.2514/1.C038303> | Paywalled (D). HTTP 403; only the Crossref abstract was read: <https://api.crossref.org/works/10.2514/1.C038303>. | 3/5. Validated only at Re 50–300, so it is not evidence for PINNs in turbulent ground-effect flow. (`src-pinns-09`) |
| 30 | "Physics Informed Neural Networks for the Unsteady Taylor Green Vortex with DeepXDE", Preprints.org 202604.1546. <https://www.preprints.org/manuscript/202604.1546> | Inaccessible (D). HTTP 403; nothing verified; no copy named. | 2/5. Do not rely on it. For the same Re = 100 case the KB uses Chuang & Barba, SciPy 2022 (Section 3.2). (`src-pinns-05`) |
| 32 | TUM (Prof. N. A. Adams group), news item "Transforming CFD Simulations with ML Using NVIDIA Modulus", 29 Oct 2024. <https://www.mep.tum.de/en/mep/news/news-single-view-en/article/ml-basierte-transformation-von-cfd-simulationen-mittels-nvidia-modulus/> | Accessible (D), together with the NVIDIA blog post it links to: <https://developer.nvidia.com/blog/transforming-cfd-simulations-with-ml-using-nvidia-modulus/>. | 3/5. Pure FNO rollouts became unstable when applied recursively, while alternating FNO and LBM steps was stable. Vendor-blog evidence only. (`src-pinns-15`) |
| 35 | "WAN3DNS: Weak Adversarial Networks for Solving 3D Incompressible Navier-Stokes Equations", arXiv:2509.26034v1. <https://arxiv.org/html/2509.26034v1> | Accessible (D). Code repository licence not verified. | 3/5. Neural Navier–Stokes solvers are still benchmarked at low Reynolds numbers, and the error bound grows exponentially with the time horizon. (`src-pinns-06`, `src-pinns-07`, `src-pinns-10`) |

### 1.5 Other

| # | Reference | Access (sweep) | Relevance to AD-TFS (KB ids) |
|---|---|---|---|
| 6 | BeyondMath, "Generative Physics Engine" (company homepage). <https://beyondmath.com/> | Accessible (B). | 2/5. Marketing claims with no public metrics. Not a dependency. (`src-solvers-17`) |
| 8 | "Comprehensive Research Compendium: Transient Underfloor Aerodynamics and SciML Surrogate Modeling for Open-Wheel Race Cars", an internal Markdown document of the NotebookLM notebook. No URL. | Not accessible; not covered by any sweep. | Not assessed. See Section 2.1. |
| 15 | "Engineering an RC Hypercar", Reddit r/rccars post. <https://www.reddit.com/r/rccars/comments/13fwm5g/engineering_an_rc_hypercar/> | Inaccessible (B). The fetch tool cannot reach reddit.com, and no copy was found. | 0/5. Content unknown; no design input. (Sweep B notes.) |
| 43 | Revolution In Simulation, "computational fluid dynamics" tag archive. <https://revolutioninsimulation.org/tag/computational-fluid-dynamics/> | Accessible (B). | 1/5. News aggregator; market context only. (Sweep B notes.) |
| 44 | fluidfoam package page on Anaconda.org (conda-forge). <https://anaconda.org/conda-forge/fluidfoam> | Accessible (B). GPL-3.0-or-later. | 2/5. Python reader for OpenFOAM results. Because it is GPL, it may run only as an external process and is never vendored or imported (CLAUDE.md). (`src-solvers-18`) |

## 2. Gaps in `sources.md`

### 2.1 Source #8 was not available

Source #8 is an internal Markdown document of the NotebookLM notebook and has no URL. No planning agent could access it, no KB sweep covers it, and no design decision relies on it. A user export is requested in two places:
- `docs/data_sources.md`, "Required user inputs";
- `docs/architecture.md`, "Honest limitations" and "Open decisions".

### 2.2 No FastF1, OpenF1 or Deep Dynamics URLs

`instructions.md` (Environmental Capabilities, item 2) describes `sources.md` as research URLs covering FastF1, Deep Dynamics frameworks and aerodynamic hysteresis. In fact:
- `sources.md` contains no FastF1, OpenF1 or Deep Dynamics URL.
- Hysteresis is covered only indirectly, by #4 (through its substitutes), #5, #31 and #37.

This discrepancy is recorded in `docs/architecture.md` ("Honest limitations") and is part of the M0 mandate trace (`docs/roadmap.md`). The official references below were verified independently by the KB. Public F1 and OpenF1 data are for research use only (`docs/architecture.md`, "Honest limitations").

| Reference | URL | Licence and use | KB ids |
|---|---|---|---|
| FastF1 source repository (theOehrly/Fast-F1); latest release 3.8.3 (2026-04-29) | <https://github.com/theOehrly/Fast-F1> | MIT code. Rights to the underlying F1 data are unclear, so research use only. | `telemetry-01`, `telemetry-02`, `oss-01`, `telemetry-17` |
| FastF1 documentation home (unofficial project) | <https://docs.fastf1.dev/> | — | `telemetry-17` |
| FastF1 `fastf1.api` module docs (car and position data are separate, asynchronous streams) | <https://docs.fastf1.dev/api.html> | — | `telemetry-04`, `track-04`, `oss-05` |
| FastF1 telemetry API reference (channels and units) | <https://docs.fastf1.dev/api_reference/telemetry.html> | — | `telemetry-03`, `oss-04` |
| FastF1 guide "How to perform calculations accurately" | <https://docs.fastf1.dev/data_reference/howto_accurate_calculations.html> | — | `telemetry-05` |
| FastF1 core source (merge, interpolation and distance integration) | <https://raw.githubusercontent.com/theOehrly/Fast-F1/master/fastf1/core.py> | MIT | `telemetry-11`, `telemetry-12` |
| FastF1 circuit information | <https://docs.fastf1.dev/circuit_info.html> | — | `telemetry-13`, `track-06` |
| FastF1 data reference (coverage and latency; Jolpica-F1 for historical results) | <https://docs.fastf1.dev/data_reference/index.html> | — | `telemetry-14` |
| FastF1 v3.7.x changelog (live timing needs F1 account authentication) | <https://docs.fastf1.dev/changelog/v3.7.x.html> | — | `telemetry` verifier note |
| FastF1 issue #507 (acceleration channels; closed as not planned) | <https://github.com/theOehrly/Fast-F1/issues/507> | — | `telemetry-18` |
| FastF1 discussion #613 (pitfalls of derived accelerations) | <https://github.com/theOehrly/Fast-F1/discussions/613> | — | `telemetry-19` |
| OpenF1 API documentation (sample rates and channel definitions) | <https://openf1.org/docs/> | CC BY-NC-SA 4.0; research use only | `telemetry-06`, `telemetry-24`, `groundtruth-16`, `oss-02` |
| OpenF1 home page (licence, free and paid tiers, rate limits) | <https://openf1.org/> | CC BY-NC-SA 4.0 | `telemetry-16` |
| OpenF1 source repository (br-g/openf1) | <https://github.com/br-g/openf1> | CC BY-NC-SA 4.0 per its LICENSE file. API data terms for commercial use were not found. | `oss-03` |
| OpenF1 `car_data` and `location` sample queries (session_key 9161, driver 55); full query URLs are in the KB | api.openf1.org | — | `telemetry-07`–`telemetry-10` |
| Jolpica-F1, the Ergast successor that FastF1 uses for schedules and results | <https://github.com/jolpica/jolpica-f1> | Apache-2.0 (code) | `telemetry-14` |
| Chrosniak, Ning & Behl, *Deep Dynamics* (RA-L 2024), arXiv:2312.04374 | <https://arxiv.org/abs/2312.04374> | arXiv preprint. Its sigmoid "Physics Guard" pattern is reusable. Its GRU-over-history design misses the sub-millisecond target and models neither aero nor ride height. It is acknowledged prior art (`docs/architecture.md`, Novelty). | `hysteresis-16` and its verifier note |
| Deep Dynamics code (linklab-uva/deep-dynamics) | <https://github.com/linklab-uva/deep-dynamics> | GPL-3.0: reimplement, never vendor (CLAUDE.md) | `hysteresis` resources table |

## 3. Additional verified references

These are the main primary references that the KB and the design rely on beyond `sources.md`. URLs are as recorded in the KB or in `docs/data_sources.md`. Licence notes are as recorded there; "not verified" means the KB did not check the licence.

Several key primary sources already appear in Section 1:
- Kekus thesis (#5);
- Porcar, Toet & Gamez-Montero 2021 (#31; open PDF on mdpi-res.com, CC BY 4.0);
- Ma et al. 2026 (#13);
- Toet 2017 (#37);
- GIST (#16).

### 3.1 Regulations and official series documents

| Reference | URL | Access and licence | Use (KB ids) |
|---|---|---|---|
| FIA 2023 Formula 1 Technical Regulations, Issue 4 (2022-12-07) | <https://www.fia.com/sites/default/files/fia_2023_formula_1_technical_regulations_-_issue_4_-_2022-12-07.pdf> | Accessible. © FIA; publicly downloadable, not openly licensed. | Plank and reference-plane datum; suspension rules (including the ban on non-incidental hysteresis); legality ride height. (`vehicle-02`, `vehicle-09`, `vehicle-10`) |
| FIA 2023 Formula 1 Technical Regulations, Issue 7 (2023-08-31) | <https://www.fia.com/sites/default/files/fia_2023_formula_1_technical_regulations_-_issue_7_-_2023-08-31.pdf> | Accessible. © FIA. | Final 2023 minimum mass, superseding Issue 4. (`vehicle-11` and the vehicle verifier note) |
| FIA 2025 Formula 1 Technical Regulations, Issue 2 (2025-02-26) | <https://www.fia.com/system/files/documents/fia_2025_formula_1_technical_regulations_-_issue_02_-_2025-02-26.pdf> | Accessible. © FIA. | 2025 minimum mass and axle-mass factors. (`vehicle-01`) |
| FIA 2022 Formula 1 Technical Regulations, Issue 8 (2021-12-15) | <https://www.fia.com/sites/default/files/formula_1_-_technical_regulations_-_2022_-_iss_8_-_2021-12-15.pdf> | Not opened; search snippet only. © FIA. | F1 wheelbase bound, unverified. (`vehicle-22`) |
| FIA 2025 Formula 2 Technical Regulations, Issue 3 (2025-03-24) | <https://api.fia.com/sites/default/files/documents/2025_fia_formula_2_technical_regulations_-_issue_3_-_2025.03.24.pdf> | Accessible. © FIA. The articles verified are listed in `docs/data_sources.md`. | Primary F2 pack: plank and wear holes, mass, permitted setup changes, closed data system. (`vehicle-03`, `vehicle-04`, `vehicle-07`, `vehicle-08` and the vehicle verifier note) |
| FIA 2025 Formula 3 Technical Regulations, Issue 4b | <https://api.fia.com/sites/default/files/documents/2025_fia_formula_3_technical_regulations_-_issue_4b_-_2025.03.24.pdf> | Accessible. © FIA. Data and setup articles to be verified at M1 (`docs/data_sources.md`). | F3 plank and mass. (`vehicle-03`, `vehicle-04`) |
| FIA Formula 3 regulations index (lists Issue 5 of July 2025 and the 2026 Issue 3) | <https://www.fia.com/regulation/category/106> | Accessible. © FIA. | Mass revised in Issue 5, so the parameter database needs per-issue versioning. (Vehicle verifier note) |
| Official FIA Formula 2 car page | <https://www.fiaformula2.com/About/14LCsEEMG9yyx5DkhcN1J8/the-car-and-engine-f2> | Accessible. © F2 promoter. | Wheelbase, front torsion bars and rear springs, twin dampers. (`vehicle-05`) |
| Official FIA Formula 3 car page (2025 car) | <https://www.fiaformula3.com/en/latest/article/the-car-and-engine-f3.5tGE8Qr5FdTJJwaUN0YbWq> | Accessible. © F3 promoter. | Soft performance envelopes; design criterion of "very low ride height sensitivity". (`vehicle-06`) |
| Archived official FIA Formula 2 and Formula 3 results and classifications (best laps, sectors, speed traps) | No URL recorded. `docs/data_sources.md` names the results sections of fiaformula2.com and fiaformula3.com; the tried `/Results` path returned HTTP 404. | Not yet located; the archive is an M1 audit item (`docs/roadmap.md`). © F2 and F3 promoters. No KB fact covers the archive. The only official F2 timing fact is about the live-timing page <https://www.fiaformula2.com/livetiming/index.html>: it shows sector times and intermediate, finish-line and speed-trap speeds, but no GPS track map and no car telemetry (`telemetry-22`). | Scalar calibration targets for the F2/F3 QSS lap simulation, cited per value and gathered manually if not scriptable (`docs/data_sources.md`). The simulation that supplies F2/F3 kinematics is calibrated to them only if the M1 audit confirms access (`docs/architecture.md`, Q1 and Honest limitations). Gate G1 requires the archives to be located or recorded as unavailable (`docs/validation_gates.md`). (No KB fact id; see `telemetry-22`) |
| FIA Appendix O to the International Sporting Code, 2026 | <https://www.fia.com/system/files/documents/appendix_o_2026_published_23122025.pdf> | Accessible. FIA public document. | Geometric bounds for tracks; contains no kerb dimensions. (`track-14`) |
| FIM Standards for Circuits 2022 | <https://www.fim-moto.com/fileadmin/user_upload/Documents/2022/Circuits_Standards_2022_updated_05May2022.pdf> | Accessible. FIM public document. | The only verified numeric kerb profile, used as the baseline kerb. (`track-15`) |

### 3.2 Ground-effect aerodynamics and porpoising literature

| Reference | URL | Access and licence | Use (KB ids) |
|---|---|---|---|
| Zhang, Toet & Zerihan, "Ground Effect Aerodynamics of Race Cars", *Applied Mechanics Reviews* 59(1):33–49, 2006 | <https://asmedigitalcollection.asme.org/appliedmechanicsreviews/article/59/1/33/450607/Ground-Effect-Aerodynamics-of-Race-Cars> | ASME copyright. The abstract was read on the ASME page. The `hysteresis` facts were read from a third-party full-text copy recorded in the KB, which is not an allowlisted host. The KB also names the Southampton ePrints copy <https://eprints.soton.ac.uk/42969/1/GetPDFServlet.pdf>; access to it is not confirmed. Project rule: use KB numbers only unless the text is legitimately accessed (`docs/data_sources.md`). The user has been asked for access (`docs/architecture.md`, Open decisions). | Regime taxonomy. The 17° diffuser loop has an unstable high-downforce branch; low-angle diffusers show no loop. The "about a third" loss applies to the isolated diffuser body, not the whole car. (`aero-04`, `hysteresis-05`–`hysteresis-08`) |
| Senior & Zhang, "The Force and Pressure of a Diffuser-Equipped Bluff Body in Ground Effect", *Journal of Fluids Engineering* 123(1):105–111, 2001, doi:10.1115/1.1340637 | <https://asmedigitalcollection.asme.org/fluidsengineering/article/123/1/105/459675/The-Force-and-Pressure-of-a-Diffuser-Equipped> | Abstract only; ASME and Southampton returned HTTP 403 (`cfd-12`). ASME copyright. The user has been asked for access (`docs/architecture.md`). | Four force regimes for the 17° diffuser body. Regime limits are restated by arXiv:2001.11074. (`aero-01`, `aero-02`, `cfd-12`) |
| Ruhrmann & Zhang, "Influence of Diffuser Angle on a Bluff Body in Ground Effect", *Journal of Fluids Engineering* 125(2):332–338, 2003, doi:10.1115/1.1537252 | <https://asmedigitalcollection.asme.org/fluidsengineering/article/125/2/332/463180/Influence-of-Diffuser-Angle-on-a-Bluff-Body-in> | Abstract only. Southampton eprint 22607 sits behind a bot check, which was not bypassed. ASME copyright. The user has been asked for access. | Hysteresis only for steep diffusers, found in steady (quasi-static) tests, i.e. static bistability. Loop limits are paywalled. (`aero-03`, `cfd-13` and the aero verifier note) |
| Zhang, Senior & Ruhrmann, *International Journal of Heat and Fluid Flow* 25:1–9, 2004 | No URL recorded in the KB | Not opened; its loop figure is reprinted in `sources.md` #31. | Primary source of the bluff-body hysteresis loop. (`src-aero-03`) |
| Gadola, Chindamo, Magri & Sandrini, "Analyzing Porpoising on High Downforce Race Cars: Causes and Possible Setup Adjustments to Avoid It", *Energies* 15(18):6677, 2022, doi:10.3390/en15186677 | <https://www.mdpi.com/1996-1073/15/18/6677>. Project download path (verify at M1): <https://mdpi-res.com/d_attachment/energies/energies-15-06677/article_deploy/energies-15-06677.pdf> | CC BY 4.0. Access was mixed: the `aero` topic read the full text, but the `vehicle` and `hysteresis` passes got HTTP 403 from www.mdpi.com. `aero-06`–`aero-09` carry the unverifiable tag. | GP2/F2 aero-map form, an artificial decay-function stall and tyre compliance. The authors claim no quantitative validation. Used for the GP2/F2-2018 reference pack only (`docs/data_sources.md`, `docs/validation_gates.md`). (`aero-06`–`aero-09`, `vehicle-19`, `hysteresis-25`) |
| Kekus-Kumor & Angland, *Journal of Fluids Engineering* 2024; Kekus et al., AIAA 2018-0045 (related to the Kekus thesis, #5) | No publisher URL in the KB; OpenAlex records only | Abstract or metadata level | Rake raises downforce and lowers the critical ride height. The automated tunnel tests used a fixed ground, hence the fixed-ground provenance class. (`src-aero-07`, sweep A verifier notes) |
| Buscariolo, Assi & Sherwin, "Computational study on an Ahmed Body equipped with simplified underbody diffuser", arXiv:2001.11074 | <https://arxiv.org/abs/2001.11074> | Accessible. arXiv; licence not checked. | Secondary restatement of the Senior & Zhang regime limits. Effective diffuser angle controls separation. (`aero-02`, `aero-14`) |
| Zerihan & Zhang, "Aerodynamics of a Single Element Wing in Ground Effect", *Journal of Aircraft* 37(6):1058–1064, 2000, doi:10.2514/2.2711 | No publisher URL recorded in the KB | Abstract only; the full text was not accessible. | The front wing has its own critical height, separate from the floor. (`aero-05`, `groundtruth-24`) |
| Molina & Zhang, "Aerodynamics of a Heaving Airfoil in Ground Effect", *AIAA Journal* 49(6):1168–1179, 2011, doi:10.2514/1.J050369; with Molina, Zhang & Angland, *Acta Mechanica Sinica* 27(2):164–178, 2011, doi:10.1007/s10409-011-0445-9 | <https://arc.aiaa.org/doi/10.2514/1.J050369> | Abstract only; paywalled. | Force-response regimes by reduced frequency (quasi-steady, incidence, added mass). Dynamic hysteresis is distinct from static bistability. (`aero-17`, `cfd-14`) |
| Bauer, Papangelo & Habib, "A minimal-order model of porpoising in race cars and methods for suppressing it", *Vehicle System Dynamics* 64(8):1532–1552, 2025 | <https://www.tandfonline.com/doi/abs/10.1080/00423114.2025.2486405> | Abstract only; paywalled. Taylor & Francis copyright. | Closest academic prior art for porpoising dynamics; acknowledged, not claimed (`docs/architecture.md`, Novelty). (`aero-12`, `hysteresis-24`) |
| Jacuzzi & Granlund, *Journal of Fluids Engineering* 142(11):111207, 2020, doi:10.1115/1.4047804 (inverted wing heaving in extreme ground effect) | No publisher URL recorded; Crossref query only | Abstract only, seen through search engines; ASME and ResearchGate returned HTTP 403 or DNS errors. | A Goman–Khrabrov variant in ground effect already exists, so it is acknowledged prior art. (`hysteresis-26`) |
| Chuang & Barba, SciPy 2022 proceedings (PINN Taylor–Green and cylinder cases) | <https://proceedings.scipy.org/articles/majora-212e5952-005> | Accessible. | Forward-PINN cost versus classical CFD, verified at low Reynolds numbers. (`src-pinns-05`) |

### 3.3 Dynamic stall and hysteresis modelling

| Reference | URL | Access and licence | Use (KB ids) |
|---|---|---|---|
| Ayancik & Mulleners, "All you need is time to generalise the Goman-Khrabrov dynamic stall model", arXiv:2110.08516 (JFM 2022) | <https://arxiv.org/abs/2110.08516> | Accessible. arXiv preprint; licence not checked. | Goman–Khrabrov state equation, a convective relaxation time and a stall-delay power law. Their transfer to race-car floors is unvalidated. (`src-solvers-01`–`src-solvers-06`, `src-solvers-19`, `src-solvers-20`, `hysteresis-01`–`hysteresis-03`) |
| Abramov, Goman, Khrabrov et al., "Aerodynamic Model of Transport Airplane in Extended Envelope for Simulation of Upset Recovery", ICAS 2012 paper 770 | <https://www.icas.org/icas_archive/ICAS2012/PAPERS/770.PDF> | Accessible. ICAS proceedings; author copyright. | Washout-filter stall increment, used as the ablation baseline. Stall behaviour depends on Reynolds number. (`src-solvers-07`, `src-solvers-09`, `src-solvers-10`) |
| Goman & Khrabrov, *Journal of Aircraft* 31(5), 1994 | No URL recorded in the KB | Not opened; the formulation is quoted via arXiv:2110.08516. | Original state-space dynamic stall model. (`src-solvers-08`) |
| OpenFAST AeroDyn unsteady aerodynamics theory | <https://openfast.readthedocs.io/en/main/source/user/aerodyn/theory_ua.html> | Accessible. Licence not verified. | Øye first-order separation lag. Beddoes–Leishman is rejected because its parameters cannot be identified from telemetry. (`hysteresis-04`) |

### 3.4 Vehicle dynamics (Limebeer group, Oxford ORA copies)

| Reference | URL | Access and licence | Use (KB ids) |
|---|---|---|---|
| Imani Masouleh & Limebeer, "Optimising the Aero-suspension Interactions in a Formula One car" | <https://ora.ox.ac.uk/objects/uuid:856dd2b0-3df9-4daa-a4f7-9462dc7cd2f8/files/m3fb7226495d64be875ddfdc868095771> | Accessible. Oxford ORA repository copy; licence not verified. | Ride height versus wheel-load polynomials, a smooth ride-height aero map (no stall) and a tyre-squash law. The car is pre-2022, so these serve as priors only. (`vehicle-15`, `vehicle-16` and the vehicle verifier note) |
| Perantoni & Limebeer, "Optimal Control for a Formula One Car with Variable Parameters", *Vehicle System Dynamics*, 2014 | <https://ora.ox.ac.uk/objects/uuid:ce1a7106-0a2c-41af-8449-41541220809f/files/m776aa23411ad9d78c36f96620a0e0f0b> | Accessible. ORA copy; licence not verified. | F1 mass, CoG height, C_L·A and tyre-friction priors. (`vehicle-17`) |
| Perantoni & Limebeer, "Optimal Control of a F1 Car on a 3D Track, Part 1" (preprint) | <https://ora.ox.ac.uk/objects/uuid:3a7cfbe2-facf-479f-9208-089b1b22b2ae/files/m5feeaf402b8fd560735c9b24a344dca5> | Accessible. ORA repository copy. | Ribbon (Darboux-frame) parameterization of 3D tracks. (`track-09`) |
| Limebeer & van de Merwe, "The Flat Earth Error: Differential Geometry in Vehicle Dynamics", arXiv:2608.24280, 2026 | <https://arxiv.org/abs/2608.24280> | Accessible. arXiv; licence not checked. | Normal-curvature acceleration, giving the elevation-induced heave input. (`track-10`) |

### 3.5 Track geometry and independent simulator data

| Reference | URL | Access and licence | Use (KB ids) |
|---|---|---|---|
| TUMFTM racetrack-database | <https://github.com/TUMFTM/racetrack-database> | Accessible. LGPL-3.0 (use unmodified). | 2D centerline and width prior. No elevation; derived from OpenStreetMap with varying quality; several ground-effect venues are missing. (`track-01`, `track-02`, `track-03`, `oss-09`) |
| OpenStreetMap `highway=raceway` ways, queried through Overpass | Tag documentation: <https://wiki.openstreetmap.org/wiki/Tag:highway=raceway>. Overpass host on the allowlist: `overpass-api.de` (`docs/data_sources.md`). | `track-20` carries the unchecked tag. Data ODbL, the general OSM licence, not re-checked in the KB. The KB records no Overpass endpoint or usage policy. | Centerlines for circuits missing from TUMFTM (Jeddah, Baku, Country C, Imola, Las Vegas, Monaco); OSM is also the source TUMFTM used. The tag documentation lists no standard width or elevation tag, so OSM gives way geometry only, with no elevation or kerbs. Width comes from imagery or a default of at least 12 m (Appendix O). (`track-20`, `track-01`; KB §track Recommendations) |
| Copernicus DEM GLO-30 and GLO-90 | <https://registry.opendata.aws/copernicus-dem/> (`docs/data_sources.md`). The KB cites <https://dataspace.copernicus.eu/explore-data/data-collections/copernicus-contributing-missions/collections-description/COP-DEM> (`track-19`) and the terrabyte documentation <https://docs.terrabyte.lrz.de/datasets/dem/cop-dem/> (KB §track Resources). | "Copernicus DEM free licence" per `docs/data_sources.md`; not verified in the KB. Anonymous AWS access with `--no-sign-request` (buckets `copernicus-dem-30m` and `copernicus-dem-90m`). Some GLO-30 tiles are not public, so availability is checked per venue (for example Baku) at M1, with GLO-90 as the fallback (`docs/data_sources.md`; `docs/roadmap.md`, M1 audits). | Long-wavelength elevation prior and sanity check for FastF1 Z. GLO-30 has a 1 arc-second posting (about 30 m) and absolute vertical accuracy below 4 m (LE90); GLO-90 is about 90 m. With that posting, and as a surface model that includes trees and structures, it cannot resolve crests, dips, bumps or kerbs. The elevation layer uses it only for wavelengths of at least 150–300 m. (`track-19`; KB §track verifier-added facts and Recommendations) |
| AssettoCorsaGym dataset (dasgringuen/assettoCorsaGym, Hugging Face) | <https://huggingface.co/datasets/dasgringuen/assettoCorsaGym> | Accessible (dataset card; the viewer fails on inconsistent CSV columns). CC BY 4.0. | Independent truth for suspension travel, damper pots, CG height and pitch/roll on the Dallara F317; there is no ride-height channel. Third-party `.pkl` files are never deserialized. (`groundtruth-12`, `groundtruth-13`; `docs/architecture.md` override 4 and must-fix item 6) |
| AssettoCorsaGym paper, arXiv:2407.16680 | <https://arxiv.org/html/2407.16680v1> | Accessible. | Describes the dataset: human laps, channels and control rate. (`groundtruth-12`) |
| AssettoCorsaGym code (dasGringuen/assetto_corsa_gym) | <https://github.com/dasGringuen/assetto_corsa_gym> | MIT, but `motec_ldparser.py` credits GPL-3.0 gotzl/ldparser, so it is reference only (`docs/data_sources.md`). | Its loader keeps no vertical channels; channel audit at M1. (`docs/architecture.md`, must-fix item 6) |
| ldparser (gotzl/ldparser) | <https://github.com/gotzl/ldparser> | GPL-3.0: run only as an external process, never vendored (CLAUDE.md). | Converts `.ld` files to Parquet in a separate tool environment. (`docs/data_sources.md`) |

### 3.6 CFD solvers and validation benchmarks

| Reference | URL | Access and licence | Use (KB ids) |
|---|---|---|---|
| XLB (Autodesk), accelerated lattice Boltzmann library; paper arXiv:2311.16080v3, <https://arxiv.org/html/2311.16080v3> | <https://github.com/Autodesk/XLB> | Accessible. Apache-2.0. The README lists Linux platforms only, so it runs under WSL2 on this machine; version 0.3.1 is planned (`docs/data_sources.md`). | Primary LBM generator for canonical-body cases. (`cfd-05`, `cfd-06`, `oss-24`) |
| NVIDIA Warp | <https://github.com/NVIDIA/warp> | Accessible. Apache-2.0. Version 1.17, with native Windows wheels built on CUDA 12.9. | GPU kernels and XLB backend. (`cfd-07`, `oss-23`) |
| OpenFOAM (ESI/OpenCFD v2512) | <https://www.openfoam.com/news/main-news/openfoam-v2512> | Page returned HTTP 403. GPL-3.0 (not re-verified). Runs in Docker as an external process. | Independent URANS cross-check; overset meshing is an ESI feature. (`cfd-15`) |
| Ghia, Ghia & Shin (1982), lid-driven cavity centreline data (gist transcription) | <https://gist.github.com/ivan-pi/3e9326d18a366ffe6a8e5bfda6353219> | Accessible. The gist has no explicit licence; the data come from the published paper. | Moving-wall boundary-condition unit test. (`cfd-11`) |
| DFG / Schäfer–Turek benchmark 2D-2, Re = 100 (FeatFlow reference results) | <https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/flow/dfg_benchmark2_re100.html> | Accessible. Public web benchmark. | Unsteady force gate, judged against the published FeatFlow values. (`cfd-09` and the cfd verifier note) |
| Sahiti, Gurugubelli & Surasani, lattice Boltzmann methodology for unconfined flows (INCOTHERM 2025), arXiv:2605.02185. Its Table 2 cites Posdziech & Grundmann 2007 and Braza et al. 1986. | <https://arxiv.org/pdf/2605.02185> | Accessible. arXiv. | Unconfined-cylinder gate at Re = 100. (`cfd-10`) |

Not used: FluidX3D (non-commercial licence, `cfd-03`) and Taichi (open CUDA errors on Blackwell GPUs, `cfd-08`). CLAUDE.md forbids both.

### 3.7 Acceleration baselines and real-car kinematic data

| Reference | URL | Access and licence | Use (KB ids) |
|---|---|---|---|
| TracingInsights season telemetry repositories (for example 2025) and their data reference | <https://github.com/TracingInsights/2025>; data reference: <https://raw.githubusercontent.com/TracingInsights/2026/main/DATA_REFERENCE.md> | Apache-2.0. Per-season, per-session, per-driver and per-lap files built from FastF1; size not stated. `telemetry-20` carries the corrected tag. `docs/data_sources.md` has no TracingInsights entry. | Published `acc_x`, `acc_y` and `acc_z` at about 3.7 Hz. They are smoothed with 3-point (`acc_x`) and 9-point (`acc_y`, `acc_z`) moving averages, and `acc_y` and `acc_z` are hard-zeroed beyond ±150 m/s². Heavily processed, so at most a weak sanity baseline, never ground truth or training labels. "TracingInsights accelerations" is one of ablations B0–B13 (`docs/validation_gates.md`, Ablations). (`telemetry-20`; KB §telemetry verifier-added facts, Recommendations and Resources) |
| TracingInsights acceleration gist | <https://gist.github.com/TracingInsights/4c81f900e88abbd6e2fcc7b09f806d91> | No licence stated, so the method is reimplemented, not copied. `oss-06` carries the unchecked tag. `gist.github.com` is not on the `docs/data_sources.md` allowlist. | Baseline method: longitudinal g from the speed derivative, lateral g from v²·κ with κ from the X/Y heading, a smoothing stencil, and replacement of values beyond ±10 g. The KB recommends reimplementing it with a distance-domain smoother. (`oss-06`; KB §oss Recommendations and Resources) |
| RACECAR dataset (Indy Autonomous Challenge 2021–22, Dallara AV-21), optional | Repository: <https://github.com/linklab-uva/RACECAR_DATA> (`docs/data_sources.md`); paper: arXiv:2306.03252, <https://arxiv.org/abs/2306.03252> (`groundtruth-14`) | Data CC BY-NC 4.0: research use only (`CLAUDE.md`; `docs/architecture.md`, Honest limitations). Paper licence not verified. Data sit in `s3://racecar-dataset` (us-west-2), total size not stated; that host is not on the `docs/data_sources.md` allowlist. | IMU at 125 Hz against GNSS at 20 Hz, to check accelerations derived from position and speed (`docs/data_sources.md`). Kept out of any commercial deliverable. No suspension, damper or ride-height topics are documented, so it is not ride-height truth. Use the ROS2 bags, not the nuScenes export, which samples at 2 Hz by default. On banked ovals, vertical acceleration includes banking effects and cannot validate floor stall. (`groundtruth-14`; KB §groundtruth verifier-added facts, Recommendations and Resources) |
