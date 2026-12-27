# MPM State of the Art (2018–2026) & Research Roadmap

This guide does four things for your TFM:
1. **Audits your current codebase** (`src/mlsmpm`, `src/mpm13`, `src/mpm2d`) and flags the bugs and bottlenecks to fix first.
2. **Maps the 2018–2026 MPM frontier** across all five areas of the field, in plain language.
3. **Lists open problems directly from recent papers** (the Limitations & Future Work sections of 2020–2026 articles).
4. **Gives you 6 concrete, publishable paper ideas**, with the exact reading list and coding steps to get from your simulator today to a congress submission.

> **How this differs from `docs/papers/MPM Roadmap...pdf`:** That older PDF assumed a CPU Stomakhin 2013 + APIC baseline, left several 2025–2026 entries unverified, and did not extract future work or concrete paper paths. This guide is built around your actual **GPU NVIDIA Warp MLS-MPM** codebase and verified literature up to December 2026.

---

## 0. Quick Refresher (If You Are Rusty)

A one-line reminder of the core terms used throughout this report:

- **P2G / G2P:** *Particle-to-Grid* and *Grid-to-Particle* transfers—moving mass, momentum, and forces between particles and the background grid each step.
- **APIC / MLS-MPM:** *Affine Particle-In-Cell* stores a small $3\times 3$ local velocity gradient matrix ($C_p$) on each particle so energy and spin are preserved without FLIP noise. **MLS-MPM** (Hu et al., 2018) uses Moving Least Squares to fuse force computation into P2G, making APIC roughly **2× faster**.
- **B-spline stencil ($3^3$ vs. $4^3$):** How many nearby grid nodes each particle touches. **Quadratic** B-splines touch $3\times 3\times 3 = 27$ nodes; **cubic** B-splines touch $4\times 4\times 4 = 64$ nodes (more than twice the GPU work).
- **CFL condition:** The maximum safe explicit timestep $\Delta t$. **Kinematic CFL** stops particles from skipping grid cells ($\Delta t \propto \Delta x / v_{\max}$); **acoustic CFL** stops elastic stress waves from blowing up ($\Delta t \propto \Delta x / c$, where $c = \sqrt{(\lambda+2\mu)/\rho}$).
- **Implicit solve & CR (Conjugate Residual):** Instead of tiny explicit steps, an implicit solver finds next-step velocities by solving a large symmetric linear system $(I + \beta \Delta t^2 M^{-1} H)\, v^{n+1} = v^*$. **CR** solves this iteratively using only matrix-vector products ($H x$) without building the giant matrix in memory.
- **Constitutive model & plasticity:** The math turning deformation ($F_E$) into stress ($P$), plus a **yield rule** that splits deformation into elastic (springs back) and plastic (permanent flow/crushing). Stomakhin 2013 clamps singular values of $F_E$; modern snow/soil models use **Cam-Clay** (elliptical pressure-shear yield surface) or **Drucker-Prager** (cone-shaped granular friction).
- **Cell-crossing instability & "ghost sticking":** Two classic MPM bugs. **Cell-crossing noise** causes stress spikes when particles cross grid cell borders under linear kernels. **Ghost sticking** happens because two separate bodies sharing a grid cell are forced to share one grid velocity, making them artificially glue together.
- **Phase-field fracture (`CD-MPM`):** Represents cracks as a smooth damage scalar $c \in [0, 1]$ instead of cutting a mesh—damage weakens stiffness and splits objects cleanly.
- **IPC (Incremental Potential Contact):** A smooth log-barrier contact energy that guarantees objects never pass through each other.
- **3DGS (3D Gaussian Splatting):** Renders a scene as millions of translucent 3D ellipsoids instead of triangle meshes—a natural visual match for MPM particles.

---

## 1. Where Your Codebase Stands Today

### 1.1 Snapshot of Your Packages

Your repo is a Python `uv` workspace running on **NVIDIA Warp `1.18.0`** (CUDA) with **Rerun** for visualization.

| Feature | `src/mpm2d` | `src/mpm13` | `src/mlsmpm` | Modern 2026 Baseline |
|---|---|---|---|---|
| **Dimensions** | 2D | 3D | 3D | 3D |
| **Transfer** | PIC/FLIP | APIC or PIC/FLIP | MLS-MPM affine | Quadratic MLS-MPM, ASFLIP, CK-MPM, or MPM Lite |
| **Grid Kernel** | Cubic B-spline ($4^2$) | Cubic B-spline ($4^3$) | **Cubic B-spline ($4^3$)** | Quadratic B-spline ($3^3$) or compact dual-grid ($2\times 2^3$) |
| **Time Stepping** | Explicit or 1-step semi-implicit CR | Same | Same (MLS Hessian approx) | Nonlinear Newton/Multigrid, Mixed MPM, PB-MPM, or IMEX |
| **Snow Model** | Fixed Corotated + Stomakhin 2013 SVD clamp | Same | Same | Modified/Non-Associated Cam-Clay, $\mu(I)$, CD-MPM |
| **Collisions** | Static 2D polygons, Coulomb friction | Static 3D `wp.Mesh` + walls | Same (fused in G2P) | CPIC, two-way rigid coupling, IPC barriers, non-sticky contact |
| **Grid Memory** | Dense 2D + active node list | Dense 3D + active node list | Dense 3D + active node list | Sparse active blocks (tile hash / NanoVDB) or octree |
| **GPU Setup** | Full CUDA Graph + device-side CR | Same | Same | Fused G2P2G, sorted particles, sparse blocks |
| **Autodiff** | None | None | None | Reverse-mode autodiff (`wp.Tape` / `GeoWarp`) |

### 1.2 What Is Already Strong (Keep This!)

1. **You are already on NVIDIA Warp + CUDA.** In 2026, Warp is a top-tier research platform: NVIDIA's own SIGGRAPH 2026 MPM paper (*Mixed MPM*, shipping in NVIDIA Newton) and *GeoWarp* (2025) are written in Warp. You do **not** need to rewrite in C++/CUDA.
2. **Zero-host-sync CUDA Graphs + device-side CR.** Your entire substep—including the iterative implicit CR loop—already runs inside a single CUDA graph (`wp.ScopedCapture` + `wp.capture_if`). Most student codebases never reach this level of GPU engineering.
3. **Exact analytic Fixed-Corotated Hessian.** Your `k_solver_hessian_action` already computes exact polar rotation derivatives ($dR$) and cofactor derivatives. That math transfers directly to Newton-Krylov, multigrid, MPM Lite, and Implicit CK-MPM.

### 1.3 Bugs & Bottlenecks to Fix First

Fix these before building new research on top of `src/mlsmpm`:

1. **Critical Bug — Uninitialized particle memory (`snowball_fight_2.py:52`, `snowball_fight_3.py:57`, `mlsmpm/particles.py:85-115`):**
   - *Cause:* Those scripts call `particles.init(total_particles)` *before* `add_sampled_sphere(...)`. Because `_grow()` appends *after* `old_count`, the first `total_particles` slots stay full of random `wp.empty` memory. Also, `_grow()` allocates `affine_matrices` with `wp.empty` instead of `wp.zeros`.
   - *Effect:* Corrupts positions/velocities and likely explains the weird snowball separation in `TODO.md:16`.
   - *Fix:* Do not pre-call `particles.init()` before `add_sampled_*()`, and zero-initialize `affine_matrices` inside `_grow()`.
2. **Broken demo scripts & `pyproject.toml` typo:**
   - `diamond.py`, `snowball_drop.py`, and `wallthrow.py` under `src/mlsmpm/tests/mlsmpm/` still call the removed `particles.sample_sphere(...)`.
   - `src/mlsmpm/pyproject.toml:12` lists `"warp-sdk>=0.1.1"` instead of `warp-lang`, `rerun-sdk`, and `trimesh`.
3. **Huge Implicit Speedup Left on the Table (`mlsmpm/solver.py:164-179`, `771-775`):**
   - *Problem 1:* Your CR solver runs vector math over **all** `flat_size` grid nodes (e.g., 12.2M nodes on a $200\times 200\times 305$ grid), even when only ~1% of nodes have snow in them.
   - *Problem 2:* Inside every single CR iteration, `k_solver_hessian_action` recomputes `safe_svd3` and `cofactor`, even though $F_E^n$ does not change during the linear solve.
   - *Fix:* Precompute $(R, S, \operatorname{cof}(F_E), \mu, \lambda)$ once before CR, and run CR only over `active_count` nodes. Expect a **5×–20× implicit speedup**.
4. **Cubic vs. Quadratic B-splines (`mlsmpm/solver.py:375-410`):**
   - Switching `mlsmpm` from cubic ($4^3 = 64$ nodes/particle, $D^{-1}=3/\Delta x^2$) to standard quadratic B-splines ($3^3 = 27$ nodes/particle, $D^{-1}=4/\Delta x^2$) cuts atomic GPU writes by **2.37×**.
5. **Hidden GPU stall every substep (`mlsmpm/solver.py:350`):**
   - `self.t += float(self._dt.numpy()[0])` forces the GPU to stop and talk to the CPU on every substep. Accumulate `t` on the GPU and read it back only once per rendered frame.
6. **Kinematic-only CFL (`mlsmpm/solver.py:497-499`):**
   - Your adaptive $\Delta t$ checks speed $v_{\max}$ but ignores elastic wave speed $c = \sqrt{(\lambda+2\mu)/\rho}$, which spikes exponentially as snow compacts and hardens.
7. **Cleanup:** Remove unused `grid.forces`, `grid.is_active`, `self._first`, and `PICFLIP_ALPHA`. Move tunable constants out of `wp.constant` into a `@wp.struct` so parameter tweaks do not trigger kernel recompiles.

---

## 2. The MPM State of the Art (2018–2026)

MPM research splits into **five pillars**. You are currently at the **2018 MLS-MPM trunk** (with 2013 snow physics and 1-step semi-implicit CR). Below is the story of how each pillar evolved through December 2026.

### Pillar I: Kernels & Transfers (How Particles Talk to the Grid)

**The story (2018 → 2026):** After **MLS-MPM** (2018) made APIC fast, the field attacked three remaining headaches: artificial stickiness/viscosity (**ASFLIP**, 2021), uneven particle clumping (**PowerPIC**, 2022), and the trade-off between wide blurry B-splines vs. noisy linear kernels. In **2025–2026**, two breakthrough papers redesigned the core MPM loop itself: **CK-MPM** (2025) invented a smooth, tiny kernel using two staggered grids, and **MPM Lite** (SIGGRAPH 2026) removed particles from the implicit solve altogether.

| Year | Paper & Authors | Venue | What It Solves (Plain English) |
|---|---|---|---|
| 2017 | **PolyPIC** — Fu et al. | SIGGRAPH Asia | Stores richer polynomial velocity modes per particle to keep vortices and shear sharp without FLIP noise. |
| 2018 | **MLS-MPM & CPIC** — Hu et al. | SIGGRAPH | Fuses stress forces into APIC (~2× faster); adds **CPIC** tagged grids to slice materials cleanly and couple thin rigid walls. |
| 2021 | **ASFLIP** — Fei et al. | SIGGRAPH | Modifies advection inside G2P2G to drastically cut artificial stickiness and damping when snow/debris breaks apart. |
| 2022 | **PowerPIC** — Qu et al. | SIGGRAPH | Uses optimal-transport weights instead of fixed B-splines so particles stay evenly spaced and preserve volume without reseeding. |
| 2022 | **A-ULMPM** — Su et al. | Eurographics | Resets each body's reference shape only when distortion gets extreme, stopping fake "numerical tearing" under huge stretch. |
| 2023 | **Power Plastics** — Qu et al. | SIGGRAPH Asia | Extends PowerPIC to foams, bubbles, and pastes using a fast XPBD-like grid velocity solver. |
| 2025 | **CK-MPM** — Liu, Wang, Li | SIGGRAPH | **$C^2$-smooth compact kernel on two staggered grids.** Stops cell-crossing stress noise like B-splines, but with much smaller stencil, less blur, and tighter contact. |
| 2026 | **MPM Lite** — Feng et al. | SIGGRAPH | **Implicit solves without particles.** Resamples stress onto fixed voxel centers so solver cost no longer depends on particle count (**up to 15.9× faster implicit**). |

### Pillar II: Time Integration, Implicit Solvers & GPU Scale

**The story (2018 → 2026):** Explicit MPM is fast per step but needs tiny timesteps on stiff materials. From 2018 to 2023, researchers scaled explicit MPM to billions of particles on GPUs (**Gao 2018**, **Taichi 2019**, **Claymore 2020**, **Qiu 2023**) and built multigrid implicit solvers (**HOT 2020**). From **2024 to 2026**, three major paths matured: real-time position-based MPM (**PB-MPM**, **XPBI**), Warp autodiff implicit solvers (**GeoWarp 2025**), and compact-stencil GPU implicit solvers (**Implicit CK-MPM 2026**, **Mixed MPM 2026** in NVIDIA Newton).

| Year | Paper & Authors | Venue | What It Solves (Plain English) |
|---|---|---|---|
| 2017 | **Adaptive GIMP (SPGrid)** — Gao et al. | SIGGRAPH Asia | Uses finer grid cells near details and coarser cells elsewhere via sparse SPGrid. |
| 2018 | **Regional Time Stepping (RTS)** — Fang et al. | SCA | Lets fast/stiff regions take small substeps while slow regions take large steps. |
| 2018 | **GPU MPM Optimization** — Gao et al. | SIGGRAPH Asia | Core GPU tricks: sort particles spatially, scatter in shared memory, store only active grid blocks. |
| 2019 | **Taichi** — Hu et al. | SIGGRAPH Asia | Programming language separating sparse grid layout from physics kernels. |
| 2020 | **HOT** — Wang et al. | SIGGRAPH | Optimization-based implicit MPM accelerated by a multigrid preconditioner (up to 10× faster at CFL steps). |
| 2020 | **Multi-GPU G2P2G (Claymore)** — Wang et al. | SIGGRAPH | Fuses G2P + P2G into one kernel with AoSoA memory layout for near-linear multi-GPU scaling. |
| 2023 | **Gigascale MPM** — Qiu et al. | SIGGRAPH | Distributed multi-node sparse MPM scaling past 1 billion particles. |
| 2024 | **PB-MPM** — Chris Lewin (EA SEED) | SIGGRAPH Talks | XPBD-style compliant constraints on MPM—never explodes, built for real-time games and WebGPU. |
| 2024 | **XPBI** — Yu et al. | SIGGRAPH Asia | Position-based continuum inelasticity with smoothing kernels for real-time sand, snow, and mud. |
| 2025 | **GeoWarp** — Zhao, Li, Jiang, Choo | arXiv:2507.09435 | **NVIDIA Warp** implicit MPM that uses autodiff to build exact tangent Jacobians automatically—no hand-derived Hessians. |
| 2026 | **Implicit CK-MPM** — Fu, Jiang, Li | arXiv:2604.18917 | Implicit solid-mechanics solver on CK-MPM's dual grid (sparser Hessian than B-splines + sharper contact pressure). |
| 2026 | **Mixed MPM** — Gilles Daviet (NVIDIA) | SIGGRAPH | Solves velocity and stress together on compact elements for stiff/incompressible elastoplasticity at CFL steps; ships in **NVIDIA Newton (Warp)**. |
| 2026 | **Implicit Octree MPM** — Bird et al. | CMAME | First robust *implicit* adaptive octree MPM using ghost stabilization for hanging nodes (up to 5.5× speedup). |

### Pillar III: Materials, Snow, Fracture, Heat & Thin Structures

**The story (2018 → 2026):** In snow and granular physics, the field moved completely past Stomakhin 2013's ad-hoc SVD clamp to real continuum geomechanics: **Cam-Clay** (**Gaume 2018**) and **Critical State $\mu(I)$** (**Blatny & Gaume 2024/2025**). For fracture, **phase-field damage** (**CD-MPM 2019**, **AnisoMPM 2020**) became the standard, recently extending to crisp crack surfaces (**Fan 2022/2025**). Multi-physics expanded into baking, surface tension, combustion (**Kala 2024**), and meshless thin shells (**Gao & Hyde 2026**).

| Year | Paper & Authors | Venue | What It Solves (Plain English) |
|---|---|---|---|
| 2016 | **Drucker-Prager Sand** — Klár et al. | SIGGRAPH | Classic continuum sand model using a friction cone yield surface. |
| 2017 | **Sand-Water Mixtures** — Tampubolon et al. | SIGGRAPH | Two-grid porous sand + water with drag and wet cohesion. |
| 2017–18 | **Cloth/Hair & Thin Shells** — Jiang et al. / Guo et al. | SIGGRAPH | Uses anisotropic MPM plasticity to handle cloth, hair, and shell self-collision and friction automatically. |
| 2018 | **Snow Anticracks** — Gaume et al. | Nature Comms | Replaces Stomakhin 2013 with **Cohesive Modified Cam-Clay (MCC)**—accurately reproduces real snow collapse and slab avalanches. |
| 2019 | **CD-MPM** — Wolper et al. | SIGGRAPH | Combines phase-field fracture with **Non-Associated Cam-Clay (NACC)** for crisp brittle and ductile fracture with debris. |
| 2019 | **Silly Rubber** & **Baking MPM** — Fang et al. / Ding et al. | SIGGRAPH / SA | Large-strain viscoelasticity (Silly Putty) and three-phase thermomechanical baking (dough + water + gas + crust cracking). |
| 2020 | **AnisoMPM** — Wolper et al. | SIGGRAPH | Directional elasticity and directional cracking for layered/fibrous solids (wood, layered snow, biological tissue). |
| 2021 | **Surface Energies** & **2nd-Order Viscoelastic** — Chen et al. / Su et al. | SIGGRAPH | Implicit MPM surface tension (contact angles, Marangoni flow) and accurate 2nd-order melting viscoelastic fluids. |
| 2022 | **Brittle Fracture MPM** — Fan, Chitalu, Komura | ACM TOG | Extracts razor-sharp fractured meshes from MPM damage fields using Voronoi medial surfaces. |
| 2023 | **Realtime GPU Hybrid Hair** — Huang et al. | SCA | Couples GPU elastic rods with GPU MPM for volume-preserving hair friction at 260 FPS. |
| 2024–25 | **Critical State $\mu(I)$ & Matter v1** — Blatny, Gray, Gaume | JFM / GMD | Unifies solid Cam-Clay snow with fluid-like $\mu(I)$ granular flow in an open-source snow/avalanche MPM solver. |
| 2024 | **Thermomechanical Combustion** — Kala et al. | arXiv:2408.07276 | Couples buoyant fire/smoke with burning, charring, and crumbling elastoplastic MPM solids. |
| 2025 | **Numerical Homogenization of Sand** — Chen, Ly, Wojtan | SIGGRAPH Asia | Learns macro MPM sand behavior directly from tiny grain-level rigid-body simulations. |
| 2025 | **Hybrid Thin-Shell Fracture** — Fan, Chitalu, Komura | CGF | Adds phase-field tearing with velocity discontinuities to hybrid MPM thin shells. |
| 2026 | **Reissner–Mindlin Shell MPM** — Gao, Hyde | JCP | Pure meshless MPM shells where grid cell size no longer has to match tiny shell thickness. |

### Pillar IV: Contact, Coupling & Multi-Phase Interfaces

**The story (2018 → 2026):** Standard MPM struggles whenever two distinct things touch: they stick together on the shared grid, pass through thin walls, or lock up at mismatched timesteps. Researchers solved this from four angles: interface quadrature for fluid-solid slip (**IQ-MPM 2020**, **DIQ-MPM 2026**), IPC barrier coupling with FEM (**BFEMP 2022**, **Dynamic Duo 2024**), rigorous rigid-body contact (**Zong 2024**, **Yu 2025**, **ADMM-NCP 2026**), and multi-phase fluid-granular coupling (**Buoyancy Separation 2026**, **LBM-MPM 2026**).

| Year | Paper & Authors | Venue | What It Solves (Plain English) |
|---|---|---|---|
| 2018–19 | **Wet Hair & Fabric** — Fei et al. | SIGGRAPH / SA | Multi-scale porous MPM for liquid absorption, dripping, and clumping in hair and woven cloth. |
| 2019 | **Hybrid Frictional Contact** — Han et al. | SCA | Keeps FEM meshes for solid elasticity but delegates self-contact and granular coupling to the MPM grid. |
| 2020 | **IQ-MPM** — Fang et al. | SIGGRAPH | Eliminates fake solid-fluid sticking via boundary-particle interface quadrature. |
| 2022 | **BFEMP** — Li, Fang, Li, Jiang | CMAME | Couples MPM particles and FEM meshes using IPC barrier contact so they strictly never interpenetrate. |
| 2023 | **Contact Proxy Splitting** — Xie et al. | SIGGRAPH | Non-sticky, penetration-free two-way coupling between deformable solids and fluids via IPC proxies. |
| 2023–25 | **Ghost Stabilization & AgMPM** — Coombs, Bird, Pretti | IJNME / CMAME | Fixes numerical instability in barely-filled boundary grid cells without needing body-fitted meshes. |
| 2024 | **A Dynamic Duo** — Li et al. | SIGGRAPH | Couples slow-timestep implicit IPC-FEM (cloth/shells) with fast-timestep explicit GPU MPM (snow/sand/water) asynchronously. |
| 2024–25 | **Convex Rigid-MPM & GPU Async** — Zong et al. / Yu et al. | IROS | Globally convergent convex frictional contact between articulated robots/rigids and MPM (~500× GPU speedup in 2025). |
| 2025 | **Granule-in-Cell** — Tang et al. | arXiv / SA | Couples discrete DEM sand grains with PIC fluid for crisp grain boundaries and exact mass conservation. |
| 2026 | **DIQ-MPM** — Zhang et al. | IEEE TVCG | Dual interface quadrature + Total Lagrangian MPM stops fake tearing during huge fluid-solid deformations. |
| 2026 | **ADMM-NCP Contact for MPM** — Ménager, Carpentier | arXiv:2602.02038 | Detects sub-cell particle contacts and solves exact Coulomb friction via ADMM reusing the implicit MPM solver. |
| 2026 | **Buoyancy Phase Separation** — Ayazi, Schroeder, Shinar | SIGGRAPH | Uses separate velocity grids per fluid phase + shared pressure so oil/water-like phases separate instead of sticking. |
| 2026 | **LBM-MPM Air-Water-Sand** — Xiao et al. | SIGGRAPH | Couples Lattice Boltzmann air-water fluids with MPM granular sand with strict fluid volume conservation. |

### Pillar V: Differentiable MPM, AI/Neural Surrogates & 3D Gaussian Splatting

**The story (2020 → 2026):** Differentiable MPM (**DiffTaichi 2020**) unlocked inverse problems—recovering unknown stiffness or friction from video (**PAC-NeRF 2023**, **NCLaw 2023**). In **2024**, **PhysGaussian** connected MPM directly to **3D Gaussian Splatting**, sparking an explosion of 2025–2026 work on implicit 3DGS physics (**i-PhysGaussian**), fracturing 3DGS (**Fracture-GS**, **GaussianFluent**), and multi-object video-to-physics (**MOSIV**, **EMPM**). Meanwhile, neural reduced-order models (**NSF 2023**) and grid emulators (**NeuralMPM 2025**) aim for massive speedups.

| Year | Paper & Authors | Venue | What It Solves (Plain English) |
|---|---|---|---|
| 2019–20 | **ChainQueen** / **DiffTaichi** — Hu et al. | ICRA / ICLR | Differentiable GPU MLS-MPM so gradients can flow backward through physics for control and parameter fitting. |
| 2023 | **PAC-NeRF** — Li et al. | ICLR | Recovers both 3D shape and physical material properties from multi-view video using NeRF + MPM. |
| 2023 | **NCLaw** — Ma et al. | ICML | Learns physics-valid Neural Constitutive Laws inside differentiable Warp MPM from a single motion clip. |
| 2023 | **Neural Stress Fields (NSF)** — Zong et al. | SIGGRAPH Asia | Compresses MPM stress/deformation into a tiny neural latent space for up to 10× faster elastoplasticity and fracture. |
| 2023 | **Learned PCG Preconditioners** — Li et al. | ICML | Uses a small GNN to precondition linear PDE solves and slash Krylov iteration counts. |
| 2023–24 | **SplashSurf** / **Gaussian Surfels** — Löschner / Dai | VMV / SIGGRAPH | Crisp, non-blobby surface reconstruction from particles and flattened 2D Gaussian surfels. |
| 2024 | **PhysGaussian** — Xie et al. | CVPR | Moves and stretches 3D Gaussians directly with MPM deformation gradients so rendering and simulation share one representation. |
| 2024 | **NeuMA / GIC / PhysDreamer** — Cao / Cai / Zhang | NeurIPS / ECCV | Learns residual material corrections or distills video diffusion priors into 3DGS-MPM scenes. |
| 2025 | **NeuralMPM** — Rochman Sharabi et al. | TMLR | Replaces MPM grid updates with a U-Net emulator (5–10× faster than GNN particle simulators). |
| 2025 | **AS-DiffMPM** / **OmniPhysGS** — Vasile / Lin | NeurIPS / ICLR | Differentiable 3DGS-MPM with complex non-planar colliders, and multi-material ensembles on 3D Gaussians. |
| 2026 | **Fracture-GS** & **GaussianFluent** — Wang / Huang | ICLR / CVPR | Brings brittle fracture, interior texture synthesis, and mixed solid-fluid dynamics to 3DGS-MPM. |
| 2026 | **i-PhysGaussian** — Cao et al. | arXiv:2602.17117 | Swaps explicit MPM in PhysGaussian for implicit Newton-GMRES so stiff 3DGS objects stay stable at large steps. |
| 2026 | **MOSIV** / **EMPM** — Liu et al. / Chen et al. | ICLR / RA-L | Identifies multi-object material parameters from video (MOSIV) and live RGB-D robot cameras (EMPM). |

---

## 3. What Frontier Papers Explicitly Leave Open (Future Work)

Every gap below comes **directly from the Limitations / Future Work sections** of the cited papers. When you solve one of these, reviewers already agree the problem is real.

### 3.1 Core Solvers & Grids

| Paper | What Is Still Broken or Missing | What the Authors Ask For Next |
|---|---|---|
| **MPM Lite** (SIGGRAPH 2026) | Stress-to-stretch math **only works for isotropic materials** (throws away rotation); single cell-center quadrature struggles on thin bending; single velocity per cell. | **Anisotropic / complex inelastic stress-to-stretch inversion**; better bending stabilization; **adaptive/octree meshes**; multi-velocity mixtures. |
| **Mixed MPM** (SIGGRAPH 2026) | Compact trilinear elements produce noisy local stresses and are not strictly inf-sup stable (can trigger plasticity early). | Higher-order or stabilized mixed elements that stay fast on GPUs. |
| **CK-MPM** (2025) & **Implicit CK-MPM** (2026) | Dual-grid bookkeeping adds complexity; implicit GPU solver is not yet tuned with preconditioners; **no fracture or sharp boundary treatment yet**. | **GPU matrix-free multigrid** for dual-grid solves; **fracture, contact, and sharp non-conforming boundaries** on the dual grid. |
| **PB-MPM** (SIGGRAPH 2024 Talks) | Parallel Jacobi iterations converge slowly, making stiff materials look spongy unless many iterations run. | **Multigrid or colored Gauss-Seidel** constraint solves for stiff real-time PB-MPM. |
| **GeoWarp** (2025) | Autodiff struggles with sharp non-smooth plasticity corners; dense grids overflow GPU RAM at high resolution. | Smooth differentiable yield rules; sparse or out-of-core GPU memory management. |

### 3.2 Snow, Fracture & Materials

| Paper | What Is Still Broken or Missing | What the Authors Ask For Next |
|---|---|---|
| **Critical State $\mu(I)$ & Matter v1** (Blatny & Gaume, 2024–2025) | **Dry snow only** (no pore water, melting, or slush); uses pressure-based hardening $\phi(p)$ instead of rate-based $\phi(I)$ at high speeds; local rheology only. | **Wet snow / slushflow hydromechanical coupling**; unified $\phi(p)$–$\phi(I)$ hardening; GPU sparse scaling. |
| **AnisoMPM** (SIGGRAPH 2020) | Has anisotropic elasticity and anisotropic cracking, but **no anisotropic plasticity**; fiber directions blur under large shear. | **Anisotropic elastoplasticity + damage** (layered snow, crushing wood, fibrous tissue). |
| **Thin-Shell Fracture** (2025) & **RM Shells** (2026) | Fine resolution needed around crack tips; meshless Reissner–Mindlin shells lack clean **curved non-conforming boundary conditions** and tearing. | Adaptive crack-tip refinement; elastoplasticity and fracture in meshless RM shells. |
| **Combustion MPM** (Kala et al., 2024) | No melting-while-burning (wax/plastics); cannot resolve **very thin burning sheets** like paper or cloth. | **Burning/melting thin shells**; coupled pyrolysis + liquid melting + char/ash appearance. |

### 3.3 Contact, Coupling & Multi-Phase

| Paper | What Is Still Broken or Missing | What the Authors Ask For Next |
|---|---|---|
| **A Dynamic Duo** (SIGGRAPH 2024) | IMEX friction clamping **underestimates MPM friction**; slight momentum drift; **tiny penetrations** remain between FEM and MPM. | **Alternating FEM–MPM sweeps** inside one step + explicit momentum-loss correction impulses. |
| **BFEMP** (CMAME 2022) | Treats MPM particles as **0D points** in contact barriers, so finite particle volumes slightly overlap meshes. | **Deformation-aware ($F_p$) finite-volume barrier distances**; monolithic friction. |
| **GPU Async Convex Rigid-MPM** (IROS 2025) | Weak async coupling caps max timestep on violent impacts; **no Continuous Collision Detection (CCD)**. | Principled **CCD** for fast rigid-MPM impacts and self-collision. |
| **LBM-MPM** (SIGGRAPH 2026) | Huge memory footprint (simulates all air cells); **tiny MPM sand timestep bottlenecks** the whole fluid solver. | **Multi-rate / sub-stepped MPM inside LBM** (or implicit MPM); drop explicit air for sharp free-surface + bubbles. |
| **Buoyancy Phase Separation** (SIGGRAPH 2026) | Separate grid per phase multiplies VRAM and compute; no surface tension or chemical mixing. | GPU optimization of multi-grids; coupling with surface tension / free-energy mixing. |
| **DIQ-MPM** (IEEE TVCG 2026) | Total Lagrangian setup stops fake tearing, but also blocks **real physical fracture**; uniform grid only. | Intentional fracture with surface remapping; adaptive octree grids. |

### 3.4 Rendering, 3DGS & Neural MPM

| Paper | What Is Still Broken or Missing | What the Authors Ask For Next |
|---|---|---|
| **PhysGaussian** (2024) & **Fracture-GS** (2026) | **No dynamic shadows or relighting** as objects deform; Gaussian splitting flickers or stretches into "spaghetti" under big plastic flow; exposed crack interiors lack texture. | **Physically driven, temporally smooth Gaussian split/merge**; **dynamic shadow & relighting coupling**; automated parameters. |
| **i-PhysGaussian** (2026) | Implicit Newton-GMRES step is too slow for large scenes and long rollouts. | **Stronger or learned preconditioners**, warm-starting across frames, adaptive early stopping. |
| **Neural Stress Fields** (2023) | Predicts stress from current position $x_t$ only—**breaks on path-dependent plasticity**; sample particles picked randomly. | **History-aware latent variables** for cyclic plasticity; error-driven sample selection. |
| **NeuralMPM** (2025) | Mostly **2D**; fixed dense grid breaks when particles leave or spread thinly. | **3D extension**; hybrid numerical MPM + learned sub-grid residual correction. |
| **AS-DiffMPM** (2025) & **MOSIV** (2026) | Explicit $\Delta t$ limits stiffness; noisy gradients through contact and plasticity; fixed material templates. | Implicit differentiable MPM; learned constitutive laws paired with multi-object 3DGS. |

---

## 4. Visual Map: From Your Repo to a Paper

```mermaid
flowchart TD
    START["Your Current Repo: src/mlsmpm (Warp 1.18, Cubic MLS-MPM, 2013 Snow, Dense CR)"]
    P0["Phase 0: Clean 2026 Baseline (2-4 wks) - Fix bugs, Quadratic 3x3x3, Active-Node CR, ASFLIP"]

    START --> P0

    P0 --> T1["Track 1: CK-CD-MPM + Dual-Grid Boundaries (Numerics + Fracture)"]
    P0 --> T2["Track 2: Wet Snow, Sintering & Slushflow (Snow Multiphysics)"]
    P0 --> T3["Track 3: Anisotropic MPM Lite (SIGGRAPH 2026 Follow-Up)"]
    P0 --> T4["Track 4: GPU Multigrid / Learned Preconditioner (Implicit Speedup)"]
    P0 --> T5["Track 5: Plasticity 3DGS Splitting + Grid Shadows (3DGS Rendering)"]
    P0 --> T6["Track 6: Ellipsoid IPC or GPU ADMM-NCP Contact (Non-Sticky Contact)"]

    T1 --> V1["Target: SCA / Eurographics / PG"]
    T2 --> V2["Target: SCA / Eurographics / PG / SA"]
    T3 --> V3["Target: SIGGRAPH / SA / Eurographics"]
    T4 --> V4["Target: SCA / Eurographics / I3D"]
    T5 --> V5["Target: Eurographics / PG / SCA"]
    T6 --> V6["Target: SCA / Eurographics / IROS"]
```

---

## 5. Phase 0: Shared Upgrade Before Any Track (2–4 Weeks)

Do these four steps first inside `src/mlsmpm`. Every single track reuses them, and they turn your prototype into a fast, trustworthy research engine:

1. **Fix bugs & add sanity tests (2–3 days):**
   - Fix the `particles.init()` + `_grow()` garbage bug in `snowball_fight_{2,3}.py` and zero-init `affine_matrices` in `mlsmpm/particles.py:115`.
   - Fix `src/mlsmpm/pyproject.toml` (`warp-lang`, `rerun-sdk`, `trimesh`) and delete dead `grid.forces` / `grid.is_active` arrays.
   - Keep `t` on the GPU (no per-substep `.numpy()[0]` sync) and put sim settings in a `@wp.struct SimParams`.
   - Add 3 quick `pytest` checks: elastic bounce energy, spinning block angular momentum, and grid-refinement convergence.
2. **Switch to Quadratic B-splines + Fast Active-Node CR (3–5 days):**
   - Swap $4^3$ cubic weights for $3^3$ quadratic weights ($D^{-1} = 4/\Delta x^2$) → **~2.3× faster P2G/G2P**.
   - Precompute `(R, S, cof_F, mu, lam)` once before CR, and run CR only on `active_count` nodes → **~5×–20× faster implicit solves**.
   - Add the acoustic wave-speed CFL check ($c = \sqrt{(\lambda+2\mu)/\rho}$).
3. **Add ASFLIP & Pluggable Material Laws (3–5 days):**
   - *Read:* **Fei et al. (SIGGRAPH 2021)** *ASFLIP* (Sections 3–4).
   - *Code:* Add an ASFLIP transfer switch so colliding snowballs and fragments separate cleanly instead of sticking. Split constitutive models into clean `@wp.func` modules (Snow, Sand, Neo-Hookean, Cam-Clay).
4. **Add a Sparse Active-Block Grid *(optional for Tracks 1/2/5, required for Track 4; 5–7 days)*:**
   - *Read:* **Gao et al. (SIGGRAPH Asia 2018)** *GPU Optimization of MPM* (Sections 3–5).
   - *Code:* Replace dense `wp.array3d` with a spatial hash of active $4^3$ or $8^3$ node tiles (or Warp's sparse volume primitives) so $256^3$–$512^3$ scenes fit easily in VRAM.

---

## 6. Six Publishable Paper Tracks (Step-by-Step)

### Side-by-Side Comparison

| Rank | Track | Easiest to Land? | Fits Your Warp Code? | Venue Ceiling | Main Risk | Est. Time (Total) |
|---|---|---|---|---|---|---|
| **1** | **CK-CD-MPM + Dual-Grid Boundaries** | ★★★★★ | ★★★★★ | High (SCA / EG / PG) | Dual-grid bookkeeping | **14–18 weeks** |
| **2** | **Wet Snow, Sintering & Slushflow** | ★★★★☆ | ★★★★★ | High (SCA / EG / PG / SA) | Tuning physical curves | **16–20 weeks** |
| **3** | **Anisotropic `MPM Lite`** | ★★★☆☆ | ★★★★☆ | **Very High** (SIGGRAPH / SA / EG) | Stress-inversion math | **18–22 weeks** |
| **4** | **GPU Multigrid / Learned Preconditioner** | ★★★★☆ | ★★★★★ | High (SCA / EG / I3D) | Must beat baselines on wall-clock | **16–20 weeks** |
| **5** | **Plasticity 3DGS Splitting + Grid Shadows** | ★★★★☆ | ★★★☆☆ | Med-High (EG / PG / SCA) | 3DGS shader/render work | **14–18 weeks** |
| **6** | **Ellipsoid IPC or GPU ADMM-NCP Contact** | ★★★☆☆ | ★★★★☆ | High (SCA / EG / IROS) | Contact corner cases | **18–22 weeks** |

---

### Track 1 *(Recommended #1 — Best Low-Hanging / High-Impact Path)*
### Compact-Kernel Fracture (`CK-CD-MPM`) + Sharp Dual-Grid Boundaries

#### The Idea (Plain English)
Standard phase-field fracture (`CD-MPM`) uses wide quadratic B-splines, which blur cracks and make broken chunks stick together across a 2-cell gap. Linear kernels are sharper, but cell-crossing noise triggers fake cracks. **CK-MPM** (SIGGRAPH 2025) introduced a tiny, smooth kernel on two offset grids—giving you smoothness *and* sharpness at once. Your paper brings **phase-field fracture** and **sharp thin-wall/cutting boundaries (CPIC)** onto CK-MPM's dual grid, in both explicit and implicit GPU Warp modes.

#### Why Reviewers Care
- *CK-MPM* (2025) and *Implicit CK-MPM* (2026) explicitly list **fracture, heavy plasticity, and non-conforming sharp boundaries on the dual grid** as unsolved future work.

#### What to Read (~2 weeks)
1. **Hu et al. (SIGGRAPH 2018)** — *MLS-MPM & CPIC*: read Section 5 to refresh how CPIC tags grid nodes on each side of a thin blade or wall.
2. **Wolper et al. (SIGGRAPH 2019)** — *CD-MPM*: learn the phase-field damage equation (one extra scalar PDE per step) and the Non-Associated Cam-Clay (NACC) return map.
3. **Wolper et al. (SIGGRAPH 2020)** — *AnisoMPM*: optional—how to make cracks follow grain/layer direction (great for layered snow or wood).
4. **Liu, Wang, Li (SIGGRAPH 2025)** — *CK-MPM*: learn the exact $C^2$ compact kernel formula and how particles talk to the two offset grids ($\mathcal{G}_0$ and $\mathcal{G}_1$).
5. **Fu, Jiang, Li (2026)** — *Implicit CK-MPM*: see how the implicit Hessian maps onto the dual grid and which benchmarks prove sharper contact.

#### What to Build in Warp (~8–9 weeks)
1. Implement CK-MPM's two staggered grids in `src/mlsmpm` (explicit + implicit CR using your existing analytic Hessian). Verify it matches quadratic MLS-MPM on cantilever bending with smaller contact gaps.
2. Add `CD-MPM`: NACC plasticity + the scalar damage solve (run a second `wp.optim.linear.cg` pass inside your CUDA graph).
3. **Build the core innovation:**
   - Formulate the phase-field damage gradient cleanly across both staggered grids ($\mathcal{G}_0, \mathcal{G}_1$).
   - Extend **CPIC / SDF boundary tagging** consistently to both grids so thin blades and separating snow chunks never bridge across the offset grid.
4. Run 4–5 strong 3D demos: snowball sliced on a sharp diamond/blade, layered snow slab collapse, notched brittle beam fracture, and high-speed shattering impact.

#### How You Prove It Works
- Zero fake crack nucleation at cell boundaries (vs. linear MPM).
- Narrower crack width and smaller separation gap between broken pieces (vs. quadratic/cubic B-spline CD-MPM).
- Faster implicit CR solves on GPU (CK-MPM has 91 nonzero blocks/row vs. 125 for quadratic B-splines).

#### Main Risk & Safety Net
Managing index offsets cleanly across two staggered grids can cause subtle off-by-one bugs. *Safety net:* validate dual-grid transfers in 2D (`src/mpm2d`) first on a single rigid-body translation and cantilever beam before moving to 3D fracture.

**Time & Target Venues:** **14–18 weeks total** · **SCA / Eurographics / Pacific Graphics / CEIG**.

---

### Track 2 *(Recommended #2 — Best Fit If You Love Snow Physics)*
### Wet Snow, Thermal Sintering & Slushflow MPM

#### The Idea (Plain English)
Real snow changes behavior dramatically with water and pressure: dry powder flows loosely, slightly damp snow (~3–8% liquid water) sticks tightly into snowballs via water bridges, pressed or refreezing snow **sinters** (ice bonds regrow and harden over time), and soaked snow (>15% water) collapses into slippery slush. Graphics snow (*Stomakhin 2013*) fakes this with hand-tuned clamp numbers, while modern glaciology MPM (*Blatny & Gaume 2024/2025*) handles only dry snow. Your paper builds **one unified wet-snow MPM model** that captures the entire dry → snowball → sintered crust → slushflow lifecycle.

#### Why Reviewers Care
- *Blatny, Gray & Gaume* (JFM 2024) and *Matter v1* (GMD 2025) explicitly state their solver is **dry-only** and name **wet snow / slushflow hydromechanical coupling** as key future work.

#### What to Read (~3 weeks)
1. **Stomakhin et al. (SIGGRAPH 2014)** — *Augmented MPM*: how heat and latent heat of melting move on the MPM grid.
2. **Tampubolon et al. (SIGGRAPH 2017)** — *Sand-Water Mixtures*: how pore water drag and wet cohesion work in MPM.
3. **Gaume et al. (Nature Comms 2018)** — *Dynamic Anticrack Propagation in Snow*: replaces Stomakhin 2013 with Cohesive Modified Cam-Clay.
4. **Ding et al. (SIGGRAPH Asia 2019)** — *Baking MPM*: clean recipe for moisture diffusion coupled to temperature and plasticity.
5. **Blatny, Gray, Gaume (JFM 2024)** — *Critical State $\mu(I)$-Rheology*: bridges solid Cam-Clay snow with fluid-like inertial flow.
6. **Blatny & Gaume (GMD 2025)** — *Matter v1*: exact snow equations and benchmark setups.

#### What to Build in Warp (~9–10 weeks)
1. Upgrade `src/mlsmpm` from Stomakhin 2013 SVD clamp to **Cohesive Modified Cam-Clay + $\mu(I)$** (validate on snowball impact and slab collapse).
2. Add three scalar fields per particle: **temperature ($T_p$)**, **liquid water fraction ($\theta_{w,p}$)**, and **sintering bond strength ($b_p$)**, with grid-based heat conduction and water diffusion.
3. **Build the core innovation:**
   - A bell-shaped **capillary cohesion curve** $c(\theta_w)$ that peaks at damp snowball wetness and drops near zero in saturated slush.
   - A **sintering rate law** where bonds grow under sustained pressure/refreezing and break under rapid shear.
   - Smooth transition from cohesive solid yield into lubricated slushflow viscosity.
4. Render side-by-side showcases: dry powder vs. packable wet snowball vs. slushy avalanche vs. warm object melting and refreezing a hard snow track.

#### How You Prove It Works
- Angle-of-repose and snowball strength vs. water content matching published glaciology curves.
- Side-by-side ablations against Stomakhin 2013 and Tampubolon 2017.
- Mass, thermal energy, and water-fraction conservation checks.

#### Main Risk & Safety Net
Coupling temperature, water, and sintering adds extra parameters to tune. *Safety net:* lock dry snow parameters directly to *Blatny & Gaume (2025)* and tie wet cohesion directly to measured snow-glaciology liquid-water-content curves so parameters are physically grounded, not guessed.

**Time & Target Venues:** **16–20 weeks total** · **SCA / Eurographics / Pacific Graphics / SIGGRAPH Asia**.

---

### Track 3 *(Highest Venue Ceiling — Cutting-Edge 2026 Follow-Up)*
### Anisotropic `MPM Lite` (Fast Particle-Free Implicit Solves for Directional Materials)

#### The Idea (Plain English)
**MPM Lite** (SIGGRAPH 2026) made implicit MPM up to **15.9× faster** by moving all implicit math off the particles and onto fixed voxel centers—so having 8 or 64 particles per cell no longer slows down the linear solve. The catch: to reconstruct deformation from cell stress, MPM Lite throws away rotation and **only works for isotropic materials** (same strength in all directions). Your paper extends MPM Lite to **anisotropic materials** (fibers, muscles, wood, layered snow) by transferring fiber direction tensors onto cells and solving a fast directional stress-to-stretch inversion.

#### Why Reviewers Care
- Fixing **isotropic-only stretch reconstruction** is the **#1 limitation explicitly stated** by the *MPM Lite* authors at SIGGRAPH 2026. A clean solution right after SIGGRAPH 2026 has top-tier venue appeal.

#### What to Read (~2–3 weeks)
1. **Gast et al. (SIGGRAPH 2015)** — *Optimization Integrator*: how implicit MPM is written as minimizing one incremental potential energy.
2. **Wolper et al. (SIGGRAPH 2020)** — *AnisoMPM*: how fiber directions ($\mathbf{A} = \mathbf{a}\otimes\mathbf{a}$) and QR decomposition express anisotropic elasticity safely.
3. **Feng et al. (SIGGRAPH 2026)** — *MPM Lite*: study every detail of stress resampling, stretch reconstruction, and hourglass filtering.
4. **Daviet (SIGGRAPH 2026)** — *Mixed MPM*: optional reference on how NVIDIA organizes compact voxel-level implicit MPM in Warp.

#### What to Build in Warp (~10–12 weeks)
1. Re-implement isotropic **MPM Lite** in Warp using your existing CUDA-graph + CR/Newton setup. Verify that implicit solve time stays flat as you raise particles-per-cell from 4 to 64.
2. **Build the core innovation:**
   - Resample both Kirchhoff stress $\tau_c$ and a volume-weighted fiber orientation tensor $\mathbf{A}_c = \sum_p w_{cp} V_p \mathbf{a}_p \mathbf{a}_p^T$ onto each voxel cell.
   - Derive a fast closed-form or 2-iteration damped Newton solver that recovers directional stretch from $(\tau_c, \mathbf{A}_c)$ for transversely isotropic materials.
   - Add optional 2-point quadrature or bending stabilization for thin anisotropic strips (solving MPM Lite's second stated limitation too).
3. Benchmark accuracy and speedup against full particle-quadrature *AnisoMPM* on stretching, twisting, bending, and layered-snow impacts.

#### How You Prove It Works
- Matches full particle-based *AnisoMPM* trajectories on fiber stretch, twist, and directional impact.
- Delivers **~10× implicit speedup** at high particle counts (matching MPM Lite's scaling curve).

#### Main Risk & Safety Net
Inverting nonlinear anisotropic stress back to stretch can get unstable under extreme crushing ($J \to 0$). *Safety net:* start with **Fixed-Corotated + quadratic fiber tension** (strictly convex and cleanly invertible along the fiber axis) before extending to general Holzapfel–Gasser–Ogden models.

**Time & Target Venues:** **18–22 weeks total** · **SIGGRAPH / SIGGRAPH Asia / Eurographics**.

---

### Track 4 *(Best Fit If You Enjoy Linear Algebra & GPU Performance)*
### GPU Matrix-Free Multigrid or Learned Preconditioner for Implicit MPM

#### The Idea (Plain English)
Your simulator already has a GPU implicit CR solver, but unpreconditioned Krylov solvers slow down badly on stiff materials or high-resolution grids because low-frequency motion takes hundreds of iterations to propagate. Meanwhile, two brand-new 2026 implicit methods—**Implicit CK-MPM** (dual-grid) and **i-PhysGaussian** (implicit 3DGS-MPM)—both stall on this exact linear-solve bottleneck. Your paper builds a **sparse GPU preconditioner in Warp** (either pure matrix-free geometric multigrid, or a tiny learned sparse 3D U-Net via PyTorch–Warp zero-copy interop) that slashes implicit solve time by **5×–15×**.

#### Why Reviewers Care
- *Implicit CK-MPM* (2026) explicitly asks for **GPU implicit solver & preconditioner optimization** on its dual grid.
- *i-PhysGaussian* (2026) explicitly names **stronger/learned preconditioners and frame warm-starting** as its primary future work.

#### What to Read (~2–3 weeks)
1. **Wang et al. (SIGGRAPH 2020)** — *HOT*: how to build a multigrid V-cycle preconditioner for implicit MPM.
2. **Li et al. (ICML 2023)** — *Learning Preconditioners for PCG*: read only if choosing the ML-hybrid option (4B).
3. **Zhao et al. (2025)** — *GeoWarp*: how to use Warp's autodiff to compute exact implicit tangents without writing Hessians by hand.
4. **Fu, Jiang, Li (2026)** — *Implicit CK-MPM*: dual-grid sparsity pattern.
5. **Cao et al. (2026)** — *i-PhysGaussian*: where Newton-GMRES spends its time on 3DGS scenes.

#### What to Build in Warp (~9–10 weeks)
1. Upgrade your Phase 0 sparse-grid CR solver into a full nonlinear **Newton-Krylov** solver (line search + SPD Hessian projection, per *Gast 2015*).
2. **Build the core innovation (pick one):**
   - **Option 4A (Pure Math — lowest risk):** Matrix-free **geometric multigrid V-cycle** on CK-MPM's dual grid (restriction/prolongation + Chebyshev/Jacobi smoothers inside CUDA graphs) + previous-frame warm start.
   - **Option 4B (ML + Physics Hybrid):** Tiny **sparse 3D U-Net preconditioner** in PyTorch (`wp.from_torch` zero-copy) predicting warm starts and approximate inverses for stiff elastoplasticity / `i-PhysGaussian`.
3. Sweep Young's modulus from $E = 10^4$ to $10^8$ Pa and grid resolutions from $64^3$ to $256^3$.

#### How You Prove It Works
- Pure numbers, zero subjective aesthetics: Krylov iterations per Newton step, wall-clock ms/frame, and VRAM usage vs. unpreconditioned CR, diagonal Jacobi, and *HOT*.

#### Main Risk & Safety Net
A preconditioner that cuts iterations by 3× but costs 4× per iteration loses on wall-clock time. *Safety net:* profile every kernel inside CUDA graphs early; keep Option 4A completely matrix-free and fused so memory bandwidth stays tiny.

**Time & Target Venues:** **16–20 weeks total** · **SCA / Eurographics / I3D / CGF**.

---

### Track 5 *(Fastest Visual Payoff — Bridges Physics & Modern 3DGS Rendering)*
### Plasticity-Driven 3DGS Splitting & MPM-Grid Dynamic Shadows

#### The Idea (Plain English)
**PhysGaussian** (CVPR 2024) showed you can animate 3D Gaussian Splatting scenes directly with MPM—but two huge visual bugs remain:
1. When snow or clay stretches or tears, Gaussians smear into ugly **"spaghetti" needles** or leave empty holes.
2. Lighting is **frozen (baked)**: when a snow pile collapses or shatters, its shadows never move.

Your paper fixes both cleanly: (1) split Gaussians automatically using MPM's **SVD stretch ratios** and **damage field**, and (2) compute real-time **dynamic soft shadows** by ray-marching the **MPM Eulerian density grid you already compute every substep**—zero extra acceleration structures needed!

#### Why Reviewers Care
- *PhysGaussian* (CVPR 2024) explicitly flags **missing dynamic shadows/relighting** and **temporally inconsistent splitting** as top limitations.
- *Fracture-GS* (ICLR 2026) and *GaussianFluent* (CVPR 2026) highlight stretched Gaussians and exposed crack interiors.

#### What to Read (~2 weeks)
1. **Xie et al. (CVPR 2024)** — *PhysGaussian*: how MPM $F_p$ deforms Gaussian covariances ($\Sigma' = F\Sigma F^T$).
2. **Relightable 3D Gaussian (ECCV 2024)** & **Gaussian Surfels (SIGGRAPH 2024)**: how to store albedo/normal/roughness on Gaussians so lighting can update dynamically.
3. **Wang et al. (ICLR 2026)** — *Fracture-GS* & **Huang et al. (CVPR 2026)** — *GaussianFluent*: how 2026 3DGS papers handle cracking and interior particles.
4. **Wolper et al. (SIGGRAPH 2019)** — *CD-MPM*: damage scalar $c_p$ to trigger interior Gaussian spawning at cracks.

#### What to Build (~8–9 weeks)
1. Connect `src/mlsmpm` (Warp) to `gsplat` (PyTorch) with zero-copy `wp.to_torch(...)` so your MPM particles render as live 3D Gaussians.
2. **Build Innovation Part 1 — Physics-Driven Split/Merge:** When a particle's stretch ratio $\sigma_{\max}/\sigma_{\min}$ or damage $c_p$ crosses a threshold, split its Gaussian along the stretch axis into two volume- and opacity-conserving children (with smooth hysteresis so they never flicker).
3. **Build Innovation Part 2 — Free MPM-Grid Shadows:** Treat your existing active `grid.masses` array as a 3D density volume, march rays toward light sources in a fast Warp kernel to compute per-node shadow transmittance, and interpolate shadow values back onto Gaussians during G2P (rotating Gaussian normals with polar rotation $R_p$).
4. Compare rendered videos and metrics against standard *PhysGaussian* on snow impacts, tearing clay, and falling granular piles.

#### How You Prove It Works
- Cleaner close-up visuals (no stretched needles, crisp moving self-shadows and cast shadows).
- Quantitative PSNR / LPIPS / temporal-flicker metrics against ground-truth ray-traced reference meshes and clamped *PhysGaussian*.
- Shadow overhead under ~1–2 ms/frame because the density grid already exists.

#### Main Risk & Safety Net
3DGS rendering pipelines can eat time in shader/training setup. *Safety net:* use off-the-shelf `gsplat` + existing open-source relightable 3DGS assets so 80% of your effort stays on the Warp physics-splitting and grid-shadow kernels.

**Time & Target Venues:** **14–18 weeks total** · **Eurographics / Pacific Graphics / SCA / CVPR Workshops**.

---

### Track 6 *(Strong Contact & Robotics Track)*
### Deformation-Aware Barrier Contact or GPU Non-Sticky ADMM-NCP Contact

#### The Idea (Plain English)
Standard MPM glues separate bodies together whenever they share a grid cell ("ghost sticking"—the exact snowball separation issue you noted in `TODO.md`). Meanwhile, modern IPC barrier coupling (*BFEMP* / *Dynamic Duo*) treats MPM particles as zero-size dots (causing slight mesh overlap) or clamps friction too weakly. Pick one of two sharp fixes in Warp:
- **Option 6A (Ellipsoid IPC Barriers):** Use each particle's deformed shape ($F_p$) as an ellipsoid in IPC contact distances + add an iterative momentum-correcting IMEX sweep so FEM meshes and MPM snow never overlap or lose friction.
- **Option 6B (GPU Non-Sticky ADMM-NCP):** Port *Ménager & Carpentier (2026)*'s sub-cell ADMM-NCP frictional contact solver to GPU in Warp (using Warp's built-in `wp.HashGrid`) and add per-object IDs so colliding snowballs bounce and slide with exact Coulomb friction instead of gluing together.

#### Why Reviewers Care
- *BFEMP* (2022) explicitly leaves **finite-volume $F_p$-aware barrier distances** as future work.
- *Dynamic Duo* (SIGGRAPH 2024) explicitly asks for **iterative alternating sweeps + momentum-loss correction**.
- *Yu et al.* (IROS 2025) & *Ménager & Carpentier* (2026) leave **GPU-parallel CCD / scalable ADMM-NCP contact** open.

#### What to Read (~2–3 weeks)
1. **Li et al. (CMAME 2022)** — *BFEMP*: IPC log-barrier contact between MPM particles and FEM triangles.
2. **Li et al. (SIGGRAPH 2024)** — *A Dynamic Duo*: asynchronous FEM–MPM coupling and why IMEX friction clamping happens.
3. **Zong et al. (IROS 2024)** & **Yu et al. (IROS 2025)** — *Convex Rigid-MPM*: convex frictional contact on GPU.
4. **Ménager & Carpentier (2026)** — *ADMM-NCP Contact for MPM*: sub-cell contact frames + ADMM Coulomb solver reusing the implicit MPM system.

#### What to Build in Warp (~10–12 weeks)
1. Tag particles with object IDs and run broad-phase contact detection via Warp's native `wp.HashGrid`.
2. Implement either **6A** (ellipsoid-triangle barrier distance + iterative IMEX impulse correction) or **6B** (GPU ADMM-NCP solver hooked into your existing implicit CR operator).
3. Test on sliding blocks on slopes (checking exact Coulomb angle $\tan\theta = \mu$), grazing snowball collisions (zero ghost sticking!), and thin cloth/rigid tools scooping snow.

#### How You Prove It Works
- Exact Coulomb sliding threshold vs. analytical friction angle.
- Zero artificial sticking between grazing snowballs compared to standard MLS-MPM and ASFLIP.
- Zero mesh-volume overlap (6A) or fast GPU scaling (6B).

#### Main Risk & Safety Net
Contact solvers can stall or oscillate in corner cases (stacks of many bodies). *Safety net:* validate thoroughly on 2-body grazing impacts and slope-sliding benchmarks before scaling to multi-object piles.

**Time & Target Venues:** **18–22 weeks total** · **SCA / Eurographics / ICRA / IROS**.

---

## 7. 2027 Congress Calendar & How to Choose

Match your track to a realistic 2027 submission deadline:

| Congress | Typical Deadline | Level & Fit | Best Tracks |
|---|---|---|---|
| **CEIG** (Spanish CG Congress) | ~Mar–Apr 2027 | National Eurographics chapter; great fast milestone for a TFM before an international journal | Any track |
| **SCA** (Symposium on Computer Animation) | ~Apr–May 2027 | Premier specialized venue for physics-based animation (MPM is home turf here) | **1, 2, 4, 6** |
| **Pacific Graphics (PG)** | ~May–Jun 2027 | Top international graphics venue (CGF journal track); loves clean simulation + visuals | **1, 2, 5** |
| **SIGGRAPH Asia 2027** | ~May 2027 | Tier-1 flagship (requires top polish, strong ablations, standout visuals) | **2, 3** |
| **Eurographics 2028** | ~Oct 2027 | Tier-1 European venue (CGF); ideal if your TFM runs through summer/fall 2027 | **1–6 (all)** |
| **I3D** | ~Oct–Nov 2027 | Real-time / interactive GPU graphics & physics | **4, 5** |

### Quick Decision Rule

- **Want the safest, highest-probability path to an international paper in ~4 months?** → Pick **Track 1 (`CK-CD-MPM`)** or **Track 2 (Wet Snow & Sintering)**.
- **Want to swing for SIGGRAPH / Eurographics on a hot 2026 topic and enjoy continuum math?** → Pick **Track 3 (Anisotropic `MPM Lite`)**.
- **Prefer pure GPU solvers & linear algebra over material models or rendering?** → Pick **Track 4 (Multigrid / Learned Preconditioner)**.
- **Want standout modern visuals & a bridge into 3DGS / vision?** → Pick **Track 5 (3DGS Splitting + MPM-Grid Shadows)**.

---

## 8. Immediate Next Steps

1. **This week (2–3 hours):** Skim Section 0 (refresher) and the 6 track summaries in Section 6; pick your top 2 favorites.
2. **Weeks 1–2 (Phase 0 start):** Fix the `src/mlsmpm` bugs (Section 1.3) and switch to quadratic B-splines + active-node CR. You will use this upgraded engine on every track.
3. **Week 2–3 (Reading):** Read the first 2–3 papers from your top 2 tracks, adding each citation to `docs/refs.bib` (currently only 3 entries).
4. **Week 4 (Lock the thesis):** Commit to **one track + one target congress** and write a 1-page proposal (problem, hypothesis, baseline, metrics) for your advisor.
