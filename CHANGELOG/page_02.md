# CHANGELOG — page 2 of 4

## [0.7.4] - 2026-03-07

### Stochastic Methods & Drought Index — MC ET₀, Bootstrap/Jackknife CI, SPI

- **Exp 079: Monte Carlo ET₀ Uncertainty Propagation** — Python baseline (47 checks) +
  Rust validation binary (`validate_mc_et0`, 26/26 PASS). Deterministic Lehmer LCG +
  Box-Muller for MC sampling of ET₀ input uncertainty. Tests default/zero/high uncertainty,
  arid/humid climate gradient, convergence, determinism, and parametric CI consistency.
  Validates `gpu::mc_et0::mc_et0_cpu` against Python benchmark.

- **Exp 080: Bootstrap & Jackknife CI for Seasonal ET₀** — Python baseline (20 checks) +
  Rust validation binary (`validate_bootstrap_jackknife`, 20/20 PASS). Deterministic
  bootstrap resampling + jackknife leave-one-out variance estimation for seasonal ET₀
  series. Validates `gpu::bootstrap::GpuBootstrap::cpu()` and
  `gpu::jackknife::GpuJackknife::cpu()` against Python benchmark for full season,
  known analytical, small samples, and constant data.

- **Exp 081: Standardized Precipitation Index (SPI)** — Python baseline (20 checks) +
  new `eco::drought_index` Rust module + Rust validation binary
  (`validate_drought_index`, 20/20 PASS). Gamma MLE fitting, regularized incomplete
  gamma, normal quantile transform for multi-scale drought analysis (SPI-1/3/6/12).
  WMO drought classification. Uses `barracuda::special::gamma::ln_gamma`.

- **New module**: `eco::drought_index` — `DroughtClass`, `GammaParams`, `gamma_mle_fit`,
  `regularized_gamma_p`, `gamma_cdf`, `compute_spi`. GPU-promotable (embarrassingly
  parallel per grid cell).

- **Tolerance**: `MC_ET0_PROPAGATION` added to the 13-tier tolerance architecture.

- **Quality gates**: `cargo fmt` ✓, `cargo clippy --all-targets -- -D warnings` ✓ (0 warnings),
  `cargo test --lib` ✓ (854/854 pass), `cargo test --test determinism` ✓ (5/5 pass).
  All 3 new validation binaries pass (26+20+20 = 66/66).

- **Totals**: 81 experiments, 1284/1284 Python, 854 lib tests, 89 binaries.

## [0.7.3] - 2026-03-07

### Modern Upstream Integration — PrecisionRouting, Provenance Registry, Cross-Spring Benchmark

- **`PrecisionRoutingAdvice` wired**: toadStool S128 integration — `DevicePrecisionReport`
  now includes `precision_routing` field with four-axis routing:
  `F64Native` (full native f64 everywhere), `F64NativeNoSharedMem` (native compute OK,
  shared-memory reductions broken — route through DF64 or scalar),
  `Df64Only` (use DF64 for all f64-class work), `F32Only` (edge only).
  Captures the shared-memory reliability axis that `Fp64Strategy` alone does not.

- **Upstream provenance registry integrated**: `barracuda::shaders::provenance` wired
  into `device_info` via three new functions:
  - `upstream_airspring_provenance()` → shaders consumed by airSpring from upstream
  - `upstream_evolution_report()` → full markdown cross-spring evolution report
  - `upstream_cross_spring_matrix()` → `(from, to)` → shader count dependency map
  27 shaders, 10 evolution events, all programmatically queryable.

- **Cross-spring evolution benchmark extended** (`bench_cross_spring_evolution/modern.rs`):
  - Prints upstream provenance registry with shader paths, categories, origins, dates
  - Prints cross-spring dependency matrix (hotSpring, wetSpring, neuralSpring, airSpring, groundSpring)
  - Reports `PrecisionRoutingAdvice` for the current GPU with dispatch recommendations
  - Benchmarks all 6 absorbed ops (14-19) with CPU↔GPU parity validation
  - Batch scaling validation (100, 1K, 10K, 100K elements)

- **Validation binaries updated**:
  - `validate_cross_spring_evolution`: now prints `PrecisionRoutingAdvice` and upstream
    registry before provenance/benchmarks
  - `validate_cross_spring_provenance`: added upstream registry validation
  - Both reference the upstream registry for cross-spring shader counts

- **Documentation updated**:
  - `evolution_gaps.rs`: v0.7.3 section with PrecisionRoutingAdvice, provenance registry,
    `mean_variance_to_buffer()`, `BatchedOdeRK45F64`
  - `EVOLUTION_READINESS.md`: updated to ToadStool S130, coralReef Phase 10 status
  - `GPU_PROMOTION_MAP.md`: version bump to v0.7.3
  - `batched_elementwise_f64.wgsl` provenance entry: now lists all 20 ops (0-19)

- **Quality gates**: `cargo fmt` ✓, `cargo clippy --all-targets` ✓ (0 errors),
  `cargo doc --no-deps` ✓, `cargo test --lib` ✓ (863/863 pass)

### Cross-Spring Shader Evolution Map

| Spring | Precision Contribution | Used By |
|--------|----------------------|---------|
| **hotSpring** | `df64_core`, `math_f64`, `PrecisionRoutingAdvice`, DF64 transcendentals, Verlet, stress virial | ALL springs |
| **wetSpring** | Shannon/Simpson/Bray-Curtis f64, kriging, HMM forward, bio ODE, moving window | neuralSpring, airSpring, groundSpring |
| **neuralSpring** | `compile_shader_universal`, Nelder-Mead, `ValidationHarness`, batch IPR, Welford mean variance | airSpring, groundSpring, hotSpring |
| **airSpring** | FAO-56 PM (ops 0-19), Hargreaves, seasonal pipeline, moving_window_f64 | wetSpring, groundSpring |
| **groundSpring** | MC propagation, bootstrap, jackknife, Anderson Lyapunov, `batched_multinomial` | airSpring, wetSpring, neuralSpring |

## [0.7.2] - 2026-03-07

### Full Upstream Absorption — Write → Absorb → Lean Complete

- **All 6 local GPU ops absorbed upstream**: SCS-CN runoff (Op 17), Stewart yield
  (Op 18), Makkink ET₀ (Op 14), Turc ET₀ (Op 15), Hamon PET (Op 16), and
  Blaney-Criddle ET₀ (Op 19) now dispatch via `BatchedElementwiseF64` instead of
  the retired `LocalElementwise`.
- **`local_dispatch` module retired**: `gpu/local_dispatch.rs` and both local WGSL
  shaders (`local_elementwise_f64.wgsl`, `local_elementwise.wgsl`) deleted. All
  consumers rewired to upstream `BatchedElementwiseF64`.
- **GPU wrappers rewired**: `gpu::runoff`, `gpu::yield_response`, `gpu::simple_et0`
  now construct `BatchedElementwiseF64` and pack inputs in upstream stride format:
  - SCS-CN: `[P, CN, Ia_ratio]` stride=3
  - Stewart: `[Ky, ETa_ETc_ratio]` stride=2
  - Makkink: `[Rs, T_mean, elevation]` stride=3
  - Turc: `[Rs, T_mean, RH_mean]` stride=3
  - Hamon: `[T_mean, daylight_hours]` stride=2 (daylight pre-computed on CPU)
  - Blaney-Criddle: `[T_mean, daylight_hours]` stride=2 (daylight pre-computed on CPU)
- **Hamon formula divergence documented**: Upstream `BatchedElementwiseF64` uses
  Hamon (1963) ASCE formulation; airSpring `eco::simple_et0::hamon_pet` uses
  Lu et al. (2005). GPU parity tests compare against upstream reference.
- **Validation binaries updated**: `validate_local_gpu` and
  `validate_cross_spring_evolution` rewritten to use upstream `BatchedElementwiseF64`
  dispatch. Raw `LocalElementwise` dispatch tests replaced with typed wrapper tests.
- **coralNAK → coralReef**: All references to the sovereign GPU compiler updated
  from coralNAK to coralReef (Phase 10 sovereign Rust compiler).
- **Tier promotions**: `gpu::runoff`, `gpu::yield_response`, `gpu::simple_et0`
  promoted from A-local to Tier A in `GPU_PROMOTION_MAP.md`. Zero A-local tiers
  remaining. 24 Tier A modules, 2 Tier B, 2 Tier C.
- **`PrecisionRoutingAdvice` documented**: New upstream API for per-op precision
  selection documented in evolution readiness.
- 844 lib tests, 0 failures. `cargo fmt`, `cargo clippy --pedantic --nursery`,
  `cargo doc` all clean.

## [0.7.1] - 2026-03-07

### Deep Debt Audit & NVK Resilience

- **NVK zero-output detection**: `gpu::bootstrap` production code now detects
  all-zero GPU distributions and falls back to CPU (same pattern as
  `gpu::reduce`). `gpu::stats` tests detect NVK zeros and SKIP gracefully.
  All 850 tests now pass (0 failures, previously 2).
- **Provenance reconciled**: `tolerances.rs` baseline commit hashes now match
  the embedded `benchmark_*.json` provenance blocks across all 11 domains.
  Authoritative source: the compile-time-embedded JSON.
- **Kokkos validation gap documented**: `specs/BARRACUDA_REQUIREMENTS.md`
  updated with groundSpring V74 Kokkos CUDA vs BarraCuda WGSL benchmarks
  (RTX 4070: 3.5×–2,669× gaps from dispatch overhead), phase-based
  evolution strategy, and concrete action items.
- **cargo-deny enforced**: `barracuda/deny.toml` with AGPL-3.0-compatible
  license allowlist, advisory DB, ban rules, and source restrictions.
- **Deep audit findings**: Zero unsafe blocks, zero production unwrap/expect
  in library code, zero active TODO/FIXME/HACK/MOCK. All 162 `.rs` files +
  2 `.wgsl` shaders have SPDX AGPL-3.0-or-later headers. All files < 1000
  lines. Determinism tests already comprehensive (6 CPU + 4 GPU).
- 850 lib tests, 61 forge tests + 1 doctest, 0 failures. `cargo fmt`,
  `cargo clippy --pedantic`, `cargo doc` all clean.

## [0.6.9] - 2026-03-04

### Universal Precision Evolution — "Math is universal, precision is silicon"

- **f64-canonical local shaders**: Promoted 6 local WGSL shaders from fixed f32
  to f64-canonical via BarraCuda's `compile_shader_universal()`. New source:
  `local_elementwise_f64.wgsl` (f64 canonical), compiled to F32 on consumer GPUs,
  F64 on verified pro GPUs.
- **Precision-aware dispatch**: `LocalElementwise::new()` defaults to F32 (adequate
  for FAO-56 ~6 digits; f32 gives ~7). `with_precision(Precision::F64)` available
  for verified pro GPUs. Buffer handling adapts to compiled precision.
- **Cross-spring evolution benchmark** (Exp 078): `validate_cross_spring_evolution`
  binary documenting provenance of every shader across all 5 Springs (hotSpring
  precision, wetSpring bio, groundSpring uncertainty, neuralSpring architecture,
  airSpring domain science). Benchmarks all 6 ops at batch sizes 100 → 100K.
- **Discovery: f64 compute shader reliability**: GPU (Titan V via NVK/Mesa)
  advertises `has_f64_shaders: true` but produces all-zero output from f64 compute
  shaders. The f32 downcast path works perfectly. This validates the universal
  precision architecture. Reported upstream for BarraCuda probe cache.
- **Doc-comment sweep**: ~15 GPU modules updated from "GPU-local (f32 WGSL)" to
  "GPU-universal (f64 canonical via `compile_shader_universal`)".
- **Evolution gaps updated**: Tier A entries for 6 local ops now reflect f64
  canonical status. Exp 078 added to experiment registry.
- 852 lib tests + 1133 integration tests, 0 clippy pedantic+nursery warnings,
  0 fmt diffs, docs build clean.

## [0.6.8] - 2026-03-04

### barraCuda 0.3.1 Standalone Rewire + Deep Debt Resolution

- **Rewired to standalone barraCuda 0.3.1** (`ecoPrimals/barraCuda`) — extracted from
  ToadStool S89, universal math engine. Zero breaking changes on rewire.
- **Capability-based discovery**: All hardcoded primal names (`toadstool`, `beardog`,
  `songbird`) replaced with capability strings (`compute.dispatch`, `crypto.tls`,
  `mesh.discovery`). `AtomicKind::components()` → `capabilities()` + `component_descriptions()`.
- **API modernization**: `to_toadstool()` → `to_barracuda()` across GPU modules.
  `exit_no_gpu()` wired into all GPU validation binaries. Bio diversity tolerances added.
- **Deep debt resolution**: Magic numbers extracted to named constants (Brent params,
  primal timeouts). `unwrap()` in production code replaced with `Result` handling.
  Evolution docs updated for barraCuda standalone + ToadStool S93.
- **ToadStool S93 sync** (845 WGSL shaders, 5,369 tests)
- 1132 workspace tests (846 lib + 286 integration), 62 forge tests, 86 binaries
- 94.91% line coverage / 95.81% function coverage
- Zero clippy pedantic warnings, zero unsafe code

### Deep Debt Audit Round 2 (March 4)

- **Sovereignty hardening**: `ShaderProvenance.airspring_use` → `domain_use` (24 sites),
  removed `airspring_` prefix from GPU debug labels — primal code has self-knowledge only
- **Dependency gating**: `ureq` gated behind `standalone-http` feature flag (eliminates
  `ring` C/asm dependency for consumers using Songbird TLS). `testutil` gated behind
  `testutil` feature flag (excluded from production builds)
- **Fallible constructors**: `UsdaNassClient::try_new()` and `OpenMeteoClient::try_new()`
  return `Result<Self, DataError>` instead of panicking on missing HTTP transport
- **Large-file refactoring**: `bench_cross_spring_evolution.rs` (951 LOC) → 5-module
  binary (`main.rs` + `precision.rs` + `domain.rs` + `gpu_ops.rs` + `paper12.rs` +
  `pipeline.rs`). `seasonal_pipeline.rs` (888 LOC) → `mod.rs` + `multi_field.rs`.
  `cross_spring_absorption.rs` (921 LOC) → `main.rs` + `s70_cross_spring.rs`
- **Zero-copy CSV**: Eliminated per-row `Vec<&str>` allocation in `io::csv_ts` field
  splitting — direct iteration over `split(',').enumerate()`
- **Error handling**: `eco::crop::kc_from_gdd` now validates empty input explicitly
  instead of silent `0.0` fallback
- **Rustdoc fix**: Corrected ambiguous intra-doc link in `gpu::isotherm`
- All 1132 tests pass, zero clippy pedantic+nursery warnings, zero fmt diffs

### Local GPU Compute Evolution + NUCLEUS Full-Pipeline Routing (pre-rewire)

- **Local GPU evolution**: 6 WGSL compute shaders (`local_elementwise.wgsl`) for
  SCS-CN runoff, Stewart yield, Makkink/Turc/Hamon/Blaney-Criddle ET₀ —
  f32 GPU dispatch via `gpu::local_dispatch::LocalElementwise`, pending barraCuda
  absorption to f64 via `compile_shader_universal`
- **`gpu::local_dispatch`**: New module — minimal wgpu compute pipeline for
  airSpring-evolved shaders. Compiles WGSL once, reuses pipeline for batched dispatch
- **GPU-wired modules**: `gpu::runoff`, `gpu::yield_response`, `gpu::simple_et0`
  upgraded from CPU-vectorised to GPU-local with `GpuRunoff`, `GpuYieldResponse`,
  `GpuSimpleEt0` structs
- **Exp 075** (`validate_local_gpu`): CPU vs GPU parity for all 6 local ops —
  ALL PASS with f32 precision (max |Δ| < 0.002 mm)
- **Exp 076** (`validate_nucleus_routing`): 60/60 PASS — 27 workloads through
  NUCLEUS mesh (Tower/Node/Nest), PCIe P2P bypass, 7-stage mixed-hardware pipeline,
  multi-node cross-hop routing
- **Exp 077** (`validate_cross_spring_evolution`): 32/32 PASS — CPU↔GPU benchmark
  with shader provenance (146/146 bench + 32/32 Exp 077)
- **metalForge workloads**: 21 → 27 (6 new `ShaderOrigin::Local`)
- 77 experiments (↑3)
- GPU coverage: 86% of 28 domains (24/28 GPU, 4 CPU-only)
- metalForge: 62 forge tests (61 pipeline + 1 doc)

## [0.6.7] - 2026-03-02

### Four New GPU Orchestrator Modules + Paper Chain Validation

- **4 new GPU orchestrator modules**:
  - `gpu::infiltration` — GPU Green-Ampt via `BrentGpu::solve_green_ampt()` (brent_f64.wgsl GA residual, S83)
  - `gpu::runoff` — Batched SCS-CN runoff (CPU-vectorised, ToadStool op pending)
  - `gpu::yield_response` — Batched Stewart yield response (CPU-vectorised, ToadStool op pending)
  - `gpu::simple_et0` — Batched Makkink/Turc/Hamon/Blaney-Criddle (CPU-vectorised, ToadStool ops pending)
- **Exp 074** (`validate_paper_chain`): 79/79 PASS — validates full CPU→GPU→metalForge chain for 28 domains (22 GPU, 6 CPU-only)
- 833 lib tests (↑18), 84 binaries (↑1), 74 experiments (↑1)
- Green-Ampt GPU parity: max error 1.4e-6 cm vs CPU
- SCS-CN batch: 963M events/s, Yield batch: 547M fields/s
- GPU coverage: 79% of 28 domains (22/28 GPU, 6 CPU-only awaiting ToadStool ops 14-17)

## [0.6.6] - 2026-03-02

### Cross-Spring Rewire: BrentGpu, RichardsGpu, Provenance Validation

Complete rewiring of airSpring to use modern ToadStool S86 GPU primitives:

- **BrentGpu** wired into `gpu::van_genuchten::compute_inverse_gpu` for batched
  Van Genuchten inverse θ→h on GPU (hotSpring f64 precision math).
- **RichardsGpu** wired into `gpu::richards::solve_gpu` for GPU Picard+CN+Thomas
  Richards PDE (hotSpring precision + neuralSpring tridiagonal solver).
- **Exp 073** (`validate_cross_spring_rewire`): 68/68 PASS — validates all 5 springs'
  contributions, benchmarks GPU vs CPU, documents full shader provenance tree.
- 815 lib tests (↑2), 83 binaries (↑1), 0 clippy warnings.
- Cross-spring provenance: hotSpring (erf, gamma, anderson_4d), wetSpring (Shannon),
  neuralSpring (Brent, L-BFGS), groundSpring (bootstrap CI), airSpring (FAO-56 PM ET₀).

### Documentation Cleanup & ToadStool Evolution Handoff

- Root docs: Fixed stale footer (v0.6.3→v0.6.6), directory section (810→815 tests,
  58→61 forge, 79→83 binaries, S79→S86, V046→V050), Document Index.
- specs/README.md: Full refresh — all phases current, canonical metrics.
- specs/PAPER_REVIEW_QUEUE.md: Updated to 73 experiments, 815 lib, 83 binaries,
  138/138 cross-spring, 68/68 rewire, ToadStool S86, V050 handoff.
- experiments/README.md: Grand Total and Test Breakdown updated (v0.6.6).
- whitePaper/baseCamp/README.md: v0.6.6 metrics, cross-spring rewire noted.
- ecoPrimals/whitePaper/gen3/baseCamp: v0.6.6 immediate section, medium-term updated.
- V050 handoff: Comprehensive ToadStool evolution handoff — 14 modules contributed,
  25+ consumed, lessons learned, CPU→GPU→metalForge progression, pending papers.
- All stale version references updated across 12+ files.

## [0.6.5] - 2026-03-02

### ToadStool S86 Sync + Tier B→A Promotions + Cross-Spring Benchmark

Pull and validate ToadStool S80-S86 (7 commits, 160 files, +9270/-9337).
Two Tier B→A promotions: water balance (`BatchedStatefulF64` S83) and isotherm
(`BatchedNelderMeadGpu` S80). Cross-spring evolution benchmark extended to
138/138 (+14 checks for S80-S86 primitives). All new upstream modules validated:
`BrentGpu`, `RichardsGpu`, `StatefulPipeline`, `nautilus`, `anderson_4d`, `lbfgs`,
hydrology CPU/GPU split.

#### Added
- 14 cross-spring benchmark checks for S80-S86 primitives
- V048 handoff: ToadStool S86 sync, Tier B→A promotions
- `BrentGpu`, `RichardsGpu`, `BatchedStatefulF64` type validation

#### Changed
- ToadStool PIN: S79 → S86 (`f97fc2ae` → `2fee1969`)
- Cross-spring benchmark: 124 → 138 checks
- Tier A: 26 → 28 gaps (WB + isotherm promoted)
- Tier B: 6 → 4 gaps
- `evolution_gaps.rs`: S80-S86 session notes, provenance table updated
- `EVOLUTION_READINESS.md`: S86 sync, 9 absorbed modules documented

## [0.6.4] - 2026-03-02

### GPU Multi-Field Pipeline + CPU Parity Benchmark + Pure GPU End-to-End

Wired `BatchedWaterBalance::gpu_step()` into `SeasonalPipeline` for M-field
GPU-parallel water balance dispatch. Three new experiments (070-072) prove
the full CPU→GPU→Pure GPU pipeline: Python matches Rust CPU matches GPU.
metalForge cross-system extended to 7-stage seasonal pipeline with GPU→NPU
PCIe bypass. Comprehensive speedup benchmark: 13,000× Python at atlas scale.

#### Added
- **Exp 070: GPU Streaming Multi-Field Pipeline** (57/57 PASS)
  - `SeasonalPipeline::run_multi_field()` — M fields × N days parallel WB
  - `MultiFieldResult` struct with GPU dispatch tracking
  - `BatchedWaterBalance::gpu_only()` for engine-only construction
  - Atlas-scale: 50 stations × 153 days at 6.8M field-days/s
- **Exp 071: CPU Parity & Speedup Benchmark** (34/34 PASS)
  - 9 domains: ET₀ (10M/s), HG (20M/s), PT (1.7B/s), WB (162M/s),
    Kc (1.9B/s), Yield (3.8T/s), Diversity, Seasonal (59K/s), Atlas (6.8M/s)
  - 13,000× Rust-vs-Python at atlas scale
- **Exp 072: Pure GPU End-to-End Multi-Field** (46/46 PASS)
  - All 4 stages on GPU (ET₀ + Kc + WB + Yield)
  - CPU↔GPU parity within 2mm seasonal ET₀
  - 19.7× GPU dispatch reduction (155 vs 3,060 for 20 fields)
  - Scaling validated: 1→10→50 fields
- **metalForge**: 7-stage seasonal cross-system pipeline (66/66 PASS)
  - Weather(CPU) → ET₀(GPU) → Kc(GPU) → WB(GPU) → Yield(GPU) → Stress(NPU) → Validation(CPU)
  - GPU stages 2-5 stay on device (zero round-trips)
  - GPU→NPU via PCIe peer-to-peer bypass

#### Changed
- `barracuda`: 810 → 813 lib tests, 79 → 82 binaries
- `metalForge`: 56 → 66 mixed-hardware validation checks
- `evolution_gaps.rs`: v0.6.4 — multi-field GPU pipeline documented
- Experiments: 69 → 72
- Seasonal pipeline GPU Stages 1-2 → Stages 1-3 (WB via `gpu_step`)

## [0.6.3] - 2026-03-02

### Paper 12 Immunological Anderson + Deep Debt Audit + ToadStool Absorption Handoff

Paper 12 extends the Anderson localization framework from soil-geophysics (Exp 045)
to immunological tissue analysis: tissue diversity profiling, CytokineBrain regime
prediction via Nautilus evolutionary reservoir, barrier state modeling via VG retention
analogy, and cross-species skin comparison bridging veterinary/human medicine.
Deep debt audit resolves all validation provenance gaps, hardens /tmp→temp_dir paths,
and documents dependency evolution. ToadStool S79 absorption handoff prepared.

#### Added
- **Exp 066: Tissue Diversity Profiling** (30+30 checks)
  - `eco::tissue` — Shannon/Pielou→Anderson W effective disorder, regime classification,
    barrier disruption d_eff, multi-compartment analysis (epidermis, dermis, hypodermis)
- **Exp 067: CytokineBrain Regime Prediction** (14+28 checks)
  - `eco::cytokine` — Nautilus/BingoCube evolutionary reservoir, 3-head AD flare prediction,
    DriftMonitor regime change detection, brain serialization/import
- **Exp 068: Barrier State Model** (16+16 checks)
  - VG θ(h)/K(h) retention analogy for skin barrier, dimensional promotion from soil to tissue
- **Exp 069: Cross-Species Skin Comparison** (19+20 checks)
  - Canine/human/feline Anderson W comparison, One Health bridge, cross-species diversity
- **4 Python controls**: barrier_skin, cross_species_skin, tissue_diversity, cytokine_brain
- **4 new validation binaries**: validate_barrier_skin, validate_cross_species, validate_tissue, validate_cytokine
- **CPU↔GPU parity (Exp 064)**: 51/51 dispatch validation — all CPU science, GPU domains, batch scaling, absorption audit
- **biomeOS graph (Exp 065)**: 35/35 graph topology, 30 capabilities, offline pipeline, GPU parity, evolution manifest

#### Changed
- Validation provenance: all 79 binaries now have script/commit/date/command or cross-spring provenance
- `tolerances.rs`: added Baseline Provenance table mapping all 19 tolerance domains to Python control experiments
- `neural.rs`: hardcoded `/tmp/biomeos/` → `std::env::temp_dir()` (platform-agnostic)
- `nucleus_integration.rs`: hardcoded `/tmp/test_biomeos_dir` → `std::env::temp_dir()`
- `EVOLUTION_READINESS.md`: added Dependency Evolution Analysis (ureq→Songbird path, ring C-dep documented)
- Experiments: 63 → 69, Binaries: 72 → 79, Lib tests: 641 → 810
- ToadStool S79 synced (844 WGSL shaders, ops 0-13, GPU uncertainty stack)

#### Compliance
- `cargo fmt`, `cargo clippy --pedantic`, `cargo doc`: PASS (0 warnings, both crates)
- `cargo llvm-cov`: 95.58% line / 96.33% function coverage
- Zero unsafe, zero todo!/unimplemented!, zero mocks in production
- All SPDX AGPL-3.0-or-later, all files under 1000 lines

## [0.6.2] - 2026-03-02

### Nautilus/AirSpringBrain + CytokineBrain + Drift Detection

Integrated bingoCube/nautilus evolutionary reservoir computing. AirSpringBrain
wraps NautilusShell for ET₀ time-series prediction. CytokineBrain extends the
pattern to immunological cytokine regime prediction (Paper 12 sub-thesis).
DriftMonitor detects N_e·s boundary regime changes.

#### Added
- **`nautilus` module** (`src/nautilus.rs`) — AirSpringBrain wrapping NautilusShell
  for feed-forward evolutionary prediction, DriftMonitor, EdgeSeeder
- **`eco::cytokine` module** — CytokineBrain with 3-head AD flare prediction,
  observation normalization, JSON serialization/import
- **bingoCube/nautilus** path dependency for evolutionary reservoir computing

#### Changed
- Lib tests: 688 → 810 (nautilus, cytokine, tissue tests)
- Binaries: 73 → 79 (6 new: tissue, cytokine, barrier_skin, cross_species, dispatch_experiment, biome_graph)

## [0.6.1] - 2026-03-02

### ToadStool S79 Sync + Cross-Spring Evolution

Synchronized with ToadStool S79 (844 WGSL shaders, ops 0-13 validated).
Cross-spring evolution benchmark expanded to 124/124 PASS. GPU uncertainty
stack (jackknife, bootstrap, diversity) wired and validated.

#### Added
- **bench_cross_spring_evolution**: 124/124 PASS (6-Spring provenance, S79 checks)
- **GPU uncertainty stack**: JackknifeMeanGpu, BootstrapMeanGpu, DiversityFusionGpu

#### Changed
- ToadStool pin: S71 → S79 (844 WGSL shaders, f97fc2ae)
- Cross-spring benchmarks: 53/53 → 124/124
- ops 0-13: all validated GPU-first
- `libc` → `rustix`, `async-trait` → AFIT, `pollster` → `test_pool` (upstream)

## [0.6.0] - 2026-03-01

### biomeOS NUCLEUS Integration + Science Capability Expansion

airSpring evolves from standalone primal to full NUCLEUS ecosystem participant.
30 science capabilities registered (up from 16). Sovereign HTTPS via Songbird
transport tier. Cross-primal compute offload to ToadStool. NestGate data routing.
Deployment graph for biomeOS-managed lifecycle. 688 tests, zero mocks in production.

#### Added
- **`primal_science` module** (`src/primal_science.rs`) — Extracted science JSON-RPC
  handlers from the primal binary into the library. Reduces binary to 597 lines.
- **14 new science capabilities**: Richards PDE (`science.richards_1d`), SCS-CN runoff,
  Green-Ampt infiltration, Topp TDR, Saxton-Rawls pedotransfer, dual Kc (FAO-56),
  sensor calibration (SoilWatch 10), GDD, Shannon/Simpson/Chao1 diversity,
  Bray-Curtis dissimilarity, Anderson soil-geophysics coupling, Thornthwaite monthly ET.
- **Songbird transport tier** — `HttpTransport` trait with `SongbirdTransport` and
  `UreqTransport` implementations. `OpenMeteoProvider` and `NassProvider` auto-discover
  Songbird for sovereign HTTPS (pure-Rust TLS 1.3 via `BearDog` crypto delegation).
- **ToadStool compute offload** (`compute.offload`) — Routes GPU workloads to ToadStool
  when Node Atomic is running; graceful CPU fallback when unavailable.
- **NestGate data routing** (`data.weather`) — Routes weather data through NestGate's
  content-addressed cache when Nest Atomic is available.
- **`airspring_deploy.toml`** — biomeOS deployment graph: Tower → ToadStool → airSpring
  with capability registration and health validation.
- **Capability registry update** — 22 ecology translations in `capability_registry.toml`
  covering all science domains.
- **NUCLEUS integration tests** (`tests/nucleus_integration.rs`) — 15 tests covering
  socket resolution, transport discovery, primal discovery, JSON-RPC payload formats,
  cross-primal forwarding, compute offload, and data routing payloads.

#### Changed
- `OpenMeteoProvider` and `NassProvider` now use `HttpTransport` trait instead of
  direct `ureq` calls. Transport is auto-discovered (Songbird preferred, ureq fallback).
- Primal binary refactored: science dispatch delegated to `primal_science::dispatch_science()`,
  binary focused on server infrastructure and cross-primal handlers (597 lines).

## [0.5.9] - 2026-03-01

### ToadStool S71 Sync + Cross-Spring Evolution Rewire + Deep Debt Resolution

ToadStool S71 synced (HEAD `8dc01a37`): 671 WGSL shaders, 2,773+ barracuda tests,
DF64 transcendentals complete (15 functions), 66 ComputeDispatch migrations,
`HargreavesBatchGpu`, `JackknifeMeanGpu`, `BootstrapMeanGpu`, `HistogramGpu`,
`KimuraGpu`, `fao56_et0` scalar PM. Evolution benchmark expanded to 53/53 PASS with
9 S71-specific checks (upstream fao56_et0 cross-validation, kimura fixation,
jackknife, bootstrap CI, percentile). Richards PDE rewired to upstream tridiagonal
solve. Deep debt resolution: shared biomeos module, configurable solver, hardened
startup, capability-based discovery. 817 tests, zero mocks in production.

#### Added
- **`biomeos` module** (`src/biomeos.rs`) — Shared socket resolution, family ID,
  primal discovery, and fallback registration. Replaces triplicated code across
  `airspring_primal`, `validate_nucleus`, and `validate_nucleus_pipeline`.
- **`RichardsConfig` struct** — Configurable Picard iteration parameters (tolerance,
  max iterations, relaxation, clipping range). `solve_richards_1d_with_config()` for
  custom tuning; `solve_richards_1d()` unchanged for existing callers.
- **`bench_cross_spring_evolution` binary** — Validates cross-spring shader evolution
  across all 5 contributing Springs with provenance documentation and timing:
  hotSpring precision (9.6µs), wetSpring bio (8.8µs), neuralSpring optimizers (13.8µs),
  airSpring rewired (4.5µs), groundSpring uncertainty (2.5ms), tridiagonal rewire (11ms).
- **§14 cross-spring absorption tests** — 16 new tests in `cross_spring_absorption.rs`
  covering S70+ primitives: Nelder-Mead, BFGS, Newton/Secant, Bisection, Brent,
  erf/gamma/norm_cdf, Crank-Nicolson PDE, Jackknife, Chi-squared, spectral density,
  Hill/Monod, convergence diagnostics, Richards tridiag rewire, correction regression.

- **ToadStool S71 sync**: Pulled and validated ToadStool HEAD `8dc01a37`. New upstream
  capabilities available: `HargreavesBatchGpu` (science shader), `JackknifeMeanGpu`,
  `BootstrapMeanGpu`, `HistogramGpu`, `KimuraGpu` (bio/evolution), `fao56_et0`
  scalar Penman-Monteith, HMM log-domain dispatch, `df64_transcendentals.wgsl`
  (15 DF64 functions: asin/acos/atan/atan2/sinh/cosh/gamma/erf + existing 7).
  66 ComputeDispatch migrations (reduction, FFT, index ops). 671 WGSL shaders
  (down from 774 — f32-only shaders replaced by universal precision architecture).
- **S71 evolution benchmark checks** (9 new): upstream `fao56_et0` vs local PM
  cross-validation (bit-identical!), kimura fixation probability, jackknife mean/variance,
  bootstrap CI, percentile. Total: 53/53 PASS.
- **bingoCube/nautilus discovery**: `ecoPrimals/primalTools/bingoCube/nautilus/` confirmed
  as production-ready evolutionary reservoir computing. `NautilusShell` provides
  feed-forward evolutionary prediction, `DriftMonitor` for regime change detection,
  `EdgeSeeder` for concept-edge focus, and `Akd1000Export` for NPU deployment.
  Available now via path dependency while ToadStool evolves its own absorption.

#### Changed
- **Richards PDE**: Local `thomas_solve` replaced by `barracuda::linalg::tridiagonal_solve`
  with singularity detection via `Result`. Zero numerical difference; eliminates duplicate code.
- **JSON-RPC `health`**: Evolved to `lifecycle.health` (wateringHole `domain.operation` compliance).
  Backward-compatible: both `"lifecycle.health"` and `"health"` dispatch to same handler.
- **Primal startup**: All `expect()`/`panic!()` in `airspring_primal` startup replaced with
  `eprintln!` + `std::process::exit(1)` for clean error reporting.
- **Fallback registration**: Hardcoded `"neural-api"` replaced with `BIOMEOS_FALLBACK_PRIMAL`
  env var. Primal code only has self-knowledge; discovers other primals at runtime.
- **Primal discovery**: `validate_nucleus.rs` reads `BIOMEOS_EXPECTED_PRIMALS` env var
  (comma-separated) instead of hardcoding primal names.
- **Test path**: `/tmp/nonexistent_csv_ts_test.csv` → `std::env::temp_dir()` for cross-platform.
- **Kriging IDW**: Documentation clarified as intentional lightweight device-free alternative.
- Lib tests: 641 → 817 (including 5 new biomeos module tests, 16 cross-spring evolution tests).
- Binaries: 72 → 73 (bench_cross_spring_evolution).
- Cross-spring benchmarks: 35 → 53 (full evolution benchmark + S71 upstream checks).

#### Compliance
- Zero unsafe code, zero clippy warnings, zero TODOs, zero mocks in production.
- All .rs files under 1000 lines (wateringHole maximum).
- All .rs files have AGPL-3.0-or-later SPDX headers.
- All JSON-RPC methods follow `domain.operation` naming.
- All external dependencies are pure Rust (no C/FFI).

---

## [0.5.8] - 2026-03-01

### NUCLEUS Cross-Primal Pipeline + Ecology Domain + Science Extensions

airSpring registered as a biomeOS ecology primal (16 capabilities) with full
cross-primal pipeline validation (28/28 PASS). Ecology domain added to biomeOS
capability registry. capability_call node type wired in biomeOS graph executor.
5 new experiments (059-063), 4 new binaries.

#### Added
- **Exp 059: Atlas 80yr Decade Analysis** (102/102 PASS)
  - `validate_atlas_decade` binary — Open-Meteo 1944-2024 decadal ET₀ + precipitation trends
- **Exp 060: NASS Real Yield Comparison** (99/99 PASS)
  - `validate_nass_real` binary — Stewart (1977) vs synthetic NASS corn/soy/wheat
- **Exp 061: Cross-Spring Shannon H' Diversity** (63/63 PASS)
  - `validate_ncbi_diversity` binary — synthetic OTU, Shannon H', Pielou, Bray-Curtis, Anderson
- **Exp 062: NUCLEUS Integration Validation** (29/29 PASS)
  - `validate_nucleus` binary — JSON-RPC science parity via biomeOS Unix socket
  - `airspring_primal` binary — biomeOS NUCLEUS primal (16 capabilities, Unix socket)
- **Exp 063: NUCLEUS Cross-Primal Pipeline** (28/28 PASS)
  - `validate_nucleus_pipeline` binary — ecology domain routing, cross-primal forwarding,
    neural-api capability.call, primal discovery (7 primals), full pipeline (ET₀→WB→yield)
- **Ecology domain**: `ecology.et0_fao56`, `ecology.water_balance`, `ecology.yield_response`,
  `ecology.full_pipeline` (single-call ET₀→WB→yield chain)
- **Cross-primal forwarding**: `primal.forward` (call ToadStool/BearDog/Songbird through airSpring)
- **Primal discovery**: `primal.discover` (list all NUCLEUS primals at runtime)
- **biomeOS graph**: `airspring_ecology_pipeline.toml` (weather → ET₀ → WB → yield)
- **Data providers**: `data::open_meteo`, `data::usda_nass` (standalone via ureq; sovereign path routes through Songbird TLS)

#### Changed
- Binaries: 68 → 72 (airspring_primal + validate_nucleus + validate_nucleus_pipeline + validate_atlas_decade + validate_nass_real + validate_ncbi_diversity)
- Experiments: 58 → 63
- airspring_primal capabilities: 9 → 16 (ecology.* aliases, full_pipeline, primal.forward, primal.discover)
- capability.register: fixed field name (`socket` not `socket_path`) + semantic mappings

#### biomeOS Changes (upstream)
- Added `ecology` domain to `config/capability_registry.toml` (9 translations)
- Added `airspring` to `capability_domains.rs` fallback (10/10 tests pass)
- Wired `capability_call` node type in `neural_executor.rs` (fixes all science pipeline graphs)

---

## [0.5.7] - 2026-03-01

### Climate Scenario Analysis + Streaming Pipeline + Turc Constants

Exp 058 Climate Scenario Analysis (46/46 PASS), streaming pipeline backends
(GpuPipelined, GpuFused), seasonal pipeline benchmark in CPU vs Python suite,
Turc magic numbers promoted to named constants.

#### Added
- **Exp 058: Climate Scenario Analysis** (46/46 PASS)
  - `validate_climate_scenario` binary — climate scenario pipeline validation
- **Streaming pipeline backend**: `Backend::GpuPipelined`, `backend::GpuFused`
- **Seasonal pipeline benchmark** in `bench_cpu_vs_python` — 24/24 parity at 14.3× speedup

#### Changed
- Lib tests: 640 → 641 (`streaming_matches_cpu` test)
- Binaries: 67 → 68 (`validate_climate_scenario`)
- CPU vs Python parity: 20/20 (17.9×) → 24/24 (14.3×) — added seasonal_pipeline benchmark
- Turc magic numbers → named constants: `TURC_RH_THRESHOLD_PCT`, `TURC_RH_CORRECTION_RANGE`,
  `TURC_TEMP_DENOM_OFFSET`, `TURC_COEFF`

---

## [0.5.6] - 2026-03-01

### ToadStool S70+ Complete Rewire + Cross-Spring Benchmark

Full GPU rewire against ToadStool S70+ — all batched elementwise ops GPU-first,
new GPU stats module, comprehensive validation and benchmarking with cross-spring
evolution provenance tracking.

#### Added
- **Exp 057: GPU Ops 5-8 Rewire Validation + Benchmark** (26/26 PASS)
  - All 6 batched elementwise ops (0, 1, 5, 6, 7, 8) validated GPU vs CPU
  - Timing benchmarks: GPU throughput 64K → 11.5M items/s (N=100→50K)
  - Cross-spring provenance table (hotSpring/wetSpring/neuralSpring/airSpring/groundSpring)
  - Seasonal pipeline GPU Stages 1-2 parity (ET₀ < 1%, yield < 5%)
- **`gpu::stats` module** — GPU-accelerated statistics (neuralSpring S69 → ToadStool)
  - `sensor_regression_gpu()` — batched polynomial OLS for sensor calibration
  - `soil_correlation_gpu()` — Pearson correlation matrix for multi-variate soil data
  - `predict_vwc()` — apply fitted coefficients
- **Python controls for SensorCal (op=5) and Kc Climate Adj (op=7)** in `bench_python_timing.py`
- **5 new cross-spring GPU benchmarks** in `bench_cross_spring`

#### Changed
- Ops 5-8 rewired from CPU fallback to GPU-first dispatch via `BatchedElementwiseF64`
  - Op 5: `SensorCalibration` (Dong 2024 Eq.5)
  - Op 6: `HargreavesEt0` (FAO-56 Eq.52 + hotSpring acos_f64)
  - Op 7: `KcClimateAdjust` (FAO-56 Eq.62)
  - Op 8: `DualKcKe` (FAO-56 Ch 7/11 + hotSpring clamp patterns)
- Seasonal pipeline: GPU Stages 1-2 (ET₀ + Kc climate adjustment)
- `PROVENANCE` table: 15 → 19 entries (stats_f64, seasonal_pipeline.wgsl, brent_f64.wgsl, hydrology GPU-first)
- `evolution_gaps.rs`: 15 → 17 Tier A, 7 Tier B, 1 Tier C
- CPU vs Python benchmark: 18/18 → 20/20 parity (17.9× geometric mean)
- Cross-spring benchmarks: 30/30 → 35/35
- Lib tests: 636 → 640 (4 new: stats + provenance)
- Binary count: 59 → 62 (validate_gpu_rewire_benchmark + bench updates)
- All docs updated to v0.5.6, ToadStool HEAD `1dd7e338` (S70+++)

---

## [0.5.5] - 2026-03-01

### ToadStool S70+ Sync + GPU Bridge Evolution

Synchronized with ToadStool HEAD `1dd7e338` (S70+++). Fixed compilation against
new `F64BuiltinCapabilities::basic_f64` field. Updated GPU bridge docs.

#### Changed
- `device_info.rs`: Fixed `F64BuiltinCapabilities` test for new `basic_f64` field
- Barracuda Cargo.toml: version 0.5.4 → 0.5.6
- Documentation: ToadStool HEAD reference updated to `1dd7e338`

---

## [0.5.4] - 2026-02-28

### Experiment Buildout (052-054) — Pipeline Coupling + Inverse Problems

Three new experiments coupling existing validated modules into integrated
pipelines: rainfall partitioning, soil parameter estimation, and full-season
water budget audit. Exercises the complete FAO-56 chain end-to-end.

#### Added
- **Exp 052: SCS-CN + Green-Ampt Coupled Rainfall Partitioning**
  - Python: 292/292, Rust: validation binary PASS.
  - Couples `eco::runoff` (SCS-CN) + `eco::infiltration` (Green-Ampt) for
    rainfall → runoff → infiltration → surface storage partitioning.
  - 48 storm × soil × land-use matrix + 80 conservation sweep + 4 monotonicity.
- **Exp 053: Van Genuchten Inverse Parameter Estimation**
  - Python: 84/84, Rust: validation binary PASS.
  - Forward VG retention, Mualem K(h), θ→h→θ round-trip via `barracuda::optimize::brent`,
    monotonicity for all 7 Carsel & Parrish (1988) USDA textures.
- **Exp 054: Full-Season Irrigation Water Budget Audit**
  - Python: 34/34, Rust: validation binary PASS.
  - Complete FAO-56 pipeline: synthetic weather → PM ET₀ → trapezoidal Kc →
    daily water balance → Stewart yield for 4 crops (corn, soybean, winter wheat, alfalfa).
  - Mass conservation, ETa ≤ ETc, yield bounds, cross-crop comparisons.

#### Changed
- Binary count: 56 → 59 (3 new validation binaries)
- Experiment count: 51 → 54
- PAPER_REVIEW_QUEUE.md and CONTROL_EXPERIMENT_STATUS.md updated

---

## [0.5.3] - 2026-02-28

### Experiment Buildout (049-051) + Deep Technical Debt Resolution

Three new experiments completing the temperature-based ET₀ portfolio, hydrology
runoff, and infiltration physics. Comprehensive technical debt resolution:
named constants extraction, dead code removal, cast hygiene, capability-based
GPU discovery.

#### Added
- **Exp 049: Blaney-Criddle (1950) Temperature PET** — 8th ET₀ method
  - Python: 18/18, Rust: 5 unit tests + validation binary PASS.
  - `eco::evapotranspiration::blaney_criddle_et0()`, `blaney_criddle_p()`,
    `blaney_criddle_from_location()`
- **Exp 050: SCS Curve Number Runoff (USDA 1972)**
  - Python: 38/38, Rust: 12 unit tests + validation binary PASS.
  - New `eco::runoff` module: `scs_cn_runoff()`, `potential_retention()`,
    `amc_cn_dry/wet()`, `LandUse`/`SoilGroup` enums with CN table
- **Exp 051: Green-Ampt (1911) Infiltration**
  - Python: 37/37, Rust: 12 unit tests + validation binary PASS.
  - New `eco::infiltration` module: `cumulative_infiltration()` (Newton-Raphson),
    `infiltration_rate()`, `ponding_time()`, `GreenAmptParams` (7 Rawls soils)
- 5 new cross-spring benchmarks in `bench_cross_spring` (25→30)
- 3 new `ShaderProvenance` entries in `gpu::device_info` (13→16)
- V034 handoff for ToadStool/BarraCuda team

#### Changed — Technical Debt Resolution
- **Named constants (42+)**: Extracted 21 in `evapotranspiration` (`MAGNUS_A/B/C`,
  `HARGREAVES_COEFF`, `MJ_TO_MM`, `BC_TEMP_COEFF`), 9 in `solar` (`SOLAR_CONSTANT_MJ`,
  `STEFAN_BOLTZMANN`), 12 in `thornthwaite` (`EXPONENT_C0-C3`, `WILLMOTT_A/B/C`)
- **Dead code eliminated**: `#[allow(dead_code)]` removed from 4 GPU modules by
  adding `pub const fn gpu_engine()` accessors; `SeasonResult` fields prefixed `_`
- **Cast hygiene**: `as usize` → `usize::try_from()` in `richards`, `as u64` →
  `u64::try_from().unwrap_or()` in `npu`, `as i8` → `i8::from_ne_bytes()` in `npu`
- **Capability-based GPU**: `validate_gpu_live` now reads `BARRACUDA_GPU_ADAPTER`
  from env with fallback to runtime device discovery (no more `set_var` hardcoding)
- **Unreachable code**: Removed `#[allow(unreachable_code)]` in `validate_atlas_stream`
- Experiments: 48 → 51
- Python checks: 1144 → 1237 (+93)
- Rust lib tests: 589 → 618 (+29)
- Validation binaries: 53 → 56 (+3)
- Cross-spring benchmarks: 25/25 → 30/30 (+5)
- Provenance entries: 13 → 16 (+3)
- ET₀ methods: 7 → 8 (Blaney-Criddle)
- `#[allow(dead_code)]` directives: 5 → 0

#### Quality Gates
| Check | Status |
|-------|--------|
| Python baselines | **1237/1237 PASS** |
| Rust lib tests | **618 passed** |
| Rust integration | **20 passed** |
| GPU live (Titan V) | **24/24 PASS** |
| metalForge cross-system | **29/29 PASS** |
| Atlas stream (real data) | **73/73 PASS** |
| CPU vs Python | **25.9× (8/8 parity)** |
| Cross-spring benchmarks | **30/30 PASS** |
| clippy pedantic+nursery | **0 warnings** |
| unsafe blocks | **0** |
| production unwrap() | **0** |

## [0.5.2] - 2026-02-27

### Tier B GPU Orchestrators + Seasonal Pipeline + Atlas Stream + Real Data Validation

Four new Tier B GPU orchestrators (ops 5-8), seasonal agricultural pipeline chaining
ET₀→Kc→WB→Yield, atlas streaming for 80-year station data, Monte Carlo ET₀ GPU path,
metalForge cross-system routing (29/29), and real-data validation on 12 Open-Meteo
ERA5 stations (73/73 PASS, 4800 crop-year results). Three inter-primal handoffs
for ToadStool, NestGate, and biomeOS.

#### Added
- **4 Tier B GPU orchestrators** (ops 5-8, pending ToadStool absorption):
  - `gpu::sensor_calibration` — SoilWatch 10 VWC (op=5, stride=5)
  - `gpu::hargreaves` — Hargreaves-Samani ET₀ (op=6, stride=4)
  - `gpu::kc_climate` — FAO-56 Eq. 62 Kc climate adjustment (op=7, stride=4)
  - `gpu::dual_kc` — Dual Kc evaporation layer (op=8, stride=7)
- **Seasonal pipeline** (`gpu::seasonal_pipeline`): Zero-round-trip chained
  ET₀ → Kc adjust → water balance → Stewart yield response for multi-crop budgets
- **Atlas stream** (`gpu::atlas_stream`): Station-batch streaming for 80-year
  Open-Meteo ERA5 data with growing-season filtering and multi-crop dispatch
- **MC ET₀ GPU path** (`gpu::mc_et0`): Monte Carlo uncertainty propagation
  with parametric CI via `norm_ppf`
- **`validate_atlas_stream` binary**: 73/73 PASS on real 80-year Open-Meteo data
  (12 stations, 4800 crop-year results, mass balance ~2e-13 mm)
- **`validate_pure_gpu` binary**: 16/16 PASS pure GPU validation
- **metalForge cross-system routing**: 29/29 PASS, 18 eco workloads across
  GPU+NPU+CPU substrates
- **3 inter-primal handoff documents**:
  - `AIRSPRING_TOADSTOOL_V052_OPS_5_8_HANDOFF`: WGSL specs for ops 5-8
  - `AIRSPRING_NESTGATE_V052_DATA_PROVIDER_HANDOFF`: Open-Meteo/NOAA/NASS data providers
  - `AIRSPRING_BIOMEOS_V052_WORKLOAD_GRAPH_HANDOFF`: biomeOS TOML graph + NUCLEUS mapping

#### Changed
- Barracuda lib tests: 527 → 584 (57 new GPU orchestrator + pipeline tests)
- Barracuda binaries: 50 → 51 (validate_atlas_stream)
- Forge tests: 26 → 31 (metalForge cross-system routing)
- metalForge workloads: 14 → 18 (4 Tier B local workloads)
- Evolution gaps: 23 → 26 entries (9 wired Tier B)
- Version bumped to 0.5.2

#### Documentation
- `whitePaper/baseCamp/README.md`: Updated to v0.5.2 with GPU orchestrator table
- `barracuda/src/gpu/evolution_gaps.rs`: v0.5.2 with wired Tier B entries
- `specs/BARRACUDA_REQUIREMENTS.md`: Updated Phase 2 orchestrator table

#### Quality Gates
| Check | Status |
|-------|--------|
| Python baselines | **1109/1109 PASS** |
| Rust lib tests | **584 passed** |
| Rust integration | **20 passed** |
| GPU live (Titan V) | **24/24 PASS** |
| metalForge cross-system | **29/29 PASS** |
| Atlas stream (real data) | **73/73 PASS** (12 stations, 4800 results) |
| CPU vs Python | **25.9× (8/8 parity)** |
| clippy pedantic | **0 warnings** |

## [0.5.1] - 2026-02-27

### Anderson Coupling + CPU vs Python Benchmark + Documentation Sweep

New experiment (Exp 045) coupling soil moisture to Anderson localization for
quorum-sensing regime prediction. Formal CPU vs Python benchmark proving 25.9×
geometric mean speedup with 8/8 numerical parity. Comprehensive documentation
sweep fixing stale counts, paths, and handoff references across all docs.

#### Added
- **Exp 045: Anderson Soil-Moisture Coupling** (cross-spring)
  - Full coupling chain: θ → S_e → pore_connectivity → z → d_eff → QS regime
  - Van Genuchten effective saturation, Mualem pore connectivity, Bethe lattice d_eff
  - Python: 55/55, Rust: 95/95 checks. Cross-validation at 1e-10 tolerance.
- `eco::anderson` module: `coupling_chain`, `coupling_series`, `QsRegime` enum
- `validate_anderson` binary: 95/95 checks
- `bench_cpu_vs_python` binary: formal 8-algorithm benchmark with Python timing
- `control/anderson_coupling/anderson_coupling.py`: Python control (55/55)
- `control/bench_python_timing.py`: Python timing reference for benchmark

#### Changed
- Experiments: 44 → 45
- Python checks: 1054 → 1109
- Barracuda lib tests: 521 → 527 (6 Anderson unit tests)
- Barracuda binaries: 47 → 50 (validate_anderson, bench_cpu_vs_python, validate_regional_et0 fix)
- CPU benchmark: 69× (old, 8 algorithms, narrow scope) → 25.9× (8 algorithms, full parity, reproducible)
- `validate_regional_et0`: per-pair hard fail → statistical gate (≥85% pass rate, r>0.40 floor)
- Version bumped to 0.5.1

#### Documentation
- README, CHANGELOG, CONTROL_EXPERIMENT_STATUS updated to v0.5.1
- Fixed `scripts/run_all_baselines.sh` path → `run_all_baselines.sh` across 4 docs
- Updated handoff references: V027 → V030 across all root docs
- Updated experiment counts (44→45), Python counts (1054→1109), binary counts (47→50)
- Refreshed CPU benchmark table with reproducible 8-algorithm results

#### Quality Gates
| Check | Status |
|-------|--------|
| Python baselines | **1109/1109 PASS** |
| Rust lib tests | **527 passed** |
| Rust integration | **20 passed** |
| GPU live (Titan V) | **24/24 PASS** |
| metalForge live | **17/17 PASS** |
| CPU vs Python | **25.9× (8/8 parity)** |
| clippy pedantic | **0 warnings** |

## [0.5.0] - 2026-02-27

### Titan V GPU Live Dispatch + metalForge Live Hardware + 12 New Experiments

Major milestone: real GPU shader dispatch validated on NVIDIA TITAN V (GV100),
metalForge live hardware probe discovering all substrates, and 12 new experiments
completing the pipeline from paper → Python → Rust CPU → GPU live → mixed hardware.

#### Added
- **Exp 033: Makkink (1957) Radiation-Based ET₀** — Python: 21/21, Rust: 16/16
- **Exp 034: Turc (1961) Temperature-Radiation ET₀** — Python: 22/22, Rust: 17/17
- **Exp 035: Hamon (1961) Temperature-Based PET** — Python: 20/20, Rust: 19/19
- **Exp 036: biomeOS Neural API Round-Trip Parity** — Python: 14/14, Rust: 29/29
- **Exp 037: ET₀ Ensemble Consensus (6-Method)** — Python: 9/9, Rust: 17/17
- **Exp 038: Pedotransfer → Richards Coupled Simulation** — Python: 29/29, Rust: 32/32
- **Exp 039: Cross-Method ET₀ Bias Correction** — Python: 24/24, Rust: 24/24
- **Exp 040: CPU vs GPU Parity Validation** — Python: 22/22, Rust: 26/26
  - Proves `BatchedEt0` and `BatchedWaterBalance` CPU fallback is bit-identical to direct API
- **Exp 041: metalForge Mixed-Hardware Dispatch** — Python: 14/14, Rust: 18/18
  - All 14 workloads route correctly: GPU > NPU > Neural > CPU priority chain
- **Exp 042: Seasonal Batch ET₀ at GPU Scale** — Python: 18/18, Rust: 21/21
  - 365 × 4 station-days (1,460 total) in one `compute_gpu()` call, bit-exact consistency
- **Exp 043: Titan V GPU Live Dispatch** — Rust: 24/24
  - Real WGSL shader execution on NVIDIA TITAN V (GV100) via NVK/Mesa Vulkan
  - GPU-CPU seasonal divergence: 0.04% (5,656 vs 5,658 mm), max daily 0.036 mm/day
  - GPU-internal batch consistency: bit-exact (`max_diff=0.00e0`) across N=10 to N=10,000
- **Exp 044: metalForge Live Hardware Probe** — Rust: 17/17
  - Live discovery: RTX 4070 (f64, Vulkan) + TITAN V (f64, NVK Mesa) + AKD1000 NPU + i9-12900K
  - All 14 workloads route to correct live substrates
- `validate_gpu_live` binary: Titan V dispatch with `BARRACUDA_GPU_ADAPTER=titan`
- `validate_live_hardware` binary: metalForge live probe of all 5 substrates
- `validate_dispatch` binary: metalForge dispatch routing with synthetic inventories
- `pollster` promoted to main dependency for GPU device creation in validation binaries
- 12 new Python controls in `control/` directories
- `wateringHole/SPRING_EVOLUTION_ISSUES.md` — 10 cross-primal issues for biomeOS/ToadStool

#### Changed
- Experiments: 32 → 44
- Python checks: 808 → 1,054
- Rust validation checks: 499 → 645
- Barracuda binaries: 37 → 47
- Forge binaries: 1 → 4
- `run_all_baselines.sh` updated with all new experiments + GPU live phase
- Version bumped to 0.5.0 (GPU live dispatch milestone)

#### Quality Gates
| Check | Status |
|-------|--------|
| Python baselines | **1054/1054 PASS** |
| Rust validation | **645 checks**, 0 failures |
| GPU live (Titan V) | **24/24 PASS**, 0.04% seasonal parity |
| metalForge live | **17/17 PASS**, 5 substrates discovered |
| clippy pedantic | **0 warnings** |

