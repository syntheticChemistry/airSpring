# CONTROL EXPERIMENT STATUS — page 2 of 2

**Phase 1 (Rust — 46/46 PASS):**
- [x] Climate scenario generation and perturbation
- [x] ET₀ → water balance → yield pipeline under scenarios
- [x] Mass balance, physical bounds, cross-scenario consistency

**Binary**: `validate_climate_scenario`

---

### Experiment 079: Monte Carlo ET₀ Uncertainty Propagation — PHASE 0+1 COMPLETE

**Goal**: Propagate measurement uncertainties through the FAO-56 Penman-Monteith
equation via Monte Carlo simulation. Validates the `gpu::mc_et0` CPU and GPU
paths against Python baselines.

**Phase 0 (Python baseline — 12/12 PASS):**
- [x] MC propagation through FAO-56 PM (N=2000, seed=42)
- [x] Zero uncertainty → zero spread
- [x] High uncertainty → wider CI
- [x] Arid vs humid climate gradient
- [x] Convergence analysis (std stabilises with N)

**Phase 1 (Rust — 26/26 PASS):**
- [x] `gpu::mc_et0::mc_et0_cpu` — deterministic MC propagation
- [x] `validate_mc_et0` binary: 26/26 checks vs benchmark JSON
- [x] Cross-climate: arid ET₀ > humid ET₀, plausible ranges
- [x] Parametric CI consistent with empirical percentiles
- [x] Determinism: same seed → identical output

**Binary**: `validate_mc_et0`

---

### Experiment 080: Bootstrap & Jackknife CI for Seasonal ET₀ — PHASE 0+1 COMPLETE

**Goal**: Validate GPU-accelerated bootstrap mean CI and leave-one-out
jackknife variance estimation on seasonal ET₀ data (153-day Michigan
growing season).

**Phase 0 (Python baseline — 18/18 PASS):**
- [x] Bootstrap 95% CI for mean ET₀ (B=1000)
- [x] Jackknife mean variance (leave-one-out)
- [x] Known analytical: [1..10] mean=5.5, jackknife var≈0.917
- [x] Small sample wider CI, constant data zero variance

**Phase 1 (Rust — 20/20 PASS):**
- [x] `gpu::bootstrap::GpuBootstrap` (CPU path) — bootstrap CI
- [x] `gpu::jackknife::GpuJackknife` (CPU path) — jackknife variance
- [x] `validate_bootstrap_jackknife` binary: 20/20 checks
- [x] Bootstrap/Jackknife SE agreement (ratio ≈ 1.0)

**Binary**: `validate_bootstrap_jackknife`

---

### Experiment 081: Standardized Precipitation Index (SPI) — PHASE 0+1 COMPLETE

**Goal**: Implement the McKee et al. (1993) SPI drought classification
algorithm. New `eco::drought_index` module with gamma MLE fitting and
standard normal transformation for multi-scale drought analysis.

**Phase 0 (Python baseline — 17/17 PASS):**
- [x] SPI-1, SPI-3, SPI-6, SPI-12 on 5-year synthetic Michigan precip
- [x] Gamma MLE fit (Thom 1958 approximation)
- [x] WMO drought classification (7 categories)
- [x] Scale ordering: SPI-3 smoother than SPI-1

**Phase 1 (Rust — 20/20 PASS):**
- [x] `eco::drought_index` — `compute_spi()`, `gamma_mle_fit()`, `DroughtClass`
- [x] `validate_drought_index` binary: 20/20 checks
- [x] SPI values ≥90% within 0.1 of Python baseline
- [x] Mean ≈ 0, std ≈ 1 (standard normal property)

**Binary**: `validate_drought_index`

---

### Experiment 082: Cross-Spring Modern Systems Validation — PHASE 1 COMPLETE

**Goal**: Validate the complete modern upstream integration — barraCuda HEAD,
toadStool S130+, coralReef Phase 10. Exercises provenance registry, cross-spring
matrix, `PrecisionRoutingAdvice`, `regularized_gamma_p` lean, `gpu::autocorrelation`,
special functions, and cross-spring shader flows.

**Phase 1 (Rust — 36/36 PASS):**
- [x] Provenance registry: 28 shaders, 10 evolution events, all 5 springs
- [x] Cross-spring matrix: every spring contributes AND consumes
- [x] `regularized_gamma_p` delegation (v0.7.5 lean from `eco::drought_index`)
- [x] `gpu::autocorrelation` — wraps upstream `AutocorrelationF64`, NVK zero-output CPU fallback
- [x] Special functions: upstream `digamma`, `beta`, `ln_beta`, `norm_ppf`
- [x] `PrecisionRoutingAdvice` from `DevicePrecisionReport`
- [x] airSpring provenance integration (≥5 upstream shaders, evolution report)

**Binary**: `validate_cross_spring_modern`

### Experiment 083: NUCLEUS Modern Deployment Validation — PHASE 1 COMPLETE

**Goal**: End-to-end validation of biomeOS/NUCLEUS integration with v0.7.5
capabilities. Exercises NUCLEUS atomic detection, primal socket discovery,
JSON-RPC capability enumeration, new science endpoints (SPI, autocorrelation,
gamma CDF), full ecology pipeline, cross-primal discovery, and GPU precision
routing.

**Phase 1 (Rust — 43/43 PASS):**
- [x] NUCLEUS atomic detection: Tower (BearDog+Songbird+SkunkBat) LIVE, Node (+ToadStool) LIVE
- [x] Primal socket discovery and health check
- [x] v0.7.5 capability enumeration: 35 capabilities (was 30), new SPI/ACF/gamma_cdf
- [x] SPI drought index via JSON-RPC: parity direct vs RPC, upstream provenance
- [x] Autocorrelation via JSON-RPC: cross-spring provenance (hotSpring→neuralSpring→airSpring)
- [x] Gamma CDF via JSON-RPC: upstream `regularized_gamma_p` lean confirmed
- [x] Full ecology pipeline via JSON-RPC: ET₀→water_balance→yield
- [x] Cross-primal discovery: 7 primals in ecosystem
- [x] ToadStool socket detected
- [x] GPU precision routing: `Df64Only`, `Hybrid` Fp64 strategy

**Binary**: `validate_nucleus_modern`

---

## Evolution Roadmap

```
Track 1 (Precision Agriculture):
  Phase 0  [COMPLETE]: Python baselines — 1284/1284 PASS (57 experiments)
  Phase 0+ [COMPLETE]: Real data pipeline — 15,300 station-days, ET₀ R²=0.97
  Phase 1  [COMPLETE]: Rust validation — 1,061 lib + 316 integration/doc (1,373 barracuda) + 69 forge = 1,446 total tests, 98 binaries
  Phase 1.5[COMPLETE]: CPU benchmark — Rust 14.3× faster than Python (24/24 parity)
  Phase 2  [COMPLETE]: Cross-validation — 75/75 MATCH (Python↔Rust, tol=1e-5)
  Phase 2.5[COMPLETE]: Ops 5-8 GPU-first — 4 orchestrators rewired (ToadStool S70+ absorbed)
  Phase 2.6[COMPLETE]: Seasonal pipeline — GPU Stages 1-2 (ET₀ + Kc), 73/73 real data (12 stations)
  Phase 3  [COMPLETE]: GPU bridge — 15 Tier A modules wired to ToadStool primitives
  Phase 3.5[COMPLETE]: NPU edge — AKD1000 live, 3 experiments, ~48µs inference
  Phase 3.7[COMPLETE]: metalForge mixed — CPU+GPU+NPU substrate routing, 18 eco workloads
  Phase 3.8[COMPLETE]: Cross-system routing — 29/29 PASS, NUCLEUS atomic ready
  Phase 3.9[COMPLETE]: Mixed pipeline — NPU→GPU PCIe bypass, NUCLEUS atomics, biomeOS graphs
  Phase 3.9+[COMPLETE]:NUCLEUS primal — 16 capabilities, ecology domain, 29/29 parity (Exp 062)
  Phase 4.0[COMPLETE]: Cross-primal pipeline — capability.call routing, 28/28 PASS (Exp 063)
  Phase 4.1:           Penny irrigation (sovereign, consumer hardware)

Track 2 (Environmental Systems):
  Phase B0 [COMPLETE]: HYDRUS Richards + biochar isotherms + CW2D (Python + Rust)
  Phase B1:            Contaminant transport + adsorption (scipy validation)
  Phase B2:            GPU acceleration (field-scale PDE, Monte Carlo)
  Phase B3:            Sovereign remediation monitoring
```

### GPU Acceleration Targets — Track 1

| Pipeline Stage | Current Tool | GPU Potential | Why |
|---------------|-------------|:------------:|-----|
| ET₀ computation (hourly) | Python/Excel | **High** | Embarrassingly parallel across stations/fields |
| Sensor calibration | scipy curve_fit | **Medium** | Nonlinear least squares on GPU |
| Spatial interpolation (kriging) | R gstat / Python pykrige | **High** | Large matrix operations → ToadStool |
| Water balance (field grid) | Spreadsheet | **High** | Per-cell parallel on GPU |
| IoT stream processing | Python/Node-RED | **High** | Real-time edge inference |
| Irrigation scheduling | Custom | **High** | Model-predictive control on GPU |

### GPU Acceleration Targets — Track 2

| Pipeline Stage | Current Tool | GPU Potential | Why |
|---------------|-------------|:------------:|-----|
| Richards equation solver | HYDRUS (Fortran) | **High** | Finite element/volume on GPU mesh |
| Advection-dispersion | HYDRUS/MODFLOW | **High** | Stencil operations → GPU native |
| Adsorption isotherms | scipy curve_fit | **Medium** | Batch fitting across materials |
| Monte Carlo UQ | Custom Python | **High** | Massively parallel → GPU |
| Signal propagation (LPWAN) | MATLAB ray tracing | **High** | Ray tracing is GPU's raison d'etre |

### Shared GPU Kernels (Cross-Spring)

| Kernel | airSpring Use | wetSpring Use | hotSpring Use |
|--------|-------------|-------------|-------------|
| ODE/PDE solver | Richards equation | — | HFB eigensolve |
| Time series filter | Sensor smoothing | LC-MS chromatogram | — |
| Nonlinear fitting | Calibration curves, isotherms | Peak fitting | SEMF optimization |
| Spatial interpolation | Kriging (soil moisture) | — | — |
| Monte Carlo | Uncertainty quantification | Rarefaction | Nuclear EOS |
| Matrix operations | Covariance (kriging) | Distance matrices | Overlap matrices |
| Reduction | Temporal aggregation | Peak areas | Binding energy sums |

---

## Relationship to wetSpring

wetSpring and airSpring share the same agricultural/environmental ecosystem:

| Aspect | wetSpring | airSpring |
|--------|-----------|-----------|
| Focus | Points in a system | The system itself |
| Samples | Water samples, microbiome, analytes | Fields, soil profiles, sensor networks |
| Chemistry | PFAS detection, LC-MS metabolomics | Soil chemistry, nutrient transport |
| Biology | Microbial communities (16S) | Crop physiology, ET |
| Physics | — | Fluid dynamics (Richards eq), radiation (PAR) |
| IoT | — | Soil moisture, weather, leaf wetness sensors |
| Dr. Dong's water quality work | **In wetSpring** (analyte data) | — |
| Dr. Dong's irrigation/sensing | — | **In airSpring** (system data) |
| Dr. Jones's PFAS work | **In wetSpring** (LC-MS, screening) | Expanded by airSpring (soil remediation) |

---

*Initialized: February 16, 2026 — Updated: May 23, 2026 (v0.10.0, Wave 46+ Post-Primordial)*
*90 experiments (87 + 3 composition crates), 1284/1284 Python, 1,061 lib + 316 integration/doc + 69 forge = 1,446 total tests, 98 binaries, 381/381 validation, 146/146 evolution, 33/33 cross-validation, 14.3× CPU speedup (25/25 algorithms, 21/21 CPU-GPU parity modules), barraCuda 0.4.0 (wgpu 28), Rust Edition 2024. biomeOS niche: 57 capabilities, 7 deploy graphs (incl. skunkBat). 61 centralized method constants (methods.rs). **10 UniBin validation scenarios.** guideStone Level 4 (targeting L6, certification L0-L6). Wave 107: 491-method canonical registry sync. 60 tolerances in 5 submodules. 90.56% line coverage (fail-under-lines 90). cargo-deny 0.19 clean. 25 notebooks (20 paper + 5 sporePrint). capability_registry.toml + deny.toml at workspace root. musl static 3.3 MB. May 23, 2026.*
*8 ET₀ methods + SCS-CN runoff + Green-Ampt infiltration + coupled runoff-infiltration + VG inverse + full-season WB + Exp 058 Climate Scenario (46/46).*
*Niche adapter (57 capabilities, Wave 17 `primal.announce` + `nest.store`/`nest.commit` signal dispatch). Atlas decade 80yr (102/102). NASS real (99/99). NCBI diversity (63/63).*
*25 Tier A + 6 GPU-local modules. Ops 5-8 GPU-first (ToadStool S87). GPU stats (neuralSpring S69).*
*Seasonal pipeline GPU Stages 1-3. 73/73 atlas PASS (12 stations, 4800 results). 146/146 + 32/32 cross-spring benchmarks (Exp 077). Exp 064-069 immunological Anderson (Paper 12).*
*metalForge 27 workloads, 29/29 cross-system. AKD1000 NPU live (3 experiments).*
*Quality: zero unsafe in production, zero panic!() in library code, zero clippy pedantic + nursery warnings on library, zero #[allow()] in library code (all redundant cast allows removed, all production allows evolved to targeted #[expect()] with reasons). Validation binaries use structured exit(1) instead of panic. ecoBin-clean default build (standalone-http opt-in). UniBin subcommands (server/status/version/capabilities). AGPL-3.0-or-later.*
