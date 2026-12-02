# CHANGELOG — page 1 of 4

# Changelog

All notable changes to airSpring follow [Keep a Changelog](https://keepachangelog.com/).

## [Unreleased] - 2026-08-03

### Wave 156b — Deep Debt Resolution + Workspace Consolidation (2026-08-03)

- **Workspace consolidation**: Root `Cargo.toml` with 5 members, shared `[workspace.dependencies]` (16 deps), `[workspace.package]`, `[workspace.lints.clippy]`, single `Cargo.lock`. Optimizes compile times and enforces uniform lint/dep versions.
- **Stub evolution**: `eco/correction.rs` `cfg(not(feature = "local"))` stubs replaced with pure-Rust implementations (OLS, Cramer's rule, Tikhonov regularization). No feature gates on math functions.
- **SPI/gamma pure-Rust**: `eco/drought_index.rs` `cfg(not(feature = "local"))` NaN stubs replaced with pure-Rust regularized gamma function (series + CF), Lanczos `ln_gamma`, and Abramowitz & Stegun inverse normal CDF. All SPI/drought tests now run in IPC-only builds.
- **Panicking ctor evolution**: `OpenMeteoProvider::new()` and `NassProvider::new()` evolved from `.expect()` panic to fallible `Result<Self, DataError>`. Zero panicking constructors in library code.
- **Hardcoding elimination**: `provenance.rs` + `provenance_tests.rs` camelCase literals → `primal_names::*`, `validate_gate_composition.rs` → `PRIMAL_NAME`, `neural.rs` → `BIOMEOS_SOCKET_SUBDIR`/`NEURAL_API_DRIVER`, `provider.rs` → `SOCKET_DIR_SEGMENT`.
- **Lint hygiene**: `#[allow]` → `#[expect(reason)]` in `tests/common/mod.rs` and `exp003`. Consistent `#[expect]` with reasons throughout.
- **GPU test centralization**: `gpu_or_skip!` macro in `testutil/mod.rs` replaces 52/60 inline skip patterns across 23 GPU test modules + 2 integration tests.
- **File size compliance**: `richards.rs` 826→796L (helper extraction), `nucleus.rs` 829→272+612L (split to `nucleus/{mod,mesh}.rs`). Zero files over 800L.
- **Coverage push**: 1,222 → 1,240 tests. New tests: pure-Rust gamma/norm_ppf/SPI (8), foundation targets run/extract coverage (4), validation sink emit paths (4), extract_result_value branches (2).
- **Stale doc cleanup**: "ureq fallback" → "Songbird IPC" in `open_meteo.rs`.
- **Gate migration**: westGate Data NAS (519 GB / 130 datasets). Docs updated throughout.
- **1,172 lib + 68 forge = 1,240 tests**, 0 clippy warnings, clean fmt/doc, 84.30% line coverage.

### Wave 107 — 4-Gate Mesh Collective Sync (2026-06-10)

- **Canonical registry sync 474→491**: 17 new upstream methods since Wave 60 (topology-aware routing, `method.describe`, socket cleanup). Cross-sync assertion updated to `>= 491`.
- **NUCLEUS 13/13 FULL**: eastGate elevated from 12/12 to 13/13 (skunkBat now clean — TCP 9750 resolved upstream). All primals operational from plasmidBin.
- **bingoCube path dep fix**: `primalTools/bingoCube/nautilus` → `infra/bingoCube/nautilus` (repo relocated to infra/).
- **4-gate collective operational**: eastGate (hub, :7700), golgiBody VPS, ironGate, southGate. Topology-aware routing via Songbird `ipc.resolve` MeshRelay endpoints.
- **barraCuda `method.describe` SHIPPED**: 97 methods, runtime introspection available for composition debugging.
- **Primal socket cleanup**: 4/5 primals (sweetGrass, barraCuda, coralReef, squirrel) now have zero `/tmp` artifacts — 3-tier socket resolution. toadStool last to migrate.
- **1,061 lib tests pass**, 2 clippy warnings (pre-existing `too_many_lines`), cross-sync validates live against canonical 491.
- **20-file doc sweep**: All active documentation updated for Wave 107 metrics (canonical 491, NUCLEUS 13/13, 39-repo manifest, topology-aware routing).

### Wave 60 Eukaryotic / Pre-Covalent + Triad Alignment (2026-05-29)

- **Canonical registry sync 458→474**: Cross-sync test now validates against 474-method canonical registry (Wave 60 triad expansion: rootPulse, ecosystem, coordination domains). Test path fixed — was silently skipping canonical validation due to wrong `../../../primalSpring/` path (should be `../../../springs/primalSpring/`). 12 doc files updated.
- **Manifest-driven cascade-pull**: `ecosystem_manifest.toml` (38 repos, v2.0.0) + `.gate` identity file + `--clone-missing` all working. Re-ran: 36/38 synced from Forgejo (2 known merge conflicts in wetSpring/healthSpring). Symlinked manifest into `scripts/` to fix SCRIPT_DIR resolution.
- **Neural API Coordination Triad absorbed**: quorumSignal (sense) / rootPulse (action) / waterFall (sync) — airSpring consumes triad graphs, does not implement them. 23 signal graphs (5 rootPulse + 3 ecosystem + 15 existing) documented. New upstream methods noted: `dag.branch/merge/diff/federate`, `content.sync/replicate`, `mesh.discover_remotes/mirror/publish`.
- **1061 lib tests pass**, 0 clippy warnings, cross-sync validates live against canonical 474.
- **golgiBody periplasm live**: Sovereign Forgejo at `git.primals.eco` (SSH :2222). WaterFall sync via `cascade-pull.sh --gate eastGate --source forgejo` pulls 38-repo manifest profile.
- **AAR updated**: Earlier AAR findings (hostname, missing clone, .gate file) addressed by upstream primalSpring Wave 60 manifest-driven refactor. Remaining gaps: shared target directory, co-tenant contamination.

### Wave 50 Post-Primordial Absorption + Covalent HPC (2026-05-25 PM)

- **Post-primordial verified**: Zero `target/release/` primal hardcodes in airSpring code, tools, or scripts. All NUCLEUS primal binaries from plasmidBin exclusively.
- **Songbird mesh seeded**: `mesh.init` with `node_id=eastGate`, bootstrap peer `192.168.1.238:7700` (ironGate). ironGate TCP reachable — `discovery.peers` returns 0 peers (async seeding, ironGate not yet seeded with eastGate).
- **Cross-gate capability.call explored**: ironGate Songbird TCP endpoint responds to `capability.list` and `discovery.peers`. `capability.call` routes through biomeOS mesh dispatch (not direct Songbird HTTP) — architecture confirmed.
- **Neuromorphic Akida explored**: BrainChip AKD1000 present on PCIe 07:00.0 (IOMMU group 21). BAR regions disabled, no kernel driver loaded, no `/dev/akida*`. toadStool reports `neural_compute` workload type supported but 0 VFIO devices. **Blocker**: Akida driver/firmware installation needed before toadStool can dispatch neuromorphic workloads.

### Wave 49 Post-Primordial Deployment + Covalent Mesh (2026-05-25)

- **Primordial patterns cut**: Removed stale `beardog` from `~/.cargo/bin/`. `toadstool` in `/usr/local/bin/` flagged (needs sudo). Zero primordial deployment patterns in airSpring code — all primal binaries sourced from plasmidBin exclusively.
- **NUCLEUS 12/12 ALIVE**: All primals healthy including petalTongue (stale socket cleanup). plasmidBin auto-detect working — no env vars needed.
- **Federation LAN-reachable**: Songbird TCP federation now binds `0.0.0.0:7700` (was `127.0.0.1:7700` in Wave 48). LAN IP 192.168.1.144:7700 verified reachable. `discovery.peers` responds on UDS, localhost TCP, and LAN TCP.
- **Known pipeline debt documented**: petalTongue `--family-id` env workaround, stale socket cleanup, loamSpine Tokio panic, Songbird sled DB corruption — all per Wave 49 advisory.

### Wave 48 Covalent Mesh — Sound Off (2026-05-25)

- **eastGate self-report**: Gate Deployment section in CONTEXT.md updated — eastGate, i9-12900 / RTX 4070 / Akida NPU / 32GB, co-residents primalSpring (coord) + neuralSpring + groundSpring.
- **NUCLEUS + federation live**: 11/12 primals ALIVE (petalTongue socket-only), Songbird TCP federation on port 7700 active. `SONGBIRD_FEDERATION_PORT=7700` nucleus_launcher.sh start.
- **airSpring cell deployed**: `cell_launcher.sh airspring start` — `airspring_primal` running on `airspring-nucleus01.sock`, family `nucleus01`, 46 capabilities. Binary built from local Rust source, symlinked into plasmidBin.
- **Discovery mesh verified**: `discovery.peers` via Songbird UDS + TCP (port 7700 `/jsonrpc`) confirmed operational. 0 peers (expected — other gates offline on current LAN segment).
- **Cross-gate ready**: biomeOS v3.75 mesh dispatch, toadStool S274 yield-to-owner, Songbird Wave 211–214 federation all available on eastGate.

### Wave 46+ Post-Primordial Gate Deployment (2026-05-23 PM)

- **eastGate assignment confirmed**: i9-12900, RTX 4070, Akida NPU; co-tenant: primalSpring (coord), neuralSpring.
- **Gate composition validator**: New `validate_gate_composition` binary (Exp 094-AS) — 6-phase live NUCLEUS probe: 10 primals + biomeOS discovery/health, capability domain routing, provenance trio, NeuralBridge observatory, NestGate CAS, airSpring composition.status.
- **Proto-nucleate analyzed**: `niche-airspring` = 10 primals (beardog, songbird, skunkbat, toadstool, barracuda, coralreef, nestgate, rhizocrypt, loamspine, sweetgrass) from `downstream_manifest.toml`.
- **Gate deployment handoff**: First ecosystem-wide `*GATE_DEPLOYMENT*` handoff — `AIRSPRING_GATE_DEPLOYMENT_MAY23_2026.md`.
- **Deployment pipeline mapped**: `fetch_primals.sh` → `nucleus_launcher.sh` → `validate_gate_composition` → `airspring validate` → `validate_nucleus_pipeline`.

### Wave 46 Absorption (2026-05-23)

- **Registry sync to 458**: Cross-sync test updated from `>= 452` to `>= 458` (6 new `neural_api.*` methods: routing_weights, route_explain, composition_patterns, plan_tier, utilization, weight_health).
- **Doc sweep**: 11 `.md` files updated from stale 445-method count to 458.
- **NeuralBridge observatory module**: New `ipc/neural_bridge.rs` — `capability_call_instrumented()`, `routing_weights()`, `route_explain()`, `utilization()`, `weight_health()`, `composition_patterns()` for biomeOS v3.67+ adaptive routing feedback loop.
- **composition.status observatory**: Handler now reports `observatory.neural_api_v3_67` health when biomeOS available.
- **BLAKE3 provenance backfill**: All 62 benchmark JSONs now have `blake3` hash in `_provenance` blocks (FN-1 / SP-4 alignment; replaces SHA-256 as primary).
- **SP-4 sovereign publish pipeline**: New `tools/publish_sporeprint.sh` — base64 + BLAKE3 content.put to NestGate (adapted from primalSpring Wave 37).
- **BLAKE3 backfill tool**: New `tools/blake3_backfill.sh` — idempotent BLAKE3 hashing of all control/ benchmark JSONs.
- **Degradation docs updated**: Neural API observatory degradation table added to `docs/DEGRADATION_BEHAVIOR.md`.

### Wave 20 PM — lithoSpore Audit Absorption (2026-05-17)

- **Stability tier annotations**: All 57 capabilities annotated in `capability_registry.toml` (53 stable, 4 evolving per primalSpring Wave 20 tier system).
- **Degradation behavior documented**: New `docs/DEGRADATION_BEHAVIOR.md` — per-primal degradation table (12 IPC modules), trio partial completion states, design principle: science never gates behind provenance.
- **Trio transaction semantics fix**: `ProvenanceCompletion` now reports `primals_reached` field. Legacy pipeline bug fixed — `create_braid` failure now correctly reports `status: "partial"` (was `"complete"` with empty `braid_id`).
- **3 cross-tier parity validators**: `validate_autocorrelation` (ACF parity), `validate_gamma_cdf` (regularised gamma), `validate_soil_moisture_topp` (Topp 1980 polynomial + inverse roundtrip). Closes all Python↔Rust parity gaps.
- **Cross-tier parity documented**: New `docs/CROSS_TIER_PARITY.md` — 17 methods full parity, 7 methods Tier 2 parity.
- **Thread 4 confirmed**: Foundation `ENVIRONMENTAL_GENOMICS.md` present (12+1 targets; FAO-56 36/36 validated, FLS2 29/29 validated, no-till pending field data).
- **Upstream handoff**: `wateringHole/handoffs/AIRSPRING_WAVE20PM_LITHOSPORE_ABSORPTION_MAY17_2026.md`.

### Experiment Buildout + Control Validation (2026-05-17)

- **174/174 UniBin validation scenarios PASS**: Fixed sample vs population std_dev discrepancy in `s_tier4_math_parity` (barraCuda uses sample when `local` active).
- **3 new control experiments**: `control/autocorrelation/` (ACF on AR(1) + white noise), `control/gamma_cdf/` (regularised incomplete gamma vs analytical), `control/soil_moisture_topp/` (Topp 1980 polynomial + inverse roundtrip) — 65 control scripts total.
- **metalForge NUCLEUS atomics evolved**: Tower 2→3, Node 3→4, Nest 4→4 capability counts (defense.audit added); absorbed/local workload counts 14/6 → 20/0 (all GPU workloads now absorbed by barraCuda); eco pipeline graph capabilities updated to canonical wire names.
- **7 new NUCLEUS composition tests**: full trio (Tower+Node+Nest), multi-node heterogeneous mesh, NPU→GPU→GPU single-node pipeline, cross-node capability split, Nest non-dispatch invariant, capability superset chain, large mesh sticky routing.
- **Validation sweep**: CPU-GPU parity 37/37, toadStool dispatch 19/19, NUCLEUS graphs 22/22, mixed pipeline 66/66, nucleus routing 60/60.
- **1,057 lib + 69 forge tests**, 0 clippy warnings.

### Wave 20 Debt Resolution (2026-05-17)

- **6 ecology aliases registered**: `ecology.et0_priestley_taylor`, `ecology.et0_makkink`, `ecology.et0_turc`, `ecology.et0_hamon`, `ecology.et0_blaney_criddle`, `ecology.timeseries` — dispatch routing existed but capability discovery was incomplete. Capability count: 51 → **57**.
- **`unsafe` consolidation**: `testutil::EnvGuard` RAII guard replaces scattered `unsafe { env::set_var/remove_var }` blocks in `usda_nass.rs` and `provider.rs` test modules. One consolidated `unsafe` location with automatic env restoration on drop.
- **Test mock canonical envelope**: `primal_dispatch.rs` capability.list mock now returns `"capabilities"` + `"count"` + `"primal"` (Wave 20 canonical shape).
- **Paper queue arithmetic**: Fixed "All 61" → "All 62", "All 41" → "All 62" in `PAPER_REVIEW_QUEUE.md`.
- **Stale lint expectations removed**: `#[expect(clippy::too_many_lines)]` removed from `richards.rs` and `multi_field.rs` (functions no longer exceed threshold).
- **1,057 lib + 69 forge tests**, 0 clippy pedantic+nursery warnings.

### Wave 20 Schema Standardization + Foundation Evolution (2026-05-16)

- **`capability.list` canonical envelope**: Response now includes top-level `"capabilities"` (flat string array) + `"count"` (array length) per primalSpring schema standard. Enriched fields (`science`, `infrastructure`, `composition`, etc.) retained alongside for domain consumers.
- **`primal.list` constant**: Added to `methods.rs` — biomeOS method for primal enumeration (airSpring syncs against it, does not serve it).
- **Registry sync**: Cross-sync test updated for 452-method canonical registry (Wave 20, was 451). New method: `primal.list`.
- **`--provenance-dir` CLI flag**: `airspring validate --provenance-dir <DIR>` writes `results.json` + `provenance.toml` for projectFOUNDATION Thread 5+6 capture.
- **Foundation targets numerical parity**: `s_foundation_targets` scenario evolved from dispatch smoke check to full numerical parity validation — asserts `|actual - expected| <= tolerance` for each target in `thread06_ag_targets.toml`.
- **LTEE E3 tolerance fix**: `tolerances.toml` `moisture_range_vwc` corrected from 0.2 to 0.23 (matches code: `theta_fc - theta_wp = 0.33 - 0.10`).
- **1,057 lib + 62 forge tests**, 0 clippy pedantic+nursery warnings.

### Wave 17 Signal Adoption (2026-05-16)

- **`primal.announce` adopted**: Registration now tries single-call `primal.announce` (Wave 17 protocol) first, falling back to legacy 3-call (`lifecycle.register` + `capability.register` + `method.register`) for pre-v3.57 biomeOS. `main.rs` startup collapsed from 2 registration calls to 1.
- **`nest.store` signal dispatch**: `record_experiment_step()` tries `nest.store` signal first (biomeOS manages content.put → dag.event.append → spine.seal graph), graceful fallback to legacy `capability.call("dag", "append_event")`.
- **`nest.commit` signal dispatch**: `complete_experiment()` tries `nest.commit` signal first (biomeOS manages dehydrate → commit → attribute graph), graceful fallback to legacy 3-phase pipeline.
- **`primal.info` handler**: Returns niche metadata (version, capabilities, signal tiers, guidestone level) for ecosystem introspection.
- **Dispatch table**: `primal.announce` + `primal.info` added to `airspring_primal` binary.
- **Capability count**: 49 → **51** methods (`primal.announce`, `primal.info`).
- **Registry sync**: Cross-sync test updated for 451-method canonical registry (Wave 17, was 413).
- **L5 certification**: `validate_primal_announce` replaces `validate_method_register` (with automatic fallback).
- **1,057 lib + 62 forge tests**, 0 clippy pedantic+nursery warnings.

### Tower Triple-First Evolution (2026-05-14)

- **Tower Atomic → triple-first**: All composition definitions updated from `bearDog + songBird` to `bearDog + songBird + skunkBat` per upstream plasmidBin manifest. Tower = trust boundary (crypto + discovery + defense).
- **`metalForge/forge/src/nucleus.rs`**: `AtomicKind::Tower` capabilities include `defense.audit`, component descriptions include sentinel. Node and Nest inherit the defense capability. Tests updated (3→3, 4→4 capability counts).
- **`s_composition_parity.rs`**: skunkBat added to Tower health probe loop (Tier 2 IPC).
- **`validate_nucleus_graphs.rs`**: Tower detection now requires skunkBat socket discovery.
- **Docs reconciled**: 8 active files updated, archive untouched (fossil record).
- **1,057 lib + 62 forge tests**, 0 clippy pedantic+nursery.

### Niche Convergence → Atomic Deployment (2026-05-13 late afternoon)

- **AG-005 RESOLVED: inference.* wired through science dispatch path**: `inference.embed`, `inference.complete`, `inference.models` now route through `primal_science::dispatch_science` — soil sensor similarity search is the documented embed use case. 7 new dispatch tests. `niche::CAPABILITIES` extended to **49** methods. `capability_registry.toml` updated (49 entries, sync test PASS).
- **Wire name hygiene verified**: bearDog calls are `health.liveness` only (no crypto payloads from airSpring); skunkBat calls use `security.audit_log` (correct, not `defense.audit`).
- **1,057 lib tests** (was 1,051), **1,435 total** (was 1,429), 0 clippy.

### Niche Atomic Convergence (2026-05-13 afternoon)

- **NestGate CAS typed client** (`ipc::nestgate_data`): `content.store`, `content.get`, `storage.status` — typed results, standard transport discovery, 8 TCP round-trip tests. AG-008 RESOLVED.
- **Squirrel inference typed client** (`ipc::squirrel_inference`): `inference.embed`, `inference.complete`, `inference.models` — ecology-domain embedding + completion + model discovery, 8 TCP round-trip tests. AG-005 IPC wired (science path call pending).
- **`data.weather` handler evolved**: Non-standard `data.open_meteo_weather` RPC → standard `capability.call` routing. NestGate does not implement `data.*` — the handler now correctly routes through NestGate's actual wire surface.
- **6 new method constants** in `methods.rs`: `CONTENT_STORE`, `CONTENT_GET`, `STORAGE_STATUS`, `INFERENCE_EMBED`, `INFERENCE_COMPLETE`, `INFERENCE_MODELS`.
- **Composition-parity scenario extended**: NestGate `storage.status` and Squirrel `inference.models` probes added (Tier 2 skip-if-absent).
- **1,051 lib tests** (was 1,035), **1,429 total** (was 1,413), 0 clippy warnings.

### Deep debt audit + Tier 2 convergence wave (2026-05-13)

- **`ipc/barracuda_route.rs` hardcoding eliminated**: Replaced hardcoded `/tmp/barracuda.sock` fallback with `resolve_transport(primal_names::BARRACUDA)` — standard XDG/env/biomeOS discovery pipeline. Added 2 unit tests (was 0).
- **Freundlich added to `bench_cpu_vs_python`**: 25/25 CPU parity benchmarks (was 24). `BARRACUDA_REQUIREMENTS.md` count reconciled from stale "18/18".
- **`math.rs` unit tests**: 6 new tests covering `mean`, `pearson_r`, `std_dev` (was 0). Both `local` and IPC-only code paths exercised.
- **`precision.route` full field consumption**: `PrecisionAdvice` now includes `requires_compiler` and `adapter` fields from upstream barraCuda response (previously dropped on the floor).
- **lithoSpore LTEE module packaging**: `fetch_data.sh` + `tolerances.toml` added to `control/ltee_fls2_plant_immunity/` — follows lithoSpore standard module layout.
- **musl static binary**: `rust-toolchain.toml` includes `x86_64-unknown-linux-musl` target. `airspring` UniBin builds as a 3.3 MB static-pie binary. plasmidBin harvestable.
- **Comprehensive deep debt audit**: Zero files >800L, zero `unsafe` in production, zero `todo!()`/`FIXME`/`HACK`, zero `#[allow()]`, zero `.unwrap()` in lib, zero hardcoded primal paths, mocks confined to `#[cfg(test)]`, all external deps pure Rust. **1,035 lib tests**, 0 clippy warnings.
- **Convergence wave handoff**: `AIRSPRING_TIER2_CONVERGENCE_HANDOFF_MAY13_2026.md` — all 5 audit items addressed, gaps surfaced upstream.

### Deep debt audit: Songbird hardcoding + Tier 2 (2026-05-12 evening)

- **Tier 2 IPC wiring**: `ipc::toadstool_validate` + `ipc::precision_route` — typed clients for `toadstool.validate` workload pre-flight and `barracuda.precision.route` precision advisory; 16 new tests (8 TCP round-trip each); composition-parity scenario extended; AG-012 resolved; 3 method constants added (`TOADSTOOL_VALIDATE`, `TOADSTOOL_LIST_WORKLOADS`, `PRECISION_ROUTE`)
- **Songbird hardcoded strings eliminated**: 6 literals (`"songbird"` paths/diagnostics) in `data/provider.rs` → `primal_names::SONGBIRD` + `socket_filename()` + `socket_env_var()`. Zero hardcoded primal name strings remain in production code.
- **Deep debt audit (comprehensive)**: Zero files >800L, zero `unsafe` in production, zero `todo!()`/`FIXME`/`HACK`/`XXX`, zero `#[allow()]` (all evolved to `#[expect()]`), zero mocks in production, zero `.unwrap()` in lib. `#![forbid(unsafe_code)]` on non-test builds confirmed.

### LTEE E3, validate JSON output, capability registry drift, primal hygiene (2026-05-12)

- **`validate_ltee_fls2`**: LTEE E3 Rust validator (**29/29 PASS**) — Langmuir/Hill/two-site binding models, glycosylation Kd shift, soil-immune coupling
- **`--format json` on `validate` subcommand**: `OutputFormat` enum, `harness_to_json()` for Tier 2 projectNUCLEUS ingestion
- **`capability_registry.toml`**: 7 GPU flags corrected (Makkink, Turc, Hamon, Blaney-Criddle, Green-Ampt, autocorrelation)
- **Primal names scrub**: last `"toadstool"` literal replaced
- **`#[allow()]` → `#[expect()]`** in `tests/common/mod.rs`
- **projectNUCLEUS workload TOMLs**: 6 (was 1)

### barraCuda 0.4.0 absorption, primal tracing cleanup (2026-05-12 afternoon)

- **barraCuda 0.3.13→0.4.0**: Upstream absorption (`barracuda` + `metalForge/forge` path deps).
- **Hardcoded tracing targets removed**: 12 production literals (`"biomeos"`, `"skunkbat"`, …) → `primal_names::BIOMEOS`, `primal_names::SKUNKBAT`, and related constants.
- **`primal_names::socket_filename()`**: New helper; `"biomeos.sock"` path literals replaced with derived socket filenames.
- **Dead `primal-proof` feature removed** from `barracuda/Cargo.toml`.
- **Validation**: 1,011 lib tests PASS, 0 clippy warnings; zero hardcoded primal name strings remaining in production code.

### Deep debt resolution, deny.toml sync, primal_names evolution (2026-05-11)

- **Hardcoded primal name strings → `primal_names::` constants**: `"biomeos"` replaced with `crate::primal_names::BIOMEOS` in `certification/nucleus.rs`, `biomeos/mod.rs` (socket path construction); `"barracuda"` replaced with `primal_names::BARRACUDA` in `certification/bare.rs`, `bin/airspring_guidestone.rs`. New `primal_names::BARRACUDA` constant added.
- **`deny.toml` sync**: `metalForge/forge/deny.toml` and `barracuda/deny.toml` synced with workspace root — added `openssl`, `sysinfo`, `aws-lc-sys`, `aws-lc-rs` bans + `licenses.version = 2`.
- **Forge barraCuda version**: `metalForge/forge/Cargo.toml` bumped `barracuda` path dep version `0.3.7 → 0.3.13`.
- **Documentation sweep**: barraCuda version 0.3.7→0.3.13 across README, CONTEXT, STUDY, experiments, baseCamp, specs; stale test counts reconciled (STUDY §4 total 1259→1,389, section header 943→1,011); METHODOLOGY Rust version 1.80+→1.92+; capability counts 9/16→46 in baseCamp; CROSS_SPRING_EVOLUTION summary block v0.8.8→v0.10.0.

### Tier 4 rewiring, certification layers L5–L6, Tier 4 math scenario (2026-05-11)

- **Tier 4 IPC-first — empty default features:** `[features].default = []` (was **`["local", "testutil"]`**). Opt in with **`--features local`** for in-tree barraCuda + wgpu; **`testutil`** remains as a convenience alias over `local`. Validation and bench **`[[bin]]` targets** declare **`required-features = ["local"]`** so **`cargo test`** / default builds do not compile them without explicit features.
- **Tier 4 — `barracuda` optional:** `barracuda` remains **`optional = true`** behind **`local`**. The **`gpu`** module is feature-gated. **`math.rs`** provides dual-path dispatch with **pure-Rust fallbacks** when barraCuda is off. **`ipc/barracuda_route.rs`** adds IPC forwarding for barraCuda-backed routes. With **no features**, the library links **without** barraCuda.
- **Deploy graphs:** **7** TOML graphs in `graphs/` (**was 4**): existing eco / provenance / niche / cross-primal pipelines plus **GPU batch**, **sovereign data**, and **uncertainty** deploy manifests.
- **Certification engine — guideStone L5–L6 layers:** Layers **L0–L6** (was L0–L4 framing in older docs): **L5** NUCLEUS composition — `composition.status`, `method.register`, `compute.dispatch`; **L6** cross-spring pipeline — deploy graphs, capability registry, scenario registry. Current guideStone posture documented as **L4**, targeting **L6** with live NUCLEUS.
- **Validation scenarios —** added **`s_tier4_math_parity`**; **10** UniBin validation scenarios total (was 9).

### Deep Debt Resolution — Zero Warnings, Zero Failures (2026-05-09)

- **Dead `standalone-http` feature removed**: Broken feature (no `ureq` dep ever in Cargo.toml) + all `UreqTransport` code + cfg branches. Sovereign-only transport via Songbird.
- **Unused `bytemuck` dependency removed**: Zero imports anywhere in codebase.
- **`.gitignore` `data/` bug fixed**: Pattern was silently ignoring `barracuda/src/data/` (5 Rust source files). Anchored to root `/data/`, added `control/**/data/`.
- **6 pre-existing test failures fixed**: `data::open_meteo` + `data::usda_nass` tests now use `try_new`/`with_transport` instead of panicking `new()`.
- **`NassProvider::from_env`/`from_file`**: Evolved from `new()` to `try_new()` — no panic on missing transport.
- **Hardcoded primal names → `primal_names::*`**: `certification/bare.rs`, `airspring_guidestone.rs`.
- **`build_benchmarks()` refactored**: 136→8 lines — split into domain groups (et0, soil, hydrology, crop, ecology, pipeline).
- **All clippy warnings resolved**: `let-else`, `option_if_let_else`, `unexpected_cfgs`, `too_many_lines`.
- **Duplicate `# Panics` doc sections**: Cleaned in `open_meteo.rs`, `usda_nass.rs`.
- **Bare `#[allow(clippy::...)]`→`#[expect(..., reason)]`**: `data` test modules.
- **Data module docs**: Updated to reflect sovereign-only transport (no ureq references).
- **Test result**: 1,011 lib tests PASS, 0 failures, 0 clippy warnings.

### Interstadial Eukaryotic Evolution (2026-05-09)

- **UniBin binary**: `airspring` — single binary with `certify`, `validate`, `serve`, `status`, `version` subcommands (clap 4). Absorbs guidestone and experiment runners into one eukaryotic cell.
- **`certification/` organelle**: Absorbed guidestone into `barracuda/src/certification/` (bare.rs, health.rs). Layered validation **L0–L6** (L0 structural → L1 discovery → L2 health → L3 capability parity → L4 cross-atomic provenance → L5 NUCLEUS composition → L6 cross-spring pipeline).
- **`validation/scenarios/` module**: Scenario registry with `ScenarioMeta` (id, track, tier, provenance), `Tier` (Rust/Live/Both), `Track` (ScienceDispatch/Composition/Foundation/Provenance). **10** validation scenarios as of 2026-05-11 (3 absorbed from exp001-003 + 6 expanded + **`s_tier4_math_parity`**): fao56-et0, et0-methods, soil-physics, water-balance, atlas-pipeline, paper-chain, etc.
- **`deny.toml` evolution**: Added `aws-lc-sys` + `aws-lc-rs` bans to both workspace-root and barracuda deny.toml files (ecosystem posture alignment).
- **Lint cleanup**: All 3 bare `#[allow()]` in test files → `#[expect(…, reason = "…")]` (stats_integration, determinism, cross_spring_absorption).
- **Unfulfilled expect removed**: `clippy::unwrap_used` on determinism.rs (no unwrap calls present).
- **Pre-existing test fix**: Removed `BiomeosProvider`/`SongbirdHttpProvider`/`WeatherResponse` references from nucleus_integration.rs (types removed during sovereignty evolution).
- **`PRIMAL_PROOF_IPC_MAPPING.md`**: Full mapping of 44 library calls → JSON-RPC methods, cross-primal routing, discovery stack.
- **`fossilRecord/`**: Created with `experiments_prokaryotic_may2026/` provenance README for absorbed experiment crates.

### Deep Debt Evolution (2026-05-08)

- **`methods.rs`**: Centralized 44 capability method constants — single source of truth for all `science.*`, `ecology.*`, `provenance.*`, `primal.*`, `health.*`, `capability.*`, and `data.*` strings. Wired into `niche.rs`, `primal_science/mod.rs`, `ipc/mcp.rs`
- **3 composition experiment crates**: `exp001_local_science_parity` (55/55), `exp002_composition_parity` (10/10 with graceful IPC skip), `exp003_foundation_target_validation` (4/4 against `foundation/data/targets/thread06_ag_targets.toml`)
- **3 largest files refactored**: Test extraction — `ipc/provenance.rs` (747→496 LOC), `rpc/mod.rs` (650→341 LOC), `gpu/seasonal_pipeline/mod.rs` (738→539 LOC)
- **3 compilation errors fixed**: `autobins = false` for support modules, `NestGateProvider`→capability-based IPC routing, `fhe_ntt`→`cfg!(feature = "domain-fhe")`
- **`/proc/*` paths gated**: `#[cfg(target_os = "linux")]` in `metalForge/forge/src/probe.rs` and `neural.rs`
- **Rust 2024 unsafe**: `#![forbid(unsafe_code)]`→`#![cfg_attr(not(test), forbid(unsafe_code))]` for `std::env::set_var`/`remove_var` in tests
- **Missing docs**: `DailyWeather`, `Station`, `YieldRecord`, `HttpResponse`, `DataError` struct fields
- **`standalone-http` feature**: Declared in `barracuda/Cargo.toml` to resolve cfg warnings
- **`resolve_neural_api_transport`**: `pub(crate)`→`pub` to resolve dead code warning
- **guideStone Level 1→2** (IPC-wired, composition experiment crates)

### Paper Notebooks & Ecosystem Wiring (2026-05-07)

- **20 paper baseline notebooks** in `notebooks/papers/` — first spring with full publishable paper notebook set
- **5 sporePrint summary notebooks** with frozen JSON data from `experiments/results/`
- **`capability_registry.toml`**: 44 methods, CI sync-tested vs `niche.rs`
- **`deny.toml`**: Promoted to workspace root (ecoBin v3.0, ring/openssl banned)
- **Foundation thread06**: 36 validation targets + 6 toadStool workloads wired
- **projectNUCLEUS**: airspring workload catalog expanded (6 workloads, `${AIRSPRING_ROOT}` portable paths)
- **guideStone Level 0→1** (standalone manifest reader, 16/16 PASS)

### Tolerance & Capability Evolution (2026-04-27)

- **60 tolerances**: 2 new atlas tolerances centralized (`atlas_annual_et0`, `atlas_yield_ratio`)
- **44/44 IPC capabilities routable**: `science.timeseries` gap closed
- **Capability naming**: `niche.rs` canonical → metalForge/plasmidBin aligned
- **Provenance drift**: Atlas (`fad2e1b`), Dual Kc (`94cc51d`) commit references fixed
- **Large files**: 829→45+774, 804→668 LOC refactors
- **`docs/PRIMAL_GAPS.md`**: Created with 11 gaps (AG-001 through AG-011)

## [0.10.0] - 2026-03-18

### Changed (2026-03-23)

- Per-site `#[expect(clippy::cast_*)]` with reasons in 54 binaries (wetSpring V132 pattern)
- Typed `PipelineError` for `seasonal_pipeline` (neuralSpring V121 pattern)
- `ValidationSink` trait + `JsonSink` for CI-parsable validation output (wetSpring V132)
- `default-features = false` on barraCuda dependency (only `gpu` + `domain-pde`)
- `content_sha256` provenance in Python baseline generators (ludoSpring V29)
- `normalize_method()` for semantic IPC naming (barraCuda 0.3.7)
- Named numerical guard constants in `tolerances::numerics`
- Updated barraCuda version refs (0.3.5 → 0.3.7) in specs and docs

### Cross-Ecosystem Absorption

**MCP Tool Definitions** (from wetSpring pattern):
- 10 ecology tools: `airspring_et0`, `airspring_hargreaves`, `airspring_water_balance`,
  `airspring_soil_moisture`, `airspring_dual_kc`, `airspring_richards`,
  `airspring_yield_response`, `airspring_spi_drought`, `airspring_diversity`,
  `airspring_pedotransfer`
- Typed JSON Schema per MCP specification for Squirrel AI integration
- `list_tools()` and `tool_to_method()` with capability registration validation

**Python Baseline Provenance Registry**:
- `provenance.rs`: structured `PythonBaseline` records with commit hashes, dates, categories
- 11 registered baselines across Python parity, GPU parity, analytical, and published categories
- `BaselineCategory` enum, canonical `commits` module, no-duplicate validation tests

**NaN-Safe Float Comparison**:
- `f64::total_cmp` replaces `partial_cmp().unwrap_or(Equal)` in `gpu/atlas_stream/drift.rs`

**Panicking API Evolution**:
- `wind_speed_at_2m()`: `assert!` → `Result<f64, AirSpringError::InvalidInput>`
- `solar_radiation_from_sunshine()`: `assert!` → `Result<f64, AirSpringError::InvalidInput>`
- All callers updated: `.expect()` in binaries, `.unwrap()` in tests

**Kahan Compensated Summation**:
- `eco::numerics::kahan_sum()` delegates to `barracuda::shaders::precision::cpu::kahan_sum()`
- O(1) accumulation error vs O(n) for naive `Iterator::sum()`

**ecoBin `deny.toml` Hardening**:
- `unlicensed = "deny"` added to `[licenses]`
- 14 C-dependency crates banned: openssl-sys, libz-sys, zstd-sys, curl-sys, ring, etc.
- Enforces pure Rust sovereign binary reproducibility

**Lint Evolution**:
- 53 test modules: `#[allow(reason = "...")]` for blanket suppressions
- `#[expect(reason = "...")]` only where lint is known to fire
- Zero `#[allow(` without reason in entire codebase

**Pre-existing Fix**:
- `test_soil_texture_into_water_balance`: `f64::EPSILON` → `1e-10` tolerance (avoids false failure from float arithmetic)

### Deep Audit Execution

**Provenance Registry Expansion**:
- `provenance.rs`: 11→63 `PythonBaseline` entries — every CI validation binary now has a corresponding provenance record
- 14 new commit epoch constants (SIMPLIFIED_ET0, EXPERIMENT_V3, PAPER12, STOCHASTIC_V1, NCBI_ATLAS, etc.)
- Test assertion updated: `python_baselines().len() >= 60`

**OrExit Zero-Panic Migration**:
- All 91 validation binaries migrated from `.expect()`/`.unwrap()` to `.or_exit()` pattern
- ~180 call sites converted across 25+ binaries (cross_validate, cover_crop, cpu_gpu_parity, anderson, gpu_rewire, long_term_wb, real_data, lysimeter, cross_species, hargreaves, gpu_live, nass_yield, forecast, climate_scenario, and more)
- metalForge binaries (validate_dispatch, validate_mixed_pipeline, validate_nucleus_routing) include local `OrExit` trait
- `.unwrap_or()`/`.unwrap_or_else()` safe fallbacks left untouched

**Tolerance Centralization**:
- `validate_lysimeter.rs`: hardcoded `0.80` → `IA_CRITERION.abs_tol`
- `validate_richards.rs`: fallback tolerances → `SOIL_HYDRAULIC`, `RICHARDS_TRANSIENT`, `RICHARDS_STEADY`
- `validate_diversity.rs`: → `BIO_DIVERSITY_SHANNON`, `BIO_DIVERSITY_SIMPSON`, `BIO_BRAY_CURTIS`
- `validate_atlas.rs`: hardcoded `> 0.85` → `tolerances::R2_MINIMUM.abs_tol`

**Smart Refactoring**:
- `data/provider.rs` (781 LOC) → 4 modules: `provider.rs` (core trait + helpers), `songbird.rs`, `biomeos_provider.rs`, `nestgate.rs`
- `gpu/evolution_gaps.rs` (731 LOC) → extracted `resolved_issues.rs` (BarraCudaIssue types + 4-entry array); re-exported for backward compat

**Cast Evolution**:
- 2 new helpers: `cast::f64_i32()`, `cast::usize_i32()`
- Progressive migration strategy documented in `Cargo.toml` comments

**Rust 2024 Lint Migration**:
- `tests/common/mod.rs`: 3× `#[allow()]` → `#[expect()]` with reason strings

**Data Provenance**:
- `data/provider.rs` module docs: formal accession-style identifiers for all data sources (ECMWF CDS, SCAN network, AmeriFlux DOI, NASS API, SRA BioProject, NOAA GHCND)

**Hardcoded Primal Names**:
- `airspring_primal/handlers.rs` and `main.rs`: literal `"nestgate"`, `"toadstool"` → `primal_names::NESTGATE`, `primal_names::TOADSTOOL`

**Determinism Documentation**:
- `nautilus.rs` `AirSpringBrainConfig`: determinism contract documented (structural, no RNG seed needed)

**Version Sync**:
- `niches/airspring-ecology.yaml`: `0.9.0` → `0.10.0`

**metalForge**:
- `neural.rs` doc example: `.unwrap()` → `.expect("biomeOS Neural API socket must be discoverable")`

### Ecosystem Absorption Execution (2026-03-24)

**PRIMAL_REGISTRY.md** (P0):
- Updated airSpring entry: v0.7.6 → v0.10.0 (1,316 tests, 91 binaries, three-tier discovery, zero unsafe/allow/C-deps)
- Updated barraCuda: v0.3.5 → v0.3.7; hotSpring → v0.6.32; groundSpring → V122; neuralSpring → S174; wetSpring → V135
- Reconciled capabilities table: 943 lib tests, 1,316 total

**CONTRIBUTING.md + SECURITY.md** (P1 — neuralSpring S174 pattern):
- `CONTRIBUTING.md`: prerequisites, quality table, tolerance policy, validation binary pattern, barraCuda evolution, IPC coordination, commit conventions, full suite commands
- `SECURITY.md`: supported versions, security model (pure Rust, cargo-deny, IPC isolation), vulnerability reporting, data provenance

**Upstream contract pinning** (P1 — neuralSpring S174 pattern):
- `tolerances/mod.rs`: `all_tolerances()` → `const fn` returning `&'static [&'static Tolerance]`
- New `upstream_contract_tests` module: positive thresholds, no duplicates, justification presence, GPU/CPU parity tighter than science, registry count ≥58

**GPU test resilience** (P2 — barraCuda `test_pool` pattern):
- `tests/common/mod.rs`: `try_create_device()` delegates to `barracuda::device::test_pool::get_test_device_if_gpu_available()` (retry + exponential backoff + device health)
- Three `#[allow()]` → `#[expect()]` with reason strings (Rust 2024 complete in test infra)

**Deploy graph metadata** (P2 — primalSpring v0.7.0 pattern):
- `[graph.metadata]` added to all 4 graphs: `airspring_eco_pipeline`, `airspring_provenance_pipeline`, `airspring_niche_deploy`, `cross_primal_soil_microbiome`
- Fields: `spring`, `version`, `domain`, `license`, `updated`, `capabilities_required`

**Debt cleanup**:
- `error.rs`, `ipc/resilience.rs` tests: hardcoded `"nestgate"`/`"toadstool"` → `primal_names::NESTGATE`/`primal_names::TOADSTOOL`
- `validate_cross_spring_provenance.rs`: backtick-format doc items for clippy `doc_markdown`
- `validate_npu_funky_eco.rs`: `#[expect(clippy::cast_sign_loss)]` with justification for P99 index calc
- Zero clippy warnings (pedantic + nursery), 943 lib tests passing, all integration green

### Deep Audit Execution (2026-03-24)

**Forge feature alignment**:
- `metalForge/forge/Cargo.toml`: barraCuda dependency `default-features = false`, `features = ["gpu"]` — aligns Forge with the same minimal barraCuda surface as barracuda

**RPC naming**:
- `normalize_method()` derives the primal prefix from `PRIMAL_NAME` — zero hardcoded `"airspring."` strings in the RPC layer

**Capability-based discovery**:
- `discovery.rs`: three-tier resolution (env override → named socket → capability probe) for compute and data primals
- `discover_primal_by_capability()` exposed as public API for capability-driven lookup

**Handlers**:
- `airspring_primal/handlers.rs`: `provenance.status` uses `primal_names::*` and `domains::*`; env hints use centralized constants

**Provenance standardization**:
- 47 validation binaries: standardized `//! Provenance:` module headers
- 8 control `benchmark_*.json` files: structured provenance objects (3 upgraded from strings, 5 added from scratch)

**Documentation reconciliation**:
- Test counts aligned to 938 lib / 316 integration + doc / 62 forge / 1,316 grand total across root docs
- GPU tier counts: `EVOLUTION_READINESS.md` aligned with `GPU_PROMOTION_MAP`

## [0.9.0] - 2026-03-18

### Audit Execution

**Cast Lint Evolution**:
- `#![deny(clippy::cast_precision_loss, clippy::cast_possible_truncation, clippy::cast_sign_loss)]` in `lib.rs`
- 3 new cast helpers: `u32_usize()`, `u64_usize()`, `u64_f64()` in `cast` module
- Library code enforces safe casts at compile time; Cargo.toml `[lints]` covers 91 binaries
- `#[expect()]` annotations for intentional casts in `cast`, `testutil`, `nautilus` modules
- `mc_et0`, `bootstrap`, `stats`, `npu/inference`, `primal_science/soil`, `primal_science/drought_stats` migrated to cast helpers

**Module Refactoring**:
- `eco/soil_moisture.rs` (672 LOC) → `eco/soil_moisture/` (4 submodules: topp, texture, saxton_rawls, water)
- Public API unchanged — `mod.rs` re-exports all types and functions
- Tests distributed to their respective submodules

**Discovery Evolution**:
- `discover_visualization_primal()` for petalTongue: 3-tier resolution (env → socket → capability)
- `primal_names::VISUALIZATION` domain constant
- `airspring_primal` binary compute/data discovery: 3-tier with toadStool/nestGate fallbacks
- Hardcoded socket paths removed from `metalForge/deploy/airspring_deploy.toml`, `graphs/airspring_niche_deploy.toml`, `niches/airspring-ecology.yaml`

**Validation Fidelity**:
- `PY_KR_BARE_SOIL_DRYDOWN` hardcoded constant → `expected_kr` in `benchmark_dual_kc.json` with `_kr_provenance` (script, commit, date, tolerance)
- All validation targets now traceable to documented Python runs

**Integration Tests**:
- `tests/primal_dispatch.rs`: 14 tests covering health probes, capability introspection, science dispatch, provenance lifecycle, primal discovery, error handling via in-process Unix socket server

**CI Evolution**:
- Clippy CLI flags (`-W clippy::pedantic -W clippy::nursery`) removed from CI; Cargo.toml `[lints]` is now the single source
- CI for both barracuda and metalForge forge uses `cargo clippy --all-targets -- -D warnings`

**Version Sync**:
- All deployment configs, specs, and docs synchronized to v0.9.0

**Documentation**:
- toadStool/barraCuda evolution handoff: cast module, `DispatchOutcome<T>`, `ValidationSink` upstream absorption candidates
- ecoPrimals/whitePaper/gen3/baseCamp EXTENSION_PLAN updated with V0.9.0 learnings
- Root README, baseCamp README, experiments README updated

**Tests**: 894 lib tests (was 891), 299 integration (was 285, +14 primal_dispatch), zero clippy warnings, both crates green.

## [0.8.9] - 2026-03-17

### Cross-Ecosystem Evolution

**Structural Identity and Safety**:
- Canonical `PRIMAL_NAME` / `PRIMAL_DOMAIN` constants at crate root (healthSpring V34 pattern)
- `niche::NICHE_NAME` delegates to `crate::PRIMAL_NAME` (single source of truth)
- Hardcoded `"airspring"` strings replaced in validation binaries
- `OnceLock` GPU probe caching in `gpu/device_info/mod.rs` — single `wgpu::Instance` per process (toadStool S158 pattern)
- 10+ test-local `try_device()` functions refactored to centralized `try_f64_device()`
- `cast` module: `usize_f64()`, `f64_usize()`, `usize_u32()`, `i32_f64()`, `u32_f64()`, `f64_u32()` (neuralSpring S162 / healthSpring V33 pattern)
- ~30 `as` casts migrated across `eco/`, `gpu/`, `io/`, `ipc/`, `primal_science/`

**IPC and Discovery Evolution**:
- `DispatchOutcome<T>` promoted from binary-local to library type in `ipc/dispatch_outcome.rs` (wetSpring V126 pattern)
- `primal_names::CORALREEF`, `domains::SHADER`, `domains::INFERENCE` constants
- `biomeos::discover_shader_compiler()` — three-tier resolution for coralReef
- `biomeos::discover_inference_primal()` — three-tier resolution for Squirrel

**Code Quality**:
- `mul_add()` FMA evolution: 18 sites across 7 files (barraCuda Sprint 7 pattern)
- `eprintln!` → `tracing::error!` for server fatal error path
- Removed unfulfilled `#[expect]` lint attributes

**Smart Refactoring** (4 monoliths → 19 focused modules):
- `eco/evapotranspiration.rs` (755 LOC) → `eco/evapotranspiration/` (5 sub-modules: atmosphere, penman_monteith, radiation, hargreaves, priestley_taylor)
- `eco/dual_kc.rs` (712 LOC) → `eco/dual_kc/` (8 sub-modules: types, equations, simulation, cover_crop, mulch, crop_basal, evaporation_params, tests)
- `biomeos.rs` (713 LOC) → `biomeos/` (3 sub-modules: mod, discovery, capabilities)
- `validation.rs` (679 LOC) → `validation/` (2 sub-modules: mod, json)

**Documentation**:
- `AIRSPRING_COMPOSITION_GUIDANCE.md` for wateringHole: solo, trio, and wider primal compositions
- barraCuda/toadStool evolution handoff with 3 upstream absorption candidates
- Updated root README, specs, baseCamp, experiments, metalForge version refs

**Tests**: 891 lib tests (was 880), zero clippy warnings, both crates green.

## [0.8.3] - 2026-03-16

### Deep Debt Resolution (19 findings)

**Safety & Protocol**:
- `#![forbid(unsafe_code)]` in both `airspring-barracuda` and `airspring-forge` (upgraded from `deny`)
- `#![deny(clippy::unwrap_used, clippy::expect_used)]` added to `airspring-forge`
- JSON-RPC 2.0 protocol compliance: method-not-found returns `rpc::error()` with code -32601 (was wrapped in `rpc::success()`)
- `DispatchOutcome` enum distinguishes protocol errors from application results

**Capability-Based Discovery**:
- `discover_orchestrator_socket()` replaces hardcoded `"biomeOS.sock"`: env override → runtime scan → fallback
- Hardcoded provenance migrated: `PY_KR_BARE_SOIL_DRYDOWN` constant with documented origin

**Tolerances**:
- 3 new centralized tolerances: `GPU_SIMPLIFIED_ET0`, `GPU_EMPIRICAL_PET`, `BOOTSTRAP_JACKKNIFE_KNOWN`
- 3 biodiversity tolerances added to test count (`BIO_DIVERSITY_SHANNON`, `BIO_DIVERSITY_SIMPSON`, `BIO_BRAY_CURTIS`)
- Total: 58 `Tolerance` structs across 4 submodules
- `TOLERANCE_REGISTRY.md` and count assertion aligned

**Build & Quality**:
- `rust-toolchain.toml` pinned at channel 1.92 (wgpu 28 MSRV)
- `#![warn(missing_docs)]` in both crate roots
- `cargo-deny` aligned: `unknown-git = "deny"`, advisory policies consistent
- Stale barraCuda version comment in `forge/Cargo.toml` corrected (v0.3.5)

**Tests**:
- New `tests/ipc_roundtrip.rs`: 5 self-contained JSON-RPC round-trip integration tests
- Tests: health, echo params, method-not-found error, multiple requests, jsonrpc version

**Documentation**:
- `validation.rs` early-exit contract documented
- `rpc.rs` platform support and evolution path documented
- `GPU_PROMOTION_MAP.md` blocker effort estimates added
- `BARRACUDA_REQUIREMENTS.md` ValidationHarness count corrected (84+ binaries)

## [0.8.2] - 2026-03-15

### Deep Debt + Modern Idiomatic Rust

**Primal Names Centralization** (`primal_names.rs`):
- New `barracuda/src/primal_names.rs`: constants for all known primals (toadstool, beardog, songbird, nestgate, squirrel, rhizocrypt, loamspine, sweetgrass, petaltongue)
- `domains` submodule for capability domain constants (dag, commit, provenance, compute)
- All `capability_call()` invocations in `ipc/provenance.rs` now use `primal_names::domains::*`
- Eliminates hardcoded string literals for primal discovery

**Typed IPC Errors**:
- New `AirSpringError::Ipc(String)` variant for structured IPC error propagation
- `capability_call()` returns `Result<_, AirSpringError>` instead of `Result<_, String>`
- `serde_json` errors auto-convert via existing `From` impl
- Zero behavioral change for callers (errors were already discarded at boundary)

**Cross-Spring Time Series IPC** (`ipc/timeseries.rs`):
- New `barracuda/src/ipc/timeseries.rs`: implements `ecoPrimals/time-series/v1` schema
- `build_time_series()`, `parse_time_series()`, `handle_timeseries()` for cross-spring exchange
- `build_et0_series()`, `build_soil_moisture_series()` for domain-specific outbound payloads
- `science.timeseries` capability registered in `niche.rs` with dependencies and cost estimates
- Adopted from wetSpring's `ipc/timeseries.rs` pattern

**Provenance DI Pattern (Zero Unsafe in All Tests)**:
- `ipc/provenance.rs`: introduced `ProvenanceConfig` struct and `_with` variants for all public functions
- All 10 provenance tests rewritten to use `ProvenanceConfig` directly — no env var mutation
- Eliminated `#![allow(unsafe_code)]` from provenance test module
- `AIRSPRING_DID` constant → `niche_did()` function deriving from `crate::niche::NICHE_NAME`
- `local_session_id()` now uses `crate::niche::NICHE_NAME` instead of literal "airspring"

**Smart File Refactoring**:
- `gpu/device_info.rs` (699 LOC) → `gpu/device_info/` directory module:
  - `mod.rs` (157 LOC): device probing, `DevicePrecisionReport`, `probe_device`, `try_f64_device`
  - `shader_provenance.rs` (370 LOC): `PROVENANCE` array, `ShaderProvenance`, upstream query functions
- `gpu/atlas_stream.rs` (782 LOC) → `gpu/atlas_stream/` directory module:
  - `mod.rs` (core streaming): `AtlasStream`, `StationBatch`, `AtlasStreamConfig`, batch/unified processing
  - `drift.rs` (230 LOC): `FitnessDriftMonitor`, `RegimeChange`, `MonitoredAtlasStream`
- All `pub use` re-exports preserve backward compatibility — zero import path changes

**Shared Python Tolerance Vocabulary** (`control/tolerances.py`):
- New `control/tolerances.py`: mirrors all 57 Rust tolerances with `Tolerance` dataclass
- `ALL_TOLERANCES` list for introspection; includes physical threshold constants
- Python scripts can `from tolerances import ET0_REFERENCE` instead of hardcoding

**Formal Tolerance Registry** (`specs/TOLERANCE_REGISTRY.md`):
- Documents all 57 named tolerances across 4 domains (atmospheric, soil, GPU, instrument)
- Usage examples for Rust and Python
- Evolution history (v0.8.0→v0.8.2)

**External Dependency Audit**:
- Upgraded `pollster` 0.3 → 0.4 in metalForge/forge
- Confirmed: only `ureq` (optional, `standalone-http`) pulls C code (ring); plan Songbird migration
- `wgpu` features already minimal (`wgsl`, `vulkan`, `vulkan-portability`)
- All other deps pure Rust

**Quality**: 863 lib + 280 integration + 61 forge tests, 0 failures, 0 clippy warnings, zero unsafe everywhere.

### Cross-Spring Evolution + Zero Unsafe

**BYOB Niche Deployment**:
- New `niches/airspring-ecology.yaml`: BYOB niche definition for biomeOS deployment
- `biomeos niche deploy airspring-ecology` deploys the full ecology stack
- Matches groundSpring and wetSpring niche YAML conventions

**Dependency Injection — Zero Unsafe in Tests**:
- `biomeos.rs`: new `SocketConfig` struct + `_with`/`_in` variants for all socket/env functions
- Rewrote 24 `biomeos` tests, 5 `neural.rs` tests, 15 `nucleus_integration` tests
- Eliminated all `unsafe` blocks, `#[allow(unsafe_code)]`, `#[serial]`, `std::env::set_var`/`remove_var`
- Adopts biomeOS V239 `_with` dependency injection pattern across the codebase
- Zero unsafe in production AND tests

**Tolerance Hierarchy**:
- Refactored 790 LOC monolithic `tolerances.rs` → `tolerances/` directory module
- 4 domain submodules: `atmospheric.rs` (15), `soil.rs` (19), `gpu.rs` (9), `instrument.rs` (14)
- `mod.rs` re-exports all 57 constants, preserving public API
- Fixed `clippy::doc_markdown` in `instrument.rs`

**rhizoCrypt Semantic RPC Alignment**:
- `dag.dehydrate` → `dag.dehydration.trigger` in deploy graphs, IPC code, and provenance module
- `system.health` → `health.check` in `airspring_niche_deploy.toml`
- Aligns with rhizoCrypt v0.13 semantic method naming

**Hardcoded String Evolution**:
- `barracuda/src/ipc/provenance.rs`: literal `"airspring"` → `crate::niche::NICHE_NAME`
- Capability-based spring identification throughout IPC layer

**Quality**: 863 lib + 280 integration + 61 forge tests, 0 failures, 0 clippy warnings, zero unsafe everywhere.

### Niche Architecture + Deep Code Quality

**Niche Architecture Clarification**:
- airSpring is a niche deployment of primals via biomeOS graphs, not a standalone primal
- `airspring_primal` refactored to transitional niche adapter (1034→635 LOC)
- New `src/niche.rs` module centralizes niche self-knowledge: 41 capabilities, operation dependencies, cost estimates, semantic mappings, registration logic
- `PrimalState` → `NicheState`, constants and functions delegated to `niche::`

**Rust Edition 2024 Migration**:
- `barracuda/Cargo.toml`: edition 2021→2024, rust-version = "1.87"
- `metalForge/forge/Cargo.toml`: edition 2021→2024, rust-version = "1.87"
- `.rustfmt.toml`: edition 2021→2024
- Fixed Edition 2024 pattern matching in `eco::isotherm`, `forge::graph`, and 3 binaries
- `std::env::set_var`/`remove_var` wrapped in `unsafe` blocks in test code (Edition 2024 requirement)

**Deep Code Quality**:
- `#![forbid(unsafe_code)]` → `#![deny(unsafe_code)]` in `lib.rs` and forge `lib.rs` — zero unsafe in production, allows test `set_var`
- Removed redundant crate-level `#![warn(clippy::pedantic)]` and `#![allow(clippy::cast_*)]` from 91 binaries — centralized in `Cargo.toml`
- Removed redundant `#![allow(clippy::cast_precision_loss)]` from `lib.rs`
- Added `#[must_use]` to 4 public functions in `ipc::provenance`
- Fixed `clippy::redundant_clone` in heartbeat thread
- Zero `#[allow()]` in production code
- Zero clippy pedantic+nursery warnings across both crates

**Documentation Cleanup**:
- Root README.md: corrected test counts (863 lib + 280 integration + 61 forge), version to v0.8.2
- whitePaper/README.md: corrected Python checks (1284), test counts, handoff version V082
- whitePaper/STUDY.md: corrected test counts, updated date
- whitePaper/baseCamp/README.md: corrected status line, added Phase 5.5, niche architecture
- experiments/README.md: corrected status line
- specs/README.md: corrected test counts, version V082
- specs/PAPER_REVIEW_QUEUE.md: corrected test counts, version V082
- CONTROL_EXPERIMENT_STATUS.md: corrected barraCuda 0.3.3→0.3.5, capabilities 16→41

**Handoff Management**:
- Archived V071-V076 handoffs to `wateringHole/handoffs/archive/`
- New V082 handoff: niche architecture, Edition 2024 learnings, barraCuda/ToadStool evolution
- Updated wateringHole/README.md with V082 as current
- Updated ecoPrimals/whitePaper/gen3/baseCamp/README.md with v0.8.2 status

**Quality**: 863 lib + 280 integration + 61 forge tests, 0 failures, 0 clippy warnings, 0 fmt diff, 0 doc warnings.

## [0.8.1] - 2026-03-15

### neuralAPI Integration — airSpring as a proper graph citizen

**Structured Metrics (Pathway Learner)**:
- Every dispatch now emits `[metrics] primal_id=airspring operation=X latency_ms=Y success=Z`
- When `BIOMEOS_METRICS_SOCKET` is set, reports directly to biomeOS via Unix socket
- biomeOS Pathway Learner can scrape passive logs or consume active metrics

**Operation Dependencies**:
- `capability.list` now exposes `operation_dependencies` for all 41 capabilities
- biomeOS can auto-detect parallelization (e.g., `science.vpd` and `science.gdd` independent)
- Declared per neuralAPI Enhancement 2 spec

**Cost Estimates**:
- `capability.list` now exposes `cost_estimates` (latency_ms, cpu intensity, memory_bytes)
- biomeOS scheduler can optimize resource allocation per neuralAPI Enhancement 3

**Domain Registration**:
- Startup now registers `provenance`, `data`, and `capability` domains alongside `ecology`
- Each domain includes semantic mappings for capability routing
- Capability registration includes `operation_dependencies` and `cost_estimates`

**Heartbeat Evolution**:
- `lifecycle.status` now reports composition status (provenance_trio, nestgate, toadstool)
- Reports `capabilities_total` and `version` for biomeOS graph rewiring

**Deploy Graph Evolution**:
- `airspring_provenance_pipeline.toml`: upgraded to `ConditionalDag` coordination, capability routing
- `airspring_niche_deploy.toml`: added Pathway Learner hints (parallelization, batching, prewarming)
- Both graphs use neuralAPI field names (`capability`, `budget_ms`) per `03_GRAPH_EXECUTION.md`

## [0.8.0] - 2026-03-15

### biomeOS Composition Integration

- **Provenance Trio integration** (`ipc/provenance.rs`): Full lifecycle support
  (begin → record → complete) for experiment provenance via biomeOS
  `capability.call` routing to rhizoCrypt (DAG sessions), loamSpine (immutable
  commits), and sweetGrass (W3C PROV-O braids). Zero compile-time coupling to
  trio crates. Graceful degradation when trio is unavailable — domain logic never
  fails, returns status field indicating provenance availability.

- **`NestGateProvider`** (`data/provider.rs`): Three-tier data routing following
  wetSpring's NestGate pattern: (1) check NestGate content-addressed cache,
  (2) biomeOS capability routing via Neural API, (3) `BiomeosProvider` direct
  primal discovery fallback. Cached results stored in Cross-Spring Time Series v1
  format for offline reproducibility.

- **Cross-Spring Time Series v1** (`WeatherResponse::to_cross_spring_v1()`,
  `from_cross_spring_v1()`): Canonical `ecoPrimals/time-series/v1` JSON format
  for data exchange with other Springs. Includes variable metadata, source
  tracking, and forward-compatible variable matching.

- **GPU compute provenance** (`ipc::provenance::record_gpu_step()`): DAG vertex
  tracking for shader chain executions, capturing shader name, precision tier,
  input content hash, and output summary.

- **Primal binary evolved** (`airspring_primal`): 6 new capabilities:
  `provenance.begin`, `provenance.record`, `provenance.complete`,
  `provenance.status`, `capability.list`, `data.cross_spring_weather`.
  `capability.list` reports composition status (provenance trio, NestGate,
  ToadStool availability). Total: 41 capabilities.

- **biomeOS deploy graphs** (4 total):
  - `graphs/airspring_provenance_pipeline.toml` — provenance-tracked experiment
    pipeline (session → science → record → dehydrate → commit → attribute → store)
  - `graphs/airspring_niche_deploy.toml` — full niche deployment (Tower + Trio +
    NestGate + ToadStool + airSpring, 8 ordered nodes)
  - `metalForge/deploy/airspring_deploy.toml` — updated to v0.8.0 with provenance
    trio nodes (rhizoCrypt, loamSpine, sweetGrass)
  - Existing: `airspring_eco_pipeline.toml`, `cross_primal_soil_microbiome.toml`

- **Test count**: 847 lib + 41 integration (13 new tests from IPC/provenance,
  cross-spring format, and NestGate provider modules).

## [0.7.6] - 2026-03-14

### Deep Debt Resolution + Upstream Evolution Sync

- **barraCuda 0.3.5 sync**: `SpringDomain` migrated from enum variants to
  newtype struct constants (`SpringDomain::AIR_SPRING`). `F64BuiltinCapabilities`
  gains `shared_mem_f64`, `df64_arith`, `df64_transcendentals_safe` fields.
  All binaries and tests updated.

- **bingocube-nautilus 0.1.0 API migration**: `NautilusShell` → `NautilusBrain`
  across `nautilus.rs` and `eco/cytokine.rs`. `ShellConfig` → `NautilusBrainConfig`.
  Agricultural observations mapped to `BetaObservation` (documented). `json`
  feature enabled for serialization. Shell roundtrip tests replaced with
  brain-native equivalents.

- **New `data` module**: `Provider` trait abstracts data fetching.
  `HttpProvider` (ureq, feature-gated `standalone-http`) for standalone mode.
  `BiomeosProvider` (JSON-RPC capability-based discovery) for NUCLEUS mode.
  `WeatherResponse` struct with `serde` support. 11 unit tests.

- **Local `FitnessDriftMonitor`**: Replaces upstream `DriftMonitor` (internalized
  in bingocube-nautilus 0.1.0). Tracks mean/best fitness, `N_e * s`, consecutive
  drops for regime change detection in `gpu::atlas_stream`.

- **Hardcoded path elimination**: `validate_nucleus_graphs` no longer uses
  `/home/eastgate/...`; uses `AIRSPRING_GRAPHS_DIR` env var → `CARGO_MANIFEST_DIR`
  relative path fallback.

- **RPC defaults documented**: Michigan-centric constants extracted in
  `primal_science.rs` (`DEFAULT_LATITUDE_DEG=42.7`, `DEFAULT_ELEVATION_M=250.0`,
  `DEFAULT_DOY=180`) with module-level documentation table.

- **Tolerance provenance complete**: 11 new entries in `tolerances.rs` provenance
  table (Makkink, Turc, Hamon, MC ET₀, Bootstrap, Jackknife, SPI, Barrier,
  Cross-species skin, Cytokine brain, Tissue diversity) with commit hashes and dates.

- **CI improvements**: `RUSTDOCFLAGS="-D warnings"` enforced on both barracuda
  and metalForge `cargo doc` jobs. New `metalforge-coverage` job with
  `cargo llvm-cov --lib --fail-under-lines 90`.

### Deep Debt Execution (March 14, 2026 — session 2)

- **P0-1: validate_cytokine API drift fixed**: `CytokineBrainConfig` restructured
  to nest `min_training_points` within `brain: NautilusBrainConfig`. Extra argument
  removed from `CytokineBrain::import_json`.

- **P0-2: nucleus_integration tests evolved**: Removed stale imports
  (`UreqTransport`, `HttpTransport`, `SongbirdTransport`, `discover_transport`).
  Rewrote transport discovery tests to use `BiomeosProvider`/`HttpProvider` with
  the actual capability-based provider pattern. Added `capability()` accessor to
  `BiomeosProvider`.

- **P0-3: akida-driver stub evolved to Rust facade**: Transformed 1-line stub in
  upstream `phase1/toadstool/crates/neuromorphic/akida-driver/src/lib.rs` into a
  complete pure Rust facade (14 types: `AkidaDevice`, `DeviceManager`,
  `Capabilities`, `InferenceConfig`, `ModelProgram`, etc.). All `npu` module
  imports now resolve; `--all-features` compiles.

- **P0-4: Clippy non_snake_case fixed**: 5 variables in
  `bench_cross_spring_evolution/modern.rs` renamed to snake_case.

- **P1-1: validate_drought_index hardcoding eliminated**: `validate_classification`
  and `validate_scale_ordering` now load precipitation data from benchmark JSON via
  `load_precip` helper instead of hardcoded arrays.

- **P1-2: GPU stream smoother bug fixed**: Root cause — upstream barraCuda WGSL
  shader `moving_window_f64.wgsl` declared `f64` types but Rust host sent `f32`
  buffers. All shader I/O and internal types corrected to `f32`. GPU integration
  test tolerances updated from `1e-10` to `1e-5`/`1e-4` for f32 precision.

- **P1-3: Biochar provenance corrected**: `tolerances.rs` biochar isotherm entry
  updated to correct commit (`5684b1e`) and date (`2026-02-26`).

- **P1-4: anderson_coupling.py output path fixed**: Changed from CWD-relative to
  script-relative using `pathlib.Path(__file__).parent`.

- **P2-1: 9 missing provenance entries added**: `BIO_DIVERSITY_SHANNON`,
  `NPU_SIGMA_FLOOR`, `IOT_TEMPERATURE_MEAN`, `IOT_CSV_ROUNDTRIP`,
  `ANALYTICAL_COMPUTATION`, `R2_MINIMUM`, `RMSE_MAXIMUM`, `ET0_CROSS_METHOD_PCT`,
  `P_SIGNIFICANCE` — each with source justification.

- **P3-1: eprintln→tracing::warn**: `io/csv_ts.rs` malformed row logging replaced
  with structured `tracing::warn!` (line, expected, got fields). `tracing = "0.1"`
  added as explicit dependency.

- **P3-2: Clippy suboptimal_flops**: 12 `A + B * C` patterns replaced with
  `B.mul_add(C, A)` in `eco/cytokine.rs` and `nautilus.rs` tests.

- **P3-3: Clippy cast_precision_loss**: `validate_cross_spring_modern.rs`
  refactored for explicit `f64` cast. `primal_science.rs` annotated for 32-bit
  target truncation in test context.

- **Quality**: `cargo fmt` PASS, `cargo clippy --all-features --all-targets
  -W pedantic -W nursery -D warnings` PASS, `cargo test --no-fail-fast` 834 lib +
  186 forge PASS, `cargo doc --no-deps` PASS, `cargo check --features npu` PASS.
  Zero unsafe, zero mocks in production, zero warnings. AGPL-3.0-or-later.

## [0.7.5] - 2026-03-07

### Upstream Rewire — barraCuda HEAD sync, regularized_gamma_p lean

- **Synced to barraCuda HEAD** (`a898dee`), toadStool S130+, coralReef Phase 10.
  airSpring now builds against the latest upstream with all deep-debt audit
  improvements (typed errors, named constants, test resilience, lint compliance).

- **`eco::drought_index` leaned**: Removed 55 lines of local `regularized_gamma_p`,
  `gamma_series`, and `gamma_cf` — replaced with upstream
  `barracuda::special::gamma::regularized_gamma_p`. The upstream function uses the
  same series/continued-fraction algorithm (Numerical Recipes). Validation:
  `validate_drought_index` 20/20 PASS, `cargo test --lib` 859/859 PASS.

- **New upstream capabilities documented** (available, not yet wired):
  - `regularized_gamma_q(a, x)` — complement Q = 1 - P
  - `digamma(x)` — psi function (CPU + GPU WGSL shader)
  - `beta(a, b)`, `ln_beta(a, b)` — beta functions (CPU + GPU)
  - `lower_incomplete_gamma(a, x)`, `upper_incomplete_gamma(a, x)`
  - `BatchedOdeRK45F64` — adaptive Dormand-Prince RK45 on GPU (Richards candidate)
  - R² and covariance on `CorrelationResult`

- **New**: `gpu::autocorrelation` module — wraps upstream `AutocorrelationF64`,
  NVK zero-output CPU fallback for cross-spring time-series analysis.

- **New**: `mean_variance_to_buffer()` on `SeasonalReducer` — zero-readback
  chained pipelines for GPU-resident fused Welford.

- **Exp 082: Cross-Spring Modern Systems Validation** — 36/36 PASS. Validates
  provenance registry, cross-spring matrix, `PrecisionRoutingAdvice`,
  `regularized_gamma_p` lean, `gpu::autocorrelation`, special functions,
  and cross-spring shader flows. Binary: `validate_cross_spring_modern`.

- **New**: `primal_science` handlers for `science.spi_drought_index`,
  `science.autocorrelation`, `science.gamma_cdf` + ecology aliases — v0.7.5
  capabilities now exposed via JSON-RPC in the `airspring_primal` binary.
  35 capabilities registered (was 30).

- **Exp 084: Comprehensive CPU vs GPU Parity** — 21/21 PASS. Validates all 18
  GPU-accelerated modules (FAO-56, Hargreaves, SCS-CN, Yield, Makkink, Turc,
  Hamon, Blaney-Criddle, VG θ/K, Thornthwaite, GDD, Pedotransfer, Infiltration,
  Autocorrelation, Bootstrap, Jackknife, Diversity, Fused Reduce) CPU vs GPU.
  Documents input-schema divergences (ET₀ e_a path, Hamon daylight formula).

- **Exp 085: toadStool Compute Dispatch** — 19/19 PASS. Validates in-process
  science dispatch (14 JSON-RPC methods + ecology aliases), compute.offload
  flow (graceful absent), cross-primal discovery (7 primals), precision routing,
  and provenance chain validation (hotSpring→neuralSpring→airSpring ACF).

- **Exp 086: metalForge Mixed Hardware Live NUCLEUS** — 17/17 PASS. Live
  hardware probe (RTX 4070 + Titan V + i9-12900K), NUCLEUS mesh construction
  (Tower+Node), 23/27 workload routing (4 NPU-only skipped), ecology pipeline
  (3 stages fully GPU, 0 CPU roundtrips), PCIe bypass detection, transfer
  path matrix, capability-based dispatch validation.

- **Exp 087: NUCLEUS Graph Coordination** — 22/22 PASS. Validates biomeOS
  deployment graphs (airspring_eco_pipeline.toml + cross_primal_soil_microbiome.toml):
  TOML parsing, DAG acyclicity, capability references (4 ecology caps), dependency
  ordering (weather→ET₀→WB→yield), prerequisite checks (toadStool, nestgate),
  Tower+Node atomic detection, and graph-primal alignment.

- **Exp 083: NUCLEUS Modern Deployment Validation** — 43/43 PASS. Validates
  biomeOS NUCLEUS atomic detection (Tower/Node live), primal socket discovery,
  v0.7.5 capability enumeration (35 caps), SPI drought index via JSON-RPC
  (parity: direct vs RPC), autocorrelation via JSON-RPC (cross-spring provenance),
  gamma CDF upstream lean, full ecology pipeline, cross-primal discovery,
  toadStool socket detection, and GPU precision routing (`Df64Only`/Hybrid).
  Binary: `validate_nucleus_modern`.

- **Lib test count**: 865 (was 854).

