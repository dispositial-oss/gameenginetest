# Pine Hollow — FPS Engine & Scene Demo

A Rust workspace for a deterministic-tick first-person shooter core, a Bevy 0.13.2
player/editor host, and an offline asset pipeline. The current playable scene is
**Pine Hollow**: a procedurally generated forest clearing with a timber cabin,
terrain heightfield, conifer/birch forest, dynamic sky, and a first-person weapon.

> **Status: pre-alpha vertical slice.** Movement, rendering presets, the scene, the
> asset pipeline, and the fixed-tick simulation loop work. There are no enemies,
> objectives, audio, menus, or real multiplayer transport yet, and the "editor" is
> currently a free-fly scene viewer. See [Project status](#project-status) and
> [`docs/PROJECT_AUDIT.md`](docs/PROJECT_AUDIT.md) for the complete gap analysis and
> prioritized plan.

## Quick start

Requirements: Rust stable (1.75+ recommended), a Vulkan or DX12 GPU, and on Windows
the MSVC build tools. Run all commands from the repository root so the default
`assets/` root resolves.

```powershell
# Play (builds with optimized dependencies, fast rebuilds for workspace crates)
cargo run -p fps_game

# Free-fly scene viewer ("editor" binary today)
cargo run -p fps_editor

# Tests
cargo test --workspace
cargo test -p fps_asset_pipeline --features import-gltf

# Asset pipeline (optional glTF import feature)
cargo run -p fps_asset_pipeline --features import-gltf -- demo --out assets/models --lods 4
cargo run -p fps_asset_pipeline -- inspect assets/models/demo_crate.fpsmesh
cargo run -p fps_asset_pipeline -- validate assets/models/demo_crate.fpsmesh
```

For a smaller binary you can try `cargo build --release -p fps_game`; note that a
release build was **not** built or verified in this pass and there is no release
packaging yet.

## Controls

### Play mode (`fps_game`, or `Tab` back from the viewer)

| Input | Action |
|---|---|
| `W A S D` | Move relative to where you are looking |
| Mouse | Look (`Esc` releases the cursor, left click re-captures and fires) |
| `Shift` | Sprint (wider FOV) |
| `Ctrl` / `C` | Crouch / tactical slide when sprinting |
| `Space` | Jump |
| Left mouse | Fire |
| Right mouse | Aim down sights (ADS zoom + tighter spread) |
| `R` | Reload |
| `Q` / `E` / wheel / `1` `2` | Switch weapon (carbine / sidearm) |
| `Tab` / `F1` / `` ` `` | Toggle free-fly viewer camera |

### Free-fly viewer (`fps_editor`, or `Tab` from play mode)

| Input | Action |
|---|---|
| `W A S D` | Fly |
| Right / middle mouse (hold) | Look around |
| `Q` / `E` | Down / up |
| `Shift` / `Ctrl` | Fast / slow |
| Mouse wheel | Fly speed |
| `F` | Frame the cabin |
| `R` | Reset to overview |
| `Tab` | Return to play mode |

The in-game HUD always shows the active mode and its one-line control hint.

## Performance & optimization controls

CPU, GPU, shader and caching controls are built into the runtime
(`client/src/optimization.rs`, shared by `fps_game` and `fps_editor`). Settings resolve once at
startup from environment variables and/or an optional `KEY=VALUE` file pointed to by
`FPS_CONFIG`; **environment variables override file values**. Every value is validated,
clamped with a log line if out of range, and printed in the startup logs. Nothing here
is read by the rollback simulation, so these knobs cannot change gameplay checksums.

### CPU / threading

| Variable | Values | Default | Purpose |
|---|---|---|---|
| `FPS_THREADS` | `1`–`256` | all logical cores | Total task-pool thread budget; split like Bevy defaults (25% IO, 25% async, remainder compute) |
| `FPS_COMPUTE_THREADS` | `1`–`256` | derived from budget | Pin exact compute-pool threads (ECS / parallel map build / render prep) |
| `FPS_ASYNC_THREADS` | `1`–`256` | derived from budget | Pin exact async-compute threads (e.g. async pipeline compilation) |
| `FPS_IO_THREADS` | `1`–`256` | derived from budget | Pin exact IO-pool threads (asset loading) |
| `FPS_PERF_LOG` | `0`/`off`, `1`, or seconds (`2`, `5`, …) | off (`0`) | Periodic `[PERF]` log line (`1` = every 5 s): FPS, frame ms avg/p50/p95/p99/max, sim ms, entities, quality, pool sizes |

On the 12-thread test CPU the defaults yield compute=6, async=3, io=3. An explicit
per-pool pin wins over the budget-derived split, so combining `FPS_THREADS` with a
large explicit pin can exceed the budget; the resolved pools are always logged.

### GPU / rendering

| Variable | Values | Default | Purpose |
|---|---|---|---|
| `FPS_QUALITY` | `low`, `medium`, `high`, `ultra` (or `0`–`3`) | `high` | Base preset: shadow map, cascades, SSAO, AA (Low 1024/2/off/FXAA, Medium 2048/3/low/FXAA, High 4096/4/medium/FXAA, Ultra 4096/4/ultra/TAA) |
| `FPS_VSYNC` | `0`/`off`/`false`; anything else = on | on | Present mode (`AutoNoVsync` for benchmarking/latency) |
| `FPS_SHADOWS` | `0`/`1` | `1` | Directional sun shadow caster on/off |
| `FPS_SHADOW_SIZE` | `256`–`8192` px | preset | Shadow map resolution |
| `FPS_CASCADES` | `1`–`4` | preset | Cascaded shadow map count |
| `FPS_SHADOW_DISTANCE` | `10`–`2000` m | `250` | Cascade shadow maximum distance |
| `FPS_SSAO` | `0`/`1`, `low`, `medium`, `high`, `ultra` | preset | `1` enables SSAO at the preset level (or `low` if the preset has none); `0` disables it |
| `FPS_AA` | `none`, `fxaa`, `taa` | preset | Anti-aliasing mode (FXAA on main + viewmodel camera; TAA on main + FXAA on viewmodel) |
| `FPS_MSAA` | `off`, `2`, `4`, `8` | `off` | MSAA samples. Bevy 0.13 requires MSAA off for SSAO and for TAA, so the resolver forces `off` and logs `[RENDER] FPS_MSAA request disabled` if those are active |
| `FPS_CULL_DISTANCE` | `20`–`2000` m | `2000` | World draw distance applied through `RenderClass::profile()` |
| `FPS_FOREST_CULL` | `20`–`2000` m | `600` | Forest chunk draw distance |
| `FPS_FOREST_LOD` | `5`–`2000` m | `400` | Forest near→far LOD switch distance (clamped to `FPS_FOREST_CULL`) |

### Shaders & caching

| Variable | Values | Default | Purpose |
|---|---|---|---|
| `FPS_ASYNC_SHADERS` | `0`/`1` | `1` | `1`: compile pipelines asynchronously on the async-compute pool (`RenderPlugin.synchronous_pipeline_compilation = false`); `0`: synchronous compile |
| `FPS_MESH_CACHE` | `0`/`1` | `1` | Cache compiled `Mesh` + `StandardMaterial` handles per `(asset, RenderClass)` so repeated `.fpsmesh` props share handles and become eligible for Bevy automatic batching. `0` compiles per instance for A/B tests |
| `FPS_DEMO_CRATES` | `0`–`512` | `1` | Number of `demo_crate.fpsmesh` instances spawned in a grid near the authored spot (0 disables it); used to exercise cache hits and batching |
| `FPS_CONFIG` | file path | unset | Optional config file of `KEY=VALUE` or `KEY: VALUE` lines (`#` / `//` comments, quotes stripped). Supports every key parsed by `optimization` (`FPS_QUALITY`, shadows/SSAO/AA/MSAA, cull/forest, threads, `FPS_ASYNC_SHADERS`, `FPS_PERF_LOG`, `FPS_MESH_CACHE`, `FPS_DEMO_CRATES`). Env vars win |

Scene/debug variables outside `optimization` remain environment-only:

| Variable | Values | Default | Purpose |
|---|---|---|---|
| `FPS_MAP` | `home`, `arena` | `home` | `arena` is the legacy box-arena kept for A/B tests |
| `FPS_ASSET_ROOT` | directory path | auto-detected | Override asset root |
| `FPS_SKIP_HEIGHTFIELD`, `FPS_SKIP_TREE_COLLIDERS` | `1`/`0` | off | Profiling-only bisection switches; not gameplay |

### Diagnostics & logs

The window title is the live diagnostic readout:

```
Pine Hollow | 244 FPS | sim 0.1 ms | 431 entities | High quality
```

FPS is measured against the wall clock; unfocused windows show `unfocused (paused)`
instead of a misleading number. `sim` is the smoothed time spent inside one 60 Hz
simulation tick (`CorePhysicsSchedule`). Startup and runtime logs:

| Log line | Meaning |
|---|---|
| `[CORE] CPU parallelism: … planned pools … actual worker pools …` | Resolved vs actual task-pool thread counts and compilation mode |
| `[OPT] Controls: …` | Active cache / shader / perf-log / warm-up / demo switches |
| `[RENDER] Quality preset: …` | Resolved GPU settings after preset + overrides |
| `[GPU] Adapter: …` | GPU name, backend, device type, driver, vendor/device IDs |
| `[SHADER] Pipeline cache: …` | Pipeline compile summary (compiled / failed / pending, settle frame, async on/off) logged from the render world |
| `[CACHE] FPS mesh cache: …` | Cache entries, hits, misses; plus eviction message on asset change |
| `[PERF] …` | Periodic frame-time stats (enabled by `FPS_PERF_LOG`) |

Startup protections: the fixed-timestep pump primes Bevy's zero first delta and clamps
oversized startup-hitch deltas during the first 240 frames / 3 s to the normal catch-up
ceiling (`4` ticks), logging `[SIM] Warm-up hitch smoothed: …` rather than simulating a
bogus backlog. Steady-state CPU shortfalls still cap catch-up at 4 ticks per frame, drop
excess backlog instead of spiralling, and log `[SIM] CPU cannot keep up`.

## Threading & CPU use

The runtime is genuinely multicore. `game` and `editor` enable Bevy's
`multi-threaded` feature explicitly (with `default-features = false` it is off by
default, which silently downgrades Bevy to a single-threaded schedule executor, fake
single-threaded task pools, synchronous pipeline compilation and no pipelined render
thread). With it enabled:

- Bevy schedules run on its `MultiThreadedExecutor`; non-conflicting systems execute in
  parallel on `ComputeTaskPool`.
- `PipelinedRenderingPlugin` runs the render app on its own thread overlapped with the
  main schedule, and render pipelines compile asynchronously.
- The task pools split the machine's logical cores into IO, async-compute and compute
  pools (e.g. on a 6-core/12-thread CPU: compute 6, async 3, io 3).
- Our own startup work uses the pool too: the 64 terrain chunks and 64 forest chunk
  LOD pairs are generated in parallel on `ComputeTaskPool` before meshes are uploaded
  on the main thread.
- The simulation tick stays strictly chained (fixed order) for rollback determinism;
  it costs ~0.1 ms per tick, so it does not need intra-tick parallelism.
- `FPS_THREADS` / `FPS_COMPUTE_THREADS` / `FPS_ASYNC_THREADS` / `FPS_IO_THREADS`
  override the planned pool sizes; `FPS_ASYNC_SHADERS=0` switches pipeline compilation
  to synchronous (see the control tables above).

At startup the game prints the live topology, for example:

```
[CORE] CPU parallelism: 12 logical cores | planned pools compute=6 async=3 io=3 | actual worker pools compute=6 async=3 io=3 | multithreaded ECS, pipelined rendering, async pipeline compilation.
```

So the `[CORE]` line is evidence, not a promise: it reports both the planned pool
sizes and what the task pools actually received at runtime.

Build note: the dev profile intentionally optimizes dependencies (`opt-level = 2`,
physics math at `3`) and builds workspace crates at `opt-level = 1`. This is why a
debug run is playable and why the first clean build takes several minutes.

Measured on the reference machine (Ryzen 5 3600, Radeon RX 6700, 1280×720 window,
Pine Hollow, `FPS_VSYNC=0`, after the optimization-control pass; steady-state `[PERF]`
windows of 300 frames): Low **326–369 FPS** (p50 ~2.8–3.1 ms), Medium **227–237 FPS**
(p50 ~4.2–4.4 ms), High **212–230 FPS** (p50 ~4.3–4.6 ms), Ultra **207–255 FPS**
(p50 ~3.9–4.7 ms); sim tick 0.07–0.15 ms; roughly 0.9–1.2 CPU-core equivalents busy
across 32–33 OS threads. The scene is GPU-bound, not CPU-scaling bound:
`FPS_THREADS=6` (pools 2/2/2, 26–27 OS threads) still measured 223–240 FPS at High,
and explicit `FPS_COMPUTE_THREADS=5 FPS_ASYNC_THREADS=2 FPS_IO_THREADS=1` measured
212–222 FPS. With the default vsync setting the frame rate was not observed to cap on
the 76 Hz test display; use `FPS_VSYNC=0` for honest throughput numbers.
`FPS_MAP=arena` still loads the legacy test arena.

Effect of the controls that were A/B tested (same scene, `FPS_VSYNC=0`):

- **Mesh-handle cache / batching** (`FPS_DEMO_CRATES=32`, High): cache on reported
  31 hits / 1 miss and spawned 834 entities; steady FPS was ~106–112 cached vs
  ~110–113 uncached (within noise — the frame is GPU-bound), while Low measured
  ~265 FPS cached vs ~250–252 FPS uncached (~5%). The 31 extra crates lower High from
  ~220 to ~106–113 FPS, so handle sharing alone does not make heavy prop counts free.
- **Warm-up clamp:** every run now logs one `[SIM] Warm-up hitch smoothed: …` and the
  old `[SIM] CPU cannot keep up: dropped 183.3 ms` startup drop no longer appears;
  steady-state `[PERF]` windows show p99 3.2–7.0 ms and no catch-up drops. The first
  `[PERF]` window still contains the raw startup stall (one ~190–330 ms frame) while
  shaders/pipelines and the window warm up.
- **Pipeline diagnostics:** 13–20 pipelines compiled per preset, 0 failed, 0 pending
  once settled; synchronous compilation (`FPS_ASYNC_SHADERS=0`) logged `async
  compilation off` with 14 pipelines compiled. There is no on-disk pipeline cache.


## Workspace layout

| Crate | Path | Role |
|---|---|---|
| `fps_engine_core` | `core/` | Deterministic-tick simulation types: KCC movement, weapons/bullets/combat targets, snapshots/checksums, GGRS config, map descriptors, math helpers |
| `fps_client` | `client/` | Shared Bevy runtime library: input, camera, HUD, render quality/culling/LOD, scene loader, `.fpsmesh` runtime loader, runtime controls, single-player GGRS `SyncTestSession` harness |
| `fps_game` | `game/` | Thin executable launcher calling `fps_client::run_client(false)` |
| `fps_editor` | `editor/` | Thin executable launcher calling `fps_client::run_client(true)` (free-fly viewer mode) |
| `fps_asset_pipeline` | `tools/asset_pipeline/` | Offline `.fpsmesh` v3 format, glTF/GLB/OBJ/STL/PLY/Three.js import, weld/LOD/collision/bake/KTX2 generation, `demo-pack` PBR asset builder, CLI |
| Blender add-on | `tools/blender/fps_asset_export.py` | Export validation helper (not yet smoke-tested inside Blender here) |
| Scene assets | `assets/models/*.fpsmesh`, `assets/textures/*.ktx2`, `assets/maps/pine_hollow.json` | 5 textured v3 props, 8 mipmapped KTX2 environment detail maps, exported Pine Hollow JSON map |

`core` never depends on rendering. `game`/`editor` read simulation components and
interpolate visually; rendering must not write back into simulation state.

## Scene: Pine Hollow

- Analytic 160 m terrain heightfield (`core/src/map.rs`), rendered as an 8×8 grid of
  20 m vertex-colored chunks with matching Rapier heightfield collider.
- Timber cabin and static structures baked into 5 merged material-bucket meshes.
- 200 trees (pine/birch) and 18 rocks placed on a 27–66 m annulus around the cabin,
  merged into 20 m chunks. Forest chunks switch to a simplified far-LOD mesh at 50 m
  (fog starts at 45 m) and cull at 170 m; trunk/rock colliders use cheap box/ball shapes.
- Emissive windows/lanterns merged into one unlit mesh.
- World-aligned procedural sky dome (follows camera position, not rotation).
- 4 LODs for the `.fpsmesh` demo crate, streamed via Bevy's `AssetServer`.

## Asset pipeline

`.fpsmesh` is a versioned binary (`b"FPSM"`, u32 version, bincode payload) validated on
load, with a human-readable `.fpsmesh.json` manifest sidecar. The runtime crate is
compiled with `default-features = false`, so the game binary does not link the glTF or
image decoders. See `docs/GRAPHICS_ROADMAP.md` §9 for format and authoring conventions.

## Project status

Working today:

- Camera-relative WASD movement, sprint/crouch/jump, step-up, ground snapping.
- 60 Hz fixed-timestep loop over GGRS (`SyncTestSession`, single local player) with
  snapshots, checksums, and rollback-capable restore path.
- Pine Hollow scene, quality presets, cascaded shadows, SSAO, FXAA/TAA, fog, culling,
  forest near/far LOD, sky dome, HUD, free-fly viewer, `.fpsmesh` loading with LODs.
- Built-in CPU/GPU/shader/caching optimization controls (environment variables or an
  `FPS_CONFIG` file), periodic percentile frame-time logs, GPU adapter and pipeline
  cache diagnostics, shared `.fpsmesh` mesh/material handle cache with invalidation
  and hit/miss stats, and startup warm-up smoothing.
- Offline asset pipeline with unit/integration tests.

Not there yet (see the audit for detail and sequencing):

- Real peer-to-peer networking/multiplayer; the P2P session wrapper and lag
  compensation modules exist in `core` but are not wired into the client.
- Enemies/targets, damage feedback, objectives, audio, menus/settings/pause, rebinding.
- A real editor (selection, inspector, gizmos, undo, save/load) — currently a viewer.
- Runtime material textures/mipmaps, custom GPU instancing beyond Bevy's automatic
  batching, disk-persistent pipeline caching (not available in Bevy 0.13.2), render
  scale / visibility-range controls, HDR/bloom.

## Documentation

- [`docs/PROJECT_AUDIT.md`](docs/PROJECT_AUDIT.md) — weighted whole-project evaluation,
  issue register, and phased plan. Start here.
- [`docs/GRAPHICS_ROADMAP.md`](docs/GRAPHICS_ROADMAP.md) — rendering/asset technique
  matrix, capability notes, and blocked items on Bevy 0.13.2. Much of the arena-era
  text is historical; the top addendum lists what superseded it.
- `archive/` — older notes and logs kept for reference only.

## License

No license file exists yet. Treat the code as all-rights-reserved until a license is
chosen.
