//! Central performance and optimization controls.
//!
//! Everything in this module is **render-side / runtime infrastructure**. No
//! value here is serialized into rollback snapshots or read by simulation
//! systems, so resolution, culling, thread counts and diagnostics can be
//! changed without risking checksum mismatches.
//!
//! ## Control surfaces
//!
//! | Area | Knobs |
//! |------|-------|
//! | CPU | `FPS_THREADS`, `FPS_COMPUTE_THREADS`, `FPS_ASYNC_THREADS`, `FPS_IO_THREADS`, `FPS_PERF_LOG`, camera dirty-skip, startup warm-up clamp |
//! | GPU | `FPS_QUALITY`, `FPS_SHADOWS`, `FPS_SHADOW_SIZE`, `FPS_CASCADES`, `FPS_SHADOW_DISTANCE`, `FPS_SSAO`, `FPS_AA`, `FPS_MSAA`, `FPS_CULL_DISTANCE`, `FPS_FOREST_LOD`, `FPS_FOREST_CULL` |
//! | Shader | `FPS_ASYNC_SHADERS` + render-world `PipelineCache` diagnostics |
//! | Caching | `FPS_MESH_CACHE`, `FPS_DEMO_CRATES` + shared `.fpsmesh` mesh/material handles |
//!
//! Every variable can also be placed in a `KEY=VALUE` text file pointed to by
//! `FPS_CONFIG` (environment variables win over file values).
//!
//! ## Bevy 0.13.2 limits (verified against registry sources)
//!
//! * `PipelineCache` / `ShaderCache` are in-memory only; there is no disk
//!   pipeline-cache API. This engine can only expose compile state and let the
//!   GPU driver's own persistent cache handle cross-run shader caching.
//! * `RenderPlugin::synchronous_pipeline_compilation` is the only supported
//!   pipeline compilation switch.
//! * `bevy_pbr` automatic batching requires shared `Mesh` + `StandardMaterial`
//!   handles per entity; the `MeshAssetCache` in `mesh_asset.rs` enables that.

use bevy::core::{TaskPoolOptions, TaskPoolThreadAssignmentPolicy};
use bevy::pbr::ScreenSpaceAmbientOcclusionQualityLevel;
use bevy::prelude::*;
use bevy::render::render_resource::{CachedPipelineState, PipelineCache, PipelineDescriptor};
use bevy::render::renderer::RenderAdapterInfo;
use bevy::render::{Render, RenderApp, RenderSet};
use bevy::tasks::{AsyncComputeTaskPool, ComputeTaskPool, IoTaskPool};
use std::collections::HashMap;
use std::sync::OnceLock;
use std::time::Instant;

use crate::render_quality::QualityPreset;
use crate::SimStats;

#[cfg(windows)]
mod win_affinity {
    use core::ffi::c_void;

    extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn GetProcessAffinityMask(
            h_process: *mut c_void,
            lp_process_affinity_mask: *mut usize,
            lp_system_affinity_mask: *mut usize,
        ) -> i32;
        fn SetProcessAffinityMask(h_process: *mut c_void, dw_process_affinity_mask: usize) -> i32;
    }

    pub fn get_masks() -> Option<(usize, usize)> {
        let mut proc_mask: usize = 0;
        let mut sys_mask: usize = 0;
        // SAFETY: Valid pointers on stack and pseudo-handle from GetCurrentProcess.
        let ok = unsafe {
            GetProcessAffinityMask(GetCurrentProcess(), &mut proc_mask, &mut sys_mask)
        };
        if ok != 0 {
            Some((proc_mask, sys_mask))
        } else {
            None
        }
    }

    pub fn set_mask(mask: usize) -> bool {
        // SAFETY: Valid pseudo-handle and OS-validated affinity mask.
        unsafe { SetProcessAffinityMask(GetCurrentProcess(), mask) != 0 }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AffinityMode {
    /// Respect OS / GPU driver placement (e.g. AMD Vulkan CCX pin) and report it honestly.
    #[default]
    Auto,
    /// Request all logical cores exposed by the system affinity mask.
    All,
    /// Pin to one half (CCX-sized subset) of the system mask when >= 8 logical cores exist.
    Ccx,
}

impl AffinityMode {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" | "default" => Some(Self::Auto),
            "all" | "full" | "1" => Some(Self::All),
            "ccx" | "half" => Some(Self::Ccx),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::All => "all",
            Self::Ccx => "ccx",
        }
    }
}

/// Returns the current process affinity mask and system affinity mask when supported.
#[allow(dead_code)]
pub fn process_affinity_masks() -> Option<(usize, usize)> {
    #[cfg(windows)]
    {
        win_affinity::get_masks()
    }
    #[cfg(not(windows))]
    {
        None
    }
}

/// Applies the configured `FPS_AFFINITY` policy and returns `(effective_mask, system_mask)`.
pub fn apply_affinity_mode(mode: AffinityMode) -> Option<(usize, usize)> {
    #[cfg(windows)]
    {
        let (proc_mask, sys_mask) = win_affinity::get_masks()?;
        match mode {
            AffinityMode::Auto => Some((proc_mask, sys_mask)),
            AffinityMode::All => {
                if proc_mask != sys_mask {
                    let _ = win_affinity::set_mask(sys_mask);
                }
                win_affinity::get_masks()
            }
            AffinityMode::Ccx => {
                let total = sys_mask.count_ones();
                if total >= 8 {
                    let half = total / 2;
                    let mut ccx_mask = 0usize;
                    let mut picked = 0u32;
                    for bit in 0..usize::BITS {
                        let flag = 1usize << bit;
                        if (sys_mask & flag) != 0 {
                            ccx_mask |= flag;
                            picked += 1;
                            if picked >= half {
                                break;
                            }
                        }
                    }
                    if ccx_mask != 0 && proc_mask != ccx_mask {
                        let _ = win_affinity::set_mask(ccx_mask);
                    }
                }
                win_affinity::get_masks()
            }
        }
    }
    #[cfg(not(windows))]
    {
        let _ = mode;
        None
    }
}

pub const DEFAULT_WORLD_CULL_DISTANCE: f32 = 2000.0;
pub const DEFAULT_FOREST_NEAR_LOD_DISTANCE: f32 = 400.0;
pub const DEFAULT_FOREST_CULL_DISTANCE: f32 = 600.0;
pub const DEFAULT_LOD_BIAS: f32 = 4.0;
pub const DEFAULT_FIRST_CASCADE_FAR_BOUND: f32 = 16.0;
/// First-cascade far bound derived from the configured shadow distance. Keeps
/// short-range shadow setups useful while never exceeding the default 12 m.
pub fn first_cascade_far_bound(shadow_max_distance: f32) -> f32 {
    DEFAULT_FIRST_CASCADE_FAR_BOUND.min((shadow_max_distance * 0.5).max(1.0))
}
/// Rolling frame-time window used for p50/p95/p99/max statistics.
pub const PERF_SAMPLE_WINDOW: usize = 300;

// =============================================================================
// Config source (environment + optional FPS_CONFIG file)
// =============================================================================

/// Flat `KEY=VALUE` snapshot. Environment variables override file values;
/// only `FPS_*` environment variables are captured so unrelated process state
/// cannot leak into the engine.
#[derive(Debug, Clone, Default)]
pub struct KeyValues {
    entries: HashMap<String, String>,
}

impl KeyValues {
    /// Parses a simple `KEY=VALUE` (or `KEY: VALUE`) config file. Lines may be
    /// commented with `#` or `//`; surrounding single/double quotes are removed.
    pub fn parse(text: &str) -> Self {
        let mut entries = HashMap::new();
        for raw in text.lines() {
            let line = raw.trim();
            if line.is_empty() || line.starts_with('#') || line.starts_with("//") {
                continue;
            }
            let Some((key_raw, value_raw)) = line
                .split_once('=')
                .or_else(|| line.split_once(':'))
            else {
                continue;
            };
            let key = key_raw
                .trim()
                .strip_prefix("export ")
                .unwrap_or(key_raw.trim())
                .trim()
                .to_ascii_uppercase();
            if key.is_empty() {
                continue;
            }
            let mut value = value_raw.trim().to_string();
            if value.len() >= 2
                && ((value.starts_with('"') && value.ends_with('"'))
                    || (value.starts_with('\'') && value.ends_with('\'')))
            {
                value = value[1..value.len() - 1].to_string();
            }
            entries.insert(key, value);
        }
        Self { entries }
    }

    pub fn from_env_and_file() -> Self {
        let mut kv = Self::default();
        if let Ok(path) = std::env::var("FPS_CONFIG") {
            match std::fs::read_to_string(&path) {
                Ok(text) => {
                    let file = Self::parse(&text);
                    println!(
                        "[OPT] Config file: {} ({} key(s))",
                        path,
                        file.entries.len()
                    );
                    kv.entries = file.entries;
                }
                Err(err) => {
                    eprintln!("[OPT] Could not read FPS_CONFIG '{}': {}", path, err);
                }
            }
        }
        for (key, value) in std::env::vars() {
            if key.starts_with("FPS_") && !value.trim().is_empty() {
                kv.entries.insert(key, value);
            }
        }
        kv
    }

    pub fn get(&self, key: &str) -> Option<&str> {
        self.entries.get(key).map(String::as_str)
    }

    #[cfg(test)]
    fn with(mut self, key: &str, value: &str) -> Self {
        self.entries.insert(key.to_string(), value.to_string());
        self
    }
}

fn global_key_values() -> &'static KeyValues {
    static KV: OnceLock<KeyValues> = OnceLock::new();
    KV.get_or_init(KeyValues::from_env_and_file)
}

// =============================================================================
// Render tuning (resolved GPU-facing values)
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AaMode {
    None,
    Fxaa,
    Taa,
}

impl AaMode {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "none" | "off" | "0" => Some(Self::None),
            "fxaa" | "1" => Some(Self::Fxaa),
            "taa" | "2" => Some(Self::Taa),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Fxaa => "fxaa",
            Self::Taa => "taa",
        }
    }
}

/// Fully resolved render settings after preset selection + environment
/// overrides. Immutable for the process lifetime (stored in a `OnceLock`).
#[derive(Clone)]
pub struct RenderTuning {
    pub preset: QualityPreset,
    pub world_cull_distance: f32,
    pub forest_near_lod_distance: f32,
    pub forest_cull_distance: f32,
    pub shadows_enabled: bool,
    pub shadow_map_size: usize,
    pub cascade_count: usize,
    pub shadow_max_distance: f32,
    pub shadow_first_cascade_far_bound: f32,
    pub ssao_quality: Option<ScreenSpaceAmbientOcclusionQualityLevel>,
    pub aa_mode: AaMode,
    pub msaa: Msaa,
    /// Whether the overlay viewmodel camera also runs a full-screen FXAA pass.
    pub viewmodel_fxaa: bool,
    /// Set when an explicit `FPS_MSAA` request had to be disabled because the
    /// resolved anti-aliasing stack (SSAO, or TAA which inserts `Msaa::Off`)
    /// requires MSAA off in Bevy 0.13.
    pub msaa_forced_off: Option<&'static str>,
}

impl RenderTuning {
    pub fn resolve(kv: &KeyValues) -> Self {
        let preset = QualityPreset::from_value(kv.get("FPS_QUALITY"));

        let shadows_enabled = parse_bool_key(kv, "FPS_SHADOWS").unwrap_or(true);
        let shadow_map_size = parse_usize_clamped(kv, "FPS_SHADOW_SIZE", 256, 8192)
            .unwrap_or_else(|| preset.shadow_map_size());
        let cascade_count = parse_usize_clamped(kv, "FPS_CASCADES", 1, 4)
            .unwrap_or_else(|| preset.cascade_count());
        let shadow_max_distance = parse_f32_clamped(kv, "FPS_SHADOW_DISTANCE", 10.0, 2000.0)
            .unwrap_or_else(|| preset.shadow_distance());
        let shadow_first_cascade_far_bound = first_cascade_far_bound(shadow_max_distance);
        let viewmodel_fxaa = parse_bool_key(kv, "FPS_VM_FXAA").unwrap_or(false);

        let preset_ssao = preset.ssao_quality();
        let ssao_quality = match kv.get("FPS_SSAO") {
            None => preset_ssao,
            Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                "0" | "off" | "false" | "no" | "none" => None,
                "1" | "on" | "true" | "yes" => {
                    preset_ssao.or(Some(ScreenSpaceAmbientOcclusionQualityLevel::Low))
                }
                "low" => Some(ScreenSpaceAmbientOcclusionQualityLevel::Low),
                "medium" | "med" => Some(ScreenSpaceAmbientOcclusionQualityLevel::Medium),
                "high" => Some(ScreenSpaceAmbientOcclusionQualityLevel::High),
                "ultra" => Some(ScreenSpaceAmbientOcclusionQualityLevel::Ultra),
                other => {
                    eprintln!(
                        "[OPT] Ignoring invalid FPS_SSAO='{}' (expected 0/1/low/medium/high/ultra).",
                        other
                    );
                    preset_ssao
                }
            },
        };

        let preset_aa = if preset.uses_taa() {
            AaMode::Taa
        } else {
            AaMode::Fxaa
        };
        let aa_mode = match kv.get("FPS_AA") {
            None => preset_aa,
            Some(raw) => AaMode::parse(raw).unwrap_or_else(|| {
                eprintln!(
                    "[OPT] Ignoring invalid FPS_AA='{}' (expected none/fxaa/taa).",
                    raw
                );
                preset_aa
            }),
        };

        let mut msaa = match kv.get("FPS_MSAA") {
            None => Msaa::Off,
            Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                "off" | "0" | "1" | "none" => Msaa::Off,
                "2" | "sample2" | "msaa2" => Msaa::Sample2,
                "4" | "sample4" | "msaa4" => Msaa::Sample4,
                "8" | "sample8" | "msaa8" => Msaa::Sample8,
                other => {
                    eprintln!(
                        "[OPT] Ignoring invalid FPS_MSAA='{}' (expected off/2/4/8).",
                        other
                    );
                    Msaa::Off
                }
            },
        };
        let mut msaa_forced_off = None;
        if ssao_quality.is_some() && msaa != Msaa::Off {
            msaa = Msaa::Off;
            msaa_forced_off = Some("Bevy 0.13 SSAO requires MSAA off");
        }
        if aa_mode == AaMode::Taa && msaa != Msaa::Off {
            msaa = Msaa::Off;
            msaa_forced_off = Some("Bevy 0.13 TAA requires MSAA off");
        }

        let world_cull_distance =
            parse_f32_clamped(kv, "FPS_CULL_DISTANCE", 20.0, 2000.0).unwrap_or(DEFAULT_WORLD_CULL_DISTANCE);
        let forest_cull_distance = parse_f32_clamped(kv, "FPS_FOREST_CULL", 20.0, 2000.0)
            .unwrap_or(DEFAULT_FOREST_CULL_DISTANCE);
        let mut forest_near_lod_distance = parse_f32_clamped(kv, "FPS_FOREST_LOD", 5.0, 2000.0)
            .unwrap_or(DEFAULT_FOREST_NEAR_LOD_DISTANCE);
        if forest_near_lod_distance > forest_cull_distance {
            eprintln!(
                "[OPT] FPS_FOREST_LOD ({:.0} m) exceeds forest cull distance ({:.0} m); clamping LOD switch to cull distance.",
                forest_near_lod_distance, forest_cull_distance
            );
            forest_near_lod_distance = forest_cull_distance;
        }

        Self {
            preset,
            world_cull_distance,
            forest_near_lod_distance,
            forest_cull_distance,
            shadows_enabled,
            shadow_map_size,
            cascade_count,
            shadow_max_distance,
            shadow_first_cascade_far_bound,
            ssao_quality,
            aa_mode,
            msaa,
            viewmodel_fxaa,
            msaa_forced_off,
        }
    }
}

/// Resolved render tuning shared by `RenderClass`, `map_loader`,
/// `render_quality` and `main`.
pub fn render_tuning() -> &'static RenderTuning {
    static TUNING: OnceLock<RenderTuning> = OnceLock::new();
    TUNING.get_or_init(|| RenderTuning::resolve(global_key_values()))
}

// =============================================================================
// CPU task pool plan + runtime controls
// =============================================================================

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ThreadOverrides {
    pub total: Option<usize>,
    pub compute: Option<usize>,
    pub async_compute: Option<usize>,
    pub io: Option<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolPlan {
    pub io: usize,
    pub async_compute: usize,
    pub compute: usize,
}

impl PoolPlan {
    pub fn total(self) -> usize {
        self.io + self.async_compute + self.compute
    }
}

/// Deterministic task-pool sizing. Defaults reproduce Bevy's 25%/25%/remainder
/// split (12 logical cores -> io=3, async=3, compute=6). `FPS_THREADS` caps the
/// total pool budget, per-pool variables pin exact counts, and every pool keeps
/// at least one thread.
pub fn plan_pools(available: usize, threads: &ThreadOverrides) -> PoolPlan {
    let available = available.max(1);
    let budget = threads.total.unwrap_or(available).clamp(1, 256);
    let io = threads
        .io
        .unwrap_or_else(|| ((budget as f32 * 0.25).round() as usize).clamp(1, 4))
        .clamp(1, 256);
    let async_compute = threads
        .async_compute
        .unwrap_or_else(|| ((budget as f32 * 0.25).round() as usize).clamp(1, 4))
        .clamp(1, 256);
    let compute = match threads.compute {
        Some(explicit) => explicit.clamp(1, 256),
        None => budget.saturating_sub(io + async_compute).max(1),
    };
    PoolPlan {
        io,
        async_compute,
        compute,
    }
}

fn exact_policy(threads: usize) -> TaskPoolThreadAssignmentPolicy {
    TaskPoolThreadAssignmentPolicy {
        min_threads: threads,
        max_threads: threads,
        percent: 0.0,
    }
}

#[derive(Resource, Debug, Clone)]
pub struct OptimizationConfig {
    pub threads: ThreadOverrides,
    pub affinity: AffinityMode,
    /// `true` (default): background async pipeline compilation on the async
    /// compute pool. `false`: synchronous compilation (`RenderPlugin`).
    pub async_shaders: bool,
    /// Periodic `[PERF]` log interval; `0.0` disables the log.
    pub perf_log_secs: f32,
    /// Share compiled `.fpsmesh` GPU handles (enables automatic batching).
    pub mesh_cache: bool,
    /// Number of demo crate instances spawned (`FPS_DEMO_CRATES`, default 1).
    pub demo_crates: usize,
}

impl OptimizationConfig {
    pub fn load() -> Self {
        Self::resolve(global_key_values())
    }

    pub fn resolve(kv: &KeyValues) -> Self {
        let threads = ThreadOverrides {
            total: parse_usize_clamped(kv, "FPS_THREADS", 1, 256),
            compute: parse_usize_clamped(kv, "FPS_COMPUTE_THREADS", 1, 256),
            async_compute: parse_usize_clamped(kv, "FPS_ASYNC_THREADS", 1, 256),
            io: parse_usize_clamped(kv, "FPS_IO_THREADS", 1, 256),
        };
        let affinity = match kv.get("FPS_AFFINITY") {
            None => AffinityMode::Auto,
            Some(raw) => AffinityMode::parse(raw).unwrap_or_else(|| {
                eprintln!(
                    "[OPT] Ignoring invalid FPS_AFFINITY='{}' (expected auto/all/ccx).",
                    raw
                );
                AffinityMode::Auto
            }),
        };
        let async_shaders = parse_bool_key(kv, "FPS_ASYNC_SHADERS").unwrap_or(true);
        let perf_log_secs = match kv.get("FPS_PERF_LOG") {
            None => 0.0,
            Some(raw) => match parse_bool(raw) {
                Some(true) => 5.0,
                Some(false) => 0.0,
                None => match raw.trim().parse::<f32>() {
                    Ok(seconds) if seconds.is_finite() && seconds >= 0.0 => seconds.min(3600.0),
                    _ => {
                        eprintln!(
                            "[OPT] Ignoring invalid FPS_PERF_LOG='{}' (expected 0/1/seconds).",
                            raw
                        );
                        0.0
                    }
                },
            },
        };
        let mesh_cache = parse_bool_key(kv, "FPS_MESH_CACHE").unwrap_or(true);
        let demo_crates = parse_usize_clamped(kv, "FPS_DEMO_CRATES", 0, 512).unwrap_or(1);
        Self {
            threads,
            affinity,
            async_shaders,
            perf_log_secs,
            mesh_cache,
            demo_crates,
        }
    }

    pub fn pool_plan(&self, available: usize) -> PoolPlan {
        plan_pools(available, &self.threads)
    }

    /// Task-pool options with exact per-pool thread counts. `create_default_pools`
    /// clamps `available_parallelism()` to `min_total_threads..=max_total_threads`
    /// and then assigns each pool via its fixed min/max policy.
    pub fn task_pool_options(&self, available: usize) -> TaskPoolOptions {
        let plan = self.pool_plan(available);
        let total = plan.total();
        TaskPoolOptions {
            min_total_threads: total,
            max_total_threads: total,
            io: exact_policy(plan.io),
            async_compute: exact_policy(plan.async_compute),
            compute: exact_policy(plan.compute),
        }
    }

    pub fn log_controls(&self) {
        let perf = if self.perf_log_secs > 0.0 {
            format!("{:.1}s", self.perf_log_secs)
        } else {
            "off".to_string()
        };
        println!(
            "[OPT] Controls: affinity={} | pipeline compilation={} | fpsmesh handle cache={} | perf log={} | camera dirty-skip=on | startup warm-up clamp=on | demo crates={}",
            self.affinity.label(),
            if self.async_shaders { "async" } else { "sync" },
            if self.mesh_cache { "on" } else { "off" },
            perf,
            self.demo_crates,
        );
    }
}

// =============================================================================
// Parsing helpers
// =============================================================================

fn parse_bool(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "on" | "yes" | "enabled" => Some(true),
        "0" | "false" | "off" | "no" | "disabled" => Some(false),
        _ => None,
    }
}

fn parse_bool_key(kv: &KeyValues, key: &str) -> Option<bool> {
    let raw = kv.get(key)?;
    match parse_bool(raw) {
        Some(value) => Some(value),
        None => {
            eprintln!(
                "[OPT] Ignoring invalid {}='{}' (expected 0/1/on/off/true/false).",
                key, raw
            );
            None
        }
    }
}

fn parse_f32_clamped(kv: &KeyValues, key: &str, min: f32, max: f32) -> Option<f32> {
    let raw = kv.get(key)?;
    match raw.trim().parse::<f32>() {
        Ok(value) if value.is_finite() => {
            let clamped = value.clamp(min, max);
            if (clamped - value).abs() > f32::EPSILON {
                eprintln!(
                    "[OPT] Clamping {}={} to {} (allowed {}..={}).",
                    key, value, clamped, min, max
                );
            }
            Some(clamped)
        }
        _ => {
            eprintln!(
                "[OPT] Ignoring invalid {}='{}' (expected number {}..={}).",
                key, raw, min, max
            );
            None
        }
    }
}

fn parse_usize_clamped(kv: &KeyValues, key: &str, min: usize, max: usize) -> Option<usize> {
    let raw = kv.get(key)?;
    match raw.trim().parse::<usize>() {
        Ok(value) => {
            let clamped = value.clamp(min, max);
            if clamped != value {
                eprintln!(
                    "[OPT] Clamping {}={} to {} (allowed {}..={}).",
                    key, value, clamped, min, max
                );
            }
            Some(clamped)
        }
        Err(_) => {
            eprintln!(
                "[OPT] Ignoring invalid {}='{}' (expected integer {}..={}).",
                key, raw, min, max
            );
            None
        }
    }
}

// =============================================================================
// Shared camera-movement gate for distance culling / LOD systems
// =============================================================================

/// Returns `true` the first time and whenever the camera has translated since
/// the last call. Culling and LOD depend only on viewer position, so when this
/// returns `false` the caller can skip its entity iteration entirely.
pub fn camera_moved(last: &mut Option<Vec3>, current: Vec3) -> bool {
    match last {
        Some(previous) if previous.distance_squared(current) < 1e-8 => false,
        _ => {
            *last = Some(current);
            true
        }
    }
}

// =============================================================================
// Frame-time / perf monitor
// =============================================================================

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PerfSummary {
    pub fps: f32,
    pub avg_ms: f32,
    pub p50_ms: f32,
    pub p95_ms: f32,
    pub p99_ms: f32,
    pub max_ms: f32,
}

pub fn summarize_samples(samples: &[f32]) -> PerfSummary {
    if samples.is_empty() {
        return PerfSummary::default();
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let len = sorted.len();
    let avg_ms = sorted.iter().sum::<f32>() / len as f32;
    let percentile = |q: f32| -> f32 {
        let index = (((len - 1) as f32) * q).round() as usize;
        sorted[index.min(len - 1)]
    };
    PerfSummary {
        fps: if avg_ms > 0.0 { 1000.0 / avg_ms } else { 0.0 },
        avg_ms,
        p50_ms: percentile(0.50),
        p95_ms: percentile(0.95),
        p99_ms: percentile(0.99),
        max_ms: sorted[len - 1],
    }
}

#[derive(Resource, Debug)]
pub struct PerfStats {
    samples: Vec<f32>,
    write: usize,
    filled: usize,
    pub avg_ms: f32,
    pub fps: f32,
    pub p50_ms: f32,
    pub p95_ms: f32,
    pub p99_ms: f32,
    pub max_ms: f32,
    pub sample_count: usize,
    pub sim_ms: f32,
    pub entities: usize,
    pub frames_total: u64,
}

impl Default for PerfStats {
    fn default() -> Self {
        Self {
            samples: vec![0.0; PERF_SAMPLE_WINDOW],
            write: 0,
            filled: 0,
            avg_ms: 0.0,
            fps: 0.0,
            p50_ms: 0.0,
            p95_ms: 0.0,
            p99_ms: 0.0,
            max_ms: 0.0,
            sample_count: 0,
            sim_ms: 0.0,
            entities: 0,
            frames_total: 0,
        }
    }
}

impl PerfStats {
    fn push(&mut self, frame_ms: f32) {
        self.samples[self.write] = frame_ms;
        self.write = (self.write + 1) % PERF_SAMPLE_WINDOW;
        self.filled = (self.filled + 1).min(PERF_SAMPLE_WINDOW);
        self.frames_total = self.frames_total.saturating_add(1);
    }

    fn refresh(&mut self, sim_ms: f32, entities: usize) {
        let window = if self.filled == PERF_SAMPLE_WINDOW {
            &self.samples[..]
        } else {
            &self.samples[..self.filled]
        };
        let summary = summarize_samples(window);
        self.fps = summary.fps;
        self.avg_ms = summary.avg_ms;
        self.p50_ms = summary.p50_ms;
        self.p95_ms = summary.p95_ms;
        self.p99_ms = summary.p99_ms;
        self.max_ms = summary.max_ms;
        self.sample_count = window.len();
        self.sim_ms = sim_ms;
        self.entities = entities;
    }
}

#[derive(Default)]
struct PerfClock {
    last: Option<Instant>,
    since_log: f32,
    frames_since_refresh: u32,
}

fn sys_perf_monitor(
    config: Res<OptimizationConfig>,
    sim: Res<SimStats>,
    quality: Res<QualityPreset>,
    entities: Query<Entity>,
    mut stats: ResMut<PerfStats>,
    mut clock: Local<PerfClock>,
) {
    let now = Instant::now();
    let Some(previous) = clock.last.replace(now) else {
        // First frame only primes the wall clock; the startup delta (asset /
        // shader warmup) is not a steady-state frame time.
        return;
    };
    let frame_ms = now.duration_since(previous).as_secs_f32() * 1000.0;
    if !frame_ms.is_finite() || !(0.0..10_000.0).contains(&frame_ms) {
        return;
    }
    stats.push(frame_ms);
    clock.frames_since_refresh += 1;
    clock.since_log += frame_ms / 1000.0;

    let log_due = config.perf_log_secs > 0.0 && clock.since_log >= config.perf_log_secs;
    if clock.frames_since_refresh >= 15 || log_due {
        let entity_count = entities.iter().count();
        stats.refresh(sim.avg_tick_ms, entity_count);
        clock.frames_since_refresh = 0;
        if log_due {
            clock.since_log = 0.0;
            println!(
                "[PERF] {:.1} FPS | frame ms avg {:.2} p50 {:.2} p95 {:.2} p99 {:.2} max {:.2} ({} frames) | sim {:.2} ms | {} entities | {} quality | pools compute={} async={} io={}",
                stats.fps,
                stats.avg_ms,
                stats.p50_ms,
                stats.p95_ms,
                stats.p99_ms,
                stats.max_ms,
                stats.sample_count,
                stats.sim_ms,
                stats.entities,
                quality.label(),
                ComputeTaskPool::get().thread_num(),
                AsyncComputeTaskPool::get().thread_num(),
                IoTaskPool::get().thread_num(),
            );
        }
    }
}

// =============================================================================
// Render-world shader / pipeline diagnostics
// =============================================================================

#[derive(Resource, Clone, Copy)]
struct RenderDiagSettings {
    async_shaders: bool,
}

struct RenderDiagState {
    frames: u32,
    logged_settled: bool,
}

impl Default for RenderDiagState {
    fn default() -> Self {
        Self {
            frames: 0,
            logged_settled: false,
        }
    }
}

/// Runs inside the render sub-app's `Render` schedule. Logs the active GPU
/// adapter once, then reports the pipeline cache state once compilation has
/// settled (or after 600 render frames, whichever comes first).
fn sys_render_diagnostics(
    adapter_info: Option<Res<RenderAdapterInfo>>,
    cache: Res<PipelineCache>,
    settings: Res<RenderDiagSettings>,
    mut state: Local<RenderDiagState>,
) {
    state.frames = state.frames.saturating_add(1);
    let frame = state.frames;

    if frame == 1 {
        if let Some(adapter) = adapter_info {
            let info = &adapter.0;
            println!(
                "[GPU] Adapter: {} | backend {:?} | type {:?} | driver {} {} | vendor {:#06x} device {:#06x}",
                info.name, info.backend, info.device_type, info.driver, info.driver_info, info.vendor, info.device
            );
        }
    }

    let should_scan = !state.logged_settled || frame % 600 == 0;
    if !should_scan {
        return;
    }

    let mut total = 0usize;
    let mut ok = 0usize;
    let mut creating = 0usize;
    let mut queued = 0usize;
    let mut error_count = 0usize;
    let mut errors: Vec<(String, String)> = Vec::new();
    for pipeline in cache.pipelines() {
        total += 1;
        match &pipeline.state {
            CachedPipelineState::Ok(_) => ok += 1,
            CachedPipelineState::Creating(_) => creating += 1,
            CachedPipelineState::Queued => queued += 1,
            CachedPipelineState::Err(err) => {
                error_count += 1;
                if errors.len() < 8 {
                    let label = match &pipeline.descriptor {
                        PipelineDescriptor::RenderPipelineDescriptor(desc) => desc
                            .label
                            .as_deref()
                            .unwrap_or("<unnamed render pipeline>"),
                        PipelineDescriptor::ComputePipelineDescriptor(desc) => desc
                            .label
                            .as_deref()
                            .unwrap_or("<unnamed compute pipeline>"),
                    }
                    .to_string();
                    let mut message = format!("{:?}", err);
                    if message.len() > 320 {
                        message.truncate(320);
                        message.push_str("...");
                    }
                    errors.push((label, message));
                }
            }
        }
    }

    if !state.logged_settled && ((creating == 0 && queued == 0 && frame >= 2) || frame >= 600) {
        state.logged_settled = true;
        println!(
            "[SHADER] Pipeline cache: {} pipelines ({} compiled, {} failed, {} pending) after {} render frames | async compilation {} | in-memory only (Bevy 0.13.2 has no disk pipeline cache API)",
            total,
            ok,
            error_count,
            creating + queued,
            frame,
            if settings.async_shaders { "on" } else { "off" },
        );
        for (label, message) in &errors {
            eprintln!("[SHADER] Pipeline error [{}]: {}", label, message);
        }
    }
}

// =============================================================================
// Plugin
// =============================================================================

/// Logs the live OS process affinity after GPU initialization (when drivers such
/// as AMD Vulkan may have applied a single-CCX mask) and enforces `FPS_AFFINITY`.
fn sys_apply_and_log_affinity(
    config: Res<OptimizationConfig>,
    mut frames: Local<u32>,
    mut logged: Local<bool>,
) {
    *frames = frames.saturating_add(1);
    if *logged || *frames < 4 {
        return;
    }
    *logged = true;
    if let Some((proc_mask, sys_mask)) = apply_affinity_mode(config.affinity) {
        let active_cores = proc_mask.count_ones();
        let total_cores = sys_mask.count_ones();
        let note = if active_cores < total_cores {
            "CCX/driver pinned"
        } else {
            "all logical cores"
        };
        println!(
            "[CORE] OS affinity: process={:#x} ({}/{} logical cores, {}) | system={:#x} | policy={}",
            proc_mask,
            active_cores,
            total_cores,
            note,
            sys_mask,
            config.affinity.label(),
        );
    }
}

/// Installs the frame-time monitor and render-world shader/pipeline
/// diagnostics. Expects `OptimizationConfig` to be inserted as a resource.
pub struct OptimizationPlugin;

impl Plugin for OptimizationPlugin {
    fn build(&self, app: &mut App) {
        let config = app
            .world
            .get_resource::<OptimizationConfig>()
            .cloned()
            .unwrap_or_else(OptimizationConfig::load);

        app.init_resource::<PerfStats>()
            .add_systems(Update, (sys_apply_and_log_affinity, sys_perf_monitor));

        if let Ok(render_app) = app.get_sub_app_mut(RenderApp) {
            render_app.insert_resource(RenderDiagSettings {
                async_shaders: config.async_shaders,
            });
            render_app.add_systems(Render, sys_render_diagnostics.in_set(RenderSet::Cleanup));
        } else {
            println!("[OPT] RenderApp unavailable; shader pipeline diagnostics disabled.");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_config_text_with_comments_and_quotes() {
        let kv = KeyValues::parse(
            "# comment\n// also comment\nFPS_QUALITY=low\nexport FPS_SHADOWS = \"0\"\nFPS_PERF_LOG: 2.5\nbroken line\n",
        );
        assert_eq!(kv.get("FPS_QUALITY"), Some("low"));
        assert_eq!(kv.get("FPS_SHADOWS"), Some("0"));
        assert_eq!(kv.get("FPS_PERF_LOG"), Some("2.5"));
        assert_eq!(kv.get("BROKEN LINE"), None);
    }

    #[test]
    fn render_tuning_without_overrides_matches_presets() {
        let high = RenderTuning::resolve(&KeyValues::default());
        assert_eq!(high.preset, QualityPreset::High);
        assert_eq!(high.shadow_map_size, 2048);
        assert_eq!(high.cascade_count, 3);
        assert_eq!(high.shadow_max_distance, 250.0);
        assert!(matches!(
            high.ssao_quality,
            Some(ScreenSpaceAmbientOcclusionQualityLevel::Medium)
        ));
        assert_eq!(high.aa_mode, AaMode::Fxaa);
        assert_eq!(high.msaa, Msaa::Off);
        assert!(!high.viewmodel_fxaa);
        assert_eq!(high.world_cull_distance, DEFAULT_WORLD_CULL_DISTANCE);
        assert_eq!(high.forest_cull_distance, DEFAULT_FOREST_CULL_DISTANCE);
        assert_eq!(high.forest_near_lod_distance, DEFAULT_FOREST_NEAR_LOD_DISTANCE);

        let low = RenderTuning::resolve(&KeyValues::default().with("FPS_QUALITY", "low"));
        assert_eq!(low.preset, QualityPreset::Low);
        assert_eq!(low.shadow_map_size, 1024);
        assert_eq!(low.cascade_count, 2);
        assert_eq!(low.shadow_max_distance, 250.0);
        assert!(low.ssao_quality.is_none());

        let ultra = RenderTuning::resolve(&KeyValues::default().with("FPS_QUALITY", "ultra"));
        assert_eq!(ultra.shadow_map_size, 4096);
        assert_eq!(ultra.cascade_count, 4);
        assert_eq!(ultra.shadow_max_distance, 250.0);
        assert_eq!(ultra.aa_mode, AaMode::Taa);
        assert!(matches!(
            ultra.ssao_quality,
            Some(ScreenSpaceAmbientOcclusionQualityLevel::Ultra)
        ));
    }

    #[test]
    fn render_tuning_applies_overrides_and_conflicts() {
        let kv = KeyValues::default()
            .with("FPS_QUALITY", "low")
            .with("FPS_SHADOWS", "0")
            .with("FPS_SHADOW_SIZE", "2048")
            .with("FPS_CASCADES", "3")
            .with("FPS_SHADOW_DISTANCE", "90")
            .with("FPS_SSAO", "high")
            .with("FPS_AA", "taa")
            .with("FPS_MSAA", "4")
            .with("FPS_CULL_DISTANCE", "120")
            .with("FPS_FOREST_LOD", "40")
            .with("FPS_FOREST_CULL", "150");
        let tuning = RenderTuning::resolve(&kv);
        assert_eq!(tuning.preset, QualityPreset::Low);
        assert!(!tuning.shadows_enabled);
        assert_eq!(tuning.shadow_map_size, 2048);
        assert_eq!(tuning.cascade_count, 3);
        assert_eq!(tuning.shadow_max_distance, 90.0);
        assert_eq!(
            tuning.shadow_first_cascade_far_bound, DEFAULT_FIRST_CASCADE_FAR_BOUND
        );
        assert!(matches!(
            tuning.ssao_quality,
            Some(ScreenSpaceAmbientOcclusionQualityLevel::High)
        ));
        assert_eq!(tuning.aa_mode, AaMode::Taa);
        assert_eq!(tuning.msaa, Msaa::Off);
        assert_eq!(
            tuning.msaa_forced_off,
            Some("Bevy 0.13 SSAO requires MSAA off")
        );
        assert_eq!(tuning.world_cull_distance, 120.0);
        assert_eq!(tuning.forest_near_lod_distance, 40.0);
        assert_eq!(tuning.forest_cull_distance, 150.0);

        // MSAA is allowed when SSAO is explicitly disabled by override.
        let msaa_ok = RenderTuning::resolve(
            &KeyValues::default()
                .with("FPS_QUALITY", "low")
                .with("FPS_SSAO", "0")
                .with("FPS_MSAA", "4"),
        );
        assert!(msaa_ok.ssao_quality.is_none());
        assert_eq!(msaa_ok.msaa, Msaa::Sample4);
        assert!(msaa_ok.msaa_forced_off.is_none());

        // TAA also forces MSAA off (TemporalAntiAliasPlugin inserts Msaa::Off).
        let taa_msaa = RenderTuning::resolve(
            &KeyValues::default()
                .with("FPS_QUALITY", "low")
                .with("FPS_AA", "taa")
                .with("FPS_MSAA", "2"),
        );
        assert_eq!(taa_msaa.aa_mode, AaMode::Taa);
        assert_eq!(taa_msaa.msaa, Msaa::Off);
        assert_eq!(
            taa_msaa.msaa_forced_off,
            Some("Bevy 0.13 TAA requires MSAA off")
        );

        // FPS_SSAO=1 on a preset without SSAO enables the cheapest level.
        let ssao_on_low = RenderTuning::resolve(
            &KeyValues::default()
                .with("FPS_QUALITY", "low")
                .with("FPS_SSAO", "1"),
        );
        assert!(matches!(
            ssao_on_low.ssao_quality,
            Some(ScreenSpaceAmbientOcclusionQualityLevel::Low)
        ));

        // Forest LOD switch cannot exceed the forest cull distance.
        let clamped = RenderTuning::resolve(
            &KeyValues::default()
                .with("FPS_FOREST_CULL", "100")
                .with("FPS_FOREST_LOD", "140"),
        );
        assert_eq!(clamped.forest_near_lod_distance, 100.0);
    }

    #[test]
    fn pool_plan_matches_bevy_defaults_and_overrides() {
        let defaults = ThreadOverrides::default();
        assert_eq!(
            plan_pools(12, &defaults),
            PoolPlan {
                io: 3,
                async_compute: 3,
                compute: 6
            }
        );
        assert_eq!(
            plan_pools(8, &defaults),
            PoolPlan {
                io: 2,
                async_compute: 2,
                compute: 4
            }
        );

        let capped = ThreadOverrides {
            total: Some(8),
            ..Default::default()
        };
        assert_eq!(
            plan_pools(12, &capped),
            PoolPlan {
                io: 2,
                async_compute: 2,
                compute: 4
            }
        );

        let pinned = ThreadOverrides {
            compute: Some(2),
            io: Some(1),
            async_compute: Some(1),
            ..Default::default()
        };
        assert_eq!(
            plan_pools(12, &pinned),
            PoolPlan {
                io: 1,
                async_compute: 1,
                compute: 2
            }
        );

        let opts = OptimizationConfig::resolve(
            &KeyValues::default()
                .with("FPS_COMPUTE_THREADS", "2")
                .with("FPS_IO_THREADS", "1")
                .with("FPS_ASYNC_THREADS", "1"),
        );
        let plan = opts.pool_plan(12);
        assert_eq!(plan.total(), 4);
        let tpo = opts.task_pool_options(12);
        assert_eq!(tpo.min_total_threads, 4);
        assert_eq!(tpo.max_total_threads, 4);
        assert_eq!(tpo.io.min_threads, 1);
        assert_eq!(tpo.io.max_threads, 1);
        assert_eq!(tpo.async_compute.min_threads, 1);
        assert_eq!(tpo.async_compute.max_threads, 1);
        assert_eq!(tpo.compute.min_threads, 2);
        assert_eq!(tpo.compute.max_threads, 2);

        // A single explicit compute count pins compute while keeping the
        // default io/async split derived from the available core count.
        let only_compute = ThreadOverrides {
            compute: Some(2),
            ..Default::default()
        };
        assert_eq!(
            plan_pools(12, &only_compute),
            PoolPlan {
                io: 3,
                async_compute: 3,
                compute: 2
            }
        );
    }

    #[test]
    fn optimization_config_parses_flags() {
        let kv = KeyValues::default()
            .with("FPS_ASYNC_SHADERS", "0")
            .with("FPS_AFFINITY", "all")
            .with("FPS_PERF_LOG", "2")
            .with("FPS_MESH_CACHE", "off")
            .with("FPS_DEMO_CRATES", "64")
            .with("FPS_THREADS", "9999");
        let cfg = OptimizationConfig::resolve(&kv);
        assert!(!cfg.async_shaders);
        assert_eq!(cfg.affinity, AffinityMode::All);
        assert_eq!(cfg.perf_log_secs, 2.0);
        assert!(!cfg.mesh_cache);
        assert_eq!(cfg.demo_crates, 64);
        assert_eq!(cfg.threads.total, Some(256), "out-of-range values clamp");

        let defaults = OptimizationConfig::resolve(&KeyValues::default());
        assert!(defaults.async_shaders);
        assert_eq!(defaults.affinity, AffinityMode::Auto);
        assert_eq!(defaults.perf_log_secs, 0.0);
        assert!(defaults.mesh_cache);
        assert_eq!(defaults.demo_crates, 1);

        let bool_log = OptimizationConfig::resolve(&KeyValues::default().with("FPS_PERF_LOG", "1"));
        assert_eq!(bool_log.perf_log_secs, 5.0);
    }

    #[test]
    fn perf_summary_reports_percentiles() {
        let summary = summarize_samples(&[10.0, 20.0, 30.0, 40.0, 50.0]);
        assert!((summary.avg_ms - 30.0).abs() < 1e-5);
        assert!((summary.p50_ms - 30.0).abs() < 1e-5);
        assert!((summary.p95_ms - 50.0).abs() < 1e-5);
        assert!((summary.p99_ms - 50.0).abs() < 1e-5);
        assert!((summary.max_ms - 50.0).abs() < 1e-5);
        assert!((summary.fps - 1000.0 / 30.0).abs() < 1e-3);
        assert_eq!(summarize_samples(&[]), PerfSummary::default());
    }

    #[test]
    fn camera_moved_only_triggers_on_translation() {
        let mut last = None;
        assert!(camera_moved(&mut last, Vec3::ZERO));
        assert!(!camera_moved(&mut last, Vec3::new(0.0, 0.0, 0.00001)));
        assert!(camera_moved(&mut last, Vec3::new(0.5, 0.0, 0.0)));
        assert!(!camera_moved(&mut last, Vec3::new(0.5, 0.0, 0.0)));
    }
}
