//! Rendering quality presets, camera effect wiring, distance culling and
//! lightweight on-window diagnostics.
//!
//! Everything here is **render-only** state. Nothing in this module is read by
//! the rollback simulation, so visuals can be scaled or toggled without ever
//! changing gameplay checksums.
//!
//! Quality can be selected at startup with the `FPS_QUALITY` environment
//! variable (`low`, `medium`, `high`, `ultra`). `high` is the default.
//! Fine-grained overrides (`FPS_SHADOWS`, `FPS_SSAO`, `FPS_AA`, `FPS_MSAA`,
//! `FPS_CULL_DISTANCE`, ...) are resolved by `crate::optimization` and read
//! through [`render_tuning`].

use bevy::core_pipeline::bloom::{BloomPrefilterSettings, BloomSettings};
use bevy::core_pipeline::contrast_adaptive_sharpening::ContrastAdaptiveSharpeningSettings;
use bevy::core_pipeline::experimental::taa::{TemporalAntiAliasBundle, TemporalAntiAliasPlugin};
use bevy::core_pipeline::fxaa::{Fxaa, Sensitivity};
use bevy::core_pipeline::tonemapping::{DebandDither, Tonemapping};
use bevy::pbr::{
    CascadeShadowConfig, CascadeShadowConfigBuilder, DirectionalLightShadowMap, FogFalloff,
    FogSettings, ScreenSpaceAmbientOcclusionBundle, ScreenSpaceAmbientOcclusionQualityLevel,
    ScreenSpaceAmbientOcclusionSettings, ShadowFilteringMethod,
};
use bevy::prelude::*;
use bevy::render::view::RenderLayers;
use bevy::window::PrimaryWindow;
use std::time::Instant;

use crate::map_loader::{CullDistance, ForestChunkLod};
use crate::optimization::{camera_moved, render_tuning, AaMode, DEFAULT_LOD_BIAS};
use crate::SimStats;

/// Render layer used exclusively by the first-person weapon viewmodel.
pub const VIEWMODEL_LAYER: u8 = 1;

/// Colors used for the sky clear color and distance fog. Matching them hides
/// the horizon seam where geometry ends.
const SKY_COLOR: Color = Color::rgb(0.42, 0.49, 0.58);
const FOG_COLOR: Color = Color::rgb(0.45, 0.52, 0.62);

#[derive(Resource, Debug, Clone, Copy, PartialEq, Eq)]
pub enum QualityPreset {
    Low,
    Medium,
    High,
    Ultra,
}

impl Default for QualityPreset {
    fn default() -> Self {
        Self::High
    }
}

impl QualityPreset {
    /// Resolves `FPS_QUALITY` through the central optimization config
    /// (environment + optional `FPS_CONFIG` file).
    pub fn from_env() -> Self {
        render_tuning().preset
    }

    /// Pure parser used by [`crate::optimization::RenderTuning::resolve`].
    pub fn from_value(value: Option<&str>) -> Self {
        match value {
            Some(value) => match value.trim().to_ascii_lowercase().as_str() {
                "0" | "low" => Self::Low,
                "1" | "medium" | "med" => Self::Medium,
                "2" | "high" => Self::High,
                "3" | "ultra" => Self::Ultra,
                other => {
                    eprintln!("[RENDER] Unknown FPS_QUALITY='{other}', falling back to 'high'.");
                    Self::High
                }
            },
            None => Self::High,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Low => "Low",
            Self::Medium => "Medium",
            Self::High => "High",
            Self::Ultra => "Ultra",
        }
    }

    pub fn shadow_map_size(self) -> usize {
        match self {
            Self::Low => 1024,
            Self::Medium | Self::High => 2048,
            Self::Ultra => 4096,
        }
    }

    pub fn cascade_count(self) -> usize {
        match self {
            Self::Low | Self::Medium => 2,
            Self::High => 3,
            Self::Ultra => 4,
        }
    }

    pub fn shadow_distance(self) -> f32 {
        match self {
            Self::Low | Self::Medium | Self::High | Self::Ultra => 250.0,
        }
    }

    /// SSAO in Bevy 0.13 requires `Msaa::Off` (enforced by the engine), so
    /// presets that use SSAO rely on FXAA / TAA instead of MSAA.
    pub fn ssao_quality(self) -> Option<ScreenSpaceAmbientOcclusionQualityLevel> {
        match self {
            Self::Low => None,
            Self::Medium => Some(ScreenSpaceAmbientOcclusionQualityLevel::Low),
            Self::High => Some(ScreenSpaceAmbientOcclusionQualityLevel::Medium),
            Self::Ultra => Some(ScreenSpaceAmbientOcclusionQualityLevel::Ultra),
        }
    }

    pub fn uses_taa(self) -> bool {
        matches!(self, Self::Ultra)
    }

    /// FXAA on the world camera. Retained for API compatibility; runtime AA
    /// selection is resolved through [`crate::optimization::RenderTuning`].
    #[allow(dead_code)]
    pub fn world_fxaa(self) -> bool {
        !self.uses_taa()
    }

    /// FXAA on the viewmodel camera. Kept for API completeness; runtime AA
    /// selection is resolved through [`crate::optimization::RenderTuning`].
    #[allow(dead_code)]
    pub fn viewmodel_fxaa(self) -> bool {
        true
    }
}

/// Marker placed on the main gameplay camera so distance culling knows which
/// transform is the viewer.
#[derive(Component)]
pub struct DistanceCullingCamera;

/// Marker for the one authored directional sun. The runtime controls panel
/// edits this light's illuminance/color/rotation and cascade configuration.
#[derive(Component)]
pub struct SunLight;

/// Global LOD distance bias applied by `mesh_asset::sys_select_lod`.
///
/// The bias is a divisor on camera distance (`distance / bias`): `1.0` keeps
/// authored thresholds, values above `1.0` keep higher-detail LODs alive
/// farther away (default `4.0` = 4× distance), and values below `1.0` switch
/// to cheaper LODs sooner.
#[derive(Resource, Debug, Clone, Copy, PartialEq)]
pub struct LodBias(pub f32);

impl Default for LodBias {
    fn default() -> Self {
        Self(DEFAULT_LOD_BIAS)
    }
}

/// FXAA configuration shared by the overlay/final camera. `fxaa_high` is the
/// strong edge-detection preset used for both the AA row and the overlay toggle.
pub(crate) fn fxaa_high() -> Fxaa {
    Fxaa {
        enabled: true,
        edge_threshold: Sensitivity::High,
        edge_threshold_min: Sensitivity::High,
    }
}

/// Cascade shadow configuration with preset defaults and `FPS_CASCADES` /
/// `FPS_SHADOW_DISTANCE` overrides from [`render_tuning`].
pub fn cascade_shadow_config(_preset: QualityPreset) -> CascadeShadowConfig {
    let tuning = render_tuning();
    build_cascade_shadow_config(
        tuning.cascade_count,
        tuning.shadow_max_distance,
        tuning.shadow_first_cascade_far_bound,
    )
}

/// Pure cascade builder shared by startup tuning and live runtime edits.
/// `first_cascade_far_bound` comes from
/// [`crate::optimization::first_cascade_far_bound`] so short-range setups keep
/// useful near-field cascade resolution.
pub fn build_cascade_shadow_config(
    num_cascades: usize,
    maximum_distance: f32,
    first_cascade_far_bound: f32,
) -> CascadeShadowConfig {
    let maximum_distance = maximum_distance.clamp(10.0, 2000.0);
    let first_cascade_far_bound = first_cascade_far_bound.clamp(0.5, maximum_distance * 0.9);
    CascadeShadowConfigBuilder {
        num_cascades: num_cascades.clamp(1, 4),
        minimum_distance: 0.1,
        maximum_distance,
        first_cascade_far_bound,
        overlap_proportion: 0.2,
    }
    .build()
}

/// Adds the world-camera render stack (fog, optional SSAO/TAA) for the resolved
/// tuning.
///
/// The world camera is the first camera in a two-camera HDR composite. It must
/// **not** own `Tonemapping`: its graph writes linear HDR into the shared
/// target and `CameraOutputMode::Skip` suppresses the final blit. The overlay
/// camera (order 1) owns tonemapping, bloom, CAS, FXAA and upscaling, so those
/// effects always run once on the combined world+viewmodel image.
pub fn configure_main_camera(commands: &mut Commands, entity: Entity, _preset: QualityPreset) {
    let tuning = render_tuning();
    commands
        .entity(entity)
        // `prepare_mesh_view_bind_groups` requires every PBR view to carry a
        // `Tonemapping` component (it picks the LUT textures), but the world
        // camera must stay linear HDR for the overlay camera to tonemap the
        // combined result. `Tonemapping::None` + disabled dither keeps the
        // pass-through neutral while satisfying that query.
        .insert(Tonemapping::None)
        .insert(DebandDither::Disabled)
        .insert(RenderLayers::from_layers(&[0, crate::shaders::WATER_RENDER_LAYER]))
        .insert(if tuning.aa_mode == AaMode::Taa {
            ShadowFilteringMethod::Jimenez14
        } else {
            ShadowFilteringMethod::Castano13
        })
        .insert(DistanceCullingCamera)
        .insert(FogSettings {
            color: FOG_COLOR,
            falloff: FogFalloff::Linear {
                start: 140.0,
                end: 620.0,
            },
            directional_light_color: Color::rgba(0.85, 0.78, 0.65, 0.35),
            directional_light_exponent: 24.0,
            ..default()
        });

    if let Some(level) = tuning.ssao_quality {
        commands.entity(entity).insert(ScreenSpaceAmbientOcclusionBundle {
            settings: ScreenSpaceAmbientOcclusionSettings {
                quality_level: level,
            },
            ..default()
        });
    }

    if tuning.aa_mode == AaMode::Taa {
        commands.entity(entity).insert(TemporalAntiAliasBundle::default());
    }
}

/// Adds the overlay/viewmodel camera render stack. This camera renders layer 1
/// on top of the shared HDR world target and owns the final image pipeline.
///
/// FXAA is a full-screen pass on this camera: when enabled it filters the
/// combined world+viewmodel image, not only the weapon. The panel labels this
/// honestly ("Overlay FXAA (full frame)").
pub fn configure_viewmodel_camera(commands: &mut Commands, entity: Entity, _preset: QualityPreset) {
    commands
        .entity(entity)
        .insert(RenderLayers::layer(VIEWMODEL_LAYER))
        .insert(ContrastAdaptiveSharpeningSettings::default())
        .insert(BloomSettings {
            intensity: 0.16,
            low_frequency_boost: 0.45,
            prefilter_settings: BloomPrefilterSettings {
                threshold: 1.05,
                threshold_softness: 0.35,
            },
            ..BloomSettings::NATURAL
        });
    let tuning = render_tuning();
    if tuning.aa_mode == AaMode::Fxaa || tuning.viewmodel_fxaa {
        commands.entity(entity).insert(fxaa_high());
    }
}

/// Plugin that installs global render resources for the chosen preset and the
/// per-frame render-only helper systems.
pub struct RenderQualityPlugin {
    pub preset: QualityPreset,
    /// Product name used as the static prefix of the window title.
    pub base_title: &'static str,
}

impl RenderQualityPlugin {
    pub fn new(preset: QualityPreset, base_title: &'static str) -> Self {
        Self { preset, base_title }
    }
}

impl Plugin for RenderQualityPlugin {
    fn build(&self, app: &mut App) {
        let tuning = render_tuning();
        let preset = self.preset;
        app.insert_resource(preset)
            .insert_resource(WindowTitleConfig {
                base_title: self.base_title,
            })
            .insert_resource(ClearColor(SKY_COLOR))
            .insert_resource(AmbientLight {
                // Sky fill. The sun is ~14 klx, so ~2 klx keeps shadowed
                // geometry readable without flattening the lighting.
                color: Color::rgb(0.62, 0.70, 0.82),
                brightness: 1800.0,
            })
            // SSAO requires MSAA off in Bevy 0.13; the tuning resolver enforces
            // this and records whether a user MSAA request had to be disabled.
            .insert_resource(DirectionalLightShadowMap {
                size: tuning.shadow_map_size,
            })
            .insert_resource(LodBias(DEFAULT_LOD_BIAS));

        // TAA is a runtime choice, so the plugin (and its graph node) must
        // exist even when the startup preset does not use TAA. Its `build`
        // inserts `Msaa::Off`; reassert the resolved effective value after it.
        app.add_plugins(TemporalAntiAliasPlugin);
        app.insert_resource(tuning.msaa);

        app.add_systems(
            Update,
            (sys_distance_culling, sys_forest_lod, sys_update_window_title).chain(),
        );

        let ssao_label = match tuning.ssao_quality {
            None => "off",
            Some(ScreenSpaceAmbientOcclusionQualityLevel::Low) => "low",
            Some(ScreenSpaceAmbientOcclusionQualityLevel::Medium) => "medium",
            Some(ScreenSpaceAmbientOcclusionQualityLevel::High) => "high",
            Some(ScreenSpaceAmbientOcclusionQualityLevel::Ultra) => "ultra",
            Some(ScreenSpaceAmbientOcclusionQualityLevel::Custom { .. }) => "custom",
        };
        println!(
            "[RENDER] Quality preset: {} | shadows {} ({}px / {} cascades, {:.0} m) | SSAO {} | AA {} | MSAA {} | world cull {:.0} m | forest LOD {:.0} m / cull {:.0} m.",
            preset.label(),
            if tuning.shadows_enabled { "on" } else { "off" },
            tuning.shadow_map_size,
            tuning.cascade_count,
            tuning.shadow_max_distance,
            ssao_label,
            tuning.aa_mode.label(),
            if tuning.msaa == Msaa::Off {
                "off".to_string()
            } else {
                format!("{}x", tuning.msaa.samples())
            },
            tuning.world_cull_distance,
            tuning.forest_near_lod_distance,
            tuning.forest_cull_distance,
        );
        if let Some(reason) = tuning.msaa_forced_off {
            println!("[RENDER] FPS_MSAA request disabled: {}.", reason);
        }
    }
}

/// Bevy 0.13 ships no `VisibilityRange`, so game entities tagged with
/// [`CullDistance`] are hidden once they are further from the gameplay camera
/// than their configured radius. Runs before Bevy's visibility propagation in
/// `PostUpdate`.
pub fn sys_distance_culling(
    camera: Query<&GlobalTransform, With<DistanceCullingCamera>>,
    cull_changed: Query<(), Changed<CullDistance>>,
    mut objects: Query<(&CullDistance, &GlobalTransform, &mut Visibility)>,
    mut last_camera: Local<Option<Vec3>>,
) {
    let Ok(camera) = camera.get_single() else {
        return;
    };
    let cam_pos = camera.translation();
    // Distance culling depends only on viewer translation, plus newly added /
    // retuned cull distances. When neither changed every object's visibility
    // state is still valid, so skip the whole per-object pass.
    let objects_changed = !cull_changed.is_empty();
    if !camera_moved(&mut last_camera, cam_pos) && !objects_changed {
        return;
    }

    for (distance, transform, mut visibility) in &mut objects {
        let in_range = cam_pos.distance_squared(transform.translation()) <= distance.0 * distance.0;
        let desired = if in_range {
            Visibility::Visible
        } else {
            Visibility::Hidden
        };
        if *visibility != desired {
            *visibility = desired;
        }
    }
}

/// Swaps merged forest chunks between their near (layered) and far (single
/// canopy primitive) meshes. A chunk is all-near or all-far, so the switch is
/// one visibility write per chunk and never splits a draw call.
pub fn sys_forest_lod(
    camera: Query<&GlobalTransform, With<DistanceCullingCamera>>,
    lod_changed: Query<(), Changed<ForestChunkLod>>,
    mut chunks: Query<(&ForestChunkLod, &mut Visibility)>,
    mut far_visibility: Query<&mut Visibility, Without<ForestChunkLod>>,
    mut last_camera: Local<Option<Vec3>>,
) {
    let Ok(camera) = camera.get_single() else {
        return;
    };
    let camera_position = camera.translation();
    let chunks_changed = !lod_changed.is_empty();
    if !camera_moved(&mut last_camera, camera_position) && !chunks_changed {
        return;
    }

    for (lod, mut near_visibility) in &mut chunks {
        let distance = camera_position.distance(lod.center);
        let (show_near, show_far) = if distance <= lod.near_distance {
            (true, false)
        } else if distance <= lod.cull_distance {
            (false, true)
        } else {
            (false, false)
        };

        set_visible(&mut near_visibility, show_near);
        if let Ok(mut far_visibility) = far_visibility.get_mut(lod.far) {
            set_visible(&mut far_visibility, show_far);
        }
    }
}

fn set_visible(visibility: &mut Visibility, visible: bool) {
    let desired = if visible {
        Visibility::Visible
    } else {
        Visibility::Hidden
    };
    if *visibility != desired {
        *visibility = desired;
    }
}

/// Shows a lightweight FPS / simulation / quality readout in the window title.
///
/// FPS is measured against the wall clock, not `Time::delta_seconds`: Bevy
/// clamps frame deltas, which made the old meter report a bogus "4 FPS" when
/// the window was unfocused and running in low-power mode. Unfocused windows
/// say so instead of pretending to be a performance number.
fn sys_update_window_title(
    preset: Res<QualityPreset>,
    plugin: Res<WindowTitleConfig>,
    sim: Res<SimStats>,
    entities: Query<Entity>,
    mut window: Query<&mut Window, With<PrimaryWindow>>,
    mut accumulator: Local<(Option<Instant>, u32)>,
) {
    let Ok(mut window) = window.get_single_mut() else {
        return;
    };

    let now = Instant::now();
    let (started, frames) = &mut *accumulator;
    let started = started.get_or_insert(now);
    *frames += 1;
    let elapsed = now.duration_since(*started).as_secs_f32();
    if elapsed < 0.5 {
        return;
    }

    let fps = *frames as f32 / elapsed;
    *started = now;
    *frames = 0;

    let entity_count = entities.iter().count();
    let performance = if window.focused {
        format!("{fps:.0} FPS | sim {:.1} ms", sim.avg_tick_ms)
    } else {
        "unfocused (paused)".to_string()
    };

    window.title = format!(
        "{} | {} | {} entities | {} quality",
        plugin.base_title,
        performance,
        entity_count,
        preset.label()
    );
}

/// Window title text shared with the diagnostics system.
#[derive(Resource)]
struct WindowTitleConfig {
    base_title: &'static str,
}
