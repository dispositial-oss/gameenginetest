//! Hover-revealed, render-only runtime controls panel.
//!
//! Everything in this module is presentation/rendering state. It is never read
//! by the GGRS rollback schedule, the physics simulation, or snapshot code, so
//! tweaking sliders can never change gameplay checksums.
//!
//! The panel owns:
//!
//! * a typed [`RuntimeRenderSettings`] resource initialised from the resolved
//!   `render_tuning()` plus the live startup scene components,
//! * JSON save/load (`FPS_CONTROLS_FILE` or local `fps_controls.json`),
//! * a cursor-free `bevy_ui` panel with sliders, toggles, palettes, dropdowns,
//!   keyboard navigation, and a tooltip strip,
//! * render-only apply systems for sun/ambient/fog, post-processing, AA/MSAA,
//!   culling/LOD and environment IBL.
//!
//! Cursor capture: opening the panel releases the cursor and remembers the
//! previous grab state. Closing the panel restores it. While the panel is open
//! (or on the frame it closes) gameplay input systems are gated in `main.rs`.

use bevy::core_pipeline::contrast_adaptive_sharpening::ContrastAdaptiveSharpeningSettings;
use bevy::core_pipeline::experimental::taa::TemporalAntiAliasSettings;
use bevy::core_pipeline::fxaa::Fxaa;
use bevy::core_pipeline::prepass::{DepthPrepass, MotionVectorPrepass, NormalPrepass};
use bevy::core_pipeline::tonemapping::{DebandDither, Tonemapping};
use bevy::input::mouse::MouseWheel;
use bevy::core_pipeline::bloom::{BloomPrefilterSettings, BloomSettings};
use bevy::pbr::{
    CascadeShadowConfig, DirectionalLightShadowMap, FogFalloff, FogSettings,
    ScreenSpaceAmbientOcclusionQualityLevel, ScreenSpaceAmbientOcclusionSettings,
};
use bevy::prelude::*;
use bevy::render::camera::{Exposure, TemporalJitter};
use bevy::render::render_asset::RenderAssetUsages;
use bevy::render::render_resource::{
    Extent3d, TextureFormat, TextureViewDescriptor, TextureViewDimension,
};
use bevy::render::texture::{Image, ImageSampler};
use bevy::ui::{FocusPolicy, RelativeCursorPosition};
use bevy::window::{CursorGrabMode, PrimaryWindow};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

use crate::map_loader::{
    sky_dome_mesh, CullDistance, ForestChunkLod, SkyDome, WorldCull,
};
use crate::mesh_asset::BakedLightingPreview;
use crate::optimization::{first_cascade_far_bound, render_tuning, AaMode};
use crate::render_quality::{build_cascade_shadow_config, fxaa_high, LodBias, SunLight};
use crate::{MainCamera, ViewmodelCamera};

pub const SHADOW_MAP_SIZE_CHOICES: [usize; 3] = [1024, 2048, 4096];
/// Panel starts at 36 px while the hover tab spans `10..~37` px, so the two
/// hit regions overlap slightly and moving the pointer straight down from the
/// tab into the panel never crosses a dead gap.
pub const PANEL_TOP: f32 = 36.0;
pub const PANEL_RIGHT: f32 = 12.0;
pub const PANEL_WIDTH: f32 = 392.0;
pub const PANEL_HEIGHT: f32 = 604.0;
pub const ROW_HEIGHT: f32 = 25.0;
pub const MAX_DROPDOWN_OPTIONS: usize = 8;

const ACCENT: Color = Color::rgb(0.95, 0.62, 0.22);
const ROW_SELECTED_BG: Color = Color::rgba(0.20, 0.28, 0.38, 0.85);
const ROW_HOVER_BG: Color = Color::rgba(0.13, 0.17, 0.23, 0.80);
const ROW_IDLE_BG: Color = Color::NONE;
const VALUE_COLOR: Color = Color::rgb(0.95, 0.78, 0.45);
const LABEL_COLOR: Color = Color::rgb(0.82, 0.86, 0.92);
const BUTTON_BG: Color = Color::rgb(0.14, 0.17, 0.22);
const TOOLTIP_HELP: &str =
    "Hover opens / click pins | F2 toggle | Esc close | Up/Down row | Left/Right adjust | Enter activate | R reset | S save | L load";

// =============================================================================
// Serialisable settings
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AaChoice {
    None,
    Fxaa,
    Taa,
}

impl AaChoice {
    pub fn from_tuning(mode: AaMode) -> Self {
        match mode {
            AaMode::None => Self::None,
            AaMode::Fxaa => Self::Fxaa,
            AaMode::Taa => Self::Taa,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::None => "None",
            Self::Fxaa => "FXAA",
            Self::Taa => "TAA",
        }
    }

    pub fn labels() -> &'static [&'static str] {
        &["None", "FXAA", "TAA"]
    }

    pub fn index(self) -> usize {
        match self {
            Self::None => 0,
            Self::Fxaa => 1,
            Self::Taa => 2,
        }
    }

    pub fn from_index(index: usize) -> Self {
        match index % 3 {
            0 => Self::None,
            1 => Self::Fxaa,
            _ => Self::Taa,
        }
    }

    #[cfg(test)]
    pub fn cycle(self, delta: i32) -> Self {
        Self::from_index((self.index() as i32 + delta).rem_euclid(3) as usize)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MsaaChoice {
    Off,
    Sample2,
    Sample4,
    Sample8,
}

impl MsaaChoice {
    pub fn from_msaa(msaa: Msaa) -> Self {
        match msaa {
            Msaa::Off => Self::Off,
            Msaa::Sample2 => Self::Sample2,
            Msaa::Sample4 => Self::Sample4,
            Msaa::Sample8 => Self::Sample8,
        }
    }

    pub fn to_msaa(self) -> Msaa {
        match self {
            Self::Off => Msaa::Off,
            Self::Sample2 => Msaa::Sample2,
            Self::Sample4 => Msaa::Sample4,
            Self::Sample8 => Msaa::Sample8,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Sample2 => "2x",
            Self::Sample4 => "4x",
            Self::Sample8 => "8x",
        }
    }

    pub fn labels() -> &'static [&'static str] {
        &["Off", "2x", "4x", "8x"]
    }

    pub fn index(self) -> usize {
        match self {
            Self::Off => 0,
            Self::Sample2 => 1,
            Self::Sample4 => 2,
            Self::Sample8 => 3,
        }
    }

    pub fn from_index(index: usize) -> Self {
        match index % 4 {
            0 => Self::Off,
            1 => Self::Sample2,
            2 => Self::Sample4,
            _ => Self::Sample8,
        }
    }

    #[cfg(test)]
    pub fn cycle(self, delta: i32) -> Self {
        Self::from_index((self.index() as i32 + delta).rem_euclid(4) as usize)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SsaoChoice {
    Off,
    Low,
    Medium,
    High,
    Ultra,
}

impl SsaoChoice {
    pub fn from_option(level: Option<ScreenSpaceAmbientOcclusionQualityLevel>) -> Self {
        match level {
            None => Self::Off,
            Some(ScreenSpaceAmbientOcclusionQualityLevel::Low) => Self::Low,
            Some(ScreenSpaceAmbientOcclusionQualityLevel::Medium) => Self::Medium,
            Some(ScreenSpaceAmbientOcclusionQualityLevel::High) => Self::High,
            Some(ScreenSpaceAmbientOcclusionQualityLevel::Ultra) => Self::Ultra,
            Some(ScreenSpaceAmbientOcclusionQualityLevel::Custom { .. }) => Self::High,
        }
    }

    pub fn to_option(self) -> Option<ScreenSpaceAmbientOcclusionQualityLevel> {
        match self {
            Self::Off => None,
            Self::Low => Some(ScreenSpaceAmbientOcclusionQualityLevel::Low),
            Self::Medium => Some(ScreenSpaceAmbientOcclusionQualityLevel::Medium),
            Self::High => Some(ScreenSpaceAmbientOcclusionQualityLevel::High),
            Self::Ultra => Some(ScreenSpaceAmbientOcclusionQualityLevel::Ultra),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Low => "Low",
            Self::Medium => "Medium",
            Self::High => "High",
            Self::Ultra => "Ultra",
        }
    }

    pub fn labels() -> &'static [&'static str] {
        &["Off", "Low", "Medium", "High", "Ultra"]
    }

    pub fn index(self) -> usize {
        match self {
            Self::Off => 0,
            Self::Low => 1,
            Self::Medium => 2,
            Self::High => 3,
            Self::Ultra => 4,
        }
    }

    pub fn from_index(index: usize) -> Self {
        match index % 5 {
            0 => Self::Off,
            1 => Self::Low,
            2 => Self::Medium,
            3 => Self::High,
            _ => Self::Ultra,
        }
    }

    #[cfg(test)]
    pub fn cycle(self, delta: i32) -> Self {
        Self::from_index((self.index() as i32 + delta).rem_euclid(5) as usize)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TonemapChoice {
    None,
    Reinhard,
    ReinhardLuminance,
    AcesFitted,
    AgX,
    SomewhatBoringDisplayTransform,
    TonyMcMapface,
    BlenderFilmic,
}

impl TonemapChoice {
    pub fn from_bevy(tonemap: &Tonemapping) -> Self {
        match tonemap {
            Tonemapping::None => Self::None,
            Tonemapping::Reinhard => Self::Reinhard,
            Tonemapping::ReinhardLuminance => Self::ReinhardLuminance,
            Tonemapping::AcesFitted => Self::AcesFitted,
            Tonemapping::AgX => Self::AgX,
            Tonemapping::SomewhatBoringDisplayTransform => Self::SomewhatBoringDisplayTransform,
            Tonemapping::TonyMcMapface => Self::TonyMcMapface,
            Tonemapping::BlenderFilmic => Self::BlenderFilmic,
        }
    }

    pub fn to_bevy(self) -> Tonemapping {
        match self {
            Self::None => Tonemapping::None,
            Self::Reinhard => Tonemapping::Reinhard,
            Self::ReinhardLuminance => Tonemapping::ReinhardLuminance,
            Self::AcesFitted => Tonemapping::AcesFitted,
            Self::AgX => Tonemapping::AgX,
            Self::SomewhatBoringDisplayTransform => Tonemapping::SomewhatBoringDisplayTransform,
            Self::TonyMcMapface => Tonemapping::TonyMcMapface,
            Self::BlenderFilmic => Tonemapping::BlenderFilmic,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::None => "None",
            Self::Reinhard => "Reinhard",
            Self::ReinhardLuminance => "Reinhard Lum",
            Self::AcesFitted => "ACES",
            Self::AgX => "AgX",
            Self::SomewhatBoringDisplayTransform => "Somewhat Boring",
            Self::TonyMcMapface => "Tony McMapface",
            Self::BlenderFilmic => "Blender Filmic",
        }
    }

    pub fn labels() -> &'static [&'static str] {
        &[
            "None",
            "Reinhard",
            "Reinhard Lum",
            "ACES",
            "AgX",
            "Somewhat Boring",
            "Tony McMapface",
            "Blender Filmic",
        ]
    }

    pub fn index(self) -> usize {
        match self {
            Self::None => 0,
            Self::Reinhard => 1,
            Self::ReinhardLuminance => 2,
            Self::AcesFitted => 3,
            Self::AgX => 4,
            Self::SomewhatBoringDisplayTransform => 5,
            Self::TonyMcMapface => 6,
            Self::BlenderFilmic => 7,
        }
    }

    pub fn from_index(index: usize) -> Self {
        match index % 8 {
            0 => Self::None,
            1 => Self::Reinhard,
            2 => Self::ReinhardLuminance,
            3 => Self::AcesFitted,
            4 => Self::AgX,
            5 => Self::SomewhatBoringDisplayTransform,
            6 => Self::TonyMcMapface,
            _ => Self::BlenderFilmic,
        }
    }

    #[cfg(test)]
    pub fn cycle(self, delta: i32) -> Self {
        Self::from_index((self.index() as i32 + delta).rem_euclid(8) as usize)
    }
}

/// Complete runtime-render state. Serialised to JSON on save and sanitised on
/// load. Never referenced by simulation code.
#[derive(Debug, Clone, PartialEq, Resource, Serialize, Deserialize)]
#[serde(default)]
pub struct RuntimeRenderSettings {
    // ---- Lighting / sun ---------------------------------------------------
    pub sun_elevation_deg: f32,
    pub sun_yaw_deg: f32,
    pub sun_color: [f32; 3],
    pub sun_illuminance: f32,
    pub shadows_enabled: bool,
    pub shadow_map_size: usize,
    pub cascade_count: usize,
    pub shadow_distance: f32,
    pub shadow_depth_bias: f32,
    pub shadow_normal_bias: f32,
    // ---- Ambient / fog ----------------------------------------------------
    pub ambient_brightness: f32,
    pub ambient_color: [f32; 3],
    pub fog_start: f32,
    pub fog_end: f32,
    pub fog_color: [f32; 3],
    pub fog_sun_tint: [f32; 3],
    pub fog_sun_exponent: f32,
    pub clear_color: [f32; 3],
    // ---- Post-processing --------------------------------------------------
    pub tonemapping: TonemapChoice,
    pub exposure_ev: f32,
    pub deband: bool,
    pub bloom_enabled: bool,
    pub bloom_intensity: f32,
    pub cas_enabled: bool,
    pub cas_strength: f32,
    // ---- Anti-aliasing / SSAO --------------------------------------------
    pub aa: AaChoice,
    /// Full-screen overlay-camera FXAA (filters world + viewmodel together).
    pub overlay_fxaa: bool,
    pub msaa_desired: MsaaChoice,
    pub ssao: SsaoChoice,
    // ---- Culling / LOD ----------------------------------------------------
    pub world_cull_distance: f32,
    pub forest_near_lod_distance: f32,
    pub forest_cull_distance: f32,
    pub lod_bias: f32,
    // ---- Materials / preview ---------------------------------------------
    pub baked_lighting_preview: bool,
    pub ibl_enabled: bool,
    pub ibl_intensity: f32,
}

impl Default for RuntimeRenderSettings {
    fn default() -> Self {
        Self::from_tuning()
    }
}

impl RuntimeRenderSettings {
    /// Pure tuning defaults. Scene-derived values (sun angles/color/intensity,
    /// ambient, fog, clear color, post components) are captured live by
    /// [`init_runtime_controls`] after `setup_scene` has spawned them.
    pub fn from_tuning() -> Self {
        let tuning = render_tuning();
        let startup_sun = Quat::from_rotation_x(std::f32::consts::FRAC_PI_4)
            * Quat::from_rotation_y(std::f32::consts::PI + std::f32::consts::FRAC_PI_6);
        let (sun_elevation_deg, sun_yaw_deg) = sun_angles_from_rotation(startup_sun);
        Self {
            sun_elevation_deg,
            sun_yaw_deg,
            sun_color: [0.93, 0.95, 1.0],
            sun_illuminance: 14000.0,
            shadows_enabled: tuning.shadows_enabled,
            shadow_map_size: tuning.shadow_map_size,
            cascade_count: tuning.cascade_count,
            shadow_distance: tuning.shadow_max_distance,
            shadow_depth_bias: DirectionalLight::DEFAULT_SHADOW_DEPTH_BIAS,
            shadow_normal_bias: DirectionalLight::DEFAULT_SHADOW_NORMAL_BIAS,
            ambient_brightness: 1800.0,
            ambient_color: [0.62, 0.70, 0.82],
            fog_start: 140.0,
            fog_end: 620.0,
            fog_color: [0.45, 0.52, 0.62],
            fog_sun_tint: [0.85, 0.78, 0.65],
            fog_sun_exponent: 24.0,
            clear_color: [0.42, 0.49, 0.58],
            tonemapping: TonemapChoice::TonyMcMapface,
            exposure_ev: Exposure::BLENDER.ev100,
            deband: true,
            bloom_enabled: true,
            bloom_intensity: 0.16,
            cas_enabled: true,
            cas_strength: 0.6,
            aa: AaChoice::from_tuning(tuning.aa_mode),
            overlay_fxaa: tuning.viewmodel_fxaa || tuning.aa_mode == AaMode::Fxaa,
            msaa_desired: MsaaChoice::from_msaa(tuning.msaa),
            ssao: SsaoChoice::from_option(tuning.ssao_quality),
            world_cull_distance: tuning.world_cull_distance,
            forest_near_lod_distance: tuning.forest_near_lod_distance,
            forest_cull_distance: tuning.forest_cull_distance,
            lod_bias: crate::optimization::DEFAULT_LOD_BIAS,
            baked_lighting_preview: false,
            ibl_enabled: false,
            ibl_intensity: 1.0,
        }
    }

    /// Effective MSAA after Bevy 0.13 constraints (SSAO and TAA require MSAA
    /// off). The user's `msaa_desired` choice is retained so disabling SSAO /
    /// TAA restores it.
    pub fn msaa_override_reason(&self) -> Option<&'static str> {
        if self.ssao != SsaoChoice::Off {
            Some("Bevy 0.13 SSAO requires MSAA off")
        } else if self.aa == AaChoice::Taa {
            Some("Bevy 0.13 TAA requires MSAA off")
        } else {
            None
        }
    }

    pub fn effective_msaa(&self) -> Msaa {
        if self.msaa_override_reason().is_some() {
            Msaa::Off
        } else {
            self.msaa_desired.to_msaa()
        }
    }

    /// FXAA on the overlay/final camera filters the combined world+viewmodel
    /// frame, not only the weapon.
    pub fn effective_overlay_fxaa(&self) -> bool {
        self.aa == AaChoice::Fxaa || (self.overlay_fxaa && self.aa != AaChoice::Taa)
    }

    /// Clamp every value into its authored range and repair coupled limits.
    pub fn sanitize(&mut self) {
        self.sun_elevation_deg = finite_clamp(self.sun_elevation_deg, 37.76, -10.0, 90.0);
        self.sun_yaw_deg = finite(self.sun_yaw_deg, 219.0).rem_euclid(360.0);
        self.sun_color = sanitize_rgb(self.sun_color, [0.93, 0.95, 1.0]);
        self.sun_illuminance = finite_clamp(self.sun_illuminance, 14000.0, 0.0, 50000.0);
        self.shadow_map_size = closest_shadow_map_size(self.shadow_map_size);
        self.cascade_count = self.cascade_count.clamp(1, 4);
        self.shadow_distance = finite_clamp(self.shadow_distance, 250.0, 20.0, 600.0);
        self.shadow_depth_bias = finite_clamp(self.shadow_depth_bias, 0.02, 0.0, 0.2);
        self.shadow_normal_bias = finite_clamp(self.shadow_normal_bias, 1.8, 0.0, 5.0);
        self.ambient_brightness = finite_clamp(self.ambient_brightness, 1800.0, 0.0, 20000.0);
        self.ambient_color = sanitize_rgb(self.ambient_color, [0.62, 0.70, 0.82]);
        self.fog_end = finite_clamp(self.fog_end, 620.0, 5.0, 2000.0);
        self.fog_start = finite_clamp(self.fog_start, 140.0, 0.0, 1900.0).min(self.fog_end - 1.0).max(0.0);
        self.fog_color = sanitize_rgb(self.fog_color, [0.45, 0.52, 0.62]);
        self.fog_sun_tint = sanitize_rgb(self.fog_sun_tint, [0.85, 0.78, 0.65]);
        self.fog_sun_exponent = finite_clamp(self.fog_sun_exponent, 24.0, 1.0, 64.0);
        self.clear_color = sanitize_rgb(self.clear_color, [0.42, 0.49, 0.58]);
        self.exposure_ev = finite_clamp(self.exposure_ev, Exposure::BLENDER.ev100, -5.0, 15.0);
        self.bloom_intensity = finite_clamp(self.bloom_intensity, 0.15, 0.0, 2.0);
        self.cas_strength = finite_clamp(self.cas_strength, 0.6, 0.0, 1.0);
        self.world_cull_distance = finite_clamp(self.world_cull_distance, 2000.0, 20.0, 2000.0);
        self.forest_cull_distance =
            finite_clamp(self.forest_cull_distance, 600.0, 20.0, 2000.0);
        self.forest_near_lod_distance =
            finite_clamp(self.forest_near_lod_distance, 400.0, 5.0, 2000.0)
                .min(self.forest_cull_distance);
        self.lod_bias = finite_clamp(self.lod_bias, crate::optimization::DEFAULT_LOD_BIAS, 0.25, 4.0);
        self.ibl_intensity = finite_clamp(self.ibl_intensity, 1.0, 0.0, 3.0);
        // TAA already resolves edges across frames; never stack the full-frame
        // overlay FXAA pass on top of it.
        if self.aa == AaChoice::Taa {
            self.overlay_fxaa = false;
        }
    }

    pub fn sanitized(mut self) -> Self {
        self.sanitize();
        self
    }

    pub fn to_json(&self) -> Result<String, String> {
        serde_json::to_string_pretty(self).map_err(|err| format!("serialize controls: {err}"))
    }

    pub fn from_json(text: &str) -> Result<Self, String> {
        // PowerShell 5.1 and many Windows editors prepend a UTF-8 BOM.
        let text = text.trim_start_matches('\u{feff}').trim_start();
        let parsed: Self =
            serde_json::from_str(text).map_err(|err| format!("parse controls JSON: {err}"))?;
        Ok(parsed.sanitized())
    }

    /// Short MSAA status label distinguishing the requested mode from the
    /// effective Bevy 0.13 mode (`Off` is forced when SSAO or TAA is active).
    pub fn msaa_summary(&self) -> String {
        match self.msaa_override_reason() {
            Some(reason) => format!(
                "off ({reason}; requested {})",
                self.msaa_desired.label()
            ),
            None => format!("{}x", self.effective_msaa().samples()),
        }
    }

}

/// Startup defaults captured from the live scene, used by Reset.
#[derive(Resource, Debug, Clone)]
pub struct RuntimeControlsDefaults(pub RuntimeRenderSettings);

impl Default for RuntimeControlsDefaults {
    fn default() -> Self {
        Self(RuntimeRenderSettings::from_tuning())
    }
}

/// Handcrafted cube-map handles used for runtime IBL. `sun_direction` tracks
/// the direction the diffuse/specular lobes were generated for so live sun
/// angle edits can rebuild the cubemaps.
#[derive(Resource, Debug, Clone)]
pub struct IblCubemaps {
    pub diffuse: Handle<Image>,
    pub specular: Handle<Image>,
    pub sun_direction: Vec3,
}

fn finite(value: f32, fallback: f32) -> f32 {
    if value.is_finite() {
        value
    } else {
        fallback
    }
}

fn finite_clamp(value: f32, fallback: f32, min: f32, max: f32) -> f32 {
    finite(value, fallback).clamp(min, max)
}

fn sanitize_rgb(rgb: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    [
        finite_clamp(rgb[0], fallback[0], 0.0, 1.0),
        finite_clamp(rgb[1], fallback[1], 0.0, 1.0),
        finite_clamp(rgb[2], fallback[2], 0.0, 1.0),
    ]
}

fn closest_shadow_map_size(size: usize) -> usize {
    SHADOW_MAP_SIZE_CHOICES
        .iter()
        .copied()
        .min_by_key(|choice| choice.abs_diff(size))
        .unwrap_or(2048)
}

pub fn color_from_rgb3(rgb: [f32; 3]) -> Color {
    Color::rgb(
        rgb[0].clamp(0.0, 1.0),
        rgb[1].clamp(0.0, 1.0),
        rgb[2].clamp(0.0, 1.0),
    )
}

pub fn rgb3_from_color(color: Color) -> [f32; 3] {
    let rgba = color.as_rgba_f32();
    [rgba[0], rgba[1], rgba[2]]
}

/// Build the directional light rotation from elevation/yaw. Bevy directional
/// lights shine along local `-Z`, so local `+Z` points toward the sun.
pub fn sun_rotation_from_angles(elevation_deg: f32, yaw_deg: f32) -> Quat {
    Quat::from_rotation_y(yaw_deg.to_radians())
        * Quat::from_rotation_x(-elevation_deg.to_radians())
}

/// Inverse of [`sun_rotation_from_angles`].
pub fn sun_angles_from_rotation(rotation: Quat) -> (f32, f32) {
    let dir = rotation * Vec3::Z;
    let elevation = dir.y.clamp(-1.0, 1.0).asin().to_degrees();
    let yaw = dir.x.atan2(dir.z).to_degrees().rem_euclid(360.0);
    (elevation, yaw)
}

// ---- Persistence -----------------------------------------------------------

pub fn persistence_path() -> PathBuf {
    match std::env::var("FPS_CONTROLS_FILE") {
        Ok(value) if !value.trim().is_empty() => PathBuf::from(value),
        _ => PathBuf::from("fps_controls.json"),
    }
}

/// Startup auto-load only happens when `FPS_CONTROLS_FILE` is explicitly set;
/// the local `fps_controls.json` is loaded on demand via the Load button / L.
pub fn startup_autoload_path() -> Option<PathBuf> {
    std::env::var("FPS_CONTROLS_FILE")
        .ok()
        .filter(|value| !value.trim().is_empty())
        .map(PathBuf::from)
}

pub fn save_settings_to(
    path: &Path,
    settings: &RuntimeRenderSettings,
) -> Result<(), String> {
    let json = settings.to_json()?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|err| format!("create {}: {err}", parent.display()))?;
        }
    }
    std::fs::write(path, json).map_err(|err| format!("write {}: {err}", path.display()))
}

pub fn load_settings_from(path: &Path) -> Result<RuntimeRenderSettings, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|err| format!("read {}: {err}", path.display()))?;
    RuntimeRenderSettings::from_json(&text)
}

// =============================================================================
// Control catalog / typed editing helpers
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ControlId {
    SunElevation,
    SunYaw,
    SunColor,
    SunColorR,
    SunColorG,
    SunColorB,
    SunIlluminance,
    ShadowsEnabled,
    ShadowMapSize,
    Cascades,
    ShadowDistance,
    ShadowDepthBias,
    ShadowNormalBias,
    AmbientBrightness,
    AmbientColor,
    AmbientColorR,
    AmbientColorG,
    AmbientColorB,
    FogStart,
    FogEnd,
    FogColor,
    FogColorR,
    FogColorG,
    FogColorB,
    FogSunTint,
    FogSunTintR,
    FogSunTintG,
    FogSunTintB,
    FogSunExponent,
    SkyColor,
    SkyColorR,
    SkyColorG,
    SkyColorB,
    Tonemapping,
    Exposure,
    Deband,
    BloomEnabled,
    BloomIntensity,
    CasEnabled,
    CasStrength,
    AaMode,
    OverlayFxaa,
    MsaaMode,
    SsaoMode,
    WorldCullDistance,
    ForestNearLod,
    ForestCullDistance,
    LodBias,
    BakedLightingPreview,
    IblEnabled,
    IblIntensity,
}

pub const CONTROL_CATALOG: &[ControlId] = &[
    ControlId::SunElevation,
    ControlId::SunYaw,
    ControlId::SunColor,
    ControlId::SunColorR,
    ControlId::SunColorG,
    ControlId::SunColorB,
    ControlId::SunIlluminance,
    ControlId::ShadowsEnabled,
    ControlId::ShadowMapSize,
    ControlId::Cascades,
    ControlId::ShadowDistance,
    ControlId::ShadowDepthBias,
    ControlId::ShadowNormalBias,
    ControlId::AmbientBrightness,
    ControlId::AmbientColor,
    ControlId::AmbientColorR,
    ControlId::AmbientColorG,
    ControlId::AmbientColorB,
    ControlId::FogStart,
    ControlId::FogEnd,
    ControlId::FogColor,
    ControlId::FogColorR,
    ControlId::FogColorG,
    ControlId::FogColorB,
    ControlId::FogSunTint,
    ControlId::FogSunTintR,
    ControlId::FogSunTintG,
    ControlId::FogSunTintB,
    ControlId::FogSunExponent,
    ControlId::SkyColor,
    ControlId::SkyColorR,
    ControlId::SkyColorG,
    ControlId::SkyColorB,
    ControlId::Tonemapping,
    ControlId::Exposure,
    ControlId::Deband,
    ControlId::BloomEnabled,
    ControlId::BloomIntensity,
    ControlId::CasEnabled,
    ControlId::CasStrength,
    ControlId::AaMode,
    ControlId::OverlayFxaa,
    ControlId::MsaaMode,
    ControlId::SsaoMode,
    ControlId::WorldCullDistance,
    ControlId::ForestNearLod,
    ControlId::ForestCullDistance,
    ControlId::LodBias,
    ControlId::BakedLightingPreview,
    ControlId::IblEnabled,
    ControlId::IblIntensity,
];

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ControlKind {
    Slider {
        min: f32,
        max: f32,
        step: f32,
        decimals: u8,
        integer: bool,
        unit: &'static str,
    },
    Toggle,
    Enum(&'static [&'static str]),
    ColorParent,
    ColorChannel { parent: ControlId, channel: usize },
}

const SUN_PALETTE: [[f32; 3]; 4] = [
    [0.93, 0.95, 1.0],
    [1.0, 0.96, 0.86],
    [1.0, 0.82, 0.62],
    [0.82, 0.90, 1.0],
];
const AMBIENT_PALETTE: [[f32; 3]; 5] = [
    [0.62, 0.70, 0.82],
    [0.46, 0.54, 0.66],
    [0.76, 0.72, 0.64],
    [0.34, 0.40, 0.50],
    [0.86, 0.90, 0.96],
];
const FOG_PALETTE: [[f32; 3]; 5] = [
    [0.45, 0.52, 0.62],
    [0.58, 0.62, 0.66],
    [0.35, 0.42, 0.52],
    [0.72, 0.64, 0.52],
    [0.28, 0.34, 0.40],
];
const FOG_SUN_PALETTE: [[f32; 3]; 4] = [
    [0.85, 0.78, 0.65],
    [1.0, 0.90, 0.72],
    [0.96, 0.64, 0.42],
    [0.68, 0.80, 1.0],
];
const SKY_PALETTE: [[f32; 3]; 5] = [
    [0.42, 0.49, 0.58],
    [0.24, 0.46, 0.78],
    [0.55, 0.62, 0.72],
    [0.16, 0.20, 0.28],
    [0.72, 0.56, 0.44],
];

impl ControlId {
    pub fn parent_color(self) -> Option<ControlId> {
        match self {
            Self::SunColorR | Self::SunColorG | Self::SunColorB => Some(Self::SunColor),
            Self::AmbientColorR | Self::AmbientColorG | Self::AmbientColorB => {
                Some(Self::AmbientColor)
            }
            Self::FogColorR | Self::FogColorG | Self::FogColorB => Some(Self::FogColor),
            Self::FogSunTintR | Self::FogSunTintG | Self::FogSunTintB => Some(Self::FogSunTint),
            Self::SkyColorR | Self::SkyColorG | Self::SkyColorB => Some(Self::SkyColor),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::SunElevation => "Sun Elevation",
            Self::SunYaw => "Sun Yaw",
            Self::SunColor => "Sun Color",
            Self::SunColorR => "R",
            Self::SunColorG => "G",
            Self::SunColorB => "B",
            Self::SunIlluminance => "Sun Illuminance",
            Self::ShadowsEnabled => "Shadows",
            Self::ShadowMapSize => "Shadow Map",
            Self::Cascades => "Shadow Cascades",
            Self::ShadowDistance => "Shadow Distance",
            Self::ShadowDepthBias => "Shadow Depth Bias",
            Self::ShadowNormalBias => "Shadow Normal Bias",
            Self::AmbientBrightness => "Ambient Brightness",
            Self::AmbientColor => "Ambient Color",
            Self::AmbientColorR => "R",
            Self::AmbientColorG => "G",
            Self::AmbientColorB => "B",
            Self::FogStart => "Fog Start",
            Self::FogEnd => "Fog End",
            Self::FogColor => "Fog Color",
            Self::FogColorR => "R",
            Self::FogColorG => "G",
            Self::FogColorB => "B",
            Self::FogSunTint => "Fog Sun Tint",
            Self::FogSunTintR => "R",
            Self::FogSunTintG => "G",
            Self::FogSunTintB => "B",
            Self::FogSunExponent => "Fog Sun Exponent",
            Self::SkyColor => "Clear / Sky Color",
            Self::SkyColorR => "R",
            Self::SkyColorG => "G",
            Self::SkyColorB => "B",
            Self::Tonemapping => "Tonemapping",
            Self::Exposure => "Exposure",
            Self::Deband => "Deband Dither",
            Self::BloomEnabled => "Bloom",
            Self::BloomIntensity => "Bloom Intensity",
            Self::CasEnabled => "CAS Sharpening",
            Self::CasStrength => "CAS Strength",
            Self::AaMode => "Anti-Aliasing",
            Self::OverlayFxaa => "Overlay FXAA (full frame)",
            Self::MsaaMode => "MSAA (requested)",
            Self::SsaoMode => "SSAO",
            Self::WorldCullDistance => "World Cull Distance",
            Self::ForestNearLod => "Forest Near LOD",
            Self::ForestCullDistance => "Forest Cull",
            Self::LodBias => "LOD Bias",
            Self::BakedLightingPreview => "Baked Lighting Preview",
            Self::IblEnabled => "Environment IBL",
            Self::IblIntensity => "IBL Intensity",
        }
    }

    pub fn tooltip(self) -> &'static str {
        match self {
            Self::SunElevation => "Sun elevation above the horizon in degrees. Rotates the directional light and updates cascaded shadows.",
            Self::SunYaw => "Sun compass yaw in degrees (0..360). Local +Z of the light points toward the sun.",
            Self::SunColor => "Color of the directional sun in sRGB. Click or Enter expands R/G/B sub-sliders; Left/Right cycles palettes.",
            Self::SunColorR | Self::SunColorG | Self::SunColorB => "Sun color channel (0..1). Click or drag the track.",
            Self::SunIlluminance => "Directional sun illuminance in lux. Default ~14,000 lx daylight.",
            Self::ShadowsEnabled => "Toggles shadow casting/sampling on the sun. Cascades and bias still apply when re-enabled.",
            Self::ShadowMapSize => "Directional shadow map resolution. Higher values sharpen cascade texels (GPU memory grows quadratically).",
            Self::Cascades => "Number of shadow cascades (1..4). More cascades reduce perspective aliasing over long distances.",
            Self::ShadowDistance => "Maximum shadow distance in meters (20..600). Rebuilds cascade bounds live.",
            Self::ShadowDepthBias => "Depth bias applied to shadow map lookups to reduce acne.",
            Self::ShadowNormalBias => "Normal bias scaled by shadow texel size to reduce peter-panning/acne.",
            Self::AmbientBrightness => "Global ambient fill brightness (sky bounce approximation).",
            Self::AmbientColor => "Ambient fill color in sRGB. Click or Enter expands R/G/B sub-sliders; Left/Right cycles palettes.",
            Self::AmbientColorR | Self::AmbientColorG | Self::AmbientColorB => "Ambient color channel (0..1).",
            Self::FogStart => "Linear fog start distance in meters. Kept below fog end.",
            Self::FogEnd => "Linear fog end distance in meters. Kept above fog start.",
            Self::FogColor => "Distance fog color in sRGB. Click or Enter expands R/G/B sub-sliders; Left/Right cycles palettes.",
            Self::FogColorR | Self::FogColorG | Self::FogColorB => "Fog color channel (0..1).",
            Self::FogSunTint => "Directional sun tint added to fog when looking toward the sun.",
            Self::FogSunTintR | Self::FogSunTintG | Self::FogSunTintB => "Fog sun tint channel (0..1).",
            Self::FogSunExponent => "Fog sun-glow concentration exponent; higher values tighten the glow around the sun.",
            Self::SkyColor => "Clear color behind the sky dome. Click or Enter expands R/G/B sub-sliders; Left/Right cycles palettes.",
            Self::SkyColorR | Self::SkyColorG | Self::SkyColorB => "Clear/sky color channel (0..1).",
            Self::Tonemapping => "HDR tonemapper owned by the overlay camera (world HDR is composited before tonemapping).",
            Self::Exposure => "Camera exposure in EV100 (Bevy Exposure component on the final overlay camera).",
            Self::Deband => "Deband dithering on the final overlay camera to hide sky gradient banding.",
            Self::BloomEnabled => "Presence-toggles BloomSettings on the overlay camera.",
            Self::BloomIntensity => "Bloom scatter intensity (BloomSettings::NATURAL baseline).",
            Self::CasEnabled => "Contrast Adaptive Sharpening on the overlay camera.",
            Self::CasStrength => "CAS sharpening strength (0..1).",
            Self::AaMode => "Anti-aliasing: FXAA runs full-frame on the overlay camera; TAA runs on the HDR world camera (requires MSAA off).",
            Self::OverlayFxaa => "Adds FXAA to the final overlay camera. It filters the full combined world+viewmodel frame, not layer-1 alone.",
            Self::MsaaMode => "Requested MSAA sample count. SSAO and TAA force effective MSAA off in Bevy 0.13; the request is kept for when they are disabled.",
            Self::SsaoMode => "Screen-space ambient occlusion on the world camera. Any active SSAO forces effective MSAA off.",
            Self::WorldCullDistance => "Distance culling radius for class-derived world geometry. Per-prop CullDistance overrides are untouched.",
            Self::ForestNearLod => "Distance at which merged forest chunks switch from near to far LOD.",
            Self::ForestCullDistance => "Distance at which merged forest chunks are culled.",
            Self::LodBias => "LOD distance divisor (distance / bias): >1 keeps higher-detail LODs alive farther, <1 switches to cheaper LODs sooner.",
            Self::BakedLightingPreview => "Swaps LOD0 submeshes to the cooked baked-irradiance vertex-color preview (tone-mapped x/(1+x) * vertex color). Other LODs unchanged.",
            Self::IblEnabled => "Attaches a handcrafted cube-map EnvironmentMapLight to both cameras for image-based lighting.",
            Self::IblIntensity => "Environment IBL intensity multiplier.",
        }
    }

    pub fn kind(self) -> ControlKind {
        let slider = |min, max, step, decimals, integer, unit| ControlKind::Slider {
            min,
            max,
            step,
            decimals,
            integer,
            unit,
        };
        match self {
            Self::SunElevation => slider(-10.0, 90.0, 1.0, 0, true, "°"),
            Self::SunYaw => slider(0.0, 360.0, 5.0, 0, true, "°"),
            Self::SunIlluminance => slider(0.0, 50000.0, 250.0, 0, true, " lx"),
            Self::ShadowsEnabled => ControlKind::Toggle,
            Self::ShadowMapSize => ControlKind::Enum(&["1024", "2048", "4096"]),
            Self::Cascades => slider(1.0, 4.0, 1.0, 0, true, ""),
            Self::ShadowDistance => slider(20.0, 600.0, 5.0, 0, false, " m"),
            Self::ShadowDepthBias => slider(0.0, 0.2, 0.005, 3, false, ""),
            Self::ShadowNormalBias => slider(0.0, 5.0, 0.1, 2, false, ""),
            Self::AmbientBrightness => slider(0.0, 20000.0, 100.0, 0, true, ""),
            Self::FogStart => slider(0.0, 1900.0, 5.0, 0, false, " m"),
            Self::FogEnd => slider(5.0, 2000.0, 10.0, 0, false, " m"),
            Self::FogSunExponent => slider(1.0, 64.0, 1.0, 1, false, ""),
            Self::Exposure => slider(-5.0, 15.0, 0.1, 1, false, " EV"),
            Self::BloomIntensity => slider(0.0, 2.0, 0.05, 2, false, ""),
            Self::CasStrength => slider(0.0, 1.0, 0.05, 2, false, ""),
            Self::WorldCullDistance => slider(20.0, 2000.0, 20.0, 0, false, " m"),
            Self::ForestNearLod => slider(5.0, 2000.0, 10.0, 0, false, " m"),
            Self::ForestCullDistance => slider(20.0, 2000.0, 10.0, 0, false, " m"),
            Self::LodBias => slider(0.25, 4.0, 0.05, 2, false, "x"),
            Self::IblIntensity => slider(0.0, 3.0, 0.05, 2, false, ""),
            Self::Deband
            | Self::BloomEnabled
            | Self::CasEnabled
            | Self::OverlayFxaa
            | Self::BakedLightingPreview
            | Self::IblEnabled => ControlKind::Toggle,
            Self::Tonemapping => ControlKind::Enum(TonemapChoice::labels()),
            Self::AaMode => ControlKind::Enum(AaChoice::labels()),
            Self::MsaaMode => ControlKind::Enum(MsaaChoice::labels()),
            Self::SsaoMode => ControlKind::Enum(SsaoChoice::labels()),
            Self::SunColor
            | Self::AmbientColor
            | Self::FogColor
            | Self::FogSunTint
            | Self::SkyColor => ControlKind::ColorParent,
            Self::SunColorR => ControlKind::ColorChannel { parent: Self::SunColor, channel: 0 },
            Self::SunColorG => ControlKind::ColorChannel { parent: Self::SunColor, channel: 1 },
            Self::SunColorB => ControlKind::ColorChannel { parent: Self::SunColor, channel: 2 },
            Self::AmbientColorR => {
                ControlKind::ColorChannel { parent: Self::AmbientColor, channel: 0 }
            }
            Self::AmbientColorG => {
                ControlKind::ColorChannel { parent: Self::AmbientColor, channel: 1 }
            }
            Self::AmbientColorB => {
                ControlKind::ColorChannel { parent: Self::AmbientColor, channel: 2 }
            }
            Self::FogColorR => ControlKind::ColorChannel { parent: Self::FogColor, channel: 0 },
            Self::FogColorG => ControlKind::ColorChannel { parent: Self::FogColor, channel: 1 },
            Self::FogColorB => ControlKind::ColorChannel { parent: Self::FogColor, channel: 2 },
            Self::FogSunTintR => ControlKind::ColorChannel { parent: Self::FogSunTint, channel: 0 },
            Self::FogSunTintG => ControlKind::ColorChannel { parent: Self::FogSunTint, channel: 1 },
            Self::FogSunTintB => ControlKind::ColorChannel { parent: Self::FogSunTint, channel: 2 },
            Self::SkyColorR => ControlKind::ColorChannel { parent: Self::SkyColor, channel: 0 },
            Self::SkyColorG => ControlKind::ColorChannel { parent: Self::SkyColor, channel: 1 },
            Self::SkyColorB => ControlKind::ColorChannel { parent: Self::SkyColor, channel: 2 },
        }
    }

    pub fn palette(self) -> Option<&'static [[f32; 3]]> {
        match self {
            Self::SunColor => Some(&SUN_PALETTE),
            Self::AmbientColor => Some(&AMBIENT_PALETTE),
            Self::FogColor => Some(&FOG_PALETTE),
            Self::FogSunTint => Some(&FOG_SUN_PALETTE),
            Self::SkyColor => Some(&SKY_PALETTE),
            _ => None,
        }
    }

    fn color_current(self, settings: &RuntimeRenderSettings) -> Option<[f32; 3]> {
        let parent = self.parent_color().unwrap_or(self);
        match parent {
            Self::SunColor => Some(settings.sun_color),
            Self::AmbientColor => Some(settings.ambient_color),
            Self::FogColor => Some(settings.fog_color),
            Self::FogSunTint => Some(settings.fog_sun_tint),
            Self::SkyColor => Some(settings.clear_color),
            _ => None,
        }
    }

    fn set_color_current(self, settings: &mut RuntimeRenderSettings, rgb: [f32; 3]) {
        let parent = self.parent_color().unwrap_or(self);
        match parent {
            Self::SunColor => settings.sun_color = rgb,
            Self::AmbientColor => settings.ambient_color = rgb,
            Self::FogColor => settings.fog_color = rgb,
            Self::FogSunTint => settings.fog_sun_tint = rgb,
            Self::SkyColor => settings.clear_color = rgb,
            _ => {}
        }
    }

    pub fn slider_value(self, settings: &RuntimeRenderSettings) -> Option<f32> {
        match self {
            Self::SunElevation => Some(settings.sun_elevation_deg),
            Self::SunYaw => Some(settings.sun_yaw_deg),
            Self::SunIlluminance => Some(settings.sun_illuminance),
            Self::Cascades => Some(settings.cascade_count as f32),
            Self::ShadowDistance => Some(settings.shadow_distance),
            Self::ShadowDepthBias => Some(settings.shadow_depth_bias),
            Self::ShadowNormalBias => Some(settings.shadow_normal_bias),
            Self::AmbientBrightness => Some(settings.ambient_brightness),
            Self::FogStart => Some(settings.fog_start),
            Self::FogEnd => Some(settings.fog_end),
            Self::FogSunExponent => Some(settings.fog_sun_exponent),
            Self::Exposure => Some(settings.exposure_ev),
            Self::BloomIntensity => Some(settings.bloom_intensity),
            Self::CasStrength => Some(settings.cas_strength),
            Self::WorldCullDistance => Some(settings.world_cull_distance),
            Self::ForestNearLod => Some(settings.forest_near_lod_distance),
            Self::ForestCullDistance => Some(settings.forest_cull_distance),
            Self::LodBias => Some(settings.lod_bias),
            Self::IblIntensity => Some(settings.ibl_intensity),
            Self::SunColorR | Self::SunColorG | Self::SunColorB
            | Self::AmbientColorR | Self::AmbientColorG | Self::AmbientColorB
            | Self::FogColorR | Self::FogColorG | Self::FogColorB
            | Self::FogSunTintR | Self::FogSunTintG | Self::FogSunTintB
            | Self::SkyColorR | Self::SkyColorG | Self::SkyColorB => {
                let color = self.color_current(settings)?;
                let channel = self.channel_index()?;
                Some(color[channel])
            }
            _ => None,
        }
    }

    fn channel_index(self) -> Option<usize> {
        match self.kind() {
            ControlKind::ColorChannel { channel, .. } => Some(channel),
            _ => None,
        }
    }

    pub fn slider_normalized(self, settings: &RuntimeRenderSettings) -> Option<f32> {
        let value = self.slider_value(settings)?;
        match self.kind() {
            ControlKind::Slider { min, max, .. } => {
                Some(((value - min) / (max - min).max(1e-5)).clamp(0.0, 1.0))
            }
            ControlKind::ColorChannel { .. } => Some(value.clamp(0.0, 1.0)),
            _ => None,
        }
    }

    pub fn set_slider_value(self, settings: &mut RuntimeRenderSettings, value: f32) {
        let value = if value.is_finite() { value } else { return };
        match self {
            Self::SunElevation => settings.sun_elevation_deg = value,
            Self::SunYaw => settings.sun_yaw_deg = value,
            Self::SunIlluminance => settings.sun_illuminance = value,
            Self::Cascades => settings.cascade_count = value.round() as usize,
            Self::ShadowDistance => settings.shadow_distance = value,
            Self::ShadowDepthBias => settings.shadow_depth_bias = value,
            Self::ShadowNormalBias => settings.shadow_normal_bias = value,
            Self::AmbientBrightness => settings.ambient_brightness = value,
            Self::FogStart => settings.fog_start = value,
            Self::FogEnd => settings.fog_end = value,
            Self::FogSunExponent => settings.fog_sun_exponent = value,
            Self::Exposure => settings.exposure_ev = value,
            Self::BloomIntensity => settings.bloom_intensity = value,
            Self::CasStrength => settings.cas_strength = value,
            Self::WorldCullDistance => settings.world_cull_distance = value,
            Self::ForestNearLod => settings.forest_near_lod_distance = value,
            Self::ForestCullDistance => settings.forest_cull_distance = value,
            Self::LodBias => settings.lod_bias = value,
            Self::IblIntensity => settings.ibl_intensity = value,
            _ => {
                if let (Some(channel), Some(mut color)) =
                    (self.channel_index(), self.color_current(settings))
                {
                    color[channel] = value;
                    self.set_color_current(settings, color);
                }
            }
        }
    }

    pub fn set_slider_normalized(self, settings: &mut RuntimeRenderSettings, t: f32) {
        let t = t.clamp(0.0, 1.0);
        let kind = self.kind();
        let value = match kind {
            ControlKind::Slider { min, max, integer, .. } => {
                let raw = min + t * (max - min);
                if integer {
                    raw.round()
                } else {
                    raw
                }
            }
            ControlKind::ColorChannel { .. } => t,
            _ => return,
        };
        self.set_slider_value(settings, value);
        settings.sanitize();
    }

    pub fn enum_index(self, settings: &RuntimeRenderSettings) -> Option<usize> {
        match self {
            Self::ShadowMapSize => Some(
                SHADOW_MAP_SIZE_CHOICES
                    .iter()
                    .position(|size| *size == settings.shadow_map_size)
                    .unwrap_or_else(|| {
                        SHADOW_MAP_SIZE_CHOICES
                            .iter()
                            .position(|size| *size == closest_shadow_map_size(settings.shadow_map_size))
                            .unwrap_or(1)
                    }),
            ),
            Self::Tonemapping => Some(settings.tonemapping.index()),
            Self::AaMode => Some(settings.aa.index()),
            Self::MsaaMode => Some(settings.msaa_desired.index()),
            Self::SsaoMode => Some(settings.ssao.index()),
            _ => None,
        }
    }

    pub fn set_enum_index(self, settings: &mut RuntimeRenderSettings, index: usize) {
        match self {
            Self::ShadowMapSize => {
                settings.shadow_map_size = SHADOW_MAP_SIZE_CHOICES[index % SHADOW_MAP_SIZE_CHOICES.len()];
            }
            Self::Tonemapping => settings.tonemapping = TonemapChoice::from_index(index),
            Self::AaMode => settings.aa = AaChoice::from_index(index),
            Self::MsaaMode => settings.msaa_desired = MsaaChoice::from_index(index),
            Self::SsaoMode => settings.ssao = SsaoChoice::from_index(index),
            _ => {}
        }
    }

    pub fn toggle_value(self, settings: &RuntimeRenderSettings) -> bool {
        match self {
            Self::ShadowsEnabled => settings.shadows_enabled,
            Self::Deband => settings.deband,
            Self::BloomEnabled => settings.bloom_enabled,
            Self::CasEnabled => settings.cas_enabled,
            Self::OverlayFxaa => settings.overlay_fxaa,
            Self::BakedLightingPreview => settings.baked_lighting_preview,
            Self::IblEnabled => settings.ibl_enabled,
            _ => false,
        }
    }

    pub fn toggle(self, settings: &mut RuntimeRenderSettings) {
        let next = !self.toggle_value(settings);
        self.set_toggle_value(settings, next);
    }

    pub fn set_toggle_value(self, settings: &mut RuntimeRenderSettings, value: bool) {
        match self {
            Self::ShadowsEnabled => settings.shadows_enabled = value,
            Self::Deband => settings.deband = value,
            Self::BloomEnabled => settings.bloom_enabled = value,
            Self::CasEnabled => settings.cas_enabled = value,
            Self::OverlayFxaa => settings.overlay_fxaa = value,
            Self::BakedLightingPreview => settings.baked_lighting_preview = value,
            Self::IblEnabled => settings.ibl_enabled = value,
            _ => {}
        }
    }

    /// Keyboard Left/Right adjustment for the selected row.
    pub fn adjust(self, settings: &mut RuntimeRenderSettings, delta: i32) {
        if delta == 0 {
            return;
        }
        match self.kind() {
            ControlKind::Slider { step, .. } => {
                if let Some(current) = self.slider_value(settings) {
                    self.set_slider_value(settings, current + step * delta as f32);
                    settings.sanitize();
                }
            }
            ControlKind::ColorChannel { .. } => {
                if let Some(current) = self.slider_value(settings) {
                    self.set_slider_value(settings, current + 0.02 * delta as f32);
                    settings.sanitize();
                }
            }
            ControlKind::Toggle => self.set_toggle_value(settings, delta > 0),
            ControlKind::Enum(_) => {
                if let Some(index) = self.enum_index(settings) {
                    let len = match self.kind() {
                        ControlKind::Enum(labels) => labels.len(),
                        _ => 1,
                    };
                    let next = (index as i32 + delta).rem_euclid(len as i32) as usize;
                    self.set_enum_index(settings, next);
                    settings.sanitize();
                }
            }
            ControlKind::ColorParent => {
                if let (Some(palette), Some(current)) = (self.palette(), self.color_current(settings))
                {
                    let next = cycle_palette(palette, current, delta);
                    self.set_color_current(settings, next);
                    settings.sanitize();
                }
            }
        }
    }

    pub fn value_text(self, settings: &RuntimeRenderSettings) -> Option<String> {
        if let Some(color) = self.color_current(settings) {
            if matches!(self.kind(), ControlKind::ColorParent) {
                return Some(format!(
                    "#{:02X}{:02X}{:02X}",
                    (color[0] * 255.0).round() as u8,
                    (color[1] * 255.0).round() as u8,
                    (color[2] * 255.0).round() as u8,
                ));
            }
        }
        match self.kind() {
            ControlKind::Slider { decimals, integer, unit, .. } => {
                let value = self.slider_value(settings)?;
                if integer {
                    Some(format!("{value:.0}{unit}"))
                } else {
                    Some(format!("{value:.width$}{unit}", width = decimals as usize))
                }
            }
            ControlKind::ColorChannel { .. } => {
                let value = self.slider_value(settings)?;
                Some(format!("{value:.2}"))
            }
            _ => None,
        }
    }

    pub fn button_text(self, settings: &RuntimeRenderSettings) -> Option<String> {
        match self.kind() {
            ControlKind::Toggle => Some(if self.toggle_value(settings) { "ON" } else { "OFF" }.to_string()),
            ControlKind::Enum(labels) => {
                let index = self.enum_index(settings)?;
                let base = labels.get(index).copied().unwrap_or("?");
                if self == Self::MsaaMode {
                    if let Some(_) = settings.msaa_override_reason() {
                        return Some(format!("{base} (forced off)"));
                    }
                }
                Some(base.to_string())
            }
            _ => None,
        }
    }

    pub fn tooltip_text(self, settings: &RuntimeRenderSettings) -> String {
        let mut text = self.tooltip().to_string();
        if self == Self::MsaaMode {
            if let Some(reason) = settings.msaa_override_reason() {
                text.push_str(&format!(
                    " | Effective: off ({reason}); requested {} is retained.",
                    settings.msaa_desired.label()
                ));
            } else {
                text.push_str(&format!(
                    " | Effective: {}.",
                    settings.effective_msaa().samples()
                ));
            }
        } else if self == Self::AaMode && settings.aa == AaChoice::Taa {
            if settings.msaa_desired != MsaaChoice::Off {
                text.push_str(" | TAA forces effective MSAA off while active.");
            }
        } else if self == Self::SsaoMode && settings.ssao != SsaoChoice::Off {
            if settings.msaa_desired != MsaaChoice::Off {
                text.push_str(" | SSAO forces effective MSAA off while active.");
            }
        }
        text
    }

    pub fn is_selectable(self, state: &RuntimeControlsState) -> bool {
        self.parent_color()
            .map(|parent| state.expanded_colors.contains(&parent))
            .unwrap_or(true)
    }
}

pub fn cycle_palette(palette: &[[f32; 3]], current: [f32; 3], delta: i32) -> [f32; 3] {
    if palette.is_empty() {
        return current;
    }
    let mut best_index = 0usize;
    let mut best_dist = f32::INFINITY;
    for (idx, entry) in palette.iter().enumerate() {
        let dist = (entry[0] - current[0]).powi(2)
            + (entry[1] - current[1]).powi(2)
            + (entry[2] - current[2]).powi(2);
        if dist < best_dist {
            best_dist = dist;
            best_index = idx;
        }
    }
    let next = (best_index as i32 + delta).rem_euclid(palette.len() as i32) as usize;
    palette[next]
}

/// Rows visible in the current expanded-color state, in catalog order.
pub fn visible_controls(state: &RuntimeControlsState) -> Vec<ControlId> {
    CONTROL_CATALOG
        .iter()
        .copied()
        .filter(|control| control.is_selectable(state))
        .collect()
}

// =============================================================================
// Persistent panel state (not serialised)
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SavedCursor {
    pub grab_mode: CursorGrabMode,
    pub visible: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DropdownState {
    pub control: ControlId,
    pub highlighted: usize,
}

#[derive(Resource, Debug, Clone)]
pub struct RuntimeControlsState {
    pub open: bool,
    pub pinned: bool,
    /// Blocks gameplay input for the frame the panel closes / is interacted
    /// with, preventing click-through and Esc double handling.
    pub gate_input: bool,
    pub cursor_saved: Option<SavedCursor>,
    pub selected: ControlId,
    pub hovered_row: Option<ControlId>,
    pub expanded_colors: Vec<ControlId>,
    pub dropdown: Option<DropdownState>,
    pub scroll: f32,
    pub status: String,
    pub drag_slider: Option<ControlId>,
    /// Blocks hover-reopen after an explicit close while the pointer is still
    /// over the OPTIONS tab. Cleared as soon as the pointer leaves the tab.
    pub suppress_hover_open: bool,
}

impl Default for RuntimeControlsState {
    fn default() -> Self {
        Self {
            open: false,
            pinned: false,
            gate_input: false,
            cursor_saved: None,
            selected: ControlId::SunElevation,
            hovered_row: None,
            expanded_colors: Vec::new(),
            dropdown: None,
            scroll: 0.0,
            status: "Hover OPTIONS or press F2 to open runtime controls.".to_string(),
            drag_slider: None,
            suppress_hover_open: false,
        }
    }
}

impl RuntimeControlsState {
    /// True while the controls UI owns the pointer/keyboard focus and gameplay
    /// input systems must not react (including click-to-relock and mode keys).
    pub fn captures_input(&self) -> bool {
        self.open || self.gate_input
    }

    pub fn expand_color(&mut self, parent: ControlId) {
        if !self.expanded_colors.contains(&parent) {
            self.expanded_colors.push(parent);
        }
    }

    pub fn collapse_color(&mut self, parent: ControlId) {
        self.expanded_colors.retain(|c| *c != parent);
        if self.selected.parent_color() == Some(parent) {
            self.selected = parent;
        }
    }

    pub fn toggle_color(&mut self, parent: ControlId) {
        if self.expanded_colors.contains(&parent) {
            self.collapse_color(parent);
        } else {
            self.expand_color(parent);
        }
    }
}

// =============================================================================
// UI markers and layout constants
// =============================================================================

const VIEWPORT_HEIGHT: f32 = 450.0;
const DROPDOWN_WIDTH: f32 = 164.0;
const DROPDOWN_OPTION_HEIGHT: f32 = 23.0;
const DROPDOWN_Z: i32 = 40;
const PANEL_Z: i32 = 20;
const TAB_Z: i32 = 30;
const TEXT_MUTED: Color = Color::rgb(0.65, 0.72, 0.82);
const TEXT_ACCENT: Color = Color::rgb(0.98, 0.72, 0.36);
const PANEL_BG: Color = Color::rgba(0.05, 0.07, 0.10, 0.96);
const PANEL_BORDER: Color = Color::rgba(0.42, 0.52, 0.66, 0.88);
const FIELD_BORDER: Color = Color::rgba(0.36, 0.44, 0.56, 0.80);
const TRACK_BG: Color = Color::rgb(0.08, 0.10, 0.14);
const OPTION_SELECTED_BG: Color = Color::rgb(0.30, 0.39, 0.52);
const OPTION_BG: Color = Color::rgb(0.09, 0.11, 0.15);

#[derive(Component)]
pub struct OptionsTab;

#[derive(Component)]
pub struct PanelRoot;

#[derive(Component)]
pub struct PanelScrollContent;

#[derive(Component, Clone, Copy)]
pub struct ControlRow(pub ControlId);

#[derive(Component, Clone, Copy)]
pub struct SliderTrack(pub ControlId);

#[derive(Component, Clone, Copy)]
pub struct SliderFill(pub ControlId);

#[derive(Component, Clone, Copy)]
pub struct RowValueText(pub ControlId);

#[derive(Component, Clone, Copy)]
pub struct ColorValueBox(pub ControlId);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PanelActionKind {
    Reset,
    Save,
    Load,
}

#[derive(Component, Clone, Copy)]
pub struct PanelActionButton(pub PanelActionKind);

#[derive(Component)]
pub struct DropdownContainer;

#[derive(Component, Clone, Copy)]
pub struct DropdownOptionButton(pub usize);

#[derive(Component, Clone, Copy)]
pub struct DropdownOptionText(pub usize);

#[derive(Component)]
pub struct TooltipText;

#[derive(Component)]
pub struct StatusText;

// =============================================================================
// Handcrafted IBL cubemaps
// =============================================================================

fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

fn smoothstep(edge0: f32, edge1: f32, value: f32) -> f32 {
    let t = ((value - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Converts an `f32` to IEEE 754 binary16 (round-to-nearest-even) for the
/// `Rgba16Float` IBL cubemaps.
fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x007f_ffff;
    if exp == 0xff {
        return if mantissa == 0 {
            sign | 0x7c00
        } else {
            sign | 0x7e00
        };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 0x1f {
        return sign | 0x7c00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let shift = (14 - new_exp) as u32;
        let mant = mantissa | 0x0080_0000;
        let mut half_mant = mant >> shift;
        let rem = mant & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        if rem > halfway || (rem == halfway && (half_mant & 1) == 1) {
            half_mant += 1;
        }
        if half_mant >= 0x0400 {
            return sign | 0x0400;
        }
        return sign | (half_mant as u16);
    }
    let mut half_exp = new_exp as u32;
    let mut half_mant = mantissa >> 13;
    let rem = mantissa & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (half_mant & 1) == 1) {
        half_mant += 1;
        if half_mant == 0x0400 {
            half_mant = 0;
            half_exp += 1;
            if half_exp >= 0x1f {
                return sign | 0x7c00;
            }
        }
    }
    sign | ((half_exp as u16) << 10) | (half_mant as u16)
}

/// Builds a deterministic 6-face HDR cubemap (faces ordered +X, -X, +Y, -Y,
/// +Z, -Z) as an `Rgba16Float` `Image` with a full box-filtered mip chain.
/// Bevy samples roughness-dependent mip levels of the environment map, so the
/// 6 mips let specular reflections blur with roughness instead of staying
/// mirror-sharp. The specular variant carries a tighter, brighter sun lobe;
/// neither requires external HDRI assets. Data is in wgpu `LayerMajor` order
/// (per face: mip 0..5), matching Bevy's `TextureDataOrder::default()`.
fn build_ibl_cubemap(specular: bool, sun_dir: Vec3) -> Image {
    const SIZE: u32 = 32;
    const MIPS: u32 = 6;
    const FACES: u32 = 6;
    let sun_dir = sun_dir.try_normalize().unwrap_or(Vec3::Y);
    let horizon = [0.55_f32, 0.50, 0.42];
    let zenith = [0.16_f32, 0.34, 0.70];
    let ground = [0.14_f32, 0.16, 0.11];
    let mut data = Vec::with_capacity((SIZE * SIZE * FACES * 8) as usize * 4 / 3);
    for face in 0..FACES {
        let mut level: Vec<[f32; 4]> = Vec::with_capacity((SIZE * SIZE) as usize);
        for y in 0..SIZE {
            for x in 0..SIZE {
                let u = (x as f32 + 0.5) / SIZE as f32 * 2.0 - 1.0;
                let v = (y as f32 + 0.5) / SIZE as f32 * 2.0 - 1.0;
                let dir = match face {
                    0 => Vec3::new(1.0, -v, -u),
                    1 => Vec3::new(-1.0, -v, u),
                    2 => Vec3::new(u, 1.0, v),
                    3 => Vec3::new(u, -1.0, -v),
                    4 => Vec3::new(u, -v, 1.0),
                    _ => Vec3::new(-u, -v, -1.0),
                }
                .normalize();
                let up = dir.y.clamp(-1.0, 1.0);
                let base = if up >= 0.0 {
                    lerp3(horizon, zenith, smoothstep(0.0, 0.75, up))
                } else {
                    lerp3(horizon, ground, smoothstep(0.0, 0.35, -up))
                };
                let align = dir.dot(sun_dir).clamp(0.0, 1.0);
                let rgb = if specular {
                    let spot = align.powf(180.0) * 9.0 + align.powf(24.0) * 0.8;
                    [
                        base[0] * 0.35 + spot,
                        base[1] * 0.35 + spot * 0.92,
                        base[2] * 0.35 + spot * 0.75,
                    ]
                } else {
                    let glow = align.powf(8.0) * 0.25 + align.powf(32.0) * 0.4;
                    [
                        base[0] + glow,
                        base[1] + glow * 0.9,
                        base[2] + glow * 0.7,
                    ]
                };
                level.push([rgb[0], rgb[1], rgb[2], 1.0]);
            }
        }
        let mut size = SIZE;
        for _mip in 0..MIPS {
            for px in &level {
                for channel in 0..4 {
                    data.extend_from_slice(&f32_to_f16(px[channel]).to_le_bytes());
                }
            }
            if size > 1 {
                let next_size = size / 2;
                let mut next = Vec::with_capacity((next_size * next_size) as usize);
                for y in 0..next_size {
                    for x in 0..next_size {
                        let idx = |xx: u32, yy: u32| (yy * size + xx) as usize;
                        let p00 = level[idx(x * 2, y * 2)];
                        let p10 = level[idx(x * 2 + 1, y * 2)];
                        let p01 = level[idx(x * 2, y * 2 + 1)];
                        let p11 = level[idx(x * 2 + 1, y * 2 + 1)];
                        next.push([
                            (p00[0] + p10[0] + p01[0] + p11[0]) * 0.25,
                            (p00[1] + p10[1] + p01[1] + p11[1]) * 0.25,
                            (p00[2] + p10[2] + p01[2] + p11[2]) * 0.25,
                            (p00[3] + p10[3] + p01[3] + p11[3]) * 0.25,
                        ]);
                    }
                }
                level = next;
                size = next_size;
            }
        }
    }
    let mut image = Image::default();
    image.data = data;
    image.texture_descriptor.size = Extent3d {
        width: SIZE,
        height: SIZE,
        depth_or_array_layers: FACES,
    };
    image.texture_descriptor.format = TextureFormat::Rgba16Float;
    image.texture_descriptor.mip_level_count = MIPS;
    image.texture_view_descriptor = Some(TextureViewDescriptor {
        dimension: Some(TextureViewDimension::Cube),
        ..default()
    });
    image.sampler = ImageSampler::linear();
    image.asset_usage = RenderAssetUsages::default();
    image
}

fn ui_text(text: impl Into<String>, size: f32, color: Color) -> TextBundle {
    TextBundle::from_section(
        text,
        TextStyle {
            font_size: size,
            color,
            ..default()
        },
    )
}

// =============================================================================
// Startup: capture scene defaults, IBL handles, UI, optional saved settings
// =============================================================================

/// Startup system placed after `setup_scene`. Captures the live scene/post
/// values as reset defaults, creates the IBL cubemaps, optionally auto-loads
/// `FPS_CONTROLS_FILE`, and spawns the tab/panel/dropdown UI. Render-only:
/// no simulation resource is read or written.
#[allow(clippy::too_many_arguments)]
pub fn init_runtime_controls(
    mut commands: Commands,
    sun_query: Query<
        (&DirectionalLight, &Transform, Option<&CascadeShadowConfig>),
        With<SunLight>,
    >,
    shadow_map: Res<DirectionalLightShadowMap>,
    ambient: Res<AmbientLight>,
    clear: Res<ClearColor>,
    fog_query: Query<&FogSettings, With<MainCamera>>,
    overlay_query: Query<
        (
            &Tonemapping,
            &DebandDither,
            &Exposure,
            &ContrastAdaptiveSharpeningSettings,
            Option<&Fxaa>,
            Option<&BloomSettings>,
            Option<&EnvironmentMapLight>,
        ),
        With<ViewmodelCamera>,
    >,
    mut images: ResMut<Assets<Image>>,
) {
    let mut defaults = RuntimeRenderSettings::from_tuning();
    defaults.shadow_map_size = shadow_map.size;

    if let Ok((light, transform, cascade)) = sun_query.get_single() {
        let (elevation, yaw) = sun_angles_from_rotation(transform.rotation);
        defaults.sun_elevation_deg = elevation;
        defaults.sun_yaw_deg = yaw;
        defaults.sun_color = rgb3_from_color(light.color);
        defaults.sun_illuminance = light.illuminance;
        defaults.shadows_enabled = light.shadows_enabled;
        defaults.shadow_depth_bias = light.shadow_depth_bias;
        defaults.shadow_normal_bias = light.shadow_normal_bias;
        if let Some(cascade) = cascade {
            if let Some(last) = cascade.bounds.last() {
                defaults.shadow_distance = *last;
            }
            if !cascade.bounds.is_empty() {
                defaults.cascade_count = cascade.bounds.len().clamp(1, 4);
            }
        }
    }
    defaults.ambient_brightness = ambient.brightness;
    defaults.ambient_color = rgb3_from_color(ambient.color);
    defaults.clear_color = rgb3_from_color(clear.0);
    if let Ok(fog) = fog_query.get_single() {
        defaults.fog_color = rgb3_from_color(fog.color);
        if let FogFalloff::Linear { start, end } = fog.falloff {
            defaults.fog_start = start;
            defaults.fog_end = end;
        }
        defaults.fog_sun_tint = rgb3_from_color(fog.directional_light_color);
        defaults.fog_sun_exponent = fog.directional_light_exponent;
    }
    if let Ok((tonemap, deband, exposure, cas, _fxaa, bloom, env)) =
        overlay_query.get_single()
    {
        defaults.tonemapping = TonemapChoice::from_bevy(tonemap);
        defaults.deband = matches!(deband, DebandDither::Enabled);
        defaults.exposure_ev = exposure.ev100;
        defaults.cas_enabled = cas.enabled;
        defaults.cas_strength = cas.sharpening_strength;
        defaults.bloom_enabled = bloom.is_some();
        if let Some(bloom) = bloom {
            defaults.bloom_intensity = bloom.intensity;
        }
        if let Some(env) = env {
            defaults.ibl_enabled = true;
            defaults.ibl_intensity = env.intensity;
        }
    }
    defaults.sanitize();

    let mut initial = defaults.clone();
    let mut state = RuntimeControlsState::default();
    if let Some(path) = startup_autoload_path() {
        match load_settings_from(&path) {
            Ok(loaded) => {
                initial = loaded;
                state.status = format!("Auto-loaded {}", path.display());
                println!("[CONTROLS] Auto-loaded saved settings from {}", path.display());
            }
            Err(err) => {
                let msg = format!("Auto-load failed ({err}); using scene defaults.");
                eprintln!("[CONTROLS] {msg}");
                state.status = msg;
            }
        }
    }

    let sun_direction =
        sun_rotation_from_angles(initial.sun_elevation_deg, initial.sun_yaw_deg) * Vec3::Z;
    let diffuse = images.add(build_ibl_cubemap(false, sun_direction));
    let specular = images.add(build_ibl_cubemap(true, sun_direction));

    println!(
        "[CONTROLS] Runtime render controls ready: {} adjustable rows, F2 / hover OPTIONS, save path {}.",
        CONTROL_CATALOG.len(),
        persistence_path().display()
    );
    println!("[CONTROLS] {}", TOOLTIP_HELP);

    commands.insert_resource(RuntimeControlsDefaults(defaults));
    commands.insert_resource(initial);
    commands.insert_resource(IblCubemaps {
        diffuse,
        specular,
        sun_direction,
    });
    spawn_runtime_controls_ui(&mut commands, &state);
    commands.insert_resource(state);
}

fn spawn_runtime_controls_ui(commands: &mut Commands, state: &RuntimeControlsState) {
    // Always-visible hover target / click button.
    let tab = commands
        .spawn((
            NodeBundle {
                style: Style {
                    position_type: PositionType::Absolute,
                    top: Val::Px(10.0),
                    right: Val::Px(12.0),
                    padding: UiRect::axes(Val::Px(10.0), Val::Px(5.0)),
                    align_items: AlignItems::Center,
                    justify_content: JustifyContent::Center,
                    border: UiRect::all(Val::Px(1.0)),
                    ..default()
                },
                background_color: Color::rgba(0.07, 0.09, 0.13, 0.92).into(),
                border_color: Color::rgba(0.60, 0.66, 0.76, 0.85).into(),
                z_index: ZIndex::Global(TAB_Z),
                ..default()
            },
            OptionsTab,
            RelativeCursorPosition::default(),
        ))
        .id();
    let tab_label = commands
        .spawn(ui_text(
            "OPTIONS [F2]",
            12.5,
            Color::rgb(0.94, 0.95, 0.97),
        ))
        .id();
    commands.entity(tab).push_children(&[tab_label]);

    let panel = commands
        .spawn((
            NodeBundle {
                style: Style {
                    position_type: PositionType::Absolute,
                    top: Val::Px(PANEL_TOP),
                    right: Val::Px(PANEL_RIGHT),
                    width: Val::Px(PANEL_WIDTH),
                    height: Val::Px(PANEL_HEIGHT),
                    flex_direction: FlexDirection::Column,
                    padding: UiRect::all(Val::Px(8.0)),
                    border: UiRect::all(Val::Px(1.0)),
                    display: Display::None,
                    ..default()
                },
                background_color: PANEL_BG.into(),
                border_color: PANEL_BORDER.into(),
                focus_policy: FocusPolicy::Block,
                z_index: ZIndex::Global(PANEL_Z),
                ..default()
            },
            PanelRoot,
            RelativeCursorPosition::default(),
        ))
        .id();

    // Header with title and action buttons.
    let header = commands
        .spawn(NodeBundle {
            style: Style {
                width: Val::Percent(100.0),
                height: Val::Px(26.0),
                flex_direction: FlexDirection::Row,
                align_items: AlignItems::Center,
                justify_content: JustifyContent::SpaceBetween,
                flex_shrink: 0.0,
                margin: UiRect::bottom(Val::Px(4.0)),
                ..default()
            },
            ..default()
        })
        .id();
    let title = commands
        .spawn(ui_text("RUNTIME RENDER CONTROLS", 12.0, TEXT_ACCENT))
        .id();
    let actions = commands
        .spawn(NodeBundle {
            style: Style {
                flex_direction: FlexDirection::Row,
                align_items: AlignItems::Center,
                ..default()
            },
            ..default()
        })
        .id();
    for (action, label) in [
        (PanelActionKind::Reset, "Reset"),
        (PanelActionKind::Save, "Save"),
        (PanelActionKind::Load, "Load"),
    ] {
        let button = commands
            .spawn((
                NodeBundle {
                    style: Style {
                        padding: UiRect::axes(Val::Px(6.0), Val::Px(2.0)),
                        margin: UiRect::left(Val::Px(4.0)),
                        align_items: AlignItems::Center,
                        justify_content: JustifyContent::Center,
                        border: UiRect::all(Val::Px(1.0)),
                        ..default()
                    },
                    background_color: BUTTON_BG.into(),
                    border_color: FIELD_BORDER.into(),
                    ..default()
                },
                PanelActionButton(action),
                RelativeCursorPosition::default(),
            ))
            .id();
        let text = commands
            .spawn(ui_text(label, 10.5, Color::WHITE))
            .id();
        commands.entity(button).push_children(&[text]);
        commands.entity(actions).push_children(&[button]);
    }
    commands
        .entity(header)
        .push_children(&[title, actions]);
    commands.entity(panel).push_children(&[header]);

    // Clipped scroll viewport + absolute-offset content column.
    let viewport = commands
        .spawn(NodeBundle {
            style: Style {
                width: Val::Percent(100.0),
                height: Val::Px(VIEWPORT_HEIGHT),
                overflow: Overflow::clip(),
                flex_shrink: 0.0,
                position_type: PositionType::Relative,
                margin: UiRect::bottom(Val::Px(4.0)),
                ..default()
            },
            background_color: Color::rgba(0.02, 0.03, 0.05, 0.55).into(),
            ..default()
        })
        .id();
    let content = commands
        .spawn((
            NodeBundle {
                style: Style {
                    position_type: PositionType::Absolute,
                    left: Val::Px(0.0),
                    top: Val::Px(0.0),
                    width: Val::Percent(100.0),
                    flex_direction: FlexDirection::Column,
                    ..default()
                },
                ..default()
            },
            PanelScrollContent,
        ))
        .id();
    for &control in CONTROL_CATALOG {
        spawn_control_row(commands, content, control);
    }
    commands.entity(viewport).push_children(&[content]);
    commands.entity(panel).push_children(&[viewport]);

    // Fixed tooltip strip.
    let tooltip_box = commands
        .spawn(NodeBundle {
            style: Style {
                width: Val::Percent(100.0),
                height: Val::Px(44.0),
                padding: UiRect::all(Val::Px(4.0)),
                margin: UiRect::bottom(Val::Px(4.0)),
                border: UiRect::all(Val::Px(1.0)),
                flex_shrink: 0.0,
                ..default()
            },
            background_color: Color::rgba(0.08, 0.11, 0.15, 0.95).into(),
            border_color: FIELD_BORDER.into(),
            ..default()
        })
        .id();
    let tooltip = commands
        .spawn((
            ui_text(
                ControlId::SunElevation.tooltip(),
                10.0,
                Color::rgb(0.85, 0.89, 0.94),
            )
            .with_style(Style {
                width: Val::Percent(100.0),
                ..default()
            }),
            TooltipText,
        ))
        .id();
    commands.entity(tooltip_box).push_children(&[tooltip]);
    commands.entity(panel).push_children(&[tooltip_box]);

    // Fixed status line.
    let status = commands
        .spawn((
            ui_text(state.status.clone(), 10.0, TEXT_ACCENT).with_style(Style {
                width: Val::Percent(100.0),
                height: Val::Px(18.0),
                flex_shrink: 0.0,
                margin: UiRect::bottom(Val::Px(2.0)),
                ..default()
            }),
            StatusText,
        ))
        .id();
    commands.entity(panel).push_children(&[status]);

    // Fixed keyboard help line.
    let help = commands
        .spawn(
            ui_text(TOOLTIP_HELP, 9.0, TEXT_MUTED).with_style(Style {
                width: Val::Percent(100.0),
                height: Val::Px(28.0),
                flex_shrink: 0.0,
                ..default()
            }),
        )
        .id();
    commands.entity(panel).push_children(&[help]);

    // Dropdown popup: root-level so the scroll viewport cannot clip it.
    let dropdown = commands
        .spawn((
            NodeBundle {
                style: Style {
                    position_type: PositionType::Absolute,
                    left: Val::Px(0.0),
                    top: Val::Px(0.0),
                    width: Val::Px(DROPDOWN_WIDTH),
                    flex_direction: FlexDirection::Column,
                    display: Display::None,
                    border: UiRect::all(Val::Px(1.0)),
                    ..default()
                },
                background_color: Color::rgba(0.06, 0.08, 0.11, 0.98).into(),
                border_color: PANEL_BORDER.into(),
                focus_policy: FocusPolicy::Block,
                z_index: ZIndex::Global(DROPDOWN_Z),
                ..default()
            },
            DropdownContainer,
            RelativeCursorPosition::default(),
        ))
        .id();
    for index in 0..MAX_DROPDOWN_OPTIONS {
        let option = commands
            .spawn((
                NodeBundle {
                    style: Style {
                        width: Val::Percent(100.0),
                        height: Val::Px(DROPDOWN_OPTION_HEIGHT),
                        padding: UiRect::horizontal(Val::Px(7.0)),
                        align_items: AlignItems::Center,
                        flex_shrink: 0.0,
                        display: Display::None,
                        ..default()
                    },
                    background_color: OPTION_BG.into(),
                    ..default()
                },
                DropdownOptionButton(index),
                RelativeCursorPosition::default(),
            ))
            .id();
        let text = commands
            .spawn((
                ui_text("", 10.5, Color::WHITE).with_no_wrap(),
                DropdownOptionText(index),
            ))
            .id();
        commands.entity(option).push_children(&[text]);
        commands.entity(dropdown).push_children(&[option]);
    }
}

fn spawn_control_row(commands: &mut Commands, content: Entity, control: ControlId) {
    let row = commands
        .spawn((
            NodeBundle {
                style: Style {
                    width: Val::Percent(100.0),
                    height: Val::Px(ROW_HEIGHT),
                    flex_direction: FlexDirection::Row,
                    align_items: AlignItems::Center,
                    padding: UiRect::horizontal(Val::Px(6.0)),
                    margin: UiRect::bottom(Val::Px(1.0)),
                    flex_shrink: 0.0,
                    display: Display::None,
                    ..default()
                },
                background_color: ROW_IDLE_BG.into(),
                ..default()
            },
            ControlRow(control),
            RelativeCursorPosition::default(),
        ))
        .id();
    let label_text = if control.parent_color().is_some() {
        format!("    {}", control.label())
    } else {
        control.label().to_string()
    };
    let label = commands
        .spawn(ui_text(label_text, 11.0, LABEL_COLOR).with_style(Style {
            width: Val::Px(146.0),
            flex_shrink: 0.0,
            ..default()
        }))
        .id();
    commands.entity(row).push_children(&[label]);

    match control.kind() {
        ControlKind::Slider { .. } | ControlKind::ColorChannel { .. } => {
            let track = commands
                .spawn((
                    NodeBundle {
                        style: Style {
                            width: Val::Px(146.0),
                            height: Val::Px(12.0),
                            margin: UiRect::horizontal(Val::Px(4.0)),
                            flex_shrink: 0.0,
                            align_items: AlignItems::Center,
                            border: UiRect::all(Val::Px(1.0)),
                            ..default()
                        },
                        background_color: TRACK_BG.into(),
                        border_color: FIELD_BORDER.into(),
                        ..default()
                    },
                    SliderTrack(control),
                    RelativeCursorPosition::default(),
                ))
                .id();
            let fill = commands
                .spawn((
                    NodeBundle {
                        style: Style {
                            width: Val::Percent(0.0),
                            height: Val::Percent(100.0),
                            ..default()
                        },
                        background_color: ACCENT.into(),
                        ..default()
                    },
                    SliderFill(control),
                ))
                .id();
            commands.entity(track).push_children(&[fill]);
            let value = commands
                .spawn((
                    ui_text("", 10.5, VALUE_COLOR)
                        .with_no_wrap()
                        .with_style(Style {
                            width: Val::Px(62.0),
                            flex_shrink: 0.0,
                            ..default()
                        }),
                    RowValueText(control),
                ))
                .id();
            commands.entity(row).push_children(&[track, value]);
        }
        ControlKind::Toggle | ControlKind::Enum(_) | ControlKind::ColorParent => {
            let value_box = commands
                .spawn(NodeBundle {
                    style: Style {
                        width: Val::Px(210.0),
                        height: Val::Px(19.0),
                        margin: UiRect::left(Val::Px(4.0)),
                        padding: UiRect::horizontal(Val::Px(6.0)),
                        align_items: AlignItems::Center,
                        flex_shrink: 0.0,
                        overflow: Overflow::clip(),
                        border: UiRect::all(Val::Px(1.0)),
                        ..default()
                    },
                    background_color: BUTTON_BG.into(),
                    border_color: FIELD_BORDER.into(),
                    ..default()
                })
                .id();
            if matches!(control.kind(), ControlKind::ColorParent) {
                commands.entity(value_box).insert(ColorValueBox(control));
            }
            let value = commands
                .spawn((
                    ui_text("", 10.5, VALUE_COLOR).with_no_wrap(),
                    RowValueText(control),
                ))
                .id();
            commands.entity(value_box).push_children(&[value]);
            commands.entity(row).push_children(&[value_box]);
        }
    }
    commands.entity(content).push_children(&[row]);
}

// =============================================================================
// Panel open/close helpers and action handlers
// =============================================================================

fn open_panel(window: &mut Window, state: &mut RuntimeControlsState, pinned: bool) {
    if state.cursor_saved.is_none() {
        state.cursor_saved = Some(SavedCursor {
            grab_mode: window.cursor.grab_mode,
            visible: window.cursor.visible,
        });
    }
    window.cursor.grab_mode = CursorGrabMode::None;
    window.cursor.visible = true;
    state.open = true;
    state.pinned = pinned;
    state.suppress_hover_open = false;
    state.gate_input = true;
}

fn close_panel(window: &mut Window, state: &mut RuntimeControlsState) {
    if let Some(saved) = state.cursor_saved.take() {
        window.cursor.grab_mode = saved.grab_mode;
        window.cursor.visible = saved.visible;
    }
    state.open = false;
    state.pinned = false;
    state.dropdown = None;
    state.drag_slider = None;
    state.gate_input = true;
}

fn apply_reset(
    settings: &mut RuntimeRenderSettings,
    defaults: &RuntimeControlsDefaults,
    state: &mut RuntimeControlsState,
) {
    *settings = defaults.0.clone();
    settings.sanitize();
    state.dropdown = None;
    state.drag_slider = None;
    state.status = "Reset to startup scene defaults.".to_string();
    println!("[CONTROLS] Reset to startup scene defaults.");
}

fn apply_save(settings: &RuntimeRenderSettings, state: &mut RuntimeControlsState) {
    let path = persistence_path();
    match save_settings_to(&path, settings) {
        Ok(()) => {
            state.status = format!("Saved {}", path.display());
            println!("[CONTROLS] Saved runtime render settings to {}", path.display());
        }
        Err(err) => {
            state.status = format!("Save failed: {err}");
            eprintln!("[CONTROLS] Save failed: {err}");
        }
    }
}

fn apply_load(settings: &mut RuntimeRenderSettings, state: &mut RuntimeControlsState) {
    let path = persistence_path();
    match load_settings_from(&path) {
        Ok(loaded) => {
            *settings = loaded;
            settings.sanitize();
            state.dropdown = None;
            state.drag_slider = None;
            state.status = format!("Loaded {}", path.display());
            println!("[CONTROLS] Loaded runtime render settings from {}", path.display());
        }
        Err(err) => {
            state.status = format!("Load failed: {err}");
            eprintln!("[CONTROLS] Load failed: {err}");
        }
    }
}

fn control_value_display(control: ControlId, settings: &RuntimeRenderSettings) -> String {
    control
        .value_text(settings)
        .or_else(|| control.button_text(settings))
        .unwrap_or_default()
}

fn max_panel_scroll(state: &RuntimeControlsState) -> f32 {
    let rows = visible_controls(state).len() as f32;
    (rows * (ROW_HEIGHT + 1.0) - VIEWPORT_HEIGHT).max(0.0)
}

fn clamp_panel_scroll(state: &mut RuntimeControlsState) {
    let max_scroll = max_panel_scroll(state);
    state.scroll = state.scroll.clamp(0.0, max_scroll);
}

fn scroll_selected_into_view(state: &mut RuntimeControlsState) {
    let visible = visible_controls(state);
    if let Some(index) = visible.iter().position(|control| *control == state.selected) {
        let top = index as f32 * (ROW_HEIGHT + 1.0);
        let bottom = top + ROW_HEIGHT;
        let max_scroll = ((visible.len() as f32 * (ROW_HEIGHT + 1.0)) - VIEWPORT_HEIGHT).max(0.0);
        if top < state.scroll {
            state.scroll = top.min(max_scroll);
        }
        if bottom > state.scroll + VIEWPORT_HEIGHT {
            state.scroll = (bottom - VIEWPORT_HEIGHT).min(max_scroll);
        }
        state.scroll = state.scroll.clamp(0.0, max_scroll);
    }
}

// =============================================================================
// Runtime systems
// =============================================================================

/// Reads keyboard/mouse input for the controls panel. Runs before gameplay
/// input systems so `state.captures_input()` gates them in the same frame.
#[allow(clippy::too_many_arguments)]
fn sys_runtime_controls_input(
    mut state_res: ResMut<RuntimeControlsState>,
    mut settings_res: ResMut<RuntimeRenderSettings>,
    defaults: Res<RuntimeControlsDefaults>,
    keyboard: Res<ButtonInput<KeyCode>>,
    mouse_buttons: Res<ButtonInput<MouseButton>>,
    mut wheel_events: EventReader<MouseWheel>,
    mut windows: Query<&mut Window, With<PrimaryWindow>>,
    tab_query: Query<&RelativeCursorPosition, With<OptionsTab>>,
    panel_query: Query<&RelativeCursorPosition, With<PanelRoot>>,
    dropdown_query: Query<&RelativeCursorPosition, With<DropdownContainer>>,
    rows_query: Query<(&ControlRow, &RelativeCursorPosition)>,
    tracks_query: Query<(&SliderTrack, &RelativeCursorPosition)>,
    actions_query: Query<(&PanelActionButton, &RelativeCursorPosition)>,
    option_query: Query<(&DropdownOptionButton, &RelativeCursorPosition)>,
) {
    let state = &mut *state_res;
    let settings = &mut *settings_res;

    // Consume wheel events every frame so stale events never scroll a newly
    // opened panel.
    let mut wheel_delta = 0.0;
    for event in wheel_events.read() {
        wheel_delta += event.y;
    }

    state.gate_input = false;
    let Ok(mut window) = windows.get_single_mut() else {
        return;
    };

    let tab_hovered = tab_query
        .get_single()
        .map(|relative| relative.mouse_over())
        .unwrap_or(false);
    let panel_hovered = state.open
        && panel_query
            .get_single()
            .map(|relative| relative.mouse_over())
            .unwrap_or(false);
    let dropdown_hovered = state.open
        && state.dropdown.is_some()
        && dropdown_query
            .get_single()
            .map(|relative| relative.mouse_over())
            .unwrap_or(false);
    let cursor_free =
        window.cursor.grab_mode == CursorGrabMode::None && window.cursor.visible;

    if !tab_hovered {
        state.suppress_hover_open = false;
    }

    // F2 toggles the panel from anywhere. Keyboard open always pins it.
    if keyboard.just_pressed(KeyCode::F2) {
        if state.open {
            close_panel(&mut window, state);
            if tab_hovered {
                state.suppress_hover_open = true;
            }
            state.status = "Closed (F2).".to_string();
            println!("[CONTROLS] Panel closed (F2).");
        } else {
            open_panel(&mut window, state, true);
            state.status = "Opened (F2, pinned).".to_string();
            println!("[CONTROLS] Panel opened (F2, pinned).");
        }
    }

    // Hover opens a transient panel only while the cursor is free/visible.
    if !state.open {
        if tab_hovered && cursor_free && !state.suppress_hover_open {
            open_panel(&mut window, state, false);
            state.status = "Hover open: click to pin, move away to close.".to_string();
        }
    } else if !state.pinned
        && !tab_hovered
        && !panel_hovered
        && !dropdown_hovered
        && state.drag_slider.is_none()
    {
        close_panel(&mut window, state);
        state.status = "Closed (pointer left).".to_string();
    }

    // Tab click pins a hover-opened panel or toggles a pinned panel closed.
    if mouse_buttons.just_pressed(MouseButton::Left) && tab_hovered {
        if state.open {
            if state.pinned {
                close_panel(&mut window, state);
                state.suppress_hover_open = true;
                state.status = "Closed.".to_string();
                println!("[CONTROLS] Panel closed via tab.");
            } else {
                state.pinned = true;
                state.gate_input = true;
                state.status = "Pinned open.".to_string();
            }
        } else {
            open_panel(&mut window, state, true);
            state.status = "Opened (pinned).".to_string();
            println!("[CONTROLS] Panel opened via tab.");
        }
    }

    // Escape closes the dropdown first, then the panel.
    if keyboard.just_pressed(KeyCode::Escape) && state.open {
        if state.dropdown.is_some() {
            state.dropdown = None;
            state.gate_input = true;
            state.status = "Dropdown closed (Esc).".to_string();
        } else {
            close_panel(&mut window, state);
            if tab_hovered {
                state.suppress_hover_open = true;
            }
            state.status = "Closed (Esc).".to_string();
            println!("[CONTROLS] Panel closed (Esc).");
        }
    }

    if !state.open {
        return;
    }

    // Wheel scrolling over the panel while open.
    if wheel_delta.abs() > 0.0 {
        let max_scroll = max_panel_scroll(state);
        state.scroll = (state.scroll - wheel_delta * 28.0).clamp(0.0, max_scroll);
        state.gate_input = true;
    }

    // Global action shortcuts.
    if keyboard.just_pressed(KeyCode::KeyR) {
        apply_reset(settings, &defaults, state);
        clamp_panel_scroll(state);
        state.gate_input = true;
    }
    if keyboard.just_pressed(KeyCode::KeyS) {
        apply_save(settings, state);
        state.gate_input = true;
    }
    if keyboard.just_pressed(KeyCode::KeyL) {
        apply_load(settings, state);
        clamp_panel_scroll(state);
        state.gate_input = true;
    }

    // Any click inside the panel pins it.
    if mouse_buttons.just_pressed(MouseButton::Left) && panel_hovered {
        state.pinned = true;
        state.gate_input = true;
    }

    // Dropdown mode: mouse hover/click and Up/Down/Left/Right/Enter.
    if let Some(mut dropdown) = state.dropdown {
        let labels = match dropdown.control.kind() {
            ControlKind::Enum(labels) => labels,
            _ => {
                state.dropdown = None;
                return;
            }
        };
        let count = labels.len().min(MAX_DROPDOWN_OPTIONS).max(1);
        let option_hovered = option_query
            .iter()
            .any(|(option, relative)| option.0 < count && relative.mouse_over());
        let clicked_outside =
            mouse_buttons.just_pressed(MouseButton::Left) && !dropdown_hovered && !option_hovered;

        if clicked_outside {
            // Dismiss on any click outside the popup, then fall through so the
            // click can still select a row, slider, or header action.
            state.dropdown = None;
            state.gate_input = true;
            state.status = "Dropdown closed.".to_string();
        } else {
            if keyboard.just_pressed(KeyCode::ArrowDown)
                || keyboard.just_pressed(KeyCode::ArrowRight)
            {
                dropdown.highlighted = (dropdown.highlighted + 1) % count;
                state.gate_input = true;
            }
            if keyboard.just_pressed(KeyCode::ArrowUp)
                || keyboard.just_pressed(KeyCode::ArrowLeft)
            {
                dropdown.highlighted = (dropdown.highlighted + count - 1) % count;
                state.gate_input = true;
            }

            let mut apply_index: Option<usize> = None;
            if keyboard.just_pressed(KeyCode::Enter) || keyboard.just_pressed(KeyCode::NumpadEnter) {
                apply_index = Some(dropdown.highlighted % count);
                state.gate_input = true;
            }

            for (option, relative) in &option_query {
                if option.0 < count && relative.mouse_over() {
                    if mouse_buttons.just_pressed(MouseButton::Left) {
                        dropdown.highlighted = option.0;
                        apply_index = Some(option.0);
                        state.gate_input = true;
                    } else {
                        dropdown.highlighted = option.0;
                    }
                }
            }

            if let Some(index) = apply_index {
                dropdown.control.set_enum_index(settings, index);
                settings.sanitize();
                let value = labels.get(index).copied().unwrap_or("?");
                state.status = format!("{} = {}", dropdown.control.label(), value);
                println!("[CONTROLS] {} = {}", dropdown.control.label(), value);
                state.dropdown = None;
                state.pinned = true;
            } else {
                state.dropdown = Some(dropdown);
            }
            return;
        }
    }

    // Row hover + mouse activation.
    let mut hovered_row: Option<ControlId> = None;
    let mut row_clicked: Option<ControlId> = None;
    for (row, relative) in &rows_query {
        if relative.mouse_over() {
            hovered_row = Some(row.0);
            if mouse_buttons.just_pressed(MouseButton::Left) {
                row_clicked = Some(row.0);
            }
        }
    }
    state.hovered_row = hovered_row;

    if let Some(control) = row_clicked {
        state.selected = control;
        state.pinned = true;
        state.gate_input = true;
        match control.kind() {
            ControlKind::ColorParent => {
                state.toggle_color(control);
                clamp_panel_scroll(state);
                scroll_selected_into_view(state);
                state.status = format!(
                    "{} channels {}.",
                    control.label(),
                    if state.expanded_colors.contains(&control) { "expanded" } else { "collapsed" }
                );
            }
            ControlKind::Toggle => {
                control.toggle(settings);
                state.status = format!(
                    "{} = {}",
                    control.label(),
                    if control.toggle_value(settings) { "ON" } else { "OFF" }
                );
                println!("[CONTROLS] {}", state.status);
            }
            ControlKind::Enum(_) => {
                let highlighted = control.enum_index(settings).unwrap_or(0);
                state.dropdown = Some(DropdownState {
                    control,
                    highlighted,
                });
                state.status = format!("{} options.", control.label());
            }
            ControlKind::Slider { .. } | ControlKind::ColorChannel { .. } => {
                state.status = format!(
                    "{} = {}",
                    control.label(),
                    control_value_display(control, settings)
                );
            }
        }
    }

    // Slider track click + drag.
    if mouse_buttons.just_pressed(MouseButton::Left) {
        for (track, relative) in &tracks_query {
            if relative.mouse_over() {
                if let Some(position) = relative.normalized {
                    state.drag_slider = Some(track.0);
                    state.selected = track.0;
                    state.pinned = true;
                    state.gate_input = true;
                    track
                        .0
                        .set_slider_normalized(settings, position.x.clamp(0.0, 1.0));
                }
            }
        }
    }
    if let Some(control) = state.drag_slider {
        if mouse_buttons.pressed(MouseButton::Left) {
            if let Some((_, relative)) =
                tracks_query.iter().find(|(track, _)| track.0 == control)
            {
                if let Some(position) = relative.normalized {
                    control.set_slider_normalized(settings, position.x.clamp(0.0, 1.0));
                    state.pinned = true;
                    state.gate_input = true;
                    if let Some(text) = control.value_text(settings) {
                        state.status = format!("{} = {}", control.label(), text);
                    }
                }
            }
        } else {
            state.drag_slider = None;
            if let Some(text) = control.value_text(settings) {
                let message = format!("{} = {}", control.label(), text);
                println!("[CONTROLS] {}", message);
                state.status = message;
            }
        }
    }

    // Header action buttons.
    if mouse_buttons.just_pressed(MouseButton::Left) {
        for (button, relative) in &actions_query {
            if relative.mouse_over() {
                match button.0 {
                    PanelActionKind::Reset => apply_reset(settings, &defaults, state),
                    PanelActionKind::Save => apply_save(settings, state),
                    PanelActionKind::Load => apply_load(settings, state),
                }
                state.pinned = true;
                state.gate_input = true;
                clamp_panel_scroll(state);
            }
        }
    }

    // Keyboard navigation over visible rows.
    let visible = visible_controls(state);
    if visible.is_empty() {
        return;
    }
    let current_index = visible
        .iter()
        .position(|control| *control == state.selected)
        .unwrap_or(0);

    if keyboard.just_pressed(KeyCode::ArrowDown) {
        state.selected = visible[(current_index + 1) % visible.len()];
        scroll_selected_into_view(state);
        state.gate_input = true;
    }
    if keyboard.just_pressed(KeyCode::ArrowUp) {
        state.selected = visible[(current_index + visible.len() - 1) % visible.len()];
        scroll_selected_into_view(state);
        state.gate_input = true;
    }
    if keyboard.just_pressed(KeyCode::ArrowLeft) || keyboard.just_pressed(KeyCode::ArrowRight) {
        let delta = if keyboard.just_pressed(KeyCode::ArrowLeft) { -1 } else { 1 };
        state.selected.adjust(settings, delta);
        settings.sanitize();
        state.gate_input = true;
        let message = format!(
            "{} = {}",
            state.selected.label(),
            control_value_display(state.selected, settings)
        );
        state.status = message;
    }
    if keyboard.just_pressed(KeyCode::Enter) || keyboard.just_pressed(KeyCode::NumpadEnter) {
        state.gate_input = true;
        match state.selected.kind() {
            ControlKind::ColorParent => {
                state.toggle_color(state.selected);
                clamp_panel_scroll(state);
                scroll_selected_into_view(state);
                state.status = format!(
                    "{} channels {}.",
                    state.selected.label(),
                    if state.expanded_colors.contains(&state.selected) { "expanded" } else { "collapsed" }
                );
            }
            ControlKind::Toggle => {
                state.selected.toggle(settings);
                state.status = format!(
                    "{} = {}",
                    state.selected.label(),
                    if state.selected.toggle_value(settings) { "ON" } else { "OFF" }
                );
            }
            ControlKind::Enum(_) => {
                let control = state.selected;
                let highlighted = control.enum_index(settings).unwrap_or(0);
                state.dropdown = Some(DropdownState {
                    control,
                    highlighted,
                });
                state.pinned = true;
                state.status = format!("{} options.", control.label());
            }
            ControlKind::Slider { .. } | ControlKind::ColorChannel { .. } => {
                state.status = format!(
                    "Use Left/Right to adjust {} (currently {}).",
                    state.selected.label(),
                    control_value_display(state.selected, settings)
                );
            }
        }
    }
}

/// Updates panel visibility, scroll offset, row visibility/selection/hover
/// colors, status line and tooltip strip.
fn sys_runtime_controls_ui_main(
    settings: Res<RuntimeRenderSettings>,
    state: Res<RuntimeControlsState>,
    mut panels: Query<
        &mut Style,
        (
            With<PanelRoot>,
            Without<PanelScrollContent>,
            Without<ControlRow>,
        ),
    >,
    mut contents: Query<
        &mut Style,
        (
            With<PanelScrollContent>,
            Without<PanelRoot>,
            Without<ControlRow>,
        ),
    >,
    mut rows: Query<
        (&ControlRow, &mut Style, &mut BackgroundColor),
        (Without<PanelRoot>, Without<PanelScrollContent>),
    >,
    mut status_text: Query<&mut Text, (With<StatusText>, Without<TooltipText>)>,
    mut tooltip_text: Query<&mut Text, (With<TooltipText>, Without<StatusText>)>,
) {
    if let Ok(mut style) = panels.get_single_mut() {
        let want = if state.open {
            Display::Flex
        } else {
            Display::None
        };
        if style.display != want {
            style.display = want;
        }
    }
    // While closed only the panel visibility matters; skip layout/text work
    // (and per-frame tooltip allocation) until the panel opens again.
    if !state.open {
        return;
    }

    if let Ok(mut style) = contents.get_single_mut() {
        style.top = Val::Px(-state.scroll);
    }

    let visible = visible_controls(&state);
    for (row, mut style, mut background) in &mut rows {
        let show = visible.contains(&row.0);
        style.display = if show { Display::Flex } else { Display::None };
        let color = if state.selected == row.0 {
            ROW_SELECTED_BG
        } else if state.hovered_row == Some(row.0) {
            ROW_HOVER_BG
        } else {
            ROW_IDLE_BG
        };
        if background.0 != color {
            background.0 = color;
        }
    }

    if let Ok(mut text) = status_text.get_single_mut() {
        if let Some(section) = text.sections.first_mut() {
            if section.value != state.status {
                section.value = state.status.clone();
            }
        }
    }

    let focus = state.hovered_row.unwrap_or(state.selected);
    let tooltip = focus.tooltip_text(&settings);
    if let Ok(mut text) = tooltip_text.get_single_mut() {
        if let Some(section) = text.sections.first_mut() {
            if section.value != tooltip {
                section.value = tooltip;
            }
        }
    }
}

/// Updates slider fill widths, row value labels and color swatch backgrounds.
fn sys_runtime_controls_ui_values(
    settings: Res<RuntimeRenderSettings>,
    state: Res<RuntimeControlsState>,
    mut fills: Query<(&SliderFill, &mut Style)>,
    mut value_texts: Query<(&RowValueText, &mut Text)>,
    mut color_boxes: Query<(&ColorValueBox, &mut BackgroundColor)>,
) {
    if !state.open {
        return;
    }
    for (fill, mut style) in &mut fills {
        let percent = fill.0.slider_normalized(&settings).unwrap_or(0.0) * 100.0;
        style.width = Val::Percent(percent);
    }
    for (row_text, mut text) in &mut value_texts {
        let value = row_text
            .0
            .value_text(&settings)
            .or_else(|| row_text.0.button_text(&settings))
            .unwrap_or_default();
        if let Some(section) = text.sections.first_mut() {
            if section.value != value {
                section.value = value;
            }
        }
    }
    for (color_box, mut background) in &mut color_boxes {
        if let Some(rgb) = color_box.0.color_current(&settings) {
            let color = color_from_rgb3(rgb);
            if background.0 != color {
                background.0 = color;
            }
        }
    }
}

/// Anchors the root-level dropdown popup to the selected row and fills its
/// option buttons.
fn sys_runtime_controls_ui_dropdown(
    state: Res<RuntimeControlsState>,
    windows: Query<&Window, With<PrimaryWindow>>,
    row_anchors: Query<(&ControlRow, &GlobalTransform, &Node)>,
    mut dropdown_style: Query<
        &mut Style,
        (With<DropdownContainer>, Without<DropdownOptionButton>),
    >,
    mut options: Query<
        (&DropdownOptionButton, &mut Style, &mut BackgroundColor),
        Without<DropdownContainer>,
    >,
    mut option_texts: Query<(&DropdownOptionText, &mut Text)>,
) {
    let Ok(mut dropdown_style) = dropdown_style.get_single_mut() else {
        return;
    };
    let Some(dropdown) = state.dropdown.filter(|_| state.open) else {
        dropdown_style.display = Display::None;
        return;
    };
    let labels = match dropdown.control.kind() {
        ControlKind::Enum(labels) => labels,
        _ => {
            dropdown_style.display = Display::None;
            return;
        }
    };
    let count = labels.len().min(MAX_DROPDOWN_OPTIONS);
    dropdown_style.display = Display::Flex;

    if let Some((_, global, node)) = row_anchors
        .iter()
        .find(|(row, _, _)| row.0 == dropdown.control)
    {
        let center = global.translation().truncate();
        let size = node.size();
        let height = count as f32 * DROPDOWN_OPTION_HEIGHT + 2.0;
        let mut left = center.x + size.x * 0.5 - DROPDOWN_WIDTH;
        let mut top = center.y + size.y * 0.5 + 2.0;
        if let Ok(window) = windows.get_single() {
            let max_left = (window.width() - DROPDOWN_WIDTH - 4.0).max(4.0);
            left = left.clamp(4.0, max_left);
            let max_top = (window.height() - height - 4.0).max(4.0);
            if top > max_top {
                top = (center.y - size.y * 0.5 - height - 2.0).max(4.0);
            }
            top = top.clamp(4.0, max_top);
        } else {
            left = left.max(4.0);
            top = top.max(4.0);
        }
        dropdown_style.left = Val::Px(left);
        dropdown_style.top = Val::Px(top);
    }

    for (option, mut style, mut background) in &mut options {
        let index = option.0;
        if index < count {
            style.display = Display::Flex;
            let color = if index == dropdown.highlighted {
                OPTION_SELECTED_BG
            } else {
                OPTION_BG
            };
            if background.0 != color {
                background.0 = color;
            }
        } else {
            style.display = Display::None;
        }
    }
    for (label, mut text) in &mut option_texts {
        let index = label.0;
        if index < count {
            if let Some(section) = text.sections.first_mut() {
                let value = labels[index].to_string();
                if section.value != value {
                    section.value = value;
                }
            }
        }
    }
}

fn is_structural_change(previous: &RuntimeRenderSettings, current: &RuntimeRenderSettings) -> bool {
    previous.aa != current.aa
        || previous.overlay_fxaa != current.overlay_fxaa
        || previous.msaa_desired != current.msaa_desired
        || previous.ssao != current.ssao
        || previous.tonemapping != current.tonemapping
        || previous.deband != current.deband
        || previous.bloom_enabled != current.bloom_enabled
        || previous.cas_enabled != current.cas_enabled
        || previous.shadows_enabled != current.shadows_enabled
        || previous.shadow_map_size != current.shadow_map_size
        || previous.cascade_count != current.cascade_count
        || previous.baked_lighting_preview != current.baked_lighting_preview
        || previous.ibl_enabled != current.ibl_enabled
}

/// Applies sun/ambient/fog/clear-color values to the live scene resources and
/// rebuilds the sky dome when sun angles/colors or sky tint change.
#[allow(clippy::too_many_arguments)]
fn sys_apply_sun_atmosphere(
    settings: Res<RuntimeRenderSettings>,
    mut last_applied: Local<Option<RuntimeRenderSettings>>,
    mut last_sky: Local<Option<(f32, f32, [f32; 3], [f32; 3])>>,
    mut sun: Query<
        (&mut DirectionalLight, &mut Transform, &mut CascadeShadowConfig),
        With<SunLight>,
    >,
    mut shadow_map: ResMut<DirectionalLightShadowMap>,
    mut ambient: ResMut<AmbientLight>,
    mut clear: ResMut<ClearColor>,
    mut fog: Query<&mut FogSettings, With<MainCamera>>,
    sky: Query<&Handle<Mesh>, With<SkyDome>>,
    mut meshes: ResMut<Assets<Mesh>>,
) {
    if last_applied.as_ref() == Some(&*settings) {
        return;
    }
    let structural = last_applied
        .as_ref()
        .map(|previous| is_structural_change(previous, &settings))
        .unwrap_or(true);
    let first_apply = last_applied.is_none();
    *last_applied = Some(settings.clone());

    if let Ok((mut light, mut transform, mut cascade)) = sun.get_single_mut() {
        light.color = color_from_rgb3(settings.sun_color);
        light.illuminance = settings.sun_illuminance;
        light.shadows_enabled = settings.shadows_enabled;
        light.shadow_depth_bias = settings.shadow_depth_bias;
        light.shadow_normal_bias = settings.shadow_normal_bias;
        transform.rotation =
            sun_rotation_from_angles(settings.sun_elevation_deg, settings.sun_yaw_deg);
        *cascade = build_cascade_shadow_config(
            settings.cascade_count,
            settings.shadow_distance,
            first_cascade_far_bound(settings.shadow_distance),
        );
    }
    if shadow_map.size != settings.shadow_map_size {
        shadow_map.size = settings.shadow_map_size;
    }
    ambient.brightness = settings.ambient_brightness;
    ambient.color = color_from_rgb3(settings.ambient_color);
    clear.0 = color_from_rgb3(settings.clear_color);
    if let Ok(mut fog_settings) = fog.get_single_mut() {
        fog_settings.color = color_from_rgb3(settings.fog_color);
        fog_settings.falloff = FogFalloff::Linear {
            start: settings.fog_start,
            end: settings.fog_end,
        };
        fog_settings.directional_light_color = Color::rgba(
            settings.fog_sun_tint[0],
            settings.fog_sun_tint[1],
            settings.fog_sun_tint[2],
            0.35,
        );
        fog_settings.directional_light_exponent = settings.fog_sun_exponent;
    }

    // The sky dome mesh bakes the sun halo into vertex colors, so rebuild it
    // whenever the sun or sky tint changes. `sky_tint` is normalised against
    // the startup ClearColor so default settings keep the original palette.
    let sky_key = (
        settings.sun_elevation_deg,
        settings.sun_yaw_deg,
        settings.sun_color,
        settings.clear_color,
    );
    if last_sky.as_ref() != Some(&sky_key) {
        *last_sky = Some(sky_key);
        if let Ok(handle) = sky.get_single() {
            let sun_direction = sun_rotation_from_angles(
                settings.sun_elevation_deg,
                settings.sun_yaw_deg,
            ) * Vec3::Z;
            let sky_tint = [
                (settings.clear_color[0] / 0.42).clamp(0.0, 2.5),
                (settings.clear_color[1] / 0.49).clamp(0.0, 2.5),
                (settings.clear_color[2] / 0.58).clamp(0.0, 2.5),
            ];
            if let Some(mesh) = meshes.get_mut(handle) {
                *mesh = sky_dome_mesh(sun_direction, sky_tint, settings.sun_color);
            }
        }
    }

    if first_apply || structural {
        println!(
            "[CONTROLS] Lighting/fog applied: sun elev {:.0} deg yaw {:.0} deg {:.0} lx shadows={} ({}px/{} casc/{:.0}m) | ambient {:.0} | fog {:.0}-{:.0}m",
            settings.sun_elevation_deg,
            settings.sun_yaw_deg,
            settings.sun_illuminance,
            settings.shadows_enabled,
            settings.shadow_map_size,
            settings.cascade_count,
            settings.shadow_distance,
            settings.ambient_brightness,
            settings.fog_start,
            settings.fog_end,
        );
    }
}

/// Applies tonemapping/exposure/deband/CAS/FXAA/Bloom/IBL and world-camera
/// SSAO/TAA prepasses, plus effective MSAA.
#[allow(clippy::too_many_arguments)]
fn sys_apply_post_aa_ibl(
    mut commands: Commands,
    settings: Res<RuntimeRenderSettings>,
    mut ibl: ResMut<IblCubemaps>,
    mut images: ResMut<Assets<Image>>,
    mut last_applied: Local<Option<RuntimeRenderSettings>>,
    mut msaa: ResMut<Msaa>,
    mut overlay: Query<
        (
            Entity,
            &mut Tonemapping,
            &mut DebandDither,
            &mut Exposure,
            &mut ContrastAdaptiveSharpeningSettings,
            Option<&mut Fxaa>,
            Option<&mut BloomSettings>,
            Option<&EnvironmentMapLight>,
        ),
        (With<ViewmodelCamera>, Without<MainCamera>),
    >,
    mut world: Query<
        (
            Entity,
            Option<&mut ScreenSpaceAmbientOcclusionSettings>,
            Option<&TemporalAntiAliasSettings>,
            Option<&TemporalJitter>,
            Option<&DepthPrepass>,
            Option<&NormalPrepass>,
            Option<&MotionVectorPrepass>,
            Option<&EnvironmentMapLight>,
        ),
        (With<MainCamera>, Without<ViewmodelCamera>),
    >,
) {
    if last_applied.as_ref() == Some(&*settings) {
        return;
    }
    let structural = last_applied
        .as_ref()
        .map(|previous| is_structural_change(previous, &settings))
        .unwrap_or(true);
    *last_applied = Some(settings.clone());

    let effective_msaa = settings.effective_msaa();
    if *msaa != effective_msaa {
        *msaa = effective_msaa;
    }

    // Keep procedural IBL sun lobes aligned with live sun-angle edits.
    let sun_direction =
        sun_rotation_from_angles(settings.sun_elevation_deg, settings.sun_yaw_deg) * Vec3::Z;
    if ibl.sun_direction.dot(sun_direction) < 0.9999 {
        let diffuse = build_ibl_cubemap(false, sun_direction);
        let specular = build_ibl_cubemap(true, sun_direction);
        let _ = images.insert(ibl.diffuse.id(), diffuse);
        let _ = images.insert(ibl.specular.id(), specular);
        ibl.sun_direction = sun_direction;
    }

    // ---- Overlay/final camera ---------------------------------------------
    if let Ok((
        entity,
        mut tonemapping,
        mut deband,
        mut exposure,
        mut cas,
        fxaa,
        bloom,
        env,
    )) = overlay.get_single_mut()
    {
        *tonemapping = settings.tonemapping.to_bevy();
        let next_deband = if settings.deband {
            DebandDither::Enabled
        } else {
            DebandDither::Disabled
        };
        if *deband != next_deband {
            *deband = next_deband;
        }
        exposure.ev100 = settings.exposure_ev;
        cas.enabled = settings.cas_enabled;
        cas.sharpening_strength = settings.cas_strength;

        if settings.effective_overlay_fxaa() {
            if let Some(mut fxaa) = fxaa {
                *fxaa = fxaa_high();
            } else {
                commands.entity(entity).insert(fxaa_high());
            }
        } else if fxaa.is_some() {
            commands.entity(entity).remove::<Fxaa>();
        }

        if settings.bloom_enabled {
            if let Some(mut bloom) = bloom {
                bloom.intensity = settings.bloom_intensity;
            } else {
                commands.entity(entity).insert(BloomSettings {
                    intensity: settings.bloom_intensity,
                    low_frequency_boost: 0.45,
                    prefilter_settings: BloomPrefilterSettings {
                        threshold: 1.05,
                        threshold_softness: 0.35,
                    },
                    ..BloomSettings::NATURAL
                });
            }
        } else if bloom.is_some() {
            commands.entity(entity).remove::<BloomSettings>();
        }

        if settings.ibl_enabled {
            if let Some(env) = env {
                let mut env = env.clone();
                env.diffuse_map = ibl.diffuse.clone();
                env.specular_map = ibl.specular.clone();
                env.intensity = settings.ibl_intensity;
                commands.entity(entity).insert(env);
            } else {
                commands.entity(entity).insert(EnvironmentMapLight {
                    diffuse_map: ibl.diffuse.clone(),
                    specular_map: ibl.specular.clone(),
                    intensity: settings.ibl_intensity,
                });
            }
        } else if env.is_some() {
            commands.entity(entity).remove::<EnvironmentMapLight>();
        }
    }

    // ---- World/HDR camera --------------------------------------------------
    if let Ok((
        entity,
        mut ssao_settings,
        taa_settings,
        taa_jitter,
        depth_prepass,
        normal_prepass,
        motion_vector_prepass,
        env,
    )) = world.get_single_mut()
    {
        let ssao_on = settings.ssao != SsaoChoice::Off;
        let taa_on = settings.aa == AaChoice::Taa;

        if ssao_on {
            let level = settings.ssao.to_option().unwrap_or(
                ScreenSpaceAmbientOcclusionQualityLevel::High,
            );
            if let Some(ssao) = ssao_settings.as_mut() {
                ssao.quality_level = level;
            } else {
                commands
                    .entity(entity)
                    .insert(ScreenSpaceAmbientOcclusionSettings { quality_level: level });
            }
        } else if ssao_settings.is_some() {
            commands
                .entity(entity)
                .remove::<ScreenSpaceAmbientOcclusionSettings>();
        }

        if taa_on {
            if taa_settings.is_none() {
                commands.entity(entity).insert(TemporalAntiAliasSettings::default());
            }
            if taa_jitter.is_none() {
                commands.entity(entity).insert(TemporalJitter::default());
            }
        } else {
            if taa_settings.is_some() {
                commands.entity(entity).remove::<TemporalAntiAliasSettings>();
            }
            if taa_jitter.is_some() {
                commands.entity(entity).remove::<TemporalJitter>();
            }
        }

        if ssao_on || taa_on {
            if depth_prepass.is_none() {
                commands.entity(entity).insert(DepthPrepass);
            }
        } else if depth_prepass.is_some() {
            commands.entity(entity).remove::<DepthPrepass>();
        }

        if ssao_on {
            if normal_prepass.is_none() {
                commands.entity(entity).insert(NormalPrepass);
            }
        } else if normal_prepass.is_some() {
            commands.entity(entity).remove::<NormalPrepass>();
        }

        if taa_on {
            if motion_vector_prepass.is_none() {
                commands.entity(entity).insert(MotionVectorPrepass);
            }
        } else if motion_vector_prepass.is_some() {
            commands.entity(entity).remove::<MotionVectorPrepass>();
        }

        if settings.ibl_enabled {
            if let Some(env) = env {
                let mut env = env.clone();
                env.diffuse_map = ibl.diffuse.clone();
                env.specular_map = ibl.specular.clone();
                env.intensity = settings.ibl_intensity;
                commands.entity(entity).insert(env);
            } else {
                commands.entity(entity).insert(EnvironmentMapLight {
                    diffuse_map: ibl.diffuse.clone(),
                    specular_map: ibl.specular.clone(),
                    intensity: settings.ibl_intensity,
                });
            }
        } else if env.is_some() {
            commands.entity(entity).remove::<EnvironmentMapLight>();
        }
    }

    if structural {
        println!(
            "[CONTROLS] Post/AA/IBL applied: tonemap {} EV {:+.1} deband={} CAS={} ({:.1}) bloom={} ({:.2}) | AA {} overlayFXAA={} MSAA {} SSAO {} | IBL={} ({:.2})",
            settings.tonemapping.label(),
            settings.exposure_ev,
            settings.deband,
            settings.cas_enabled,
            settings.cas_strength,
            settings.bloom_enabled,
            settings.bloom_intensity,
            settings.aa.label(),
            settings.effective_overlay_fxaa(),
            settings.msaa_summary(),
            settings.ssao.label(),
            settings.ibl_enabled,
            settings.ibl_intensity,
        );
    }
}

/// Applies distance culling, forest LOD thresholds, global LOD bias and the
/// baked-lighting preview toggle.
fn sys_apply_culling_preview(
    settings: Res<RuntimeRenderSettings>,
    mut last_applied: Local<Option<RuntimeRenderSettings>>,
    mut world_cull: Query<&mut CullDistance, With<WorldCull>>,
    mut forest_lod: Query<&mut ForestChunkLod>,
    mut lod_bias: ResMut<LodBias>,
    mut baked_preview: ResMut<BakedLightingPreview>,
) {
    if last_applied.as_ref() == Some(&*settings) {
        return;
    }
    let first_apply = last_applied.is_none();
    *last_applied = Some(settings.clone());

    for mut cull in &mut world_cull {
        if cull.0 != settings.world_cull_distance {
            cull.0 = settings.world_cull_distance;
        }
    }
    for mut lod in &mut forest_lod {
        if lod.near_distance != settings.forest_near_lod_distance {
            lod.near_distance = settings.forest_near_lod_distance;
        }
        if lod.cull_distance != settings.forest_cull_distance {
            lod.cull_distance = settings.forest_cull_distance;
        }
    }
    if lod_bias.0 != settings.lod_bias {
        lod_bias.0 = settings.lod_bias;
    }
    if baked_preview.0 != settings.baked_lighting_preview {
        baked_preview.0 = settings.baked_lighting_preview;
    }

    if first_apply {
        println!(
            "[CONTROLS] Culling/LOD/preview applied: world cull {:.0}m | forest near LOD {:.0}m cull {:.0}m | LOD bias {:.2}x | baked preview={}",
            settings.world_cull_distance,
            settings.forest_near_lod_distance,
            settings.forest_cull_distance,
            settings.lod_bias,
            settings.baked_lighting_preview,
        );
    }
}

// =============================================================================
// Plugin
// =============================================================================

/// Registers the runtime controls input/UI/apply systems. All apply systems
/// touch only render-layer components/resources; simulation is untouched.
pub struct RuntimeControlsPlugin;

impl Plugin for RuntimeControlsPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(
            Update,
            (
                sys_runtime_controls_input,
                sys_runtime_controls_ui_main,
                sys_runtime_controls_ui_values,
                sys_runtime_controls_ui_dropdown,
                sys_apply_sun_atmosphere,
                sys_apply_post_aa_ibl,
                sys_apply_culling_preview,
            )
                .chain()
                .before(crate::sys_mode_toggle),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_clamps_and_repairs_ranges() {
        let mut s = RuntimeRenderSettings::from_tuning();
        s.sun_elevation_deg = 400.0;
        s.sun_yaw_deg = -30.0;
        s.sun_color = [2.0, -1.0, 0.5];
        s.shadow_map_size = 1500;
        s.cascade_count = 99;
        s.shadow_distance = 5000.0;
        s.fog_end = 20.0;
        s.fog_start = 100.0;
        s.forest_near_lod_distance = 9999.0;
        s.forest_cull_distance = 50.0;
        s.lod_bias = f32::NAN;
        s.exposure_ev = 999.0;
        s.tonemapping = TonemapChoice::AgX;
        s.sanitize();

        assert_eq!(s.sun_elevation_deg, 90.0);
        assert!((s.sun_yaw_deg - 330.0).abs() < 1e-4);
        assert_eq!(s.sun_color, [1.0, 0.0, 0.5]);
        // 1500 is nearest to 1024 among the allowed shadow-map sizes.
        assert_eq!(s.shadow_map_size, 1024);
        assert_eq!(s.cascade_count, 4);
        assert_eq!(s.shadow_distance, 600.0);
        assert_eq!(s.fog_end, 20.0);
        assert!(s.fog_start <= s.fog_end - 1.0);
        assert_eq!(s.forest_cull_distance, 50.0);
        assert!(s.forest_near_lod_distance <= s.forest_cull_distance);
        assert_eq!(s.lod_bias, crate::optimization::DEFAULT_LOD_BIAS);
        assert_eq!(s.exposure_ev, 15.0);
        assert_eq!(s.tonemapping, TonemapChoice::AgX);
    }

    #[test]
    fn sun_angles_round_trip() {
        for (elev, yaw) in [(30.0, 45.0), (60.0, 180.0), (12.5, 300.0), (80.0, 0.0)] {
            let rot = sun_rotation_from_angles(elev, yaw);
            let (e, y) = sun_angles_from_rotation(rot);
            assert!((e - elev).abs() < 0.01, "elev {elev} -> {e}");
            let expected_yaw = yaw.rem_euclid(360.0);
            let diff = (y - expected_yaw).abs().min(360.0 - (y - expected_yaw).abs());
            assert!(diff < 0.01, "yaw {expected_yaw} -> {y}");
        }
    }

    #[test]
    fn enums_cycle_and_clamp() {
        assert_eq!(AaChoice::None.cycle(1), AaChoice::Fxaa);
        assert_eq!(AaChoice::Fxaa.cycle(1), AaChoice::Taa);
        assert_eq!(AaChoice::Taa.cycle(1), AaChoice::None);
        assert_eq!(AaChoice::None.cycle(-1), AaChoice::Taa);
        assert_eq!(SsaoChoice::Low.cycle(1), SsaoChoice::Medium);
        assert_eq!(SsaoChoice::High.cycle(1), SsaoChoice::Ultra);
        assert_eq!(TonemapChoice::TonyMcMapface.cycle(1), TonemapChoice::BlenderFilmic);
        assert_eq!(TonemapChoice::None.cycle(-1), TonemapChoice::BlenderFilmic);

        assert_eq!(MsaaChoice::Off.index(), 0);
        assert_eq!(MsaaChoice::from_index(99), MsaaChoice::Sample8);
        assert_eq!(MsaaChoice::Sample2.cycle(-1), MsaaChoice::Off);

        assert_eq!(TonemapChoice::from_bevy(&Tonemapping::TonyMcMapface), TonemapChoice::TonyMcMapface);
        assert_eq!(TonemapChoice::from_bevy(&Tonemapping::None), TonemapChoice::None);

        assert_eq!(SsaoChoice::from_option(None), SsaoChoice::Off);
        assert_eq!(
            SsaoChoice::from_option(Some(ScreenSpaceAmbientOcclusionQualityLevel::High)),
            SsaoChoice::High
        );
        assert!(matches!(
            SsaoChoice::Medium.to_option(),
            Some(ScreenSpaceAmbientOcclusionQualityLevel::Medium)
        ));
    }

    #[test]
    fn msaa_override_and_overlay_fxaa_rules() {
        let mut s = RuntimeRenderSettings::from_tuning();
        s.msaa_desired = MsaaChoice::Sample4;
        s.aa = AaChoice::None;
        s.overlay_fxaa = false;
        s.ssao = SsaoChoice::Off;
        assert_eq!(s.effective_msaa(), Msaa::Sample4);
        assert!(s.msaa_override_reason().is_none());
        assert!(!s.effective_overlay_fxaa());

        s.ssao = SsaoChoice::Low;
        assert_eq!(s.effective_msaa(), Msaa::Off);
        assert!(s.msaa_override_reason().unwrap().contains("SSAO"));

        s.ssao = SsaoChoice::Off;
        s.aa = AaChoice::Taa;
        assert_eq!(s.effective_msaa(), Msaa::Off);
        assert!(s.msaa_override_reason().unwrap().contains("TAA"));

        // Requested value survives for when the override is lifted.
        assert_eq!(s.msaa_desired, MsaaChoice::Sample4);
        s.aa = AaChoice::Fxaa;
        assert_eq!(s.effective_msaa(), Msaa::Sample4);
        assert!(s.effective_overlay_fxaa());
        assert_eq!(AaChoice::from_index(s.aa.index()), AaChoice::Fxaa);
    }

    #[test]
    fn json_round_trip_sanitizes() {
        let mut s = RuntimeRenderSettings::from_tuning();
        s.sun_elevation_deg = 41.5;
        s.sun_yaw_deg = 220.0;
        s.sun_illuminance = 12345.0;
        s.fog_start = 30.0;
        s.fog_end = 140.0;
        s.aa = AaChoice::Taa;
        s.ssao = SsaoChoice::Medium;
        s.msaa_desired = MsaaChoice::Sample2;
        s.baked_lighting_preview = true;
        s.ibl_enabled = true;
        s.ibl_intensity = 1.75;
        s.lod_bias = 2.5;
        s.sanitize();
        let json = s.to_json().unwrap();
        let back = RuntimeRenderSettings::from_json(&json).unwrap();
        assert_eq!(back, s);
        assert_eq!(back.effective_msaa(), Msaa::Off);
        // BOM-prefixed JSON (e.g. from Windows PowerShell) parses cleanly.
        let bom = format!("\u{feff}{json}");
        assert_eq!(RuntimeRenderSettings::from_json(&bom).unwrap(), s);

        let mut raw: serde_json::Value = serde_json::from_str(&json).unwrap();
        raw["sun_illuminance"] = serde_json::json!(999999.0);
        raw["shadow_map_size"] = serde_json::json!(1500);
        let repaired = RuntimeRenderSettings::from_json(&raw.to_string()).unwrap();
        assert_eq!(repaired.sun_illuminance, 50000.0);
        assert_eq!(repaired.shadow_map_size, 1024);

        // Missing fields fall back to defaults (serde default).
        let partial = RuntimeRenderSettings::from_json(r#"{"aa":"taa"}"#).unwrap();
        assert_eq!(partial.aa, AaChoice::Taa);
        assert!(RuntimeRenderSettings::from_json("not json").is_err());
    }

    #[test]
    fn persistence_round_trip_file() {
        let dir = std::env::temp_dir().join(format!("fps_controls_test_{}", std::process::id()));
        let path = dir.join("controls.json");
        let mut s = RuntimeRenderSettings::from_tuning();
        s.sun_elevation_deg = 55.0;
        s.ibl_enabled = true;
        save_settings_to(&path, &s).unwrap();
        let loaded = load_settings_from(&path).unwrap();
        assert_eq!(loaded, s);
        let _ = std::fs::remove_dir_all(&dir);
        assert!(load_settings_from(&dir.join("missing.json")).is_err());
    }

    #[test]
    fn catalog_is_unique_and_color_children_follow_parents() {
        let mut seen = std::collections::HashSet::new();
        for control in CONTROL_CATALOG {
            assert!(seen.insert(*control), "duplicate control {:?}", control);
        }
        assert_eq!(CONTROL_CATALOG.len(), 51);

        let mut state = RuntimeControlsState::default();
        let base = visible_controls(&state);
        assert!(!base.contains(&ControlId::SunColorR));
        assert!(!base.contains(&ControlId::SkyColorG));

        state.expand_color(ControlId::SunColor);
        let expanded = visible_controls(&state);
        let sun_idx = expanded.iter().position(|c| *c == ControlId::SunColor).unwrap();
        assert_eq!(expanded[sun_idx + 1], ControlId::SunColorR);
        assert_eq!(expanded[sun_idx + 2], ControlId::SunColorG);
        assert_eq!(expanded[sun_idx + 3], ControlId::SunColorB);
        assert!(expanded.contains(&ControlId::SkyColor));
        assert!(!expanded.contains(&ControlId::SkyColorR));

        state.expand_color(ControlId::SkyColor);
        state.collapse_color(ControlId::SkyColor);
        let after_collapse = visible_controls(&state);
        assert!(!after_collapse.contains(&ControlId::SkyColorR));
        assert!(after_collapse.contains(&ControlId::SunColorR));

        // Color channel sub-rows map back to their parent.
        assert_eq!(ControlId::SkyColorB.parent_color(), Some(ControlId::SkyColor));
        assert_eq!(ControlId::FogSunTintG.parent_color(), Some(ControlId::FogSunTint));
        assert_eq!(ControlId::SunElevation.parent_color(), None);
    }

    #[test]
    fn slider_mapping_clamps_and_round_trips() {
        let mut s = RuntimeRenderSettings::from_tuning();
        let control = ControlId::SunElevation;
        s.sun_elevation_deg = -50.0;
        assert_eq!(control.slider_normalized(&s), Some(0.0));
        control.set_slider_normalized(&mut s, 0.5);
        let value = control.slider_value(&s).unwrap();
        assert!((value - 40.0).abs() < 2.0, "value {value}");
        control.set_slider_normalized(&mut s, 5.0);
        assert_eq!(s.sun_elevation_deg, 90.0);
        control.set_slider_normalized(&mut s, -5.0);
        assert_eq!(s.sun_elevation_deg, -10.0);

        // Shadow map size is a closed enum, not a free slider.
        let map = ControlId::ShadowMapSize;
        assert_eq!(map.slider_normalized(&s), None);
        map.set_enum_index(&mut s, 2);
        s.sanitize();
        assert_eq!(s.shadow_map_size, 4096);
        map.adjust(&mut s, 1);
        assert_eq!(s.shadow_map_size, 1024);

        // Coupled fog bounds clamp start below end.
        let fog_start = ControlId::FogStart;
        s.fog_end = 50.0;
        fog_start.set_slider_normalized(&mut s, 1.0);
        s.sanitize();
        assert!(s.fog_start <= s.fog_end - 1.0);
    }

    #[test]
    fn color_channels_and_palettes_edit_correct_channels() {
        let mut s = RuntimeRenderSettings::from_tuning();
        s.sun_color = [0.25, 0.5, 0.75];
        ControlId::SunColorR.set_slider_normalized(&mut s, 1.0);
        ControlId::SunColorB.set_slider_normalized(&mut s, 0.0);
        assert_eq!(s.sun_color, [1.0, 0.5, 0.0]);
        s.sanitize();
        assert_eq!(s.sun_color, [1.0, 0.5, 0.0]);

        s.sun_color = [0.93, 0.95, 1.0];
        let next = cycle_palette(&SUN_PALETTE, s.sun_color, 1);
        assert_eq!(next, SUN_PALETTE[1]);
        let back = cycle_palette(&SUN_PALETTE, next, -1);
        assert_eq!(back, SUN_PALETTE[0]);
        assert_eq!(ControlId::SunColor.palette().unwrap().len(), 4);
        assert!(ControlId::SunElevation.palette().is_none());

        ControlId::SunColor.adjust(&mut s, 1);
        assert_eq!(s.sun_color, SUN_PALETTE[1]);
    }

    #[test]
    fn toggles_enums_and_adjust_work() {
        let mut s = RuntimeRenderSettings::from_tuning();
        s.shadows_enabled = true;
        ControlId::ShadowsEnabled.toggle(&mut s);
        assert!(!s.shadows_enabled);
        assert!(!ControlId::ShadowsEnabled.toggle_value(&s));
        ControlId::ShadowsEnabled.set_toggle_value(&mut s, true);
        assert!(s.shadows_enabled);

        ControlId::AaMode.set_enum_index(&mut s, AaChoice::Taa.index());
        assert_eq!(s.aa, AaChoice::Taa);
        assert_eq!(ControlId::AaMode.enum_index(&s), Some(AaChoice::Taa.index()));
        ControlId::AaMode.adjust(&mut s, 1);
        assert_eq!(s.aa, AaChoice::None);

        ControlId::SunElevation.set_slider_normalized(&mut s, 0.5);
        let before = s.sun_elevation_deg;
        ControlId::SunElevation.adjust(&mut s, 1);
        assert!(s.sun_elevation_deg > before);

        assert!(ControlId::SunElevation.value_text(&s).is_some());
        assert!(ControlId::AaMode.button_text(&s).is_some());
        assert!(ControlId::AaMode.tooltip_text(&s).contains("Anti-aliasing"));

        // Toggle rows are selectable; color sub-rows are only selectable when expanded.
        let mut state = RuntimeControlsState::default();
        assert!(ControlId::ShadowsEnabled.is_selectable(&state));
        assert!(!ControlId::SunColorR.is_selectable(&state));
        state.expand_color(ControlId::SunColor);
        assert!(ControlId::SunColorR.is_selectable(&state));
    }

    #[test]
    fn cubemap_images_have_six_faces_and_rgba16f_mips() {
        let sun = Vec3::new(0.45, 0.55, 0.70).normalize();
        for specular in [false, true] {
            let image = build_ibl_cubemap(specular, sun);
            assert_eq!(image.texture_descriptor.size.width, 32);
            assert_eq!(image.texture_descriptor.size.height, 32);
            assert_eq!(image.texture_descriptor.size.depth_or_array_layers, 6);
            assert_eq!(image.texture_descriptor.mip_level_count, 6);
            assert_eq!(image.texture_descriptor.format, TextureFormat::Rgba16Float);
            assert_eq!(
                image.texture_view_descriptor.as_ref().unwrap().dimension,
                Some(TextureViewDimension::Cube)
            );
            let pixels_per_face: u32 = (0..6).map(|m| (32u32 >> m) * (32u32 >> m)).sum();
            // 4 half-float channels = 8 bytes per pixel, 6 cube faces.
            assert_eq!(image.data.len() as u32, pixels_per_face * 6 * 8);
        }
        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(f32_to_f16(1.0), 0x3c00);
        assert_eq!(f32_to_f16(-2.0), 0xc000);
        assert_eq!(f32_to_f16(0.5), 0x3800);
        assert_eq!(f32_to_f16(65504.0), 0x7bff);
        assert_eq!(f32_to_f16(1.0e9), 0x7c00);
        assert_eq!(f32_to_f16(f32::NAN) & 0x7c00, 0x7c00);
    }

    #[test]
    fn panel_scroll_clamps_to_content() {
        let mut state = RuntimeControlsState::default();
        state.scroll = 99999.0;
        clamp_panel_scroll(&mut state);
        let expected_max =
            (visible_controls(&state).len() as f32 * (ROW_HEIGHT + 1.0) - VIEWPORT_HEIGHT).max(0.0);
        assert_eq!(state.scroll, expected_max);
        state.scroll = -5.0;
        clamp_panel_scroll(&mut state);
        assert_eq!(state.scroll, 0.0);

        // Selecting a deep row scrolls it into view.
        state.selected = ControlId::IblIntensity;
        state.scroll = 0.0;
        scroll_selected_into_view(&mut state);
        assert!(state.scroll > 0.0);
        let index = visible_controls(&state)
            .iter()
            .position(|c| *c == ControlId::IblIntensity)
            .unwrap() as f32;
        let top = index * (ROW_HEIGHT + 1.0);
        assert!(top >= state.scroll && top + ROW_HEIGHT <= state.scroll + VIEWPORT_HEIGHT + 0.01);
    }

    #[test]
    fn captures_input_while_open_or_gating() {
        let mut state = RuntimeControlsState::default();
        assert!(!state.captures_input());
        state.open = true;
        assert!(state.captures_input());
        state.open = false;
        state.gate_input = true;
        assert!(state.captures_input());
    }
}
