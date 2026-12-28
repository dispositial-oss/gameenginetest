//! Custom WGSL material extensions & planar water reflection pipeline
//! for Bevy 0.13.2.
//!
//! Provides:
//! - [`TerrainDetailMaterial`]: world-space procedural FBM noise, wet
//!   shoreline/mud roughness drop, projected underwater caustics, height mist.
//! - [`WaterMaterial`] + [`ReflectionCamera`]: dual-layer wave normals, real
//!   offscreen planar reflection camera sampled via `refl_view_proj`, Schlick
//!   Fresnel, caustics tint, sun sparkle, and atmospheric fog.
//! - [`FoliageSssMaterial`]: single-pass backlit subsurface scattering +
//!   Fresnel silhouette rim light + valley mist.
//! - [`VehiclePaintMaterial`]: metallic flake sheen, clearcoat highlight,
//!   and grazing-angle Fresnel rim light.
//! - [`LightShaftMaterial`]: soft volumetric-style additive sunbeam god rays.

use bevy::core_pipeline::tonemapping::Tonemapping;
use bevy::pbr::{ExtendedMaterial, MaterialExtension, MaterialPlugin};
use bevy::prelude::*;
use bevy::render::camera::{CameraProjection, ClearColorConfig, RenderTarget};
use bevy::render::render_resource::{
    AsBindGroup, Extent3d, ShaderRef, ShaderType, TextureDescriptor, TextureDimension,
    TextureFormat, TextureUsages,
};
use bevy::render::view::RenderLayers;

use crate::MainCamera;

/// Dedicated render layer holding the water surface mesh so the planar
/// reflection camera (layer 0) never reflects the water itself.
pub const WATER_RENDER_LAYER: u8 = 2;

// =============================================================================
// Terrain Detail Extension
// =============================================================================

#[allow(dead_code)] // Bevy 0.13 ShaderType derive emits unused helper fn check()
#[derive(Clone, Copy, Debug, ShaderType, Reflect)]
pub struct TerrainExtUniform {
    /// `(water_level, caustics_strength, wet_band_m, mist_density)`
    pub water_params: Vec4,
    /// `(center_x, center_z, radius, strength)`
    pub mud_zone_0: Vec4,
    /// `(center_x, center_z, radius, strength)`
    pub mud_zone_1: Vec4,
}

#[derive(Asset, AsBindGroup, Reflect, Debug, Clone)]
pub struct TerrainDetailExt {
    #[uniform(100)]
    pub data: TerrainExtUniform,
}

impl MaterialExtension for TerrainDetailExt {
    fn fragment_shader() -> ShaderRef {
        "shaders/terrain_detail.wgsl".into()
    }
}

pub type TerrainDetailMaterial = ExtendedMaterial<StandardMaterial, TerrainDetailExt>;

// =============================================================================
// Foliage Subsurface Scattering Extension
// =============================================================================

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, ShaderType, Reflect)]
pub struct FoliageSssUniform {
    /// `rgb` = leaf translucency tint, `w` = SSS intensity
    pub sss_color: Vec4,
    /// `(water_level, mist_density, rim_strength, wrap)`
    pub params: Vec4,
}

#[derive(Asset, AsBindGroup, Reflect, Debug, Clone)]
pub struct FoliageSssExt {
    #[uniform(100)]
    pub data: FoliageSssUniform,
}

impl MaterialExtension for FoliageSssExt {
    fn fragment_shader() -> ShaderRef {
        "shaders/foliage_sss.wgsl".into()
    }
}

pub type FoliageSssMaterial = ExtendedMaterial<StandardMaterial, FoliageSssExt>;

// =============================================================================
// Vehicle Paint Fresnel Rim Extension
// =============================================================================

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, ShaderType, Reflect)]
pub struct VehiclePaintUniform {
    /// `rgb` = rim tint, `w` = Fresnel exponent
    pub rim_color: Vec4,
    /// `(rim_strength, clearcoat_boost, flake_scale, 0.0)`
    pub params: Vec4,
}

#[derive(Asset, AsBindGroup, Reflect, Debug, Clone)]
pub struct VehiclePaintExt {
    #[uniform(100)]
    pub data: VehiclePaintUniform,
}

impl MaterialExtension for VehiclePaintExt {
    fn fragment_shader() -> ShaderRef {
        "shaders/vehicle_paint.wgsl".into()
    }
}

pub type VehiclePaintMaterial = ExtendedMaterial<StandardMaterial, VehiclePaintExt>;

// =============================================================================
// Planar Reflection Water Material
// =============================================================================

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, ShaderType, Reflect)]
pub struct WaterUniform {
    pub refl_view_proj: Mat4,
    /// `(water_level, wave_scale, refl_strength, caustics_strength)`
    pub params: Vec4,
    pub shallow_color: Vec4,
    pub deep_color: Vec4,
    pub foam_color: Vec4,
}

#[derive(Asset, AsBindGroup, Reflect, Debug, Clone)]
pub struct WaterMaterial {
    #[uniform(0)]
    pub uniform: WaterUniform,
    #[texture(1)]
    #[sampler(2)]
    pub reflection_texture: Handle<Image>,
}

impl Material for WaterMaterial {
    fn fragment_shader() -> ShaderRef {
        "shaders/water.wgsl".into()
    }

    fn alpha_mode(&self) -> AlphaMode {
        AlphaMode::Blend
    }
}

// =============================================================================
// Soft Volumetric-Style Light Shaft Material
// =============================================================================

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, ShaderType, Reflect)]
pub struct LightShaftUniform {
    /// `rgb` = warm sunbeam tint, `a` = opacity
    pub color_intensity: Vec4,
}

#[derive(Asset, AsBindGroup, Reflect, Debug, Clone)]
pub struct LightShaftMaterial {
    #[uniform(0)]
    pub data: LightShaftUniform,
}

impl Material for LightShaftMaterial {
    fn fragment_shader() -> ShaderRef {
        "shaders/light_shaft.wgsl".into()
    }

    fn alpha_mode(&self) -> AlphaMode {
        AlphaMode::Add
    }
}

// =============================================================================
// Reflection Camera & Plugin
// =============================================================================

#[derive(Component)]
pub struct ReflectionCamera;

#[derive(Resource, Clone)]
pub struct PlanarReflectionState {
    pub water_level: f32,
    #[allow(dead_code)] // Kept alive to retain the offscreen render-target handle.
    pub image_handle: Handle<Image>,
    pub material_handle: Handle<WaterMaterial>,
}

pub struct EngineShadersPlugin;

impl Plugin for EngineShadersPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins((
            MaterialPlugin::<TerrainDetailMaterial>::default(),
            MaterialPlugin::<FoliageSssMaterial>::default(),
            MaterialPlugin::<VehiclePaintMaterial>::default(),
            MaterialPlugin::<WaterMaterial>::default(),
            MaterialPlugin::<LightShaftMaterial>::default(),
        ));
    }
}

/// Creates the offscreen HDR reflection image, mirrors the camera across
/// `water_level`, spawns the lake/river sheet on `WATER_RENDER_LAYER`, and
/// registers `PlanarReflectionState`.
pub fn spawn_planar_water_system(
    commands: &mut Commands,
    meshes: &mut ResMut<Assets<Mesh>>,
    images: &mut ResMut<Assets<Image>>,
    water_materials: &mut ResMut<Assets<WaterMaterial>>,
    water_level: f32,
    size: f32,
) {
    // Half-resolution linear HDR render target keeps planar reflections fast on RX 6700.
    let extent = Extent3d {
        width: 640,
        height: 360,
        depth_or_array_layers: 1,
    };
    let mut image = Image {
        texture_descriptor: TextureDescriptor {
            label: Some("planar_reflection_target"),
            size: extent,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba16Float,
            mip_level_count: 1,
            sample_count: 1,
            usage: TextureUsages::TEXTURE_BINDING
                | TextureUsages::RENDER_ATTACHMENT
                | TextureUsages::COPY_DST,
            view_formats: &[],
        },
        ..default()
    };
    image.resize(extent);
    let image_handle = images.add(image);

    let material_handle = water_materials.add(WaterMaterial {
        uniform: WaterUniform {
            refl_view_proj: Mat4::IDENTITY,
            params: Vec4::new(water_level, 1.0, 0.92, 0.55),
            shallow_color: Vec4::new(0.05, 0.28, 0.27, 1.0),
            deep_color: Vec4::new(0.015, 0.08, 0.13, 1.0),
            foam_color: Vec4::new(0.84, 0.90, 0.92, 1.0),
        },
        reflection_texture: image_handle.clone(),
    });

    // Reflection camera executes first (`order: -1`) and sees only layer 0
    // (excludes water on layer 2 and viewmodel on layer 1). Linear HDR output
    // prevents double tonemapping when sampled in the main HDR pass.
    commands.spawn((
        Camera3dBundle {
            camera: Camera {
                order: -1,
                hdr: true,
                target: RenderTarget::Image(image_handle.clone()),
                clear_color: ClearColorConfig::Default,
                ..default()
            },
            tonemapping: Tonemapping::None,
            projection: Projection::Perspective(PerspectiveProjection {
                fov: 75.0_f32.to_radians(),
                near: 0.2,
                far: 2200.0,
                aspect_ratio: 16.0 / 9.0,
                ..default()
            }),
            ..default()
        },
        RenderLayers::layer(0),
        ReflectionCamera,
        Name::new("PlanarReflectionCamera"),
    ));

    // Subdivided water sheet covering the canyon basin; backface-culled from below
    // so the mirrored camera below the water plane sees straight up cleanly.
    let water_mesh = meshes.add(Plane3d::default().mesh().size(size, size));
    commands.spawn((
        MaterialMeshBundle {
            mesh: water_mesh,
            material: material_handle.clone(),
            transform: Transform::from_xyz(0.0, water_level, 0.0),
            ..default()
        },
        RenderLayers::layer(WATER_RENDER_LAYER),
        Name::new("AlpineLakeWater"),
    ));

    commands.insert_resource(PlanarReflectionState {
        water_level,
        image_handle,
        material_handle,
    });
}

/// Mirrors the main camera across `y = water_level` each frame and pushes the
/// reflection camera's exact `view_proj` matrix into [`WaterMaterial`].
pub(crate) fn sys_update_planar_reflection(
    state: Option<Res<PlanarReflectionState>>,
    main_cam: Query<(&Transform, &Projection), (With<MainCamera>, Without<ReflectionCamera>)>,
    mut refl_cam: Query<(&mut Transform, &mut Projection), With<ReflectionCamera>>,
    mut water_materials: ResMut<Assets<WaterMaterial>>,
) {
    let Some(state) = state else { return };
    let Ok((main_tf, main_proj)) = main_cam.get_single() else { return };
    let Ok((mut refl_tf, mut refl_proj)) = refl_cam.get_single_mut() else { return };

    let h = state.water_level;
    let mut mirrored_pos = main_tf.translation;
    mirrored_pos.y = 2.0 * h - main_tf.translation.y;
    if mirrored_pos.y > h - 0.05 {
        mirrored_pos.y = h - 0.05;
    }

    let fwd: Vec3 = *main_tf.forward();
    let mirrored_fwd = Vec3::new(fwd.x, -fwd.y, fwd.z).normalize_or_zero();
    refl_tf.translation = mirrored_pos;
    if mirrored_fwd.length_squared() > 1e-4 {
        let up_ref = if mirrored_fwd.y.abs() > 0.98 {
            Vec3::Z
        } else {
            Vec3::Y
        };
        refl_tf.look_to(mirrored_fwd, up_ref);
    }

    // Match main camera FOV & aspect ratio so reflected UVs cover the full viewport.
    let proj_mat = if let (Projection::Perspective(mp), Projection::Perspective(ref mut rp)) =
        (main_proj, &mut *refl_proj)
    {
        rp.fov = mp.fov;
        rp.aspect_ratio = mp.aspect_ratio;
        rp.near = 0.2;
        rp.far = mp.far;
        rp.get_projection_matrix()
    } else {
        Mat4::IDENTITY
    };

    let view_mat = refl_tf.compute_matrix().inverse();
    let refl_view_proj = proj_mat * view_mat;

    if let Some(mat) = water_materials.get_mut(&state.material_handle) {
        mat.uniform.refl_view_proj = refl_view_proj;
        mat.uniform.params.x = h;
    }
}

/// Spawns soft additive god-ray light shafts angled along the sun vector over
/// the canyon clearing, creek ford, and trailhead pines.
pub fn spawn_light_shafts(
    commands: &mut Commands,
    meshes: &mut ResMut<Assets<Mesh>>,
    shaft_materials: &mut ResMut<Assets<LightShaftMaterial>>,
    sun_direction: Vec3,
) {
    let shaft_mat = shaft_materials.add(LightShaftMaterial {
        data: LightShaftUniform {
            color_intensity: Vec4::new(1.0, 0.86, 0.58, 0.085),
        },
    });
    let shaft_mesh = meshes.add(Cylinder::new(4.2, 46.0));
    let sun_dir = sun_direction.normalize_or_zero();
    let align = Quat::from_rotation_arc(Vec3::Y, sun_dir);

    for (pos, scale_xz) in [
        (Vec3::new(16.0, 18.0, -34.0), 1.0),
        (Vec3::new(26.0, 17.0, 18.0), 1.35),
        (Vec3::new(-18.0, 18.0, 28.0), 1.55),
        (Vec3::new(-48.0, 19.0, 22.0), 1.25),
        (Vec3::new(-32.0, 18.0, -18.0), 1.1),
    ] {
        commands.spawn((
            MaterialMeshBundle {
                mesh: shaft_mesh.clone(),
                material: shaft_mat.clone(),
                transform: Transform {
                    translation: pos,
                    rotation: align,
                    scale: Vec3::new(scale_xz, 1.0, scale_xz),
                },
                ..default()
            },
            bevy::pbr::NotShadowCaster,
            bevy::pbr::NotShadowReceiver,
            Name::new("VolumetricSunShaft"),
        ));
    }
}
