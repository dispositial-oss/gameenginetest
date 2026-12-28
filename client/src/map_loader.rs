//! Spawns Bevy Visuals and Rapier3D Colliders from a MapDescriptor.
//!
//! ## Rendering architecture
//! Static level geometry is **baked into a handful of merged meshes** instead of
//! spawning one entity + mesh + material per box/step/pillar:
//!
//! * All static primitives (boxes, ramps, stair steps, pillars) are transformed
//!   on the CPU and appended to a vertex/index batch.
//! * Batches are grouped by quantized `perceptual_roughness`; albedo is stored
//!   per-vertex (`ATTRIBUTE_COLOR`) and multiplied by one shared white material
//!   per roughness bucket. This keeps material state changes to a few draws.
//! * Rapier colliders are still created individually and are completely
//!   independent from the visual representation, so simulation determinism is
//!   untouched by rendering-side batching.

use bevy::prelude::*;
use bevy::render::mesh::Indices;
use bevy::render::render_asset::RenderAssetUsages;
use bevy::render::render_resource::PrimitiveTopology;
use bevy::render::texture::ImageLoaderSettings;
use bevy::tasks::ComputeTaskPool;
use fps_engine_core::{
    PhysicsWorld,
    map::{
        HOME_CENTER, MapDescriptor, TERRAIN_SIZE, TerrainDescriptor, TreeInstance, TreeKind,
    },
    rapier3d::na::{DMatrix, Vector3},
    rapier3d::prelude::ColliderBuilder,
};

use crate::characteristics::RenderClass;
use crate::optimization::render_tuning;
use crate::shaders::{
    FoliageSssExt, FoliageSssMaterial, FoliageSssUniform, TerrainDetailExt,
    TerrainDetailMaterial, TerrainExtUniform,
};

/// Terrain/forest are split into an 8x8 grid (20 m chunks). Each chunk gets
/// its own mesh and AABB so frustum culling can discard whole regions instead
/// of submitting the entire 160 m world every frame. 129 height samples divide
/// exactly into 8 chunks of 16 cells.
const TERRAIN_CHUNKS: usize = 8;

// Forest LOD/cull distances are resolved at startup by `optimization`:
//   near/far switch default 50 m (`FPS_FOREST_LOD`), draw distance default
//   170 m (`FPS_FOREST_CULL`). Linear fog starts at 45 m, so the default switch
//   reads as haze softening rather than a pop while roughly halving submitted
//   forest triangles.

/// Radius of the procedural sky dome. Kept below the main camera's 2500 m far plane.
pub const SKY_DOME_RADIUS: f32 = 1800.0;

/// Distance-based LOD pair for one merged forest chunk. The near entity owns
/// this component; the far entity is only an `Entity` reference so the toggle
/// system can flip both.
#[derive(Component)]
pub struct ForestChunkLod {
    pub far: Entity,
    pub center: Vec3,
    pub near_distance: f32,
    pub cull_distance: f32,
}

/// Distance based culling tag consumed by `render_quality::sys_distance_culling`.
/// (Bevy 0.13 has no built-in `VisibilityRange`, so the game implements it.)
#[derive(Component, Debug, Clone, Copy)]
pub struct CullDistance(pub f32);

/// Marks a [`CullDistance`] that came from the render class's world cull
/// setting (not a per-prop override). The runtime controls panel updates only
/// these entities when the player drags the world-cull slider.
#[derive(Component, Debug, Clone, Copy)]
pub struct WorldCull;

/// Marker for the world-aligned sky dome that follows the camera position
/// (without inheriting its rotation, so the sun stays fixed in the sky).
#[derive(Component)]
pub struct SkyDome;

/// World-space detail-map tiling rates (repeats per metre).
const TERRAIN_DETAIL_UV_SCALE: f32 = 0.42;
const STRUCTURE_DETAIL_UV_SCALE: f32 = 0.45;

/// Accumulates transformed triangle geometry for one material bucket.
#[derive(Default)]
struct VertexBatch {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    tangents: Vec<[f32; 4]>,
    uvs: Vec<[f32; 2]>,
    colors: Vec<[f32; 4]>,
    indices: Vec<u32>,
}

/// Computes world-scaled planar UV coordinates and a matching right-handed
/// orthonormal tangent vector (`w` encodes bitangent sign for Bevy PBR normal maps).
fn planar_uv_and_tangent(position: Vec3, normal: Vec3, uv_scale: f32) -> ([f32; 2], [f32; 4]) {
    let n = normal.normalize_or_zero();
    let ax = n.x.abs();
    let ay = n.y.abs();
    let az = n.z.abs();
    let (uv, u_axis, v_axis) = if ay >= 0.7 || (ay >= ax && ay >= az) {
        ([position.x * uv_scale, position.z * uv_scale], Vec3::X, Vec3::Z)
    } else if ax >= az {
        ([position.z * uv_scale, position.y * uv_scale], Vec3::Z, Vec3::Y)
    } else {
        ([position.x * uv_scale, position.y * uv_scale], Vec3::X, Vec3::Y)
    };
    let mut tangent = u_axis - n * u_axis.dot(n);
    if tangent.length_squared() < 1e-6 {
        let fallback = if n.x.abs() < 0.9 { Vec3::X } else { Vec3::Z };
        tangent = fallback - n * fallback.dot(n);
    }
    tangent = tangent.normalize_or_zero();
    let w = if n.cross(tangent).dot(v_axis) < 0.0 {
        -1.0
    } else {
        1.0
    };
    (uv, [tangent.x, tangent.y, tangent.z, w])
}

impl VertexBatch {
    fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    fn push_vertex(&mut self, position: Vec3, normal: Vec3, color: [f32; 4]) -> u32 {
        self.push_vertex_scaled(position, normal, color, STRUCTURE_DETAIL_UV_SCALE)
    }

    fn push_vertex_scaled(
        &mut self,
        position: Vec3,
        normal: Vec3,
        color: [f32; 4],
        uv_scale: f32,
    ) -> u32 {
        let index = self.positions.len() as u32;
        let (uv, tangent) = planar_uv_and_tangent(position, normal, uv_scale);
        self.positions.push([position.x, position.y, position.z]);
        self.normals.push([normal.x, normal.y, normal.z]);
        self.tangents.push(tangent);
        self.uvs.push(uv);
        self.colors.push(color);
        index
    }

    /// Re-centers vertices horizontally on the chunk origin. The chunk entity's
    /// transform then carries its world position, so Frustum/AABB culling and
    /// the distance-culling system measure from the chunk itself instead of the
    /// world origin.
    fn shift_xz(&mut self, dx: f32, dz: f32) {
        for position in &mut self.positions {
            position[0] += dx;
            position[2] += dz;
        }
    }

    /// Appends an axis-aligned unit cube (half extents = 1) transformed by
    /// `scale`, `rotation` and `translation`. Each face gets its own flat
    /// normal and the supplied linear RGBA vertex color.
    fn push_box(
        &mut self,
        center: Vec3,
        half_extents: Vec3,
        rotation: Quat,
        color: [f32; 4],
    ) {
        // Six faces, each with 4 CCW (front-facing) corners and a flat normal.
        const FACES: [([f32; 3], [[f32; 3]; 4]); 6] = [
            // +X
            ([1.0, 0.0, 0.0], [[1.0, -1.0, -1.0], [1.0, 1.0, -1.0], [1.0, 1.0, 1.0], [1.0, -1.0, 1.0]]),
            // -X
            ([-1.0, 0.0, 0.0], [[-1.0, -1.0, 1.0], [-1.0, 1.0, 1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, -1.0]]),
            // +Y
            ([0.0, 1.0, 0.0], [[-1.0, 1.0, -1.0], [-1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, -1.0]]),
            // -Y
            ([0.0, -1.0, 0.0], [[-1.0, -1.0, 1.0], [-1.0, -1.0, -1.0], [1.0, -1.0, -1.0], [1.0, -1.0, 1.0]]),
            // +Z
            ([0.0, 0.0, 1.0], [[-1.0, -1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, 1.0], [-1.0, 1.0, 1.0]]),
            // -Z
            ([0.0, 0.0, -1.0], [[1.0, -1.0, -1.0], [-1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [1.0, 1.0, -1.0]]),
        ];

        for (normal, corners) in FACES {
            let normal = rotation * Vec3::from_array(normal);
            let base = self.positions.len() as u32;
            for corner in corners {
                let local = Vec3::from_array(corner) * half_extents;
                self.push_vertex(center + rotation * local, normal, color);
            }
            self.indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    }

    /// Appends a Y-axis cylinder centered at `center` with smooth side normals
    /// and flat caps.
    fn push_cylinder(&mut self, center: Vec3, radius: f32, half_height: f32, segments: u32, color: [f32; 4]) {
        let segments = segments.max(3);
        let step = std::f32::consts::TAU / segments as f32;

        // --- Side wall ---
        let side_base = self.positions.len() as u32;
        for i in 0..=segments {
            let angle = step * i as f32;
            let (sin, cos) = angle.sin_cos();
            // The surface normal is radial: position (sin, cos) has normal
            // (sin, cos), not the tangent (cos, sin).
            let normal = Vec3::new(sin, 0.0, cos);
            let x = sin * radius;
            let z = cos * radius;
            self.push_vertex(center + Vec3::new(x, -half_height, z), normal, color);
            self.push_vertex(center + Vec3::new(x, half_height, z), normal, color);
        }
        for i in 0..segments {
            let b0 = side_base + i * 2;
            let t0 = b0 + 1;
            let b1 = b0 + 2;
            let t1 = b0 + 3;
            // Bottom -> next bottom -> next top, then bottom -> next top -> top:
            // both triangles wind counter-clockwise when seen from outside.
            self.indices.extend_from_slice(&[b0, b1, t1, b0, t1, t0]);
        }

        // --- Top cap (+Y) ---
        let top_normal = Vec3::Y;
        let top_center = self.push_vertex(center + Vec3::Y * half_height, top_normal, color);
        let top_ring = self.positions.len() as u32;
        for i in 0..=segments {
            let angle = step * i as f32;
            let (sin, cos) = angle.sin_cos();
            self.push_vertex(
                center + Vec3::new(sin * radius, half_height, cos * radius),
                top_normal,
                color,
            );
        }
        for i in 0..segments {
            // Viewed from above, (center, current, next) is counter-clockwise.
            self.indices
                .extend_from_slice(&[top_center, top_ring + i, top_ring + i + 1]);
        }

        // --- Bottom cap (-Y) ---
        let bottom_normal = Vec3::NEG_Y;
        let bottom_center = self.push_vertex(center + Vec3::NEG_Y * half_height, bottom_normal, color);
        let bottom_ring = self.positions.len() as u32;
        for i in 0..=segments {
            let angle = step * i as f32;
            let (sin, cos) = angle.sin_cos();
            self.push_vertex(
                center + Vec3::new(sin * radius, -half_height, cos * radius),
                bottom_normal,
                color,
            );
        }
        for i in 0..segments {
            // Mirror of the top cap, seen from below.
            self.indices
                .extend_from_slice(&[bottom_center, bottom_ring + i + 1, bottom_ring + i]);
        }
    }

    fn into_mesh(self, include_detail_attrs: bool) -> Mesh {
        // Static level meshes only need to live on the GPU. Dropping the CPU
        // copy saves several MB once the scene contains terrain and forest
        // chunks; colliders are generated separately from the map data.
        // Detail UVs + tangents are only uploaded on materials that bind normal/ORM maps.
        let mut mesh = Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::RENDER_WORLD,
        );
        mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, self.positions);
        mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, self.normals);
        if include_detail_attrs {
            mesh.insert_attribute(Mesh::ATTRIBUTE_TANGENT, self.tangents);
            mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, self.uvs);
        }
        mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, self.colors);
        mesh.insert_indices(Indices::U32(self.indices));
        mesh
    }

    fn push_triangle(&mut self, a: Vec3, b: Vec3, c: Vec3, color: [f32; 4]) {
        let normal = (b - a).cross(c - a).normalize_or_zero();
        let ia = self.push_vertex(a, normal, color);
        let ib = self.push_vertex(b, normal, color);
        let ic = self.push_vertex(c, normal, color);
        self.indices.extend_from_slice(&[ia, ib, ic]);
    }

    /// Low-poly angular boulder with deterministic facet displacement.
    fn push_rock(&mut self, base: Vec3, radius: f32, height: f32, yaw: f32, color: [f32; 4]) {
        self.push_jagged_blob(
            base + Vec3::Y * (height * 0.40),
            Vec3::new(radius, height * 0.56, radius * 0.86),
            yaw,
            8,
            4,
            0.22,
            color,
        );
    }

    /// Tapered Y-axis trunk/limb cylinder from `r_bottom` to `r_top`.
    fn push_tapered_cylinder(
        &mut self,
        base: Vec3,
        height: f32,
        r_bottom: f32,
        r_top: f32,
        segments: u32,
        color_bottom: [f32; 4],
        color_top: [f32; 4],
    ) {
        let segments = segments.max(4);
        let step = std::f32::consts::TAU / segments as f32;
        let slope = (r_bottom - r_top) / height.max(1e-3);
        let side_base = self.positions.len() as u32;
        for i in 0..=segments {
            let angle = step * i as f32;
            let (sin, cos) = angle.sin_cos();
            let normal = Vec3::new(sin, slope, cos).normalize_or_zero();
            self.push_vertex(base + Vec3::new(sin * r_bottom, 0.0, cos * r_bottom), normal, color_bottom);
            self.push_vertex(base + Vec3::new(sin * r_top, height, cos * r_top), normal, color_top);
        }
        for i in 0..segments {
            let b0 = side_base + i * 2;
            let t0 = b0 + 1;
            let b1 = b0 + 2;
            let t1 = b0 + 3;
            self.indices.extend_from_slice(&[b0, b1, t1, b0, t1, t0]);
        }
    }

    /// Oriented tapered branch between `start` and `end`.
    fn push_branch(
        &mut self,
        start: Vec3,
        end: Vec3,
        r_start: f32,
        r_end: f32,
        segments: u32,
        color: [f32; 4],
    ) {
        let delta = end - start;
        let len = delta.length();
        if len < 1e-3 {
            return;
        }
        let dir = delta / len;
        let up_ref = if dir.y.abs() < 0.92 { Vec3::Y } else { Vec3::X };
        let u = dir.cross(up_ref).normalize_or_zero();
        let v = dir.cross(u).normalize_or_zero();
        let segments = segments.max(4);
        let step = std::f32::consts::TAU / segments as f32;
        let base_idx = self.positions.len() as u32;
        for i in 0..=segments {
            let (s, c) = (step * i as f32).sin_cos();
            let radial = u * c + v * s;
            self.push_vertex(start + radial * r_start, radial, color);
            self.push_vertex(end + radial * r_end, radial, color);
        }
        for i in 0..segments {
            let b0 = base_idx + i * 2;
            let t0 = b0 + 1;
            let b1 = b0 + 2;
            let t1 = b0 + 3;
            self.indices.extend_from_slice(&[b0, b1, t1, b0, t1, t0]);
        }
    }

    /// Serrated, drooping conifer bough skirt with darker inner notches and
    /// brighter outer tips so pine silhouettes read sharply instead of flat cones.
    #[allow(clippy::too_many_arguments)]
    fn push_bough_tier(
        &mut self,
        base: Vec3,
        radius: f32,
        height: f32,
        lobes: u32,
        droop: f32,
        yaw: f32,
        inner_color: [f32; 4],
        tip_color: [f32; 4],
    ) {
        let segs = (lobes.max(4)) * 2;
        let step = std::f32::consts::TAU / segs as f32;
        let apex = base + Vec3::Y * height;
        let under_center = base + Vec3::Y * (droop * 0.65);
        let ring = |i: u32| -> (Vec3, bool) {
            let angle = yaw + step * i as f32;
            let is_tip = i % 2 == 0;
            let r_scale = if is_tip {
                1.08 + ((i as f32 * 2.13 + yaw * 3.0).sin() * 0.08)
            } else {
                0.70 + ((i as f32 * 1.71 - yaw * 2.0).cos() * 0.06)
            };
            let y_off = if is_tip { -droop } else { droop * 0.25 };
            (
                base + Vec3::new(angle.cos() * radius * r_scale, y_off, angle.sin() * radius * r_scale),
                is_tip,
            )
        };
        for i in 0..segs {
            let (p0, t0) = ring(i);
            let (p1, t1) = ring(i + 1);
            let c = if t0 || t1 { tip_color } else { inner_color };
            self.push_triangle(p0, apex, p1, c);
            self.push_triangle(under_center, p0, p1, inner_color);
        }
    }

    /// Deterministically faceted ellipsoid for angular granite boulders & natural crowns.
    #[allow(clippy::too_many_arguments)]
    fn push_jagged_blob(
        &mut self,
        center: Vec3,
        radii: Vec3,
        yaw: f32,
        segments: u32,
        rings: u32,
        jitter: f32,
        color: [f32; 4],
    ) {
        let segments = segments.max(3);
        let rings = rings.max(2);
        let rotation = Quat::from_rotation_y(yaw);
        let vertex = |ring: u32, segment: u32| {
            let phi = std::f32::consts::PI * ring as f32 / rings as f32;
            let theta = std::f32::consts::TAU * (segment % segments) as f32 / segments as f32;
            let n = ((theta * 3.0 + yaw * 2.0).sin() * (phi * 2.0).cos()
                + (theta * 5.0 - phi * 3.0).cos() * 0.5)
                * 0.5;
            let disp = 1.0 + n * jitter;
            let local = Vec3::new(
                phi.sin() * theta.cos() * radii.x * disp,
                phi.cos() * radii.y * (1.0 + n * jitter * 0.55),
                phi.sin() * theta.sin() * radii.z * disp,
            );
            center + rotation * local
        };

        let top = center + rotation * Vec3::new(0.0, radii.y * (1.0 - jitter * 0.2), 0.0);
        let bottom = center + rotation * Vec3::new(0.0, -radii.y * (1.0 - jitter * 0.2), 0.0);
        for segment in 0..segments {
            self.push_triangle(top, vertex(1, segment + 1), vertex(1, segment), color);
        }
        for ring in 1..rings - 1 {
            for segment in 0..segments {
                let a = vertex(ring, segment);
                let b = vertex(ring, segment + 1);
                let c = vertex(ring + 1, segment);
                let d = vertex(ring + 1, segment + 1);
                self.push_triangle(a, b, c, color);
                self.push_triangle(b, d, c, color);
            }
        }
        let last = rings - 1;
        for segment in 0..segments {
            self.push_triangle(bottom, vertex(last, segment), vertex(last, segment + 1), color);
        }
    }
}

/// Quantizes roughness to 0.1 buckets so visually similar surfaces share one
/// draw call while still preserving distinct material responses.
fn roughness_bucket(roughness: f32) -> u16 {
    (roughness.clamp(0.0, 1.0) * 10.0).round() as u16
}

/// Converts an authored sRGB palette color into the **linear** RGBA values the
/// renderer expects for `ATTRIBUTE_COLOR`.
///
/// Before batching, each color went through `StandardMaterial::base_color`
/// (`Color::rgb`), which is converted sRGB → linear on upload. Vertex colors
/// are consumed raw in the shader, so that conversion must happen here;
/// skipping it brightens and desaturates the whole level (brick red becomes
/// salmon pink).
fn rgba(rgb: [f32; 3]) -> [f32; 4] {
    Color::rgb(rgb[0], rgb[1], rgb[2]).as_linear_rgba_f32()
}

fn smoothstep(edge0: f32, edge1: f32, value: f32) -> f32 {
    let t = ((value - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn lerp_rgba(a: [f32; 4], b: [f32; 4], t: f32) -> [f32; 4] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
        a[3] + (b[3] - a[3]) * t,
    ]
}

fn distance_to_segment(px: f32, pz: f32, ax: f32, az: f32, bx: f32, bz: f32) -> f32 {
    let abx = bx - ax;
    let abz = bz - az;
    let len_sq = abx * abx + abz * abz;
    let t = if len_sq > 1e-6 {
        (((px - ax) * abx + (pz - az) * abz) / len_sq).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let dx = px - (ax + abx * t);
    let dz = pz - (az + abz * t);
    (dx * dx + dz * dz).sqrt()
}

fn load_srgb_texture(asset_server: &AssetServer, path: &'static str) -> Handle<Image> {
    asset_server.load_with_settings(path, |settings: &mut ImageLoaderSettings| {
        settings.is_srgb = true;
    })
}

fn load_linear_texture(asset_server: &AssetServer, path: &'static str) -> Handle<Image> {
    asset_server.load_with_settings(path, |settings: &mut ImageLoaderSettings| {
        settings.is_srgb = false;
    })
}

pub fn spawn_map_into_world(
    commands: &mut Commands,
    meshes: &mut ResMut<Assets<Mesh>>,
    materials: &mut ResMut<Assets<StandardMaterial>>,
    terrain_materials: &mut ResMut<Assets<TerrainDetailMaterial>>,
    foliage_materials: &mut ResMut<Assets<FoliageSssMaterial>>,
    physics_world: &mut ResMut<PhysicsWorld>,
    asset_server: &AssetServer,
    map: &MapDescriptor,
) {
    let build_start = std::time::Instant::now();
    println!("[MAP LOADER] Spawning map: {}", map.name);

    // Batching state: key = quantized roughness bucket.
    let mut batches: std::collections::BTreeMap<u16, VertexBatch> = std::collections::BTreeMap::new();
    let mut collider_count = 0usize;

    // =========================================================================
    // 1. Static Box Geometry (Floors, Walls, Platforms, Cover)
    // =========================================================================
    for b in &map.static_boxes {
        let half_extents = Vec3::new(b.half_extents[0], b.half_extents[1], b.half_extents[2]);
        let center = Vec3::new(b.center[0], b.center[1], b.center[2]);
        let rot = Quat::from_rotation_y(b.rotation_y_deg.to_radians());

        batches
            .entry(roughness_bucket(b.roughness))
            .or_default()
            .push_box(center, half_extents, rot, rgba(b.color_rgb));

        let col = ColliderBuilder::cuboid(b.half_extents[0], b.half_extents[1], b.half_extents[2])
            .translation(Vector3::new(center.x, center.y, center.z))
            .rotation(Vector3::new(0.0, b.rotation_y_deg.to_radians(), 0.0))
            .build();
        physics_world.colliders.insert(col);
        collider_count += 1;
    }

    // =========================================================================
    // 2. Ramps & Slopes
    // =========================================================================
    for ramp in &map.ramps {
        let half_extents = Vec3::new(ramp.size[0] * 0.5, ramp.size[1] * 0.5, ramp.size[2] * 0.5);
        let center = Vec3::new(ramp.center[0], ramp.center[1], ramp.center[2]);
        let rot = Quat::from_rotation_y(ramp.yaw_deg.to_radians())
            * Quat::from_rotation_x(ramp.pitch_deg.to_radians());

        batches
            .entry(roughness_bucket(0.6))
            .or_default()
            .push_box(center, half_extents, rot, rgba(ramp.color_rgb));

        // Physics Collider (Exact Compound Rotation Isometry)
        let iso = fps_engine_core::rapier3d::na::Isometry3::from_parts(
            fps_engine_core::rapier3d::na::Translation3::new(center.x, center.y, center.z),
            fps_engine_core::rapier3d::na::UnitQuaternion::from_quaternion(
                fps_engine_core::rapier3d::na::Quaternion::new(rot.w, rot.x, rot.y, rot.z),
            ),
        );
        let col = ColliderBuilder::cuboid(half_extents.x, half_extents.y, half_extents.z)
            .position(iso)
            .build();
        physics_world.colliders.insert(col);
        collider_count += 1;
    }

    // =========================================================================
    // 3. Staircases (Discrete step-up steps)
    // =========================================================================
    for stairs in &map.staircases {
        let dir_rad = stairs.direction_yaw_deg.to_radians();
        let step_forward = Vec3::new(dir_rad.sin(), 0.0, dir_rad.cos());
        let rot = Quat::from_rotation_y(dir_rad);
        let half_extents = Vec3::new(
            stairs.step_width * 0.5,
            stairs.step_height * 0.5,
            stairs.step_depth * 0.5,
        );
        let color = rgba(stairs.color_rgb);

        for i in 0..stairs.step_count {
            let step_idx = i as f32;
            let step_pos = Vec3::new(stairs.start[0], stairs.start[1], stairs.start[2])
                + step_forward * (step_idx * stairs.step_depth + stairs.step_depth * 0.5)
                + Vec3::Y * (step_idx * stairs.step_height + stairs.step_height * 0.5);

            batches
                .entry(roughness_bucket(0.7))
                .or_default()
                .push_box(step_pos, half_extents, rot, color);

            let col = ColliderBuilder::cuboid(half_extents.x, half_extents.y, half_extents.z)
                .translation(Vector3::new(step_pos.x, step_pos.y, step_pos.z))
                .rotation(Vector3::new(0.0, dir_rad, 0.0))
                .build();
            physics_world.colliders.insert(col);
            collider_count += 1;
        }
    }

    // =========================================================================
    // 4. Cylindrical Pillars
    // =========================================================================
    for p in &map.pillars {
        let center = Vec3::new(p.center[0], p.center[1], p.center[2]);

        batches
            .entry(roughness_bucket(0.5))
            .or_default()
            .push_cylinder(center, p.radius, p.half_height, 24, rgba(p.color_rgb));

        let col = ColliderBuilder::cylinder(p.half_height, p.radius)
            .translation(Vector3::new(center.x, center.y, center.z))
            .build();
        physics_world.colliders.insert(col);
        collider_count += 1;
    }

    // =========================================================================
    // 5. Submit merged static meshes (one entity per roughness bucket)
    // =========================================================================
    let mut total_vertices = 0usize;
    let mut total_triangles = 0usize;
    let mut spawned_batches = 0usize;

    // Shared detail textures for timber/stone structures.
    let structure_albedo = load_srgb_texture(asset_server, "textures/structure_detail_albedo.ktx2");
    let structure_normal = load_linear_texture(asset_server, "textures/structure_detail_normal.ktx2");
    let structure_orm = load_linear_texture(asset_server, "textures/structure_detail_orm.ktx2");

    for (bucket, batch) in batches {
        if batch.is_empty() {
            continue;
        }
        total_vertices += batch.positions.len();
        total_triangles += batch.indices.len() / 3;
        spawned_batches += 1;

        let mesh = batch.into_mesh(true);
        let material = materials.add(RenderClass::Structure.material(StandardMaterial {
            base_color: Color::WHITE, // vertex color * neutral grain albedo
            base_color_texture: Some(structure_albedo.clone()),
            perceptual_roughness: (bucket as f32 / 10.0).clamp(0.75, 1.0),
            metallic: 0.0,
            normal_map_texture: Some(structure_normal.clone()),
            metallic_roughness_texture: Some(structure_orm.clone()),
            occlusion_texture: Some(structure_orm.clone()),
            ..default()
        }));

        let mut entity = commands.spawn(PbrBundle {
            mesh: meshes.add(mesh),
            material,
            transform: Transform::IDENTITY,
            ..default()
        });
        RenderClass::Structure.apply(&mut entity);
    }

    println!(
        "[MAP LOADER] Static level: {} merged meshes, {} vertices, {} triangles, {} colliders.",
        spawned_batches, total_vertices, total_triangles, collider_count
    );

    // =========================================================================
    // 6. Terrain heightfield, forest, and emissive details
    //
    // `FPS_SKIP_*` switches exist for performance bisection only. They are
    // read once at spawn time and never affect simulation state that gameplay
    // depends on (colliders are still authored in the map data).
    // =========================================================================
    if let Some(terrain) = &map.terrain {
        spawn_terrain(
            commands,
            meshes,
            terrain_materials,
            physics_world,
            asset_server,
            map,
            terrain,
            !env_flag("FPS_SKIP_HEIGHTFIELD"),
        );
    }
    if !map.trees.is_empty() || !map.rocks.is_empty() {
        spawn_forest(
            commands,
            meshes,
            materials,
            foliage_materials,
            physics_world,
            asset_server,
            map,
            !env_flag("FPS_SKIP_TREE_COLLIDERS"),
        );
    }
    if !map.glow_boxes.is_empty() {
        spawn_glow_boxes(commands, meshes, materials, map);
    }
    if map.water_level.is_none() && map.terrain.is_some() && map.glow_boxes.len() >= 6 {
        spawn_outpost_lantern_lights(commands);
    }

    println!(
        "[MAP LOADER] Map '{}' built in {:.2} ms wall time.",
        map.name,
        build_start.elapsed().as_secs_f64() * 1000.0
    );
}

/// Profiling-only switch. Absent/false keeps production behavior.
fn env_flag(name: &str) -> bool {
    std::env::var(name)
        .map(|value| value != "0" && !value.eq_ignore_ascii_case("false"))
        .unwrap_or(false)
}

// =============================================================================
// Terrain
// =============================================================================

/// Builds the rendered heightfield in spatial chunks and a matching Rapier
/// heightfield collider. Rendering uses bilinear-sampled heights (exactly the
/// same data the collider sees), so props sit on the visible surface.
fn spawn_terrain(
    commands: &mut Commands,
    meshes: &mut ResMut<Assets<Mesh>>,
    terrain_materials: &mut ResMut<Assets<TerrainDetailMaterial>>,
    physics_world: &mut ResMut<PhysicsWorld>,
    asset_server: &AssetServer,
    map: &MapDescriptor,
    terrain: &TerrainDescriptor,
    spawn_collider: bool,
) {
    let resolution = terrain.resolution.max(2) as usize;
    let cells_per_chunk = (resolution - 1) / TERRAIN_CHUNKS;
    if cells_per_chunk == 0 {
        return;
    }

    let step = terrain.size / (resolution - 1) as f32;
    let half = terrain.half_size();
    let row = cells_per_chunk + 1;

    let terrain_albedo = load_srgb_texture(asset_server, "textures/terrain_detail_albedo.ktx2");
    let terrain_normal = load_linear_texture(asset_server, "textures/terrain_detail_normal.ktx2");
    let terrain_orm = load_linear_texture(asset_server, "textures/terrain_detail_orm.ktx2");
    let water_level = map.water_level.unwrap_or(-100.0);
    let mud0 = map
        .mud_zones
        .first()
        .map(|z| Vec4::new(z[0], z[1], z[2], 1.0))
        .unwrap_or(Vec4::ZERO);
    let mud1 = map
        .mud_zones
        .get(1)
        .map(|z| Vec4::new(z[0], z[1], z[2], 1.0))
        .unwrap_or(Vec4::ZERO);
    let material = terrain_materials.add(TerrainDetailMaterial {
        base: RenderClass::Terrain.material(StandardMaterial {
            base_color: Color::WHITE, // grass/dirt/rock blend is per-vertex, grain via albedo texture
            base_color_texture: Some(terrain_albedo),
            perceptual_roughness: 1.0, // ORM green channel carries final roughness (0.68..0.99)
            metallic: 0.0,
            normal_map_texture: Some(terrain_normal),
            metallic_roughness_texture: Some(terrain_orm.clone()),
            occlusion_texture: Some(terrain_orm),
            ..default()
        }),
        extension: TerrainDetailExt {
            data: TerrainExtUniform {
                water_params: Vec4::new(
                    water_level,
                    if map.water_level.is_some() { 0.85 } else { 0.0 },
                    1.15,
                    if map.water_level.is_some() { 0.0042 } else { 0.0018 },
                ),
                mud_zone_0: mud0,
                mud_zone_1: mud1,
            },
        },
    });

    let mut total_vertices = 0usize;
    let mut total_triangles = 0usize;

    // The 64 chunks are completely independent, so build their CPU vertex
    // batches in parallel on Bevy's compute task pool and only touch
    // Assets/Commands on the main thread afterwards. Vertex order within each
    // chunk is unchanged, so the result is identical to the serial build.
    let mut chunk_specs: Vec<(usize, usize, f32, f32)> =
        Vec::with_capacity(TERRAIN_CHUNKS * TERRAIN_CHUNKS);
    for chunk_z in 0..TERRAIN_CHUNKS {
        for chunk_x in 0..TERRAIN_CHUNKS {
            let x0 = chunk_x * cells_per_chunk;
            let z0 = chunk_z * cells_per_chunk;
            let center_x = -half + (x0 as f32 + cells_per_chunk as f32 * 0.5) * step;
            let center_z = -half + (z0 as f32 + cells_per_chunk as f32 * 0.5) * step;
            chunk_specs.push((x0, z0, center_x, center_z));
        }
    }

    let trail_pts = &map.trail_waypoints;
    let mud_zones = &map.mud_zones;
    let built_chunks: Vec<(f32, f32, VertexBatch)> = ComputeTaskPool::get().scope(|scope| {
        for &(x0, z0, center_x, center_z) in &chunk_specs {
            let terrain: &TerrainDescriptor = terrain;
            let trail_pts: &[[f32; 3]] = trail_pts;
            let mud_zones: &[[f32; 3]] = mud_zones;
            scope.spawn(async move {
                let mut batch = VertexBatch::default();

                for local_z in 0..=cells_per_chunk {
                    for local_x in 0..=cells_per_chunk {
                        let ix = x0 + local_x;
                        let iz = z0 + local_z;
                        let x = -half + ix as f32 * step;
                        let z = -half + iz as f32 * step;
                        let y = terrain.heights[iz * resolution + ix];
                        let normal = Vec3::from_array(terrain.normal_at(x, z));
                        let color = if !trail_pts.is_empty() {
                            canyon_terrain_vertex_color(
                                terrain,
                                trail_pts,
                                mud_zones,
                                water_level,
                                x,
                                z,
                                normal.y,
                                y,
                            )
                        } else {
                            terrain_vertex_color(terrain, x, z, normal.y, y)
                        };
                        batch.push_vertex_scaled(
                            Vec3::new(x, y, z),
                            normal,
                            color,
                            TERRAIN_DETAIL_UV_SCALE,
                        );
                    }
                }

                for local_z in 0..cells_per_chunk {
                    for local_x in 0..cells_per_chunk {
                        let a = (local_z * row + local_x) as u32;
                        let b = a + 1;
                        let c = ((local_z + 1) * row + local_x) as u32;
                        let d = c + 1;
                        batch.indices.extend_from_slice(&[a, c, b, b, c, d]);
                    }
                }

                batch.shift_xz(-center_x, -center_z);
                (center_x, center_z, batch)
            });
        }
    });

    for (center_x, center_z, batch) in built_chunks {
        total_vertices += batch.positions.len();
        total_triangles += batch.indices.len() / 3;

        let mut entity = commands.spawn(MaterialMeshBundle {
            mesh: meshes.add(batch.into_mesh(true)),
            material: material.clone(),
            transform: Transform::from_xyz(center_x, 0.0, center_z),
            ..default()
        });
        RenderClass::Terrain.apply(&mut entity);
    }

    if spawn_collider {
        let heights = DMatrix::from_row_slice(resolution, resolution, &terrain.heights);
        let collider = ColliderBuilder::heightfield(
            heights,
            Vector3::new(terrain.size, 1.0, terrain.size),
        )
        .build();
        physics_world.colliders.insert(collider);
    }

    println!(
        "[MAP LOADER] Terrain: {} chunks, {} vertices, {} triangles, heightfield collider {}.",
        TERRAIN_CHUNKS * TERRAIN_CHUNKS,
        total_vertices,
        total_triangles,
        if spawn_collider { "on" } else { "OFF (debug)" }
    );
}

/// Blends grass, a trodden dirt path from the spawn to the porch, and exposed
/// rock on steep/high ground. Authored sRGB colors are converted per vertex.
fn terrain_vertex_color(
    terrain: &TerrainDescriptor,
    x: f32,
    z: f32,
    normal_y: f32,
    y: f32,
) -> [f32; 4] {
    let grass = rgba(terrain.grass_color);
    let grass_dark = rgba(terrain.grass_dark_color);
    let dirt = rgba(terrain.dirt_color);
    let rock = rgba(terrain.rock_color);

    // Multi-frequency meadow/moss/clover variation prevents flat-looking turf
    // even across long 160m sightlines.
    let macro_patch = ((x * 0.14 + z * 0.11).sin() * (x * 0.09 - z * 0.17).cos()) * 0.5 + 0.5;
    let wobble = ((x * 0.41 + z * 0.73).sin() * 0.5 + 0.5) * 0.42
        + ((x * 1.27 - z * 0.91).sin() * 0.5 + 0.5) * 0.28
        + macro_patch * 0.30;
    let meadow_sun = rgba([
        (terrain.grass_color[0] * 1.16).min(1.0),
        (terrain.grass_color[1] * 1.12).min(1.0),
        (terrain.grass_color[2] * 0.92).min(1.0),
    ]);
    let mut color = lerp_rgba(grass_dark, grass, (0.22 + wobble * 0.78).clamp(0.0, 1.0));
    color = lerp_rgba(color, meadow_sun, (macro_patch - 0.55).max(0.0) * 0.65);

    let pad_dx = (x.abs() - 6.6).max(0.0);
    let pad_dz = ((z + 31.8).abs() - 3.0).max(0.0);
    let pad = 1.0 - smoothstep(0.0, 1.8, (pad_dx * pad_dx + pad_dz * pad_dz).sqrt());

    let lane_distance = distance_to_segment(x, z, 0.0, -29.0, 0.0, -16.5);
    let tower_distance = distance_to_segment(x, z, 0.0, -18.0, 11.4, -16.75);
    let rear_distance = distance_to_segment(x, z, 0.0, -5.8, 0.0, 0.8);
    let path_distance = lane_distance.min(tower_distance).min(rear_distance);
    let path = 1.0 - smoothstep(1.2, 2.9, path_distance);
    let dx = x - HOME_CENTER[0];
    let dz = z - HOME_CENTER[2];
    let clearing = 1.0 - smoothstep(5.0, 17.0, (dx * dx + dz * dz).sqrt());
    let grit = ((x * 2.1 + z * 1.7).sin() * (x * 1.5 - z * 2.3).cos()) * 0.06;
    let dirt_varied = lerp_rgba(dirt, rock, (grit.max(0.0) * 3.0).clamp(0.0, 0.35));
    color = lerp_rgba(color, dirt_varied, (path * 0.90 + pad * 0.84 + clearing * 0.20).clamp(0.0, 0.95));

    let slope = 1.0 - normal_y.clamp(0.0, 1.0);
    let rock_amount = smoothstep(0.16, 0.40, slope).max(smoothstep(6.5, 13.5, y) * 0.82);
    lerp_rgba(color, rock, rock_amount)
}

/// Biome-blended vertex colors for the Redwood Creek Canyon offroad map:
/// alpine meadow grass, warm packed dirt trail loop, wet mud bog patches,
/// sandy/pebble shoreline & submerged creek bed, and stratified cliff rock.
#[allow(clippy::too_many_arguments)]
fn canyon_terrain_vertex_color(
    terrain: &TerrainDescriptor,
    trail_pts: &[[f32; 3]],
    mud_zones: &[[f32; 3]],
    water_level: f32,
    x: f32,
    z: f32,
    normal_y: f32,
    y: f32,
) -> [f32; 4] {
    let grass = rgba(terrain.grass_color);
    let grass_dark = rgba(terrain.grass_dark_color);
    let dirt = rgba(terrain.dirt_color);
    let rock = rgba(terrain.rock_color);
    let pebble = rgba([0.55, 0.49, 0.38]);
    let mud = rgba([0.22, 0.16, 0.10]);

    let macro_p = ((x * 0.06 + z * 0.05).sin() * (x * 0.045 - z * 0.08).cos()) * 0.5 + 0.5;
    let wobble = ((x * 0.24 + z * 0.38).sin() * 0.5 + 0.5) * 0.5 + macro_p * 0.5;
    let mut color = lerp_rgba(grass_dark, grass, (0.20 + wobble * 0.80).clamp(0.0, 1.0));

    // Dirt/gravel road following the closed spline waypoints.
    let mut min_d = f32::MAX;
    let n = trail_pts.len();
    for i in 0..n {
        let a = trail_pts[i];
        let b = trail_pts[(i + 1) % n];
        let d = distance_to_segment(x, z, a[0], a[2], b[0], b[2]);
        if d < min_d {
            min_d = d;
        }
    }
    let road = 1.0 - smoothstep(2.8, 6.2, min_d);
    let shoulder = 1.0 - smoothstep(4.5, 9.2, min_d);
    color = lerp_rgba(color, pebble, shoulder * 0.28);
    color = lerp_rgba(color, dirt, road * 0.92);

    // Trailhead staging pad around (0, -68).
    let pad_d = ((x / 1.3).powi(2) + (z + 68.0).powi(2)).sqrt();
    let pad = 1.0 - smoothstep(8.0, 15.0, pad_d);
    color = lerp_rgba(color, dirt, pad * 0.85);

    // Dark wet mud patches.
    for zone in mud_zones {
        let md = ((x - zone[0]).powi(2) + (z - zone[1]).powi(2)).sqrt();
        let m = 1.0 - smoothstep(zone[2] * 0.45, zone[2], md);
        color = lerp_rgba(color, mud, m * 0.82);
    }

    // Sandy/pebble creek bank and submerged lake bed.
    let above_w = y - water_level;
    let bank = 1.0 - smoothstep(0.15, 1.75, above_w.max(-0.5));
    color = lerp_rgba(color, pebble, bank * 0.85);

    // Rocky canyon rim slopes & peaks.
    let slope = 1.0 - normal_y.clamp(0.0, 1.0);
    let rock_amt = smoothstep(0.18, 0.42, slope).max(smoothstep(11.0, 22.0, y) * 0.88);
    lerp_rgba(color, rock, rock_amt)
}

// =============================================================================
// Forest
// =============================================================================

fn chunk_index(x: f32, z: f32, terrain_size: f32) -> usize {
    let half = terrain_size * 0.5;
    let chunk_x = (((x + half) / terrain_size) * TERRAIN_CHUNKS as f32)
        .floor()
        .clamp(0.0, (TERRAIN_CHUNKS - 1) as f32) as usize;
    let chunk_z = (((z + half) / terrain_size) * TERRAIN_CHUNKS as f32)
        .floor()
        .clamp(0.0, (TERRAIN_CHUNKS - 1) as f32) as usize;
    chunk_z * TERRAIN_CHUNKS + chunk_x
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TreeDetail {
    /// Full silhouette: layered pine cones / clustered birch crowns.
    Near,
    /// One canopy primitive, no small crown lobes. Used beyond 65 m.
    Far,
}

fn add_tree(batch: &mut VertexBatch, tree: &TreeInstance, detail: TreeDetail) {
    const PINE_BARK: [f32; 3] = [0.28, 0.19, 0.12];
    const PINE_BARK_ROOT: [f32; 3] = [0.19, 0.13, 0.08];
    const BIRCH_BARK: [f32; 3] = [0.76, 0.74, 0.68];
    const BIRCH_ROOT: [f32; 3] = [0.26, 0.24, 0.22];

    let base = Vec3::from_array(tree.position);
    let yaw = tree.yaw_deg.to_radians();
    let leaf_dark = rgba([
        (tree.leaf_color[0] * 0.68).max(0.02),
        (tree.leaf_color[1] * 0.72).max(0.03),
        (tree.leaf_color[2] * 0.68).max(0.02),
    ]);
    let leaf = rgba(tree.leaf_color);
    let leaf_bright = rgba([
        (tree.leaf_color[0] * 1.24).min(1.0),
        (tree.leaf_color[1] * 1.16).min(1.0),
        (tree.leaf_color[2] * 1.06).min(1.0),
    ]);

    match (tree.kind, detail) {
        (TreeKind::Pine, TreeDetail::Near) => {
            let height = tree.height;
            // Flared buttress root base + tapered trunk extending into upper crown.
            batch.push_tapered_cylinder(
                base - Vec3::Y * 0.15,
                height * 0.14 + 0.15,
                tree.radius * 1.48,
                tree.radius,
                8,
                rgba(PINE_BARK_ROOT),
                rgba(PINE_BARK),
            );
            batch.push_tapered_cylinder(
                base + Vec3::Y * (height * 0.14),
                height * 0.56,
                tree.radius,
                tree.radius * 0.34,
                7,
                rgba(PINE_BARK),
                rgba(PINE_BARK_ROOT),
            );
            // Subtle lower dead-branch stubs below the canopy.
            for s in 0..3 {
                let a = yaw + s as f32 * 2.09;
                let p0 = base + Vec3::Y * (height * (0.14 + s as f32 * 0.035));
                let p1 = p0 + Vec3::new(a.cos() * tree.radius * 2.4, -0.06, a.sin() * tree.radius * 2.4);
                batch.push_branch(p0, p1, tree.radius * 0.22, tree.radius * 0.08, 4, rgba(PINE_BARK_ROOT));
            }
            // Five staggered scalloped, drooping conifer bough tiers.
            let spread = height * 0.29;
            let tiers = [
                (0.20, 1.00, 0.27, 8, 0.22, 0.0, leaf_dark, leaf),
                (0.35, 0.84, 0.26, 7, 0.19, 0.42, leaf_dark, leaf),
                (0.49, 0.67, 0.25, 7, 0.16, 0.88, leaf_dark, leaf),
                (0.63, 0.49, 0.24, 6, 0.12, 1.35, leaf, leaf_bright),
                (0.77, 0.31, 0.26, 5, 0.08, 1.82, leaf, leaf_bright),
            ];
            for (y_frac, r_mul, h_frac, lobes, droop, yaw_off, inner, outer) in tiers {
                batch.push_bough_tier(
                    base + Vec3::Y * (height * y_frac),
                    spread * r_mul,
                    height * h_frac,
                    lobes,
                    droop,
                    yaw + yaw_off,
                    inner,
                    outer,
                );
            }
        }
        (TreeKind::Pine, TreeDetail::Far) => {
            let height = tree.height;
            batch.push_tapered_cylinder(
                base - Vec3::Y * 0.12,
                height * 0.40 + 0.12,
                tree.radius * 1.15,
                tree.radius * 0.55,
                5,
                rgba(PINE_BARK_ROOT),
                rgba(PINE_BARK),
            );
            batch.push_bough_tier(
                base + Vec3::Y * (height * 0.22),
                height * 0.28,
                height * 0.44,
                5,
                0.18,
                yaw,
                leaf_dark,
                leaf,
            );
            batch.push_bough_tier(
                base + Vec3::Y * (height * 0.50),
                height * 0.19,
                height * 0.50,
                5,
                0.12,
                yaw + 0.5,
                leaf,
                leaf_bright,
            );
        }
        (TreeKind::Birch, TreeDetail::Near) => {
            let height = tree.height;
            // Dark root collar + gently leaning tapered white-bark trunk.
            batch.push_tapered_cylinder(
                base - Vec3::Y * 0.14,
                height * 0.14 + 0.14,
                tree.radius * 1.42,
                tree.radius,
                7,
                rgba(BIRCH_ROOT),
                rgba(BIRCH_BARK),
            );
            batch.push_tapered_cylinder(
                base + Vec3::Y * (height * 0.14),
                height * 0.50,
                tree.radius,
                tree.radius * 0.55,
                7,
                rgba(BIRCH_BARK),
                rgba(BIRCH_BARK),
            );
            let fork = base + Vec3::Y * (height * 0.50);
            let b_dirs = [
                (yaw + 0.3, height * 0.14, height * 0.21),
                (yaw + 2.4, height * 0.12, height * 0.18),
                (yaw + 4.4, height * 0.11, height * 0.22),
            ];
            for (angle, reach, rise) in b_dirs {
                let tip = fork + Vec3::new(angle.cos() * reach, rise, angle.sin() * reach);
                batch.push_branch(fork, tip, tree.radius * 0.46, tree.radius * 0.18, 5, rgba(BIRCH_BARK));
            }
            // Five layered asymmetric crown clusters with dark core + sunlit upper lobes.
            let crown = base + Vec3::Y * (height * 0.70);
            batch.push_jagged_blob(
                crown,
                Vec3::new(height * 0.19, height * 0.16, height * 0.18),
                yaw,
                7,
                4,
                0.16,
                leaf,
            );
            batch.push_jagged_blob(
                crown + Vec3::new(yaw.cos() * height * 0.12, height * 0.08, yaw.sin() * height * 0.12),
                Vec3::new(height * 0.13, height * 0.12, height * 0.12),
                yaw + 0.7,
                6,
                3,
                0.18,
                leaf_bright,
            );
            batch.push_jagged_blob(
                crown + Vec3::new(-yaw.cos() * height * 0.11, height * 0.03, -yaw.sin() * height * 0.10),
                Vec3::new(height * 0.12, height * 0.11, height * 0.13),
                yaw - 0.5,
                6,
                3,
                0.18,
                leaf_dark,
            );
            batch.push_jagged_blob(
                crown + Vec3::new(-yaw.sin() * height * 0.09, -height * 0.04, yaw.cos() * height * 0.09),
                Vec3::new(height * 0.11, height * 0.10, height * 0.11),
                yaw + 1.4,
                6,
                3,
                0.16,
                leaf,
            );
            batch.push_jagged_blob(
                crown + Vec3::Y * (height * 0.15),
                Vec3::new(height * 0.10, height * 0.11, height * 0.10),
                yaw + 2.1,
                6,
                3,
                0.14,
                leaf_bright,
            );
        }
        (TreeKind::Birch, TreeDetail::Far) => {
            let height = tree.height;
            batch.push_tapered_cylinder(
                base - Vec3::Y * 0.12,
                height * 0.58 + 0.12,
                tree.radius * 1.15,
                tree.radius * 0.55,
                5,
                rgba(BIRCH_ROOT),
                rgba(BIRCH_BARK),
            );
            let crown = base + Vec3::Y * (height * 0.70);
            batch.push_jagged_blob(
                crown,
                Vec3::new(height * 0.19, height * 0.16, height * 0.19),
                yaw,
                6,
                3,
                0.14,
                leaf,
            );
            batch.push_jagged_blob(
                crown + Vec3::new(height * 0.09, height * 0.09, -height * 0.04),
                Vec3::new(height * 0.12, height * 0.12, height * 0.12),
                yaw + 0.7,
                5,
                3,
                0.14,
                leaf_bright,
            );
        }
    }
}

fn spawn_forest(
    commands: &mut Commands,
    meshes: &mut ResMut<Assets<Mesh>>,
    materials: &mut ResMut<Assets<StandardMaterial>>,
    foliage_materials: &mut ResMut<Assets<FoliageSssMaterial>>,
    physics_world: &mut ResMut<PhysicsWorld>,
    asset_server: &AssetServer,
    map: &MapDescriptor,
    spawn_colliders: bool,
) {
    let terrain_size = map.terrain.as_ref().map(|t| t.size).unwrap_or(TERRAIN_SIZE);
    let chunk_total = TERRAIN_CHUNKS * TERRAIN_CHUNKS;
    let mut trees_by_chunk: Vec<Vec<&TreeInstance>> = vec![Vec::new(); chunk_total];
    for tree in &map.trees {
        trees_by_chunk[chunk_index(tree.position[0], tree.position[2], terrain_size)].push(tree);
    }

    // Each chunk's near/far batched geometry is independent. Build tree batches
    // in parallel on the compute pool, preserving per-chunk vertex order, then
    // attach rocks and colliders sequentially on the main thread.
    let mut chunk_batches: Vec<(VertexBatch, VertexBatch)> =
        ComputeTaskPool::get().scope(|scope| {
            for trees in &trees_by_chunk {
                scope.spawn(async move {
                    let mut near = VertexBatch::default();
                    let mut far = VertexBatch::default();
                    for tree in trees {
                        add_tree(&mut near, tree, TreeDetail::Near);
                        add_tree(&mut far, tree, TreeDetail::Far);
                    }
                    (near, far)
                });
            }
        });

    let mut collider_count = 0usize;

    for tree in &map.trees {
        if !spawn_colliders {
            continue;
        }

        let trunk_height = match tree.kind {
            TreeKind::Pine => tree.height * 0.38,
            TreeKind::Birch => tree.height * 0.62,
        };
        let center = Vec3::from_array(tree.position) + Vec3::Y * (trunk_height * 0.5);
        // Box colliders are substantially cheaper to shape-cast than cylinders
        // (which fall back to GJK/EPA) and a tree trunk is visually faceted
        // anyway. The square footprint is hidden by the bark.
        let trunk_radius = tree.radius * 1.15;
        let collider = ColliderBuilder::cuboid(trunk_radius, trunk_height * 0.5, trunk_radius)
            .translation(Vector3::new(center.x, center.y, center.z))
            .build();
        physics_world.colliders.insert(collider);
        collider_count += 1;
    }

    for rock in &map.rocks {
        let base = Vec3::from_array(rock.position);
        let yaw = rock.yaw_deg.to_radians();
        let color = rgba(rock.color_rgb);
        let chunk = chunk_index(rock.position[0], rock.position[2], terrain_size);
        chunk_batches[chunk].0.push_rock(
            base,
            rock.radius,
            rock.height,
            yaw,
            color,
        );
        // Keep simplified angular boulder silhouette in the far LOD batch so
        // rocks never pop out at the forest LOD transition.
        chunk_batches[chunk].1.push_jagged_blob(
            base + Vec3::Y * (rock.height * 0.40),
            Vec3::new(rock.radius, rock.height * 0.56, rock.radius * 0.86),
            yaw,
            5,
            3,
            0.22,
            color,
        );
        if !spawn_colliders {
            continue;
        }

        let center = base + Vec3::Y * (rock.height * 0.40);
        let collider = ColliderBuilder::ball(rock.radius * 0.75)
            .translation(Vector3::new(center.x, center.y, center.z))
            .build();
        physics_world.colliders.insert(collider);
        collider_count += 1;
    }

    // Near chunks use backlit subsurface scattering + Fresnel rim + valley mist
    // on top of the organic foliage/bark normal+ORM detail maps.
    let foliage_normal = load_linear_texture(asset_server, "textures/foliage_detail_normal.ktx2");
    let foliage_orm = load_linear_texture(asset_server, "textures/foliage_detail_orm.ktx2");
    let near_material = foliage_materials.add(FoliageSssMaterial {
        base: RenderClass::Foliage.material(StandardMaterial {
            base_color: Color::WHITE,
            perceptual_roughness: 1.0,
            metallic: 0.0,
            normal_map_texture: Some(foliage_normal),
            metallic_roughness_texture: Some(foliage_orm.clone()),
            occlusion_texture: Some(foliage_orm),
            ..default()
        }),
        extension: FoliageSssExt {
            data: FoliageSssUniform {
                sss_color: Vec4::new(0.72, 0.96, 0.34, 0.58),
                params: Vec4::new(
                    map.water_level.unwrap_or(-100.0),
                    if map.water_level.is_some() { 0.0038 } else { 0.0014 },
                    0.26,
                    0.42,
                ),
            },
        },
    });
    let far_material = materials.add(RenderClass::FoliageFar.material(StandardMaterial {
        base_color: Color::WHITE,
        perceptual_roughness: 0.88,
        metallic: 0.0,
        ..default()
    }));

    let tuning = render_tuning();
    let chunk_side = terrain_size / TERRAIN_CHUNKS as f32;
    let terrain_half = terrain_size * 0.5;
    let mut near_chunks = 0usize;
    let mut far_chunks = 0usize;
    let mut near_vertices = 0usize;
    let mut near_triangles = 0usize;
    let mut far_vertices = 0usize;
    let mut far_triangles = 0usize;

    for (chunk, (mut near, mut far)) in chunk_batches.into_iter().enumerate() {
        let chunk_x = (chunk % TERRAIN_CHUNKS) as f32;
        let chunk_z = (chunk / TERRAIN_CHUNKS) as f32;
        let center = Vec3::new(
            -terrain_half + (chunk_x + 0.5) * chunk_side,
            0.0,
            -terrain_half + (chunk_z + 0.5) * chunk_side,
        );
        let chunk_transform = Transform::from_translation(center);
        near.shift_xz(-center.x, -center.z);
        far.shift_xz(-center.x, -center.z);

        near_vertices += near.positions.len();
        near_triangles += near.indices.len() / 3;
        let near_entity = if !near.is_empty() {
            near_chunks += 1;
            let mut entity = commands.spawn(MaterialMeshBundle {
                mesh: meshes.add(near.into_mesh(true)),
                material: near_material.clone(),
                transform: chunk_transform,
                ..default()
            });
            RenderClass::Foliage.apply(&mut entity);
            Some(entity.id())
        } else {
            None
        };

        far_vertices += far.positions.len();
        far_triangles += far.indices.len() / 3;
        let far_entity = if !far.is_empty() {
            far_chunks += 1;
            let mut entity = commands.spawn(PbrBundle {
                mesh: meshes.add(far.into_mesh(false)),
                material: far_material.clone(),
                transform: chunk_transform,
                visibility: Visibility::Hidden,
                ..default()
            });
            RenderClass::FoliageFar.apply_visual(&mut entity);
            Some(entity.id())
        } else {
            None
        };

        if let (Some(near_entity), Some(far_entity)) = (near_entity, far_entity) {
            commands.entity(near_entity).insert(ForestChunkLod {
                far: far_entity,
                center,
                near_distance: tuning.forest_near_lod_distance,
                cull_distance: tuning.forest_cull_distance,
            });
        }
    }

    println!(
        "[MAP LOADER] Forest: {} trees, {} rocks, {}/{} near/far chunks, {} near verts / {} tris, {} far verts / {} tris, {} trunk/rock colliders.",
        map.trees.len(),
        map.rocks.len(),
        near_chunks,
        far_chunks,
        near_vertices,
        near_triangles,
        far_vertices,
        far_triangles,
        collider_count
    );
    if !spawn_colliders {
        println!("[MAP LOADER] Trunk/rock colliders disabled by FPS_SKIP_TREE_COLLIDERS.");
    }
}

fn spawn_glow_boxes(
    commands: &mut Commands,
    meshes: &mut ResMut<Assets<Mesh>>,
    materials: &mut ResMut<Assets<StandardMaterial>>,
    map: &MapDescriptor,
) {
    let mut batch = VertexBatch::default();
    for glow in &map.glow_boxes {
        let mut color = rgba(glow.color_rgb);
        // Unlit surfaces bypass lighting; >1 values let the in-shader
        // tonemapper bloom the emissive into a warm highlight.
        color[0] *= 1.8;
        color[1] *= 1.6;
        color[2] *= 1.4;
        batch.push_box(
            Vec3::from_array(glow.center),
            Vec3::from_array(glow.half_extents),
            Quat::IDENTITY,
            color,
        );
    }

    let material = materials.add(RenderClass::Emissive.material(StandardMaterial {
        base_color: Color::WHITE,
        ..default()
    }));
    let mut entity = commands.spawn(PbrBundle {
        mesh: meshes.add(batch.into_mesh(false)),
        material,
        ..default()
    });
    RenderClass::Emissive.apply(&mut entity);

    println!(
        "[MAP LOADER] Emissive details: {} boxes merged into 1 unlit mesh.",
        map.glow_boxes.len()
    );
}

/// Spawns two warm non-shadow-casting lantern lights at the firing pavilion
/// and cabin porch so key landmarks read warmly without extra shadow passes.
fn spawn_outpost_lantern_lights(commands: &mut Commands) {
    for (name, pos, intensity) in [
        ("Porch Lantern Light", Vec3::new(0.0, 2.52, -17.6), 200_000.0),
        ("Pavilion Lantern Light", Vec3::new(0.0, 2.68, -29.6), 180_000.0),
    ] {
        commands.spawn((
            PointLightBundle {
                point_light: PointLight {
                    color: Color::rgb(1.0, 0.74, 0.38),
                    intensity,
                    range: 11.0,
                    shadows_enabled: false,
                    ..default()
                },
                transform: Transform::from_translation(pos),
                ..default()
            },
            Name::new(name),
        ));
    }
}

// =============================================================================
// Sky dome
// =============================================================================

/// Builds the world-aligned gradient sky dome mesh. `sky_tint` multiplies the
/// base gradient (driven by the runtime Sky Color row) and `sun_tint` colors
/// the sun halo (driven by the sun color row). Exposed so runtime controls can
/// rebuild the dome when sun angles/colors change.
pub fn sky_dome_mesh(
    sun_direction: Vec3,
    sky_tint: [f32; 3],
    sun_tint: [f32; 3],
) -> Mesh {
    const SEGMENTS: u32 = 32;
    const RINGS: u32 = 16;

    let radius = SKY_DOME_RADIUS;
    let mut batch = VertexBatch::default();
    let ring_start = |ring: u32| 1 + (ring - 1) * (SEGMENTS + 1);
    let sky_tint = sky_tint.map(|c| c.max(0.0));
    let sun_tint = sun_tint.map(|c| c.max(0.0));

    // Top cap vertex.
    batch.push_vertex(
        Vec3::Y * radius,
        Vec3::Y,
        sky_color(Vec3::Y, sun_direction, sky_tint, sun_tint),
    );
    for ring in 1..RINGS {
        let phi = std::f32::consts::PI * ring as f32 / RINGS as f32;
        for segment in 0..=SEGMENTS {
            let theta = std::f32::consts::TAU * segment as f32 / SEGMENTS as f32;
            let direction = Vec3::new(
                phi.sin() * theta.cos(),
                phi.cos(),
                phi.sin() * theta.sin(),
            );
            batch.push_vertex(
                direction * radius,
                direction,
                sky_color(direction, sun_direction, sky_tint, sun_tint),
            );
        }
    }
    let bottom = batch.positions.len() as u32;
    batch.push_vertex(
        Vec3::NEG_Y * radius,
        Vec3::NEG_Y,
        sky_color(Vec3::NEG_Y, sun_direction, sky_tint, sun_tint),
    );

    // Top cap.
    for segment in 0..SEGMENTS {
        let p0 = ring_start(1) + segment;
        batch.indices.extend_from_slice(&[0, p0 + 1, p0]);
    }
    // Body rings.
    for ring in 1..RINGS - 1 {
        let current = ring_start(ring);
        let next = ring_start(ring + 1);
        for segment in 0..SEGMENTS {
            let a = current + segment;
            let b = a + 1;
            let c = next + segment;
            let d = c + 1;
            batch.indices.extend_from_slice(&[a, b, c, b, d, c]);
        }
    }
    // Bottom cap.
    let last = ring_start(RINGS - 1);
    for segment in 0..SEGMENTS {
        batch.indices
            .extend_from_slice(&[bottom, last + segment, last + segment + 1]);
    }
    batch.into_mesh(false)
}

/// World-aligned gradient sky dome. It is parented to nothing and follows the
/// camera position in `main::sys_follow_sky`, so the sun stays fixed in the
/// sky while the camera can move anywhere on the map.
pub fn spawn_sky_dome(
    commands: &mut Commands,
    meshes: &mut ResMut<Assets<Mesh>>,
    materials: &mut ResMut<Assets<StandardMaterial>>,
    sun_direction: Vec3,
) {
    let material = materials.add(RenderClass::Sky.material(StandardMaterial {
        base_color: Color::WHITE,
        ..default()
    }));
    let mut entity = commands.spawn(PbrBundle {
        mesh: meshes.add(sky_dome_mesh(sun_direction, [1.0; 3], [1.0; 3])),
        material,
        transform: Transform::from_xyz(0.0, 0.0, 0.0),
        ..default()
    });
    RenderClass::Sky.apply(&mut entity);
    entity.insert(SkyDome);
}

fn sky_color(
    direction: Vec3,
    sun_direction: Vec3,
    sky_tint: [f32; 3],
    sun_tint: [f32; 3],
) -> [f32; 4] {
    let zenith = Color::rgb(0.24, 0.46, 0.78).as_linear_rgba_f32();
    let horizon = Color::rgb(0.68, 0.80, 0.92).as_linear_rgba_f32();
    let ground = Color::rgb(0.34, 0.37, 0.33).as_linear_rgba_f32();
    let halo_tint = [
        1.0 * sun_tint[0],
        0.85 * sun_tint[1],
        0.60 * sun_tint[2],
    ];

    let up = direction.y.clamp(-1.0, 1.0);
    let base = if up >= 0.0 {
        lerp_rgba(horizon, zenith, smoothstep(0.0, 0.65, up))
    } else {
        lerp_rgba(horizon, ground, smoothstep(0.0, 0.35, -up))
    };

    let alignment = direction.dot(sun_direction).clamp(0.0, 1.0);
    let halo = alignment.powf(8.0) * 0.18
        + alignment.powf(64.0) * 0.35
        + alignment.powf(1024.0) * 1.5;

    [
        base[0] * sky_tint[0] + halo_tint[0] * halo,
        base[1] * sky_tint[1] + halo_tint[1] * halo,
        base[2] * sky_tint[2] + halo_tint[2] * halo,
        1.0,
    ]
}
