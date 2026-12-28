//! Data-Driven Map Definition and Level Schema.
//!
//! Defines pure serializable geometry and entity descriptors independent of
//! rendering backends, allowing levels to be loaded by both visual clients and
//! headless physics/rollback servers.

use glam::Vec3;
use serde::{Serialize, Deserialize};

/// Side length of the playable terrain in metres.
pub const TERRAIN_SIZE: f32 = 160.0;
/// Height samples per side. 129 -> 1.25 m spacing, 32k triangles total.
pub const TERRAIN_RESOLUTION: u32 = 129;
/// Centre of the cabin clearing. Terrain is flattened around it.
pub const HOME_CENTER: [f32; 3] = [0.0, 0.0, -10.0];
/// Terrain is perfectly flat within this radius of [`HOME_CENTER`] so the
/// cabin, watchtower, shooting lane, and firing pavilion sit level at y = 0.
pub const HOME_FLAT_RADIUS: f32 = 25.5;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MapDescriptor {
    pub name: String,
    pub ambient_color: [f32; 3],
    pub ambient_brightness: f32,
    pub player_spawns: Vec<SpawnPoint>,
    pub static_boxes: Vec<StaticBox>,
    pub ramps: Vec<RampGeometry>,
    pub staircases: Vec<StairsGeometry>,
    pub pillars: Vec<PillarGeometry>,
    /// Optional heightfield terrain. Renderer chunks it spatially.
    #[serde(default)]
    pub terrain: Option<TerrainDescriptor>,
    /// Deterministically scattered trees (rendered as merged chunk meshes).
    #[serde(default)]
    pub trees: Vec<TreeInstance>,
    /// Low-poly boulders scattered through the forest.
    #[serde(default)]
    pub rocks: Vec<RockInstance>,
    /// Small unlit/emissive boxes (windows, lanterns, fireplace).
    #[serde(default)]
    pub glow_boxes: Vec<GlowBox>,
    /// Data-driven placed `.fpsmesh` props so levels can be authored and saved cleanly.
    #[serde(default)]
    pub placed_props: Vec<PlacedPropDescriptor>,
    /// Shooting-range / combat target placements.
    #[serde(default)]
    pub combat_targets: Vec<TargetSpawnDescriptor>,
    /// Optional water surface Y elevation for planar-reflected rivers/lakes.
    #[serde(default)]
    pub water_level: Option<f32>,
    /// Ordered offroad trail loop waypoints (used for gravel texturing & signs).
    #[serde(default)]
    pub trail_waypoints: Vec<[f32; 3]>,
    /// Wet mud bog patches `(center_x, center_z, radius)`.
    #[serde(default)]
    pub mud_zones: Vec<[f32; 3]>,
    /// Animated campfires `[x, y, z]` (HDR flame + embers + warm dynamic light).
    #[serde(default)]
    pub campfires: Vec<[f32; 3]>,
    /// Offroad checkpoint gates around the course.
    #[serde(default)]
    pub checkpoints: Vec<CheckpointDescriptor>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointDescriptor {
    pub name: String,
    pub position: [f32; 3],
    pub radius: f32,
    pub yaw_deg: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlacedPropDescriptor {
    pub name: String,
    pub asset_path: String,
    pub position: [f32; 3],
    #[serde(default)]
    pub rotation_euler_deg: [f32; 3],
    #[serde(default = "default_one_scale")]
    pub scale: [f32; 3],
    #[serde(default = "default_render_class")]
    pub render_class: String,
    #[serde(default = "default_true")]
    pub collide: bool,
}

fn default_one_scale() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}
fn default_render_class() -> String {
    "Prop".to_string()
}
fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TargetSpawnDescriptor {
    pub name: String,
    pub position: [f32; 3],
    #[serde(default)]
    pub patrol_axis: [f32; 3],
    #[serde(default)]
    pub patrol_amplitude: f32,
    #[serde(default)]
    pub patrol_speed: f32,
    #[serde(default = "default_target_health")]
    pub max_health: f32,
    #[serde(default = "default_target_points")]
    pub points: u32,
}

fn default_target_health() -> f32 {
    100.0
}
fn default_target_points() -> u32 {
    100
}

/// A deterministic heightfield. `heights` is row-major: `z * resolution + x`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TerrainDescriptor {
    pub size: f32,
    pub resolution: u32,
    pub heights: Vec<f32>,
    pub grass_color: [f32; 3],
    pub grass_dark_color: [f32; 3],
    pub dirt_color: [f32; 3],
    pub rock_color: [f32; 3],
    pub roughness: f32,
}

impl TerrainDescriptor {
    /// Builds the fixed "Pine Hollow" heightfield. No time/rand dependency, so
    /// every peer and the editor generate identical colliders.
    pub fn generate() -> Self {
        let resolution = TERRAIN_RESOLUTION;
        let step = TERRAIN_SIZE / (resolution - 1) as f32;
        let half = TERRAIN_SIZE * 0.5;
        let mut heights = Vec::with_capacity((resolution * resolution) as usize);
        for iz in 0..resolution {
            let z = -half + iz as f32 * step;
            for ix in 0..resolution {
                let x = -half + ix as f32 * step;
                heights.push(terrain_height(x, z));
            }
        }
        Self {
            size: TERRAIN_SIZE,
            resolution,
            heights,
            grass_color: [0.30, 0.45, 0.20],
            grass_dark_color: [0.18, 0.29, 0.11],
            dirt_color: [0.48, 0.38, 0.25],
            rock_color: [0.44, 0.44, 0.42],
            roughness: 0.95,
        }
    }

    pub fn half_size(&self) -> f32 {
        self.size * 0.5
    }

    /// Bilinear sample of the *rendered* heightfield (not the analytic
    /// function), so props sit on the visible surface.
    pub fn sample_height(&self, x: f32, z: f32) -> f32 {
        let res = self.resolution.max(2);
        let step = self.size / (res - 1) as f32;
        let half = self.half_size();
        let fx = ((x + half) / step).clamp(0.0, (res - 1) as f32);
        let fz = ((z + half) / step).clamp(0.0, (res - 1) as f32);
        let x0 = fx.floor() as u32;
        let z0 = fz.floor() as u32;
        let x1 = (x0 + 1).min(res - 1);
        let z1 = (z0 + 1).min(res - 1);
        let tx = fx - x0 as f32;
        let tz = fz - z0 as f32;
        let at = |ix: u32, iz: u32| self.heights[(iz * res + ix) as usize];
        let a = at(x0, z0);
        let b = at(x1, z0);
        let c = at(x0, z1);
        let d = at(x1, z1);
        let ab = a + (b - a) * tx;
        let cd = c + (d - c) * tx;
        ab + (cd - ab) * tz
    }

    /// Smooth-ish normal from central differences of the heightfield.
    pub fn normal_at(&self, x: f32, z: f32) -> [f32; 3] {
        let eps = self.size / (self.resolution.max(2) - 1) as f32;
        let hl = self.sample_height(x - eps, z);
        let hr = self.sample_height(x + eps, z);
        let hd = self.sample_height(x, z - eps);
        let hu = self.sample_height(x, z + eps);
        Vec3::new(hl - hr, 2.0 * eps, hd - hu)
            .normalize_or_zero()
            .to_array()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TreeKind {
    Pine,
    Birch,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TreeInstance {
    /// Base of the trunk (terrain surface).
    pub position: [f32; 3],
    pub height: f32,
    /// Trunk radius in metres.
    pub radius: f32,
    pub yaw_deg: f32,
    pub kind: TreeKind,
    pub leaf_color: [f32; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RockInstance {
    pub position: [f32; 3],
    pub radius: f32,
    pub height: f32,
    pub yaw_deg: f32,
    pub color_rgb: [f32; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GlowBox {
    pub center: [f32; 3],
    pub half_extents: [f32; 3],
    pub color_rgb: [f32; 3],
}

// ---------------------------------------------------------------------------
// Deterministic generation helpers
// ---------------------------------------------------------------------------

fn hash01(ix: i32, iz: i32, seed: u32) -> f32 {
    let mut h = (ix as u32)
        .wrapping_mul(0x8da6_b343)
        ^ (iz as u32).wrapping_mul(0xd816_3841)
        ^ seed;
    h ^= h >> 13;
    h = h.wrapping_mul(0x5bd1_e995);
    h ^= h >> 15;
    (h & 0x00ff_ffff) as f32 / 16_777_215.0
}

fn smoothstep01(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    smoothstep01((x - edge0) / (edge1 - edge0))
}

fn value_noise(x: f32, z: f32, seed: u32) -> f32 {
    let x0 = x.floor();
    let z0 = z.floor();
    let tx = smoothstep01(x - x0);
    let tz = smoothstep01(z - z0);
    let ix = x0 as i32;
    let iz = z0 as i32;
    let a = hash01(ix, iz, seed);
    let b = hash01(ix + 1, iz, seed);
    let c = hash01(ix, iz + 1, seed);
    let d = hash01(ix + 1, iz + 1, seed);
    let ab = a + (b - a) * tx;
    let cd = c + (d - c) * tx;
    ab + (cd - ab) * tz
}

/// Rolling forest floor plus a rocky ridge around the map edge. The cabin
/// clearing is flattened so the house, porch and spawn are exactly at y = 0.
fn terrain_height(x: f32, z: f32) -> f32 {
    let rolling = (value_noise(x * 0.035, z * 0.035, 11) - 0.5) * 5.0
        + (value_noise(x * 0.10, z * 0.10, 29) - 0.5) * 1.2;
    let radius = (x * x + z * z).sqrt();
    let ridge = smoothstep(52.0, 84.0, radius)
        * (10.0 + value_noise(x * 0.02, z * 0.02, 47) * 14.0);
    let dx = x - HOME_CENTER[0];
    let dz = z - HOME_CENTER[2];
    let clearing = 1.0 - smoothstep(HOME_FLAT_RADIUS, 34.0, (dx * dx + dz * dz).sqrt());
    (rolling + ridge) * (1.0 - clearing)
}

fn next_u32(state: &mut u32) -> u32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    x
}

fn rand_range(state: &mut u32, min: f32, max: f32) -> f32 {
    let t = next_u32(state) as f32 / u32::MAX as f32;
    min + (max - min) * t
}

fn generate_forest(terrain: &TerrainDescriptor) -> Vec<TreeInstance> {
    let mut trees: Vec<TreeInstance> = Vec::with_capacity(220);
    let mut state = 0xC0FF_EE12u32;
    let mut attempts = 0;
    // Trees fill an annulus around the clearing. Sampling in polar space with
    // sqrt(radius) correction keeps density uniform instead of clumping at the
    // centre, which otherwise leaves a visible empty band at the treeline.
    while trees.len() < 200 && attempts < 12_000 {
        attempts += 1;
        let angle = rand_range(&mut state, 0.0, std::f32::consts::TAU);
        let radius = 31.0 + rand_range(&mut state, 0.0, 1.0).sqrt() * 35.0;
        let x = HOME_CENTER[0] + angle.cos() * radius;
        let z = HOME_CENTER[2] + angle.sin() * radius;
        if trees.iter().any(|tree| {
            let dx = tree.position[0] - x;
            let dz = tree.position[2] - z;
            dx * dx + dz * dz < 3.2 * 3.2
        }) {
            continue;
        }
        let normal = terrain.normal_at(x, z);
        if normal[1] < 0.55 {
            continue;
        }
        let y = terrain.sample_height(x, z);
        let kind = if next_u32(&mut state) % 100 < 78 {
            TreeKind::Pine
        } else {
            TreeKind::Birch
        };
        let (height, radius, leaf_color) = match kind {
            TreeKind::Pine => (
                rand_range(&mut state, 6.5, 10.5),
                rand_range(&mut state, 0.22, 0.38),
                [
                    rand_range(&mut state, 0.13, 0.20),
                    rand_range(&mut state, 0.28, 0.38),
                    rand_range(&mut state, 0.13, 0.18),
                ],
            ),
            TreeKind::Birch => (
                rand_range(&mut state, 5.0, 7.5),
                rand_range(&mut state, 0.14, 0.22),
                [
                    rand_range(&mut state, 0.26, 0.34),
                    rand_range(&mut state, 0.40, 0.50),
                    rand_range(&mut state, 0.16, 0.24),
                ],
            ),
        };
        trees.push(TreeInstance {
            position: [x, y, z],
            height,
            radius,
            yaw_deg: rand_range(&mut state, 0.0, 360.0),
            kind,
            leaf_color,
        });
    }
    trees
}

fn generate_rocks(terrain: &TerrainDescriptor) -> Vec<RockInstance> {
    let mut rocks: Vec<RockInstance> = Vec::with_capacity(24);
    let mut state = 0xB01D_1234u32;
    let mut attempts = 0;
    while rocks.len() < 18 && attempts < 3000 {
        attempts += 1;
        let angle = rand_range(&mut state, 0.0, std::f32::consts::TAU);
        let radius = 28.0 + rand_range(&mut state, 0.0, 1.0).sqrt() * 36.0;
        let x = HOME_CENTER[0] + angle.cos() * radius;
        let z = HOME_CENTER[2] + angle.sin() * radius;
        let radius = rand_range(&mut state, 0.55, 1.8);
        let height = rand_range(&mut state, 0.4, 1.3);
        let y = terrain.sample_height(x, z);
        rocks.push(RockInstance {
            position: [x, y, z],
            radius,
            height,
            yaw_deg: rand_range(&mut state, 0.0, 360.0),
            color_rgb: [
                rand_range(&mut state, 0.30, 0.42),
                rand_range(&mut state, 0.31, 0.43),
                rand_range(&mut state, 0.29, 0.40),
            ],
        });
    }
    rocks
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpawnPoint {
    pub position: [f32; 3],
    pub yaw_deg: f32,
    pub team_id: u8,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StaticBox {
    pub name: String,
    pub center: [f32; 3],
    pub half_extents: [f32; 3],
    pub rotation_y_deg: f32,
    pub color_rgb: [f32; 3],
    pub roughness: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RampGeometry {
    pub name: String,
    pub center: [f32; 3],
    pub size: [f32; 3], // width (X), thickness (Y), length (Z)
    pub pitch_deg: f32, // Slope angle in degrees
    pub yaw_deg: f32,
    pub color_rgb: [f32; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StairsGeometry {
    pub name: String,
    pub start: [f32; 3],
    pub step_count: u32,
    pub step_width: f32,
    pub step_depth: f32,
    pub step_height: f32,
    pub direction_yaw_deg: f32,
    pub color_rgb: [f32; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PillarGeometry {
    pub name: String,
    pub center: [f32; 3],
    pub radius: f32,
    pub half_height: f32,
    pub color_rgb: [f32; 3],
}

/// Hard limits enforced by [`MapDescriptor::validate`] before a JSON map is
/// accepted by the loader. They guarantee the renderer/physics spawn pass and
/// the rollback snapshot capacities (64 combat targets) cannot be overrun.
const MAX_TERRAIN_RESOLUTION: u32 = 1025;
const MAX_MAP_ENTITIES: usize = 100_000;
const MAX_MAP_COMBAT_TARGETS: usize = 64;
const MAX_COORDINATE: f32 = 100_000.0;

fn check_finite(value: f32, field: &str) -> Result<(), String> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(format!("{field} must be finite"))
    }
}

fn check_vec3(value: [f32; 3], field: &str) -> Result<(), String> {
    for (axis, component) in value.iter().enumerate() {
        if !component.is_finite() {
            return Err(format!("{field}[{axis}] must be finite"));
        }
        if component.abs() > MAX_COORDINATE {
            return Err(format!("{field}[{axis}] exceeds {MAX_COORDINATE}"));
        }
    }
    Ok(())
}

impl MapDescriptor {
    /// Constructs "Redwood Creek Canyon": a 320×320 m offroad driving map with
    /// ridged alpine cliffs, a carved creek & reflective alpine lake, shallow
    /// rocky creek ford, wide timber gorge bridge, wet mud bog switchbacks,
    /// double-crest jump straight, trailhead outpost camp with HDR campfire,
    /// overlook cabin/watchtower, 8 checkpoint gates, 320 trees, 52 angular
    /// boulders, and 18 v3 textured props.
    pub fn offroad_canyon() -> Self {
        const SIZE: f32 = 320.0;
        const RES: u32 = 193; // 192 cells = 8 × 24 exact chunks
        const WATER_LEVEL: f32 = -0.20;

        // Closed offroad trail loop (clockwise in XZ, facing +Z from start).
        let waypoints_xz: &[[f32; 2]] = &[
            [0.0, -68.0],   // 0: Start/Finish flat outpost pad (+Z heading)
            [8.0, -38.0],   // 1: Dirt straight crest jump
            [30.0, -14.0],  // 2: East shore berm
            [30.0, 12.0],   // 3: Ford entry
            [20.0, 36.0],   // 4: Shallow sunlit lake/creek ford crossing
            [8.0, 62.0],    // 5: South pebble shore sweeper
            [-28.0, 64.0],  // 6: South bridge curve
            [-54.0, 48.0],  // 7: Timber bridge south ramp
            [-54.0, 4.0],   // 8: Timber bridge north exit
            [-68.0, -28.0], // 9: Wet mud bog switchback
            [-56.0, -62.0], // 10: Pine ridge overlook
            [-28.0, -76.0], // 11: Fast downhill return into start arch
        ];
        // Dense polyline for smooth height carving & dirt/gravel vertex coloring.
        let sample_loop_pt = |seg_idx: usize, t: f32| -> [f32; 2] {
            let n = waypoints_xz.len();
            let p0 = waypoints_xz[(seg_idx + n - 1) % n];
            let p1 = waypoints_xz[seg_idx];
            let p2 = waypoints_xz[(seg_idx + 1) % n];
            let p3 = waypoints_xz[(seg_idx + 2) % n];
            let t2 = t * t;
            let t3 = t2 * t;
            let cat = |a: f32, b: f32, c: f32, d: f32| {
                0.5 * ((2.0 * b)
                    + (-a + c) * t
                    + (2.0 * a - 5.0 * b + 4.0 * c - d) * t2
                    + (-a + 3.0 * b - 3.0 * c + d) * t3)
            };
            [
                cat(p0[0], p1[0], p2[0], p3[0]),
                cat(p0[1], p1[1], p2[1], p3[1]),
            ]
        };

        let mut dense_trail: Vec<[f32; 2]> = Vec::with_capacity(waypoints_xz.len() * 12);
        for seg in 0..waypoints_xz.len() {
            for s in 0..12 {
                dense_trail.push(sample_loop_pt(seg, s as f32 / 12.0));
            }
        }

        let mud_zones: Vec<[f32; 3]> = vec![
            [-68.0, -28.0, 14.0],
            [24.0, 26.0, 9.5],
        ];

        // Target height along the loop segment index so the course flows naturally
        // from flat start -> jump crest -> lake ford -> timber bridge -> mud bog -> ridge climb.
        let desired_loop_height = |x: f32, z: f32| -> f32 {
            // Creek ford shallow bed across east lake arm.
            let ford_dist = dist_to_seg2(x, z, 30.0, 12.0, 20.0, 36.0);
            if ford_dist < 10.0 && z > 2.0 && z < 48.0 {
                return -0.58;
            }
            // Start/Finish flat staging pad.
            let ds = ((x) * (x) + (z + 68.0) * (z + 68.0)).sqrt();
            if ds < 18.0 {
                return 2.6;
            }
            // Crest jump roller on opening straight.
            let jc = ((x - 4.0).powi(2) + (z + 43.0).powi(2)).sqrt();
            if jc < 14.0 {
                return 2.6 + (1.0 - smoothstep01(jc / 14.0)) * 2.1;
            }
            // Bridge abutment banks matching deck y = 2.4.
            let db_s = ((x + 54.0).powi(2) + (z - 46.0).powi(2)).sqrt();
            let db_n = ((x + 54.0).powi(2) + (z - 6.0).powi(2)).sqrt();
            if db_s < 14.0 || db_n < 14.0 {
                return 2.35;
            }
            // Mud bog basin.
            let dm = ((x + 68.0).powi(2) + (z + 28.0).powi(2)).sqrt();
            if dm < 15.0 {
                return 0.75;
            }
            // Pine ridge overlook climb.
            let dr = ((x + 56.0).powi(2) + (z + 62.0).powi(2)).sqrt();
            if dr < 24.0 {
                return 4.8;
            }
            2.15 + ((z * 0.03 + x * 0.02).sin()) * 0.65
        };

        let nearest_trail_dist = |x: f32, z: f32| -> f32 {
            let mut best = f32::MAX;
            for i in 0..dense_trail.len() {
                let a = dense_trail[i];
                let b = dense_trail[(i + 1) % dense_trail.len()];
                let d = dist_to_seg2(x, z, a[0], a[1], b[0], b[1]);
                if d < best {
                    best = d;
                }
            }
            best
        };

        // Flowing canyon river centerline from NE mountains -> central lake -> W gorge.
        let river_dist = |x: f32, z: f32| -> f32 {
            let d1 = dist_to_seg2(x, z, 150.0, 96.0, 74.0, 56.0);
            let d2 = dist_to_seg2(x, z, 74.0, 56.0, 26.0, 32.0);
            let d3 = dist_to_seg2(x, z, -40.0, 26.0, -96.0, 20.0);
            let d4 = dist_to_seg2(x, z, -96.0, 20.0, -158.0, 4.0);
            d1.min(d2).min(d3).min(d4)
        };

        // Ridged multifractal + multi-octave FBM canyon terrain height function.
        let canyon_height = |x: f32, z: f32| -> f32 {
            let fbm = (value_noise(x * 0.018, z * 0.018, 101) - 0.5) * 9.5
                + (value_noise(x * 0.045, z * 0.045, 211) - 0.5) * 3.4
                + (value_noise(x * 0.11, z * 0.11, 307) - 0.5) * 1.1;
            let ridged_raw = 1.0 - (value_noise(x * 0.016, z * 0.016, 409) * 2.0 - 1.0).abs();
            let ridged = ridged_raw * ridged_raw;
            let dist_origin = (x * x + z * z).sqrt();
            let rim = smoothstep(82.0, 154.0, dist_origin) * (18.0 + ridged * 34.0);
            let mut h = 3.1 + fbm + rim;

            // Blend trail corridor cleanly so vehicle handles jumps/berms smoothly.
            let t_dist = nearest_trail_dist(x, z);
            // Exclude timber bridge span over the west river channel from terrain raising.
            let on_bridge_gap = x > -62.0 && x < -46.0 && z > 12.0 && z < 40.0;
            if !on_bridge_gap {
                let target = desired_loop_height(x, z);
                let blend = 1.0 - smoothstep(4.8, 12.5, t_dist);
                h = h + (target - h) * blend;
            }

            // Carve incoming NE stream and outgoing W gorge under timber bridge.
            let r_d = river_dist(x, z);
            if r_d < 16.0 {
                let ch_blend = 1.0 - smoothstep(5.5, 15.5, r_d);
                let ch_bed = -2.8 + (value_noise(x * 0.2, z * 0.2, 509) - 0.5) * 0.45;
                h = h + (ch_bed - h) * ch_blend;
            }

            // Carve central alpine lake basin.
            let lx = (x + 6.0) / 42.0;
            let lz = (z - 26.0) / 28.0;
            let lake_r = (lx * lx + lz * lz).sqrt();
            if lake_r < 1.25 {
                let bed_blend = 1.0 - smoothstep(0.45, 1.22, lake_r);
                let target_bed = -3.8; // deep center for clear depth fade
                h = h + (target_bed - h) * bed_blend;
            }

            // Raise shallow rocky ford shelf across east lake arm so the 4x4
            // splashes through ~0.38m water with crisp caustics & zero drowning.
            let ford_d = dist_to_seg2(x, z, 30.0, 12.0, 20.0, 36.0);
            if ford_d < 11.5 {
                let ford_blend = 1.0 - smoothstep(4.5, 11.5, ford_d);
                let ford_bed = -0.58 + (value_noise(x * 0.25, z * 0.25, 613) - 0.5) * 0.14;
                h = h + (ford_bed - h) * ford_blend;
            }

            // Flatten trailhead camp & overlook outpost pads.
            let camp_d = ((x - 0.0).powi(2) + (z + 68.0).powi(2)).sqrt();
            let camp_b = 1.0 - smoothstep(14.0, 23.0, camp_d);
            h = h + (2.6 - h) * camp_b;

            let cabin_d = ((x + 18.0).powi(2) + (z + 44.0).powi(2)).sqrt();
            let cabin_b = 1.0 - smoothstep(8.0, 15.0, cabin_d);
            h = h + (3.4 - h) * cabin_b;

            h
        };

        let step = SIZE / (RES - 1) as f32;
        let half = SIZE * 0.5;
        let mut heights = Vec::with_capacity((RES * RES) as usize);
        for iz in 0..RES {
            let z = -half + iz as f32 * step;
            for ix in 0..RES {
                let x = -half + ix as f32 * step;
                heights.push(canyon_height(x, z));
            }
        }
        let terrain = TerrainDescriptor {
            size: SIZE,
            resolution: RES,
            heights,
            grass_color: [0.28, 0.43, 0.19],
            grass_dark_color: [0.16, 0.27, 0.10],
            dirt_color: [0.49, 0.36, 0.23],
            rock_color: [0.43, 0.42, 0.40],
            roughness: 0.96,
        };

        // Scatter 320 pines & birches well clear of trail, water, bridge, and camp.
        let mut trees = Vec::with_capacity(320);
        let mut state = 0xD1A7_E955u32;
        let mut attempts = 0;
        while trees.len() < 320 && attempts < 28_000 {
            attempts += 1;
            let x = rand_range(&mut state, -142.0, 142.0);
            let z = rand_range(&mut state, -142.0, 142.0);
            let y = terrain.sample_height(x, z);
            if y < WATER_LEVEL + 0.55 || y > 26.0 {
                continue;
            }
            if terrain.normal_at(x, z)[1] < 0.60 {
                continue;
            }
            if nearest_trail_dist(x, z) < 9.5 {
                continue;
            }
            // Keep camp/cabin/bridge clear.
            if (x.abs() < 28.0 && z > -86.0 && z < -32.0)
                || (x > -66.0 && x < -42.0 && z > -4.0 && z < 56.0)
            {
                continue;
            }
            if trees.iter().any(|t: &TreeInstance| {
                (t.position[0] - x).powi(2) + (t.position[2] - z).powi(2) < 4.2 * 4.2
            }) {
                continue;
            }
            let kind = if next_u32(&mut state) % 100 < 76 {
                TreeKind::Pine
            } else {
                TreeKind::Birch
            };
            let (height, radius, leaf_color) = match kind {
                TreeKind::Pine => (
                    rand_range(&mut state, 7.5, 13.5),
                    rand_range(&mut state, 0.24, 0.42),
                    [
                        rand_range(&mut state, 0.12, 0.19),
                        rand_range(&mut state, 0.27, 0.37),
                        rand_range(&mut state, 0.12, 0.17),
                    ],
                ),
                TreeKind::Birch => (
                    rand_range(&mut state, 5.5, 8.8),
                    rand_range(&mut state, 0.15, 0.24),
                    [
                        rand_range(&mut state, 0.32, 0.48),
                        rand_range(&mut state, 0.42, 0.52),
                        rand_range(&mut state, 0.14, 0.22),
                    ],
                ),
            };
            trees.push(TreeInstance {
                position: [x, y, z],
                height,
                radius,
                yaw_deg: rand_range(&mut state, 0.0, 360.0),
                kind,
                leaf_color,
            });
        }

        // Scatter 52 boulders along shorelines, creek banks, and canyon ridges.
        let mut rocks = Vec::with_capacity(52);
        attempts = 0;
        while rocks.len() < 52 && attempts < 6000 {
            attempts += 1;
            let x = rand_range(&mut state, -135.0, 135.0);
            let z = rand_range(&mut state, -135.0, 135.0);
            let y = terrain.sample_height(x, z);
            if y < WATER_LEVEL - 0.65 || nearest_trail_dist(x, z) < 7.5 {
                continue;
            }
            if x.abs() < 20.0 && z > -82.0 && z < -54.0 {
                continue;
            }
            rocks.push(RockInstance {
                position: [x, y, z],
                radius: rand_range(&mut state, 0.85, 2.7),
                height: rand_range(&mut state, 0.65, 2.1),
                yaw_deg: rand_range(&mut state, 0.0, 360.0),
                color_rgb: [
                    rand_range(&mut state, 0.31, 0.44),
                    rand_range(&mut state, 0.30, 0.42),
                    rand_range(&mut state, 0.28, 0.39),
                ],
            });
        }

        let start_y = terrain.sample_height(0.0, -68.0);
        let mut map = Self {
            name: "Redwood Creek Canyon".to_string(),
            ambient_color: [1.0, 0.91, 0.78], // warm golden late-afternoon sun
            ambient_brightness: 15500.0,
            player_spawns: vec![SpawnPoint {
                position: [0.0, start_y + 1.05, -68.0],
                yaw_deg: 0.0, // +Z toward lake, ford, bridge & canyon ridge
                team_id: 0,
            }],
            static_boxes: Vec::new(),
            ramps: Vec::new(),
            staircases: Vec::new(),
            pillars: Vec::new(),
            terrain: Some(terrain),
            trees,
            rocks,
            glow_boxes: Vec::new(),
            placed_props: vec![
                // Start camp / pit area props
                PlacedPropDescriptor { name: "Pit Crate A".into(), asset_path: "models/demo_crate.fpsmesh".into(), position: [-6.8, 0.0, -64.5], rotation_euler_deg: [0.0, 14.0, 0.0], scale: [1.1, 1.1, 1.1], render_class: "Prop".into(), collide: true },
                PlacedPropDescriptor { name: "Pit Crate B".into(), asset_path: "models/demo_crate.fpsmesh".into(), position: [-6.7, 0.715, -64.55], rotation_euler_deg: [0.0, -18.0, 0.0], scale: [0.95, 0.95, 0.95], render_class: "Prop".into(), collide: true },
                PlacedPropDescriptor { name: "Pit Barrel A".into(), asset_path: "models/range_barrel.fpsmesh".into(), position: [6.8, 0.0, -65.0], rotation_euler_deg: [0.0, 0.0, 0.0], scale: [1.0, 1.0, 1.0], render_class: "Prop".into(), collide: true },
                PlacedPropDescriptor { name: "Pit Barrel B".into(), asset_path: "models/range_barrel.fpsmesh".into(), position: [7.6, 0.0, -64.2], rotation_euler_deg: [0.0, 40.0, 0.0], scale: [1.0, 1.0, 1.0], render_class: "Prop".into(), collide: true },
                PlacedPropDescriptor { name: "Pit Barrier West".into(), asset_path: "models/concrete_barrier.fpsmesh".into(), position: [-6.6, 0.0, -59.0], rotation_euler_deg: [0.0, 82.0, 0.0], scale: [1.0, 1.0, 1.0], render_class: "Prop".into(), collide: true },
                PlacedPropDescriptor { name: "Pit Barrier East".into(), asset_path: "models/concrete_barrier.fpsmesh".into(), position: [6.8, 0.0, -59.0], rotation_euler_deg: [0.0, 96.0, 0.0], scale: [1.0, 1.0, 1.0], render_class: "Prop".into(), collide: true },
                PlacedPropDescriptor { name: "Camp Sandbags".into(), asset_path: "models/sandbag_wall.fpsmesh".into(), position: [-10.5, 0.0, -66.5], rotation_euler_deg: [0.0, 48.0, 0.0], scale: [1.0, 1.0, 1.0], render_class: "Prop".into(), collide: true },
                // Creek ford corner markers
                PlacedPropDescriptor { name: "Ford Barrier East".into(), asset_path: "models/concrete_barrier.fpsmesh".into(), position: [37.5, 0.0, 10.5], rotation_euler_deg: [0.0, 12.0, 0.0], scale: [1.0, 1.0, 1.0], render_class: "Prop".into(), collide: true },
                PlacedPropDescriptor { name: "Ford Barrel".into(), asset_path: "models/range_barrel.fpsmesh".into(), position: [36.2, 0.0, 13.0], rotation_euler_deg: [0.0, 0.0, 0.0], scale: [1.0, 1.0, 1.0], render_class: "Prop".into(), collide: true },
                // Bridge corner safety barriers
                PlacedPropDescriptor { name: "Bridge Barrier S".into(), asset_path: "models/concrete_barrier.fpsmesh".into(), position: [-47.8, 0.0, 45.5], rotation_euler_deg: [0.0, 90.0, 0.0], scale: [1.0, 1.0, 1.0], render_class: "Prop".into(), collide: true },
                PlacedPropDescriptor { name: "Bridge Barrier N".into(), asset_path: "models/concrete_barrier.fpsmesh".into(), position: [-60.2, 0.0, 7.5], rotation_euler_deg: [0.0, 90.0, 0.0], scale: [1.0, 1.0, 1.0], render_class: "Prop".into(), collide: true },
                // Mud bog & overlook props
                PlacedPropDescriptor { name: "Mud Crate".into(), asset_path: "models/demo_crate.fpsmesh".into(), position: [-78.5, 0.0, -28.0], rotation_euler_deg: [0.0, 24.0, 0.0], scale: [1.0, 1.0, 1.0], render_class: "Prop".into(), collide: true },
                PlacedPropDescriptor { name: "Overlook Sandbags".into(), asset_path: "models/sandbag_wall.fpsmesh".into(), position: [-47.5, 0.0, -64.0], rotation_euler_deg: [0.0, 128.0, 0.0], scale: [1.0, 1.0, 1.0], render_class: "Prop".into(), collide: true },
                PlacedPropDescriptor { name: "Overlook Fuel Drum".into(), asset_path: "models/range_barrel.fpsmesh".into(), position: [-21.5, 0.0, -45.5], rotation_euler_deg: [0.0, 0.0, 0.0], scale: [1.0, 1.0, 1.0], render_class: "Prop".into(), collide: true },
            ],
            combat_targets: Vec::new(),
            water_level: Some(WATER_LEVEL),
            trail_waypoints: dense_trail.iter().map(|p| [p[0], 0.0, p[1]]).collect(),
            mud_zones,
            campfires: vec![
                [9.5, 0.0, -61.5],    // Trailhead base camp campfire
                [-14.0, 0.0, -41.5],  // Lake-overlook cabin campfire
            ],
            checkpoints: vec![
                CheckpointDescriptor { name: "1 - Jump Crest".into(), position: [7.0, 0.0, -40.0], radius: 9.5, yaw_deg: 16.0 },
                CheckpointDescriptor { name: "2 - East Berm".into(), position: [30.0, 0.0, -14.0], radius: 9.5, yaw_deg: 18.0 },
                CheckpointDescriptor { name: "3 - Creek Ford Entry".into(), position: [29.0, 0.0, 12.0], radius: 10.5, yaw_deg: -20.0 },
                CheckpointDescriptor { name: "4 - Lake Crossing".into(), position: [20.0, 0.0, 36.0], radius: 11.0, yaw_deg: -24.0 },
                CheckpointDescriptor { name: "5 - South Shore".into(), position: [8.0, 0.0, 62.0], radius: 10.0, yaw_deg: -90.0 },
                CheckpointDescriptor { name: "6 - Timber Bridge".into(), position: [-54.0, 0.0, 26.0], radius: 9.0, yaw_deg: 180.0 },
                CheckpointDescriptor { name: "7 - Mud Bog".into(), position: [-68.0, 0.0, -28.0], radius: 11.5, yaw_deg: 165.0 },
                CheckpointDescriptor { name: "8 - Finish Gantry".into(), position: [0.0, 0.0, -66.0], radius: 10.0, yaw_deg: 0.0 },
            ],
        };

        // Ground props, campfires, and checkpoints accurately onto sampled terrain.
        if let Some(ref terrain) = map.terrain {
            for prop in &mut map.placed_props {
                prop.position[1] += terrain.sample_height(prop.position[0], prop.position[2]);
            }
            for fire in &mut map.campfires {
                fire[1] = terrain.sample_height(fire[0], fire[2]);
            }
            for cp in &mut map.checkpoints {
                cp.position[1] = terrain.sample_height(cp.position[0], cp.position[2]).max(WATER_LEVEL);
            }
        }
        // Build physical timber gantry, gorge bridge, camp shelter, and overlook cabin.
        build_offroad_structures(&mut map);
        map
    }

    /// Constructs "Pine Hollow": a rolling forest clearing with a timber cabin,
    /// covered firing-line outpost, tactical cover lane, flanking watchtower,
    /// and 6 visible/patrolling range targets facing the player on spawn.
    pub fn forest_home() -> Self {
        let terrain = TerrainDescriptor::generate();
        let trees = generate_forest(&terrain);
        let rocks = generate_rocks(&terrain);
        let mut map = Self {
            name: "Pine Hollow".to_string(),
            ambient_color: [1.0, 0.94, 0.86],
            ambient_brightness: 14500.0,
            player_spawns: vec![SpawnPoint {
                // Faces +Z directly down the firing lane toward the targets and cabin.
                position: [0.0, 1.0, -32.0],
                yaw_deg: 0.0,
                team_id: 0,
            }],
            static_boxes: Vec::new(),
            ramps: Vec::new(),
            staircases: Vec::new(),
            pillars: Vec::new(),
            terrain: Some(terrain),
            trees,
            rocks,
            glow_boxes: Vec::new(),
            placed_props: vec![
                // Firing line foreground framing
                PlacedPropDescriptor {
                    name: "Firing Line Crate Left".to_string(),
                    asset_path: "models/demo_crate.fpsmesh".to_string(),
                    position: [-4.6, 0.0, -28.8],
                    rotation_euler_deg: [0.0, 18.0, 0.0],
                    scale: [1.0, 1.0, 1.0],
                    render_class: "Prop".to_string(),
                    collide: true,
                },
                PlacedPropDescriptor {
                    name: "Firing Line Crate Top".to_string(),
                    asset_path: "models/demo_crate.fpsmesh".to_string(),
                    position: [-4.55, 0.652, -28.85],
                    rotation_euler_deg: [0.0, -12.0, 0.0],
                    scale: [0.92, 0.92, 0.92],
                    render_class: "Prop".to_string(),
                    collide: true,
                },
                PlacedPropDescriptor {
                    name: "Firing Line Barrel Right".to_string(),
                    asset_path: "models/range_barrel.fpsmesh".to_string(),
                    position: [4.8, 0.0, -28.6],
                    rotation_euler_deg: [0.0, 0.0, 0.0],
                    scale: [1.0, 1.0, 1.0],
                    render_class: "Prop".to_string(),
                    collide: true,
                },
                PlacedPropDescriptor {
                    name: "Firing Line Sandbags Left".to_string(),
                    asset_path: "models/sandbag_wall.fpsmesh".to_string(),
                    position: [-2.6, 0.0, -27.2],
                    rotation_euler_deg: [0.0, 8.0, 0.0],
                    scale: [1.0, 1.0, 1.0],
                    render_class: "Prop".to_string(),
                    collide: true,
                },
                PlacedPropDescriptor {
                    name: "Firing Line Sandbags Right".to_string(),
                    asset_path: "models/sandbag_wall.fpsmesh".to_string(),
                    position: [2.8, 0.0, -27.2],
                    rotation_euler_deg: [0.0, -8.0, 0.0],
                    scale: [1.0, 1.0, 1.0],
                    render_class: "Prop".to_string(),
                    collide: true,
                },
                // Mid-lane tactical cover (ADS peek & slide/sprint flanking)
                PlacedPropDescriptor {
                    name: "Mid Barrier West".to_string(),
                    asset_path: "models/concrete_barrier.fpsmesh".to_string(),
                    position: [-5.8, 0.0, -22.2],
                    rotation_euler_deg: [0.0, 14.0, 0.0],
                    scale: [1.0, 1.0, 1.0],
                    render_class: "Prop".to_string(),
                    collide: true,
                },
                PlacedPropDescriptor {
                    name: "Mid Barrier East".to_string(),
                    asset_path: "models/concrete_barrier.fpsmesh".to_string(),
                    position: [5.8, 0.0, -22.0],
                    rotation_euler_deg: [0.0, -14.0, 0.0],
                    scale: [1.0, 1.0, 1.0],
                    render_class: "Prop".to_string(),
                    collide: true,
                },
                PlacedPropDescriptor {
                    name: "Center Low Cover Crate".to_string(),
                    asset_path: "models/demo_crate.fpsmesh".to_string(),
                    position: [0.9, 0.0, -20.5],
                    rotation_euler_deg: [0.0, 32.0, 0.0],
                    scale: [1.1, 1.1, 1.1],
                    render_class: "Prop".to_string(),
                    collide: true,
                },
                PlacedPropDescriptor {
                    name: "Mid West Barrel".to_string(),
                    asset_path: "models/range_barrel.fpsmesh".to_string(),
                    position: [-7.6, 0.0, -21.2],
                    rotation_euler_deg: [0.0, 0.0, 0.0],
                    scale: [1.0, 1.0, 1.0],
                    render_class: "Prop".to_string(),
                    collide: true,
                },
                PlacedPropDescriptor {
                    name: "Mid East Barrel A".to_string(),
                    asset_path: "models/range_barrel.fpsmesh".to_string(),
                    position: [7.6, 0.0, -20.8],
                    rotation_euler_deg: [0.0, 0.0, 0.0],
                    scale: [1.0, 1.0, 1.0],
                    render_class: "Prop".to_string(),
                    collide: true,
                },
                PlacedPropDescriptor {
                    name: "Mid East Barrel B".to_string(),
                    asset_path: "models/range_barrel.fpsmesh".to_string(),
                    position: [8.25, 0.0, -20.2],
                    rotation_euler_deg: [0.0, 22.0, 0.0],
                    scale: [1.0, 1.0, 1.0],
                    render_class: "Prop".to_string(),
                    collide: true,
                },
                // Cabin yard & flank props
                PlacedPropDescriptor {
                    name: "Porch Supply Crate".to_string(),
                    asset_path: "models/demo_crate.fpsmesh".to_string(),
                    position: [4.2, 0.0, -16.8],
                    rotation_euler_deg: [0.0, -25.0, 0.0],
                    scale: [1.0, 1.0, 1.0],
                    render_class: "Prop".to_string(),
                    collide: true,
                },
                PlacedPropDescriptor {
                    name: "West Yard Sandbags".to_string(),
                    asset_path: "models/sandbag_wall.fpsmesh".to_string(),
                    position: [-8.8, 0.0, -16.0],
                    rotation_euler_deg: [0.0, 68.0, 0.0],
                    scale: [1.0, 1.0, 1.0],
                    render_class: "Prop".to_string(),
                    collide: true,
                },
                PlacedPropDescriptor {
                    name: "Tower Base Crate".to_string(),
                    asset_path: "models/demo_crate.fpsmesh".to_string(),
                    position: [9.2, 0.0, -13.0],
                    rotation_euler_deg: [0.0, 12.0, 0.0],
                    scale: [1.0, 1.0, 1.0],
                    render_class: "Prop".to_string(),
                    collide: true,
                },
                PlacedPropDescriptor {
                    name: "Tower Fuel Drum".to_string(),
                    asset_path: "models/range_barrel.fpsmesh".to_string(),
                    position: [12.6, 0.0, -12.6],
                    rotation_euler_deg: [0.0, 0.0, 0.0],
                    scale: [1.0, 1.0, 1.0],
                    render_class: "Prop".to_string(),
                    collide: true,
                },
                PlacedPropDescriptor {
                    name: "West Berm Barrier".to_string(),
                    asset_path: "models/concrete_barrier.fpsmesh".to_string(),
                    position: [-9.8, 0.0, -10.2],
                    rotation_euler_deg: [0.0, 42.0, 0.0],
                    scale: [1.0, 1.0, 1.0],
                    render_class: "Prop".to_string(),
                    collide: true,
                },
            ],
            combat_targets: vec![
                // All 6 targets sit forward (+Z) in clean sightlines from spawn [0, 1, -32].
                TargetSpawnDescriptor {
                    name: "Close Static Left".to_string(),
                    position: [-3.2, 0.0, -23.4],
                    patrol_axis: [0.0, 0.0, 0.0],
                    patrol_amplitude: 0.0,
                    patrol_speed: 0.0,
                    max_health: 100.0,
                    points: 100,
                },
                TargetSpawnDescriptor {
                    name: "Close Patrol Right".to_string(),
                    position: [3.2, 0.0, -22.8],
                    patrol_axis: [1.0, 0.0, 0.0],
                    patrol_amplitude: 2.2,
                    patrol_speed: 1.6,
                    max_health: 100.0,
                    points: 150,
                },
                TargetSpawnDescriptor {
                    name: "Mid Lane Strafe".to_string(),
                    position: [-0.8, 0.0, -18.8],
                    patrol_axis: [1.0, 0.0, 0.0],
                    patrol_amplitude: 2.8,
                    patrol_speed: 2.1,
                    max_health: 100.0,
                    points: 175,
                },
                TargetSpawnDescriptor {
                    name: "West Flank Patrol".to_string(),
                    position: [-8.2, 0.0, -12.8],
                    patrol_axis: [0.0, 0.0, 1.0],
                    patrol_amplitude: 2.4,
                    patrol_speed: 1.5,
                    max_health: 120.0,
                    points: 200,
                },
                TargetSpawnDescriptor {
                    name: "East Berm Target".to_string(),
                    position: [8.4, 0.0, -15.8],
                    patrol_axis: [1.0, 0.0, 0.0],
                    patrol_amplitude: 1.8,
                    patrol_speed: 1.9,
                    max_health: 120.0,
                    points: 200,
                },
                TargetSpawnDescriptor {
                    name: "Rear Yard Longshot".to_string(),
                    position: [-10.8, 0.0, -6.4],
                    patrol_axis: [1.0, 0.0, 0.0],
                    patrol_amplitude: 2.5,
                    patrol_speed: 2.4,
                    max_health: 150.0,
                    points: 250,
                },
            ],
            water_level: None,
            trail_waypoints: Vec::new(),
            mud_zones: Vec::new(),
            campfires: Vec::new(),
            checkpoints: Vec::new(),
        };
        build_cabin(&mut map);
        build_outpost_range(&mut map);
        if let Some(ref terrain) = map.terrain {
            for prop in &mut map.placed_props {
                // Keep stacked props elevated above the base terrain height.
                prop.position[1] += terrain.sample_height(prop.position[0], prop.position[2]);
            }
            for target in &mut map.combat_targets {
                target.position[1] = terrain.sample_height(target.position[0], target.position[2]);
            }
        }
        map
    }

    /// Rejects malformed or hostile level descriptors before they reach the
    /// renderer/physics spawn pass: non-finite transforms, mismatched terrain
    /// heights, absurd counts, negative dimensions, or path traversal in prop
    /// references.
    pub fn validate(&self) -> Result<(), String> {
        if self.name.trim().is_empty() || self.name.len() > 256 {
            return Err("name must be 1..=256 bytes".to_string());
        }
        check_vec3(self.ambient_color, "ambient_color")?;
        check_finite(self.ambient_brightness, "ambient_brightness")?;
        if self.ambient_brightness < 0.0 {
            return Err("ambient_brightness must be >= 0".to_string());
        }

        let total_entities = self.player_spawns.len()
            + self.static_boxes.len()
            + self.ramps.len()
            + self.staircases.len()
            + self.pillars.len()
            + self.trees.len()
            + self.rocks.len()
            + self.glow_boxes.len()
            + self.placed_props.len()
            + self.combat_targets.len();
        if total_entities > MAX_MAP_ENTITIES {
            return Err(format!(
                "map declares {total_entities} entities (limit {MAX_MAP_ENTITIES})"
            ));
        }
        if self.combat_targets.len() > MAX_MAP_COMBAT_TARGETS {
            return Err(format!(
                "combat_targets declares {} targets (rollback snapshot limit {MAX_MAP_COMBAT_TARGETS})",
                self.combat_targets.len()
            ));
        }

        for (i, spawn) in self.player_spawns.iter().enumerate() {
            check_vec3(spawn.position, &format!("player_spawns[{i}].position"))?;
            check_finite(spawn.yaw_deg, &format!("player_spawns[{i}].yaw_deg"))?;
        }

        for (i, b) in self.static_boxes.iter().enumerate() {
            check_vec3(b.center, &format!("static_boxes[{i}].center"))?;
            check_vec3(b.half_extents, &format!("static_boxes[{i}].half_extents"))?;
            if b.half_extents.iter().any(|extent| *extent <= 0.0) {
                return Err(format!("static_boxes[{i}].half_extents must be > 0"));
            }
            check_finite(b.rotation_y_deg, &format!("static_boxes[{i}].rotation_y_deg"))?;
            check_vec3(b.color_rgb, &format!("static_boxes[{i}].color_rgb"))?;
            check_finite(b.roughness, &format!("static_boxes[{i}].roughness"))?;
        }

        for (i, ramp) in self.ramps.iter().enumerate() {
            check_vec3(ramp.center, &format!("ramps[{i}].center"))?;
            check_vec3(ramp.size, &format!("ramps[{i}].size"))?;
            if ramp.size.iter().any(|extent| *extent <= 0.0) {
                return Err(format!("ramps[{i}].size must have positive extents"));
            }
            check_finite(ramp.pitch_deg, &format!("ramps[{i}].pitch_deg"))?;
            check_finite(ramp.yaw_deg, &format!("ramps[{i}].yaw_deg"))?;
            check_vec3(ramp.color_rgb, &format!("ramps[{i}].color_rgb"))?;
        }

        for (i, stairs) in self.staircases.iter().enumerate() {
            check_vec3(stairs.start, &format!("staircases[{i}].start"))?;
            if stairs.step_count > 10_000 {
                return Err(format!("staircases[{i}].step_count exceeds 10000"));
            }
            check_finite(stairs.step_width, &format!("staircases[{i}].step_width"))?;
            check_finite(stairs.step_depth, &format!("staircases[{i}].step_depth"))?;
            check_finite(stairs.step_height, &format!("staircases[{i}].step_height"))?;
            if stairs.step_count > 0
                && (stairs.step_width <= 0.0 || stairs.step_depth <= 0.0 || stairs.step_height <= 0.0)
            {
                return Err(format!("staircases[{i}] step dimensions must be > 0"));
            }
            check_finite(
                stairs.direction_yaw_deg,
                &format!("staircases[{i}].direction_yaw_deg"),
            )?;
            check_vec3(stairs.color_rgb, &format!("staircases[{i}].color_rgb"))?;
        }

        for (i, pillar) in self.pillars.iter().enumerate() {
            check_vec3(pillar.center, &format!("pillars[{i}].center"))?;
            check_finite(pillar.radius, &format!("pillars[{i}].radius"))?;
            check_finite(pillar.half_height, &format!("pillars[{i}].half_height"))?;
            if pillar.radius <= 0.0 || pillar.half_height <= 0.0 {
                return Err(format!("pillars[{i}] radius and half_height must be > 0"));
            }
            check_vec3(pillar.color_rgb, &format!("pillars[{i}].color_rgb"))?;
        }

        if let Some(terrain) = &self.terrain {
            check_finite(terrain.size, "terrain.size")?;
            if terrain.size <= 0.0 {
                return Err("terrain.size must be > 0".to_string());
            }
            if !(2..=MAX_TERRAIN_RESOLUTION).contains(&terrain.resolution) {
                return Err(format!(
                    "terrain.resolution must be in 2..={MAX_TERRAIN_RESOLUTION}"
                ));
            }
            let expected = (terrain.resolution as usize)
                .checked_mul(terrain.resolution as usize)
                .ok_or_else(|| "terrain.resolution overflows sample count".to_string())?;
            if terrain.heights.len() != expected {
                return Err(format!(
                    "terrain.heights must contain {expected} samples for resolution {} (found {})",
                    terrain.resolution,
                    terrain.heights.len()
                ));
            }
            for (i, height) in terrain.heights.iter().enumerate() {
                if !height.is_finite() {
                    return Err(format!("terrain.heights[{i}] must be finite"));
                }
                if height.abs() > MAX_COORDINATE {
                    return Err(format!("terrain.heights[{i}] exceeds {MAX_COORDINATE}"));
                }
            }
            check_vec3(terrain.grass_color, "terrain.grass_color")?;
            check_vec3(terrain.grass_dark_color, "terrain.grass_dark_color")?;
            check_vec3(terrain.dirt_color, "terrain.dirt_color")?;
            check_vec3(terrain.rock_color, "terrain.rock_color")?;
            check_finite(terrain.roughness, "terrain.roughness")?;
        }

        for (i, tree) in self.trees.iter().enumerate() {
            check_vec3(tree.position, &format!("trees[{i}].position"))?;
            check_finite(tree.height, &format!("trees[{i}].height"))?;
            check_finite(tree.radius, &format!("trees[{i}].radius"))?;
            if tree.height <= 0.0 || tree.radius <= 0.0 {
                return Err(format!("trees[{i}] height and radius must be > 0"));
            }
            check_finite(tree.yaw_deg, &format!("trees[{i}].yaw_deg"))?;
            check_vec3(tree.leaf_color, &format!("trees[{i}].leaf_color"))?;
        }

        for (i, rock) in self.rocks.iter().enumerate() {
            check_vec3(rock.position, &format!("rocks[{i}].position"))?;
            check_finite(rock.radius, &format!("rocks[{i}].radius"))?;
            check_finite(rock.height, &format!("rocks[{i}].height"))?;
            if rock.radius <= 0.0 || rock.height <= 0.0 {
                return Err(format!("rocks[{i}] radius and height must be > 0"));
            }
            check_finite(rock.yaw_deg, &format!("rocks[{i}].yaw_deg"))?;
            check_vec3(rock.color_rgb, &format!("rocks[{i}].color_rgb"))?;
        }

        for (i, glow) in self.glow_boxes.iter().enumerate() {
            check_vec3(glow.center, &format!("glow_boxes[{i}].center"))?;
            check_vec3(glow.half_extents, &format!("glow_boxes[{i}].half_extents"))?;
            if glow.half_extents.iter().any(|extent| *extent < 0.0) {
                return Err(format!("glow_boxes[{i}].half_extents must be >= 0"));
            }
            check_vec3(glow.color_rgb, &format!("glow_boxes[{i}].color_rgb"))?;
        }

        for (i, prop) in self.placed_props.iter().enumerate() {
            if prop.asset_path.trim().is_empty() {
                return Err(format!("placed_props[{i}].asset_path must not be empty"));
            }
            let path = std::path::Path::new(&prop.asset_path);
            let traversal = path.components().any(|component| {
                matches!(
                    component,
                    std::path::Component::ParentDir
                        | std::path::Component::RootDir
                        | std::path::Component::Prefix(_)
                )
            });
            if traversal || path.is_absolute() || prop.asset_path.contains(':') {
                return Err(format!(
                    "placed_props[{i}].asset_path must stay relative to the asset root"
                ));
            }
            check_vec3(prop.position, &format!("placed_props[{i}].position"))?;
            check_vec3(prop.rotation_euler_deg, &format!("placed_props[{i}].rotation_euler_deg"))?;
            check_vec3(prop.scale, &format!("placed_props[{i}].scale"))?;
            if prop.scale.iter().any(|scale| *scale <= 0.0) {
                return Err(format!("placed_props[{i}].scale must be > 0"));
            }
            if prop.render_class.len() > 64 {
                return Err(format!("placed_props[{i}].render_class is too long"));
            }
        }

        for (i, target) in self.combat_targets.iter().enumerate() {
            if target.name.len() > 256 {
                return Err(format!("combat_targets[{i}].name is too long"));
            }
            check_vec3(target.position, &format!("combat_targets[{i}].position"))?;
            check_vec3(target.patrol_axis, &format!("combat_targets[{i}].patrol_axis"))?;
            check_finite(
                target.patrol_amplitude,
                &format!("combat_targets[{i}].patrol_amplitude"),
            )?;
            check_finite(
                target.patrol_speed,
                &format!("combat_targets[{i}].patrol_speed"),
            )?;
            check_finite(target.max_health, &format!("combat_targets[{i}].max_health"))?;
            if target.max_health <= 0.0 || target.max_health > 10_000_000.0 {
                return Err(format!(
                    "combat_targets[{i}].max_health must be in (0, 1e7]"
                ));
            }
        }

        Ok(())
    }

    pub fn load_json(path: &std::path::Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        let map: Self = serde_json::from_str(&text).map_err(|e| e.to_string())?;
        map.validate()?;
        Ok(map)
    }

    pub fn save_json(&self, path: &std::path::Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let json = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        std::fs::write(path, json).map_err(|e| e.to_string())
    }

    /// Constructs "Crossfire District" — a tactical, multi-tiered arena with
    /// symmetrical bases, central pavilion, flanking lanes, and platforming catwalks.
    pub fn default_arena() -> Self {
        let mut map = Self {
            name: "Crossfire District".to_string(),
            ambient_color: [0.95, 0.96, 1.0],
            ambient_brightness: 14000.0,
            player_spawns: vec![
                SpawnPoint { position: [0.0, 2.8, -20.0], yaw_deg: 0.0, team_id: 0 },
                SpawnPoint { position: [0.0, 2.8, 20.0], yaw_deg: 180.0, team_id: 1 },
                SpawnPoint { position: [-12.0, 1.0, 0.0], yaw_deg: 90.0, team_id: 0 },
                SpawnPoint { position: [12.0, 1.0, 0.0], yaw_deg: -90.0, team_id: 1 },
            ],
            static_boxes: Vec::new(),
            ramps: Vec::new(),
            staircases: Vec::new(),
            pillars: Vec::new(),
            terrain: None,
            trees: Vec::new(),
            rocks: Vec::new(),
            glow_boxes: Vec::new(),
            placed_props: Vec::new(),
            combat_targets: Vec::new(),
            water_level: None,
            trail_waypoints: Vec::new(),
            mud_zones: Vec::new(),
            campfires: Vec::new(),
            checkpoints: Vec::new(),
        };

        // =====================================================================
        // 1. MAIN ARENA GROUND FLOOR (50m x 60m) & PERIMETER WALLS (4m High)
        // =====================================================================
        map.static_boxes.push(StaticBox {
            name: "Ground Floor".to_string(),
            center: [0.0, -0.1, 0.0],
            half_extents: [26.0, 0.1, 32.0],
            rotation_y_deg: 0.0,
            color_rgb: [0.18, 0.20, 0.22], // Dark Asphalt Slate
            roughness: 0.85,
        });

        // Boundary Walls
        map.static_boxes.push(StaticBox {
            name: "North Wall".to_string(),
            center: [0.0, 2.0, 32.0],
            half_extents: [26.0, 2.0, 0.4],
            rotation_y_deg: 0.0,
            color_rgb: [0.32, 0.35, 0.38], // Concrete
            roughness: 0.7,
        });
        map.static_boxes.push(StaticBox {
            name: "South Wall".to_string(),
            center: [0.0, 2.0, -32.0],
            half_extents: [26.0, 2.0, 0.4],
            rotation_y_deg: 0.0,
            color_rgb: [0.32, 0.35, 0.38],
            roughness: 0.7,
        });
        map.static_boxes.push(StaticBox {
            name: "East Wall".to_string(),
            center: [26.0, 2.0, 0.0],
            half_extents: [0.4, 2.0, 32.0],
            rotation_y_deg: 0.0,
            color_rgb: [0.32, 0.35, 0.38],
            roughness: 0.7,
        });
        map.static_boxes.push(StaticBox {
            name: "West Wall".to_string(),
            center: [-26.0, 2.0, 0.0],
            half_extents: [0.4, 2.0, 32.0],
            rotation_y_deg: 0.0,
            color_rgb: [0.32, 0.35, 0.38],
            roughness: 0.7,
        });

        // =====================================================================
        // 2. NORTH BASE & BALCONY (Y = 2.0m) [Blue Team Base]
        // =====================================================================
        map.static_boxes.push(StaticBox {
            name: "North Base Platform".to_string(),
            center: [0.0, 1.0, 22.0],
            half_extents: [10.0, 1.0, 6.0],
            rotation_y_deg: 0.0,
            color_rgb: [0.25, 0.38, 0.52], // Steel Blue
            roughness: 0.5,
        });
        // North Balcony Railing / Cover Wall
        map.static_boxes.push(StaticBox {
            name: "North Balcony Cover".to_string(),
            center: [0.0, 2.4, 16.2],
            half_extents: [6.0, 0.4, 0.2],
            rotation_y_deg: 0.0,
            color_rgb: [0.15, 0.22, 0.32],
            roughness: 0.4,
        });
        // North West Access Ramp
        map.ramps.push(RampGeometry {
            name: "North West Ramp".to_string(),
            center: [-8.0, 1.0, 14.0],
            size: [3.5, 0.25, 5.5],
            pitch_deg: 21.0,
            yaw_deg: 0.0,
            color_rgb: [0.75, 0.55, 0.30], // Amber Ramp
        });
        // North East Access Ramp
        map.ramps.push(RampGeometry {
            name: "North East Ramp".to_string(),
            center: [8.0, 1.0, 14.0],
            size: [3.5, 0.25, 5.5],
            pitch_deg: 21.0,
            yaw_deg: 0.0,
            color_rgb: [0.75, 0.55, 0.30],
        });

        // =====================================================================
        // 3. SOUTH BASE & BALCONY (Y = 2.0m) [Red Team Base]
        // =====================================================================
        map.static_boxes.push(StaticBox {
            name: "South Base Platform".to_string(),
            center: [0.0, 1.0, -22.0],
            half_extents: [10.0, 1.0, 6.0],
            rotation_y_deg: 0.0,
            color_rgb: [0.55, 0.25, 0.22], // Brick Red
            roughness: 0.5,
        });
        // South Balcony Railing / Cover Wall
        map.static_boxes.push(StaticBox {
            name: "South Balcony Cover".to_string(),
            center: [0.0, 2.4, -16.2],
            half_extents: [6.0, 0.4, 0.2],
            rotation_y_deg: 0.0,
            color_rgb: [0.35, 0.15, 0.12],
            roughness: 0.4,
        });
        // South West Access Ramp
        map.ramps.push(RampGeometry {
            name: "South West Ramp".to_string(),
            center: [-8.0, 1.0, -14.0],
            size: [3.5, 0.25, 5.5],
            pitch_deg: -21.0,
            yaw_deg: 0.0,
            color_rgb: [0.75, 0.55, 0.30],
        });
        // South East Access Ramp
        map.ramps.push(RampGeometry {
            name: "South East Ramp".to_string(),
            center: [8.0, 1.0, -14.0],
            size: [3.5, 0.25, 5.5],
            pitch_deg: -21.0,
            yaw_deg: 0.0,
            color_rgb: [0.75, 0.55, 0.30],
        });

        // =====================================================================
        // 4. CENTRAL PAVILION & MULTI-TIER BATTLEGROUND (Y = 1.0m to 2.2m)
        // =====================================================================
        // Tier 1 Stage (Y = 1.0m, 14m x 14m)
        map.static_boxes.push(StaticBox {
            name: "Center Stage Lower".to_string(),
            center: [0.0, 0.5, 0.0],
            half_extents: [7.0, 0.5, 7.0],
            rotation_y_deg: 0.0,
            color_rgb: [0.45, 0.48, 0.50],
            roughness: 0.6,
        });
        // Tier 2 Top Pedestal (Y = 2.0m, 6m x 6m)
        map.static_boxes.push(StaticBox {
            name: "Center High Pedestal".to_string(),
            center: [0.0, 1.5, 0.0],
            half_extents: [3.0, 0.5, 3.0],
            rotation_y_deg: 0.0,
            color_rgb: [0.65, 0.68, 0.72],
            roughness: 0.4,
        });
        // Center Tactical Low Cover Blocks
        map.static_boxes.push(StaticBox {
            name: "Center Cover East".to_string(),
            center: [2.5, 2.3, 0.0],
            half_extents: [0.2, 0.3, 1.8],
            rotation_y_deg: 0.0,
            color_rgb: [0.2, 0.2, 0.22],
            roughness: 0.3,
        });
        map.static_boxes.push(StaticBox {
            name: "Center Cover West".to_string(),
            center: [-2.5, 2.3, 0.0],
            half_extents: [0.2, 0.3, 1.8],
            rotation_y_deg: 0.0,
            color_rgb: [0.2, 0.2, 0.22],
            roughness: 0.3,
        });

        // =====================================================================
        // 5. EAST WING: ARCHITECTURAL STAIRWAYS & HIGH CATWALK (Y = 3.0m)
        // =====================================================================
        // East High Catwalk
        map.static_boxes.push(StaticBox {
            name: "East Catwalk".to_string(),
            center: [18.0, 1.5, 0.0],
            half_extents: [3.0, 1.5, 12.0],
            rotation_y_deg: 0.0,
            color_rgb: [0.38, 0.42, 0.46],
            roughness: 0.5,
        });
        // Staircase South -> Catwalk (testing step-up)
        map.staircases.push(StairsGeometry {
            name: "East Staircase South".to_string(),
            start: [18.0, 0.0, -17.0],
            step_count: 15,
            step_width: 3.5,
            step_depth: 0.45,
            step_height: 0.20,
            direction_yaw_deg: 0.0, // Rising towards +Z
            color_rgb: [0.60, 0.58, 0.54],
        });
        // Staircase North -> Catwalk
        map.staircases.push(StairsGeometry {
            name: "East Staircase North".to_string(),
            start: [18.0, 0.0, 17.0],
            step_count: 15,
            step_width: 3.5,
            step_depth: 0.45,
            step_height: 0.20,
            direction_yaw_deg: 180.0, // Rising towards -Z
            color_rgb: [0.60, 0.58, 0.54],
        });

        // =====================================================================
        // 6. WEST WING: TACTICAL BUNKERS & GAP-JUMP FLANK ROUTE (Y = 1.5m - 3.2m)
        // =====================================================================
        // West Bunker Low Wall
        map.static_boxes.push(StaticBox {
            name: "West Bunker Wall North".to_string(),
            center: [-16.0, 1.0, 8.0],
            half_extents: [4.0, 1.0, 0.6],
            rotation_y_deg: 0.0,
            color_rgb: [0.45, 0.42, 0.38],
            roughness: 0.8,
        });
        map.static_boxes.push(StaticBox {
            name: "West Bunker Wall South".to_string(),
            center: [-16.0, 1.0, -8.0],
            half_extents: [4.0, 1.0, 0.6],
            rotation_y_deg: 0.0,
            color_rgb: [0.45, 0.42, 0.38],
            roughness: 0.8,
        });
        // West Jumping Platforms (Testing Jump & Coyote Time)
        map.static_boxes.push(StaticBox {
            name: "West Platform Alpha".to_string(),
            center: [-20.0, 0.75, -4.0],
            half_extents: [2.0, 0.75, 2.0],
            rotation_y_deg: 0.0,
            color_rgb: [0.25, 0.55, 0.45], // Emerald Accent
            roughness: 0.4,
        });
        map.static_boxes.push(StaticBox {
            name: "West Platform Center".to_string(),
            center: [-20.0, 1.35, 0.0],
            half_extents: [2.0, 1.35, 2.0],
            rotation_y_deg: 0.0,
            color_rgb: [0.25, 0.55, 0.45],
            roughness: 0.4,
        });
        map.static_boxes.push(StaticBox {
            name: "West Platform Beta".to_string(),
            center: [-20.0, 0.75, 4.0],
            half_extents: [2.0, 0.75, 2.0],
            rotation_y_deg: 0.0,
            color_rgb: [0.25, 0.55, 0.45],
            roughness: 0.4,
        });

        // =====================================================================
        // 7. MONUMENTAL PILLARS (Corner Focal Points)
        // =====================================================================
        map.pillars.push(PillarGeometry {
            name: "Pillar North-West".to_string(),
            center: [-10.0, 2.5, 7.0],
            radius: 0.9,
            half_height: 2.5,
            color_rgb: [0.70, 0.72, 0.75],
        });
        map.pillars.push(PillarGeometry {
            name: "Pillar North-East".to_string(),
            center: [10.0, 2.5, 7.0],
            radius: 0.9,
            half_height: 2.5,
            color_rgb: [0.70, 0.72, 0.75],
        });
        map.pillars.push(PillarGeometry {
            name: "Pillar South-West".to_string(),
            center: [-10.0, 2.5, -7.0],
            radius: 0.9,
            half_height: 2.5,
            color_rgb: [0.70, 0.72, 0.75],
        });
        map.pillars.push(PillarGeometry {
            name: "Pillar South-East".to_string(),
            center: [10.0, 2.5, -7.0],
            radius: 0.9,
            half_height: 2.5,
            color_rgb: [0.70, 0.72, 0.75],
        });

        map
    }
}

fn add_box(
    map: &mut MapDescriptor,
    name: &str,
    center: [f32; 3],
    half_extents: [f32; 3],
    color_rgb: [f32; 3],
    roughness: f32,
) {
    map.static_boxes.push(StaticBox {
        name: name.to_string(),
        center,
        half_extents,
        rotation_y_deg: 0.0,
        color_rgb,
        roughness,
    });
}

fn add_ramp(
    map: &mut MapDescriptor,
    name: &str,
    center: [f32; 3],
    size: [f32; 3],
    pitch_deg: f32,
    yaw_deg: f32,
    color_rgb: [f32; 3],
) {
    map.ramps.push(RampGeometry {
        name: name.to_string(),
        center,
        size,
        pitch_deg,
        yaw_deg,
        color_rgb,
    });
}

fn add_glow(map: &mut MapDescriptor, center: [f32; 3], half_extents: [f32; 3], color_rgb: [f32; 3]) {
    map.glow_boxes.push(GlowBox {
        center,
        half_extents,
        color_rgb,
    });
}

/// Timber cabin at (0, -10) with a south-facing porch. Built entirely from
/// boxes/ramps so it shares the static batching + collider path.
fn build_cabin(map: &mut MapDescriptor) {
    const WOOD: [f32; 3] = [0.38, 0.25, 0.15];
    const WOOD_DARK: [f32; 3] = [0.22, 0.14, 0.08];
    const WOOD_FLOOR: [f32; 3] = [0.30, 0.20, 0.12];
    const STONE: [f32; 3] = [0.40, 0.39, 0.36];
    const ROOF: [f32; 3] = [0.17, 0.12, 0.10];
    const PLASTER: [f32; 3] = [0.58, 0.52, 0.42];

    let wall_cy = 1.70;
    let wall_hy = 1.40;

    // Foundation + interior floor (top at y = 0.30, one KCC step above dirt).
    add_box(map, "Cabin Foundation", [0.0, 0.125, -10.0], [5.3, 0.125, 4.3], STONE, 0.90);
    add_box(map, "Cabin Floor", [0.0, 0.275, -10.0], [5.0, 0.025, 4.0], WOOD_FLOOR, 0.80);

    // South (front) wall with a 2.6 m door opening.
    add_box(map, "Front Wall West", [-3.15, wall_cy, -14.0], [1.85, wall_hy, 0.11], WOOD, 0.80);
    add_box(map, "Front Wall East", [3.15, wall_cy, -14.0], [1.85, wall_hy, 0.11], WOOD, 0.80);
    add_box(map, "Front Door Lintel", [0.0, 2.80, -14.0], [1.30, 0.30, 0.11], WOOD, 0.80);
    add_box(map, "Door Frame West", [-1.38, 1.40, -14.04], [0.09, 1.10, 0.15], WOOD_DARK, 0.75);
    add_box(map, "Door Frame East", [1.38, 1.40, -14.04], [0.09, 1.10, 0.15], WOOD_DARK, 0.75);

    // North wall with rear flank door opening (2.2 m wide) so cabin flows cleanly.
    add_box(map, "Back Wall West", [-3.05, wall_cy, -6.0], [1.95, wall_hy, 0.11], WOOD, 0.80);
    add_box(map, "Back Wall East", [3.05, wall_cy, -6.0], [1.95, wall_hy, 0.11], WOOD, 0.80);
    add_box(map, "Back Door Lintel", [0.0, 2.80, -6.0], [1.10, 0.30, 0.11], WOOD, 0.80);
    add_box(map, "Back Door Frame West", [-1.14, 1.40, -5.96], [0.09, 1.10, 0.15], WOOD_DARK, 0.75);
    add_box(map, "Back Door Frame East", [1.14, 1.40, -5.96], [0.09, 1.10, 0.15], WOOD_DARK, 0.75);
    add_box(map, "Back Step", [0.0, 0.12, -5.35], [1.3, 0.12, 0.40], STONE, 0.90);

    // Side walls with a 1.4 m window opening at y 1.15..2.15.
    for (x, side) in [(-5.0, "West"), (5.0, "East")] {
        add_box(map, &format!("{side} Wall Sill"), [x, 0.725, -10.0], [0.11, 0.425, 3.89], WOOD, 0.80);
        add_box(map, &format!("{side} Wall Header"), [x, 2.625, -10.0], [0.11, 0.475, 3.89], WOOD, 0.80);
        add_box(map, &format!("{side} Wall South"), [x, wall_cy, -12.295], [0.11, wall_hy, 1.595], WOOD, 0.80);
        add_box(map, &format!("{side} Wall North"), [x, wall_cy, -7.705], [0.11, wall_hy, 1.595], WOOD, 0.80);
        add_box(map, &format!("{side} Window Frame"), [x, 1.65, -10.0], [0.16, 0.58, 0.78], WOOD_DARK, 0.75);
    }

    // Stepped gable ends (low-poly approximation of triangular gables).
    for (z, side) in [(-14.0, "South"), (-6.0, "North")] {
        add_box(map, &format!("{side} Gable 1"), [0.0, 3.40, z], [5.0, 0.30, 0.09], PLASTER, 0.85);
        add_box(map, &format!("{side} Gable 2"), [0.0, 4.00, z], [3.4, 0.30, 0.09], PLASTER, 0.85);
        add_box(map, &format!("{side} Gable 3"), [0.0, 4.60, z], [1.8, 0.30, 0.09], PLASTER, 0.85);
        add_box(map, &format!("{side} Gable 4"), [0.0, 5.20, z], [0.9, 0.30, 0.09], PLASTER, 0.85);
    }

    // Two roof panels, ridge at z = -10, y ~ 5.4; eaves overhang the walls.
    add_ramp(map, "Roof South", [0.0, 4.25, -12.27], [11.4, 0.22, 5.1], -27.0, 0.0, ROOF);
    add_ramp(map, "Roof North", [0.0, 4.25, -7.73], [11.4, 0.22, 5.1], 27.0, 0.0, ROOF);

    // Chimney.
    add_box(map, "Chimney", [3.2, 3.40, -8.6], [0.45, 1.70, 0.45], STONE, 0.95);
    add_box(map, "Chimney Cap", [3.2, 5.15, -8.6], [0.62, 0.08, 0.62], [0.25, 0.24, 0.22], 0.90);

    // Porch deck, posts, roof and steps.
    add_box(map, "Porch Deck", [0.0, 0.18, -15.9], [3.5, 0.18, 1.9], WOOD_FLOOR, 0.80);
    add_box(map, "Porch Post West", [-3.2, 1.86, -17.5], [0.12, 1.50, 0.12], WOOD_DARK, 0.80);
    add_box(map, "Porch Post East", [3.2, 1.86, -17.5], [0.12, 1.50, 0.12], WOOD_DARK, 0.80);
    add_box(map, "Porch Roof", [0.0, 3.40, -16.2], [3.8, 0.12, 2.1], ROOF, 0.90);
    add_box(map, "Porch Step 1", [0.0, 0.12, -18.2], [1.6, 0.12, 0.35], STONE, 0.90);
    add_box(map, "Porch Step 2", [0.0, 0.06, -18.9], [1.6, 0.06, 0.35], STONE, 0.90);
    for (z, name) in [(-16.8, "Porch Rail West A"), (-14.2, "Porch Rail West B")] {
        add_box(map, name, [-3.3, 1.20, z], [0.06, 0.06, 1.30], WOOD, 0.80);
        add_box(map, &format!("{name} Low"), [-3.3, 0.75, z], [0.05, 0.05, 1.30], WOOD, 0.80);
    }
    for (z, name) in [(-16.8, "Porch Rail East A"), (-14.2, "Porch Rail East B")] {
        add_box(map, name, [3.3, 1.20, z], [0.06, 0.06, 1.30], WOOD, 0.80);
        add_box(map, &format!("{name} Low"), [3.3, 0.75, z], [0.05, 0.05, 1.30], WOOD, 0.80);
    }

    // Split-rail fence framing the path from the spawn to the porch.
    for i in 0..3 {
        let z = -25.0 + i as f32 * 3.0;
        add_box(map, "Fence Post West", [-3.4, 0.70, z], [0.09, 0.70, 0.09], WOOD_DARK, 0.85);
        add_box(map, "Fence Post East", [3.4, 0.70, z], [0.09, 0.70, 0.09], WOOD_DARK, 0.85);
    }
    for x in [-3.4, 3.4] {
        add_box(map, "Fence Rail High", [x, 0.95, -22.0], [0.05, 0.07, 3.0], WOOD, 0.85);
        add_box(map, "Fence Rail Low", [x, 0.55, -22.0], [0.05, 0.07, 3.0], WOOD, 0.85);
    }

    // Interior: fireplace moved to west-north corner, table, chairs, bed, rug, shelf.
    add_box(map, "Fireplace", [-2.4, 1.00, -6.6], [1.00, 0.70, 0.35], STONE, 0.95);
    add_box(map, "Fireplace Breast", [-2.4, 2.40, -6.6], [0.65, 0.70, 0.30], STONE, 0.95);
    add_box(map, "Fireplace Hearth", [-2.4, 0.34, -7.15], [1.20, 0.04, 0.60], STONE, 0.90);
    add_box(map, "Table Top", [2.2, 1.05, -10.6], [0.85, 0.06, 0.60], WOOD, 0.70);
    for (dx, dz) in [(-0.70, -0.45), (0.70, -0.45), (-0.70, 0.45), (0.70, 0.45)] {
        add_box(map, "Table Leg", [2.2 + dx, 0.65, -10.6 + dz], [0.06, 0.35, 0.06], WOOD_DARK, 0.80);
    }
    add_box(map, "Chair West Seat", [1.15, 0.65, -9.7], [0.35, 0.06, 0.35], WOOD, 0.75);
    add_box(map, "Chair West Back", [1.15, 1.05, -10.02], [0.35, 0.45, 0.05], WOOD, 0.75);
    add_box(map, "Chair East Seat", [3.25, 0.65, -11.5], [0.35, 0.06, 0.35], WOOD, 0.75);
    add_box(map, "Chair East Back", [3.25, 1.05, -11.18], [0.35, 0.45, 0.05], WOOD, 0.75);
    add_box(map, "Bed Frame", [-3.1, 0.50, -11.6], [1.05, 0.15, 1.90], WOOD_DARK, 0.80);
    add_box(map, "Bed Mattress", [-3.1, 0.72, -11.6], [0.98, 0.12, 1.80], [0.55, 0.20, 0.16], 0.95);
    add_box(map, "Bed Pillow", [-3.1, 0.90, -12.9], [0.80, 0.10, 0.35], [0.80, 0.78, 0.70], 0.95);
    add_box(map, "Rug", [0.0, 0.315, -9.0], [1.90, 0.015, 1.20], [0.30, 0.10, 0.08], 0.95);
    add_box(map, "Shelf", [-4.75, 1.80, -9.0], [0.15, 0.05, 1.20], WOOD, 0.80);

    // Windows / fire / porch lantern: one merged unlit mesh at runtime.
    add_glow(map, [-5.15, 1.65, -10.0], [0.035, 0.50, 0.70], [1.0, 0.72, 0.35]);
    add_glow(map, [5.15, 1.65, -10.0], [0.035, 0.50, 0.70], [1.0, 0.72, 0.35]);
    add_glow(map, [-3.1, 1.85, -14.13], [0.50, 0.45, 0.035], [1.0, 0.70, 0.32]);
    add_glow(map, [3.1, 1.85, -14.13], [0.50, 0.45, 0.035], [1.0, 0.70, 0.32]);
    add_glow(map, [-2.4, 0.95, -6.96], [0.48, 0.42, 0.03], [1.0, 0.42, 0.10]);
    add_glow(map, [0.0, 2.72, -17.6], [0.12, 0.16, 0.12], [1.0, 0.78, 0.42]);
}

/// Firing-line shelter, east timber watchtower with climbable stairs, and
/// western timber backstop berm framing the first-run shooting lane.
fn build_outpost_range(map: &mut MapDescriptor) {
    const TIMBER: [f32; 3] = [0.34, 0.23, 0.14];
    const TIMBER_DARK: [f32; 3] = [0.20, 0.13, 0.08];
    const DECK: [f32; 3] = [0.29, 0.21, 0.13];
    const ROOF: [f32; 3] = [0.16, 0.12, 0.10];
    const STONE: [f32; 3] = [0.42, 0.41, 0.38];

    // 1. Covered Firing-Line Pavilion behind/above spawn [0, 1, -32]
    add_box(map, "Firing Deck", [0.0, 0.08, -31.8], [6.4, 0.08, 2.8], DECK, 0.85);
    for x in [-5.8, -2.0, 2.0, 5.8] {
        add_box(map, "Firing Post Back", [x, 1.56, -34.2], [0.11, 1.48, 0.11], TIMBER_DARK, 0.80);
    }
    for x in [-5.8, 5.8] {
        add_box(map, "Firing Post Front", [x, 1.56, -29.4], [0.11, 1.48, 0.11], TIMBER_DARK, 0.80);
    }
    add_box(map, "Firing Beam Front", [0.0, 3.04, -29.4], [6.1, 0.12, 0.14], TIMBER, 0.82);
    add_ramp(map, "Firing Roof", [0.0, 3.30, -31.8], [12.8, 0.16, 5.8], -6.0, 0.0, ROOF);
    // Overhead lane marker lanterns
    add_glow(map, [-3.0, 2.88, -29.4], [0.10, 0.12, 0.10], [1.0, 0.78, 0.44]);
    add_glow(map, [3.0, 2.88, -29.4], [0.10, 0.12, 0.10], [1.0, 0.78, 0.44]);

    // 2. East Tactical Watchtower (climbable stairs -> y=2.2 m overlook deck)
    let tx = 11.4;
    let tz = -10.8;
    add_box(map, "Tower Pad", [tx, 0.08, tz], [2.4, 0.08, 2.4], STONE, 0.92);
    for dx in [-1.9, 1.9] {
        for dz in [-1.9, 1.9] {
            add_box(map, "Tower Leg", [tx + dx, 2.30, tz + dz], [0.14, 2.30, 0.14], TIMBER_DARK, 0.82);
        }
    }
    add_box(map, "Tower Deck", [tx, 2.15, tz], [2.2, 0.11, 2.2], DECK, 0.84);
    // Half-height railing leaving south side open for the staircase
    add_box(map, "Tower Rail North", [tx, 2.95, tz + 2.1], [2.2, 0.42, 0.09], TIMBER, 0.82);
    add_box(map, "Tower Rail East", [tx + 2.1, 2.95, tz], [0.09, 0.42, 2.1], TIMBER, 0.82);
    add_box(map, "Tower Rail West", [tx - 2.1, 2.95, tz], [0.09, 0.42, 2.1], TIMBER, 0.82);
    add_ramp(map, "Tower Roof", [tx, 4.65, tz], [5.0, 0.16, 5.0], 8.0, 0.0, ROOF);
    add_glow(map, [tx - 1.7, 3.85, tz - 1.7], [0.11, 0.14, 0.11], [1.0, 0.74, 0.36]);
    map.staircases.push(StairsGeometry {
        name: "Tower Stairs".to_string(),
        start: [tx, 0.0, tz - 5.95],
        step_count: 11,
        step_width: 1.5,
        step_depth: 0.36,
        step_height: 0.20,
        direction_yaw_deg: 0.0,
        color_rgb: TIMBER,
    });

    // 3. West timber backstop berm framing the longshot lane
    add_box(map, "West Berm Base", [-11.0, 0.9, -4.6], [3.6, 0.9, 0.45], TIMBER_DARK, 0.90);
    add_box(map, "West Berm Upper", [-11.0, 2.1, -4.6], [3.4, 0.4, 0.38], TIMBER, 0.86);
    // Low stone lane curbs guiding eye from firing line toward targets
    add_box(map, "Lane Curb West", [-6.2, 0.12, -26.4], [0.22, 0.12, 2.6], STONE, 0.92);
    add_box(map, "Lane Curb East", [6.2, 0.12, -26.4], [0.22, 0.12, 2.6], STONE, 0.92);
}

#[inline]
fn dist_to_seg2(px: f32, pz: f32, ax: f32, az: f32, bx: f32, bz: f32) -> f32 {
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

/// Start/Finish gantry arch, wide Timber Gorge Bridge spanning the river throat,
/// creek-bank marker posts, trailhead lean-to shelter, and lake-overlook cabin.
fn build_offroad_structures(map: &mut MapDescriptor) {
    const TIMBER: [f32; 3] = [0.35, 0.23, 0.14];
    const TIMBER_DARK: [f32; 3] = [0.19, 0.12, 0.07];
    const PLANK: [f32; 3] = [0.33, 0.24, 0.16];
    const STEEL: [f32; 3] = [0.24, 0.26, 0.29];
    const ROOF: [f32; 3] = [0.16, 0.12, 0.10];
    const BANNER_ORANGE: [f32; 3] = [0.88, 0.34, 0.10];
    const STONE: [f32; 3] = [0.40, 0.39, 0.36];

    let start_y = map
        .terrain
        .as_ref()
        .map(|t| t.sample_height(0.0, -64.0))
        .unwrap_or(2.6);

    // 1. Start / Finish Timber Gantry Arch at z = -61.5
    let gz = -61.5;
    add_box(map, "Gantry Post W", [-5.4, start_y + 2.6, gz], [0.24, 2.6, 0.24], TIMBER_DARK, 0.85);
    add_box(map, "Gantry Post E", [5.4, start_y + 2.6, gz], [0.24, 2.6, 0.24], TIMBER_DARK, 0.85);
    add_box(map, "Gantry Beam", [0.0, start_y + 5.1, gz], [5.9, 0.26, 0.30], TIMBER, 0.82);
    add_box(map, "Gantry Sign", [0.0, start_y + 5.75, gz], [4.6, 0.42, 0.10], BANNER_ORANGE, 0.45);
    add_glow(map, [-4.8, start_y + 4.85, gz], [0.18, 0.14, 0.18], [1.0, 0.78, 0.38]);
    add_glow(map, [4.8, start_y + 4.85, gz], [0.18, 0.14, 0.18], [1.0, 0.78, 0.38]);

    // Pit camp lean-to shelter west of start pad
    add_box(map, "Pit Pad", [-11.0, start_y - 0.1, -69.0], [3.6, 0.18, 4.5], STONE, 0.92);
    for x in [-13.8, -8.2] {
        for z in [-72.6, -65.4] {
            add_box(map, "Pit Post", [x, start_y + 1.55, z], [0.14, 1.55, 0.14], STEEL, 0.55);
        }
    }
    add_ramp(map, "Pit Roof", [-11.0, start_y + 3.25, -69.0], [6.6, 0.16, 8.2], -5.0, 0.0, ROOF);
    add_glow(map, [-9.0, start_y + 2.95, -66.0], [0.15, 0.10, 0.15], [1.0, 0.82, 0.48]);

    // 2. Wide Timber Gorge Bridge at x = -54, z = 11..41 spanning the river throat
    let bx = -54.0;
    let by = 2.45;
    add_box(map, "Bridge Deck", [bx, by - 0.18, 26.0], [3.3, 0.18, 15.0], PLANK, 0.82);
    add_box(map, "Bridge Beam W", [bx - 2.9, by - 0.52, 26.0], [0.22, 0.24, 15.0], TIMBER_DARK, 0.86);
    add_box(map, "Bridge Beam E", [bx + 2.9, by - 0.52, 26.0], [0.22, 0.24, 15.0], TIMBER_DARK, 0.86);
    // Ramped earth-to-timber transitions (smooth drive-on pitch ~8 deg).
    add_ramp(map, "Bridge Ramp S", [bx, by - 0.34, 42.6], [6.6, 0.22, 4.0], 8.0, 0.0, PLANK);
    add_ramp(map, "Bridge Ramp N", [bx, by - 0.34, 9.4], [6.6, 0.22, 4.0], -8.0, 0.0, PLANK);
    // Deep timber support pilings resting in riverbed (reflected in water below!).
    for z in [14.0, 20.0, 26.0, 32.0, 38.0] {
        add_box(map, "Bridge Piling W", [bx - 2.75, by - 3.0, z], [0.24, 2.8, 0.24], TIMBER_DARK, 0.90);
        add_box(map, "Bridge Piling E", [bx + 2.75, by - 3.0, z], [0.24, 2.8, 0.24], TIMBER_DARK, 0.90);
        add_box(map, "Bridge Crossbeam", [bx, by - 0.72, z], [3.0, 0.16, 0.20], TIMBER_DARK, 0.86);
        // Side rail posts + lanterns on outer posts.
        add_box(map, "Bridge Post W", [bx - 3.15, by + 0.55, z], [0.10, 0.55, 0.10], TIMBER, 0.82);
        add_box(map, "Bridge Post E", [bx + 3.15, by + 0.55, z], [0.10, 0.55, 0.10], TIMBER, 0.82);
        if (z - 14.0).abs() < 0.1 || (z - 26.0).abs() < 0.1 || (z - 38.0).abs() < 0.1 {
            add_glow(map, [bx - 3.15, by + 1.18, z], [0.10, 0.12, 0.10], [1.0, 0.76, 0.38]);
            add_glow(map, [bx + 3.15, by + 1.18, z], [0.10, 0.12, 0.10], [1.0, 0.76, 0.38]);
        }
    }
    // Continuous side rails
    add_box(map, "Bridge Rail W", [bx - 3.15, by + 0.88, 26.0], [0.09, 0.10, 14.8], TIMBER, 0.82);
    add_box(map, "Bridge Rail E", [bx + 3.15, by + 0.88, 26.0], [0.09, 0.10, 14.8], TIMBER, 0.82);

    // 3. Lake-overlook trail ranger cabin at (-18, 3.4, -44)
    let cx = -18.0;
    let cz = -44.0;
    let cy = map
        .terrain
        .as_ref()
        .map(|t| t.sample_height(cx, cz))
        .unwrap_or(3.4);
    add_box(map, "Ranger Pad", [cx, cy - 0.15, cz], [5.4, 0.35, 4.4], STONE, 0.92);
    add_box(map, "Ranger Body", [cx, cy + 1.55, cz], [4.6, 1.35, 3.6], TIMBER, 0.82);
    add_ramp(map, "Ranger Roof S", [cx, cy + 3.65, cz + 1.85], [10.4, 0.22, 4.5], 24.0, 0.0, ROOF);
    add_ramp(map, "Ranger Roof N", [cx, cy + 3.65, cz - 1.85], [10.4, 0.22, 4.5], -24.0, 0.0, ROOF);
    add_box(map, "Ranger Chimney", [cx + 2.8, cy + 3.2, cz - 1.0], [0.42, 1.6, 0.42], STONE, 0.94);
    add_glow(map, [cx, cy + 1.65, cz + 3.64], [0.95, 0.52, 0.05], [1.0, 0.72, 0.32]);
    add_glow(map, [cx - 2.3, cy + 1.65, cz + 3.64], [0.65, 0.48, 0.05], [1.0, 0.70, 0.30]);
    add_glow(map, [cx + 2.3, cy + 1.65, cz + 3.64], [0.65, 0.48, 0.05], [1.0, 0.70, 0.30]);
    add_glow(map, [cx + 4.64, cy + 1.65, cz], [0.05, 0.52, 0.95], [1.0, 0.74, 0.36]);

    // 4. Timber corner guide posts with warm glowing beacons along the creek ford.
    if let Some(terrain) = map.terrain.clone() {
        for &(px, pz) in &[
            (24.0_f32, 11.0_f32),
            (35.0, 14.0),
            (14.5, 34.0),
            (26.0, 38.0),
            (-76.0, -24.0),
            (-60.0, -32.0),
        ] {
            let py = terrain.sample_height(px, pz);
            add_box(map, "Trail Marker Post", [px, py + 0.75, pz], [0.10, 0.85, 0.10], TIMBER_DARK, 0.85);
            add_glow(map, [px, py + 1.65, pz], [0.12, 0.12, 0.12], [1.0, 0.58, 0.14]);
        }
    }
}