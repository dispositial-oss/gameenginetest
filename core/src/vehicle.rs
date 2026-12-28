//! Deterministic 4-wheel multi-contact offroad vehicle simulation.
//!
//! Pure `core` simulation with zero rendering dependencies:
//! - 3-point longitudinal tire contact fan per corner so tires climb bridge
//!   lips, rocks, and ridge crests smoothly without snagging.
//! - Progressive coilover suspension with asymmetric bump/rebound damping,
//!   bump-stop absorption, and front/rear anti-roll bars (sway bars).
//! - Per-wheel surface detection (`Dirt`, `Gravel`, `Mud`, `Water`, `Rock`,
//!   `Wood`, `Air`) feeding load-sensitive Pacejka-lite lateral/longitudinal
//!   traction clamped by a combined friction ellipse.
//! - Real RPM torque curve, 5-speed automatic transmission with shift
//!   hysteresis, wheelspin angular velocity, Ackermann steering angles, and
//!   speed-sensitive self-centering.
//! - 6 lightweight chassis bumper/rocker collision probes so the truck body
//!   scrapes and bounces off walls, bridge rails, boulders, and barriers.
//! - Filtered local G-force acceleration & landing impulse telemetry for
//!   subtle, responsive camera feedback.

use bevy_ecs::prelude::*;
use glam::{Quat, Vec2, Vec3, Vec3A};
use rapier3d::prelude::*;
use serde::{Deserialize, Serialize};

use crate::{PhysicsWorld, Transform3D, Velocity, TIME_STEP};

/// Wheel index order: 0 = Front-Left, 1 = Front-Right, 2 = Rear-Left, 3 = Rear-Right.
pub const WHEEL_FL: usize = 0;
pub const WHEEL_FR: usize = 1;
pub const WHEEL_RL: usize = 2;
pub const WHEEL_RR: usize = 3;

/// Per-wheel contact surface classification driving grip, drag, spray, and rumble.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum WheelSurface {
    #[default]
    Air,
    Dirt,
    Gravel,
    Mud,
    Water,
    Rock,
    Wood,
}

impl WheelSurface {
    pub fn label(self) -> &'static str {
        match self {
            Self::Air => "AIR",
            Self::Dirt => "DIRT",
            Self::Gravel => "GRAVEL",
            Self::Mud => "MUD",
            Self::Water => "WATER",
            Self::Rock => "ROCK",
            Self::Wood => "WOOD",
        }
    }

    /// Surface rumble intensity multiplier for camera micro-feedback.
    pub fn roughness_amp(self) -> f32 {
        match self {
            Self::Air => 0.0,
            Self::Wood => 0.35,
            Self::Dirt => 0.55,
            Self::Gravel => 0.85,
            Self::Mud => 0.72,
            Self::Water => 0.62,
            Self::Rock => 1.15,
        }
    }

    /// Normalized lateral peak friction coefficient relative to `tire_grip_dirt`.
    fn grip_scale(self, cfg: &VehicleConfig) -> f32 {
        let base = cfg.tire_grip_dirt.max(0.1);
        match self {
            Self::Air => 0.0,
            Self::Dirt => 1.0,
            Self::Gravel => 0.90,
            Self::Mud => cfg.tire_grip_mud / base,
            Self::Water => cfg.tire_grip_water / base,
            Self::Rock => 1.12,
            Self::Wood => 1.06,
        }
    }

    /// Pacejka-lite stiffness factor `B` (higher = sharper bite, lower = progressive drift).
    fn slip_stiffness(self) -> f32 {
        match self {
            Self::Air => 1.0,
            Self::Wood => 5.6,
            Self::Rock => 5.2,
            Self::Dirt => 4.2,
            Self::Gravel => 3.4,
            Self::Mud => 2.5,
            Self::Water => 2.2,
        }
    }

    /// Longitudinal drive efficiency multiplier (mud/water/gravel bleed torque).
    fn drive_efficiency(self) -> f32 {
        match self {
            Self::Air => 0.0,
            Self::Wood => 1.04,
            Self::Rock => 1.02,
            Self::Dirt => 1.0,
            Self::Gravel => 0.94,
            Self::Mud => 0.72,
            Self::Water => 0.76,
        }
    }

    /// Extra viscous rolling drag on soft/deformable surfaces.
    fn rolling_drag(self) -> f32 {
        match self {
            Self::Air => 0.0,
            Self::Wood => 0.02,
            Self::Rock => 0.04,
            Self::Dirt => 0.06,
            Self::Gravel => 0.10,
            Self::Mud => 0.30,
            Self::Water => 0.24,
        }
    }
}

#[derive(Component, Clone, Debug, Default, Serialize, Deserialize)]
pub struct VehicleInput {
    /// `-1.0` (brake / reverse) to `+1.0` (full throttle).
    pub throttle: f32,
    /// `-1.0` (left) to `+1.0` (right).
    pub steer: f32,
    pub handbrake: bool,
    pub nitro: bool,
    pub reset: bool,
    pub toggle_lights: bool,
}

/// Static tuning specifications for the 4x4 offroad trophy truck.
#[derive(Component, Clone, Debug, Serialize, Deserialize)]
pub struct VehicleConfig {
    /// Local wheel anchor offsets relative to chassis centre (FL, FR, RL, RR).
    pub wheel_offsets: [Vec3; 4],
    pub wheel_radius: f32,
    pub rest_length: f32,
    /// Per-wheel linear spring constant (normalized chassis mass = 1.0).
    /// Total equilibrium sag at `gravity = 21.0`: `4 * 14.5 * (c + 0.55*c^3) = 21` → `c ≈ 0.34`.
    pub spring_stiffness: f32,
    /// Progressive spring stiffening exponent multiplier (`k * (1 + prog * c^2)`).
    pub spring_progression: f32,
    /// Bump-stop onset normalized compression (0..1).
    pub bump_stop_start: f32,
    /// Hard bump-stop stiffness beyond `bump_stop_start`.
    pub bump_stop_stiffness: f32,
    /// Per-wheel compression damping (when wheel moves up into wheel well).
    pub damper_compression: f32,
    /// Per-wheel rebound damping (when wheel droops down toward ground).
    pub damper_rebound: f32,
    /// Anti-roll bar force transfer stiffness (front axle, rear axle).
    pub arb_stiffness_front: f32,
    pub arb_stiffness_rear: f32,
    pub gravity: f32,
    pub engine_accel: f32,
    pub reverse_accel: f32,
    pub brake_decel: f32,
    pub nitro_accel: f32,
    pub max_speed: f32,
    pub max_nitro_speed: f32,
    pub max_reverse_speed: f32,
    pub max_steer_rad: f32,
    /// Peak lateral grip multiplier on packed dirt (m/s^2 per unit load).
    pub tire_grip_dirt: f32,
    pub tire_grip_mud: f32,
    pub tire_grip_water: f32,
    pub handbrake_grip: f32,
    pub roll_damping: f32,
    pub pitch_damping: f32,
    pub yaw_damping: f32,
    pub angular_stiffness_pitch: f32,
    pub angular_stiffness_roll: f32,
    pub rolling_resistance: f32,
    pub air_drag: f32,
    pub air_pitch_control: f32,
    pub air_steer_control: f32,
    pub downforce: f32,
    pub chassis_half_extents: Vec3,
    /// Longitudinal contact fan half-length emulating tire tread footprint.
    pub tire_patch_half_len: f32,
    /// Chassis body normal blend ratio into suspension push (`0` = chassis up, `1` = ground normal).
    pub susp_normal_blend: f32,
}

impl Default for VehicleConfig {
    fn default() -> Self {
        Self {
            // Wide desert-truck stance: front at -Z (vehicle forward = -Z).
            wheel_offsets: [
                Vec3::new(-0.98, -0.18, -1.52), // FL
                Vec3::new(0.98, -0.18, -1.52),  // FR
                Vec3::new(-0.98, -0.18, 1.48),  // RL
                Vec3::new(0.98, -0.18, 1.48),   // RR
            ],
            wheel_radius: 0.49,
            rest_length: 0.68,
            spring_stiffness: 14.5,
            spring_progression: 0.55,
            bump_stop_start: 0.85,
            bump_stop_stiffness: 88.0,
            damper_compression: 3.65,
            damper_rebound: 2.55,
            arb_stiffness_front: 11.5,
            arb_stiffness_rear: 9.0,
            gravity: 21.0,
            engine_accel: 23.0,
            reverse_accel: 13.5,
            brake_decel: 29.0,
            nitro_accel: 17.0,
            max_speed: 37.0,
            max_nitro_speed: 49.0,
            max_reverse_speed: 14.5,
            max_steer_rad: 0.58,
            tire_grip_dirt: 11.8,
            tire_grip_mud: 6.2,
            tire_grip_water: 5.5,
            handbrake_grip: 2.4,
            roll_damping: 5.4,
            pitch_damping: 4.8,
            yaw_damping: 3.6,
            angular_stiffness_pitch: 6.5,
            angular_stiffness_roll: 8.5,
            rolling_resistance: 0.55,
            air_drag: 0.011,
            air_pitch_control: 1.5,
            air_steer_control: 1.15,
            downforce: 0.065,
            chassis_half_extents: Vec3::new(0.95, 0.42, 2.25),
            tire_patch_half_len: 0.22,
            susp_normal_blend: 0.36,
        }
    }
}

/// Runtime state of a simulated vehicle (read by render/HUD/particles/camera).
#[derive(Component, Clone, Debug, Serialize, Deserialize)]
pub struct VehicleState {
    pub steer_angle: f32,
    /// Per-front-wheel Ackermann steer angles (`[FL, FR]`) in radians.
    pub wheel_steer_angles: [f32; 2],
    pub throttle_smooth: f32,
    pub braking: bool,
    pub handbrake: bool,
    pub nitro_active: bool,
    pub nitro_fuel: f32,
    pub lights_on: bool,
    pub rpm: f32,
    pub gear: i8,
    pub shift_cooldown: f32,
    pub forward_speed: f32,
    pub speed_mps: f32,
    pub lateral_slip: f32,
    pub in_water: bool,
    pub water_depth: f32,
    pub on_mud: bool,
    pub airborne: bool,
    pub dominant_surface: WheelSurface,
    pub wheel_compression: [f32; 4],
    pub wheel_contact: [bool; 4],
    pub wheel_spin: [f32; 4],
    pub wheel_contact_points: [Vec3A; 4],
    pub wheel_hit_normal: [Vec3A; 4],
    pub wheel_surface: [WheelSurface; 4],
    /// Normalized vertical load per wheel (`~1.0` at static rest).
    pub wheel_load: [f32; 4],
    /// Lateral slip angle in radians per wheel.
    pub wheel_slip_angle: [f32; 4],
    /// Longitudinal slip intensity (`0` = pure roll, `>0` = wheelspin, `<0` = lock/brake).
    pub wheel_slip_ratio: [f32; 4],
    /// Filtered chassis acceleration in local space (`+X` right, `+Y` up, `-Z` forward) in m/s².
    pub chassis_accel_local: Vec3A,
    /// Previous tick's linear velocity (for finite-difference G-force calculation).
    pub prev_linear_vel: Vec3A,
    /// Landing vertical impact impulse (`m/s` absorbed on touchdown, decays externally or per tick).
    pub last_landing_impulse: f32,
    pub prev_airborne: bool,
    pub prev_toggle_lights: bool,
    pub spawn_position: Vec3A,
    pub spawn_yaw: f32,
    pub last_safe_position: Vec3A,
    pub last_safe_yaw: f32,
    pub reset_cooldown: f32,
    pub next_checkpoint: usize,
    pub checkpoints_hit: u32,
    pub lap: u32,
    pub race_time_secs: f32,
    pub lap_start_secs: f32,
    pub best_lap_secs: f32,
}

impl VehicleState {
    pub fn at_spawn(pos: Vec3A, yaw: f32) -> Self {
        Self {
            steer_angle: 0.0,
            wheel_steer_angles: [0.0; 2],
            throttle_smooth: 0.0,
            braking: false,
            handbrake: false,
            nitro_active: false,
            nitro_fuel: 100.0,
            lights_on: true,
            rpm: 950.0,
            gear: 1,
            shift_cooldown: 0.0,
            forward_speed: 0.0,
            speed_mps: 0.0,
            lateral_slip: 0.0,
            in_water: false,
            water_depth: 0.0,
            on_mud: false,
            airborne: false,
            dominant_surface: WheelSurface::Air,
            wheel_compression: [0.34; 4],
            wheel_contact: [false; 4],
            wheel_spin: [0.0; 4],
            wheel_contact_points: [pos; 4],
            wheel_hit_normal: [Vec3A::Y; 4],
            wheel_surface: [WheelSurface::Air; 4],
            wheel_load: [0.0; 4],
            wheel_slip_angle: [0.0; 4],
            wheel_slip_ratio: [0.0; 4],
            chassis_accel_local: Vec3A::ZERO,
            prev_linear_vel: Vec3A::ZERO,
            last_landing_impulse: 0.0,
            prev_airborne: false,
            prev_toggle_lights: false,
            spawn_position: pos,
            spawn_yaw: yaw,
            last_safe_position: pos,
            last_safe_yaw: yaw,
            reset_cooldown: 0.0,
            next_checkpoint: 0,
            checkpoints_hit: 0,
            lap: 1,
            race_time_secs: 0.0,
            lap_start_secs: 0.0,
            best_lap_secs: 0.0,
        }
    }
}

/// Marker on the player-driven vehicle entity.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct LocalVehicle;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CourseCheckpoint {
    pub position: Vec3A,
    pub radius: f32,
    pub yaw_rad: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MudZone {
    pub center: Vec2,
    pub radius: f32,
}

/// Axis-aligned bounding volume labeling a surface type (e.g. timber bridge deck).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SurfaceZone {
    pub min: Vec3A,
    pub max: Vec3A,
    pub surface: WheelSurface,
}

impl SurfaceZone {
    pub fn contains(&self, p: Vec3) -> bool {
        p.x >= self.min.x
            && p.x <= self.max.x
            && p.y >= self.min.y
            && p.y <= self.max.y
            && p.z >= self.min.z
            && p.z <= self.max.z
    }
}

/// Resource describing water level, mud patches, wood/special zones, trail line, and checkpoints.
#[derive(Resource, Clone, Debug, Default, Serialize, Deserialize)]
pub struct VehicleCourse {
    pub water_level: Option<f32>,
    pub mud_zones: Vec<MudZone>,
    #[serde(default)]
    pub wood_zones: Vec<SurfaceZone>,
    #[serde(default)]
    pub trail_points: Vec<Vec2>,
    pub checkpoints: Vec<CourseCheckpoint>,
    /// World XZ play boundary clamp (`half_extent - margin`).
    pub world_half_extent: f32,
}

impl VehicleCourse {
    pub fn is_mud_at(&self, x: f32, z: f32) -> bool {
        let p = Vec2::new(x, z);
        self.mud_zones
            .iter()
            .any(|zone| p.distance_squared(zone.center) <= zone.radius * zone.radius)
    }

    pub fn is_on_wood(&self, p: Vec3) -> bool {
        self.wood_zones.iter().any(|z| z.contains(p))
    }

    /// True if XZ point lies within the gravel trail corridor (~5.5 m half-width).
    pub fn is_on_trail(&self, x: f32, z: f32) -> bool {
        if self.trail_points.len() < 2 {
            return false;
        }
        let p = Vec2::new(x, z);
        let max_sq = 5.5 * 5.5;
        let n = self.trail_points.len();
        for i in 0..n {
            let a = self.trail_points[i];
            let b = self.trail_points[(i + 1) % n];
            let ab = b - a;
            let len_sq = ab.length_squared();
            let t = if len_sq > 1e-4 {
                ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let proj = a + ab * t;
            if p.distance_squared(proj) <= max_sq {
                return true;
            }
        }
        false
    }

    pub fn classify_surface(&self, contact: Vec3, normal: Vec3) -> WheelSurface {
        if let Some(wl) = self.water_level {
            if contact.y < wl - 0.04 {
                return WheelSurface::Water;
            }
        }
        if self.is_on_wood(contact) {
            return WheelSurface::Wood;
        }
        if self.is_mud_at(contact.x, contact.z) {
            return WheelSurface::Mud;
        }
        if normal.y < 0.84 {
            return WheelSurface::Rock;
        }
        if self.is_on_trail(contact.x, contact.z) {
            return WheelSurface::Gravel;
        }
        WheelSurface::Dirt
    }
}

/// Computes Ackermann front wheel angles (`[FL, FR]`) so the inner tire cuts a
/// tighter radius than the outer tire (matching true steering geometry).
/// Positive `center_steer` turns LEFT (`FL` is inner wheel, sharper angle).
fn ackermann_angles(center_steer: f32, wheelbase: f32, track_width: f32) -> [f32; 2] {
    if center_steer.abs() < 1e-4 {
        return [0.0, 0.0];
    }
    let turn_r = wheelbase / center_steer.tan();
    let half_track = track_width * 0.5;
    let fl = (wheelbase / (turn_r - half_track)).atan();
    let fr = (wheelbase / (turn_r + half_track)).atan();
    // Guard extreme degenerate angles near huge steer commands.
    [fl.clamp(-0.78, 0.78), fr.clamp(-0.78, 0.78)]
}

/// Normalized engine torque curve peaking near ~4500 RPM with soft redline roll-off.
fn engine_torque_curve(rpm: f32) -> f32 {
    let r = rpm.clamp(900.0, 7500.0);
    if r < 4500.0 {
        // Low-end diesel/V8 trophy-truck grunt building smoothly to peak torque.
        let t = (r - 900.0) / 3600.0;
        0.72 + 0.33 * (t * std::f32::consts::FRAC_PI_2).sin()
    } else {
        let t = ((r - 4500.0) / 3000.0).clamp(0.0, 1.0);
        1.05 - 0.32 * t * t
    }
}

/// 5-speed automatic transmission with upshift/downshift hysteresis to prevent hunting.
fn compute_gear_and_rpm(
    current_gear: i8,
    shift_cooldown: &mut f32,
    forward_speed: f32,
    throttle: f32,
    nitro: bool,
    dt: f32,
) -> (i8, f32) {
    *shift_cooldown = (*shift_cooldown - dt).max(0.0);
    const GEAR_TOPS: [f32; 5] = [10.0, 17.5, 25.5, 34.0, 49.0];
    let abs_spd = forward_speed.abs();

    if forward_speed < -0.75 {
        let rpm = (1100.0 + (abs_spd / 14.5).clamp(0.0, 1.0) * 5600.0).min(7200.0);
        return (-1, rpm);
    }
    if abs_spd < 0.35 && throttle.abs() < 0.05 {
        return (1, 950.0);
    }

    let mut gear = current_gear.clamp(1, 5);
    if *shift_cooldown <= 0.0 {
        let idx = (gear - 1) as usize;
        let upshift_spd = GEAR_TOPS[idx] * if nitro { 0.96 } else { 0.90 };
        let downshift_spd = if idx == 0 {
            0.0
        } else {
            GEAR_TOPS[idx - 1] * 0.62
        };
        if gear < 5 && abs_spd > upshift_spd {
            gear += 1;
            *shift_cooldown = 0.24;
        } else if gear > 1 && abs_spd < downshift_spd {
            gear -= 1;
            *shift_cooldown = 0.22;
        }
    }

    let idx = (gear - 1) as usize;
    let low = if idx == 0 {
        0.0
    } else {
        GEAR_TOPS[idx - 1] * 0.48
    };
    let high = GEAR_TOPS[idx];
    let norm = ((abs_spd - low) / (high - low).max(1.0)).clamp(0.0, 1.0);
    let boost_rpm = if nitro { 620.0 } else { 0.0 };
    let rpm = (1350.0 + norm * 5250.0 + throttle.max(0.0) * 420.0 + boost_rpm).clamp(900.0, 7450.0);
    (gear, rpm)
}

/// Safe Pacejka-lite lateral tire force per unit vertical load.
/// Smoothly transitions from low-speed viscous damping (no divide-by-zero or
/// slope sliding) into a saturating Pacejka Magic-Formula curve at driving speed.
fn pacejka_lite_lateral(
    lat_vel: f32,
    long_vel: f32,
    peak_mu: f32,
    stiffness_b: f32,
) -> (f32, f32) {
    let v_long_abs = long_vel.abs();
    let slip_angle = (-lat_vel / v_long_abs.max(2.4)).atan();
    // Low-speed viscous stabilizer guarantees zero creeping when parked on hills.
    let viscous_f = -lat_vel * peak_mu * 0.52;
    // Pacejka Magic Formula (shape C=1.42 gives smooth drift drop-off past peak).
    let pac_norm = (1.42 * (stiffness_b * slip_angle).atan()).sin();
    let pac_f = pac_norm * peak_mu * 1.45;
    let blend = ((v_long_abs - 0.8) / 3.2).clamp(0.0, 1.0);
    (viscous_f * (1.0 - blend) + pac_f * blend, slip_angle)
}

struct WheelHit {
    dist: f32,
    normal: Vec3,
    contact: Vec3,
}

/// Casts a 3-point longitudinal contact fan (`center`, `front edge`, `rear edge`)
/// mimicking the curved bottom arc of an offroad tire so ramps, rocks, and ridge
/// crests compress the suspension progressively instead of snagging.
fn cast_wheel_fan(
    physics_world: &PhysicsWorld,
    world_anchor: Vec3,
    up: Vec3,
    wheel_fwd: Vec3,
    ray_max: f32,
    patch_half_len: f32,
    edge_rise: f32,
) -> Option<WheelHit> {
    let filter = QueryFilter::default();
    let ray_dir_na = rapier3d::na::Vector3::new(-up.x, -up.y, -up.z);
    let offsets = [
        (0.0_f32, 0.0_f32),
        (patch_half_len, edge_rise),
        (-patch_half_len, edge_rise),
    ];

    let mut weighted_dist = 0.0f32;
    let mut best_dist = f32::MAX;
    let mut norm_sum = Vec3::ZERO;
    let mut contact_sum = Vec3::ZERO;
    let mut weight_sum = 0.0f32;

    for (idx, (fwd_off, rise)) in offsets.iter().enumerate() {
        let origin = world_anchor + wheel_fwd * *fwd_off;
        // Edge rays start slightly higher (or shorter by `edge_rise`) matching tire curvature.
        let max_len = (ray_max - *rise).max(0.1);
        let ray = rapier3d::geometry::Ray::new(
            rapier3d::na::Point3::new(origin.x, origin.y, origin.z),
            ray_dir_na,
        );
        if let Some((_, hit)) = physics_world.query_pipeline.cast_ray_and_get_normal(
            &physics_world.rigid_bodies,
            &physics_world.colliders,
            &ray,
            max_len,
            true,
            filter,
        ) {
            let n = Vec3::new(hit.normal.x, hit.normal.y, hit.normal.z).normalize_or_zero();
            // Reject vertical walls hit grazing by the side of the tire edge rays.
            if n.y < 0.28 {
                continue;
            }
            // Adjust edge hit distance by tire curvature rise so flat ground reads identical across all 3 rays.
            let eff_dist = (hit.toi + *rise).clamp(0.0, ray_max);
            let w = if idx == 0 { 0.56 } else { 0.22 };
            weighted_dist += eff_dist * w;
            norm_sum += n * w;
            contact_sum += (origin - up * hit.toi) * w;
            weight_sum += w;
            if eff_dist < best_dist {
                best_dist = eff_dist;
            }
        }
    }

    if weight_sum <= 0.0 {
        return None;
    }

    // Bias slightly toward the highest contact (smallest dist) so curbs/lips lift the wheel proactively.
    let avg_dist = weighted_dist / weight_sum;
    let final_dist = avg_dist * 0.65 + best_dist * 0.35;
    let normal = (norm_sum / weight_sum).normalize_or_zero();
    let contact = contact_sum / weight_sum;
    Some(WheelHit {
        dist: final_dist,
        normal: if normal.length_squared() > 1e-4 {
            normal
        } else {
            up
        },
        contact,
    })
}

/// Deterministic 60 Hz vehicle physics tick.
pub fn sys_step_vehicles(
    physics_world: Res<PhysicsWorld>,
    course: Option<Res<VehicleCourse>>,
    mut query: Query<(
        &VehicleInput,
        &VehicleConfig,
        &mut VehicleState,
        &mut Transform3D,
        &mut Velocity,
    )>,
) {
    let dt = TIME_STEP;
    let water_level = course.as_ref().and_then(|c| c.water_level);
    let world_limit = course
        .as_ref()
        .map(|c| c.world_half_extent)
        .filter(|&w| w > 10.0)
        .unwrap_or(150.0);

    for (input, cfg, mut state, mut tf, mut vel) in &mut query {
        state.race_time_secs += dt;
        state.reset_cooldown = (state.reset_cooldown - dt).max(0.0);
        state.last_landing_impulse = (state.last_landing_impulse - dt * 6.0).max(0.0);

        if input.toggle_lights && !state.prev_toggle_lights {
            state.lights_on = !state.lights_on;
        }
        state.prev_toggle_lights = input.toggle_lights;

        if input.reset && state.reset_cooldown <= 0.0 {
            tf.translation = state.last_safe_position + Vec3A::new(0.0, 1.4, 0.0);
            tf.rotation = Quat::from_rotation_y(state.last_safe_yaw);
            vel.linear = Vec3A::ZERO;
            vel.angular = Vec3A::ZERO;
            state.prev_linear_vel = Vec3A::ZERO;
            state.chassis_accel_local = Vec3A::ZERO;
            state.last_landing_impulse = 0.0;
            state.reset_cooldown = 0.6;
            state.steer_angle = 0.0;
            state.wheel_steer_angles = [0.0; 2];
            state.nitro_active = false;
            continue;
        }

        let mut pos = Vec3::from(tf.translation);
        let mut rot = tf.rotation.normalize();
        let mut lin_vel = Vec3::from(vel.linear);
        let mut ang_vel = Vec3::from(vel.angular);

        let right = rot * Vec3::X;
        let up = rot * Vec3::Y;
        let forward = rot * Vec3::NEG_Z; // matches Bevy forward (-Z)

        let forward_speed = lin_vel.dot(forward);
        let abs_speed = lin_vel.length();

        // Speed-sensitive steering with snappier self-centering return than turn-in.
        let steer_fade = 1.0 - (abs_speed / 46.0).clamp(0.0, 0.54);
        let steer_in = input.steer.clamp(-1.0, 1.0);
        let mut target_steer = (-steer_in) * cfg.max_steer_rad * steer_fade;
        // Mild counter-steer assist when drifting fast on loose dirt/mud keeps powerslides intuitive.
        if !state.airborne && abs_speed > 7.5 && steer_in.abs() < 0.2 {
            let lat_speed = lin_vel.dot(right);
            let counter = (lat_speed / abs_speed.max(1.0)).clamp(-0.35, 0.35) * 0.28;
            target_steer = (target_steer - counter).clamp(-cfg.max_steer_rad, cfg.max_steer_rad);
        }
        let returning = target_steer.abs() < state.steer_angle.abs()
            || (target_steer * state.steer_angle < 0.0);
        let steer_rate = if returning { 10.2 } else { 6.4 } * dt;
        state.steer_angle += (target_steer - state.steer_angle) * steer_rate.min(1.0);

        let wheelbase = (cfg.wheel_offsets[WHEEL_RL].z - cfg.wheel_offsets[WHEEL_FL].z).abs().max(1.0);
        let track_width = (cfg.wheel_offsets[WHEEL_FR].x - cfg.wheel_offsets[WHEEL_FL].x).abs().max(0.5);
        state.wheel_steer_angles = ackermann_angles(state.steer_angle, wheelbase, track_width);

        let throttle_in = input.throttle.clamp(-1.0, 1.0);
        state.throttle_smooth += (throttle_in - state.throttle_smooth) * (10.5 * dt).min(1.0);
        state.handbrake = input.handbrake;

        // Nitro boost consumption / regen.
        let wants_nitro = input.nitro && throttle_in > 0.15 && state.nitro_fuel > 1.0;
        state.nitro_active = wants_nitro;
        if state.nitro_active {
            state.nitro_fuel = (state.nitro_fuel - 26.0 * dt).max(0.0);
        } else {
            state.nitro_fuel = (state.nitro_fuel + 8.5 * dt).min(100.0);
        }

        // Chassis water depth for buoyancy & body drag.
        let water_depth = water_level
            .map(|wl| (wl - (pos.y - 0.55)).max(0.0))
            .unwrap_or(0.0);
        let chassis_in_water = water_depth > 0.04;

        let mut total_force = Vec3::new(0.0, -cfg.gravity, 0.0);
        let mut total_torque = Vec3::ZERO;
        let mut wheels_on_ground = 0usize;
        let mut avg_surface_normal = Vec3::ZERO;
        let mut avg_lateral_slip = 0.0f32;
        let mut any_mud = false;
        let mut any_water = chassis_in_water;

        let ray_max = cfg.rest_length + cfg.wheel_radius;
        let edge_rise = (cfg.wheel_radius
            - (cfg.wheel_radius * cfg.wheel_radius
                - cfg.tire_patch_half_len * cfg.tire_patch_half_len)
                .max(0.01)
                .sqrt())
            .clamp(0.02, 0.12);

        // Pass 1: Contact fan + progressive spring/damper/bump-stop per corner.
        let mut hits: [Option<WheelHit>; 4] = [None, None, None, None];
        let mut raw_comp = [0.0f32; 4];
        let mut susp_mags = [0.0f32; 4];
        let mut wheel_surfaces = [WheelSurface::Air; 4];

        for i in 0..4 {
            let local_anchor = cfg.wheel_offsets[i];
            let world_anchor = pos + rot * local_anchor;
            let wheel_steer = if i < 2 {
                state.wheel_steer_angles[i]
            } else {
                0.0
            };
            let wheel_rot = Quat::from_axis_angle(up, wheel_steer);
            let wheel_fwd = (wheel_rot * forward).normalize_or_zero();

            if let Some(hit) = cast_wheel_fan(
                &physics_world,
                world_anchor,
                up,
                wheel_fwd,
                ray_max,
                cfg.tire_patch_half_len,
                edge_rise,
            ) {
                let comp = ((ray_max - hit.dist) / cfg.rest_length.max(0.05)).clamp(0.0, 1.35);
                let r = hit.contact - pos;
                let wheel_vel = lin_vel + ang_vel.cross(r);
                let spring_vel = wheel_vel.dot(up);

                // Progressive coil rate + hard bump-stop near full compression.
                let spring_f = cfg.spring_stiffness * (comp + cfg.spring_progression * comp * comp * comp)
                    + if comp > cfg.bump_stop_start {
                        (comp - cfg.bump_stop_start) * cfg.bump_stop_stiffness
                    } else {
                        0.0
                    };
                // Asymmetric damping: stiffer bump absorption (`spring_vel < 0`), plush rebound.
                let damp_k = if spring_vel < 0.0 {
                    cfg.damper_compression
                } else {
                    cfg.damper_rebound
                };
                let susp_mag = (spring_f - damp_k * spring_vel).max(0.0);

                let surface = course
                    .as_ref()
                    .map(|c| c.classify_surface(hit.contact, hit.normal))
                    .unwrap_or_else(|| {
                        if hit.normal.y < 0.84 {
                            WheelSurface::Rock
                        } else {
                            WheelSurface::Dirt
                        }
                    });
                if surface == WheelSurface::Mud {
                    any_mud = true;
                } else if surface == WheelSurface::Water {
                    any_water = true;
                }

                hits[i] = Some(hit);
                raw_comp[i] = comp;
                susp_mags[i] = susp_mag;
                wheel_surfaces[i] = surface;
            }
        }

        // Anti-roll bars transfer vertical force left<->right on each axle so corners stay planted.
        let mut arb_delta = [0.0f32; 4];
        if hits[WHEEL_FL].is_some() && hits[WHEEL_FR].is_some() {
            let f = (raw_comp[WHEEL_FL] - raw_comp[WHEEL_FR]) * cfg.arb_stiffness_front;
            arb_delta[WHEEL_FL] += f;
            arb_delta[WHEEL_FR] -= f;
        }
        if hits[WHEEL_RL].is_some() && hits[WHEEL_RR].is_some() {
            let r = (raw_comp[WHEEL_RL] - raw_comp[WHEEL_RR]) * cfg.arb_stiffness_rear;
            arb_delta[WHEEL_RL] += r;
            arb_delta[WHEEL_RR] -= r;
        }

        // Compute engine torque once per tick based on live RPM curve.
        let torque_mult = engine_torque_curve(state.rpm);
        let static_wheel_load = (cfg.gravity * 0.25).max(1.0);
        let mut surface_counts = [0u8; 7];

        // Pass 2: Apply suspension, ARB, traction-circle Pacejka-lite tire forces & torques.
        for i in 0..4 {
            let local_anchor = cfg.wheel_offsets[i];
            let world_anchor = pos + rot * local_anchor;
            let wheel_steer = if i < 2 {
                state.wheel_steer_angles[i]
            } else {
                0.0
            };
            let wheel_rot = Quat::from_axis_angle(up, wheel_steer);
            let wheel_fwd = (wheel_rot * forward).normalize_or_zero();
            let wheel_right = (wheel_rot * right).normalize_or_zero();

            if let Some(ref hit) = hits[i] {
                let normal = hit.normal;
                let susp_mag = (susp_mags[i] + arb_delta[i]).max(0.0);
                // Blend chassis up with ground normal for natural climbing on steep offroad berms.
                let push_dir = up.lerp(normal, cfg.susp_normal_blend).normalize_or_zero();
                let susp_force = push_dir * susp_mag;
                total_force += susp_force;

                // Exact right-handed lever torque (with mild vertical arm suppression against rollover spikes).
                let r = hit.contact - pos;
                let local_r = rot.conjugate() * r;
                let world_r_soft = rot * Vec3::new(local_r.x * 0.72, 0.0, local_r.z * 0.68);
                total_torque += world_r_soft.cross(susp_force) * 0.68;

                // Velocity at contact patch.
                let wheel_vel = lin_vel + ang_vel.cross(r);
                let fwd_proj = (wheel_fwd - normal * wheel_fwd.dot(normal)).normalize_or_zero();
                let right_proj = (wheel_right - normal * wheel_right.dot(normal)).normalize_or_zero();
                let v_long = wheel_vel.dot(fwd_proj);
                let v_lat = wheel_vel.dot(right_proj);

                // Normalized vertical load with gentle tire load sensitivity.
                let norm_load = (susp_mag / static_wheel_load).clamp(0.0, 2.3);
                let load_sens = (1.08 - 0.13 * (norm_load - 1.0).max(0.0)).clamp(0.82, 1.12);
                let surface = wheel_surfaces[i];
                let peak_mu = if state.handbrake && i >= 2 {
                    cfg.handbrake_grip
                } else {
                    cfg.tire_grip_dirt * surface.grip_scale(cfg)
                } * load_sens;

                // Lateral force (Pacejka-lite with safe low-speed viscous blend).
                let (mut f_lat, slip_angle) =
                    pacejka_lite_lateral(v_lat, v_long, peak_mu, surface.slip_stiffness());
                avg_lateral_slip += v_lat.abs();

                // Longitudinal drive / braking force (AWD 42% front / 58% rear bias).
                let axle_bias = if i < 2 { 0.42 } else { 0.58 } * 0.5;
                let max_spd = if state.nitro_active {
                    cfg.max_nitro_speed
                } else {
                    cfg.max_speed
                };
                let surf_eff = surface.drive_efficiency();

                let mut f_long = 0.0f32;
                let mut wheel_slip_r = 0.0f32;

                if state.handbrake && i >= 2 {
                    f_long = -v_long.clamp(-14.0, 14.0) * 1.9;
                    wheel_slip_r = -1.0;
                } else if throttle_in > 0.01 {
                    if v_long < -0.5 {
                        f_long = cfg.brake_decel * throttle_in * 0.28;
                        wheel_slip_r = -0.65 * throttle_in;
                    } else if v_long < max_spd {
                        let speed_falloff = (1.0 - (v_long / max_spd).powi(2)).clamp(0.18, 1.0);
                        let nitro_add = if state.nitro_active {
                            cfg.nitro_accel
                        } else {
                            0.0
                        };
                        f_long = (cfg.engine_accel * torque_mult * throttle_in * speed_falloff * surf_eff
                            + nitro_add)
                            * axle_bias;
                        // Extra wheelspin on low-grip surfaces or nitro launch.
                        if surface == WheelSurface::Mud || surface == WheelSurface::Water || state.nitro_active {
                            wheel_slip_r = (0.35 + 0.55 * throttle_in * (1.1 - surf_eff)).clamp(0.0, 1.2);
                        } else if f_long.abs() > peak_mu * norm_load * 0.25 {
                            wheel_slip_r = 0.22 * throttle_in;
                        }
                    }
                } else if throttle_in < -0.01 {
                    if v_long > 0.8 {
                        // Brake bias slightly forward (60/40) for authentic front dive.
                        let brake_bias = if i < 2 { 0.60 } else { 0.40 } * 0.5;
                        f_long = cfg.brake_decel * throttle_in * brake_bias;
                        wheel_slip_r = -0.55 * throttle_in.abs();
                    } else if v_long > -cfg.max_reverse_speed {
                        f_long = cfg.reverse_accel * throttle_in * surf_eff * axle_bias;
                        wheel_slip_r = 0.15;
                    }
                } else {
                    // Per-surface passive rolling drag.
                    f_long = -v_long * surface.rolling_drag();
                }

                // Combined traction circle (friction ellipse): heavy throttle/brake while
                // cornering smoothly steals lateral grip and lets the rear kick out naturally!
                let f_cap_lat = (peak_mu * norm_load * 0.30).max(0.45);
                let f_cap_long = (peak_mu * norm_load * 0.38).max(0.55)
                    + if state.nitro_active { cfg.nitro_accel * 0.35 } else { 0.0 };
                let u_lat = f_lat / f_cap_lat;
                let u_long = f_long / f_cap_long;
                let ellipse = u_lat * u_lat + u_long * u_long;
                if ellipse > 1.0 {
                    let scale = 1.0 / ellipse.sqrt();
                    // Keep slightly more longitudinal authority so throttle powers through drifts.
                    let long_scale = (scale * 1.08).min(1.0);
                    f_lat *= scale;
                    f_long *= long_scale;
                    if wheel_slip_r.abs() < 0.35 {
                        wheel_slip_r = if f_long >= 0.0 { 0.45 } else { -0.45 };
                    }
                }

                let tire_force = right_proj * f_lat + fwd_proj * f_long;
                total_force += tire_force;
                // Gentle longitudinal pitch torque (squat under throttle, dive under braking).
                total_torque += (rot * Vec3::new(local_r.x * 0.45, -0.18, local_r.z * 0.45))
                    .cross(fwd_proj * f_long)
                    * 0.25;

                // Keep chassis bottom out of hard ground intersections on huge landings.
                if hit.dist < cfg.wheel_radius * 0.80 {
                    let push = (cfg.wheel_radius * 0.80 - hit.dist).min(0.42);
                    pos += normal * (push * 0.38);
                    let vn = lin_vel.dot(normal);
                    if vn < 0.0 {
                        lin_vel -= normal * (vn * 0.62);
                    }
                }

                // Spin wheel visually according to ground speed + wheelspin / handbrake lock.
                if state.handbrake && i >= 2 {
                    // Locked rear wheels stop rotating!
                } else {
                    let spin_speed = v_long * (1.0 + wheel_slip_r * 0.75);
                    state.wheel_spin[i] =
                        (state.wheel_spin[i] - (spin_speed / cfg.wheel_radius.max(0.1)) * dt)
                            .rem_euclid(std::f32::consts::TAU);
                }

                state.wheel_compression[i] = raw_comp[i].clamp(0.0, 1.0);
                state.wheel_contact[i] = true;
                state.wheel_contact_points[i] = hit.contact.into();
                state.wheel_hit_normal[i] = normal.into();
                state.wheel_surface[i] = surface;
                state.wheel_load[i] = norm_load;
                state.wheel_slip_angle[i] = slip_angle;
                state.wheel_slip_ratio[i] = wheel_slip_r;
                avg_surface_normal += normal;
                wheels_on_ground += 1;
                surface_counts[surface as usize] += 1;
            } else {
                // Airborne wheel free-spin matches engine throttle or decays smoothly.
                let free_speed = if state.handbrake && i >= 2 {
                    0.0
                } else {
                    forward_speed * 0.65 + throttle_in * 18.0
                };
                state.wheel_spin[i] =
                    (state.wheel_spin[i] - (free_speed / cfg.wheel_radius.max(0.1)) * dt)
                        .rem_euclid(std::f32::consts::TAU);
                state.wheel_compression[i] =
                    (state.wheel_compression[i] - 5.2 * dt).max(0.0);
                state.wheel_contact[i] = false;
                state.wheel_contact_points[i] = (world_anchor - up * ray_max).into();
                state.wheel_hit_normal[i] = Vec3A::Y;
                state.wheel_surface[i] = WheelSurface::Air;
                state.wheel_load[i] = 0.0;
                state.wheel_slip_angle[i] = 0.0;
                state.wheel_slip_ratio[i] = 0.0;
            }
        }

        // Determine dominant ground surface for HUD badge / rumble scaling.
        state.dominant_surface = if wheels_on_ground == 0 {
            WheelSurface::Air
        } else if any_water {
            WheelSurface::Water
        } else if any_mud {
            WheelSurface::Mud
        } else {
            let mut best = WheelSurface::Dirt;
            let mut best_count = 0u8;
            for (idx, &count) in surface_counts.iter().enumerate() {
                if idx > 0 && count >= best_count {
                    best_count = count;
                    best = match idx {
                        1 => WheelSurface::Dirt,
                        2 => WheelSurface::Gravel,
                        3 => WheelSurface::Mud,
                        4 => WheelSurface::Water,
                        5 => WheelSurface::Rock,
                        6 => WheelSurface::Wood,
                        _ => WheelSurface::Dirt,
                    };
                }
            }
            best
        };

        state.on_mud = any_mud;
        state.water_depth = water_depth;
        state.in_water = any_water;
        state.airborne = wheels_on_ground == 0;
        if state.prev_airborne && !state.airborne {
            // Capture vertical touchdown impulse for spring-damper camera dip.
            state.last_landing_impulse = (-lin_vel.dot(up)).clamp(0.0, 14.0);
        }
        state.prev_airborne = state.airborne;

        state.braking = (throttle_in < -0.05 && forward_speed > 0.8)
            || (throttle_in > 0.05 && forward_speed < -0.8)
            || state.handbrake;
        state.lateral_slip = if wheels_on_ground > 0 {
            avg_lateral_slip / wheels_on_ground as f32
        } else {
            0.0
        };

        // Steering yaw torque scales with speed, flips in reverse, and opens wider on handbrake.
        if wheels_on_ground > 0 {
            let speed_factor = (forward_speed.abs() / 6.0).clamp(0.0, 1.0);
            let dir_sign = if forward_speed >= -0.2 { 1.0 } else { -1.0 };
            let surface_turn_mult = match state.dominant_surface {
                WheelSurface::Mud | WheelSurface::Water => 0.84,
                WheelSurface::Wood | WheelSurface::Rock => 1.06,
                _ => 1.0,
            };
            let yaw_rate = state.steer_angle
                * (3.75 + if state.handbrake { 1.45 } else { 0.0 })
                * speed_factor
                * dir_sign
                * surface_turn_mult;
            let local_ang = rot.conjugate() * ang_vel;
            let target_yaw_torque = (yaw_rate - local_ang.y) * 5.6;
            total_torque += up * target_yaw_torque;

            // Gentle anti-flip / terrain alignment spring preserves natural body roll.
            let avg_n = avg_surface_normal.normalize_or_zero();
            if avg_n.y > 0.3 {
                let align = up.cross(avg_n);
                total_torque += right * (align.dot(right) * cfg.angular_stiffness_pitch)
                    + forward * (align.dot(forward) * cfg.angular_stiffness_roll);
            }

            // Aerodynamic downforce plants tires at high speed.
            total_force -= up * (forward_speed * forward_speed * cfg.downforce).min(13.0);
        } else {
            // Subtle mid-air control on canyon jumps.
            total_torque += right * (throttle_in * cfg.air_pitch_control)
                + up * (-steer_in * cfg.air_steer_control * 0.65);
        }

        // Rolling resistance, quadratic aero drag, mud drag & creek water drag/buoyancy.
        if wheels_on_ground > 0 && throttle_in.abs() < 0.05 && !state.nitro_active {
            total_force -= lin_vel * cfg.rolling_resistance;
        }
        let mud_drag = if any_mud && wheels_on_ground > 0 { 0.72 } else { 0.0 };
        let water_drag = if chassis_in_water {
            1.15 * water_depth.clamp(0.15, 1.2)
        } else if any_water {
            0.35
        } else {
            0.0
        };
        total_force -= lin_vel * (cfg.air_drag * abs_speed + mud_drag + water_drag);
        if chassis_in_water {
            total_force.y += (water_depth * 18.0).min(14.0);
        }

        // Integrate linear velocity & position.
        lin_vel += total_force * dt;
        let hard_cap = cfg.max_nitro_speed + 6.0;
        if lin_vel.length_squared() > hard_cap * hard_cap {
            lin_vel = lin_vel.normalize() * hard_cap;
        }
        pos += lin_vel * dt;

        // 6 lightweight chassis body/bumper/rocker collision probes against static
        // walls, barriers, bridge rails, cabin sides, and steep canyon cliffs.
        let filter = QueryFilter::default();
        let he = cfg.chassis_half_extents;
        let body_probes: [(Vec3, Vec3, f32); 6] = [
            // Front bumper left / right
            (Vec3::new(-he.x * 0.72, 0.25, -he.z + 0.35), Vec3::NEG_Z, 0.45),
            (Vec3::new(he.x * 0.72, 0.25, -he.z + 0.35), Vec3::NEG_Z, 0.45),
            // Rear bumper left / right
            (Vec3::new(-he.x * 0.72, 0.25, he.z - 0.35), Vec3::Z, 0.45),
            (Vec3::new(he.x * 0.72, 0.25, he.z - 0.35), Vec3::Z, 0.45),
            // Side rockers left / right
            (Vec3::new(-he.x + 0.28, 0.25, 0.0), Vec3::NEG_X, 0.38),
            (Vec3::new(he.x - 0.28, 0.25, 0.0), Vec3::X, 0.38),
        ];
        for (local_o, local_d, probe_len) in body_probes {
            let origin = pos + rot * local_o;
            let dir = (rot * local_d).normalize_or_zero();
            let ray = rapier3d::geometry::Ray::new(
                rapier3d::na::Point3::new(origin.x, origin.y, origin.z),
                rapier3d::na::Vector3::new(dir.x, dir.y, dir.z),
            );
            if let Some((_, hit)) = physics_world.query_pipeline.cast_ray_and_get_normal(
                &physics_world.rigid_bodies,
                &physics_world.colliders,
                &ray,
                probe_len,
                true,
                filter,
            ) {
                let n = Vec3::new(hit.normal.x, hit.normal.y, hit.normal.z).normalize_or_zero();
                // Ignore drivable hills/ramps so steep inclines never kick the bumper backwards.
                if n.y > 0.62 {
                    continue;
                }
                let pen = (probe_len - hit.toi).clamp(0.0, probe_len);
                pos += n * (pen * 0.85);
                let vn = lin_vel.dot(n);
                if vn < 0.0 {
                    // Mild restitution scrape + wall yaw nudge.
                    lin_vel -= n * (vn * 1.18);
                    lin_vel *= 0.96;
                    let impact_torque = (origin - pos).cross(n * (-vn * 0.32));
                    ang_vel += Vec3::new(0.0, impact_torque.y.clamp(-2.5, 2.5), 0.0);
                }
            }
        }

        // World perimeter safety wall so vehicle stays in canyon basin.
        if pos.x.abs() > world_limit {
            pos.x = pos.x.clamp(-world_limit, world_limit);
            lin_vel.x *= -0.25;
        }
        if pos.z.abs() > world_limit {
            pos.z = pos.z.clamp(-world_limit, world_limit);
            lin_vel.z *= -0.25;
        }

        // Integrate angular velocity with local damping.
        ang_vel += total_torque * dt;
        let mut local_ang = rot.conjugate() * ang_vel;
        local_ang.x *= (1.0 - cfg.pitch_damping * dt).max(0.0);
        local_ang.y *= (1.0 - cfg.yaw_damping * dt).max(0.0);
        local_ang.z *= (1.0 - cfg.roll_damping * dt).max(0.0);
        ang_vel = rot * local_ang;

        let ang_speed = ang_vel.length();
        if ang_speed > 1e-4 {
            let delta_q = Quat::from_axis_angle(ang_vel / ang_speed, ang_speed * dt);
            rot = (delta_q * rot).normalize();
        }

        // Prevent sinking below seabed if water/terrain collision ever misses at spawn.
        if pos.y < -15.0 {
            pos = Vec3::from(state.last_safe_position) + Vec3::Y * 1.5;
            rot = Quat::from_rotation_y(state.last_safe_yaw);
            lin_vel = Vec3::ZERO;
            ang_vel = Vec3::ZERO;
        }

        // Soft anti-flip guard: recover gently if roof hits ground at low speed.
        if (rot * Vec3::Y).y < 0.15 && abs_speed < 4.0 && state.reset_cooldown <= 0.0 {
            let fwd_raw = rot * Vec3::NEG_Z;
            let fwd = Vec3::new(fwd_raw.x, 0.0, fwd_raw.z).normalize_or_zero();
            let yaw = if fwd.length_squared() > 1e-3 {
                (-fwd.x).atan2(-fwd.z)
            } else {
                state.last_safe_yaw
            };
            pos.y += 1.25;
            rot = Quat::from_rotation_y(yaw);
            ang_vel = Vec3::ZERO;
            state.reset_cooldown = 1.0;
        }

        // Compute filtered local acceleration (G-force telemetry for camera feedback).
        let raw_accel_world = (lin_vel - Vec3::from(state.prev_linear_vel)) / dt;
        let raw_accel_local = rot.conjugate() * raw_accel_world;
        let clamped_local = Vec3::new(
            raw_accel_local.x.clamp(-24.0, 24.0),
            raw_accel_local.y.clamp(-28.0, 28.0),
            raw_accel_local.z.clamp(-28.0, 28.0),
        );
        let cur_accel = Vec3::from(state.chassis_accel_local);
        state.chassis_accel_local = cur_accel.lerp(clamped_local, (8.5 * dt).min(1.0)).into();
        state.prev_linear_vel = lin_vel.into();

        tf.translation = pos.into();
        tf.rotation = rot;
        vel.linear = lin_vel.into();
        vel.angular = ang_vel.into();

        // Update derived telemetry.
        let fwd_after = (rot * Vec3::NEG_Z).dot(lin_vel);
        state.forward_speed = fwd_after;
        state.speed_mps = lin_vel.length();
        let cur_gear = state.gear;
        let nitro_on = state.nitro_active;
        let mut shift_cd = state.shift_cooldown;
        let (gear, rpm) = compute_gear_and_rpm(
            cur_gear,
            &mut shift_cd,
            fwd_after,
            throttle_in,
            nitro_on,
            dt,
        );
        state.shift_cooldown = shift_cd;
        state.gear = gear;
        state.rpm += (rpm - state.rpm) * (12.0 * dt).min(1.0);

        // Track last upright grounded position for instant R reset.
        if wheels_on_ground >= 3 && (rot * Vec3::Y).y > 0.72 && !chassis_in_water {
            let fwd_raw = rot * Vec3::NEG_Z;
            let fwd_xz = Vec3::new(fwd_raw.x, 0.0, fwd_raw.z).normalize_or_zero();
            if fwd_xz.length_squared() > 1e-3 {
                state.last_safe_position = pos.into();
                state.last_safe_yaw = (-fwd_xz.x).atan2(-fwd_xz.z);
            }
        }

        // Checkpoint & lap progression.
        if let Some(course) = course.as_ref() {
            if !course.checkpoints.is_empty() {
                let idx = state.next_checkpoint % course.checkpoints.len();
                let cp = &course.checkpoints[idx];
                let d_xz = Vec2::new(pos.x - cp.position.x, pos.z - cp.position.z).length();
                if d_xz <= cp.radius {
                    state.checkpoints_hit += 1;
                    state.nitro_fuel = (state.nitro_fuel + 22.0).min(100.0);
                    let next = (idx + 1) % course.checkpoints.len();
                    if next == 0 && state.checkpoints_hit >= course.checkpoints.len() as u32 {
                        let lap_time = state.race_time_secs - state.lap_start_secs;
                        if lap_time > 2.0
                            && (state.best_lap_secs <= 0.0 || lap_time < state.best_lap_secs)
                        {
                            state.best_lap_secs = lap_time;
                        }
                        state.lap += 1;
                        state.lap_start_secs = state.race_time_secs;
                    }
                    state.next_checkpoint = next;
                }
            }
        }
    }
}
