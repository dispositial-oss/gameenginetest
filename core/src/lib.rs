//! # FPS Engine Core - Shared Core Definitions
//!
//! This module exposes spatial components, gameplay structures, and physics resources
//! used globally across GGRS rollback, lag compensation, and debug rendering subsystems.

use bevy_ecs::prelude::*;
pub use glam;
pub use rapier3d;
pub use rustc_hash;
use glam::{Vec2, Vec3, Vec3A, Quat};
use rapier3d::prelude::*;
use serde::{Serialize, Deserialize};

pub mod serialization;
pub mod network;
pub mod lag_compensation;
pub mod debug_renderer;
pub mod math_utils;
pub mod movement;
pub mod combat;
pub mod map;
pub mod vehicle;

#[derive(bevy_ecs::schedule::ScheduleLabel, Clone, Debug, PartialEq, Eq, Hash)]
pub struct FixedUpdate;

pub const TIME_STEP: f32 = 1.0 / 60.0;

// =============================================================================
// ALIGNED SPATIAL COMPONENTS
// =============================================================================

#[derive(Component, Copy, Clone, Debug, Default, Serialize, Deserialize)]
#[repr(C, align(16))]
pub struct Transform3D {
    pub translation: Vec3A,
    pub rotation: Quat,
}

#[derive(Component, Copy, Clone, Debug, Default, Serialize, Deserialize)]
#[repr(C, align(16))]
pub struct PreviousTransform {
    pub translation: Vec3A,
    pub rotation: Quat,
}

#[derive(Component, Copy, Clone, Debug, Default, Serialize, Deserialize)]
#[repr(C, align(16))]
pub struct Velocity {
    pub linear: Vec3A,
    pub angular: Vec3A,
}

// =============================================================================
// GAMEPLAY & INPUT COMPONENTS
// =============================================================================

#[derive(Component, Copy, Clone, Debug, Default, Serialize, Deserialize)]
#[repr(C, align(16))]
pub struct InputState {
    pub mouse_delta: Vec2,
    pub movement_axis: Vec2,
    pub action_mask: u32,
    pub _padding: [u32; 3], // Align to 16 bytes
}

#[derive(Component, Clone, Debug, Serialize, Deserialize)]
#[repr(C, align(16))]
pub struct PlayerCamera {
    pub pitch: f32,
    pub yaw: f32,
    pub eye_offset: Vec3A,
}

impl Default for PlayerCamera {
    fn default() -> Self {
        Self {
            pitch: 0.0,
            yaw: 0.0,
            eye_offset: Vec3A::new(0.0, 0.70, 0.0),
        }
    }
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum FireMode {
    #[default]
    HitscanWithTracer,
    Projectile,
}

#[derive(Component, Clone, Debug, Serialize, Deserialize)]
pub struct Weapon {
    pub name: String,
    pub damage: f32,
    pub headshot_mult: f32,
    pub range: f32,
    pub base_spread: f32,
    pub ads_spread: f32,
    pub recoil_kick: f32,
    pub ads_fov_deg: f32,
    pub ads_speed_mult: f32,
    pub fire_cooldown_ticks: u32,
    pub mag_size: u16,
    pub reserve_max: u16,
    pub reload_ticks: u32,
    pub bullet_speed: f32,
    pub automatic: bool,
    pub mode: FireMode,
}

impl Default for Weapon {
    fn default() -> Self {
        Self::tactical_carbine()
    }
}

impl Weapon {
    pub fn tactical_carbine() -> Self {
        Self {
            name: "M4 Tactical".to_string(),
            damage: 25.0,
            headshot_mult: 1.8,
            range: 220.0,
            base_spread: 0.018,
            ads_spread: 0.0025,
            recoil_kick: 0.055,
            ads_fov_deg: 56.0,
            ads_speed_mult: 0.68,
            fire_cooldown_ticks: 6, // 600 RPM at 60 Hz
            mag_size: 30,
            reserve_max: 150,
            reload_ticks: 78, // 1.3 s at 60 Hz
            bullet_speed: 220.0,
            automatic: true,
            mode: FireMode::HitscanWithTracer,
        }
    }

    pub fn tactical_sidearm() -> Self {
        Self {
            name: "P220 Sidearm".to_string(),
            damage: 34.0,
            headshot_mult: 2.0,
            range: 140.0,
            base_spread: 0.012,
            ads_spread: 0.0018,
            recoil_kick: 0.08,
            ads_fov_deg: 62.0,
            ads_speed_mult: 0.85,
            fire_cooldown_ticks: 10,
            mag_size: 12,
            reserve_max: 72,
            reload_ticks: 54, // 0.9 s at 60 Hz
            bullet_speed: 190.0,
            automatic: false,
            mode: FireMode::HitscanWithTracer,
        }
    }
}

#[derive(Copy, Clone, Debug, Default, Serialize, Deserialize)]
pub struct WeaponSlotState {
    pub ammo_in_mag: u16,
    pub reserve_ammo: u16,
}

#[derive(Component, Clone, Debug, Serialize, Deserialize)]
pub struct WeaponInventory {
    pub active_slot: usize,
    pub next_fire_tick: u64,
    pub reload_end_tick: u64,
    pub is_reloading: bool,
    pub current_spread: f32,
    pub prev_fire_pressed: bool,
    pub prev_switch_mask: u32,
    pub weapons: Vec<Weapon>,
    pub slots: Vec<WeaponSlotState>,
}

impl Default for WeaponInventory {
    fn default() -> Self {
        Self::from_weapons(vec![Weapon::tactical_carbine(), Weapon::tactical_sidearm()])
    }
}

impl WeaponInventory {
    pub fn from_weapons(weapons: Vec<Weapon>) -> Self {
        let slots = weapons
            .iter()
            .map(|w| WeaponSlotState {
                ammo_in_mag: w.mag_size,
                reserve_ammo: w.reserve_max,
            })
            .collect();
        Self {
            active_slot: 0,
            next_fire_tick: 0,
            reload_end_tick: 0,
            is_reloading: false,
            current_spread: 0.0,
            prev_fire_pressed: false,
            prev_switch_mask: 0,
            weapons,
            slots,
        }
    }

    pub fn active_weapon(&self) -> Option<&Weapon> {
        self.weapons.get(self.active_slot)
    }

    pub fn active_slot_state(&self) -> Option<WeaponSlotState> {
        self.slots.get(self.active_slot).copied()
    }

    pub fn active_slot_state_mut(&mut self) -> Option<&mut WeaponSlotState> {
        self.slots.get_mut(self.active_slot)
    }
}

#[derive(Component, Clone, Debug, Serialize, Deserialize)]
pub struct KccCharacter {
    pub radius: f32,
    pub half_height: f32,
    pub max_slope_angle: f32,
    pub step_height: f32,
    pub is_grounded: bool,
    pub is_sprinting: bool,
    pub is_crouching: bool,
    pub is_sliding: bool,
    pub max_speed: f32,
    pub sprint_speed: f32,
    pub crouch_speed: f32,
    pub slide_speed: f32,
    pub slide_duration: f32,
    pub acceleration: f32,
    pub friction: f32,
    pub gravity: f32,
    pub jump_impulse: f32,
    pub fall_gravity_mult: f32,
    pub coyote_timer: f32,
    pub jump_buffer_timer: f32,
    pub slide_timer: f32,
    pub slide_cooldown: f32,
    pub ads_factor: f32,
    pub ground_snap_dist: f32,
    #[serde(skip)]
    pub col_handle: Option<ColliderHandle>,
}

impl Default for KccCharacter {
    fn default() -> Self {
        Self {
            radius: 0.4,
            half_height: 0.4,
            max_slope_angle: std::f32::consts::FRAC_PI_4,
            step_height: 0.35,
            is_grounded: false,
            is_sprinting: false,
            is_crouching: false,
            is_sliding: false,
            max_speed: 7.4,
            sprint_speed: 11.8,
            crouch_speed: 4.2,
            slide_speed: 14.8,
            slide_duration: 0.55,
            acceleration: 72.0,
            friction: 9.5,
            gravity: 28.0,
            jump_impulse: 10.2,
            fall_gravity_mult: 1.8,
            coyote_timer: 0.0,
            jump_buffer_timer: 0.0,
            slide_timer: 0.0,
            slide_cooldown: 0.0,
            ads_factor: 0.0,
            ground_snap_dist: 0.35,
            col_handle: None,
        }
    }
}

#[derive(Component, Clone, Debug, Default, Serialize, Deserialize)]
pub struct PlayerIndex(pub usize);

#[derive(Component)]
pub struct LocalPlayer;

#[derive(Component, Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Health {
    pub current: f32,
    pub max: f32,
}

impl Default for Health {
    fn default() -> Self {
        Self {
            current: 100.0,
            max: 100.0,
        }
    }
}

// =============================================================================
// PHYSICS & SYNCHRONIZATION RESOURCES
// =============================================================================

#[derive(Resource)]
pub struct PhysicsWorld {
    pub rigid_bodies: RigidBodySet,
    pub colliders: ColliderSet,
    pub query_pipeline: QueryPipeline,
    pub gravity: rapier3d::na::Vector3<f32>,
    pub integration_parameters: IntegrationParameters,
    pub broad_phase: rapier3d::geometry::BroadPhase,
    pub narrow_phase: rapier3d::geometry::NarrowPhase,
    pub island_manager: IslandManager,
    pub impulse_joint_set: ImpulseJointSet,
    pub multibody_joint_set: MultibodyJointSet,
    pub ccd_solver: CCDSolver,
    pub physics_pipeline: PhysicsPipeline,
}

impl PhysicsWorld {
    pub fn new(gravity_vec: Vec3) -> Self {
        Self {
            rigid_bodies: RigidBodySet::new(),
            colliders: ColliderSet::new(),
            query_pipeline: QueryPipeline::new(),
            gravity: rapier3d::na::Vector3::new(gravity_vec.x, gravity_vec.y, gravity_vec.z),
            integration_parameters: IntegrationParameters::default(),
            broad_phase: rapier3d::geometry::BroadPhase::new(),
            narrow_phase: rapier3d::geometry::NarrowPhase::new(),
            island_manager: IslandManager::new(),
            impulse_joint_set: ImpulseJointSet::new(),
            multibody_joint_set: MultibodyJointSet::new(),
            ccd_solver: CCDSolver::new(),
            physics_pipeline: PhysicsPipeline::new(),
        }
    }
}

#[derive(Resource, Default, Clone)]
pub struct EntityToPhysicsMap {
    pub entity_to_body: rustc_hash::FxHashMap<Entity, RigidBodyHandle>,
    pub body_to_entity: rustc_hash::FxHashMap<RigidBodyHandle, Entity>,
    pub entity_to_col: rustc_hash::FxHashMap<Entity, ColliderHandle>,
    pub col_to_entity: rustc_hash::FxHashMap<ColliderHandle, Entity>,
}

impl EntityToPhysicsMap {
    pub fn clear(&mut self) {
        self.entity_to_body.clear();
        self.body_to_entity.clear();
        self.entity_to_col.clear();
        self.col_to_entity.clear();
    }
    pub fn insert_body(&mut self, entity: Entity, handle: RigidBodyHandle) {
        self.entity_to_body.insert(entity, handle);
        self.body_to_entity.insert(handle, entity);
    }
    pub fn insert_collider(&mut self, entity: Entity, handle: ColliderHandle) {
        self.entity_to_col.insert(entity, handle);
        self.col_to_entity.insert(handle, entity);
    }
    pub fn get_body(&self, entity: Entity) -> Option<RigidBodyHandle> {
        self.entity_to_body.get(&entity).copied()
    }
    pub fn get_collider(&self, entity: Entity) -> Option<ColliderHandle> {
        self.entity_to_col.get(&entity).copied()
    }
    pub fn remove_entity(
        &mut self,
        entity: Entity,
        colliders: &mut ColliderSet,
        rigid_bodies: &mut RigidBodySet,
    ) {
        if let Some(col_handle) = self.entity_to_col.remove(&entity) {
            self.col_to_entity.remove(&col_handle);
            colliders.remove(col_handle, &mut IslandManager::new(), rigid_bodies, true);
        }
        if let Some(rb_handle) = self.entity_to_body.remove(&entity) {
            self.body_to_entity.remove(&rb_handle);
            rigid_bodies.remove(
                rb_handle,
                &mut IslandManager::new(),
                colliders,
                &mut ImpulseJointSet::new(),
                &mut MultibodyJointSet::new(),
                true,
            );
        }
    }
}

#[derive(Resource, Clone)]
pub struct TimeSync {
    pub accumulator_ns: u64,
    pub timestep_ns: u64,
    pub base_timestep_ns: u64,
    pub temporal_debt_ns: u64,
    pub alpha: f32,
    pub tick_count: u64,
    pub hard_resync_flag: bool,
    pub clock_filter: SlidingWindowFilter,
}

impl TimeSync {
    pub fn new(tick_rate_hz: u64) -> Self {
        let timestep = 1_000_000_000 / tick_rate_hz;
        Self {
            accumulator_ns: 0,
            timestep_ns: timestep,
            base_timestep_ns: timestep,
            temporal_debt_ns: 0,
            alpha: 0.0,
            tick_count: 0,
            hard_resync_flag: false,
            clock_filter: SlidingWindowFilter::default(),
        }
    }
}

#[derive(Clone, Default)]
pub struct SlidingWindowFilter {
    pub samples: Vec<i64>,
}
