//! # FPS Engine Core - Optimized Dynamic Serialization & State Restoration
//!
//! This module implements a zero-allocation-at-runtime serialization engine.
//! It supports dynamic entity/body counts while guaranteeing exactly zero heap
//! allocations during speculative rollback frames.

use bevy_ecs::prelude::*;
use glam::{Quat, Vec2, Vec3A};
use serde::{Deserialize, Serialize};
use rapier3d::prelude::ColliderHandle;

use crate::{
    EntityToPhysicsMap, InputState, KccCharacter, PhysicsWorld, PlayerCamera,
    PreviousTransform, Transform3D, Velocity, WeaponInventory, TimeSync, Health,
    combat::{BulletPool, BulletState, CombatScore, CombatTarget, LagCompensatedHitbox},
};

pub const MAX_WEAPON_SLOTS: usize = 4;

// =============================================================================
// ALIGNED DYNAMIC SNAPSHOT REPRESENTATIONS
// =============================================================================

#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[repr(C, align(16))]
pub struct EntityStatePod {
    pub translation: Vec3A,
    pub rotation: Quat,
    pub prev_translation: Vec3A,
    pub prev_rotation: Quat,
    pub linear_velocity: Vec3A,
    pub angular_velocity: Vec3A,
    pub camera_eye_offset: Vec3A,
    pub entity_bits: u64,
    pub next_fire_tick: u64,
    pub reload_end_tick: u64,
    pub camera_pitch: f32,
    pub camera_yaw: f32,
    pub input_mouse_delta_x: f32,
    pub input_mouse_delta_y: f32,
    pub input_movement_axis_x: f32,
    pub input_movement_axis_y: f32,
    pub input_action_mask: u32,
    pub prev_switch_mask: u32,
    pub kcc_radius: f32,
    pub kcc_half_height: f32,
    pub kcc_max_slope_angle: f32,
    pub kcc_step_height: f32,
    pub kcc_coyote_timer: f32,
    pub kcc_jump_buffer_timer: f32,
    pub kcc_slide_timer: f32,
    pub kcc_slide_cooldown: f32,
    pub kcc_ads_factor: f32,
    pub active_weapon_slot: u32,
    pub health_current: f32,
    pub health_max: f32,
    pub current_spread: f32,
    pub slot_ammo: [u16; MAX_WEAPON_SLOTS],
    pub slot_reserve: [u16; MAX_WEAPON_SLOTS],
    pub active: u8,
    pub kcc_is_grounded: u8,
    pub kcc_is_sprinting: u8,
    pub kcc_is_crouching: u8,
    pub kcc_is_sliding: u8,
    pub is_reloading: u8,
    pub prev_fire_pressed: u8,
    pub slot_count: u8,
    pub _padding: [u8; 12],
}

unsafe impl bytemuck::Pod for EntityStatePod {}
unsafe impl bytemuck::Zeroable for EntityStatePod {}

#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[repr(C, align(16))]
pub struct TargetStatePod {
    pub translation: Vec3A,
    pub hitbox_center: Vec3A,
    pub entity_bits: u64,
    pub dead_until_tick: u64,
    pub health_current: f32,
    pub health_max: f32,
    pub active: u8,
    pub is_dead: u8,
    pub _padding: [u8; 6],
}

unsafe impl bytemuck::Pod for TargetStatePod {}
unsafe impl bytemuck::Zeroable for TargetStatePod {}

#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[repr(C, align(16))]
pub struct RigidBodyStatePod {
    pub entity_bits: u64,
    pub active: u8,
    pub _padding1: [u8; 7],
    pub position: Vec3A,
    pub rotation: Quat,
    pub linvel: Vec3A,
    pub angvel: Vec3A,
}

unsafe impl bytemuck::Pod for RigidBodyStatePod {}
unsafe impl bytemuck::Zeroable for RigidBodyStatePod {}

#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[repr(C, align(16))]
pub struct BulletStatePod {
    pub shooter_entity_bits: u64,
    pub leased_at_tick: u64,
    pub active: u8,
    pub cosmetic_only: u8,
    pub _padding1: [u8; 2],
    pub damage: f32,
    pub _padding2: [u32; 2],
    pub velocity: Vec3A,
    pub translation: Vec3A,
}

unsafe impl bytemuck::Pod for BulletStatePod {}
unsafe impl bytemuck::Zeroable for BulletStatePod {}

/// Dynamic pre-allocated game state snapshot. 
/// Safe to serialize and clone without causing heap allocations during rollback.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct DynamicSnapshot {
    pub tick: u64,
    pub score: u32,
    pub kills: u32,
    pub entities: Vec<EntityStatePod>,
    pub entity_count: usize,
    pub targets: Vec<TargetStatePod>,
    pub target_count: usize,
    pub rigid_bodies: Vec<RigidBodyStatePod>,
    pub body_count: usize,
    pub bullets: Vec<BulletStatePod>,
    pub bullet_pool_next_idx: usize,
    pub checksum: u32,
}

impl Default for DynamicSnapshot {
    fn default() -> Self {
        Self {
            tick: 0,
            score: 0,
            kills: 0,
            entities: Vec::with_capacity(128),
            entity_count: 0,
            targets: Vec::with_capacity(64),
            target_count: 0,
            rigid_bodies: Vec::with_capacity(256),
            body_count: 0,
            bullets: Vec::with_capacity(256),
            bullet_pool_next_idx: 0,
            checksum: 0,
        }
    }
}

impl DynamicSnapshot {
    /// Produces a compact summary of the first differing fields against `other`
    /// for diagnosing GGRS checksum mismatches without allocating on clean ticks.
    pub fn diff_summary(&self, other: &Self) -> String {
        let mut parts = Vec::new();
        if self.tick != other.tick {
            parts.push(format!("tick {}!={}", self.tick, other.tick));
        }
        if self.score != other.score || self.kills != other.kills {
            parts.push(format!(
                "score/kills ({},{})!=({},{})",
                self.score, self.kills, other.score, other.kills
            ));
        }
        if self.entity_count != other.entity_count {
            parts.push(format!("entity_count {}!={}", self.entity_count, other.entity_count));
        } else {
            for i in 0..self.entity_count {
                let a = &self.entities[i];
                let b = &other.entities[i];
                if a != b {
                    parts.push(format!(
                        "ent[{i}] pos {:?}!={:?} vel {:?}!={:?} yaw {:.4}!={:.4} grd {}!={} act {}!={}",
                        a.translation, b.translation,
                        a.linear_velocity, b.linear_velocity,
                        a.camera_yaw, b.camera_yaw,
                        a.kcc_is_grounded, b.kcc_is_grounded,
                        a.input_action_mask, b.input_action_mask,
                    ));
                    break;
                }
            }
        }
        if self.target_count != other.target_count {
            parts.push(format!("target_count {}!={}", self.target_count, other.target_count));
        } else {
            for i in 0..self.target_count {
                let a = &self.targets[i];
                let b = &other.targets[i];
                if a != b {
                    parts.push(format!(
                        "tgt[{i}] pos {:?}!={:?} hp {:.1}!={:.1} dead {}!={}",
                        a.translation, b.translation,
                        a.health_current, b.health_current,
                        a.is_dead, b.is_dead,
                    ));
                    break;
                }
            }
        }
        if self.body_count != other.body_count {
            parts.push(format!("body_count {}!={}", self.body_count, other.body_count));
        } else {
            for i in 0..self.body_count {
                let a = &self.rigid_bodies[i];
                let b = &other.rigid_bodies[i];
                if a != b {
                    parts.push(format!(
                        "rb[{i}] bits={} act {}!={} pos {:?}!={:?} rot {:?}!={:?}",
                        a.entity_bits, a.active, b.active, a.position, b.position, a.rotation, b.rotation
                    ));
                    break;
                }
            }
        }
        if self.bullet_pool_next_idx != other.bullet_pool_next_idx {
            parts.push(format!(
                "bullet_next {}!={}",
                self.bullet_pool_next_idx, other.bullet_pool_next_idx
            ));
        }
        if parts.is_empty() {
            "checksum_only_diff".to_string()
        } else {
            parts.join(" | ")
        }
    }

    /// Resizes internal storage to target capacities.
    /// MUST be called outside the speculative rollback loop (e.g., on entity spawn).
    pub fn ensure_capacity(&mut self, entity_cap: usize, body_cap: usize) {
        if self.entities.len() < entity_cap {
            self.entities.resize(entity_cap, EntityStatePod::default());
        }
        if self.targets.len() < 64 {
            self.targets.resize(64, TargetStatePod::default());
        }
        if self.rigid_bodies.len() < body_cap {
            self.rigid_bodies.resize(body_cap, RigidBodyStatePod::default());
        }
        if self.bullets.len() < 256 {
            self.bullets.resize(256, BulletStatePod::default());
        }
    }

    /// Performs a high-speed, zero-allocation copy of state data.
    pub fn copy_from(&mut self, other: &Self) {
        self.tick = other.tick;
        self.score = other.score;
        self.kills = other.kills;
        self.entity_count = other.entity_count;
        self.target_count = other.target_count;
        self.body_count = other.body_count;
        self.checksum = other.checksum;

        // Ensure target buffers are large enough before copying
        self.ensure_capacity(other.entity_count, other.body_count);
        if self.targets.len() < other.target_count {
            self.targets.resize(other.target_count, TargetStatePod::default());
        }

        // Raw memory copy (memcpy) without reallocating heap memory
        self.entities[..other.entity_count].copy_from_slice(&other.entities[..other.entity_count]);
        self.targets[..other.target_count].copy_from_slice(&other.targets[..other.target_count]);
        self.rigid_bodies[..other.body_count].copy_from_slice(&other.rigid_bodies[..other.body_count]);
        self.bullets[..256].copy_from_slice(&other.bullets[..256]);
        self.bullet_pool_next_idx = other.bullet_pool_next_idx;
    }
}

// =============================================================================
// SNAPSHOT ARENA, ZERO-ALLOC RING & CACHED QUERIES
// =============================================================================

pub const SNAPSHOT_RING_SLOTS: usize = 32;

/// Copy-only handle stored inside GGRS `GameStateCell` so GGRS `save()`/`load()`
/// never clones heap-allocated `Vec` buffers during speculative rollback.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct SnapshotHandle {
    pub slot: usize,
    pub frame: i32,
    pub checksum: u32,
}

#[derive(Resource)]
pub struct SnapshotArena {
    pub scratch_buffer: DynamicSnapshot,
    pub ring: Vec<DynamicSnapshot>,
    pub ring_frames: Vec<i32>,
    pub scratch_col_remap: Vec<(Entity, ColliderHandle)>,
}

impl Default for SnapshotArena {
    fn default() -> Self {
        let mut scratch_buffer = DynamicSnapshot::default();
        scratch_buffer.ensure_capacity(128, 256);
        let mut ring = Vec::with_capacity(SNAPSHOT_RING_SLOTS);
        for _ in 0..SNAPSHOT_RING_SLOTS {
            let mut slot = DynamicSnapshot::default();
            slot.ensure_capacity(128, 256);
            ring.push(slot);
        }
        Self {
            scratch_buffer,
            ring,
            ring_frames: vec![-1; SNAPSHOT_RING_SLOTS],
            scratch_col_remap: Vec::with_capacity(128),
        }
    }
}

impl SnapshotArena {
    pub fn ensure_all_capacities(&mut self, entity_cap: usize, body_cap: usize) {
        self.scratch_buffer.ensure_capacity(entity_cap, body_cap);
        for slot in &mut self.ring {
            slot.ensure_capacity(entity_cap, body_cap);
        }
        if self.scratch_col_remap.capacity() < body_cap {
            self.scratch_col_remap
                .reserve(body_cap - self.scratch_col_remap.capacity());
        }
    }
}

#[derive(Resource)]
pub struct SerializationQueryCache {
    pub entity_query: QueryState<(
        Entity,
        &'static Transform3D,
        &'static PreviousTransform,
        &'static Velocity,
        &'static InputState,
        &'static PlayerCamera,
        &'static WeaponInventory,
        &'static KccCharacter,
        &'static Health,
    )>,
    pub target_query: QueryState<(
        Entity,
        &'static Transform3D,
        &'static Health,
        &'static LagCompensatedHitbox,
        &'static CombatTarget,
    )>,
}

impl SerializationQueryCache {
    pub fn new(world: &mut World) -> Self {
        Self {
            entity_query: world.query::<(
                Entity,
                &Transform3D,
                &PreviousTransform,
                &Velocity,
                &InputState,
                &PlayerCamera,
                &WeaponInventory,
                &KccCharacter,
                &Health,
            )>(),
            target_query: world.query::<(
                Entity,
                &Transform3D,
                &Health,
                &LagCompensatedHitbox,
                &CombatTarget,
            )>(),
        }
    }
}

#[derive(Resource)]
pub struct RestorationQueryCache {
    pub entity_query: QueryState<(
        Entity,
        &'static mut Transform3D,
        &'static mut PreviousTransform,
        &'static mut Velocity,
        &'static mut InputState,
        &'static mut PlayerCamera,
        &'static mut WeaponInventory,
        &'static mut KccCharacter,
        &'static mut Health,
    )>,
}

impl RestorationQueryCache {
    pub fn new(world: &mut World) -> Self {
        Self {
            entity_query: world.query::<(
                Entity,
                &mut Transform3D,
                &mut PreviousTransform,
                &mut Velocity,
                &mut InputState,
                &mut PlayerCamera,
                &mut WeaponInventory,
                &mut KccCharacter,
                &mut Health,
            )>(),
        }
    }
}

// =============================================================================
// DYNAMIC CAPACITY MAINTENANCE SYSTEM (RUNS OUTSIDE FIXED TIMESTEP)
// =============================================================================

/// Maintenance system that runs on frame boundaries. Resizes the snapshot arena
/// to accommodate newly spawned entities and physics bodies before rollback loops run.
pub fn sys_maintain_arena_capacity(
    query: Query<Entity, With<KccCharacter>>,
    physics_world: Res<PhysicsWorld>,
    mut arena: ResMut<SnapshotArena>,
) {
    let active_entities = query.iter().count();
    let active_bodies = physics_world.rigid_bodies.len();

    // Allocate 1.5x buffer capacity to prevent frequent heap reallocations
    let target_entity_cap = (active_entities * 3 / 2).max(128);
    let target_body_cap = (active_bodies * 3 / 2).max(256);

    arena.ensure_all_capacities(target_entity_cap, target_body_cap);
}

// =============================================================================
// HIGH-PERFORMANCE SNAPSHOT & RESTORATION SYSTEMS
// =============================================================================

fn capture_into_snapshot(
    world: &World,
    query_cache: &mut SerializationQueryCache,
    scratch: &mut DynamicSnapshot,
) {
    let tick_count = world.resource::<TimeSync>().tick_count;
    scratch.tick = tick_count;
    scratch.score = 0;
    scratch.kills = 0;
    if let Some(score) = world.get_resource::<CombatScore>() {
        scratch.score = score.score;
        scratch.kills = score.kills;
    }
    scratch.entity_count = 0;
    scratch.target_count = 0;
    scratch.body_count = 0;

    // 1. Serialize ECS Entities
    for (entity, transform, prev_transform, velocity, input, camera, inventory, kcc, health) in
        query_cache.entity_query.iter(world)
    {
        if scratch.entity_count >= scratch.entities.len() {
            break;
        }

        let idx = scratch.entity_count;
        let state = &mut scratch.entities[idx];

        state.entity_bits = entity.to_bits();
        state.active = 1;
        state.translation = transform.translation;
        state.rotation = transform.rotation;
        state.prev_translation = prev_transform.translation;
        state.prev_rotation = prev_transform.rotation;
        state.linear_velocity = velocity.linear;
        state.angular_velocity = velocity.angular;
        state.camera_eye_offset = camera.eye_offset;
        state.camera_pitch = camera.pitch;
        state.camera_yaw = camera.yaw;
        state.input_mouse_delta_x = input.mouse_delta.x;
        state.input_mouse_delta_y = input.mouse_delta.y;
        state.input_movement_axis_x = input.movement_axis.x;
        state.input_movement_axis_y = input.movement_axis.y;
        state.input_action_mask = input.action_mask;
        state.prev_switch_mask = inventory.prev_switch_mask;
        state.kcc_radius = kcc.radius;
        state.kcc_half_height = kcc.half_height;
        state.kcc_max_slope_angle = kcc.max_slope_angle;
        state.kcc_step_height = kcc.step_height;
        state.kcc_is_grounded = if kcc.is_grounded { 1 } else { 0 };
        state.kcc_is_sprinting = if kcc.is_sprinting { 1 } else { 0 };
        state.kcc_is_crouching = if kcc.is_crouching { 1 } else { 0 };
        state.kcc_is_sliding = if kcc.is_sliding { 1 } else { 0 };
        state.kcc_coyote_timer = kcc.coyote_timer;
        state.kcc_jump_buffer_timer = kcc.jump_buffer_timer;
        state.kcc_slide_timer = kcc.slide_timer;
        state.kcc_slide_cooldown = kcc.slide_cooldown;
        state.kcc_ads_factor = kcc.ads_factor;
        state.active_weapon_slot = inventory.active_slot as u32;
        state.next_fire_tick = inventory.next_fire_tick;
        state.reload_end_tick = inventory.reload_end_tick;
        state.is_reloading = if inventory.is_reloading { 1 } else { 0 };
        state.prev_fire_pressed = if inventory.prev_fire_pressed { 1 } else { 0 };
        state.current_spread = inventory.current_spread;
        let slot_count = inventory.slots.len().min(MAX_WEAPON_SLOTS);
        state.slot_count = slot_count as u8;
        state.slot_ammo = [0; MAX_WEAPON_SLOTS];
        state.slot_reserve = [0; MAX_WEAPON_SLOTS];
        for (slot_idx, slot) in inventory.slots.iter().take(slot_count).enumerate() {
            state.slot_ammo[slot_idx] = slot.ammo_in_mag;
            state.slot_reserve[slot_idx] = slot.reserve_ammo;
        }
        state.health_current = health.current;
        state.health_max = health.max;
        state._padding = [0; 12];

        scratch.entity_count += 1;
    }

    // 1b. Serialize Combat Targets (patrol position, health, respawn timer)
    for (entity, transform, health, hitbox, target) in query_cache.target_query.iter(world) {
        if scratch.target_count >= scratch.targets.len() {
            break;
        }
        let idx = scratch.target_count;
        let t = &mut scratch.targets[idx];
        t.translation = transform.translation;
        t.hitbox_center = hitbox.center;
        t.entity_bits = entity.to_bits();
        t.dead_until_tick = target.dead_until_tick;
        t.health_current = health.current;
        t.health_max = health.max;
        t.active = 1;
        t.is_dead = if target.is_dead { 1 } else { 0 };
        t._padding = [0; 6];
        scratch.target_count += 1;
    }

    // 2. Serialize Active Physics Rigid Bodies
    if let Some(physics_world) = world.get_resource::<PhysicsWorld>() {
        for (_rb_handle, rb) in physics_world.rigid_bodies.iter() {
            if scratch.body_count >= scratch.rigid_bodies.len() {
                break;
            }

            let idx = scratch.body_count;
            let body_state = &mut scratch.rigid_bodies[idx];

            body_state.entity_bits = rb.user_data as u64;
            let pos = rb.position();
            body_state.position = Vec3A::new(pos.translation.x, pos.translation.y, pos.translation.z);
            let rot = rb.rotation();
            body_state.rotation =
                Quat::from_xyzw(rot.coords.x, rot.coords.y, rot.coords.z, rot.coords.w);
            let linvel = rb.linvel();
            body_state.linvel = Vec3A::new(linvel.x, linvel.y, linvel.z);
            let angvel = rb.angvel();
            body_state.angvel = Vec3A::new(angvel.x, angvel.y, angvel.z);
            body_state.active = if !rb.is_sleeping() { 1 } else { 0 };

            scratch.body_count += 1;
        }
    }

    // 3. Serialize Bullet Pool
    if let Some(bullet_pool) = world.get_resource::<BulletPool>() {
        scratch.bullet_pool_next_idx = bullet_pool.next_idx;
        for (i, &bullet_entity) in bullet_pool
            .entities
            .iter()
            .enumerate()
            .take(scratch.bullets.len())
        {
            if let Some(entity_ref) = world.get_entity(bullet_entity) {
                if let Some(state) = entity_ref.get::<BulletState>() {
                    if let Some(transform) = entity_ref.get::<Transform3D>() {
                        let pod = &mut scratch.bullets[i];
                        pod.shooter_entity_bits = state.shooter.to_bits();
                        pod.active = if state.active { 1 } else { 0 };
                        pod.cosmetic_only = if state.cosmetic_only { 1 } else { 0 };
                        pod.leased_at_tick = state.leased_at_tick;
                        pod.damage = state.damage;
                        pod._padding2 = [0, 0];
                        pod.velocity = state.velocity;
                        pod.translation = transform.translation;
                    }
                }
            }
        }
    }

    // 4. Canonicalize slice ordering by Entity ID before checksumming so async
    //    render-side component changes (e.g. `push_children` moving a parent
    //    across ECS tables) can never perturb rollback checksums.
    let ec = scratch.entity_count;
    let tc = scratch.target_count;
    let bc = scratch.body_count;
    scratch.entities[..ec].sort_unstable_by_key(|e| e.entity_bits);
    scratch.targets[..tc].sort_unstable_by_key(|t| t.entity_bits);
    scratch.rigid_bodies[..bc].sort_unstable_by_key(|b| b.entity_bits);

    // 5. Platform-Agnostic Checksum calculation
    scratch.checksum = calculate_snapshot_checksum_v2(scratch);
}

pub fn sys_capture_snapshot_exclusive(world: &mut World) {
    if !world.contains_resource::<SerializationQueryCache>()
        || !world.contains_resource::<SnapshotArena>()
    {
        log::error!("sys_capture_snapshot_exclusive missing SerializationQueryCache or SnapshotArena");
        return;
    }
    world.resource_scope(|world: &mut World, mut query_cache: Mut<SerializationQueryCache>| {
        world.resource_scope(|world: &mut World, mut arena: Mut<SnapshotArena>| {
            capture_into_snapshot(world, &mut query_cache, &mut arena.scratch_buffer);
        });
    });
}

/// Captures world state directly into a pre-allocated slot in `SnapshotArena::ring`
/// and returns a 16-byte `Copy` handle for GGRS (zero heap allocation).
pub fn sys_capture_snapshot_to_slot(world: &mut World, frame: i32) -> Option<SnapshotHandle> {
    if !world.contains_resource::<SerializationQueryCache>()
        || !world.contains_resource::<SnapshotArena>()
    {
        log::error!("sys_capture_snapshot_to_slot missing SerializationQueryCache or SnapshotArena");
        return None;
    }
    let mut result = None;
    world.resource_scope(|world: &mut World, mut query_cache: Mut<SerializationQueryCache>| {
        world.resource_scope(|world: &mut World, mut arena: Mut<SnapshotArena>| {
            if arena.ring.is_empty() {
                return;
            }
            let slot = (frame.max(0) as usize) % arena.ring.len();
            let same_frame = arena.ring_frames.get(slot).copied() == Some(frame);
            if same_frame {
                // Keep previous snapshot copy inside scratch_buffer so we can
                // report the exact field diff only if a checksum mismatch happens.
                let arena_mut = &mut *arena;
                arena_mut.scratch_buffer.copy_from(&arena_mut.ring[slot]);
            }
            capture_into_snapshot(world, &mut query_cache, &mut arena.ring[slot]);
            if let Some(rf) = arena.ring_frames.get_mut(slot) {
                *rf = frame;
            }
            let checksum = arena.ring[slot].checksum;
            if same_frame && arena.scratch_buffer.checksum != checksum {
                eprintln!(
                    "[DESYNC DIFF] frame={frame} old_csum={} new_csum={} {}",
                    arena.scratch_buffer.checksum,
                    checksum,
                    arena.scratch_buffer.diff_summary(&arena.ring[slot])
                );
            }
            result = Some(SnapshotHandle {
                slot,
                frame,
                checksum,
            });
        });
    });
    result
}

fn restore_snapshot_with_scratch(
    world: &mut World,
    snapshot: &DynamicSnapshot,
    scratch_col_remap: &mut Vec<(Entity, ColliderHandle)>,
) {
    // 1. Restore ECS Components
    for i in 0..snapshot.entity_count {
        let state = &snapshot.entities[i];
        if state.active == 0 {
            continue;
        }

        let entity = Entity::from_bits(state.entity_bits);
        if let Some(mut entity_mut) = world.get_entity_mut(entity) {
            if let Some(mut transform) = entity_mut.get_mut::<Transform3D>() {
                transform.translation = state.translation;
                transform.rotation = state.rotation;
            }
            if let Some(mut prev) = entity_mut.get_mut::<PreviousTransform>() {
                prev.translation = state.prev_translation;
                prev.rotation = state.prev_rotation;
            }
            if let Some(mut vel) = entity_mut.get_mut::<Velocity>() {
                vel.linear = state.linear_velocity;
                vel.angular = state.angular_velocity;
            }
            if let Some(mut input) = entity_mut.get_mut::<InputState>() {
                input.mouse_delta = Vec2::new(state.input_mouse_delta_x, state.input_mouse_delta_y);
                input.movement_axis = Vec2::new(state.input_movement_axis_x, state.input_movement_axis_y);
                input.action_mask = state.input_action_mask;
            }
            if let Some(mut camera) = entity_mut.get_mut::<PlayerCamera>() {
                camera.pitch = state.camera_pitch;
                camera.yaw = state.camera_yaw;
                camera.eye_offset = state.camera_eye_offset;
            }
            if let Some(mut inventory) = entity_mut.get_mut::<WeaponInventory>() {
                inventory.active_slot = state.active_weapon_slot as usize;
                inventory.next_fire_tick = state.next_fire_tick;
                inventory.reload_end_tick = state.reload_end_tick;
                inventory.is_reloading = state.is_reloading != 0;
                inventory.prev_fire_pressed = state.prev_fire_pressed != 0;
                inventory.prev_switch_mask = state.prev_switch_mask;
                inventory.current_spread = state.current_spread;
                let restore_count = (state.slot_count as usize)
                    .min(MAX_WEAPON_SLOTS)
                    .min(inventory.slots.len());
                for slot_idx in 0..restore_count {
                    inventory.slots[slot_idx].ammo_in_mag = state.slot_ammo[slot_idx];
                    inventory.slots[slot_idx].reserve_ammo = state.slot_reserve[slot_idx];
                }
            }
            if let Some(mut kcc) = entity_mut.get_mut::<KccCharacter>() {
                kcc.radius = state.kcc_radius;
                kcc.half_height = state.kcc_half_height;
                kcc.max_slope_angle = state.kcc_max_slope_angle;
                kcc.step_height = state.kcc_step_height;
                kcc.is_grounded = state.kcc_is_grounded != 0;
                kcc.is_sprinting = state.kcc_is_sprinting != 0;
                kcc.is_crouching = state.kcc_is_crouching != 0;
                kcc.is_sliding = state.kcc_is_sliding != 0;
                kcc.coyote_timer = state.kcc_coyote_timer;
                kcc.jump_buffer_timer = state.kcc_jump_buffer_timer;
                kcc.slide_timer = state.kcc_slide_timer;
                kcc.slide_cooldown = state.kcc_slide_cooldown;
                kcc.ads_factor = state.kcc_ads_factor;
            }
            if let Some(mut health) = entity_mut.get_mut::<Health>() {
                health.current = state.health_current;
                health.max = state.health_max;
            }
        }
    }

    // 1.25 Restore Combat Targets
    for i in 0..snapshot.target_count {
        let t = &snapshot.targets[i];
        if t.active == 0 {
            continue;
        }
        let entity = Entity::from_bits(t.entity_bits);
        if let Some(mut entity_mut) = world.get_entity_mut(entity) {
            if let Some(mut tf) = entity_mut.get_mut::<Transform3D>() {
                tf.translation = t.translation;
            }
            if let Some(mut hb) = entity_mut.get_mut::<LagCompensatedHitbox>() {
                hb.center = t.hitbox_center;
            }
            if let Some(mut health) = entity_mut.get_mut::<Health>() {
                health.current = t.health_current;
                health.max = t.health_max;
            }
            if let Some(mut target) = entity_mut.get_mut::<CombatTarget>() {
                target.dead_until_tick = t.dead_until_tick;
                target.is_dead = t.is_dead != 0;
            }
        }
    }

    // 1.5 Restore TimeSync tick + deterministic combat score
    if let Some(mut time_sync) = world.get_resource_mut::<TimeSync>() {
        time_sync.tick_count = snapshot.tick;
    }
    if let Some(mut score) = world.get_resource_mut::<CombatScore>() {
        score.score = snapshot.score;
        score.kills = snapshot.kills;
    }

    // 2. Restore Bullet Pool
    if world.contains_resource::<BulletPool>() {
        world.resource_scope(|world: &mut World, mut bullet_pool: Mut<BulletPool>| {
            bullet_pool.next_idx = snapshot.bullet_pool_next_idx;
            for (i, &bullet_entity) in bullet_pool
                .entities
                .iter()
                .enumerate()
                .take(snapshot.bullets.len())
            {
                let pod = &snapshot.bullets[i];
                if let Some(mut entity_mut) = world.get_entity_mut(bullet_entity) {
                    if let Some(mut state) = entity_mut.get_mut::<BulletState>() {
                        state.shooter = Entity::from_bits(pod.shooter_entity_bits);
                        state.active = pod.active != 0;
                        state.cosmetic_only = pod.cosmetic_only != 0;
                        state.leased_at_tick = pod.leased_at_tick;
                        state.damage = pod.damage;
                        state.velocity = pod.velocity;
                    }
                    if let Some(mut transform) = entity_mut.get_mut::<Transform3D>() {
                        transform.translation = pod.translation;
                    }
                }
            }
        });
    }

    // 3. Restore Rapier3D Rigid Body parameters [OPTIMIZED TO O(1) LOOKUP]
    if world.contains_resource::<PhysicsWorld>() && world.contains_resource::<EntityToPhysicsMap>() {
        world.resource_scope(|world: &mut World, mut physics_world: Mut<PhysicsWorld>| {
            let mapping = world.resource::<EntityToPhysicsMap>();

            for i in 0..snapshot.body_count {
                let body_state = &snapshot.rigid_bodies[i];
                if body_state.entity_bits == 0 {
                    continue;
                }

                let entity = Entity::from_bits(body_state.entity_bits);

                if let Some(&rb_handle) = mapping.entity_to_body.get(&entity) {
                    if let Some(rb) = physics_world.rigid_bodies.get_mut(rb_handle) {
                        let pos = rapier3d::na::Translation3::new(
                            body_state.position.x,
                            body_state.position.y,
                            body_state.position.z,
                        );
                        let q = body_state.rotation;
                        let rot = rapier3d::na::UnitQuaternion::from_quaternion(
                            rapier3d::na::Quaternion::new(q.w, q.x, q.y, q.z),
                        );

                        let wake = body_state.active != 0;
                        rb.set_position(rapier3d::na::Isometry3::from_parts(pos, rot), wake);
                        rb.set_linvel(
                            rapier3d::na::Vector3::new(
                                body_state.linvel.x,
                                body_state.linvel.y,
                                body_state.linvel.z,
                            ),
                            wake,
                        );
                        rb.set_angvel(
                            rapier3d::na::Vector3::new(
                                body_state.angvel.x,
                                body_state.angvel.y,
                                body_state.angvel.z,
                            ),
                            wake,
                        );

                        if wake {
                            rb.wake_up(true);
                        } else {
                            rb.sleep();
                        }
                    }
                }
            }

            let pw = &mut *physics_world;
            pw.rigid_bodies
                .propagate_modified_body_positions_to_colliders(&mut pw.colliders);
            pw.query_pipeline.update(&pw.rigid_bodies, &pw.colliders);
        });
    }

    // 4. Reconstruct EntityToPhysicsMap in linear O(N) time without heap allocation
    if world.contains_resource::<EntityToPhysicsMap>() && world.contains_resource::<PhysicsWorld>() {
        world.resource_scope(|world: &mut World, mut mapping: Mut<EntityToPhysicsMap>| {
            mapping.clear();
            scratch_col_remap.clear();

            {
                let physics_world = world.resource::<PhysicsWorld>();

                for (rb_handle, rb) in physics_world.rigid_bodies.iter() {
                    if rb.user_data != 0 {
                        let entity = Entity::from_bits(rb.user_data as u64);
                        mapping.insert_body(entity, rb_handle);
                    }
                }

                for (col_handle, col) in physics_world.colliders.iter() {
                    if col.user_data != 0 {
                        let entity = Entity::from_bits(col.user_data as u64);
                        mapping.insert_collider(entity, col_handle);
                        scratch_col_remap.push((entity, col_handle));
                    }
                }
            }

            for &(entity, col_handle) in scratch_col_remap.iter() {
                if let Some(mut entity_mut) = world.get_entity_mut(entity) {
                    if let Some(mut kcc) = entity_mut.get_mut::<KccCharacter>() {
                        kcc.col_handle = Some(col_handle);
                    }
                }
            }
        });
    }
}

/// Restores the complete state from a snapshot. Resolves volatile handles in O(1) time.
pub fn sys_restore_snapshot_exclusive(world: &mut World, snapshot: &DynamicSnapshot) {
    let mut fallback = Vec::new();
    if world.contains_resource::<SnapshotArena>() {
        world.resource_scope(|world: &mut World, mut arena: Mut<SnapshotArena>| {
            restore_snapshot_with_scratch(world, snapshot, &mut arena.scratch_col_remap);
        });
    } else {
        restore_snapshot_with_scratch(world, snapshot, &mut fallback);
    }
}

/// Zero-allocation snapshot restoration from a [`SnapshotHandle`] stored in GGRS.
pub fn sys_restore_snapshot_from_handle(world: &mut World, handle: SnapshotHandle) -> bool {
    let Some(mut arena) = world.remove_resource::<SnapshotArena>() else {
        log::error!("sys_restore_snapshot_from_handle missing SnapshotArena");
        return false;
    };
    let ok = if let Some(snapshot) = arena.ring.get(handle.slot) {
        restore_snapshot_with_scratch(world, snapshot, &mut arena.scratch_col_remap);
        true
    } else {
        log::error!("SnapshotHandle slot {} out of bounds", handle.slot);
        false
    };
    world.insert_resource(arena);
    ok
}

// =============================================================================
// PLATFORM-AGNOSTIC, ENDIAN-SAFE, QUANTIZED CHECKSUMMING
// =============================================================================

/// Compiles strict assertions to guarantee target platform is Little-Endian.
#[cfg(not(target_endian = "little"))]
compile_error!("Deterministic state synchronization requires a little-endian target architecture.");

/// Quantizes a float to a 32-bit fixed-point integer and hashes it in an endian-safe manner.
#[inline(always)]
fn hash_f32_quantized(mut hash: u32, val: f32, prime: u32) -> u32 {
    let quantized = if val.is_finite() {
        (val * 1024.0) as i32
    } else {
        0
    };
    for byte in quantized.to_le_bytes().iter() {
        hash ^= *byte as u32;
        hash = hash.wrapping_mul(prime);
    }
    hash
}

/// Computes a platform-independent FNV-1a hash over the active snapshot payload.
/// Eliminates floating-point drift across different CPU architectures.
#[inline(always)]
pub fn calculate_snapshot_checksum_v2(snapshot: &DynamicSnapshot) -> u32 {
    const FNV_PRIME: u32 = 16777619;
    let mut hash: u32 = 2166136261;

    // Hash tick count + score (Endian-Safe)
    for byte in snapshot.tick.to_le_bytes().iter() {
        hash ^= *byte as u32;
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    for byte in snapshot.score.to_le_bytes().iter() {
        hash ^= *byte as u32;
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    for byte in snapshot.kills.to_le_bytes().iter() {
        hash ^= *byte as u32;
        hash = hash.wrapping_mul(FNV_PRIME);
    }

    // Hash active entities with float quantization
    for i in 0..snapshot.entity_count {
        let entity = &snapshot.entities[i];
        if entity.active == 0 {
            continue;
        }

        // Hash integer properties directly
        for byte in entity.entity_bits.to_le_bytes().iter() { hash ^= *byte as u32; hash = hash.wrapping_mul(FNV_PRIME); }
        hash ^= entity.active as u32; hash = hash.wrapping_mul(FNV_PRIME);
        hash ^= entity.kcc_is_grounded as u32; hash = hash.wrapping_mul(FNV_PRIME);
        hash ^= entity.kcc_is_sprinting as u32; hash = hash.wrapping_mul(FNV_PRIME);
        hash ^= entity.kcc_is_crouching as u32; hash = hash.wrapping_mul(FNV_PRIME);
        hash ^= entity.kcc_is_sliding as u32; hash = hash.wrapping_mul(FNV_PRIME);
        hash ^= entity.is_reloading as u32; hash = hash.wrapping_mul(FNV_PRIME);
        hash ^= entity.prev_fire_pressed as u32; hash = hash.wrapping_mul(FNV_PRIME);
        hash ^= entity.slot_count as u32; hash = hash.wrapping_mul(FNV_PRIME);
        for byte in entity.input_action_mask.to_le_bytes().iter() { hash ^= *byte as u32; hash = hash.wrapping_mul(FNV_PRIME); }
        for byte in entity.prev_switch_mask.to_le_bytes().iter() { hash ^= *byte as u32; hash = hash.wrapping_mul(FNV_PRIME); }
        for byte in entity.active_weapon_slot.to_le_bytes().iter() { hash ^= *byte as u32; hash = hash.wrapping_mul(FNV_PRIME); }
        for byte in entity.next_fire_tick.to_le_bytes().iter() { hash ^= *byte as u32; hash = hash.wrapping_mul(FNV_PRIME); }
        for byte in entity.reload_end_tick.to_le_bytes().iter() { hash ^= *byte as u32; hash = hash.wrapping_mul(FNV_PRIME); }
        for slot_idx in 0..(entity.slot_count as usize).min(MAX_WEAPON_SLOTS) {
            for byte in entity.slot_ammo[slot_idx].to_le_bytes().iter() { hash ^= *byte as u32; hash = hash.wrapping_mul(FNV_PRIME); }
            for byte in entity.slot_reserve[slot_idx].to_le_bytes().iter() { hash ^= *byte as u32; hash = hash.wrapping_mul(FNV_PRIME); }
        }

        hash = hash_f32_quantized(hash, entity.health_current, FNV_PRIME);
        hash = hash_f32_quantized(hash, entity.health_max, FNV_PRIME);
        hash = hash_f32_quantized(hash, entity.current_spread, FNV_PRIME);
        hash = hash_f32_quantized(hash, entity.camera_pitch, FNV_PRIME);
        hash = hash_f32_quantized(hash, entity.camera_yaw, FNV_PRIME);
        hash = hash_f32_quantized(hash, entity.kcc_slide_timer, FNV_PRIME);
        hash = hash_f32_quantized(hash, entity.kcc_slide_cooldown, FNV_PRIME);
        hash = hash_f32_quantized(hash, entity.kcc_ads_factor, FNV_PRIME);

        // Hash spatial vectors with quantization
        hash = hash_f32_quantized(hash, entity.translation.x, FNV_PRIME);
        hash = hash_f32_quantized(hash, entity.translation.y, FNV_PRIME);
        hash = hash_f32_quantized(hash, entity.translation.z, FNV_PRIME);

        hash = hash_f32_quantized(hash, entity.rotation.x, FNV_PRIME);
        hash = hash_f32_quantized(hash, entity.rotation.y, FNV_PRIME);
        hash = hash_f32_quantized(hash, entity.rotation.z, FNV_PRIME);
        hash = hash_f32_quantized(hash, entity.rotation.w, FNV_PRIME);

        hash = hash_f32_quantized(hash, entity.linear_velocity.x, FNV_PRIME);
        hash = hash_f32_quantized(hash, entity.linear_velocity.y, FNV_PRIME);
        hash = hash_f32_quantized(hash, entity.linear_velocity.z, FNV_PRIME);

        hash = hash_f32_quantized(hash, entity.angular_velocity.x, FNV_PRIME);
        hash = hash_f32_quantized(hash, entity.angular_velocity.y, FNV_PRIME);
        hash = hash_f32_quantized(hash, entity.angular_velocity.z, FNV_PRIME);
    }

    // Hash combat targets
    for i in 0..snapshot.target_count {
        let t = &snapshot.targets[i];
        if t.active == 0 {
            continue;
        }
        for byte in t.entity_bits.to_le_bytes().iter() { hash ^= *byte as u32; hash = hash.wrapping_mul(FNV_PRIME); }
        hash ^= t.is_dead as u32; hash = hash.wrapping_mul(FNV_PRIME);
        for byte in t.dead_until_tick.to_le_bytes().iter() { hash ^= *byte as u32; hash = hash.wrapping_mul(FNV_PRIME); }
        hash = hash_f32_quantized(hash, t.health_current, FNV_PRIME);
        hash = hash_f32_quantized(hash, t.translation.x, FNV_PRIME);
        hash = hash_f32_quantized(hash, t.translation.y, FNV_PRIME);
        hash = hash_f32_quantized(hash, t.translation.z, FNV_PRIME);
    }

    // Hash physical bodies
    for i in 0..snapshot.body_count {
        let body = &snapshot.rigid_bodies[i];
        if body.active == 0 {
            continue;
        }

        for byte in body.entity_bits.to_le_bytes().iter() { hash ^= *byte as u32; hash = hash.wrapping_mul(FNV_PRIME); }
        hash ^= body.active as u32; hash = hash.wrapping_mul(FNV_PRIME);

        hash = hash_f32_quantized(hash, body.position.x, FNV_PRIME);
        hash = hash_f32_quantized(hash, body.position.y, FNV_PRIME);
        hash = hash_f32_quantized(hash, body.position.z, FNV_PRIME);

        hash = hash_f32_quantized(hash, body.rotation.x, FNV_PRIME);
        hash = hash_f32_quantized(hash, body.rotation.y, FNV_PRIME);
        hash = hash_f32_quantized(hash, body.rotation.z, FNV_PRIME);
        hash = hash_f32_quantized(hash, body.rotation.w, FNV_PRIME);
    }

    // Hash bullet pool
    for byte in snapshot.bullet_pool_next_idx.to_le_bytes().iter() { hash ^= *byte as u32; hash = hash.wrapping_mul(FNV_PRIME); }
    for bullet in snapshot.bullets.iter().take(256) {
        if bullet.active == 0 {
            continue;
        }

        hash ^= bullet.active as u32; hash = hash.wrapping_mul(FNV_PRIME);
        for byte in bullet.leased_at_tick.to_le_bytes().iter() { hash ^= *byte as u32; hash = hash.wrapping_mul(FNV_PRIME); }

        hash = hash_f32_quantized(hash, bullet.damage, FNV_PRIME);
        hash = hash_f32_quantized(hash, bullet.velocity.x, FNV_PRIME);
        hash = hash_f32_quantized(hash, bullet.velocity.y, FNV_PRIME);
        hash = hash_f32_quantized(hash, bullet.velocity.z, FNV_PRIME);
        hash = hash_f32_quantized(hash, bullet.translation.x, FNV_PRIME);
        hash = hash_f32_quantized(hash, bullet.translation.y, FNV_PRIME);
        hash = hash_f32_quantized(hash, bullet.translation.z, FNV_PRIME);
    }

    hash
}
