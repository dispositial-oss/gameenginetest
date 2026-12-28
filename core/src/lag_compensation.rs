//! # FPS Engine Core - Server-Side Lag Compensation Subsystem (Dynamic Version)

use bevy_ecs::prelude::*;
use glam::{Quat, Vec3, Vec3A};
use rapier3d::prelude::*;
use serde::{Deserialize, Serialize};

use crate::{
    EntityToPhysicsMap, PhysicsWorld, Transform3D, Velocity, KccCharacter, TimeSync,
};

pub const HISTORY_BUFFER_SIZE: usize = 64;

#[derive(Debug, Copy, Clone, Serialize, Deserialize, PartialEq)]
pub struct HistoricalEntityState {
    pub entity: Entity,
    pub translation: Vec3A,
    pub rotation: Quat,
    pub rb_handle: Option<RigidBodyHandle>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct HistoricalFrame {
    pub tick: u64,
    pub entities: Vec<HistoricalEntityState>,
}

impl HistoricalFrame {
    pub fn ensure_capacity(&mut self, cap: usize) {
        if self.entities.capacity() < cap {
            self.entities.reserve(cap - self.entities.capacity());
        }
    }
}

#[derive(Resource, Debug, Clone, Serialize, Deserialize)]
pub struct FrameHistoryBuffer {
    pub frames: Vec<HistoricalFrame>,
    pub newest_tick: u64,
    pub oldest_tick: u64,
}

impl Default for FrameHistoryBuffer {
    fn default() -> Self {
        let mut frames = Vec::with_capacity(HISTORY_BUFFER_SIZE);
        for _ in 0..HISTORY_BUFFER_SIZE {
            frames.push(HistoricalFrame::default());
        }
        Self {
            frames,
            newest_tick: 0,
            oldest_tick: 0,
        }
    }
}

impl FrameHistoryBuffer {
    pub fn get_frame(&self, target_tick: u64) -> Option<&HistoricalFrame> {
        if self.newest_tick == 0 || target_tick < self.oldest_tick || target_tick > self.newest_tick {
            return None;
        }

        let index = (target_tick % HISTORY_BUFFER_SIZE as u64) as usize;
        let frame = &self.frames[index];

        if frame.tick == target_tick {
            Some(frame)
        } else {
            None
        }
    }
}

#[derive(Debug, Copy, Clone)]
struct OriginalBodyState {
    rb_handle: RigidBodyHandle,
    position: rapier3d::na::Isometry3<f32>,
    linvel: rapier3d::na::Vector3<f32>,
    angvel: rapier3d::na::Vector3<f32>,
    body_status: RigidBodyType,
}

// Thread-local scratchpad to eliminate vector allocations during raycast rewinds
thread_local! {
    static ORIGINAL_STATES_SCRATCHPAD: std::cell::RefCell<Vec<OriginalBodyState>> = std::cell::RefCell::new(Vec::with_capacity(128));
}

#[inline(always)]
fn rewind_physics_world(
    physics_world: &mut PhysicsWorld,
    historical_frame: &HistoricalFrame,
    original_states: &mut Vec<OriginalBodyState>,
) {
    original_states.clear();

    for state in &historical_frame.entities {
        if let Some(rb_handle) = state.rb_handle {
            if let Some(rb) = physics_world.rigid_bodies.get_mut(rb_handle) {
                original_states.push(OriginalBodyState {
                    rb_handle,
                    position: *rb.position(),
                    linvel: *rb.linvel(),
                    angvel: *rb.angvel(),
                    body_status: rb.body_type(),
                });

                let pos = rapier3d::na::Translation3::new(state.translation.x, state.translation.y, state.translation.z);
                let q = state.rotation;
                let rot = rapier3d::na::UnitQuaternion::from_quaternion(rapier3d::na::Quaternion::new(q.w, q.x, q.y, q.z));
                
                rb.set_body_type(RigidBodyType::KinematicPositionBased, false);
                rb.set_position(rapier3d::na::Isometry3::from_parts(pos, rot), false);
            }
        }
    }

    physics_world.rigid_bodies.propagate_modified_body_positions_to_colliders(&mut physics_world.colliders);
    physics_world.query_pipeline.update(&physics_world.rigid_bodies, &physics_world.colliders);
}

#[inline(always)]
fn restore_physics_world(
    physics_world: &mut PhysicsWorld,
    original_states: &[OriginalBodyState],
) {
    for original in original_states {
        if let Some(rb) = physics_world.rigid_bodies.get_mut(original.rb_handle) {
            rb.set_body_type(original.body_status, false);
            rb.set_position(original.position, true);
            rb.set_linvel(original.linvel, true);
            rb.set_angvel(original.angvel, true);
        }
    }

    physics_world.rigid_bodies.propagate_modified_body_positions_to_colliders(&mut physics_world.colliders);
    physics_world.query_pipeline.update(&physics_world.rigid_bodies, &physics_world.colliders);
}

#[derive(Debug, Copy, Clone, PartialEq)]
pub struct HitValidationResult {
    pub is_hit: bool,
    pub hit_entity: Option<Entity>,
    pub impact_point: Vec3,
    pub distance: f32,
}

pub fn verify_hitscan_shot(
    shooter: Entity,
    target_tick: u64,
    origin: Vec3,
    direction: Vec3,
    range: f32,
    physics_world: &mut PhysicsWorld,
    history_buffer: &FrameHistoryBuffer,
    mapping: &EntityToPhysicsMap,
) -> HitValidationResult {
    let mut result = HitValidationResult {
        is_hit: false,
        hit_entity: None,
        impact_point: Vec3::ZERO,
        distance: 0.0,
    };

    let historical_frame = match history_buffer.get_frame(target_tick) {
        Some(frame) => frame,
        None => return result,
    };

    ORIGINAL_STATES_SCRATCHPAD.with(|scratchpad| {
        let mut original_states = scratchpad.borrow_mut();

        // --- PHASE 1: REWIND ---
        rewind_physics_world(physics_world, historical_frame, &mut original_states);

        // --- PHASE 2: RAYCAST ---
        let ray = Ray::new(
            rapier3d::na::Point3::new(origin.x, origin.y, origin.z),
            rapier3d::na::Vector3::new(direction.x, direction.y, direction.z),
        );

        let mut filter = QueryFilter::default();
        if let Some(shooter_rb) = mapping.get_body(shooter) {
            filter = filter.exclude_rigid_body(shooter_rb);
        }

        if let Some((collider_handle, toi)) = physics_world.query_pipeline.cast_ray(
            &physics_world.rigid_bodies,
            &physics_world.colliders,
            &ray,
            range,
            true,
            filter,
        ) {
            result.is_hit = true;
            result.distance = toi;
            result.impact_point = origin + direction * toi;

            if let Some(collider) = physics_world.colliders.get(collider_handle) {
                let entity_bits = collider.user_data as u64;
                if entity_bits != 0 {
                    result.hit_entity = Some(Entity::from_bits(entity_bits));
                }
            }
        }

        // --- PHASE 3: RESTORE ---
        restore_physics_world(physics_world, &original_states);
    });

    result
}

// =============================================================================
// ECS CACHED QUERY & INTEGRATION SYSTEMS
// =============================================================================

#[derive(Resource)]
pub struct HistoryQueryCache {
    pub query_state: QueryState<(Entity, &'static Transform3D, &'static Velocity), With<KccCharacter>>,
}

impl HistoryQueryCache {
    pub fn new(world: &mut World) -> Self {
        Self {
            query_state: world.query_filtered::<(Entity, &Transform3D, &Velocity), With<KccCharacter>>(),
        }
    }
}

pub fn sys_save_history_frame_exclusive(world: &mut World) {
    let Some(mut query_cache) = world.remove_resource::<HistoryQueryCache>() else {
        return;
    };
    
    world.resource_scope(|world: &mut World, mut history_buffer: Mut<FrameHistoryBuffer>| {
        let mapping = world.resource::<EntityToPhysicsMap>();
        let time_sync = world.resource::<TimeSync>();

        let index = (time_sync.tick_count % HISTORY_BUFFER_SIZE as u64) as usize;
        let frame = &mut history_buffer.frames[index];
        
        frame.tick = time_sync.tick_count;
        frame.entities.clear();

        for (entity, transform, _) in query_cache.query_state.iter(world) {
            let state = HistoricalEntityState {
                entity,
                translation: transform.translation,
                rotation: transform.rotation,
                rb_handle: mapping.get_body(entity),
            };
            frame.entities.push(state);
        }

        history_buffer.newest_tick = time_sync.tick_count;
        if time_sync.tick_count >= HISTORY_BUFFER_SIZE as u64 {
            history_buffer.oldest_tick = time_sync.tick_count - (HISTORY_BUFFER_SIZE as u64 - 1);
        } else {
            history_buffer.oldest_tick = 0;
        }
    });

    world.insert_resource(query_cache);
}
