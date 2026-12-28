use bevy_ecs::prelude::*;
use rapier3d::prelude::*;
use serde::{Deserialize, Serialize};
use crate::{
    EntityToPhysicsMap, FireMode, Health, InputState, KccCharacter, PhysicsWorld, PlayerCamera,
    PlayerIndex, TimeSync, Transform3D, WeaponInventory, TIME_STEP as PHYSICS_FIXED_DELTA_TIME,
    math_utils::DeterministicRng,
    movement::{ACTION_ADS, ACTION_RELOAD, ACTION_SWITCH_NEXT, ACTION_SWITCH_PREV},
};
use glam::{Vec3, Vec3A};

pub const ACTION_FIRE: u32 = 1 << 0;
pub const MAX_HITS_PER_FRAME: usize = 128;
pub const BULLET_POOL_SIZE: usize = 256;
pub const BULLET_HOLDING_ZONE: Vec3A = Vec3A::new(10000.0, 10000.0, 10000.0);

/// Component representing a lag-compensated bounding box for hit validation.
/// `head_fraction_y` splits the upper head zone from torso for CoD-style
/// headshot multipliers (`0.0` disables headshots).
#[derive(Component, Clone, Copy, Debug, Serialize, Deserialize)]
pub struct LagCompensatedHitbox {
    pub center: Vec3A,
    pub half_extents: Vec3A,
    pub head_fraction_y: f32,
}

impl Default for LagCompensatedHitbox {
    fn default() -> Self {
        Self {
            center: Vec3A::ZERO,
            half_extents: Vec3A::new(0.45, 0.9, 0.45),
            head_fraction_y: 0.72,
        }
    }
}

/// Deterministic shooting-range / combat target component supporting respawn and
/// simple horizontal patrol motion inside the rollback loop.
#[derive(Component, Clone, Copy, Debug, Serialize, Deserialize)]
pub struct CombatTarget {
    pub base_position: Vec3A,
    pub patrol_axis: Vec3A,
    pub patrol_amplitude: f32,
    pub patrol_speed: f32,
    pub points: u32,
    pub respawn_ticks: u64,
    pub dead_until_tick: u64,
    pub is_dead: bool,
}

impl Default for CombatTarget {
    fn default() -> Self {
        Self {
            base_position: Vec3A::ZERO,
            patrol_axis: Vec3A::X,
            patrol_amplitude: 0.0,
            patrol_speed: 0.0,
            points: 100,
            respawn_ticks: 180,
            dead_until_tick: 0,
            is_dead: false,
        }
    }
}

/// Details of a validated shot.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct HitRecord {
    pub shooter: Entity,
    pub target: Entity,
    pub tick: u64,
    pub damage: f32,
    pub headshot: bool,
    pub killed: bool,
    pub hit_point: Vec3A,
}

/// Deterministic team/player score driven by validated target kills inside the
/// fixed-timestep schedule. Captured and restored by snapshots so rollback can
/// never desynchronise score or kill counts from target state.
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CombatScore {
    pub score: u32,
    pub kills: u32,
}

impl CombatScore {
    /// Adds one confirmed kill worth `points`. Saturating so an authored map
    /// cannot overflow the rollback state.
    pub fn award(&mut self, points: u32) {
        self.score = self.score.saturating_add(points);
        self.kills = self.kills.saturating_add(1);
    }
}

/// Contains the validated hit records for the current simulation step.
#[derive(Resource, Clone, Debug, Serialize, Deserialize)]
pub struct GlobalHitValidationQueue {
    pub hits: Vec<HitRecord>,
    pub shots_fired_this_tick: u32,
    pub dry_fires_this_tick: u32,
    pub reloads_started_this_tick: u32,
}

impl Default for GlobalHitValidationQueue {
    fn default() -> Self {
        Self {
            hits: Vec::with_capacity(MAX_HITS_PER_FRAME),
            shots_fired_this_tick: 0,
            dry_fires_this_tick: 0,
            reloads_started_this_tick: 0,
        }
    }
}

/// Component attached to each pooled bullet entity.
#[derive(Component, Clone, Copy, Debug, Serialize, Deserialize)]
pub struct BulletState {
    pub active: bool,
    pub cosmetic_only: bool,
    pub shooter: Entity,
    pub leased_at_tick: u64,
    pub velocity: Vec3A,
    pub damage: f32,
}

impl Default for BulletState {
    fn default() -> Self {
        Self {
            active: false,
            cosmetic_only: false,
            shooter: Entity::PLACEHOLDER,
            leased_at_tick: 0,
            velocity: Vec3A::ZERO,
            damage: 0.0,
        }
    }
}

/// Resource managing the pre-allocated bullet entities.
#[derive(Resource, Clone, Debug, Serialize, Deserialize)]
pub struct BulletPool {
    pub entities: Vec<Entity>,
    pub next_idx: usize,
}

impl Default for BulletPool {
    fn default() -> Self {
        Self {
            entities: Vec::with_capacity(BULLET_POOL_SIZE),
            next_idx: 0,
        }
    }
}

impl BulletPool {
    pub fn lease(
        &mut self,
        _current_tick: u64,
        bullets: &Query<(&BulletState, &Transform3D)>,
    ) -> Option<Entity> {
        if self.entities.is_empty() {
            return None;
        }
        let len = self.entities.len();
        let mut selected_idx = None;

        for i in 0..len {
            let idx = (self.next_idx + i) % len;
            let entity = self.entities[idx];
            if let Ok((state, _)) = bullets.get(entity) {
                if !state.active {
                    selected_idx = Some(idx);
                    break;
                }
            }
        }

        let idx = if let Some(idx) = selected_idx {
            idx
        } else {
            let mut oldest_idx = self.next_idx % len;
            let mut oldest_tick = u64::MAX;
            for (i, &entity) in self.entities.iter().enumerate() {
                if let Ok((state, _)) = bullets.get(entity) {
                    if state.active && state.leased_at_tick < oldest_tick {
                        oldest_tick = state.leased_at_tick;
                        oldest_idx = i;
                    }
                }
            }
            oldest_idx
        };

        self.next_idx = (idx + 1) % len;
        Some(self.entities[idx])
    }
}

pub fn activate_bullet_properties(
    state: &mut BulletState,
    transform: &mut Transform3D,
    shooter: Entity,
    current_tick: u64,
    spawn_pos: Vec3A,
    velocity: Vec3A,
    damage: f32,
    cosmetic_only: bool,
) {
    state.active = true;
    state.cosmetic_only = cosmetic_only;
    state.shooter = shooter;
    state.leased_at_tick = current_tick;
    state.velocity = velocity;
    state.damage = damage;
    transform.translation = spawn_pos;
}

pub fn deactivate_bullet_properties(state: &mut BulletState, transform: &mut Transform3D) {
    state.active = false;
    state.cosmetic_only = false;
    state.shooter = Entity::PLACEHOLDER;
    state.velocity = Vec3A::ZERO;
    state.damage = 0.0;
    transform.translation = BULLET_HOLDING_ZONE;
}

pub fn ray_box_intersection(
    ray_origin: Vec3,
    ray_dir: Vec3,
    box_center: Vec3,
    box_half_extents: Vec3,
) -> Option<f32> {
    let min = box_center - box_half_extents;
    let max = box_center + box_half_extents;

    let mut tmin = f32::NEG_INFINITY;
    let mut tmax = f32::INFINITY;

    for i in 0..3 {
        let inv_d = if ray_dir[i] < 0.0 {
            if -ray_dir[i] > 1e-8 { 1.0 / ray_dir[i] } else { -1e8 }
        } else {
            if ray_dir[i] > 1e-8 { 1.0 / ray_dir[i] } else { 1e8 }
        };

        let mut t0 = (min[i] - ray_origin[i]) * inv_d;
        let mut t1 = (max[i] - ray_origin[i]) * inv_d;

        if inv_d < 0.0 {
            std::mem::swap(&mut t0, &mut t1);
        }

        tmin = tmin.max(t0);
        tmax = tmax.min(t1);

        if tmax < tmin || tmax < 0.0 {
            return None;
        }
    }

    if tmin >= 0.0 { Some(tmin) } else { Some(0.0) }
}

/// Deterministic patrol & respawn update for `CombatTarget` entities.
///
/// When a `CombatScore` resource exists, the transition from alive to dead
/// awards the target's points exactly once. The transition is part of the
/// fixed-step schedule and is therefore rolled back with the rest of the sim.
pub fn sys_update_combat_targets(
    time_sync: Res<TimeSync>,
    mut score: Option<ResMut<CombatScore>>,
    mut query: Query<(
        &mut Transform3D,
        &mut Health,
        &mut LagCompensatedHitbox,
        &mut CombatTarget,
    )>,
) {
    let tick = time_sync.tick_count;
    let t_secs = tick as f32 * PHYSICS_FIXED_DELTA_TIME;

    for (mut tf, mut health, mut hitbox, mut target) in query.iter_mut() {
        if health.current <= 0.0 {
            if !target.is_dead {
                target.is_dead = true;
                target.dead_until_tick = tick.saturating_add(target.respawn_ticks);
                if let Some(score) = score.as_mut() {
                    score.award(target.points);
                }
            } else if tick >= target.dead_until_tick {
                health.current = health.max;
                target.is_dead = false;
                target.dead_until_tick = 0;
            }
        } else if target.is_dead {
            target.is_dead = false;
            target.dead_until_tick = 0;
        }

        if target.patrol_amplitude.abs() > 1e-4 && target.patrol_speed.abs() > 1e-4 {
            let axis = target.patrol_axis.normalize_or_zero();
            if axis.length_squared() > 1e-6 {
                let phase = crate::math_utils::deterministic_sin(t_secs * target.patrol_speed);
                let new_pos = target.base_position + axis * (phase * target.patrol_amplitude);
                let delta = new_pos - tf.translation;
                tf.translation = new_pos;
                hitbox.center += delta;
            }
        }
    }
}

pub fn sys_fire_weapons(
    time_sync: Res<TimeSync>,
    physics_world: Res<PhysicsWorld>,
    mapping: Res<EntityToPhysicsMap>,
    mut bullet_pool: ResMut<BulletPool>,
    mut hit_validation: ResMut<GlobalHitValidationQueue>,
    mut shooters: Query<(
        Entity,
        &InputState,
        &Transform3D,
        Option<&PlayerCamera>,
        Option<&KccCharacter>,
        Option<&PlayerIndex>,
        &mut WeaponInventory,
    ), Without<BulletState>>,
    mut targets: Query<(Entity, &mut Health, &LagCompensatedHitbox), Without<BulletState>>,
    mut param_set: ParamSet<(
        Query<(&BulletState, &Transform3D)>,
        Query<(&mut BulletState, &mut Transform3D)>,
    )>,
) {
    hit_validation.hits.clear();
    hit_validation.shots_fired_this_tick = 0;
    hit_validation.dry_fires_this_tick = 0;
    hit_validation.reloads_started_this_tick = 0;

    let current_tick = time_sync.tick_count;

    for (shooter_entity, input, shooter_transform, camera_opt, kcc_opt, player_idx_opt, mut inventory) in shooters.iter_mut() {
        // 1. Complete active reload if timer elapsed.
        if inventory.is_reloading && current_tick >= inventory.reload_end_tick {
            if let Some(weapon) = inventory.active_weapon().cloned() {
                if let Some(slot) = inventory.active_slot_state_mut() {
                    let needed = weapon.mag_size.saturating_sub(slot.ammo_in_mag);
                    let transfer = needed.min(slot.reserve_ammo);
                    slot.ammo_in_mag += transfer;
                    slot.reserve_ammo -= transfer;
                }
            }
            inventory.is_reloading = false;
        }

        // 2. Weapon switching (cancels active reload).
        let switch_next_edge = (input.action_mask & ACTION_SWITCH_NEXT) != 0
            && (inventory.prev_switch_mask & ACTION_SWITCH_NEXT) == 0;
        let switch_prev_edge = (input.action_mask & ACTION_SWITCH_PREV) != 0
            && (inventory.prev_switch_mask & ACTION_SWITCH_PREV) == 0;
        inventory.prev_switch_mask = input.action_mask & (ACTION_SWITCH_NEXT | ACTION_SWITCH_PREV);

        if (switch_next_edge || switch_prev_edge) && inventory.weapons.len() > 1 {
            let count = inventory.weapons.len();
            inventory.active_slot = if switch_next_edge {
                (inventory.active_slot + 1) % count
            } else {
                (inventory.active_slot + count - 1) % count
            };
            inventory.is_reloading = false;
            inventory.current_spread = 0.0;
            inventory.next_fire_tick = current_tick + 8;
        }

        // 3. Decay dynamic spread bloom smoothly.
        inventory.current_spread = (inventory.current_spread - 0.0025).max(0.0);

        let Some(active_weapon) = inventory.active_weapon().cloned() else {
            continue;
        };

        // 4. Reload request or auto-reload on empty magazine when firing.
        let reload_pressed = (input.action_mask & ACTION_RELOAD) != 0;
        let fire_down = (input.action_mask & ACTION_FIRE) != 0;
        let fire_edge = fire_down && !inventory.prev_fire_pressed;
        inventory.prev_fire_pressed = fire_down;

        let slot_state = inventory.active_slot_state().unwrap_or_default();
        if !inventory.is_reloading
            && slot_state.reserve_ammo > 0
            && slot_state.ammo_in_mag < active_weapon.mag_size
            && (reload_pressed || (fire_edge && slot_state.ammo_in_mag == 0))
        {
            inventory.is_reloading = true;
            inventory.reload_end_tick = current_tick + active_weapon.reload_ticks as u64;
            hit_validation.reloads_started_this_tick += 1;
            continue;
        }

        let trigger_ok = if active_weapon.automatic {
            fire_down
        } else {
            fire_edge
        };
        if !trigger_ok || inventory.is_reloading || current_tick < inventory.next_fire_tick {
            continue;
        }

        if slot_state.ammo_in_mag == 0 {
            if fire_edge {
                hit_validation.dry_fires_this_tick += 1;
                inventory.next_fire_tick = current_tick + 10;
            }
            continue;
        }

        // Consume 1 round.
        if let Some(slot) = inventory.active_slot_state_mut() {
            slot.ammo_in_mag = slot.ammo_in_mag.saturating_sub(1);
        }
        hit_validation.shots_fired_this_tick += 1;

        let eye_offset = if let Some(kcc) = kcc_opt {
            Vec3A::new(
                0.0,
                if kcc.is_crouching { 0.25 } else { 0.70 },
                0.0,
            )
        } else if let Some(camera) = camera_opt {
            camera.eye_offset
        } else {
            Vec3A::ZERO
        };
        let eye_origin = shooter_transform.translation + eye_offset;

        let aim_rot = if let Some(camera) = camera_opt {
            glam::Quat::from_rotation_y(camera.yaw) * glam::Quat::from_rotation_x(camera.pitch)
        } else {
            shooter_transform.rotation
        };

        // Deterministic spread cone (ADS vs hipfire + bloom).
        let ads_factor = kcc_opt.map(|k| k.ads_factor).unwrap_or(if (input.action_mask & ACTION_ADS) != 0 { 1.0 } else { 0.0 });
        let base_spread = active_weapon.base_spread
            + (active_weapon.ads_spread - active_weapon.base_spread) * ads_factor;
        let total_spread = (base_spread + inventory.current_spread).max(0.0);
        inventory.current_spread = (inventory.current_spread + total_spread * 0.45).min(0.055);

        let deterministic_shooter_id = player_idx_opt.map(|p| p.0 as u64).unwrap_or(0);
        let mut rng = DeterministicRng::new(current_tick as u32, deterministic_shooter_id);
        let spread_x = (rng.next_f32() * 2.0 - 1.0) * total_spread;
        let spread_y = (rng.next_f32() * 2.0 - 1.0) * total_spread;

        let base_forward = (aim_rot * Vec3::NEG_Z).normalize_or_zero();
        let right = (aim_rot * Vec3::X).normalize_or_zero();
        let up = (aim_rot * Vec3::Y).normalize_or_zero();
        let forward = (base_forward + right * spread_x + up * spread_y).normalize_or_zero();
        let forward_a = Vec3A::from(forward);
        let max_range = active_weapon.range.max(1.0);

        if active_weapon.mode == FireMode::HitscanWithTracer {
            let mut filter = QueryFilter::default();
            if let Some(shooter_col) = mapping.get_collider(shooter_entity) {
                filter = filter.exclude_collider(shooter_col);
            }
            if let Some(shooter_rb) = mapping.get_body(shooter_entity) {
                filter = filter.exclude_rigid_body(shooter_rb);
            }
            // Dead targets are hidden visually and skipped by LagCompensatedHitbox
            // checks, so also skip their Rapier collider during hitscan rays.
            let dead_target_filter = |col_handle: ColliderHandle, _col: &Collider| {
                if let Some(&hit_entity) = mapping.col_to_entity.get(&col_handle) {
                    if let Ok((_, health, _)) = targets.get(hit_entity) {
                        return health.current > 0.0;
                    }
                }
                true
            };
            filter = filter.predicate(&dead_target_filter);
            let ray = rapier3d::geometry::Ray::new(
                rapier3d::na::Point3::new(eye_origin.x, eye_origin.y, eye_origin.z),
                rapier3d::na::Vector3::new(forward.x, forward.y, forward.z),
            );
            let mut closest_t = max_range;
            let mut world_hit_entity: Option<Entity> = None;
            if let Some((hit_collider, toi)) = physics_world.query_pipeline.cast_ray(
                &physics_world.rigid_bodies,
                &physics_world.colliders,
                &ray,
                max_range,
                true,
                filter,
            ) {
                closest_t = toi;
                if let Some(&hit_entity) = mapping.col_to_entity.get(&hit_collider) {
                    world_hit_entity = Some(hit_entity);
                }
            }

            let mut closest_target = None;
            let mut hit_head = false;
            for (target_entity, target_health, hitbox) in targets.iter() {
                if target_entity == shooter_entity || target_health.current <= 0.0 {
                    continue;
                }

                if let Some(t) = ray_box_intersection(
                    Vec3::from(eye_origin),
                    forward,
                    Vec3::from(hitbox.center),
                    Vec3::from(hitbox.half_extents),
                ) {
                    if t <= closest_t {
                        closest_t = t;
                        closest_target = Some(target_entity);
                        let hit_y = eye_origin.y + forward.y * t;
                        let box_bottom = hitbox.center.y - hitbox.half_extents.y;
                        let box_height = (hitbox.half_extents.y * 2.0).max(1e-3);
                        let frac = (hit_y - box_bottom) / box_height;
                        hit_head = hitbox.head_fraction_y > 0.0 && frac >= hitbox.head_fraction_y;
                    }
                }
            }

            let resolved_target = closest_target.or(world_hit_entity);
            if let Some(target_entity) = resolved_target {
                if let Ok((_, mut health, _)) = targets.get_mut(target_entity) {
                    if health.current <= 0.0 {
                        continue;
                    }
                    let dmg = if hit_head {
                        active_weapon.damage * active_weapon.headshot_mult.max(1.0)
                    } else {
                        active_weapon.damage
                    };
                    let was_alive = health.current > 0.0;
                    health.current = (health.current - dmg).max(0.0);
                    let killed = was_alive && health.current <= 0.0;

                    if hit_validation.hits.len() < MAX_HITS_PER_FRAME {
                        let hit_point = eye_origin + forward_a * closest_t;
                        hit_validation.hits.push(HitRecord {
                            shooter: shooter_entity,
                            target: target_entity,
                            tick: current_tick,
                            damage: dmg,
                            headshot: hit_head,
                            killed,
                            hit_point,
                        });
                    }
                }
            }
        }

        if let Some(bullet_entity) = bullet_pool.lease(current_tick, &param_set.p0()) {
            let spawn_offset = forward_a * 0.55;
            let bullet_spawn_pos = eye_origin + spawn_offset;
            let bullet_velocity = forward_a * active_weapon.bullet_speed.max(60.0);
            let cosmetic_only = active_weapon.mode == FireMode::HitscanWithTracer;

            let mut bullet_query = param_set.p1();
            if let Ok((mut state, mut transform)) = bullet_query.get_mut(bullet_entity) {
                activate_bullet_properties(
                    &mut state,
                    &mut transform,
                    shooter_entity,
                    current_tick,
                    bullet_spawn_pos,
                    bullet_velocity,
                    active_weapon.damage,
                    cosmetic_only,
                );
            }
        }

        inventory.next_fire_tick = current_tick + active_weapon.fire_cooldown_ticks as u64;
    }
}

pub fn sys_update_bullets(
    time_sync: Res<TimeSync>,
    physics_world: Res<PhysicsWorld>,
    mapping: Res<EntityToPhysicsMap>,
    mut hit_validation: ResMut<GlobalHitValidationQueue>,
    mut bullets: Query<(Entity, &mut BulletState, &mut Transform3D)>,
    mut targets: Query<(Entity, &mut Health)>,
) {
    let dt = PHYSICS_FIXED_DELTA_TIME;
    let current_tick = time_sync.tick_count;

    for (entity, mut state, mut transform) in bullets.iter_mut() {
        if !state.active {
            continue;
        }

        if current_tick >= state.leased_at_tick + 120 {
            deactivate_bullet_properties(&mut state, &mut transform);
            continue;
        }

        let step = Vec3::from(state.velocity) * dt;
        let step_len = crate::math_utils::deterministic_len(step);

        if step_len > 1e-4 {
            let step_dir = step / step_len;
            let mut filter = QueryFilter::default();
            if let Some(col_handle) = mapping.get_collider(entity) {
                filter = filter.exclude_collider(col_handle);
            }
            if let Some(shooter_col) = mapping.get_collider(state.shooter) {
                filter = filter.exclude_collider(shooter_col);
            }
            if let Some(shooter_rb) = mapping.get_body(state.shooter) {
                filter = filter.exclude_rigid_body(shooter_rb);
            }

            let origin = rapier3d::na::Point3::new(transform.translation.x, transform.translation.y, transform.translation.z);
            let dir = rapier3d::na::Vector3::new(step_dir.x, step_dir.y, step_dir.z);
            let ray = rapier3d::geometry::Ray::new(origin, dir);

            if let Some((hit_collider, toi)) = physics_world.query_pipeline.cast_ray(
                &physics_world.rigid_bodies,
                &physics_world.colliders,
                &ray,
                step_len,
                true,
                filter,
            ) {
                if !state.cosmetic_only {
                    if let Some(hit_entity) = mapping.col_to_entity.get(&hit_collider) {
                        if *hit_entity != state.shooter {
                            if let Ok((_, mut health)) = targets.get_mut(*hit_entity) {
                                let was_alive = health.current > 0.0;
                                health.current = (health.current - state.damage).max(0.0);
                                if hit_validation.hits.len() < MAX_HITS_PER_FRAME {
                                    hit_validation.hits.push(HitRecord {
                                        shooter: state.shooter,
                                        target: *hit_entity,
                                        tick: current_tick,
                                        damage: state.damage,
                                        headshot: false,
                                        killed: was_alive && health.current <= 0.0,
                                        hit_point: transform.translation + Vec3A::from(step_dir * toi),
                                    });
                                }
                            }
                        }
                    }
                }

                deactivate_bullet_properties(&mut state, &mut transform);
                continue;
            }
        }

        transform.translation += Vec3A::from(step);
    }
}
