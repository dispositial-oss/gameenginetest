//! Kinematic Character Controller (KCC) with Quake-style acceleration,
//! air-strafing, sprint/crouch, step-up obstacle navigation, and rock-solid ground snapping.

use bevy_ecs::prelude::*;
use glam::{Vec2, Vec3, Vec3A};
use rapier3d::prelude::*;
use crate::{
    InputState, KccCharacter, PlayerCamera, Velocity, Transform3D, WeaponInventory,
    PhysicsWorld, EntityToPhysicsMap, TIME_STEP as PHYSICS_FIXED_DELTA_TIME,
    math_utils::{deterministic_cos, deterministic_sin},
};

pub const ACTION_FIRE: u32 = 1 << 0;
pub const ACTION_JUMP: u32 = 1 << 1;
pub const ACTION_SPRINT: u32 = 1 << 2;
pub const ACTION_CROUCH: u32 = 1 << 3;
pub const ACTION_ADS: u32 = 1 << 4;
pub const ACTION_RELOAD: u32 = 1 << 5;
pub const ACTION_SWITCH_NEXT: u32 = 1 << 6;
pub const ACTION_SWITCH_PREV: u32 = 1 << 7;

const COYOTE_TIME: f32 = 0.12;       // 120ms grace window
const JUMP_BUFFER_TIME: f32 = 0.10;  // 100ms buffer window

/// Maps a movement axis (x = right, y = back) to a horizontal world-space
/// direction for a camera yaw, where yaw `0` faces `-Z`.
///
/// This is the single source of truth for camera-relative movement. The
/// previous implementation negated the sine terms, which mirrored the basis:
/// pressing W only aligned with the view at yaw 0° and 180°, and strafed the
/// wrong way on the east/west halves of the map.
#[inline]
pub fn camera_relative_move(axis: Vec2, yaw: f32) -> Vec3 {
    let sin_yaw = deterministic_sin(yaw);
    let cos_yaw = deterministic_cos(yaw);
    // forward = (-sin, 0, -cos), right = (cos, 0, -sin)
    // wish = right * axis.x + forward * (-axis.y)
    Vec3::new(
        axis.x * cos_yaw + axis.y * sin_yaw,
        0.0,
        -axis.x * sin_yaw + axis.y * cos_yaw,
    )
}

/// System that executes the deterministic kinematic character controller movement.
pub fn sys_apply_movement(
    physics_world: Res<PhysicsWorld>,
    mapping: Res<EntityToPhysicsMap>,
    mut query: Query<(
        Entity,
        &InputState,
        &PlayerCamera,
        &mut Transform3D,
        &mut Velocity,
        &mut KccCharacter,
        Option<&WeaponInventory>,
    )>,
) {
    let dt = PHYSICS_FIXED_DELTA_TIME;

    for (entity, input, camera, mut transform, mut velocity, mut character, inventory_opt) in query.iter_mut() {
        let was_grounded = character.is_grounded;
        let jump_pressed = (input.action_mask & ACTION_JUMP) != 0;
        let sprint_pressed = (input.action_mask & ACTION_SPRINT) != 0;
        let crouch_pressed = (input.action_mask & ACTION_CROUCH) != 0;
        let ads_pressed = (input.action_mask & ACTION_ADS) != 0;
        let fire_pressed = (input.action_mask & ACTION_FIRE) != 0;

        let target_ads = if ads_pressed && !sprint_pressed { 1.0 } else { 0.0 };
        let ads_step = (10.0 * dt).min(1.0);
        character.ads_factor += (target_ads - character.ads_factor) * ads_step;

        character.slide_cooldown = (character.slide_cooldown - dt).max(0.0);

        let mut vel_h = Vec3::new(velocity.linear.x, 0.0, velocity.linear.z);
        let horiz_speed = vel_h.length();
        let wish_dir = camera_relative_move(input.movement_axis, camera.yaw);
        let wish_len = wish_dir.length();

        // Trigger CoD-style tactical crouch-slide when crouching out of a fast sprint.
        if !character.is_sliding
            && crouch_pressed
            && was_grounded
            && character.slide_cooldown <= 0.0
            && horiz_speed >= character.max_speed * 1.05
            && wish_len > 0.1
        {
            character.is_sliding = true;
            character.slide_timer = character.slide_duration;
            character.slide_cooldown = 0.85;
            let slide_dir = if wish_len > 1e-3 {
                wish_dir / wish_len
            } else {
                vel_h / horiz_speed.max(1e-3)
            };
            vel_h = slide_dir * character.slide_speed;
        }

        if character.is_sliding {
            character.slide_timer = (character.slide_timer - dt).max(0.0);
            if character.slide_timer <= 0.0 || !crouch_pressed || jump_pressed {
                character.is_sliding = false;
                character.slide_timer = 0.0;
            }
        }

        character.is_sprinting =
            sprint_pressed && !crouch_pressed && !ads_pressed && !fire_pressed && was_grounded;
        character.is_crouching = crouch_pressed || character.is_sliding;

        // Dynamic capsule dimensions (crouch/slide compression)
        let (half_height, radius) = if character.is_crouching {
            (0.20, character.radius)
        } else {
            (character.half_height, character.radius)
        };
        let feet_to_center = half_height + radius; // 0.80m standing, 0.60m crouching

        // =====================================================================
        // 1. TIMERS
        // =====================================================================
        if was_grounded {
            character.coyote_timer = COYOTE_TIME;
        } else {
            character.coyote_timer = (character.coyote_timer - dt).max(0.0);
        }

        if jump_pressed {
            character.jump_buffer_timer = JUMP_BUFFER_TIME;
        } else {
            character.jump_buffer_timer = (character.jump_buffer_timer - dt).max(0.0);
        }

        // =====================================================================
        // 2. HORIZONTAL ACCELERATION, SLIDE, ADS & SPRINT/CROUCH
        // =====================================================================
        if was_grounded {
            let eff_friction = if character.is_sliding {
                character.friction * 0.28
            } else {
                character.friction
            };
            let friction_factor = (1.0 - eff_friction * dt).max(0.0);
            vel_h = vel_h * friction_factor;
            if vel_h.length_squared() < 1e-4 {
                vel_h = Vec3::ZERO;
            }
        }

        let ads_mult = inventory_opt
            .and_then(|inv| inv.active_weapon())
            .map(|w| 1.0 - (1.0 - w.ads_speed_mult) * character.ads_factor)
            .unwrap_or(1.0);

        // Target speed depending on stance
        let target_max_speed = if character.is_sliding {
            character.slide_speed * 0.65
        } else if character.is_crouching {
            character.crouch_speed * ads_mult
        } else if character.is_sprinting {
            character.sprint_speed
        } else {
            character.max_speed * ads_mult
        };

        let post_friction_speed = vel_h.length();
        if wish_len > 1e-3 && !character.is_sliding {
            let norm_wish = wish_dir / wish_len;
            let wish_speed = wish_len.min(1.0) * target_max_speed;
            let accel_rate = if was_grounded {
                character.acceleration
            } else {
                character.acceleration * 0.22 // CoD-style air control without bunny-hop escalation
            };

            let current_speed = vel_h.dot(norm_wish);
            let add_speed = wish_speed - current_speed;
            if add_speed > 0.0 {
                let accel = (accel_rate * dt * wish_speed).min(add_speed);
                vel_h += norm_wish * accel;
            }

            // Guard against unbounded perpendicular strafe / mouse-turn speed
            // escalation on both ground turns and air-strafes.
            let speed_cap = post_friction_speed
                .max(target_max_speed)
                .min(character.sprint_speed);
            let new_speed = vel_h.length();
            if new_speed > speed_cap && new_speed > 1e-4 {
                vel_h *= speed_cap / new_speed;
            }
        }

        // =====================================================================
        // 3. JUMP & GRAVITY
        // =====================================================================
        let can_jump = character.coyote_timer > 0.0;
        if character.jump_buffer_timer > 0.0 && can_jump {
            velocity.linear.y = character.jump_impulse;
            character.coyote_timer = 0.0;
            character.jump_buffer_timer = 0.0;
            character.is_grounded = false;
        }

        let mut vel_v = velocity.linear.y;
        if !character.is_grounded || vel_v > 0.0 {
            let gravity_mult = if vel_v < 0.0 {
                character.fall_gravity_mult
            } else if !jump_pressed && vel_v > 0.0 {
                2.2 // Short-hop cutoff
            } else {
                1.0
            };

            vel_v -= character.gravity * gravity_mult * dt;
        }

        if vel_v < -50.0 {
            vel_v = -50.0;
        }

        velocity.linear = Vec3A::new(vel_h.x, vel_v, vel_h.z);

        // =====================================================================
        // 4. STEP 1: HORIZONTAL SWEEP & STEP-UP (Obstacle & Wall Navigation)
        // =====================================================================
        let mut current_pos = Vec3::from(transform.translation);
        let mut h_movement = Vec3::new(velocity.linear.x, 0.0, velocity.linear.z) * dt;

        let q = transform.rotation;
        let rot = rapier3d::na::UnitQuaternion::from_quaternion(rapier3d::na::Quaternion::new(q.w, q.x, q.y, q.z));

        let mut filter = QueryFilter::default();
        if let Some(col_handle) = mapping.get_collider(entity) {
            filter = filter.exclude_collider(col_handle);
        }
        if let Some(rb_handle) = mapping.get_body(entity) {
            filter = filter.exclude_rigid_body(rb_handle);
        }

        let cos_max_slope = deterministic_cos(character.max_slope_angle);
        // Stack-allocated capsule avoids per-tick Arc heap allocation in SharedShape.
        let sweep_shape = Capsule::new_y(half_height, radius);

        for _iteration in 0..3 {
            let h_len = h_movement.length();
            if h_len < 1e-4 {
                break;
            }

            let h_dir = h_movement / h_len;
            let h_dir_na = rapier3d::na::Vector3::new(h_dir.x, 0.0, h_dir.z);
            let pos_na = rapier3d::na::Isometry3::from_parts(
                rapier3d::na::Translation3::new(current_pos.x, current_pos.y, current_pos.z),
                rot,
            );

            if let Some((_, hit)) = physics_world.query_pipeline.cast_shape(
                &physics_world.rigid_bodies,
                &physics_world.colliders,
                &pos_na,
                &h_dir_na,
                &sweep_shape,
                h_len + 0.01,
                true,
                filter.clone(),
            ) {
                let actual_travel = (hit.toi - 0.01).max(0.0).min(h_len);
                current_pos += h_dir * actual_travel;

                let mut normal = Vec3::new(hit.normal2.x, hit.normal2.y, hit.normal2.z);
                if normal.length_squared() < 1e-4 {
                    normal = -Vec3::new(hit.normal1.x, hit.normal1.y, hit.normal1.z);
                }
                if normal.length_squared() > 1e-4 {
                    normal = normal.normalize();
                } else {
                    normal = -h_dir;
                }
                if normal.dot(h_dir) > 0.0 {
                    normal = -normal;
                }

                // Step-up logic: attempt to climb low curbs and steps
                let mut stepped = false;
                if character.step_height > 0.0 && normal.y < cos_max_slope {
                    let step_dist = character.step_height;
                    let elevated_pos = current_pos + Vec3::Y * step_dist;
                    let elev_pos_na = rapier3d::na::Isometry3::from_parts(
                        rapier3d::na::Translation3::new(elevated_pos.x, elevated_pos.y, elevated_pos.z),
                        rot,
                    );

                    let remaining_dist = (h_len - actual_travel).max(0.0);
                    if remaining_dist > 1e-4 {
                        let fwd_cast = physics_world.query_pipeline.cast_shape(
                            &physics_world.rigid_bodies,
                            &physics_world.colliders,
                            &elev_pos_na,
                            &h_dir_na,
                            &sweep_shape,
                            remaining_dist + 0.01,
                            true,
                            filter.clone(),
                        );

                        if fwd_cast.is_none() {
                            current_pos = elevated_pos + h_dir * remaining_dist;
                            h_movement = Vec3::ZERO;
                            stepped = true;
                        }
                    }
                }

                if !stepped {
                    // Slide along wall normal
                    let remaining = h_movement - h_dir * actual_travel;
                    let into_wall = remaining.dot(normal);
                    if into_wall < 0.0 {
                        h_movement = remaining - normal * into_wall;
                    } else {
                        h_movement = remaining;
                    }
                    current_pos += normal * 1e-3;
                }
            } else {
                current_pos += h_movement;
                break;
            }
        }

        // =====================================================================
        // 5. STEP 2: VERTICAL MOTION & PRECISE GROUND PROBE
        // =====================================================================
        let mut grounded_this_frame = false;

        // Apply vertical velocity
        current_pos.y += velocity.linear.y * dt;

        // Cast downward from above feet to reliably probe for ground
        let probe_start_y = current_pos.y + 0.10; // 10cm above center
        let max_probe_dist = 0.10 + feet_to_center + if was_grounded || velocity.linear.y <= 0.0 {
            character.ground_snap_dist + 0.15
        } else {
            0.05
        };

        let ray_pos_na = rapier3d::na::Isometry3::from_parts(
            rapier3d::na::Translation3::new(current_pos.x, probe_start_y, current_pos.z),
            rot,
        );

        let cast_hit = physics_world.query_pipeline.cast_shape(
            &physics_world.rigid_bodies,
            &physics_world.colliders,
            &ray_pos_na,
            &rapier3d::na::Vector3::new(0.0, -1.0, 0.0),
            &sweep_shape,
            max_probe_dist,
            true,
            filter.clone(),
        );
        if let Some((_, hit)) = cast_hit {
            let mut normal = -Vec3::new(hit.normal2.x, hit.normal2.y, hit.normal2.z);
            if normal.length_squared() < 1e-4 {
                normal = Vec3::new(hit.normal1.x, hit.normal1.y, hit.normal1.z);
            }
            if normal.length_squared() > 1e-4 {
                normal = normal.normalize();
            } else {
                normal = Vec3::Y;
            }
            if normal.y < 0.0 {
                normal = -normal;
            }

            if normal.y >= cos_max_slope {
                let ground_y = probe_start_y - hit.toi - feet_to_center;
                let target_pos_y = ground_y + feet_to_center;
                let should_snap = if was_grounded {
                    velocity.linear.y <= 0.0
                } else {
                    velocity.linear.y <= 0.0 && current_pos.y <= target_pos_y + 0.08
                };

                if should_snap {
                    current_pos.y = target_pos_y;
                    velocity.linear.y = 0.0;
                    grounded_this_frame = true;
                }
            }
        }

        // =====================================================================
        // 6. FINALIZE POSITION & STATE
        // =====================================================================
        transform.translation = current_pos.into();
        character.is_grounded = grounded_this_frame;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Quat;
    use std::f32::consts::{FRAC_PI_2, PI};

    /// The camera basis Bevy uses for the same yaw:
    /// `Quat::from_rotation_y(yaw) * -Z` for forward.
    fn basis(yaw: f32) -> (Vec3, Vec3) {
        let rotation = Quat::from_rotation_y(yaw);
        (
            rotation * Vec3::NEG_Z,
            rotation * Vec3::X,
        )
    }

    #[test]
    fn w_always_matches_camera_forward() {
        for yaw in [0.0, 0.4, FRAC_PI_2, 2.3, PI, -1.1, -FRAC_PI_2] {
            let (forward, _) = basis(yaw);
            let wish = camera_relative_move(Vec2::new(0.0, -1.0), yaw);
            assert!(
                (wish - forward).length() < 1e-4,
                "W at yaw {yaw} produced {wish:?}, expected {forward:?}"
            );
        }
    }

    #[test]
    fn d_always_matches_camera_right() {
        for yaw in [0.0, 0.4, FRAC_PI_2, 2.3, PI, -1.1, -FRAC_PI_2] {
            let (_, right) = basis(yaw);
            let wish = camera_relative_move(Vec2::new(1.0, 0.0), yaw);
            assert!(
                (wish - right).length() < 1e-4,
                "D at yaw {yaw} produced {wish:?}, expected {right:?}"
            );
        }
    }

    #[test]
    fn opposite_inputs_produce_opposite_directions() {
        for yaw in [0.0, 0.7, FRAC_PI_2, PI, -2.4] {
            let w = camera_relative_move(Vec2::new(0.0, -1.0), yaw);
            let s = camera_relative_move(Vec2::new(0.0, 1.0), yaw);
            let d = camera_relative_move(Vec2::new(1.0, 0.0), yaw);
            let a = camera_relative_move(Vec2::new(-1.0, 0.0), yaw);
            assert!((w + s).length() < 1e-5);
            assert!((d + a).length() < 1e-5);
        }
    }

    #[test]
    fn diagonal_input_stays_normalized() {
        let diagonal = Vec2::new(1.0, -1.0).normalize();
        let wish = camera_relative_move(diagonal, 0.9);
        assert!((wish.length() - 1.0).abs() < 1e-4);
    }
}