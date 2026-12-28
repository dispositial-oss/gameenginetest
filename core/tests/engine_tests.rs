use fps_engine_core::{
    math_utils::{deterministic_sin, deterministic_cos, DeterministicRng},
    serialization::{EntityStatePod, TargetStatePod, BulletStatePod, RigidBodyStatePod, calculate_snapshot_checksum_v2, DynamicSnapshot},
    WeaponInventory,
};
use std::f32::consts::{PI, FRAC_PI_2};

#[test]
fn test_deterministic_sin_precision() {
    // Zero
    assert!((deterministic_sin(0.0) - 0.0).abs() < 1e-6);

    // Peak (+PI/2)
    assert!((deterministic_sin(FRAC_PI_2) - 1.0).abs() < 1e-3, "sin(pi/2) was {}", deterministic_sin(FRAC_PI_2));

    // Boundary (+PI)
    assert!((deterministic_sin(PI) - 0.0).abs() < 1e-3, "sin(pi) was {}", deterministic_sin(PI));

    // Boundary (-PI)
    assert!((deterministic_sin(-PI) - 0.0).abs() < 1e-3, "sin(-pi) was {}", deterministic_sin(-PI));

    // Trough (-PI/2)
    assert!((deterministic_sin(-FRAC_PI_2) - (-1.0)).abs() < 1e-3, "sin(-pi/2) was {}", deterministic_sin(-FRAC_PI_2));

    // Periodic invariance across multiple rotations
    let two_pi = PI * 2.0;
    assert!((deterministic_sin(FRAC_PI_2 + two_pi * 5.0) - 1.0).abs() < 1e-3);
    assert!((deterministic_sin(FRAC_PI_2 - two_pi * 5.0) - 1.0).abs() < 1e-3);
}

#[test]
fn test_deterministic_cos() {
    assert!((deterministic_cos(0.0) - 1.0).abs() < 1e-3);
    assert!((deterministic_cos(FRAC_PI_2) - 0.0).abs() < 1e-3);
    assert!((deterministic_cos(PI) - (-1.0)).abs() < 1e-3);
    assert!((deterministic_cos(-PI) - (-1.0)).abs() < 1e-3);
}

#[test]
fn test_deterministic_rng_repeatability() {
    let mut rng_a = DeterministicRng::new(42, 0x12345678);
    let mut rng_b = DeterministicRng::new(42, 0x12345678);

    for _ in 0..100 {
        assert_eq!(rng_a.next_u32(), rng_b.next_u32());
        assert_eq!(rng_a.next_f32(), rng_b.next_f32());
    }

    let mut rng_c = DeterministicRng::new(43, 0x12345678);
    assert_ne!(rng_a.next_u32(), rng_c.next_u32());
}

#[test]
fn test_default_weapon_inventory_equipped() {
    let inv = WeaponInventory::default();
    assert!(!inv.weapons.is_empty(), "WeaponInventory should contain default weapons");
    let weapon = inv.active_weapon().expect("Active weapon should be equipped");
    assert!(weapon.damage > 0.0);
    assert!(weapon.range > 0.0);
    assert!(weapon.fire_cooldown_ticks > 0);
}

#[test]
fn test_pod_memory_safety_alignments() {
    // 16-byte alignment checks for SIMD serialization
    assert_eq!(std::mem::align_of::<EntityStatePod>(), 16);
    assert_eq!(std::mem::size_of::<EntityStatePod>() % 16, 0);
    assert_eq!(std::mem::size_of::<EntityStatePod>(), 256);

    assert_eq!(std::mem::align_of::<TargetStatePod>(), 16);
    assert_eq!(std::mem::size_of::<TargetStatePod>() % 16, 0);
    assert_eq!(std::mem::size_of::<TargetStatePod>(), 64);

    assert_eq!(std::mem::align_of::<BulletStatePod>(), 16);
    assert_eq!(std::mem::size_of::<BulletStatePod>() % 16, 0);

    assert_eq!(std::mem::align_of::<RigidBodyStatePod>(), 16);
    assert_eq!(std::mem::size_of::<RigidBodyStatePod>() % 16, 0);
}

#[test]
fn test_rollback_restores_all_weapon_slots_edges_and_combat_targets() {
    use bevy_ecs::prelude::*;
    use fps_engine_core::{
        combat::{
            sys_fire_weapons, sys_update_combat_targets, BulletPool, BulletState, CombatScore,
            CombatTarget, GlobalHitValidationQueue, LagCompensatedHitbox, ACTION_FIRE,
            BULLET_HOLDING_ZONE,
        },
        movement::{ACTION_SWITCH_NEXT},
        serialization::{
            sys_capture_snapshot_to_slot, sys_restore_snapshot_from_handle,
            SerializationQueryCache, SnapshotArena,
        },
        EntityToPhysicsMap, Health, InputState, KccCharacter, PhysicsWorld, PlayerCamera,
        PlayerIndex, PreviousTransform, TimeSync, Transform3D, Velocity, WeaponInventory,
    };

    let mut world = World::new();
    let mut pw = PhysicsWorld::new(glam::Vec3::new(0.0, -9.81, 0.0));
    pw.query_pipeline.update(&pw.rigid_bodies, &pw.colliders);
    let player = world
        .spawn((
            Transform3D {
                translation: glam::Vec3A::new(0.0, 1.0, 0.0),
                rotation: glam::Quat::IDENTITY,
            },
            PreviousTransform::default(),
            Velocity::default(),
            InputState::default(),
            PlayerCamera::default(),
            WeaponInventory::default(),
            KccCharacter::default(),
            Health::default(),
            PlayerIndex(0),
        ))
        .id();
    let target = world
        .spawn((
            Transform3D {
                translation: glam::Vec3A::new(0.0, 1.0, -10.0),
                rotation: glam::Quat::IDENTITY,
            },
            Health { current: 100.0, max: 100.0 },
            LagCompensatedHitbox {
                center: glam::Vec3A::new(0.0, 1.5, -10.0),
                half_extents: glam::Vec3A::new(0.5, 0.9, 0.5),
                head_fraction_y: 0.72,
            },
            CombatTarget {
                base_position: glam::Vec3A::new(0.0, 1.0, -10.0),
                patrol_axis: glam::Vec3A::new(2.0, 0.0, 0.0), // unnormalized on purpose
                patrol_amplitude: 3.0,
                patrol_speed: 2.0,
                points: 100,
                respawn_ticks: 0, // immediate respawn edge case
                dead_until_tick: 0,
                is_dead: false,
            },
        ))
        .id();
    let bullet = world
        .spawn((
            BulletState::default(),
            Transform3D { translation: BULLET_HOLDING_ZONE, rotation: glam::Quat::IDENTITY },
        ))
        .id();
    let mut pool = BulletPool::default();
    pool.entities.push(bullet);

    world.insert_resource(pw);
    world.insert_resource(EntityToPhysicsMap::default());
    world.insert_resource(TimeSync::new(60));
    world.insert_resource(pool);
    world.insert_resource(GlobalHitValidationQueue::default());
    world.insert_resource(CombatScore::default());
    world.insert_resource(SnapshotArena::default());
    let cache = SerializationQueryCache::new(&mut world);
    world.insert_resource(cache);

    let mut sched = Schedule::default();
    sched.add_systems((sys_update_combat_targets, sys_fire_weapons).chain());

    // Tick 1: fire 1 carbine shot (slot 0 -> 29 rounds) and save snapshot.
    world.resource_mut::<TimeSync>().tick_count = 1;
    world.get_mut::<InputState>(player).unwrap().action_mask = ACTION_FIRE;
    sched.run(&mut world);
    assert_eq!(world.get::<WeaponInventory>(player).unwrap().slots[0].ammo_in_mag, 29);
    let snap = sys_capture_snapshot_to_slot(&mut world, 1).expect("capture snap");
    let target_pos_t1 = world.get::<Transform3D>(target).unwrap().translation;

    // Switch to slot 1 (sidearm), fire it (11 rounds), mutate target health to dead, advance ticks.
    world.resource_mut::<TimeSync>().tick_count = 2;
    world.get_mut::<InputState>(player).unwrap().action_mask = ACTION_SWITCH_NEXT;
    sched.run(&mut world);
    assert_eq!(world.get::<WeaponInventory>(player).unwrap().active_slot, 1);

    world.resource_mut::<TimeSync>().tick_count = 12;
    world.get_mut::<InputState>(player).unwrap().action_mask = ACTION_FIRE;
    sched.run(&mut world);
    assert_eq!(world.get::<WeaponInventory>(player).unwrap().slots[1].ammo_in_mag, 11);
    world.get_mut::<WeaponInventory>(player).unwrap().slots[0].ammo_in_mag = 5;
    world.get_mut::<Health>(target).unwrap().current = 0.0;
    world.resource_mut::<TimeSync>().tick_count = 13;
    sched.run(&mut world);
    // respawn_ticks=0 -> marked dead on tick 13, then tick 14 >= 13 respawns.
    assert!(world.get::<CombatTarget>(target).unwrap().is_dead);
    let score = world.resource::<CombatScore>();
    assert_eq!((score.score, score.kills), (100, 1));
    world.resource_mut::<TimeSync>().tick_count = 14;
    sched.run(&mut world);
    assert!(!world.get::<CombatTarget>(target).unwrap().is_dead);
    assert_eq!(world.get::<Health>(target).unwrap().current, 100.0);
    let score = world.resource::<CombatScore>();
    assert_eq!((score.score, score.kills), (100, 1));

    // Checksum must differ before restore.
    let mutated = sys_capture_snapshot_to_slot(&mut world, 14).expect("mutated snap");
    assert_ne!(snap.checksum, mutated.checksum);

    // Rollback to tick 1: both weapon slots, active slot, edge flags, and target pos restore identically.
    assert!(sys_restore_snapshot_from_handle(&mut world, snap));
    let inv = world.get::<WeaponInventory>(player).unwrap();
    assert_eq!(inv.active_slot, 0);
    assert_eq!(inv.slots[0].ammo_in_mag, 29);
    assert_eq!(inv.slots[1].ammo_in_mag, 12);
    assert!(inv.prev_fire_pressed);
    assert_eq!(inv.prev_switch_mask, 0);
    assert_eq!(world.get::<Transform3D>(target).unwrap().translation, target_pos_t1);
    let score = world.resource::<CombatScore>();
    assert_eq!((score.score, score.kills), (0, 0));

    let after = sys_capture_snapshot_to_slot(&mut world, 2).expect("after snap");
    assert_eq!(snap.checksum, after.checksum);
}

#[test]
fn test_map_descriptor_validation_and_json_roundtrip() {
    use fps_engine_core::map::{MapDescriptor, TargetSpawnDescriptor};

    // Both shipping maps must satisfy the loader's validation contract.
    MapDescriptor::forest_home()
        .validate()
        .expect("Pine Hollow must validate");
    MapDescriptor::default_arena()
        .validate()
        .expect("Arena must validate");

    // Mismatched terrain height count, non-finite transforms, absurd target
    // counts and traversal in prop paths are all rejected.
    let mut bad_terrain = MapDescriptor::forest_home();
    if let Some(terrain) = bad_terrain.terrain.as_mut() {
        terrain.heights.pop();
    }
    assert!(bad_terrain.validate().is_err(), "short heightfield must fail");

    let mut nan_position = MapDescriptor::default_arena();
    nan_position.static_boxes[0].center[0] = f32::NAN;
    assert!(nan_position.validate().is_err(), "NaN center must fail");

    let mut traversal = MapDescriptor::forest_home();
    traversal.placed_props[0].asset_path = "../secret.fpsmesh".to_string();
    assert!(traversal.validate().is_err(), "path traversal must fail");
    traversal.placed_props[0].asset_path = "C:/absolute.fpsmesh".to_string();
    assert!(traversal.validate().is_err(), "absolute prop path must fail");

    let mut too_many_targets = MapDescriptor::forest_home();
    let mut extra_index = 0usize;
    while too_many_targets.combat_targets.len() <= 64 {
        too_many_targets.combat_targets.push(TargetSpawnDescriptor {
            name: format!("Extra {extra_index}"),
            position: [0.0, 0.0, 0.0],
            patrol_axis: [0.0, 0.0, 0.0],
            patrol_amplitude: 0.0,
            patrol_speed: 0.0,
            max_health: 100.0,
            points: 10,
        });
        extra_index += 1;
    }
    assert_eq!(too_many_targets.combat_targets.len(), 65);
    assert!(
        too_many_targets.validate().is_err(),
        ">64 combat targets must fail validation"
    );

    // Roundtrip the real map through disk and verify load_json applies validation.
    let dir = std::env::temp_dir().join(format!("fps_map_validation_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("pine_hollow.json");
    MapDescriptor::forest_home().save_json(&path).expect("save map");
    let loaded = MapDescriptor::load_json(&path).expect("load map");
    assert_eq!(loaded.name, "Pine Hollow");
    assert_eq!(loaded.combat_targets.len(), 6);
    assert_eq!(loaded.placed_props.len(), 16);
    let spawn = loaded.player_spawns.first().expect("spawn point");
    for target in &loaded.combat_targets {
        assert!(
            target.position[2] > spawn.position[2],
            "target '{}' at z={} must sit forward (+Z) of spawn z={}",
            target.name,
            target.position[2],
            spawn.position[2]
        );
    }
    assert_eq!(loaded.validate(), Ok(()));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_snapshot_checksum_determinism() {
    let mut snap1 = DynamicSnapshot::default();
    snap1.tick = 100;
    snap1.entity_count = 1;
    snap1.entities.push(EntityStatePod {
        entity_bits: 999,
        active: 1,
        health_current: 100.0,
        health_max: 100.0,
        ..Default::default()
    });

    let snap2 = snap1.clone();

    let hash1 = calculate_snapshot_checksum_v2(&snap1);
    let hash2 = calculate_snapshot_checksum_v2(&snap2);

    assert_eq!(hash1, hash2, "Checksums of identical snapshots must match exactly");
    assert_ne!(hash1, 0, "Checksum must be non-zero");
}
#[test]
fn test_snapshot_capture_and_restore_roundtrip() {
    use bevy_ecs::prelude::*;
    use fps_engine_core::{
        combat::{BulletPool, BulletState, BULLET_HOLDING_ZONE},
        movement::{sys_apply_movement, ACTION_JUMP},
        rapier3d::prelude::*,
        serialization::{
            sys_capture_snapshot_to_slot, sys_restore_snapshot_from_handle,
            SerializationQueryCache, SnapshotArena,
        },
        EntityToPhysicsMap, Health, InputState, KccCharacter, PhysicsWorld, PlayerCamera,
        PreviousTransform, TimeSync, Transform3D, Velocity, WeaponInventory,
    };

    let mut world = World::new();
    let mut pw = PhysicsWorld::new(glam::Vec3::new(0.0, -9.81, 0.0));
    let mut mapping = EntityToPhysicsMap::default();
    let ground = ColliderBuilder::cuboid(30.0, 0.5, 30.0)
        .translation(rapier3d::na::Vector3::new(0.0, -0.5, 0.0))
        .build();
    pw.colliders.insert(ground);
    pw.query_pipeline.update(&pw.rigid_bodies, &pw.colliders);

    let player = world
        .spawn((
            Transform3D {
                translation: glam::Vec3A::new(0.0, 0.85, 0.0),
                rotation: glam::Quat::IDENTITY,
            },
            PreviousTransform::default(),
            Velocity::default(),
            InputState::default(),
            PlayerCamera::default(),
            WeaponInventory::default(),
            KccCharacter::default(),
            Health::default(),
        ))
        .id();
    let rb = RigidBodyBuilder::kinematic_position_based()
        .translation(rapier3d::na::Vector3::new(0.0, 0.85, 0.0))
        .user_data(player.to_bits() as u128)
        .build();
    let col = ColliderBuilder::capsule_y(0.4, 0.4)
        .user_data(player.to_bits() as u128)
        .build();
    let rb_h = pw.rigid_bodies.insert(rb);
    let col_h = pw.colliders.insert_with_parent(col, rb_h, &mut pw.rigid_bodies);
    mapping.insert_body(player, rb_h);
    mapping.insert_collider(player, col_h);
    world.get_mut::<KccCharacter>(player).unwrap().col_handle = Some(col_h);

    let bullet_entity = world
        .spawn((
            BulletState::default(),
            Transform3D {
                translation: BULLET_HOLDING_ZONE,
                rotation: glam::Quat::IDENTITY,
            },
        ))
        .id();
    let mut pool = BulletPool::default();
    pool.entities.push(bullet_entity);

    world.insert_resource(pw);
    world.insert_resource(mapping);
    world.insert_resource(TimeSync::new(60));
    world.insert_resource(pool);
    world.insert_resource(SnapshotArena::default());
    let ser_cache = SerializationQueryCache::new(&mut world);
    world.insert_resource(ser_cache);

    let mut schedule = Schedule::default();
    schedule.add_systems(sys_apply_movement);

    // Step 10 ticks to settle on ground.
    for _ in 0..10 {
        schedule.run(&mut world);
        world.resource_mut::<TimeSync>().tick_count += 1;
    }

    let handle = sys_capture_snapshot_to_slot(&mut world, 10).expect("snapshot handle");
    let saved_pos = world.get::<Transform3D>(player).unwrap().translation;
    let saved_tick = world.resource::<TimeSync>().tick_count;

    // Mutate state by jumping forward 15 ticks.
    world.get_mut::<InputState>(player).unwrap().action_mask = ACTION_JUMP;
    for _ in 0..15 {
        schedule.run(&mut world);
        world.resource_mut::<TimeSync>().tick_count += 1;
    }
    assert_ne!(world.get::<Transform3D>(player).unwrap().translation, saved_pos);

    // Restore and confirm exact position + tick + post-restore checksum match.
    assert!(sys_restore_snapshot_from_handle(&mut world, handle));
    assert_eq!(world.resource::<TimeSync>().tick_count, saved_tick);
    assert_eq!(world.get::<Transform3D>(player).unwrap().translation, saved_pos);

    let after_handle = sys_capture_snapshot_to_slot(&mut world, 11).expect("after restore");
    assert_eq!(handle.checksum, after_handle.checksum);
}

#[test]
fn test_combat_single_damage_and_wall_occlusion() {
    use bevy_ecs::prelude::*;
    use fps_engine_core::{
        combat::{
            sys_fire_weapons, sys_update_bullets, BulletPool, BulletState,
            GlobalHitValidationQueue, LagCompensatedHitbox, ACTION_FIRE, BULLET_HOLDING_ZONE,
        },
        rapier3d::prelude::*,
        EntityToPhysicsMap, Health, InputState, PhysicsWorld, PlayerCamera, TimeSync, Transform3D,
        WeaponInventory,
    };

    let mut world = World::new();
    let mut pw = PhysicsWorld::new(glam::Vec3::new(0.0, -9.81, 0.0));
    let mapping = EntityToPhysicsMap::default();
    pw.query_pipeline.update(&pw.rigid_bodies, &pw.colliders);

    // Shooter at (0, 1, 0) looking towards -Z (yaw = 0, pitch = 0), eye at y = 1.70.
    let shooter = world
        .spawn((
            Transform3D {
                translation: glam::Vec3A::new(0.0, 1.0, 0.0),
                rotation: glam::Quat::IDENTITY,
            },
            InputState {
                action_mask: ACTION_FIRE,
                ..Default::default()
            },
            PlayerCamera::default(),
            WeaponInventory::default(),
        ))
        .id();

    let target = world
        .spawn((
            Transform3D {
                translation: glam::Vec3A::new(0.0, 1.0, -10.0),
                rotation: glam::Quat::IDENTITY,
            },
            Health {
                current: 100.0,
                max: 100.0,
            },
            LagCompensatedHitbox {
                center: glam::Vec3A::new(0.0, 1.5, -10.0),
                half_extents: glam::Vec3A::new(0.5, 0.9, 0.5),
                head_fraction_y: 0.0,
            },
        ))
        .id();

    let bullet = world
        .spawn((
            BulletState::default(),
            Transform3D {
                translation: BULLET_HOLDING_ZONE,
                rotation: glam::Quat::IDENTITY,
            },
        ))
        .id();
    let mut pool = BulletPool::default();
    pool.entities.push(bullet);

    world.insert_resource(pw);
    world.insert_resource(mapping);
    world.insert_resource(TimeSync::new(60));
    world.insert_resource(pool);
    world.insert_resource(GlobalHitValidationQueue::default());

    let mut schedule = Schedule::default();
    schedule.add_systems((sys_fire_weapons, sys_update_bullets).chain());

    // Fire once and advance 20 ticks so the cosmetic tracer reaches target depth.
    schedule.run(&mut world);
    world.get_mut::<InputState>(shooter).unwrap().action_mask = 0;
    for _ in 0..20 {
        world.resource_mut::<TimeSync>().tick_count += 1;
        schedule.run(&mut world);
    }

    // Must deal exactly 25.0 damage (once, NOT 50.0 double damage).
    let hp = world.get::<Health>(target).unwrap().current;
    assert!((hp - 75.0).abs() < 1e-4, "expected 75.0 HP after 1 shot, got {hp}");

    // Place a solid wall between shooter and target at z = -5 and shoot again.
    {
        let mut pw_res = world.resource_mut::<PhysicsWorld>();
        let pw = &mut *pw_res;
        let wall = ColliderBuilder::cuboid(4.0, 4.0, 0.25)
            .translation(rapier3d::na::Vector3::new(0.0, 1.5, -5.0))
            .build();
        pw.colliders.insert(wall);
        pw.query_pipeline.update(&pw.rigid_bodies, &pw.colliders);
    }
    world.resource_mut::<TimeSync>().tick_count += 20;
    world.get_mut::<InputState>(shooter).unwrap().action_mask = ACTION_FIRE;
    schedule.run(&mut world);
    let hp_after_wall = world.get::<Health>(target).unwrap().current;
    assert!(
        (hp_after_wall - 75.0).abs() < 1e-4,
        "shot through wall should not deal damage, got {hp_after_wall}"
    );
}

#[test]
fn test_dead_target_collider_does_not_occlude_live_target() {
    use bevy_ecs::prelude::*;
    use fps_engine_core::{
        combat::{
            sys_fire_weapons, BulletPool, BulletState, GlobalHitValidationQueue,
            LagCompensatedHitbox, ACTION_FIRE, BULLET_HOLDING_ZONE,
        },
        rapier3d::prelude::*,
        EntityToPhysicsMap, Health, InputState, PhysicsWorld, PlayerCamera, PlayerIndex, TimeSync,
        Transform3D, WeaponInventory,
    };

    let mut world = World::new();
    let mut pw = PhysicsWorld::new(glam::Vec3::new(0.0, -9.81, 0.0));
    let mut mapping = EntityToPhysicsMap::default();

    let shooter = world
        .spawn((
            Transform3D {
                translation: glam::Vec3A::new(0.0, 1.0, 0.0),
                rotation: glam::Quat::IDENTITY,
            },
            InputState {
                action_mask: ACTION_FIRE,
                ..Default::default()
            },
            PlayerCamera::default(),
            PlayerIndex(0),
            WeaponInventory::default(),
        ))
        .id();

    let dead_front = world
        .spawn((
            Transform3D {
                translation: glam::Vec3A::new(0.0, 0.0, -8.0),
                rotation: glam::Quat::IDENTITY,
            },
            Health { current: 0.0, max: 100.0 },
            LagCompensatedHitbox {
                center: glam::Vec3A::new(0.0, 0.9, -8.0),
                half_extents: glam::Vec3A::new(0.45, 0.9, 0.45),
                head_fraction_y: 0.72,
            },
        ))
        .id();
    let live_back = world
        .spawn((
            Transform3D {
                translation: glam::Vec3A::new(0.0, 0.0, -16.0),
                rotation: glam::Quat::IDENTITY,
            },
            Health { current: 100.0, max: 100.0 },
            LagCompensatedHitbox {
                center: glam::Vec3A::new(0.0, 0.9, -16.0),
                half_extents: glam::Vec3A::new(0.45, 0.9, 0.45),
                head_fraction_y: 0.72,
            },
        ))
        .id();

    let rb = RigidBodyBuilder::kinematic_position_based()
        .translation(rapier3d::na::Vector3::new(0.0, 0.0, -8.0))
        .user_data(dead_front.to_bits() as u128)
        .build();
    let col = ColliderBuilder::cuboid(0.45, 0.9, 0.45)
        .translation(rapier3d::na::Vector3::new(0.0, 0.9, 0.0))
        .build();
    let rb_h = pw.rigid_bodies.insert(rb);
    let col_h = pw.colliders.insert_with_parent(col, rb_h, &mut pw.rigid_bodies);
    mapping.insert_body(dead_front, rb_h);
    mapping.insert_collider(dead_front, col_h);
    pw.query_pipeline.update(&pw.rigid_bodies, &pw.colliders);

    let bullet = world
        .spawn((
            BulletState::default(),
            Transform3D {
                translation: BULLET_HOLDING_ZONE,
                rotation: glam::Quat::IDENTITY,
            },
        ))
        .id();
    let mut pool = BulletPool::default();
    pool.entities.push(bullet);

    world.insert_resource(pw);
    world.insert_resource(mapping);
    world.insert_resource(TimeSync::new(60));
    world.insert_resource(pool);
    world.insert_resource(GlobalHitValidationQueue::default());

    let mut sched = Schedule::default();
    sched.add_systems(sys_fire_weapons);
    sched.run(&mut world);

    assert!(
        world.get::<Health>(live_back).unwrap().current < 100.0,
        "shot must pass through dead target collider to hit live target behind it"
    );
    let _ = shooter;
}

#[test]
fn test_weapon_reload_switch_and_lag_compensation_rewind() {
    use bevy_ecs::prelude::*;
    use fps_engine_core::{
        combat::{
            sys_fire_weapons, BulletPool, GlobalHitValidationQueue, LagCompensatedHitbox,
            ACTION_FIRE,
        },
        lag_compensation::{
            sys_save_history_frame_exclusive, verify_hitscan_shot, FrameHistoryBuffer,
            HistoryQueryCache,
        },
        movement::{ACTION_ADS, ACTION_RELOAD, ACTION_SWITCH_NEXT},
        rapier3d::prelude::*,
        EntityToPhysicsMap, Health, InputState, KccCharacter, PhysicsWorld, PlayerCamera,
        TimeSync, Transform3D, Velocity, WeaponInventory,
    };

    let mut world = World::new();
    let mut pw = PhysicsWorld::new(glam::Vec3::new(0.0, -9.81, 0.0));
    let mut mapping = EntityToPhysicsMap::default();

    let shooter = world
        .spawn((
            Transform3D {
                translation: glam::Vec3A::new(0.0, 1.0, 0.0),
                rotation: glam::Quat::IDENTITY,
            },
            Velocity::default(),
            InputState::default(),
            PlayerCamera::default(),
            KccCharacter::default(),
            WeaponInventory::default(),
        ))
        .id();

    let enemy = world
        .spawn((
            Transform3D {
                translation: glam::Vec3A::new(0.0, 1.0, -12.0),
                rotation: glam::Quat::IDENTITY,
            },
            Velocity::default(),
            KccCharacter::default(),
            Health {
                current: 100.0,
                max: 100.0,
            },
            LagCompensatedHitbox::default(),
        ))
        .id();
    let enemy_rb = RigidBodyBuilder::kinematic_position_based()
        .translation(rapier3d::na::Vector3::new(0.0, 1.0, -12.0))
        .user_data(enemy.to_bits() as u128)
        .build();
    let enemy_col = ColliderBuilder::capsule_y(0.5, 0.45)
        .user_data(enemy.to_bits() as u128)
        .build();
    let erb = pw.rigid_bodies.insert(enemy_rb);
    let ecol = pw.colliders.insert_with_parent(enemy_col, erb, &mut pw.rigid_bodies);
    mapping.insert_body(enemy, erb);
    mapping.insert_collider(enemy, ecol);
    pw.query_pipeline.update(&pw.rigid_bodies, &pw.colliders);

    world.insert_resource(pw);
    world.insert_resource(mapping);
    world.insert_resource(TimeSync::new(60));
    world.insert_resource(BulletPool::default());
    world.insert_resource(GlobalHitValidationQueue::default());
    world.insert_resource(FrameHistoryBuffer::default());
    let hcache = HistoryQueryCache::new(&mut world);
    world.insert_resource(hcache);

    // Save tick 10 with enemy at z = -12.
    world.resource_mut::<TimeSync>().tick_count = 10;
    sys_save_history_frame_exclusive(&mut world);

    // Move enemy far away on tick 15.
    {
        let mut pw = world.resource_mut::<PhysicsWorld>();
        if let Some(rb) = pw.rigid_bodies.get_mut(erb) {
            rb.set_position(rapier3d::na::Isometry3::translation(15.0, 1.0, -12.0), true);
        }
        let pw_mut = &mut *pw;
        pw_mut
            .rigid_bodies
            .propagate_modified_body_positions_to_colliders(&mut pw_mut.colliders);
        pw_mut
            .query_pipeline
            .update(&pw_mut.rigid_bodies, &pw_mut.colliders);
    }

    // Rewind shot to tick 10 should still register a hit on enemy.
    world.resource_scope(|world, mut pw| {
        let hist = world.resource::<FrameHistoryBuffer>();
        let map = world.resource::<EntityToPhysicsMap>();
        let res = verify_hitscan_shot(
            shooter,
            10,
            glam::Vec3::new(0.0, 1.7, 0.0),
            glam::Vec3::NEG_Z,
            100.0,
            &mut pw,
            hist,
            map,
        );
        assert!(res.is_hit);
        assert_eq!(res.hit_entity, Some(enemy));
    });

    // Verify weapon fire -> ammo decrement -> reload -> switch works deterministically.
    let mut sched = Schedule::default();
    sched.add_systems(sys_fire_weapons);
    world.get_mut::<InputState>(shooter).unwrap().action_mask = ACTION_FIRE | ACTION_ADS;
    sched.run(&mut world);
    assert_eq!(
        world
            .get::<WeaponInventory>(shooter)
            .unwrap()
            .active_slot_state()
            .unwrap()
            .ammo_in_mag,
        29
    );

    world.get_mut::<InputState>(shooter).unwrap().action_mask = ACTION_RELOAD;
    sched.run(&mut world);
    assert!(world.get::<WeaponInventory>(shooter).unwrap().is_reloading);

    // Advance past reload duration (78 ticks).
    world.resource_mut::<TimeSync>().tick_count += 80;
    world.get_mut::<InputState>(shooter).unwrap().action_mask = 0;
    sched.run(&mut world);
    let inv = world.get::<WeaponInventory>(shooter).unwrap();
    assert!(!inv.is_reloading);
    assert_eq!(inv.active_slot_state().unwrap().ammo_in_mag, 30);
    assert_eq!(inv.active_slot_state().unwrap().reserve_ammo, 149);

    // Switch to slot 1 (sidearm).
    world.get_mut::<InputState>(shooter).unwrap().action_mask = ACTION_SWITCH_NEXT;
    sched.run(&mut world);
    assert_eq!(world.get::<WeaponInventory>(shooter).unwrap().active_slot, 1);
}
#[test]
fn test_kcc_ground_collision_and_rest() {
    use bevy_ecs::prelude::*;
    use fps_engine_core::{
        PhysicsWorld, EntityToPhysicsMap, InputState, KccCharacter, PlayerCamera,
        Velocity, Transform3D, rapier3d::prelude::*, movement::sys_apply_movement,
    };

    let mut world = World::new();
    let mut physics_world = PhysicsWorld::new(glam::Vec3::new(0.0, -9.81, 0.0));
    let mut mapping = EntityToPhysicsMap::default();

    // 1. Add Ground Floor collider (center [0, -0.1, 0], half_extents [26, 0.1, 32])
    let ground_col = ColliderBuilder::cuboid(26.0, 0.1, 32.0)
        .translation(rapier3d::na::Vector3::new(0.0, -0.1, 0.0))
        .build();
    physics_world.colliders.insert(ground_col);

    // 2. Add South Base Platform (center [0, 1.0, -22.0], half_extents [10, 1.0, 6.0])
    let plat_col = ColliderBuilder::cuboid(10.0, 1.0, 6.0)
        .translation(rapier3d::na::Vector3::new(0.0, 1.0, -22.0))
        .build();
    physics_world.colliders.insert(plat_col);

    physics_world.query_pipeline.update(&physics_world.rigid_bodies, &physics_world.colliders);

    // 3. Spawn Player at [0.0, 2.8, -20.0] (on top of South Base Platform)
    let player = world.spawn((
        Transform3D {
            translation: glam::Vec3A::new(0.0, 2.8, -20.0),
            rotation: glam::Quat::IDENTITY,
        },
        Velocity::default(),
        InputState::default(),
        PlayerCamera::default(),
        KccCharacter::default(),
    )).id();

    let rb = RigidBodyBuilder::kinematic_position_based()
        .translation(rapier3d::na::Vector3::new(0.0, 2.8, -20.0))
        .build();
    let col = ColliderBuilder::capsule_y(0.4, 0.4)
        .user_data(player.to_bits() as u128)
        .build();
    let rb_handle = physics_world.rigid_bodies.insert(rb);
    let col_handle = physics_world.colliders.insert_with_parent(col, rb_handle, &mut physics_world.rigid_bodies);
    mapping.insert_body(player, rb_handle);
    mapping.insert_collider(player, col_handle);

    world.insert_resource(physics_world);
    world.insert_resource(mapping);

    let mut schedule = Schedule::default();
    schedule.add_systems(sys_apply_movement);

    for tick in 0..60 {
        schedule.run(&mut world);
        let tf = world.get::<Transform3D>(player).unwrap();
        let kcc = world.get::<KccCharacter>(player).unwrap();
        let vel = world.get::<Velocity>(player).unwrap();
        if tick < 10 || tick == 59 {
            println!("Tick {}: Y={:.4}, grounded={}, vel_y={:.4}", tick, tf.translation.y, kcc.is_grounded, vel.linear.y);
        }
    }

    let final_tf = world.get::<Transform3D>(player).unwrap();
    let final_kcc = world.get::<KccCharacter>(player).unwrap();
    assert!(final_kcc.is_grounded, "Player should be grounded on platform");
    assert!((final_tf.translation.y - 2.8).abs() < 0.05, "Player Y should remain at ~2.8m, but was {}", final_tf.translation.y);
}

#[test]
fn test_sprint_jump_mouse_turn_never_escalates_speed() {
    use bevy_ecs::prelude::*;
    use fps_engine_core::{
        movement::{sys_apply_movement, ACTION_JUMP, ACTION_SPRINT},
        rapier3d::prelude::*,
        EntityToPhysicsMap, InputState, KccCharacter, PhysicsWorld, PlayerCamera, Transform3D,
        Velocity,
    };

    let mut world = World::new();
    let mut pw = PhysicsWorld::new(glam::Vec3::new(0.0, -9.81, 0.0));
    let mut mapping = EntityToPhysicsMap::default();
    pw.colliders.insert(
        ColliderBuilder::cuboid(200.0, 0.5, 200.0)
            .translation(rapier3d::na::Vector3::new(0.0, -0.5, 0.0))
            .build(),
    );
    pw.query_pipeline.update(&pw.rigid_bodies, &pw.colliders);

    let player = world
        .spawn((
            Transform3D {
                translation: glam::Vec3A::new(0.0, 0.8, 0.0),
                rotation: glam::Quat::IDENTITY,
            },
            Velocity::default(),
            InputState::default(),
            PlayerCamera::default(),
            KccCharacter::default(),
        ))
        .id();
    let rb = RigidBodyBuilder::kinematic_position_based()
        .translation(rapier3d::na::Vector3::new(0.0, 0.8, 0.0))
        .build();
    let col = ColliderBuilder::capsule_y(0.4, 0.4)
        .user_data(player.to_bits() as u128)
        .build();
    let rb_h = pw.rigid_bodies.insert(rb);
    let col_h = pw.colliders.insert_with_parent(col, rb_h, &mut pw.rigid_bodies);
    mapping.insert_body(player, rb_h);
    mapping.insert_collider(player, col_h);

    let sprint_cap = KccCharacter::default().sprint_speed;
    world.insert_resource(pw);
    world.insert_resource(mapping);

    let mut sched = Schedule::default();
    sched.add_systems(sys_apply_movement);

    let mut peak_horiz_speed = 0.0f32;
    for tick in 0..240 {
        {
            let mut input = world.get_mut::<InputState>(player).unwrap();
            input.movement_axis = glam::Vec2::new(if (tick / 15) % 2 == 0 { 0.7 } else { -0.7 }, -0.7).normalize();
            input.action_mask = ACTION_SPRINT | ACTION_JUMP;
            let mut cam = world.get_mut::<PlayerCamera>(player).unwrap();
            // Simulate continuous mouse-turning strafe rhythm.
            cam.yaw += if (tick / 15) % 2 == 0 { 0.08 } else { -0.08 };
        }
        sched.run(&mut world);
        let vel = world.get::<Velocity>(player).unwrap();
        let h_speed = glam::Vec2::new(vel.linear.x, vel.linear.z).length();
        peak_horiz_speed = peak_horiz_speed.max(h_speed);
    }

    assert!(
        peak_horiz_speed <= sprint_cap + 1e-3,
        "sprint-jump-strafe speed escalated to {peak_horiz_speed:.3} m/s (cap {sprint_cap:.3})"
    );
}

#[test]
fn test_checksum_invariant_to_target_archetype_move() {
    use bevy_ecs::prelude::*;
    use fps_engine_core::{
        combat::{CombatTarget, LagCompensatedHitbox},
        serialization::{
            sys_capture_snapshot_to_slot, SerializationQueryCache, SnapshotArena,
        },
        Health, TimeSync, Transform3D,
    };

    #[derive(Component)]
    struct RenderOnlyMarker;

    let mut world = World::new();
    world.insert_resource(TimeSync::new(60));
    world.insert_resource(SnapshotArena::default());

    let t0 = world
        .spawn((
            Transform3D {
                translation: glam::Vec3A::new(-3.0, 0.0, -20.0),
                rotation: glam::Quat::IDENTITY,
            },
            Health { current: 100.0, max: 100.0 },
            LagCompensatedHitbox::default(),
            CombatTarget::default(),
        ))
        .id();
    let _t1 = world
        .spawn((
            Transform3D {
                translation: glam::Vec3A::new(3.0, 0.0, -20.0),
                rotation: glam::Quat::IDENTITY,
            },
            Health { current: 120.0, max: 120.0 },
            LagCompensatedHitbox::default(),
            CombatTarget::default(),
        ))
        .id();

    let cache = SerializationQueryCache::new(&mut world);
    world.insert_resource(cache);

    let before = sys_capture_snapshot_to_slot(&mut world, 0).expect("snapshot before");
    // Move t0 to a new ECS table (simulating async `push_children` in the client).
    world.entity_mut(t0).insert(RenderOnlyMarker);
    let after = sys_capture_snapshot_to_slot(&mut world, 1).expect("snapshot after");

    assert_eq!(
        before.checksum, after.checksum,
        "render-side component insertion reordered targets and broke rollback determinism"
    );
}
