use bevy_ecs::prelude::*;
use fps_engine_core::{
    map::MapDescriptor,
    rapier3d::na::{DMatrix, Vector3},
    rapier3d::prelude::ColliderBuilder,
    vehicle::{
        sys_step_vehicles, CourseCheckpoint, MudZone, SurfaceZone, VehicleConfig, VehicleCourse,
        VehicleInput, VehicleState, WheelSurface, WHEEL_FL, WHEEL_FR,
    },
    PhysicsWorld, Transform3D, Velocity,
};
use glam::{Quat, Vec2, Vec3A};

fn setup_flat_world() -> (World, Entity) {
    let mut world = World::new();
    let mut pw = PhysicsWorld::new(glam::Vec3::new(0.0, -9.81, 0.0));
    pw.colliders.insert(
        ColliderBuilder::cuboid(300.0, 0.5, 300.0)
            .translation(Vector3::new(0.0, -0.5, 0.0))
            .build(),
    );
    pw.query_pipeline.update(&pw.rigid_bodies, &pw.colliders);
    world.insert_resource(pw);
    world.insert_resource(VehicleCourse {
        water_level: Some(-0.3),
        mud_zones: vec![MudZone {
            center: Vec2::new(40.0, 0.0),
            radius: 12.0,
        }],
        wood_zones: vec![SurfaceZone {
            min: Vec3A::new(-25.0, -0.5, -10.0),
            max: Vec3A::new(-15.0, 1.0, 10.0),
            surface: WheelSurface::Wood,
        }],
        trail_points: vec![Vec2::new(0.0, 10.0), Vec2::new(0.0, -40.0)],
        checkpoints: vec![CourseCheckpoint {
            position: Vec3A::new(0.0, 0.0, -12.0),
            radius: 8.0,
            yaw_rad: 0.0,
        }],
        world_half_extent: 200.0,
    });
    let spawn = Vec3A::new(0.0, 1.0, 0.0);
    let truck = world
        .spawn((
            VehicleInput::default(),
            VehicleConfig::default(),
            VehicleState::at_spawn(spawn, 0.0),
            Transform3D {
                translation: spawn,
                rotation: Quat::IDENTITY,
            },
            Velocity::default(),
        ))
        .id();
    (world, truck)
}

#[test]
fn vehicle_settles_with_four_wheel_contacts_and_progressive_sag() {
    let (mut world, truck) = setup_flat_world();
    let mut sched = Schedule::default();
    sched.add_systems(sys_step_vehicles);
    for _ in 0..120 {
        sched.run(&mut world);
    }
    let state = world.get::<VehicleState>(truck).unwrap();
    let tf = world.get::<Transform3D>(truck).unwrap();
    assert!(
        state.wheel_contact.iter().all(|&c| c),
        "all 4 wheels must contact flat ground: {:?}",
        state.wheel_contact
    );
    assert!(!state.airborne);
    // Progressive coilover should settle smoothly near 0.25..0.48 static sag.
    for (i, &c) in state.wheel_compression.iter().enumerate() {
        assert!(
            c > 0.22 && c < 0.52,
            "wheel {i} static sag out of expected range: {c}"
        );
    }
    assert!(
        tf.translation.y > 0.55 && tf.translation.y < 1.35,
        "chassis height unexpected: {}",
        tf.translation.y
    );
    assert_eq!(state.dominant_surface, WheelSurface::Gravel);
}

#[test]
fn vehicle_accelerates_boosts_nitro_and_hits_checkpoint() {
    let (mut world, truck) = setup_flat_world();
    let mut sched = Schedule::default();
    sched.add_systems(sys_step_vehicles);

    // Drive forward without nitro first.
    for _ in 0..120 {
        world.get_mut::<VehicleInput>(truck).unwrap().throttle = 1.0;
        sched.run(&mut world);
    }
    let speed_normal = world.get::<VehicleState>(truck).unwrap().forward_speed;
    let accel_z = world.get::<VehicleState>(truck).unwrap().chassis_accel_local.z;
    assert!(speed_normal > 12.0, "expected strong forward acceleration, got {speed_normal}");
    assert!(accel_z < -0.5, "accelerating along -Z should produce negative local accel.z, got {accel_z}");
    assert!(
        world.get::<VehicleState>(truck).unwrap().checkpoints_hit >= 1,
        "expected vehicle to trigger checkpoint along -Z"
    );

    // Engage nitro boost and verify speed climbs and fuel drains.
    let fuel_before = world.get::<VehicleState>(truck).unwrap().nitro_fuel;
    for _ in 0..45 {
        let mut input = world.get_mut::<VehicleInput>(truck).unwrap();
        input.throttle = 1.0;
        input.nitro = true;
        sched.run(&mut world);
    }
    let state_after = world.get::<VehicleState>(truck).unwrap();
    assert!(state_after.nitro_active);
    assert!(state_after.nitro_fuel < fuel_before, "nitro must consume fuel");
    assert!(
        state_after.forward_speed > speed_normal + 3.0,
        "nitro must boost speed ({} -> {})",
        speed_normal,
        state_after.forward_speed
    );
}

#[test]
fn ackermann_steering_turns_inner_wheel_sharper() {
    let (mut world, truck) = setup_flat_world();
    let mut sched = Schedule::default();
    sched.add_systems(sys_step_vehicles);

    // Steer LEFT (`steer = -1.0`, positive steer_angle => FL is inner wheel).
    for _ in 0..25 {
        world.get_mut::<VehicleInput>(truck).unwrap().steer = -1.0;
        sched.run(&mut world);
    }
    let angles_left = world.get::<VehicleState>(truck).unwrap().wheel_steer_angles;
    assert!(
        angles_left[WHEEL_FL] > angles_left[WHEEL_FR] && angles_left[WHEEL_FR] > 0.0,
        "left turn must steer FL sharper than FR: {angles_left:?}"
    );

    // Steer RIGHT (`steer = +1.0`, negative steer_angle => FR is inner wheel).
    for _ in 0..60 {
        world.get_mut::<VehicleInput>(truck).unwrap().steer = 1.0;
        sched.run(&mut world);
    }
    let angles_right = world.get::<VehicleState>(truck).unwrap().wheel_steer_angles;
    assert!(
        angles_right[WHEEL_FR] < angles_right[WHEEL_FL] && angles_right[WHEEL_FL] < 0.0,
        "right turn must steer FR sharper (more negative) than FL: {angles_right:?}"
    );
}

#[test]
fn per_wheel_surface_detection_distinguishes_mud_wood_dirt() {
    let (mut world, truck) = setup_flat_world();
    let mut sched = Schedule::default();
    sched.add_systems(sys_step_vehicles);

    // Place on mud patch (center 40, 0).
    world.get_mut::<Transform3D>(truck).unwrap().translation = Vec3A::new(40.0, 1.0, 0.0);
    for _ in 0..30 {
        sched.run(&mut world);
    }
    let mud_state = world.get::<VehicleState>(truck).unwrap();
    assert!(mud_state.on_mud);
    assert!(mud_state.wheel_surface.iter().all(|&s| s == WheelSurface::Mud));
    assert_eq!(mud_state.dominant_surface, WheelSurface::Mud);

    // Place on wood deck (-20, 0).
    world.get_mut::<Transform3D>(truck).unwrap().translation = Vec3A::new(-20.0, 1.0, 0.0);
    for _ in 0..20 {
        sched.run(&mut world);
    }
    let wood_state = world.get::<VehicleState>(truck).unwrap();
    assert!(wood_state.wheel_surface.iter().all(|&s| s == WheelSurface::Wood));
    assert_eq!(wood_state.dominant_surface, WheelSurface::Wood);

    // Place off trail on dirt (15, 0).
    world.get_mut::<Transform3D>(truck).unwrap().translation = Vec3A::new(15.0, 1.0, 0.0);
    for _ in 0..20 {
        sched.run(&mut world);
    }
    let dirt_state = world.get::<VehicleState>(truck).unwrap();
    assert!(dirt_state.wheel_surface.iter().all(|&s| s == WheelSurface::Dirt));
}

#[test]
fn heavy_cornering_with_handbrake_stays_stable_and_finite() {
    let (mut world, truck) = setup_flat_world();
    let mut sched = Schedule::default();
    sched.add_systems(sys_step_vehicles);

    // Accelerate to speed.
    for _ in 0..100 {
        let mut input = world.get_mut::<VehicleInput>(truck).unwrap();
        input.throttle = 1.0;
        input.steer = 0.0;
        input.handbrake = false;
        sched.run(&mut world);
    }
    // Crank hard turn + handbrake powerslide.
    for _ in 0..90 {
        let mut input = world.get_mut::<VehicleInput>(truck).unwrap();
        input.throttle = 0.8;
        input.steer = 1.0;
        input.handbrake = true;
        sched.run(&mut world);
    }
    let tf = world.get::<Transform3D>(truck).unwrap();
    let vel = world.get::<Velocity>(truck).unwrap();
    let state = world.get::<VehicleState>(truck).unwrap();
    assert!(tf.translation.is_finite() && tf.rotation.is_finite());
    assert!(vel.linear.is_finite() && vel.angular.is_finite());
    assert!(state.wheel_slip_ratio[2] <= -0.9 && state.wheel_slip_ratio[3] <= -0.9, "handbrake must lock rear tires");
    assert!((tf.rotation * glam::Vec3::Y).y > 0.65, "ARB + damping must prevent tipping over on flat turn");
}

#[test]
fn high_drop_absorbs_with_bump_stop_and_landing_impulse() {
    let (mut world, truck) = setup_flat_world();
    let mut sched = Schedule::default();
    sched.add_systems(sys_step_vehicles);

    world.get_mut::<Transform3D>(truck).unwrap().translation = Vec3A::new(0.0, 6.5, 0.0);
    let mut saw_airborne = false;
    let mut peak_impulse = 0.0f32;
    let mut max_y_after_land = f32::MIN;
    let mut landed = false;

    for _ in 0..180 {
        sched.run(&mut world);
        let state = world.get::<VehicleState>(truck).unwrap();
        let tf = world.get::<Transform3D>(truck).unwrap();
        assert!(tf.translation.is_finite(), "position must never become NaN");
        if state.airborne {
            saw_airborne = true;
        } else if saw_airborne {
            landed = true;
            peak_impulse = peak_impulse.max(state.last_landing_impulse);
            max_y_after_land = max_y_after_land.max(tf.translation.y);
        }
    }
    assert!(saw_airborne && landed, "truck must fall and touch down cleanly");
    assert!(peak_impulse > 2.0, "touchdown should populate landing impulse for camera dip, got {peak_impulse}");
    assert!(max_y_after_land < 2.2, "asymmetric bump/rebound damping must prevent runaway pogo bounce: {max_y_after_land}");
}

#[test]
fn chassis_bumper_probe_prevents_clipping_through_wall() {
    let (mut world, truck) = setup_flat_world();
    {
        let mut pw = world.resource_mut::<PhysicsWorld>();
        // Vertical concrete wall right across z = -10.0.
        pw.colliders.insert(
            ColliderBuilder::cuboid(12.0, 3.0, 0.5)
                .translation(Vector3::new(0.0, 1.5, -10.0))
                .build(),
        );
        let pw = &mut *pw;
        pw.query_pipeline.update(&pw.rigid_bodies, &pw.colliders);
    }
    let mut sched = Schedule::default();
    sched.add_systems(sys_step_vehicles);

    for _ in 0..150 {
        world.get_mut::<VehicleInput>(truck).unwrap().throttle = 1.0;
        sched.run(&mut world);
    }
    let tf = world.get::<Transform3D>(truck).unwrap();
    // Front face of wall is at z = -9.5; chassis center should stay well on the +Z side.
    assert!(
        tf.translation.z > -9.2,
        "truck bumper should bounce off wall instead of clipping through (z = {})",
        tf.translation.z
    );
}

#[test]
fn multi_ray_tire_fan_climbs_low_step_smoothly() {
    let (mut world, truck) = setup_flat_world();
    {
        let mut pw = world.resource_mut::<PhysicsWorld>();
        // Small 0.18 m curb/rock slab at z = -8..-12.
        pw.colliders.insert(
            ColliderBuilder::cuboid(6.0, 0.09, 2.0)
                .translation(Vector3::new(0.0, 0.09, -10.0))
                .build(),
        );
        let pw = &mut *pw;
        pw.query_pipeline.update(&pw.rigid_bodies, &pw.colliders);
    }
    let mut sched = Schedule::default();
    sched.add_systems(sys_step_vehicles);

    for _ in 0..140 {
        world.get_mut::<VehicleInput>(truck).unwrap().throttle = 1.0;
        sched.run(&mut world);
    }
    let tf = world.get::<Transform3D>(truck).unwrap();
    assert!(
        tf.translation.z < -13.0,
        "tire contact fan should smoothly climb and clear 0.18m slab (z = {})",
        tf.translation.z
    );
}

#[test]
fn vehicle_resets_upright_from_upside_down() {
    let (mut world, truck) = setup_flat_world();
    let mut sched = Schedule::default();
    sched.add_systems(sys_step_vehicles);
    world.get_mut::<Transform3D>(truck).unwrap().rotation = Quat::from_rotation_z(std::f32::consts::PI);
    world.get_mut::<VehicleInput>(truck).unwrap().reset = true;
    sched.run(&mut world);
    let tf = world.get::<Transform3D>(truck).unwrap();
    let up = tf.rotation * glam::Vec3::Y;
    assert!(up.y > 0.99, "reset must restore upright orientation, got {up:?}");
}

#[test]
fn offroad_canyon_map_validates_and_builds_heightfield() {
    let map = MapDescriptor::offroad_canyon();
    assert_eq!(map.validate(), Ok(()));
    assert!(map.water_level.is_some());
    assert!(map.checkpoints.len() >= 8);
    assert!(map.campfires.len() >= 2);
    assert!(map.trees.len() >= 250);
    let terrain = map.terrain.as_ref().unwrap();
    let res = terrain.resolution as usize;
    let dmat = DMatrix::from_row_slice(res, res, &terrain.heights);
    let _col = ColliderBuilder::heightfield(dmat, Vector3::new(terrain.size, 1.0, terrain.size)).build();
    let wl = map.water_level.unwrap();
    let ford_y = terrain.sample_height(25.0, 24.0);
    assert!(
        ford_y < wl && ford_y > wl - 1.2,
        "creek ford should sit shallowly submerged ({ford_y} vs water {wl})"
    );
    let lake_y = terrain.sample_height(-6.0, 26.0);
    assert!(lake_y < ford_y - 1.0, "lake center ({lake_y}) should be deeper than ford ({ford_y})");
}
