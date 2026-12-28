mod characteristics;
mod hud;
mod map_loader;
mod mesh_asset;
mod optimization;
mod render_quality;
mod runtime_controls;
mod shaders;
mod vehicle_visual;
use bevy::core::TaskPoolPlugin;
use bevy::core_pipeline::tonemapping::{DebandDither, Tonemapping};
use bevy::ecs::schedule::ScheduleLabel;
use bevy::input::mouse::{MouseMotion, MouseWheel};
use bevy::prelude::*;
use bevy::render::camera::{CameraOutputMode, Exposure};
use bevy::render::RenderPlugin;
use bevy::ui::IsDefaultUiCamera;
use bevy::window::{CursorGrabMode, PresentMode, PrimaryWindow};
use std::time::Instant;

use characteristics::RenderClass;
use optimization::{OptimizationConfig, OptimizationPlugin};
use render_quality::{
    cascade_shadow_config, configure_main_camera, configure_viewmodel_camera, QualityPreset,
    RenderQualityPlugin, SunLight,
};
use fps_engine_core::{
    InputState, KccCharacter, PlayerCamera, PlayerIndex, PreviousTransform, LocalPlayer,
    Transform3D, Velocity, WeaponInventory, Health,
    combat::{BulletPool, BulletState, BULLET_POOL_SIZE, BULLET_HOLDING_ZONE, CombatTarget, LagCompensatedHitbox},
    movement::{ACTION_ADS, ACTION_RELOAD, ACTION_SWITCH_NEXT, ACTION_SWITCH_PREV, ACTION_FIRE, ACTION_JUMP, ACTION_SPRINT, ACTION_CROUCH},
    serialization::{
        SnapshotArena,
        sys_capture_snapshot_to_slot, sys_restore_snapshot_from_handle,
        SerializationQueryCache,
    },
    vehicle::{
        sys_step_vehicles, CourseCheckpoint, LocalVehicle, MudZone, SurfaceZone, VehicleConfig,
        VehicleCourse, VehicleInput, VehicleState, WheelSurface,
    },
    EntityToPhysicsMap, TimeSync, PhysicsWorld
};
use ggrs::{SessionBuilder, SyncTestSession, GgrsRequest};
use fps_engine_core::rapier3d::prelude::*;

const FPS: usize = 60;
const MOUSE_SENSITIVITY: f32 = 0.12;
const PITCH_LIMIT: f32 = 1.553;
/// Caps per-frame mouse look so cursor-grab/OS focus warps cannot snap the
/// camera around on startup. A normal fast flick stays well under this.
const MAX_LOOK_DELTA_PER_FRAME: f32 = 250.0;

/// Hard ceiling on catch-up ticks per rendered frame. Without this, a tick
/// that costs more than 16.7 ms makes the accumulator grow faster than it can
/// drain, and the game spirals down to a handful of FPS instead of merely
/// slowing down. Excess time is dropped (and reported), never simulated in an
/// unbounded loop.
const MAX_SIM_TICKS_PER_FRAME: u32 = 4;

/// Startup warm-up window for the fixed-timestep pump: the first rendered
/// frames include window/GPU/asset warm-up stalls. Oversized frame deltas
/// inside this window are clamped to the normal catch-up ceiling instead of
/// piling up simulation backlog or logging a misleading "CPU cannot keep up".
const SIM_WARMUP_FRAMES: u32 = 240;
const SIM_WARMUP_SECONDS: f32 = 3.0;

fn normalize_angle(mut angle: f32) -> f32 {
    while angle > std::f32::consts::PI {
        angle -= std::f32::consts::TAU;
    }
    while angle < -std::f32::consts::PI {
        angle += std::f32::consts::TAU;
    }
    angle
}

/// Operating mode of the application.
#[derive(Resource, Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngineMode {
    /// Active gameplay simulation (Offroad 4x4 Driving or FPS).
    GameMode,
    /// Free-flying 3D dev camera for inspecting the scene. Hold RMB + WASD/QE to fly.
    DevMode,
}

/// True when launching the default Offroad 4x4 Driving experience; false when
/// `FPS_MODE=fps` (or `FPS_MAP=arena` / `pine_hollow`) selects the preserved FPS mode.
#[derive(Resource, Debug, Clone, Copy, PartialEq, Eq)]
pub struct DrivingMode(pub bool);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum VehicleCameraMode {
    #[default]
    Chase,
    Hood,
    Orbit,
}

#[derive(Resource, Debug)]
struct VehicleCameraState {
    mode: VehicleCameraMode,
    orbit_yaw: f32,
    orbit_pitch: f32,
    smooth_pos: Vec3,
    smooth_look: Vec3,
    smooth_accel: Vec3,
    smooth_heading: Vec3,
    smooth_roll: f32,
    smooth_pitch_nod: f32,
    landing_dip: f32,
    landing_vel: f32,
    rumble_phase: f32,
    initialized: bool,
}

impl Default for VehicleCameraState {
    fn default() -> Self {
        Self {
            mode: VehicleCameraMode::Chase,
            orbit_yaw: 0.0,
            orbit_pitch: 0.24,
            smooth_pos: Vec3::ZERO,
            smooth_look: Vec3::ZERO,
            smooth_accel: Vec3::ZERO,
            smooth_heading: Vec3::NEG_Z,
            smooth_roll: 0.0,
            smooth_pitch_nod: 0.0,
            landing_dip: 0.0,
            landing_vel: 0.0,
            rumble_phase: 0.0,
            initialized: false,
        }
    }
}

#[derive(Debug, Clone, Eq, PartialEq, Hash, ScheduleLabel)]
pub struct VehiclePhysicsSchedule;

/// Wall-clock simulation health, shown in the window title. Updated by the
/// fixed-timestep pump, read only by rendering/diagnostics.
#[derive(Resource, Default)]
pub(crate) struct SimStats {
    pub avg_tick_ms: f32,
    pub last_warn: Option<Instant>,
    /// First `sys_pump_ggrs` call primes the startup clock.
    pub clock_primed: bool,
    /// Wall-clock start of the startup warm-up window (diagnostics only).
    pub warmup_started: Option<Instant>,
    /// Rendered frames elapsed since the clock was primed.
    pub warmup_frames: u32,
}

/// Component attached to the viewport camera for decoupled free-flight dev navigation.
#[derive(Component, Debug, Clone)]
pub struct DevFreeCamera {
    pub yaw: f32,
    pub pitch: f32,
    pub speed: f32,
}

impl Default for DevFreeCamera {
    fn default() -> Self {
        Self {
            yaw: 0.0,
            pitch: 0.0,
            speed: 12.0,
        }
    }
}

/// Marker component for the primary camera entity.
#[derive(Component)]
pub struct MainCamera;

/// Marker component for the first-person weapon viewmodel root.
#[derive(Component)]
pub struct FirstPersonViewModel;

/// Marker for slot-0 carbine sub-rig under [`FirstPersonViewModel`].
#[derive(Component)]
struct CarbineRig;

/// Marker for slot-1 sidearm sub-rig under [`FirstPersonViewModel`].
#[derive(Component)]
struct SidearmRig;

/// Marker for shared-handle emissive bullet tracer visuals on pooled `BulletState` entities.
#[derive(Component)]
struct BulletTracerVisual;

/// Marker for the overlay camera that renders only the first-person viewmodel
/// (render layer 1) on top of the world, with its own near plane, so the weapon
/// can never clip into walls.
#[derive(Component)]
pub struct ViewmodelCamera;

/// Resource tracking first-person head-bob, weapon sway, recoil, ADS, reload, swap, slide, and crouch transitions.
#[derive(Resource, Debug)]
pub struct FpsAnimationState {
    pub bob_timer: f32,
    pub eye_height: f32,
    pub sway_x: f32,
    pub sway_y: f32,
    pub recoil: f32,
    pub landing_dip: f32,
    pub ads_blend: f32,
    pub reload_blend: f32,
    pub swap_dip: f32,
    pub slide_roll: f32,
    pub was_grounded_last_frame: bool,
}

impl Default for FpsAnimationState {
    fn default() -> Self {
        Self {
            bob_timer: 0.0,
            eye_height: 0.70,
            sway_x: 0.0,
            sway_y: 0.0,
            recoil: 0.0,
            landing_dip: 0.0,
            ads_blend: 0.0,
            reload_blend: 0.0,
            swap_dip: 0.0,
            slide_roll: 0.0,
            was_grounded_last_frame: true,
        }
    }
}

#[derive(Debug, Clone, Eq, PartialEq, Hash, ScheduleLabel)]
pub struct CorePhysicsSchedule;

use fps_engine_core::network::{FpsGgrsConfig, PackedInput};

#[derive(Resource)]
pub struct SessionResource(pub SyncTestSession<FpsGgrsConfig>);

/// Resolves the directory Bevy loads assets from.
///
/// Precedence: `FPS_ASSET_ROOT` env override → workspace `assets/` next to the
/// game crate (dev layout used by the asset pipeline) → `assets/` next to the
/// executable (shipped layout) → `"assets"` (Bevy default).
fn resolve_asset_root() -> String {
    if let Ok(root) = std::env::var("FPS_ASSET_ROOT") {
        return root;
    }
    let workspace_assets = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .map(|workspace| workspace.join("assets"));
    if let Some(path) = workspace_assets.filter(|path| path.is_dir()) {
        return path.display().to_string();
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(path) = exe.parent().map(|dir| dir.join("assets")) {
            if path.is_dir() {
                return path.display().to_string();
            }
        }
    }
    "assets".to_string()
}

pub fn run_client(editor_launch: bool) {
    let quality = QualityPreset::from_env();
    let opt = OptimizationConfig::load();
    let asset_root = resolve_asset_root();
    let fps_mode_requested = std::env::var("FPS_MODE")
        .map(|v| v.eq_ignore_ascii_case("fps"))
        .unwrap_or(false)
        || std::env::var("FPS_MAP")
            .map(|v| {
                let lower = v.to_ascii_lowercase();
                lower == "arena" || lower.contains("pine_hollow") || lower == "home"
            })
            .unwrap_or(false);
    let driving_mode = !fps_mode_requested;
    let title = match (driving_mode, editor_launch) {
        (true, true) => "Redwood Creek Offroad — Editor",
        (true, false) => "Redwood Creek Offroad 4x4",
        (false, true) => "Pine Hollow Editor",
        (false, false) => "Pine Hollow",
    };

    // Presentation mode: vsync on by default to avoid tearing; `FPS_VSYNC=0`
    // disables it for benchmarking real frame throughput (and for players who
    // prefer the lowest possible input latency).
    let present_mode = match std::env::var("FPS_VSYNC") {
        Ok(value)
            if value == "0"
                || value.eq_ignore_ascii_case("off")
                || value.eq_ignore_ascii_case("false") =>
        {
            PresentMode::AutoNoVsync
        }
        _ => PresentMode::AutoVsync,
    };

    let available_cores = bevy::tasks::available_parallelism();
    let planned_pools = opt.pool_plan(available_cores);
    let task_pool_options = opt.task_pool_options(available_cores);

    let mut app = App::new();
    app.insert_resource(opt.clone());
    let default_plugins = DefaultPlugins
        .set(WindowPlugin {
            primary_window: Some(Window {
                title: title.to_string(),
                present_mode,
                ..default()
            }),
            ..default()
        })
        .set(AssetPlugin {
            file_path: asset_root,
            ..default()
        })
        // Replace the default task pools in place so pool counts honor
        // FPS_THREADS / FPS_*_THREADS without changing plugin order.
        .set(TaskPoolPlugin { task_pool_options })
        // FPS_ASYNC_SHADERS=0 -> synchronous pipeline compilation (blocks the
        // first frames instead of compiling on the async compute pool).
        .set(RenderPlugin {
            synchronous_pipeline_compilation: !opt.async_shaders,
            ..default()
        });
    app.add_plugins(default_plugins);

    // One-line thread topology so logs prove whether the multicore path is live.
    println!(
        "[CORE] CPU parallelism: {} logical cores | planned pools compute={} async={} io={} | actual worker pools compute={} async={} io={} | multithreaded ECS, pipelined rendering, {} pipeline compilation.",
        available_cores,
        planned_pools.compute,
        planned_pools.async_compute,
        planned_pools.io,
        bevy::tasks::ComputeTaskPool::get().thread_num(),
        bevy::tasks::AsyncComputeTaskPool::get().thread_num(),
        bevy::tasks::IoTaskPool::get().thread_num(),
        if opt.async_shaders { "async" } else { "sync" },
    );
    opt.log_controls();
    app.add_plugins(OptimizationPlugin);
    app.add_plugins(RenderQualityPlugin::new(quality, title));
    app.add_plugins(shaders::EngineShadersPlugin);
    app.add_plugins(vehicle_visual::VehicleVisualPlugin);
    app.add_plugins(mesh_asset::MeshAssetPlugin);
    app.add_plugins(runtime_controls::RuntimeControlsPlugin);
    app.add_plugins(hud::HudPlugin { editor_launch });

    app.insert_resource(DrivingMode(driving_mode));
    app.insert_resource(VehicleCameraState::default());
    app.insert_resource(if editor_launch {
        EngineMode::DevMode
    } else {
        EngineMode::GameMode
    });
    app.insert_resource(FpsAnimationState::default());

    setup_engine_core(&mut app);
    setup_ggrs(&mut app);

    app.add_systems(
        Startup,
        (
            setup_scene,
            runtime_controls::init_runtime_controls,
            init_rollback_runtime,
            init_bullet_tracers,
            vehicle_visual::init_trail_particles,
            sys_grab_cursor,
        )
            .chain(),
    )
       .add_systems(Update, (
           sys_mode_toggle,
           sys_dev_camera_controller,
           sys_mouse_look,
           sys_gather_input,
           sys_gather_vehicle_input,
           sys_pump_ggrs,
           sys_pump_vehicle_fixed,
           sys_sync_transforms,
           sys_sync_bullet_tracers,
           sys_sync_game_camera,
           sys_sync_vehicle_camera,
           shaders::sys_update_planar_reflection,
           sys_animate_viewmodel,
           sys_sync_viewmodel_camera,
           sys_viewmodel_visibility,
           sys_follow_sky,
       ).chain())
       .run();
}

fn setup_engine_core(app: &mut App) {
    let physics_world = PhysicsWorld::new(fps_engine_core::glam::Vec3::new(0.0, -9.81, 0.0));
    let entity_map = EntityToPhysicsMap::default();

    app.world.insert_resource(physics_world);
    app.world.insert_resource(entity_map);
    app.world.insert_resource(TimeSync::new(60));
    app.world.insert_resource(SimStats::default());
    app.world.insert_resource(BulletPool::default());
    app.world.insert_resource(SnapshotArena::default());
    app.world.insert_resource(fps_engine_core::combat::GlobalHitValidationQueue::default());
    app.world.insert_resource(fps_engine_core::combat::CombatScore::default());

    let mut core_schedule = Schedule::new(CorePhysicsSchedule);
    core_schedule.add_systems((
        sys_local_input_apply,
        sys_capture_previous_transforms,
        sys_sync_physics_bodies,
        fps_engine_core::movement::sys_apply_movement,
        fps_engine_core::combat::sys_update_combat_targets,
        fps_engine_core::combat::sys_fire_weapons,
        fps_engine_core::combat::sys_update_bullets,
    ).chain());

    app.add_schedule(core_schedule);

    let mut vehicle_schedule = Schedule::new(VehiclePhysicsSchedule);
    vehicle_schedule.add_systems((sys_capture_previous_transforms, sys_step_vehicles).chain());
    app.add_schedule(vehicle_schedule);
}

fn sys_local_input_apply() {}

fn init_rollback_runtime(world: &mut World) {
    let mut bullet_entities = Vec::with_capacity(BULLET_POOL_SIZE);
    for _ in 0..BULLET_POOL_SIZE {
        let entity = world.spawn((
            BulletState::default(),
            Transform3D {
                translation: BULLET_HOLDING_ZONE,
                rotation: fps_engine_core::glam::Quat::IDENTITY,
            },
        )).id();
        bullet_entities.push(entity);
    }

    {
        let mut pool = world.resource_mut::<BulletPool>();
        pool.entities = bullet_entities;
    }

    {
        let mut arena = world.resource_mut::<SnapshotArena>();
        arena.ensure_all_capacities(128, 256);
    }

    let ser_cache = SerializationQueryCache::new(world);
    world.insert_resource(ser_cache);

    println!("Rollback runtime initialized: {} bullet entities, zero-alloc snapshot ring ready.", BULLET_POOL_SIZE);
}

/// Attaches one shared tracer mesh + emissive material handle across the
/// pre-allocated bullet pool so active shots render visible streaks without
/// runtime allocations or per-shot draw-state divergence.
fn init_bullet_tracers(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    pool: Res<BulletPool>,
) {
    let tracer_mesh = meshes.add(bevy::prelude::Cuboid::new(0.03, 0.03, 0.72));
    let tracer_mat = materials.add(RenderClass::Emissive.material(StandardMaterial {
        base_color: Color::rgb(1.0, 0.76, 0.25),
        emissive: Color::rgb(2.6, 1.65, 0.45),
        ..default()
    }));
    for &entity in &pool.entities {
        let mut entity_cmds = commands.entity(entity);
        entity_cmds.insert((
            PbrBundle {
                mesh: tracer_mesh.clone(),
                material: tracer_mat.clone(),
                visibility: Visibility::Hidden,
                ..default()
            },
            BulletTracerVisual,
        ));
        RenderClass::Emissive.apply_visual(&mut entity_cmds);
    }
}

fn sys_sync_bullet_tracers(
    mut tracers: Query<
        (&BulletState, &Transform3D, &mut Transform, &mut Visibility),
        With<BulletTracerVisual>,
    >,
) {
    for (state, tf, mut bevy_tf, mut visibility) in &mut tracers {
        if !state.active {
            if *visibility != Visibility::Hidden {
                *visibility = Visibility::Hidden;
            }
            continue;
        }
        if *visibility != Visibility::Visible {
            *visibility = Visibility::Visible;
        }
        bevy_tf.translation = Vec3::new(tf.translation.x, tf.translation.y, tf.translation.z);
        let dir = Vec3::new(state.velocity.x, state.velocity.y, state.velocity.z);
        if dir.length_squared() > 1e-4 {
            bevy_tf.rotation = Quat::from_rotation_arc(Vec3::NEG_Z, dir.normalize());
        }
    }
}

fn sys_capture_previous_transforms(
    mut query: Query<(&Transform3D, &mut PreviousTransform)>
) {
    for (current, mut prev) in query.iter_mut() {
        prev.translation = current.translation;
        prev.rotation = current.rotation;
    }
}

/// Updates rigid-body targets from simulation transforms. Compares each
/// `Transform3D` against the Rapier body's *current* position (not a cached
/// value) so that rollback restoration of `Transform3D` is correctly
/// propagated to the physics world. The `applied_transforms` cache from the
/// previous implementation was a `Local` that survived rollbacks, leaving
/// Rapier bodies at post-rollback-forward positions while `Transform3D` was
/// restored to an older value — causing stale shape casts and GGRS checksum
/// mismatches.
fn sys_sync_physics_bodies(
    mut pw_res: ResMut<PhysicsWorld>,
    mapping: Res<EntityToPhysicsMap>,
    query: Query<(Entity, &Transform3D), Without<BulletState>>,
    mut pipeline_initialized: Local<bool>,
    mut last_collider_count: Local<usize>,
) {
    let pw = &mut *pw_res;
    let mut any_body_moved = !*pipeline_initialized;

    for (entity, tf) in query.iter() {
        if let Some(&rb_handle) = mapping.entity_to_body.get(&entity) {
            if let Some(rb) = pw.rigid_bodies.get_mut(rb_handle) {
                let current_pos = rb.position();
                let current_trans = current_pos.translation.vector;
                let current_rot = current_pos.rotation;
                let changed = (current_trans.x - tf.translation.x).abs() > 1e-5
                    || (current_trans.y - tf.translation.y).abs() > 1e-5
                    || (current_trans.z - tf.translation.z).abs() > 1e-5
                    || (current_rot.coords.w - tf.rotation.w).abs() > 1e-5
                    || (current_rot.coords.x - tf.rotation.x).abs() > 1e-5
                    || (current_rot.coords.y - tf.rotation.y).abs() > 1e-5
                    || (current_rot.coords.z - tf.rotation.z).abs() > 1e-5;
                if changed {
                    let pos = fps_engine_core::rapier3d::na::Isometry3::from_parts(
                        fps_engine_core::rapier3d::na::Translation3::new(
                            tf.translation.x,
                            tf.translation.y,
                            tf.translation.z,
                        ),
                        fps_engine_core::rapier3d::na::UnitQuaternion::from_quaternion(
                            fps_engine_core::rapier3d::na::Quaternion::new(
                                tf.rotation.w,
                                tf.rotation.x,
                                tf.rotation.y,
                                tf.rotation.z,
                            ),
                        ),
                    );
                    rb.set_position(pos, true);
                    any_body_moved = true;
                }
            }
        }
    }

    // The level is entirely static and the player is a kinematic character
    // controller (not a rigid body), so the query pipeline only needs a refresh
    // when a body actually moved or a collider was inserted (the async
    // `.fpsmesh` prop adds its collision proxy after startup).
    let collider_count = pw.colliders.len();
    let colliders_changed = collider_count != *last_collider_count;
    if any_body_moved || colliders_changed {
        pw.rigid_bodies
            .propagate_modified_body_positions_to_colliders(&mut pw.colliders);
        pw.query_pipeline.update(&pw.rigid_bodies, &pw.colliders);
        *pipeline_initialized = true;
        *last_collider_count = collider_count;
    }
}

fn setup_ggrs(app: &mut App) {
    let session_builder = match SessionBuilder::<FpsGgrsConfig>::new()
        .with_num_players(1)
        .with_fps(FPS)
    {
        Ok(builder) => builder,
        Err(err) => {
            log::error!("Failed to configure GGRS session builder: {:?}", err);
            return;
        }
    };

    let session_builder = match session_builder.add_player(ggrs::PlayerType::Local, 0) {
        Ok(builder) => builder,
        Err(err) => {
            log::error!("Failed to add local GGRS player: {:?}", err);
            return;
        }
    };

    match session_builder.start_synctest_session() {
        Ok(session) => {
            app.insert_resource(SessionResource(session));
        }
        Err(err) => {
            log::error!("Failed to start GGRS synctest session: {:?}", err);
        }
    }
}

fn parse_render_class(raw: &str) -> RenderClass {
    match raw.trim().to_ascii_lowercase().as_str() {
        "terrain" => RenderClass::Terrain,
        "structure" => RenderClass::Structure,
        "foliage" => RenderClass::Foliage,
        "foliagefar" | "foliage_far" => RenderClass::FoliageFar,
        "emissive" => RenderClass::Emissive,
        "viewmodel" => RenderClass::Viewmodel,
        "sky" => RenderClass::Sky,
        "character" => RenderClass::Character,
        _ => RenderClass::Prop,
    }
}

#[allow(clippy::too_many_arguments)]
fn setup_scene(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut terrain_materials: ResMut<Assets<shaders::TerrainDetailMaterial>>,
    mut foliage_materials: ResMut<Assets<shaders::FoliageSssMaterial>>,
    mut paint_materials: ResMut<Assets<shaders::VehiclePaintMaterial>>,
    mut water_materials: ResMut<Assets<shaders::WaterMaterial>>,
    mut shaft_materials: ResMut<Assets<shaders::LightShaftMaterial>>,
    mut images: ResMut<Assets<Image>>,
    mut physics_world: ResMut<PhysicsWorld>,
    mut entity_map: ResMut<EntityToPhysicsMap>,
    quality: Res<QualityPreset>,
    asset_server: Res<AssetServer>,
    engine_mode: Res<EngineMode>,
    driving_mode: Res<DrivingMode>,
    opt: Res<OptimizationConfig>,
) {
    let is_driving = driving_mode.0;
    let scene_map = match std::env::var("FPS_MAP") {
        Ok(value) if value.eq_ignore_ascii_case("arena") => {
            fps_engine_core::map::MapDescriptor::default_arena()
        }
        Ok(value) if value.eq_ignore_ascii_case("home") => {
            fps_engine_core::map::MapDescriptor::forest_home()
        }
        Ok(path) => match fps_engine_core::map::MapDescriptor::load_json(std::path::Path::new(&path)) {
            Ok(map) => {
                println!(
                    "[MAP] Loaded and validated JSON map from '{path}': {} ({} props, {} targets)",
                    map.name,
                    map.placed_props.len(),
                    map.combat_targets.len()
                );
                map
            }
            Err(err) => {
                println!("[MAP] Failed to load JSON map from '{path}': {err}; falling back to default map.");
                if is_driving {
                    fps_engine_core::map::MapDescriptor::offroad_canyon()
                } else {
                    fps_engine_core::map::MapDescriptor::forest_home()
                }
            }
        },
        _ if is_driving => fps_engine_core::map::MapDescriptor::offroad_canyon(),
        _ => fps_engine_core::map::MapDescriptor::forest_home(),
    };
    let preset = *quality;

    // 1. Spawn the data-driven scene: terrain (custom WGSL FBM/caustics/wetness),
    //    structures, forest (backlit SSS), colliders.
    map_loader::spawn_map_into_world(
        &mut commands,
        &mut meshes,
        &mut materials,
        &mut terrain_materials,
        &mut foliage_materials,
        &mut physics_world,
        &asset_server,
        &scene_map,
    );

    // 1a. Refresh Rapier query pipeline immediately so initial vehicle wheel raycasts
    //     or FPS spawns see static terrain/bridge colliders on tick 0.
    {
        let pw = &mut *physics_world;
        pw.rigid_bodies
            .propagate_modified_body_positions_to_colliders(&mut pw.colliders);
        pw.query_pipeline.update(&pw.rigid_bodies, &pw.colliders);
    }

    // 1b. Spawn data-driven `.fpsmesh` props from `scene_map.placed_props`.
    //     Handles are deduplicated by asset path so identical props share GPU
    //     resources through `MeshAssetCache`. `FPS_DEMO_CRATES=0` skips crates;
    //     `FPS_DEMO_CRATES>1` keeps non-crate props and replaces crates with a
    //     benchmark grid to exercise shared-handle batching.
    let mut prop_handles: std::collections::HashMap<String, Handle<mesh_asset::FpsMeshAsset>> =
        std::collections::HashMap::new();
    let crate_count = opt.demo_crates;
    for placed in &scene_map.placed_props {
        let is_demo_crate = placed.asset_path.contains("demo_crate");
        if is_demo_crate && crate_count != 1 {
            continue;
        }
        let handle = prop_handles
            .entry(placed.asset_path.clone())
            .or_insert_with(|| asset_server.load(placed.asset_path.clone()))
            .clone();
        let rot = Quat::from_euler(
            EulerRot::YXZ,
            placed.rotation_euler_deg[1].to_radians(),
            placed.rotation_euler_deg[0].to_radians(),
            placed.rotation_euler_deg[2].to_radians(),
        );
        let transform = Transform {
            translation: Vec3::from_array(placed.position),
            rotation: rot,
            scale: Vec3::from_array(placed.scale),
        };
        let mut pending = mesh_asset::PendingMeshProp::new(handle, transform)
            .with_class(parse_render_class(&placed.render_class));
        pending.collide = placed.collide;
        commands.spawn((pending, Name::new(placed.name.clone())));
    }
    if crate_count > 1 {
        let crate_handle = prop_handles
            .entry("models/demo_crate.fpsmesh".to_string())
            .or_insert_with(|| asset_server.load("models/demo_crate.fpsmesh"))
            .clone();
        let crate_terrain = scene_map.terrain.as_ref();
        for index in 0..crate_count {
            let column = (index % 8) as f32;
            let row = (index / 8) as f32;
            let x = 5.2 + column * 1.25;
            let z = -20.0 - row * 1.25;
            let y = crate_terrain
                .map(|terrain| terrain.sample_height(x, z))
                .unwrap_or(0.0);
            let rotation = Quat::from_rotation_y(0.35 + index as f32 * 0.31);
            commands.spawn(
                mesh_asset::PendingMeshProp::new(
                    crate_handle.clone(),
                    Transform::from_translation(Vec3::new(x, y, z)).with_rotation(rotation),
                )
                .with_class(RenderClass::Prop),
            );
        }
    }
    if crate_count != 1 {
        println!("[OPT] Demo crate instances: {} (FPS_DEMO_CRATES).", crate_count);
    }

    // 2. Setup Directional Sun with soft cascaded shadow maps + volumetric shafts + water.
    let sun_rotation = Quat::from_rotation_x(if is_driving { 0.48_f32 } else { std::f32::consts::FRAC_PI_4 })
        * Quat::from_rotation_y(std::f32::consts::PI + std::f32::consts::FRAC_PI_6);
    let sun_direction = -(sun_rotation * Vec3::NEG_Z);
    let shadows_enabled = optimization::render_tuning().shadows_enabled;

    commands.spawn((
        DirectionalLightBundle {
            directional_light: DirectionalLight {
                illuminance: scene_map.ambient_brightness,
                shadows_enabled,
                color: Color::rgb(
                    scene_map.ambient_color[0],
                    scene_map.ambient_color[1],
                    scene_map.ambient_color[2],
                ),
                ..default()
            },
            transform: Transform::from_rotation(sun_rotation),
            cascade_shadow_config: cascade_shadow_config(preset),
            ..default()
        },
        SunLight,
    ));

    if let Some(water_level) = scene_map.water_level {
        let size = scene_map.terrain.as_ref().map(|t| t.size).unwrap_or(320.0);
        shaders::spawn_planar_water_system(
            &mut commands,
            &mut meshes,
            &mut images,
            &mut water_materials,
            water_level,
            size,
        );
        shaders::spawn_light_shafts(&mut commands, &mut meshes, &mut shaft_materials, sun_direction);
        println!(
            "[RENDER] Planar reflection lake/river enabled at y={:.2} m (640x360 HDR mirror) + soft sun shafts.",
            water_level
        );
    }
    if !scene_map.campfires.is_empty() {
        vehicle_visual::spawn_campfires(&mut commands, &mut meshes, &mut materials, &scene_map.campfires);
    }
    if !scene_map.checkpoints.is_empty() {
        vehicle_visual::spawn_checkpoint_gates(&mut commands, &mut meshes, &mut materials, &scene_map.checkpoints);
    }

    // 3. Player or 4x4 Vehicle Spawn
    let fallback_pos = if is_driving {
        Vec3::new(0.0, 4.0, -68.0)
    } else {
        Vec3::new(0.0, 1.0, -32.0)
    };
    let (spawn_pos, spawn_yaw) = scene_map
        .player_spawns
        .first()
        .map(|spawn| {
            let pos = Vec3::new(spawn.position[0], spawn.position[1], spawn.position[2]);
            (pos, normalize_angle(spawn.yaw_deg.to_radians() + std::f32::consts::PI))
        })
        .unwrap_or((fallback_pos, std::f32::consts::PI));

    let spawn_pos_a = fps_engine_core::glam::Vec3A::new(spawn_pos.x, spawn_pos.y, spawn_pos.z);

    if is_driving {
        let cfg = VehicleConfig::default();
        let rot_q = fps_engine_core::glam::Quat::from_rotation_y(spawn_yaw);
        let vehicle_entity = commands
            .spawn((
                SpatialBundle {
                    transform: Transform::from_translation(spawn_pos)
                        .with_rotation(Quat::from_rotation_y(spawn_yaw)),
                    visibility: Visibility::Visible,
                    ..default()
                },
                Transform3D {
                    translation: spawn_pos_a,
                    rotation: rot_q,
                },
                PreviousTransform {
                    translation: spawn_pos_a,
                    rotation: rot_q,
                },
                Velocity::default(),
                VehicleInput::default(),
                cfg.clone(),
                VehicleState::at_spawn(spawn_pos_a, spawn_yaw),
                LocalVehicle,
                Name::new("OffroadTruck4x4"),
            ))
            .id();
        vehicle_visual::spawn_vehicle_visual(
            &mut commands,
            &mut meshes,
            &mut materials,
            &mut paint_materials,
            vehicle_entity,
            &cfg,
        );
        let mut wood_zones = Vec::new();
        // Register timber gorge bridge deck & ramps so wheels detect wood grip & sound/spray.
        for b in &scene_map.static_boxes {
            let name_lc = b.name.to_ascii_lowercase();
            if name_lc.contains("bridge deck") || name_lc.contains("pit pad") {
                wood_zones.push(SurfaceZone {
                    min: fps_engine_core::glam::Vec3A::new(
                        b.center[0] - b.half_extents[0] - 0.3,
                        b.center[1] - b.half_extents[1] - 0.2,
                        b.center[2] - b.half_extents[2] - 0.3,
                    ),
                    max: fps_engine_core::glam::Vec3A::new(
                        b.center[0] + b.half_extents[0] + 0.3,
                        b.center[1] + b.half_extents[1] + 0.65,
                        b.center[2] + b.half_extents[2] + 0.3,
                    ),
                    surface: WheelSurface::Wood,
                });
            }
        }
        for r in &scene_map.ramps {
            if r.name.to_ascii_lowercase().contains("bridge ramp") {
                let hx = r.size[0] * 0.5 + 0.4;
                let hy = r.size[1] * 0.5 + 0.8;
                let hz = r.size[2] * 0.5 + 0.4;
                wood_zones.push(SurfaceZone {
                    min: fps_engine_core::glam::Vec3A::new(
                        r.center[0] - hx,
                        r.center[1] - hy,
                        r.center[2] - hz,
                    ),
                    max: fps_engine_core::glam::Vec3A::new(
                        r.center[0] + hx,
                        r.center[1] + hy,
                        r.center[2] + hz,
                    ),
                    surface: WheelSurface::Wood,
                });
            }
        }
        let trail_points = scene_map
            .trail_waypoints
            .iter()
            .map(|p| fps_engine_core::glam::Vec2::new(p[0], p[2]))
            .collect();
        let course = VehicleCourse {
            water_level: scene_map.water_level,
            mud_zones: scene_map
                .mud_zones
                .iter()
                .map(|z| MudZone {
                    center: fps_engine_core::glam::Vec2::new(z[0], z[1]),
                    radius: z[2],
                })
                .collect(),
            wood_zones,
            trail_points,
            checkpoints: scene_map
                .checkpoints
                .iter()
                .map(|cp| CourseCheckpoint {
                    position: fps_engine_core::glam::Vec3A::from_array(cp.position),
                    radius: cp.radius,
                    yaw_rad: cp.yaw_deg.to_radians(),
                })
                .collect(),
            world_half_extent: scene_map
                .terrain
                .as_ref()
                .map(|t| t.half_size() - 8.0)
                .unwrap_or(150.0),
        };
        commands.insert_resource(course);
    } else {
        let mut player_commands = commands.spawn((
            PbrBundle {
                mesh: meshes.add(Capsule3d::new(0.4, 0.8)),
                material: materials.add(StandardMaterial {
                    base_color: Color::rgb(0.85, 0.25, 0.2),
                    perceptual_roughness: 0.3,
                    ..default()
                }),
                transform: Transform::from_translation(spawn_pos),
                ..default()
            },
            Transform3D {
                translation: spawn_pos_a,
                rotation: fps_engine_core::glam::Quat::IDENTITY,
            },
            Velocity::default(),
            InputState::default(),
            PreviousTransform {
                translation: spawn_pos_a,
                rotation: fps_engine_core::glam::Quat::IDENTITY,
            },
            WeaponInventory::default(),
            Health::default(),
            PlayerCamera {
                yaw: spawn_yaw,
                ..default()
            },
            PlayerIndex(0),
            LocalPlayer,
        ));
        RenderClass::Character.apply(&mut player_commands);
        let player_entity = player_commands.id();

        let rb = RigidBodyBuilder::kinematic_position_based()
            .translation(vector![spawn_pos.x, spawn_pos.y, spawn_pos.z])
            .user_data(player_entity.to_bits() as u128)
            .build();
        let col = ColliderBuilder::capsule_y(0.4, 0.4)
            .user_data(player_entity.to_bits() as u128)
            .build();

        let rb_handle = physics_world.rigid_bodies.insert(rb);
        let pw = &mut *physics_world;
        let col_handle = pw.colliders.insert_with_parent(col, rb_handle, &mut pw.rigid_bodies);

        entity_map.insert_body(player_entity, rb_handle);
        entity_map.insert_collider(player_entity, col_handle);

        let mut kcc = KccCharacter::default();
        kcc.col_handle = Some(col_handle);
        commands.entity(player_entity).insert(kcc);
    }

    // 4. Primary Viewport Camera (world layer 0 + water layer 2).
    let editor_launch = *engine_mode == EngineMode::DevMode;
    let (editor_position, editor_target) = if is_driving {
        (Vec3::new(26.0, 22.0, -96.0), Vec3::new(-4.0, 1.5, -18.0))
    } else {
        (Vec3::new(16.0, 11.5, -39.0), Vec3::new(0.0, 1.8, -17.0))
    };
    let editor_view = Transform::from_translation(editor_position).looking_at(editor_target, Vec3::Y);
    let (editor_yaw, editor_pitch, _) = editor_view.rotation.to_euler(EulerRot::YXZ);

    let cam_entity = commands.spawn((
        Camera3dBundle {
            // Order-0 world camera renders HDR into the shared intermediate
            // target. `Skip` leaves that target unwritten to the swapchain so
            // the order-1 overlay camera (which also owns tonemapping and UI)
            // composites world + viewmodel and performs the final blit.
            camera: Camera {
                hdr: true,
                output_mode: CameraOutputMode::Skip,
                ..default()
            },
            transform: if editor_launch {
                editor_view
            } else {
                Transform::from_xyz(spawn_pos.x, spawn_pos.y + 0.7, spawn_pos.z)
                    .with_rotation(Quat::from_rotation_y(spawn_yaw))
            },
            projection: Projection::Perspective(PerspectiveProjection {
                fov: 75.0_f32.to_radians(),
                near: 0.05,
                far: 2500.0,
                ..default()
            }),
            ..default()
        },
        DevFreeCamera {
            yaw: if editor_launch { editor_yaw } else { 0.0 },
            pitch: if editor_launch { editor_pitch } else { 0.0 },
            speed: if editor_launch { 16.0 } else { 12.0 },
        },
        MainCamera,
        // The camera is the parent of the viewmodel hierarchy; it needs
        // visibility components so inherited visibility stays consistent
        // (Bevy warning B0004 otherwise).
        VisibilityBundle::default(),
    )).id();
    configure_main_camera(&mut commands, cam_entity, preset);

    // 5. Procedural First-Person Tactical Viewmodel (Carbine + Sidearm Rigs)
    //    Lives on its own render layer (never casts into world / shadow maps).
    //    Never spawn weapon meshes in offroad driving mode so zero gun geometry
    //    can ever appear on screen while driving.
    if !is_driving {
        let vm_root = commands
            .spawn((
                SpatialBundle {
                    transform: Transform::from_xyz(0.20, -0.18, -0.42),
                    visibility: if editor_launch {
                        Visibility::Hidden
                    } else {
                        Visibility::Visible
                    },
                    ..default()
                },
                FirstPersonViewModel,
                Name::new("FirstPersonViewModel"),
            ))
            .id();

        let mat_polymer = materials.add(RenderClass::Viewmodel.material(StandardMaterial {
            base_color: Color::rgb(0.11, 0.13, 0.15),
            perceptual_roughness: 0.42,
            metallic: 0.25,
            ..default()
        }));
        let mat_gunmetal = materials.add(RenderClass::Viewmodel.material(StandardMaterial {
            base_color: Color::rgb(0.18, 0.20, 0.23),
            perceptual_roughness: 0.28,
            metallic: 0.85,
            ..default()
        }));
        let mat_barrel = materials.add(RenderClass::Viewmodel.material(StandardMaterial {
            base_color: Color::rgb(0.07, 0.08, 0.09),
            perceptual_roughness: 0.22,
            metallic: 0.92,
            ..default()
        }));
        let mat_dot_amber = materials.add(RenderClass::Viewmodel.material(StandardMaterial {
            base_color: Color::rgb(1.0, 0.52, 0.12),
            emissive: Color::rgb(1.6, 0.62, 0.10),
            perceptual_roughness: 0.18,
            ..default()
        }));
        let mat_dot_green = materials.add(RenderClass::Viewmodel.material(StandardMaterial {
            base_color: Color::rgb(0.32, 0.98, 0.48),
            emissive: Color::rgb(0.42, 1.5, 0.58),
            perceptual_roughness: 0.18,
            ..default()
        }));

        fn spawn_vm_part(
            commands: &mut Commands,
            mesh: Handle<Mesh>,
            material: Handle<StandardMaterial>,
            transform: Transform,
        ) -> Entity {
            let mut part = commands.spawn(PbrBundle {
                mesh,
                material,
                transform,
                ..default()
            });
            RenderClass::Viewmodel.apply_visual(&mut part);
            part.id()
        }

        // Slot 0: M4 Tactical Carbine (sight reticle sits at local (0, 0.075, 0.02)).
        // Uses `Visibility::Inherited` so hiding `FirstPersonViewModel` reliably hides it.
        let carbine_root = commands
            .spawn((
                SpatialBundle {
                    visibility: Visibility::Inherited,
                    ..default()
                },
                CarbineRig,
                Name::new("CarbineRig"),
            ))
            .id();
        let carbine_parts = [
            // Upper/lower receiver
            spawn_vm_part(&mut commands, meshes.add(bevy::prelude::Cuboid::new(0.068, 0.088, 0.30)), mat_gunmetal.clone(), Transform::from_xyz(0.0, 0.0, 0.02)),
            // Rail handguard
            spawn_vm_part(&mut commands, meshes.add(bevy::prelude::Cuboid::new(0.056, 0.062, 0.24)), mat_polymer.clone(), Transform::from_xyz(0.0, 0.008, -0.22)),
            // Magazine
            spawn_vm_part(&mut commands, meshes.add(bevy::prelude::Cuboid::new(0.036, 0.13, 0.075)), mat_polymer.clone(), Transform::from_xyz(0.0, -0.095, -0.04).with_rotation(Quat::from_rotation_x(-0.18))),
            // Barrel + muzzle brake
            spawn_vm_part(&mut commands, meshes.add(bevy::prelude::Cylinder::new(0.016, 0.22)), mat_barrel.clone(), Transform::from_xyz(0.0, 0.018, -0.34).with_rotation(Quat::from_rotation_x(std::f32::consts::FRAC_PI_2))),
            spawn_vm_part(&mut commands, meshes.add(bevy::prelude::Cylinder::new(0.022, 0.045)), mat_barrel.clone(), Transform::from_xyz(0.0, 0.018, -0.46).with_rotation(Quat::from_rotation_x(std::f32::consts::FRAC_PI_2))),
            // Holographic optic hood + left/right posts + centered emitter dot
            spawn_vm_part(&mut commands, meshes.add(bevy::prelude::Cuboid::new(0.046, 0.012, 0.072)), mat_gunmetal.clone(), Transform::from_xyz(0.0, 0.050, 0.02)),
            spawn_vm_part(&mut commands, meshes.add(bevy::prelude::Cuboid::new(0.008, 0.042, 0.064)), mat_gunmetal.clone(), Transform::from_xyz(-0.021, 0.075, 0.02)),
            spawn_vm_part(&mut commands, meshes.add(bevy::prelude::Cuboid::new(0.008, 0.042, 0.064)), mat_gunmetal.clone(), Transform::from_xyz(0.021, 0.075, 0.02)),
            spawn_vm_part(&mut commands, meshes.add(bevy::prelude::Cuboid::new(0.048, 0.007, 0.064)), mat_gunmetal.clone(), Transform::from_xyz(0.0, 0.096, 0.02)),
            spawn_vm_part(&mut commands, meshes.add(bevy::prelude::Cuboid::new(0.008, 0.008, 0.008)), mat_dot_amber, Transform::from_xyz(0.0, 0.075, 0.02)),
        ];
        commands.entity(carbine_root).push_children(&carbine_parts);

        // Slot 1: P220 Sidearm (tritium dot sits at local (0, 0.055, -0.11))
        let sidearm_root = commands
            .spawn((
                SpatialBundle {
                    visibility: Visibility::Hidden,
                    ..default()
                },
                SidearmRig,
                Name::new("SidearmRig"),
            ))
            .id();
        let sidearm_parts = [
            // Slide
            spawn_vm_part(&mut commands, meshes.add(bevy::prelude::Cuboid::new(0.038, 0.042, 0.22)), mat_gunmetal, Transform::from_xyz(0.0, 0.028, -0.02)),
            // Frame + dust cover
            spawn_vm_part(&mut commands, meshes.add(bevy::prelude::Cuboid::new(0.034, 0.028, 0.19)), mat_polymer.clone(), Transform::from_xyz(0.0, -0.002, -0.01)),
            // Angled grip
            spawn_vm_part(&mut commands, meshes.add(bevy::prelude::Cuboid::new(0.034, 0.105, 0.048)), mat_polymer, Transform::from_xyz(0.0, -0.058, 0.055).with_rotation(Quat::from_rotation_x(-0.24))),
            // Exposed barrel tip
            spawn_vm_part(&mut commands, meshes.add(bevy::prelude::Cylinder::new(0.009, 0.06)), mat_barrel, Transform::from_xyz(0.0, 0.028, -0.145).with_rotation(Quat::from_rotation_x(std::f32::consts::FRAC_PI_2))),
            // Front tritium dot
            spawn_vm_part(&mut commands, meshes.add(bevy::prelude::Cuboid::new(0.007, 0.007, 0.007)), mat_dot_green, Transform::from_xyz(0.0, 0.055, -0.11)),
        ];
        commands.entity(sidearm_root).push_children(&sidearm_parts);

        commands.entity(vm_root).push_children(&[carbine_root, sidearm_root]);
        commands.entity(cam_entity).push_children(&[vm_root]);
    } else {
        println!("[VIEW] Driving mode active: FPS viewmodel skipped (0 gun meshes spawned).");
    }

    // 6. Viewmodel Overlay Camera
    //    Shares the main target (order 1, no clear) but renders ONLY layer 1
    //    with a 1cm near plane, so the weapon never clips into world geometry.
    let vm_cam_entity = commands.spawn((
        Camera3dBundle {
            camera: Camera {
                order: 1,
                hdr: true,
                clear_color: ClearColorConfig::None,
                ..default()
            },
            // The overlay camera owns the final image pipeline (tonemapping,
            // deband, bloom, exposure, CAS, FXAA) and renders the UI.
            tonemapping: Tonemapping::TonyMcMapface,
            dither: DebandDither::Enabled,
            exposure: Exposure::BLENDER,
            projection: Projection::Perspective(PerspectiveProjection {
                fov: 75.0_f32.to_radians(),
                near: 0.01,
                far: 5.0,
                ..default()
            }),
            ..default()
        },
        ViewmodelCamera,
        IsDefaultUiCamera,
    )).id();
    configure_viewmodel_camera(&mut commands, vm_cam_entity, preset);

    // 7. Gradient sky dome (world-aligned, follows the camera position).
    map_loader::spawn_sky_dome(&mut commands, &mut meshes, &mut materials, sun_direction);

    // 8. Spawn combat targets from the map descriptor using the textured v3
    //    `range_target.fpsmesh` silhouette (origin y = 0, head plate at y = 1.34..1.72
    //    aligned with `LagCompensatedHitbox` `head_fraction_y = 0.72`).
    let target_handle: Handle<mesh_asset::FpsMeshAsset> =
        asset_server.load("models/range_target.fpsmesh");
    for target_desc in &scene_map.combat_targets {
        let pos = Vec3::from_array(target_desc.position);
        let pos_a = fps_engine_core::glam::Vec3A::from_array(target_desc.position);
        let hitbox_center = pos + Vec3::new(0.0, 0.9, 0.0);

        let target_entity = commands.spawn((
            SpatialBundle {
                transform: Transform::from_translation(pos),
                visibility: Visibility::Visible,
                ..default()
            },
            Transform3D {
                translation: pos_a,
                rotation: fps_engine_core::glam::Quat::IDENTITY,
            },
            PreviousTransform {
                translation: pos_a,
                rotation: fps_engine_core::glam::Quat::IDENTITY,
            },
            Health {
                current: target_desc.max_health,
                max: target_desc.max_health,
            },
            LagCompensatedHitbox {
                center: fps_engine_core::glam::Vec3A::from_array(hitbox_center.into()),
                half_extents: fps_engine_core::glam::Vec3A::new(0.45, 0.9, 0.45),
                head_fraction_y: 0.72,
            },
            CombatTarget {
                base_position: pos_a,
                patrol_axis: fps_engine_core::glam::Vec3A::from_array(target_desc.patrol_axis),
                patrol_amplitude: target_desc.patrol_amplitude,
                patrol_speed: target_desc.patrol_speed,
                points: target_desc.points,
                respawn_ticks: 180,
                dead_until_tick: 0,
                is_dead: false,
            },
            Name::new(format!("CombatTarget: {}", target_desc.name)),
        )).id();

        RenderClass::Character.apply(&mut commands.entity(target_entity));
        commands.spawn((
            mesh_asset::PendingMeshProp::new(target_handle.clone(), Transform::IDENTITY)
                .with_parent(target_entity)
                .with_class(RenderClass::Prop),
            Name::new(format!("TargetMesh: {}", target_desc.name)),
        ));

        // Kinematic rigid body + cuboid collider; position synced from Transform3D
        // by sys_sync_physics_bodies, hitbox used directly by sys_fire_weapons raycasts.
        let rb = RigidBodyBuilder::kinematic_position_based()
            .translation(vector![pos.x, pos.y, pos.z])
            .user_data(target_entity.to_bits() as u128)
            .build();
        let col = ColliderBuilder::cuboid(0.45, 0.9, 0.45)
            .translation(vector![0.0, 0.9, 0.0])
            .user_data(target_entity.to_bits() as u128)
            .build();
        let rb_handle = physics_world.rigid_bodies.insert(rb);
        let pw = &mut *physics_world;
        let col_handle = pw.colliders.insert_with_parent(col, rb_handle, &mut pw.rigid_bodies);
        entity_map.insert_body(target_entity, rb_handle);
        entity_map.insert_collider(target_entity, col_handle);
    }

    println!("============================================================");
    println!("  MAP LOADED: {}", scene_map.name);
    if editor_launch {
        println!("  [WASD: Fly | RMB/Middle: Look | Q/E: Down/Up | Shift: Fast]");
        println!("  [Scroll: Speed | F: Frame cabin | R: Reset view | Tab: Play]");
    } else {
        println!("  [WASD: Move | Shift: Sprint | Ctrl: Crouch | Space: Jump]");
        println!("  [LMB: Shoot | RMB: ADS | R: Reload | Q/E: Swap | Tab: Editor | F: Frame | Esc: Mouse]");
    }
    println!("============================================================");
}

fn sys_grab_cursor(
    engine_mode: Res<EngineMode>,
    driving: Res<DrivingMode>,
    mut primary_window: Query<&mut Window, With<PrimaryWindow>>,
) {
    if *engine_mode != EngineMode::GameMode || driving.0 {
        return;
    }
    if let Ok(mut window) = primary_window.get_single_mut() {
        window.cursor.grab_mode = CursorGrabMode::Locked;
        window.cursor.visible = false;
    }
}

/// Keeps the world-aligned sky dome centred on the camera without inheriting
/// camera rotation, so the sun stays fixed in the sky while flying around.
fn sys_follow_sky(
    camera: Query<&Transform, (With<MainCamera>, Without<map_loader::SkyDome>)>,
    mut sky: Query<&mut Transform, With<map_loader::SkyDome>>,
    mut last_camera: Local<Option<Vec3>>,
) {
    let Ok(camera) = camera.get_single() else { return };
    if !optimization::camera_moved(&mut last_camera, camera.translation) {
        return;
    }
    let Ok(mut sky) = sky.get_single_mut() else { return };
    sky.translation = camera.translation;
    sky.rotation = Quat::IDENTITY;
}

/// Mode toggle (Tab / F1 / Grave) + Escape/Click cursor capture
fn sys_mode_toggle(
    controls: Res<runtime_controls::RuntimeControlsState>,
    driving: Res<DrivingMode>,
    keyboard: Res<ButtonInput<KeyCode>>,
    mouse_buttons: Res<ButtonInput<MouseButton>>,
    mut engine_mode: ResMut<EngineMode>,
    mut primary_window: Query<&mut Window, With<PrimaryWindow>>,
    player_query: Query<(&Transform3D, &PlayerCamera), With<LocalPlayer>>,
    mut camera_query: Query<(&mut Transform, &mut DevFreeCamera), With<MainCamera>>,
) {
    if controls.captures_input() {
        return;
    }
    let Ok(mut window) = primary_window.get_single_mut() else { return };

    // Escape releases cursor in FPS GameMode (driving mode keeps cursor free).
    if !driving.0 && keyboard.just_pressed(KeyCode::Escape) && *engine_mode == EngineMode::GameMode {
        window.cursor.grab_mode = CursorGrabMode::None;
        window.cursor.visible = true;
    }

    // Left click re-locks cursor only in FPS GameMode.
    if !driving.0
        && mouse_buttons.just_pressed(MouseButton::Left)
        && *engine_mode == EngineMode::GameMode
        && window.cursor.grab_mode == CursorGrabMode::None
    {
        window.cursor.grab_mode = CursorGrabMode::Locked;
        window.cursor.visible = false;
    }

    // Tab, F1, or ~ toggles between GameMode and Dev FreeCam.
    if keyboard.just_pressed(KeyCode::Tab) || keyboard.just_pressed(KeyCode::F1) || keyboard.just_pressed(KeyCode::Backquote) {
        *engine_mode = match *engine_mode {
            EngineMode::GameMode => {
                println!("[MODE SWITCH] Entering Editor free-fly camera (WASD fly | hold RMB to look | Q/E down/up | F frame)");
                window.cursor.grab_mode = CursorGrabMode::None;
                window.cursor.visible = true;

                if driving.0 {
                    if let Ok((cam_tf, mut free_cam)) = camera_query.get_single_mut() {
                        let (yaw, pitch, _) = cam_tf.rotation.to_euler(EulerRot::YXZ);
                        free_cam.yaw = yaw;
                        free_cam.pitch = pitch;
                    }
                } else if let Ok((player_tf, player_cam)) = player_query.get_single() {
                    if let Ok((mut cam_tf, mut free_cam)) = camera_query.get_single_mut() {
                        free_cam.yaw = player_cam.yaw;
                        free_cam.pitch = player_cam.pitch;
                        cam_tf.translation = Vec3::new(player_tf.translation.x, player_tf.translation.y + 0.7, player_tf.translation.z);
                        cam_tf.rotation = Quat::from_rotation_y(player_cam.yaw) * Quat::from_rotation_x(player_cam.pitch);
                    }
                }

                EngineMode::DevMode
            }
            EngineMode::DevMode => {
                if driving.0 {
                    println!("[MODE SWITCH] Entering Offroad 4x4 Driving mode (WASD drive | Shift NITRO | Space handbrake | C camera)");
                    window.cursor.grab_mode = CursorGrabMode::None;
                    window.cursor.visible = true;
                } else {
                    println!("[MODE SWITCH] Entering Play mode (possessed character)");
                    window.cursor.grab_mode = CursorGrabMode::Locked;
                    window.cursor.visible = false;
                }
                EngineMode::GameMode
            }
        };
    }
}

/// Hides the first-person weapon while inspecting the scene or driving the 4x4.
/// Explicitly hides child weapon rigs too so `Visibility::Visible` can never
/// leak through parent hiding in Bevy 0.13.
fn sys_viewmodel_visibility(
    engine_mode: Res<EngineMode>,
    driving: Res<DrivingMode>,
    mut viewmodel: Query<&mut Visibility, With<FirstPersonViewModel>>,
    mut rigs: Query<
        &mut Visibility,
        (
            Or<(With<CarbineRig>, With<SidearmRig>)>,
            Without<FirstPersonViewModel>,
        ),
    >,
) {
    let show = !driving.0 && *engine_mode == EngineMode::GameMode;
    let desired = if show {
        Visibility::Visible
    } else {
        Visibility::Hidden
    };
    for mut visibility in &mut viewmodel {
        if *visibility != desired {
            *visibility = desired;
        }
    }
    if !show {
        for mut visibility in &mut rigs {
            if *visibility != Visibility::Hidden {
                *visibility = Visibility::Hidden;
            }
        }
    }
}

/// Free-fly editor camera. WASD/QE always work; hold RMB to look. This is
/// intentionally independent from the possessed player, so opening the editor
/// never leaves the user with a dead camera.
fn sys_dev_camera_controller(
    time: Res<Time>,
    controls: Res<runtime_controls::RuntimeControlsState>,
    engine_mode: Res<EngineMode>,
    driving: Res<DrivingMode>,
    mouse_buttons: Res<ButtonInput<MouseButton>>,
    keyboard: Res<ButtonInput<KeyCode>>,
    mut scroll_events: EventReader<MouseWheel>,
    mut motion_events: EventReader<MouseMotion>,
    mut camera_query: Query<(&mut Transform, &mut DevFreeCamera), With<MainCamera>>,
    mut primary_window: Query<&mut Window, With<PrimaryWindow>>,
    mut look_ready: Local<bool>,
) {
    if controls.captures_input() {
        *look_ready = false;
        motion_events.clear();
        scroll_events.clear();
        return;
    }
    if *engine_mode != EngineMode::DevMode {
        *look_ready = false;
        motion_events.clear();
        scroll_events.clear();
        return;
    }

    let Ok((mut transform, mut free_cam)) = camera_query.get_single_mut() else { return };
    let Ok(mut window) = primary_window.get_single_mut() else { return };

    for event in scroll_events.read() {
        free_cam.speed = (free_cam.speed + event.y * 2.0).clamp(2.0, 120.0);
    }

    // --- Look ---------------------------------------------------------------
    let looking = window.focused
        && (mouse_buttons.pressed(MouseButton::Right)
            || mouse_buttons.pressed(MouseButton::Middle));
    if looking {
        if window.cursor.grab_mode != CursorGrabMode::Locked {
            window.cursor.grab_mode = CursorGrabMode::Locked;
            window.cursor.visible = false;
        }

        if !*look_ready {
            // Swallow the warp delta produced when the cursor is locked.
            *look_ready = true;
            motion_events.clear();
        } else {
            let mut delta = Vec2::ZERO;
            for event in motion_events.read() {
                delta += event.delta;
            }
            let delta = delta.clamp_length_max(MAX_LOOK_DELTA_PER_FRAME);
            free_cam.yaw -= delta.x * MOUSE_SENSITIVITY * (std::f32::consts::PI / 180.0);
            free_cam.pitch -= delta.y * MOUSE_SENSITIVITY * (std::f32::consts::PI / 180.0);
            free_cam.pitch = free_cam.pitch.clamp(-PITCH_LIMIT, PITCH_LIMIT);
        }
    } else {
        *look_ready = false;
        if window.cursor.grab_mode != CursorGrabMode::None {
            window.cursor.grab_mode = CursorGrabMode::None;
            window.cursor.visible = true;
        }
        motion_events.clear();
    }

    // --- Framing shortcuts --------------------------------------------------
    if keyboard.just_pressed(KeyCode::KeyF) {
        let (pos, look) = if driving.0 {
            (Vec3::new(42.0, 18.0, -8.0), Vec3::new(-10.0, 0.0, 26.0)) // lake + reflections + bridge
        } else {
            (Vec3::new(13.5, 9.0, -34.0), Vec3::new(0.0, 1.6, -15.5))
        };
        let view = Transform::from_translation(pos).looking_at(look, Vec3::Y);
        transform.translation = view.translation;
        let (yaw, pitch, _) = view.rotation.to_euler(EulerRot::YXZ);
        free_cam.yaw = yaw;
        free_cam.pitch = pitch;
    }
    if keyboard.just_pressed(KeyCode::KeyR) {
        let (pos, look) = if driving.0 {
            (Vec3::new(26.0, 22.0, -96.0), Vec3::new(-4.0, 1.5, -18.0))
        } else {
            (Vec3::new(16.0, 11.5, -39.0), Vec3::new(0.0, 1.8, -17.0))
        };
        let view = Transform::from_translation(pos).looking_at(look, Vec3::Y);
        transform.translation = view.translation;
        let (yaw, pitch, _) = view.rotation.to_euler(EulerRot::YXZ);
        free_cam.yaw = yaw;
        free_cam.pitch = pitch;
    }

    let rotation = Quat::from_rotation_y(free_cam.yaw) * Quat::from_rotation_x(free_cam.pitch);
    transform.rotation = rotation;

    // --- Movement -----------------------------------------------------------
    let forward = rotation * Vec3::NEG_Z;
    let right = rotation * Vec3::X;

    let mut move_dir = Vec3::ZERO;
    if keyboard.pressed(KeyCode::KeyW) { move_dir += forward; }
    if keyboard.pressed(KeyCode::KeyS) { move_dir -= forward; }
    if keyboard.pressed(KeyCode::KeyD) { move_dir += right; }
    if keyboard.pressed(KeyCode::KeyA) { move_dir -= right; }
    if keyboard.pressed(KeyCode::KeyE) { move_dir += Vec3::Y; }
    if keyboard.pressed(KeyCode::KeyQ) { move_dir -= Vec3::Y; }

    let speed_multiplier = if keyboard.pressed(KeyCode::ControlLeft) {
        0.25
    } else if keyboard.pressed(KeyCode::ShiftLeft) || keyboard.pressed(KeyCode::ShiftRight) {
        3.0
    } else {
        1.0
    };
    if move_dir.length_squared() > 1e-4 {
        transform.translation +=
            move_dir.normalize() * (free_cam.speed * speed_multiplier) * time.delta_seconds();
    }
}

fn sys_mouse_look(
    controls: Res<runtime_controls::RuntimeControlsState>,
    engine_mode: Res<EngineMode>,
    driving: Res<DrivingMode>,
    mut motion_events: EventReader<MouseMotion>,
    mut query: Query<&mut PlayerCamera, With<LocalPlayer>>,
    primary_window: Query<&Window, With<PrimaryWindow>>,
    mut anim_state: ResMut<FpsAnimationState>,
    mut look_ready: Local<bool>,
) {
    if driving.0 {
        return;
    }
    if controls.captures_input() {
        *look_ready = false;
        motion_events.clear();
        return;
    }
    if *engine_mode != EngineMode::GameMode {
        *look_ready = false;
        motion_events.clear();
        return;
    }

    let Ok(window) = primary_window.get_single() else {
        motion_events.clear();
        return;
    };

    // The first frame after the cursor is grabbed (or focus returns) contains
    // the window manager's cursor warp as a huge synthetic delta. Discard that
    // frame instead of whipping the camera around by up to 30 degrees.
    if !window.focused || window.cursor.grab_mode == CursorGrabMode::None {
        *look_ready = false;
        motion_events.clear();
        return;
    }
    if !*look_ready {
        *look_ready = true;
        motion_events.clear();
        return;
    }

    let mut total_delta = Vec2::ZERO;
    for event in motion_events.read() {
        total_delta += event.delta;
    }

    if total_delta.length_squared() < 1e-8 {
        return;
    }

    // Guard against giant deltas from the cursor being grabbed/warped by the
    // window manager as the game gains focus.
    let total_delta = total_delta.clamp_length_max(MAX_LOOK_DELTA_PER_FRAME);

    // Accumulate weapon sway inertia
    anim_state.sway_x = (anim_state.sway_x - total_delta.x * 0.0015).clamp(-0.06, 0.06);
    anim_state.sway_y = (anim_state.sway_y - total_delta.y * 0.0015).clamp(-0.06, 0.06);

    for mut camera in query.iter_mut() {
        camera.yaw -= total_delta.x * MOUSE_SENSITIVITY * (std::f32::consts::PI / 180.0);
        camera.pitch -= total_delta.y * MOUSE_SENSITIVITY * (std::f32::consts::PI / 180.0);
        camera.pitch = camera.pitch.clamp(-PITCH_LIMIT, PITCH_LIMIT);
        camera.yaw = normalize_angle(camera.yaw);
    }
}

fn sys_gather_input(
    controls: Res<runtime_controls::RuntimeControlsState>,
    engine_mode: Res<EngineMode>,
    driving: Res<DrivingMode>,
    keyboard: Res<ButtonInput<KeyCode>>,
    mouse_buttons: Res<ButtonInput<MouseButton>>,
    mut wheel_events: EventReader<MouseWheel>,
    mut query: Query<(&mut InputState, Option<&WeaponInventory>), With<LocalPlayer>>,
) {
    if driving.0 {
        wheel_events.clear();
        return;
    }
    // Always drain scroll events so editor/UI scrolling never triggers a
    // stale weapon switch on the first frame back in gameplay mode.
    let mut scroll_next = false;
    let mut scroll_prev = false;
    for ev in wheel_events.read() {
        if ev.y > 0.0 {
            scroll_next = true;
        } else if ev.y < 0.0 {
            scroll_prev = true;
        }
    }

    for (mut input, inventory_opt) in query.iter_mut() {
        if *engine_mode != EngineMode::GameMode || controls.captures_input() {
            input.movement_axis = fps_engine_core::glam::Vec2::ZERO;
            input.action_mask = 0;
            continue;
        }

        let mut axis = fps_engine_core::glam::Vec2::ZERO;

        if keyboard.pressed(KeyCode::KeyW) { axis.y -= 1.0; }
        if keyboard.pressed(KeyCode::KeyS) { axis.y += 1.0; }
        if keyboard.pressed(KeyCode::KeyA) { axis.x -= 1.0; }
        if keyboard.pressed(KeyCode::KeyD) { axis.x += 1.0; }

        if axis.length_squared() > 1e-4 {
            axis = axis.normalize();
        }

        input.movement_axis = axis;

        let mut action_mask = 0;
        if mouse_buttons.pressed(MouseButton::Left) {
            action_mask |= ACTION_FIRE;
        }
        if mouse_buttons.pressed(MouseButton::Right) {
            action_mask |= ACTION_ADS;
        }
        if keyboard.pressed(KeyCode::Space) {
            action_mask |= ACTION_JUMP;
        }
        if keyboard.pressed(KeyCode::ShiftLeft) || keyboard.pressed(KeyCode::ShiftRight) {
            action_mask |= ACTION_SPRINT;
        }
        if keyboard.pressed(KeyCode::ControlLeft) || keyboard.pressed(KeyCode::KeyC) {
            action_mask |= ACTION_CROUCH;
        }
        if keyboard.pressed(KeyCode::KeyR) {
            action_mask |= ACTION_RELOAD;
        }
        if keyboard.pressed(KeyCode::KeyQ) || scroll_prev {
            action_mask |= ACTION_SWITCH_PREV;
        }
        if keyboard.pressed(KeyCode::KeyE) || scroll_next {
            action_mask |= ACTION_SWITCH_NEXT;
        }
        if let Some(inv) = inventory_opt {
            if inv.weapons.len() >= 2 {
                if keyboard.pressed(KeyCode::Digit1) && inv.active_slot != 0 {
                    action_mask |= ACTION_SWITCH_NEXT;
                } else if keyboard.pressed(KeyCode::Digit2) && inv.active_slot != 1 {
                    action_mask |= ACTION_SWITCH_NEXT;
                }
            }
        }

        input.action_mask = action_mask;
    }
}

fn sys_gather_vehicle_input(
    controls: Res<runtime_controls::RuntimeControlsState>,
    engine_mode: Res<EngineMode>,
    driving: Res<DrivingMode>,
    keyboard: Res<ButtonInput<KeyCode>>,
    mut cam_state: ResMut<VehicleCameraState>,
    mut query: Query<&mut VehicleInput, With<LocalVehicle>>,
) {
    if !driving.0 {
        return;
    }
    if !controls.captures_input()
        && *engine_mode == EngineMode::GameMode
        && keyboard.just_pressed(KeyCode::KeyC)
    {
        cam_state.mode = match cam_state.mode {
            VehicleCameraMode::Chase => VehicleCameraMode::Hood,
            VehicleCameraMode::Hood => VehicleCameraMode::Orbit,
            VehicleCameraMode::Orbit => VehicleCameraMode::Chase,
        };
    }

    for mut input in &mut query {
        if *engine_mode != EngineMode::GameMode || controls.captures_input() {
            *input = VehicleInput::default();
            continue;
        }
        let mut throttle = 0.0f32;
        if keyboard.pressed(KeyCode::KeyW) || keyboard.pressed(KeyCode::ArrowUp) {
            throttle += 1.0;
        }
        if keyboard.pressed(KeyCode::KeyS) || keyboard.pressed(KeyCode::ArrowDown) {
            throttle -= 1.0;
        }
        let mut steer = 0.0f32;
        if keyboard.pressed(KeyCode::KeyD) || keyboard.pressed(KeyCode::ArrowRight) {
            steer += 1.0;
        }
        if keyboard.pressed(KeyCode::KeyA) || keyboard.pressed(KeyCode::ArrowLeft) {
            steer -= 1.0;
        }
        input.throttle = throttle;
        input.steer = steer;
        input.handbrake = keyboard.pressed(KeyCode::Space);
        input.nitro = keyboard.pressed(KeyCode::ShiftLeft) || keyboard.pressed(KeyCode::ShiftRight);
        input.reset = keyboard.just_pressed(KeyCode::KeyR);
        input.toggle_lights = keyboard.pressed(KeyCode::KeyL);
    }
}

fn sys_pump_vehicle_fixed(world: &mut World) {
    if !world.resource::<DrivingMode>().0 {
        return;
    }
    let timestep_ns = world.resource::<TimeSync>().timestep_ns;
    let mut delta = world.resource::<Time>().delta_seconds_f64();
    let now = Instant::now();
    let warmup_cap_secs = (timestep_ns.saturating_mul(MAX_SIM_TICKS_PER_FRAME as u64)) as f64 / 1e9;
    {
        let mut stats = world.resource_mut::<SimStats>();
        if !stats.clock_primed {
            stats.clock_primed = true;
            stats.warmup_started = Some(now);
            stats.warmup_frames = 0;
            if delta > 0.0 {
                delta = 0.0;
            }
        } else {
            stats.warmup_frames = stats.warmup_frames.saturating_add(1);
            let elapsed = stats
                .warmup_started
                .map(|started| now.duration_since(started).as_secs_f32())
                .unwrap_or(f32::MAX);
            if stats.warmup_frames <= SIM_WARMUP_FRAMES
                && elapsed <= SIM_WARMUP_SECONDS
                && delta > warmup_cap_secs
            {
                delta = warmup_cap_secs;
            }
        }
    }

    let mut accumulator_ns = {
        let mut time_sync = world.resource_mut::<TimeSync>();
        time_sync.accumulator_ns += (delta * 1_000_000_000.0) as u64;
        time_sync.accumulator_ns
    };

    let mut ticks = 0u32;
    while accumulator_ns >= timestep_ns && ticks < MAX_SIM_TICKS_PER_FRAME {
        let tick_start = Instant::now();
        world.run_schedule(VehiclePhysicsSchedule);
        let tick_ms = tick_start.elapsed().as_secs_f32() * 1000.0;
        let mut time_sync = world.resource_mut::<TimeSync>();
        time_sync.tick_count += 1;
        drop(time_sync);
        let mut stats = world.resource_mut::<SimStats>();
        stats.avg_tick_ms = if stats.avg_tick_ms <= 0.0 {
            tick_ms
        } else {
            stats.avg_tick_ms * 0.9 + tick_ms * 0.1
        };
        accumulator_ns -= timestep_ns;
        ticks += 1;
    }
    if accumulator_ns >= timestep_ns {
        accumulator_ns %= timestep_ns;
    }
    let mut time_sync = world.resource_mut::<TimeSync>();
    time_sync.accumulator_ns = accumulator_ns;
    time_sync.alpha = (accumulator_ns as f64 / timestep_ns as f64) as f32;
}

#[allow(clippy::too_many_arguments)]
fn sys_sync_vehicle_camera(
    time: Res<Time>,
    controls: Res<runtime_controls::RuntimeControlsState>,
    engine_mode: Res<EngineMode>,
    driving: Res<DrivingMode>,
    time_sync: Res<TimeSync>,
    mouse_buttons: Res<ButtonInput<MouseButton>>,
    mut motion_events: EventReader<MouseMotion>,
    mut cam_state: ResMut<VehicleCameraState>,
    vehicle_query: Query<(&PreviousTransform, &Transform3D, &Velocity, &VehicleState), With<LocalVehicle>>,
    mut camera_query: Query<(&mut Transform, &mut Projection), With<MainCamera>>,
) {
    if !driving.0 || *engine_mode != EngineMode::GameMode {
        motion_events.clear();
        return;
    }
    let Ok((prev_tf, cur_tf, vel, state)) = vehicle_query.get_single() else {
        motion_events.clear();
        return;
    };
    let Ok((mut cam_tf, mut projection)) = camera_query.get_single_mut() else {
        motion_events.clear();
        return;
    };

    let dt = time.delta_seconds().clamp(0.0, 0.05);
    let alpha = time_sync.alpha;
    let p0 = Vec3::new(prev_tf.translation.x, prev_tf.translation.y, prev_tf.translation.z);
    let p1 = Vec3::new(cur_tf.translation.x, cur_tf.translation.y, cur_tf.translation.z);
    let veh_pos = p0.lerp(p1, alpha);
    let r0 = Quat::from_xyzw(prev_tf.rotation.x, prev_tf.rotation.y, prev_tf.rotation.z, prev_tf.rotation.w);
    let r1 = Quat::from_xyzw(cur_tf.rotation.x, cur_tf.rotation.y, cur_tf.rotation.z, cur_tf.rotation.w);
    let veh_rot = r0.slerp(r1, alpha);
    let veh_fwd_full = veh_rot * Vec3::NEG_Z;
    let veh_fwd = Vec3::new(veh_fwd_full.x, 0.0, veh_fwd_full.z).normalize_or_zero();
    let veh_right = Vec3::new(-veh_fwd.z, 0.0, veh_fwd.x).normalize_or_zero();

    // Filtered local G-force acceleration (`-Z` forward, `+X` right).
    let raw_accel = Vec3::new(
        state.chassis_accel_local.x,
        state.chassis_accel_local.y,
        state.chassis_accel_local.z,
    );
    cam_state.smooth_accel = cam_state
        .smooth_accel
        .lerp(raw_accel, (6.0 * dt).min(1.0));

    // Blend chase heading toward horizontal velocity during powerslides so the
    // exit line stays framed smoothly without whipping sideways.
    let v_xz = Vec3::new(vel.linear.x, 0.0, vel.linear.z);
    let v_speed_xz = v_xz.length();
    let target_heading = if v_speed_xz > 5.0 && state.forward_speed > 1.5 {
        let drift_blend = ((v_speed_xz - 5.0) / 14.0).clamp(0.0, 0.46);
        veh_fwd.lerp(v_xz / v_speed_xz, drift_blend).normalize_or_zero()
    } else if veh_fwd.length_squared() > 1e-4 {
        veh_fwd
    } else {
        cam_state.smooth_heading
    };
    if !cam_state.initialized {
        cam_state.smooth_heading = target_heading;
    } else {
        let h_k = (7.2 * dt).min(1.0);
        cam_state.smooth_heading = cam_state
            .smooth_heading
            .lerp(target_heading, h_k)
            .normalize_or_zero();
    }
    let follow_fwd = if cam_state.smooth_heading.length_squared() > 1e-4 {
        cam_state.smooth_heading
    } else {
        Vec3::NEG_Z
    };
    let follow_right = Vec3::new(-follow_fwd.z, 0.0, follow_fwd.x).normalize_or_zero();

    // Spring-damper landing impulse dip (feels heavy and cushioned on jump touchdowns).
    let target_dip = -(state.last_landing_impulse * 0.032).clamp(0.0, 0.34);
    let spring_force = (target_dip - cam_state.landing_dip) * 68.0 - cam_state.landing_vel * 11.5;
    cam_state.landing_vel += spring_force * dt;
    cam_state.landing_dip = (cam_state.landing_dip + cam_state.landing_vel * dt).clamp(-0.42, 0.14);

    // Right-mouse drag lets the player orbit around the truck in Chase or Orbit mode.
    let mut mouse_delta = Vec2::ZERO;
    for ev in motion_events.read() {
        mouse_delta += ev.delta;
    }
    if !controls.captures_input()
        && (mouse_buttons.pressed(MouseButton::Right) || cam_state.mode == VehicleCameraMode::Orbit)
    {
        cam_state.orbit_yaw -= mouse_delta.x * 0.0045;
        cam_state.orbit_pitch = (cam_state.orbit_pitch + mouse_delta.y * 0.0035).clamp(0.06, 1.15);
    } else if cam_state.mode == VehicleCameraMode::Chase {
        cam_state.orbit_yaw += (0.0 - cam_state.orbit_yaw) * (4.2 * dt).min(1.0);
        cam_state.orbit_pitch += (0.23 - cam_state.orbit_pitch) * (3.8 * dt).min(1.0);
    }

    // Subtle longitudinal pull-back on acceleration/nitro & tuck on braking.
    let long_g = (-cam_state.smooth_accel.z / 18.0).clamp(-1.0, 1.25); // + = accel, - = brake
    let lat_g = (cam_state.smooth_accel.x / 16.0).clamp(-1.0, 1.0);    // + = accel right
    let dist_g_offset = if long_g >= 0.0 {
        long_g * 0.52 // restrained pull-back under launch / nitro
    } else {
        long_g * 0.34 // gentle forward tuck under heavy braking
    };
    let lat_offset = -lat_g * 0.38;

    let (desired_pos, desired_look) = match cam_state.mode {
        VehicleCameraMode::Hood => {
            let pos = veh_pos + veh_rot * Vec3::new(0.0, 1.38, -0.78) + Vec3::Y * (cam_state.landing_dip * 0.25);
            let look = pos + veh_fwd_full * 20.0 - Vec3::Y * 1.05;
            (pos, look)
        }
        VehicleCameraMode::Chase | VehicleCameraMode::Orbit => {
            let dist = if cam_state.mode == VehicleCameraMode::Orbit {
                9.2
            } else {
                8.0 + (state.speed_mps * 0.055).clamp(0.0, 1.6)
                    + dist_g_offset
                    + if state.nitro_active { 0.42 } else { 0.0 }
            };
            let base_back = -follow_fwd;
            let orbit_dir = Quat::from_rotation_y(cam_state.orbit_yaw) * base_back;
            let elev = cam_state.orbit_pitch;
            let offset = orbit_dir * (dist * elev.cos())
                + follow_right * (if cam_state.mode == VehicleCameraMode::Chase { lat_offset } else { 0.0 })
                + Vec3::Y * (dist * elev.sin() + 1.82 + cam_state.landing_dip);
            let look = veh_pos
                + Vec3::Y * (0.98 + cam_state.landing_dip * 0.35)
                + veh_fwd * (2.1 + long_g.max(0.0) * 0.35)
                + veh_right * (-lat_g * 0.16);
            (veh_pos + offset, look)
        }
    };

    if !cam_state.initialized || cam_state.mode == VehicleCameraMode::Hood {
        cam_state.smooth_pos = desired_pos;
        cam_state.smooth_look = desired_look;
        cam_state.initialized = true;
    } else {
        // Exponential frame-rate independent damping (`1 - exp(-k*dt)`).
        let pos_k = 1.0 - (-9.5 * dt).exp();
        let look_k = 1.0 - (-14.5 * dt).exp();
        cam_state.smooth_pos = cam_state.smooth_pos.lerp(desired_pos, pos_k);
        cam_state.smooth_look = cam_state.smooth_look.lerp(desired_look, look_k);
    }

    // Restrained organic micro-rumble driven by surface roughness, speed & nitro
    // (no harsh buzzy high-frequency sine whine).
    let surf_rough = if state.airborne {
        0.0
    } else {
        state.dominant_surface.roughness_amp()
    };
    let speed_norm = (state.speed_mps / 36.0).clamp(0.0, 1.0);
    cam_state.rumble_phase += dt * (11.0 + speed_norm * 14.0 + if state.nitro_active { 6.0 } else { 0.0 });
    let ph = cam_state.rumble_phase;
    let rumble_amp = if cam_state.mode == VehicleCameraMode::Orbit {
        0.0
    } else {
        let base_terrain = surf_rough * speed_norm * speed_norm * 0.022;
        let nitro_rumble = if state.nitro_active { 0.018 } else { 0.0 };
        (base_terrain + nitro_rumble).min(0.038)
    };
    let shake = Vec3::new(
        ((ph * 1.13).sin() + (ph * 2.41).cos() * 0.45) * rumble_amp * 0.65,
        ((ph * 1.71).cos() + (ph * 3.07).sin() * 0.35) * rumble_amp,
        0.0,
    );

    cam_tf.translation = cam_state.smooth_pos + shake;
    cam_tf.look_at(cam_state.smooth_look, Vec3::Y);

    // Subtle banking roll into corners (Chase: ±1.9° max) & gentle hood G-force pitch nod (±1.6° max).
    let target_roll = if cam_state.mode == VehicleCameraMode::Chase {
        (-lat_g * 0.033).clamp(-0.035, 0.035)
    } else {
        0.0
    };
    let target_pitch_nod = if cam_state.mode == VehicleCameraMode::Hood {
        (-long_g * 0.026).clamp(-0.03, 0.03)
    } else {
        (long_g * 0.008).clamp(-0.012, 0.014)
    };
    cam_state.smooth_roll += (target_roll - cam_state.smooth_roll) * (1.0 - (-7.5 * dt).exp());
    cam_state.smooth_pitch_nod +=
        (target_pitch_nod - cam_state.smooth_pitch_nod) * (1.0 - (-8.5 * dt).exp());
    cam_tf.rotation = cam_tf.rotation
        * Quat::from_rotation_x(cam_state.smooth_pitch_nod)
        * Quat::from_rotation_z(cam_state.smooth_roll);

    // Tasteful speed + nitro FOV kick (no fisheye warping).
    if let Projection::Perspective(ref mut persp) = *projection {
        let base_fov = if cam_state.mode == VehicleCameraMode::Hood {
            72.0
        } else {
            70.0
        };
        let target_fov = (base_fov
            + (state.speed_mps * 0.22).clamp(0.0, 8.5)
            + long_g.max(0.0) * 1.4
            + if state.nitro_active { 4.2 } else { 0.0 })
            .to_radians();
        persp.fov += (target_fov - persp.fov) * (1.0 - (-5.8 * dt).exp());
    }
}

fn sys_pump_ggrs(world: &mut World) {
    if world.resource::<DrivingMode>().0 {
        return;
    }
    let timestep_ns = world.resource::<TimeSync>().timestep_ns;
    let mut delta = world.resource::<Time>().delta_seconds_f64();
    let now = Instant::now();

    // Startup warm-up. Bevy's very first `Time` update reports a zero delta;
    // the following frames carry window/GPU/asset warm-up stalls (Bevy clamps
    // a single frame delta to 250 ms, which is still 15 simulation ticks).
    // Ignore any first-frame delta outright, and during the brief warm-up
    // window clamp oversized deltas to the normal per-frame catch-up ceiling
    // (MAX_SIM_TICKS_PER_FRAME ticks) so the fixed-timestep accumulator does
    // not simulate a bogus catch-up burst or log a misleading "CPU cannot
    // keep up" warning. `Time`/`SimStats` are not part of rollback state.
    let warmup_cap_secs = (timestep_ns.saturating_mul(MAX_SIM_TICKS_PER_FRAME as u64)) as f64 / 1e9;
    let mut first_frame_ignored_ms: Option<f32> = None;
    let mut warmup_clamped_ms: Option<(f32, f32)> = None;
    {
        let mut stats = world.resource_mut::<SimStats>();
        if !stats.clock_primed {
            stats.clock_primed = true;
            stats.warmup_started = Some(now);
            stats.warmup_frames = 0;
            if delta > 0.0 {
                first_frame_ignored_ms = Some((delta * 1000.0) as f32);
                delta = 0.0;
            }
        } else {
            stats.warmup_frames = stats.warmup_frames.saturating_add(1);
            let elapsed = stats
                .warmup_started
                .map(|started| now.duration_since(started).as_secs_f32())
                .unwrap_or(f32::MAX);
            let warming_up =
                stats.warmup_frames <= SIM_WARMUP_FRAMES && elapsed <= SIM_WARMUP_SECONDS;
            if warming_up && delta > warmup_cap_secs {
                warmup_clamped_ms = Some((
                    (delta * 1000.0) as f32,
                    (warmup_cap_secs * 1000.0) as f32,
                ));
                delta = warmup_cap_secs;
            }
        }
    }
    if let Some(ignored_ms) = first_frame_ignored_ms {
        println!(
            "[SIM] Frame clock primed: ignored {:.1} ms startup delta (no catch-up burst).",
            ignored_ms
        );
    }
    if let Some((original_ms, clamped_ms)) = warmup_clamped_ms {
        println!(
            "[SIM] Warm-up hitch smoothed: {:.1} ms frame delta clamped to {:.1} ms (startup only, no backlog).",
            original_ms, clamped_ms
        );
    }

    let mut accumulator_ns = {
        let mut time_sync = world.resource_mut::<TimeSync>();
        time_sync.accumulator_ns += (delta * 1_000_000_000.0) as u64;
        time_sync.accumulator_ns
    };

    let mut ticks_this_frame = 0u32;

    while accumulator_ns >= timestep_ns && ticks_this_frame < MAX_SIM_TICKS_PER_FRAME {
        let inputs = {
            let mut input_query = world.query_filtered::<(&InputState, &PlayerCamera), With<LocalPlayer>>();
            let mut local_input = PackedInput::default();
            if let Some((state, camera)) = input_query.iter(world).next() {
                local_input = PackedInput::pack(
                    state.action_mask,
                    state.movement_axis,
                    camera.pitch,
                    camera.yaw,
                );
            }
            local_input
        };

        let requests = {
            let Some(mut session) = world.get_resource_mut::<SessionResource>() else {
                return;
            };
            if let Err(err) = session.0.add_local_input(0, inputs) {
                log::warn!("GGRS add_local_input failed: {:?}", err);
                return;
            }
            match session.0.advance_frame() {
                Ok(reqs) => reqs,
                Err(err) => {
                    log::warn!("GGRS advance_frame failed: {:?}", err);
                    return;
                }
            }
        };

        for req in requests {
            match req {
                GgrsRequest::AdvanceFrame { inputs } => {
                    let local_input = inputs[0].0;
                    let mut input_query = world.query_filtered::<(&mut InputState, &mut PlayerCamera), With<LocalPlayer>>();
                    if let Some((mut state, mut camera)) = input_query.iter_mut(world).next() {
                        let (actions, movement, pitch, yaw) = local_input.unpack();
                        state.action_mask = actions;
                        state.movement_axis = movement;
                        camera.pitch = pitch;
                        camera.yaw = yaw;
                    }

                    let tick_start = Instant::now();
                    world.run_schedule(CorePhysicsSchedule);
                    let tick_ms = tick_start.elapsed().as_secs_f32() * 1000.0;

                    let mut time_sync = world.resource_mut::<TimeSync>();
                    time_sync.tick_count += 1;
                    drop(time_sync);

                    let mut stats = world.resource_mut::<SimStats>();
                    stats.avg_tick_ms = if stats.avg_tick_ms <= 0.0 {
                        tick_ms
                    } else {
                        stats.avg_tick_ms * 0.9 + tick_ms * 0.1
                    };
                }
                GgrsRequest::SaveGameState { cell, frame } => {
                    if let Some(handle) = sys_capture_snapshot_to_slot(world, frame) {
                        cell.save(frame, Some(handle), Some(handle.checksum as u128));
                    }
                }
                GgrsRequest::LoadGameState { cell, .. } => {
                    if let Some(handle) = cell.load() {
                        sys_restore_snapshot_from_handle(world, handle);
                    }
                }
            }
        }
        
        accumulator_ns -= timestep_ns;
        ticks_this_frame += 1;
    }

    // If the backlog survived the cap, the machine cannot simulate realtime.
    // Drop the excess (keeping the sub-tick remainder) instead of entering an
    // ever-deeper catch-up spiral. Game time slows down predictably.
    if accumulator_ns >= timestep_ns {
        let remainder = accumulator_ns % timestep_ns;
        let dropped_ns = accumulator_ns - remainder;
        accumulator_ns = remainder;

        let mut time_sync = world.resource_mut::<TimeSync>();
        time_sync.temporal_debt_ns = time_sync.temporal_debt_ns.saturating_add(dropped_ns);
        drop(time_sync);

        let mut stats = world.resource_mut::<SimStats>();
        let should_warn = stats
            .last_warn
            .map(|last| last.elapsed().as_secs_f32() >= 1.0)
            .unwrap_or(true);
        if should_warn {
            stats.last_warn = Some(Instant::now());
            println!(
                "[SIM] CPU cannot keep up: dropped {:.1} ms of simulation time (cap {} ticks/frame).",
                dropped_ns as f32 / 1_000_000.0,
                MAX_SIM_TICKS_PER_FRAME
            );
        }
    }

    let mut time_sync = world.resource_mut::<TimeSync>();
    time_sync.accumulator_ns = accumulator_ns;
    time_sync.alpha = (accumulator_ns as f64 / timestep_ns as f64) as f32;
}

fn sys_sync_transforms(
    time_sync: Res<TimeSync>,
    mut query: Query<(&PreviousTransform, &Transform3D, &mut Transform), Without<MainCamera>>
) {
    let alpha = time_sync.alpha;

    for (prev_tf, core_tf, mut bevy_tf) in query.iter_mut() {
        let prev_pos = bevy::math::Vec3::new(
            prev_tf.translation.x,
            prev_tf.translation.y,
            prev_tf.translation.z,
        );
        let cur_pos = bevy::math::Vec3::new(
            core_tf.translation.x,
            core_tf.translation.y,
            core_tf.translation.z,
        );
        
        let prev_rot = bevy::math::Quat::from_xyzw(
            prev_tf.rotation.x,
            prev_tf.rotation.y,
            prev_tf.rotation.z,
            prev_tf.rotation.w,
        );
        let cur_rot = bevy::math::Quat::from_xyzw(
            core_tf.rotation.x,
            core_tf.rotation.y,
            core_tf.rotation.z,
            core_tf.rotation.w,
        );

        bevy_tf.translation = prev_pos.lerp(cur_pos, alpha);
        bevy_tf.rotation = prev_rot.slerp(cur_rot, alpha);
    }
}

/// Syncs the first-person camera with smooth head bobbing, landing dip,
/// dynamic ADS/sprint FOV, tactical slide roll, and crouch/slide height transitions.
fn sys_sync_game_camera(
    time: Res<Time>,
    engine_mode: Res<EngineMode>,
    driving: Res<DrivingMode>,
    time_sync: Res<TimeSync>,
    player_query: Query<
        (
            &PreviousTransform,
            &Transform3D,
            &Velocity,
            &KccCharacter,
            &PlayerCamera,
            &WeaponInventory,
        ),
        With<LocalPlayer>,
    >,
    mut camera_query: Query<(&mut Transform, &mut Projection), With<MainCamera>>,
    mut anim_state: ResMut<FpsAnimationState>,
) {
    if driving.0 || *engine_mode != EngineMode::GameMode {
        return;
    }

    let Ok((prev_tf, cur_tf, velocity, kcc, player_cam, inventory)) = player_query.get_single()
    else {
        return;
    };
    let Ok((mut cam_transform, mut projection)) = camera_query.get_single_mut() else {
        return;
    };

    let dt = time.delta_seconds();
    let alpha = time_sync.alpha;
    let prev_pos = Vec3::new(prev_tf.translation.x, prev_tf.translation.y, prev_tf.translation.z);
    let cur_pos = Vec3::new(cur_tf.translation.x, cur_tf.translation.y, cur_tf.translation.z);
    let interpolated_pos = prev_pos.lerp(cur_pos, alpha);

    // 1. Dynamic Crouch / Slide Eye-Height Transition
    let target_eye_h = if kcc.is_sliding {
        0.20
    } else if kcc.is_crouching {
        0.25
    } else {
        0.70
    };
    anim_state.eye_height += (target_eye_h - anim_state.eye_height) * (14.0 * dt).min(1.0);

    // 2. Tactical slide roll
    let target_roll = if kcc.is_sliding { 0.078 } else { 0.0 };
    anim_state.slide_roll += (target_roll - anim_state.slide_roll) * (12.0 * dt).min(1.0);

    // 3. Landing Impact Dip
    if kcc.is_grounded && !anim_state.was_grounded_last_frame {
        anim_state.landing_dip = 0.08;
    }
    anim_state.was_grounded_last_frame = kcc.is_grounded;
    anim_state.landing_dip += (0.0 - anim_state.landing_dip) * (12.0 * dt).min(1.0);

    // 4. Head Bobbing (damped while aiming down sights or sliding)
    let h_speed = Vec2::new(velocity.linear.x, velocity.linear.z).length();
    let mut head_bob_offset = Vec3::ZERO;
    if kcc.is_grounded && h_speed > 0.5 && !kcc.is_sliding {
        let bob_frequency = if kcc.is_sprinting { 14.0 } else { 9.0 };
        anim_state.bob_timer += dt * bob_frequency;
        let ads_damp = 1.0 - kcc.ads_factor * 0.78;
        let bob_v = anim_state.bob_timer.sin() * (if kcc.is_sprinting { 0.035 } else { 0.02 }) * ads_damp;
        let bob_h = (anim_state.bob_timer * 0.5).cos() * (if kcc.is_sprinting { 0.025 } else { 0.015 }) * ads_damp;
        head_bob_offset = Vec3::new(bob_h, bob_v, 0.0);
    } else {
        anim_state.bob_timer = 0.0;
    }

    // 5. Dynamic ADS / Sprint FOV
    if let Projection::Perspective(ref mut persp) = *projection {
        let base_fov = 75.0_f32;
        let ads_fov = inventory
            .active_weapon()
            .map(|w| w.ads_fov_deg)
            .unwrap_or(58.0);
        let hip_target = if kcc.is_sprinting && h_speed > 2.0 {
            86.0
        } else {
            base_fov
        };
        let target_fov = (hip_target + (ads_fov - hip_target) * kcc.ads_factor).to_radians();
        persp.fov += (target_fov - persp.fov) * (12.0 * dt).min(1.0);
    }

    let eye_pos = interpolated_pos
        + Vec3::new(0.0, anim_state.eye_height - anim_state.landing_dip, 0.0)
        + head_bob_offset;
    cam_transform.translation = eye_pos;
    cam_transform.rotation = Quat::from_rotation_y(player_cam.yaw)
        * Quat::from_rotation_x(player_cam.pitch)
        * Quat::from_rotation_z(anim_state.slide_roll);
}

/// Animates the first-person weapon viewmodel with active-rig swapping, ADS
/// reticle alignment, reload/swap dips, idle breathing sway, and recoil kick.
#[allow(clippy::too_many_arguments)]
fn sys_animate_viewmodel(
    time: Res<Time>,
    engine_mode: Res<EngineMode>,
    driving: Res<DrivingMode>,
    player_query: Query<(&WeaponInventory, &KccCharacter), With<LocalPlayer>>,
    mut viewmodel_query: Query<&mut Transform, With<FirstPersonViewModel>>,
    mut carbine_query: Query<&mut Visibility, (With<CarbineRig>, Without<SidearmRig>)>,
    mut sidearm_query: Query<&mut Visibility, (With<SidearmRig>, Without<CarbineRig>)>,
    mut anim_state: ResMut<FpsAnimationState>,
    mut last_next_fire_tick: Local<u64>,
    mut last_active_slot: Local<Option<usize>>,
) {
    if driving.0 || *engine_mode != EngineMode::GameMode {
        return;
    }

    let Ok(mut vm_tf) = viewmodel_query.get_single_mut() else { return };
    let dt = time.delta_seconds();

    let mut active_slot = 0usize;
    let mut target_ads = 0.0f32;
    let mut target_reload = 0.0f32;
    if let Ok((inventory, kcc)) = player_query.get_single() {
        active_slot = inventory.active_slot;
        target_ads = kcc.ads_factor;
        target_reload = if inventory.is_reloading { 1.0 } else { 0.0 };

        if *last_active_slot != Some(active_slot) {
            if last_active_slot.is_some() {
                anim_state.swap_dip = 1.0;
            }
            *last_active_slot = Some(active_slot);
        }

        if inventory.next_fire_tick > *last_next_fire_tick {
            let kick = inventory
                .active_weapon()
                .map(|w| w.recoil_kick)
                .unwrap_or(0.05);
            anim_state.recoil = (anim_state.recoil + kick).min(0.12);
            *last_next_fire_tick = inventory.next_fire_tick;
        } else if inventory.next_fire_tick < *last_next_fire_tick {
            *last_next_fire_tick = inventory.next_fire_tick;
        }
    }

    // Show only the equipped weapon sub-rig.
    let carbine_vis = if active_slot == 0 {
        Visibility::Visible
    } else {
        Visibility::Hidden
    };
    let sidearm_vis = if active_slot == 1 {
        Visibility::Visible
    } else {
        Visibility::Hidden
    };
    for mut v in &mut carbine_query {
        if *v != carbine_vis {
            *v = carbine_vis;
        }
    }
    for mut v in &mut sidearm_query {
        if *v != sidearm_vis {
            *v = sidearm_vis;
        }
    }

    anim_state.sway_x += (0.0 - anim_state.sway_x) * (10.0 * dt).min(1.0);
    anim_state.sway_y += (0.0 - anim_state.sway_y) * (10.0 * dt).min(1.0);
    anim_state.recoil += (0.0 - anim_state.recoil) * (18.0 * dt).min(1.0);
    anim_state.ads_blend += (target_ads - anim_state.ads_blend) * (14.0 * dt).min(1.0);
    anim_state.reload_blend += (target_reload - anim_state.reload_blend) * (10.0 * dt).min(1.0);
    anim_state.swap_dip += (0.0 - anim_state.swap_dip) * (12.0 * dt).min(1.0);

    let ads = anim_state.ads_blend;
    let breath_bob = (time.elapsed_seconds() * 2.0).sin() * 0.004 * (1.0 - ads * 0.75);
    let sway_scale = 1.0 - ads * 0.72;

    let hip_offset = if active_slot == 1 {
        Vec3::new(0.18, -0.17, -0.36)
    } else {
        Vec3::new(0.20, -0.18, -0.42)
    };
    // Exact offsets aligning each weapon's glowing sight dot to screen center.
    let ads_offset = if active_slot == 1 {
        Vec3::new(0.0, -0.055, -0.26)
    } else {
        Vec3::new(0.0, -0.075, -0.28)
    };
    let base_offset = hip_offset.lerp(ads_offset, ads);
    let reload_offset = Vec3::new(-0.04, -0.14, 0.05) * anim_state.reload_blend;
    let swap_offset = Vec3::new(0.0, -0.18 * anim_state.swap_dip, 0.0);
    let sway_offset = Vec3::new(
        anim_state.sway_x * sway_scale,
        anim_state.sway_y * sway_scale + breath_bob,
        anim_state.recoil * (1.0 - ads * 0.45),
    );

    vm_tf.translation = base_offset + reload_offset + swap_offset + sway_offset;
    vm_tf.rotation = Quat::from_rotation_y(anim_state.sway_x * 1.5 * sway_scale)
        * Quat::from_rotation_x(
            anim_state.sway_y * 1.5 * sway_scale - anim_state.recoil * 0.65
                - anim_state.reload_blend * 0.25
                - anim_state.swap_dip * 0.45,
        )
        * Quat::from_rotation_z(
            anim_state.sway_x * 0.8 * sway_scale + anim_state.reload_blend * 0.38,
        );
}

/// Keeps the viewmodel overlay camera locked to the primary camera so the
/// weapon is projected from the player's eyes while keeping its own 1cm near
/// plane (never clipping into world geometry). Runs after both camera
/// controllers in the Update chain. The overlay camera keeps a fixed FOV so
/// sprint FOV expansion does not stretch the weapon.
fn sys_sync_viewmodel_camera(
    main_camera: Query<&Transform, (With<MainCamera>, Without<ViewmodelCamera>)>,
    mut viewmodel_camera: Query<&mut Transform, With<ViewmodelCamera>>,
) {
    let Ok(main_tf) = main_camera.get_single() else { return };
    let Ok(mut vm_tf) = viewmodel_camera.get_single_mut() else { return };
    vm_tf.translation = main_tf.translation;
    vm_tf.rotation = main_tf.rotation;
}
