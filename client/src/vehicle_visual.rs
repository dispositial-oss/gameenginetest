//! High-detail procedural 4x4 offroad trophy truck, animated HDR campfires,
//! checkpoint gate arches, and zero-alloc pooled trail/water/fire particles.

use bevy::pbr::{NotShadowCaster, NotShadowReceiver};
use bevy::prelude::*;
use bevy::render::mesh::Indices;
use bevy::render::render_asset::RenderAssetUsages;
use bevy::render::render_resource::PrimitiveTopology;
use bevy::render::view::RenderLayers;
use fps_engine_core::map::CheckpointDescriptor;
use fps_engine_core::vehicle::{VehicleConfig, VehicleState, WheelSurface};
use fps_engine_core::Transform3D;

use crate::shaders::{VehiclePaintExt, VehiclePaintMaterial, VehiclePaintUniform};

/// Marker for the spawned player vehicle visual root (tracks `Transform3D`).
#[derive(Component)]
pub struct VehicleVisualRoot;

/// Per-corner suspension vertical travel pivot.
#[derive(Component)]
pub struct WheelSteerPivot {
    pub index: usize,
}

/// Rotating wheel/tire/rim/rotor hub inside [`WheelSteerPivot`].
#[derive(Component)]
pub struct WheelSpinHub {
    pub index: usize,
}

/// Visible coilover shock strut scaled with suspension compression.
#[derive(Component)]
pub struct CoiloverStrut {
    pub index: usize,
}

#[derive(Component)]
pub struct SteeringWheelVisual;

#[derive(Component)]
pub struct BrakeLightVisual;

#[derive(Component)]
pub struct HeadlightBeam;

#[derive(Component)]
pub struct HeadlightLens;

#[derive(Component)]
pub struct NitroFlameVisual {
    pub phase_offset: f32,
}

#[derive(Component)]
pub struct NitroGlowLight;

#[derive(Component)]
pub struct CampfireFlame {
    pub phase: f32,
    pub base_scale: Vec3,
}

#[derive(Component)]
pub struct CampfireLight {
    pub phase: f32,
    pub base_intensity: f32,
}

#[derive(Component)]
pub struct CheckpointGateVisual {
    pub index: usize,
}

#[derive(Component)]
pub struct TrailParticle {
    pub velocity: Vec3,
    pub age: f32,
    pub max_age: f32,
    pub base_scale: f32,
}

#[derive(Resource, Default)]
pub struct TrailParticleAssets {
    pub dirt_mat: Handle<StandardMaterial>,
    pub mud_mat: Handle<StandardMaterial>,
    pub water_mat: Handle<StandardMaterial>,
    pub nitro_mat: Handle<StandardMaterial>,
    pub ember_mat: Handle<StandardMaterial>,
    pub smoke_mat: Handle<StandardMaterial>,
    pub cursor: usize,
    pub entities: Vec<Entity>,
    pub spawn_accum: f32,
}

const PARTICLE_POOL_SIZE: usize = 96;

/// Builds a closed triangle-list cone mesh (base at `y = -height/2`, apex at `y = +height/2`)
/// since Bevy 0.13.2 lacks `From<Cone> for Mesh`.
fn build_cone_mesh(radius: f32, height: f32, segments: u32) -> Mesh {
    let segs = segments.max(6);
    let half_h = height * 0.5;
    let mut positions = Vec::with_capacity((segs as usize) * 3 + 3);
    let mut normals = Vec::with_capacity(positions.capacity());
    let mut uvs = Vec::with_capacity(positions.capacity());
    let mut indices = Vec::with_capacity((segs as usize) * 6);
    let slope = radius / height.max(1e-3);
    let step = std::f32::consts::TAU / segs as f32;
    let apex = [0.0, half_h, 0.0];

    for i in 0..segs {
        let a0 = step * i as f32;
        let a1 = step * (i + 1) as f32;
        let (s0, c0) = a0.sin_cos();
        let (s1, c1) = a1.sin_cos();
        let p0 = [c0 * radius, -half_h, s0 * radius];
        let p1 = [c1 * radius, -half_h, s1 * radius];
        let n_mid = Vec3::new((c0 + c1) * 0.5, slope, (s0 + s1) * 0.5)
            .normalize_or_zero()
            .to_array();
        let base = positions.len() as u32;
        positions.extend_from_slice(&[p0, apex, p1]);
        normals.extend_from_slice(&[n_mid, n_mid, n_mid]);
        uvs.extend_from_slice(&[[0.0, 1.0], [0.5, 0.0], [1.0, 1.0]]);
        indices.extend_from_slice(&[base, base + 1, base + 2]);
    }
    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::RENDER_WORLD,
    );
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    mesh.insert_indices(Indices::U32(indices));
    mesh
}

pub struct VehicleVisualPlugin;

impl Plugin for VehicleVisualPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<TrailParticleAssets>().add_systems(
            Update,
            (
                sys_sync_vehicle_rig,
                sys_animate_campfires,
                sys_animate_checkpoints,
                sys_update_trail_particles,
            ),
        );
    }
}

/// Spawns the detailed multi-material 4x4 trophy truck under `vehicle_entity`.
pub fn spawn_vehicle_visual(
    commands: &mut Commands,
    meshes: &mut ResMut<Assets<Mesh>>,
    std_materials: &mut ResMut<Assets<StandardMaterial>>,
    paint_materials: &mut ResMut<Assets<VehiclePaintMaterial>>,
    vehicle_entity: Entity,
    cfg: &VehicleConfig,
) {
    // Rich PBR material palette (paint gets Fresnel rim + clearcoat flake shader).
    let mat_paint = paint_materials.add(VehiclePaintMaterial {
        base: StandardMaterial {
            base_color: Color::rgb(0.84, 0.25, 0.08), // Rally Baja Orange-Red
            metallic: 0.48,
            perceptual_roughness: 0.22,
            reflectance: 0.72,
            ..default()
        },
        extension: VehiclePaintExt {
            data: VehiclePaintUniform {
                rim_color: Vec4::new(1.0, 0.86, 0.65, 3.2),
                params: Vec4::new(0.45, 0.90, 95.0, 0.0),
            },
        },
    });
    let mat_stripe = paint_materials.add(VehiclePaintMaterial {
        base: StandardMaterial {
            base_color: Color::rgb(0.95, 0.93, 0.88),
            metallic: 0.15,
            perceptual_roughness: 0.26,
            ..default()
        },
        extension: VehiclePaintExt {
            data: VehiclePaintUniform {
                rim_color: Vec4::new(1.0, 0.94, 0.82, 3.5),
                params: Vec4::new(0.32, 0.70, 90.0, 0.0),
            },
        },
    });
    let mat_steel = std_materials.add(StandardMaterial {
        base_color: Color::rgb(0.11, 0.12, 0.14),
        metallic: 0.82,
        perceptual_roughness: 0.48,
        ..default()
    });
    let mat_cage = std_materials.add(StandardMaterial {
        base_color: Color::rgb(0.18, 0.20, 0.22),
        metallic: 0.86,
        perceptual_roughness: 0.36,
        ..default()
    });
    let mat_skid = std_materials.add(StandardMaterial {
        base_color: Color::rgb(0.62, 0.65, 0.68),
        metallic: 0.92,
        perceptual_roughness: 0.28,
        ..default()
    });
    let mat_rubber = std_materials.add(StandardMaterial {
        base_color: Color::rgb(0.08, 0.08, 0.09),
        metallic: 0.0,
        perceptual_roughness: 0.90,
        ..default()
    });
    let mat_rim = std_materials.add(StandardMaterial {
        base_color: Color::rgb(0.72, 0.74, 0.76),
        metallic: 0.94,
        perceptual_roughness: 0.22,
        ..default()
    });
    let mat_caliper = std_materials.add(StandardMaterial {
        base_color: Color::rgb(0.86, 0.12, 0.08),
        metallic: 0.35,
        perceptual_roughness: 0.32,
        ..default()
    });
    let mat_coil = std_materials.add(StandardMaterial {
        base_color: Color::rgb(0.95, 0.68, 0.08),
        metallic: 0.2,
        perceptual_roughness: 0.32,
        ..default()
    });
    let mat_glass = std_materials.add(StandardMaterial {
        base_color: Color::rgba(0.12, 0.22, 0.28, 0.48),
        metallic: 0.1,
        perceptual_roughness: 0.06,
        reflectance: 0.9,
        alpha_mode: AlphaMode::Blend,
        ..default()
    });
    let mat_interior = std_materials.add(StandardMaterial {
        base_color: Color::rgb(0.14, 0.14, 0.15),
        metallic: 0.0,
        perceptual_roughness: 0.78,
        ..default()
    });
    let mat_jerrycan = std_materials.add(StandardMaterial {
        base_color: Color::rgb(0.72, 0.10, 0.08),
        metallic: 0.05,
        perceptual_roughness: 0.46,
        ..default()
    });
    let mat_headlight = std_materials.add(StandardMaterial {
        base_color: Color::rgb(1.0, 0.96, 0.85),
        emissive: Color::rgb_linear(3.6, 3.2, 2.2), // HDR triggers crisp bloom
        perceptual_roughness: 0.1,
        ..default()
    });
    let mat_amber = std_materials.add(StandardMaterial {
        base_color: Color::rgb(1.0, 0.62, 0.10),
        emissive: Color::rgb_linear(2.1, 1.0, 0.08),
        perceptual_roughness: 0.18,
        ..default()
    });
    let mat_brake = std_materials.add(StandardMaterial {
        base_color: Color::rgb(0.75, 0.05, 0.05),
        emissive: Color::rgb_linear(0.55, 0.02, 0.02),
        perceptual_roughness: 0.22,
        ..default()
    });
    let mat_nitro_outer = std_materials.add(StandardMaterial {
        base_color: Color::rgba(0.18, 0.75, 1.0, 0.92),
        emissive: Color::rgb_linear(1.2, 3.8, 7.5), // vivid cyan-blue HDR bloom
        unlit: true,
        alpha_mode: AlphaMode::Add,
        ..default()
    });
    let mat_nitro_core = std_materials.add(StandardMaterial {
        base_color: Color::rgba(1.0, 0.95, 0.88, 0.98),
        emissive: Color::rgb_linear(7.0, 5.2, 2.8),
        unlit: true,
        alpha_mode: AlphaMode::Add,
        ..default()
    });

    let body_root = commands
        .spawn((SpatialBundle::default(), Name::new("TruckBody")))
        .id();

    let mut body_children: Vec<Entity> = Vec::with_capacity(96);

    // Helper: spawn standard part
    let add_std = |commands: &mut Commands,
                   mesh: Handle<Mesh>,
                   mat: Handle<StandardMaterial>,
                   tf: Transform,
                   name: &str|
     -> Entity {
        commands
            .spawn((
                PbrBundle {
                    mesh,
                    material: mat,
                    transform: tf,
                    ..default()
                },
                RenderLayers::layer(0),
                Name::new(name.to_string()),
            ))
            .id()
    };
    let add_paint = |commands: &mut Commands,
                     mesh: Handle<Mesh>,
                     mat: Handle<VehiclePaintMaterial>,
                     tf: Transform,
                     name: &str|
     -> Entity {
        commands
            .spawn((
                MaterialMeshBundle {
                    mesh,
                    material: mat,
                    transform: tf,
                    ..default()
                },
                RenderLayers::layer(0),
                Name::new(name.to_string()),
            ))
            .id()
    };

    // 1. Ladder frame chassis, front/rear skid plates, and rock sliders.
    body_children.push(add_std(commands, meshes.add(Cuboid::new(1.42, 0.18, 4.10)), mat_steel.clone(), Transform::from_xyz(0.0, -0.05, 0.0), "ChassisFrame"));
    body_children.push(add_std(commands, meshes.add(Cuboid::new(1.08, 0.06, 0.92)), mat_skid.clone(), Transform::from_xyz(0.0, -0.14, -2.02).with_rotation(Quat::from_rotation_x(0.32)), "FrontSkidPlate"));
    body_children.push(add_std(commands, meshes.add(Cuboid::new(1.12, 0.06, 0.72)), mat_skid.clone(), Transform::from_xyz(0.0, -0.12, 2.02).with_rotation(Quat::from_rotation_x(-0.26)), "RearSkidPlate"));
    for sx in [-0.94, 0.94] {
        body_children.push(add_std(commands, meshes.add(Cylinder::new(0.045, 2.05)), mat_steel.clone(), Transform::from_xyz(sx, -0.06, -0.02).with_rotation(Quat::from_rotation_x(std::f32::consts::FRAC_PI_2)), "RockSlider"));
    }

    // 2. Sculpted main body panels (hood, fenders, doors, bed walls, tailgate).
    // Hood + power dome + intake scoop + racing stripe
    body_children.push(add_paint(commands, meshes.add(Cuboid::new(1.76, 0.34, 1.48)), mat_paint.clone(), Transform::from_xyz(0.0, 0.38, -1.52), "HoodBase"));
    body_children.push(add_paint(commands, meshes.add(Cuboid::new(0.92, 0.11, 1.24)), mat_paint.clone(), Transform::from_xyz(0.0, 0.58, -1.50).with_rotation(Quat::from_rotation_x(-0.04)), "HoodPowerDome"));
    body_children.push(add_std(commands, meshes.add(Cuboid::new(0.54, 0.09, 0.42)), mat_steel.clone(), Transform::from_xyz(0.0, 0.65, -1.42), "HoodScoop"));
    body_children.push(add_paint(commands, meshes.add(Cuboid::new(0.28, 0.015, 1.44)), mat_stripe.clone(), Transform::from_xyz(0.0, 0.642, -1.52), "HoodStripe"));

    // Lower doors & rocker panels
    body_children.push(add_paint(commands, meshes.add(Cuboid::new(1.80, 0.46, 1.62)), mat_paint.clone(), Transform::from_xyz(0.0, 0.28, -0.02), "CabLowerTub"));
    // Side stripe accents
    for sx in [-0.905, 0.905] {
        body_children.push(add_paint(commands, meshes.add(Cuboid::new(0.015, 0.10, 3.85)), mat_stripe.clone(), Transform::from_xyz(sx, 0.32, 0.0), "SideStripe"));
    }

    // Flared wide-body fender arches over all 4 wheel wells.
    for (i, offset) in cfg.wheel_offsets.iter().enumerate() {
        let sx = offset.x.signum();
        let arch_z = offset.z;
        body_children.push(add_std(commands, meshes.add(Cuboid::new(0.32, 0.09, 1.18)), mat_steel.clone(), Transform::from_xyz(sx * 0.99, 0.54, arch_z), &format!("FenderTop_{i}")));
        body_children.push(add_std(commands, meshes.add(Cuboid::new(0.30, 0.36, 0.12)), mat_steel.clone(), Transform::from_xyz(sx * 0.98, 0.36, arch_z - 0.56).with_rotation(Quat::from_rotation_x(0.32)), &format!("FenderFrontLip_{i}")));
        body_children.push(add_std(commands, meshes.add(Cuboid::new(0.30, 0.36, 0.12)), mat_steel.clone(), Transform::from_xyz(sx * 0.98, 0.36, arch_z + 0.56).with_rotation(Quat::from_rotation_x(-0.32)), &format!("FenderRearLip_{i}")));
    }

    // Rear pickup bed floor, walls, and tailgate.
    body_children.push(add_std(commands, meshes.add(Cuboid::new(1.56, 0.10, 1.56)), mat_steel.clone(), Transform::from_xyz(0.0, 0.18, 1.48), "BedFloor"));
    for sx in [-0.84, 0.84] {
        body_children.push(add_paint(commands, meshes.add(Cuboid::new(0.14, 0.50, 1.58)), mat_paint.clone(), Transform::from_xyz(sx, 0.44, 1.48), "BedSideWall"));
    }
    body_children.push(add_paint(commands, meshes.add(Cuboid::new(1.80, 0.50, 0.12)), mat_paint.clone(), Transform::from_xyz(0.0, 0.44, 2.24), "Tailgate"));

    // 3. Cabin pillars, roof, windshield, and expedition roof rack.
    body_children.push(add_paint(commands, meshes.add(Cuboid::new(1.54, 0.09, 1.38)), mat_paint.clone(), Transform::from_xyz(0.0, 1.18, 0.06), "CabinRoof"));
    body_children.push(add_paint(commands, meshes.add(Cuboid::new(0.28, 0.015, 1.34)), mat_stripe.clone(), Transform::from_xyz(0.0, 1.23, 0.06), "RoofStripe"));
    for sx in [-0.74, 0.74] {
        // Slanted A-pillars
        body_children.push(add_std(commands, meshes.add(Cuboid::new(0.08, 0.74, 0.09)), mat_cage.clone(), Transform::from_xyz(sx, 0.85, -0.72).with_rotation(Quat::from_rotation_x(-0.46)), "APillar"));
        // B-pillars
        body_children.push(add_std(commands, meshes.add(Cuboid::new(0.08, 0.68, 0.09)), mat_cage.clone(), Transform::from_xyz(sx, 0.84, 0.02), "BPillar"));
        // C-pillars
        body_children.push(add_std(commands, meshes.add(Cuboid::new(0.10, 0.70, 0.11)), mat_cage.clone(), Transform::from_xyz(sx, 0.84, 0.68), "CPillar"));
        // Rear chase rack diagonals descending into bed
        body_children.push(add_std(commands, meshes.add(Cylinder::new(0.042, 1.38)), mat_cage.clone(), Transform::from_xyz(sx * 0.96, 0.88, 1.30).with_rotation(Quat::from_rotation_x(0.84)), "BedCageDiag"));
    }
    // Cross-brace bar behind cabin
    body_children.push(add_std(commands, meshes.add(Cylinder::new(0.042, 1.48)), mat_cage.clone(), Transform::from_xyz(0.0, 0.88, 0.96).with_rotation(Quat::from_rotation_z(std::f32::consts::FRAC_PI_2)), "BedCageCross"));

    // Tinted laminated windshield & rear glass.
    body_children.push(add_std(commands, meshes.add(Cuboid::new(1.38, 0.66, 0.03)), mat_glass.clone(), Transform::from_xyz(0.0, 0.84, -0.70).with_rotation(Quat::from_rotation_x(-0.46)), "Windshield"));
    body_children.push(add_std(commands, meshes.add(Cuboid::new(1.36, 0.50, 0.03)), mat_glass.clone(), Transform::from_xyz(0.0, 0.88, 0.69), "RearGlass"));

    // Roof expedition rack + 5-pod HDR LED lightbar + amber markers.
    body_children.push(add_std(commands, meshes.add(Cuboid::new(1.36, 0.06, 1.02)), mat_steel.clone(), Transform::from_xyz(0.0, 1.28, 0.10), "RoofRack"));
    body_children.push(add_std(commands, meshes.add(Cuboid::new(1.16, 0.09, 0.12)), mat_steel.clone(), Transform::from_xyz(0.0, 1.31, -0.52), "LightbarHousing"));
    for px in [-0.44, -0.22, 0.0, 0.22, 0.44] {
        let pod = commands
            .spawn((
                PbrBundle {
                    mesh: meshes.add(Cuboid::new(0.16, 0.06, 0.04)),
                    material: mat_headlight.clone(),
                    transform: Transform::from_xyz(px, 1.31, -0.585),
                    ..default()
                },
                HeadlightLens,
                RenderLayers::layer(0),
            ))
            .id();
        body_children.push(pod);
    }
    for mx in [-0.58, 0.58] {
        body_children.push(add_std(commands, meshes.add(Cuboid::new(0.09, 0.05, 0.06)), mat_amber.clone(), Transform::from_xyz(mx, 1.25, -0.54), "RoofMarker"));
    }

    // Rear bed cargo: tilted full-size spare tire + twin red fuel jerrycans.
    body_children.push(add_std(commands, meshes.add(Torus::new(0.16, 0.28)), mat_rubber.clone(), Transform::from_xyz(0.0, 0.56, 1.56).with_rotation(Quat::from_rotation_x(-0.55)), "SpareTire"));
    body_children.push(add_std(commands, meshes.add(Cylinder::new(0.24, 0.12)), mat_rim.clone(), Transform::from_xyz(0.0, 0.56, 1.56).with_rotation(Quat::from_rotation_x(-0.55)), "SpareRim"));
    for jx in [-0.54, 0.54] {
        body_children.push(add_std(commands, meshes.add(Cuboid::new(0.20, 0.34, 0.30)), mat_jerrycan.clone(), Transform::from_xyz(jx, 0.42, 1.02), "Jerrycan"));
    }

    // 4. Visible cabin interior: dashboard, bucket seats, rotating steering wheel.
    body_children.push(add_std(commands, meshes.add(Cuboid::new(1.38, 0.28, 0.38)), mat_interior.clone(), Transform::from_xyz(0.0, 0.58, -0.54), "Dashboard"));
    for sx in [-0.36, 0.36] {
        body_children.push(add_std(commands, meshes.add(Cuboid::new(0.42, 0.10, 0.42)), mat_interior.clone(), Transform::from_xyz(sx, 0.34, 0.14), "SeatBase"));
        body_children.push(add_paint(commands, meshes.add(Cuboid::new(0.40, 0.52, 0.10)), mat_paint.clone(), Transform::from_xyz(sx, 0.62, 0.32).with_rotation(Quat::from_rotation_x(-0.18)), "SeatBack"));
    }
    let steer_wheel = commands
        .spawn((
            PbrBundle {
                mesh: meshes.add(Torus::new(0.024, 0.15)),
                material: mat_steel.clone(),
                transform: Transform::from_xyz(-0.36, 0.72, -0.34)
                    .with_rotation(Quat::from_rotation_x(0.42)),
                ..default()
            },
            SteeringWheelVisual,
            RenderLayers::layer(0),
            Name::new("SteeringWheel"),
        ))
        .id();
    body_children.push(steer_wheel);

    // 5. Front bullbar bumper, winch, tow shackles, recessed slatted grille, and headlights.
    body_children.push(add_std(commands, meshes.add(Cuboid::new(1.94, 0.24, 0.26)), mat_steel.clone(), Transform::from_xyz(0.0, 0.14, -2.32), "FrontBumper"));
    body_children.push(add_std(commands, meshes.add(Cuboid::new(0.48, 0.18, 0.22)), mat_skid.clone(), Transform::from_xyz(0.0, 0.24, -2.38), "WinchDrum"));
    // Bullbar loop
    body_children.push(add_std(commands, meshes.add(Cylinder::new(0.04, 1.06)), mat_cage.clone(), Transform::from_xyz(0.0, 0.62, -2.42).with_rotation(Quat::from_rotation_z(std::f32::consts::FRAC_PI_2)), "BullbarTop"));
    for sx in [-0.52, 0.52] {
        body_children.push(add_std(commands, meshes.add(Cylinder::new(0.04, 0.44)), mat_cage.clone(), Transform::from_xyz(sx, 0.42, -2.40).with_rotation(Quat::from_rotation_x(0.18)), "BullbarPost"));
        body_children.push(add_std(commands, meshes.add(Cuboid::new(0.09, 0.14, 0.08)), mat_caliper.clone(), Transform::from_xyz(sx * 0.9, 0.10, -2.48), "TowShackle"));
    }
    // Recessed grille backing + 4 chrome slats
    body_children.push(add_std(commands, meshes.add(Cuboid::new(1.12, 0.28, 0.05)), mat_steel.clone(), Transform::from_xyz(0.0, 0.38, -2.26), "GrilleBack"));
    for i in 0..4 {
        let gy = 0.28 + i as f32 * 0.068;
        body_children.push(add_std(commands, meshes.add(Cuboid::new(1.04, 0.022, 0.03)), mat_skid.clone(), Transform::from_xyz(0.0, gy, -2.285), "GrilleSlat"));
    }
    // Headlights (HDR lenses + real SpotLights)
    for sx in [-0.70, 0.70] {
        let lens = commands
            .spawn((
                PbrBundle {
                    mesh: meshes.add(Cuboid::new(0.28, 0.14, 0.05)),
                    material: mat_headlight.clone(),
                    transform: Transform::from_xyz(sx, 0.40, -2.28),
                    ..default()
                },
                HeadlightLens,
                RenderLayers::layer(0),
            ))
            .id();
        body_children.push(lens);
        let beam = commands
            .spawn((
                SpotLightBundle {
                    spot_light: SpotLight {
                        color: Color::rgb(1.0, 0.95, 0.84),
                        intensity: 1_800_000.0,
                        range: 62.0,
                        inner_angle: 0.28,
                        outer_angle: 0.56,
                        shadows_enabled: false,
                        ..default()
                    },
                    transform: Transform::from_xyz(sx, 0.42, -2.36)
                        .looking_to(Vec3::new(0.0, -0.09, -1.0), Vec3::Y),
                    ..default()
                },
                HeadlightBeam,
            ))
            .id();
        body_children.push(beam);
    }

    // 6. Rear bumper, glowing brake/tail lights, dual exhaust pipes, and HDR nitro flame cones.
    body_children.push(add_std(commands, meshes.add(Cuboid::new(1.94, 0.22, 0.24)), mat_steel.clone(), Transform::from_xyz(0.0, 0.16, 2.34), "RearBumper"));
    for sx in [-0.74, 0.74] {
        let tail = commands
            .spawn((
                PbrBundle {
                    mesh: meshes.add(Cuboid::new(0.26, 0.14, 0.05)),
                    material: mat_brake.clone(),
                    transform: Transform::from_xyz(sx, 0.48, 2.31),
                    ..default()
                },
                BrakeLightVisual,
                RenderLayers::layer(0),
            ))
            .id();
        body_children.push(tail);
    }
    // Dual exhaust pipes + nested HDR nitro exhaust flames (scaled up when boosting!)
    for (i, sx) in [-0.46_f32, 0.46_f32].iter().enumerate() {
        body_children.push(add_std(commands, meshes.add(Cylinder::new(0.068, 0.42)), mat_skid.clone(), Transform::from_xyz(*sx, 0.12, 2.38).with_rotation(Quat::from_rotation_x(std::f32::consts::FRAC_PI_2)), "ExhaustPipe"));
        let flame_outer = commands
            .spawn((
                PbrBundle {
                    mesh: meshes.add(build_cone_mesh(0.12, 1.05, 10)),
                    material: mat_nitro_outer.clone(),
                    transform: Transform::from_xyz(*sx, 0.12, 3.05)
                        .with_rotation(Quat::from_rotation_x(std::f32::consts::FRAC_PI_2)),
                    visibility: Visibility::Hidden,
                    ..default()
                },
                NotShadowCaster,
                NotShadowReceiver,
                NitroFlameVisual {
                    phase_offset: i as f32 * 1.7,
                },
                RenderLayers::layer(0),
            ))
            .id();
        let flame_core = commands
            .spawn((
                PbrBundle {
                    mesh: meshes.add(build_cone_mesh(0.062, 0.68, 10)),
                    material: mat_nitro_core.clone(),
                    transform: Transform::from_xyz(*sx, 0.12, 2.86)
                        .with_rotation(Quat::from_rotation_x(std::f32::consts::FRAC_PI_2)),
                    visibility: Visibility::Hidden,
                    ..default()
                },
                NotShadowCaster,
                NotShadowReceiver,
                NitroFlameVisual {
                    phase_offset: i as f32 * 2.3 + 0.5,
                },
                RenderLayers::layer(0),
            ))
            .id();
        body_children.push(flame_outer);
        body_children.push(flame_core);
    }
    let nitro_light = commands
        .spawn((
            PointLightBundle {
                point_light: PointLight {
                    color: Color::rgb(0.28, 0.78, 1.0),
                    intensity: 0.0,
                    range: 14.0,
                    shadows_enabled: false,
                    ..default()
                },
                transform: Transform::from_xyz(0.0, 0.25, 2.95),
                ..default()
            },
            NitroGlowLight,
        ))
        .id();
    body_children.push(nitro_light);

    commands.entity(body_root).push_children(&body_children);

    // 7. Four articulated suspension corners: coilover strut + steering knuckle + spinning knobby tire/beadlock rim.
    let wheel_r = cfg.wheel_radius;
    let tread_mesh = meshes.add(Cuboid::new(0.41, 0.055, 0.105));
    let lug_count = 14u32;
    let spoke_mesh = meshes.add(Cuboid::new(0.06, 0.44, 0.055));

    let mut wheel_roots = Vec::with_capacity(4);
    for (i, offset) in cfg.wheel_offsets.iter().enumerate() {
        let sx = offset.x.signum();
        // Coilover shock strut anchored near upper fender down toward knuckle.
        let strut = commands
            .spawn((
                PbrBundle {
                    mesh: meshes.add(Cylinder::new(0.052, 0.48)),
                    material: mat_coil.clone(),
                    transform: Transform::from_xyz(sx * 0.76, 0.12, offset.z),
                    ..default()
                },
                CoiloverStrut { index: i },
                RenderLayers::layer(0),
            ))
            .id();
        commands.entity(body_root).push_children(&[strut]);

        let steer_pivot = commands
            .spawn((
                SpatialBundle {
                    transform: Transform::from_translation(Vec3::new(
                        offset.x,
                        offset.y - 0.22,
                        offset.z,
                    )),
                    ..default()
                },
                WheelSteerPivot { index: i },
                Name::new(format!("WheelPivot_{i}")),
            ))
            .id();

        // Non-spinning red brake caliper tucked inside rim.
        let caliper = add_std(
            commands,
            meshes.add(Cuboid::new(0.10, 0.16, 0.12)),
            mat_caliper.clone(),
            Transform::from_xyz(-sx * 0.08, 0.13, 0.10),
            "BrakeCaliper",
        );

        let spin_hub = commands
            .spawn((
                SpatialBundle::default(),
                WheelSpinHub { index: i },
                Name::new(format!("WheelSpin_{i}")),
            ))
            .id();

        let mut wheel_parts = vec![
            // Main rubber tire carcass
            add_std(
                commands,
                meshes.add(Cylinder::new(wheel_r * 0.94, 0.42)),
                mat_rubber.clone(),
                Transform::from_rotation(Quat::from_rotation_z(std::f32::consts::FRAC_PI_2)),
                "Tire",
            ),
            // Machined beadlock rim barrel + inner brake rotor
            add_std(
                commands,
                meshes.add(Cylinder::new(wheel_r * 0.56, 0.44)),
                mat_rim.clone(),
                Transform::from_rotation(Quat::from_rotation_z(std::f32::consts::FRAC_PI_2)),
                "Rim",
            ),
            // Center locking hubcap
            add_std(
                commands,
                meshes.add(Cylinder::new(0.10, 0.48)),
                mat_steel.clone(),
                Transform::from_rotation(Quat::from_rotation_z(std::f32::consts::FRAC_PI_2)),
                "HubCap",
            ),
        ];

        // 3 crossed spokes visible on outer wheel face.
        for s in 0..3 {
            let angle = s as f32 * (std::f32::consts::PI / 3.0);
            wheel_parts.push(add_std(
                commands,
                spoke_mesh.clone(),
                mat_steel.clone(),
                Transform::from_xyz(sx * 0.21, 0.0, 0.0).with_rotation(Quat::from_rotation_x(angle)),
                "RimSpoke",
            ));
        }

        // 14 raised knobby offroad tire tread lugs around circumference!
        for l in 0..lug_count {
            let a = (l as f32 / lug_count as f32) * std::f32::consts::TAU;
            let (sin_a, cos_a) = a.sin_cos();
            let pos = Vec3::new(0.0, sin_a * (wheel_r * 0.95), cos_a * (wheel_r * 0.95));
            let rot = Quat::from_rotation_x(-a);
            wheel_parts.push(add_std(
                commands,
                tread_mesh.clone(),
                mat_rubber.clone(),
                Transform::from_translation(pos).with_rotation(rot),
                "TreadLug",
            ));
        }

        commands.entity(spin_hub).push_children(&wheel_parts);
        commands.entity(steer_pivot).push_children(&[caliper, spin_hub]);
        wheel_roots.push(steer_pivot);
    }

    commands.entity(vehicle_entity).insert(VehicleVisualRoot);
    commands.entity(vehicle_entity).push_children(&[body_root]);
    commands.entity(vehicle_entity).push_children(&wheel_roots);
}

/// Spawns animated HDR campfires (logs, stone ring, flickering flame cones, warm light).
pub fn spawn_campfires(
    commands: &mut Commands,
    meshes: &mut ResMut<Assets<Mesh>>,
    materials: &mut ResMut<Assets<StandardMaterial>>,
    campfires: &[[f32; 3]],
) {
    if campfires.is_empty() {
        return;
    }
    let log_mat = materials.add(StandardMaterial {
        base_color: Color::rgb(0.22, 0.13, 0.07),
        perceptual_roughness: 0.92,
        ..default()
    });
    let stone_mat = materials.add(StandardMaterial {
        base_color: Color::rgb(0.36, 0.35, 0.33),
        perceptual_roughness: 0.94,
        ..default()
    });
    let flame_outer_mat = materials.add(StandardMaterial {
        base_color: Color::rgb(1.0, 0.45, 0.08),
        emissive: Color::rgb_linear(5.2, 1.45, 0.18), // blooms warmly
        unlit: true,
        alpha_mode: AlphaMode::Add,
        ..default()
    });
    let flame_core_mat = materials.add(StandardMaterial {
        base_color: Color::rgb(1.0, 0.88, 0.45),
        emissive: Color::rgb_linear(7.5, 4.8, 1.1),
        unlit: true,
        alpha_mode: AlphaMode::Add,
        ..default()
    });
    let log_mesh = meshes.add(Cylinder::new(0.11, 1.15));
    let stone_mesh = meshes.add(Cuboid::new(0.34, 0.20, 0.26));
    let flame_mesh = meshes.add(build_cone_mesh(0.34, 1.05, 10));

    for (idx, pos) in campfires.iter().enumerate() {
        let base = Vec3::from_array(*pos);
        // Stone fire ring
        for s in 0..8 {
            let a = s as f32 * (std::f32::consts::TAU / 8.0);
            let sp = base + Vec3::new(a.cos() * 0.72, 0.09, a.sin() * 0.72);
            commands.spawn((
                PbrBundle {
                    mesh: stone_mesh.clone(),
                    material: stone_mat.clone(),
                    transform: Transform::from_translation(sp).with_rotation(Quat::from_rotation_y(-a)),
                    ..default()
                },
                RenderLayers::layer(0),
            ));
        }
        // Crossed logs
        for a in [0.0_f32, 1.05, 2.1] {
            commands.spawn((
                PbrBundle {
                    mesh: log_mesh.clone(),
                    material: log_mat.clone(),
                    transform: Transform::from_translation(base + Vec3::Y * 0.18)
                        .with_rotation(Quat::from_rotation_y(a) * Quat::from_rotation_z(1.22)),
                    ..default()
                },
                RenderLayers::layer(0),
            ));
        }
        // Layered flickering flames
        for (layer, (mat, scale, y_off)) in [
            (flame_outer_mat.clone(), Vec3::new(1.0, 1.15, 1.0), 0.62),
            (flame_outer_mat.clone(), Vec3::new(0.75, 0.90, 0.75), 0.52),
            (flame_core_mat.clone(), Vec3::new(0.48, 0.72, 0.48), 0.46),
        ]
        .into_iter()
        .enumerate()
        {
            commands.spawn((
                PbrBundle {
                    mesh: flame_mesh.clone(),
                    material: mat,
                    transform: Transform::from_translation(base + Vec3::Y * y_off).with_scale(scale),
                    ..default()
                },
                NotShadowCaster,
                NotShadowReceiver,
                CampfireFlame {
                    phase: idx as f32 * 2.1 + layer as f32 * 1.3,
                    base_scale: scale,
                },
                RenderLayers::layer(0),
            ));
        }
        commands.spawn((
            PointLightBundle {
                point_light: PointLight {
                    color: Color::rgb(1.0, 0.56, 0.18),
                    intensity: 420_000.0,
                    range: 20.0,
                    shadows_enabled: false,
                    ..default()
                },
                transform: Transform::from_translation(base + Vec3::Y * 1.05),
                ..default()
            },
            CampfireLight {
                phase: idx as f32 * 3.1,
                base_intensity: 420_000.0,
            },
        ));
    }
}

/// Spawns glowing checkpoint beacon pairs around the trail loop (active next
/// checkpoint pulses vivid cyan-amber so sightlines are unmistakable).
pub fn spawn_checkpoint_gates(
    commands: &mut Commands,
    meshes: &mut ResMut<Assets<Mesh>>,
    materials: &mut ResMut<Assets<StandardMaterial>>,
    checkpoints: &[CheckpointDescriptor],
) {
    let post_mesh = meshes.add(Cylinder::new(0.16, 4.4));
    let beacon_mesh = meshes.add(Sphere::new(0.32));
    let post_mat = materials.add(StandardMaterial {
        base_color: Color::rgb(0.92, 0.90, 0.85),
        perceptual_roughness: 0.45,
        ..default()
    });
    for (idx, cp) in checkpoints.iter().enumerate() {
        let beacon_mat = materials.add(StandardMaterial {
            base_color: Color::rgb(1.0, 0.55, 0.12),
            emissive: Color::rgb_linear(0.5, 0.2, 0.05),
            unlit: true,
            ..default()
        });
        let yaw = cp.yaw_deg.to_radians();
        let right = Quat::from_rotation_y(yaw) * Vec3::X;
        let base = Vec3::from_array(cp.position);
        let spread = (cp.radius * 0.62).clamp(4.2, 7.0);
        for side in [-1.0_f32, 1.0_f32] {
            let p = base + right * (side * spread);
            commands.spawn((
                PbrBundle {
                    mesh: post_mesh.clone(),
                    material: post_mat.clone(),
                    transform: Transform::from_translation(p + Vec3::Y * 2.0),
                    ..default()
                },
                RenderLayers::layer(0),
            ));
            commands.spawn((
                PbrBundle {
                    mesh: beacon_mesh.clone(),
                    material: beacon_mat.clone(),
                    transform: Transform::from_translation(p + Vec3::Y * 4.45),
                    ..default()
                },
                NotShadowCaster,
                NotShadowReceiver,
                CheckpointGateVisual { index: idx },
                RenderLayers::layer(0),
            ));
        }
    }
}

/// Initializes the zero-allocation shared-handle particle pool for dirt/mud/water/nitro/embers.
pub fn init_trail_particles(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut assets: ResMut<TrailParticleAssets>,
) {
    let mesh = meshes.add(Cuboid::new(0.26, 0.26, 0.26));
    assets.dirt_mat = materials.add(StandardMaterial {
        base_color: Color::rgba(0.46, 0.35, 0.23, 0.80),
        perceptual_roughness: 0.95,
        alpha_mode: AlphaMode::Blend,
        ..default()
    });
    assets.mud_mat = materials.add(StandardMaterial {
        base_color: Color::rgba(0.14, 0.10, 0.06, 0.92),
        perceptual_roughness: 0.25,
        alpha_mode: AlphaMode::Blend,
        ..default()
    });
    assets.water_mat = materials.add(StandardMaterial {
        base_color: Color::rgba(0.76, 0.92, 0.98, 0.82),
        emissive: Color::rgb_linear(0.22, 0.38, 0.46),
        perceptual_roughness: 0.2,
        alpha_mode: AlphaMode::Blend,
        ..default()
    });
    assets.nitro_mat = materials.add(StandardMaterial {
        base_color: Color::rgba(0.42, 0.88, 1.0, 0.95),
        emissive: Color::rgb_linear(3.4, 5.2, 8.0),
        unlit: true,
        alpha_mode: AlphaMode::Add,
        ..default()
    });
    assets.ember_mat = materials.add(StandardMaterial {
        base_color: Color::rgb(1.0, 0.64, 0.18),
        emissive: Color::rgb_linear(6.5, 2.2, 0.3),
        unlit: true,
        ..default()
    });
    assets.smoke_mat = materials.add(StandardMaterial {
        base_color: Color::rgba(0.45, 0.45, 0.48, 0.42),
        perceptual_roughness: 1.0,
        alpha_mode: AlphaMode::Blend,
        ..default()
    });

    assets.entities.clear();
    for _ in 0..PARTICLE_POOL_SIZE {
        let e = commands
            .spawn((
                PbrBundle {
                    mesh: mesh.clone(),
                    material: assets.dirt_mat.clone(),
                    visibility: Visibility::Hidden,
                    ..default()
                },
                NotShadowCaster,
                NotShadowReceiver,
                TrailParticle {
                    velocity: Vec3::ZERO,
                    age: 0.0,
                    max_age: 0.0,
                    base_scale: 1.0,
                },
                RenderLayers::layer(0),
            ))
            .id();
        assets.entities.push(e);
    }
}

#[allow(clippy::too_many_arguments)]
fn sys_sync_vehicle_rig(
    time: Res<Time>,
    vehicle: Query<(&Transform3D, &VehicleState, &VehicleConfig), With<VehicleVisualRoot>>,
    mut steer_pivots: Query<(&WheelSteerPivot, &mut Transform), (Without<WheelSpinHub>, Without<CoiloverStrut>, Without<SteeringWheelVisual>, Without<NitroFlameVisual>)>,
    mut spin_hubs: Query<(&WheelSpinHub, &mut Transform), (Without<WheelSteerPivot>, Without<CoiloverStrut>, Without<SteeringWheelVisual>, Without<NitroFlameVisual>)>,
    mut struts: Query<(&CoiloverStrut, &mut Transform), (Without<WheelSteerPivot>, Without<WheelSpinHub>, Without<SteeringWheelVisual>, Without<NitroFlameVisual>)>,
    mut steer_wheel: Query<&mut Transform, (With<SteeringWheelVisual>, Without<WheelSteerPivot>, Without<WheelSpinHub>, Without<CoiloverStrut>, Without<NitroFlameVisual>)>,
    mut nitro_flames: Query<(&NitroFlameVisual, &mut Visibility, &mut Transform), (Without<WheelSteerPivot>, Without<WheelSpinHub>, Without<CoiloverStrut>, Without<SteeringWheelVisual>)>,
    mut nitro_lights: Query<&mut PointLight, With<NitroGlowLight>>,
    mut headlights: Query<&mut Visibility, (With<HeadlightBeam>, Without<NitroFlameVisual>)>,
    lens_query: Query<&Handle<StandardMaterial>, With<HeadlightLens>>,
    brake_query: Query<&Handle<StandardMaterial>, With<BrakeLightVisual>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let Ok((_tf, state, cfg)) = vehicle.get_single() else { return };
    let t = time.elapsed_seconds();

    for (pivot, mut p_tf) in &mut steer_pivots {
        let base = cfg.wheel_offsets[pivot.index];
        // Map suspension compression [0..1] into visible vertical wheel travel.
        let travel = -cfg.rest_length * (1.0 - state.wheel_compression[pivot.index]) * 0.55;
        p_tf.translation = Vec3::new(base.x, base.y + travel, base.z);
        p_tf.rotation = if pivot.index < 2 {
            Quat::from_rotation_y(state.wheel_steer_angles[pivot.index])
        } else {
            Quat::IDENTITY
        };
    }
    for (hub, mut h_tf) in &mut spin_hubs {
        h_tf.rotation = Quat::from_rotation_x(state.wheel_spin[hub.index]);
    }
    for (strut, mut s_tf) in &mut struts {
        let comp = state.wheel_compression[strut.index].clamp(0.0, 1.0);
        s_tf.scale.y = (1.15 - comp * 0.42).clamp(0.55, 1.25);
    }
    for mut sw in &mut steer_wheel {
        sw.rotation = Quat::from_rotation_x(0.42) * Quat::from_rotation_y(-state.steer_angle * 3.8);
    }

    // Headlight beam & lens intensity toggle.
    let beam_vis = if state.lights_on {
        Visibility::Visible
    } else {
        Visibility::Hidden
    };
    for mut v in &mut headlights {
        if *v != beam_vis {
            *v = beam_vis;
        }
    }
    for handle in &lens_query {
        if let Some(mat) = materials.get_mut(handle) {
            mat.emissive = if state.lights_on {
                Color::rgb_linear(3.6, 3.2, 2.2)
            } else {
                Color::BLACK
            };
        }
    }

    // Dynamic HDR brake/tail light bloom.
    for handle in &brake_query {
        if let Some(mat) = materials.get_mut(handle) {
            mat.emissive = if state.braking {
                Color::rgb_linear(6.8, 0.25, 0.12)
            } else {
                Color::rgb_linear(0.55, 0.02, 0.02)
            };
        }
    }

    // Animated HDR nitro flame cones + exhaust glow light.
    let flame_vis = if state.nitro_active {
        Visibility::Visible
    } else {
        Visibility::Hidden
    };
    for (flame, mut v, mut f_tf) in &mut nitro_flames {
        if *v != flame_vis {
            *v = flame_vis;
        }
        if state.nitro_active {
            let flicker = 0.85 + 0.35 * ((t * 42.0 + flame.phase_offset).sin() * 0.5 + 0.5);
            f_tf.scale = Vec3::new(0.85 + 0.22 * flicker, 0.75 + 0.95 * flicker, 0.85 + 0.22 * flicker);
        }
    }
    for mut light in &mut nitro_lights {
        light.intensity = if state.nitro_active {
            360_000.0 + (t * 50.0).sin() * 90_000.0
        } else {
            0.0
        };
    }
}

fn sys_animate_campfires(
    time: Res<Time>,
    mut flames: Query<(&CampfireFlame, &mut Transform)>,
    mut lights: Query<(&CampfireLight, &mut PointLight)>,
) {
    let t = time.elapsed_seconds();
    for (flame, mut tf) in &mut flames {
        let f1 = (t * 9.5 + flame.phase).sin() * 0.12;
        let f2 = (t * 17.3 + flame.phase * 1.7).cos() * 0.08;
        tf.scale = Vec3::new(
            flame.base_scale.x * (1.0 + f2),
            flame.base_scale.y * (1.0 + f1 + f2 * 0.6),
            flame.base_scale.z * (1.0 - f2 * 0.5),
        );
    }
    for (light_info, mut light) in &mut lights {
        let flick = (t * 11.2 + light_info.phase).sin() * 0.12
            + (t * 21.7 + light_info.phase).cos() * 0.07;
        light.intensity = light_info.base_intensity * (1.0 + flick);
    }
}

fn sys_animate_checkpoints(
    time: Res<Time>,
    vehicle: Query<&VehicleState, With<VehicleVisualRoot>>,
    gates: Query<(&CheckpointGateVisual, &Handle<StandardMaterial>)>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let Ok(state) = vehicle.get_single() else { return };
    let pulse = 0.72 + 0.28 * (time.elapsed_seconds() * 5.2).sin();
    for (gate, mat_handle) in &gates {
        if let Some(mat) = materials.get_mut(mat_handle) {
            if gate.index == state.next_checkpoint {
                mat.base_color = Color::rgb(0.20, 0.96, 1.0);
                mat.emissive = Color::rgb_linear(0.9 * pulse, 3.8 * pulse, 5.2 * pulse);
            } else {
                mat.base_color = Color::rgb(0.95, 0.55, 0.14);
                mat.emissive = Color::rgb_linear(0.55, 0.22, 0.04);
            }
        }
    }
}

fn sys_update_trail_particles(
    time: Res<Time>,
    mut assets: ResMut<TrailParticleAssets>,
    vehicle: Query<(&Transform3D, &VehicleState), With<VehicleVisualRoot>>,
    campfires: Query<&Transform, (With<CampfireLight>, Without<TrailParticle>)>,
    mut particles: Query<(&mut TrailParticle, &mut Transform, &mut Visibility, &mut Handle<StandardMaterial>)>,
) {
    if assets.entities.is_empty() {
        return;
    }
    let dt = time.delta_seconds().min(0.05);
    let t = time.elapsed_seconds();

    // Advance active particles.
    for (mut p, mut tf, mut vis, _) in &mut particles {
        if p.max_age <= 0.0 {
            continue;
        }
        p.age += dt;
        if p.age >= p.max_age {
            p.max_age = 0.0;
            *vis = Visibility::Hidden;
            continue;
        }
        tf.translation += p.velocity * dt;
        p.velocity.y -= 5.2 * dt; // subtle gravity on mud/water/dirt
        let life = p.age / p.max_age;
        let s = p.base_scale * (1.0 + life * 1.15) * (1.0 - life * life);
        tf.scale = Vec3::splat(s.max(0.05));
    }

    // Spawn wheel spray (water/mud/dirt), nitro sparks, and campfire embers.
    assets.spawn_accum += dt;
    if assets.spawn_accum < 0.032 {
        return;
    }
    assets.spawn_accum = 0.0;

    let water_mat = assets.water_mat.clone();
    let mud_mat = assets.mud_mat.clone();
    let dirt_mat = assets.dirt_mat.clone();
    let nitro_mat = assets.nitro_mat.clone();
    let ember_mat = assets.ember_mat.clone();
    let smoke_mat = assets.smoke_mat.clone();
    let entities_len = assets.entities.len();
    let mut cursor = assets.cursor;

    let mut spawn = |pos: Vec3, vel: Vec3, max_age: f32, scale: f32, mat: Handle<StandardMaterial>| {
        let idx = cursor % entities_len;
        cursor += 1;
        let entity = assets.entities[idx];
        if let Ok((mut p, mut tf, mut vis, mut m)) = particles.get_mut(entity) {
            p.velocity = vel;
            p.age = 0.0;
            p.max_age = max_age;
            p.base_scale = scale;
            tf.translation = pos;
            tf.scale = Vec3::splat(scale);
            *m = mat;
            *vis = Visibility::Visible;
        }
    };

    if let Ok((v_tf, state)) = vehicle.get_single() {
        let rot = Quat::from_xyzw(v_tf.rotation.x, v_tf.rotation.y, v_tf.rotation.z, v_tf.rotation.w);
        let back = rot * Vec3::Z;
        if state.speed_mps > 2.8 || state.lateral_slip > 1.8 {
            // Per-wheel spray driven by actual tire surface & slip intensity.
            for i in 0..4usize {
                if !state.wheel_contact[i] {
                    continue;
                }
                let slip_mag = state.wheel_slip_ratio[i].abs() + state.wheel_slip_angle[i].abs() * 1.4;
                // Front tires kick spray on water/mud or strong slides; rear tires kick whenever moving.
                if i < 2 && state.wheel_surface[i] != WheelSurface::Water && state.wheel_surface[i] != WheelSurface::Mud && slip_mag < 0.38 {
                    continue;
                }
                let cp_raw = state.wheel_contact_points[i];
                let cp = Vec3::new(cp_raw.x, cp_raw.y, cp_raw.z);
                let jitter = ((t * 37.0 + i as f32 * 4.3).sin()) * 0.65;
                let (mat, up_vel, scale) = match state.wheel_surface[i] {
                    WheelSurface::Water => (
                        water_mat.clone(),
                        3.4 + state.speed_mps * 0.11 + slip_mag * 1.2,
                        1.25 + slip_mag.min(0.8) * 0.35,
                    ),
                    WheelSurface::Mud => (
                        mud_mat.clone(),
                        2.6 + state.speed_mps * 0.08 + slip_mag * 1.1,
                        1.0 + slip_mag.min(0.8) * 0.30,
                    ),
                    WheelSurface::Gravel => (
                        dirt_mat.clone(),
                        1.8 + state.lateral_slip * 0.24 + slip_mag * 0.85,
                        0.95 + slip_mag.min(0.8) * 0.25,
                    ),
                    WheelSurface::Rock => (
                        smoke_mat.clone(),
                        1.4 + slip_mag * 0.9,
                        0.82,
                    ),
                    WheelSurface::Wood => {
                        if slip_mag < 0.45 {
                            continue;
                        }
                        (smoke_mat.clone(), 1.1 + slip_mag * 0.6, 0.72)
                    }
                    _ => (
                        dirt_mat.clone(),
                        1.5 + state.lateral_slip * 0.22 + slip_mag * 0.75,
                        0.88 + slip_mag.min(0.8) * 0.25,
                    ),
                };
                spawn(
                    cp + Vec3::Y * 0.18,
                    back * (1.2 + state.speed_mps * 0.14 + slip_mag * 1.8)
                        + Vec3::new(jitter, up_vel, jitter * 0.5),
                    0.46,
                    scale,
                    mat,
                );
            }
        }
        if state.nitro_active {
            let v_pos = Vec3::new(v_tf.translation.x, v_tf.translation.y, v_tf.translation.z);
            let side = ((t * 60.0).sin() > 0.0) as i32 as f32 * 0.92 - 0.46;
            let pipe = v_pos + rot * Vec3::new(side, 0.12, 2.75);
            spawn(
                pipe,
                back * 10.5 + Vec3::new((t * 91.0).sin() * 1.4, 0.6, (t * 53.0).cos() * 1.4),
                0.22,
                0.52,
                nitro_mat.clone(),
            );
        }
    }

    // Rising glowing ember / soft smoke wisp above each campfire.
    for (ci, fire_tf) in campfires.iter().enumerate() {
        let sway_x = (t * 3.1 + ci as f32 * 2.0).sin() * 0.45;
        let sway_z = (t * 2.3 + ci as f32 * 1.3).cos() * 0.45;
        if ((t * 10.0) as usize + ci) % 2 == 0 {
            spawn(
                fire_tf.translation + Vec3::new(sway_x * 0.3, 0.1, sway_z * 0.3),
                Vec3::new(sway_x, 5.2, sway_z),
                0.75,
                0.35,
                ember_mat.clone(),
            );
        } else {
            spawn(
                fire_tf.translation + Vec3::new(sway_x * 0.4, 0.6, sway_z * 0.4),
                Vec3::new(sway_x * 0.7, 6.2, sway_z * 0.7),
                1.05,
                1.25,
                smoke_mat.clone(),
            );
        }
    }
    assets.cursor = cursor;
}
