//! Procedural demo asset used to exercise the pipeline and the runtime loader
//! without requiring Blender. It is a two-material ammunition crate with
//! planks, metal bands and corner feet.

use crate::format::{
    AlphaMode, Bounds, FORMAT_VERSION, FpsMesh, MeshLod, MeshMaterial, MeshSocket, MeshVertex,
    Result, SourceInfo, Submesh, hash_cook_options,
};
use crate::optimize::{
    collision_from_mesh, compute_bounds, generate_lod_chain, generate_tangents, weld,
};
use glam::Vec3;

#[derive(Default)]
struct Batch {
    vertices: Vec<MeshVertex>,
    indices: Vec<u32>,
}

impl Batch {
    /// Axis-aligned box with flat face normals and simple planar UVs.
    fn push_box(&mut self, center: [f32; 3], half: [f32; 3], tint: f32) {
        // (normal, 4 corners in CCW order seen from outside, 4 UVs)
        const FACES: [([f32; 3], [[f32; 3]; 4], [[f32; 2]; 4]); 6] = [
            // +X
            ([1.0, 0.0, 0.0], [[1.0, -1.0, -1.0], [1.0, 1.0, -1.0], [1.0, 1.0, 1.0], [1.0, -1.0, 1.0]], [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
            // -X
            ([-1.0, 0.0, 0.0], [[-1.0, -1.0, -1.0], [-1.0, -1.0, 1.0], [-1.0, 1.0, 1.0], [-1.0, 1.0, -1.0]], [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
            // +Y
            ([0.0, 1.0, 0.0], [[-1.0, 1.0, -1.0], [-1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, -1.0]], [[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]]),
            // -Y
            ([0.0, -1.0, 0.0], [[-1.0, -1.0, -1.0], [1.0, -1.0, -1.0], [1.0, -1.0, 1.0], [-1.0, -1.0, 1.0]], [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
            // +Z
            ([0.0, 0.0, 1.0], [[-1.0, -1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, 1.0], [-1.0, 1.0, 1.0]], [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
            // -Z
            ([0.0, 0.0, -1.0], [[-1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [1.0, 1.0, -1.0], [1.0, -1.0, -1.0]], [[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]]),
        ];

        for (normal, corners, uvs) in FACES {
            let base = self.vertices.len() as u32;
            for (corner, uv) in corners.into_iter().zip(uvs) {
                let local = Vec3::new(corner[0] * half[0], corner[1] * half[1], corner[2] * half[2]);
                let position = Vec3::from_array(center) + local;
                self.vertices.push(MeshVertex {
                    position: position.to_array(),
                    normal,
                    tangent: [1.0, 0.0, 0.0, 1.0],
                    uv,
                    color: [tint, tint, tint, 1.0],
                });
            }
            self.indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    }
}

fn crate_materials() -> Vec<MeshMaterial> {
    let mut wood = MeshMaterial::white("crate_wood");
    wood.base_color = [0.42, 0.36, 0.20, 1.0]; // olive drab
    wood.roughness = 0.78;
    wood.metallic = 0.0;
    wood.alpha = AlphaMode::Opaque;

    let mut metal = MeshMaterial::white("crate_metal");
    metal.base_color = [0.22, 0.24, 0.27, 1.0]; // gunmetal bands
    metal.roughness = 0.34;
    metal.metallic = 0.85;

    vec![wood, metal]
}

/// Generates the demo crate with `min_levels` LOD levels (including LOD0).
pub fn demo_crate(min_levels: usize, weld_epsilon: f32) -> Result<FpsMesh> {
    let mut wood = Batch::default();
    let mut metal = Batch::default();

    // Crate body + lid (origin at the bottom centre, so it sits on surfaces).
    wood.push_box([0.0, 0.27, 0.0], [0.45, 0.27, 0.32], 1.0);
    wood.push_box([0.0, 0.585, 0.0], [0.48, 0.045, 0.35], 1.08);

    // Plank slats on all four sides (front/back, left/right).
    for z in [-0.335, 0.335] {
        wood.push_box([0.0, 0.11, z], [0.42, 0.035, 0.018], 0.86);
        wood.push_box([0.0, 0.43, z], [0.42, 0.035, 0.018], 0.92);
    }
    for x in [-0.465, 0.465] {
        wood.push_box([x, 0.14, 0.0], [0.018, 0.035, 0.28], 0.86);
        wood.push_box([x, 0.40, 0.0], [0.018, 0.035, 0.28], 0.92);
    }

    // Metal reinforcement bands and lid straps.
    for x in [-0.25, 0.25] {
        for z in [-0.344, 0.344] {
            metal.push_box([x, 0.28, z], [0.038, 0.28, 0.012], 1.0);
        }
        metal.push_box([x, 0.638, 0.0], [0.038, 0.014, 0.36], 1.0);
    }
    // Corner feet.
    for x in [-0.41, 0.41] {
        for z in [-0.29, 0.29] {
            metal.push_box([x, 0.035, z], [0.055, 0.035, 0.055], 0.9);
        }
    }

    // Weld each material batch separately so dropped degenerate triangles
    // cannot shift indices across submesh boundaries.
    let (wood_vertices, wood_indices) = weld(&wood.vertices, &wood.indices, weld_epsilon);
    let (metal_vertices, metal_indices) = weld(&metal.vertices, &metal.indices, weld_epsilon);

    // Assemble LOD0 with two submeshes (wood, metal).
    let mut vertices = Vec::with_capacity(wood_vertices.len() + metal_vertices.len());
    let mut indices = Vec::new();
    let mut submeshes = Vec::new();

    vertices.extend_from_slice(&wood_vertices);
    indices.extend_from_slice(&wood_indices);
    submeshes.push(Submesh {
        material: 0,
        first_index: 0,
        index_count: wood_indices.len() as u32,
    });

    let metal_base = vertices.len() as u32;
    vertices.extend_from_slice(&metal_vertices);
    let metal_first = indices.len() as u32;
    indices.extend(metal_indices.iter().map(|index| index + metal_base));
    submeshes.push(Submesh {
        material: 1,
        first_index: metal_first,
        index_count: metal_indices.len() as u32,
    });

    generate_tangents(&mut vertices, &indices);

    let lod0 = MeshLod {
        level: 0,
        screen_ratio: 1.0,
        vertices,
        indices,
        submeshes,
    };

    let lods = generate_lod_chain(vec![lod0], min_levels)?;
    let bounds: Bounds = compute_bounds(&lods[0].vertices);
    let collision = collision_from_mesh(&lods[0], 20_000);
    let cook_options_hash = hash_cook_options(&[
        ("generator", "demo_crate".to_string()),
        ("min_lod_levels", min_levels.to_string()),
        ("weld_epsilon", format!("{weld_epsilon:.8}")),
        ("tangent_space", "mikk-lite-v1".to_string()),
    ]);

    Ok(FpsMesh {
        name: "demo_crate".to_string(),
        bounds,
        materials: crate_materials(),
        lods,
        collision,
        sockets: Vec::<MeshSocket>::new(),
        cook_options_hash,
        baked_lighting: None,
        format_version: FORMAT_VERSION,
        source: SourceInfo {
            importer: "procedural".into(),
            source: "tools/asset_pipeline::demo::demo_crate".into(),
            checksum: 0,
            generated_by: format!("fps_asset_pipeline {}", env!("CARGO_PKG_VERSION")),
        },
    })
}
