//! Legacy `.fpsmesh` compatibility tests (no importer feature required).
//!
//! The v1/v2 payload layouts are mirrored locally so the test independently
//! verifies the runtime migration path rather than calling encoder helpers.

use fps_asset_pipeline::format::{
    AlphaMode, Bounds, CollisionProxy, FpsMesh, MeshLod, MeshMaterial, MeshSocket, MeshVertex,
    SourceInfo, Submesh, FORMAT_VERSION, FORMAT_VERSION_V1, FORMAT_VERSION_V2, MAGIC,
};
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
struct MeshVertexV1 {
    position: [f32; 3],
    normal: [f32; 3],
    uv: [f32; 2],
    color: [f32; 4],
}

#[derive(Serialize, Deserialize)]
struct MeshLodV1 {
    level: u8,
    screen_ratio: f32,
    vertices: Vec<MeshVertexV1>,
    indices: Vec<u32>,
    submeshes: Vec<Submesh>,
}

#[derive(Serialize, Deserialize)]
struct MeshMaterialV1 {
    name: String,
    base_color: [f32; 4],
    metallic: f32,
    roughness: f32,
    emissive: [f32; 3],
    alpha: AlphaMode,
    double_sided: bool,
    base_color_texture: Option<String>,
    orm_texture: Option<String>,
    normal_texture: Option<String>,
    emissive_texture: Option<String>,
}

#[derive(Serialize, Deserialize)]
struct FpsMeshV1 {
    name: String,
    bounds: Bounds,
    materials: Vec<MeshMaterialV1>,
    lods: Vec<MeshLodV1>,
    collision: CollisionProxy,
    source: SourceInfo,
}

#[derive(Serialize, Deserialize)]
struct FpsMeshV2 {
    name: String,
    bounds: Bounds,
    materials: Vec<MeshMaterial>,
    lods: Vec<MeshLod>,
    collision: CollisionProxy,
    sockets: Vec<MeshSocket>,
    cook_options_hash: u64,
    source: SourceInfo,
}

fn file_bytes(version: u32, payload: &[u8]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(8 + payload.len());
    bytes.extend_from_slice(&MAGIC);
    bytes.extend_from_slice(&version.to_le_bytes());
    bytes.extend_from_slice(payload);
    bytes
}

fn quad_bounds() -> Bounds {
    Bounds {
        min: [0.0, 0.0, 0.0],
        max: [1.0, 1.0, 0.0],
    }
}

fn triangle_indices() -> Vec<u32> {
    vec![0, 1, 2]
}

fn triangle_submeshes() -> Vec<Submesh> {
    vec![Submesh {
        material: 0,
        first_index: 0,
        index_count: 3,
    }]
}

fn triangle_collision() -> CollisionProxy {
    CollisionProxy::Trimesh {
        vertices: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        indices: triangle_indices(),
    }
}

fn source() -> SourceInfo {
    SourceInfo {
        importer: "legacy-test".into(),
        source: "fixture".into(),
        checksum: 42,
        generated_by: "test".into(),
    }
}

#[test]
fn decodes_v1_payload_and_generates_tangents() {
    let old = FpsMeshV1 {
        name: "legacy_v1".into(),
        bounds: quad_bounds(),
        materials: vec![MeshMaterialV1 {
            name: "paint".into(),
            base_color: [0.7, 0.3, 0.2, 1.0],
            metallic: 0.1,
            roughness: 0.5,
            emissive: [0.0, 0.0, 0.0],
            alpha: AlphaMode::Opaque,
            double_sided: true,
            base_color_texture: None,
            orm_texture: None,
            normal_texture: None,
            emissive_texture: None,
        }],
        lods: vec![MeshLodV1 {
            level: 0,
            screen_ratio: 1.0,
            vertices: vec![
                MeshVertexV1 {
                    position: [0.0, 0.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 0.0],
                    color: [1.0, 1.0, 1.0, 1.0],
                },
                MeshVertexV1 {
                    position: [1.0, 0.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [1.0, 0.0],
                    color: [1.0, 1.0, 1.0, 1.0],
                },
                MeshVertexV1 {
                    position: [0.0, 1.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 1.0],
                    color: [1.0, 1.0, 1.0, 1.0],
                },
            ],
            indices: triangle_indices(),
            submeshes: triangle_submeshes(),
        }],
        collision: triangle_collision(),
        source: source(),
    };
    let bytes = file_bytes(
        FORMAT_VERSION_V1,
        &bincode::serialize(&old).expect("serialize v1 mirror"),
    );
    let mesh = FpsMesh::from_bytes(&bytes).expect("decode v1 payload");
    assert_eq!(mesh.name, "legacy_v1");
    assert_eq!(mesh.lods.len(), 1);
    assert_eq!(mesh.materials.len(), 1);
    assert_eq!(mesh.materials[0].normal_scale, 1.0);
    assert_eq!(mesh.materials[0].occlusion_strength, 1.0);
    assert!(mesh.materials[0].double_sided);
    assert!(mesh.sockets.is_empty());
    assert_eq!(mesh.cook_options_hash, 0);
    assert!(mesh.baked_lighting.is_none());
    for vertex in &mesh.lods[0].vertices {
        let tangent = vertex.tangent;
        let len = (tangent[0] * tangent[0] + tangent[1] * tangent[1] + tangent[2] * tangent[2]).sqrt();
        assert!((len - 1.0).abs() < 1e-4, "tangent not generated: {tangent:?}");
        assert!(tangent[3] == 1.0 || tangent[3] == -1.0, "bad handedness: {tangent:?}");
    }
    assert_eq!(mesh.lods[0].vertices[0].uv, [0.0, 0.0]);
    // Re-saving migrates to the current version.
    let migrated = mesh.to_bytes().unwrap();
    assert_eq!(
        u32::from_le_bytes(migrated[4..8].try_into().unwrap()),
        FORMAT_VERSION
    );
}

#[test]
fn decodes_v2_payload_preserving_tangents_sockets_and_hash() {
    let tangent = [0.0, 1.0, 0.0, -1.0];
    let old = FpsMeshV2 {
        name: "legacy_v2".into(),
        bounds: quad_bounds(),
        materials: vec![MeshMaterial {
            name: "metal".into(),
            base_color: [0.5, 0.6, 0.7, 1.0],
            metallic: 0.9,
            roughness: 0.2,
            normal_scale: 0.65,
            occlusion_strength: 0.45,
            emissive: [0.0, 0.0, 0.0],
            alpha: AlphaMode::Opaque,
            double_sided: false,
            base_color_texture: Some("textures/metal_base.png".into()),
            orm_texture: None,
            normal_texture: None,
            emissive_texture: None,
        }],
        lods: vec![MeshLod {
            level: 0,
            screen_ratio: 1.0,
            vertices: vec![
                MeshVertex {
                    position: [0.0, 0.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    tangent,
                    uv: [0.0, 0.0],
                    color: [1.0, 1.0, 1.0, 1.0],
                },
                MeshVertex {
                    position: [1.0, 0.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    tangent,
                    uv: [1.0, 0.0],
                    color: [1.0, 1.0, 1.0, 1.0],
                },
                MeshVertex {
                    position: [0.0, 1.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    tangent,
                    uv: [0.0, 1.0],
                    color: [1.0, 1.0, 1.0, 1.0],
                },
            ],
            indices: triangle_indices(),
            submeshes: triangle_submeshes(),
        }],
        collision: triangle_collision(),
        sockets: vec![MeshSocket {
            name: "SOCKET_Muzzle".into(),
            position: [0.1, 0.2, 0.3],
            rotation: [0.0, 0.0, 0.0, 1.0],
            scale: [1.0, 1.0, 1.0],
        }],
        cook_options_hash: 0xDEAD_BEEF_CAFE_1234,
        source: source(),
    };
    let bytes = file_bytes(
        FORMAT_VERSION_V2,
        &bincode::serialize(&old).expect("serialize v2 mirror"),
    );
    let mesh = FpsMesh::from_bytes(&bytes).expect("decode v2 payload");
    assert_eq!(mesh.name, "legacy_v2");
    assert_eq!(mesh.cook_options_hash, 0xDEAD_BEEF_CAFE_1234);
    assert_eq!(mesh.sockets.len(), 1);
    assert_eq!(mesh.sockets[0].name, "SOCKET_Muzzle");
    assert_eq!(mesh.materials[0].normal_scale, 0.65);
    assert_eq!(mesh.materials[0].occlusion_strength, 0.45);
    assert_eq!(mesh.materials[0].base_color_texture.as_deref(), Some("textures/metal_base.png"));
    // v2 tangents were already cooked; migration keeps them untouched.
    assert_eq!(mesh.lods[0].vertices[0].tangent, tangent);
    assert!(mesh.baked_lighting.is_none());
}

#[test]
fn current_version_roundtrip_and_malformed_files_are_rejected() {
    let mut mesh = FpsMesh {
        name: "current".into(),
        bounds: quad_bounds(),
        materials: vec![MeshMaterial::white("default")],
        lods: vec![MeshLod {
            level: 0,
            screen_ratio: 1.0,
            vertices: vec![
                MeshVertex::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
                MeshVertex::new([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
                MeshVertex::new([0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
            ],
            indices: triangle_indices(),
            submeshes: triangle_submeshes(),
        }],
        collision: triangle_collision(),
        sockets: vec![],
        cook_options_hash: 7,
        baked_lighting: None,
        format_version: FORMAT_VERSION,
        source: source(),
    };
    mesh.lods[0].vertices[1].uv = [1.0, 0.0];
    mesh.lods[0].vertices[2].uv = [0.0, 1.0];
    let bytes = mesh.to_bytes().unwrap();
    assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), FORMAT_VERSION);
    let decoded = FpsMesh::from_bytes(&bytes).unwrap();
    assert_eq!(decoded, mesh);

    // Unsupported future version.
    let bad_version = file_bytes(99, &bytes[8..]);
    let err = FpsMesh::from_bytes(&bad_version).unwrap_err().to_string();
    assert!(err.contains("unsupported .fpsmesh version 99"), "unexpected error: {err}");

    // Bad magic and truncated files.
    let mut bad_magic = bytes.clone();
    bad_magic[0] = b'X';
    assert!(FpsMesh::from_bytes(&bad_magic).is_err());
    assert!(FpsMesh::from_bytes(&bytes[..4]).is_err());
    assert!(FpsMesh::from_bytes(&bytes[..12]).is_err());
}
