#![cfg(feature = "import-gltf")]
//! End-to-end glTF import test with a hand-authored embedded-buffer cube.

use fps_asset_pipeline::format::{CollisionProxy, FpsMesh};
use fps_asset_pipeline::gltf_import::{import_gltf, ImportOptions};
use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

fn base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] =
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity((bytes.len() + 2) / 3 * 4);
    for chunk in bytes.chunks(3) {
        let b = [
            chunk[0],
            chunk.get(1).copied().unwrap_or(0),
            chunk.get(2).copied().unwrap_or(0),
        ];
        let triple = (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2]);
        out.push(TABLE[(triple >> 18) as usize & 63] as char);
        out.push(TABLE[(triple >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 {
            TABLE[(triple >> 6) as usize & 63] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[triple as usize & 63] as char
        } else {
            '='
        });
    }
    out
}

fn cube_gltf() -> String {
    let positions: [[f32; 3]; 8] = [
        [-0.5, -0.5, -0.5],
        [0.5, -0.5, -0.5],
        [0.5, 0.5, -0.5],
        [-0.5, 0.5, -0.5],
        [-0.5, -0.5, 0.5],
        [0.5, -0.5, 0.5],
        [0.5, 0.5, 0.5],
        [-0.5, 0.5, 0.5],
    ];
    let indices: [u16; 36] = [
        0, 3, 2, 0, 2, 1, // -Z
        4, 5, 6, 4, 6, 7, // +Z
        0, 4, 7, 0, 7, 3, // -X
        1, 2, 6, 1, 6, 5, // +X
        0, 1, 5, 0, 5, 4, // -Y
        3, 7, 6, 3, 6, 2, // +Y
    ];
    let mut bytes = Vec::with_capacity(96 + 72);
    for position in positions {
        for component in position {
            bytes.extend_from_slice(&component.to_le_bytes());
        }
    }
    for index in indices {
        bytes.extend_from_slice(&index.to_le_bytes());
    }
    let uri = format!("data:application/octet-stream;base64,{}", base64(&bytes));

    format!(
        r#"{{
  "asset": {{ "version": "2.0", "generator": "fps test fixture" }},
  "scene": 0,
  "scenes": [ {{ "nodes": [0, 1, 2] }} ],
  "nodes": [
    {{ "name": "TestCrate_LOD0", "mesh": 0, "translation": [2.0, 0.0, 0.0] }},
    {{ "name": "UCX_TestCrate", "mesh": 1, "translation": [2.0, 0.0, 0.0] }},
    {{ "name": "TestCrate_LOD1", "mesh": 2, "translation": [2.0, 0.0, 0.0] }}
  ],
  "meshes": [
    {{ "name": "lod0", "primitives": [ {{ "attributes": {{ "POSITION": 0 }}, "indices": 1, "material": 0 }} ] }},
    {{ "name": "collision", "primitives": [ {{ "attributes": {{ "POSITION": 0 }}, "indices": 1 }} ] }},
    {{ "name": "lod1", "primitives": [ {{ "attributes": {{ "POSITION": 0 }}, "indices": 1, "material": 0 }} ] }}
  ],
  "materials": [
    {{
      "name": "paint",
      "pbrMetallicRoughness": {{
        "baseColorFactor": [0.8, 0.2, 0.1, 1.0],
        "metallicFactor": 0.3,
        "roughnessFactor": 0.6
      }},
      "doubleSided": true
    }}
  ],
  "accessors": [
    {{
      "bufferView": 0,
      "componentType": 5126,
      "count": 8,
      "type": "VEC3",
      "min": [-0.5, -0.5, -0.5],
      "max": [0.5, 0.5, 0.5]
    }},
    {{
      "bufferView": 1,
      "componentType": 5123,
      "count": 36,
      "type": "SCALAR"
    }}
  ],
  "bufferViews": [
    {{ "buffer": 0, "byteOffset": 0, "byteLength": 96, "target": 34962 }},
    {{ "buffer": 0, "byteOffset": 96, "byteLength": 72, "target": 34963 }}
  ],
  "buffers": [ {{ "byteLength": 168, "uri": "{uri}" }} ]
}}"#
    )
}

fn temp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "fps_asset_pipeline_test_{}_{}_{}",
        std::process::id(),
        label,
        nanos
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn imports_cube_with_lods_material_and_collision() {
    let dir = temp_dir("gltf");
    let input = dir.join("test_crate.gltf");
    fs::write(&input, cube_gltf()).unwrap();

    let out_dir = dir.join("cooked");
    let options = ImportOptions {
        min_lod_levels: 3,
        pack_orm: false,
        copy_textures: false,
        ..Default::default()
    };
    let report = import_gltf(&input, &out_dir, &options).unwrap();

    // Node translation baked in.
    assert!((report.mesh.bounds.min[0] - 1.5).abs() < 1e-4);
    assert!((report.mesh.bounds.max[0] - 2.5).abs() < 1e-4);

    // Authored LOD1 is preserved and LOD2 is generated.
    assert!(report.mesh.lods.len() >= 3);
    assert_eq!(report.mesh.lods[0].level, 0);
    assert_eq!(report.mesh.lods[1].level, 1);
    assert_eq!(report.mesh.lods[2].level, 2);
    assert!(report.mesh.lods[2].triangle_count() <= report.mesh.lods[0].triangle_count());

    // Material conversion.
    assert_eq!(report.mesh.materials.len(), 1);
    let material = &report.mesh.materials[0];
    assert_eq!(material.name, "paint");
    assert!((material.base_color[0] - 0.8).abs() < 1e-6);
    assert!((material.metallic - 0.3).abs() < 1e-6);
    assert!(material.double_sided);

    // Collision node produced a trimesh.
    assert!(matches!(
        report.mesh.collision,
        CollisionProxy::Trimesh { .. }
    ));

    // Files exist and round-trip through the runtime reader.
    assert!(report.mesh_path.exists());
    assert!(report.manifest_path.exists());
    let loaded = FpsMesh::load(&report.mesh_path).unwrap();
    assert_eq!(loaded.name, "test_crate");
    assert_eq!(loaded.lods.len(), report.mesh.lods.len());

    fs::remove_dir_all(&dir).ok();
}
