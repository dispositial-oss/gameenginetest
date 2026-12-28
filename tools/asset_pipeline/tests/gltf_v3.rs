#![cfg(feature = "import-gltf")]
//! glTF v3 pipeline features: cooked tangents, socket transforms, normal /
//! occlusion scales, ORM packing, KTX2 output, cook-option hashing and
//! deterministic re-cooks.

use fps_asset_pipeline::format::{CollisionProxy, FpsMesh};
use fps_asset_pipeline::gltf_import::{import_gltf, ImportOptions};
use fps_asset_pipeline::ktx2_writer::MipFilter;
use serde_json::json;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

fn temp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "fps_gltf_v3_test_{}_{}_{}",
        std::process::id(),
        label,
        nanos
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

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

fn png_bytes(r: u8, g: u8, b: u8) -> Vec<u8> {
    let mut img = image::RgbaImage::new(4, 4);
    for (x, y, pixel) in img.enumerate_pixels_mut() {
        *pixel = image::Rgba([
            r.saturating_add(x as u8 * 4),
            g.saturating_add(y as u8 * 4),
            b,
            255,
        ]);
    }
    let mut cursor = std::io::Cursor::new(Vec::new());
    image::DynamicImage::ImageRgba8(img)
        .write_to(&mut cursor, image::ImageFormat::Png)
        .unwrap();
    cursor.into_inner()
}

fn push_f32s(buf: &mut Vec<u8>, values: &[f32]) {
    for value in values {
        buf.extend_from_slice(&value.to_le_bytes());
    }
}

fn append_view(buf: &mut Vec<u8>, data: &[u8], target: Option<u32>) -> (usize, usize) {
    while buf.len() % 4 != 0 {
        buf.push(0);
    }
    let offset = buf.len();
    buf.extend_from_slice(data);
    let _ = target;
    (offset, data.len())
}

/// Builds a single-quad glTF with POSITION/NORMAL/TANGENT/TEXCOORD_0/COLOR_0,
/// an embedded PNG texture on every material slot, an authored LOD1, a
/// collision helper node and a SOCKET node. Returns (bytes, png_size).
fn quad_gltf(ktx2_note: &str) -> String {
    let positions: [f32; 12] = [
        -0.5, -0.5, 0.0, 0.5, -0.5, 0.0, 0.5, 0.5, 0.0, -0.5, 0.5, 0.0,
    ];
    let normals: [f32; 12] = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
    // Authored tangents deliberately differ from the cooked basis to prove
    // the importer runs the shared tangent generator (mikk-lite-v1).
    let authored_tangents: [f32; 16] = [
        0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0,
    ];
    let uvs: [f32; 8] = [0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0];
    let colors: [f32; 16] = [
        0.25, 0.5, 0.75, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0,
    ];
    let indices: [u16; 6] = [0, 1, 2, 0, 2, 3];

    let png = png_bytes(180, 90, 40);
    let png_len = png.len();

    let mut buffer = Vec::new();
    let mut views = Vec::new();
    let mut view = |name: &str, data: &[u8]| -> usize {
        let (offset, length) = append_view(&mut buffer, data, None);
        views.push(json!({
            "buffer": 0,
            "byteOffset": offset,
            "byteLength": length,
            "name": name,
        }));
        views.len() - 1
    };

    let mut raw = Vec::new();
    push_f32s(&mut raw, &positions);
    let pos_view = view("positions", &raw);
    let mut raw = Vec::new();
    push_f32s(&mut raw, &normals);
    let nrm_view = view("normals", &raw);
    let mut raw = Vec::new();
    push_f32s(&mut raw, &authored_tangents);
    let tan_view = view("tangents", &raw);
    let mut raw = Vec::new();
    push_f32s(&mut raw, &uvs);
    let uv_view = view("uvs", &raw);
    let mut raw = Vec::new();
    push_f32s(&mut raw, &colors);
    let col_view = view("colors", &raw);
    let mut raw = Vec::new();
    for index in indices {
        raw.extend_from_slice(&index.to_le_bytes());
    }
    let idx_view = view("indices", &raw);
    let img_view = view("paint-image", &png);

    let (min_x, max_x, min_y, max_y) = (-0.5f32, 0.5f32, -0.5f32, 0.5f32);
    let document = json!({
        "asset": { "version": "2.0", "generator": format!("fps test {ktx2_note}") },
        "scene": 0,
        "scenes": [ { "nodes": [0, 1, 2, 3] } ],
        "nodes": [
            { "name": "Hero_LOD0", "mesh": 0, "translation": [2.0, 0.0, 0.0] },
            { "name": "Hero_LOD1", "mesh": 0, "translation": [2.0, 0.0, 0.0] },
            { "name": "UCX_Hero", "mesh": 1, "translation": [2.0, 0.0, 0.0] },
            { "name": "SOCKET_Muzzle", "translation": [0.25, 0.5, 0.75] }
        ],
        "meshes": [
            {
                "name": "hero",
                "primitives": [{
                    "attributes": {
                        "POSITION": 0,
                        "NORMAL": 1,
                        "TANGENT": 2,
                        "TEXCOORD_0": 3,
                        "COLOR_0": 4
                    },
                    "indices": 5,
                    "material": 0
                }]
            },
            {
                "name": "hero_collision",
                "primitives": [{ "attributes": { "POSITION": 0 }, "indices": 5 }]
            }
        ],
        "materials": [{
            "name": "paint",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.8, 0.4, 0.2, 1.0],
                "baseColorTexture": { "index": 0 },
                "metallicFactor": 0.35,
                "roughnessFactor": 0.45,
                "metallicRoughnessTexture": { "index": 0 }
            },
            "normalTexture": { "index": 0, "scale": 0.7 },
            "occlusionTexture": { "index": 0, "strength": 0.4 },
            "emissiveTexture": { "index": 0 },
            "emissiveFactor": [0.1, 0.05, 0.0],
            "doubleSided": true
        }],
        "textures": [ { "source": 0, "sampler": 0 } ],
        "samplers": [ { "magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497 } ],
        "images": [ { "name": "paint", "bufferView": img_view, "mimeType": "image/png" } ],
        "accessors": [
            {
                "bufferView": pos_view, "componentType": 5126, "count": 4, "type": "VEC3",
                "min": [min_x, min_y, 0.0], "max": [max_x, max_y, 0.0]
            },
            { "bufferView": nrm_view, "componentType": 5126, "count": 4, "type": "VEC3" },
            { "bufferView": tan_view, "componentType": 5126, "count": 4, "type": "VEC4" },
            { "bufferView": uv_view, "componentType": 5126, "count": 4, "type": "VEC2" },
            { "bufferView": col_view, "componentType": 5126, "count": 4, "type": "VEC4" },
            { "bufferView": idx_view, "componentType": 5123, "count": 6, "type": "SCALAR" }
        ],
        "bufferViews": views,
        "buffers": [{
            "byteLength": buffer.len(),
            "uri": format!("data:application/octet-stream;base64,{}", base64(&buffer))
        }]
    });
    let _ = png_len;
    serde_json::to_string_pretty(&document).unwrap()
}

fn ktx2_header(path: &Path) -> (u32, u32) {
    let bytes = fs::read(path).unwrap();
    assert_eq!(
        &bytes[..12],
        &[0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A],
        "not a KTX2 file: {}",
        path.display()
    );
    let vk_format = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
    let level_count = u32::from_le_bytes(bytes[40..44].try_into().unwrap());
    let pixel_width = u32::from_le_bytes(bytes[20..24].try_into().unwrap());
    let pixel_height = u32::from_le_bytes(bytes[24..28].try_into().unwrap());
    assert_eq!((pixel_width, pixel_height), (4, 4));
    assert_eq!(level_count, 3, "4x4 should carry 3 mip levels");
    (vk_format, level_count)
}

#[test]
fn gltf_v3_cooks_tangents_scales_sockets_ktx2_and_deterministic_hash() {
    let dir = temp_dir("full");
    let input = dir.join("hero.gltf");
    fs::write(&input, quad_gltf("v3")).unwrap();

    let png_out = dir.join("png_out");
    let ktx_out = dir.join("ktx_out");
    let ktx_out_again = dir.join("ktx_out_again");

    let png_options = ImportOptions {
        min_lod_levels: 2,
        ktx2: false,
        ..Default::default()
    };
    let ktx_options = ImportOptions {
        min_lod_levels: 2,
        ktx2: true,
        ..Default::default()
    };

    let png_report = import_gltf(&input, &png_out, &png_options).unwrap();
    let ktx_report = import_gltf(&input, &ktx_out, &ktx_options).unwrap();
    let ktx_report_again = import_gltf(&input, &ktx_out_again, &ktx_options).unwrap();

    // Cook option hash reflects options and is deterministic.
    assert_ne!(png_report.mesh.cook_options_hash, 0);
    assert_ne!(
        png_report.mesh.cook_options_hash,
        ktx_report.mesh.cook_options_hash
    );
    assert_eq!(
        ktx_report.mesh.cook_options_hash,
        ktx_report_again.mesh.cook_options_hash
    );
    assert_eq!(
        fs::read(&ktx_report.mesh_path).unwrap(),
        fs::read(&ktx_report_again.mesh_path).unwrap(),
        "same source + options must cook to identical bytes"
    );

    // LODs, bounds and collision.
    let mesh = &ktx_report.mesh;
    assert_eq!(mesh.lods.len(), 2);
    assert_eq!(mesh.lods[0].level, 0);
    assert_eq!(mesh.lods[1].level, 1);
    assert!((mesh.bounds.min[0] - 1.5).abs() < 1e-5);
    assert!((mesh.bounds.max[0] - 2.5).abs() < 1e-5);
    assert!(matches!(mesh.collision, CollisionProxy::Trimesh { .. }));
    assert!(
        !ktx_report
            .warnings
            .iter()
            .any(|w| w.contains("no collision helper")),
        "collision should come from UCX_Hero: {:?}",
        ktx_report.warnings
    );

    // Socket recorded with its local transform.
    assert_eq!(mesh.sockets.len(), 1);
    assert_eq!(mesh.sockets[0].name, "Muzzle");
    assert_eq!(mesh.sockets[0].position, [0.25, 0.5, 0.75]);

    // Material factors/scales.
    assert_eq!(mesh.materials.len(), 1);
    let material = &mesh.materials[0];
    assert_eq!(material.name, "paint");
    assert!((material.normal_scale - 0.7).abs() < 1e-5);
    assert!((material.occlusion_strength - 0.4).abs() < 1e-5);
    assert!((material.metallic - 0.35).abs() < 1e-5);
    assert!((material.roughness - 0.45).abs() < 1e-5);
    assert!(material.double_sided);
    assert_eq!(material.alpha, fps_asset_pipeline::format::AlphaMode::Opaque);

    // KTX2 textures: correct roles, formats and mip chains.
    let base = material.base_color_texture.as_deref().expect("base texture");
    let normal = material.normal_texture.as_deref().expect("normal texture");
    let orm = material.orm_texture.as_deref().expect("ORM texture");
    let emissive = material.emissive_texture.as_deref().expect("emissive texture");
    for texture in [base, normal, orm, emissive] {
        assert!(texture.ends_with(".ktx2"), "got {texture}");
        assert!(ktx_out.join(texture).exists(), "missing {texture}");
    }
    let (base_format, _) = ktx2_header(&ktx_out.join(base));
    let (normal_format, _) = ktx2_header(&ktx_out.join(normal));
    let (orm_format, _) = ktx2_header(&ktx_out.join(orm));
    let (emissive_format, _) = ktx2_header(&ktx_out.join(emissive));
    assert_eq!(base_format, 43, "base color must be sRGB RGBA8");
    assert_eq!(emissive_format, 43, "emissive must be sRGB RGBA8");
    assert_eq!(normal_format, 37, "normal must be UNORM RGBA8");
    assert_eq!(orm_format, 37, "ORM must be UNORM RGBA8");
    let _ = MipFilter::NormalMap;

    // PNG output path keeps the same logical texture references as .png.
    let png_material = &png_report.mesh.materials[0];
    for texture in [
        png_material.base_color_texture.as_deref().unwrap(),
        png_material.normal_texture.as_deref().unwrap(),
        png_material.orm_texture.as_deref().unwrap(),
        png_material.emissive_texture.as_deref().unwrap(),
    ] {
        assert!(texture.ends_with(".png"), "got {texture}");
        assert!(png_out.join(texture).exists(), "missing {texture}");
    }

    // Vertex data: translation baked, colors preserved, tangents regenerated.
    let lod = &mesh.lods[0];
    let first = lod
        .vertices
        .iter()
        .find(|v| (v.position[0] - 1.5).abs() < 1e-5 && (v.position[1] + 0.5).abs() < 1e-5)
        .expect("translated corner vertex missing");
    assert!((first.color[0] - 0.25).abs() < 1e-5);
    assert!((first.color[1] - 0.5).abs() < 1e-5);
    assert!((first.color[2] - 0.75).abs() < 1e-5);
    for vertex in &lod.vertices {
        let t = vertex.tangent;
        let len = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
        assert!((len - 1.0).abs() < 1e-3, "tangent not unit: {t:?}");
        assert!(t[3] == 1.0 || t[3] == -1.0, "bad tangent handedness: {t:?}");
        let dot = t[0] * vertex.normal[0] + t[1] * vertex.normal[1] + t[2] * vertex.normal[2];
        assert!(dot.abs() < 1e-3, "tangent not orthogonal to normal: {t:?} / {:?}", vertex.normal);
        assert_eq!(
            t,
            [0.0, 1.0, 0.0, -1.0],
            "authored glTF tangent should be preserved by default"
        );
    }
    assert!(mesh.baked_lighting.is_none());

    // Opt-in `--recompute-tangents` regenerates tangents via mikk-lite-v1.
    let recompute_out = dir.join("recompute_out");
    let recompute_options = ImportOptions {
        min_lod_levels: 2,
        recompute_tangents: true,
        ..Default::default()
    };
    let recompute_report = import_gltf(&input, &recompute_out, &recompute_options).unwrap();
    assert_ne!(
        recompute_report.mesh.cook_options_hash,
        png_report.mesh.cook_options_hash
    );
    for vertex in &recompute_report.mesh.lods[0].vertices {
        assert_ne!(
            vertex.tangent,
            [0.0, 1.0, 0.0, -1.0],
            "recompute_tangents should regenerate authored tangents"
        );
    }

    // Manifest reports format v3 and baked_lighting = null before baking.
    let manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(&ktx_report.manifest_path).unwrap()).unwrap();
    assert_eq!(manifest["format_version"], 3);
    assert!(manifest["baked_lighting"].is_null());
    assert_eq!(manifest["sockets"][0]["name"], "Muzzle");
    assert_eq!(manifest["cook_options_hash"].as_u64().unwrap(), mesh.cook_options_hash);

    let loaded = FpsMesh::load(&ktx_report.mesh_path).unwrap();
    assert_eq!(loaded.materials, mesh.materials);
    assert_eq!(loaded.sockets, mesh.sockets);
    assert_eq!(loaded.lods, mesh.lods);
    fs::remove_dir_all(&dir).ok();
}
