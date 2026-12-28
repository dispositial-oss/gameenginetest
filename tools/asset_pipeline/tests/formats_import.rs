#![cfg(feature = "import-gltf")]
//! Integration tests for the unified auto-detecting importers.
//!
//! Every fixture is generated in a scratch directory so the tests are
//! self-contained and runnable offline (no Blender / node required).

use fps_asset_pipeline::bake::{bake_lighting, BakeOptions};
use fps_asset_pipeline::format::{AlphaMode, CollisionProxy, FpsMesh};
use fps_asset_pipeline::formats_import::{
    detect_format, import_auto, SourceFormat, SUPPORTED_FORMATS,
};
use fps_asset_pipeline::gltf_import::ImportOptions;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

fn temp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "fps_formats_test_{}_{}_{}",
        std::process::id(),
        label,
        nanos
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn png_bytes(r: u8, g: u8, b: u8) -> Vec<u8> {
    let mut img = image::RgbaImage::new(2, 2);
    for pixel in img.pixels_mut() {
        *pixel = image::Rgba([r, g, b, 255]);
    }
    let mut cursor = std::io::Cursor::new(Vec::new());
    image::DynamicImage::ImageRgba8(img)
        .write_to(&mut cursor, image::ImageFormat::Png)
        .unwrap();
    cursor.into_inner()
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

fn approx(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-4
}

fn assert_unit_tangents(mesh: &FpsMesh) {
    for (lod_idx, lod) in mesh.lods.iter().enumerate() {
        for (vertex_idx, vertex) in lod.vertices.iter().enumerate() {
            let len_sq = vertex.tangent[0] * vertex.tangent[0]
                + vertex.tangent[1] * vertex.tangent[1]
                + vertex.tangent[2] * vertex.tangent[2];
            assert!(
                (len_sq - 1.0).abs() < 1e-3,
                "lod {lod_idx} vertex {vertex_idx} tangent not unit: {:?}",
                vertex.tangent
            );
            assert!(
                vertex.tangent[3] == 1.0 || vertex.tangent[3] == -1.0,
                "lod {lod_idx} vertex {vertex_idx} tangent handedness invalid: {:?}",
                vertex.tangent
            );
        }
    }
}

// ---------------------------------------------------------------------------
// OBJ + MTL + textures + ORM + KTX2 + determinism + baking
// ---------------------------------------------------------------------------

fn write_obj_fixture(dir: &Path) {
    fs::write(dir.join("base.png"), png_bytes(200, 80, 40)).unwrap();
    fs::write(dir.join("normal.png"), png_bytes(128, 128, 255)).unwrap();
    fs::write(dir.join("ao.png"), png_bytes(180, 180, 180)).unwrap();
    fs::write(dir.join("rough.png"), png_bytes(90, 90, 90)).unwrap();
    fs::write(dir.join("metal.png"), png_bytes(20, 20, 20)).unwrap();
    fs::write(
        dir.join("crate.mtl"),
        "\
newmtl paint
Kd 0.8 0.2 0.1
Ke 0.1 0.0 0.0
Ns 250
d 1.0
map_Kd base.png
map_Bump normal.png

newmtl metal
Kd 0.5 0.55 0.6
Ns 100
d 0.5
map_Kd base.png
map_ao ao.png
map_Pr rough.png
map_Pm metal.png
",
    )
    .unwrap();
    fs::write(
        dir.join("crate.obj"),
        "\
mtllib crate.mtl
o Crate
v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
v 0 0 1
v 1 0 1
vt 0 0
vt 1 0
vt 1 1
vt 0 1
vn 0 0 1
vn 0 -1 0
usemtl paint
f 1/1/1 2/2/1 3/3/1 4/4/1
usemtl metal
f 1/1/2 2/2/2 6/3/2
f 1/1/2 6/3/2 5/4/2
",
    )
    .unwrap();
}

#[test]
fn supported_formats_are_advertised_and_detected() {
    let names: Vec<&str> = SUPPORTED_FORMATS.iter().map(|entry| entry.0).collect();
    for expected in ["gltf/glb", "obj", "stl", "ply", "threejs", "fbx", "blend"] {
        assert!(names.contains(&expected), "missing format {expected}");
    }
    assert_eq!(
        detect_format(Path::new("a.fbx"), b"whatever").unwrap(),
        SourceFormat::Fbx
    );
    assert_eq!(
        detect_format(Path::new("a.blend"), b"whatever").unwrap(),
        SourceFormat::Blend
    );
    assert!(detect_format(Path::new("a.unknown"), b"not a model at all").is_err());
}

#[test]
fn imports_obj_with_materials_textures_orm_and_hash() {
    let dir = temp_dir("obj");
    write_obj_fixture(&dir);
    let input = dir.join("crate.obj");
    let out_a = dir.join("out_a");
    let out_b = dir.join("out_b");
    let options = ImportOptions {
        min_lod_levels: 2,
        ..Default::default()
    };
    let report = import_auto(&input, &out_a, &options).unwrap();
    assert_eq!(report.mesh.source.importer, "obj");
    assert_eq!(report.mesh.name, "crate");
    assert_eq!(report.mesh.lods[0].triangle_count(), 4);
    assert_eq!(report.mesh.lods[0].submeshes.len(), 2);
    assert_eq!(report.mesh.materials.len(), 2);
    assert_unit_tangents(&report.mesh);
    assert!(matches!(report.mesh.collision, CollisionProxy::Trimesh { .. }));
    assert!(report.mesh.baked_lighting.is_none());
    assert_ne!(report.mesh.cook_options_hash, 0);

    let bounds = report.mesh.bounds;
    assert!(approx(bounds.min[0], 0.0) && approx(bounds.min[1], 0.0) && approx(bounds.min[2], 0.0));
    assert!(approx(bounds.max[0], 1.0) && approx(bounds.max[1], 1.0) && approx(bounds.max[2], 1.0));

    let paint = report
        .mesh
        .materials
        .iter()
        .find(|m| m.name == "paint")
        .expect("paint material");
    assert!(approx(paint.base_color[0], 0.8));
    assert!(approx(paint.base_color[1], 0.2));
    assert!(approx(paint.base_color[2], 0.1));
    assert!(approx(paint.base_color[3], 1.0));
    assert!(approx(paint.roughness, (2.0f32 / 252.0).sqrt()));
    assert!(approx(paint.emissive[0], 0.1));
    assert!(matches!(paint.alpha, AlphaMode::Opaque));
    assert!(paint.base_color_texture.is_some());
    assert!(paint.normal_texture.is_some());
    assert!(paint.orm_texture.is_none());

    let metal = report
        .mesh
        .materials
        .iter()
        .find(|m| m.name == "metal")
        .expect("metal material");
    assert!(approx(metal.base_color[3], 0.5));
    assert!(approx(metal.roughness, (2.0f32 / 102.0).sqrt()));
    assert!(matches!(metal.alpha, AlphaMode::Blend));
    let orm = metal.orm_texture.as_deref().expect("packed ORM texture");
    assert!(orm.ends_with(".png"), "default cook writes PNG, got {orm}");
    assert!(out_a.join(orm).exists(), "ORM file {orm} missing");

    for material in &report.mesh.materials {
        for texture in material.texture_paths() {
            assert!(
                out_a.join(texture).exists(),
                "referenced texture {texture} was not written"
            );
        }
    }

    // Round-trips through the runtime reader.
    let loaded = FpsMesh::load(&report.mesh_path).unwrap();
    assert_eq!(loaded.lods.len(), report.mesh.lods.len());
    assert_eq!(loaded.materials, report.mesh.materials);
    assert_eq!(loaded.cook_options_hash, report.mesh.cook_options_hash);

    // Deterministic: a second cook from identical inputs is byte-identical.
    let report_b = import_auto(&input, &out_b, &options).unwrap();
    assert_eq!(report.mesh.cook_options_hash, report_b.mesh.cook_options_hash);
    assert_eq!(
        fs::read(&report.mesh_path).unwrap(),
        fs::read(&report_b.mesh_path).unwrap()
    );
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&fs::read(&report.manifest_path).unwrap())
            .unwrap()["format_version"],
        3
    );

    fs::remove_dir_all(&dir).ok();
}

#[test]
fn obj_ktx2_cook_writes_mipmapped_ktx2_and_changes_hash() {
    let dir = temp_dir("obj_ktx2");
    write_obj_fixture(&dir);
    let input = dir.join("crate.obj");
    let png_out = dir.join("png");
    let ktx2_out = dir.join("ktx2");
    let png_report = import_auto(&input, &png_out, &ImportOptions::default()).unwrap();
    let ktx2_report = import_auto(
        &input,
        &ktx2_out,
        &ImportOptions {
            ktx2: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_ne!(
        png_report.mesh.cook_options_hash,
        ktx2_report.mesh.cook_options_hash
    );
    let mut checked = 0;
    for material in &ktx2_report.mesh.materials {
        for texture in material.texture_paths() {
            assert!(texture.ends_with(".ktx2"), "expected .ktx2, got {texture}");
            let bytes = fs::read(ktx2_out.join(texture)).unwrap();
            assert!(bytes.len() > 80);
            assert_eq!(
                &bytes[..12],
                &[0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A],
                "bad KTX2 identifier in {texture}"
            );
            let pixel_width = u32::from_le_bytes(bytes[20..24].try_into().unwrap());
            let pixel_height = u32::from_le_bytes(bytes[24..28].try_into().unwrap());
            let face_count = u32::from_le_bytes(bytes[36..40].try_into().unwrap());
            let level_count = u32::from_le_bytes(bytes[40..44].try_into().unwrap());
            assert_eq!((pixel_width, pixel_height), (2, 2));
            assert_eq!(face_count, 1);
            assert_eq!(level_count, 2, "2x2 texture should carry 2 mip levels");
            checked += 1;
        }
    }
    // paint: base + normal; metal: base + orm => at least 4 distinct files.
    assert!(checked >= 4, "expected at least 4 texture references, got {checked}");
    for material in &ktx2_report.mesh.materials {
        for texture in material.texture_paths() {
            assert!(ktx2_out.join(texture).exists());
        }
    }
    fs::remove_dir_all(&dir).ok();
}

#[test]
fn imported_mesh_can_be_baked_and_reloaded() {
    let dir = temp_dir("obj_bake");
    write_obj_fixture(&dir);
    let input = dir.join("crate.obj");
    let out = dir.join("out");
    let mut report = import_auto(&input, &out, &ImportOptions::default()).unwrap();
    let before_hash = report.mesh.cook_options_hash;
    let bake_options = BakeOptions {
        samples: 8,
        ..Default::default()
    };
    let first = bake_lighting(&mut report.mesh, &bake_options).unwrap();
    assert_eq!(first.vertices, report.mesh.lods[0].vertices.len());
    assert_eq!(first.samples, 8);
    assert!(first.max_luminance >= first.min_luminance);
    assert!(first.min_luminance >= 0.0);
    let baked = report.mesh.baked_lighting.clone().expect("baked lighting");
    assert_eq!(baked.irradiance.len(), report.mesh.lods[0].vertices.len());
    assert!(
        baked
            .irradiance
            .iter()
            .flatten()
            .all(|value| value.is_finite() && *value >= 0.0),
        "baked irradiance must be finite and non-negative"
    );
    assert_ne!(report.mesh.cook_options_hash, before_hash);
    report.mesh.validate().unwrap();

    // Idempotent re-bake.
    let second = bake_lighting(&mut report.mesh, &bake_options).unwrap();
    assert_eq!(first, second);
    assert_eq!(report.mesh.baked_lighting.as_ref().unwrap(), &baked);

    // Save -> load round-trip through v3 format.
    let (mesh_path, manifest_path) = report.mesh.save(&dir.join("baked")).unwrap();
    let loaded = FpsMesh::load(&mesh_path).unwrap();
    assert_eq!(loaded.baked_lighting.as_ref(), Some(&baked));
    let manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(&manifest_path).unwrap()).unwrap();
    assert_eq!(
        manifest["baked_lighting"]["vertices"].as_u64().unwrap() as usize,
        baked.irradiance.len()
    );
    fs::remove_dir_all(&dir).ok();
}

// ---------------------------------------------------------------------------
// STL (ASCII + binary, content sniffing)
// ---------------------------------------------------------------------------

const TETRA_POSITIONS: [[f32; 3]; 4] = [
    [0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
];

const TETRA_TRIANGLES: [[usize; 3]; 4] = [
    [0, 2, 1],
    [0, 1, 3],
    [1, 2, 3],
    [0, 3, 2],
];

fn tetra_normal(tri: [usize; 3]) -> [f32; 3] {
    let a = glam::Vec3::from_array(TETRA_POSITIONS[tri[0]]);
    let b = glam::Vec3::from_array(TETRA_POSITIONS[tri[1]]);
    let c = glam::Vec3::from_array(TETRA_POSITIONS[tri[2]]);
    (b - a).cross(c - a).normalize().to_array()
}

fn stl_ascii() -> String {
    let mut out = String::from("solid tetra\n");
    for tri in TETRA_TRIANGLES {
        let n = tetra_normal(tri);
        out.push_str(&format!("facet normal {} {} {}\n  outer loop\n", n[0], n[1], n[2]));
        for idx in tri {
            let p = TETRA_POSITIONS[idx];
            out.push_str(&format!("    vertex {} {} {}\n", p[0], p[1], p[2]));
        }
        out.push_str("  endloop\nendfacet\n");
    }
    out.push_str("endsolid tetra\n");
    out
}

fn stl_binary() -> Vec<u8> {
    let mut bytes = vec![0u8; 80];
    bytes[..11].copy_from_slice(b"binary stl!");
    bytes.extend_from_slice(&(TETRA_TRIANGLES.len() as u32).to_le_bytes());
    for tri in TETRA_TRIANGLES {
        let n = tetra_normal(tri);
        for value in n {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        for idx in tri {
            for value in TETRA_POSITIONS[idx] {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
        }
        bytes.extend_from_slice(&0u16.to_le_bytes());
    }
    bytes
}

fn check_tetra_mesh(report: &fps_asset_pipeline::gltf_import::ImportReport) {
    assert_eq!(report.mesh.source.importer, "stl");
    assert_eq!(report.mesh.lods[0].triangle_count(), 4);
    assert_eq!(report.mesh.materials.len(), 1);
    assert!(report.mesh.sockets.is_empty());
    assert_unit_tangents(&report.mesh);
    let bounds = report.mesh.bounds;
    for axis in 0..3 {
        assert!(approx(bounds.min[axis], 0.0), "min[{axis}] = {}", bounds.min[axis]);
        assert!(approx(bounds.max[axis], 1.0), "max[{axis}] = {}", bounds.max[axis]);
    }
    match &report.mesh.collision {
        CollisionProxy::Trimesh { indices, .. } => assert_eq!(indices.len() / 3, 4),
        other => panic!("expected trimesh collision, got {other:?}"),
    }
}

#[test]
fn imports_stl_ascii_and_binary_with_content_detection() {
    let dir = temp_dir("stl");
    let ascii_path = dir.join("tetra_ascii.stl");
    fs::write(&ascii_path, stl_ascii()).unwrap();
    let ascii_report = import_auto(
        &ascii_path,
        &dir.join("out_ascii"),
        &ImportOptions {
            min_lod_levels: 2,
            ..Default::default()
        },
    )
    .unwrap();
    check_tetra_mesh(&ascii_report);
    assert!(ascii_report.mesh_path.exists());
    assert_eq!(
        FpsMesh::load(&ascii_report.mesh_path).unwrap().source.importer,
        "stl"
    );

    // Binary STL with an unrecognised extension must be sniffed by content.
    let binary_path = dir.join("mystery_payload.dat");
    let binary_bytes = stl_binary();
    fs::write(&binary_path, &binary_bytes).unwrap();
    assert_eq!(
        detect_format(&binary_path, &binary_bytes).unwrap(),
        SourceFormat::Stl
    );
    let binary_report = import_auto(
        &binary_path,
        &dir.join("out_binary"),
        &ImportOptions {
            min_lod_levels: 2,
            ..Default::default()
        },
    )
    .unwrap();
    check_tetra_mesh(&binary_report);
    // Same geometry from both encodings of the same tetrahedron.
    assert_eq!(
        ascii_report.mesh.lods[0].triangle_count(),
        binary_report.mesh.lods[0].triangle_count()
    );
    assert_eq!(
        ascii_report.mesh.bounds.center(),
        binary_report.mesh.bounds.center()
    );
    // Importer tag records a distinct source.
    assert!(binary_report.mesh.source.source.contains("mystery_payload.dat"));
    fs::remove_dir_all(&dir).ok();
}

// ---------------------------------------------------------------------------
// PLY (ASCII + binary LE + binary BE)
// ---------------------------------------------------------------------------

fn ply_ascii() -> Vec<u8> {
    let mut out = String::from(
        "ply\nformat ascii 1.0\ncomment test quad\nelement vertex 4\n\
property float x\nproperty float y\nproperty float z\n\
property float nx\nproperty float ny\nproperty float nz\n\
property float s\nproperty float t\n\
property uchar red\nproperty uchar green\nproperty uchar blue\n\
element face 1\nproperty list uchar int vertex_indices\nend_header\n\
0 0 0 0 0 1 0 0 200 100 50\n\
1 0 0 0 0 1 1 0 200 100 50\n\
1 1 0 0 0 1 1 1 200 100 50\n\
0 1 0 0 0 1 0 1 200 100 50\n\
4 0 1 2 3\n",
    );
    out.shrink_to_fit();
    out.into_bytes()
}

fn ply_binary(big_endian: bool) -> Vec<u8> {
    let format = if big_endian {
        "binary_big_endian"
    } else {
        "binary_little_endian"
    };
    let mut bytes = format!(
        "ply\nformat {format} 1.0\nelement vertex 4\n\
property float x\nproperty float y\nproperty float z\n\
property float nx\nproperty float ny\nproperty float nz\n\
property float s\nproperty float t\n\
property uchar red\nproperty uchar green\nproperty uchar blue\n\
element face 1\nproperty list uchar int vertex_indices\nend_header\n"
    )
    .into_bytes();
    let vertices: [[f32; 8]; 4] = [
        [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0],
        [1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        [0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0],
    ];
    let push_f32 = |out: &mut Vec<u8>, v: f32| {
        if big_endian {
            out.extend_from_slice(&v.to_be_bytes());
        } else {
            out.extend_from_slice(&v.to_le_bytes());
        }
    };
    for vertex in vertices {
        for value in vertex {
            push_f32(&mut bytes, value);
        }
        bytes.extend_from_slice(&[200, 100, 50]);
    }
    bytes.push(4u8);
    for index in [0u32, 1, 2, 3] {
        if big_endian {
            bytes.extend_from_slice(&index.to_be_bytes());
        } else {
            bytes.extend_from_slice(&index.to_le_bytes());
        }
    }
    bytes
}

fn check_ply_report(report: &fps_asset_pipeline::gltf_import::ImportReport, label: &str) {
    assert_eq!(report.mesh.source.importer, "ply", "{label}");
    assert_eq!(report.mesh.lods[0].triangle_count(), 2, "{label}");
    assert_unit_tangents(&report.mesh);
    let bounds = report.mesh.bounds;
    assert!(approx(bounds.min[0], 0.0) && approx(bounds.min[1], 0.0), "{label}");
    assert!(approx(bounds.max[0], 1.0) && approx(bounds.max[1], 1.0), "{label}");
    let lod = &report.mesh.lods[0];
    let vertex = lod
        .vertices
        .iter()
        .find(|v| approx(v.position[0], 0.0) && approx(v.position[1], 0.0))
        .unwrap_or_else(|| panic!("{label}: vertex at origin missing"));
    assert!(approx(vertex.color[0], 200.0 / 255.0), "{label}: {:?}", vertex.color);
    assert!(approx(vertex.color[1], 100.0 / 255.0), "{label}: {:?}", vertex.color);
    assert!(approx(vertex.color[2], 50.0 / 255.0), "{label}: {:?}", vertex.color);
    assert!(approx(vertex.color[3], 1.0), "{label}");
    let uv = vertex.uv;
    assert!(approx(uv[0], 0.0) && (approx(uv[1], 1.0) || approx(uv[1], 0.0)), "{label}: uv {uv:?}");
}

#[test]
fn imports_ply_ascii_binary_le_and_be() {
    let dir = temp_dir("ply");
    let cases: [(&str, Vec<u8>); 3] = [
        ("quad_ascii", ply_ascii()),
        ("quad_le", ply_binary(false)),
        ("quad_be", ply_binary(true)),
    ];
    for (label, bytes) in cases {
        let input = dir.join(format!("{label}.ply"));
        fs::write(&input, &bytes).unwrap();
        let out = dir.join(format!("out_{label}"));
        let report = import_auto(&input, &out, &ImportOptions::default()).unwrap();
        check_ply_report(&report, label);
        let loaded = FpsMesh::load(&report.mesh_path).unwrap();
        assert_eq!(loaded.lods[0].triangle_count(), 2);
    }
    // Binary PLY with unknown extension is detected by the "ply" magic.
    let binary = ply_binary(false);
    assert_eq!(
        detect_format(Path::new("scan.bin"), &binary).unwrap(),
        SourceFormat::Ply
    );
    fs::remove_dir_all(&dir).ok();
}

// ---------------------------------------------------------------------------
// three.js Scene / Object3D JSON
// ---------------------------------------------------------------------------

fn threejs_fixture() -> String {
    let base_uri = format!("data:image/png;base64,{}", base64(&png_bytes(220, 60, 30)));
    let normal_uri = format!("data:image/png;base64,{}", base64(&png_bytes(128, 128, 255)));
    let orm_uri = format!("data:image/png;base64,{}", base64(&png_bytes(255, 180, 40)));
    format!(
        r#"{{
  "metadata": {{ "type": "Object", "version": 4.5, "generator": "fps test" }},
  "geometries": [
    {{
      "type": "BufferGeometry",
      "data": {{
        "attributes": {{
          "position": {{ "itemSize": 3, "type": "Float32Array", "normalized": false,
            "array": [0,0,0, 1,0,0, 1,1,0, 0,1,0] }},
          "normal": {{ "itemSize": 3, "type": "Float32Array", "normalized": false,
            "array": [0,0,1, 0,0,1, 0,0,1, 0,0,1] }},
          "uv": {{ "itemSize": 2, "type": "Float32Array", "normalized": false,
            "array": [0,0, 1,0, 1,1, 0,1] }},
          "color": {{ "itemSize": 3, "type": "Float32Array", "normalized": true,
            "array": [255,0,0, 0,255,0, 0,0,255, 255,255,255] }}
        }},
        "index": {{ "type": "Uint16Array", "array": [0,1,2, 0,2,3] }}
      }},
      "groups": [ {{ "start": 0, "count": 6, "materialIndex": 0 }} ]
    }}
  ],
  "materials": [
    {{
      "name": "paint",
      "type": "MeshStandardMaterial",
      "color": [0.8, 0.2, 0.1],
      "roughness": 0.35,
      "metalness": 0.25,
      "normalScale": [0.7, 0.7],
      "aoMapIntensity": 0.6,
      "map": {{ "uuid": "tex-base" }},
      "normalMap": "tex-normal",
      "aoMap": "tex-orm",
      "roughnessMap": "tex-orm",
      "metalnessMap": "tex-orm"
    }}
  ],
  "textures": [
    {{ "uuid": "tex-base", "source": 0 }},
    {{ "uuid": "tex-normal", "source": 1 }},
    {{ "uuid": "tex-orm", "source": 2 }}
  ],
  "images": [
    {{ "url": "{base_uri}" }},
    {{ "url": "{normal_uri}" }},
    {{ "url": "{orm_uri}" }}
  ],
  "object": {{
    "type": "Scene",
    "name": "Root",
    "children": [
      {{ "type": "Mesh", "name": "Hero_LOD0", "geometry": 0, "material": 0, "position": [1, 0, 0] }},
      {{ "type": "Mesh", "name": "Hero_LOD1", "geometry": 0, "material": 0, "position": [1, 0, 0] }},
      {{ "type": "Mesh", "name": "UCX_Hero", "geometry": 0, "material": 0, "position": [1, 0, 0] }},
      {{ "type": "Object3D", "name": "SOCKET_Muzzle", "position": [0.5, 0.25, 0.1],
         "quaternion": [0, 0, 0.70710678, 0.70710678] }}
    ]
  }}
}}"#
    )
}

#[test]
fn imports_threejs_scene_with_lods_socket_collision_and_textures() {
    let dir = temp_dir("threejs");
    let input = dir.join("hero.json");
    fs::write(&input, threejs_fixture()).unwrap();
    let out = dir.join("out");
    let options = ImportOptions {
        min_lod_levels: 2,
        ..Default::default()
    };
    let report = import_auto(&input, &out, &options).unwrap();
    let mesh = &report.mesh;
    assert_eq!(mesh.source.importer, "threejs");
    assert_eq!(mesh.name, "hero");
    assert_eq!(mesh.lods.len(), 2);
    assert_eq!(mesh.lods[0].level, 0);
    assert_eq!(mesh.lods[1].level, 1);
    assert_eq!(mesh.lods[0].triangle_count(), 2);
    assert_unit_tangents(mesh);

    // Node translation baked into positions.
    assert!(approx(mesh.bounds.min[0], 1.0) && approx(mesh.bounds.max[0], 2.0));
    assert!(approx(mesh.bounds.min[1], 0.0) && approx(mesh.bounds.max[1], 1.0));

    // Socket preserved (prefix stripped) with its local transform (90° about Z).
    let socket = mesh
        .sockets
        .iter()
        .find(|s| s.name == "Muzzle")
        .expect("Muzzle socket missing");
    assert!(approx(socket.position[0], 0.5));
    assert!(approx(socket.position[1], 0.25));
    assert!(approx(socket.position[2], 0.1));
    assert!(approx(socket.rotation[2], 0.70710678));
    assert!(approx(socket.rotation[3], 0.70710678));

    // Helper node produced collision without falling back to LOD0.
    assert!(matches!(mesh.collision, CollisionProxy::Trimesh { .. }));
    assert!(
        !report
            .warnings
            .iter()
            .any(|w| w.contains("no collision helper")),
        "unexpected collision fallback warnings: {:?}",
        report.warnings
    );

    // Material factors, scales and cooked textures.
    assert_eq!(mesh.materials.len(), 1);
    let material = &mesh.materials[0];
    assert_eq!(material.name, "paint");
    assert!(approx(material.base_color[0], 0.8));
    assert!(approx(material.roughness, 0.35));
    assert!(approx(material.metallic, 0.25));
    assert!(approx(material.normal_scale, 0.7));
    assert!(approx(material.occlusion_strength, 0.6));
    let base = material.base_color_texture.as_deref().expect("base texture");
    let normal = material.normal_texture.as_deref().expect("normal texture");
    let orm = material.orm_texture.as_deref().expect("ORM texture");
    assert!(base.ends_with(".png") && normal.ends_with(".png") && orm.ends_with(".png"));
    assert!(out.join(base).exists() && out.join(normal).exists() && out.join(orm).exists());

    // Normalized vertex colors (0..255 -> 0..1). Vertex 0 is red, vertex 1 green.
    let lod = &mesh.lods[0];
    let origin = lod
        .vertices
        .iter()
        .find(|v| approx(v.position[0], 1.0) && approx(v.position[1], 0.0))
        .expect("origin vertex");
    assert!(approx(origin.color[0], 1.0) && approx(origin.color[1], 0.0), "{:?}", origin.color);
    let x1 = lod
        .vertices
        .iter()
        .find(|v| approx(v.position[0], 2.0) && approx(v.position[1], 0.0))
        .expect("x=1 vertex");
    assert!(approx(x1.color[1], 1.0) && approx(x1.color[0], 0.0), "{:?}", x1.color);

    // Reload + manifest round trip.
    let loaded = FpsMesh::load(&report.mesh_path).unwrap();
    assert_eq!(loaded.sockets, mesh.sockets);
    assert_eq!(loaded.materials, mesh.materials);
    fs::remove_dir_all(&dir).ok();
}

#[test]
fn blender_fbx_and_blend_report_explicit_error_when_blender_missing() {
    let dir = temp_dir("fbx_missing");
    let input = dir.join("model.fbx");
    fs::write(&input, b"Kaydara FBX Binary  \x00\x1a\x00").unwrap();
    let previous = std::env::var("BLENDER_PATH").ok();
    let missing = dir.join("no-such-blender-executable");
    std::env::set_var("BLENDER_PATH", &missing);
    let err = import_auto(&input, &dir.join("out"), &ImportOptions::default())
        .expect_err("missing Blender must produce an error, not a panic or fallback");
    let message = err.to_string();
    assert!(
        message.contains("Blender") && message.contains("BLENDER_PATH"),
        "error should explain how to fix Blender lookup: {message}"
    );
    // .blend takes the same guarded path.
    let blend = dir.join("scene.blend");
    fs::write(&blend, b"BLENDER-v300R0M0").unwrap();
    let err = import_auto(&blend, &dir.join("out2"), &ImportOptions::default())
        .expect_err("missing Blender must fail for .blend too");
    assert!(err.to_string().contains("Blender"));
    match previous {
        Some(value) => std::env::set_var("BLENDER_PATH", value),
        None => std::env::remove_var("BLENDER_PATH"),
    }
    fs::remove_dir_all(&dir).ok();
}

#[test]
fn obj_orm_uses_explicit_ao_not_legacy_map_ka_and_hashes_packed_bytes() {
    let dir = temp_dir("obj_orm_explicit");
    fs::write(dir.join("ao.png"), png_bytes(180, 180, 180)).unwrap();
    fs::write(dir.join("rough.png"), png_bytes(90, 90, 90)).unwrap();
    fs::write(dir.join("metal.png"), png_bytes(20, 20, 20)).unwrap();
    fs::write(
        dir.join("crate.mtl"),
        "\
newmtl legacy
Kd 1 1 1
map_Ka ao.png

newmtl modern
Kd 1 1 1
map_ao ao.png
map_Pr rough.png
map_Pm metal.png
",
    )
    .unwrap();
    fs::write(
        dir.join("crate.obj"),
        "\
mtllib crate.mtl
v 0 0 0
v 1 0 0
v 0 1 0
vt 0 0
vt 1 0
vt 0 1
vn 0 0 1
usemtl legacy
f 1/1/1 2/2/1 3/3/1
usemtl modern
f 1/1/1 2/2/1 3/3/1
",
    )
    .unwrap();
    let input = dir.join("crate.obj");
    let report = import_auto(&input, &dir.join("out_a"), &ImportOptions::default()).unwrap();
    let legacy = report
        .mesh
        .materials
        .iter()
        .find(|m| m.name == "legacy")
        .expect("legacy material");
    assert!(
        legacy.orm_texture.is_none(),
        "legacy map_Ka must not be treated as PBR occlusion/AO"
    );
    let modern = report
        .mesh
        .materials
        .iter()
        .find(|m| m.name == "modern")
        .expect("modern material");
    let orm_a = modern.orm_texture.clone().expect("explicit map_ao ORM");
    assert!(orm_a.contains("_matmodern_orm_"), "ORM stem not descriptive: {orm_a}");
    assert!(dir.join("out_a").join(&orm_a).exists());

    // Changing a packed channel changes the content-hashed file name.
    fs::write(dir.join("ao.png"), png_bytes(30, 180, 180)).unwrap();
    let report_b = import_auto(&input, &dir.join("out_b"), &ImportOptions::default()).unwrap();
    let orm_b = report_b
        .mesh
        .materials
        .iter()
        .find(|m| m.name == "modern")
        .and_then(|m| m.orm_texture.clone())
        .expect("ORM B");
    assert_ne!(orm_a, orm_b, "ORM filename must incorporate packed pixel hash");
    fs::remove_dir_all(&dir).ok();
}

#[test]
fn obj_quoted_mtllib_and_traversal_guards() {
    let dir = temp_dir("obj_quoted");
    fs::write(dir.join("my mat.mtl"), "newmtl paint\nKd 0.5 0.6 0.7\n").unwrap();
    fs::write(
        dir.join("crate.obj"),
        "mtllib \"my mat.mtl\"\nv 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl paint\nf 1 2 3\n",
    )
    .unwrap();
    let report = import_auto(
        &dir.join("crate.obj"),
        &dir.join("out_ok"),
        &ImportOptions::default(),
    )
    .unwrap();
    let paint = &report.mesh.materials[0];
    assert_eq!(paint.name, "paint");
    assert!(approx(paint.base_color[0], 0.5) && approx(paint.base_color[1], 0.6));
    assert!(
        !report
            .warnings
            .iter()
            .any(|w| w.contains("none could be parsed")),
        "quoted mtllib should resolve: {:?}",
        report.warnings
    );

    fs::write(
        dir.join("bad.mtl"),
        "newmtl paint\nKd 1 1 1\nmap_Kd ../outside.png\n",
    )
    .unwrap();
    fs::write(
        dir.join("bad.obj"),
        "mtllib ../outside.mtl\nmtllib bad.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl paint\nf 1 2 3\n",
    )
    .unwrap();
    let bad = import_auto(
        &dir.join("bad.obj"),
        &dir.join("out_bad"),
        &ImportOptions::default(),
    )
    .unwrap();
    let warnings = bad.warnings.join("\n");
    assert!(
        warnings.contains("outside source directory"),
        "traversal paths must be rejected with a warning: {warnings}"
    );
    assert!(
        bad.mesh.materials[0].base_color_texture.is_none(),
        "texture outside the source directory must not be cooked"
    );
    assert!(
        !dir.join("out_bad").join("textures").exists()
            || fs::read_dir(dir.join("out_bad").join("textures"))
                .unwrap()
                .next()
                .is_none(),
        "no texture files should be written for rejected paths"
    );
    fs::remove_dir_all(&dir).ok();
}

#[test]
fn ply_colors_follow_declared_scalar_types() {
    let dir = temp_dir("ply_colors");
    let float_ply = "\
ply
format ascii 1.0
element vertex 3
property float x
property float y
property float z
property float red
property float green
property float blue
element face 1
property list uchar int vertex_indices
end_header
0 0 0 2.0 0.5 0.25
1 0 0 2.0 0.5 0.25
0 1 0 2.0 0.5 0.25
3 0 1 2
";
    let input = dir.join("float_colors.ply");
    fs::write(&input, float_ply).unwrap();
    let report = import_auto(&input, &dir.join("out_f"), &ImportOptions::default()).unwrap();
    let color = report.mesh.lods[0].vertices[0].color;
    assert!(approx(color[0], 1.0), "float colors clamp, not scale: {color:?}");
    assert!(approx(color[1], 0.5) && approx(color[2], 0.25), "{color:?}");

    // Byte colors with value 1 are 1/255, not >1 heuristic white.
    let uchar_ply = "\
ply
format ascii 1.0
element vertex 3
property float x
property float y
property float z
property uchar red
property uchar green
property uchar blue
element face 1
property list uchar int vertex_indices
end_header
0 0 0 1 128 255
1 0 0 1 128 255
0 1 0 1 128 255
3 0 1 2
";
    let input_u = dir.join("uchar_colors.ply");
    fs::write(&input_u, uchar_ply).unwrap();
    let report_u = import_auto(&input_u, &dir.join("out_u"), &ImportOptions::default()).unwrap();
    let color = report_u.mesh.lods[0].vertices[0].color;
    assert!(approx(color[0], 1.0 / 255.0), "{color:?}");
    assert!(approx(color[1], 128.0 / 255.0), "{color:?}");
    assert!(approx(color[2], 1.0), "{color:?}");
    fs::remove_dir_all(&dir).ok();
}

#[test]
fn ply_rejects_absurd_counts_and_invalid_face_indices() {
    let dir = temp_dir("ply_bad");
    let base_header = "\
ply
format ascii 1.0
property float x
property float y
property float z
";
    let cases = [
        (
            "huge_count.ply",
            format!("ply\nformat ascii 1.0\nelement vertex 5000000\nproperty float x\nend_header\n"),
            "exceeds",
        ),
        (
            "negative_count.ply",
            format!(
                "ply\nformat ascii 1.0\nelement vertex 3\n{base_header}element face 1\nproperty list int int vertex_indices\nend_header\n0 0 0\n1 0 0\n0 1 0\n-1 0 1 2\n"
            ),
            "invalid list count",
        ),
        (
            "negative_index.ply",
            format!(
                "ply\nformat ascii 1.0\nelement vertex 3\n{base_header}element face 1\nproperty list uchar int vertex_indices\nend_header\n0 0 0\n1 0 0\n0 1 0\n3 0 1 -1\n"
            ),
            "no mesh geometry",
        ),
        (
            "nonfinite_position.ply",
            format!(
                "ply\nformat ascii 1.0\nelement vertex 3\n{base_header}element face 1\nproperty list uchar int vertex_indices\nend_header\nNaN 0 0\n1 0 0\n0 1 0\n3 0 1 2\n"
            ),
            "non-finite vertex position",
        ),
    ];
    for (name, text, expected) in cases {
        let input = dir.join(name);
        fs::write(&input, text).unwrap();
        let err = import_auto(&input, &dir.join(format!("out_{name}")), &ImportOptions::default())
            .expect_err("malformed PLY must fail");
        let message = err.to_string();
        assert!(
            message.contains(expected),
            "{name}: expected '{expected}' in error, got: {message}"
        );
    }
    fs::remove_dir_all(&dir).ok();
}

#[test]
fn threejs_rejects_texture_path_traversal() {
    let dir = temp_dir("threejs_traversal");
    let json = r#"{
      "geometries": [{
        "type": "BufferGeometry",
        "data": {
          "attributes": {
            "position": { "itemSize": 3, "array": [0,0,0, 1,0,0, 0,1,0] },
            "normal": { "itemSize": 3, "array": [0,0,1, 0,0,1, 0,0,1] },
            "uv": { "itemSize": 2, "array": [0,0, 1,0, 0,1] }
          },
          "index": [0, 1, 2]
        }
      }],
      "materials": [{ "name": "m", "color": [1,1,1], "map": { "uuid": "t" } }],
      "textures": [{ "uuid": "t", "source": 0 }],
      "images": [{ "url": "../secret.png" }],
      "object": { "type": "Scene", "children": [
        { "type": "Mesh", "name": "Tri", "geometry": 0, "material": 0 }
      ]}
    }"#;
    let input = dir.join("scene.json");
    fs::write(&input, json).unwrap();
    let report = import_auto(&input, &dir.join("out"), &ImportOptions::default()).unwrap();
    assert_eq!(report.mesh.lods[0].triangle_count(), 1);
    assert!(report.mesh.materials[0].base_color_texture.is_none());
    let warnings = report.warnings.join("\n");
    assert!(
        warnings.contains("outside source directory"),
        "expected traversal warning, got: {warnings}"
    );
    fs::remove_dir_all(&dir).ok();
}
