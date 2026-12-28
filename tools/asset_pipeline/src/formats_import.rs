//! Unified 3D asset importers (requires the `import-gltf` feature).
//!
//! Supported inputs:
//! * glTF 2.0 / GLB (delegates to [`crate::gltf_import`])
//! * Wavefront OBJ + MTL (base/normal/emissive textures, ORM packing)
//! * STL (ASCII and binary), PLY (ASCII / binary little & big endian)
//! * three.js `Object3D.toJSON()` / scene JSON (meshes, groups, materials,
//!   embedded or relative texture images; UVs, normals, vertex colors)
//! * FBX and `.blend` via a local Blender install (`BLENDER_PATH` or `blender`
//!   on `PATH`) converted to embedded glTF, with an explicit error otherwise.
//!
//! All importers go through the same cook stage: bake node transforms, weld,
//! generate tangents and LODs, build a collision proxy, bake deterministic
//! cook-option hash and write a versioned `.fpsmesh` plus JSON manifest.

use crate::format::{
    AlphaMode, FORMAT_VERSION, FpsMesh, MeshLod, MeshMaterial, MeshSocket, MeshVertex,
    PipelineError, Result, SourceInfo, Submesh, fnv1a64, hash_cook_options,
};
use crate::gltf_import::{
    is_collision_name, lod_level, socket_name, write_rgba_texture, ImportOptions, ImportReport,
};
use crate::ktx2_writer::MipFilter;
use crate::optimize::{
    collision_from_geometry, collision_from_mesh, compute_bounds, generate_lod_chain,
    generate_tangents, screen_ratio_for_level, weld,
};
use glam::{Mat4, Quat, Vec3};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;
use std::process::Command;

/// Supported source formats for diagnostics / CLI `formats`.
pub const SUPPORTED_FORMATS: &[(&str, &str, &str)] = &[
    ("gltf/glb", ".gltf .glb", "Full glTF 2.0: LOD/collision/socket nodes, ORM, textures"),
    ("obj", ".obj (+ .mtl)", "Wavefront OBJ/MTL with textures and ORM packing"),
    ("stl", ".stl", "ASCII and binary STL (welded trimesh)"),
    ("ply", ".ply", "ASCII / binary LE & BE PLY with vertex colors and UVs"),
    ("threejs", ".json", "three.js Object3D.toJSON / Scene JSON with data-URI textures"),
    ("fbx", ".fbx", "Via Blender CLI conversion to glTF (needs blender / BLENDER_PATH)"),
    ("blend", ".blend", "Via Blender CLI conversion to glTF (needs blender / BLENDER_PATH)"),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceFormat {
    Gltf,
    Obj,
    Stl,
    Ply,
    ThreeJs,
    Fbx,
    Blend,
}

impl SourceFormat {
    pub fn label(self) -> &'static str {
        match self {
            Self::Gltf => "gltf",
            Self::Obj => "obj",
            Self::Stl => "stl",
            Self::Ply => "ply",
            Self::ThreeJs => "threejs",
            Self::Fbx => "fbx",
            Self::Blend => "blend",
        }
    }
}

/// Auto-detects a source format from extension first and then content.
pub fn detect_format(input: &Path, bytes: &[u8]) -> Result<SourceFormat> {
    let ext = input
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "gltf" | "glb" => return Ok(SourceFormat::Gltf),
        "obj" => return Ok(SourceFormat::Obj),
        "stl" => return Ok(SourceFormat::Stl),
        "ply" => return Ok(SourceFormat::Ply),
        "fbx" => return Ok(SourceFormat::Fbx),
        "blend" => return Ok(SourceFormat::Blend),
        "json" => return Ok(SourceFormat::ThreeJs),
        _ => {}
    }

    let trimmed = bytes
        .iter()
        .position(|b| !b.is_ascii_whitespace())
        .map(|start| &bytes[start..])
        .unwrap_or(bytes);
    if trimmed.starts_with(b"glTF") {
        return Ok(SourceFormat::Gltf);
    }
    if trimmed.starts_with(b"ply") {
        return Ok(SourceFormat::Ply);
    }
    if trimmed.starts_with(b"Kaydara FBX") {
        return Ok(SourceFormat::Fbx);
    }
    if trimmed.starts_with(b"BLENDER") {
        return Ok(SourceFormat::Blend);
    }
    if trimmed.starts_with(b";") && trimmed.starts_with(b"; FBX") {
        return Ok(SourceFormat::Fbx);
    }
    if trimmed.starts_with(b"{") {
        if let Ok(value) = serde_json::from_slice::<serde_json::Value>(trimmed) {
            if value.get("asset").and_then(|a| a.get("version")).is_some() {
                return Ok(SourceFormat::Gltf);
            }
            if value.get("geometries").is_some()
                || value.get("object").is_some()
                || value.get("metadata").is_some()
            {
                return Ok(SourceFormat::ThreeJs);
            }
        }
    }
    // STL: binary has >= 84 bytes with triangle count matching size; ASCII has "solid" + "facet".
    if bytes.len() >= 84 {
        let triangles = u32::from_le_bytes(bytes[80..84].try_into().expect("4 bytes")) as usize;
        if 84usize.saturating_add(triangles.saturating_mul(50)) == bytes.len() {
            return Ok(SourceFormat::Stl);
        }
    }
    let head = String::from_utf8_lossy(&bytes[..bytes.len().min(512)]);
    if head.trim_start().starts_with("solid") && head.contains("facet") {
        return Ok(SourceFormat::Stl);
    }
    if head.lines().any(|line| {
        let l = line.trim_start();
        l.starts_with("v ") || l.starts_with("vn ") || l.starts_with("f ")
    }) {
        return Ok(SourceFormat::Obj);
    }
    Err(PipelineError::Import(format!(
        "could not detect 3D format for '{}': supported extensions are .gltf/.glb/.obj/.stl/.ply/.json (three.js)/.fbx/.blend",
        input.display()
    )))
}

/// Auto-detects and imports any supported model into `<out_dir>/<name>.fpsmesh`.
pub fn import_auto(input: &Path, out_dir: &Path, options: &ImportOptions) -> Result<ImportReport> {
    let bytes = fs::read(input)?;
    let format = detect_format(input, &bytes)?;
    match format {
        SourceFormat::Gltf => crate::gltf_import::import_gltf(input, out_dir, options),
        SourceFormat::Obj => import_obj(input, &bytes, out_dir, options),
        SourceFormat::Stl => import_stl(input, &bytes, out_dir, options),
        SourceFormat::Ply => import_ply(input, &bytes, out_dir, options),
        SourceFormat::ThreeJs => import_threejs(input, &bytes, out_dir, options),
        SourceFormat::Fbx | SourceFormat::Blend => import_via_blender(input, out_dir, options),
    }
}

// =============================================================================
// Shared scene builder / cook stage
// =============================================================================

struct RenderPiece {
    level: u8,
    vertices: Vec<MeshVertex>,
    indices: Vec<u32>,
    material: u32,
}

#[derive(Default)]
struct SceneBuilder {
    materials: Vec<MeshMaterial>,
    material_map: HashMap<String, u32>,
    pieces: Vec<RenderPiece>,
    collision_vertices: Vec<[f32; 3]>,
    collision_indices: Vec<u32>,
    sockets: Vec<MeshSocket>,
    warnings: Vec<String>,
}

impl SceneBuilder {
    fn intern_material(&mut self, key: &str, material: MeshMaterial) -> u32 {
        if let Some(&index) = self.material_map.get(key) {
            return index;
        }
        let index = self.materials.len() as u32;
        self.materials.push(material);
        self.material_map.insert(key.to_string(), index);
        index
    }

    #[allow(clippy::too_many_arguments)]
    fn push_piece(
        &mut self,
        options: &ImportOptions,
        level: u8,
        vertices: Vec<MeshVertex>,
        mut indices: Vec<u32>,
        material: MeshMaterial,
        material_key: &str,
        transform: Mat4,
    ) {
        if indices.len() < 3 {
            return;
        }
        let mirrored = transform.determinant() < 0.0;
        let normal_matrix = transform.inverse().transpose();
        let mut vertices = vertices;
        for vertex in &mut vertices {
            vertex.position = transform
                .transform_point3(Vec3::from_array(vertex.position))
                .to_array();
            let normal = normal_matrix.transform_vector3(Vec3::from_array(vertex.normal));
            vertex.normal = if normal.is_finite() && normal.length_squared() > 1e-10 {
                normal.normalize().to_array()
            } else {
                [0.0, 1.0, 0.0]
            };
        }
        if mirrored {
            for triangle in indices.chunks_exact_mut(3) {
                triangle.swap(1, 2);
            }
        }
        let material = self.intern_material(material_key, material);
        let (mut vertices, indices) = if options.weld_epsilon > 0.0 {
            weld(&vertices, &indices, options.weld_epsilon)
        } else {
            (vertices, indices)
        };
        if indices.len() < 3 {
            return;
        }
        generate_tangents(&mut vertices, &indices);
        self.pieces.push(RenderPiece {
            level,
            vertices,
            indices,
            material,
        });
    }

    fn push_collision(&mut self, positions: &[[f32; 3]], indices: &[u32], transform: Mat4) {
        let base = self.collision_vertices.len() as u32;
        for position in positions {
            let transformed = transform.transform_point3(Vec3::from_array(*position));
            self.collision_vertices.push(transformed.to_array());
        }
        self.collision_indices
            .extend(indices.iter().map(|index| index + base));
    }

    fn record_socket(&mut self, name: &str, world: Mat4) {
        let (scale, rotation, translation) = world.to_scale_rotation_translation();
        let clean = name.trim();
        if clean.is_empty() {
            self.warnings
                .push(format!("ignored socket node with empty name '{name}'"));
        } else if self.sockets.iter().any(|socket| socket.name == clean) {
            self.warnings
                .push(format!("ignored duplicate socket '{clean}'"));
        } else {
            self.sockets.push(MeshSocket {
                name: clean.to_string(),
                position: translation.to_array(),
                rotation: [rotation.x, rotation.y, rotation.z, rotation.w],
                scale: scale.to_array(),
            });
        }
    }

    fn finish(
        mut self,
        name: String,
        importer: &str,
        source: String,
        checksum: u64,
        options: &ImportOptions,
    ) -> Result<(FpsMesh, Vec<String>)> {
        let mut by_level: BTreeMap<u8, Vec<RenderPiece>> = BTreeMap::new();
        for piece in self.pieces.drain(..) {
            if !piece.indices.is_empty() {
                by_level.entry(piece.level).or_default().push(piece);
            }
        }
        let Some(lod0_pieces) = by_level.get(&0) else {
            return Err(PipelineError::Import(format!(
                "{importer}: no renderable triangle geometry at LOD0 in '{source}'"
            )));
        };
        if lod0_pieces.is_empty() {
            return Err(PipelineError::Import(format!(
                "{importer}: LOD0 is empty in '{source}'"
            )));
        }

        let mut authored = Vec::new();
        for (level, pieces) in by_level {
            let mut vertices: Vec<MeshVertex> = Vec::new();
            let mut indices: Vec<u32> = Vec::new();
            let mut submeshes = Vec::new();
            for piece in pieces {
                let base = vertices.len() as u32;
                let first_index = indices.len() as u32;
                vertices.extend_from_slice(&piece.vertices);
                indices.extend(piece.indices.iter().map(|index| index + base));
                submeshes.push(Submesh {
                    material: piece.material,
                    first_index,
                    index_count: piece.indices.len() as u32,
                });
            }
            if vertices.is_empty() || indices.is_empty() {
                continue;
            }
            authored.push(MeshLod {
                level,
                screen_ratio: screen_ratio_for_level(level),
                vertices,
                indices,
                submeshes,
            });
        }
        if authored.is_empty() {
            return Err(PipelineError::Import(format!(
                "{importer}: all imported LOD levels are empty"
            )));
        }

        let lods = generate_lod_chain(authored, options.min_lod_levels.max(1))?;
        let bounds = compute_bounds(&lods[0].vertices);
        let collision = if !self.collision_indices.is_empty() {
            collision_from_geometry(
                &self.collision_vertices,
                &self.collision_indices,
                options.max_collision_triangles,
            )
        } else {
            self.warnings.push(format!(
                "{importer}: no collision helper nodes found; generating collision from LOD0"
            ));
            collision_from_mesh(&lods[0], options.max_collision_triangles)
        };
        if self.materials.is_empty() {
            self.materials.push(MeshMaterial::white("default"));
        }

        let cook_options_hash = hash_cook_options(&[
            ("importer", importer.to_string()),
            ("min_lod_levels", options.min_lod_levels.to_string()),
            ("weld_epsilon", format!("{:.8}", options.weld_epsilon)),
            (
                "max_collision_triangles",
                options.max_collision_triangles.to_string(),
            ),
            ("pack_orm", options.pack_orm.to_string()),
            ("copy_textures", options.copy_textures.to_string()),
            ("ktx2", options.ktx2.to_string()),
            ("tangent_space", "mikk-lite-v1".to_string()),
        ]);

        let mesh = FpsMesh {
            name,
            bounds,
            materials: self.materials,
            lods,
            collision,
            sockets: self.sockets,
            cook_options_hash,
            baked_lighting: None,
            format_version: FORMAT_VERSION,
            source: SourceInfo {
                importer: importer.to_string(),
                source,
                checksum,
                generated_by: format!("fps_asset_pipeline {}", env!("CARGO_PKG_VERSION")),
            },
        };
        Ok((mesh, self.warnings))
    }
}

fn save_report(
    mesh: FpsMesh,
    warnings: Vec<String>,
    out_dir: &Path,
) -> Result<ImportReport> {
    let (mesh_path, manifest_path) = mesh.save(out_dir)?;
    Ok(ImportReport {
        mesh,
        mesh_path,
        manifest_path,
        warnings,
    })
}

fn asset_name_for(input: &Path) -> String {
    input
        .file_stem()
        .and_then(|stem| stem.to_str())
        .filter(|stem| !stem.is_empty())
        .unwrap_or("asset")
        .to_string()
}

/// Fills missing/zero normals using area-weighted face accumulation. Existing
/// authored normals are preserved and simply normalized.
fn fill_missing_normals(vertices: &mut [MeshVertex], indices: &[u32]) {
    let mut accum = vec![Vec3::ZERO; vertices.len()];
    let missing: Vec<bool> = vertices
        .iter()
        .map(|vertex| {
            let normal = Vec3::from_array(vertex.normal);
            !normal.is_finite() || normal.length_squared() < 1e-10
        })
        .collect();
    for triangle in indices.chunks_exact(3) {
        let (a, b, c) = (
            triangle[0] as usize,
            triangle[1] as usize,
            triangle[2] as usize,
        );
        if a >= vertices.len() || b >= vertices.len() || c >= vertices.len() {
            continue;
        }
        let pa = Vec3::from_array(vertices[a].position);
        let pb = Vec3::from_array(vertices[b].position);
        let pc = Vec3::from_array(vertices[c].position);
        let face = (pb - pa).cross(pc - pa);
        if face.is_finite() {
            for index in [a, b, c] {
                if missing[index] {
                    accum[index] += face;
                }
            }
        }
    }
    for (index, vertex) in vertices.iter_mut().enumerate() {
        let normal = if missing[index] {
            accum[index].normalize_or_zero()
        } else {
            let authored = Vec3::from_array(vertex.normal);
            if authored.is_finite() {
                authored.normalize_or_zero()
            } else {
                Vec3::ZERO
            }
        };
        vertex.normal = if normal.length_squared() > 1e-8 {
            normal.to_array()
        } else {
            [0.0, 1.0, 0.0]
        };
    }
}

fn sanitize_component(input: &str) -> String {
    let mut out = String::new();
    for ch in input.chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_') {
            out.push(ch.to_ascii_lowercase());
        } else if !out.ends_with('_') {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('_').to_string();
    if trimmed.is_empty() {
        "tex".to_string()
    } else {
        trimmed.chars().take(40).collect()
    }
}

fn role_code(role: MipFilter) -> u8 {
    match role {
        MipFilter::ColorSrgb => 0,
        MipFilter::LinearData => 1,
        MipFilter::NormalMap => 2,
    }
}

#[allow(clippy::too_many_arguments)]
fn cook_image_bytes(
    bytes: &[u8],
    role: MipFilter,
    out_dir: &Path,
    asset_name: &str,
    tag: &str,
    ktx2: bool,
    warnings: &mut Vec<String>,
) -> Option<String> {
    let image = match image::load_from_memory(bytes) {
        Ok(image) => image.to_rgba8(),
        Err(err) => {
            warnings.push(format!("could not decode texture '{tag}': {err}"));
            return None;
        }
    };
    let stem = format!(
        "{}_{}_r{}_{:016x}",
        sanitize_component(asset_name),
        sanitize_component(tag),
        role_code(role),
        fnv1a64(bytes)
    );
    write_rgba_texture(&image, out_dir, &stem, role, ktx2, warnings)
}

fn load_image_rgba(bytes: &[u8]) -> Option<image::RgbaImage> {
    image::load_from_memory(bytes).ok().map(|image| image.to_rgba8())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum OrmChannel {
    R,
    G,
    B,
}

fn sample_channel(
    image: &image::RgbaImage,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    channel: OrmChannel,
) -> u8 {
    let (src_w, src_h) = image.dimensions();
    if src_w == 0 || src_h == 0 {
        return 255;
    }
    let sx = ((x as u64 * src_w as u64) / width.max(1) as u64) as u32;
    let sy = ((y as u64 * src_h as u64) / height.max(1) as u64) as u32;
    let pixel = image
        .get_pixel(sx.min(src_w.saturating_sub(1)), sy.min(src_h.saturating_sub(1)))
        .0;
    match channel {
        OrmChannel::R => pixel[0],
        OrmChannel::G => pixel[1],
        OrmChannel::B => pixel[2],
    }
}

/// Packs occlusion/roughness/metal images into one ORM RGBA image.
fn pack_orm_images(
    ao: Option<(&image::RgbaImage, OrmChannel)>,
    roughness: Option<(&image::RgbaImage, OrmChannel)>,
    metallic: Option<(&image::RgbaImage, OrmChannel)>,
) -> Option<image::RgbaImage> {
    let (width, height) = ao
        .map(|(image, _)| image.dimensions())
        .or_else(|| roughness.map(|(image, _)| image.dimensions()))
        .or_else(|| metallic.map(|(image, _)| image.dimensions()))?;
    if width == 0 || height == 0 {
        return None;
    }
    let mut packed = image::RgbaImage::new(width, height);
    for y in 0..height {
        for x in 0..width {
            let r = ao
                .map(|(image, channel)| sample_channel(image, x, y, width, height, channel))
                .unwrap_or(255);
            let g = roughness
                .map(|(image, channel)| sample_channel(image, x, y, width, height, channel))
                .unwrap_or(255);
            let b = metallic
                .map(|(image, channel)| sample_channel(image, x, y, width, height, channel))
                .unwrap_or(255);
            packed.put_pixel(x, y, image::Rgba([r, g, b, 255]));
        }
    }
    Some(packed)
}

// =============================================================================
// Wavefront OBJ + MTL
// =============================================================================

#[derive(Clone)]
struct ObjMtl {
    base_color: [f32; 4],
    emissive: [f32; 3],
    metallic: f32,
    roughness: f32,
    alpha: AlphaMode,
    map_kd: Option<String>,
    map_normal: Option<String>,
    map_ke: Option<String>,
    /// Explicit PBR occlusion map (`map_ao` / `map_occlusion`). The legacy
    /// `map_Ka` ambient color map is intentionally not treated as AO.
    map_ao: Option<String>,
    map_pr: Option<String>,
    map_pm: Option<String>,
}

impl Default for ObjMtl {
    fn default() -> Self {
        Self {
            base_color: [0.8, 0.8, 0.8, 1.0],
            emissive: [0.0; 3],
            metallic: 0.0,
            roughness: 0.8,
            alpha: AlphaMode::Opaque,
            map_kd: None,
            map_normal: None,
            map_ke: None,
            map_ao: None,
            map_pr: None,
            map_pm: None,
        }
    }
}

fn parse_mtl(text: &str) -> HashMap<String, ObjMtl> {
    let mut materials = HashMap::new();
    let mut current_name: Option<String> = None;
    let mut current = ObjMtl::default();
    let flush = |name: &mut Option<String>,
                 current: &mut ObjMtl,
                 materials: &mut HashMap<String, ObjMtl>| {
        if let Some(name) = name.take() {
            materials.insert(name, std::mem::take(current));
        }
    };
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut split = line.splitn(2, char::is_whitespace);
        let key = split.next().unwrap_or("").to_ascii_lowercase();
        let rest = split.next().unwrap_or("").trim();
        match key.as_str() {
            "newmtl" => {
                flush(&mut current_name, &mut current, &mut materials);
                current_name = Some(rest.to_string());
                current = ObjMtl::default();
            }
            "kd" => {
                let values: Vec<f32> = rest
                    .split_whitespace()
                    .filter_map(|part| part.parse::<f32>().ok())
                    .collect();
                if values.len() >= 3 {
                    current.base_color = [values[0], values[1], values[2], 1.0];
                }
            }
            "ke" => {
                let values: Vec<f32> = rest
                    .split_whitespace()
                    .filter_map(|part| part.parse::<f32>().ok())
                    .collect();
                if values.len() >= 3 {
                    current.emissive = [values[0], values[1], values[2]];
                }
            }
            "ns" => {
                if let Ok(value) = rest.parse::<f32>() {
                    // Map Blinn-Phong specular exponent to a GGX roughness
                    // (alpha = sqrt(2 / (Ns + 2))), clamped to a useful range.
                    let exponent = if value.is_finite() { value.max(0.0) } else { 0.0 };
                    current.roughness = (2.0 / (exponent + 2.0)).sqrt().clamp(0.02, 1.0);
                }
            }
            "d" => {
                if let Ok(value) = rest.parse::<f32>() {
                    current.base_color[3] = value.clamp(0.0, 1.0);
                    if value < 0.999 {
                        current.alpha = AlphaMode::Blend;
                    }
                }
            }
            "tr" => {
                if let Ok(value) = rest.parse::<f32>() {
                    let opacity = (1.0 - value).clamp(0.0, 1.0);
                    current.base_color[3] = opacity;
                    if opacity < 0.999 {
                        current.alpha = AlphaMode::Blend;
                    }
                }
            }
            "map_kd" => current.map_kd = Some(mtl_texture_path(rest)),
            "map_ke" => current.map_ke = Some(mtl_texture_path(rest)),
            // `map_Ka` is legacy ambient reflection, not PBR occlusion.
            "map_ao" | "map_occlusion" => current.map_ao = Some(mtl_texture_path(rest)),
            "map_pr" | "map_roughness" => current.map_pr = Some(mtl_texture_path(rest)),
            "map_pm" | "map_metallic" => current.map_pm = Some(mtl_texture_path(rest)),
            "map_bump" | "bump" | "norm" | "map_normal" => {
                current.map_normal = Some(mtl_texture_path(rest))
            }
            _ => {}
        }
    }
    flush(&mut current_name, &mut current, &mut materials);
    materials
}

/// Splits a command argument string on whitespace while honoring double-quoted
/// spans (useful for `mtllib`/texture paths with spaces). Quote characters are
/// removed; a backslash is kept verbatim so Windows paths survive.
fn split_quoted_tokens(input: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut in_quotes = false;
    let mut has_token = false;
    for ch in input.chars() {
        match ch {
            '"' => {
                in_quotes = !in_quotes;
                has_token = true;
            }
            c if c.is_whitespace() && !in_quotes => {
                if has_token {
                    tokens.push(std::mem::take(&mut current));
                    has_token = false;
                }
            }
            c => {
                current.push(c);
                has_token = true;
            }
        }
    }
    if has_token {
        tokens.push(current);
    }
    tokens
}

/// Joins a source-relative path onto `base`, rejecting absolute paths and any
/// parent-directory traversal so a malicious model cannot read files outside
/// its source directory.
pub(crate) fn safe_relative_join(base: &Path, relative: &str) -> Option<std::path::PathBuf> {
    let normalized = relative.trim().replace('\\', "/");
    if normalized.is_empty()
        || normalized.starts_with('/')
        || normalized.as_bytes().get(1) == Some(&b':')
    {
        return None;
    }
    let mut joined = base.to_path_buf();
    for component in Path::new(&normalized).components() {
        match component {
            std::path::Component::Normal(part) => joined.push(part),
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir
            | std::path::Component::RootDir
            | std::path::Component::Prefix(_) => return None,
        }
    }
    Some(joined)
}

/// Extracts the file name from an MTL map statement, ignoring texture option
/// flags (`-s 1 1 1`, `-bm 2`, ...) and surrounding quotes.
fn mtl_texture_path(rest: &str) -> String {
    let tokens = split_quoted_tokens(rest);
    let mut index = 0;
    while index < tokens.len() {
        let token = &tokens[index];
        if token.starts_with('-') {
            index += 1;
            // Consume numeric / on-off option arguments up to the file name.
            while index < tokens.len() {
                let arg = &tokens[index];
                if arg.parse::<f32>().is_ok() || matches!(arg.as_str(), "on" | "off") {
                    index += 1;
                } else {
                    break;
                }
            }
        } else {
            break;
        }
    }
    let path = if index < tokens.len() {
        tokens[index..].join(" ")
    } else {
        rest.trim().to_string()
    };
    path.trim_matches('"').replace('\\', "/")
}

fn resolve_obj_index(raw: &str, count: usize) -> Option<usize> {
    let value: i64 = raw.parse().ok()?;
    let index = if value > 0 {
        value - 1
    } else if value < 0 {
        count as i64 + value
    } else {
        return None;
    };
    if index >= 0 && (index as usize) < count {
        Some(index as usize)
    } else {
        None
    }
}

struct ObjGroup {
    vertices: Vec<MeshVertex>,
    indices: Vec<u32>,
    vertex_map: HashMap<(i64, i64, i64), u32>,
    material: Option<String>,
}

impl ObjGroup {
    fn new(material: Option<String>) -> Self {
        Self {
            vertices: Vec::new(),
            indices: Vec::new(),
            vertex_map: HashMap::new(),
            material,
        }
    }
}

fn import_obj(input: &Path, bytes: &[u8], out_dir: &Path, options: &ImportOptions) -> Result<ImportReport> {
    let text = std::str::from_utf8(bytes)
        .map_err(|_| PipelineError::Import(format!("OBJ '{}' is not UTF-8 text", input.display())))?;
    let input_dir = input.parent().unwrap_or_else(|| Path::new("."));
    let asset_name = asset_name_for(input);

    let mut positions: Vec<Vec3> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let mut normals: Vec<Vec3> = Vec::new();
    let mut mtl_libs: Vec<HashMap<String, ObjMtl>> = Vec::new();
    let mut groups: Vec<ObjGroup> = Vec::new();
    let mut current = ObjGroup::new(None);
    let mut warnings = Vec::new();
    let mut saw_any_mtl = false;
    let mut mtllib_declared = false;

    for (line_no, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut split = line.splitn(2, char::is_whitespace);
        let key = split.next().unwrap_or("");
        let rest = split.next().unwrap_or("").trim();
        match key {
            "v" => {
                let values: Vec<f32> = rest
                    .split_whitespace()
                    .take(3)
                    .filter_map(|part| part.parse().ok())
                    .collect();
                if values.len() == 3 {
                    positions.push(Vec3::new(values[0], values[1], values[2]));
                } else {
                    warnings.push(format!("OBJ line {}: malformed vertex", line_no + 1));
                }
            }
            "vt" => {
                let values: Vec<f32> = rest
                    .split_whitespace()
                    .take(2)
                    .filter_map(|part| part.parse().ok())
                    .collect();
                if !values.is_empty() {
                    uvs.push([values[0], values.get(1).copied().unwrap_or(0.0)]);
                }
            }
            "vn" => {
                let values: Vec<f32> = rest
                    .split_whitespace()
                    .take(3)
                    .filter_map(|part| part.parse().ok())
                    .collect();
                if values.len() == 3 {
                    normals.push(Vec3::new(values[0], values[1], values[2]));
                }
            }
            "mtllib" => {
                let libs = split_quoted_tokens(rest);
                if !libs.is_empty() {
                    mtllib_declared = true;
                }
                for lib in libs {
                    let Some(path) = safe_relative_join(input_dir, &lib) else {
                        warnings.push(format!(
                            "ignored mtllib path outside source directory: '{lib}'"
                        ));
                        continue;
                    };
                    match fs::read_to_string(&path) {
                        Ok(text) => {
                            saw_any_mtl = true;
                            mtl_libs.push(parse_mtl(&text));
                        }
                        Err(err) => warnings.push(format!(
                            "could not read mtllib '{}': {err}",
                            path.display()
                        )),
                    }
                }
            }
            "o" | "g" => {
                // Object/group boundaries split geometry into separate
                // submeshes; `.fpsmesh` v3 stores material indices per submesh
                // and has no field for source node/group names.
                if !current.vertices.is_empty() {
                    let material = current.material.clone();
                    groups.push(std::mem::replace(&mut current, ObjGroup::new(material)));
                }
            }
            "usemtl" => {
                let material = if rest.is_empty() {
                    None
                } else {
                    Some(rest.to_string())
                };
                if !current.vertices.is_empty() {
                    groups.push(std::mem::replace(&mut current, ObjGroup::new(material)));
                } else {
                    current.material = material;
                }
            }
            "f" => {
                let mut face: Vec<u32> = Vec::new();
                let mut face_missing_normal = Vec::new();
                for token in rest.split_whitespace() {
                    let mut parts = token.split('/');
                    let v_part = parts.next().unwrap_or("");
                    let vt_part = parts.next().unwrap_or("");
                    let vn_part = parts.next().unwrap_or("");
                    let Some(pos_idx) = resolve_obj_index(v_part, positions.len()) else {
                        warnings.push(format!(
                            "OBJ line {}: face vertex index '{}' out of range",
                            line_no + 1,
                            v_part
                        ));
                        face.clear();
                        break;
                    };
                    let uv_idx = if vt_part.is_empty() {
                        None
                    } else {
                        resolve_obj_index(vt_part, uvs.len())
                    };
                    let normal_idx = if vn_part.is_empty() {
                        None
                    } else {
                        resolve_obj_index(vn_part, normals.len())
                    };
                    let key = (
                        pos_idx as i64,
                        uv_idx.map(|i| i as i64).unwrap_or(-1),
                        normal_idx.map(|i| i as i64).unwrap_or(-1),
                    );
                    let local = if let Some(&existing) = current.vertex_map.get(&key) {
                        existing
                    } else {
                        let next = current.vertices.len() as u32;
                        let normal = normal_idx
                            .and_then(|i| normals.get(i).copied())
                            .map(|n| n.normalize_or_zero().to_array())
                            .unwrap_or([0.0, 0.0, 0.0]);
                        face_missing_normal.push(normal_idx.is_none());
                        current.vertices.push(MeshVertex {
                            position: positions[pos_idx].to_array(),
                            normal,
                            tangent: [1.0, 0.0, 0.0, 1.0],
                            uv: uv_idx.map(|i| uvs[i]).unwrap_or([0.0, 0.0]),
                            color: [1.0, 1.0, 1.0, 1.0],
                        });
                        current.vertex_map.insert(key, next);
                        next
                    };
                    face.push(local);
                }
                if face.len() >= 3 {
                    for i in 1..face.len() - 1 {
                        current.indices.extend_from_slice(&[face[0], face[i], face[i + 1]]);
                    }
                }
            }
            _ => {}
        }
    }
    if !current.vertices.is_empty() {
        groups.push(current);
    }
    if groups.is_empty() {
        return Err(PipelineError::Import(format!(
            "OBJ '{}' has no face geometry",
            input.display()
        )));
    }
    if mtllib_declared && !saw_any_mtl {
        warnings.push("OBJ references mtllib but none could be parsed".into());
    }

    let mut builder = SceneBuilder::default();
    let mut texture_cache: HashMap<(String, u8), Option<String>> = HashMap::new();
    let mut material_cache: HashMap<String, MeshMaterial> = HashMap::new();
    let lookup_mtl = |name: &str| -> Option<&ObjMtl> {
        mtl_libs
            .iter()
            .find_map(|lib| lib.get(name))
    };

    let mut resolve_texture = |path: &str, role: MipFilter, warnings: &mut Vec<String>| -> Option<String> {
        if !options.copy_textures {
            return None;
        }
        let cache_key = (path.to_string(), role_code(role));
        if let Some(cached) = texture_cache.get(&cache_key) {
            return cached.clone();
        }
        let Some(resolved) = safe_relative_join(input_dir, path) else {
            warnings.push(format!(
                "ignored OBJ texture path outside source directory: '{path}'"
            ));
            texture_cache.insert(cache_key, None);
            return None;
        };
        let result = match fs::read(&resolved) {
            Ok(bytes) => cook_image_bytes(
                &bytes,
                role,
                out_dir,
                &asset_name,
                path,
                options.ktx2,
                warnings,
            ),
            Err(err) => {
                warnings.push(format!("missing OBJ texture '{path}': {err}"));
                None
            }
        };
        texture_cache.insert(cache_key, result.clone());
        result
    };

    for group in &groups {
        if group.indices.is_empty() {
            continue;
        }
        let material_name = group.material.clone().unwrap_or_else(|| "default".to_string());
        let material = if let Some(cached) = material_cache.get(&material_name) {
            cached.clone()
        } else {
            let mtl = lookup_mtl(&material_name).cloned().unwrap_or_default();
            let base_color_texture = mtl
                .map_kd
                .as_deref()
                .and_then(|p| resolve_texture(p, MipFilter::ColorSrgb, &mut warnings));
            let normal_texture = mtl
                .map_normal
                .as_deref()
                .and_then(|p| resolve_texture(p, MipFilter::NormalMap, &mut warnings));
            let emissive_texture = mtl
                .map_ke
                .as_deref()
                .and_then(|p| resolve_texture(p, MipFilter::ColorSrgb, &mut warnings));
            let orm_texture = if options.pack_orm
                && options.copy_textures
                && (mtl.map_ao.is_some() || mtl.map_pr.is_some() || mtl.map_pm.is_some())
            {
                let load = |path: &Option<String>, warnings: &mut Vec<String>| -> Option<image::RgbaImage> {
                    let path = path.as_deref()?;
                    let Some(resolved) = safe_relative_join(input_dir, path) else {
                        warnings.push(format!(
                            "ignored OBJ ORM source outside source directory: '{path}'"
                        ));
                        return None;
                    };
                    match fs::read(resolved) {
                        Ok(bytes) => load_image_rgba(&bytes),
                        Err(err) => {
                            warnings.push(format!("missing OBJ ORM source '{path}': {err}"));
                            None
                        }
                    }
                };
                let ao = load(&mtl.map_ao, &mut warnings);
                let rough = load(&mtl.map_pr, &mut warnings);
                let metal = load(&mtl.map_pm, &mut warnings);
                let packed = pack_orm_images(
                    ao.as_ref().map(|image| (image, OrmChannel::R)),
                    rough.as_ref().map(|image| (image, OrmChannel::R)),
                    metal.as_ref().map(|image| (image, OrmChannel::R)),
                );
                match packed {
                    Some(image) => {
                        let digest = fnv1a64(image.as_raw());
                        let stem = format!(
                            "{}_mat{}_orm_{:016x}",
                            sanitize_component(&asset_name),
                            sanitize_component(&material_name),
                            digest
                        );
                        write_rgba_texture(
                            &image,
                            out_dir,
                            &stem,
                            MipFilter::LinearData,
                            options.ktx2,
                            &mut warnings,
                        )
                    }
                    None => None,
                }
            } else {
                None
            };
            let material = MeshMaterial {
                name: material_name.clone(),
                base_color: mtl.base_color,
                metallic: mtl.metallic,
                roughness: mtl.roughness,
                normal_scale: 1.0,
                occlusion_strength: 1.0,
                emissive: mtl.emissive,
                alpha: mtl.alpha,
                double_sided: false,
                base_color_texture,
                orm_texture,
                normal_texture,
                emissive_texture,
            };
            material_cache.insert(material_name.clone(), material.clone());
            material
        };

        let mut vertices = group.vertices.clone();
        fill_missing_normals(&mut vertices, &group.indices);
        builder.push_piece(
            options,
            0,
            vertices,
            group.indices.clone(),
            material,
            &material_name,
            Mat4::IDENTITY,
        );
    }

    let (mesh, finish_warnings) = builder.finish(
        asset_name,
        "obj",
        input.display().to_string(),
        fnv1a64(bytes),
        options,
    )?;
    warnings.extend(finish_warnings);
    save_report(mesh, warnings, out_dir)
}

// =============================================================================
// STL (ASCII + binary)
// =============================================================================

fn import_stl(input: &Path, bytes: &[u8], out_dir: &Path, options: &ImportOptions) -> Result<ImportReport> {
    let mut builder = SceneBuilder::default();
    let mut vertices: Vec<MeshVertex> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();

    let binary_count = if bytes.len() >= 84 {
        let count = u32::from_le_bytes(bytes[80..84].try_into().expect("4 bytes")) as usize;
        if 84usize.saturating_add(count.saturating_mul(50)) == bytes.len() {
            Some(count)
        } else {
            None
        }
    } else {
        None
    };

    if let Some(count) = binary_count {
        for tri in 0..count {
            let base = 84 + tri * 50;
            let record = &bytes[base..base + 50];
            let normal = Vec3::new(
                f32::from_le_bytes(record[0..4].try_into().expect("4")),
                f32::from_le_bytes(record[4..8].try_into().expect("4")),
                f32::from_le_bytes(record[8..12].try_into().expect("4")),
            );
            let normal = if normal.is_finite() && normal.length_squared() > 1e-12 {
                normal.normalize().to_array()
            } else {
                [0.0, 0.0, 0.0]
            };
            for corner in 0..3 {
                let offset = 12 + corner * 12;
                let position = [
                    f32::from_le_bytes(record[offset..offset + 4].try_into().expect("4")),
                    f32::from_le_bytes(record[offset + 4..offset + 8].try_into().expect("4")),
                    f32::from_le_bytes(record[offset + 8..offset + 12].try_into().expect("4")),
                ];
                indices.push(vertices.len() as u32);
                vertices.push(MeshVertex {
                    position,
                    normal,
                    tangent: [1.0, 0.0, 0.0, 1.0],
                    uv: [0.0, 0.0],
                    color: [1.0, 1.0, 1.0, 1.0],
                });
            }
        }
    } else {
        let text = std::str::from_utf8(bytes).map_err(|_| {
            PipelineError::Import(format!(
                "STL '{}' is neither a valid binary STL nor UTF-8 ASCII STL",
                input.display()
            ))
        })?;
        let mut facet_vertices: Vec<[f32; 3]> = Vec::new();
        let mut facet_normal = [0.0f32; 3];
        let flush_facet = |facet_vertices: &mut Vec<[f32; 3]>,
                           facet_normal: &mut [f32; 3],
                           vertices: &mut Vec<MeshVertex>,
                           indices: &mut Vec<u32>| {
            if facet_vertices.len() == 3 {
                for position in facet_vertices.drain(..) {
                    indices.push(vertices.len() as u32);
                    vertices.push(MeshVertex {
                        position,
                        normal: *facet_normal,
                        tangent: [1.0, 0.0, 0.0, 1.0],
                        uv: [0.0, 0.0],
                        color: [1.0, 1.0, 1.0, 1.0],
                    });
                }
            } else {
                facet_vertices.clear();
            }
            *facet_normal = [0.0; 3];
        };
        for raw in text.lines() {
            let line = raw.trim();
            if let Some(rest) = line.strip_prefix("facet normal") {
                let values: Vec<f32> = rest
                    .split_whitespace()
                    .filter_map(|p| p.parse().ok())
                    .collect();
                if values.len() == 3 {
                    facet_normal = [values[0], values[1], values[2]];
                }
            } else if line.starts_with("vertex") {
                let values: Vec<f32> = line
                    .split_whitespace()
                    .skip(1)
                    .take(3)
                    .filter_map(|p| p.parse().ok())
                    .collect();
                if values.len() == 3 {
                    facet_vertices.push([values[0], values[1], values[2]]);
                }
            } else if line.starts_with("endfacet") {
                flush_facet(
                    &mut facet_vertices,
                    &mut facet_normal,
                    &mut vertices,
                    &mut indices,
                );
            }
        }
        if !facet_vertices.is_empty() {
            flush_facet(
                &mut facet_vertices,
                &mut facet_normal,
                &mut vertices,
                &mut indices,
            );
        }
    }

    if indices.is_empty() {
        return Err(PipelineError::Import(format!(
            "STL '{}' contains no triangles",
            input.display()
        )));
    }
    fill_missing_normals(&mut vertices, &indices);
    builder.push_piece(
        options,
        0,
        vertices,
        indices,
        MeshMaterial::white("stl_default"),
        "stl_default",
        Mat4::IDENTITY,
    );
    let (mesh, warnings) = builder.finish(
        asset_name_for(input),
        "stl",
        input.display().to_string(),
        fnv1a64(bytes),
        options,
    )?;
    save_report(mesh, warnings, out_dir)
}

// =============================================================================
// PLY (ASCII / binary little & big endian)
// =============================================================================

/// Hard caps so malformed/hostile PLY headers cannot trigger unbounded loops or
/// allocations. Real meshes imported by this pipeline stay far below these.
const MAX_PLY_ELEMENT_COUNT: usize = 4_000_000;
const MAX_PLY_LIST_COUNT: usize = 4_000_000;

fn ply_list_count(value: f64, context: &str) -> Result<usize> {
    if !value.is_finite() || value < 0.0 || value.fract() != 0.0 {
        return Err(PipelineError::Import(format!(
            "PLY: invalid list count {value} for {context}"
        )));
    }
    if value > MAX_PLY_LIST_COUNT as f64 {
        return Err(PipelineError::Import(format!(
            "PLY: list count {value} for {context} exceeds {MAX_PLY_LIST_COUNT} item limit"
        )));
    }
    Ok(value as usize)
}

/// Normalizes a vertex color channel using the property's declared PLY scalar
/// type (integer color types scale by their type maximum; float/double values
/// are already in 0..1).
fn ply_color_channel(value: f64, ty: Option<&str>) -> f32 {
    if !value.is_finite() {
        return 0.0;
    }
    let max = match ty {
        Some("uchar" | "uint8") => 255.0,
        Some("char" | "int8") => 127.0,
        Some("ushort" | "uint16") => 65_535.0,
        Some("short" | "int16") => 32_767.0,
        Some("uint" | "uint32") => 4_294_967_295.0,
        Some("int" | "int32") => 2_147_483_647.0,
        Some("float" | "float32" | "double" | "float64") => {
            return value.clamp(0.0, 1.0) as f32;
        }
        _ => {
            // Unknown declared type: keep the legacy heuristic only for values
            // that clearly look like 0..255 byte colors.
            if value > 1.0 {
                255.0
            } else {
                return value.clamp(0.0, 1.0) as f32;
            }
        }
    };
    (value.max(0.0) / max).clamp(0.0, 1.0) as f32
}

#[derive(Clone)]
enum PlyProp {
    Scalar { name: String, ty: String },
    List {
        name: String,
        count_ty: String,
        item_ty: String,
    },
}

#[derive(Clone)]
struct PlyElement {
    name: String,
    count: usize,
    props: Vec<PlyProp>,
}

enum PlySource<'a> {
    Ascii(std::str::SplitWhitespace<'a>),
    Binary {
        bytes: &'a [u8],
        pos: usize,
        big_endian: bool,
    },
}

impl<'a> PlySource<'a> {
    fn next_scalar(&mut self, ty: &str) -> Result<f64> {
        match self {
            Self::Ascii(tokens) => {
                let token = tokens
                    .next()
                    .ok_or_else(|| PipelineError::Import("PLY ASCII data ended early".into()))?;
                let value: f64 = token.parse().map_err(|_| {
                    PipelineError::Import(format!("PLY ASCII: invalid number '{token}'"))
                })?;
                Ok(value)
            }
            Self::Binary {
                bytes,
                pos,
                big_endian,
            } => {
                let read = |len: usize, pos: &mut usize| -> Result<&[u8]> {
                    if *pos + len > bytes.len() {
                        return Err(PipelineError::Import("PLY binary data ended early".into()));
                    }
                    let slice = &bytes[*pos..*pos + len];
                    *pos += len;
                    Ok(slice)
                };
                let value = match ty {
                    "char" | "int8" => read(1, pos)?[0] as i8 as f64,
                    "uchar" | "uint8" => read(1, pos)?[0] as f64,
                    "short" | "int16" => {
                        let b = read(2, pos)?;
                        let arr = [b[0], b[1]];
                        (if *big_endian { i16::from_be_bytes(arr) } else { i16::from_le_bytes(arr) }) as f64
                    }
                    "ushort" | "uint16" => {
                        let b = read(2, pos)?;
                        let arr = [b[0], b[1]];
                        (if *big_endian { u16::from_be_bytes(arr) } else { u16::from_le_bytes(arr) }) as f64
                    }
                    "int" | "int32" => {
                        let b = read(4, pos)?;
                        let arr = [b[0], b[1], b[2], b[3]];
                        (if *big_endian { i32::from_be_bytes(arr) } else { i32::from_le_bytes(arr) }) as f64
                    }
                    "uint" | "uint32" => {
                        let b = read(4, pos)?;
                        let arr = [b[0], b[1], b[2], b[3]];
                        (if *big_endian { u32::from_be_bytes(arr) } else { u32::from_le_bytes(arr) }) as f64
                    }
                    "float" | "float32" => {
                        let b = read(4, pos)?;
                        let arr = [b[0], b[1], b[2], b[3]];
                        (if *big_endian { f32::from_be_bytes(arr) } else { f32::from_le_bytes(arr) }) as f64
                    }
                    "double" | "float64" => {
                        let b = read(8, pos)?;
                        let arr = [b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]];
                        if *big_endian { f64::from_be_bytes(arr) } else { f64::from_le_bytes(arr) }
                    }
                    other => {
                        return Err(PipelineError::Import(format!(
                            "PLY: unsupported property type '{other}'"
                        )))
                    }
                };
                Ok(value)
            }
        }
    }
}

fn import_ply(input: &Path, bytes: &[u8], out_dir: &Path, options: &ImportOptions) -> Result<ImportReport> {
    // Header is ASCII line-based; binary payload begins right after `end_header\n`.
    let mut cursor = 0usize;
    let mut header_lines: Vec<String> = Vec::new();
    let mut body_start = None;
    while cursor < bytes.len() {
        let line_end = bytes[cursor..]
            .iter()
            .position(|b| *b == b'\n')
            .map(|offset| cursor + offset)
            .unwrap_or(bytes.len());
        let line = String::from_utf8_lossy(&bytes[cursor..line_end])
            .trim_end_matches('\r')
            .to_string();
        let next = (line_end + 1).min(bytes.len());
        header_lines.push(line.clone());
        if line.trim() == "end_header" {
            body_start = Some(next);
            break;
        }
        cursor = next;
    }
    let body_start = body_start
        .ok_or_else(|| PipelineError::Import("PLY: missing end_header".into()))?;

    let mut ascii = true;
    let mut big_endian = false;
    let mut elements: Vec<PlyElement> = Vec::new();
    for (line_no, raw) in header_lines.iter().enumerate() {
        if line_no == 0 {
            if raw.trim() != "ply" {
                return Err(PipelineError::Import("PLY: missing 'ply' magic".into()));
            }
            continue;
        }
        let parts: Vec<&str> = raw.split_whitespace().collect();
        if parts.is_empty() {
            continue;
        }
        match parts[0] {
            "format" => match parts.get(1).copied() {
                Some("ascii") => ascii = true,
                Some("binary_little_endian") => ascii = false,
                Some("binary_big_endian") => {
                    ascii = false;
                    big_endian = true;
                }
                other => {
                    return Err(PipelineError::Import(format!(
                        "PLY: unsupported format {:?}",
                        other
                    )))
                }
            },
            "element" => {
                if parts.len() < 3 {
                    return Err(PipelineError::Import("PLY: malformed element line".into()));
                }
                let count: usize = parts[2]
                    .parse()
                    .map_err(|_| PipelineError::Import(format!("PLY: bad element count '{}'", parts[2])))?;
                if count > MAX_PLY_ELEMENT_COUNT {
                    return Err(PipelineError::Import(format!(
                        "PLY: element '{}' count {} exceeds {} limit",
                        parts[1], count, MAX_PLY_ELEMENT_COUNT
                    )));
                }
                elements.push(PlyElement {
                    name: parts[1].to_string(),
                    count,
                    props: Vec::new(),
                });
            }
            "property" => {
                let Some(element) = elements.last_mut() else {
                    return Err(PipelineError::Import("PLY: property before element".into()));
                };
                if parts.get(1).copied() == Some("list") {
                    if parts.len() < 5 {
                        return Err(PipelineError::Import("PLY: malformed list property".into()));
                    }
                    element.props.push(PlyProp::List {
                        name: parts[4].to_string(),
                        count_ty: parts[2].to_string(),
                        item_ty: parts[3].to_string(),
                    });
                } else {
                    if parts.len() < 3 {
                        return Err(PipelineError::Import("PLY: malformed scalar property".into()));
                    }
                    element.props.push(PlyProp::Scalar {
                        name: parts[2].to_string(),
                        ty: parts[1].to_string(),
                    });
                }
            }
            _ => {}
        }
    }

    let mut source = if ascii {
        let text = std::str::from_utf8(&bytes[body_start..])
            .map_err(|_| PipelineError::Import("PLY ASCII body is not UTF-8".into()))?;
        PlySource::Ascii(text.split_whitespace())
    } else {
        PlySource::Binary {
            bytes: &bytes[body_start..],
            pos: 0,
            big_endian,
        }
    };

    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut normals: Vec<Option<[f32; 3]>> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let mut colors: Vec<[f32; 4]> = Vec::new();
    let mut faces: Vec<Vec<u32>> = Vec::new();

    for element in &elements {
        match element.name.as_str() {
            "vertex" => {
                for _ in 0..element.count {
                    let mut props: HashMap<&str, f64> = HashMap::new();
                    let mut prop_types: HashMap<&str, &str> = HashMap::new();
                    for prop in &element.props {
                        match prop {
                            PlyProp::Scalar { name, ty } => {
                                let value = source.next_scalar(ty)?;
                                props.insert(name.as_str(), value);
                                prop_types.insert(name.as_str(), ty.as_str());
                            }
                            PlyProp::List {
                                name,
                                count_ty,
                                item_ty,
                            } => {
                                let count =
                                    ply_list_count(source.next_scalar(count_ty)?, name)?;
                                for _ in 0..count {
                                    source.next_scalar(item_ty)?;
                                }
                            }
                        }
                    }
                    let x = props.get("x").copied().unwrap_or(0.0) as f32;
                    let y = props.get("y").copied().unwrap_or(0.0) as f32;
                    let z = props.get("z").copied().unwrap_or(0.0) as f32;
                    if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                        return Err(PipelineError::Import(format!(
                            "PLY '{}' has a non-finite vertex position",
                            input.display()
                        )));
                    }
                    positions.push([x, y, z]);
                    let normal = match (
                        props.get("nx").copied(),
                        props.get("ny").copied(),
                        props.get("nz").copied(),
                    ) {
                        (Some(nx), Some(ny), Some(nz)) => {
                            let n = Vec3::new(nx as f32, ny as f32, nz as f32);
                            if n.is_finite() && n.length_squared() > 1e-10 {
                                Some(n.normalize().to_array())
                            } else {
                                None
                            }
                        }
                        _ => None,
                    };
                    normals.push(normal);
                    let u = props
                        .get("u")
                        .or_else(|| props.get("s"))
                        .or_else(|| props.get("texture_u"))
                        .copied()
                        .unwrap_or(0.0) as f32;
                    let v = props
                        .get("v")
                        .or_else(|| props.get("t"))
                        .or_else(|| props.get("texture_v"))
                        .copied()
                        .unwrap_or(0.0) as f32;
                    uvs.push([if u.is_finite() { u } else { 0.0 }, 1.0 - if v.is_finite() { v } else { 0.0 }]);
                    let channel = |aliases: &[&str], default: f64| -> f32 {
                        for alias in aliases {
                            if let Some(value) = props.get(alias) {
                                return ply_color_channel(*value, prop_types.get(alias).copied());
                            }
                        }
                        default.clamp(0.0, 1.0) as f32
                    };
                    if props.contains_key("red")
                        || props.contains_key("r")
                        || props.contains_key("green")
                        || props.contains_key("g")
                        || props.contains_key("blue")
                        || props.contains_key("b")
                    {
                        colors.push([
                            channel(&["red", "r"], 255.0),
                            channel(&["green", "g"], 255.0),
                            channel(&["blue", "b"], 255.0),
                            channel(&["alpha", "a"], 255.0),
                        ]);
                    } else {
                        colors.push([1.0, 1.0, 1.0, 1.0]);
                    }
                }
            }
            "face" => {
                for _ in 0..element.count {
                    let mut face: Vec<u32> = Vec::new();
                    let mut face_valid = true;
                    for prop in &element.props {
                        match prop {
                            PlyProp::Scalar { ty, .. } => {
                                source.next_scalar(ty)?;
                            }
                            PlyProp::List {
                                name,
                                count_ty,
                                item_ty,
                            } => {
                                let count = ply_list_count(source.next_scalar(count_ty)?, name)?;
                                let is_face_list =
                                    name.contains("vertex") || name.contains("index");
                                let mut values =
                                    Vec::with_capacity(if is_face_list { count.min(1024) } else { 0 });
                                for _ in 0..count {
                                    let value = source.next_scalar(item_ty)?;
                                    if is_face_list {
                                        if !value.is_finite()
                                            || value < 0.0
                                            || value > u32::MAX as f64
                                            || value.fract() != 0.0
                                        {
                                            face_valid = false;
                                        } else {
                                            values.push(value as u32);
                                        }
                                    }
                                }
                                if is_face_list && face.is_empty() && face_valid {
                                    face = values;
                                }
                            }
                        }
                    }
                    if face_valid && face.len() >= 3 {
                        faces.push(face);
                    }
                }
            }
            _ => {
                for _ in 0..element.count {
                    for prop in &element.props {
                        match prop {
                            PlyProp::Scalar { ty, .. } => {
                                source.next_scalar(ty)?;
                            }
                            PlyProp::List {
                                name,
                                count_ty,
                                item_ty,
                                ..
                            } => {
                                let count = ply_list_count(source.next_scalar(count_ty)?, name)?;
                                for _ in 0..count {
                                    source.next_scalar(item_ty)?;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if positions.is_empty() || faces.is_empty() {
        return Err(PipelineError::Import(format!(
            "PLY '{}' has no mesh geometry ({} vertices, {} faces)",
            input.display(),
            positions.len(),
            faces.len()
        )));
    }

    let mut vertices: Vec<MeshVertex> = Vec::with_capacity(positions.len());
    for index in 0..positions.len() {
        vertices.push(MeshVertex {
            position: positions[index],
            normal: normals[index].unwrap_or([0.0, 0.0, 0.0]),
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv: uvs[index],
            color: colors[index],
        });
    }
    let mut indices: Vec<u32> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();
    let mut dropped_faces = 0usize;
    for face in faces {
        if face.iter().any(|&i| i as usize >= positions.len()) {
            dropped_faces += 1;
            continue;
        }
        for i in 1..face.len() - 1 {
            indices.extend_from_slice(&[face[0], face[i], face[i + 1]]);
        }
    }
    if dropped_faces > 0 {
        warnings.push(format!(
            "PLY: dropped {dropped_faces} face(s) referencing out-of-range vertices"
        ));
    }
    if indices.is_empty() {
        return Err(PipelineError::Import(format!(
            "PLY '{}' produced no valid triangles",
            input.display()
        )));
    }
    fill_missing_normals(&mut vertices, &indices);

    let mut builder = SceneBuilder::default();
    builder.push_piece(
        options,
        0,
        vertices,
        indices,
        MeshMaterial::white("ply_default"),
        "ply_default",
        Mat4::IDENTITY,
    );
    let (mesh, finish_warnings) = builder.finish(
        asset_name_for(input),
        "ply",
        input.display().to_string(),
        fnv1a64(bytes),
        options,
    )?;
    warnings.extend(finish_warnings);
    save_report(mesh, warnings, out_dir)
}

// =============================================================================
// three.js Object3D / Scene JSON
// =============================================================================

fn decode_base64(input: &str) -> Option<Vec<u8>> {
    let table = |b: u8| -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' | b'-' => Some(62),
            b'/' | b'_' => Some(63),
            _ => None,
        }
    };
    let cleaned: Vec<u8> = input
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    let mut out = Vec::with_capacity(cleaned.len() * 3 / 4);
    let mut buffer = 0u32;
    let mut bits = 0u32;
    for byte in cleaned {
        if byte == b'=' {
            break;
        }
        let value = table(byte)? as u32;
        buffer = (buffer << 6) | value;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buffer >> bits) & 0xff) as u8);
        }
    }
    Some(out)
}

fn parse_data_uri(uri: &str) -> Option<Vec<u8>> {
    let (meta, data) = uri.split_once(',')?;
    if !meta.contains(";base64") {
        return None;
    }
    decode_base64(data)
}

fn json_value_index_or_uuid(items: &[serde_json::Value], reference: &serde_json::Value) -> Option<usize> {
    if let Some(number) = reference.as_u64() {
        return ((number as usize) < items.len()).then_some(number as usize);
    }
    if let Some(text) = reference.as_str() {
        if let Ok(index) = text.parse::<usize>() {
            if index < items.len() {
                return Some(index);
            }
        }
        return items
            .iter()
            .position(|item| item.get("uuid").and_then(|u| u.as_str()) == Some(text));
    }
    if let Some(object) = reference.as_object() {
        if let Some(uuid) = object.get("uuid").and_then(|u| u.as_str()) {
            if let Some(index) = items
                .iter()
                .position(|item| item.get("uuid").and_then(|u| u.as_str()) == Some(uuid))
            {
                return Some(index);
            }
        }
        if let Some(index) = object.get("index").and_then(|i| i.as_u64()) {
            if (index as usize) < items.len() {
                return Some(index as usize);
            }
        }
    }
    None
}

/// Resolves a material texture reference (index, UUID, or inline object) to
/// the raw image URL string.
fn three_texture_url(
    reference: &serde_json::Value,
    textures: &[serde_json::Value],
    images: &[serde_json::Value],
) -> Option<String> {
    let texture_entry: Option<serde_json::Value> = if reference.is_object()
        && (reference.get("source").is_some() || reference.get("url").is_some())
    {
        Some(reference.clone())
    } else {
        json_value_index_or_uuid(textures, reference).map(|index| textures[index].clone())
    };
    let entry = texture_entry?;
    if let Some(url) = entry.get("url").and_then(|u| u.as_str()) {
        return Some(url.to_string());
    }
    if let Some(source) = entry.get("source") {
        if let Some(url) = source.get("url").and_then(|u| u.as_str()) {
            return Some(url.to_string());
        }
        if let Some(index) = json_value_index_or_uuid(images, source) {
            return images[index]
                .get("url")
                .and_then(|u| u.as_str())
                .map(str::to_string);
        }
        if let Some(text) = source.as_str() {
            if let Some(index) = json_value_index_or_uuid(images, source) {
                return images[index]
                    .get("url")
                    .and_then(|u| u.as_str())
                    .map(str::to_string);
            }
            if text.starts_with("data:") || text.contains('/') || text.contains('.') {
                return Some(text.to_string());
            }
        }
    }
    if let Some(reference_str) = reference.as_str() {
        if reference_str.starts_with("data:") || reference_str.contains('/') || reference_str.contains('.') {
            return Some(reference_str.to_string());
        }
    }
    if let Some(url) = reference.get("url").and_then(|u| u.as_str()) {
        return Some(url.to_string());
    }
    None
}

struct ThreeAssets<'a> {
    textures: &'a [serde_json::Value],
    images: &'a [serde_json::Value],
    input_dir: &'a Path,
    out_dir: &'a Path,
    asset_name: &'a str,
    options: &'a ImportOptions,
    cache: HashMap<(String, u8), Option<String>>,
    image_cache: HashMap<String, Option<Vec<u8>>>,
    warnings: &'a mut Vec<String>,
}

impl<'a> ThreeAssets<'a> {
    fn load_url_bytes(&mut self, url: &str) -> Option<Vec<u8>> {
        if let Some(cached) = self.image_cache.get(url) {
            return cached.clone();
        }
        let bytes = if url.starts_with("data:") {
            match parse_data_uri(url) {
                Some(bytes) => Some(bytes),
                None => {
                    self.warnings
                        .push("three.js: unsupported or malformed data URI texture".into());
                    None
                }
            }
        } else if url.contains("://")
            || url.starts_with("http:")
            || url.starts_with("https:")
            || url.starts_with("file:")
        {
            self.warnings.push(format!(
                "three.js: refusing non-embedded URL texture '{url}' (use a data: URI or a relative file)"
            ));
            None
        } else {
            let Some(path) = safe_relative_join(self.input_dir, url) else {
                self.warnings.push(format!(
                    "three.js: ignored texture path outside source directory: '{url}'"
                ));
                self.image_cache.insert(url.to_string(), None);
                return None;
            };
            match fs::read(&path) {
                Ok(bytes) => Some(bytes),
                Err(err) => {
                    self.warnings
                        .push(format!("three.js: missing texture '{}': {err}", path.display()));
                    None
                }
            }
        };
        self.image_cache.insert(url.to_string(), bytes.clone());
        bytes
    }

    fn load_rgba(&mut self, reference: &serde_json::Value) -> Option<image::RgbaImage> {
        let url = three_texture_url(reference, self.textures, self.images)?;
        let bytes = self.load_url_bytes(&url)?;
        match load_image_rgba(&bytes) {
            Some(image) => Some(image),
            None => {
                self.warnings
                    .push(format!("three.js: could not decode texture for '{}'", url));
                None
            }
        }
    }

    fn cook_texture(&mut self, reference: &serde_json::Value, role: MipFilter) -> Option<String> {
        if !self.options.copy_textures {
            return None;
        }
        let url = three_texture_url(reference, self.textures, self.images)?;
        let key = (url.clone(), role_code(role));
        if let Some(cached) = self.cache.get(&key) {
            return cached.clone();
        }
        let result = match self.load_url_bytes(&url) {
            Some(bytes) => cook_image_bytes(
                &bytes,
                role,
                self.out_dir,
                self.asset_name,
                "three",
                self.options.ktx2,
                self.warnings,
            ),
            None => None,
        };
        self.cache.insert(key, result.clone());
        result
    }

    fn cook_orm(&mut self, material: &serde_json::Value, material_index: usize) -> Option<String> {
        if !self.options.pack_orm || !self.options.copy_textures {
            return None;
        }
        let ao_ref = material.get("aoMap").filter(|v| !v.is_null());
        let rough_ref = material.get("roughnessMap").filter(|v| !v.is_null());
        let metal_ref = material.get("metalnessMap").filter(|v| !v.is_null());
        if ao_ref.is_none() && rough_ref.is_none() && metal_ref.is_none() {
            return None;
        }
        // Clone refs because loading mutably borrows self.
        let ao = ao_ref.cloned().and_then(|r| self.load_rgba(&r));
        let rough = rough_ref.cloned().and_then(|r| self.load_rgba(&r));
        let metal = metal_ref.cloned().and_then(|r| self.load_rgba(&r));
        let packed = pack_orm_images(
            ao.as_ref().map(|image| (image, OrmChannel::R)),
            rough.as_ref().map(|image| (image, OrmChannel::G)),
            metal.as_ref().map(|image| (image, OrmChannel::B)),
        )?;
        let stem = format!(
            "{}_mat{}_orm_{:016x}",
            sanitize_component(self.asset_name),
            material_index,
            fnv1a64(packed.as_raw())
        );
        write_rgba_texture(
            &packed,
            self.out_dir,
            &stem,
            MipFilter::LinearData,
            self.options.ktx2,
            self.warnings,
        )
    }
}

fn srgb_channel_to_linear(value: f32) -> f32 {
    if value <= 0.04045 {
        value / 12.92
    } else {
        ((value + 0.055) / 1.055).powf(2.4)
    }
}

fn three_color(value: Option<&serde_json::Value>, default: [f32; 3]) -> [f32; 3] {
    let Some(value) = value else {
        return default;
    };
    if let Some(number) = value.as_u64() {
        let r = ((number >> 16) & 0xff) as f32 / 255.0;
        let g = ((number >> 8) & 0xff) as f32 / 255.0;
        let b = (number & 0xff) as f32 / 255.0;
        return [
            srgb_channel_to_linear(r),
            srgb_channel_to_linear(g),
            srgb_channel_to_linear(b),
        ];
    }
    if let Some(text) = value.as_str() {
        let hex = text.trim_start_matches('#');
        if hex.len() == 6 {
            if let Ok(number) = u32::from_str_radix(hex, 16) {
                let r = ((number >> 16) & 0xff) as f32 / 255.0;
                let g = ((number >> 8) & 0xff) as f32 / 255.0;
                let b = (number & 0xff) as f32 / 255.0;
                return [
                    srgb_channel_to_linear(r),
                    srgb_channel_to_linear(g),
                    srgb_channel_to_linear(b),
                ];
            }
        }
    }
    if let Some(array) = value.as_array() {
        if array.len() >= 3 {
            return [
                array[0].as_f64().unwrap_or(default[0] as f64) as f32,
                array[1].as_f64().unwrap_or(default[1] as f64) as f32,
                array[2].as_f64().unwrap_or(default[2] as f64) as f32,
            ];
        }
    }
    default
}

fn three_material(
    material: &serde_json::Value,
    index: usize,
    assets: &mut ThreeAssets,
) -> MeshMaterial {
    let base_rgb = three_color(material.get("color"), [1.0, 1.0, 1.0]);
    let opacity = material
        .get("opacity")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(1.0)
        .clamp(0.0, 1.0);
    let transparent = material
        .get("transparent")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let alpha = if opacity < 0.999 || transparent {
        if material.get("alphaTest").and_then(|v| v.as_f64()).unwrap_or(0.0) > 0.0 {
            AlphaMode::Mask(material["alphaTest"].as_f64().unwrap_or(0.5) as f32)
        } else {
            AlphaMode::Blend
        }
    } else if let Some(alpha_test) = material.get("alphaTest").and_then(|v| v.as_f64()) {
        if alpha_test > 0.0 {
            AlphaMode::Mask(alpha_test as f32)
        } else {
            AlphaMode::Opaque
        }
    } else {
        AlphaMode::Opaque
    };
    let metallic = material
        .get("metalness")
        .or_else(|| material.get("metallic"))
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(0.0);
    let roughness = material
        .get("roughness")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(0.8);
    let normal_scale = material
        .get("normalScale")
        .and_then(|value| {
            value
                .as_f64()
                .map(|v| v as f32)
                .or_else(|| {
                    value
                        .as_array()
                        .and_then(|a| a.first())
                        .and_then(|v| v.as_f64())
                        .map(|v| v as f32)
                })
                .or_else(|| value.get("x").and_then(|v| v.as_f64()).map(|v| v as f32))
        })
        .unwrap_or(1.0);
    let occlusion_strength = material
        .get("aoMapIntensity")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(1.0);

    let base_color_texture = material
        .get("map")
        .filter(|v| !v.is_null())
        .and_then(|reference| assets.cook_texture(reference, MipFilter::ColorSrgb));
    let normal_texture = material
        .get("normalMap")
        .filter(|v| !v.is_null())
        .and_then(|reference| assets.cook_texture(reference, MipFilter::NormalMap));
    let emissive_texture = material
        .get("emissiveMap")
        .filter(|v| !v.is_null())
        .and_then(|reference| assets.cook_texture(reference, MipFilter::ColorSrgb));
    let mut orm_texture = assets.cook_orm(material, index);
    if orm_texture.is_none() {
        // Some exporters only provide a packed metalnessRoughness map.
        if let Some(reference) = material
            .get("metalnessRoughnessMap")
            .or_else(|| material.get("roughnessMetalnessMap"))
            .filter(|v| !v.is_null())
            .cloned()
        {
            if assets.options.pack_orm && assets.options.copy_textures {
                let packed = assets.load_rgba(&reference);
                if let Some(image) = packed {
                    let stem = format!(
                        "{}_mat{}_orm_{:016x}",
                        sanitize_component(assets.asset_name),
                        index,
                        fnv1a64(image.as_raw())
                    );
                    orm_texture = write_rgba_texture(
                        &image,
                        assets.out_dir,
                        &stem,
                        MipFilter::LinearData,
                        assets.options.ktx2,
                        assets.warnings,
                    );
                }
            }
        }
    }

    MeshMaterial {
        name: material
            .get("name")
            .and_then(|v| v.as_str())
            .filter(|n| !n.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| format!("material_{index}")),
        base_color: [base_rgb[0], base_rgb[1], base_rgb[2], opacity],
        metallic: metallic.clamp(0.0, 1.0),
        roughness: roughness.clamp(0.0, 1.0),
        normal_scale,
        occlusion_strength,
        emissive: three_color(material.get("emissive"), [0.0, 0.0, 0.0]),
        alpha,
        double_sided: material
            .get("side")
            .and_then(|v| v.as_u64())
            .map(|side| side == 2)
            .unwrap_or(false),
        base_color_texture,
        orm_texture,
        normal_texture,
        emissive_texture,
    }
}

fn three_attribute(geometry: &serde_json::Value, name: &str) -> Option<(usize, Vec<f32>)> {
    let data = geometry.get("data").unwrap_or(geometry);
    let attribute = data.get("attributes")?.get(name)?;
    let item_size = attribute
        .get("itemSize")
        .and_then(|v| v.as_u64())
        .unwrap_or(1) as usize;
    let array = attribute.get("array")?.as_array()?;
    let mut values = Vec::with_capacity(array.len());
    for value in array {
        values.push(value.as_f64()? as f32);
    }
    Some((item_size, values))
}

fn three_index_buffer(geometry: &serde_json::Value) -> Option<Vec<u32>> {
    let data = geometry.get("data").unwrap_or(geometry);
    let index = data.get("index")?;
    let array = if let Some(array) = index.as_array() {
        array
    } else {
        index.get("array")?.as_array()?
    };
    let mut out = Vec::with_capacity(array.len());
    for value in array {
        let index = value.as_u64()?;
        if index > u32::MAX as u64 {
            return None;
        }
        out.push(index as u32);
    }
    Some(out)
}

fn three_node_matrix(node: &serde_json::Value) -> Mat4 {
    if let Some(array) = node.get("matrix").and_then(|v| v.as_array()) {
        if array.len() == 16 {
            let mut values = [0.0f32; 16];
            let mut ok = true;
            for (slot, value) in values.iter_mut().zip(array) {
                match value.as_f64() {
                    Some(v) => *slot = v as f32,
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                return Mat4::from_cols_array(&values);
            }
        }
    }
    let read_vec3 = |key: &str, default: [f32; 3]| -> Vec3 {
        node.get(key)
            .and_then(|v| v.as_array())
            .map(|a| {
                Vec3::new(
                    a.first().and_then(|v| v.as_f64()).unwrap_or(default[0] as f64) as f32,
                    a.get(1).and_then(|v| v.as_f64()).unwrap_or(default[1] as f64) as f32,
                    a.get(2).and_then(|v| v.as_f64()).unwrap_or(default[2] as f64) as f32,
                )
            })
            .unwrap_or(Vec3::from_array(default))
    };
    let translation = read_vec3("position", [0.0, 0.0, 0.0]);
    let scale = read_vec3("scale", [1.0, 1.0, 1.0]);
    let rotation = node
        .get("quaternion")
        .and_then(|v| v.as_array())
        .map(|a| {
            Quat::from_xyzw(
                a.first().and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
                a.get(1).and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
                a.get(2).and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
                a.get(3).and_then(|v| v.as_f64()).unwrap_or(1.0) as f32,
            )
        })
        .unwrap_or(Quat::IDENTITY);
    Mat4::from_scale_rotation_translation(scale, rotation, translation)
}

fn three_material_index(
    node_material: Option<&serde_json::Value>,
    materials: &[serde_json::Value],
    fallback: usize,
) -> Option<usize> {
    let value = node_material?;
    if let Some(array) = value.as_array() {
        let entry = array.get(fallback).or_else(|| array.first())?;
        return json_value_index_or_uuid(materials, entry);
    }
    json_value_index_or_uuid(materials, value)
}

#[allow(clippy::too_many_arguments)]
fn process_three_node(
    node: &serde_json::Value,
    parent: Mat4,
    lod_override: Option<u8>,
    collision_ancestor: bool,
    builder: &mut SceneBuilder,
    assets: &mut ThreeAssets,
    material_cache: &mut HashMap<usize, MeshMaterial>,
    materials: &[serde_json::Value],
    geometries: &[serde_json::Value],
    options: &ImportOptions,
) {
    if node.get("visible").and_then(|v| v.as_bool()) == Some(false) && node.get("type").and_then(|t| t.as_str()) == Some("Mesh") {
        // Keep processing children but skip invisible mesh rendering.
        for child in node
            .get("children")
            .and_then(|c| c.as_array())
            .into_iter()
            .flatten()
        {
            process_three_node(
                child,
                parent * three_node_matrix(node),
                lod_override,
                collision_ancestor,
                builder,
                assets,
                material_cache,
                materials,
                geometries,
                options,
            );
        }
        return;
    }
    let world = parent * three_node_matrix(node);
    let name = node.get("name").and_then(|v| v.as_str()).unwrap_or("");
    let collision = collision_ancestor || is_collision_name(name);
    let level = lod_level(name).or(lod_override);
    let is_socket = socket_name(name).is_some();
    if let Some(socket) = socket_name(name) {
        builder.record_socket(socket, world);
    }

    if let Some(geometry_ref) = node.get("geometry") {
        if let Some(geometry_index) = json_value_index_or_uuid(geometries, geometry_ref) {
            let geometry = &geometries[geometry_index];
            if let Some((_, positions)) = three_attribute(geometry, "position") {
                let vertex_count = positions.len() / 3;
                let geometry_data = geometry.get("data").unwrap_or(geometry);
                let raw_normals = three_attribute(geometry, "normal");
                let raw_uvs = three_attribute(geometry, "uv");
                let raw_colors = three_attribute(geometry, "color");
                let raw_indices = three_index_buffer(geometry).unwrap_or_else(|| {
                    (0..vertex_count as u32).collect()
                });
                let valid_indices = raw_indices.len() % 3 == 0
                    && raw_indices.iter().all(|&i| (i as usize) < vertex_count);
                if !valid_indices {
                    builder.warnings.push(format!(
                        "three.js: skipped mesh '{}' with invalid index buffer",
                        name
                    ));
                } else if collision {
                    let positions3: Vec<[f32; 3]> = (0..vertex_count)
                        .map(|i| [positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2]])
                        .collect();
                    builder.push_collision(&positions3, &raw_indices, world);
                } else if !is_socket && vertex_count > 0 && !raw_indices.is_empty() {
                    let mut base_vertices: Vec<MeshVertex> = Vec::with_capacity(vertex_count);
                    for i in 0..vertex_count {
                        let position = [positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2]];
                        let normal = raw_normals
                            .as_ref()
                            .filter(|(size, values)| *size >= 3 && values.len() >= (i + 1) * size)
                            .map(|(size, values)| {
                                [
                                    values[i * size],
                                    values[i * size + 1],
                                    values[i * size + 2],
                                ]
                            })
                            .unwrap_or([0.0, 0.0, 0.0]);
                        let uv = raw_uvs
                            .as_ref()
                            .filter(|(size, values)| *size >= 2 && values.len() >= (i + 1) * size)
                            .map(|(size, values)| {
                                [values[i * size], 1.0 - values[i * size + 1]]
                            })
                            .unwrap_or([0.0, 0.0]);
                        let mut color = [1.0f32; 4];
                        if let Some((size, values)) = raw_colors.as_ref() {
                            if *size >= 3 && values.len() >= (i + 1) * size {
                                let mut channels = [1.0f32; 4];
                                for c in 0..(*size).min(4) {
                                    channels[c] = values[i * size + c];
                                }
                                let normalized = geometry_data
                                    .get("attributes")
                                    .and_then(|a| a.get("color"))
                                    .and_then(|c| c.get("normalized"))
                                    .and_then(|n| n.as_bool())
                                    .unwrap_or(false);
                                for c in 0..(*size).min(4) {
                                    if normalized {
                                        channels[c] = (channels[c] / 255.0).clamp(0.0, 1.0);
                                    } else if channels[c] > 1.0 {
                                        // Legacy unannotated integer colors: treat > 1 as 0..255.
                                        channels[c] = (channels[c] / 255.0).clamp(0.0, 1.0);
                                    }
                                }
                                color = channels;
                            }
                        }
                        base_vertices.push(MeshVertex {
                            position,
                            normal,
                            tangent: [1.0, 0.0, 0.0, 1.0],
                            uv,
                            color,
                        });
                    }
                    let groups: Vec<(usize, usize, usize)> = geometry_data
                        .get("groups")
                        .and_then(|g| g.as_array())
                        .map(|groups| {
                            groups
                                .iter()
                                .filter_map(|group| {
                                    Some((
                                        group.get("start")?.as_u64()? as usize,
                                        group.get("count")?.as_u64()? as usize,
                                        group.get("materialIndex")
                                            .and_then(|v| v.as_u64())
                                            .unwrap_or(0) as usize,
                                    ))
                                })
                                .collect()
                        })
                        .unwrap_or_default();
                    let single_material_index =
                        three_material_index(node.get("material"), materials, 0);
                    let chunks: Vec<(Vec<u32>, usize)> = if groups.is_empty() {
                        vec![(
                            raw_indices.clone(),
                            single_material_index.unwrap_or(0),
                        )]
                    } else {
                        let mut out = Vec::new();
                        for (start, count, group_material) in groups {
                            let end = (start + count).min(raw_indices.len());
                            if start >= end {
                                continue;
                            }
                            let start = start - (start % 3);
                            let end = end - (end % 3);
                            let material_index = three_material_index(
                                node.get("material"),
                                materials,
                                group_material,
                            )
                            .or_else(|| single_material_index)
                            .unwrap_or(group_material);
                            out.push((raw_indices[start..end].to_vec(), material_index));
                        }
                        out
                    };
                    for (indices, material_index) in chunks {
                        if indices.is_empty() {
                            continue;
                        }
                        let material = if let Some(cached) = material_cache.get(&material_index) {
                            cached.clone()
                        } else {
                            let material = if let Some(json_material) = materials.get(material_index) {
                                three_material(json_material, material_index, assets)
                            } else {
                                builder.warnings.push(format!(
                                    "three.js: mesh '{}' references missing material {}",
                                    name, material_index
                                ));
                                MeshMaterial::white("default")
                            };
                            material_cache.insert(material_index, material.clone());
                            material
                        };
                        let mut vertices = base_vertices.clone();
                        fill_missing_normals(&mut vertices, &indices);
                        builder.push_piece(
                            options,
                            level.unwrap_or(0),
                            vertices,
                            indices,
                            material,
                            &format!("three_material_{material_index}"),
                            world,
                        );
                    }
                }
            }
        }
    }

    for child in node
        .get("children")
        .and_then(|c| c.as_array())
        .into_iter()
        .flatten()
    {
        process_three_node(
            child,
            world,
            level,
            collision,
            builder,
            assets,
            material_cache,
            materials,
            geometries,
            options,
        );
    }
}

fn import_threejs(input: &Path, bytes: &[u8], out_dir: &Path, options: &ImportOptions) -> Result<ImportReport> {
    let value: serde_json::Value = serde_json::from_slice(bytes).map_err(|err| {
        PipelineError::Import(format!("three.js JSON '{}' parse error: {err}", input.display()))
    })?;
    let empty = Vec::new();
    let geometries = value
        .get("geometries")
        .and_then(|v| v.as_array())
        .unwrap_or(&empty);
    let materials = value
        .get("materials")
        .and_then(|v| v.as_array())
        .unwrap_or(&empty);
    let textures = value
        .get("textures")
        .and_then(|v| v.as_array())
        .unwrap_or(&empty);
    let images = value
        .get("images")
        .and_then(|v| v.as_array())
        .unwrap_or(&empty);
    let root = value
        .get("object")
        .or_else(|| {
            if value.get("type").is_some() && value.get("children").is_some() {
                Some(&value)
            } else {
                None
            }
        })
        .ok_or_else(|| {
            PipelineError::Import(format!(
                "three.js JSON '{}' has no root 'object'",
                input.display()
            ))
        })?;

    let asset_name = asset_name_for(input);
    let mut builder = SceneBuilder::default();
    let mut material_cache: HashMap<usize, MeshMaterial> = HashMap::new();
    let mut socket_warnings: Vec<String> = Vec::new();
    {
        let mut assets = ThreeAssets {
            textures,
            images,
            input_dir: input.parent().unwrap_or_else(|| Path::new(".")),
            out_dir,
            asset_name: &asset_name,
            options,
            cache: HashMap::new(),
            image_cache: HashMap::new(),
            warnings: &mut socket_warnings,
        };
        process_three_node(
            root,
            Mat4::IDENTITY,
            None,
            false,
            &mut builder,
            &mut assets,
            &mut material_cache,
            materials,
            geometries,
            options,
        );
    }
    builder.warnings.extend(socket_warnings);
    let (mesh, warnings) = builder.finish(
        asset_name,
        "threejs",
        input.display().to_string(),
        fnv1a64(bytes),
        options,
    )?;
    save_report(mesh, warnings, out_dir)
}

// =============================================================================
// FBX / .blend via Blender CLI
// =============================================================================

fn blender_executable() -> std::result::Result<String, String> {
    if let Ok(path) = std::env::var("BLENDER_PATH") {
        let path = path.trim().to_string();
        if !path.is_empty() {
            let ok = Command::new(&path)
                .arg("--version")
                .output()
                .map(|output| output.status.success())
                .unwrap_or(false);
            if ok {
                return Ok(path);
            }
            return Err(format!(
                "BLENDER_PATH='{path}' could not be executed; point it at Blender 3.6+/4.x"
            ));
        }
    }
    for candidate in ["blender", "blender.exe"] {
        let ok = Command::new(candidate)
            .arg("--version")
            .output()
            .map(|output| output.status.success())
            .unwrap_or(false);
        if ok {
            return Ok(candidate.to_string());
        }
    }
    Err("Blender was not found on PATH and BLENDER_PATH is not set".into())
}

fn import_via_blender(input: &Path, out_dir: &Path, options: &ImportOptions) -> Result<ImportReport> {
    let provider = blender_executable().map_err(|reason| {
        PipelineError::Import(format!(
            "FBX/.blend import needs Blender to convert '{}' to glTF ({reason}). \
             Install Blender 3.6+/4.x and either add `blender` to PATH or set BLENDER_PATH, \
             or export the model as glTF/GLB, OBJ, STL, PLY or three.js JSON first.",
            input.display()
        ))
    })?;
    static TEMP_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let sequence = TEMP_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let temp_dir = std::env::temp_dir().join(format!(
        "fps_blender_{}_{}",
        std::process::id(),
        sequence
    ));
    let _ = fs::remove_dir_all(&temp_dir);
    let asset_name = asset_name_for(input);
    let source_bytes = fs::read(input).ok();
    let result = (|| -> Result<(FpsMesh, Vec<String>)> {
        fs::create_dir_all(out_dir)?;
        fs::create_dir_all(&temp_dir)?;
        let script_path = temp_dir.join("convert_to_gltf.py");
        let gltf_path = temp_dir.join("converted.gltf");
        let is_blend = input
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("blend"))
            .unwrap_or(false);
        let script = if is_blend {
            r#"
import bpy, sys
argv = sys.argv[sys.argv.index("--") + 1:]
src, dst = argv[0], argv[1]
bpy.ops.wm.open_mainfile(filepath=src)
bpy.ops.export_scene.gltf(filepath=dst, export_format='GLTF_EMBEDDED', export_apply=True)
"#
        } else {
            r#"
import bpy, sys
argv = sys.argv[sys.argv.index("--") + 1:]
src, dst = argv[0], argv[1]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=src)
bpy.ops.export_scene.gltf(filepath=dst, export_format='GLTF_EMBEDDED', export_apply=True)
"#
        };
        fs::write(&script_path, script)?;
        let output = Command::new(&provider)
            .arg("--background")
            .arg("--factory-startup")
            .arg("--python")
            .arg(&script_path)
            .arg("--")
            .arg(input)
            .arg(&gltf_path)
            .output()
            .map_err(|err| {
                PipelineError::Import(format!("failed to launch Blender '{provider}': {err}"))
            })?;
        if !output.status.success() || !gltf_path.exists() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            let stdout = String::from_utf8_lossy(&output.stdout);
            return Err(PipelineError::Import(format!(
                "Blender conversion of '{}' failed (status {}).\nstdout:\n{}\nstderr:\n{}",
                input.display(),
                output.status,
                stdout.chars().rev().take(1200).collect::<String>().chars().rev().collect::<String>(),
                stderr.chars().rev().take(1200).collect::<String>().chars().rev().collect::<String>(),
            )));
        }
        // Cook directly into the requested output directory with the original
        // asset's name so no intermediate files leak through `out_dir`, and
        // save the mesh/manifest exactly once below.
        crate::gltf_import::build_gltf(&gltf_path, &asset_name, out_dir, options)
    })();
    let _ = fs::remove_dir_all(&temp_dir);
    let (mut mesh, mut warnings) = result?;
    let kind = if input
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("blend"))
        .unwrap_or(false)
    {
        "blend"
    } else {
        "fbx"
    };
    mesh.source.importer = format!("{kind} (blender->gltf)");
    mesh.source.source = input.display().to_string();
    if let Some(bytes) = source_bytes {
        mesh.source.checksum = fnv1a64(&bytes);
    }
    let (mesh_path, manifest_path) = mesh.save(out_dir)?;
    warnings.push(format!(
        "converted '{kind}' via Blender ('{provider}') through temporary glTF"
    ));
    Ok(ImportReport {
        mesh,
        mesh_path,
        manifest_path,
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn detects_formats_from_content() {
        assert_eq!(
            detect_format(Path::new("x.bin"), b"ply\nformat ascii 1.0\n").unwrap(),
            SourceFormat::Ply
        );
        assert_eq!(
            detect_format(Path::new("x"), b"solid tri\nfacet normal 0 0 1\n").unwrap(),
            SourceFormat::Stl
        );
        assert_eq!(
            detect_format(Path::new("x"), b"v 0 0 0\nv 1 0 0\nf 1 2 3\n").unwrap(),
            SourceFormat::Obj
        );
        assert_eq!(
            detect_format(Path::new("x"), b"{\"geometries\":[],\"object\":{}}").unwrap(),
            SourceFormat::ThreeJs
        );
        assert_eq!(
            detect_format(Path::new("x"), b"glTF\x02\x00\x00\x00").unwrap(),
            SourceFormat::Gltf
        );
        assert_eq!(
            detect_format(Path::new("x.bin"), b"Kaydara FBX Binary  \x00\x1a\x00").unwrap(),
            SourceFormat::Fbx
        );
        assert_eq!(
            detect_format(Path::new("x.bin"), b"; FBX 7.4.0 project file\n").unwrap(),
            SourceFormat::Fbx
        );
        assert_eq!(
            detect_format(Path::new("x.bin"), b"BLENDER-v300REND").unwrap(),
            SourceFormat::Blend
        );
    }

    #[test]
    fn relative_join_rejects_traversal_and_absolute_paths() {
        let base = Path::new("assets/in");
        assert_eq!(
            safe_relative_join(base, "tex\\base.png"),
            Some(PathBuf::from("assets/in/tex/base.png"))
        );
        assert_eq!(
            safe_relative_join(base, "sub/./file.bin"),
            Some(PathBuf::from("assets/in/sub/file.bin"))
        );
        assert!(safe_relative_join(base, "../secret.png").is_none());
        assert!(safe_relative_join(base, "sub/../../secret.png").is_none());
        assert!(safe_relative_join(base, "/etc/passwd").is_none());
        assert!(safe_relative_join(base, "C:\\Windows\\win.ini").is_none());
        assert!(safe_relative_join(base, "").is_none());
    }

    #[test]
    fn quoted_tokens_and_mtl_texture_paths() {
        assert_eq!(
            split_quoted_tokens("a \"b c\" d"),
            vec!["a".to_string(), "b c".to_string(), "d".to_string()]
        );
        assert_eq!(split_quoted_tokens("\"my tex.png\""), vec!["my tex.png".to_string()]);
        assert_eq!(mtl_texture_path("-s 1 1 1 -bm 2 \"my tex.png\""), "my tex.png");
        assert_eq!(mtl_texture_path("base.png"), "base.png");
    }

    #[test]
    fn base64_roundtrip() {
        assert_eq!(decode_base64("aGVsbG8=").unwrap(), b"hello");
        assert_eq!(decode_base64("AQID").unwrap(), vec![1, 2, 3]);
    }
}
