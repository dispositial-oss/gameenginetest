//! glTF / GLB importer (requires the `import-gltf` feature).
//!
//! Conventions (mirrored by `tools/blender/fps_asset_export.py`):
//! * Nodes named `UCX_*`, `UBX_*`, `USP_*`, `UCP_*`, `COL_*` or ending in
//!   `_col` are collision helpers. They are baked into the collision proxy and
//!   never rendered.
//! * Nodes whose name contains `LOD0`..`LOD9` (e.g. `Crate_LOD1`) contribute
//!   to that LOD level. Unmarked nodes belong to LOD0. Missing upper LODs are
//!   generated with vertex clustering.
//! * `metallicRoughnessTexture` (G=roughness, B=metallic) and
//!   `occlusionTexture` (R=occlusion) are packed into one ORM PNG.

use crate::format::{
    AlphaMode, Bounds, FORMAT_VERSION, FpsMesh, MeshLod, MeshMaterial, MeshSocket, MeshVertex,
    PipelineError, Result, SourceInfo, Submesh, fnv1a64, hash_cook_options,
};
use crate::ktx2_writer::{write_rgba8_ktx2, MipFilter};
use crate::optimize::{
    collision_from_geometry, collision_from_mesh, compute_bounds, generate_lod_chain,
    generate_tangents, weld,
};
use glam::{Mat4, Vec3};
use gltf::image::Format as ImageFormat;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct ImportOptions {
    /// Total number of LOD levels to output (including LOD0).
    pub min_lod_levels: usize,
    /// Vertex weld tolerance. `0.0` disables welding.
    pub weld_epsilon: f32,
    /// Maximum trimesh collision triangles before falling back to boxes.
    pub max_collision_triangles: usize,
    /// Pack occlusion/roughness/metallic into a single ORM texture.
    pub pack_orm: bool,
    /// Copy base color / normal / emissive textures next to the asset.
    pub copy_textures: bool,
    /// Cook textures as mipmapped KTX2 (RGBA8 sRGB/UNORM) instead of PNG.
    pub ktx2: bool,
    /// Force regenerating tangents even when the source glTF provides `TANGENT`.
    pub recompute_tangents: bool,
}

impl Default for ImportOptions {
    fn default() -> Self {
        Self {
            min_lod_levels: 3,
            weld_epsilon: 1e-5,
            max_collision_triangles: 20_000,
            pack_orm: true,
            copy_textures: true,
            ktx2: false,
            recompute_tangents: false,
        }
    }
}

#[derive(Debug)]
pub struct ImportReport {
    pub mesh: FpsMesh,
    pub mesh_path: PathBuf,
    pub manifest_path: PathBuf,
    pub warnings: Vec<String>,
}

struct Ctx {
    materials: Vec<MeshMaterial>,
    material_map: HashMap<Option<usize>, u32>,
    pieces: Vec<RenderPiece>,
    collision_vertices: Vec<[f32; 3]>,
    collision_indices: Vec<u32>,
    sockets: Vec<MeshSocket>,
    warnings: Vec<String>,
    written_images: HashMap<(usize, MipFilter), String>,
}

struct RenderPiece {
    level: u8,
    vertices: Vec<MeshVertex>,
    indices: Vec<u32>,
    material: u32,
}

/// Builds and cooks a glTF/GLB asset without saving it. Textures are written
/// into `out_dir/textures` as they are decoded; the caller owns saving the
/// returned mesh/manifest (and can override the asset name/source metadata, as
/// the Blender conversion path does).
pub(crate) fn build_gltf(
    input: &Path,
    asset_name: &str,
    out_dir: &Path,
    options: &ImportOptions,
) -> Result<(FpsMesh, Vec<String>)> {
    let source_bytes = fs::read(input)?;
    let (document, buffers, images) = gltf::import(input)
        .map_err(|err| PipelineError::Import(format!("glTF import failed: {err}")))?;
    let asset_name = asset_name.to_string();

    let mut ctx = Ctx {
        materials: Vec::new(),
        material_map: HashMap::new(),
        pieces: Vec::new(),
        collision_vertices: Vec::new(),
        collision_indices: Vec::new(),
        sockets: Vec::new(),
        warnings: Vec::new(),
        written_images: HashMap::new(),
    };

    // Visit every scene node (baking hierarchy transforms). If the document
    // has no scene, fall back to nodes that are not referenced as children.
    let mut visited_any = false;
    if let Some(scene) = document.default_scene().or_else(|| document.scenes().next()) {
        visited_any = true;
        for node in scene.nodes() {
            visit_node(
                &node,
                Mat4::IDENTITY,
                None,
                false,
                &buffers,
                &images,
                out_dir,
                &asset_name,
                options,
                &mut ctx,
            )?;
        }
    }
    if !visited_any {
        let child_indices: HashSet<usize> = document
            .nodes()
            .flat_map(|node| node.children().map(|child| child.index()))
            .collect();
        for node in document.nodes() {
            if !child_indices.contains(&node.index()) {
                visit_node(
                    &node,
                    Mat4::IDENTITY,
                    None,
                    false,
                    &buffers,
                    &images,
                    out_dir,
                    &asset_name,
                    options,
                    &mut ctx,
                )?;
            }
        }
    }

    // Group render pieces by LOD level.
    let mut by_level: BTreeMap<u8, Vec<RenderPiece>> = BTreeMap::new();
    for piece in ctx.pieces {
        if !piece.indices.is_empty() {
            by_level.entry(piece.level).or_default().push(piece);
        }
    }
    if !by_level.contains_key(&0) {
        return Err(PipelineError::Import(
            "glTF contains no renderable triangle geometry (LOD0 is empty)".into(),
        ));
    }

    let mut authored_lods = Vec::new();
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
        authored_lods.push(MeshLod {
            level,
            screen_ratio: crate::optimize::screen_ratio_for_level(level),
            vertices,
            indices,
            submeshes,
        });
    }

    let lods = generate_lod_chain(authored_lods, options.min_lod_levels.max(1))?;
    let bounds: Bounds = compute_bounds(&lods[0].vertices);

    // Collision proxy: helper nodes if present, otherwise generated from LOD0.
    let collision = if !ctx.collision_indices.is_empty() {
        collision_from_geometry(
            &ctx.collision_vertices,
            &ctx.collision_indices,
            options.max_collision_triangles,
        )
    } else {
        ctx.warnings.push(
            "no UCX_/COL_ collision nodes found; generating collision from LOD0".into(),
        );
        collision_from_mesh(&lods[0], options.max_collision_triangles)
    };

    if ctx.materials.is_empty() {
        ctx.materials.push(MeshMaterial::white("default"));
    }

    let cook_options_hash = hash_cook_options(&[
        ("importer", "gltf".to_string()),
        ("min_lod_levels", options.min_lod_levels.to_string()),
        ("weld_epsilon", format!("{:.8}", options.weld_epsilon)),
        (
            "max_collision_triangles",
            options.max_collision_triangles.to_string(),
        ),
        ("pack_orm", options.pack_orm.to_string()),
        ("copy_textures", options.copy_textures.to_string()),
        ("ktx2", options.ktx2.to_string()),
        (
            "tangent_space",
            if options.recompute_tangents {
                "mikk-lite-v1-forced".to_string()
            } else {
                "authored-or-mikk-lite-v1".to_string()
            },
        ),
    ]);

    let mesh = FpsMesh {
        name: asset_name.clone(),
        bounds,
        materials: std::mem::take(&mut ctx.materials),
        lods,
        collision,
        sockets: std::mem::take(&mut ctx.sockets),
        cook_options_hash,
        baked_lighting: None,
        format_version: FORMAT_VERSION,
        source: SourceInfo {
            importer: "gltf".into(),
            source: input.display().to_string(),
            checksum: fnv1a64(&source_bytes),
            generated_by: format!("fps_asset_pipeline {}", env!("CARGO_PKG_VERSION")),
        },
    };
    Ok((mesh, ctx.warnings))
}

/// Imports a glTF/GLB file, cooking it into `<out_dir>/<file stem>.fpsmesh`
/// and writing its manifest.
pub fn import_gltf(input: &Path, out_dir: &Path, options: &ImportOptions) -> Result<ImportReport> {
    let asset_name = input
        .file_stem()
        .and_then(|stem| stem.to_str())
        .filter(|stem| !stem.is_empty())
        .unwrap_or("asset");
    let (mesh, warnings) = build_gltf(input, asset_name, out_dir, options)?;
    let (mesh_path, manifest_path) = mesh.save(out_dir)?;
    Ok(ImportReport {
        mesh,
        mesh_path,
        manifest_path,
        warnings,
    })
}

pub(crate) fn is_collision_name(name: &str) -> bool {
    let upper = name.to_ascii_uppercase();
    const PREFIXES: [&str; 5] = ["UCX_", "UBX_", "USP_", "UCP_", "COL_"];
    PREFIXES.iter().any(|prefix| upper.starts_with(prefix)) || upper.ends_with("_COL")
}

/// Finds the socket name in `SOCKET_*`, `SOCK_*` or `ATT_*` node names.
pub(crate) fn socket_name(name: &str) -> Option<&str> {
    ["SOCKET_", "SOCK_", "ATT_"]
        .iter()
        .find_map(|prefix| name.strip_prefix(prefix))
}

/// Finds `LOD<n>` in a node name (`Crate_LOD2` -> `Some(2)`).
pub(crate) fn lod_level(name: &str) -> Option<u8> {
    let upper = name.to_ascii_uppercase();
    let bytes = upper.as_bytes();
    for window in 0..bytes.len().saturating_sub(3) {
        if &bytes[window..window + 3] == b"LOD" && bytes[window + 3].is_ascii_digit() {
            return Some(bytes[window + 3] - b'0');
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn visit_node(
    node: &gltf::Node<'_>,
    parent: Mat4,
    lod_override: Option<u8>,
    collision_ancestor: bool,
    buffers: &[gltf::buffer::Data],
    images: &[gltf::image::Data],
    out_dir: &Path,
    asset_name: &str,
    options: &ImportOptions,
    ctx: &mut Ctx,
) -> Result<()> {
    let world = parent * Mat4::from_cols_array_2d(&node.transform().matrix());
    let name = node.name().unwrap_or("");
    let collision = collision_ancestor || is_collision_name(name);
    let level = lod_level(name).or(lod_override);

    // `SOCKET_*`, `SOCK_*` and `ATT_*` nodes are attachment markers. Their
    // baked world transform becomes a named socket; any mesh on the marker
    // itself is ignored (children are still imported normally).
    let is_socket = socket_name(name).is_some();
    if let Some(socket_name) = socket_name(name) {
        let (scale, rotation, translation) = world.to_scale_rotation_translation();
        let socket_name = socket_name.trim();
        if socket_name.is_empty() {
            ctx.warnings
                .push(format!("ignored socket node with empty name '{name}'"));
        } else if ctx.sockets.iter().any(|socket| socket.name == socket_name) {
            ctx.warnings
                .push(format!("ignored duplicate socket '{socket_name}'"));
        } else {
            ctx.sockets.push(MeshSocket {
                name: socket_name.to_string(),
                position: translation.to_array(),
                rotation: [rotation.x, rotation.y, rotation.z, rotation.w],
                scale: scale.to_array(),
            });
        }
    }

    if let Some(mesh) = node.mesh() {
        if collision {
            extract_collision_mesh(&mesh, world, buffers, ctx);
        } else if !is_socket {
            extract_render_mesh(
                &mesh,
                world,
                level.unwrap_or(0),
                buffers,
                images,
                out_dir,
                asset_name,
                options,
                ctx,
            )?;
        }
    }

    for child in node.children() {
        visit_node(
            &child,
            world,
            level,
            collision,
            buffers,
            images,
            out_dir,
            asset_name,
            options,
            ctx,
        )?;
    }
    Ok(())
}

fn extract_collision_mesh(
    mesh: &gltf::Mesh<'_>,
    world: Mat4,
    buffers: &[gltf::buffer::Data],
    ctx: &mut Ctx,
) {
    for primitive in mesh.primitives() {
        if primitive.mode() != gltf::mesh::Mode::Triangles {
            continue;
        }
        let reader = primitive.reader(|buffer| Some(&buffers[buffer.index()]));
        let Some(positions) = reader.read_positions() else {
            continue;
        };
        let positions: Vec<[f32; 3]> = positions.collect();
        let indices: Vec<u32> = match reader.read_indices() {
            Some(indices) => indices.into_u32().collect(),
            None => (0..positions.len() as u32).collect(),
        };
        if indices.iter().any(|&index| index as usize >= positions.len()) {
            continue;
        }
        let base = ctx.collision_vertices.len() as u32;
        for position in positions {
            let transformed = world.transform_point3(Vec3::from_array(position));
            ctx.collision_vertices.push(transformed.to_array());
        }
        ctx.collision_indices
            .extend(indices.into_iter().map(|index| index + base));
    }
}

#[allow(clippy::too_many_arguments)]
fn extract_render_mesh(
    mesh: &gltf::Mesh<'_>,
    world: Mat4,
    level: u8,
    buffers: &[gltf::buffer::Data],
    images: &[gltf::image::Data],
    out_dir: &Path,
    asset_name: &str,
    options: &ImportOptions,
    ctx: &mut Ctx,
) -> Result<()> {
    let normal_matrix = world.inverse().transpose();
    let mirrored = world.determinant() < 0.0;

    for primitive in mesh.primitives() {
        if primitive.mode() != gltf::mesh::Mode::Triangles {
            ctx.warnings.push(format!(
                "skipped primitive with unsupported mode {:?} on mesh '{}'",
                primitive.mode(),
                mesh.name().unwrap_or("unnamed")
            ));
            continue;
        }

        let reader = primitive.reader(|buffer| Some(&buffers[buffer.index()]));
        let Some(raw_positions) = reader.read_positions() else {
            continue;
        };
        let raw_positions: Vec<[f32; 3]> = raw_positions.collect();
        if raw_positions.is_empty() {
            continue;
        }
        let raw_normals: Option<Vec<[f32; 3]>> = reader.read_normals().map(|n| n.collect());
        let raw_tangents: Option<Vec<[f32; 4]>> = if options.recompute_tangents {
            None
        } else {
            reader.read_tangents().map(|t| t.collect())
        };
        let has_authored_tangents = raw_tangents.is_some();
        let raw_uvs: Option<Vec<[f32; 2]>> = reader.read_tex_coords(0).map(convert_tex_coords);
        let raw_colors: Option<Vec<[f32; 4]>> = reader.read_colors(0).map(convert_colors);
        let mut indices: Vec<u32> = match reader.read_indices() {
            Some(indices) => indices.into_u32().collect(),
            None => (0..raw_positions.len() as u32).collect(),
        };
        if indices.len() % 3 != 0 || indices.iter().any(|&i| i as usize >= raw_positions.len()) {
            ctx.warnings.push(format!(
                "skipped primitive on mesh '{}': invalid index buffer",
                mesh.name().unwrap_or("unnamed")
            ));
            continue;
        }
        if indices.is_empty() {
            continue;
        }

        let mut vertices = Vec::with_capacity(raw_positions.len());
        for (index, position) in raw_positions.iter().enumerate() {
            let position = world.transform_point3(Vec3::from_array(*position));
            let normal = raw_normals
                .as_ref()
                .and_then(|normals| normals.get(index))
                .map(|normal| {
                    normal_matrix
                        .transform_vector3(Vec3::from_array(*normal))
                        .normalize_or_zero()
                })
                .filter(|normal| normal.length_squared() > 1e-8)
                .unwrap_or(Vec3::Y);
            let tangent = raw_tangents
                .as_ref()
                .and_then(|tangents| tangents.get(index))
                .map(|t| {
                    let xyz = world.transform_vector3(Vec3::new(t[0], t[1], t[2]));
                    let ortho = xyz - normal * normal.dot(xyz);
                    let dir = if ortho.is_finite() && ortho.length_squared() > 1e-10 {
                        ortho.normalize()
                    } else {
                        Vec3::X
                    };
                    let sign = if t[3] < 0.0 { -1.0 } else { 1.0 };
                    let w = if mirrored { -sign } else { sign };
                    [dir.x, dir.y, dir.z, w]
                })
                .unwrap_or([1.0, 0.0, 0.0, 1.0]);
            let uv = raw_uvs
                .as_ref()
                .and_then(|uvs| uvs.get(index))
                .copied()
                .unwrap_or([0.0, 0.0]);
            let color = raw_colors
                .as_ref()
                .and_then(|colors| colors.get(index))
                .copied()
                .unwrap_or([1.0, 1.0, 1.0, 1.0]);
            vertices.push(MeshVertex {
                position: position.to_array(),
                normal: normal.to_array(),
                tangent,
                uv,
                color,
            });
        }

        if raw_normals.is_none() {
            generate_smooth_normals(&mut vertices, &indices);
        }
        if mirrored {
            for triangle in indices.chunks_exact_mut(3) {
                triangle.swap(1, 2);
            }
        }

        // Weld per primitive so degenerate-triangle removal can never shift
        // indices across a submesh boundary (each primitive is one submesh).
        let (mut vertices, indices) = if options.weld_epsilon > 0.0 {
            weld(&vertices, &indices, options.weld_epsilon)
        } else {
            (vertices, indices)
        };
        if indices.is_empty() {
            continue;
        }
        if !has_authored_tangents {
            generate_tangents(&mut vertices, &indices);
        }

        let material = intern_material(
            &primitive.material(),
            images,
            out_dir,
            asset_name,
            options,
            ctx,
        )?;
        ctx.pieces.push(RenderPiece {
            level,
            vertices,
            indices,
            material,
        });
    }
    Ok(())
}

fn generate_smooth_normals(vertices: &mut [MeshVertex], indices: &[u32]) {
    let mut accum = vec![Vec3::ZERO; vertices.len()];
    for triangle in indices.chunks_exact(3) {
        let a = Vec3::from_array(vertices[triangle[0] as usize].position);
        let b = Vec3::from_array(vertices[triangle[1] as usize].position);
        let c = Vec3::from_array(vertices[triangle[2] as usize].position);
        let face = (b - a).cross(c - a);
        for &index in triangle {
            accum[index as usize] += face;
        }
    }
    for (vertex, normal) in vertices.iter_mut().zip(accum) {
        let normal = normal.normalize_or_zero();
        vertex.normal = if normal.length_squared() > 1e-8 {
            normal.to_array()
        } else {
            [0.0, 1.0, 0.0]
        };
    }
}

fn convert_tex_coords(coords: gltf::mesh::util::ReadTexCoords<'_>) -> Vec<[f32; 2]> {
    use gltf::mesh::util::ReadTexCoords;
    match coords {
        ReadTexCoords::U8(iter) => iter
            .map(|uv| [uv[0] as f32 / 255.0, uv[1] as f32 / 255.0])
            .collect(),
        ReadTexCoords::U16(iter) => iter
            .map(|uv| [uv[0] as f32 / 65535.0, uv[1] as f32 / 65535.0])
            .collect(),
        ReadTexCoords::F32(iter) => iter.collect(),
    }
}

fn convert_colors(colors: gltf::mesh::util::ReadColors<'_>) -> Vec<[f32; 4]> {
    use gltf::mesh::util::ReadColors;
    match colors {
        ReadColors::RgbU8(iter) => iter
            .map(|c| [c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0, 1.0])
            .collect(),
        ReadColors::RgbaU8(iter) => iter
            .map(|c| {
                [
                    c[0] as f32 / 255.0,
                    c[1] as f32 / 255.0,
                    c[2] as f32 / 255.0,
                    c[3] as f32 / 255.0,
                ]
            })
            .collect(),
        ReadColors::RgbU16(iter) => iter
            .map(|c| {
                [
                    c[0] as f32 / 65535.0,
                    c[1] as f32 / 65535.0,
                    c[2] as f32 / 65535.0,
                    1.0,
                ]
            })
            .collect(),
        ReadColors::RgbaU16(iter) => iter
            .map(|c| {
                [
                    c[0] as f32 / 65535.0,
                    c[1] as f32 / 65535.0,
                    c[2] as f32 / 65535.0,
                    c[3] as f32 / 65535.0,
                ]
            })
            .collect(),
        ReadColors::RgbF32(iter) => iter.map(|c| [c[0], c[1], c[2], 1.0]).collect(),
        ReadColors::RgbaF32(iter) => iter.collect(),
    }
}

fn intern_material(
    material: &gltf::Material<'_>,
    images: &[gltf::image::Data],
    out_dir: &Path,
    asset_name: &str,
    options: &ImportOptions,
    ctx: &mut Ctx,
) -> Result<u32> {
    let key = material.index();
    if let Some(&index) = ctx.material_map.get(&key) {
        return Ok(index);
    }

    let pbr = material.pbr_metallic_roughness();
    let info_image = |info: &gltf::texture::Info<'_>| -> Option<usize> {
        Some(info.texture().source().index())
    };
    let texture_image = |texture: &gltf::texture::Texture<'_>| -> Option<usize> {
        Some(texture.source().index())
    };

    let base_color_texture = if options.copy_textures {
        pbr.base_color_texture()
            .and_then(|info| info_image(&info))
            .and_then(|index| {
                write_image(
                    images,
                    index,
                    out_dir,
                    asset_name,
                    MipFilter::ColorSrgb,
                    options.ktx2,
                    &mut ctx.written_images,
                    &mut ctx.warnings,
                )
            })
    } else {
        None
    };
    let normal_texture = if options.copy_textures {
        material
            .normal_texture()
            .and_then(|normal| texture_image(&normal.texture()))
            .and_then(|index| {
                write_image(
                    images,
                    index,
                    out_dir,
                    asset_name,
                    MipFilter::NormalMap,
                    options.ktx2,
                    &mut ctx.written_images,
                    &mut ctx.warnings,
                )
            })
    } else {
        None
    };
    let emissive_texture = if options.copy_textures {
        material
            .emissive_texture()
            .and_then(|info| info_image(&info))
            .and_then(|index| {
                write_image(
                    images,
                    index,
                    out_dir,
                    asset_name,
                    MipFilter::ColorSrgb,
                    options.ktx2,
                    &mut ctx.written_images,
                    &mut ctx.warnings,
                )
            })
    } else {
        None
    };

    let orm_index = key.unwrap_or(ctx.materials.len());
    let orm_texture = if options.pack_orm {
        pack_orm(
            images,
            pbr.metallic_roughness_texture()
                .and_then(|info| info_image(&info)),
            material
                .occlusion_texture()
                .and_then(|occ| texture_image(&occ.texture())),
            out_dir,
            asset_name,
            orm_index,
            options.ktx2,
            &mut ctx.warnings,
        )
    } else {
        None
    };

    let alpha = match material.alpha_mode() {
        gltf::material::AlphaMode::Opaque => AlphaMode::Opaque,
        gltf::material::AlphaMode::Mask => {
            AlphaMode::Mask(material.alpha_cutoff().unwrap_or(0.5))
        }
        gltf::material::AlphaMode::Blend => AlphaMode::Blend,
    };

    let converted = MeshMaterial {
        name: material
            .name()
            .map(str::to_string)
            .unwrap_or_else(|| format!("material_{orm_index}")),
        base_color: pbr.base_color_factor(),
        metallic: pbr.metallic_factor(),
        roughness: pbr.roughness_factor(),
        normal_scale: material.normal_texture().map(|n| n.scale()).unwrap_or(1.0),
        occlusion_strength: material
            .occlusion_texture()
            .map(|o| o.strength())
            .unwrap_or(1.0),
        emissive: material.emissive_factor(),
        alpha,
        double_sided: material.double_sided(),
        base_color_texture,
        orm_texture,
        normal_texture,
        emissive_texture,
    };
    let index = ctx.materials.len() as u32;
    ctx.materials.push(converted);
    ctx.material_map.insert(key, index);
    Ok(index)
}

#[allow(clippy::too_many_arguments)]
fn write_image(
    images: &[gltf::image::Data],
    index: usize,
    out_dir: &Path,
    asset_name: &str,
    filter: MipFilter,
    ktx2: bool,
    cache: &mut HashMap<(usize, MipFilter), String>,
    warnings: &mut Vec<String>,
) -> Option<String> {
    let key = (index, filter);
    if let Some(path) = cache.get(&key) {
        return Some(path.clone());
    }
    let Some(image) = images.get(index) else {
        warnings.push(format!("texture references missing image {index}"));
        return None;
    };
    let rgba = match image_to_rgba(image) {
        Ok(rgba) => rgba,
        Err(err) => {
            warnings.push(format!("image {index}: {err}"));
            return None;
        }
    };
    let role = match filter {
        MipFilter::ColorSrgb => "srgb",
        MipFilter::LinearData => "linear",
        MipFilter::NormalMap => "normal",
    };
    let relative = write_rgba_texture(
        &rgba,
        out_dir,
        &format!(
            "{asset_name}_tex{index}_{role}_{:016x}",
            fnv1a64(rgba.as_raw())
        ),
        filter,
        ktx2,
        warnings,
    )?;
    cache.insert(key, relative.clone());
    Some(relative)
}

/// Writes an RGBA image as a mipmapped KTX2 (when `ktx2`) or PNG under
/// `<out_dir>/textures/` and returns the manifest-relative path.
pub(crate) fn write_rgba_texture(
    rgba: &image::RgbaImage,
    out_dir: &Path,
    stem: &str,
    filter: MipFilter,
    ktx2: bool,
    warnings: &mut Vec<String>,
) -> Option<String> {
    let texture_dir = out_dir.join("textures");
    if let Err(err) = fs::create_dir_all(&texture_dir) {
        warnings.push(format!("could not create texture directory: {err}"));
        return None;
    }
    if ktx2 {
        let file_name = format!("{stem}.ktx2");
        let path = texture_dir.join(&file_name);
        match write_rgba8_ktx2(&path, rgba.width(), rgba.height(), rgba.as_raw(), filter) {
            Ok(_) => Some(format!("textures/{file_name}")),
            Err(err) => {
                warnings.push(format!("could not write {file_name}: {err}"));
                None
            }
        }
    } else {
        let file_name = format!("{stem}.png");
        let path = texture_dir.join(&file_name);
        if let Err(err) = rgba.save(&path) {
            warnings.push(format!("could not write {file_name}: {err}"));
            return None;
        }
        Some(format!("textures/{file_name}"))
    }
}

#[allow(clippy::too_many_arguments)]
fn pack_orm(
    images: &[gltf::image::Data],
    metallic_roughness: Option<usize>,
    occlusion: Option<usize>,
    out_dir: &Path,
    asset_name: &str,
    material_index: usize,
    ktx2: bool,
    warnings: &mut Vec<String>,
) -> Option<String> {
    if metallic_roughness.is_none() && occlusion.is_none() {
        return None;
    }
    let mr = metallic_roughness.and_then(|index| {
        images
            .get(index)
            .and_then(|image| image_to_rgba(image).ok())
    });
    let occ = occlusion.and_then(|index| {
        images
            .get(index)
            .and_then(|image| image_to_rgba(image).ok())
    });
    let Some(base) = mr.clone().or_else(|| occ.clone()) else {
        warnings.push(format!(
            "material {material_index}: ORM sources could not be decoded"
        ));
        return None;
    };
    let (width, height) = base.dimensions();
    let mut packed = image::RgbaImage::new(width, height);
    for y in 0..height {
        for x in 0..width {
            let mr_pixel = mr
                .as_ref()
                .map(|image| sample_image(image, x, y, width, height))
                .unwrap_or([255, 255, 255, 255]);
            let occ_pixel = occ
                .as_ref()
                .map(|image| sample_image(image, x, y, width, height))
                .unwrap_or([255, 255, 255, 255]);
            // R = ambient occlusion, G = roughness, B = metallic.
            packed.put_pixel(
                x,
                y,
                image::Rgba([occ_pixel[0], mr_pixel[1], mr_pixel[2], 255]),
            );
        }
    }
    let texture_dir = out_dir.join("textures");
    if let Err(err) = fs::create_dir_all(&texture_dir) {
        warnings.push(format!("could not create texture directory: {err}"));
        return None;
    }
    write_rgba_texture(
        &packed,
        out_dir,
        &format!(
            "{asset_name}_mat{material_index}_orm_{:016x}",
            fnv1a64(packed.as_raw())
        ),
        MipFilter::LinearData,
        ktx2,
        warnings,
    )
}

/// Nearest-neighbour sample for ORM packing when occlusion and
/// metallicRoughness textures differ in resolution.
fn sample_image(image: &image::RgbaImage, x: u32, y: u32, width: u32, height: u32) -> [u8; 4] {
    let (src_w, src_h) = image.dimensions();
    let sx = ((x as f32 / width.max(1) as f32) * src_w as f32) as u32;
    let sy = ((y as f32 / height.max(1) as f32) * src_h as f32) as u32;
    image.get_pixel(sx.min(src_w.saturating_sub(1)), sy.min(src_h.saturating_sub(1))).0
}

fn image_to_rgba(data: &gltf::image::Data) -> Result<image::RgbaImage> {
    let pixel_count = data.width as usize * data.height as usize;
    let mut out = Vec::with_capacity(pixel_count * 4);
    let u16_u8 = |lo: u8, hi: u8| (u16::from_le_bytes([lo, hi]) / 257) as u8;
    let f32_u8 = |bytes: &[u8]| {
        let value = f32::from_le_bytes(bytes.try_into().expect("4 bytes"));
        (value.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
    };
    match data.format {
        ImageFormat::R8 => {
            for &v in &data.pixels {
                out.extend_from_slice(&[v, v, v, 255]);
            }
        }
        ImageFormat::R8G8 => {
            for c in data.pixels.chunks_exact(2) {
                out.extend_from_slice(&[c[0], c[0], c[0], c[1]]);
            }
        }
        ImageFormat::R8G8B8 => {
            for c in data.pixels.chunks_exact(3) {
                out.extend_from_slice(&[c[0], c[1], c[2], 255]);
            }
        }
        ImageFormat::R8G8B8A8 => out.extend_from_slice(&data.pixels),
        ImageFormat::R16 => {
            for c in data.pixels.chunks_exact(2) {
                let v = u16_u8(c[0], c[1]);
                out.extend_from_slice(&[v, v, v, 255]);
            }
        }
        ImageFormat::R16G16 => {
            for c in data.pixels.chunks_exact(4) {
                out.extend_from_slice(&[u16_u8(c[0], c[1]), u16_u8(c[2], c[3]), 0, 255]);
            }
        }
        ImageFormat::R16G16B16 => {
            for c in data.pixels.chunks_exact(6) {
                out.extend_from_slice(&[
                    u16_u8(c[0], c[1]),
                    u16_u8(c[2], c[3]),
                    u16_u8(c[4], c[5]),
                    255,
                ]);
            }
        }
        ImageFormat::R16G16B16A16 => {
            for c in data.pixels.chunks_exact(8) {
                out.extend_from_slice(&[
                    u16_u8(c[0], c[1]),
                    u16_u8(c[2], c[3]),
                    u16_u8(c[4], c[5]),
                    u16_u8(c[6], c[7]),
                ]);
            }
        }
        ImageFormat::R32G32B32FLOAT => {
            for c in data.pixels.chunks_exact(12) {
                out.extend_from_slice(&[f32_u8(&c[0..4]), f32_u8(&c[4..8]), f32_u8(&c[8..12]), 255]);
            }
        }
        ImageFormat::R32G32B32A32FLOAT => {
            for c in data.pixels.chunks_exact(16) {
                out.extend_from_slice(&[
                    f32_u8(&c[0..4]),
                    f32_u8(&c[4..8]),
                    f32_u8(&c[8..12]),
                    f32_u8(&c[12..16]),
                ]);
            }
        }
    }
    if out.len() != pixel_count * 4 {
        return Err(PipelineError::ImageData(format!(
            "decoded {} bytes, expected {} for {}x{} {:?}",
            out.len(),
            pixel_count * 4,
            data.width,
            data.height,
            data.format
        )));
    }
    image::RgbaImage::from_raw(data.width, data.height, out).ok_or_else(|| {
        PipelineError::ImageData("could not construct RGBA image".into())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lod_and_collision_name_conventions() {
        assert_eq!(lod_level("Crate_LOD0"), Some(0));
        assert_eq!(lod_level("crate_lod3"), Some(3));
        assert_eq!(lod_level("Crate"), None);
        assert!(is_collision_name("UCX_Crate_01"));
        assert!(is_collision_name("COL_wall"));
        assert!(is_collision_name("Crate_col"));
        assert!(!is_collision_name("Crate"));
    }
}
