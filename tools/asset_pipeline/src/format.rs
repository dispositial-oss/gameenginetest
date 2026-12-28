//! Versioned `.fpsmesh` binary format and JSON manifest.
//!
//! File layout (little endian):
//!
//! | bytes | contents                                   |
//! |-------|--------------------------------------------|
//! | 0..4  | magic `FPSM`                               |
//! | 4..8  | u32 format version                         |
//! | 8..   | bincode payload of [`FpsMesh`]             |
//!
//! bincode is used for the payload because it already ships with Bevy and
//! round-trips `serde` structs without extra codegen. The magic + explicit
//! version prefix lets the runtime reject incompatible files before decoding.

use serde::{Deserialize, Serialize};
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

pub const MAGIC: [u8; 4] = *b"FPSM";
pub const FORMAT_VERSION_V1: u32 = 1;
pub const FORMAT_VERSION_V2: u32 = 2;
pub const FORMAT_VERSION: u32 = 3;

/// Errors produced by the offline pipeline and the runtime reader.
#[derive(Debug)]
pub enum PipelineError {
    Io(std::io::Error),
    Format(String),
    Import(String),
    ImageData(String),
}

impl fmt::Display for PipelineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "I/O error: {err}"),
            Self::Format(msg) => write!(f, "format error: {msg}"),
            Self::Import(msg) => write!(f, "import error: {msg}"),
            Self::ImageData(msg) => write!(f, "image decode error: {msg}"),
        }
    }
}

impl std::error::Error for PipelineError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<std::io::Error> for PipelineError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<Box<bincode::ErrorKind>> for PipelineError {
    fn from(err: Box<bincode::ErrorKind>) -> Self {
        Self::Format(format!("bincode: {err}"))
    }
}

pub type Result<T> = std::result::Result<T, PipelineError>;

/// A single renderable vertex. The runtime maps these 1:1 onto a Bevy mesh.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MeshVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub tangent: [f32; 4],
    pub uv: [f32; 2],
    pub color: [f32; 4],
}

impl MeshVertex {
    pub fn new(position: [f32; 3], normal: [f32; 3]) -> Self {
        Self {
            position,
            normal,
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv: [0.0, 0.0],
            color: [1.0, 1.0, 1.0, 1.0],
        }
    }
}

/// Authored attachment point (`SOCKET_*` / `ATT_*`) preserved on the cooked model
/// for weapon muzzles, optics, grips, or modular snap points.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MeshSocket {
    pub name: String,
    pub position: [f32; 3],
    pub rotation: [f32; 4],
    pub scale: [f32; 3],
}

/// One material range inside a LOD index buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Submesh {
    pub material: u32,
    pub first_index: u32,
    pub index_count: u32,
}

/// One LOD level. `screen_ratio` is the approximate fraction of screen height
/// at which this LOD becomes active (1.0 for LOD0).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MeshLod {
    pub level: u8,
    pub screen_ratio: f32,
    pub vertices: Vec<MeshVertex>,
    pub indices: Vec<u32>,
    pub submeshes: Vec<Submesh>,
}

impl MeshLod {
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// Splits the index buffer into per-material index lists so each submesh
    /// can be spawned as its own Bevy mesh entity.
    pub fn submesh_indices(&self, submesh: Submesh) -> &[u32] {
        let start = submesh.first_index as usize;
        let end = start + submesh.index_count as usize;
        &self.indices[start..end]
    }
}

/// Axis-aligned model-space bounds.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Bounds {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl Bounds {
    pub fn from_points(points: impl IntoIterator<Item = [f32; 3]>) -> Self {
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        for point in points {
            for axis in 0..3 {
                min[axis] = min[axis].min(point[axis]);
                max[axis] = max[axis].max(point[axis]);
            }
        }
        if !min[0].is_finite() {
            return Self {
                min: [0.0; 3],
                max: [0.0; 3],
            };
        }
        Self { min, max }
    }

    pub fn size(&self) -> [f32; 3] {
        [
            self.max[0] - self.min[0],
            self.max[1] - self.min[1],
            self.max[2] - self.min[2],
        ]
    }

    pub fn center(&self) -> [f32; 3] {
        [
            (self.min[0] + self.max[0]) * 0.5,
            (self.min[1] + self.max[1]) * 0.5,
            (self.min[2] + self.max[2]) * 0.5,
        ]
    }

    /// Bounding-sphere radius. Used for runtime LOD distance heuristics.
    pub fn radius(&self) -> f32 {
        let size = self.size();
        0.5 * (size[0] * size[0] + size[1] * size[1] + size[2] * size[2]).sqrt()
    }

    pub fn transformed(&self, matrix: glam::Mat4) -> Self {
        let mut points = [[0.0f32; 3]; 8];
        let mut index = 0;
        for x in [self.min[0], self.max[0]] {
            for y in [self.min[1], self.max[1]] {
                for z in [self.min[2], self.max[2]] {
                    let point = matrix.transform_point3(glam::Vec3::new(x, y, z));
                    points[index] = point.to_array();
                    index += 1;
                }
            }
        }
        Self::from_points(points)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CollisionBox {
    pub center: [f32; 3],
    pub half_extents: [f32; 3],
}

/// Collision representation. `Trimesh` is the exact input geometry (capped at
/// a sane triangle count); `Boxes` is the fallback for very dense meshes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum CollisionProxy {
    Trimesh {
        vertices: Vec<[f32; 3]>,
        indices: Vec<u32>,
    },
    Boxes(Vec<CollisionBox>),
    None,
}

impl CollisionProxy {
    pub fn summary(&self) -> String {
        match self {
            Self::Trimesh { vertices, indices } => {
                format!("trimesh({} verts, {} tris)", vertices.len(), indices.len() / 3)
            }
            Self::Boxes(boxes) => format!("boxes({})", boxes.len()),
            Self::None => "none".to_string(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum AlphaMode {
    Opaque,
    Mask(f32),
    Blend,
}

impl Default for AlphaMode {
    fn default() -> Self {
        Self::Opaque
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MeshMaterial {
    pub name: String,
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub normal_scale: f32,
    pub occlusion_strength: f32,
    pub emissive: [f32; 3],
    pub alpha: AlphaMode,
    pub double_sided: bool,
    pub base_color_texture: Option<String>,
    pub orm_texture: Option<String>,
    pub normal_texture: Option<String>,
    pub emissive_texture: Option<String>,
}

impl MeshMaterial {
    pub fn white(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            base_color: [1.0, 1.0, 1.0, 1.0],
            metallic: 0.0,
            roughness: 0.8,
            normal_scale: 1.0,
            occlusion_strength: 1.0,
            emissive: [0.0; 3],
            alpha: AlphaMode::Opaque,
            double_sided: false,
            base_color_texture: None,
            orm_texture: None,
            normal_texture: None,
            emissive_texture: None,
        }
    }

    pub fn texture_paths(&self) -> impl Iterator<Item = &String> {
        [
            self.base_color_texture.as_ref(),
            self.orm_texture.as_ref(),
            self.normal_texture.as_ref(),
            self.emissive_texture.as_ref(),
        ]
        .into_iter()
        .flatten()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SourceInfo {
    /// Human-readable importer (`gltf`, `procedural`, ...).
    pub importer: String,
    /// Source file path or generator name.
    pub source: String,
    /// FNV-1a 64 checksum of the source bytes (0 for procedural assets).
    pub checksum: u64,
    /// Pipeline version string.
    pub generated_by: String,
}

impl Default for SourceInfo {
    fn default() -> Self {
        Self {
            importer: "unknown".into(),
            source: String::new(),
            checksum: 0,
            generated_by: format!("fps_asset_pipeline {}", env!("CARGO_PKG_VERSION")),
        }
    }
}

/// Offline-baked vertex lighting for LOD0, produced by `fps_asset_pipeline bake`.
/// Stores linear RGB sky + sun irradiance per LOD0 vertex as a deterministic
/// vertex-color preview. Bevy 0.13 does ship runtime lightmaps/light probes
/// (`LightmapPlugin`, `LightProbe`, `EnvironmentMapLight`), but this pipeline
/// does not bake UV atlases or Bevy lightmap entities, and the runtime preview
/// is not a full GPU lightmap pipeline. The array length must equal LOD0 vertex
/// count.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BakedLighting {
    pub sun_direction: [f32; 3],
    pub sky_color: [f32; 3],
    pub ground_color: [f32; 3],
    pub irradiance: Vec<[f32; 3]>,
}

impl BakedLighting {
    pub fn mean_irradiance(&self) -> [f32; 3] {
        if self.irradiance.is_empty() {
            return [0.0; 3];
        }
        let mut sum = [0.0f64; 3];
        for sample in &self.irradiance {
            for axis in 0..3 {
                sum[axis] += sample[axis] as f64;
            }
        }
        let count = self.irradiance.len() as f64;
        [
            (sum[0] / count) as f32,
            (sum[1] / count) as f32,
            (sum[2] / count) as f32,
        ]
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FpsMesh {
    pub name: String,
    pub bounds: Bounds,
    pub materials: Vec<MeshMaterial>,
    pub lods: Vec<MeshLod>,
    pub collision: CollisionProxy,
    pub sockets: Vec<MeshSocket>,
    pub cook_options_hash: u64,
    /// Optional pre-rendered per-vertex lighting for LOD0.
    #[serde(default)]
    pub baked_lighting: Option<BakedLighting>,
    /// On-disk `.fpsmesh` header version this mesh was loaded from (or
    /// [`FORMAT_VERSION`] for freshly built assets). Not serialized into the
    /// bincode payload so v1–v3 wire layouts stay unchanged.
    #[serde(skip)]
    pub format_version: u32,
    pub source: SourceInfo,
}

mod v1 {
    use super::*;

    #[derive(Serialize, Deserialize)]
    pub struct MeshVertexV1 {
        pub position: [f32; 3],
        pub normal: [f32; 3],
        pub uv: [f32; 2],
        pub color: [f32; 4],
    }

    #[derive(Serialize, Deserialize)]
    pub struct MeshLodV1 {
        pub level: u8,
        pub screen_ratio: f32,
        pub vertices: Vec<MeshVertexV1>,
        pub indices: Vec<u32>,
        pub submeshes: Vec<Submesh>,
    }

    #[derive(Serialize, Deserialize)]
    pub struct MeshMaterialV1 {
        pub name: String,
        pub base_color: [f32; 4],
        pub metallic: f32,
        pub roughness: f32,
        pub emissive: [f32; 3],
        pub alpha: AlphaMode,
        pub double_sided: bool,
        pub base_color_texture: Option<String>,
        pub orm_texture: Option<String>,
        pub normal_texture: Option<String>,
        pub emissive_texture: Option<String>,
    }

    #[derive(Serialize, Deserialize)]
    pub struct FpsMeshV1 {
        pub name: String,
        pub bounds: Bounds,
        pub materials: Vec<MeshMaterialV1>,
        pub lods: Vec<MeshLodV1>,
        pub collision: CollisionProxy,
        pub source: SourceInfo,
    }

    impl From<FpsMeshV1> for FpsMesh {
        fn from(old: FpsMeshV1) -> Self {
            Self {
                name: old.name,
                bounds: old.bounds,
                materials: old
                    .materials
                    .into_iter()
                    .map(|m| MeshMaterial {
                        name: m.name,
                        base_color: m.base_color,
                        metallic: m.metallic,
                        roughness: m.roughness,
                        normal_scale: 1.0,
                        occlusion_strength: 1.0,
                        emissive: m.emissive,
                        alpha: m.alpha,
                        double_sided: m.double_sided,
                        base_color_texture: m.base_color_texture,
                        orm_texture: m.orm_texture,
                        normal_texture: m.normal_texture,
                        emissive_texture: m.emissive_texture,
                    })
                    .collect(),
                lods: old
                    .lods
                    .into_iter()
                    .map(|l| {
                        let mut verts: Vec<MeshVertex> = l
                            .vertices
                            .into_iter()
                            .map(|v| MeshVertex {
                                position: v.position,
                                normal: v.normal,
                                tangent: [1.0, 0.0, 0.0, 1.0],
                                uv: v.uv,
                                color: v.color,
                            })
                            .collect();
                        crate::optimize::generate_tangents(&mut verts, &l.indices);
                        MeshLod {
                            level: l.level,
                            screen_ratio: l.screen_ratio,
                            vertices: verts,
                            indices: l.indices,
                            submeshes: l.submeshes,
                        }
                    })
                    .collect(),
                collision: old.collision,
                sockets: Vec::new(),
                cook_options_hash: 0,
                baked_lighting: None,
                format_version: FORMAT_VERSION_V1,
                source: old.source,
            }
        }
    }
}

mod v2 {
    use super::*;

    /// Version 2 layout (v2 added tangents, sockets, cook hash and material
    /// normal/occlusion scales, but had no baked lighting block).
    #[derive(Serialize, Deserialize)]
    pub struct FpsMeshV2 {
        pub name: String,
        pub bounds: Bounds,
        pub materials: Vec<MeshMaterial>,
        pub lods: Vec<MeshLod>,
        pub collision: CollisionProxy,
        pub sockets: Vec<MeshSocket>,
        pub cook_options_hash: u64,
        pub source: SourceInfo,
    }

    impl From<FpsMeshV2> for FpsMesh {
        fn from(old: FpsMeshV2) -> Self {
            Self {
                name: old.name,
                bounds: old.bounds,
                materials: old.materials,
                lods: old.lods,
                collision: old.collision,
                sockets: old.sockets,
                cook_options_hash: old.cook_options_hash,
                baked_lighting: None,
                format_version: FORMAT_VERSION_V2,
                source: old.source,
            }
        }
    }
}

impl FpsMesh {
    pub fn triangle_count(&self, lod: usize) -> usize {
        self.lods.get(lod).map(MeshLod::triangle_count).unwrap_or(0)
    }

    pub fn validate(&self) -> Result<()> {
        if self.name.trim().is_empty() {
            return Err(PipelineError::Format("asset name is empty".into()));
        }
        if !self.bounds.min.iter().all(|v| v.is_finite())
            || !self.bounds.max.iter().all(|v| v.is_finite())
        {
            return Err(PipelineError::Format("asset bounds are not finite".into()));
        }
        if self.lods.is_empty() {
            return Err(PipelineError::Format("asset has no LOD levels".into()));
        }
        if self.lods[0].level != 0 {
            return Err(PipelineError::Format(
                "first LOD must be level 0".into(),
            ));
        }
        for socket in &self.sockets {
            if socket.name.trim().is_empty() {
                return Err(PipelineError::Format(
                    "socket with empty name is not allowed".into(),
                ));
            }
            if !socket.position.iter().all(|v| v.is_finite())
                || !socket.rotation.iter().all(|v| v.is_finite())
                || !socket.scale.iter().all(|v| v.is_finite())
            {
                return Err(PipelineError::Format(format!(
                    "socket '{}' has non-finite transform values",
                    socket.name
                )));
            }
        }
        if let Some(baked) = &self.baked_lighting {
            let lod0_vertices = self.lods[0].vertices.len();
            if baked.irradiance.len() != lod0_vertices {
                return Err(PipelineError::Format(format!(
                    "baked lighting has {} samples but LOD0 has {} vertices",
                    baked.irradiance.len(),
                    lod0_vertices
                )));
            }
            if !baked
                .irradiance
                .iter()
                .flatten()
                .all(|value| value.is_finite())
                || !baked.sun_direction.iter().all(|v| v.is_finite())
                || !baked.sky_color.iter().all(|v| v.is_finite())
                || !baked.ground_color.iter().all(|v| v.is_finite())
            {
                return Err(PipelineError::Format(
                    "baked lighting contains non-finite values".into(),
                ));
            }
        }
        for lod in &self.lods {
            if lod.indices.len() % 3 != 0 {
                return Err(PipelineError::Format(format!(
                    "LOD {} index count {} is not a multiple of 3",
                    lod.level,
                    lod.indices.len()
                )));
            }
            for (vertex_index, vertex) in lod.vertices.iter().enumerate() {
                if !vertex.position.iter().all(|v| v.is_finite())
                    || !vertex.normal.iter().all(|v| v.is_finite())
                    || !vertex.tangent.iter().all(|v| v.is_finite())
                    || !vertex.uv.iter().all(|v| v.is_finite())
                    || !vertex.color.iter().all(|v| v.is_finite())
                {
                    return Err(PipelineError::Format(format!(
                        "LOD {} vertex {vertex_index} contains non-finite data",
                        lod.level
                    )));
                }
            }
            if let Some(index) = lod.indices.iter().find(|&&i| i as usize >= lod.vertices.len()) {
                return Err(PipelineError::Format(format!(
                    "LOD {} index {index} out of range ({} vertices)",
                    lod.level,
                    lod.vertices.len()
                )));
            }
            for submesh in &lod.submeshes {
                if submesh.material as usize >= self.materials.len() {
                    return Err(PipelineError::Format(format!(
                        "LOD {} submesh references missing material {}",
                        lod.level, submesh.material
                    )));
                }
                let end = submesh.first_index as usize + submesh.index_count as usize;
                if end > lod.indices.len() {
                    return Err(PipelineError::Format(format!(
                        "LOD {} submesh range {}..{} exceeds index buffer {}",
                        lod.level,
                        submesh.first_index,
                        end,
                        lod.indices.len()
                    )));
                }
            }
        }
        Ok(())
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        self.validate()?;
        let payload = bincode::serialize(self)?;
        let mut bytes = Vec::with_capacity(8 + payload.len());
        bytes.extend_from_slice(&MAGIC);
        bytes.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        bytes.extend_from_slice(&payload);
        Ok(bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 8 {
            return Err(PipelineError::Format("file too short".into()));
        }
        if bytes[0..4] != MAGIC {
            return Err(PipelineError::Format(
                "bad magic: not a .fpsmesh file".into(),
            ));
        }
        let version = u32::from_le_bytes(bytes[4..8].try_into().expect("4 bytes"));
        let mut mesh: Self = match version {
            FORMAT_VERSION => bincode::deserialize(&bytes[8..])?,
            FORMAT_VERSION_V2 => {
                let old: v2::FpsMeshV2 = bincode::deserialize(&bytes[8..])?;
                old.into()
            }
            FORMAT_VERSION_V1 => {
                let old: v1::FpsMeshV1 = bincode::deserialize(&bytes[8..])?;
                old.into()
            }
            _ => {
                return Err(PipelineError::Format(format!(
                    "unsupported .fpsmesh version {version} (runtime supports v1..v{FORMAT_VERSION})"
                )));
            }
        };
        mesh.format_version = version;
        mesh.validate()?;
        Ok(mesh)
    }

    /// Writes `<dir>/<name>.fpsmesh` and `<dir>/<name>.fpsmesh.json`.
    pub fn save(&self, dir: &Path) -> Result<(PathBuf, PathBuf)> {
        fs::create_dir_all(dir)?;
        let safe_name = sanitize_file_name(&self.name);
        let mesh_path = dir.join(format!("{safe_name}.fpsmesh"));
        let manifest_path = dir.join(format!("{safe_name}.fpsmesh.json"));
        fs::write(&mesh_path, self.to_bytes()?)?;
        // `to_bytes` always rewrites the current on-disk version even when the
        // in-memory mesh was originally loaded from a v1/v2 file.
        let mut manifest = self.manifest();
        manifest.format_version = FORMAT_VERSION;
        fs::write(
            &manifest_path,
            serde_json::to_vec_pretty(&manifest).map_err(|err| {
                PipelineError::Format(format!("manifest serialization failed: {err}"))
            })?,
        )?;
        Ok((mesh_path, manifest_path))
    }

    pub fn load(path: &Path) -> Result<Self> {
        let bytes = fs::read(path)?;
        Self::from_bytes(&bytes)
    }

    pub fn manifest(&self) -> AssetManifest {
        AssetManifest {
            name: self.name.clone(),
            format_version: self.format_version,
            cook_options_hash: self.cook_options_hash,
            source: self.source.clone(),
            bounds: self.bounds,
            bounds_radius: self.bounds.radius(),
            lods: self
                .lods
                .iter()
                .map(|lod| ManifestLod {
                    level: lod.level,
                    vertices: lod.vertices.len(),
                    triangles: lod.triangle_count(),
                    screen_ratio: lod.screen_ratio,
                })
                .collect(),
            materials: self.materials.clone(),
            collision: self.collision.summary(),
            sockets: self.sockets.clone(),
            baked_lighting: self.baked_lighting.as_ref().map(|baked| {
                let luminance = |rgb: &[f32; 3]| {
                    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
                };
                let mut min_luminance = f32::INFINITY;
                let mut max_luminance = f32::NEG_INFINITY;
                let mut sum_luminance = 0.0f64;
                for sample in &baked.irradiance {
                    let value = luminance(sample);
                    min_luminance = min_luminance.min(value);
                    max_luminance = max_luminance.max(value);
                    sum_luminance += value as f64;
                }
                let count = baked.irradiance.len();
                if count == 0 {
                    min_luminance = 0.0;
                    max_luminance = 0.0;
                }
                BakedLightingSummary {
                    vertices: count,
                    sun_direction: baked.sun_direction,
                    sky_color: baked.sky_color,
                    ground_color: baked.ground_color,
                    mean_irradiance: baked.mean_irradiance(),
                    mean_luminance: if count == 0 {
                        0.0
                    } else {
                        (sum_luminance / count as f64) as f32
                    },
                    min_luminance,
                    max_luminance,
                }
            }),
            textures: {
                let mut textures: Vec<String> = self
                    .materials
                    .iter()
                    .flat_map(|material| material.texture_paths().cloned())
                    .collect();
                textures.sort();
                textures.dedup();
                textures
            },
        }
    }
}

/// Human-readable sidecar written next to every `.fpsmesh`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AssetManifest {
    pub name: String,
    pub format_version: u32,
    #[serde(default)]
    pub cook_options_hash: u64,
    pub source: SourceInfo,
    pub bounds: Bounds,
    pub bounds_radius: f32,
    pub lods: Vec<ManifestLod>,
    pub materials: Vec<MeshMaterial>,
    pub collision: String,
    #[serde(default)]
    pub sockets: Vec<MeshSocket>,
    #[serde(default)]
    pub baked_lighting: Option<BakedLightingSummary>,
    pub textures: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BakedLightingSummary {
    pub vertices: usize,
    pub sun_direction: [f32; 3],
    pub sky_color: [f32; 3],
    pub ground_color: [f32; 3],
    pub mean_irradiance: [f32; 3],
    pub mean_luminance: f32,
    pub min_luminance: f32,
    pub max_luminance: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ManifestLod {
    pub level: u8,
    pub vertices: usize,
    pub triangles: usize,
    pub screen_ratio: f32,
}

/// FNV-1a 64-bit. Used to identify the exact source file a cooked asset came
/// from without pulling in a crypto hash dependency.
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Hashes a canonical list of cook options (including the format version) into
/// the stable `cook_options_hash` stored on cooked assets. Sorting entries keeps
/// the hash independent of option declaration order.
pub fn hash_cook_options(entries: &[(&str, String)]) -> u64 {
    let mut sorted: Vec<(&str, &str)> = entries
        .iter()
        .map(|(key, value)| (*key, value.as_str()))
        .collect();
    sorted.sort_by(|a, b| a.0.cmp(b.0).then_with(|| a.1.cmp(b.1)));
    let mut canonical = Vec::new();
    canonical.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    for (key, value) in sorted {
        canonical.extend_from_slice(key.as_bytes());
        canonical.push(0);
        canonical.extend_from_slice(value.as_bytes());
        canonical.push(0xff);
    }
    fnv1a64(&canonical)
}

fn sanitize_file_name(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.') {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        out.push_str("asset");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_mesh() -> FpsMesh {
        FpsMesh {
            name: "tiny".into(),
            bounds: Bounds {
                min: [0.0; 3],
                max: [1.0; 3],
            },
            materials: vec![MeshMaterial::white("default")],
            lods: vec![MeshLod {
                level: 0,
                screen_ratio: 1.0,
                vertices: vec![
                    MeshVertex::new([0.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
                    MeshVertex::new([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
                    MeshVertex::new([0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
                ],
                indices: vec![0, 1, 2],
                submeshes: vec![Submesh {
                    material: 0,
                    first_index: 0,
                    index_count: 3,
                }],
            }],
            collision: CollisionProxy::None,
            sockets: Vec::new(),
            cook_options_hash: 0,
            baked_lighting: None,
            format_version: FORMAT_VERSION,
            source: SourceInfo::default(),
        }
    }

    #[test]
    fn binary_roundtrip_and_version_guard() {
        let mesh = tiny_mesh();
        let bytes = mesh.to_bytes().unwrap();
        let decoded = FpsMesh::from_bytes(&bytes).unwrap();
        assert_eq!(mesh, decoded);

        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        assert!(FpsMesh::from_bytes(&bad_magic).is_err());

        let mut bad_version = bytes;
        bad_version[4..8].copy_from_slice(&999u32.to_le_bytes());
        assert!(FpsMesh::from_bytes(&bad_version).is_err());
    }

    #[test]
    fn validation_rejects_out_of_range_indices() {
        let mut mesh = tiny_mesh();
        mesh.lods[0].indices = vec![0, 1, 99];
        assert!(mesh.validate().is_err());
    }

    #[test]
    fn checksum_is_stable() {
        assert_eq!(fnv1a64(b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a64(b"a"), 0xaf63_dc4c_8601_ec8c);
    }
}
