//! Offline asset pipeline for the FPS engine.
//!
//! The runtime crate only needs the versioned `.fpsmesh` reader, so the heavy
//! glTF / image dependencies are behind the `import-gltf` feature.
//!
//! Pipeline stages:
//! 1. Import glTF/GLB, bake node transforms, prune collision helper nodes
//!    (`UCX_`, `UBX_`, `USP_`, `UCP_`, `COL_`, `_col`) and honour `LODn`
//!    suffixes.
//! 2. Weld duplicate vertices and validate index buffers.
//! 3. Generate vertex-cluster LODs for levels that were not authored.
//! 4. Build a trimesh (or box fallback) collision proxy.
//! 5. Pack occlusion/roughness/metallic into a single ORM texture and convert
//!    textures to PNG next to the asset.
//! 6. Serialize a versioned `.fpsmesh` plus a human-readable JSON manifest.
//!
//! Everything in this crate is `no_std`-free, engine-independent code: the
//! same data can be consumed by a server, a tool or a Bevy client.

pub mod bake;
pub mod demo;
pub mod format;
pub mod ktx2_writer;
pub mod optimize;

#[cfg(feature = "import-gltf")]
pub mod asset_pack;
#[cfg(feature = "import-gltf")]
pub mod formats_import;
#[cfg(feature = "import-gltf")]
pub mod gltf_import;

pub use format::{
    AlphaMode, AssetManifest, BakedLighting, Bounds, CollisionBox, CollisionProxy, FpsMesh,
    ManifestLod, MeshLod, MeshMaterial, MeshSocket, MeshVertex, SourceInfo, Submesh,
    FORMAT_VERSION, MAGIC,
};
pub use optimize::{compute_bounds, generate_lod_chain, generate_tangents, weld};
pub use bake::{bake_lighting, BakeOptions, BakeReport};
