//! Runtime loading and cooking for `.fpsmesh` assets produced by
//! `tools/asset_pipeline`.
//!
//! The loader parses the versioned binary and converts it into Bevy meshes
//! (positions, normals, authored tangents, UVs, vertex colours), textured
//! `StandardMaterial`s, distance-based LOD entities, optional LOD0
//! baked-lighting preview meshes, and a Rapier collision proxy.
//!
//! Material texture paths are resolved relative to the `.fpsmesh` asset path
//! (e.g. `models/crate.fpsmesh` + `textures/crate.png` ->
//! `models/textures/crate.png`). Base colour/emissive images load as sRGB;
//! normal/ORM images load as linear. ORM binds to both the metallic-roughness
//! and occlusion slots. Props wait for their textures to finish loading before
//! compiling their material cache entry, and missing textures degrade to
//! factor-only materials instead of blocking the prop.

use bevy::asset::io::Reader;
use bevy::asset::{
    Asset, AssetEvent, AssetId, AssetLoader, AssetPath, AsyncReadExt, BoxedFuture, LoadContext,
    LoadState,
};
use bevy::prelude::*;
use bevy::reflect::TypePath;
use bevy::render::mesh::Indices;
use bevy::render::render_asset::RenderAssetUsages;
use bevy::render::render_resource::PrimitiveTopology;
use bevy::render::texture::{Image, ImageLoaderSettings};
use fps_asset_pipeline::{
    AlphaMode as AssetAlphaMode, CollisionProxy, FpsMesh, MeshLod, MeshMaterial, Submesh,
};
use fps_engine_core::rapier3d::na::{Isometry3, Translation3, UnitQuaternion};
use fps_engine_core::rapier3d::prelude::{ColliderBuilder, ColliderHandle, Point};
use fps_engine_core::rustc_hash::FxHashMap;
use fps_engine_core::PhysicsWorld;
use std::collections::{HashMap, VecDeque};

use crate::characteristics::RenderClass;
use crate::optimization::{camera_moved, OptimizationConfig};
use crate::render_quality::{DistanceCullingCamera, LodBias};

/// Bevy asset wrapper around the pipeline's serializable mesh.
#[derive(Asset, TypePath, Debug)]
pub struct FpsMeshAsset {
    pub mesh: FpsMesh,
}

/// Loads `.fpsmesh` files. Registered by [`MeshAssetPlugin`].
#[derive(Default)]
pub struct FpsMeshLoader;

impl AssetLoader for FpsMeshLoader {
    type Asset = FpsMeshAsset;
    type Settings = ();
    type Error = std::io::Error;

    fn load<'a>(
        &'a self,
        reader: &'a mut Reader,
        _settings: &'a Self::Settings,
        _load_context: &'a mut LoadContext,
    ) -> BoxedFuture<'a, Result<Self::Asset, Self::Error>> {
        Box::pin(async move {
            let mut bytes = Vec::new();
            reader.read_to_end(&mut bytes).await?;
            let mesh = FpsMesh::from_bytes(&bytes)
                .map_err(|err| std::io::Error::new(std::io::ErrorKind::InvalidData, err))?;
            Ok(FpsMeshAsset { mesh })
        })
    }

    fn extensions(&self) -> &[&str] {
        &["fpsmesh"]
    }
}

/// Toggles the LOD0 baked-lighting preview mesh variant produced by
/// `fps_asset_pipeline bake`. Rendering-only; toggled by the runtime controls.
#[derive(Resource, Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct BakedLightingPreview(pub bool);

/// Links a LOD0 submesh entity to its standard and baked-lighting mesh handles
/// so the runtime preview toggle can swap them without touching materials.
#[derive(Component, Debug, Clone)]
pub struct BakedMeshVariant {
    pub base: Handle<Mesh>,
    pub baked: Handle<Mesh>,
}

/// Maximum number of resolved texture handles kept by [`PropTextureCache`].
/// Once exceeded the oldest entries are evicted FIFO; materials already using
/// an evicted handle keep their own strong reference to the image, so eviction
/// only bounds cache bookkeeping and releases unreferenced textures.
pub const MAX_PROP_TEXTURE_CACHE_ENTRIES: usize = 256;

/// Keeps runtime-loaded `.fpsmesh` texture handles alive while images decode
/// (and after material compilation) and remembers failed paths so each missing
/// texture is reported once. Keyed by resolved asset path + sRGB flag. Bounded
/// to [`MAX_PROP_TEXTURE_CACHE_ENTRIES`] entries via FIFO eviction.
#[derive(Resource)]
pub struct PropTextureCache {
    entries: HashMap<(AssetPath<'static>, bool), CachedPropTexture>,
    insertion_order: VecDeque<(AssetPath<'static>, bool)>,
    max_entries: usize,
    pub evictions: u64,
}

impl Default for PropTextureCache {
    fn default() -> Self {
        Self::with_limit(MAX_PROP_TEXTURE_CACHE_ENTRIES)
    }
}

impl PropTextureCache {
    pub fn with_limit(max_entries: usize) -> Self {
        Self {
            entries: HashMap::new(),
            insertion_order: VecDeque::new(),
            max_entries: max_entries.max(1),
            evictions: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    fn insert(&mut self, key: (AssetPath<'static>, bool), entry: CachedPropTexture) {
        if self.entries.contains_key(&key) {
            self.entries.insert(key, entry);
            return;
        }
        self.entries.insert(key.clone(), entry);
        self.insertion_order.push_back(key);
        while self.entries.len() > self.max_entries {
            let Some(oldest) = self.insertion_order.pop_front() else {
                break;
            };
            if self.entries.remove(&oldest).is_some() {
                self.evictions += 1;
            }
        }
    }
}

struct CachedPropTexture {
    handle: Handle<Image>,
    warned_failure: bool,
}

/// Placeholder entity that becomes a renderable prop once its `.fpsmesh`
/// asset finishes loading.
#[derive(Component, Debug, Clone)]
pub struct PendingMeshProp {
    pub handle: Handle<FpsMeshAsset>,
    /// World transform applied to the whole asset (origin at the asset's local
    /// origin, usually the bottom centre for props).
    pub placement: Transform,
    /// Rendering contract for this asset (opaque prop by default).
    pub render_class: RenderClass,
    /// Build a Rapier collider from the baked collision proxy.
    pub collide: bool,
    /// Optional extra distance at which the whole prop is culled.
    pub cull_distance: Option<f32>,
    /// Optional existing parent entity to attach the spawned LOD hierarchy under
    /// (for example a moving/hideable `CombatTarget`). Implicitly disables
    /// baked collider creation so the parent owns physics.
    pub attach_to: Option<Entity>,
}

impl PendingMeshProp {
    pub fn new(handle: Handle<FpsMeshAsset>, placement: Transform) -> Self {
        Self {
            handle,
            placement,
            render_class: RenderClass::Prop,
            collide: true,
            cull_distance: None,
            attach_to: None,
        }
    }

    /// Overrides the asset's render class (e.g. `Viewmodel` for a first-person
    /// weapon, `Foliage` for a bush, `Emissive` for a lantern).
    pub fn with_class(mut self, class: RenderClass) -> Self {
        self.render_class = class;
        self
    }

    /// Parents the compiled prop hierarchy to an existing entity and disables
    /// automatic collision proxy spawning (the parent owns its collider).
    pub fn with_parent(mut self, parent: Entity) -> Self {
        self.attach_to = Some(parent);
        self.collide = false;
        self
    }
}

/// Distance-based LOD selection for a spawned asset. Each entry maps a LOD
/// level root entity to the maximum distance at which it is shown.
#[derive(Component, Debug)]
pub struct LodGroup {
    pub levels: Vec<(Entity, f32)>,
}

/// Marks a LOD level root (parent of one or more submesh entities).
#[derive(Component, Debug, Clone, Copy)]
pub struct LodLevel;

/// Marker on spawned prop roots that own Rapier colliders in [`PropColliderRegistry`].
#[derive(Component, Debug, Clone, Copy)]
pub struct HasPropColliders;

/// Tracks Rapier colliders owned by spawned `.fpsmesh` props so despawning an
/// entity automatically cleans up its physics colliders without leaking.
#[derive(Resource, Default)]
pub struct PropColliderRegistry(pub FxHashMap<Entity, Vec<ColliderHandle>>);

// =============================================================================
// Compiled GPU-handle cache
// =============================================================================

/// Compiled GPU resources for one `(asset, RenderClass)` pair. Every instance
/// of the same prop reuses the exact same `Handle<Mesh>` and
/// `Handle<StandardMaterial>` values, which makes `bevy_pbr`'s automatic
/// batching (`RenderMeshInstances::should_batch`) eligible to instance draws
/// across prop instances. Keyed by `AssetId<FpsMeshAsset>` so reloading or
/// removing an asset produces a new key; `sys_invalidate_mesh_cache` also
/// evicts entries on `AssetEvent::Modified` / `Removed`.
#[derive(Resource)]
pub struct MeshAssetCache {
    enabled: bool,
    entries: HashMap<(AssetId<FpsMeshAsset>, RenderClass), CachedMeshEntry>,
    pub hits: u32,
    pub misses: u32,
}

/// One compiled cache entry. `source` is a strong handle that keeps the loaded
/// `.fpsmesh` asset alive while its compiled GPU handles are cached; without it
/// the asset server would unload the source asset (emitting `Removed`) as soon
/// as the last pending-prop entity despawns.
struct CachedMeshEntry {
    #[allow(dead_code)]
    source: Handle<FpsMeshAsset>,
    compiled: CompiledMeshAsset,
}

impl MeshAssetCache {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            entries: HashMap::new(),
            hits: 0,
            misses: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }
}

impl Default for MeshAssetCache {
    fn default() -> Self {
        Self::new(true)
    }
}

struct CompiledMeshAsset {
    lods: Vec<CompiledLod>,
    material_count: usize,
}

struct CompiledLod {
    level: u8,
    max_distance: f32,
    submeshes: Vec<CompiledSubmesh>,
}

struct CompiledSubmesh {
    material: Handle<StandardMaterial>,
    mesh: Handle<Mesh>,
    /// Alternate LOD0 mesh with baked irradiance folded into vertex colour.
    baked_mesh: Option<Handle<Mesh>>,
}

pub struct MeshAssetPlugin;

impl Plugin for MeshAssetPlugin {
    fn build(&self, app: &mut App) {
        let cache_enabled = app
            .world
            .get_resource::<OptimizationConfig>()
            .map(|config| config.mesh_cache)
            .unwrap_or(true);
        if !cache_enabled {
            println!(
                "[CACHE] FPS mesh cache disabled (FPS_MESH_CACHE=0): every prop instance compiles its own Mesh+StandardMaterial handles (no cross-instance sharing/batching)."
            );
        }
        app.init_asset::<FpsMeshAsset>()
            .register_asset_loader(FpsMeshLoader)
            .insert_resource(MeshAssetCache::new(cache_enabled))
            .init_resource::<PropColliderRegistry>()
            .init_resource::<BakedLightingPreview>()
            .init_resource::<PropTextureCache>()
            .add_systems(
                Update,
                (
                    sys_cleanup_prop_colliders,
                    sys_invalidate_mesh_cache,
                    sys_spawn_pending_mesh_props,
                    sys_update_baked_preview,
                    sys_select_lod,
                )
                    .chain(),
            );
    }
}

/// Evicts compiled handles when an asset changes or is removed. Assets are
/// immutable in the shipped unprocessed pipeline, so this only fires on
/// explicit reloads/hot-reload builds; it keeps cached handles from going
/// stale if the engine later enables asset watching.
fn sys_invalidate_mesh_cache(
    mut events: EventReader<AssetEvent<FpsMeshAsset>>,
    mut cache: ResMut<MeshAssetCache>,
) {
    if !cache.enabled {
        events.clear();
        return;
    }
    let mut changed_ids: Vec<AssetId<FpsMeshAsset>> = Vec::new();
    for event in events.read() {
        match event {
            AssetEvent::Modified { id } | AssetEvent::Removed { id } => changed_ids.push(*id),
            _ => {}
        }
    }
    if changed_ids.is_empty() {
        return;
    }
    let before = cache.entries.len();
    cache
        .entries
        .retain(|(id, _), _| !changed_ids.contains(id));
    let evicted = before.saturating_sub(cache.entries.len());
    if evicted > 0 {
        println!(
            "[CACHE] FPS mesh cache evicted {} compiled entr{} after asset change ({} remain).",
            evicted,
            if evicted == 1 { "y" } else { "ies" },
            cache.len()
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn sys_spawn_pending_mesh_props(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    assets: Res<Assets<FpsMeshAsset>>,
    images: Res<Assets<Image>>,
    mut texture_cache: ResMut<PropTextureCache>,
    baked_preview: Res<BakedLightingPreview>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut physics: ResMut<PhysicsWorld>,
    mut collider_registry: ResMut<PropColliderRegistry>,
    mut cache: ResMut<MeshAssetCache>,
    pending: Query<(Entity, &PendingMeshProp)>,
) {
    let mut cache_changed = false;
    for (entity, prop) in &pending {
        match asset_server.get_load_state(&prop.handle) {
            Some(LoadState::Loaded) => {
                let Some(asset) = assets.get(&prop.handle) else {
                    continue;
                };
                let asset_path = prop.handle.path().cloned();
                if cache.enabled {
                    let key = (prop.handle.id(), prop.render_class);
                    if cache.entries.contains_key(&key) {
                        cache.hits += 1;
                    } else {
                        // Textures still decoding: keep the pending prop alive
                        // and retry next frame instead of caching a material
                        // with missing texture bindings.
                        let Some(compiled) = compile_mesh_asset(
                            &asset.mesh,
                            prop.render_class,
                            asset_path.as_ref(),
                            &asset_server,
                            &images,
                            &mut texture_cache,
                            &mut meshes,
                            &mut materials,
                        ) else {
                            continue;
                        };
                        println!(
                            "[MESH ASSET] Compiled '{}' ({} LODs, {} materials) into shared GPU handles (cache miss).",
                            asset.mesh.name, compiled.lods.len(), compiled.material_count
                        );
                        cache.entries.insert(
                            key,
                            CachedMeshEntry {
                                source: prop.handle.clone(),
                                compiled,
                            },
                        );
                        cache.misses += 1;
                    }
                    cache_changed = true;
                    if let Some(entry) = cache.entries.get(&key) {
                        spawn_compiled_prop(
                            &mut commands,
                            &mut physics,
                            &mut collider_registry,
                            &asset.mesh,
                            prop,
                            &entry.compiled,
                            baked_preview.0,
                        );
                    }
                } else {
                    let Some(compiled) = compile_mesh_asset(
                        &asset.mesh,
                        prop.render_class,
                        asset_path.as_ref(),
                        &asset_server,
                        &images,
                        &mut texture_cache,
                        &mut meshes,
                        &mut materials,
                    ) else {
                        continue;
                    };
                    spawn_compiled_prop(
                        &mut commands,
                        &mut physics,
                        &mut collider_registry,
                        &asset.mesh,
                        prop,
                        &compiled,
                        baked_preview.0,
                    );
                }
                commands.entity(entity).despawn_recursive();
            }
            Some(LoadState::Failed) => {
                warn!(
                    "failed to load .fpsmesh '{}' (see asset server logs for details)",
                    prop.handle
                        .path()
                        .map(|path| path.to_string())
                        .unwrap_or_else(|| format!("{:?}", prop.handle.id()))
                );
                commands.entity(entity).despawn_recursive();
            }
            _ => {}
        }
    }

    if cache_changed {
        println!(
            "[CACHE] FPS mesh cache: {} entries | hits={} misses={} | prop textures={} (evictions={}) | sharing={} (shared Mesh+StandardMaterial handles: Bevy automatic batching eligible)",
            cache.len(),
            cache.hits,
            cache.misses,
            texture_cache.len(),
            texture_cache.evictions,
            if cache.enabled { "on" } else { "off" },
        );
    }
}

fn material_from_asset(material: &MeshMaterial) -> StandardMaterial {
    StandardMaterial {
        base_color: Color::rgba_linear(
            material.base_color[0],
            material.base_color[1],
            material.base_color[2],
            material.base_color[3],
        ),
        perceptual_roughness: material.roughness.clamp(0.0, 1.0),
        metallic: material.metallic.clamp(0.0, 1.0),
        emissive: Color::rgb_linear(
            material.emissive[0],
            material.emissive[1],
            material.emissive[2],
        ),
        alpha_mode: match material.alpha {
            AssetAlphaMode::Opaque => AlphaMode::Opaque,
            AssetAlphaMode::Mask(cutoff) => AlphaMode::Mask(cutoff),
            AssetAlphaMode::Blend => AlphaMode::Blend,
        },
        double_sided: material.double_sided,
        ..default()
    }
}

/// True when the cooked material authors a normal scale or occlusion strength
/// that Bevy 0.13's `StandardMaterial` cannot represent; the importer warns
/// once per compiled material and these factors are ignored.
fn material_ignores_pbr_extensions(material: &MeshMaterial) -> bool {
    (material.normal_scale - 1.0).abs() > 1e-4 || (material.occlusion_strength - 1.0).abs() > 1e-4
}

#[derive(Default)]
struct MaterialTextureSlots {
    base_color: Option<Handle<Image>>,
    orm: Option<Handle<Image>>,
    normal: Option<Handle<Image>>,
    emissive: Option<Handle<Image>>,
}

impl MaterialTextureSlots {
    #[cfg(test)]
    const EMPTY: Self = Self {
        base_color: None,
        orm: None,
        normal: None,
        emissive: None,
    };
}

enum TextureState {
    Loaded(Handle<Image>),
    Missing,
    Pending,
}

/// Resolves a manifest texture path relative to the `.fpsmesh` asset path.
fn resolve_texture_path(
    base: &AssetPath<'static>,
    relative: &str,
) -> Result<AssetPath<'static>, String> {
    let relative = relative.trim();
    if relative.is_empty() {
        return Err("empty texture path".to_string());
    }
    base.resolve_embed(relative)
        .map_err(|err| format!("invalid relative texture path '{relative}': {err}"))
}

#[allow(clippy::too_many_arguments)]
fn load_prop_texture(
    cache: &mut PropTextureCache,
    asset_server: &AssetServer,
    images: &Assets<Image>,
    base_path: Option<&AssetPath<'static>>,
    relative: &str,
    srgb: bool,
    material_name: &str,
    role: &str,
) -> TextureState {
    let Some(base_path) = base_path else {
        warn!(
            "[MESH ASSET] material '{material_name}' references {role} texture '{relative}', but the .fpsmesh handle has no asset path; skipping texture."
        );
        return TextureState::Missing;
    };
    let resolved = match resolve_texture_path(base_path, relative) {
        Ok(path) => path,
        Err(err) => {
            warn!(
                "[MESH ASSET] material '{material_name}' {role} texture '{relative}' skipped: {err}"
            );
            return TextureState::Missing;
        }
    };
    let key = (resolved.clone(), srgb);
    if !cache.entries.contains_key(&key) {
        let handle: Handle<Image> = asset_server.load_with_settings(
            resolved.clone(),
            move |settings: &mut ImageLoaderSettings| {
                settings.is_srgb = srgb;
            },
        );
        cache.insert(
            key.clone(),
            CachedPropTexture {
                handle,
                warned_failure: false,
            },
        );
    }
    let Some(entry) = cache.entries.get_mut(&key) else {
        return TextureState::Missing;
    };
    if images.contains(&entry.handle) {
        return TextureState::Loaded(entry.handle.clone());
    }
    match asset_server.get_load_state(&entry.handle) {
        Some(LoadState::Loaded) => TextureState::Loaded(entry.handle.clone()),
        Some(LoadState::Failed) => {
            if !entry.warned_failure {
                entry.warned_failure = true;
                warn!(
                    "[MESH ASSET] material '{material_name}' {role} texture '{}' failed to load; using factor-only material.",
                    resolved
                );
            }
            TextureState::Missing
        }
        _ => TextureState::Pending,
    }
}

#[allow(clippy::too_many_arguments)]
fn resolve_material_slot(
    relative: Option<&String>,
    base_path: Option<&AssetPath<'static>>,
    srgb: bool,
    role: &str,
    material: &MeshMaterial,
    cache: &mut PropTextureCache,
    asset_server: &AssetServer,
    images: &Assets<Image>,
) -> Option<Option<Handle<Image>>> {
    let Some(relative) = relative else {
        return Some(None);
    };
    match load_prop_texture(
        cache,
        asset_server,
        images,
        base_path,
        relative,
        srgb,
        &material.name,
        role,
    ) {
        TextureState::Loaded(handle) => Some(Some(handle)),
        TextureState::Missing => Some(None),
        TextureState::Pending => None,
    }
}

/// Resolves every texture of one material. Returns `None` while any referenced
/// image is still loading; strong handles live in `PropTextureCache` so the
/// loads are not cancelled between retries.
fn acquire_material_textures(
    material: &MeshMaterial,
    base_path: Option<&AssetPath<'static>>,
    cache: &mut PropTextureCache,
    asset_server: &AssetServer,
    images: &Assets<Image>,
) -> Option<MaterialTextureSlots> {
    let base_color = resolve_material_slot(
        material.base_color_texture.as_ref(),
        base_path,
        true,
        "base-color",
        material,
        cache,
        asset_server,
        images,
    )?;
    let orm = resolve_material_slot(
        material.orm_texture.as_ref(),
        base_path,
        false,
        "ORM",
        material,
        cache,
        asset_server,
        images,
    )?;
    let normal = resolve_material_slot(
        material.normal_texture.as_ref(),
        base_path,
        false,
        "normal",
        material,
        cache,
        asset_server,
        images,
    )?;
    let emissive = resolve_material_slot(
        material.emissive_texture.as_ref(),
        base_path,
        true,
        "emissive",
        material,
        cache,
        asset_server,
        images,
    )?;
    Some(MaterialTextureSlots {
        base_color,
        orm,
        normal,
        emissive,
    })
}

fn material_from_asset_with_textures(
    material: &MeshMaterial,
    textures: &MaterialTextureSlots,
) -> StandardMaterial {
    let mut out = material_from_asset(material);
    out.base_color_texture = textures.base_color.clone();
    // glTF ORM packs occlusion (R), roughness (G), metallic (B). Bevy's
    // StandardMaterial reads metallic/roughness from G/B and occlusion from R,
    // so the same linear texture binds to both slots.
    out.metallic_roughness_texture = textures.orm.clone();
    out.occlusion_texture = textures.orm.clone();
    out.normal_map_texture = textures.normal.clone();
    out.emissive_texture = textures.emissive.clone();
    out
}

/// Applies a tone curve to baked irradiance and multiplies it into the
/// authored vertex colour. The alternate LOD0 meshes stay on the standard PBR
/// material; only `ATTRIBUTE_COLOR` and the mesh handle differ.
fn baked_vertex_color(base: [f32; 4], irradiance: [f32; 3]) -> [f32; 4] {
    let tone = |x: f32| {
        let x = if x.is_finite() { x.max(0.0) } else { 0.0 };
        x / (1.0 + x)
    };
    [
        (base[0] * tone(irradiance[0])).clamp(0.0, 1.0),
        (base[1] * tone(irradiance[1])).clamp(0.0, 1.0),
        (base[2] * tone(irradiance[2])).clamp(0.0, 1.0),
        base[3].clamp(0.0, 1.0),
    ]
}

fn build_submesh_mesh(lod: &MeshLod, submesh: Submesh) -> Mesh {
    build_submesh_mesh_variant(lod, submesh, None)
}

fn build_baked_submesh_mesh(
    lod: &MeshLod,
    submesh: Submesh,
    irradiance: &[[f32; 3]],
) -> Mesh {
    build_submesh_mesh_variant(lod, submesh, Some(irradiance))
}

fn build_submesh_mesh_variant(
    lod: &MeshLod,
    submesh: Submesh,
    baked_irradiance: Option<&[[f32; 3]]>,
) -> Mesh {
    // Compact only the vertices referenced by this submesh so multi-material
    // assets do not duplicate the entire LOD vertex buffer per material.
    let sub_indices = lod.submesh_indices(submesh);
    let mut remap = vec![u32::MAX; lod.vertices.len()];
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut tangents = Vec::new();
    let mut uvs = Vec::new();
    let mut colors = Vec::new();
    let mut indices = Vec::with_capacity(sub_indices.len());

    for &old_index in sub_indices {
        let old = old_index as usize;
        let new_index = if remap[old] != u32::MAX {
            remap[old]
        } else {
            let vertex = lod.vertices[old];
            let next = positions.len() as u32;
            positions.push(vertex.position);
            normals.push(vertex.normal);
            tangents.push(vertex.tangent);
            uvs.push(vertex.uv);
            let color = match baked_irradiance {
                Some(irradiance) => {
                    let sample = irradiance.get(old).copied().unwrap_or([0.0; 3]);
                    baked_vertex_color(vertex.color, sample)
                }
                None => vertex.color,
            };
            colors.push(color);
            remap[old] = next;
            next
        };
        indices.push(new_index);
    }

    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::RENDER_WORLD,
    );
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_attribute(Mesh::ATTRIBUTE_TANGENT, tangents);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
    mesh.insert_indices(Indices::U32(indices));
    mesh
}

/// Builds shared `Mesh` + `StandardMaterial` handles once for one
/// `(asset, RenderClass)` pair. Returns `None` while any referenced texture is
/// still loading so the prop stays pending instead of caching a partial
/// material.
#[allow(clippy::too_many_arguments)]
fn compile_mesh_asset(
    asset: &FpsMesh,
    render_class: RenderClass,
    asset_path: Option<&AssetPath<'static>>,
    asset_server: &AssetServer,
    images: &Assets<Image>,
    texture_cache: &mut PropTextureCache,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
) -> Option<CompiledMeshAsset> {
    let mut texture_slots = Vec::with_capacity(asset.materials.len());
    for material in &asset.materials {
        let slots = acquire_material_textures(
            material,
            asset_path,
            texture_cache,
            asset_server,
            images,
        )?;
        if material_ignores_pbr_extensions(material) {
            warn!(
                "[MESH ASSET] material '{}' authors normal_scale={:.2} / occlusion_strength={:.2}; Bevy 0.13 StandardMaterial lacks those fields, using 1.0.",
                material.name, material.normal_scale, material.occlusion_strength
            );
        }
        texture_slots.push(slots);
    }

    let radius = asset.bounds.radius().max(0.25);
    let material_handles: Vec<Handle<StandardMaterial>> = asset
        .materials
        .iter()
        .zip(&texture_slots)
        .map(|(material, slots)| {
            materials.add(render_class.material(material_from_asset_with_textures(
                material, slots,
            )))
        })
        .collect();
    let material_count = material_handles.len();
    let mut fallback_material: Option<Handle<StandardMaterial>> = None;

    // Baked lighting targets LOD0 vertices only; validate length defensively
    // (format validation also checks it) so a mismatched cook never panics.
    let baked_irradiance: Option<&[[f32; 3]]> = match asset.baked_lighting.as_ref() {
        Some(baked) => {
            let lod0_vertices = asset.lods.first().map(|lod| lod.vertices.len()).unwrap_or(0);
            if lod0_vertices > 0 && baked.irradiance.len() == lod0_vertices {
                Some(baked.irradiance.as_slice())
            } else {
                warn!(
                    "[MESH ASSET] '{}' baked lighting has {} samples but LOD0 has {} vertices; ignoring baked preview data.",
                    asset.name,
                    baked.irradiance.len(),
                    lod0_vertices
                );
                None
            }
        }
        None => None,
    };

    let mut lods = Vec::with_capacity(asset.lods.len());
    for (index, lod) in asset.lods.iter().enumerate() {
        // With no authored thresholds, derive distances from the LOD's
        // screen-ratio target: smaller ratios mean the LOD is valid farther
        // away. `radius` scales the thresholds to the object's size.
        let max_distance = asset
            .lods
            .get(index + 1)
            .map(|next| (3.0 * radius / next.screen_ratio.max(0.01)).clamp(2.0, 500.0))
            .unwrap_or(f32::INFINITY);

        let mut submeshes = Vec::new();
        for submesh in &lod.submeshes {
            if submesh.index_count == 0 {
                continue;
            }
            let material = if let Some(handle) = material_handles.get(submesh.material as usize) {
                handle.clone()
            } else {
                fallback_material
                    .get_or_insert_with(|| {
                        materials.add(render_class.material(StandardMaterial {
                            base_color: Color::WHITE,
                            ..default()
                        }))
                    })
                    .clone()
            };
            let mesh = meshes.add(build_submesh_mesh(lod, *submesh));
            let baked_mesh = if index == 0 {
                baked_irradiance.map(|irradiance| {
                    meshes.add(build_baked_submesh_mesh(lod, *submesh, irradiance))
                })
            } else {
                None
            };
            submeshes.push(CompiledSubmesh {
                material,
                mesh,
                baked_mesh,
            });
        }
        lods.push(CompiledLod {
            level: lod.level,
            max_distance,
            submeshes,
        });
    }

    Some(CompiledMeshAsset {
        lods,
        material_count,
    })
}

/// Swaps LOD0 submeshes between authored and baked-preview meshes whenever the
/// preview resource changes (and picks the right variant for newly spawned
/// props). Render-only; never touches simulation state.
fn sys_update_baked_preview(
    preview: Res<BakedLightingPreview>,
    mut last: Local<Option<bool>>,
    mut variants: Query<(&BakedMeshVariant, &mut Handle<Mesh>)>,
) {
    // Newly spawned props already pick the current variant in
    // `spawn_compiled_prop`; existing props only need work when the resource
    // actually changed (resource Added counts as changed).
    if !preview.is_changed() {
        return;
    }
    let enabled = preview.0;
    if let Some(previous) = *last {
        if previous != enabled {
            println!(
                "[MESH ASSET] Baked lighting preview {}.",
                if enabled { "ON" } else { "OFF" }
            );
        }
    }
    *last = Some(enabled);

    for (variant, mut mesh) in &mut variants {
        let desired = if enabled { &variant.baked } else { &variant.base };
        if *mesh != *desired {
            *mesh = desired.clone();
        }
    }
}

fn spawn_compiled_prop(
    commands: &mut Commands,
    physics: &mut PhysicsWorld,
    collider_registry: &mut PropColliderRegistry,
    asset: &FpsMesh,
    prop: &PendingMeshProp,
    compiled: &CompiledMeshAsset,
    baked_preview: bool,
) {
    if let Some(parent) = prop.attach_to {
        if commands.get_entity(parent).is_none() {
            return;
        }
    }

    let mut root_commands = commands.spawn((
        SpatialBundle {
            transform: prop.placement,
            ..default()
        },
        LodGroup { levels: Vec::new() },
        Name::new(asset.name.clone()),
    ));
    if prop.attach_to.is_some() {
        // Parent entity owns distance culling; child visual only needs layer + shadow flags.
        prop.render_class.apply_visual(&mut root_commands);
    } else {
        prop.render_class.apply(&mut root_commands);
    }
    let root = root_commands.id();

    let mut levels: Vec<(Entity, f32)> = Vec::with_capacity(compiled.lods.len());
    for lod in &compiled.lods {
        let level_entity = commands
            .spawn((
                SpatialBundle {
                    visibility: Visibility::Hidden,
                    ..default()
                },
                LodLevel,
                Name::new(format!("{}_LOD{}", asset.name, lod.level)),
            ))
            .id();
        levels.push((level_entity, lod.max_distance));

        for submesh in &lod.submeshes {
            let mesh = if baked_preview {
                submesh
                    .baked_mesh
                    .clone()
                    .unwrap_or_else(|| submesh.mesh.clone())
            } else {
                submesh.mesh.clone()
            };
            let mut child_commands = commands.spawn(PbrBundle {
                mesh,
                material: submesh.material.clone(),
                ..default()
            });
            // The root owns distance culling; children only need layer and
            // shadow characteristics.
            prop.render_class.apply_visual(&mut child_commands);
            if let Some(baked) = &submesh.baked_mesh {
                child_commands.insert(BakedMeshVariant {
                    base: submesh.mesh.clone(),
                    baked: baked.clone(),
                });
            }
            let child = child_commands.id();
            commands.entity(level_entity).push_children(&[child]);
        }
    }
    commands.entity(root).push_children(
        &levels
            .iter()
            .map(|(entity, _)| *entity)
            .collect::<Vec<_>>(),
    );
    commands.entity(root).insert(LodGroup { levels });
    if let Some(parent) = prop.attach_to {
        commands.entity(parent).push_children(&[root]);
    }

    if prop.collide {
        let handles = insert_collision(physics, &asset.collision, &prop.placement);
        if !handles.is_empty() {
            collider_registry.0.insert(root, handles);
            commands.entity(root).insert(HasPropColliders);
        }
    }
    if let Some(cull_distance) = prop.cull_distance {
        commands
            .entity(root)
            .insert(crate::map_loader::CullDistance(cull_distance));
    }

    println!(
        "[MESH ASSET] Spawned '{}' ({} LODs, {} materials, collision {})",
        asset.name,
        asset.lods.len(),
        compiled.material_count,
        asset.collision.summary()
    );
}

fn insert_collision(
    physics: &mut PhysicsWorld,
    proxy: &CollisionProxy,
    placement: &Transform,
) -> Vec<ColliderHandle> {
    let mut handles = Vec::new();
    match proxy {
        CollisionProxy::Trimesh { vertices, indices } => {
            if indices.len() < 3 {
                return handles;
            }
            let matrix = placement.compute_matrix();
            let points: Vec<Point<f32>> = vertices
                .iter()
                .map(|vertex| {
                    let point = matrix.transform_point3(Vec3::from_array(*vertex));
                    Point::new(point.x, point.y, point.z)
                })
                .collect();
            let triangles: Vec<[u32; 3]> = indices
                .chunks_exact(3)
                .map(|triangle| [triangle[0], triangle[1], triangle[2]])
                .collect();
            handles.push(
                physics
                    .colliders
                    .insert(ColliderBuilder::trimesh(points, triangles).build()),
            );
        }
        CollisionProxy::Boxes(boxes) => {
            for box_proxy in boxes {
                let center = placement.transform_point(Vec3::from_array(box_proxy.center));
                let iso = Isometry3::from_parts(
                    Translation3::new(center.x, center.y, center.z),
                    UnitQuaternion::from_quaternion(fps_engine_core::rapier3d::na::Quaternion::new(
                        placement.rotation.w,
                        placement.rotation.x,
                        placement.rotation.y,
                        placement.rotation.z,
                    )),
                );
                let scale = placement.scale.abs();
                let half = Vec3::from_array(box_proxy.half_extents) * scale;
                handles.push(
                    physics
                        .colliders
                        .insert(ColliderBuilder::cuboid(half.x, half.y, half.z).position(iso).build()),
                );
            }
        }
        CollisionProxy::None => {}
    }
    handles
}

fn sys_cleanup_prop_colliders(
    mut removed: RemovedComponents<HasPropColliders>,
    mut registry: ResMut<PropColliderRegistry>,
    mut physics: ResMut<PhysicsWorld>,
) {
    let mut removed_any = false;
    for entity in removed.read() {
        if let Some(handles) = registry.0.remove(&entity) {
            let pw = &mut *physics;
            for handle in handles {
                pw.colliders
                    .remove(handle, &mut pw.island_manager, &mut pw.rigid_bodies, true);
                removed_any = true;
            }
        }
    }
    if removed_any {
        let pw = &mut *physics;
        pw.query_pipeline.update(&pw.rigid_bodies, &pw.colliders);
    }
}

/// Returns the single LOD level index active at `distance`.
fn active_lod_index(levels: &[(Entity, f32)], distance: f32) -> Option<usize> {
    if levels.is_empty() {
        return None;
    }
    for (idx, &(_, max_distance)) in levels.iter().enumerate() {
        if distance <= max_distance {
            return Some(idx);
        }
    }
    Some(levels.len() - 1)
}

/// Enables strictly one LOD level per prop based on camera distance scaled by
/// the runtime [`LodBias`] divisor (`distance / bias`). Re-evaluates when the
/// camera moves, a LOD group changes, or the bias changes.
fn sys_select_lod(
    camera: Query<&GlobalTransform, With<DistanceCullingCamera>>,
    lod_bias: Res<LodBias>,
    changed_groups: Query<
        (&GlobalTransform, &LodGroup),
        Or<(Changed<LodGroup>, Changed<GlobalTransform>)>,
    >,
    groups: Query<(&GlobalTransform, &LodGroup)>,
    mut levels: Query<&mut Visibility, With<LodLevel>>,
    mut last_camera: Local<Option<Vec3>>,
    mut last_bias: Local<Option<f32>>,
) {
    let Ok(camera) = camera.get_single() else {
        return;
    };
    let camera_position = camera.translation();
    let bias = if lod_bias.0.is_finite() && lod_bias.0 > 0.0 {
        lod_bias.0
    } else {
        1.0
    };
    let bias_changed = *last_bias != Some(bias);
    if bias_changed {
        *last_bias = Some(bias);
    }
    // Newly spawned (async `.fpsmesh` props), moved LOD groups, or a bias
    // change also need a pass even while the camera is stationary.
    let camera_moved_now = camera_moved(&mut last_camera, camera_position);
    let groups_changed = !changed_groups.is_empty();
    if !camera_moved_now && !groups_changed && !bias_changed {
        return;
    }

    let mut update_group = |transform: &GlobalTransform, group: &LodGroup| {
        let distance = camera_position.distance(transform.translation()) / bias;
        let active_idx = active_lod_index(&group.levels, distance);
        for (idx, (entity, _)) in group.levels.iter().enumerate() {
            let desired = if Some(idx) == active_idx {
                Visibility::Visible
            } else {
                Visibility::Hidden
            };
            if let Ok(mut visibility) = levels.get_mut(*entity) {
                if *visibility != desired {
                    *visibility = desired;
                }
            }
        }
    };
    if camera_moved_now || bias_changed {
        for (transform, group) in &groups {
            update_group(transform, group);
        }
    } else {
        // Only the changed groups need updating when the camera stayed put.
        for (transform, group) in &changed_groups {
            update_group(transform, group);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fps_asset_pipeline::MeshVertex;

    #[test]
    fn active_lod_selects_strictly_one_level() {
        let e0 = Entity::from_raw(1);
        let e1 = Entity::from_raw(2);
        let e2 = Entity::from_raw(3);
        let levels = vec![(e0, 6.0), (e1, 15.0), (e2, f32::INFINITY)];

        assert_eq!(active_lod_index(&levels, 2.0), Some(0));
        assert_eq!(active_lod_index(&levels, 6.0), Some(0));
        assert_eq!(active_lod_index(&levels, 10.0), Some(1));
        assert_eq!(active_lod_index(&levels, 50.0), Some(2));
    }

    #[test]
    fn submesh_builder_compacts_only_referenced_vertices() {
        let lod = MeshLod {
            level: 0,
            screen_ratio: 1.0,
            vertices: vec![
                MeshVertex::new([0.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
                MeshVertex::new([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
                MeshVertex::new([0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
                MeshVertex::new([5.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
                MeshVertex::new([6.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
                MeshVertex::new([5.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
            ],
            indices: vec![0, 1, 2, 3, 4, 5],
            submeshes: vec![
                Submesh {
                    material: 0,
                    first_index: 0,
                    index_count: 3,
                },
                Submesh {
                    material: 1,
                    first_index: 3,
                    index_count: 3,
                },
            ],
        };
        let mesh1 = build_submesh_mesh(&lod, lod.submeshes[1]);
        assert_eq!(mesh1.count_vertices(), 3);
        let Some(Indices::U32(idx)) = mesh1.indices() else {
            panic!("expected U32 indices");
        };
        assert_eq!(idx, &[0, 1, 2]);
    }

    #[test]
    fn submesh_builder_includes_authored_tangents() {
        let mut v0 = MeshVertex::new([0.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
        v0.tangent = [0.6, 0.0, 0.8, -1.0];
        let v1 = MeshVertex::new([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
        let v2 = MeshVertex::new([0.0, 0.0, 1.0], [0.0, 1.0, 0.0]);
        let lod = MeshLod {
            level: 0,
            screen_ratio: 1.0,
            vertices: vec![v0, v1, v2],
            indices: vec![0, 1, 2],
            submeshes: vec![Submesh {
                material: 0,
                first_index: 0,
                index_count: 3,
            }],
        };
        let mesh = build_submesh_mesh(&lod, lod.submeshes[0]);
        let Some(bevy::render::mesh::VertexAttributeValues::Float32x4(tangents)) =
            mesh.attribute(Mesh::ATTRIBUTE_TANGENT)
        else {
            panic!("expected Float32x4 tangents");
        };
        assert_eq!(tangents.len(), 3);
        assert_eq!(tangents[0], [0.6, 0.0, 0.8, -1.0]);
        assert_eq!(tangents[1], [1.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn texture_paths_resolve_relative_to_asset() {
        let base = AssetPath::from("models/demo_crate.fpsmesh".to_string());
        let resolved = resolve_texture_path(&base, "textures/crate_base.png").unwrap();
        assert_eq!(
            resolved.path().to_string_lossy().replace('\\', "/"),
            "models/textures/crate_base.png"
        );
        let nested = resolve_texture_path(&base, "./textures/orm.ktx2").unwrap();
        assert_eq!(
            nested.path().to_string_lossy().replace('\\', "/"),
            "models/textures/orm.ktx2"
        );
        assert!(resolve_texture_path(&base, "   ").is_err());
        assert!(resolve_texture_path(&base, "../textures/ok.png").is_ok());
    }

    #[test]
    fn material_slots_bind_base_orm_normal_and_emissive() {
        let mut images = Assets::<Image>::default();
        let base = images.add(Image::default());
        let orm = images.add(Image::default());
        let normal = images.add(Image::default());
        let emissive = images.add(Image::default());
        let slots = MaterialTextureSlots {
            base_color: Some(base.clone()),
            orm: Some(orm.clone()),
            normal: Some(normal.clone()),
            emissive: Some(emissive.clone()),
        };
        let mut mesh_material = MeshMaterial::white("test");
        mesh_material.normal_scale = 1.5;
        mesh_material.occlusion_strength = 0.5;
        assert!(material_ignores_pbr_extensions(&mesh_material));
        mesh_material.normal_scale = 1.0;
        mesh_material.occlusion_strength = 1.0;
        assert!(!material_ignores_pbr_extensions(&mesh_material));

        let pbr = material_from_asset_with_textures(&mesh_material, &slots);
        assert_eq!(pbr.base_color_texture.as_ref(), Some(&base));
        // ORM binds to both metallic-roughness and occlusion slots.
        assert_eq!(pbr.metallic_roughness_texture.as_ref(), Some(&orm));
        assert_eq!(pbr.occlusion_texture.as_ref(), Some(&orm));
        assert_eq!(pbr.normal_map_texture.as_ref(), Some(&normal));
        assert_eq!(pbr.emissive_texture.as_ref(), Some(&emissive));

        let factor_only = material_from_asset_with_textures(&mesh_material, &MaterialTextureSlots::EMPTY);
        assert!(factor_only.base_color_texture.is_none());
        assert!(factor_only.metallic_roughness_texture.is_none());
        assert!(factor_only.occlusion_texture.is_none());
        assert!(factor_only.normal_map_texture.is_none());
        assert!(factor_only.emissive_texture.is_none());
    }

    #[test]
    fn baked_vertex_color_tones_and_multiplies() {
        let base = [0.5, 0.25, 1.0, 0.75];
        let color = baked_vertex_color(base, [1.0, 3.0, 0.0]);
        // tone(1)=0.5, tone(3)=0.75, tone(0)=0
        assert!((color[0] - 0.25).abs() < 1e-6);
        assert!((color[1] - 0.1875).abs() < 1e-6);
        assert_eq!(color[2], 0.0);
        assert_eq!(color[3], 0.75);
        // Non-finite / negative irradiance never produces NaNs.
        let safe = baked_vertex_color([1.0, 1.0, 1.0, 1.0], [f32::NAN, -2.0, f32::INFINITY]);
        assert!(safe.iter().all(|c| c.is_finite()));
    }

    #[test]
    fn baked_mesh_variant_uses_irradiance_and_keeps_tangents() {
        let mut v0 = MeshVertex::new([0.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
        v0.color = [1.0, 0.5, 0.25, 1.0];
        v0.tangent = [0.0, 0.0, 1.0, 1.0];
        let lod = MeshLod {
            level: 0,
            screen_ratio: 1.0,
            vertices: vec![
                v0,
                MeshVertex::new([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
                MeshVertex::new([0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
            ],
            indices: vec![0, 1, 2],
            submeshes: vec![Submesh {
                material: 0,
                first_index: 0,
                index_count: 3,
            }],
        };
        let irradiance = vec![[1.0, 3.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let mesh = build_baked_submesh_mesh(&lod, lod.submeshes[0], &irradiance);
        let Some(bevy::render::mesh::VertexAttributeValues::Float32x4(colors)) =
            mesh.attribute(Mesh::ATTRIBUTE_COLOR)
        else {
            panic!("expected Float32x4 colors");
        };
        assert_eq!(colors[0], [0.5, 0.375, 0.0, 1.0]);
        assert!(mesh.attribute(Mesh::ATTRIBUTE_TANGENT).is_some());
    }

    #[test]
    fn prop_texture_cache_evicts_oldest_entries_at_cap() {
        let key = |name: &str| (AssetPath::from(name.to_string()), false);
        let entry = || CachedPropTexture {
            handle: Handle::default(),
            warned_failure: false,
        };
        let mut cache = PropTextureCache::with_limit(2);
        cache.insert(key("a.png"), entry());
        cache.insert(key("b.png"), entry());
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.evictions, 0);
        cache.insert(key("c.png"), entry());
        assert_eq!(cache.len(), 2, "cache stays bounded");
        assert_eq!(cache.evictions, 1, "oldest entry is evicted");
        assert!(!cache.entries.contains_key(&key("a.png")));
        assert!(cache.entries.contains_key(&key("b.png")));
        assert!(cache.entries.contains_key(&key("c.png")));
        // Re-inserting an existing key updates in place without extra eviction.
        cache.insert(key("b.png"), entry());
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.evictions, 1);
        assert_eq!(cache.insertion_order.len(), 2);
    }
}
