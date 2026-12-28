//! Declarative render characteristics for every visible entity.
//!
//! Scene code declares *what an object is* (`RenderClass`) instead of
//! hand-assembling render components. The class is the single place that
//! decides:
//!
//! * which render layer the object is submitted to,
//! * whether it casts/receives shadows,
//! * how far away it is allowed to draw,
//! * whether fog applies,
//! * whether its material is lit, unlit, single- or double-sided.
//!
//! That keeps the growing asset set manageable: a new glTF or `.fpsmesh`
//! prop gets one class assignment, not a bespoke collection of markers. The
//! class is also stored on the entity, so future editor/inspector tooling can
//! read and reassign it at runtime without guessing from components.

use bevy::ecs::system::EntityCommands;
use bevy::pbr::{NotShadowCaster, NotShadowReceiver};
use bevy::prelude::*;
use bevy::render::render_resource::Face;
use bevy::render::view::RenderLayers;

use crate::map_loader::{CullDistance, WorldCull};
use crate::optimization::render_tuning;
use crate::render_quality::VIEWMODEL_LAYER;

/// Semantic class of a rendered object. One class per *rendering contract*,
/// not per mesh: many meshes/materials can share a class.
#[derive(Component, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RenderClass {
    /// Terrain heightfield chunks. Receive-only shadows: the heightfield has
    /// no overhangs, so self-shadow passes cost triangles without adding
    /// silhouettes.
    Terrain,
    /// Opaque architecture: cabin, foundations, fences, baked map details.
    Structure,
    /// Trees, bushes and other vegetation. Split out so foliage can move to
    /// alpha-tested, double-sided materials without touching the level.
    Foliage,
    /// Simplified distant-tree LOD. Keeps receiving shadows but stops casting
    /// them once the tree is far enough that its shadow is sub-pixel.
    FoliageFar,
    /// Cooked `.fpsmesh` props with LODs and collision.
    Prop,
    /// Unlit emissive details: windows, lanterns, fireplace glow.
    Emissive,
    /// First-person weapon/viewmodel on the overlay layer.
    Viewmodel,
    /// Background sky dome.
    Sky,
    /// Dynamic gameplay proxy (player capsule, test objects).
    Character,
}

/// How the surface writes into the color target. Kept explicit so adding a
/// transparent/cutout asset later is a class change rather than a shader hack.
#[allow(dead_code)] // AlphaCutout/Transparent are intentional future classes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SurfaceBlend {
    Opaque,
    AlphaCutout,
    Transparent,
}

/// Which shadow passes an object participates in.
#[allow(dead_code)] // `ReceiveOnly` is used by future decals/ground overlays.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShadowRole {
    CastAndReceive,
    ReceiveOnly,
    None,
}

/// Fully resolved rendering contract for a [`RenderClass`]. Values are plain
/// data so they can be inspected, logged, or shown by an editor inspector.
#[derive(Debug, Clone, Copy)]
pub struct RenderProfile {
    pub layer: u8,
    pub blend: SurfaceBlend,
    pub shadows: ShadowRole,
    pub cull_distance: Option<f32>,
    pub fog: bool,
    pub unlit: bool,
    pub double_sided: bool,
}

impl RenderClass {
    pub fn profile(self) -> RenderProfile {
        let world_cull = render_tuning().world_cull_distance;
        match self {
            RenderClass::Terrain => RenderProfile {
                layer: 0,
                blend: SurfaceBlend::Opaque,
                shadows: ShadowRole::ReceiveOnly,
                cull_distance: Some(world_cull),
                fog: true,
                unlit: false,
                double_sided: false,
            },
            RenderClass::Structure | RenderClass::Prop | RenderClass::Character => {
                RenderProfile {
                    layer: 0,
                    blend: SurfaceBlend::Opaque,
                    shadows: ShadowRole::CastAndReceive,
                    cull_distance: Some(world_cull),
                    fog: true,
                    unlit: false,
                    double_sided: false,
                }
            }
            RenderClass::Foliage => RenderProfile {
                layer: 0,
                blend: SurfaceBlend::Opaque,
                shadows: ShadowRole::CastAndReceive,
                cull_distance: Some(world_cull),
                fog: true,
                unlit: false,
                double_sided: false,
            },
            RenderClass::FoliageFar => RenderProfile {
                layer: 0,
                blend: SurfaceBlend::Opaque,
                shadows: ShadowRole::ReceiveOnly,
                cull_distance: Some(world_cull),
                fog: true,
                unlit: false,
                double_sided: false,
            },
            RenderClass::Emissive => RenderProfile {
                layer: 0,
                blend: SurfaceBlend::Opaque,
                shadows: ShadowRole::None,
                cull_distance: Some(world_cull),
                fog: true,
                unlit: true,
                double_sided: false,
            },
            RenderClass::Viewmodel => RenderProfile {
                layer: VIEWMODEL_LAYER,
                blend: SurfaceBlend::Opaque,
                shadows: ShadowRole::None,
                cull_distance: None,
                fog: false,
                unlit: false,
                double_sided: false,
            },
            RenderClass::Sky => RenderProfile {
                layer: 0,
                blend: SurfaceBlend::Opaque,
                shadows: ShadowRole::None,
                cull_distance: None,
                fog: false,
                unlit: true,
                double_sided: true,
            },
        }
    }

    /// Applies material-level characteristics on top of a caller-provided
    /// material. Callers keep ownership of albedo, textures, metallic and
    /// roughness; the class owns the rendering contract.
    pub fn material(self, base: StandardMaterial) -> StandardMaterial {
        let profile = self.profile();
        StandardMaterial {
            unlit: profile.unlit,
            fog_enabled: profile.fog,
            cull_mode: if profile.double_sided {
                None
            } else {
                Some(Face::Back)
            },
            alpha_mode: match profile.blend {
                SurfaceBlend::Opaque => AlphaMode::Opaque,
                SurfaceBlend::AlphaCutout => AlphaMode::Mask(0.5),
                SurfaceBlend::Transparent => AlphaMode::Blend,
            },
            ..base
        }
    }

    /// Inserts layer + shadow components, but not distance culling. Use this
    /// for child meshes under a root that already owns the cull distance.
    pub fn apply_visual(self, entity: &mut EntityCommands) {
        let profile = self.profile();
        entity.insert((self, RenderLayers::layer(profile.layer)));

        match profile.shadows {
            ShadowRole::CastAndReceive => {}
            ShadowRole::ReceiveOnly => {
                entity.insert(NotShadowCaster);
            }
            ShadowRole::None => {
                entity.insert((NotShadowCaster, NotShadowReceiver));
            }
        }
    }

    /// Inserts the components that implement the class on an entity that
    /// already has a mesh/visibility bundle. Also stores the class itself for
    /// later inspection.
    pub fn apply(self, entity: &mut EntityCommands) {
        self.apply_visual(entity);
        if let Some(distance) = self.profile().cull_distance {
            entity.insert((CullDistance(distance), WorldCull));
        }
    }
}
