//! Deterministic procedural PBR texture and `.fpsmesh` v3 asset-pack builder
//! for the Pine Hollow outpost range (requires `--features import-gltf`).
//!
//! Emits crisp, seamless PBR material sets (sRGB albedo, tangent-space normal,
//! packed linear ORM = AO/Roughness/Metallic) as mipmapped KTX2 (or PNG when
//! requested), cooks 5 reusable v3 props with LOD chains, sockets, collision
//! proxies and BVH-baked lighting, and writes tileable terrain/structure detail
//! maps into `<assets_dir>/textures/`.

use crate::bake::{bake_lighting, BakeOptions};
use crate::format::{
    AlphaMode, Bounds, CollisionBox, CollisionProxy, FORMAT_VERSION, FpsMesh, MeshLod,
    MeshMaterial, MeshSocket, MeshVertex, Result, SourceInfo, Submesh, hash_cook_options,
};
use crate::gltf_import::write_rgba_texture;
use crate::ktx2_writer::MipFilter;
use crate::optimize::{
    collision_from_mesh, compute_bounds, generate_lod_chain, generate_tangents, weld,
};
use glam::{Vec2, Vec3};
use image::{Rgba, RgbaImage};
use std::path::{Path, PathBuf};

pub struct AssetPackReport {
    pub models: Vec<(String, PathBuf)>,
    pub environment_textures: Vec<PathBuf>,
}

// =============================================================================
// Deterministic seamless noise helpers
// =============================================================================

#[inline]
fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

#[inline]
fn tile_hash(x: i32, y: i32, period_x: i32, period_y: i32, seed: u32) -> f32 {
    let wx = x.rem_euclid(period_x.max(1)) as u32;
    let wy = y.rem_euclid(period_y.max(1)) as u32;
    let h = hash_u32(wx.wrapping_mul(0x8da6_b343) ^ wy.wrapping_mul(0xd816_3841) ^ seed);
    (h & 0x00ff_ffff) as f32 / 16_777_215.0
}

#[inline]
fn smooth01(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn tile_noise(u: f32, v: f32, period_x: i32, period_y: i32, seed: u32) -> f32 {
    let x = u * period_x as f32;
    let y = v * period_y as f32;
    let x0 = x.floor() as i32;
    let y0 = y.floor() as i32;
    let tx = smooth01(x - x0 as f32);
    let ty = smooth01(y - y0 as f32);
    let a = tile_hash(x0, y0, period_x, period_y, seed);
    let b = tile_hash(x0 + 1, y0, period_x, period_y, seed);
    let c = tile_hash(x0, y0 + 1, period_x, period_y, seed);
    let d = tile_hash(x0 + 1, y0 + 1, period_x, period_y, seed);
    let ab = a + (b - a) * tx;
    let cd = c + (d - c) * tx;
    ab + (cd - ab) * ty
}

fn tile_fbm(u: f32, v: f32, base_px: i32, base_py: i32, octaves: u32, seed: u32) -> f32 {
    let mut sum = 0.0f32;
    let mut amp = 0.5f32;
    let mut norm = 0.0f32;
    let mut px = base_px;
    let mut py = base_py;
    for oct in 0..octaves {
        sum += amp * tile_noise(u, v, px, py, seed.wrapping_add(oct.wrapping_mul(97)));
        norm += amp;
        amp *= 0.5;
        px = (px * 2).max(1);
        py = (py * 2).max(1);
    }
    sum / norm.max(1e-5)
}

#[inline]
fn clamp_u8(x: f32) -> u8 {
    (x.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn lerp_rgb(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t)]
}

/// Converts a tileable scalar heightfield `[0..1]` into a tangent-space normal
/// map (OpenGL +Y up, matching Bevy/glTF conventions).
fn height_to_normal(height: &[f32], width: u32, height_px: u32, strength: f32) -> RgbaImage {
    let mut img = RgbaImage::new(width, height_px);
    let w = width as i32;
    let h = height_px as i32;
    let at = |x: i32, y: i32| -> f32 {
        let wx = x.rem_euclid(w) as usize;
        let wy = y.rem_euclid(h) as usize;
        height[wy * width as usize + wx]
    };
    for y in 0..h {
        for x in 0..w {
            let dx = (at(x + 1, y) - at(x - 1, y)) * strength;
            let dy = (at(x, y + 1) - at(x, y - 1)) * strength;
            let n = Vec3::new(-dx, dy, 1.0).normalize();
            img.put_pixel(
                x as u32,
                y as u32,
                Rgba([
                    clamp_u8(n.x * 0.5 + 0.5),
                    clamp_u8(n.y * 0.5 + 0.5),
                    clamp_u8(n.z * 0.5 + 0.5),
                    255,
                ]),
            );
        }
    }
    img
}

// =============================================================================
// Procedural PBR texture sets
// =============================================================================

struct TextureSet {
    albedo: RgbaImage,
    normal: RgbaImage,
    orm: RgbaImage,
}

fn make_wood_planks(size: u32, base_a: [f32; 3], base_b: [f32; 3], seed: u32) -> TextureSet {
    let mut albedo = RgbaImage::new(size, size);
    let mut orm = RgbaImage::new(size, size);
    let mut h = vec![0.0f32; (size * size) as usize];
    let planks = 6.0f32;

    for y in 0..size {
        let v = y as f32 / size as f32;
        let plank_f = v * planks;
        let plank_idx = plank_f.floor() as i32;
        let plank_v = plank_f.fract();
        let seam_v = (plank_v.min(1.0 - plank_v) * 14.0).clamp(0.0, 1.0);
        let plank_shift = tile_hash(plank_idx, 0, 16, 16, seed);
        let plank_tone = 0.88 + 0.24 * tile_hash(plank_idx, 3, 16, 16, seed ^ 0x55aa);

        for x in 0..size {
            let u = x as f32 / size as f32;
            let grain_u = u + plank_shift;
            let fine = tile_fbm(grain_u, v * 2.0, 4, 24, 4, seed.wrapping_add(plank_idx as u32 * 13));
            let rings = ((v * 52.0 + fine * 5.2 + plank_shift * 9.0).sin() * 0.5 + 0.5).powf(1.6);
            let micro = tile_fbm(grain_u, v, 32, 32, 2, seed ^ 0x99);
            let end_edge = ((u * 2.0).fract().min(1.0 - (u * 2.0).fract()) * 32.0).clamp(0.0, 1.0);
            let groove = seam_v.min(end_edge.max(0.85));

            let mut rgb = lerp_rgb(base_a, base_b, (rings * 0.65 + fine * 0.35).clamp(0.0, 1.0));
            for c in &mut rgb {
                *c = (*c * plank_tone * lerp(0.55, 1.0, groove) + (micro - 0.5) * 0.04).clamp(0.0, 1.0);
            }
            albedo.put_pixel(x, y, Rgba([clamp_u8(rgb[0]), clamp_u8(rgb[1]), clamp_u8(rgb[2]), 255]));

            let height = groove * 0.55 + rings * 0.18 + micro * 0.12 + fine * 0.15;
            h[(y * size + x) as usize] = height;

            let ao = lerp(0.45, 1.0, groove) * lerp(0.88, 1.0, fine);
            let rough = (0.64 + (1.0 - rings) * 0.18 + (1.0 - groove) * 0.14 + (micro - 0.5) * 0.08).clamp(0.45, 0.96);
            orm.put_pixel(x, y, Rgba([clamp_u8(ao), clamp_u8(rough), 0, 255]));
        }
    }
    TextureSet {
        albedo,
        normal: height_to_normal(&h, size, size, 3.2),
        orm,
    }
}

fn make_brushed_metal(size: u32, base: [f32; 3], metallic: f32, seed: u32) -> TextureSet {
    let mut albedo = RgbaImage::new(size, size);
    let mut orm = RgbaImage::new(size, size);
    let mut h = vec![0.0f32; (size * size) as usize];

    for y in 0..size {
        let v = y as f32 / size as f32;
        for x in 0..size {
            let u = x as f32 / size as f32;
            let brush = tile_fbm(u, v, 3, 48, 3, seed);
            let smudge = tile_fbm(u, v, 6, 6, 3, seed ^ 0x3377);
            let edge_wear = ((u.min(1.0 - u).min(v.min(1.0 - v))) * 10.0).clamp(0.0, 1.0);
            let wear = (1.0 - edge_wear) * smudge;

            // Subtle rivet row along border.
            let rx = ((u * 8.0).fract() - 0.5).abs();
            let ry = if v < 0.15 { (v - 0.075).abs() } else if v > 0.85 { (v - 0.925).abs() } else { 1.0 };
            let r_dist = (rx * rx * 0.04 + ry * ry).sqrt();
            let rivet = (1.0 - smooth01(r_dist / 0.032)).max(0.0);

            let rgb = lerp_rgb(base, [0.62, 0.64, 0.67], (wear * 0.45 + rivet * 0.25).clamp(0.0, 1.0));
            let shade = 0.90 + brush * 0.18;
            albedo.put_pixel(
                x,
                y,
                Rgba([clamp_u8(rgb[0] * shade), clamp_u8(rgb[1] * shade), clamp_u8(rgb[2] * shade), 255]),
            );
            h[(y * size + x) as usize] = brush * 0.2 + rivet * 0.65;
            let ao = lerp(0.82, 1.0, smudge) * lerp(1.0, 0.72, (rivet > 0.05 && rivet < 0.35) as u8 as f32);
            let rough = (0.28 + (1.0 - brush) * 0.14 + smudge * 0.10 - wear * 0.08).clamp(0.18, 0.62);
            orm.put_pixel(x, y, Rgba([clamp_u8(ao), clamp_u8(rough), clamp_u8(metallic), 255]));
        }
    }
    TextureSet {
        albedo,
        normal: height_to_normal(&h, size, size, 2.8),
        orm,
    }
}

fn make_concrete(size: u32, hazard_band: bool, seed: u32) -> TextureSet {
    let mut albedo = RgbaImage::new(size, size);
    let mut orm = RgbaImage::new(size, size);
    let mut h = vec![0.0f32; (size * size) as usize];

    for y in 0..size {
        let v = y as f32 / size as f32;
        for x in 0..size {
            let u = x as f32 / size as f32;
            let macro_n = tile_fbm(u, v, 4, 4, 4, seed);
            let grit = tile_fbm(u, v, 24, 24, 3, seed ^ 0x4121);
            let pit = (tile_noise(u, v, 40, 40, seed ^ 0x8831) < 0.08) as u8 as f32;
            let seam = (((v * 2.0).fract()).min(1.0 - (v * 2.0).fract()) * 40.0).clamp(0.0, 1.0);
            let dirt = smooth01((v - 0.65) / 0.35) * macro_n * 0.45;

            let mut rgb = lerp_rgb([0.46, 0.46, 0.44], [0.62, 0.61, 0.58], macro_n * 0.7 + grit * 0.3);
            rgb = lerp_rgb(rgb, [0.28, 0.25, 0.21], dirt);
            rgb = rgb.map(|c| c * lerp(0.75, 1.0, seam) * lerp(1.0, 0.78, pit));

            if hazard_band && (0.06..0.16).contains(&v) {
                let stripe = ((u * 8.0 + v * 2.0).fract() < 0.5) as u8 as f32;
                let paint = lerp_rgb([0.10, 0.10, 0.11], [0.85, 0.64, 0.14], stripe);
                // Chip away small patches of paint to show concrete underneath.
                let paint_mask = smooth01((grit - 0.22) * 4.0) * 0.92;
                rgb = lerp_rgb(rgb, paint, paint_mask);
            }

            albedo.put_pixel(x, y, Rgba([clamp_u8(rgb[0]), clamp_u8(rgb[1]), clamp_u8(rgb[2]), 255]));
            h[(y * size + x) as usize] = macro_n * 0.35 + grit * 0.45 - pit * 0.35 + seam * 0.2;
            let ao = lerp(0.60, 1.0, seam) * lerp(1.0, 0.68, pit) * lerp(0.86, 1.0, macro_n);
            let rough = (0.78 + grit * 0.14 + dirt * 0.08).clamp(0.65, 0.98);
            orm.put_pixel(x, y, Rgba([clamp_u8(ao), clamp_u8(rough), 0, 255]));
        }
    }
    TextureSet {
        albedo,
        normal: height_to_normal(&h, size, size, 3.6),
        orm,
    }
}

fn make_burlap_sandbag(size: u32, seed: u32) -> TextureSet {
    let mut albedo = RgbaImage::new(size, size);
    let mut orm = RgbaImage::new(size, size);
    let mut h = vec![0.0f32; (size * size) as usize];

    for y in 0..size {
        let v = y as f32 / size as f32;
        for x in 0..size {
            let u = x as f32 / size as f32;
            let warp = ((u * 48.0 * std::f32::consts::TAU).sin() * 0.5 + 0.5).powf(0.8);
            let weft = ((v * 48.0 * std::f32::consts::TAU).sin() * 0.5 + 0.5).powf(0.8);
            let weave = warp * 0.5 + weft * 0.5;
            let dirt = tile_fbm(u, v, 5, 5, 3, seed);
            let crease = ((u * 3.0 + dirt * 0.3).sin().abs()).powf(0.45);
            let seam = (((v * 2.0).fract()).min(1.0 - (v * 2.0).fract()) * 20.0).clamp(0.0, 1.0);

            let mut rgb = lerp_rgb([0.46, 0.39, 0.27], [0.64, 0.55, 0.39], weave * 0.45 + dirt * 0.55);
            rgb = rgb.map(|c| c * lerp(0.76, 1.0, crease) * lerp(0.62, 1.0, seam));
            albedo.put_pixel(x, y, Rgba([clamp_u8(rgb[0]), clamp_u8(rgb[1]), clamp_u8(rgb[2]), 255]));
            h[(y * size + x) as usize] = weave * 0.45 + dirt * 0.25 + crease * 0.20 + seam * 0.10;
            let ao = lerp(0.58, 1.0, seam) * lerp(0.78, 1.0, weave);
            let rough = (0.86 + (1.0 - weave) * 0.10 + dirt * 0.04).clamp(0.80, 0.99);
            orm.put_pixel(x, y, Rgba([clamp_u8(ao), clamp_u8(rough), 0, 255]));
        }
    }
    TextureSet {
        albedo,
        normal: height_to_normal(&h, size, size, 4.0),
        orm,
    }
}

fn make_barrel_paint(size: u32, seed: u32) -> TextureSet {
    let mut albedo = RgbaImage::new(size, size);
    let mut orm = RgbaImage::new(size, size);
    let mut h = vec![0.0f32; (size * size) as usize];

    for y in 0..size {
        let v = y as f32 / size as f32;
        let rib = (((v - 0.34).abs() < 0.03) || ((v - 0.66).abs() < 0.03)) as u8 as f32;
        for x in 0..size {
            let u = x as f32 / size as f32;
            let grime = tile_fbm(u, v, 8, 8, 4, seed);
            let chip = smooth01((tile_fbm(u, v, 16, 16, 3, seed ^ 0xbeef) - 0.68) * 9.0);
            let mut rgb = lerp_rgb([0.52, 0.18, 0.14], [0.64, 0.23, 0.17], grime);
            if (0.44..0.56).contains(&v) {
                rgb = lerp_rgb(rgb, [0.88, 0.84, 0.72], 0.90);
            }
            rgb = lerp_rgb(rgb, [0.46, 0.48, 0.50], chip * 0.75);
            rgb = rgb.map(|c| c * lerp(0.84, 1.0, 1.0 - rib * 0.22));
            albedo.put_pixel(x, y, Rgba([clamp_u8(rgb[0]), clamp_u8(rgb[1]), clamp_u8(rgb[2]), 255]));
            h[(y * size + x) as usize] = rib * 0.6 + grime * 0.2 - chip * 0.25;
            let ao = lerp(1.0, 0.70, rib * 0.5) * lerp(0.86, 1.0, grime);
            let rough = lerp(0.42 + grime * 0.22, 0.26, chip).clamp(0.22, 0.85);
            let metal = lerp(0.32, 0.90, chip);
            orm.put_pixel(x, y, Rgba([clamp_u8(ao), clamp_u8(rough), clamp_u8(metal), 255]));
        }
    }
    TextureSet {
        albedo,
        normal: height_to_normal(&h, size, size, 3.0),
        orm,
    }
}

fn make_target_face(size: u32, is_head: bool) -> TextureSet {
    let mut albedo = RgbaImage::new(size, size);
    let mut orm = RgbaImage::new(size, size);
    let mut h = vec![0.0f32; (size * size) as usize];

    for y in 0..size {
        let v = y as f32 / size as f32;
        for x in 0..size {
            let u = x as f32 / size as f32;
            let grain = tile_fbm(u, v, 16, 16, 3, if is_head { 701 } else { 503 });
            let d = Vec2::new(u - 0.5, v - 0.5).length();
            let edge = u.min(1.0 - u).min(v.min(1.0 - v));

            let mut rgb = if is_head {
                if d < 0.17 {
                    [0.92, 0.22, 0.14]
                } else if d < 0.30 {
                    [0.95, 0.93, 0.86]
                } else {
                    [0.92, 0.62, 0.16]
                }
            } else if d < 0.11 {
                [0.88, 0.18, 0.14]
            } else if d < 0.22 {
                [0.92, 0.90, 0.84]
            } else if d < 0.34 {
                [0.18, 0.20, 0.22]
            } else if edge < 0.055 {
                [0.16, 0.15, 0.14]
            } else {
                [0.74, 0.64, 0.48]
            };
            rgb = rgb.map(|c| (c * (0.92 + grain * 0.14)).clamp(0.0, 1.0));
            albedo.put_pixel(x, y, Rgba([clamp_u8(rgb[0]), clamp_u8(rgb[1]), clamp_u8(rgb[2]), 255]));
            h[(y * size + x) as usize] = grain * 0.25 + ((d < 0.34) as u8 as f32) * 0.08;
            let rough = (0.68 + grain * 0.20).clamp(0.55, 0.95);
            orm.put_pixel(x, y, Rgba([255, clamp_u8(rough), 0, 255]));
        }
    }
    TextureSet {
        albedo,
        normal: height_to_normal(&h, size, size, 1.6),
        orm,
    }
}

fn make_terrain_detail(size: u32) -> (RgbaImage, RgbaImage, RgbaImage) {
    let mut albedo = RgbaImage::new(size, size);
    let mut orm = RgbaImage::new(size, size);
    let mut h = vec![0.0f32; (size * size) as usize];
    for y in 0..size {
        let v = y as f32 / size as f32;
        for x in 0..size {
            let u = x as f32 / size as f32;
            let macro_n = tile_fbm(u, v, 6, 6, 3, 19);
            let clumps = tile_fbm(u, v, 14, 14, 3, 43);
            let blades = tile_fbm(u, v, 44, 44, 3, 73);
            let fine = tile_noise(u, v, 96, 96, 107);
            let pebble_field = tile_noise(u, v, 24, 24, 131);
            let pebble = smooth01((pebble_field - 0.78) * 5.0);
            let blade_tuft = ((u * 28.0 + macro_n * 3.0).sin() * 0.5 + 0.5)
                * ((v * 28.0 + clumps * 3.0).cos() * 0.5 + 0.5);
            let height = (macro_n * 0.25 + clumps * 0.24 + blades * 0.28 + fine * 0.09
                + blade_tuft * 0.09 + pebble * 0.22)
                .clamp(0.0, 1.0);
            h[(y * size + x) as usize] = height;

            // Near-neutral albedo multiplier so per-vertex grass/dirt/rock keeps
            // true biome colors while crisp turf grain & pebbles pop up close.
            let tint = lerp(0.76, 1.06, height).clamp(0.72, 1.0);
            let warm = (clumps - 0.5) * 0.07;
            let r = (tint + warm + pebble * 0.05).clamp(0.68, 1.0);
            let g = (tint + (blades - 0.5) * 0.04).clamp(0.68, 1.0);
            let b = (tint - warm * 0.6 + pebble * 0.05).clamp(0.64, 1.0);
            albedo.put_pixel(x, y, Rgba([clamp_u8(r), clamp_u8(g), clamp_u8(b), 255]));

            let ao = lerp(0.66, 1.0, height);
            let rough = (0.80 + (1.0 - macro_n) * 0.14 - pebble * 0.12).clamp(0.68, 0.99);
            orm.put_pixel(x, y, Rgba([clamp_u8(ao), clamp_u8(rough), 0, 255]));
        }
    }
    (albedo, height_to_normal(&h, size, size, 4.4), orm)
}

fn make_timber_detail(size: u32) -> (RgbaImage, RgbaImage, RgbaImage) {
    let set = make_wood_planks(size, [0.96, 0.95, 0.93], [0.76, 0.75, 0.72], 404);
    (set.albedo, set.normal, set.orm)
}

fn make_foliage_detail(size: u32) -> (RgbaImage, RgbaImage) {
    let mut orm = RgbaImage::new(size, size);
    let mut h = vec![0.0f32; (size * size) as usize];
    for y in 0..size {
        let v = y as f32 / size as f32;
        for x in 0..size {
            let u = x as f32 / size as f32;
            let cluster = tile_fbm(u, v, 10, 10, 3, 251);
            let needle = tile_fbm(u, v, 36, 36, 2, 313);
            let height = (cluster * 0.55 + needle * 0.45).clamp(0.0, 1.0);
            h[(y * size + x) as usize] = height;
            let ao = lerp(0.68, 1.0, height);
            let rough = (0.78 + (1.0 - needle) * 0.18).clamp(0.72, 0.97);
            orm.put_pixel(x, y, Rgba([clamp_u8(ao), clamp_u8(rough), 0, 255]));
        }
    }
    (height_to_normal(&h, size, size, 3.4), orm)
}

// =============================================================================
// Geometry batch helpers
// =============================================================================

#[derive(Default)]
struct PartBatch {
    vertices: Vec<MeshVertex>,
    indices: Vec<u32>,
}

impl PartBatch {
    fn push_box(&mut self, center: [f32; 3], half: [f32; 3], tint: f32) {
        const FACES: [([f32; 3], [[f32; 3]; 4], [[f32; 2]; 4]); 6] = [
            ([1.0, 0.0, 0.0], [[1.0, -1.0, -1.0], [1.0, 1.0, -1.0], [1.0, 1.0, 1.0], [1.0, -1.0, 1.0]], [[0.0, 1.0], [0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]),
            ([-1.0, 0.0, 0.0], [[-1.0, -1.0, -1.0], [-1.0, -1.0, 1.0], [-1.0, 1.0, 1.0], [-1.0, 1.0, -1.0]], [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]]),
            ([0.0, 1.0, 0.0], [[-1.0, 1.0, -1.0], [-1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, -1.0]], [[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]]),
            ([0.0, -1.0, 0.0], [[-1.0, -1.0, -1.0], [1.0, -1.0, -1.0], [1.0, -1.0, 1.0], [-1.0, -1.0, 1.0]], [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
            ([0.0, 0.0, 1.0], [[-1.0, -1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, 1.0], [-1.0, 1.0, 1.0]], [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]]),
            ([0.0, 0.0, -1.0], [[-1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [1.0, 1.0, -1.0], [1.0, -1.0, -1.0]], [[1.0, 1.0], [1.0, 0.0], [0.0, 0.0], [0.0, 1.0]]),
        ];
        for (normal, corners, uvs) in FACES {
            let base = self.vertices.len() as u32;
            for (corner, uv) in corners.into_iter().zip(uvs) {
                let p = [
                    center[0] + corner[0] * half[0],
                    center[1] + corner[1] * half[1],
                    center[2] + corner[2] * half[2],
                ];
                self.vertices.push(MeshVertex {
                    position: p,
                    normal,
                    tangent: [1.0, 0.0, 0.0, 1.0],
                    uv,
                    color: [tint, tint, tint, 1.0],
                });
            }
            self.indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    }

    fn push_tapered_prism(&mut self, center_x: f32, y0: f32, y1: f32, hx: f32, hz0: f32, hz1: f32, tint: f32) {
        let corners = [
            // Front (+Z)
            ([center_x - hx, y0, hz0], [0.0, 0.0]),
            ([center_x + hx, y0, hz0], [1.0, 0.0]),
            ([center_x + hx, y1, hz1], [1.0, 1.0]),
            ([center_x - hx, y1, hz1], [0.0, 1.0]),
        ];
        let push_quad = |batch: &mut PartBatch, a: [f32; 3], b: [f32; 3], c: [f32; 3], d: [f32; 3], uvs: [[f32; 2]; 4]| {
            let n = (Vec3::from_array(b) - Vec3::from_array(a))
                .cross(Vec3::from_array(c) - Vec3::from_array(a))
                .normalize_or_zero()
                .to_array();
            let base = batch.vertices.len() as u32;
            for (pos, uv) in [a, b, c, d].into_iter().zip(uvs) {
                batch.vertices.push(MeshVertex {
                    position: pos,
                    normal: n,
                    tangent: [1.0, 0.0, 0.0, 1.0],
                    uv,
                    color: [tint, tint, tint, 1.0],
                });
            }
            batch.indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        };
        let (a, b, c, d) = (corners[0].0, corners[1].0, corners[2].0, corners[3].0);
        let na = [center_x - hx, y0, -hz0];
        let nb = [center_x + hx, y0, -hz0];
        let nc = [center_x + hx, y1, -hz1];
        let nd = [center_x - hx, y1, -hz1];
        let uvs = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
        push_quad(self, a, b, c, d, uvs); // +Z
        push_quad(self, nb, na, nd, nc, uvs); // -Z
        push_quad(self, d, c, nc, nd, [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]); // +Y
        push_quad(self, na, nb, b, a, [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]); // -Y
        push_quad(self, b, nb, nc, c, uvs); // +X
        push_quad(self, na, a, d, nd, uvs); // -X
    }

    fn push_cylinder(&mut self, center: [f32; 3], radius: f32, half_h: f32, segs: u32, tint: f32) {
        let segs = segs.max(6);
        let step = std::f32::consts::TAU / segs as f32;
        let side_base = self.vertices.len() as u32;
        for i in 0..=segs {
            let a = step * i as f32;
            let (s, c) = a.sin_cos();
            let u = i as f32 / segs as f32;
            let n = [s, 0.0, c];
            self.vertices.push(MeshVertex {
                position: [center[0] + s * radius, center[1] - half_h, center[2] + c * radius],
                normal: n,
                tangent: [1.0, 0.0, 0.0, 1.0],
                uv: [u, 1.0],
                color: [tint, tint, tint, 1.0],
            });
            self.vertices.push(MeshVertex {
                position: [center[0] + s * radius, center[1] + half_h, center[2] + c * radius],
                normal: n,
                tangent: [1.0, 0.0, 0.0, 1.0],
                uv: [u, 0.0],
                color: [tint, tint, tint, 1.0],
            });
        }
        for i in 0..segs {
            let b0 = side_base + i * 2;
            self.indices.extend_from_slice(&[b0, b0 + 2, b0 + 3, b0, b0 + 3, b0 + 1]);
        }
        // Top cap
        let tc = self.vertices.len() as u32;
        self.vertices.push(MeshVertex {
            position: [center[0], center[1] + half_h, center[2]],
            normal: [0.0, 1.0, 0.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv: [0.5, 0.5],
            color: [tint, tint, tint, 1.0],
        });
        for i in 0..=segs {
            let a = step * i as f32;
            let (s, c) = a.sin_cos();
            self.vertices.push(MeshVertex {
                position: [center[0] + s * radius, center[1] + half_h, center[2] + c * radius],
                normal: [0.0, 1.0, 0.0],
                tangent: [1.0, 0.0, 0.0, 1.0],
                uv: [s * 0.45 + 0.5, c * 0.45 + 0.5],
                color: [tint, tint, tint, 1.0],
            });
        }
        for i in 0..segs {
            self.indices.extend_from_slice(&[tc, tc + 1 + i, tc + 2 + i]);
        }
        // Bottom cap
        let bc = self.vertices.len() as u32;
        self.vertices.push(MeshVertex {
            position: [center[0], center[1] - half_h, center[2]],
            normal: [0.0, -1.0, 0.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv: [0.5, 0.5],
            color: [tint, tint, tint, 1.0],
        });
        for i in 0..=segs {
            let a = step * i as f32;
            let (s, c) = a.sin_cos();
            self.vertices.push(MeshVertex {
                position: [center[0] + s * radius, center[1] - half_h, center[2] + c * radius],
                normal: [0.0, -1.0, 0.0],
                tangent: [1.0, 0.0, 0.0, 1.0],
                uv: [s * 0.45 + 0.5, c * 0.45 + 0.5],
                color: [tint, tint, tint, 1.0],
            });
        }
        for i in 0..segs {
            self.indices.extend_from_slice(&[bc, bc + 2 + i, bc + 1 + i]);
        }
    }
}

fn write_texture_set(
    models_dir: &Path,
    stem: &str,
    set: &TextureSet,
    ktx2: bool,
    warnings: &mut Vec<String>,
) -> (Option<String>, Option<String>, Option<String>) {
    let albedo = write_rgba_texture(
        &set.albedo,
        models_dir,
        &format!("{stem}_albedo"),
        MipFilter::ColorSrgb,
        ktx2,
        warnings,
    );
    let normal = write_rgba_texture(
        &set.normal,
        models_dir,
        &format!("{stem}_normal"),
        MipFilter::NormalMap,
        ktx2,
        warnings,
    );
    let orm = write_rgba_texture(
        &set.orm,
        models_dir,
        &format!("{stem}_orm"),
        MipFilter::LinearData,
        ktx2,
        warnings,
    );
    (albedo, orm, normal)
}

fn textured_material(
    name: &str,
    textures: (Option<String>, Option<String>, Option<String>),
    metallic: f32,
    roughness: f32,
) -> MeshMaterial {
    MeshMaterial {
        name: name.to_string(),
        base_color: [1.0, 1.0, 1.0, 1.0],
        metallic,
        roughness,
        normal_scale: 1.0,
        occlusion_strength: 1.0,
        emissive: [0.0; 3],
        alpha: AlphaMode::Opaque,
        double_sided: false,
        base_color_texture: textures.0,
        orm_texture: textures.1,
        normal_texture: textures.2,
        emissive_texture: None,
    }
}

fn assemble_and_save(
    models_dir: &Path,
    name: &str,
    parts: Vec<(PartBatch, MeshMaterial)>,
    collision: Option<CollisionProxy>,
    sockets: Vec<MeshSocket>,
    min_lods: usize,
    bake_samples: u32,
) -> Result<PathBuf> {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut submeshes = Vec::new();
    let mut materials = Vec::new();

    for (mat_idx, (batch, material)) in parts.into_iter().enumerate() {
        let (mut v, idx) = weld(&batch.vertices, &batch.indices, 1e-5);
        generate_tangents(&mut v, &idx);
        let v_base = vertices.len() as u32;
        let i_first = indices.len() as u32;
        vertices.extend_from_slice(&v);
        indices.extend(idx.iter().map(|i| i + v_base));
        submeshes.push(Submesh {
            material: mat_idx as u32,
            first_index: i_first,
            index_count: idx.len() as u32,
        });
        materials.push(material);
    }

    let lod0 = MeshLod {
        level: 0,
        screen_ratio: 1.0,
        vertices,
        indices,
        submeshes,
    };
    let lods = generate_lod_chain(vec![lod0], min_lods)?;
    let bounds: Bounds = compute_bounds(&lods[0].vertices);
    let collision = collision.unwrap_or_else(|| collision_from_mesh(&lods[0], 20_000));
    let cook_options_hash = hash_cook_options(&[
        ("generator", "pine_hollow_pack_v1".to_string()),
        ("asset", name.to_string()),
        ("min_lod_levels", min_lods.to_string()),
    ]);

    let mut mesh = FpsMesh {
        name: name.to_string(),
        bounds,
        materials,
        lods,
        collision,
        sockets,
        cook_options_hash,
        baked_lighting: None,
        format_version: FORMAT_VERSION,
        source: SourceInfo {
            importer: "procedural-pbr".into(),
            source: format!("tools/asset_pipeline::asset_pack::{name}"),
            checksum: 0,
            generated_by: format!("fps_asset_pipeline {}", env!("CARGO_PKG_VERSION")),
        },
    };
    if bake_samples > 0 {
        bake_lighting(
            &mut mesh,
            &BakeOptions {
                samples: bake_samples,
                ..Default::default()
            },
        )?;
    }
    let (mesh_path, _) = mesh.save(models_dir)?;
    Ok(mesh_path)
}

/// Builds all 5 Pine Hollow v3 textured props plus shared environment detail
/// maps inside `<assets_dir>`.
pub fn build_pine_hollow_pack(assets_dir: &Path, ktx2: bool) -> Result<AssetPackReport> {
    let models_dir = assets_dir.join("models");
    let env_tex_dir = assets_dir.join("textures");
    std::fs::create_dir_all(&models_dir)?;
    std::fs::create_dir_all(&env_tex_dir)?;
    let mut warnings = Vec::new();
    let mut models = Vec::new();

    // 1. Upgraded tactical wooden ammo crate (`demo_crate.fpsmesh`)
    {
        let mut wood = PartBatch::default();
        let mut metal = PartBatch::default();
        wood.push_box([0.0, 0.27, 0.0], [0.45, 0.27, 0.32], 1.0);
        wood.push_box([0.0, 0.585, 0.0], [0.48, 0.045, 0.35], 1.04);
        for z in [-0.335, 0.335] {
            wood.push_box([0.0, 0.11, z], [0.42, 0.035, 0.018], 0.92);
            wood.push_box([0.0, 0.43, z], [0.42, 0.035, 0.018], 0.96);
        }
        for x in [-0.465, 0.465] {
            wood.push_box([x, 0.14, 0.0], [0.018, 0.035, 0.28], 0.92);
            wood.push_box([x, 0.40, 0.0], [0.018, 0.035, 0.28], 0.96);
        }
        for x in [-0.25, 0.25] {
            for z in [-0.344, 0.344] {
                metal.push_box([x, 0.28, z], [0.038, 0.28, 0.012], 1.0);
            }
            metal.push_box([x, 0.638, 0.0], [0.038, 0.014, 0.36], 1.0);
        }
        for x in [-0.41, 0.41] {
            for z in [-0.29, 0.29] {
                metal.push_box([x, 0.035, z], [0.055, 0.035, 0.055], 0.95);
            }
        }
        // Front latch plate
        metal.push_box([0.0, 0.48, -0.355], [0.06, 0.06, 0.016], 1.05);

        let wood_tex = make_wood_planks(512, [0.36, 0.30, 0.18], [0.22, 0.18, 0.10], 101);
        let metal_tex = make_brushed_metal(256, [0.20, 0.22, 0.25], 0.85, 202);
        let wt = write_texture_set(&models_dir, "demo_crate_wood", &wood_tex, ktx2, &mut warnings);
        let mt = write_texture_set(&models_dir, "demo_crate_metal", &metal_tex, ktx2, &mut warnings);
        let path = assemble_and_save(
            &models_dir,
            "demo_crate",
            vec![
                (wood, textured_material("crate_wood", wt, 0.0, 1.0)),
                (metal, textured_material("crate_metal", mt, 1.0, 1.0)),
            ],
            Some(CollisionProxy::Boxes(vec![CollisionBox {
                center: [0.0, 0.326, 0.0],
                half_extents: [0.485, 0.326, 0.36],
            }])),
            vec![MeshSocket {
                name: "Top".to_string(),
                position: [0.0, 0.652, 0.0],
                rotation: [0.0, 0.0, 0.0, 1.0],
                scale: [1.0, 1.0, 1.0],
            }],
            4,
            12,
        )?;
        models.push(("demo_crate".into(), path));
    }

    // 2. Concrete Jersey tactical barricade (`concrete_barrier.fpsmesh`)
    {
        let mut concrete = PartBatch::default();
        // Base flared foot + sloped jersey body + top cap.
        concrete.push_tapered_prism(0.0, 0.0, 0.28, 1.20, 0.34, 0.26, 1.0);
        concrete.push_tapered_prism(0.0, 0.28, 0.96, 1.20, 0.22, 0.13, 1.0);
        concrete.push_box([0.0, 1.01, 0.0], [1.20, 0.05, 0.14], 1.04);
        // Subtle end chamfer blocks / lifting spacers.
        concrete.push_box([-0.72, 0.04, 0.0], [0.22, 0.04, 0.36], 0.9);
        concrete.push_box([0.72, 0.04, 0.0], [0.22, 0.04, 0.36], 0.9);

        let tex = make_concrete(512, true, 303);
        let t = write_texture_set(&models_dir, "concrete_barrier", &tex, ktx2, &mut warnings);
        let path = assemble_and_save(
            &models_dir,
            "concrete_barrier",
            vec![(concrete, textured_material("barrier_concrete", t, 0.0, 1.0))],
            Some(CollisionProxy::Boxes(vec![CollisionBox {
                center: [0.0, 0.53, 0.0],
                half_extents: [1.20, 0.53, 0.28],
            }])),
            vec![MeshSocket {
                name: "TopCenter".to_string(),
                position: [0.0, 1.06, 0.0],
                rotation: [0.0, 0.0, 0.0, 1.0],
                scale: [1.0, 1.0, 1.0],
            }],
            3,
            8,
        )?;
        models.push(("concrete_barrier".into(), path));
    }

    // 3. Stacked burlap sandbag wall (`sandbag_wall.fpsmesh`)
    {
        let mut bags = PartBatch::default();
        for row in 0..4 {
            let y = 0.125 + row as f32 * 0.23;
            let count = if row % 2 == 0 { 4 } else { 3 };
            let span = (count - 1) as f32 * 0.62;
            for i in 0..count {
                let x = -span * 0.5 + i as f32 * 0.62;
                let depth = 0.24 - row as f32 * 0.015;
                let jitter_z = if (row + i) % 2 == 0 { 0.02 } else { -0.02 };
                bags.push_box([x, y, jitter_z], [0.30, 0.115, depth], 0.94 + (i % 2) as f32 * 0.08);
            }
        }
        let tex = make_burlap_sandbag(512, 409);
        let t = write_texture_set(&models_dir, "sandbag_burlap", &tex, ktx2, &mut warnings);
        let path = assemble_and_save(
            &models_dir,
            "sandbag_wall",
            vec![(bags, textured_material("sandbag_burlap", t, 0.0, 1.0))],
            Some(CollisionProxy::Boxes(vec![CollisionBox {
                center: [0.0, 0.48, 0.0],
                half_extents: [1.24, 0.48, 0.26],
            }])),
            vec![],
            3,
            8,
        )?;
        models.push(("sandbag_wall".into(), path));
    }

    // 4. 55-gallon ribbed supply barrel (`range_barrel.fpsmesh`)
    {
        let mut barrel = PartBatch::default();
        barrel.push_cylinder([0.0, 0.45, 0.0], 0.29, 0.45, 16, 1.0);
        // Rolling ribs + top/bottom rims.
        for y in [0.025, 0.30, 0.60, 0.875] {
            barrel.push_cylinder([0.0, y, 0.0], 0.312, 0.022, 16, 0.94);
        }
        let tex = make_barrel_paint(256, 515);
        let t = write_texture_set(&models_dir, "range_barrel", &tex, ktx2, &mut warnings);
        let path = assemble_and_save(
            &models_dir,
            "range_barrel",
            vec![(barrel, textured_material("barrel_steel", t, 1.0, 1.0))],
            Some(CollisionProxy::Boxes(vec![CollisionBox {
                center: [0.0, 0.45, 0.0],
                half_extents: [0.31, 0.45, 0.31],
            }])),
            vec![MeshSocket {
                name: "Top".to_string(),
                position: [0.0, 0.90, 0.0],
                rotation: [0.0, 0.0, 0.0, 1.0],
                scale: [1.0, 1.0, 1.0],
            }],
            3,
            8,
        )?;
        models.push(("range_barrel".into(), path));
    }

    // 5. Tactical shooting-range silhouette target (`range_target.fpsmesh`)
    //    Origin at ground y = 0. Total height 1.76 m so head plate aligns
    //    with `LagCompensatedHitbox { center: (0, 0.9, 0), half_extents: (0.45, 0.9, 0.45), head_fraction_y: 0.72 }`
    //    (head zone y >= 1.296 m).
    {
        let mut steel = PartBatch::default();
        let mut torso = PartBatch::default();
        let mut head = PartBatch::default();

        // Heavy A-frame ground sled & center upright post.
        steel.push_box([0.0, 0.03, 0.0], [0.46, 0.03, 0.24], 0.92);
        steel.push_box([0.0, 0.68, 0.0], [0.05, 0.62, 0.04], 0.96);
        steel.push_box([0.0, 1.30, 0.0], [0.04, 0.14, 0.03], 0.96);

        // Torso plate (y = 0.48..1.28, width = 0.74m)
        torso.push_box([0.0, 0.88, 0.0], [0.37, 0.40, 0.035], 1.0);
        // Distinct head plate (y = 1.34..1.72 -> frac 0.74..0.96, guaranteed headshot!)
        head.push_box([0.0, 1.53, 0.0], [0.19, 0.19, 0.035], 1.0);

        let steel_tex = make_brushed_metal(256, [0.18, 0.20, 0.22], 0.88, 616);
        let torso_tex = make_target_face(256, false);
        let head_tex = make_target_face(256, true);
        let st = write_texture_set(&models_dir, "range_target_steel", &steel_tex, ktx2, &mut warnings);
        let tt = write_texture_set(&models_dir, "range_target_torso", &torso_tex, ktx2, &mut warnings);
        let ht = write_texture_set(&models_dir, "range_target_head", &head_tex, ktx2, &mut warnings);

        let path = assemble_and_save(
            &models_dir,
            "range_target",
            vec![
                (steel, textured_material("target_steel", st, 1.0, 1.0)),
                (torso, textured_material("target_torso", tt, 0.0, 1.0)),
                (head, textured_material("target_head", ht, 0.0, 1.0)),
            ],
            Some(CollisionProxy::None), // Collider managed by CombatTarget entity
            vec![MeshSocket {
                name: "Head".to_string(),
                position: [0.0, 1.53, 0.0],
                rotation: [0.0, 0.0, 0.0, 1.0],
                scale: [1.0, 1.0, 1.0],
            }],
            2,
            0, // Dynamic lit target: no baked shadows
        )?;
        models.push(("range_target".into(), path));
    }

    // 6. Shared tileable environment detail maps (`assets/textures/`)
    let mut environment_textures = Vec::new();
    let (terrain_a, terrain_n, terrain_orm) = make_terrain_detail(512);
    let (timber_a, timber_n, timber_orm) = make_timber_detail(512);
    let (foliage_n, foliage_orm) = make_foliage_detail(256);
    for (stem, img, filter) in [
        ("terrain_detail_albedo", &terrain_a, MipFilter::ColorSrgb),
        ("terrain_detail_normal", &terrain_n, MipFilter::NormalMap),
        ("terrain_detail_orm", &terrain_orm, MipFilter::LinearData),
        ("structure_detail_albedo", &timber_a, MipFilter::ColorSrgb),
        ("structure_detail_normal", &timber_n, MipFilter::NormalMap),
        ("structure_detail_orm", &timber_orm, MipFilter::LinearData),
        ("foliage_detail_normal", &foliage_n, MipFilter::NormalMap),
        ("foliage_detail_orm", &foliage_orm, MipFilter::LinearData),
    ] {
        if let Some(rel) = write_rgba_texture(img, assets_dir, stem, filter, ktx2, &mut warnings) {
            environment_textures.push(assets_dir.join(rel));
        }
    }

    if !warnings.is_empty() {
        for w in &warnings {
            eprintln!("warning: {w}");
        }
    }

    Ok(AssetPackReport {
        models,
        environment_textures,
    })
}
