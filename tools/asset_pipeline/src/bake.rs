//! Deterministic offline vertex lighting baker.
//!
//! Bevy 0.13 ships runtime lightmaps, light probes and environment maps, but
//! its runtime has no offline lightmap baker and expects externally authored
//! lightmap textures/entities. This tool instead stores deterministic
//! per-LOD0-vertex linear RGB irradiance ([`crate::format::BakedLighting`]).
//! Baking traces cosine-weighted hemisphere rays and one shadow ray against
//! LOD0 with a fixed golden-angle sample pattern; identical input + options
//! always produce identical bytes. Rays are accelerated by a deterministic
//! median-split BVH over LOD0 triangles.
//!
//! The result is consumed by the runtime loader/preview (vertex-color tinted
//! mesh) and surfaced in manifests. It is intentionally not a GPU lightmap
//! pipeline: no UV atlas, no indirect bounce, no denoising.

use crate::format::{
    BakedLighting, FpsMesh, PipelineError, Result, hash_cook_options,
};
use glam::Vec3;

#[derive(Debug, Clone)]
pub struct BakeOptions {
    /// Hemisphere samples per vertex for ambient occlusion (clamped 1..=256).
    pub samples: u32,
    /// Scales sky/ground ambient contribution after AO.
    pub ao_strength: f32,
    /// Linear RGB sky hemisphere radiance.
    pub sky_color: [f32; 3],
    /// Linear RGB ground bounce radiance.
    pub ground_color: [f32; 3],
    /// Direction the sun light travels from (towards the light source).
    pub sun_direction: [f32; 3],
    /// Linear RGB sun radiance multiplier.
    pub sun_color: [f32; 3],
}

impl Default for BakeOptions {
    fn default() -> Self {
        Self {
            samples: 16,
            ao_strength: 1.0,
            sky_color: [0.55, 0.68, 0.85],
            ground_color: [0.22, 0.18, 0.14],
            sun_direction: [0.45, 0.78, 0.35],
            sun_color: [1.6, 1.42, 1.15],
        }
    }
}

/// Optional cap on traced vertex rays (`LOD0 vertices * (samples + 1)`) to keep
/// a single bake interactive. BVH traversal keeps per-ray cost logarithmic in
/// triangle count, so large meshes are no longer rejected for triangle count
/// alone; exceeding the ray budget returns a clear error instead of running
/// for an unbounded time.
pub const MAX_BAKE_RAYS: u64 = 16_000_000;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BakeReport {
    pub vertices: usize,
    pub triangles: usize,
    pub samples: u32,
    pub mean_irradiance: [f32; 3],
    pub min_luminance: f32,
    pub max_luminance: f32,
}

/// Bakes lighting into `mesh.baked_lighting` in place and updates the cook
/// options hash so differently-baked assets are distinguishable.
pub fn bake_lighting(mesh: &mut FpsMesh, options: &BakeOptions) -> Result<BakeReport> {
    let lod0 = mesh
        .lods
        .first()
        .ok_or_else(|| PipelineError::Format("cannot bake: asset has no LOD0".into()))?;
    let vertices = &lod0.vertices;
    if vertices.is_empty() || lod0.indices.len() < 3 {
        return Err(PipelineError::Format(
            "cannot bake: LOD0 has no triangle geometry".into(),
        ));
    }
    if lod0.indices.len() % 3 != 0
        || lod0
            .indices
            .iter()
            .any(|&index| index as usize >= vertices.len())
    {
        return Err(PipelineError::Format(
            "cannot bake: LOD0 has an invalid index buffer".into(),
        ));
    }

    let samples = options.samples.clamp(1, 256);
    let triangle_count = lod0.indices.len() / 3;
    let rays = vertices.len() as u64 * (samples as u64 + 1);
    if rays > MAX_BAKE_RAYS {
        return Err(PipelineError::Format(format!(
            "bake would trace {:.2} million vertex rays (vertices {}, samples {}); \
             reduce --samples or bake fewer LOD0 vertices (limit {:.2} million)",
            rays as f64 / 1e6,
            vertices.len(),
            samples,
            MAX_BAKE_RAYS as f64 / 1e6,
        )));
    }

    let mut triangles: Vec<[Vec3; 3]> = Vec::with_capacity(triangle_count);
    for triangle in lod0.indices.chunks_exact(3) {
        let tri = [
            Vec3::from_array(vertices[triangle[0] as usize].position),
            Vec3::from_array(vertices[triangle[1] as usize].position),
            Vec3::from_array(vertices[triangle[2] as usize].position),
        ];
        if !tri.iter().all(|point| point.is_finite()) {
            return Err(PipelineError::Format(
                "cannot bake: LOD0 has non-finite vertex positions".into(),
            ));
        }
        triangles.push(tri);
    }
    let bvh = Bvh::build(&triangles);
    let bounds = crate::optimize::compute_bounds(vertices);
    let radius = bounds.radius().max(0.05);
    let epsilon = (radius * 1e-4).max(1e-4);
    let max_ray_distance = radius * 4.0 + 1.0;

    let sun = Vec3::from_array(options.sun_direction);
    let sun_dir = if sun.is_finite() && sun.length_squared() > 1e-8 {
        sun.normalize()
    } else {
        Vec3::Y
    };
    let sky = sanitize_rgb(options.sky_color);
    let ground = sanitize_rgb(options.ground_color);
    let sun_color = sanitize_rgb(options.sun_color);
    let ao_strength = if options.ao_strength.is_finite() {
        options.ao_strength.clamp(0.0, 4.0)
    } else {
        1.0
    };

    let mut irradiance = Vec::with_capacity(vertices.len());
    let mut min_luminance = f32::INFINITY;
    let mut max_luminance = f32::NEG_INFINITY;
    let mut sum_luminance = 0.0f64;

    for vertex in vertices {
        let raw_normal = Vec3::from_array(vertex.normal);
        let normal = if raw_normal.is_finite() && raw_normal.length_squared() > 1e-8 {
            raw_normal.normalize()
        } else {
            Vec3::Y
        };
        // Precompute LOD0 triangles once per mesh; rays are traced against
        // the whole LOD so disconnected parts occlude each other correctly.
        let origin = Vec3::from_array(vertex.position) + normal * epsilon;
        let (tangent, bitangent) = tangent_basis(normal);

        let mut unoccluded = 0u32;
        for sample in 0..samples {
            let u = (sample as f32 + 0.5) / samples as f32;
            let r = u.sqrt();
            let theta = sample as f32 * 2.399_963_2;
            let local = Vec3::new(r * theta.cos(), r * theta.sin(), (1.0 - u).max(0.0).sqrt());
            let dir = (tangent * local.x + bitangent * local.y + normal * local.z).normalize();
            if !occluded(origin, dir, max_ray_distance, &bvh, &triangles) {
                unoccluded += 1;
            }
        }
        let ao = (unoccluded as f32 / samples as f32).powf(ao_strength);

        // Hemispherical sky/ground gradient modulated by AO.
        let up = (0.5 + 0.5 * normal.y).clamp(0.0, 1.0);
        let ambient = (ground * (1.0 - up) + sky * up) * ao;

        // One visibility ray towards the sun.
        let ndotl = normal.dot(sun_dir).max(0.0);
        let sun_term = if ndotl > 0.0 {
            let sun_origin = Vec3::from_array(vertex.position) + normal * epsilon;
            if occluded(sun_origin, sun_dir, max_ray_distance, &bvh, &triangles) {
                Vec3::ZERO
            } else {
                sun_color * ndotl
            }
        } else {
            Vec3::ZERO
        };

        let rgb = ambient + sun_term;
        let sample = [
            if rgb.x.is_finite() { rgb.x.max(0.0) } else { 0.0 },
            if rgb.y.is_finite() { rgb.y.max(0.0) } else { 0.0 },
            if rgb.z.is_finite() { rgb.z.max(0.0) } else { 0.0 },
        ];
        let luminance = 0.2126 * sample[0] + 0.7152 * sample[1] + 0.0722 * sample[2];
        min_luminance = min_luminance.min(luminance);
        max_luminance = max_luminance.max(luminance);
        sum_luminance += luminance as f64;
        irradiance.push(sample);
    }
    if vertices.is_empty() {
        min_luminance = 0.0;
        max_luminance = 0.0;
    }

    let baked = BakedLighting {
        sun_direction: sun_dir.to_array(),
        sky_color: sky.to_array(),
        ground_color: ground.to_array(),
        irradiance,
    };
    let report = BakeReport {
        vertices: baked.irradiance.len(),
        triangles: triangle_count,
        samples,
        mean_irradiance: baked.mean_irradiance(),
        min_luminance,
        max_luminance,
    };
    let mean = report.mean_irradiance;
    let mean_luminance = if vertices.is_empty() {
        0.0
    } else {
        (sum_luminance / vertices.len() as f64) as f32
    };

    let options_hash = hash_cook_options(&[
        ("bake", "vertex-irradiance-v1".to_string()),
        ("asset", mesh.name.clone()),
        ("source_checksum", format!("{:016x}", mesh.source.checksum)),
        ("lod0_vertices", vertices.len().to_string()),
        ("lod0_indices", lod0.indices.len().to_string()),
        ("samples", samples.to_string()),
        ("ao_strength", format!("{ao_strength:.6}")),
        ("sky_color", format!("{:.6},{:.6},{:.6}", sky.x, sky.y, sky.z)),
        (
            "ground_color",
            format!("{:.6},{:.6},{:.6}", ground.x, ground.y, ground.z),
        ),
        (
            "sun_direction",
            format!("{:.6},{:.6},{:.6}", sun_dir.x, sun_dir.y, sun_dir.z),
        ),
        (
            "sun_color",
            format!("{:.6},{:.6},{:.6}", sun_color.x, sun_color.y, sun_color.z),
        ),
        (
            "mean_irradiance",
            format!("{:.6},{:.6},{:.6}", mean[0], mean[1], mean[2]),
        ),
        ("mean_luminance", format!("{mean_luminance:.6}")),
    ]);
    let baked_changed = mesh.baked_lighting.as_ref() != Some(&baked);
    mesh.baked_lighting = Some(baked);
    // Combine the bake parameters with whatever cook hash the mesh already
    // carries (import cook options, earlier bakes) instead of overwriting it.
    // Re-baking identical data is idempotent and preserves the existing hash.
    if baked_changed {
        mesh.cook_options_hash = hash_cook_options(&[
            (
                "previous_cook_options_hash",
                format!("{:016x}", mesh.cook_options_hash),
            ),
            ("bake_options_hash", format!("{:016x}", options_hash)),
        ]);
    }
    mesh.validate()?;
    Ok(report)
}

fn sanitize_rgb(rgb: [f32; 3]) -> Vec3 {
    Vec3::new(
        if rgb[0].is_finite() { rgb[0].max(0.0) } else { 0.0 },
        if rgb[1].is_finite() { rgb[1].max(0.0) } else { 0.0 },
        if rgb[2].is_finite() { rgb[2].max(0.0) } else { 0.0 },
    )
}

fn tangent_basis(normal: Vec3) -> (Vec3, Vec3) {
    let reference = if normal.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
    let tangent = (reference - normal * normal.dot(reference)).normalize_or_zero();
    let tangent = if tangent.length_squared() > 1e-8 {
        tangent
    } else {
        Vec3::X
    };
    (tangent, normal.cross(tangent).normalize_or_zero())
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Aabb {
    min: Vec3,
    max: Vec3,
}

impl Aabb {
    fn empty() -> Self {
        Self {
            min: Vec3::splat(f32::INFINITY),
            max: Vec3::splat(f32::NEG_INFINITY),
        }
    }

    fn of_triangle(triangle: &[Vec3; 3]) -> Self {
        let mut aabb = Self::empty();
        for point in triangle {
            aabb.include(*point);
        }
        aabb
    }

    fn include(&mut self, point: Vec3) {
        self.min = self.min.min(point);
        self.max = self.max.max(point);
    }

    fn union(&mut self, other: &Self) {
        self.min = self.min.min(other.min);
        self.max = self.max.max(other.max);
    }

    fn longest_axis(&self) -> usize {
        let extent = self.max - self.min;
        if extent.x >= extent.y && extent.x >= extent.z {
            0
        } else if extent.y >= extent.z {
            1
        } else {
            2
        }
    }
}

enum BvhNode {
    Leaf {
        bounds: Aabb,
        start: u32,
        count: u32,
    },
    Branch {
        bounds: Aabb,
        left: u32,
        right: u32,
    },
}

impl BvhNode {
    fn bounds(&self) -> &Aabb {
        match self {
            Self::Leaf { bounds, .. } | Self::Branch { bounds, .. } => bounds,
        }
    }
}

/// Deterministic median-split BVH over LOD0 triangles. Leaves hold at most
/// four triangles; ties are broken by triangle index so tree shape is stable.
struct Bvh {
    nodes: Vec<BvhNode>,
    /// Triangle indices in leaf order.
    order: Vec<u32>,
}

impl Bvh {
    const LEAF_SIZE: usize = 4;

    fn build(triangles: &[[Vec3; 3]]) -> Self {
        let mut order: Vec<u32> = (0..triangles.len() as u32).collect();
        if triangles.is_empty() {
            return Self {
                nodes: Vec::new(),
                order,
            };
        }
        let bounds: Vec<Aabb> = triangles.iter().map(Aabb::of_triangle).collect();
        let centroids: Vec<Vec3> = triangles
            .iter()
            .map(|tri| (tri[0] + tri[1] + tri[2]) / 3.0)
            .collect();
        let mut nodes = Vec::with_capacity(triangles.len().min(1024));
        build_bvh_node(
            &mut order,
            0,
            triangles.len(),
            &bounds,
            &centroids,
            &mut nodes,
        );
        Self { nodes, order }
    }
}

fn build_bvh_node(
    order: &mut [u32],
    start: usize,
    end: usize,
    bounds: &[Aabb],
    centroids: &[Vec3],
    nodes: &mut Vec<BvhNode>,
) -> u32 {
    let mut combined = Aabb::empty();
    for &triangle in &order[start..end] {
        combined.union(&bounds[triangle as usize]);
    }
    let count = end - start;
    if count <= Bvh::LEAF_SIZE {
        let index = nodes.len() as u32;
        nodes.push(BvhNode::Leaf {
            bounds: combined,
            start: start as u32,
            count: count as u32,
        });
        return index;
    }
    let mut centroid_bounds = Aabb::empty();
    for &triangle in &order[start..end] {
        centroid_bounds.include(centroids[triangle as usize]);
    }
    let axis = centroid_bounds.longest_axis();
    let key = |triangle: u32| -> f32 {
        let c = centroids[triangle as usize];
        match axis {
            0 => c.x,
            1 => c.y,
            _ => c.z,
        }
    };
    let mid = start + count / 2;
    order[start..end].sort_unstable_by(|&a, &b| {
        key(a)
            .partial_cmp(&key(b))
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.cmp(&b))
    });
    let index = nodes.len() as u32;
    // Reserve the parent slot before recursing so children indices are stable.
    nodes.push(BvhNode::Leaf {
        bounds: combined,
        start: 0,
        count: 0,
    });
    let left = build_bvh_node(order, start, mid, bounds, centroids, nodes);
    let right = build_bvh_node(order, mid, end, bounds, centroids, nodes);
    nodes[index as usize] = BvhNode::Branch {
        bounds: combined,
        left,
        right,
    };
    index
}

fn ray_aabb_intersects(origin: Vec3, direction: Vec3, max_distance: f32, bounds: &Aabb) -> bool {
    let mut t_min = 0.0f32;
    let mut t_max = max_distance;
    for axis in 0..3 {
        let o = origin[axis];
        let d = direction[axis];
        let lo = bounds.min[axis];
        let hi = bounds.max[axis];
        if d.abs() < 1e-8 {
            if o < lo || o > hi {
                return false;
            }
        } else {
            let inv = 1.0 / d;
            let mut t1 = (lo - o) * inv;
            let mut t2 = (hi - o) * inv;
            if t1 > t2 {
                std::mem::swap(&mut t1, &mut t2);
            }
            t_min = t_min.max(t1);
            t_max = t_max.min(t2);
            if t_min > t_max {
                return false;
            }
        }
    }
    t_max >= 0.0
}

/// Any-hit ray test against LOD0 triangles using the BVH.
fn occluded(
    origin: Vec3,
    direction: Vec3,
    max_distance: f32,
    bvh: &Bvh,
    triangles: &[[Vec3; 3]],
) -> bool {
    if bvh.nodes.is_empty() {
        return false;
    }
    let mut stack = [0u32; 128];
    let mut stack_len = 0usize;
    stack[stack_len] = 0;
    stack_len += 1;
    while stack_len > 0 {
        stack_len -= 1;
        let node = &bvh.nodes[stack[stack_len] as usize];
        if !ray_aabb_intersects(origin, direction, max_distance, node.bounds()) {
            continue;
        }
        match node {
            BvhNode::Leaf { start, count, .. } => {
                for &triangle_index in &bvh.order[*start as usize..(*start + *count) as usize] {
                    if ray_triangle_hit(
                        origin,
                        direction,
                        max_distance,
                        &triangles[triangle_index as usize],
                    ) {
                        return true;
                    }
                }
            }
            BvhNode::Branch { left, right, .. } => {
                // Balanced median splits keep depth far below 128 for any
                // realistic LOD0 mesh; guard defensively rather than panic.
                if stack_len + 2 > stack.len() {
                    return true;
                }
                stack[stack_len] = *left;
                stack[stack_len + 1] = *right;
                stack_len += 2;
            }
        }
    }
    false
}

/// Single ray/triangle Moller-Trumbore hit test used by BVH leaves.
fn ray_triangle_hit(origin: Vec3, direction: Vec3, max_distance: f32, triangle: &[Vec3; 3]) -> bool {
    const EPSILON: f32 = 1e-6;
    let a = triangle[0];
    let e1 = triangle[1] - a;
    let e2 = triangle[2] - a;
    let p = direction.cross(e2);
    let det = e1.dot(p);
    if det.abs() < EPSILON {
        return false;
    }
    let inv = 1.0 / det;
    let tvec = origin - a;
    let u = tvec.dot(p) * inv;
    if !(0.0..=1.0).contains(&u) {
        return false;
    }
    let q = tvec.cross(e1);
    let v = direction.dot(q) * inv;
    if v < 0.0 || u + v > 1.0 {
        return false;
    }
    let t = e2.dot(q) * inv;
    t > 1e-4 && t < max_distance
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bakes_demo_crate_deterministically() {
        let mut asset = crate::demo::demo_crate(3, 1e-5).unwrap();
        let options = BakeOptions {
            samples: 8,
            ..Default::default()
        };
        let first = bake_lighting(&mut asset, &options).unwrap();
        assert_eq!(first.vertices, asset.lods[0].vertices.len());
        assert_eq!(first.samples, 8);
        let baked_first = asset.baked_lighting.clone().unwrap();
        assert_eq!(baked_first.irradiance.len(), asset.lods[0].vertices.len());
        assert!(baked_first.irradiance.iter().flatten().all(|v| v.is_finite() && *v >= 0.0));
        asset.validate().unwrap();

        let manifest = asset.manifest();
        let summary = manifest.baked_lighting.as_ref().unwrap();
        assert_eq!(summary.vertices, baked_first.irradiance.len());
        assert!(summary.max_luminance >= summary.min_luminance);

        // Second bake with same options must match bit-for-bit and be idempotent.
        let hash_after_first = asset.cook_options_hash;
        let second = bake_lighting(&mut asset, &options).unwrap();
        assert_eq!(first, second);
        assert_eq!(asset.baked_lighting.as_ref().unwrap(), &baked_first);
        assert_eq!(asset.cook_options_hash, hash_after_first);

        // Round-trip through the binary format preserves baked data.
        let bytes = asset.to_bytes().unwrap();
        let decoded = FpsMesh::from_bytes(&bytes).unwrap();
        assert_eq!(decoded.baked_lighting, Some(baked_first));
    }

    #[test]
    fn validation_rejects_wrong_baked_sample_count() {
        let mut asset = crate::demo::demo_crate(2, 1e-5).unwrap();
        bake_lighting(&mut asset, &BakeOptions { samples: 4, ..Default::default() }).unwrap();
        asset.baked_lighting.as_mut().unwrap().irradiance.pop();
        assert!(asset.validate().is_err());
    }

    #[test]
    fn ray_triangle_occlusion_detects_hit_and_miss() {
        let triangles = [[Vec3::new(-1.0, 0.0, -1.0), Vec3::new(1.0, 0.0, -1.0), Vec3::new(0.0, 0.0, 1.0)]];
        let bvh = Bvh::build(&triangles);
        assert!(occluded(Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, -1.0, 0.0), 10.0, &bvh, &triangles));
        assert!(!occluded(Vec3::new(5.0, 1.0, 0.0), Vec3::new(0.0, -1.0, 0.0), 10.0, &bvh, &triangles));
        assert!(!occluded(Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, 1.0, 0.0), 10.0, &bvh, &triangles));
    }

    #[test]
    fn bake_preserves_prior_cook_hash_and_combines_changes() {
        let mut asset = crate::demo::demo_crate(2, 1e-5).unwrap();
        let import_hash = asset.cook_options_hash;
        assert_ne!(import_hash, 0);
        bake_lighting(&mut asset, &BakeOptions::default()).unwrap();
        let baked_hash = asset.cook_options_hash;
        assert_ne!(baked_hash, import_hash, "bake must fold into prior import hash");
        // Re-baking with identical options keeps the hash idempotent.
        bake_lighting(&mut asset, &BakeOptions::default()).unwrap();
        assert_eq!(asset.cook_options_hash, baked_hash);
        // Changing bake options yields a distinct hash while still incorporating prior state.
        let mut other = crate::demo::demo_crate(2, 1e-5).unwrap();
        bake_lighting(&mut other, &BakeOptions { samples: 4, ..Default::default() }).unwrap();
        assert_ne!(other.cook_options_hash, baked_hash);
        assert_ne!(other.cook_options_hash, import_hash);
    }
}
