//! Mesh optimization: vertex welding, vertex-cluster LOD generation and
//! collision proxy generation.

use crate::format::{
    Bounds, CollisionBox, CollisionProxy, MeshLod, MeshVertex, PipelineError, Result, Submesh,
};
use glam::Vec3;
use std::collections::{HashMap, HashSet};

/// Quantize a finite float. Non-finite values collapse to 0 so malformed
/// inputs can never poison the hash key.
#[inline]
fn quantize(value: f32, scale: f32) -> i64 {
    if value.is_finite() {
        (value * scale).round() as i64
    } else {
        0
    }
}

pub fn compute_bounds(vertices: &[MeshVertex]) -> Bounds {
    Bounds::from_points(vertices.iter().map(|vertex| vertex.position))
}

/// Merges vertices that agree on position, normal, UV and color within the
/// given tolerances and drops degenerate triangles. Index ranges are preserved
/// per triangle, so existing submesh ranges stay valid.
pub fn weld(vertices: &[MeshVertex], indices: &[u32], epsilon: f32) -> (Vec<MeshVertex>, Vec<u32>) {
    let position_scale = 1.0 / epsilon.max(1e-6);
    let normal_scale = 128.0;
    let uv_scale = 2048.0;
    let color_scale = 255.0;

    let mut remap = vec![u32::MAX; vertices.len()];
    let mut dedup: HashMap<[i64; 12], u32> = HashMap::new();
    let mut out_vertices: Vec<MeshVertex> = Vec::with_capacity(vertices.len());
    let mut out_indices: Vec<u32> = Vec::with_capacity(indices.len());

    let resolve = |old: usize,
                       remap: &mut Vec<u32>,
                       dedup: &mut HashMap<[i64; 12], u32>,
                       out_vertices: &mut Vec<MeshVertex>|
     -> u32 {
        if remap[old] != u32::MAX {
            return remap[old];
        }
        let vertex = vertices[old];
        let key = [
            quantize(vertex.position[0], position_scale),
            quantize(vertex.position[1], position_scale),
            quantize(vertex.position[2], position_scale),
            quantize(vertex.normal[0], normal_scale),
            quantize(vertex.normal[1], normal_scale),
            quantize(vertex.normal[2], normal_scale),
            quantize(vertex.uv[0], uv_scale),
            quantize(vertex.uv[1], uv_scale),
            quantize(vertex.color[0], color_scale),
            quantize(vertex.color[1], color_scale),
            quantize(vertex.color[2], color_scale),
            quantize(vertex.color[3], color_scale),
        ];
        let next = out_vertices.len() as u32;
        let index = *dedup.entry(key).or_insert(next);
        if index == next {
            out_vertices.push(vertex);
        }
        remap[old] = index;
        index
    };

    for triangle in indices.chunks_exact(3) {
        let a = resolve(
            triangle[0] as usize,
            &mut remap,
            &mut dedup,
            &mut out_vertices,
        );
        let b = resolve(
            triangle[1] as usize,
            &mut remap,
            &mut dedup,
            &mut out_vertices,
        );
        let c = resolve(
            triangle[2] as usize,
            &mut remap,
            &mut dedup,
            &mut out_vertices,
        );
        if a != b && b != c && a != c {
            out_indices.extend_from_slice(&[a, b, c]);
        }
    }

    (out_vertices, out_indices)
}

/// Generates per-vertex tangents (xyz) and handedness (w) from positions, UVs
/// and index topology using a Gram-Schmidt orthogonalized per-triangle
/// accumulation. Existing normals are normalized in place; degenerate or
/// non-finite inputs fall back to a stable perpendicular tangent.
pub fn generate_tangents(vertices: &mut [MeshVertex], indices: &[u32]) {
    let mut tangent_accum = vec![Vec3::ZERO; vertices.len()];
    let mut bitangent_accum = vec![Vec3::ZERO; vertices.len()];

    for triangle in indices.chunks_exact(3) {
        let (i0, i1, i2) = (
            triangle[0] as usize,
            triangle[1] as usize,
            triangle[2] as usize,
        );
        if i0 >= vertices.len() || i1 >= vertices.len() || i2 >= vertices.len() {
            continue;
        }
        let v0 = vertices[i0];
        let v1 = vertices[i1];
        let v2 = vertices[i2];
        let p0 = Vec3::from_array(v0.position);
        let p1 = Vec3::from_array(v1.position);
        let p2 = Vec3::from_array(v2.position);
        let e1 = p1 - p0;
        let e2 = p2 - p0;
        let uv0 = glam::Vec2::new(v0.uv[0], v0.uv[1]);
        let uv1 = glam::Vec2::new(v1.uv[0], v1.uv[1]);
        let uv2 = glam::Vec2::new(v2.uv[0], v2.uv[1]);
        let d1 = uv1 - uv0;
        let d2 = uv2 - uv0;
        let det = d1.x * d2.y - d2.x * d1.y;
        if !det.is_finite() || det.abs() < 1e-12 {
            continue;
        }
        let inv = 1.0 / det;
        let tangent = (e1 * d2.y - e2 * d1.y) * inv;
        let bitangent = (e2 * d1.x - e1 * d2.x) * inv;
        if !tangent.is_finite() || !bitangent.is_finite() {
            continue;
        }
        for index in [i0, i1, i2] {
            tangent_accum[index] += tangent;
            bitangent_accum[index] += bitangent;
        }
    }

    for (index, vertex) in vertices.iter_mut().enumerate() {
        let raw_normal = Vec3::from_array(vertex.normal);
        let normal = if raw_normal.is_finite() && raw_normal.length_squared() > 1e-12 {
            raw_normal.normalize()
        } else {
            Vec3::Y
        };
        let accumulated = tangent_accum[index];
        let projected = accumulated - normal * normal.dot(accumulated);
        let tangent = if projected.is_finite() && projected.length_squared() > 1e-12 {
            projected.normalize()
        } else {
            fallback_tangent(normal)
        };
        let bitangent = bitangent_accum[index];
        let handedness = if bitangent.is_finite() && normal.cross(tangent).dot(bitangent) < 0.0 {
            -1.0
        } else {
            1.0
        };
        vertex.normal = normal.to_array();
        vertex.tangent = [tangent.x, tangent.y, tangent.z, handedness];
    }
}

fn fallback_tangent(normal: Vec3) -> Vec3 {
    let reference = if normal.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
    let candidate = reference - normal * normal.dot(reference);
    if candidate.is_finite() && candidate.length_squared() > 1e-12 {
        candidate.normalize()
    } else {
        Vec3::X
    }
}

/// Position-only weld used by collision proxies (normals/UVs are irrelevant).
pub fn weld_positions(
    positions: &[[f32; 3]],
    indices: &[u32],
    epsilon: f32,
) -> (Vec<[f32; 3]>, Vec<u32>) {
    let vertices: Vec<MeshVertex> = positions
        .iter()
        .map(|position| MeshVertex::new(*position, [0.0, 1.0, 0.0]))
        .collect();
    let (welded, remapped) = weld(&vertices, indices, epsilon);
    (
        welded.into_iter().map(|vertex| vertex.position).collect(),
        remapped,
    )
}

/// Approximate screen-space coverage at which each LOD takes over.
pub fn screen_ratio_for_level(level: u8) -> f32 {
    match level {
        0 => 1.0,
        1 => 0.35,
        2 => 0.15,
        3 => 0.06,
        4 => 0.03,
        _ => 0.015,
    }
}

fn grid_resolution_for_level(level: u8) -> u32 {
    match level {
        1 => 20,
        2 => 10,
        3 => 6,
        4 => 4,
        _ => 3,
    }
}

#[derive(Default)]
struct Cluster {
    position: Vec3,
    normal: Vec3,
    uv: [f32; 2],
    color: [f32; 4],
    count: u32,
}

/// Vertex-cluster decimation: all vertices that fall inside the same grid cell
/// are replaced by their average. This preserves silhouettes better than naive
/// triangle dropping and needs no adjacency data or external simplifier.
pub fn simplify_lod(base: &MeshLod, level: u8, grid_resolution: u32) -> MeshLod {
    let bounds = compute_bounds(&base.vertices);
    let size = bounds.size();
    let max_extent = size[0].max(size[1]).max(size[2]).max(1e-4);
    let cell = (max_extent / grid_resolution.max(1) as f32).max(1e-5);

    let mut clusters: HashMap<[i64; 3], u32> = HashMap::new();
    let mut accum: Vec<Cluster> = Vec::new();
    let mut cluster_of_vertex = Vec::with_capacity(base.vertices.len());

    for vertex in &base.vertices {
        let key = [
            quantize(vertex.position[0], 1.0 / cell),
            quantize(vertex.position[1], 1.0 / cell),
            quantize(vertex.position[2], 1.0 / cell),
        ];
        let cluster_index = *clusters.entry(key).or_insert_with(|| {
            accum.push(Cluster::default());
            (accum.len() - 1) as u32
        });
        let cluster = &mut accum[cluster_index as usize];
        cluster.position += Vec3::from_array(vertex.position);
        cluster.normal += Vec3::from_array(vertex.normal);
        cluster.uv[0] += vertex.uv[0];
        cluster.uv[1] += vertex.uv[1];
        cluster.color[0] += vertex.color[0];
        cluster.color[1] += vertex.color[1];
        cluster.color[2] += vertex.color[2];
        cluster.color[3] += vertex.color[3];
        cluster.count += 1;
        cluster_of_vertex.push(cluster_index);
    }

    let mut vertices: Vec<MeshVertex> = accum
        .iter()
        .map(|cluster| {
            let inv = 1.0 / cluster.count.max(1) as f32;
            MeshVertex {
                position: (cluster.position * inv).to_array(),
                normal: (cluster.normal * inv).normalize_or_zero().to_array(),
                tangent: [1.0, 0.0, 0.0, 1.0],
                uv: [cluster.uv[0] * inv, cluster.uv[1] * inv],
                color: [
                    cluster.color[0] * inv,
                    cluster.color[1] * inv,
                    cluster.color[2] * inv,
                    cluster.color[3] * inv,
                ],
            }
        })
        .collect();

    let mut indices: Vec<u32> = Vec::with_capacity(base.indices.len());
    let mut submeshes: Vec<Submesh> = Vec::with_capacity(base.submeshes.len());
    let mut seen_triangles: HashSet<[u32; 3]> = HashSet::new();

    for submesh in &base.submeshes {
        let first_index = indices.len() as u32;
        let range = &base.indices
            [submesh.first_index as usize..(submesh.first_index + submesh.index_count) as usize];
        for triangle in range.chunks_exact(3) {
            let a = cluster_of_vertex[triangle[0] as usize];
            let b = cluster_of_vertex[triangle[1] as usize];
            let c = cluster_of_vertex[triangle[2] as usize];
            if a == b || b == c || a == c {
                continue;
            }
            let mut key = [a, b, c];
            key.sort_unstable();
            if !seen_triangles.insert(key) {
                continue;
            }
            indices.extend_from_slice(&[a, b, c]);
        }
        let index_count = indices.len() as u32 - first_index;
        if index_count > 0 {
            submeshes.push(Submesh {
                material: submesh.material,
                first_index,
                index_count,
            });
        }
    }

    // Compact away clusters that no triangle references.
    let mut used = vec![false; vertices.len()];
    for &index in &indices {
        used[index as usize] = true;
    }
    let mut compact_remap = vec![u32::MAX; vertices.len()];
    let mut compact_vertices = Vec::with_capacity(vertices.len());
    for (index, vertex) in vertices.drain(..).enumerate() {
        if used[index] {
            compact_remap[index] = compact_vertices.len() as u32;
            compact_vertices.push(vertex);
        }
    }
    for index in &mut indices {
        *index = compact_remap[*index as usize];
    }
    generate_tangents(&mut compact_vertices, &indices);

    // Cluster simplification already produced one vertex per grid cell and
    // removed collapse-degenerate triangles, so no second weld pass is needed.
    // (A weld here would drop triangles *after* submesh ranges were computed
    // and could make a submesh range overlap its neighbour.)
    MeshLod {
        level,
        screen_ratio: screen_ratio_for_level(level),
        vertices: compact_vertices,
        indices,
        submeshes,
    }
}

/// Builds a LOD chain. Authored levels are kept; missing levels are generated
/// from the previous one. `min_levels` is the total number of levels desired
/// (including LOD0).
pub fn generate_lod_chain(mut authored: Vec<MeshLod>, min_levels: usize) -> Result<Vec<MeshLod>> {
    if authored.is_empty() {
        return Err(PipelineError::Format("no LOD geometry authored".into()));
    }
    authored.sort_by_key(|lod| lod.level);
    if authored[0].level != 0 {
        return Err(PipelineError::Format(
            "authored LOD chain must start at LOD0".into(),
        ));
    }

    let authored_max = authored
        .iter()
        .map(|lod| lod.level as usize + 1)
        .max()
        .unwrap_or(1);
    let want_levels = min_levels.max(authored_max).max(1);
    let mut levels: Vec<MeshLod> = Vec::with_capacity(want_levels);
    levels.push(authored[0].clone());

    for level in 1..want_levels {
        let level = level as u8;
        if let Some(existing) = authored.iter().find(|lod| lod.level == level) {
            levels.push(existing.clone());
        } else {
            let simplified = simplify_lod(
                levels.last().expect("LOD0 exists"),
                level,
                grid_resolution_for_level(level),
            );
            levels.push(simplified);
        }
    }

    // Drop empty LODs (can happen on degenerate source geometry).
    levels.retain(|lod| !lod.indices.is_empty());
    if levels.is_empty() {
        return Err(PipelineError::Format(
            "all generated LODs are empty".into(),
        ));
    }
    levels[0].screen_ratio = 1.0;
    for lod in &mut levels {
        let needs_tangents = lod.vertices.iter().any(|v| {
            let len_sq = v.tangent[0] * v.tangent[0]
                + v.tangent[1] * v.tangent[1]
                + v.tangent[2] * v.tangent[2];
            !len_sq.is_finite() || len_sq < 1e-6
        });
        if needs_tangents {
            generate_tangents(&mut lod.vertices, &lod.indices);
        }
    }
    Ok(levels)
}

/// Creates an exact collision proxy, falling back to a box when the source is
/// too dense for an unmanaged trimesh.
pub fn collision_from_mesh(lod: &MeshLod, max_triangles: usize) -> CollisionProxy {
    let positions: Vec<[f32; 3]> = lod.vertices.iter().map(|vertex| vertex.position).collect();
    collision_from_geometry(&positions, &lod.indices, max_triangles)
}

pub fn collision_from_geometry(
    positions: &[[f32; 3]],
    indices: &[u32],
    max_triangles: usize,
) -> CollisionProxy {
    if indices.is_empty() {
        return CollisionProxy::None;
    }
    let (vertices, remapped) = weld_positions(positions, indices, 1e-4);
    if remapped.len() / 3 > max_triangles {
        let bounds = Bounds::from_points(vertices);
        let size = bounds.size();
        return CollisionProxy::Boxes(vec![CollisionBox {
            center: bounds.center(),
            half_extents: [size[0] * 0.5, size[1] * 0.5, size[2] * 0.5],
        }]);
    }
    CollisionProxy::Trimesh {
        vertices,
        indices: remapped,
    }
}

pub fn unindexed_to_mesh(vertices: Vec<MeshVertex>, indices: Vec<u32>) -> MeshLod {
    MeshLod {
        level: 0,
        screen_ratio: 1.0,
        vertices,
        indices,
        submeshes: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{CollisionProxy, MeshMaterial};
    use crate::demo::demo_crate;

    #[test]
    fn weld_merges_duplicates_and_drops_degenerate_triangles() {
        let vertices = vec![
            MeshVertex::new([0.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
            MeshVertex::new([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
            MeshVertex::new([0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
            MeshVertex::new([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        ];
        // Second triangle is degenerate after welding vertex 3 onto vertex 1.
        let indices = vec![0, 1, 2, 1, 3, 2];
        let (welded_vertices, welded_indices) = weld(&vertices, &indices, 1e-5);
        assert_eq!(welded_vertices.len(), 3);
        assert_eq!(welded_indices, vec![0, 1, 2]);
    }

    #[test]
    fn demo_lod_chain_is_valid_and_decreasing() {
        let asset = demo_crate(3, 1e-5).unwrap();
        let mut last_triangles = usize::MAX;
        for lod in &asset.lods {
            assert!(!lod.indices.is_empty());
            assert!(lod.triangle_count() <= last_triangles || lod.level == 0);
            last_triangles = lod.triangle_count();
        }
        assert!(asset.lods.len() >= 3);
        asset.validate().unwrap();
    }

    #[test]
    fn dense_collision_falls_back_to_box() {
        let asset = demo_crate(1, 1e-5).unwrap();
        let proxy = collision_from_mesh(&asset.lods[0], 1);
        assert!(matches!(proxy, CollisionProxy::Boxes(_)));
        assert_eq!(asset.materials.len(), 2);
        assert_eq!(asset.materials[0].name, "crate_wood");
        assert!(MeshMaterial::white("x").texture_paths().next().is_none());
    }
}
