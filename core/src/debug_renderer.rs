//! # FPS Engine Core - Raw wgpu Debug Renderer
//!
//! This module provides a zero-allocation, single-pass wireframe and gizmo rendering
//! pipeline written natively for raw `wgpu`.
//!
//! It features a fixed-capacity vertex queue with strict overrun protection to prevent
//! runtime heap allocations, 16-byte aligned vertex structures for optimal SIMD transfers,
//! and precise wireframe generation algorithms for physics colliders, capsules, and raycasts.

use bevy_ecs::prelude::*;
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Quat, Vec3};

// =============================================================================
// WGSL SHADER SOURCE
// =============================================================================

const WGSL_SHADER: &str = r#"
struct Uniforms {
    view_proj: mat4x4<f32>,
};

@group(0) @binding(0)
var<uniform> uniforms: Uniforms;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) color: vec4<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn vs_main(model: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    out.clip_position = uniforms.view_proj * vec4<f32>(model.position, 1.0);
    out.color = model.color;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    return in.color;
}
"#;

// =============================================================================
// GPU VERTEX DEFINITIONS & UNIFORMS (16-Byte Aligned)
// =============================================================================

#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct DebugVertex {
    pub position: [f32; 3],
    pub padding: f32,
    pub color: [f32; 4],
}

#[repr(C, align(256))]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct CameraUniform {
    pub view_proj: [[f32; 4]; 4],
    pub _padding: [u32; 48],
}

// =============================================================================
// ZERO-ALLOCATION DEBUG RENDER QUEUE
// =============================================================================

pub const MAX_DEBUG_VERTICES: usize = 65536;

#[derive(Resource)]
pub struct DebugLineQueue {
    pub vertices: Vec<DebugVertex>,
    pub max_vertices: usize,
}

impl Default for DebugLineQueue {
    fn default() -> Self {
        Self {
            vertices: Vec::with_capacity(MAX_DEBUG_VERTICES),
            max_vertices: MAX_DEBUG_VERTICES,
        }
    }
}

impl DebugLineQueue {
    #[inline(always)]
    pub fn draw_line(&mut self, start: Vec3, end: Vec3, color: [f32; 4]) {
        if self.vertices.len() + 2 > self.max_vertices {
            return; // Gracefully truncate on buffer overrun
        }
        self.vertices.push(DebugVertex {
            position: [start.x, start.y, start.z],
            padding: 0.0,
            color,
        });
        self.vertices.push(DebugVertex {
            position: [end.x, end.y, end.z],
            padding: 0.0,
            color,
        });
    }

    pub fn draw_aabb(&mut self, min: Vec3, max: Vec3, color: [f32; 4]) {
        let corners = [
            Vec3::new(min.x, min.y, min.z),
            Vec3::new(max.x, min.y, min.z),
            Vec3::new(max.x, max.y, min.z),
            Vec3::new(min.x, max.y, min.z),
            Vec3::new(min.x, min.y, max.z),
            Vec3::new(max.x, min.y, max.z),
            Vec3::new(max.x, max.y, max.z),
            Vec3::new(min.x, max.y, max.z),
        ];

        let edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ];

        for &(u, v) in &edges {
            self.draw_line(corners[u], corners[v], color);
        }
    }

    pub fn draw_obb(&mut self, center: Vec3, half_extents: Vec3, rotation: Quat, color: [f32; 4]) {
        let local_corners = [
            Vec3::new(-half_extents.x, -half_extents.y, -half_extents.z),
            Vec3::new(half_extents.x, -half_extents.y, -half_extents.z),
            Vec3::new(half_extents.x, half_extents.y, -half_extents.z),
            Vec3::new(-half_extents.x, half_extents.y, -half_extents.z),
            Vec3::new(-half_extents.x, -half_extents.y, half_extents.z),
            Vec3::new(half_extents.x, -half_extents.y, half_extents.z),
            Vec3::new(half_extents.x, half_extents.y, half_extents.z),
            Vec3::new(-half_extents.x, half_extents.y, half_extents.z),
        ];

        let mut world_corners = [Vec3::ZERO; 8];
        for i in 0..8 {
            world_corners[i] = center + rotation * local_corners[i];
        }

        let edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ];

        for &(u, v) in &edges {
            self.draw_line(world_corners[u], world_corners[v], color);
        }
    }

    pub fn draw_sphere(&mut self, center: Vec3, radius: f32, color: [f32; 4]) {
        let segments = 16;
        let step = std::f32::consts::TAU / segments as f32;

        for i in 0..segments {
            let theta1 = i as f32 * step;
            let theta2 = (i + 1) as f32 * step;
            let p1 = center + Vec3::new(theta1.cos() * radius, theta1.sin() * radius, 0.0);
            let p2 = center + Vec3::new(theta2.cos() * radius, theta2.sin() * radius, 0.0);
            self.draw_line(p1, p2, color);
        }

        for i in 0..segments {
            let theta1 = i as f32 * step;
            let theta2 = (i + 1) as f32 * step;
            let p1 = center + Vec3::new(theta1.cos() * radius, 0.0, theta1.sin() * radius);
            let p2 = center + Vec3::new(theta2.cos() * radius, 0.0, theta2.sin() * radius);
            self.draw_line(p1, p2, color);
        }

        for i in 0..segments {
            let theta1 = i as f32 * step;
            let theta2 = (i + 1) as f32 * step;
            let p1 = center + Vec3::new(0.0, theta1.cos() * radius, theta1.sin() * radius);
            let p2 = center + Vec3::new(0.0, theta2.cos() * radius, theta2.sin() * radius);
            self.draw_line(p1, p2, color);
        }
    }

    pub fn draw_capsule(&mut self, pos: Vec3, half_height: f32, radius: f32, rotation: Quat, color: [f32; 4]) {
        let up = rotation * Vec3::Y;
        let right = rotation * Vec3::X;
        let forward = rotation * Vec3::Z;

        let top_center = pos + up * half_height;
        let bottom_center = pos - up * half_height;

        let segments = 16;
        let step = std::f32::consts::TAU / segments as f32;

        for i in 0..segments {
            let theta1 = i as f32 * step;
            let theta2 = (i + 1) as f32 * step;

            let p1_top = top_center + (right * theta1.cos() + forward * theta1.sin()) * radius;
            let p2_top = top_center + (right * theta2.cos() + forward * theta2.sin()) * radius;
            self.draw_line(p1_top, p2_top, color);

            let p1_bot = bottom_center + (right * theta1.cos() + forward * theta1.sin()) * radius;
            let p2_bot = bottom_center + (right * theta2.cos() + forward * theta2.sin()) * radius;
            self.draw_line(p1_bot, p2_bot, color);
        }

        self.draw_line(top_center + right * radius, bottom_center + right * radius, color);
        self.draw_line(top_center - right * radius, bottom_center - right * radius, color);
        self.draw_line(top_center + forward * radius, bottom_center + forward * radius, color);
        self.draw_line(top_center - forward * radius, bottom_center - forward * radius, color);

        for i in 0..(segments / 2) {
            let theta1 = i as f32 * step - std::f32::consts::FRAC_PI_2;
            let theta2 = (i + 1) as f32 * step - std::f32::consts::FRAC_PI_2;

            let p1_arc1 = top_center + (right * theta1.cos() + up * theta1.sin()) * radius;
            let p2_arc1 = top_center + (right * theta2.cos() + up * theta2.sin()) * radius;
            self.draw_line(p1_arc1, p2_arc1, color);

            let p1_arc2 = top_center + (forward * theta1.cos() + up * theta1.sin()) * radius;
            let p2_arc2 = top_center + (forward * theta2.cos() + up * theta2.sin()) * radius;
            self.draw_line(p1_arc2, p2_arc2, color);

            let p1_arc1_b = bottom_center + (right * theta1.cos() - up * theta1.sin()) * radius;
            let p2_arc1_b = bottom_center + (right * theta2.cos() - up * theta2.sin()) * radius;
            self.draw_line(p1_arc1_b, p2_arc1_b, color);

            let p1_arc2_b = bottom_center + (forward * theta1.cos() - up * theta1.sin()) * radius;
            let p2_arc2_b = bottom_center + (forward * theta2.cos() - up * theta2.sin()) * radius;
            self.draw_line(p1_arc2_b, p2_arc2_b, color);
        }
    }
}

// =============================================================================
// WGPU PIPELINE CONTAINER & PASSTHROUGH RENDERING
// =============================================================================

#[derive(Resource)]
pub struct DebugRendererPipeline {
    pub pipeline: wgpu::RenderPipeline,
    pub vertex_buffer: wgpu::Buffer,
    pub uniform_buffer: wgpu::Buffer,
    pub bind_group: wgpu::BindGroup,
}

impl DebugRendererPipeline {
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Debug Uniform Buffer"),
            size: std::mem::size_of::<CameraUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Debug Bind Group Layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Debug Bind Group"),
            layout: &bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Debug Shader"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(WGSL_SHADER)),
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Debug Pipeline Layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Debug Wireframe Render Pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader_module,
                entry_point: "vs_main",
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<DebugVertex>() as wgpu::BufferAddress,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x3,
                            offset: 0,
                            shader_location: 0,
                        },
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x4,
                            offset: 16, // Skip position (12 bytes) + padding (4 bytes)
                            shader_location: 1,
                        },
                    ],
                }],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader_module,
                entry_point: "fs_main",
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
        });

        let vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Debug Vertex Ring Buffer"),
            size: (MAX_DEBUG_VERTICES * std::mem::size_of::<DebugVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            pipeline,
            vertex_buffer,
            uniform_buffer,
            bind_group,
        }
    }

    /// Renders all queued line geometry in a single, non-allocating draw call.
    pub fn render<'a>(
        &'a self,
        render_pass: &mut wgpu::RenderPass<'a>,
        queue: &wgpu::Queue,
        line_queue: &'a mut DebugLineQueue,
        view_proj: Mat4,
    ) {
        if line_queue.vertices.is_empty() {
            return;
        }

        // Update camera matrices
        let uniform_data = CameraUniform {
            view_proj: view_proj.to_cols_array_2d(),
            _padding: [0; 48],
        };
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniform_data));

        // Upload line vertices
        let raw_bytes = bytemuck::cast_slice(&line_queue.vertices);
        queue.write_buffer(&self.vertex_buffer, 0, raw_bytes);

        // Bind pipeline assets and draw
        render_pass.set_pipeline(&self.pipeline);
        render_pass.set_bind_group(0, &self.bind_group, &[]);
        render_pass.set_vertex_buffer(0, self.vertex_buffer.slice(0..(raw_bytes.len() as u64)));
        render_pass.draw(0..line_queue.vertices.len() as u32, 0..1);

        // Clear queue for next frame to prevent buffer expansion
        line_queue.vertices.clear();
    }
}
