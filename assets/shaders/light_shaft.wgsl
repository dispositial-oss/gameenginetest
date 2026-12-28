#import bevy_pbr::{
    forward_io::VertexOutput,
    mesh_view_bindings::{view, globals},
}

struct LightShaftUniform {
    color_intensity: vec4<f32>, // rgb = warm sunbeam tint, a = opacity
};

@group(2) @binding(0)
var<uniform> shaft: LightShaftUniform;

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let N = normalize(in.world_normal);
    let V = normalize(view.world_position.xyz - in.world_position.xyz);
    // Softly fade beam silhouettes so cylinder edges never appear sharp.
    let edge_fade = pow(abs(dot(N, V)), 2.2);
    // Vertical fade from top canopy down to canyon floor using UV.y.
    let v_fade = smoothstep(0.0, 0.25, in.uv.y) * smoothstep(1.0, 0.35, in.uv.y);
    // Gentle animated drifting dust-mote shimmer inside sunbeam.
    let drift = 0.78 + 0.22 * sin(in.uv.x * 18.8 + globals.time * 0.45 + in.uv.y * 6.0);
    let dist = length(view.world_position.xyz - in.world_position.xyz);
    let near_fade = smoothstep(4.0, 14.0, dist);
    let alpha = edge_fade * v_fade * drift * near_fade * shaft.color_intensity.a;
    return vec4<f32>(shaft.color_intensity.rgb * alpha, alpha);
}
