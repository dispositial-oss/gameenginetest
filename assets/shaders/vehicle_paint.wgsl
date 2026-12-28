#import bevy_pbr::{
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing, alpha_discard},
    forward_io::{VertexOutput, FragmentOutput},
    mesh_view_bindings::lights,
}

struct VehiclePaintExt {
    rim_color: vec4<f32>, // rgb = sky/sun rim tint, a = Fresnel exponent
    params: vec4<f32>,    // x = rim_strength, y = clearcoat_boost, z = flake_scale, w = unused
};

@group(2) @binding(100)
var<uniform> ext: VehiclePaintExt;

fn hash31(p: vec3<f32>) -> f32 {
    return fract(sin(dot(p, vec3<f32>(127.1, 311.7, 74.7))) * 43758.5453123);
}

@fragment
fn fragment(
    in: VertexOutput,
    @builtin(front_facing) is_front: bool,
) -> FragmentOutput {
    var pbr_input = pbr_input_from_standard_material(in, is_front);
    pbr_input.material.base_color = alpha_discard(pbr_input.material, pbr_input.material.base_color);

    // Subtle procedural metallic clearcoat flake sparkle on painted truck panels.
    let flake = hash31(floor(in.world_position.xyz * ext.params.z));
    pbr_input.material.perceptual_roughness = clamp(
        pbr_input.material.perceptual_roughness + (flake - 0.5) * 0.04,
        0.10,
        0.95,
    );

    var out: FragmentOutput;
    out.color = apply_pbr_lighting(pbr_input);

    let N = normalize(pbr_input.N);
    let V = normalize(pbr_input.V);
    let NoV = clamp(dot(N, V), 0.0, 1.0);
    let fresnel = pow(1.0 - NoV, ext.rim_color.a);

    var sun_dir = normalize(vec3<f32>(0.4, 0.65, -0.5));
    if (lights.n_directional_lights > 0u) {
        sun_dir = normalize(lights.directional_lights[0].direction_to_light);
    }
    let H = normalize(V + sun_dir);
    let clearcoat = pow(clamp(dot(N, H), 0.0, 1.0), 96.0) * ext.params.y;
    let upward = clamp(N.y * 0.5 + 0.5, 0.15, 1.0);
    let rim_rgb = ext.rim_color.rgb * fresnel * upward * ext.params.x;

    let final_rgb = out.color.rgb + rim_rgb + vec3<f32>(1.0, 0.94, 0.85) * clearcoat;
    out.color = main_pass_post_lighting_processing(pbr_input, vec4<f32>(final_rgb, out.color.a));
    return out;
}
