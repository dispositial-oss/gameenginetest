#import bevy_pbr::{
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing, alpha_discard},
    forward_io::{VertexOutput, FragmentOutput},
    mesh_view_bindings::{view, lights, fog},
}

struct FoliageSssExt {
    sss_color: vec4<f32>, // rgb = warm leaf translucency tint, a = strength
    params: vec4<f32>,    // x = water_level, y = mist_density, z = rim_strength, w = wrap
};

@group(2) @binding(100)
var<uniform> ext: FoliageSssExt;

@fragment
fn fragment(
    in: VertexOutput,
    @builtin(front_facing) is_front: bool,
) -> FragmentOutput {
    var pbr_input = pbr_input_from_standard_material(in, is_front);
    pbr_input.material.base_color = alpha_discard(pbr_input.material, pbr_input.material.base_color);

    var out: FragmentOutput;
    out.color = apply_pbr_lighting(pbr_input);

    let wp = in.world_position.xyz;
    let N = normalize(pbr_input.N);
    let V = normalize(pbr_input.V);

    var sun_dir = normalize(vec3<f32>(0.4, 0.65, -0.5));
    if (lights.n_directional_lights > 0u) {
        sun_dir = normalize(lights.directional_lights[0].direction_to_light);
    }

    // Backlit subsurface scattering glow (cheap single-pass translucency for pine needles & birch leaves).
    let back_dot = clamp(dot(V, -sun_dir), 0.0, 1.0);
    let sss_phase = pow(back_dot, 2.8);
    let wrap = clamp((-dot(N, sun_dir) + ext.params.w) / (1.0 + ext.params.w), 0.0, 1.0);
    let sss = ext.sss_color.rgb * pbr_input.material.base_color.rgb * (sss_phase * 0.85 + wrap * 0.35) * ext.sss_color.a;

    // Grazing-angle Fresnel rim light catches golden sunlight along tree silhouettes.
    let rim = pow(1.0 - clamp(dot(N, V), 0.0, 1.0), 3.6);
    let rim_lit = clamp(dot(sun_dir, -V) * 0.5 + 0.5, 0.0, 1.0);
    let rim_rgb = vec3<f32>(0.98, 0.86, 0.58) * rim * rim_lit * ext.params.z;

    var rgb = out.color.rgb + sss + rim_rgb;

    // Valley height mist matching terrain shader.
    let cam_dist = length(wp - view.world_position.xyz);
    let height_factor = exp(-max(wp.y - ext.params.x, 0.0) * 0.065);
    let mist_alpha = (1.0 - exp(-cam_dist * ext.params.y)) * height_factor * 0.45;
    rgb = mix(rgb, fog.base_color.rgb, clamp(mist_alpha, 0.0, 0.65));

    out.color = main_pass_post_lighting_processing(pbr_input, vec4<f32>(rgb, out.color.a));
    return out;
}
