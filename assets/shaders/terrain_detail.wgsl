#import bevy_pbr::{
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing, alpha_discard},
    forward_io::{VertexOutput, FragmentOutput},
    mesh_view_bindings::{view, globals, lights, fog},
}

struct TerrainExt {
    water_params: vec4<f32>, // x = water_level, y = caustics_strength, z = wet_band, w = mist_density
    mud_zone_0: vec4<f32>,   // xy = center xz, z = radius, w = strength
    mud_zone_1: vec4<f32>,   // xy = center xz, z = radius, w = strength
};

@group(2) @binding(100)
var<uniform> ext: TerrainExt;

fn hash21(p: vec2<f32>) -> f32 {
    let h = dot(p, vec2<f32>(127.1, 311.7));
    return fract(sin(h) * 43758.5453123);
}

fn value_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(hash21(i + vec2<f32>(0.0, 0.0)), hash21(i + vec2<f32>(1.0, 0.0)), u.x),
        mix(hash21(i + vec2<f32>(0.0, 1.0)), hash21(i + vec2<f32>(1.0, 1.0)), u.x),
        u.y,
    );
}

fn fbm3(p: vec2<f32>) -> f32 {
    var v = 0.0;
    var a = 0.5;
    var q = p;
    let rot = mat2x2<f32>(0.80, -0.60, 0.60, 0.80);
    for (var i = 0; i < 3; i = i + 1) {
        v += a * value_noise(q);
        q = rot * q * 2.07;
        a *= 0.5;
    }
    return v;
}

// Dual-layer animated interference caustics for shallow submerged riverbed.
fn water_caustics(xz: vec2<f32>, t: f32) -> f32 {
    let p1 = xz * 0.48 + vec2<f32>(t * 0.32, -t * 0.21);
    let p2 = xz * 0.61 + vec2<f32>(-t * 0.26, t * 0.37);
    let w1 = sin(p1.x * 2.7 + sin(p1.y * 2.3 + t)) * cos(p1.y * 2.5 - sin(p1.x * 2.1 - t * 0.7));
    let w2 = sin(p2.x * 3.1 - cos(p2.y * 2.8 - t * 0.8)) * cos(p2.y * 2.4 + cos(p2.x * 2.6 + t));
    let ridge = 1.0 - abs(w1 + w2) * 0.62;
    return pow(clamp(ridge, 0.0, 1.0), 4.0);
}

@fragment
fn fragment(
    in: VertexOutput,
    @builtin(front_facing) is_front: bool,
) -> FragmentOutput {
    var pbr_input = pbr_input_from_standard_material(in, is_front);
    pbr_input.material.base_color = alpha_discard(pbr_input.material, pbr_input.material.base_color);

    let wp = in.world_position.xyz;
    let water_level = ext.water_params.x;
    let wet_band = ext.water_params.z;

    // 1. Multi-scale procedural world-space noise breaks tiling across 320m canyon.
    let macro_n = fbm3(wp.xz * 0.045);
    let micro_n = value_noise(wp.xz * 1.45) * 0.6 + value_noise(wp.xz * 3.6) * 0.4;
    let variation = mix(0.84, 1.14, macro_n) * mix(0.90, 1.09, micro_n);
    var base_rgb = pbr_input.material.base_color.rgb * variation;

    // Subtle steep-cliff granite stratification using world Y and slope normal.
    let slope = 1.0 - clamp(pbr_input.world_normal.y, 0.0, 1.0);
    let cliff_mask = smoothstep(0.24, 0.50, slope);
    let strata = 0.82 + 0.18 * sin(wp.y * 2.8 + macro_n * 4.5);
    let cliff_col = vec3<f32>(0.24, 0.22, 0.20) * strata;
    base_rgb = mix(base_rgb, cliff_col, cliff_mask * 0.65);

    // 2. Mud bog & wet shoreline roughness/albedo response.
    let dm0 = length(wp.xz - ext.mud_zone_0.xy);
    let dm1 = length(wp.xz - ext.mud_zone_1.xy);
    let mud0 = (1.0 - smoothstep(ext.mud_zone_0.z * 0.55, ext.mud_zone_0.z, dm0)) * ext.mud_zone_0.w;
    let mud1 = (1.0 - smoothstep(ext.mud_zone_1.z * 0.55, ext.mud_zone_1.z, dm1)) * ext.mud_zone_1.w;
    let puddle_n = smoothstep(0.42, 0.72, fbm3(wp.xz * 0.22 + vec2<f32>(4.2, -1.7)));
    let mud_wet = clamp((mud0 + mud1) * (0.55 + 0.45 * puddle_n), 0.0, 1.0);

    let above_water = wp.y - water_level;
    let shore_wet = 1.0 - smoothstep(0.0, wet_band, above_water);
    let wetness = clamp(max(shore_wet, mud_wet), 0.0, 1.0);

    // Darken wet soil/gravel/mud physically and drop perceptual roughness so wet ruts gleam.
    let mud_tint = vec3<f32>(0.11, 0.08, 0.055);
    base_rgb = mix(base_rgb, mud_tint, mud_wet * 0.65);
    base_rgb = base_rgb * mix(1.0, 0.56, wetness);
    pbr_input.material.perceptual_roughness = mix(
        pbr_input.material.perceptual_roughness,
        0.13,
        wetness * 0.85,
    );
    pbr_input.material.base_color = vec4<f32>(base_rgb, pbr_input.material.base_color.a);

    // Standard PBR lighting (with soft PCF directional shadows + SSAO + point/spot lights).
    var out: FragmentOutput;
    out.color = apply_pbr_lighting(pbr_input);

    // 3. Projected underwater water caustics on submerged riverbed & creek ford.
    if (wp.y < water_level && ext.water_params.y > 0.0) {
        let depth = water_level - wp.y;
        let caustic_fade = smoothstep(0.0, 0.28, depth) * exp(-depth * 0.38);
        let up_facing = clamp(pbr_input.world_normal.y, 0.0, 1.0);
        let c = water_caustics(wp.xz, globals.time);
        let sun_col = vec3<f32>(1.0, 0.94, 0.80);
        let underwater_tint = mix(vec3<f32>(1.0), vec3<f32>(0.24, 0.52, 0.56), clamp(depth * 0.34, 0.0, 0.82));
        out.color = vec4<f32>(
            out.color.rgb * underwater_tint + sun_col * c * caustic_fade * up_facing * ext.water_params.y,
            out.color.a,
        );
    }

    // 4. Height-based valley mist (complements Bevy distance fog with low canyon haze).
    let cam_dist = length(wp - view.world_position.xyz);
    let height_factor = exp(-max(wp.y - water_level, 0.0) * 0.065);
    let mist_alpha = (1.0 - exp(-cam_dist * ext.water_params.w)) * height_factor * 0.52;
    let view_dir = normalize(wp - view.world_position.xyz);
    var sun_dir = normalize(vec3<f32>(0.4, 0.65, -0.5));
    if (lights.n_directional_lights > 0u) {
        sun_dir = normalize(lights.directional_lights[0].direction_to_light);
    }
    let mie = pow(clamp(dot(view_dir, sun_dir), 0.0, 1.0), 8.0) * 0.45;
    let mist_color = fog.base_color.rgb + vec3<f32>(1.0, 0.82, 0.55) * mie;
    out.color = vec4<f32>(mix(out.color.rgb, mist_color, clamp(mist_alpha, 0.0, 0.72)), out.color.a);

    out.color = main_pass_post_lighting_processing(pbr_input, out.color);
    return out;
}
