#import bevy_pbr::{
    forward_io::VertexOutput,
    mesh_view_bindings::{view, globals, lights, fog},
}

struct WaterUniform {
    refl_view_proj: mat4x4<f32>,
    params: vec4<f32>,        // x = water_level, y = wave_scale, z = refl_strength, w = caustics_strength
    shallow_color: vec4<f32>, // rgb
    deep_color: vec4<f32>,    // rgb
    foam_color: vec4<f32>,    // rgb
};

@group(2) @binding(0)
var<uniform> water: WaterUniform;
@group(2) @binding(1)
var reflection_texture: texture_2d<f32>;
@group(2) @binding(2)
var reflection_sampler: sampler;

fn wave_height(xz: vec2<f32>, t: f32) -> f32 {
    let w1 = sin(dot(xz, vec2<f32>(0.68, 0.42)) + t * 1.45) * 0.045;
    let w2 = sin(dot(xz, vec2<f32>(-0.34, 0.89)) + t * 1.92) * 0.032;
    let w3 = sin(dot(xz, vec2<f32>(1.55, -0.78)) + t * 2.65) * 0.015;
    let w4 = sin(dot(xz, vec2<f32>(-2.10, -1.35)) + t * 3.15) * 0.008;
    return (w1 + w2 + w3 + w4) * water.params.y;
}

fn water_normal(xz: vec2<f32>, t: f32) -> vec3<f32> {
    let e = 0.16;
    let hl = wave_height(xz - vec2<f32>(e, 0.0), t);
    let hr = wave_height(xz + vec2<f32>(e, 0.0), t);
    let hd = wave_height(xz - vec2<f32>(0.0, e), t);
    let hu = wave_height(xz + vec2<f32>(0.0, e), t);
    return normalize(vec3<f32>(hl - hr, 2.0 * e, hd - hu));
}

fn water_caustics(xz: vec2<f32>, t: f32) -> f32 {
    let p1 = xz * 0.55 + vec2<f32>(t * 0.35, -t * 0.24);
    let p2 = xz * 0.72 + vec2<f32>(-t * 0.29, t * 0.41);
    let w1 = sin(p1.x * 2.4 + sin(p1.y * 2.1 + t)) * cos(p1.y * 2.6 - sin(p1.x * 2.0 - t * 0.7));
    let w2 = sin(p2.x * 3.0 - cos(p2.y * 2.7 - t * 0.85)) * cos(p2.y * 2.2 + cos(p2.x * 2.5 + t));
    return pow(clamp(1.0 - abs(w1 + w2) * 0.65, 0.0, 1.0), 4.5);
}

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let wp = in.world_position.xyz;
    let t = globals.time;
    let V = normalize(view.world_position.xyz - wp);
    let dist = length(view.world_position.xyz - wp);

    // Distance-attenuated animated wave normal map (zero shimmer far away).
    let n_raw = water_normal(wp.xz, t);
    let ripple_fade = clamp(1.0 - dist / 240.0, 0.15, 1.0);
    let N = normalize(mix(vec3<f32>(0.0, 1.0, 0.0), n_raw, ripple_fade));

    var sun_dir = normalize(vec3<f32>(0.4, 0.65, -0.5));
    var sun_col = vec3<f32>(1.0, 0.92, 0.78);
    if (lights.n_directional_lights > 0u) {
        sun_dir = normalize(lights.directional_lights[0].direction_to_light);
        sun_col = lights.directional_lights[0].color.rgb * 0.00011;
    }

    // Planar reflection UV from mirror camera's exact view-projection matrix.
    let clip = water.refl_view_proj * vec4<f32>(wp.x, water.params.x, wp.z, 1.0);
    let ndc = clip.xy / max(clip.w, 0.0001);
    let base_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let distort = N.xz * (0.045 * ripple_fade);
    let refl_uv = clamp(base_uv + distort, vec2<f32>(0.002), vec2<f32>(0.998));
    let refl_rgb = textureSample(reflection_texture, reflection_sampler, refl_uv).rgb * water.params.z;

    // Physical Schlick Fresnel (F0 = 0.02 for clear water).
    let NoV = clamp(dot(N, V), 0.0, 1.0);
    let fresnel = 0.02 + 0.98 * pow(1.0 - NoV, 5.0);

    // Subtle animated surface caustics shimmer & depth tint.
    let caustic = water_caustics(wp.xz + N.xz * 1.4, t) * water.params.w;
    let body_rgb = mix(water.shallow_color.rgb, water.deep_color.rgb, clamp(fresnel * 0.8 + dist * 0.004, 0.0, 1.0))
        + vec3<f32>(0.22, 0.58, 0.56) * caustic * 0.45;

    // Crisp GGX-like sun sparkle lobe (triggers subtle HDR bloom on bright crests).
    let H = normalize(V + sun_dir);
    let NoH = clamp(dot(N, H), 0.0, 1.0);
    let spec_tight = pow(NoH, 320.0) * 3.8;
    let spec_broad = pow(NoH, 42.0) * 0.35;
    let spec_rgb = sun_col * (spec_tight + spec_broad);

    // Animated shore/wave foam hint on steep crests.
    let foam_mask = smoothstep(0.065, 0.14, abs(N.x) + abs(N.z)) * 0.25 * ripple_fade;

    var color = mix(body_rgb, refl_rgb, clamp(fresnel * 0.92 + 0.08, 0.0, 0.96)) + spec_rgb;
    color = mix(color, water.foam_color.rgb, foam_mask);

    // Height-based distance atmospheric fog matching terrain.
    let fog_start = fog.be.x;
    let fog_end = max(fog.be.y, fog_start + 1.0);
    let fog_lin = clamp((dist - fog_start) / (fog_end - fog_start), 0.0, 1.0);
    let view_dir = normalize(wp - view.world_position.xyz);
    let mie = pow(clamp(dot(view_dir, sun_dir), 0.0, 1.0), 10.0) * 0.4;
    let fog_rgb = fog.base_color.rgb + vec3<f32>(1.0, 0.84, 0.58) * mie;
    color = mix(color, fog_rgb, fog_lin);

    // Semi-transparent at steep downward angles so submerged rocks + riverbed caustics shine through.
    let alpha = clamp(mix(0.60, 0.96, fresnel) + foam_mask * 0.4 + fog_lin * 0.4, 0.55, 0.99);
    return vec4<f32>(color, alpha);
}
