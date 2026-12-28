//! Command line front-end for the offline asset pipeline.
//!
//! ```text
//! fps_asset_pipeline import <model> --out <dir> [options]
//! fps_asset_pipeline cook   <model> --out <dir> [options]   (alias of import)
//! fps_asset_pipeline formats
//! fps_asset_pipeline bake <model.fpsmesh> --out <dir> [bake options]
//! fps_asset_pipeline demo --out <dir> [--lods 4]
//! fps_asset_pipeline inspect <model.fpsmesh>
//! fps_asset_pipeline validate <model.fpsmesh>
//! ```
//!
//! Build with `--features import-gltf` to enable model importers.

use fps_asset_pipeline::bake::{bake_lighting, BakeOptions};
use fps_asset_pipeline::demo::demo_crate;
use fps_asset_pipeline::format::{FpsMesh, PipelineError, Result};
use std::path::PathBuf;

fn main() {
    if let Err(err) = run() {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(command) = args.first().map(String::as_str) else {
        print_usage();
        return Ok(());
    };
    match command {
        "import" | "cook" => {
            #[cfg(feature = "import-gltf")]
            {
                import_command(&args[1..])
            }
            #[cfg(not(feature = "import-gltf"))]
            {
                let _ = &args;
                Err(PipelineError::Import(
                    "this binary was built without model importers; rebuild with `--features import-gltf`"
                        .into(),
                ))
            }
        }
        "formats" => {
            format_command(&args[1..])
        }
        "bake" => bake_command(&args[1..]),
        "demo" => demo_command(&args[1..]),
        "demo-pack" => demo_pack_command(&args[1..]),
        "inspect" => inspect_command(&args[1..]),
        "validate" => validate_command(&args[1..]),
        "help" | "-h" | "--help" => {
            print_usage();
            Ok(())
        }
        other => Err(PipelineError::Format(format!(
            "unknown command '{other}' (try `help`)"
        ))),
    }
}

fn print_usage() {
    println!(
        "fps_asset_pipeline {}\n\
         \n\
         USAGE:\n\
         \x20 import <model> --out <dir> [--lods N] [--no-orm] [--no-textures] [--no-weld] [--recompute-tangents] [--max-collision-tris N] [--ktx2]\n\
         \x20 cook   <model> --out <dir> [same options]   Alias of import\n\
         \x20 formats                              List supported 3D source formats\n\
         \x20 bake   <model.fpsmesh> --out <dir> [--samples N] [--ao-strength F] [--sky R,G,B] [--ground R,G,B]\n\
         \x20                                      [--sun X,Y,Z] [--sun-color R,G,B] [--in-place]\n\
         \x20 demo   --out <dir> [--lods N]        Generate the procedural demo crate\n\
         \x20 demo-pack --out <assets_dir> [--png] Generate textured v3 Pine Hollow prop & detail pack\n\
         \x20 inspect <model.fpsmesh>             Print asset summary and manifest JSON\n\
         \x20 validate <model.fpsmesh>            Verify format, tangents, sockets, baked data and submeshes\n\
         \n\
         Imported formats: glTF/GLB, OBJ+MTL, STL (ASCII/binary), PLY (ASCII/binary), three.js JSON,\n\
         and FBX/.blend via Blender (BLENDER_PATH or blender on PATH).\n\
         \n\
         Conventions:\n\
         \x20 Collision nodes: UCX_*, UBX_*, USP_*, UCP_*, COL_*, *_col\n\
         \x20 LOD nodes:       *_LOD0 .. *_LOD9 (missing levels are generated)\n\
         \x20 Socket nodes:    SOCKET_*, SOCK_*, ATT_* (world transform preserved)",
        env!("CARGO_PKG_VERSION")
    );
}

fn parse_flag(args: &[String], name: &str, default: usize) -> Result<usize> {
    if let Some(position) = args.iter().position(|arg| arg == name) {
        let value = args
            .get(position + 1)
            .ok_or_else(|| PipelineError::Format(format!("{name} requires a value")))?;
        value
            .parse::<usize>()
            .map_err(|_| PipelineError::Format(format!("{name}: invalid integer '{value}'")))
    } else {
        Ok(default)
    }
}

fn parse_f32_flag(args: &[String], name: &str, default: f32) -> Result<f32> {
    if let Some(position) = args.iter().position(|arg| arg == name) {
        let value = args
            .get(position + 1)
            .ok_or_else(|| PipelineError::Format(format!("{name} requires a value")))?;
        let parsed: f32 = value
            .parse()
            .map_err(|_| PipelineError::Format(format!("{name}: invalid number '{value}'")))?;
        if !parsed.is_finite() {
            return Err(PipelineError::Format(format!(
                "{name}: value must be finite"
            )));
        }
        Ok(parsed)
    } else {
        Ok(default)
    }
}

fn parse_rgb_flag(args: &[String], name: &str, default: [f32; 3]) -> Result<[f32; 3]> {
    let Some(position) = args.iter().position(|arg| arg == name) else {
        return Ok(default);
    };
    let raw = args
        .get(position + 1)
        .ok_or_else(|| PipelineError::Format(format!("{name} requires R,G,B")))?;
    let parts: Vec<&str> = raw.split(',').collect();
    if parts.len() != 3 {
        return Err(PipelineError::Format(format!(
            "{name}: expected R,G,B (got '{raw}')"
        )));
    }
    let mut out = [0.0f32; 3];
    for (axis, part) in parts.iter().enumerate() {
        let value: f32 = part
            .trim()
            .parse()
            .map_err(|_| PipelineError::Format(format!("{name}: invalid number '{part}'")))?;
        if !value.is_finite() {
            return Err(PipelineError::Format(format!(
                "{name}: values must be finite"
            )));
        }
        out[axis] = value;
    }
    Ok(out)
}

fn positionals(args: &[String]) -> Vec<&String> {
    // Flags with values that should not be mistaken for positional inputs.
    const VALUE_FLAGS: [&str; 11] = [
        "--out",
        "--lods",
        "--max-collision-tris",
        "--scale",
        "--samples",
        "--ao-strength",
        "--sky",
        "--ground",
        "--sun",
        "--sun-color",
        "--from",
    ];
    let mut out = Vec::new();
    let mut skip_next = false;
    for arg in args {
        if skip_next {
            skip_next = false;
            continue;
        }
        if VALUE_FLAGS.contains(&arg.as_str()) {
            skip_next = true;
            continue;
        }
        if arg.starts_with("--") {
            continue;
        }
        out.push(arg);
    }
    out
}

fn require_out(args: &[String]) -> Result<PathBuf> {
    args.iter()
        .position(|arg| arg == "--out")
        .and_then(|position| args.get(position + 1))
        .map(PathBuf::from)
        .ok_or_else(|| PipelineError::Format("missing required --out <dir>".into()))
}

fn print_summary(mesh: &FpsMesh) {
    let bounds = mesh.bounds;
    println!("asset      : {}", mesh.name);
    println!(
        "format     : v{} (loaded header v{}) | cook_options_hash {:016x}",
        fps_asset_pipeline::FORMAT_VERSION,
        mesh.format_version,
        mesh.cook_options_hash
    );
    println!(
        "bounds     : min({:.3}, {:.3}, {:.3}) max({:.3}, {:.3}, {:.3}) radius {:.3}m",
        bounds.min[0],
        bounds.min[1],
        bounds.min[2],
        bounds.max[0],
        bounds.max[1],
        bounds.max[2],
        bounds.radius()
    );
    println!(
        "source     : {} ({}) checksum {:016x}",
        mesh.source.source, mesh.source.importer, mesh.source.checksum
    );
    println!("materials  : {}", mesh.materials.len());
    for (index, material) in mesh.materials.iter().enumerate() {
        println!(
            "  [{index}] {} base=({:.2}, {:.2}, {:.2}, {:.2}) metallic={:.2} roughness={:.2} textures={}",
            material.name,
            material.base_color[0],
            material.base_color[1],
            material.base_color[2],
            material.base_color[3],
            material.metallic,
            material.roughness,
            material.texture_paths().count()
        );
    }
    println!("collision  : {}", mesh.collision.summary());
    println!("sockets    : {}", mesh.sockets.len());
    for socket in &mesh.sockets {
        println!(
            "  {} at ({:.3}, {:.3}, {:.3})",
            socket.name, socket.position[0], socket.position[1], socket.position[2]
        );
    }
    if let Some(baked) = &mesh.baked_lighting {
        let mean = baked.mean_irradiance();
        println!(
            "baked light: {} samples at LOD0 vertices | mean irradiance ({:.3}, {:.3}, {:.3}) | sun dir ({:.2}, {:.2}, {:.2})",
            baked.irradiance.len(),
            mean[0],
            mean[1],
            mean[2],
            baked.sun_direction[0],
            baked.sun_direction[1],
            baked.sun_direction[2]
        );
    } else {
        println!("baked light: none");
    }
    println!("lods       :");
    for lod in &mesh.lods {
        let first_tangent = lod
            .vertices
            .first()
            .map(|v| v.tangent)
            .unwrap_or([0.0; 4]);
        println!(
            "  LOD{}  {:>6} verts  {:>6} tris  screen_ratio {:.3}  submeshes {}  tangent0 ({:.2},{:.2},{:.2},{:.0})",
            lod.level,
            lod.vertices.len(),
            lod.triangle_count(),
            lod.screen_ratio,
            lod.submeshes.len(),
            first_tangent[0],
            first_tangent[1],
            first_tangent[2],
            first_tangent[3]
        );
    }
}

#[cfg(feature = "import-gltf")]
fn import_command(args: &[String]) -> Result<()> {
    use fps_asset_pipeline::formats_import::import_auto;
    use fps_asset_pipeline::gltf_import::ImportOptions;

    let inputs = positionals(args);
    let Some(input) = inputs.first() else {
        return Err(PipelineError::Format(
            "usage: import <model> --out <dir> [options]".into(),
        ));
    };
    let out_dir = require_out(args)?;
    let mut options = ImportOptions::default();
    options.min_lod_levels = parse_flag(args, "--lods", options.min_lod_levels)?.max(1);
    options.max_collision_triangles = parse_flag(
        args,
        "--max-collision-tris",
        options.max_collision_triangles,
    )?;
    options.pack_orm = !args.iter().any(|arg| arg == "--no-orm");
    options.copy_textures = !args.iter().any(|arg| arg == "--no-textures");
    options.ktx2 = args.iter().any(|arg| arg == "--ktx2");
    options.recompute_tangents = args.iter().any(|arg| arg == "--recompute-tangents");
    if args.iter().any(|arg| arg == "--no-weld") {
        options.weld_epsilon = 0.0;
    }

    let report = import_auto(&PathBuf::from(input), &out_dir, &options)?;
    for warning in &report.warnings {
        eprintln!("warning: {warning}");
    }
    print_summary(&report.mesh);
    println!("mesh       : {}", report.mesh_path.display());
    println!("manifest   : {}", report.manifest_path.display());
    Ok(())
}

fn format_command(args: &[String]) -> Result<()> {
    #[cfg(feature = "import-gltf")]
    {
        let _ = args;
        println!("Supported 3D source formats (auto-detected by import/cook):");
        for (name, extension, notes) in fps_asset_pipeline::formats_import::SUPPORTED_FORMATS {
            println!("  {name:<10} {extension:<16} {notes}");
        }
        println!(
            "Pipeline output: .fpsmesh v{} + .fpsmesh.json manifest; textures PNG or mipmapped KTX2 (--ktx2).",
            fps_asset_pipeline::FORMAT_VERSION
        );
        Ok(())
    }
    #[cfg(not(feature = "import-gltf"))]
    {
        let _ = args;
        Err(PipelineError::Import(
            "this binary was built without model importers; rebuild with `--features import-gltf`"
                .into(),
        ))
    }
}

fn bake_command(args: &[String]) -> Result<()> {
    let inputs = positionals(args);
    let Some(input) = inputs.first() else {
        return Err(PipelineError::Format(
            "usage: bake <model.fpsmesh> (--out <dir> | --in-place) [options]".into(),
        ));
    };
    let in_place = args.iter().any(|arg| arg == "--in-place");
    let out_dir = if in_place {
        PathBuf::from(input)
            .parent()
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."))
    } else {
        require_out(args)?
    };
    let mut options = BakeOptions::default();
    options.samples = parse_flag(args, "--samples", options.samples as usize)?.clamp(1, 256) as u32;
    options.ao_strength = parse_f32_flag(args, "--ao-strength", options.ao_strength)?;
    options.sky_color = parse_rgb_flag(args, "--sky", options.sky_color)?;
    options.ground_color = parse_rgb_flag(args, "--ground", options.ground_color)?;
    options.sun_direction = parse_rgb_flag(args, "--sun", options.sun_direction)?;
    options.sun_color = parse_rgb_flag(args, "--sun-color", options.sun_color)?;

    let mut mesh = FpsMesh::load(&PathBuf::from(input))?;
    let report = bake_lighting(&mut mesh, &options)?;
    let (mesh_path, manifest_path) = mesh.save(&out_dir)?;
    println!(
        "baked      : {} vertices, {} samples ({} rays) against {} triangles",
        report.vertices,
        report.samples,
        report.vertices as u64 * report.samples as u64,
        report.triangles
    );
    println!(
        "irradiance : mean ({:.3}, {:.3}, {:.3}) | luminance {:.3}..{}",
        report.mean_irradiance[0],
        report.mean_irradiance[1],
        report.mean_irradiance[2],
        report.min_luminance,
        if report.max_luminance.is_finite() {
            format!("{:.3}", report.max_luminance)
        } else {
            "n/a".to_string()
        }
    );
    print_summary(&mesh);
    println!("mesh       : {}", mesh_path.display());
    println!("manifest   : {}", manifest_path.display());
    Ok(())
}

fn demo_command(args: &[String]) -> Result<()> {
    let out_dir = require_out(args)?;
    let lods = parse_flag(args, "--lods", 4)?.max(1);
    let mesh = demo_crate(lods, 1e-5)?;
    let (mesh_path, manifest_path) = mesh.save(&out_dir)?;
    print_summary(&mesh);
    println!("mesh       : {}", mesh_path.display());
    println!("manifest   : {}", manifest_path.display());
    Ok(())
}

fn demo_pack_command(args: &[String]) -> Result<()> {
    #[cfg(feature = "import-gltf")]
    {
        let out_dir = require_out(args)?;
        let ktx2 = !args.iter().any(|arg| arg == "--png");
        let report = fps_asset_pipeline::asset_pack::build_pine_hollow_pack(&out_dir, ktx2)?;
        println!(
            "demo-pack  : {} textured v3 props + {} environment detail textures ({}) in {}",
            report.models.len(),
            report.environment_textures.len(),
            if ktx2 { "mipmapped KTX2" } else { "PNG" },
            out_dir.display()
        );
        for (name, path) in &report.models {
            println!("  model    : {name:<18} -> {}", path.display());
        }
        for path in &report.environment_textures {
            println!("  texture  : {}", path.display());
        }
        Ok(())
    }
    #[cfg(not(feature = "import-gltf"))]
    {
        let _ = args;
        Err(PipelineError::Import(
            "demo-pack requires image/KTX2 encoding; rebuild with `--features import-gltf`".into(),
        ))
    }
}

fn inspect_command(args: &[String]) -> Result<()> {
    let inputs = positionals(args);
    let Some(input) = inputs.first() else {
        return Err(PipelineError::Format(
            "usage: inspect <model.fpsmesh>".into(),
        ));
    };
    let mesh = FpsMesh::load(&PathBuf::from(input))?;
    print_summary(&mesh);
    let manifest = mesh.manifest();
    let json = serde_json::to_string_pretty(&manifest)
        .map_err(|err| PipelineError::Format(format!("manifest error: {err}")))?;
    println!("manifest   :\n{json}");
    Ok(())
}

fn validate_command(args: &[String]) -> Result<()> {
    let inputs = positionals(args);
    let Some(input) = inputs.first() else {
        return Err(PipelineError::Format(
            "usage: validate <model.fpsmesh>".into(),
        ));
    };
    let mesh = FpsMesh::load(&PathBuf::from(input))?;
    mesh.validate()?;
    println!(
        "OK: {} (v{}, {} LODs, {} materials, {} sockets, baked light {}, collision {})",
        input,
        mesh.format_version,
        mesh.lods.len(),
        mesh.materials.len(),
        mesh.sockets.len(),
        if mesh.baked_lighting.is_some() { "yes" } else { "no" },
        mesh.collision.summary()
    );
    Ok(())
}
