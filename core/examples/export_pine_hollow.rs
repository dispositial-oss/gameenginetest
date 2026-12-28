use fps_engine_core::map::MapDescriptor;
use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let out = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("assets/maps/pine_hollow.json"));
    let map = MapDescriptor::forest_home();
    map.validate().map_err(|e| format!("validation failed: {e}"))?;
    map.save_json(&out)
        .map_err(|e| format!("failed to write {}: {e}", out.display()))?;
    println!(
        "Exported '{}' -> {} ({} static boxes, {} props, {} targets, {} trees, {} rocks)",
        map.name,
        out.display(),
        map.static_boxes.len(),
        map.placed_props.len(),
        map.combat_targets.len(),
        map.trees.len(),
        map.rocks.len(),
    );
    Ok(())
}
