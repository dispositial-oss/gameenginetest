//! Always-working gameplay HUD for both Offroad Driving mode (default) and
//! preserved FPS mode.
//!
//! Render-only presentation layer: reads simulation resources/components
//! (`VehicleState`/`VehicleCourse` or `Health`/`WeaponInventory`/`CombatScore`)
//! and never writes simulation state.

use bevy::prelude::*;
use fps_engine_core::{
    combat::{CombatScore, CombatTarget, GlobalHitValidationQueue, HitRecord},
    vehicle::{LocalVehicle, VehicleCourse, VehicleState, WheelSurface},
    Health, LocalPlayer, WeaponInventory,
};

use crate::{DrivingMode, EngineMode};

#[derive(Resource, Clone, Copy)]
pub struct HudConfig {
    pub editor_launch: bool,
}

#[derive(Resource, Default)]
struct HudFeedback {
    last_hit_tick: Option<u64>,
    flash_until_seconds: f32,
    label: &'static str,
    headshot: bool,
    killed: bool,
}

#[derive(Component)]
struct ModeLabel;
#[derive(Component)]
struct HelpLabel;
#[derive(Component)]
struct Crosshair;
#[derive(Component)]
struct FpsHudPanel;
#[derive(Component)]
struct StatusLabel;
#[derive(Component)]
struct HitFeedbackLabel;

#[derive(Component)]
struct DrivingHudPanel;
#[derive(Component)]
struct SpeedLabel;
#[derive(Component)]
struct GearLabel;
#[derive(Component)]
struct RaceLabel;
#[derive(Component)]
struct SurfaceBadge;
#[derive(Component)]
struct RpmBarFill;
#[derive(Component)]
struct NitroBarFill;

pub struct HudPlugin {
    pub editor_launch: bool,
}

impl Plugin for HudPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(HudConfig {
            editor_launch: self.editor_launch,
        })
        .init_resource::<HudFeedback>()
        .add_systems(Startup, spawn_hud)
        .add_systems(
            Update,
            (
                sys_update_hud,
                sys_update_driving_hud,
                sys_update_gameplay_hud,
                sys_update_target_visibility,
                sys_update_crosshair,
            )
                .chain(),
        );
    }
}

fn spawn_hud(mut commands: Commands, engine_mode: Res<EngineMode>, driving: Res<DrivingMode>) {
    let show_driving = driving.0 && *engine_mode == EngineMode::GameMode;
    let show_fps = !driving.0 && *engine_mode == EngineMode::GameMode;

    commands
        .spawn(NodeBundle {
            style: Style {
                position_type: PositionType::Absolute,
                width: Val::Percent(100.0),
                height: Val::Percent(100.0),
                ..default()
            },
            ..default()
        })
        .with_children(|root| {
            // Top-left mode & controls strip
            root.spawn(NodeBundle {
                style: Style {
                    position_type: PositionType::Absolute,
                    left: Val::Px(16.0),
                    top: Val::Px(14.0),
                    padding: UiRect::axes(Val::Px(12.0), Val::Px(8.0)),
                    flex_direction: FlexDirection::Column,
                    row_gap: Val::Px(4.0),
                    ..default()
                },
                background_color: BackgroundColor(Color::rgba(0.02, 0.03, 0.04, 0.58)),
                ..default()
            })
            .with_children(|panel| {
                panel.spawn((
                    TextBundle::from_section(
                        "DRIVE",
                        TextStyle {
                            font_size: 18.0,
                            color: Color::rgb(0.98, 0.72, 0.30),
                            ..default()
                        },
                    ),
                    ModeLabel,
                ));
                panel.spawn((
                    TextBundle::from_section(
                        "",
                        TextStyle {
                            font_size: 13.0,
                            color: Color::rgb(0.88, 0.91, 0.96),
                            ..default()
                        },
                    ),
                    HelpLabel,
                ));
            });

            // Offroad Driving telemetry cluster (bottom-left + bottom-right)
            root.spawn((
                NodeBundle {
                    style: Style {
                        position_type: PositionType::Absolute,
                        left: Val::Px(16.0),
                        bottom: Val::Px(16.0),
                        width: Val::Px(290.0),
                        padding: UiRect::axes(Val::Px(14.0), Val::Px(10.0)),
                        flex_direction: FlexDirection::Column,
                        row_gap: Val::Px(6.0),
                        ..default()
                    },
                    background_color: BackgroundColor(Color::rgba(0.02, 0.03, 0.05, 0.68)),
                    visibility: if show_driving {
                        Visibility::Visible
                    } else {
                        Visibility::Hidden
                    },
                    ..default()
                },
                DrivingHudPanel,
            ))
            .with_children(|panel| {
                panel
                    .spawn(NodeBundle {
                        style: Style {
                            flex_direction: FlexDirection::Row,
                            align_items: AlignItems::Baseline,
                            justify_content: JustifyContent::SpaceBetween,
                            ..default()
                        },
                        ..default()
                    })
                    .with_children(|row| {
                        row.spawn((
                            TextBundle::from_section(
                                "0 KM/H",
                                TextStyle {
                                    font_size: 28.0,
                                    color: Color::rgb(0.96, 0.97, 0.98),
                                    ..default()
                                },
                            ),
                            SpeedLabel,
                        ));
                        row.spawn((
                            TextBundle::from_section(
                                "G1",
                                TextStyle {
                                    font_size: 22.0,
                                    color: Color::rgb(1.0, 0.68, 0.18),
                                    ..default()
                                },
                            ),
                            GearLabel,
                        ));
                        row.spawn((
                            TextBundle::from_section(
                                "DIRT",
                                TextStyle {
                                    font_size: 13.0,
                                    color: Color::rgb(0.75, 0.88, 0.65),
                                    ..default()
                                },
                            ),
                            SurfaceBadge,
                        ));
                    });

                // RPM gauge bar
                panel
                    .spawn(NodeBundle {
                        style: Style {
                            width: Val::Percent(100.0),
                            height: Val::Px(7.0),
                            ..default()
                        },
                        background_color: BackgroundColor(Color::rgba(0.16, 0.18, 0.22, 0.9)),
                        ..default()
                    })
                    .with_children(|track| {
                        track.spawn((
                            NodeBundle {
                                style: Style {
                                    width: Val::Percent(15.0),
                                    height: Val::Percent(100.0),
                                    ..default()
                                },
                                background_color: BackgroundColor(Color::rgb(0.95, 0.62, 0.18)),
                                ..default()
                            },
                            RpmBarFill,
                        ));
                    });

                // Nitro gauge bar
                panel
                    .spawn(NodeBundle {
                        style: Style {
                            width: Val::Percent(100.0),
                            height: Val::Px(9.0),
                            ..default()
                        },
                        background_color: BackgroundColor(Color::rgba(0.12, 0.18, 0.24, 0.92)),
                        ..default()
                    })
                    .with_children(|track| {
                        track.spawn((
                            NodeBundle {
                                style: Style {
                                    width: Val::Percent(100.0),
                                    height: Val::Percent(100.0),
                                    ..default()
                                },
                                background_color: BackgroundColor(Color::rgb(0.20, 0.78, 1.0)),
                                ..default()
                            },
                            NitroBarFill,
                        ));
                    });

                panel.spawn((
                    TextBundle::from_section(
                        "LAP 1  |  CP 0 / 8  |  00:00.0",
                        TextStyle {
                            font_size: 13.0,
                            color: Color::rgb(0.86, 0.90, 0.94),
                            ..default()
                        },
                    ),
                    RaceLabel,
                ));
            });

            // Preserved FPS HUD panel
            root.spawn((
                NodeBundle {
                    style: Style {
                        position_type: PositionType::Absolute,
                        left: Val::Px(16.0),
                        bottom: Val::Px(16.0),
                        padding: UiRect::axes(Val::Px(12.0), Val::Px(8.0)),
                        flex_direction: FlexDirection::Column,
                        row_gap: Val::Px(4.0),
                        ..default()
                    },
                    background_color: BackgroundColor(Color::rgba(0.02, 0.03, 0.04, 0.62)),
                    visibility: if show_fps {
                        Visibility::Visible
                    } else {
                        Visibility::Hidden
                    },
                    ..default()
                },
                FpsHudPanel,
            ))
            .with_children(|panel| {
                panel.spawn((
                    TextBundle::from_section(
                        "",
                        TextStyle {
                            font_size: 16.0,
                            color: Color::rgb(0.95, 0.96, 0.94),
                            ..default()
                        },
                    ),
                    StatusLabel,
                ));
                panel.spawn((
                    TextBundle::from_section(
                        "",
                        TextStyle {
                            font_size: 14.0,
                            color: Color::rgb(1.0, 0.78, 0.25),
                            ..default()
                        },
                    ),
                    HitFeedbackLabel,
                ));
            });

            root.spawn((
                NodeBundle {
                    style: Style {
                        position_type: PositionType::Absolute,
                        left: Val::Percent(50.0),
                        top: Val::Percent(50.0),
                        width: Val::Px(5.0),
                        height: Val::Px(5.0),
                        margin: UiRect {
                            left: Val::Px(-2.5),
                            top: Val::Px(-2.5),
                            ..default()
                        },
                        ..default()
                    },
                    background_color: BackgroundColor(Color::rgba(1.0, 1.0, 1.0, 0.72)),
                    visibility: if show_fps {
                        Visibility::Visible
                    } else {
                        Visibility::Hidden
                    },
                    ..default()
                },
                Crosshair,
            ));
        });
}

fn sys_update_hud(
    engine_mode: Res<EngineMode>,
    driving: Res<DrivingMode>,
    config: Res<HudConfig>,
    mut mode_label: Query<&mut Text, (With<ModeLabel>, Without<HelpLabel>)>,
    mut help_label: Query<&mut Text, (With<HelpLabel>, Without<ModeLabel>)>,
) {
    let Ok(mut mode_text) = mode_label.get_single_mut() else {
        return;
    };
    let Ok(mut help_text) = help_label.get_single_mut() else {
        return;
    };

    let (mode, help, color) = match (*engine_mode, driving.0) {
        (EngineMode::GameMode, true) => (
            "OFFROAD 4x4",
            "WASD/Arrows drive | Shift NITRO | Space handbrake | C camera | L lights | R reset | F2 graphics | Tab free-cam",
            Color::rgb(1.0, 0.56, 0.20),
        ),
        (EngineMode::GameMode, false) => (
            "PLAY",
            "WASD move | Shift sprint | Ctrl crouch/slide | Space jump | LMB fire | RMB ADS | R reload | Q/E swap | Tab editor | Esc cursor",
            Color::rgb(0.98, 0.72, 0.30),
        ),
        (EngineMode::DevMode, true) if config.editor_launch => (
            "EDITOR",
            "WASD fly | RMB look | Q/E down/up | Shift fast | F frame lake | R reset | F2 graphics | Tab drive",
            Color::rgb(0.40, 0.82, 1.0),
        ),
        (EngineMode::DevMode, _) if config.editor_launch => (
            "EDITOR",
            "WASD fly | RMB look | Q/E down/up | Shift fast | F frame cabin | Tab play",
            Color::rgb(0.40, 0.82, 1.0),
        ),
        (EngineMode::DevMode, true) => (
            "DEV CAMERA",
            "WASD fly | RMB look | Q/E down/up | Shift fast | Tab drive",
            Color::rgb(0.40, 0.82, 1.0),
        ),
        (EngineMode::DevMode, false) => (
            "DEV CAMERA",
            "WASD fly | RMB look | Q/E down/up | Shift fast | Tab play",
            Color::rgb(0.40, 0.82, 1.0),
        ),
    };

    if mode_text.sections[0].value != mode {
        mode_text.sections[0].value = mode.to_string();
        mode_text.sections[0].style.color = color;
    }
    if help_text.sections[0].value != help {
        help_text.sections[0].value = help.to_string();
    }
}

#[allow(clippy::too_many_arguments)]
fn sys_update_driving_hud(
    engine_mode: Res<EngineMode>,
    driving: Res<DrivingMode>,
    course: Option<Res<VehicleCourse>>,
    vehicle: Query<&VehicleState, With<LocalVehicle>>,
    mut panel: Query<&mut Visibility, With<DrivingHudPanel>>,
    mut speed_q: Query<&mut Text, (With<SpeedLabel>, Without<GearLabel>, Without<RaceLabel>, Without<SurfaceBadge>)>,
    mut gear_q: Query<&mut Text, (With<GearLabel>, Without<SpeedLabel>, Without<RaceLabel>, Without<SurfaceBadge>)>,
    mut race_q: Query<&mut Text, (With<RaceLabel>, Without<SpeedLabel>, Without<GearLabel>, Without<SurfaceBadge>)>,
    mut surface_q: Query<&mut Text, (With<SurfaceBadge>, Without<SpeedLabel>, Without<GearLabel>, Without<RaceLabel>)>,
    mut rpm_bar: Query<(&mut Style, &mut BackgroundColor), (With<RpmBarFill>, Without<NitroBarFill>)>,
    mut nitro_bar: Query<(&mut Style, &mut BackgroundColor), (With<NitroBarFill>, Without<RpmBarFill>)>,
) {
    let show = driving.0 && *engine_mode == EngineMode::GameMode;
    for mut v in &mut panel {
        let desired = if show {
            Visibility::Visible
        } else {
            Visibility::Hidden
        };
        if *v != desired {
            *v = desired;
        }
    }
    if !show {
        return;
    }
    let Ok(state) = vehicle.get_single() else {
        return;
    };

    let kmh = (state.speed_mps * 3.6).round() as i32;
    if let Ok(mut text) = speed_q.get_single_mut() {
        let next = format!("{kmh} KM/H");
        if text.sections[0].value != next {
            text.sections[0].value = next;
        }
    }
    if let Ok(mut text) = gear_q.get_single_mut() {
        let next = if state.gear < 0 {
            "R".to_string()
        } else {
            format!("G{}", state.gear)
        };
        if text.sections[0].value != next {
            text.sections[0].value = next;
        }
    }
    if let Ok(mut text) = surface_q.get_single_mut() {
        let (label, col) = match state.dominant_surface {
            WheelSurface::Air => ("AIR", Color::rgb(0.95, 0.85, 0.35)),
            WheelSurface::Water => ("WATER", Color::rgb(0.32, 0.88, 1.0)),
            WheelSurface::Mud => ("MUD", Color::rgb(0.76, 0.56, 0.38)),
            WheelSurface::Gravel => ("GRAVEL", Color::rgb(0.84, 0.80, 0.68)),
            WheelSurface::Rock => ("ROCK", Color::rgb(0.72, 0.74, 0.78)),
            WheelSurface::Wood => ("WOOD", Color::rgb(0.86, 0.68, 0.44)),
            WheelSurface::Dirt => ("DIRT", Color::rgb(0.75, 0.88, 0.65)),
        };
        if text.sections[0].value != label {
            text.sections[0].value = label.to_string();
            text.sections[0].style.color = col;
        }
    }
    if let Ok((mut style, mut bg)) = rpm_bar.get_single_mut() {
        let pct = (state.rpm / 7400.0 * 100.0).clamp(6.0, 100.0);
        style.width = Val::Percent(pct);
        bg.0 = if pct > 84.0 {
            Color::rgb(1.0, 0.24, 0.16)
        } else {
            Color::rgb(0.95, 0.64, 0.18)
        };
    }
    if let Ok((mut style, mut bg)) = nitro_bar.get_single_mut() {
        style.width = Val::Percent(state.nitro_fuel.clamp(0.0, 100.0));
        bg.0 = if state.nitro_active {
            Color::rgb(0.55, 0.96, 1.0)
        } else {
            Color::rgb(0.18, 0.68, 0.98)
        };
    }
    if let Ok(mut text) = race_q.get_single_mut() {
        let total_cp = course.as_ref().map(|c| c.checkpoints.len()).unwrap_or(0);
        let lap_elapsed = (state.race_time_secs - state.lap_start_secs).max(0.0);
        let mins = (lap_elapsed / 60.0).floor() as u32;
        let secs = lap_elapsed - mins as f32 * 60.0;
        let next = if state.best_lap_secs > 0.0 {
            let bmins = (state.best_lap_secs / 60.0).floor() as u32;
            let bsecs = state.best_lap_secs - bmins as f32 * 60.0;
            format!(
                "LAP {}  |  CP {} / {}  |  {:02}:{:04.1}  (BEST {:02}:{:04.1})",
                state.lap, state.next_checkpoint, total_cp, mins, secs, bmins, bsecs
            )
        } else {
            format!(
                "LAP {}  |  CP {} / {}  |  {:02}:{:04.1}",
                state.lap, state.next_checkpoint, total_cp, mins, secs
            )
        };
        if text.sections[0].value != next {
            text.sections[0].value = next;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn sys_update_gameplay_hud(
    engine_mode: Res<EngineMode>,
    driving: Res<DrivingMode>,
    time: Res<Time>,
    player: Query<(&Health, &WeaponInventory), With<LocalPlayer>>,
    target_health: Query<&Health, With<CombatTarget>>,
    score: Option<Res<CombatScore>>,
    hit_queue: Res<GlobalHitValidationQueue>,
    mut feedback: ResMut<HudFeedback>,
    mut status_query: Query<&mut Text, (With<StatusLabel>, Without<HitFeedbackLabel>)>,
    mut hit_query: Query<&mut Text, (With<HitFeedbackLabel>, Without<StatusLabel>)>,
    mut panel: Query<&mut Visibility, With<FpsHudPanel>>,
) {
    let show_panel = !driving.0 && *engine_mode == EngineMode::GameMode;
    for mut visibility in &mut panel {
        let desired = if show_panel {
            Visibility::Visible
        } else {
            Visibility::Hidden
        };
        if *visibility != desired {
            *visibility = desired;
        }
    }
    if !show_panel {
        return;
    }

    let now = time.elapsed_seconds();
    let previous_tick = feedback.last_hit_tick;
    let mut newest_hit: Option<HitRecord> = None;
    for hit in &hit_queue.hits {
        let is_new = previous_tick.map(|last| hit.tick > last).unwrap_or(true);
        if is_new {
            feedback.last_hit_tick = Some(hit.tick);
            newest_hit = Some(*hit);
        }
    }
    if let Some(hit) = newest_hit {
        feedback.flash_until_seconds = now + 0.22;
        feedback.headshot = hit.headshot;
        feedback.killed = hit.killed;
        feedback.label = match (hit.headshot, hit.killed) {
            (true, true) => "HEADSHOT KILL",
            (true, false) => "HEADSHOT",
            (false, true) => "KILL",
            (false, false) => "HIT",
        };
    }

    if let Ok((health, inventory)) = player.get_single() {
        let (weapon_name, mag, reserve, reloading) = match inventory.active_weapon() {
            Some(weapon) => {
                let slot = inventory.active_slot_state().unwrap_or_default();
                (
                    weapon.name.as_str(),
                    slot.ammo_in_mag,
                    slot.reserve_ammo,
                    inventory.is_reloading,
                )
            }
            None => ("NO WEAPON", 0, 0, false),
        };
        let alive_targets = target_health.iter().filter(|h| h.current > 0.0).count();
        let total_targets = target_health.iter().count();
        let (score_value, kills) = score.as_ref().map(|s| (s.score, s.kills)).unwrap_or((0, 0));
        let desired = format!(
            "{}   {}   {}\n{}",
            format_health(health.current, health.max),
            weapon_name,
            format_ammo(mag, reserve, reloading),
            format_score(score_value, kills, alive_targets, total_targets),
        );
        if let Ok(mut text) = status_query.get_single_mut() {
            if text.sections[0].value != desired {
                text.sections[0].value = desired;
            }
        }
    }

    let flashing = now < feedback.flash_until_seconds;
    if let Ok(mut text) = hit_query.get_single_mut() {
        let desired = if flashing { feedback.label } else { "" };
        if text.sections[0].value != desired {
            text.sections[0].value = desired.to_string();
        }
        if flashing {
            let color = if feedback.killed {
                Color::rgb(1.0, 0.42, 0.32)
            } else if feedback.headshot {
                Color::rgb(1.0, 0.78, 0.25)
            } else {
                Color::rgb(0.95, 0.96, 0.94)
            };
            if text.sections[0].style.color != color {
                text.sections[0].style.color = color;
            }
        }
    }
}

fn sys_update_target_visibility(mut targets: Query<(&Health, &mut Visibility), With<CombatTarget>>) {
    for (health, mut visibility) in &mut targets {
        let desired = if health.current > 0.0 {
            Visibility::Visible
        } else {
            Visibility::Hidden
        };
        if *visibility != desired {
            *visibility = desired;
        }
    }
}

fn sys_update_crosshair(
    engine_mode: Res<EngineMode>,
    driving: Res<DrivingMode>,
    time: Res<Time>,
    feedback: Res<HudFeedback>,
    mut crosshair: Query<(&mut Visibility, &mut BackgroundColor), With<Crosshair>>,
) {
    let Ok((mut visibility, mut background)) = crosshair.get_single_mut() else {
        return;
    };
    let desired = if !driving.0 && *engine_mode == EngineMode::GameMode {
        Visibility::Visible
    } else {
        Visibility::Hidden
    };
    if *visibility != desired {
        *visibility = desired;
    }
    let flashing = time.elapsed_seconds() < feedback.flash_until_seconds;
    let desired_bg = if flashing {
        if feedback.killed {
            Color::rgba(1.0, 0.28, 0.22, 0.95)
        } else if feedback.headshot {
            Color::rgba(1.0, 0.72, 0.20, 0.95)
        } else {
            Color::rgba(0.95, 0.95, 0.95, 0.95)
        }
    } else {
        Color::rgba(1.0, 1.0, 1.0, 0.72)
    };
    if background.0 != desired_bg {
        background.0 = desired_bg;
    }
}

fn format_health(current: f32, max: f32) -> String {
    let max = if max.is_finite() { max.max(0.0) } else { 0.0 };
    let current = if current.is_finite() {
        current.clamp(0.0, max)
    } else {
        0.0
    };
    format!("HEALTH {:.0} / {:.0}", current, max)
}

fn format_ammo(mag: u16, reserve: u16, reloading: bool) -> String {
    if reloading {
        format!("AMMO {} / {} [RELOADING]", mag, reserve)
    } else {
        format!("AMMO {} / {}", mag, reserve)
    }
}

fn format_score(score: u32, kills: u32, alive: usize, total: usize) -> String {
    format!(
        "SCORE {}  |  KILLS {}  |  TARGETS {} / {}",
        score, kills, alive, total
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hud_formatting_clamps_health_and_marks_reload() {
        assert_eq!(format_health(100.0, 100.0), "HEALTH 100 / 100");
        assert_eq!(format_health(-5.0, 100.0), "HEALTH 0 / 100");
        assert_eq!(format_health(250.0, 100.0), "HEALTH 100 / 100");
        assert_eq!(format_health(f32::NAN, 100.0), "HEALTH 0 / 100");
        assert_eq!(format_health(10.0, f32::INFINITY), "HEALTH 0 / 0");
        assert_eq!(format_ammo(30, 150, false), "AMMO 30 / 150");
        assert_eq!(format_ammo(0, 30, true), "AMMO 0 / 30 [RELOADING]");
        assert_eq!(
            format_score(450, 3, 1, 4),
            "SCORE 450  |  KILLS 3  |  TARGETS 1 / 4"
        );
    }
}
