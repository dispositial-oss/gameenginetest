//! # FPS Engine Core - GGRS Rollback Integration Layer (Dynamic Memory Version)

use bevy_ecs::prelude::*;
use glam::Vec2;
use ggrs::{Config, GgrsRequest, P2PSession};
use serde::{Deserialize, Serialize};
use std::net::SocketAddr;

use crate::{
    InputState, PlayerCamera, PlayerIndex,
    serialization::{
        SnapshotHandle, sys_capture_snapshot_to_slot, sys_restore_snapshot_from_handle,
    },
};

#[derive(Copy, Clone, PartialEq, Eq, Debug, Default, Serialize, Deserialize, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C, align(8))]
pub struct PackedInput {
    pub actions: u8,
    pub move_x: i8,
    pub move_y: i8,
    pub _padding: u8,
    pub look_pitch: i16,
    pub look_yaw: i16,
}

impl PackedInput {
    #[inline(always)]
    pub fn pack(actions: u32, movement: Vec2, pitch: f32, yaw: f32) -> Self {
        let x_safe = if movement.x.is_finite() { movement.x.clamp(-1.0, 1.0) } else { 0.0 };
        let y_safe = if movement.y.is_finite() { movement.y.clamp(-1.0, 1.0) } else { 0.0 };
        
        let x = (x_safe * 127.0) as i8;
        let y = (y_safe * 127.0) as i8;

        use std::f32::consts::PI;
        let pitch_clamped = pitch.clamp(-1.553, 1.553);
        let mut yaw_norm = yaw % (2.0 * PI);
        if yaw_norm > PI { yaw_norm -= 2.0 * PI; }
        else if yaw_norm < -PI { yaw_norm += 2.0 * PI; }

        let quantized_pitch = ((pitch_clamped / 1.553) * 32767.0) as i16;
        let quantized_yaw = ((yaw_norm / PI) * 32767.0) as i16;
        
        Self {
            actions: (actions & 0xFF) as u8,
            move_x: x,
            move_y: y,
            _padding: 0,
            look_pitch: quantized_pitch,
            look_yaw: quantized_yaw,
        }
    }

    #[inline(always)]
    pub fn unpack(&self) -> (u32, Vec2, f32, f32) {
        use std::f32::consts::PI;
        let move_x = (self.move_x as f32) / 127.0;
        let move_y = (self.move_y as f32) / 127.0;
        let pitch = (self.look_pitch as f32 / 32767.0) * 1.553;
        let yaw = (self.look_yaw as f32 / 32767.0) * PI;
        (self.actions as u32, Vec2::new(move_x, move_y), pitch, yaw)
    }
}

#[derive(Debug)]
pub struct FpsGgrsConfig;

impl Config for FpsGgrsConfig {
    type Input = PackedInput;
    type State = SnapshotHandle;
    type Address = SocketAddr;
}

pub struct NetworkSession {
    pub session: P2PSession<FpsGgrsConfig>,
    pub is_predicting: bool,
}

pub fn sys_poll_rollback_session(world: &mut World) {
    let Some(mut network_session) = world.remove_non_send_resource::<NetworkSession>() else {
        return;
    };

    network_session.session.poll_remote_clients();
    let requests = match network_session.session.advance_frame() {
        Ok(reqs) => reqs,
        Err(err) => {
            log::warn!("GGRS advance_frame returned error: {:?}", err);
            world.insert_non_send_resource(network_session);
            return;
        }
    };

    for request in requests {
        match request {
            GgrsRequest::SaveGameState { cell, frame } => {
                if let Some(handle) = sys_capture_snapshot_to_slot(world, frame) {
                    cell.save(frame, Some(handle), Some(handle.checksum as u128));
                }
            }
            GgrsRequest::LoadGameState { cell, .. } => {
                if let Some(handle) = cell.load() {
                    sys_restore_snapshot_from_handle(world, handle);
                }
            }
            GgrsRequest::AdvanceFrame { inputs } => {
                let mut query = world.query::<(Entity, &mut InputState, &mut PlayerCamera, &PlayerIndex)>();
                for (_entity, mut input_state, mut camera, player_index) in query.iter_mut(world) {
                    if let Some((packed_input, _)) = inputs.get(player_index.0) {
                        let (actions, movement, pitch, yaw) = packed_input.unpack();
                        input_state.action_mask = actions;
                        input_state.movement_axis = movement;
                        camera.pitch = pitch;
                        camera.yaw = yaw;
                    }
                }

                network_session.is_predicting = true;
                world.run_schedule(crate::FixedUpdate);
                network_session.is_predicting = false;
            }
        }
    }

    world.insert_non_send_resource(network_session);
}
