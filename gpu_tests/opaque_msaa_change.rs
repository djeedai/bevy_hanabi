//! Change the camera's [`Msaa`] while an [`AlphaMode::Opaque`] effect draws.
//! Fails on any panic in the render path.

use bevy::prelude::*;
use bevy_hanabi::{prelude::*, AlphaMode};

mod utils;
use utils::*;

fn main() -> AppExit {
    test_app()
        .add_systems(Startup, setup)
        .add_systems(Update, change_msaa.after(count_frames))
        .run()
}

fn setup(mut commands: Commands, mut assets: ResMut<Assets<EffectAsset>>) {
    let camera = spawn_camera(&mut commands);
    commands.entity(camera).insert(Msaa::Sample4);

    let handle = assets.add(make_asset("opaque_msaa_change", |_| AlphaMode::Opaque));
    commands.spawn(ParticleEffect::new(handle));
}

fn change_msaa(frames: Res<Frames>, mut q_camera: Query<&mut Msaa, With<Camera3d>>) {
    let msaa = match frames.since_ready() {
        Some(5) => Msaa::Off,
        Some(15) => Msaa::Sample4,
        _ => return,
    };
    for mut camera_msaa in &mut q_camera {
        info!("Changing camera MSAA to {:?}", msaa);
        *camera_msaa = msaa;
    }
}
