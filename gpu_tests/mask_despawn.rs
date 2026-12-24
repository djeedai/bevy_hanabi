//! Despawn an [`AlphaMode::Mask`] effect once it has drawn.
//! Fails on any panic in the render path.

use bevy::prelude::*;
use bevy_hanabi::{prelude::*, AlphaMode};

mod utils;
use utils::*;

fn main() -> AppExit {
    test_app()
        .add_systems(Startup, setup)
        .add_systems(Update, despawn_effects.after(count_frames))
        .run()
}

fn setup(mut commands: Commands, mut assets: ResMut<Assets<EffectAsset>>) {
    spawn_camera(&mut commands);

    let handle = assets.add(make_asset("mask_despawn", |module| {
        AlphaMode::Mask(module.lit(0.5))
    }));
    commands.spawn(ParticleEffect::new(handle));
}

fn despawn_effects(
    frames: Res<Frames>,
    mut commands: Commands,
    q_effects: Query<Entity, With<ParticleEffect>>,
) {
    if frames.since_ready() != Some(5) {
        return;
    }
    for entity in &q_effects {
        info!("Despawning effect {:?}", entity);
        commands.entity(entity).despawn();
    }
}
