//! Despawn batched instances of an [`AlphaMode::Opaque`] effect one at a
//! time, while the rest of the batch still draws.
//! Fails on any panic in the render path.

use bevy::prelude::*;
use bevy_hanabi::{prelude::*, AlphaMode};

mod utils;
use utils::*;

fn main() -> AppExit {
    test_app()
        .add_systems(Startup, setup)
        .add_systems(Update, despawn_one_effect.after(count_frames))
        .run()
}

fn setup(mut commands: Commands, mut assets: ResMut<Assets<EffectAsset>>) {
    spawn_camera(&mut commands);

    let handle = assets.add(make_asset("opaque_batch_despawn", |_| AlphaMode::Opaque));
    for i in 0..4 {
        commands.spawn((
            Transform::from_xyz((i as f32 - 1.5) * 6.0, 0.0, 0.0),
            ParticleEffect::new(handle.clone()),
        ));
    }
}

/// Once ready, despawn one instance every 5 frames, keeping the last.
fn despawn_one_effect(
    frames: Res<Frames>,
    mut commands: Commands,
    q_effects: Query<Entity, With<ParticleEffect>>,
) {
    let Some(since_ready) = frames.since_ready() else {
        return;
    };
    if since_ready == 0 || since_ready % 5 != 0 || q_effects.iter().len() <= 1 {
        return;
    }
    if let Some(entity) = q_effects.iter().next() {
        info!("Despawning effect {:?}", entity);
        commands.entity(entity).despawn();
    }
}
