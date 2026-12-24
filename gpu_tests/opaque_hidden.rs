//! Hide, then show, an [`AlphaMode::Opaque`] effect once it has drawn.
//! Fails on any panic in the render path.

use bevy::prelude::*;
use bevy_hanabi::{prelude::*, AlphaMode};

mod utils;
use utils::*;

fn main() -> AppExit {
    test_app()
        .add_systems(Startup, setup)
        .add_systems(Update, toggle_visibility.after(count_frames))
        .run()
}

fn setup(mut commands: Commands, mut assets: ResMut<Assets<EffectAsset>>) {
    spawn_camera(&mut commands);

    let handle = assets.add(make_asset("opaque_hidden", |_| AlphaMode::Opaque));
    commands.spawn(ParticleEffect::new(handle));
}

fn toggle_visibility(
    frames: Res<Frames>,
    mut q_effects: Query<&mut Visibility, With<ParticleEffect>>,
) {
    let visibility = match frames.since_ready() {
        Some(5) => Visibility::Hidden,
        Some(15) => Visibility::Visible,
        _ => return,
    };
    for mut effect_visibility in &mut q_effects {
        info!("Changing effect visibility to {:?}", visibility);
        *effect_visibility = visibility;
    }
}
