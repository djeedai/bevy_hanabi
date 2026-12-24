//! Change the material of a mesh on the same entity as an
//! [`AlphaMode::Opaque`] effect. Fails on any panic in the render path.

use bevy::prelude::*;
use bevy_hanabi::{prelude::*, AlphaMode};

mod utils;
use utils::*;

fn main() -> AppExit {
    test_app()
        .add_systems(Startup, setup)
        .add_systems(Update, change_material.after(count_frames))
        .run()
}

fn setup(
    mut commands: Commands,
    mut assets: ResMut<Assets<EffectAsset>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    spawn_camera(&mut commands);

    let handle = assets.add(make_asset("opaque_with_mesh", |_| AlphaMode::Opaque));
    commands.spawn((
        ParticleEffect::new(handle),
        Mesh3d(meshes.add(Cuboid::default())),
        MeshMaterial3d(materials.add(StandardMaterial::default())),
    ));
}

fn change_material(
    frames: Res<Frames>,
    mut q_materials: Query<&mut MeshMaterial3d<StandardMaterial>, With<ParticleEffect>>,
) {
    if frames.since_ready() != Some(5) {
        return;
    }
    for mut material in &mut q_materials {
        info!("Changing mesh material");
        material.set_changed();
    }
}
