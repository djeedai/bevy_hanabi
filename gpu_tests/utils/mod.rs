//! Utilities shared by the GPU tests of opaque and alpha-masked effects.

use bevy::{
    app::AppExit,
    core_pipeline::tonemapping::{DebandDither, Tonemapping},
    log::LogPlugin,
    prelude::*,
};
use bevy_hanabi::{prelude::*, AlphaMode};

/// Frames rendered, and the frame all effects became ready.
#[derive(Default, Resource)]
pub struct Frames {
    count: u32,
    ready_at: Option<u32>,
}

impl Frames {
    /// Frames since all effects became ready.
    pub fn since_ready(&self) -> Option<u32> {
        self.ready_at.map(|ready_at| self.count - ready_at)
    }
}

/// Frames to run once the effects are ready.
const RUN_FRAMES: u32 = 40;

/// Frames to wait for the effects to be ready.
const READY_TIMEOUT_FRAMES: u32 = 3000;

/// Create an app which counts frames, and exits once the test has run.
///
/// Systems acting on a given frame must run after [`count_frames`].
pub fn test_app() -> App {
    let mut app = App::default();
    app.insert_resource(ClearColor(Color::BLACK))
        .add_plugins(DefaultPlugins.set(LogPlugin {
            level: bevy::log::Level::INFO,
            filter: "bevy_hanabi=debug,wgpu_hal=warn".to_string(),
            ..default()
        }))
        .add_plugins(HanabiPlugin)
        .init_resource::<Frames>()
        .add_systems(Update, count_frames);
    app
}

/// Create an effect with the given alpha mode.
pub fn make_asset(name: &str, alpha_mode: impl FnOnce(&mut Module) -> AlphaMode) -> EffectAsset {
    let mut module = Module::default();
    let alpha_mode = alpha_mode(&mut module);
    let pos = module.lit(Vec3::ZERO);
    let vel = module.lit(Vec3::Y * 2.0);
    let lifetime = module.lit(4.0);
    let size = module.lit(Vec3::splat(2.0));
    EffectAsset::new(256, SpawnerSettings::rate(30.0.into()), module)
        .with_name(name)
        .with_alpha_mode(alpha_mode)
        .init(SetAttributeModifier::new(Attribute::POSITION, pos))
        .init(SetAttributeModifier::new(Attribute::VELOCITY, vel))
        .init(SetAttributeModifier::new(Attribute::LIFETIME, lifetime))
        .init(SetAttributeModifier::new(Attribute::SIZE3, size))
}

pub fn spawn_camera(commands: &mut Commands) -> Entity {
    commands
        .spawn((
            Transform::from_translation(Vec3::new(0., 0., 50.)),
            Camera3d::default(),
            Tonemapping::None,
            DebandDither::Disabled,
        ))
        .id()
}

/// Count frames, record readiness, and exit on success or timeout.
pub fn count_frames(
    mut frames: ResMut<Frames>,
    q_effects: Query<&CompiledParticleEffect>,
    mut ev_app_exit: MessageWriter<AppExit>,
) {
    frames.count += 1;
    if frames.ready_at.is_none()
        && !q_effects.is_empty()
        && q_effects.iter().all(CompiledParticleEffect::is_ready)
    {
        info!("All effects ready at frame {}", frames.count);
        frames.ready_at = Some(frames.count);
    }
    match frames.since_ready() {
        Some(since_ready) if since_ready >= RUN_FRAMES => {
            info!("SUCCESS!");
            ev_app_exit.write(AppExit::Success);
        }
        None if frames.count >= READY_TIMEOUT_FRAMES => {
            error!("Effects not ready after {} frames", frames.count);
            ev_app_exit.write(AppExit::error());
        }
        _ => {}
    }
}
