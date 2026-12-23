//! Change the camera's [`Msaa`] while an [`AlphaMode::Opaque`] effect draws.
//! Fails on any panic in the render path.

use bevy::{
    app::AppExit,
    core_pipeline::tonemapping::{DebandDither, Tonemapping},
    log::LogPlugin,
    prelude::*,
};
use bevy_hanabi::{prelude::*, AlphaMode};

/// Frames rendered, and the frame all effects became ready.
#[derive(Default, Resource)]
struct Frames {
    count: u32,
    ready_at: Option<u32>,
}

impl Frames {
    /// Frames since all effects became ready.
    fn since_ready(&self) -> Option<u32> {
        self.ready_at.map(|ready_at| self.count - ready_at)
    }
}

/// Frames to run once the effects are ready.
const RUN_FRAMES: u32 = 40;

/// Frames to wait for the effects to be ready.
const READY_TIMEOUT_FRAMES: u32 = 3000;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut app = App::default();
    app.insert_resource(ClearColor(Color::BLACK))
        .add_plugins(DefaultPlugins.set(LogPlugin {
            level: bevy::log::Level::INFO,
            filter: "bevy_hanabi=debug,wgpu_hal=warn".to_string(),
            ..default()
        }))
        .add_plugins(HanabiPlugin)
        .init_resource::<Frames>()
        .add_systems(Startup, setup)
        .add_systems(Update, (count_frames, change_msaa).chain())
        .run();

    Ok(())
}

fn make_asset(name: &str, alpha_mode: impl FnOnce(&mut Module) -> AlphaMode) -> EffectAsset {
    let mut module = Module::default();
    let alpha_mode = alpha_mode(&mut module);
    let pos = module.lit(Vec3::ZERO);
    let vel = module.lit(Vec3::Y * 2.0);
    let lifetime = module.lit(4.0);
    let size = module.lit(Vec3::splat(2.0));
    let mut asset = EffectAsset::new(256, SpawnerSettings::rate(30.0.into()), module)
        .with_alpha_mode(alpha_mode)
        .init(SetAttributeModifier::new(Attribute::POSITION, pos))
        .init(SetAttributeModifier::new(Attribute::VELOCITY, vel))
        .init(SetAttributeModifier::new(Attribute::LIFETIME, lifetime))
        .init(SetAttributeModifier::new(Attribute::SIZE3, size));
    asset.name = name.to_string();
    asset
}

fn spawn_camera(commands: &mut Commands) -> Entity {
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
fn count_frames(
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
