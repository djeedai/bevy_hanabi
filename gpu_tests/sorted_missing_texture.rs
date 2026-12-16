//! Test that a sorted effect whose texture never loads doesn't stop the app
//! while another sorted effect is drawing.
//!
//! The effect missing its texture never gets its bind groups, but the sort
//! pass still runs for the frame because the other effect needs it, and walks
//! every sorted batch. The other effect is untextured, so that the two don't
//! share a property bind group.

use std::sync::{
    atomic::{AtomicBool, AtomicU32, Ordering},
    Mutex,
};

use bevy::{
    app::AppExit,
    core_pipeline::tonemapping::{DebandDither, Tonemapping},
    log::LogPlugin,
    prelude::*,
    render::{
        render_resource::{CachedPipelineState, PipelineCache, PipelineDescriptor},
        Render, RenderApp, RenderSystems,
    },
};
use bevy_hanabi::prelude::*;

/// Number of frames to render once all the pipelines are compiled.
const COMPILED_FRAMES: u32 = 30;

/// Fail if the pipelines are still not compiled after this long.
const TIMEOUT_SECS: f32 = 300.;

/// Prefix of the label of all the pipelines created by Hanabi.
const PIPELINE_PREFIX: &str = "hanabi:pipeline:";

/// Pipelines an effect needs to be sorted and drawn, by label without the
/// prefix.
const PIPELINES: [&str; 5] = ["sort_fill", "sort", "sort_merge", "sort_copy", "render_"];

// Read after the app exits, which takes its worlds with it.
static FRAMES: AtomicU32 = AtomicU32::new(0);
static COMPILED: AtomicU32 = AtomicU32::new(0);
static FINISHED: AtomicBool = AtomicBool::new(false);

// The pipelines the last frame was waiting on, reported on timeout.
static WAITING_ON: Mutex<Vec<&str>> = Mutex::new(Vec::new());

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut app = App::default();
    app.insert_resource(ClearColor(Color::BLACK))
        .add_plugins(DefaultPlugins.set(LogPlugin {
            level: bevy::log::Level::INFO,
            filter: "bevy_hanabi=debug".to_string(),
            ..default()
        }))
        .add_plugins(HanabiPlugin)
        .add_systems(Startup, setup)
        .add_systems(Update, timeout);
    app.sub_app_mut(RenderApp)
        .add_systems(Render, count_compiled.in_set(RenderSystems::Cleanup));
    let exit = app.run();

    if !exit.is_success() || !FINISHED.load(Ordering::Relaxed) {
        let frames = FRAMES.load(Ordering::Relaxed);
        return Err(format!("app exited with {exit:?} after {frames} frames").into());
    }
    Ok(())
}

/// Ribbons are sorted on the GPU every frame.
fn ribbon(name: &str, textured: bool) -> EffectAsset {
    let writer = ExprWriter::new();
    let init_pos = SetPositionSphereModifier {
        center: writer.lit(Vec3::ZERO).expr(),
        radius: writer.lit(1.).expr(),
        dimension: ShapeDimension::Volume,
    };
    let init_age = SetAttributeModifier::new(Attribute::AGE, writer.lit(0.).expr());
    let init_lifetime = SetAttributeModifier::new(Attribute::LIFETIME, writer.lit(1.).expr());
    let init_ribbon_id = SetAttributeModifier::new(Attribute::RIBBON_ID, writer.lit(0u32).expr());
    let mut module = writer.finish();
    if textured {
        module.add_texture_slot("color", SlotDimension::D2);
    }
    let effect = EffectAsset::new(256, SpawnerSettings::rate(60.0.into()), module)
        .with_name(name)
        .with_motion_integration(MotionIntegration::None)
        .init(init_pos)
        .init(init_age)
        .init(init_lifetime)
        .init(init_ribbon_id);
    if textured {
        effect.render(ParticleTextureModifier {
            texture_slot: 0,
            sample_mapping: ImageSampleMapping::Modulate,
        })
    } else {
        effect
    }
}

fn setup(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    mut effects: ResMut<Assets<EffectAsset>>,
) {
    #[cfg(feature = "3d")]
    let camera = Camera3d::default();
    #[cfg(not(feature = "3d"))]
    let camera = Camera2d;
    commands.spawn((
        Transform::from_xyz(0., 0., 5.),
        camera,
        Tonemapping::None,
        DebandDither::Disabled,
    ));

    commands.spawn(ParticleEffect::new(
        effects.add(ribbon("untextured", false)),
    ));

    let missing: Handle<Image> = asset_server.load("this/texture/does/not/exist.png");
    commands.spawn((
        ParticleEffect::new(effects.add(ribbon("missing", true))),
        EffectMaterial {
            images: vec![missing],
        },
    ));
}

/// Count the frames rendered with all the pipelines compiled.
fn count_compiled(pipeline_cache: Res<PipelineCache>) {
    let mut compiled = [false; PIPELINES.len()];
    for pipeline in pipeline_cache.pipelines() {
        let label = match &pipeline.descriptor {
            PipelineDescriptor::RenderPipelineDescriptor(desc) => desc.label.as_deref(),
            PipelineDescriptor::ComputePipelineDescriptor(desc) => desc.label.as_deref(),
            PipelineDescriptor::MeshPipelineDescriptor(_) => None,
        };
        let Some(name) = label.and_then(|label| label.strip_prefix(PIPELINE_PREFIX)) else {
            continue;
        };
        if !matches!(pipeline.state, CachedPipelineState::Ok(_)) {
            continue;
        }
        // The label of a per-effect pipeline ends with a hash.
        let name = name.trim_end_matches(|c: char| c.is_ascii_digit() || c.is_ascii_uppercase());
        if let Some(index) = PIPELINES.iter().position(|pipeline| *pipeline == name) {
            compiled[index] = true;
        }
    }
    let waiting_on: Vec<_> = PIPELINES
        .into_iter()
        .zip(compiled)
        .filter(|(_, compiled)| !compiled)
        .map(|(pipeline, _)| pipeline)
        .collect();
    if waiting_on.is_empty() {
        COMPILED.fetch_add(1, Ordering::Relaxed);
    }
    *WAITING_ON.lock().unwrap() = waiting_on;
}

fn timeout(time: Res<Time>, mut ev_app_exit: MessageWriter<AppExit>) {
    FRAMES.fetch_add(1, Ordering::Relaxed);
    if COMPILED.load(Ordering::Relaxed) >= COMPILED_FRAMES {
        FINISHED.store(true, Ordering::Relaxed);
        info!("SUCCESS!");
        ev_app_exit.write(AppExit::Success);
    } else if time.elapsed_secs() >= TIMEOUT_SECS {
        let waiting_on = WAITING_ON.lock().unwrap().join(", ");
        error!(
            "The pipelines are still not compiled after {TIMEOUT_SECS} seconds. Waiting on: {waiting_on}"
        );
        ev_app_exit.write(AppExit::error());
    }
}
