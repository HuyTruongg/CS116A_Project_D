//! main.rs
//!
//! CS 116A Final Project, Option D: soft shadows, depth of field and
//! glossy reflection (distributed ray tracing, Cook et al. 1984).
//!
//! Step 1: jittered supersampling.
//!   final_1_aa_off.png   1 ray per pixel (the base renderer): jagged edges
//!   final_1_aa_on.png    4 x 4 = 16 jittered rays per pixel: smooth edges
//!
//! Step 2: area light, soft shadows.
//!   final_2_hard_shadow.png   point light: hard shadow edges
//!   final_2_soft_shadow.png   2.5 x 2.5 area light, 4 x 4 light samples
//!   final_2_light_samples_N.png  the noise-versus-samples strip:
//!       N = 1, 4, 16, 64 light samples, with 1 ray per pixel so the
//!       noise from the light samples is not hidden by the pixel samples
//!
//! Step 3: thin-lens camera, depth of field. The same view with the
//! focus plane moved from the nearest sphere to the farthest:
//!   final_3_focus_near.png     focused on the red sphere
//!   final_3_focus_middle.png   focused on the white sphere
//!   final_3_focus_far.png      focused on the blue sphere
//!
//! Step 4: mirror and glossy reflection. The floor and the white sphere
//! reflect, with the roughness going from 0 (mirror-sharp) to blurry:
//!   final_4_roughness_0.png     mirror
//!   final_4_roughness_0.1.png   slightly glossy
//!   final_4_roughness_0.3.png   very glossy (brushed metal look)

mod camera;
mod film;
mod light;
mod material;
#[allow(dead_code)] // Stage 3 code, only used by the tests now
mod meshes;
#[allow(dead_code)] // Stage 3 code, only used by the tests now
mod obj;
mod plane;
#[allow(dead_code)] // Stage 3 code, only used by the tests now
mod polymesh;
mod random;
mod render;
mod scene;
mod shape;
mod sphere;
#[allow(dead_code)] // Stage 4 code, only used by the tests now
mod texture;

use camera::Camera;
use film::{Color, Film};
use glam::Vec3;
use light::{AreaLight, PointLight};
use material::Material;
use plane::Plane;
use random::Random;
use render::render;
use scene::Scene;
use sphere::Sphere;
use std::time::Instant;

const WIDTH: u32 = 1024;
const HEIGHT: u32 = 768;

/// The same seed every run, so the images are the same every run.
const SEED: u32 = 116;

/// A specular color of black means no highlight: pure Lambert shading.
const NO_SPECULAR: Color = Color::BLACK;

/// Which light the studio scene uses.
#[derive(Clone, Copy, PartialEq)]
enum StudioLight {
    /// One point light: hard shadows (Stages 2-4).
    Point,
    /// A square area light, sampled at n x n points (n = the number).
    Area(u32),
}

/// Whether the floor and the white sphere reflect.
#[derive(Clone, Copy, PartialEq)]
enum Reflections {
    /// Nothing reflects (Steps 1-3).
    Off,
    /// The floor and the white sphere reflect, with this roughness:
    /// 0 = mirror-sharp, bigger = blurrier.
    On(f32),
}

/// Where the light is, for both kinds: upper left, in front.
const LIGHT_CENTER: Vec3 = Vec3::new(-5.0, 7.0, 5.0);
const LIGHT_SIZE: f32 = 2.5;

/// The three spheres' centers: near, middle, far from the camera. Named
/// so the depth-of-field renders can focus on them.
const RED_CENTER: Vec3 = Vec3::new(-1.6, 1.0, 1.5);
const WHITE_CENTER: Vec3 = Vec3::new(0.3, 1.0, -1.5);
const BLUE_CENTER: Vec3 = Vec3::new(2.2, 1.0, -4.5);

/// Lens radius for the depth-of-field renders. Bigger = more blur.
const APERTURE_RADIUS: f32 = 0.2;

/// The test scene for the whole project: three spheres in a diagonal
/// row going away from the camera (near, middle, far), on a gray floor.
/// The different depths matter later for depth of field.
fn studio_scene(light: StudioLight, reflections: Reflections) -> Scene {
    let background = Color::new(0.55, 0.62, 0.75);
    let ambient = Color::new(0.12, 0.12, 0.14);
    let mut scene = Scene::new(background, ambient);

    let mut floor = Material::new(Color::new(0.6, 0.6, 0.6), NO_SPECULAR, 1.0);

    let shiny = Color::new(0.5, 0.5, 0.5);
    let red = Material::new(Color::new(0.85, 0.15, 0.12), shiny, 60.0);
    let mut white = Material::new(Color::new(0.85, 0.85, 0.85), shiny, 60.0);
    let blue = Material::new(Color::new(0.12, 0.25, 0.85), shiny, 60.0);

    match reflections {
        Reflections::Off => {}
        Reflections::On(roughness) => {
            // A polished floor: a third of its color is reflection.
            floor = floor.with_reflection(0.35, roughness);
            // A chrome ball: almost all of its color is reflection.
            white = white.with_reflection(0.85, roughness);
        }
    }

    scene.add_shape(Box::new(Plane::new(Vec3::ZERO, Vec3::Y, floor)));
    // Radius 1, so each center is 1 above the floor.
    scene.add_shape(Box::new(Sphere::new(RED_CENTER, 1.0, red)));
    scene.add_shape(Box::new(Sphere::new(WHITE_CENTER, 1.0, white)));
    scene.add_shape(Box::new(Sphere::new(BLUE_CENTER, 1.0, blue)));

    let brightness = Color::new(0.9, 0.9, 0.9);
    match light {
        StudioLight::Point => {
            scene.add_light(PointLight::new(LIGHT_CENTER, brightness));
        }
        StudioLight::Area(samples_per_side) => {
            scene.add_area_light(AreaLight::square(LIGHT_CENTER, LIGHT_SIZE, brightness));
            scene.light_samples_per_side = samples_per_side;
        }
    }

    scene
}

fn studio_camera(aspect: f32) -> Camera {
    let eye = Vec3::new(0.0, 1.6, 7.5);
    let target = Vec3::new(0.2, 0.9, 0.0);
    Camera::new(eye, target, Vec3::Y, 40.0, aspect)
}

/// Render the studio scene with `light`, with `samples_per_side` x
/// `samples_per_side` rays per pixel and a pinhole camera (everything
/// sharp), and save it as `file_name`.
fn render_studio(light: StudioLight, samples_per_side: u32, file_name: &str) {
    render_studio_full(
        light,
        Reflections::Off,
        samples_per_side,
        0.0,
        Vec3::ZERO,
        file_name,
    );
}

/// The same, with a thin-lens camera of radius `aperture_radius`,
/// focused on the point `focus_on`.
fn render_studio_with_lens(
    light: StudioLight,
    samples_per_side: u32,
    aperture_radius: f32,
    focus_on: Vec3,
    file_name: &str,
) {
    render_studio_full(
        light,
        Reflections::Off,
        samples_per_side,
        aperture_radius,
        focus_on,
        file_name,
    );
}

/// Render the studio scene with every option: the light, reflections,
/// rays per pixel, and the lens (`aperture_radius` = 0: pinhole camera).
/// Prints how long it took (for the render-time measurement).
fn render_studio_full(
    light: StudioLight,
    reflections: Reflections,
    samples_per_side: u32,
    aperture_radius: f32,
    focus_on: Vec3,
    file_name: &str,
) {
    let start = Instant::now();
    let mut film = Film::new(WIDTH, HEIGHT);
    let mut camera = studio_camera(film.aspect());
    if aperture_radius > 0.0 {
        let focus_distance = camera.depth_of(focus_on);
        camera.set_lens(aperture_radius, focus_distance);
    }
    let mut random = Random::new(SEED);
    render(
        &camera,
        &studio_scene(light, reflections),
        &mut film,
        samples_per_side,
        &mut random,
    );
    film.save(file_name);
    println!(
        "wrote {} in {:.1} s",
        file_name,
        start.elapsed().as_secs_f32()
    );
}

fn main() {
    // Step 1: anti-aliasing off (base renderer) vs on, same camera.
    render_studio(StudioLight::Point, 1, "final_1_aa_off.png");
    render_studio(StudioLight::Point, 4, "final_1_aa_on.png");

    // Step 2: hard shadow vs soft shadow, both anti-aliased.
    render_studio(StudioLight::Point, 4, "final_2_hard_shadow.png");
    render_studio(StudioLight::Area(4), 4, "final_2_soft_shadow.png");

    // Step 2: noise versus light samples, 1 ray per pixel.
    render_studio(StudioLight::Area(1), 1, "final_2_light_samples_1.png");
    render_studio(StudioLight::Area(2), 1, "final_2_light_samples_4.png");
    render_studio(StudioLight::Area(4), 1, "final_2_light_samples_16.png");
    render_studio(StudioLight::Area(8), 1, "final_2_light_samples_64.png");

    // Step 3: depth of field, focus moved from near to far. Blur needs
    // many lens samples, so 6 x 6 = 36 rays per pixel. Each of them
    // takes 2 x 2 light samples: 144 shadow rays per pixel in total.
    let light = StudioLight::Area(2);
    render_studio_with_lens(
        light,
        6,
        APERTURE_RADIUS,
        RED_CENTER,
        "final_3_focus_near.png",
    );
    render_studio_with_lens(
        light,
        6,
        APERTURE_RADIUS,
        WHITE_CENTER,
        "final_3_focus_middle.png",
    );
    render_studio_with_lens(
        light,
        6,
        APERTURE_RADIUS,
        BLUE_CENTER,
        "final_3_focus_far.png",
    );

    // Step 4: reflections, from mirror-sharp to blurry. No lens, so only
    // the roughness changes. Glossy reflection needs many rays per pixel
    // too, so 6 x 6 again.
    render_studio_full(
        light,
        Reflections::On(0.0),
        6,
        0.0,
        Vec3::ZERO,
        "final_4_roughness_0.png",
    );
    render_studio_full(
        light,
        Reflections::On(0.1),
        6,
        0.0,
        Vec3::ZERO,
        "final_4_roughness_0.1.png",
    );
    render_studio_full(
        light,
        Reflections::On(0.3),
        6,
        0.0,
        Vec3::ZERO,
        "final_4_roughness_0.3.png",
    );
}
