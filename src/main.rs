//! main.rs
//!
//! CS 116A Final Project, Option D: soft shadows, depth of field and
//! glossy reflection
//!
//! Step 1: jittered supersampling.
//!     final_1_aa_off.png   1 ray per pixel (base renderer): jagged edges
//!     final_1_aa_on.png    4 x 4 = 16 jittered rays per pixel: smooth edges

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
use light::PointLight;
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

/// Where the light is: upper left, in front.
const LIGHT_CENTER: Vec3 = Vec3::new(-5.0, 7.0, 5.0);

/// The test scene for the whole project: three spheres in a diagonal
/// row going away from the camera (near, middle, far), on a gray floor.
/// The different depths matter later for depth of field.
fn studio_scene() -> Scene {
    let background = Color::new(0.55, 0.62, 0.75);
    let ambient = Color::new(0.12, 0.12, 0.14);
    let mut scene = Scene::new(background, ambient);

    let floor = Material::new(Color::new(0.6, 0.6, 0.6), NO_SPECULAR, 1.0);

    let shiny = Color::new(0.5, 0.5, 0.5);
    let red = Material::new(Color::new(0.85, 0.15, 0.12), shiny, 60.0);
    let white = Material::new(Color::new(0.85, 0.85, 0.85), shiny, 60.0);
    let blue = Material::new(Color::new(0.12, 0.25, 0.85), shiny, 60.0);

    scene.add_shape(Box::new(Plane::new(Vec3::ZERO, Vec3::Y, floor)));
    // Radius 1, so each center is 1 above the floor.
    scene.add_shape(Box::new(Sphere::new(Vec3::new(-1.6, 1.0, 1.5), 1.0, red)));
    scene.add_shape(Box::new(Sphere::new(Vec3::new(0.3, 1.0, -1.5), 1.0, white)));
    scene.add_shape(Box::new(Sphere::new(Vec3::new(2.2, 1.0, -4.5), 1.0, blue)));

    let brightness = Color::new(0.9, 0.9, 0.9);
    scene.add_light(PointLight::new(LIGHT_CENTER, brightness));

    scene
}

fn studio_camera(aspect: f32) -> Camera {
    let eye = Vec3::new(0.0, 1.6, 7.5);
    let target = Vec3::new(0.2, 0.9, 0.0);
    Camera::new(eye, target, Vec3::Y, 40.0, aspect)
}

/// Render the studio scene with `samples_per_side` x `samples_per_side`
/// rays per pixel and save it as `file_name`. Prints how long it took
/// (for the render-time measurement).
fn render_studio(samples_per_side: u32, file_name: &str) {
    let start = Instant::now();
    let mut film = Film::new(WIDTH, HEIGHT);
    let camera = studio_camera(film.aspect());
    let mut random = Random::new(SEED);
    render(
        &camera,
        &studio_scene(),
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
    render_studio(1, "final_1_aa_off.png");
    render_studio(4, "final_1_aa_on.png");
}
