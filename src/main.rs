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
//!
//! Step 5: the hero image, all four effects in one picture.
//!   final_hero.png   1920 x 1080, 8 x 8 = 64 rays per pixel
//!
//! Step 6: a bug and its fix. The step 4 mirror scene with the
//! reflected rays' epsilon set to 0 (the bug) and to 1e-3 (the fix):
//!   final_bug_reflect_eps_0.png       speckled chrome, floor loses its reflections
//!   final_bug_reflect_eps_fixed.png   the same scene, fixed
//!
//! Step 7: the measurement. The studio scene with all four effects on,
//! rendered at 1, 4, 16 and 64 rays per pixel and compared with a
//! 1024-ray reference. Prints a table and writes it to measurement.csv.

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

/// Size of the hero image: 1920 x 1080 (full HD), for the poster.
const HERO_WIDTH: u32 = 1920;
const HERO_HEIGHT: u32 = 1080;

/// The hero scene: all four effects in one picture. Five spheres in a
/// curved row going away from the camera on a polished dark floor, lit
/// by one large area light. The camera focuses on the chrome sphere, so
/// the spheres in front of it and behind it blur (depth of field), the
/// floor and the metal spheres reflect (glossy reflection), the shadows
/// have soft edges (area light), and every edge is smooth (anti-aliasing).
fn hero_scene() -> Scene {
    let background = Color::new(0.62, 0.70, 0.82);
    let ambient = Color::new(0.10, 0.10, 0.12);
    let mut scene = Scene::new(background, ambient);

    // Polished dark stone: a quarter of its color is a slightly blurry
    // reflection.
    let floor =
        Material::new(Color::new(0.22, 0.22, 0.24), NO_SPECULAR, 1.0).with_reflection(0.25, 0.04);
    scene.add_shape(Box::new(Plane::new(Vec3::ZERO, Vec3::Y, floor)));

    let shiny = Color::new(0.6, 0.6, 0.6);
    let red = Material::new(Color::new(0.80, 0.10, 0.08), shiny, 80.0);
    let chrome = Material::new(Color::new(0.9, 0.9, 0.9), shiny, 200.0).with_reflection(0.9, 0.0);
    let gold = Material::new(Color::new(0.90, 0.58, 0.08), shiny, 60.0).with_reflection(0.4, 0.15);
    let blue = Material::new(Color::new(0.10, 0.22, 0.80), shiny, 80.0);
    let white = Material::new(Color::new(0.85, 0.85, 0.85), NO_SPECULAR, 1.0);

    // Near to far. Each sphere sits on the floor: center height = radius.
    scene.add_shape(Box::new(Sphere::new(HERO_NEAR, 0.8, red)));
    scene.add_shape(Box::new(Sphere::new(HERO_FOCUS, 1.0, chrome)));
    scene.add_shape(Box::new(Sphere::new(Vec3::new(2.5, 0.9, -2.2), 0.9, gold)));
    scene.add_shape(Box::new(Sphere::new(Vec3::new(-2.2, 0.7, -5.0), 0.7, blue)));
    scene.add_shape(Box::new(Sphere::new(
        Vec3::new(-5.2, 1.2, -11.0),
        1.2,
        white,
    )));

    // One large square light, high up on the left.
    let light = AreaLight::square(Vec3::new(-4.0, 8.0, 3.0), 3.0, Color::new(1.0, 1.0, 1.0));
    scene.add_area_light(light);
    scene.light_samples_per_side = 2;

    scene
}

/// The red sphere in front and the chrome sphere the camera focuses on.
const HERO_NEAR: Vec3 = Vec3::new(-1.4, 0.8, 3.2);
const HERO_FOCUS: Vec3 = Vec3::new(0.2, 1.0, 0.0);

/// Render the hero image with `samples_per_side` x `samples_per_side`
/// rays per pixel, a lens of radius 0.12 focused on the chrome sphere,
/// and save it as `file_name`.
fn render_hero(width: u32, height: u32, samples_per_side: u32, file_name: &str) {
    let start = Instant::now();
    let mut film = Film::new(width, height);
    let eye = Vec3::new(0.6, 1.5, 8.0);
    let target = Vec3::new(0.2, 1.0, 0.0);
    let mut camera = Camera::new(eye, target, Vec3::Y, 35.0, film.aspect());
    let focus_distance = camera.depth_of(HERO_FOCUS);
    camera.set_lens(0.12, focus_distance);
    let mut random = Random::new(SEED);
    render(
        &camera,
        &hero_scene(),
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

/// Step 6: the mirror scene from step 4, with the reflected rays'
/// epsilon set to `reflect_t_min`. 0 shows the bug: a reflected ray
/// starts a tiny bit inside or outside its surface and often hits that
/// same surface again at t close to 0, so the chrome ball gets speckles
/// and the floor stops showing the spheres. 1e-3 is the fix.
fn render_reflection_bug(reflect_t_min: f32, file_name: &str) {
    let start = Instant::now();
    let mut film = Film::new(WIDTH, HEIGHT);
    let camera = studio_camera(film.aspect());
    let mut scene = studio_scene(StudioLight::Area(2), Reflections::On(0.0));
    scene.reflect_t_min = reflect_t_min;
    let mut random = Random::new(SEED);
    render(&camera, &scene, &mut film, 4, &mut random);
    film.save(file_name);
    println!(
        "wrote {} in {:.1} s",
        file_name,
        start.elapsed().as_secs_f32()
    );
}

/// Step 7: the measurement scene: the studio with every effect on
/// (area light with 1 sample per ray, lens focused on the white sphere,
/// glossy reflection), so each ray makes one random choice per effect.
fn measurement_render(width: u32, height: u32, samples_per_side: u32) -> Film {
    let mut film = Film::new(width, height);
    let mut camera = studio_camera(film.aspect());
    camera.set_lens(APERTURE_RADIUS, camera.depth_of(WHITE_CENTER));
    let scene = studio_scene(StudioLight::Area(1), Reflections::On(0.1));
    let mut random = Random::new(SEED);
    render(&camera, &scene, &mut film, samples_per_side, &mut random);
    film
}

/// Root-mean-square error between two images of the same size: how far,
/// on average, each color channel of `image` is from `reference`, on a
/// 0-1 scale. Smaller = less noise.
fn rms_error(image: &Film, reference: &Film) -> f32 {
    let mut sum = 0.0;
    for y in 0..image.height() {
        for x in 0..image.width() {
            let a = image.get_pixel(x, y).clamped();
            let b = reference.get_pixel(x, y).clamped();
            sum +=
                (a.r - b.r) * (a.r - b.r) + (a.g - b.g) * (a.g - b.g) + (a.b - b.b) * (a.b - b.b);
        }
    }
    let count = (image.width() * image.height() * 3) as f32;
    (sum / count).sqrt()
}

/// Step 7: render time and noise against rays per pixel. The reference
/// is 32 x 32 = 1024 rays per pixel, close enough to noise-free.
/// Monte Carlo theory says the error should halve every time the
/// number of rays goes up 4 times (error ~ 1 / sqrt(rays)).
fn measure_samples() {
    let width = 512;
    let height = 384;
    println!(
        "measurement: {} x {}, 1 thread, 0 triangles (3 spheres and a floor plane)",
        width, height
    );

    let start = Instant::now();
    let reference = measurement_render(width, height, 32);
    println!(
        "reference (1024 rays per pixel) took {:.1} s",
        start.elapsed().as_secs_f32()
    );

    let mut csv = String::from("rays_per_pixel,seconds,rms_error\n");
    for n in [1, 2, 4, 8] {
        let start = Instant::now();
        let film = measurement_render(width, height, n);
        let seconds = start.elapsed().as_secs_f32();
        let error = rms_error(&film, &reference);
        println!(
            "{:>4} rays per pixel: {:>6.2} s, RMS error {:.4}",
            n * n,
            seconds,
            error
        );
        csv += &format!("{},{:.3},{:.5}\n", n * n, seconds, error);
    }
    std::fs::write("measurement.csv", csv).expect("could not write measurement.csv");
    println!("wrote measurement.csv");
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

    // Step 5: the hero image. 64 rays per pixel, each with 2 x 2 light
    // samples, so the soft shadows and the blur come out smooth.
    render_hero(HERO_WIDTH, HERO_HEIGHT, 8, "final_hero.png");

    // Step 6: the bug and its fix, same camera and samples.
    render_reflection_bug(0.0, "final_bug_reflect_eps_0.png");
    render_reflection_bug(1e-3, "final_bug_reflect_eps_fixed.png");

    // Step 7: render time and noise against rays per pixel.
    measure_samples();
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small image with every pixel the same color.
    fn flat_film(value: f32) -> Film {
        let mut film = Film::new(4, 3);
        for y in 0..3 {
            for x in 0..4 {
                film.set_pixel(x, y, Color::new(value, value, value));
            }
        }
        film
    }

    #[test]
    fn same_image_has_zero_error() {
        let a = flat_film(0.4);
        assert_eq!(rms_error(&a, &a), 0.0);
    }

    #[test]
    fn error_is_the_size_of_the_difference() {
        // Every channel of every pixel is off by 0.25, so the
        // root-mean-square error is exactly 0.25.
        let a = flat_film(0.5);
        let b = flat_film(0.25);
        assert!((rms_error(&a, &b) - 0.25).abs() < 1e-6);
    }
}
