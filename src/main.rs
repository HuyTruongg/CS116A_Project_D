//! main.rs
//!
//! Stage 4: Basic Texture Mapping - Earth map
//! Renders 3 1024 x 768 images
//!   - the Earth map wrapped around a sphere with spherical (u, v)
//!   - lit by one point light
//!   - in front of a starfield: a few hundred small, bright spheres on black
//!
//! textures/earth-map.jpg

mod camera;
mod film;
mod light;
mod material;
#[allow(dead_code)]
mod meshes;
#[allow(dead_code)]
mod obj;
#[allow(dead_code)]
mod plane;
#[allow(dead_code)]
mod polymesh;
mod render;
mod scene;
mod shape;
mod sphere;
mod texture;

use camera::Camera;
use film::{Color, Film};
use glam::Vec3;
use light::PointLight;
use material::Material;
use render::render;
use scene::Scene;
use sphere::Sphere;
use texture::Texture;

const WIDTH: u32 = 1024;
const HEIGHT: u32 = 768;

/// To check the mapping, switch to "textures/uv-grid.png"
const EARTH_TEXTURE: &str = "textures/earth-map.jpg";

/// How many stars, and the same seed every run so the stars don't move.
const STAR_COUNT: u32 = 400;
const STAR_SEED: u32 = 116;

/// A random number generator
struct Random {
    state: u32,
}

impl Random {
    fn new(seed: u32) -> Random {
        Random { state: seed }
    }

    /// The next random number, from 0 up to (not including) 1.
    fn next(&mut self) -> f32 {
        // state = state * 1664525 + 1013904223, letting the number wrap
        // around past the largest u32 instead of overflowing.
        self.state = self.state.wrapping_mul(1664525).wrapping_add(1013904223);
        // The top 24 bits, divided by 2^24, give a number in [0, 1).
        (self.state >> 8) as f32 / 16_777_216.0
    }

    /// A random number from `low` to `high`.
    fn between(&mut self, low: f32, high: f32) -> f32 {
        low + (high - low) * self.next()
    }
}

/// The Earth: the canonical sphere (center at the origin, radius 1) with
/// the Earth map as its texture. Its own color is white, as the
/// assignment asks: the texture replaces it. A small specular highlight
/// makes the oceans glint.
fn earth() -> Sphere {
    let material = Material::new(
        Color::new(1.0, 1.0, 1.0),
        Color::new(0.25, 0.25, 0.25),
        40.0,
    );
    let texture = Texture::load(EARTH_TEXTURE);
    Sphere::with_texture(Vec3::ZERO, 1.0, material, texture)
}

/// Add `STAR_COUNT` small spheres far behind the Earth, as seen from
/// `eye`, spread over the area that camera sees. Each camera angle gets
/// its own starfield, so every picture has stars behind the Earth.
///
/// No glowing materials in this ray tracer -> a star is a
/// sphere with a very bright diffuse color: even the ambient light alone
/// (0.05) makes it bright, so a star shows on its unlit side too.
fn add_stars(scene: &mut Scene, eye: Vec3) {
    // Three directions for this camera, like the camera's own u, v, w:
    // `forward` points from the eye through the Earth, `right` and `up`
    // are across the picture.
    let forward = (Vec3::ZERO - eye).normalize();
    let right = forward.cross(Vec3::Y).normalize();
    let up = right.cross(forward);

    let mut random = Random::new(STAR_SEED);

    for _ in 0..STAR_COUNT {
        let across = random.between(-30.0, 30.0);
        let height = random.between(-22.0, 22.0);
        let distance = random.between(30.0, 50.0); // behind the Earth
        let radius = random.between(0.05, 0.13);
        let center = forward * distance + right * across + up * height;

        // Mostly white, some a little blue, some a little yellow.
        let kind = random.next();
        let mut tint = Color::new(1.0, 1.0, 1.0);
        if kind < 0.2 {
            tint = Color::new(0.75, 0.85, 1.0); // blue-white
        } else if kind < 0.35 {
            tint = Color::new(1.0, 0.92, 0.75); // yellow-white
        }
        let brightness = random.between(6.0, 20.0);

        let star = Material::new(tint * brightness, Color::BLACK, 1.0);
        scene.add_shape(Box::new(Sphere::new(center, radius, star)));
    }
}

/// The Earth against a starfield (placed behind the Earth as seen from
/// `eye`), lit by one white point light, the Sun, from the upper left.
/// The light is the same for every camera angle.
fn earth_scene(eye: Vec3) -> Scene {
    let background = Color::BLACK;
    let ambient = Color::new(0.05, 0.05, 0.05);
    let mut scene = Scene::new(background, ambient);

    scene.add_shape(Box::new(earth()));
    add_stars(&mut scene, eye);

    scene.add_light(PointLight::new(
        Vec3::new(-6.0, 3.0, 9.0),
        Color::new(1.0, 1.0, 1.0),
    ));

    scene
}

// The three camera positions. Every camera looks at the Earth's center
// from about 3.7 away, so the Earth is the same size in each picture.

/// Angle 1: a little above the equator: Asia, India and the Indian Ocean.
const EYE_ASIA: Vec3 = Vec3::new(0.0, 0.8, 3.6);
/// Angle 2: from the left, closer to the Sun: Africa and Europe, almost
/// fully lit.
const EYE_AFRICA: Vec3 = Vec3::new(-3.4, 0.7, 1.4);
/// Angle 3: high above the Arctic, on the Sun's side, looking down at
/// the North Pole, Europe and Russia.
const EYE_NORTH: Vec3 = Vec3::new(-1.04, 3.2, 1.54);

/// A camera at `eye` looking at the Earth's center.
fn earth_camera(eye: Vec3, aspect: f32) -> Camera {
    let target = Vec3::ZERO;
    Camera::new(eye, target, Vec3::Y, 40.0, aspect)
}

/// Render the Earth scene from `eye` and save it as `file_name`.
fn render_earth(eye: Vec3, file_name: &str) {
    let mut film = Film::new(WIDTH, HEIGHT);
    let camera = earth_camera(eye, film.aspect());
    render(&camera, &earth_scene(eye), &mut film);
    film.save(file_name);
    println!("wrote {}", file_name);
}

fn main() {
    render_earth(EYE_ASIA, "stage4_1_earth_asia.png");
    render_earth(EYE_AFRICA, "stage4_2_earth_africa.png");
    render_earth(EYE_NORTH, "stage4_3_earth_north.png");
}
