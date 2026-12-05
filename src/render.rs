//! Ray Tracer - Stage 2, extended for the final project
//!
//! The render loop (Lecture 6- slide 4): for every
//! pixel, fire viewing rays, find what they hit, shade them with
//! `shade_pixel`, and store the color on the film.
//!
//! Final project, step 1: jittered supersampling (Cook, "Stochastic
//! sampling in computer graphics", 1986). One ray through the pixel
//! center gives jagged edges (aliasing). Instead, split the pixel into
//! an n x n grid of small cells, fire one ray through a random point in
//! each cell, and average the colors:
//!
//!   +---+---+---+
//!   | . |  .|.  |    one random point per cell ("jittered"):
//!   +---+---+---+    spread out like a grid, so no big gaps,
//!   |  .| . |   |    but random inside each cell, so no regular
//!   +---+---+---+    pattern for the eye to notice.
//!   |.  |   | . |
//!   +---+---+---+
//!

use crate::camera::{Camera, Ray};
use crate::film::{Color, Film};
use crate::material::shade_pixel;
use crate::random::Random;
use crate::scene::Scene;

/// Viewing rays ignore hits closer than this to the eye.
const VIEW_T_MIN: f32 = 1e-4;

/// The color seen along one viewing ray.
pub fn trace(ray: &Ray, scene: &Scene, random: &mut Random) -> Color {
    match scene.nearest_hit(ray, VIEW_T_MIN, f32::INFINITY) {
        Some(hit) => shade_pixel(&hit, ray, scene, random),
        None => scene.background,
    }
}

/// Render `scene` through `camera` into `film`.
///
/// `samples_per_side` = n: each pixel gets n x n jittered rays.
///   n = 1: one ray through the pixel center (the base renderer, as in
///          Stages 1-4, with no randomness at all)
///   n = 4: 16 rays per pixel, smooth edges
pub fn render(
    camera: &Camera,
    scene: &Scene,
    film: &mut Film,
    samples_per_side: u32,
    random: &mut Random,
) {
    let width = film.width() as f32;
    let height = film.height() as f32;
    let n = samples_per_side;
    let cell_size = 1.0 / n as f32; // width of one grid cell, in pixels

    for y in 0..film.height() {
        for x in 0..film.width() {
            let mut sum = Color::BLACK;

            for j in 0..n {
                for i in 0..n {
                    // Where in the pixel this ray goes, from 0 to 1.
                    let mut dx = 0.5; // n = 1: the pixel center
                    let mut dy = 0.5;
                    if n > 1 {
                        // A random point inside cell (i, j).
                        dx = (i as f32 + random.next()) * cell_size;
                        dy = (j as f32 + random.next()) * cell_size;
                    }

                    // Point in the pixel -> (s, t).
                    // t is flipped because film row 0 is the top but the
                    // camera's t = 0 is the bottom.
                    let s = (x as f32 + dx) / width;
                    let t = 1.0 - (y as f32 + dy) / height;

                    let ray = camera.ray_through_lens(s, t, random);
                    sum += trace(&ray, scene, random);
                }
            }

            // The pixel's color is the average of its n x n samples.
            let sample_count = (n * n) as f32;
            film.set_pixel(x, y, sum * (1.0 / sample_count));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::light::PointLight;
    use crate::material::Material;
    use crate::sphere::Sphere;
    use glam::Vec3;

    fn front_camera(aspect: f32) -> Camera {
        Camera::new(Vec3::ZERO, Vec3::new(0.0, 0.0, -1.0), Vec3::Y, 60.0, aspect)
    }

    #[test]
    fn rays_that_miss_get_the_background() {
        let background = Color::new(0.2, 0.4, 0.6);
        let scene = Scene::new(background, Color::BLACK);
        let mut film = Film::new(4, 3);
        render(
            &front_camera(film.aspect()),
            &scene,
            &mut film,
            1,
            &mut Random::new(1),
        );
        for y in 0..3 {
            for x in 0..4 {
                let c = film.get_pixel(x, y);
                assert!((c.r - background.r).abs() < 1e-5);
                assert!((c.g - background.g).abs() < 1e-5);
                assert!((c.b - background.b).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn lit_sphere_center_is_red_and_corner_is_background() {
        // Light right behind the camera: the center of the sphere faces it.
        let red = Material::new(Color::new(1.0, 0.0, 0.0), Color::BLACK, 1.0);
        let mut scene = Scene::new(Color::BLACK, Color::new(0.1, 0.1, 0.1));
        scene.add_shape(Box::new(Sphere::new(Vec3::new(0.0, 0.0, -5.0), 1.0, red)));
        scene.add_light(PointLight::new(
            Vec3::new(0.0, 0.0, 5.0),
            Color::new(1.0, 1.0, 1.0),
        ));

        let mut film = Film::new(11, 11);
        render(
            &front_camera(film.aspect()),
            &scene,
            &mut film,
            1,
            &mut Random::new(1),
        );

        let center = film.get_pixel(5, 5);
        assert!(
            center.r > 0.9,
            "center should be nearly full red, got {:?}",
            center
        );
        assert!(center.g.abs() < 1e-5 && center.b.abs() < 1e-5);
        // A corner misses the sphere entirely.
        assert_eq!(film.get_pixel(0, 0), Color::BLACK);
    }

    #[test]
    fn jittered_samples_are_averaged() {
        // One pixel that sees a small white sphere in the middle of a
        // black background. One ray through the center hits the sphere,
        // so the pixel is fully white. With 4 x 4 jittered rays most of
        // them miss, so the average is mostly black: the true coverage.
        let white = Material::new(Color::new(1.0, 1.0, 1.0), Color::BLACK, 1.0);
        let mut scene = Scene::new(Color::BLACK, Color::new(1.0, 1.0, 1.0));
        scene.add_shape(Box::new(Sphere::new(Vec3::new(0.0, 0.0, -5.0), 1.0, white)));
        let camera = Camera::new(Vec3::ZERO, Vec3::new(0.0, 0.0, -1.0), Vec3::Y, 90.0, 1.0);

        let mut one_ray = Film::new(1, 1);
        render(&camera, &scene, &mut one_ray, 1, &mut Random::new(1));
        assert!(one_ray.get_pixel(0, 0).r > 0.9);

        let mut sixteen_rays = Film::new(1, 1);
        render(&camera, &scene, &mut sixteen_rays, 4, &mut Random::new(1));
        assert!(sixteen_rays.get_pixel(0, 0).r < 0.5);
    }

    #[test]
    fn jittered_flat_background_stays_the_same_color() {
        // Averaging 16 samples of the same color gives that color.
        let background = Color::new(0.2, 0.4, 0.6);
        let scene = Scene::new(background, Color::BLACK);
        let mut film = Film::new(4, 3);
        render(
            &front_camera(film.aspect()),
            &scene,
            &mut film,
            4,
            &mut Random::new(1),
        );
        let c = film.get_pixel(2, 1);
        assert!((c.r - background.r).abs() < 1e-5);
        assert!((c.g - background.g).abs() < 1e-5);
        assert!((c.b - background.b).abs() < 1e-5);
    }
}
