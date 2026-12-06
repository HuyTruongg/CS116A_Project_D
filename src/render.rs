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
use glam::Vec3;

/// Viewing rays ignore hits closer than this to the eye.
const VIEW_T_MIN: f32 = 1e-4;

/// Reflected rays ignore hits closer than this to the surface they
/// leave, for the same reason as shadow rays (Lecture 9 - shadow acne):
/// the hit point is never exactly on the surface, so without it a
/// reflected ray can hit its own starting surface.
const REFLECT_T_MIN: f32 = 1e-3;

/// How many times a ray may bounce. Two mirrors facing each other would
/// otherwise reflect forever.
pub const MAX_DEPTH: u32 = 5;

/// The color seen along one viewing ray.
pub fn trace(ray: &Ray, scene: &Scene, random: &mut Random) -> Color {
    trace_from(ray, scene, random, VIEW_T_MIN, 0)
}

/// The color seen along `ray`, which has already bounced `depth` times.
///
/// Final project, step 4: a reflective surface mixes its own color with
/// the color seen along its reflected ray (Whitted 1980; glossy: Cook
/// et al. 1984):
///   color = (1 - k) local  +  k reflected,    k = reflectivity
fn trace_from(ray: &Ray, scene: &Scene, random: &mut Random, t_min: f32, depth: u32) -> Color {
    let hit = match scene.nearest_hit(ray, t_min, f32::INFINITY) {
        Some(hit) => hit,
        None => return scene.background,
    };

    // The surface's own color: ambient + lights + shadows.
    let local = shade_pixel(&hit, ray, scene, random);

    let k = hit.material.reflectivity;
    if k <= 0.0 || depth >= MAX_DEPTH {
        return local; // not reflective, or bounced too often already
    }

    // The mirror direction, then pushed off it for a glossy surface.
    let d = ray.direction.normalize();
    let mirror = reflect(d, hit.normal);
    let direction = glossy_direction(mirror, hit.normal, hit.material.roughness, random);

    let bounce = Ray::new(hit.point, direction);
    let reflected = trace_from(&bounce, scene, random, REFLECT_T_MIN, depth + 1);

    let mut color = local * (1.0 - k);
    color += reflected * k;
    color
}

/// Mirror reflection of direction `d` about the unit normal `n`
/// (Lecture 10):  r = d - 2 (d·n) n
pub fn reflect(d: Vec3, n: Vec3) -> Vec3 {
    d - n * (2.0 * d.dot(n))
}

/// A direction near the mirror direction, for glossy reflection.
/// `roughness` = 0 gives the mirror direction itself. Otherwise: add a
/// random point from a ball of radius `roughness` to the (unit) mirror
/// direction. The bigger the ball, the further the reflected rays spread,
/// and the blurrier the reflection.
///
/// A direction that ends up pointing into the surface would reflect from
/// inside the object, so then the mirror direction is used instead.
pub fn glossy_direction(mirror: Vec3, n: Vec3, roughness: f32, random: &mut Random) -> Vec3 {
    if roughness <= 0.0 {
        return mirror;
    }
    let direction = (mirror.normalize() + random.in_unit_ball() * roughness).normalize();
    if direction.dot(n) <= 0.0 {
        return mirror;
    }
    direction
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

    // ---- Final project, step 4: reflection ----

    use crate::plane::Plane;

    #[test]
    fn reflect_bounces_off_the_floor() {
        let r = reflect(Vec3::new(1.0, -1.0, 0.0), Vec3::Y);
        assert!((r - Vec3::new(1.0, 1.0, 0.0)).length() < 1e-6);
    }

    /// A black mirror floor (all of its color comes from the reflection)
    /// and a red ball above it. Ambient light 1 and no lights, so the
    /// ball's color is just its red.
    fn mirror_scene(roughness: f32) -> Scene {
        let mut scene = Scene::new(Color::BLACK, Color::new(1.0, 1.0, 1.0));
        let mirror = Material::new(Color::BLACK, Color::BLACK, 1.0).with_reflection(1.0, roughness);
        scene.add_shape(Box::new(Plane::new(Vec3::ZERO, Vec3::Y, mirror)));
        let red = Material::new(Color::new(1.0, 0.0, 0.0), Color::BLACK, 1.0);
        scene.add_shape(Box::new(Sphere::new(Vec3::new(0.0, 2.0, 0.0), 0.5, red)));
        scene
    }

    #[test]
    fn mirror_floor_shows_the_ball() {
        // Looking down at the floor at (-2, 0, 0); the mirror ray goes
        // up and to the right, straight into the ball at (0, 2, 0).
        let ray = Ray::new(Vec3::new(-3.0, 1.0, 0.0), Vec3::new(1.0, -1.0, 0.0));
        let c = trace(&ray, &mirror_scene(0.0), &mut Random::new(1));
        assert!(c.r > 0.9 && c.g < 0.01, "got {:?}", c);
    }

    #[test]
    fn mirror_floor_away_from_the_ball_shows_the_background() {
        let ray = Ray::new(Vec3::new(-3.0, 1.0, 3.0), Vec3::new(1.0, -1.0, 0.0));
        let c = trace(&ray, &mirror_scene(0.0), &mut Random::new(1));
        assert!(c.r < 0.01);
    }

    #[test]
    fn two_facing_mirrors_stop_after_max_depth() {
        // Mirrors at y = 0 and y = 1: without MAX_DEPTH this ray would
        // bounce between them forever.
        let mut scene = Scene::new(Color::BLACK, Color::BLACK);
        let mirror = Material::new(Color::BLACK, Color::BLACK, 1.0).with_reflection(1.0, 0.0);
        scene.add_shape(Box::new(Plane::new(Vec3::ZERO, Vec3::Y, mirror)));
        scene.add_shape(Box::new(Plane::new(
            Vec3::new(0.0, 1.0, 0.0),
            -Vec3::Y,
            mirror,
        )));
        let ray = Ray::new(Vec3::new(0.0, 0.5, 0.0), Vec3::new(1.0, -1.0, 0.0));
        let c = trace(&ray, &scene, &mut Random::new(1));
        assert_eq!(c, Color::BLACK);
    }

    #[test]
    fn glossy_directions_spread_around_the_mirror_direction() {
        let mut random = Random::new(9);
        let mirror = Vec3::new(1.0, 1.0, 0.0).normalize();
        // Roughness 0: exactly the mirror direction.
        assert_eq!(glossy_direction(mirror, Vec3::Y, 0.0, &mut random), mirror);
        // Roughness 0.3: unit vectors, above the surface, close to the
        // mirror direction but not all the same.
        let mut smallest_dot: f32 = 1.0;
        for _ in 0..200 {
            let g = glossy_direction(mirror, Vec3::Y, 0.3, &mut random);
            assert!((g.length() - 1.0).abs() < 1e-5);
            assert!(g.dot(Vec3::Y) > 0.0);
            smallest_dot = smallest_dot.min(g.dot(mirror));
        }
        assert!(smallest_dot < 0.99); // they spread...
        assert!(smallest_dot > 0.9); // ...but not far (within about 25 degrees)
    }
}
