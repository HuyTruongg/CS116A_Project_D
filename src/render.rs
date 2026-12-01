//! Ray Tracer - Stage 2
//!
//! The render loop (Lecture 6- slide 4): for every
//! pixel, fire one viewing ray through its center, find what it hits,
//! shade it with `shade_pixel`, and store the color on the film.
//!

use crate::camera::{Camera, Ray};
use crate::film::{Color, Film};
use crate::material::shade_pixel;
use crate::scene::Scene;

/// Viewing rays ignore hits closer than this to the eye.
const VIEW_T_MIN: f32 = 1e-4;

/// The color seen along one viewing ray.
pub fn trace(ray: &Ray, scene: &Scene) -> Color {
    match scene.nearest_hit(ray, VIEW_T_MIN, f32::INFINITY) {
        Some(hit) => shade_pixel(&hit, ray, scene),
        None => scene.background,
    }
}

/// Render `scene` through `camera` into `film`, one ray per pixel.
pub fn render(camera: &Camera, scene: &Scene, film: &mut Film) {
    let width = film.width() as f32;
    let height = film.height() as f32;

    for y in 0..film.height() {
        for x in 0..film.width() {
            // Pixel center -> (s, t).
            // t is flipped because film row 0 is the top but the camera's
            // t = 0 is the bottom.
            let s = (x as f32 + 0.5) / width;
            let t = 1.0 - (y as f32 + 0.5) / height;

            let ray = camera.ray(s, t);
            let color = trace(&ray, scene);
            film.set_pixel(x, y, color);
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
        render(&front_camera(film.aspect()), &scene, &mut film);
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
        render(&front_camera(film.aspect()), &scene, &mut film);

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
}
