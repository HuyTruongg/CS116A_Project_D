//! scene.rs
//!
//! A 'Scene' holds every shape (of any kind, through the 'Shape' trait),
//! the lights, an ambient light level, and a background color.
//! It provides:
//!     nearest_hit: what does this viewing ray see first?
//!     any_hit: is anything at all in the way? (shadow rays)

use crate::camera::Ray;
use crate::film::Color;
use crate::light::{AreaLight, PointLight};
use crate::shape::{Hit, Shape};

pub struct Scene {
    /// Every shape in the scene.
    /// 'Box<dyn Shape>' means "any kind of shape", so spheres and planes can share one list.
    pub shapes: Vec<Box<dyn Shape>>,
    pub lights: Vec<PointLight>,
    /// Final project: rectangle lights, for soft shadows.
    pub area_lights: Vec<AreaLight>,
    /// Each area light is sampled at n x n jittered points for every
    /// shadow test (n = this number). More samples = smoother penumbra,
    /// but n x n times as many shadow rays.
    pub light_samples_per_side: u32,
    /// Reflected rays ignore hits closer than this to the surface they
    /// leave (the epsilon fix, Lecture 9 - shadow acne). The hit point is
    /// never exactly on the surface, so without it a reflected ray can
    /// hit its own starting surface. 1e-3 by default; main.rs sets it to
    /// 0 once, on purpose, to render the bug image.
    pub reflect_t_min: f32,
    /// Ia: a small "light from everywhere" that stands in for light
    /// bouncing around the room. Added at every hit, even in shadow.
    pub ambient: Color,
    /// Color for rays that hit nothing.
    pub background: Color,
}

impl Scene {
    /// An empty scene: no shapes, no lights.
    pub fn new(background: Color, ambient: Color) -> Scene {
        Scene {
            shapes: Vec::new(),
            lights: Vec::new(),
            area_lights: Vec::new(),
            light_samples_per_side: 4,
            reflect_t_min: 1e-3,
            ambient,
            background,
        }
    }

    /// Add a shape. Wrap it in a Box first.
    pub fn add_shape(&mut self, shape: Box<dyn Shape>) {
        self.shapes.push(shape);
    }

    pub fn add_light(&mut self, light: PointLight) {
        self.lights.push(light);
    }

    pub fn add_area_light(&mut self, light: AreaLight) {
        self.area_lights.push(light);
    }

    /// The nearest hit with t_min <= t <= t_max, over every shape
    /// (Lecture 7 - slide 6)
    ///
    /// Once something is hit at t, only hits closer than t matter, so t
    /// becomes the new t_max for the rest of the shapes.
    /// The result doesn't depend on the order the shapes were added.
    pub fn nearest_hit(&self, ray: &Ray, t_min: f32, t_max: f32) -> Option<Hit> {
        let mut closest: Option<Hit> = None;
        let mut closest_t = t_max;

        for shape in &self.shapes {
            match shape.hit(ray, t_min, closest_t) {
                Some(hit) => {
                    closest_t = hit.t;
                    closest = Some(hit);
                }
                None => {} // missed this shape
            }
        }

        closest
    }

    /// Is there ANY hit with t_min <= t <= t_max?
    /// Used for shadow rays, check only whether the light is blocked, not by what.
    /// Stops at the first hit it finds (Lecture 9).
    pub fn any_hit(&self, ray: &Ray, t_min: f32, t_max: f32) -> bool {
        for shape in &self.shapes {
            if shape.hit(ray, t_min, t_max).is_some() {
                return true; // something blocks the ray
            }
        }
        false // checked every shape, nothing in the way
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::Material;
    use crate::plane::Plane;
    use crate::sphere::Sphere;
    use glam::Vec3;

    const EPS: f32 = 1e-4;

    /// A red sphere sitting on a white ground plane. 'sphere_first'
    /// decides which one is added to the scene first.
    fn sphere_on_ground(sphere_first: bool) -> Scene {
        let red = Material::new(Color::new(1.0, 0.0, 0.0), Color::BLACK, 1.0);
        let white = Material::new(Color::new(1.0, 1.0, 1.0), Color::BLACK, 1.0);
        let sphere = Sphere::new(Vec3::new(0.0, 1.0, 0.0), 1.0, red);
        let ground = Plane::new(Vec3::ZERO, Vec3::Y, white);

        let mut scene = Scene::new(Color::BLACK, Color::BLACK);
        if sphere_first {
            scene.add_shape(Box::new(sphere));
            scene.add_shape(Box::new(ground));
        } else {
            scene.add_shape(Box::new(ground));
            scene.add_shape(Box::new(sphere));
        }
        scene
    }

    #[test]
    fn nearest_hit_picks_the_closer_shape_in_any_order() {
        // Looking straight down at the top of the sphere: the sphere
        // (t = 2) is in front of the ground (t = 4).
        let ray = Ray::new(Vec3::new(0.0, 4.0, 0.0), Vec3::new(0.0, -1.0, 0.0));

        let hit = sphere_on_ground(true)
            .nearest_hit(&ray, EPS, f32::INFINITY)
            .expect("should hit");
        assert!((hit.t - 2.0).abs() < EPS);
        assert_eq!(hit.material.diffuse, Color::new(1.0, 0.0, 0.0));

        let hit = sphere_on_ground(false)
            .nearest_hit(&ray, EPS, f32::INFINITY)
            .expect("should hit");
        assert!((hit.t - 2.0).abs() < EPS);
        assert_eq!(hit.material.diffuse, Color::new(1.0, 0.0, 0.0));
    }

    #[test]
    fn nearest_hit_returns_none_when_nothing_is_hit() {
        let ray = Ray::new(Vec3::new(0.0, 4.0, 0.0), Vec3::new(0.0, 1.0, 0.0));
        assert!(
            sphere_on_ground(true)
                .nearest_hit(&ray, EPS, f32::INFINITY)
                .is_none()
        );
    }

    #[test]
    fn any_hit_respects_t_max() {
        // From the ground beside the sphere, toward a light behind it.
        let scene = sphere_on_ground(true);
        let ray = Ray::new(
            Vec3::new(-3.0, 0.0, 0.0),
            Vec3::new(1.0, 0.25, 0.0).normalize(),
        );
        assert!(scene.any_hit(&ray, EPS, f32::INFINITY));
        // ...but if the light is closer than the sphere, nothing blocks it.
        assert!(!scene.any_hit(&ray, EPS, 1.0));
    }
}
