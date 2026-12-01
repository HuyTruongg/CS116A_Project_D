//! plane.rs
//!
//! An infinite plane shape: a point a on the plane plus a unit normal n
//! (Lecture 7).
//! The point is stored as the translation of the plane's 'Transform'.

use crate::camera::Ray;
use crate::material::Material;
use crate::shape::{Hit, Shape, Transform};
use glam::Vec3;

#[derive(Debug, Clone, Copy)]
pub struct Plane {
    pub transform: Transform, // translation = a point on the plane
    pub normal: Vec3,         // unit normal
    pub material: Material,
}

impl Plane {
    /// The plane through 'point' with the given 'normal'. The normal can
    /// be any length; it is made unit length here.
    pub fn new(point: Vec3, normal: Vec3, material: Material) -> Plane {
        Self {
            transform: Transform::new(point, Vec3::ZERO, Vec3::ONE),
            normal: normal.normalize(),
            material,
        }
    }
}

impl Shape for Plane {
    /// Ray vs. plane (Lecture 7-"Ray–Plane in Code")
    ///
    /// A point p is on the plane when (p - a)·n = 0.
    /// Substituting p = e + t d and solving for t:
    /// t = (a - e)·n / (d·n)
    fn hit(&self, ray: &Ray, t_min: f32, t_max: f32) -> Option<Hit> {
        let e = ray.origin;
        let d = ray.direction;
        let a = self.transform.translation; // a point on the plane
        let n = self.normal;

        let denom = d.dot(n);
        if denom.abs() < 1e-6 {
            return None; // parallel to the plane
        }

        let t = (a - e).dot(n) / denom;
        if t < t_min || t > t_max {
            return None; // behind us, or farther than something already found
        }

        // Make the normal face the ray: if d·n > 0 we hit the back face
        let mut facing_normal = n;
        if denom > 0.0 {
            facing_normal = -n;
        }

        Some(Hit {
            t,
            point: ray.at(t),
            normal: facing_normal,
            material: self.material,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::film::Color;

    const EPS: f32 = 1e-4;
    const NO_LIMIT: f32 = f32::INFINITY;

    fn white() -> Material {
        Material::new(Color::new(1.0, 1.0, 1.0), Color::BLACK, 1.0)
    }

    fn ground() -> Plane {
        Plane::new(Vec3::ZERO, Vec3::Y, white())
    }

    fn approx_eq(a: Vec3, b: Vec3) -> bool {
        (a - b).length() < EPS
    }

    #[test]
    fn point_is_stored_in_the_transform_and_normal_is_unit() {
        let p = Plane::new(Vec3::new(0.0, -1.0, 0.0), Vec3::new(0.0, 5.0, 0.0), white());
        assert_eq!(p.transform.translation, Vec3::new(0.0, -1.0, 0.0));
        assert!(approx_eq(p.normal, Vec3::Y));
    }

    #[test]
    fn ray_looking_down_hits_the_ground() {
        let ray = Ray::new(Vec3::new(0.0, 2.0, 0.0), Vec3::new(0.0, -1.0, 0.0));
        let hit = ground().hit(&ray, EPS, NO_LIMIT).expect("should hit");
        assert!((hit.t - 2.0).abs() < EPS);
        assert!(approx_eq(hit.point, Vec3::ZERO));
        assert!(approx_eq(hit.normal, Vec3::Y));
    }

    #[test]
    fn slanted_ray_hits_at_the_right_point() {
        // From (0,1,0) heading (1,-1,0): reaches y = 0 at x = 1.
        let ray = Ray::new(Vec3::new(0.0, 1.0, 0.0), Vec3::new(1.0, -1.0, 0.0));
        let hit = ground().hit(&ray, EPS, NO_LIMIT).expect("should hit");
        assert!(approx_eq(hit.point, Vec3::new(1.0, 0.0, 0.0)));
    }

    #[test]
    fn parallel_ray_misses() {
        let ray = Ray::new(Vec3::new(0.0, 1.0, 0.0), Vec3::new(1.0, 0.0, 0.0));
        assert!(ground().hit(&ray, EPS, NO_LIMIT).is_none());
    }

    #[test]
    fn plane_behind_the_ray_misses() {
        let ray = Ray::new(Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, 1.0, 0.0));
        assert!(ground().hit(&ray, EPS, NO_LIMIT).is_none());
    }

    #[test]
    fn hit_from_below_flips_the_normal_toward_the_ray() {
        let ray = Ray::new(Vec3::new(0.0, -3.0, 0.0), Vec3::new(0.0, 1.0, 0.0));
        let hit = ground().hit(&ray, EPS, NO_LIMIT).expect("should hit");
        assert!(approx_eq(hit.normal, -Vec3::Y));
    }

    #[test]
    fn tilted_plane_uses_its_point_and_normal() {
        // A wall facing +Z, passing through z = -4.
        let wall = Plane::new(Vec3::new(0.0, 0.0, -4.0), Vec3::Z, white());
        let ray = Ray::new(Vec3::new(1.0, 2.0, 0.0), Vec3::new(0.0, 0.0, -1.0));
        let hit = wall.hit(&ray, EPS, NO_LIMIT).expect("should hit");
        assert!((hit.t - 4.0).abs() < EPS);
        assert!(approx_eq(hit.point, Vec3::new(1.0, 2.0, -4.0)));
        assert!(approx_eq(hit.normal, Vec3::Z));
    }
}
