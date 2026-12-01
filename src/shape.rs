//! shape.rs
//!
//! Transform: every shape stores one, holding its translation, rotation, scale.
//! Hit: what a shape reports when a ray hits it.
//! Shape: the trait every kind of shape implements. Because they all share it,
//! the scene can keep them in one list and call 'hit' on each one without
//! knowing which kind it is (Lecture 7-one uniform interface)
//!

use crate::camera::Ray;
use crate::material::Material;
use glam::Vec3;

/// Where a shape sits in the world: translate, rotate, scale.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Transform {
    /// Position in the world.
    pub translation: Vec3,
    /// Rotation about the X, Y, and Z axes, in degrees.
    pub rotation: Vec3,
    /// Size along each axis (1 = unchanged).
    pub scale: Vec3,
}

impl Transform {
    pub fn new(translation: Vec3, rotation: Vec3, scale: Vec3) -> Self {
        Self {
            translation,
            rotation,
            scale,
        }
    }
}

/// (Lecture 7 - slide 4)
#[derive(Debug, Clone, Copy)]
pub struct Hit {
    /// Ray parameter at the hit: point = ray.origin + t * ray.direction.
    pub t: f32,
    /// The hit point.
    pub point: Vec3,
    /// Unit surface normal at the hit, facing back toward the incoming
    /// ray (the side the viewer is on).
    pub normal: Vec3,
    /// The material of the shape that was hit.
    pub material: Material,
}

/// (Lecture 7- slide 5)
pub trait Shape {
    /// Intersect a ray with this shape. Return the nearest hit with
    /// t_min <= t <= t_max, or 'None' if the ray misses
    fn hit(&self, ray: &Ray, t_min: f32, t_max: f32) -> Option<Hit>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_stores_translate_rotate_scale() {
        let t = Transform::new(
            Vec3::new(1.0, 2.0, 3.0),
            Vec3::new(0.0, 45.0, 0.0),
            Vec3::new(2.0, 2.0, 2.0),
        );
        assert_eq!(t.translation, Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(t.rotation, Vec3::new(0.0, 45.0, 0.0));
        assert_eq!(t.scale, Vec3::new(2.0, 2.0, 2.0));
    }
}
