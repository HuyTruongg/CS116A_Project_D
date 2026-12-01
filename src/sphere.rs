//! sphere.rs
//!
//! A sphere shape: a center c and a radius R.
//! The center is stored as the translation of the sphere's 'Transform'
//!
//! A sphere can also carry an image texture. Then the color of
//! each hit point is looked up in the image instead of being one color.
//!
use crate::camera::Ray;
use crate::material::Material;
use crate::shape::{Hit, Shape, Transform};
use crate::texture::Texture;
use glam::Vec3;
use std::f32::consts::PI;

#[derive(Debug, Clone)]
pub struct Sphere {
    pub transform: Transform, // translation = the sphere's center
    pub radius: f32,
    pub material: Material,
    /// An image wrapped around the sphere, or None for one plain color.
    pub texture: Option<Texture>,
}

impl Sphere {
    /// A sphere with the given center and radius.
    pub fn new(center: Vec3, radius: f32, material: Material) -> Sphere {
        Sphere {
            transform: Transform::new(center, Vec3::ZERO, Vec3::ONE),
            radius,
            material,
            texture: None,
        }
    }

    /// A sphere with an image wrapped around it. The image's colors
    /// replace the material's diffuse color; its specular stays.
    pub fn with_texture(center: Vec3, radius: f32, material: Material, texture: Texture) -> Sphere {
        let mut sphere = Sphere::new(center, radius, material);
        sphere.texture = Some(texture);
        sphere
    }
}

/// Spherical (u, v) for a point on the sphere.
///    `n` is the unit vector from the center to the point.
///     u: the angle around the sphere (longitude), 0 to 1
///     v: the angle down from the north pole (latitude), 0 at the top, 1 at the bottom
pub fn spherical_uv(n: Vec3) -> (f32, f32) {
    // Angle around the y axis, from -PI to PI. atan2(-z, x)
    let mut phi = (-n.z).atan2(n.x);
    if phi < 0.0 {
        phi += 2.0 * PI; // now 0 to 2 PI
    }

    // Angle down from the north pole, 0 to PI. Rounding can push n.y a
    // hair past 1 or -1, where acos gives NaN, so keep it in range.
    let mut y = n.y;
    if y > 1.0 {
        y = 1.0;
    }
    if y < -1.0 {
        y = -1.0;
    }
    let theta = y.acos();

    let u = phi / (2.0 * PI);
    let v = theta / PI;
    (u, v)
}

impl Shape for Sphere {
    /// Ray vs. sphere
    ///
    /// A point p is on the sphere when (p - c)·(p - c) - R^2 = 0.
    /// Substituting p = e + t d gives a quadratic  A t^2 + B t + C = 0:
    ///  A = d·d,   B = 2 d·(e - c),   C = (e - c)·(e - c) - R^2
    fn hit(&self, ray: &Ray, t_min: f32, t_max: f32) -> Option<Hit> {
        let e = ray.origin;
        let d = ray.direction;
        let c = self.transform.translation; // the center
        let r = self.radius;

        let ec = e - c;
        let a = d.dot(d);
        let b = 2.0 * d.dot(ec);
        let cc = ec.dot(ec) - r * r;

        let disc = b * b - 4.0 * a * cc;
        if disc < 0.0 {
            return None; // the ray misses
        }
        let sq = disc.sqrt();

        // Near root first, if it's out of range (behind us, or the ray
        // starts inside the sphere), try the far root
        let mut t = (-b - sq) / (2.0 * a);
        if t < t_min || t > t_max {
            t = (-b + sq) / (2.0 * a);
            if t < t_min || t > t_max {
                return None;
            }
        }

        let p = ray.at(t);

        // The normal points straight out from the center; dividing by R
        // makes it unit length. If the ray started inside the sphere, that
        // normal points away from the viewer, so flip it.
        let outward = (p - c) / r;
        let mut n = outward;
        if n.dot(d) > 0.0 {
            n = -n;
        }

        // Texture mapping: hit point -> (u, v) -> texel, and the texel
        // becomes this hit's diffuse color in the Blinn-Phong shader.
        // (u, v) uses the outward normal, so it doesn't depend on which
        // side the ray came from.
        let mut material = self.material;
        match &self.texture {
            Some(texture) => {
                let (u, v) = spherical_uv(outward);
                material.diffuse = texture.color_at(u, v);
            }
            None => {} // plain color: keep the material as it is
        }

        Some(Hit {
            t,
            point: p,
            normal: n,
            material,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::film::Color;

    const EPS: f32 = 1e-4;
    const NO_LIMIT: f32 = f32::INFINITY;

    fn red() -> Material {
        Material::new(Color::new(1.0, 0.0, 0.0), Color::BLACK, 1.0)
    }

    fn approx_eq(a: Vec3, b: Vec3) -> bool {
        (a - b).length() < EPS
    }

    #[test]
    fn center_is_stored_in_the_transform() {
        let s = Sphere::new(Vec3::new(1.0, 2.0, 3.0), 0.5, red());
        assert_eq!(s.transform.translation, Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(s.radius, 0.5);
    }

    #[test]
    fn ray_through_center_hits_near_side() {
        // Radius 2 at (0,0,-5): the near surface is at z = -3, so t = 3.
        let s = Sphere::new(Vec3::new(0.0, 0.0, -5.0), 2.0, red());
        let ray = Ray::new(Vec3::ZERO, Vec3::new(0.0, 0.0, -1.0));
        let hit = s.hit(&ray, EPS, NO_LIMIT).expect("should hit");
        assert!((hit.t - 3.0).abs() < EPS);
        assert!(approx_eq(hit.point, Vec3::new(0.0, 0.0, -3.0)));
        assert!(approx_eq(hit.normal, Vec3::new(0.0, 0.0, 1.0)));
    }

    #[test]
    fn t_is_correct_even_with_unnormalized_direction() {
        // Direction has length 2, so the same surface point is at t = 1.5.
        let s = Sphere::new(Vec3::new(0.0, 0.0, -5.0), 2.0, red());
        let ray = Ray::new(Vec3::ZERO, Vec3::new(0.0, 0.0, -2.0));
        let hit = s.hit(&ray, EPS, NO_LIMIT).expect("should hit");
        assert!((hit.t - 1.5).abs() < EPS);
        assert!(approx_eq(hit.point, Vec3::new(0.0, 0.0, -3.0)));
    }

    #[test]
    fn miss_returns_none() {
        let s = Sphere::new(Vec3::new(0.0, 0.0, -5.0), 1.0, red());
        let ray = Ray::new(Vec3::new(3.0, 0.0, 0.0), Vec3::new(0.0, 0.0, -1.0));
        assert!(s.hit(&ray, EPS, NO_LIMIT).is_none());
    }

    #[test]
    fn sphere_behind_ray_returns_none() {
        let s = Sphere::new(Vec3::new(0.0, 0.0, 5.0), 1.0, red());
        let ray = Ray::new(Vec3::ZERO, Vec3::new(0.0, 0.0, -1.0));
        assert!(s.hit(&ray, EPS, NO_LIMIT).is_none());
    }

    #[test]
    fn t_max_cuts_off_hits_that_are_too_far() {
        // The hit is at t = 4; a t_max of 3 must reject it.
        let s = Sphere::new(Vec3::new(0.0, 0.0, -5.0), 1.0, red());
        let ray = Ray::new(Vec3::ZERO, Vec3::new(0.0, 0.0, -1.0));
        assert!(s.hit(&ray, EPS, 3.0).is_none());
        assert!(s.hit(&ray, EPS, 5.0).is_some());
    }

    #[test]
    fn ray_from_inside_hits_exit_and_normal_faces_the_ray() {
        let s = Sphere::new(Vec3::ZERO, 2.0, red());
        let ray = Ray::new(Vec3::ZERO, Vec3::new(0.0, 0.0, -1.0));
        let hit = s.hit(&ray, EPS, NO_LIMIT).expect("should hit exit");
        assert!((hit.t - 2.0).abs() < EPS);
        // Outward normal is (0,0,-1); flipped to face back along the ray.
        assert!(approx_eq(hit.normal, Vec3::new(0.0, 0.0, 1.0)));
    }

    #[test]
    fn hit_carries_the_spheres_material() {
        let blue = Material::new(Color::new(0.0, 0.0, 1.0), Color::BLACK, 1.0);
        let s = Sphere::new(Vec3::new(0.0, 0.0, -5.0), 1.0, blue);
        let ray = Ray::new(Vec3::ZERO, Vec3::new(0.0, 0.0, -1.0));
        let hit = s.hit(&ray, EPS, NO_LIMIT).expect("should hit");
        assert_eq!(hit.material, blue);
    }

    // ---- Stage 4: texture mapping ----

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() < EPS
    }

    #[test]
    fn poles_are_the_top_and_bottom_of_the_image() {
        let (_, v_north) = spherical_uv(Vec3::Y);
        let (_, v_south) = spherical_uv(-Vec3::Y);
        assert!(close(v_north, 0.0)); // north pole = top row
        assert!(close(v_south, 1.0)); // south pole = bottom row
        let (_, v_equator) = spherical_uv(Vec3::X);
        assert!(close(v_equator, 0.5));
    }

    #[test]
    fn u_goes_around_the_sphere() {
        // Seen from above, going around +x -> -z -> -x -> +z.
        let (u, _) = spherical_uv(Vec3::X);
        assert!(close(u, 0.0));
        let (u, _) = spherical_uv(-Vec3::Z);
        assert!(close(u, 0.25));
        let (u, _) = spherical_uv(-Vec3::X);
        assert!(close(u, 0.5));
        let (u, _) = spherical_uv(Vec3::Z);
        assert!(close(u, 0.75));
    }

    #[test]
    fn image_is_not_mirrored() {
        // A camera on +z looking at the sphere sees -x on its left and +x
        // on its right. u must grow from left to right, like in the image.
        let (u_left, _) = spherical_uv(Vec3::new(-0.6, 0.0, 0.8));
        let (u_right, _) = spherical_uv(Vec3::new(0.6, 0.0, 0.8));
        assert!(u_left < u_right);
    }

    #[test]
    fn textured_sphere_hit_takes_its_color_from_the_image() {
        // 2 x 1 texture: left half green, right half blue. The front of
        // the sphere (+z) has u = 0.75, in the right half.
        let green = Color::new(0.0, 1.0, 0.0);
        let blue = Color::new(0.0, 0.0, 1.0);
        let texture = Texture::new(2, 1, vec![green, blue]);
        let s = Sphere::with_texture(Vec3::ZERO, 1.0, red(), texture);

        let ray = Ray::new(Vec3::new(0.0, 0.0, 5.0), Vec3::new(0.0, 0.0, -1.0));
        let hit = s.hit(&ray, EPS, NO_LIMIT).expect("should hit");
        assert_eq!(hit.material.diffuse, blue);
        // The specular part of the material is kept.
        assert_eq!(hit.material.specular, red().specular);
    }

    #[test]
    fn plain_sphere_keeps_its_color() {
        let s = Sphere::new(Vec3::ZERO, 1.0, red());
        assert!(s.texture.is_none());
        let ray = Ray::new(Vec3::new(0.0, 0.0, 5.0), Vec3::new(0.0, 0.0, -1.0));
        let hit = s.hit(&ray, EPS, NO_LIMIT).expect("should hit");
        assert_eq!(hit.material.diffuse, Color::new(1.0, 0.0, 0.0));
    }
}
