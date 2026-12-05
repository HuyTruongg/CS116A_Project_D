//! Ray Tracer
//! Camera has five parameters:
//!     eye, target, up, vertical field of view (in degrees), and aspect ratio.
//! basis for the Camera:
//!   - an orthonormal basis (u = right, v = up, w = backward), and
//!   - a view plane (lower_left, horizontal, vertical) placed at
//!     distance 1 in front of the eye,
//!
//! camera.ray(s, t) returns the primary ray through the
//! point (s, t) on the view plane, for (s, t) in [0, 1] x [0, 1]
//!
//! Final project, step 3: a thin-lens camera for depth of field (Cook et
//! al. 1984). A pinhole camera starts every ray at one point, so
//! everything is sharp. A real lens has a size: rays start at random
//! points on a round lens and all meet again on the focus plane.
//!
//!        lens (radius = aperture_radius)      focus plane
//!           |                                     |
//!           + .                                   |
//!           |    ' - . _                          |
//!     eye   +  - - - - - - - - - - - - - - - - - -* <- focus point:
//!           |    . - ' ~                          |    sharp
//!           + '                                   |
//!           |<---------- focus_distance --------->|
//!
//! A point ON the focus plane gets all its rays back at one spot: sharp.
//! A point in front of or behind it spreads over a little disk: blurry.
//! A bigger lens = more blur away from the focus plane.

use crate::random::Random;
use glam::Mat4;
use glam::Vec3;
use std::f32::consts::PI;
use std::fmt;

/// A ray with an origin and a (not necessarily normalized) direction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ray {
    pub origin: Vec3,
    pub direction: Vec3,
}

impl Ray {
    pub fn new(origin: Vec3, direction: Vec3) -> Self {
        Ray {
            origin: origin,
            direction: direction,
        }
    }

    pub fn origin(&self) -> Vec3 {
        self.origin
    }

    pub fn direction(&self) -> Vec3 {
        self.direction
    }

    pub fn at(&self, t: f32) -> Vec3 {
        self.origin() + t * self.direction()
    }

    #[allow(dead_code)] // from Stage 1, not used by the final project
    pub fn transform(&self, matrix: Mat4) -> Ray {
        Ray::new(
            matrix.transform_point3(self.origin),
            matrix.transform_vector3(self.direction),
        )
    }
}

impl fmt::Display for Ray {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(
            f,
            "Ray(origin: {}, direction: {})",
            self.origin, self.direction
        )
    }
}

/// A pinhole (perspective) camera, specified by eye/target/up/vfov/aspect.
#[derive(Debug, Clone, Copy)]
pub struct Camera {
    origin: Vec3, // eye position in world space
    u: Vec3,      // unit "right" vector
    v: Vec3,      // unit "up" vector
    w: Vec3,      // unit "backward" vector, the camera looks down -w

    // View plane geometry, placed at distance 1 in front of the eye
    lower_left: Vec3,
    horizontal: Vec3,
    vertical: Vec3,

    // Thin lens (final project). aperture_radius = 0 is a pinhole camera.
    aperture_radius: f32,
    /// Distance from the eye to the focus plane, along the view direction.
    focus_distance: f32,
}

impl Camera {
    /// Build a camera
    /// eye - where the camera sits
    /// target - what the camera looks at (view direction = target - eye)
    /// up - "up hint" used to fix roll about the view direction
    /// vfov_deg - vertical field of view, in degrees (typical 45-90)
    /// aspect - image width / image height
    pub fn new(eye: Vec3, target: Vec3, up: Vec3, vfov_deg: f32, aspect: f32) -> Self {
        //  Field of view => view-plane size at distance d = 1
        let theta = vfov_deg.to_radians();
        let h = (theta * 0.5).tan();
        let viewport_h = 2.0 * h; // view-plane height at d = 1
        let viewport_w = aspect * viewport_h; // and its width

        //  Orthonormal basis (right-handed; camera looks down -w)
        let w = (eye - target).normalize(); // backward
        let u = up.cross(w).normalize(); // right
        let v = w.cross(u); // true up

        //  View plane, one unit in front of the eye along -w
        let horizontal = viewport_w * u;
        let vertical = viewport_h * v;
        let lower_left = eye - horizontal * 0.5 - vertical * 0.5 - w;

        Self {
            origin: eye,
            u,
            v,
            w,
            lower_left,
            horizontal,
            vertical,
            aperture_radius: 0.0, // a pinhole camera until set_lens is called
            focus_distance: 1.0,
        }
    }

    /// Turn the camera into a thin-lens camera: rays start on a round lens
    /// of radius `aperture_radius` and meet on the plane `focus_distance`
    /// in front of the eye. `aperture_radius = 0` makes it a pinhole again.
    pub fn set_lens(&mut self, aperture_radius: f32, focus_distance: f32) {
        self.aperture_radius = aperture_radius;
        self.focus_distance = focus_distance;
    }

    /// How far in front of the eye `point` is, measured along the view
    /// direction. Pass this to set_lens to focus exactly on that point.
    pub fn depth_of(&self, point: Vec3) -> f32 {
        // The camera looks down -w, so "in front" is the -w direction.
        (point - self.origin).dot(-self.w)
    }

    /// The primary (perspective) ray through normalized view-plane
    /// coordinate (s, t), s and t both in [0, 1].
    /// (0, 0) is the lower-left of the image; (1, 1) is the upper-right.
    pub fn ray(&self, s: f32, t: f32) -> Ray {
        // Point on the viewport that this pixel looks through.
        let p = self.lower_left + s * self.horizontal + t * self.vertical;

        // Perspective: every ray leaves the eye; direction is unnormalized.
        Ray::new(self.origin, p - self.origin)
    }

    /// The primary ray through (s, t) for a thin-lens camera.
    /// With no lens (aperture_radius = 0) it is exactly `ray(s, t)` and
    /// uses no random numbers, so the base renderer is unchanged.
    pub fn ray_through_lens(&self, s: f32, t: f32, random: &mut Random) -> Ray {
        let pinhole = self.ray(s, t);
        if self.aperture_radius == 0.0 {
            return pinhole;
        }

        // 1. The focus point: follow the pinhole ray to the focus plane.
        //    Its direction reaches the view plane (distance 1) at length 1
        //    along -w, so multiplying by focus_distance lands on the plane
        //    focus_distance in front of the eye.
        let focus_point = self.origin + pinhole.direction * self.focus_distance;

        // 2. A random point on the lens: a disk of radius aperture_radius
        //    in the camera's u-v plane. The square root keeps the points
        //    evenly spread: without it they bunch up near the center,
        //    because the outer rings of a disk have more area.
        let radius = self.aperture_radius * random.next().sqrt();
        let angle = random.between(0.0, 2.0 * PI);
        let on_lens = self.u * (radius * angle.cos()) + self.v * (radius * angle.sin());
        let start = self.origin + on_lens;

        // 3. The ray from that lens point through the focus point.
        Ray::new(start, focus_point - start)
    }

    #[allow(dead_code)] // used by the tests
    pub fn origin(&self) -> Vec3 {
        self.origin
    }
    #[allow(dead_code)] // used by the tests
    pub fn u(&self) -> Vec3 {
        self.u
    }
    #[allow(dead_code)] // used by the tests
    pub fn v(&self) -> Vec3 {
        self.v
    }
    #[allow(dead_code)] // used by the tests
    pub fn w(&self) -> Vec3 {
        self.w
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EPS: f32 = 1e-5;

    fn approx_eq(a: Vec3, b: Vec3, eps: f32) -> bool {
        (a - b).length() < eps
    }

    /// A simple, hand-checkable camera: eye at the origin, looking down
    /// -Z, world-up as the up hint, 90-degree vertical FOV, square image.
    ///
    /// With vfov = 90deg, h = tan(45deg) = 1, so viewport_h = 2 and
    /// (aspect = 1) viewport_w = 2 as well. That makes the basis and
    /// viewport corners easy to compute by hand:
    ///   w = (0, 0, 1), u = (1, 0, 0), v = (0, 1, 0)
    ///   horizontal = (2, 0, 0), vertical = (0, 2, 0)
    ///   lower_left = eye - (1,0,0) - (0,1,0) - (0,0,1) = (-1, -1, -1)
    fn test_camera() -> Camera {
        let eye = Vec3::new(0.0, 0.0, 0.0);
        let target = Vec3::new(0.0, 0.0, -1.0);
        let up = Vec3::Y;
        Camera::new(eye, target, up, 90.0, 1.0)
    }

    #[test]
    fn basis_is_orthonormal_and_matches_expected_axes() {
        let cam = test_camera();

        // Expected axes for this particular eye/target/up.
        assert!(approx_eq(cam.w(), Vec3::new(0.0, 0.0, 1.0), EPS));
        assert!(approx_eq(cam.u(), Vec3::new(1.0, 0.0, 0.0), EPS));
        assert!(approx_eq(cam.v(), Vec3::new(0.0, 1.0, 0.0), EPS));

        // Orthonormality, for a differently-oriented camera too.
        let cam2 = Camera::new(
            Vec3::new(-0.5, 3.0, 4.4),
            Vec3::new(0.0, 0.6, 0.0),
            Vec3::Y,
            60.0,
            16.0 / 9.0,
        );
        assert!((cam2.u().length() - 1.0).abs() < EPS);
        assert!((cam2.v().length() - 1.0).abs() < EPS);
        assert!((cam2.w().length() - 1.0).abs() < EPS);
        assert!(cam2.u().dot(cam2.v()).abs() < EPS);
        assert!(cam2.v().dot(cam2.w()).abs() < EPS);
        assert!(cam2.u().dot(cam2.w()).abs() < EPS);
    }

    #[test]
    fn ray_through_center_points_at_target() {
        let cam = test_camera();
        let r = cam.ray(0.5, 0.5);
        // Center of the view plane should lie exactly on the view
        // direction (target - eye) = (0, 0, -1) here.
        assert!(approx_eq(r.origin, Vec3::ZERO, EPS));
        assert!(approx_eq(
            r.direction.normalize(),
            Vec3::new(0.0, 0.0, -1.0),
            EPS
        ));
    }

    /// Fire a ray at each of the four corners of the view plane and
    /// compare against hand-computed directions (see `test_camera` doc
    /// comment above for the by-hand derivation).
    #[test]
    fn rays_through_corners_match_hand_computed_directions() {
        let cam = test_camera();

        let cases = [
            // (s, t, expected_direction)
            (0.0, 0.0, Vec3::new(-1.0, -1.0, -1.0)), // lower-left
            (1.0, 0.0, Vec3::new(1.0, -1.0, -1.0)),  // lower-right
            (0.0, 1.0, Vec3::new(-1.0, 1.0, -1.0)),  // upper-left
            (1.0, 1.0, Vec3::new(1.0, 1.0, -1.0)),   // upper-right
        ];

        for (s, t, expected_dir) in cases {
            let r = cam.ray(s, t);
            assert!(
                approx_eq(r.origin, Vec3::ZERO, EPS),
                "perspective ray origin should always be the eye"
            );
            assert!(
                approx_eq(r.direction, expected_dir, EPS),
                "s={s}, t={t}: expected direction {expected_dir:?}, got {:?}",
                r.direction
            );
        }
    }

    #[test]
    fn aspect_ratio_scales_horizontal_extent_only() {
        // A wider aspect ratio should stretch the horizontal spread of
        // the corner rays but leave the vertical spread unchanged.
        let eye = Vec3::new(0.0, 0.0, 0.0);
        let target = Vec3::new(0.0, 0.0, -1.0);
        let square = Camera::new(eye, target, Vec3::Y, 90.0, 1.0);
        let wide = Camera::new(eye, target, Vec3::Y, 90.0, 2.0);

        let square_corner = square.ray(1.0, 1.0).direction;
        let wide_corner = wide.ray(1.0, 1.0).direction;

        // Vertical (y) component unchanged...
        assert!((square_corner.y - wide_corner.y).abs() < EPS);
        // ...horizontal (x) component doubled.
        assert!((wide_corner.x - 2.0 * square_corner.x).abs() < EPS);
    }

    // ---- Final project, step 3: thin lens ----

    #[test]
    fn no_lens_gives_the_pinhole_ray() {
        let cam = test_camera();
        let mut random = Random::new(3);
        let r = cam.ray_through_lens(0.3, 0.7, &mut random);
        assert_eq!(r, cam.ray(0.3, 0.7));
    }

    #[test]
    fn lens_rays_meet_on_the_focus_plane() {
        // Focus 5 in front of the eye. Every lens ray for the same (s, t)
        // must pass through the same point at depth 5: that point is sharp.
        let mut cam = test_camera();
        cam.set_lens(0.5, 5.0);
        let mut random = Random::new(3);
        let expected = cam.ray(0.3, 0.7).at(5.0);
        for _ in 0..50 {
            let r = cam.ray_through_lens(0.3, 0.7, &mut random);
            // Follow the ray to depth 5 (the camera looks down -z here).
            let t = (-5.0 - r.origin.z) / r.direction.z;
            assert!(approx_eq(r.at(t), expected, 1e-4));
        }
    }

    #[test]
    fn lens_rays_start_on_the_lens_disk() {
        let mut cam = test_camera();
        cam.set_lens(0.5, 5.0);
        let mut random = Random::new(3);
        let mut farthest: f32 = 0.0;
        for _ in 0..500 {
            let r = cam.ray_through_lens(0.5, 0.5, &mut random);
            assert!(r.origin.z.abs() < EPS); // in the lens plane (z = 0)
            let distance = r.origin.length();
            assert!(distance <= 0.5 + EPS); // inside the disk
            farthest = farthest.max(distance);
        }
        assert!(farthest > 0.45); // and they really spread over it
    }

    #[test]
    fn depth_of_measures_along_the_view_direction() {
        let cam = test_camera(); // looks down -z from the origin
        assert!((cam.depth_of(Vec3::new(0.0, 0.0, -7.0)) - 7.0).abs() < EPS);
        // Moving sideways doesn't change the depth.
        assert!((cam.depth_of(Vec3::new(3.0, -2.0, -7.0)) - 7.0).abs() < EPS);
    }
}
