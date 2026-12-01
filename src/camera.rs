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

use glam::Mat4;
use glam::Vec3;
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
        }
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

    pub fn origin(&self) -> Vec3 {
        self.origin
    }
    pub fn u(&self) -> Vec3 {
        self.u
    }
    pub fn v(&self) -> Vec3 {
        self.v
    }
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
}
