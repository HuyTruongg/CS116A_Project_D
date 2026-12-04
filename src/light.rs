//! light.rs
//!
//! A point light: all of its light leaves from one point, so it casts
//! hard-edged shadows

use crate::film::Color;
use glam::Vec3;

#[derive(Debug, Clone, Copy)]
pub struct PointLight {
    /// Where the light is in the world.
    pub position: Vec3,
    /// The light's color and brightness, I in the shading equations.
    /// (1, 1, 1) is a full-strength white light.
    pub intensity: Color,
}

impl PointLight {
    pub fn new(position: Vec3, intensity: Color) -> Self {
        Self {
            position,
            intensity,
        }
    }
}

/// Final project, step 2: a rectangular area light (Cook et al. 1984).
///
/// Light leaves from every point of a rectangle, not from one point. A
/// point on the floor can see all of the rectangle (fully lit), none of
/// it (the umbra, the dark core of the shadow), or only part of it (the
/// penumbra, the soft edge). That is what makes the shadow edge soft.
///
/// The rectangle is one corner plus two edges:
///
///        corner + edge_v  +-----------+
///                         |           |
///                         |   light   |
///                         |           |
///                 corner  +-----------+  corner + edge_u
///
/// The point at (s, t), both from 0 to 1, is corner + s edge_u + t edge_v.
#[derive(Debug, Clone, Copy)]
pub struct AreaLight {
    pub corner: Vec3,
    pub edge_u: Vec3,
    pub edge_v: Vec3,
    /// The brightness of the WHOLE light, shared out over its samples,
    /// so a bigger light is softer but not brighter.
    pub intensity: Color,
}

impl AreaLight {
    pub fn new(corner: Vec3, edge_u: Vec3, edge_v: Vec3, intensity: Color) -> Self {
        Self {
            corner,
            edge_u,
            edge_v,
            intensity,
        }
    }

    /// A flat, horizontal square light of side `size`, centered at
    /// `center` (both edges lie in the x-z plane).
    pub fn square(center: Vec3, size: f32, intensity: Color) -> Self {
        let edge_u = Vec3::new(size, 0.0, 0.0);
        let edge_v = Vec3::new(0.0, 0.0, size);
        let corner = center - edge_u * 0.5 - edge_v * 0.5;
        AreaLight::new(corner, edge_u, edge_v, intensity)
    }

    /// The point at (s, t) on the rectangle, with s and t from 0 to 1.
    pub fn point(&self, s: f32, t: f32) -> Vec3 {
        self.corner + self.edge_u * s + self.edge_v * t
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn square_light_is_centered() {
        let light = AreaLight::square(Vec3::new(1.0, 5.0, 2.0), 2.0, Color::new(1.0, 1.0, 1.0));
        let middle = light.point(0.5, 0.5);
        assert!((middle - Vec3::new(1.0, 5.0, 2.0)).length() < 1e-5);
        // Opposite corners are one side length apart in x and in z.
        let a = light.point(0.0, 0.0);
        let b = light.point(1.0, 1.0);
        assert!((b - a - Vec3::new(2.0, 0.0, 2.0)).length() < 1e-5);
    }
}
