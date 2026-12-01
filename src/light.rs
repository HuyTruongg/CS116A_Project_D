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
