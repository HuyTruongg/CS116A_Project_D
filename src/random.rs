//! random.rs
//!
//! Final project: distributed ray tracing needs random numbers for every
//! sample (where in the pixel, where on the light, where on the lens).
//!
//! A tiny random number generator (a "linear congruential generator"),
//! so the project needs no extra crate. The same seed always gives the
//! same numbers, so every run renders exactly the same image.

use glam::Vec3;

pub struct Random {
    state: u32,
}

impl Random {
    pub fn new(seed: u32) -> Random {
        Random { state: seed }
    }

    /// The next random number, from 0 up to (not including) 1.
    pub fn next(&mut self) -> f32 {
        // state = state * 1664525 + 1013904223, letting the number wrap
        // around past the largest u32 instead of overflowing.
        self.state = self.state.wrapping_mul(1664525).wrapping_add(1013904223);
        // The top 24 bits, divided by 2^24, give a number in [0, 1).
        (self.state >> 8) as f32 / 16_777_216.0
    }

    /// A random number from `low` to `high`.
    pub fn between(&mut self, low: f32, high: f32) -> f32 {
        low + (high - low) * self.next()
    }

    /// A random point inside a ball of radius 1 around the origin.
    /// Pick random points in the cube around the ball until one lands
    /// inside it ("rejection sampling"); about half of the tries do.
    pub fn in_unit_ball(&mut self) -> Vec3 {
        loop {
            let p = Vec3::new(
                self.between(-1.0, 1.0),
                self.between(-1.0, 1.0),
                self.between(-1.0, 1.0),
            );
            if p.length_squared() < 1.0 {
                return p;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_stay_between_0_and_1() {
        let mut random = Random::new(1);
        for _ in 0..10000 {
            let x = random.next();
            assert!(x >= 0.0 && x < 1.0);
        }
    }

    #[test]
    fn same_seed_gives_same_numbers() {
        let mut a = Random::new(42);
        let mut b = Random::new(42);
        for _ in 0..100 {
            assert_eq!(a.next(), b.next());
        }
    }

    #[test]
    fn average_is_about_one_half() {
        let mut random = Random::new(7);
        let mut sum = 0.0;
        for _ in 0..10000 {
            sum += random.next();
        }
        let average = sum / 10000.0;
        assert!((average - 0.5).abs() < 0.02, "average was {}", average);
    }

    #[test]
    fn ball_points_are_inside_the_ball() {
        let mut random = Random::new(5);
        for _ in 0..1000 {
            assert!(random.in_unit_ball().length() < 1.0);
        }
    }
}
