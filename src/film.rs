//! Ray Tracer - Stage 2
//!
//! The 'Film': a width x height grid of RGB pixels that the renderer
//! paints into ('set_pixel') and that can be archived to disk as a
//! PNG ('save'). Mirrors the 'Film' struct from the Lecture 5 / 6
//! slides: pixels are stored row-major with (0, 0) as the top-left
//! pixel, matching the "pixel-to-(s,t)" convention where film row 0
//! is the top of the image (and Camera::ray flips t to compensate).
//!

use std::ops::{AddAssign, Mul};

/// RGB color type used by the Film, Sphere, and renderer
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Color {
    pub r: f32,
    pub g: f32,
    pub b: f32,
}

impl Color {
    pub const BLACK: Color = Color::new(0.0, 0.0, 0.0);
    pub const WHITE: Color = Color::new(1.0, 1.0, 1.0);
    pub const RED: Color = Color::new(1.0, 0.0, 0.0);
    pub const GREEN: Color = Color::new(0.0, 1.0, 0.0);
    pub const BLUE: Color = Color::new(0.0, 0.0, 1.0);

    pub const fn new(r: f32, g: f32, b: f32) -> Self {
        Self { r, g, b }
    }

    /// Clamp each channel into [0, 1] (the "tone-map" step).
    pub fn clamped(&self) -> Color {
        Color::new(
            self.r.clamp(0.0, 1.0),
            self.g.clamp(0.0, 1.0),
            self.b.clamp(0.0, 1.0),
        )
    }

    /// Quantize (after clamping) to 8-bit-per-channel RGB.
    pub fn to_rgb8(&self) -> [u8; 3] {
        let c = self.clamped();
        [
            (c.r * 255.0).round() as u8,
            (c.g * 255.0).round() as u8,
            (c.b * 255.0).round() as u8,
        ]
    }
}

// Stage 2 of Ray Tracer
impl AddAssign for Color {
    fn add_assign(&mut self, other: Color) {
        self.r += other.r;
        self.g += other.g;
        self.b += other.b;
    }
}

/// 'color * number' scales every channel, e.g. 'kd * max(0, n·l)'.
impl Mul<f32> for Color {
    type Output = Color;
    fn mul(self, s: f32) -> Color {
        Color::new(self.r * s, self.g * s, self.b * s)
    }
}

/// 'color * color' multiplies channel by channel, e.g. the surface color
/// kd times the light color I (Lecture 8, "Color: Do It Three Times").
impl Mul<Color> for Color {
    type Output = Color;
    fn mul(self, other: Color) -> Color {
        Color::new(self.r * other.r, self.g * other.g, self.b * other.b)
    }
}
// End Stage 2 of Ray Tracer

#[derive(Debug, Clone)]
pub struct Film {
    width: u32,         // horizontal resolution, in pixels
    height: u32,        // vertical resolution, in pixels
    pixels: Vec<Color>, // row-major; index = y * width + x; (0, 0) is top-left
}

impl Film {
    /// Create a new film of the given resolution, all pixels black.
    /// Check if width or height is 0
    pub fn new(width: u32, height: u32) -> Self {
        assert!(width > 0 && height > 0, "Film dimensions must be non-zero");
        Self {
            width,
            height,
            pixels: vec![Color::BLACK; (width as usize) * (height as usize)],
        }
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    /// image width / image height
    pub fn aspect(&self) -> f32 {
        self.width as f32 / self.height as f32
    }

    // Convert a 2D pixel coordinate into the flat index used by pixels
    // Panics if (x, y) is outside the film's bounds, so callers don't
    // need to bounds-check before calling 'set_pixel'/'get_pixel'.
    fn index(&self, x: u32, y: u32) -> usize {
        assert!(
            x < self.width && y < self.height,
            "pixel ({x}, {y}) out of bounds for {}x{} film",
            self.width,
            self.height
        );
        (y as usize) * (self.width as usize) + (x as usize)
    }

    /// Store 'color' at pixel (x, y)
    pub fn set_pixel(&mut self, x: u32, y: u32, color: Color) {
        let i = self.index(x, y);
        self.pixels[i] = color;
    }

    /// Read back the color at pixel (x, y)
    pub fn get_pixel(&self, x: u32, y: u32) -> Color {
        let i = self.index(x, y);
        self.pixels[i]
    }

    /// Clamp every pixel to [0, 1], convert to 8-bit, and write a PNG.
    pub fn save(&self, path: &str) {
        let mut img = image::RgbImage::new(self.width, self.height);

        for y in 0..self.height {
            for x in 0..self.width {
                let c = self.get_pixel(x, y);
                img.put_pixel(x, y, image::Rgb(c.to_rgb8()));
            }
        }

        img.save(path).expect("could not save the PNG file");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Save `film` as a PNG, read the file back in, delete it, and return
    /// the image that was read.
    fn save_and_reload(film: &Film, path: &str) -> image::RgbImage {
        film.save(path);
        let img = image::open(path)
            .expect("saved PNG should be readable")
            .to_rgb8();
        std::fs::remove_file(path).expect("could not delete the test PNG");
        img
    }

    #[test]
    fn new_film_is_all_black() {
        let film = Film::new(3, 2);
        assert_eq!(film.width(), 3);
        assert_eq!(film.height(), 2);
        for y in 0..2 {
            for x in 0..3 {
                assert_eq!(film.get_pixel(x, y), Color::BLACK);
            }
        }
    }

    #[test]
    fn aspect_matches_width_over_height() {
        let film = Film::new(1920, 1080);
        assert!((film.aspect() - (1920.0 / 1080.0)).abs() < 1e-6);
    }

    #[test]
    fn set_pixel_then_get_pixel_round_trips() {
        let mut film = Film::new(4, 4);
        film.set_pixel(1, 2, Color::new(1.0, 0.0, 0.0));
        film.set_pixel(3, 0, Color::new(0.25, 0.5, 0.75));

        assert_eq!(film.get_pixel(1, 2), Color::new(1.0, 0.0, 0.0));
        assert_eq!(film.get_pixel(3, 0), Color::new(0.25, 0.5, 0.75));
        // Untouched pixel is still black.
        assert_eq!(film.get_pixel(0, 0), Color::BLACK);
    }

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn set_pixel_out_of_bounds_panics() {
        let mut film = Film::new(2, 2);
        film.set_pixel(5, 0, Color::new(1.0, 1.0, 1.0));
    }

    /// Paint four known colors on a 2x2 film, save it, read the PNG back,
    /// and check every pixel.
    #[test]
    fn saved_png_matches_pixels_set_in_film() {
        let mut film = Film::new(2, 2);
        film.set_pixel(0, 0, Color::new(1.0, 0.0, 0.0)); // top-left: red
        film.set_pixel(1, 0, Color::new(0.0, 1.0, 0.0)); // top-right: green
        film.set_pixel(0, 1, Color::new(0.0, 0.0, 1.0)); // bottom-left: blue
        film.set_pixel(1, 1, Color::new(1.0, 1.0, 1.0)); // bottom-right: white

        let img = save_and_reload(&film, "test_film_quadrants.png");
        assert_eq!(img.dimensions(), (2, 2));
        assert_eq!(img.get_pixel(0, 0).0, [255, 0, 0]);
        assert_eq!(img.get_pixel(1, 0).0, [0, 255, 0]);
        assert_eq!(img.get_pixel(0, 1).0, [0, 0, 255]);
        assert_eq!(img.get_pixel(1, 1).0, [255, 255, 255]);
    }

    /// Colors outside [0, 1] are clamped, and fractions are rounded.
    #[test]
    fn saved_png_clamps_and_quantizes() {
        let mut film = Film::new(2, 1);
        film.set_pixel(0, 0, Color::new(-0.5, 0.5, 1.5)); // out-of-range channels
        film.set_pixel(1, 0, Color::new(0.5, 0.5, 0.5)); // mid-gray

        let img = save_and_reload(&film, "test_film_clamp.png");
        let p0 = img.get_pixel(0, 0).0;
        assert_eq!(p0[0], 0); // -0.5 clamps to 0
        assert_eq!(p0[1], 128); // 0.5 * 255 = 127.5, rounds to 128
        assert_eq!(p0[2], 255); // 1.5 clamps to 1.0 -> 255

        let p1 = img.get_pixel(1, 0).0;
        assert_eq!(p1[0], 128);
    }

    /// A bigger film with a different color in every pixel, to check that
    /// (x, y) on the film lines up with (x, y) in the PNG.
    #[test]
    fn larger_film_round_trips_through_png() {
        let width = 8;
        let height = 5;
        let mut film = Film::new(width, height);
        for y in 0..height {
            for x in 0..width {
                let r = x as f32 / (width - 1) as f32;
                let g = y as f32 / (height - 1) as f32;
                film.set_pixel(x, y, Color::new(r, g, 0.0));
            }
        }

        let img = save_and_reload(&film, "test_film_gradient.png");
        assert_eq!(img.dimensions(), (width, height));
        for y in 0..height {
            for x in 0..width {
                let expected = film.get_pixel(x, y).to_rgb8();
                let actual = img.get_pixel(x, y).0;
                assert_eq!(expected, actual, "mismatch at ({}, {})", x, y);
            }
        }
    }
}
