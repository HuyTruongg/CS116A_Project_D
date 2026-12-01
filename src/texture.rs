//! texture.rs
//!
//! Ray Tracer - Stage 4: Texture Mapping
//!
//! An image texture: a grid of colors read from a picture file.
//! A hit point is turned into (u, v), two numbers from 0 to 1,
//! and color_at(u, v) looks up the texel there.
//!
//!     u runs across the image, left (0) to right (1)
//!     v runs down the image, top (0) to bottom (1)
//!
//!     v = 0 is the top row because image files store the top row first

use crate::film::Color;

#[derive(Debug, Clone)]
pub struct Texture {
    width: u32,
    height: u32,
    /// All texels, row by row, top row first: texel (x, y) is at
    /// index y * width + x (similar to Film)
    texels: Vec<Color>,
}

impl Texture {
    /// A texture from a list of colors, top row first.
    pub fn new(width: u32, height: u32, texels: Vec<Color>) -> Texture {
        // Check the list has exactly width * height colors, so color_at
        // can never read past the end of it.
        assert_eq!(
            texels.len(),
            (width * height) as usize,
            "a {} x {} texture needs {} texels",
            width,
            height,
            width * height
        );
        Texture {
            width,
            height,
            texels,
        }
    }

    /// Read a picture file into a texture.
    /// Each 0..255 color channel becomes a 0..1 number, like `Color`.
    pub fn load(path: &str) -> Texture {
        let img = image::open(path)
            .expect("could not read the texture image")
            .to_rgb8();
        let width = img.width();
        let height = img.height();

        let mut texels: Vec<Color> = Vec::new();
        for y in 0..height {
            for x in 0..width {
                let pixel = img.get_pixel(x, y);
                let r = pixel[0] as f32 / 255.0;
                let g = pixel[1] as f32 / 255.0;
                let b = pixel[2] as f32 / 255.0;
                texels.push(Color::new(r, g, b));
            }
        }

        Texture::new(width, height, texels)
    }

    /// The texel at (u, v), both from 0 to 1: the closest texel.
    /// column = floor(u * width)
    /// row = floor(v * height)
    pub fn color_at(&self, u: f32, v: f32) -> Color {
        let mut x = (u * self.width as f32).floor() as i32;
        let mut y = (v * self.height as f32).floor() as i32;

        // u = 1.0 or v = 1.0 would land one texel past the last one,
        // so keep the column and row inside the image.
        if x < 0 {
            x = 0;
        }
        if x > self.width as i32 - 1 {
            x = self.width as i32 - 1;
        }
        if y < 0 {
            y = 0;
        }
        if y > self.height as i32 - 1 {
            y = self.height as i32 - 1;
        }

        let i = y as usize * self.width as usize + x as usize;
        self.texels[i]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RED: Color = Color::new(1.0, 0.0, 0.0);
    const GREEN: Color = Color::new(0.0, 1.0, 0.0);
    const BLUE: Color = Color::new(0.0, 0.0, 1.0);
    const WHITE: Color = Color::new(1.0, 1.0, 1.0);

    /// A 2 x 2 texture:  top row RED GREEN,  bottom row BLUE WHITE.
    fn four_colors() -> Texture {
        Texture::new(2, 2, vec![RED, GREEN, BLUE, WHITE])
    }

    #[test]
    fn corners_give_the_corner_texels() {
        let t = four_colors();
        assert_eq!(t.color_at(0.1, 0.1), RED); // top left
        assert_eq!(t.color_at(0.9, 0.1), GREEN); // top right
        assert_eq!(t.color_at(0.1, 0.9), BLUE); // bottom left
        assert_eq!(t.color_at(0.9, 0.9), WHITE); // bottom right
    }

    #[test]
    fn v_zero_is_the_top_row() {
        let t = four_colors();
        assert_eq!(t.color_at(0.25, 0.0), RED);
        assert_eq!(t.color_at(0.25, 0.99), BLUE);
    }

    #[test]
    fn u_and_v_equal_to_one_stay_inside_the_image() {
        let t = four_colors();
        assert_eq!(t.color_at(1.0, 1.0), WHITE);
        assert_eq!(t.color_at(1.0, 0.0), GREEN);
    }

    #[test]
    #[should_panic(expected = "a 2 x 2 texture needs 4 texels")]
    fn wrong_number_of_texels_is_an_error() {
        Texture::new(2, 2, vec![RED, GREEN, BLUE]);
    }
}
