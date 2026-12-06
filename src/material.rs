//! material.rs
//!
//! Materials and the Blinn-Phong shader, with hard shadows from point
//! lights and soft shadows from area lights (final project).
//!
//! For each hit (Lectures 8 and 9):
//!   L = ka Ia  +  sum over visible lights of
//!         [ kd I max(0, n·l)  +  ks I max(0, n·h)^p ]
//! with ka = kd (the ambient color is the surface color).
//!
//! Lambert is the special case ks = 0 (no highlight), so one shader
//! covers both models.

use crate::camera::Ray;
use crate::film::Color;
use crate::random::Random;
use crate::scene::Scene;
use crate::shape::Hit;
use glam::Vec3;

/// How far along a shadow ray a hit has to be before it counts.
/// Without it the shadow ray hits the very surface it starts on, because
/// the computed hit point is never exactly on the surface (Lecture 9 - shadow acne).
pub const SHADOW_EPS: f32 = 1e-3;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Material {
    /// kd: the surface color under direct light (also used as ka).
    pub diffuse: Color,
    /// ks: color/strength of the highlight. Usually gray or white so the
    /// highlight takes the color of the light. Black = no highlight.
    pub specular: Color,
    /// p, the Phong exponent: higher = smaller, sharper highlight,
    /// so the surface looks shinier.
    pub shininess: f32,
    /// Final project, step 4: how much of the color comes from what the
    /// surface reflects. 0 = no reflection (Stages 1-4), 1 = a pure
    /// mirror. In between, the reflection is mixed with the surface's
    /// own Blinn-Phong color.
    pub reflectivity: f32,
    /// How blurry the reflection is. 0 = a sharp mirror; bigger = each
    /// reflected ray is pushed further off the mirror direction, so the
    /// reflection gets blurrier (a glossy surface, like brushed metal).
    pub roughness: f32,
}

impl Material {
    pub fn new(diffuse: Color, specular: Color, shininess: f32) -> Self {
        Self {
            diffuse,
            specular,
            shininess,
            reflectivity: 0.0, // no reflection unless with_reflection is used
            roughness: 0.0,
        }
    }

    /// The same material, but reflective:
    ///   Material::new(...).with_reflection(0.5, 0.1)
    pub fn with_reflection(self, reflectivity: f32, roughness: f32) -> Self {
        let mut m = self;
        m.reflectivity = reflectivity;
        m.roughness = roughness;
        m
    }
}

/// The color seen along 'ray' at its nearest 'hit', using Blinn-Phong
/// shading with shadows from every light in 'scene'.
///
/// Based on Lecture 9:
///   1. start with the ambient term
///   2. for each point light: shadow test first, then diffuse + specular
///   3. for each area light (final project): the same, at n x n random
///      points spread over the light, each with 1/(n x n) of its
///      brightness. Points that are blocked add nothing, so a point that
///      sees half the light gets about half the light: a soft shadow.
pub fn shade_pixel(hit: &Hit, ray: &Ray, scene: &Scene, random: &mut Random) -> Color {
    let m = hit.material;
    let v = (-ray.direction).normalize(); // toward the eye

    // Ambient: ka Ia with ka = kd. Added once, and even in shadow, so
    // shadows are dark but never pure black.
    let mut color = m.diffuse * scene.ambient;

    // Point lights: hard shadows, as in Stage 2.
    for light in &scene.lights {
        color += light_from_point(hit, v, light.position, light.intensity, scene);
    }

    // Area lights: soft shadows, sampled with jittered points (the same
    // n x n grid idea as the pixel samples in render.rs).
    let n = scene.light_samples_per_side;
    let cell_size = 1.0 / n as f32;
    let sample_count = (n * n) as f32;
    for light in &scene.area_lights {
        let share = light.intensity * (1.0 / sample_count); // each sample's part
        for j in 0..n {
            for i in 0..n {
                // A random point inside cell (i, j) of the light.
                let s = (i as f32 + random.next()) * cell_size;
                let t = (j as f32 + random.next()) * cell_size;
                let light_point = light.point(s, t);
                color += light_from_point(hit, v, light_point, share, scene);
            }
        }
    }

    color
}

/// Diffuse + specular light that reaches `hit` from ONE point of light
/// at `light_position` with brightness `intensity`, or black if the
/// point is behind the surface or something blocks it (Lecture 9).
/// `v` is the unit vector from the hit toward the eye.
fn light_from_point(
    hit: &Hit,
    v: Vec3,
    light_position: Vec3,
    intensity: Color,
    scene: &Scene,
) -> Color {
    let m = hit.material;
    let n = hit.normal; // unit, facing the viewer

    // l: unit vector from the hit point toward the light.
    let to_light = light_position - hit.point;
    let t_light = to_light.length(); // distance to the light
    let l = to_light / t_light;

    // The surface faces away from this light: it gets no diffuse,
    // and no highlight either (a highlight on the unlit side would
    // be wrong). No shadow ray needed.
    let n_dot_l = n.dot(l);
    if n_dot_l <= 0.0 {
        return Color::BLACK;
    }

    // Shadow test: anything between the point and the light?
    // Only hits with SHADOW_EPS < t < t_light count
    // objects beyond the light can't block it.
    let shadow_ray = Ray::new(hit.point, l);
    if scene.any_hit(&shadow_ray, SHADOW_EPS, t_light) {
        return Color::BLACK;
    }

    // Diffuse (Lambert): kd I max(0, n·l)
    let mut color = m.diffuse * intensity * n_dot_l;

    // Specular (Blinn-Phong): ks I max(0, n·h)^p, with h halfway
    // between the view and light directions.
    let h = (v + l).normalize();
    let n_dot_h = n.dot(h).max(0.0);
    color += m.specular * intensity * n_dot_h.powf(m.shininess);

    color
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::light::PointLight;
    use crate::plane::Plane;
    use crate::sphere::Sphere;
    use glam::Vec3;

    const EPS: f32 = 1e-4;
    const AMBIENT: f32 = 0.1;

    fn gray(value: f32) -> Color {
        Color::new(value, value, value)
    }

    fn close(a: Color, b: Color) -> bool {
        (a.r - b.r).abs() < EPS && (a.g - b.g).abs() < EPS && (a.b - b.b).abs() < EPS
    }

    fn matte(diffuse: Color) -> Material {
        Material::new(diffuse, Color::BLACK, 1.0)
    }

    /// A ground plane with ambient 0.1 and one white light at 'light_pos'.
    fn ground_scene(material: Material, light_pos: Vec3) -> Scene {
        let mut scene = Scene::new(Color::BLACK, gray(AMBIENT));
        scene.add_shape(Box::new(Plane::new(Vec3::ZERO, Vec3::Y, material)));
        scene.add_light(PointLight::new(light_pos, gray(1.0)));
        scene
    }

    /// A ray from straight above, looking down at the ground point (0,0,0).
    fn ray_from_above() -> Ray {
        Ray::new(Vec3::new(0.0, 5.0, 0.0), Vec3::new(0.0, -1.0, 0.0))
    }

    /// Find what 'ray' hits first and shade it.
    fn shade(scene: &Scene, ray: &Ray) -> Color {
        let hit = scene
            .nearest_hit(ray, EPS, f32::INFINITY)
            .expect("should hit");
        shade_pixel(&hit, ray, scene, &mut Random::new(1))
    }

    #[test]
    fn lambert_facing_the_light_is_ambient_plus_full_diffuse() {
        // Light straight above: n·l = 1.
        let kd = Color::new(0.5, 0.2, 0.8);
        let scene = ground_scene(matte(kd), Vec3::new(0.0, 10.0, 0.0));
        // kd * Ia + kd * I * 1 = kd * (0.1 + 1.0)
        let expected = kd * 1.1;
        assert!(close(shade(&scene, &ray_from_above()), expected));
    }

    #[test]
    fn lambert_follows_the_cosine_law() {
        // Light at 60 degrees from the normal: n·l = cos 60 = 0.5.
        let angle = 60f32.to_radians();
        let light_pos = Vec3::new(angle.sin(), angle.cos(), 0.0) * 10.0;
        let scene = ground_scene(matte(gray(1.0)), light_pos);
        // ambient 0.1 + diffuse 0.5
        assert!(close(shade(&scene, &ray_from_above()), gray(0.6)));
    }

    #[test]
    fn light_below_the_surface_gives_ambient_only() {
        let scene = ground_scene(matte(gray(1.0)), Vec3::new(0.0, -10.0, 0.0));
        assert!(close(shade(&scene, &ray_from_above()), gray(AMBIENT)));
    }

    #[test]
    fn specular_peaks_at_the_mirror_configuration() {
        // Light and eye both straight above, so h = n and the highlight
        // term is ks * I * 1^p = ks. Diffuse is black, so that's all.
        let shiny = Material::new(Color::BLACK, gray(0.6), 50.0);
        let scene = ground_scene(shiny, Vec3::new(0.0, 10.0, 0.0));
        assert!(close(shade(&scene, &ray_from_above()), gray(0.6)));
    }

    /// Brightness of the highlight on the ground for a given shininess,
    /// with the light a little off to the side (off the mirror direction).
    fn highlight_brightness(shininess: f32) -> f32 {
        let shiny = Material::new(Color::BLACK, gray(1.0), shininess);
        let scene = ground_scene(shiny, Vec3::new(4.0, 10.0, 0.0));
        shade(&scene, &ray_from_above()).r
    }

    #[test]
    fn higher_shininess_gives_a_tighter_highlight() {
        // Off the mirror direction, the highlight fades faster for a
        // bigger exponent.
        assert!(highlight_brightness(10.0) > highlight_brightness(100.0));
        assert!(highlight_brightness(100.0) > highlight_brightness(1000.0));
    }

    #[test]
    fn blocked_light_leaves_ambient_only() {
        // A sphere sits between the ground point and the light.
        let mut scene = ground_scene(matte(gray(1.0)), Vec3::new(0.0, 10.0, 0.0));
        scene.add_shape(Box::new(Sphere::new(
            Vec3::new(0.0, 3.0, 0.0),
            1.0,
            matte(gray(1.0)),
        )));
        // Look at the ground point (0,0,0) from the side, so the viewing
        // ray itself doesn't hit the sphere.
        let ray = Ray::new(Vec3::new(5.0, 1.0, 0.0), Vec3::new(-5.0, -1.0, 0.0));
        assert!(close(shade(&scene, &ray), gray(AMBIENT)));
    }

    #[test]
    fn object_beyond_the_light_casts_no_shadow() {
        // The sphere is ABOVE the light, so it must not shadow the ground.
        let mut scene = ground_scene(matte(gray(1.0)), Vec3::new(0.0, 3.0, 0.0));
        scene.add_shape(Box::new(Sphere::new(
            Vec3::new(0.0, 8.0, 0.0),
            1.0,
            matte(gray(1.0)),
        )));
        // The viewing ray starts at y = 5, below the sphere, so it only
        // sees the ground. Expected: ambient 0.1 + full diffuse 1.0.
        assert!(close(shade(&scene, &ray_from_above()), gray(1.1)));
    }

    #[test]
    fn point_lit_by_one_light_and_shadowed_from_the_other() {
        // Light 1 (0.3) straight above: visible.
        // Light 2 (0.5) up and to the right: blocked by a sphere.
        let mut scene = Scene::new(Color::BLACK, gray(AMBIENT));
        scene.add_shape(Box::new(Plane::new(Vec3::ZERO, Vec3::Y, matte(gray(1.0)))));
        scene.add_shape(Box::new(Sphere::new(
            Vec3::new(5.0, 5.0, 0.0),
            1.0,
            matte(gray(1.0)),
        )));
        scene.add_light(PointLight::new(Vec3::new(0.0, 10.0, 0.0), gray(0.3)));
        scene.add_light(PointLight::new(Vec3::new(10.0, 10.0, 0.0), gray(0.5)));

        let ray = Ray::new(Vec3::new(-5.0, 1.0, 0.0), Vec3::new(5.0, -1.0, 0.0));
        // ambient 0.1 + only the unblocked overhead light 0.3 (n·l = 1)
        assert!(close(shade(&scene, &ray), gray(0.4)));
    }

    // ---- Final project, step 2: area lights ----

    use crate::light::AreaLight;

    /// Ground plane, ambient 0.1, a sphere of radius 1 floating at height
    /// 2.5 (if `blocker`), and ONE light 5 above the origin: an area
    /// light of side `size`, or a point light when `size` is 0.
    fn shadow_scene(size: f32, blocker: bool) -> Scene {
        let mut scene = Scene::new(Color::BLACK, gray(AMBIENT));
        scene.add_shape(Box::new(Plane::new(Vec3::ZERO, Vec3::Y, matte(gray(0.8)))));
        if blocker {
            scene.add_shape(Box::new(Sphere::new(
                Vec3::new(0.0, 2.5, 0.0),
                1.0,
                matte(gray(0.8)),
            )));
        }
        let light_center = Vec3::new(0.0, 5.0, 0.0);
        if size > 0.0 {
            scene.add_area_light(AreaLight::square(light_center, size, gray(1.0)));
        } else {
            scene.add_light(PointLight::new(light_center, gray(1.0)));
        }
        scene.light_samples_per_side = 8;
        scene
    }

    /// How much of the light reaches the ground point (x, 0, 0), from 0
    /// (full shadow) to 1 (as lit as with no blocker at all).
    fn light_fraction(size: f32, x: f32) -> f32 {
        // The eye ray starts just above the ground, below the sphere, so
        // it sees the ground and not the top of the sphere.
        let ray = Ray::new(Vec3::new(x, 0.5, 0.0), Vec3::new(0.0, -1.0, 0.0));
        let ambient_only = 0.8 * AMBIENT;
        let with_blocker = shade(&shadow_scene(size, true), &ray).r - ambient_only;
        let without = shade(&shadow_scene(size, false), &ray).r - ambient_only;
        with_blocker / without
    }

    #[test]
    fn tiny_area_light_acts_like_a_point_light() {
        // An area light of size 0 is a point light: every sample is the
        // same point and each gets 1/(n x n) of the brightness.
        let ray = Ray::new(Vec3::new(2.0, 5.0, 1.0), Vec3::new(0.0, -1.0, 0.0));
        let point = shade(&shadow_scene(0.0, false), &ray);
        let mut scene = Scene::new(Color::BLACK, gray(AMBIENT));
        scene.add_shape(Box::new(Plane::new(Vec3::ZERO, Vec3::Y, matte(gray(0.8)))));
        scene.add_area_light(AreaLight::new(
            Vec3::new(0.0, 5.0, 0.0),
            Vec3::ZERO,
            Vec3::ZERO,
            gray(1.0),
        ));
        let area = shade(&scene, &ray);
        assert!(close(point, area));
    }

    #[test]
    fn point_light_shadow_is_all_or_nothing() {
        for k in 0..13 {
            let f = light_fraction(0.0, k as f32 * 0.25);
            assert!(
                f < 1e-4 || (f - 1.0).abs() < 1e-4,
                "fraction {} at step {}",
                f,
                k
            );
        }
    }

    #[test]
    fn area_light_shadow_has_a_soft_edge() {
        // Right under the sphere: no part of the light is visible.
        assert!(light_fraction(3.0, 0.0) < 1e-4);
        // Far away: all of it.
        assert!((light_fraction(3.0, 5.0) - 1.0).abs() < 1e-4);
        // Somewhere in between, only part of the light: the penumbra.
        let mut found_penumbra = false;
        for k in 0..21 {
            let f = light_fraction(3.0, k as f32 * 0.25);
            if f > 0.2 && f < 0.8 {
                found_penumbra = true;
            }
        }
        assert!(found_penumbra);
    }
}
