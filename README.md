# Distributed Ray Tracing: Soft Shadows, Depth of Field and Glossy Reflection

**CS 116A Final Project, Option D** · Gia Truong · Instructor: Kevin M. Smith

![Hero image: five spheres on a polished floor, focused on the chrome sphere](final_hero.png)

My course ray tracer, extended from a Whitted ray tracer (sharp shadows, sharp mirrors, everything in focus) into a **distributed ray tracer** (Cook, Porter and Carpenter, 1984). Every pixel gets many rays, and each ray makes its own random choices:

| Effect | What each ray picks at random | Result |
|---|---|---|
| Anti-aliasing | a point inside its cell of the pixel | smooth edges |
| Soft shadows | a point on the rectangular area light | penumbras |
| Depth of field | a point on the round camera lens | blur in front of and behind the focus plane |
| Glossy reflection | a direction near the mirror direction | blurry reflections |

Averaging the rays gives the pixel's color. All four effects share the same rays, so they combine at no extra cost.

# Video: https://drive.google.com/file/d/1qaBtBh_MsPDLSQOCdGHznWu7rYAirvYL/view?usp=sharing
# Poster: https://drive.google.com/file/d/1MIcV9m9cOJcn1K5uAdKrb6vY1eqcrjCa/view?usp=sharing

## Build and run

Needs Rust 1.85 or newer (the crate uses the 2024 edition). From a clean clone:

```bash
git clone https://github.com/HuyTruongg/CS116A_Project_D.git
cd CS116A_Project_D
cargo test              # 108 tests
cargo run --release     # renders every image and runs the measurement
```

Always use `--release`: a debug build is many times slower. The images are written to the project folder, and the program prints how long each one took. The whole run takes about 2.5 minutes on a 2-core 2.1 GHz Xeon; the hero image alone takes about 50 seconds.

Every run renders exactly the same images: the random numbers come from a seeded generator (`src/random.rs`, seed 116).

## Images

| Image | What it shows |
|---|---|
| `final_hero.png` | **Hero image**, 1920 × 1080, 64 rays per pixel: all four effects at once |
| `final_1_aa_off.png` / `final_1_aa_on.png` | **Before and after:** 1 ray per pixel (the base renderer) vs. 16 jittered rays, same camera |
| `final_2_hard_shadow.png` / `final_2_soft_shadow.png` | **Before and after:** point light vs. 2.5 × 2.5 area light, same camera |
| `final_2_light_samples_1.png` … `_64.png` | Noise-versus-samples strip: 1, 4, 16 and 64 light samples per pixel |
| `final_3_focus_near.png`, `_middle.png`, `_far.png` | Depth of field: the focus plane moves from the nearest sphere to the farthest |
| `final_4_roughness_0.png`, `_0.1.png`, `_0.3.png` | Mirror, slightly glossy and very glossy reflection |
| `final_bug_reflect_eps_0.png` / `final_bug_reflect_eps_fixed.png` | **Bug and fix** (see below) |

## Where each technique lives

| Technique | File and function | Builds on |
|---|---|---|
| Jittered supersampling | `src/render.rs`: `render()` | Lecture 6 (the render loop); textbook §13.4.1 |
| Area light, soft shadows | `src/light.rs`: `AreaLight`; `src/material.rs`: `shade_pixel()`, `light_from_point()` | Lecture 9 (shadow rays); textbook §13.4.2 |
| Thin-lens depth of field | `src/camera.rs`: `set_lens()`, `depth_of()`, `ray_through_lens()` | Lecture 5 (camera basis u, v, w); textbook §13.4.3 |
| Mirror and glossy reflection | `src/render.rs`: `trace_from()`, `reflect()`, `glossy_direction()`; `src/material.rs`: `with_reflection()` | Lecture 9 (mirror reflection, recursion depth); textbook §13.4.4 |
| Random numbers | `src/random.rs`: `Random::next()`, `in_unit_ball()` | linear congruential generator (Press et al.) |
| Scenes, renders, measurement | `src/main.rs` | |

The rest is the course ray tracer from Stages 1–4: vectors and the camera (Lectures 2–5), intersections (Lecture 7), Blinn–Phong shading (Lecture 8) and shadows (Lecture 9). The Stage 3 mesh code (`polymesh.rs`, `obj.rs`, `meshes.rs`) and the Stage 4 textures (`texture.rs`) are still in the repository with their tests, but the final scenes use only spheres and a plane.

### How it works

- **Anti-aliasing.** The pixel is split into an n × n grid. One ray goes through a random point in each cell, and the pixel's color is the average. A regular grid can still show patterns, and fully random points clump and leave gaps; one random point per cell avoids both (Cook 1986).
- **Soft shadows.** The light is a rectangle: corner + s·edge_u + t·edge_v. Each shading point sends shadow rays to n × n jittered points on it, each carrying 1/(n × n) of the light. A point that sees half the light gets half the light, which is the soft edge.
- **Depth of field.** Each ray starts at a random point on a disk-shaped lens (radius = `aperture_radius`) and passes through the point where the pinhole ray meets the focus plane. Points on that plane come out sharp; points in front of or behind it spread over a small disk and blur. The random radius is `aperture_radius · √ξ`; without the square root the points would bunch up near the center of the lens.
- **Glossy reflection.** The mirror direction is r = d − 2(d·n)n. For a glossy surface, a random point from a ball of radius `roughness` is added to r, so the reflected rays spread out and the reflection blurs. The color is (1 − k)·own color + k·reflected color, with k = reflectivity, and the recursion stops after 5 bounces.

## Bug and fix: speckled reflections

| Bug (`reflect_t_min = 0`) | Fixed (`reflect_t_min = 0.001`) |
|---|---|
| ![bug](final_bug_reflect_eps_0.png) | ![fixed](final_bug_reflect_eps_fixed.png) |

A reflected ray starts at the hit point, but floating-point rounding puts that point a tiny bit inside or outside the surface. With no minimum distance, the reflected ray often hits its own surface again at t ≈ 0, so the pixel shows the surface instead of what it reflects: the chrome ball gets speckles and the floor shows gray bands instead of the spheres. Ignoring hits closer than 0.001 fixes it, the same epsilon fix used for shadow acne (Lecture 9). The value lives in `Scene::reflect_t_min` (`src/scene.rs`); `render_reflection_bug()` in `src/main.rs` sets it to 0 once, on purpose, to render the bug image.

## Measurement: noise and time against rays per pixel

The studio scene with all four effects on (area light with 1 sample per ray, lens focused on the white sphere, glossy floor and sphere), rendered at 1, 4, 16 and 64 rays per pixel. The noise is the root-mean-square error against a 1,024-ray reference image, on a 0–1 scale per color channel. `cargo run --release` prints this table and writes it to `measurement.csv`.

| Rays per pixel | Time (s) | RMS error |
|---:|---:|---:|
| 1 | 0.02 | 0.0524 |
| 4 | 0.08 | 0.0263 |
| 16 | 0.32 | 0.0132 |
| 64 | 1.27 | 0.0067 |

**Conditions:** 512 × 384 pixels; 1, 4, 16, and 64 rays per pixel (reference: 1,024); 0 triangles (3 spheres and a floor plane); 1 thread (the renderer is single-threaded); Intel Core i5-14600K, Windows, release build.

**Result:** every 4× more rays halves the error (0.052 → 0.026 → 0.013 → 0.007), while the time grows 4×. That is the Monte Carlo rate, error ∝ 1/√N: halving the noise costs 4 times the render time. The errors are the same on every computer because the seed is fixed; only the times depend on the hardware.

## References

1. R. L. Cook, T. Porter and L. Carpenter. "Distributed Ray Tracing." *Computer Graphics (Proc. SIGGRAPH '84)* 18(3), pp. 137–145, 1984. https://doi.org/10.1145/800031.808590 — the main idea: one set of random rays per pixel samples the pixel area, the light, the lens and the reflection direction at once.
2. R. L. Cook. "Stochastic Sampling in Computer Graphics." *ACM Transactions on Graphics* 5(1), pp. 51–72, 1986. https://doi.org/10.1145/7529.8927 — why jittered sampling turns aliasing into fine noise; used for `render()`.
3. S. Marschner and P. Shirley. *Fundamentals of Computer Graphics*, 4th ed. CRC Press, 2016. Section 13.4, "Distribution Ray Tracing" — the area-light formula r = c + ξ₁a + ξ₂b, the lens sampling and the perturbed reflection ray.
4. M. Pharr, W. Jakob and G. Humphreys. *Physically Based Rendering*, 4th ed. MIT Press, 2023. Chapter 2 (Monte Carlo integration, the 1/√N error), chapter 5 (the thin-lens camera) and chapter 8 (sampling). https://pbr-book.org

Supporting references for the random-number generator: W. H. Press, S. A. Teukolsky, W. T. Vetterling and B. P. Flannery, *Numerical Recipes in C*, 2nd ed., Cambridge University Press, 1992, §7.1 (the constants 1664525 and 1013904223); T. E. Hull and A. R. Dobell, "Random Number Generators," *SIAM Review* 4(3), pp. 230–254, 1962, https://doi.org/10.1137/1004061 (why they give the full period of 2³²).

## Credits

- Rust crates: [`glam`](https://crates.io/crates/glam) 0.29 (vector math) and [`image`](https://crates.io/crates/image) 0.25 (writing PNG files). All rendering code is my own.
- All images were rendered by this program. The scenes are built in code in `src/main.rs`; no models or textures are used.
- Course material: CS 116A lectures and the course ray tracer stages by Kevin M. Smith.
