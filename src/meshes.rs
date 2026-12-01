//! meshes.rs
//!
//! Ray Tracer - Stage 3
//!
//! Hardcoded test meshes
//!     `pyramid`: hard edges. Every face gets its own flat normal, so
//!     the corners shared by two faces have two different normals.
//!
//!     `low_poly_sphere`: many connected triangles. With `smooth = true`
//!     neighbouring triangles share one normal per vertex, so the
//!     shading is smooth; with `smooth = false` every triangle gets its
//!     own flat normal, so every facet shows.

use crate::material::Material;
use crate::polymesh::PolyMesh;
use glam::Vec3;
use std::f32::consts::PI;

/// Add triangle (a, b, c) to `mesh` with ONE flat normal for all 3
/// corners: the face normal (b - a) x (c - a).
fn add_flat_triangle(mesh: &mut PolyMesh, a: usize, b: usize, c: usize) {
    let pa = mesh.vertices[a];
    let pb = mesh.vertices[b];
    let pc = mesh.vertices[c];
    let n = mesh.add_normal((pb - pa).cross(pc - pa));
    mesh.add_triangle([a, b, c], [n, n, n]);
}

/// A square pyramid sitting on y = 0: base from -1 to 1 in x and z,
/// apex at height 1.5. 5 vertices, 6 triangles, 6 flat normals.
pub fn pyramid(material: Material) -> PolyMesh {
    let mut mesh = PolyMesh::new(material);

    let p0 = mesh.add_vertex(Vec3::new(-1.0, 0.0, 1.0));
    let p1 = mesh.add_vertex(Vec3::new(1.0, 0.0, 1.0));
    let p2 = mesh.add_vertex(Vec3::new(1.0, 0.0, -1.0));
    let p3 = mesh.add_vertex(Vec3::new(-1.0, 0.0, -1.0));
    let apex = mesh.add_vertex(Vec3::new(0.0, 1.5, 0.0));

    // Corners counter-clockwise as seen from outside.
    add_flat_triangle(&mut mesh, p0, p3, p2); // base
    add_flat_triangle(&mut mesh, p0, p2, p1); // base
    add_flat_triangle(&mut mesh, p0, p1, apex); // front
    add_flat_triangle(&mut mesh, p1, p2, apex); // right
    add_flat_triangle(&mut mesh, p2, p3, apex); // back
    add_flat_triangle(&mut mesh, p3, p0, apex); // left

    mesh
}

/// A sphere of radius 1 around the origin, made of triangles.
///
/// `stacks` = number of bands from top to bottom
/// `slices` = number of pieces around.
/// The vertices are:
///   - index 0: the north pole (top)
///   - rings 1 .. stacks-1, each with `slices` vertices
///   - the last index: the south pole (bottom)
///
/// `smooth = true`:  one normal per vertex, pointing straight out from
///                   the center (for a unit sphere, that's the position
///                   itself). Triangles that meet at a vertex share it.
/// `smooth = false`: one flat normal per triangle.
pub fn low_poly_sphere(stacks: usize, slices: usize, smooth: bool, material: Material) -> PolyMesh {
    let mut mesh = PolyMesh::new(material);

    // Vertices
    let north = mesh.add_vertex(Vec3::new(0.0, 1.0, 0.0));
    for i in 1..stacks {
        let theta = PI * i as f32 / stacks as f32; // angle down from the top
        for j in 0..slices {
            let phi = 2.0 * PI * j as f32 / slices as f32; // angle around
            let x = theta.sin() * phi.cos();
            let y = theta.cos();
            let z = theta.sin() * phi.sin();
            mesh.add_vertex(Vec3::new(x, y, z));
        }
    }
    let south = mesh.add_vertex(Vec3::new(0.0, -1.0, 0.0));

    // For smooth shading: normal k = direction of vertex k, so a corner
    // can use the same index for its vertex and its normal.
    if smooth {
        for k in 0..mesh.vertices.len() {
            let n = mesh.vertices[k];
            mesh.add_normal(n);
        }
    }

    // Triangles
    // Corners are listed counter-clockwise as seen from outside, so the
    // face normals point outward.
    for j in 0..slices {
        let next_j = (j + 1) % slices; // wraps around back to 0

        // Top cap: one triangle per slice, touching the north pole.
        let a = ring_vertex(1, j, slices);
        let b = ring_vertex(1, next_j, slices);
        add_sphere_triangle(&mut mesh, north, b, a, smooth);

        // Middle bands: each square between two rings = 2 triangles.
        for i in 1..(stacks - 1) {
            let upper_left = ring_vertex(i, j, slices);
            let upper_right = ring_vertex(i, next_j, slices);
            let lower_left = ring_vertex(i + 1, j, slices);
            let lower_right = ring_vertex(i + 1, next_j, slices);
            add_sphere_triangle(&mut mesh, upper_left, upper_right, lower_left, smooth);
            add_sphere_triangle(&mut mesh, upper_right, lower_right, lower_left, smooth);
        }

        // Bottom cap: one triangle per slice, touching the south pole.
        let a = ring_vertex(stacks - 1, j, slices);
        let b = ring_vertex(stacks - 1, next_j, slices);
        add_sphere_triangle(&mut mesh, a, b, south, smooth);
    }

    mesh
}

/// Index of vertex `j` on ring `i` of `low_poly_sphere` (ring 1 is the
/// first ring under the north pole, which has index 0).
fn ring_vertex(i: usize, j: usize, slices: usize) -> usize {
    1 + (i - 1) * slices + j
}

/// Add a sphere triangle with smooth normals (each corner uses its own
/// vertex's normal) or one flat normal.
fn add_sphere_triangle(mesh: &mut PolyMesh, a: usize, b: usize, c: usize, smooth: bool) {
    if smooth {
        mesh.add_triangle([a, b, c], [a, b, c]);
    } else {
        add_flat_triangle(mesh, a, b, c);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::Ray;
    use crate::film::Color;
    use crate::shape::Shape;

    const EPS: f32 = 1e-4;

    fn gray() -> Material {
        Material::new(Color::new(0.5, 0.5, 0.5), Color::BLACK, 1.0)
    }

    #[test]
    fn pyramid_has_5_vertices_6_triangles_6_normals() {
        let mesh = pyramid(gray());
        assert_eq!(mesh.vertices.len(), 5);
        assert_eq!(mesh.triangle_count(), 6);
        assert_eq!(mesh.normals.len(), 6);
    }

    #[test]
    fn sphere_counts_are_right() {
        // 2 poles + (stacks - 1) rings of `slices` vertices.
        // 2 caps of `slices` triangles + (stacks - 2) bands of 2 * slices.
        let mesh = low_poly_sphere(6, 8, true, gray());
        assert_eq!(mesh.vertices.len(), 2 + 5 * 8);
        assert_eq!(mesh.triangle_count(), 2 * 8 + 4 * 2 * 8);
        // Smooth: one normal per vertex. Flat: one normal per triangle.
        assert_eq!(mesh.normals.len(), mesh.vertices.len());
        let flat = low_poly_sphere(6, 8, false, gray());
        assert_eq!(flat.normals.len(), flat.triangle_count());
    }

    #[test]
    fn sphere_vertices_are_on_the_unit_sphere() {
        let mesh = low_poly_sphere(6, 8, true, gray());
        for k in 0..mesh.vertices.len() {
            assert!((mesh.vertices[k].length() - 1.0).abs() < EPS);
        }
    }

    #[test]
    fn sphere_faces_point_outward() {
        let mesh = low_poly_sphere(6, 8, false, gray());
        for t in 0..mesh.triangle_count() {
            let [a, b, c] = mesh.triangle_vertices(t);
            let face_center = (a + b + c) / 3.0;
            assert!(
                mesh.face_normal(t).dot(face_center) > 0.0,
                "triangle {} points in",
                t
            );
        }
    }

    #[test]
    fn smooth_sphere_normal_points_from_the_center() {
        // A smooth hit's normal is (almost) the direction from the center
        // to the hit point, like a real sphere. A flat one is not.
        let ray = Ray::new(Vec3::new(0.3, 0.2, 5.0), Vec3::new(0.0, 0.0, -1.0));

        let smooth = low_poly_sphere(8, 12, true, gray());
        let hit = smooth.hit(&ray, EPS, f32::INFINITY).expect("should hit");
        let toward_hit = hit.point.normalize();
        assert!(hit.normal.dot(toward_hit) > 0.995);

        let flat = low_poly_sphere(8, 12, false, gray());
        let flat_hit = flat.hit(&ray, EPS, f32::INFINITY).expect("should hit");
        assert!(flat_hit.normal.dot(toward_hit) < hit.normal.dot(toward_hit));
    }
}
