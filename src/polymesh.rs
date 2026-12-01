//! polymesh.rs
//!
//! Ray Tracer - Stage 3
//!
//! `PolyMesh` is a triangle mesh stored the indexed way:
//!     `vertices`: every point is stored ONCE
//!     `normals`:  every normal is stored ONCE, in its own table
//!     `triangles`: each triangle stores 3 indices into `vertices`
//!                  and 3 indices into `normals`, one per corner
//!
//! Normals have their own table because one vertex may need more
//! than one normal.
//! A smooth surface instead lets neighbouring triangles share the same normal index.
//! .obj files store normals with separate `vn` lines
//!
//! Hit testing:
//!     `Triangle::hit` intersects a ray with one triangle, using the
//!     barycentric method from Lecture 7 (a 3x3 system solved with
//!     Cramer's rule). The normal at the hit is the 3 vertex normals
//!     blended by the barycentric weights (Lecture 11).
//!     `PolyMesh::hit` tests every triangle one by one and keeps the
//!     closest hit.
//!
//! The mesh can be moved by changing its translation.

use crate::camera::Ray;
use crate::material::Material;
use crate::shape::{Hit, Shape, Transform};
use glam::{Mat3, Vec3};

/// One triangle of the mesh: three corners, each given as an index
/// into the mesh's `vertices` table and an index into its `normals`
/// table.
/// Corners are listed counter-clockwise as seen from outside.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Triangle {
    /// Indices of the 3 corner points in `PolyMesh::vertices`.
    pub vertices: [usize; 3],
    /// Indices of the 3 corner normals in `PolyMesh::normals`.
    pub normals: [usize; 3],
}

impl Triangle {
    /// Intersect a ray with this triangle.
    /// `mesh` is the mesh the triangle belongs to: the triangle only
    /// stores indices, so it looks its corners and normals up there.
    ///
    /// The ray must already be relative to the mesh's translation.
    ///
    /// Returns the hit with t_min <= t <= t_max, or None.
    ///
    /// A point inside the triangle is  p = a + beta (b - a) + gamma (c - a).
    ///
    /// Setting it equal to the ray point  e + t d  gives 3 equations in
    /// 3 unknowns (beta, gamma, t):
    ///     beta (a - b) + gamma (a - c) + t d = a - e
    /// Cramer's rule: each unknown = det(A with one column replaced by
    /// the right-hand side) / det(A), where A = [a - b, a - c, d].
    pub fn hit(&self, mesh: &PolyMesh, ray: &Ray, t_min: f32, t_max: f32) -> Option<Hit> {
        let a = mesh.vertices[self.vertices[0]];
        let b = mesh.vertices[self.vertices[1]];
        let c = mesh.vertices[self.vertices[2]];
        let e = ray.origin;
        let d = ray.direction;

        let col0 = a - b;
        let col1 = a - c;
        let rhs = a - e;

        let det_a = Mat3::from_cols(col0, col1, d).determinant();
        if det_a.abs() < 1e-8 {
            return None; // ray is parallel to the triangle's plane
        }

        // Test in this order and stop as soon as one test fails, so
        // misses are cheap.
        let t = Mat3::from_cols(col0, col1, rhs).determinant() / det_a;
        if t < t_min || t > t_max {
            return None; // behind us, or farther than something already found
        }

        let gamma = Mat3::from_cols(col0, rhs, d).determinant() / det_a;
        if gamma < 0.0 || gamma > 1.0 {
            return None; // outside the triangle
        }

        let beta = Mat3::from_cols(rhs, col1, d).determinant() / det_a;
        if beta < 0.0 || beta > 1.0 - gamma {
            return None; // outside the triangle
        }

        // The third barycentric weight. alpha, beta, gamma say how close
        // the hit is to corners a, b, c (each between 0 and 1, sum = 1).
        let alpha = 1.0 - beta - gamma;

        // Smooth normal: weighted average of the 3 vertex normals
        let na = mesh.normals[self.normals[0]];
        let nb = mesh.normals[self.normals[1]];
        let nc = mesh.normals[self.normals[2]];
        let mut n = (alpha * na + beta * nb + gamma * nc).normalize();

        // Make the normal face the viewer (seen from the back side).
        if n.dot(d) > 0.0 {
            n = -n;
        }

        Some(Hit {
            t,
            point: ray.at(t),
            normal: n,
            material: mesh.material,
        })
    }
}

/// A triangle mesh shape.
#[derive(Debug, Clone)]
pub struct PolyMesh {
    pub transform: Transform,
    pub material: Material,

    /// The vertex table: each point stored once.
    pub vertices: Vec<Vec3>,
    /// The normal table: each normal stored once (unit length).
    pub normals: Vec<Vec3>,
    /// The index table: which vertices and normals make up each triangle.
    pub triangles: Vec<Triangle>,
}

impl PolyMesh {
    /// An empty mesh with the given material.
    pub fn new(material: Material) -> PolyMesh {
        PolyMesh {
            transform: Transform::new(Vec3::ZERO, Vec3::ZERO, Vec3::ONE),
            material,
            vertices: Vec::new(),
            normals: Vec::new(),
            triangles: Vec::new(),
        }
    }

    // Building a mesh

    /// Add a point to the vertex table and return its index.
    pub fn add_vertex(&mut self, point: Vec3) -> usize {
        self.vertices.push(point);
        self.vertices.len() - 1
    }

    /// Add a normal to the normal table and return its index.
    /// The normal is made unit length.
    pub fn add_normal(&mut self, normal: Vec3) -> usize {
        self.normals.push(normal.normalize());
        self.normals.len() - 1
    }

    /// Add a triangle from 3 vertex indices and 3 normal indices.
    /// List the corners counter-clockwise as seen from outside.
    /// Panics if an index doesn't exist yet in its table.
    pub fn add_triangle(&mut self, vertices: [usize; 3], normals: [usize; 3]) {
        for i in 0..3 {
            assert!(
                vertices[i] < self.vertices.len(),
                "vertex index {} out of range (mesh has {} vertices)",
                vertices[i],
                self.vertices.len()
            );
            assert!(
                normals[i] < self.normals.len(),
                "normal index {} out of range (mesh has {} normals)",
                normals[i],
                self.normals.len()
            );
        }
        self.triangles.push(Triangle { vertices, normals });
    }

    // Reading a mesh: iterate with  for t in 0..mesh.triangle_count()

    /// How many triangles the mesh has
    pub fn triangle_count(&self) -> usize {
        self.triangles.len()
    }

    /// The 3 corner points of triangle `t`
    #[allow(dead_code)] // used by tests (and the .obj tests)
    pub fn triangle_vertices(&self, t: usize) -> [Vec3; 3] {
        let tri = self.triangles[t];
        [
            self.vertices[tri.vertices[0]],
            self.vertices[tri.vertices[1]],
            self.vertices[tri.vertices[2]],
        ]
    }

    /// The 3 corner normals of triangle `t`.
    #[allow(dead_code)] // used by tests (and the .obj tests)
    pub fn triangle_normals(&self, t: usize) -> [Vec3; 3] {
        let tri = self.triangles[t];
        [
            self.normals[tri.normals[0]],
            self.normals[tri.normals[1]],
            self.normals[tri.normals[2]],
        ]
    }

    /// The flat normal of triangle `t`: (b - a) x (c - a), made unit
    /// length. Points out of the side the corners are counter-clockwise from.
    #[allow(dead_code)] // used by tests (and the .obj tests)
    pub fn face_normal(&self, t: usize) -> Vec3 {
        let [a, b, c] = self.triangle_vertices(t);
        (b - a).cross(c - a).normalize()
    }
}

impl Shape for PolyMesh {
    /// Intersect a ray with the whole mesh: call `hit` on every triangle
    /// and keep the closest hit.
    fn hit(&self, ray: &Ray, t_min: f32, t_max: f32) -> Option<Hit> {
        // The vertices are relative to the mesh's translation, so move the
        // ray the opposite way. Only the origin moves; the direction stays
        // the same, so t means the same thing for both rays.
        let offset = self.transform.translation;
        let local_ray = Ray::new(ray.origin - offset, ray.direction);

        let mut closest: Option<Hit> = None;
        let mut closest_t = t_max;

        for i in 0..self.triangles.len() {
            let triangle = self.triangles[i];
            match triangle.hit(self, &local_ray, t_min, closest_t) {
                Some(hit) => {
                    // Only closer hits can beat this one from now on.
                    closest_t = hit.t;
                    closest = Some(hit);
                }
                None => {} // missed this triangle
            }
        }

        // Move the hit point back to world space.
        match closest {
            Some(mut hit) => {
                hit.point = ray.at(hit.t);
                Some(hit)
            }
            None => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::film::Color;

    const EPS: f32 = 1e-5;

    fn approx_eq(a: Vec3, b: Vec3) -> bool {
        (a - b).length() < EPS
    }

    fn gray() -> Material {
        Material::new(Color::new(0.5, 0.5, 0.5), Color::BLACK, 1.0)
    }

    /// The 6-vertex, 4-triangle patch from Lecture 11 ("The Mesh From
    /// the Figure"). It's flat in the z = 0 plane, facing +z, so every
    /// corner shares the same single normal (0, 0, 1).
    fn lecture_patch() -> PolyMesh {
        let mut mesh = PolyMesh::new(gray());
        mesh.add_vertex(Vec3::new(0.0, 0.0, 0.0)); // v0
        mesh.add_vertex(Vec3::new(2.0, 0.0, 0.0)); // v1
        mesh.add_vertex(Vec3::new(4.0, 0.0, 0.0)); // v2
        mesh.add_vertex(Vec3::new(1.0, 1.8, 0.0)); // v3
        mesh.add_vertex(Vec3::new(3.0, 1.8, 0.0)); // v4
        mesh.add_vertex(Vec3::new(2.0, 3.6, 0.0)); // v5
        let up = mesh.add_normal(Vec3::Z); // n0
        mesh.add_triangle([0, 1, 3], [up, up, up]); // T0
        mesh.add_triangle([1, 4, 3], [up, up, up]); // T1
        mesh.add_triangle([1, 2, 4], [up, up, up]); // T2
        mesh.add_triangle([3, 4, 5], [up, up, up]); // T3
        mesh
    }

    /// A square pyramid (Lecture 11, "An .obj File: A Square Pyramid")
    /// with FLAT normals: each of the 6 faces gets its own normal, so the
    /// apex (shared by the 4 side faces) has 4 different normals.
    fn flat_pyramid() -> PolyMesh {
        let mut mesh = PolyMesh::new(gray());
        let p0 = mesh.add_vertex(Vec3::new(-1.0, 0.0, 1.0));
        let p1 = mesh.add_vertex(Vec3::new(1.0, 0.0, 1.0));
        let p2 = mesh.add_vertex(Vec3::new(1.0, 0.0, -1.0));
        let p3 = mesh.add_vertex(Vec3::new(-1.0, 0.0, -1.0));
        let apex = mesh.add_vertex(Vec3::new(0.0, 1.5, 0.0));

        // The 6 faces, as (corner, corner, corner), counter-clockwise
        // from outside: 2 for the base, then the 4 sides.
        let faces = [
            [p0, p3, p2],
            [p0, p2, p1],
            [p0, p1, apex],
            [p1, p2, apex],
            [p2, p3, apex],
            [p3, p0, apex],
        ];

        for i in 0..faces.len() {
            let [a, b, c] = faces[i];
            let pa = mesh.vertices[a];
            let pb = mesh.vertices[b];
            let pc = mesh.vertices[c];
            // One normal per face, used at all 3 of its corners.
            let n = mesh.add_normal((pb - pa).cross(pc - pa));
            mesh.add_triangle([a, b, c], [n, n, n]);
        }
        mesh
    }

    #[test]
    fn new_mesh_is_empty() {
        let mesh = PolyMesh::new(gray());
        assert_eq!(mesh.vertices.len(), 0);
        assert_eq!(mesh.normals.len(), 0);
        assert_eq!(mesh.triangle_count(), 0);
    }

    #[test]
    fn add_functions_return_the_new_index() {
        let mut mesh = PolyMesh::new(gray());
        assert_eq!(mesh.add_vertex(Vec3::ZERO), 0);
        assert_eq!(mesh.add_vertex(Vec3::X), 1);
        assert_eq!(mesh.add_normal(Vec3::Y), 0);
    }

    #[test]
    fn normals_are_stored_unit_length() {
        let mut mesh = PolyMesh::new(gray());
        let n = mesh.add_normal(Vec3::new(0.0, 5.0, 0.0));
        assert!(approx_eq(mesh.normals[n], Vec3::Y));
    }

    #[test]
    fn indexed_storage_shares_vertices() {
        // 4 triangles but only 6 points: shared vertices are stored once.
        let mesh = lecture_patch();
        assert_eq!(mesh.vertices.len(), 6);
        assert_eq!(mesh.triangle_count(), 4);
    }

    #[test]
    fn fetch_vertices_of_a_triangle() {
        // Lecture 11: T1 -> v1, v4, v3 = (2,0,0), (3,1.8,0), (1,1.8,0)
        let mesh = lecture_patch();
        let [a, b, c] = mesh.triangle_vertices(1);
        assert!(approx_eq(a, Vec3::new(2.0, 0.0, 0.0)));
        assert!(approx_eq(b, Vec3::new(3.0, 1.8, 0.0)));
        assert!(approx_eq(c, Vec3::new(1.0, 1.8, 0.0)));
    }

    #[test]
    fn iterate_over_all_triangles() {
        // Walk every triangle, fetching its vertices and normals.
        let mesh = lecture_patch();
        let mut visited = 0;
        for t in 0..mesh.triangle_count() {
            let corners = mesh.triangle_vertices(t);
            let normals = mesh.triangle_normals(t);
            for i in 0..3 {
                assert!(corners[i].z.abs() < EPS); // the patch lies in z = 0
                assert!(approx_eq(normals[i], Vec3::Z)); // and faces +z
            }
            visited += 1;
        }
        assert_eq!(visited, 4);
    }

    #[test]
    fn counter_clockwise_faces_point_out() {
        // Every triangle of the patch is counter-clockwise seen from +z.
        let mesh = lecture_patch();
        for t in 0..mesh.triangle_count() {
            assert!(approx_eq(mesh.face_normal(t), Vec3::Z));
        }
    }

    #[test]
    fn one_vertex_can_have_several_normals() {
        // In the flat pyramid the apex (vertex 4) is a corner of the 4
        // side faces, and each one gives it a different normal.
        let mesh = flat_pyramid();
        assert_eq!(mesh.vertices.len(), 5);
        assert_eq!(mesh.normals.len(), 6); // one per face
        assert_eq!(mesh.triangle_count(), 6);

        let mut apex_normals: Vec<Vec3> = Vec::new();
        for t in 0..mesh.triangle_count() {
            let tri = mesh.triangles[t];
            let normals = mesh.triangle_normals(t);
            for i in 0..3 {
                if tri.vertices[i] == 4 {
                    apex_normals.push(normals[i]);
                }
            }
        }
        assert_eq!(apex_normals.len(), 4);
        // All 4 are different from each other.
        for i in 0..4 {
            for j in (i + 1)..4 {
                assert!(!approx_eq(apex_normals[i], apex_normals[j]));
            }
        }
    }

    #[test]
    fn pyramid_normals_point_outward() {
        // Each face normal points away from the pyramid's middle.
        let mesh = flat_pyramid();
        let middle = Vec3::new(0.0, 0.5, 0.0);
        for t in 0..mesh.triangle_count() {
            let [a, b, c] = mesh.triangle_vertices(t);
            let face_center = (a + b + c) / 3.0;
            let normals = mesh.triangle_normals(t);
            assert!(normals[0].dot(face_center - middle) > 0.0);
            // The stored normal matches the face normal from the corners.
            assert!(approx_eq(normals[0], mesh.face_normal(t)));
        }
    }

    #[test]
    #[should_panic(expected = "vertex index 7 out of range")]
    fn bad_vertex_index_panics() {
        let mut mesh = PolyMesh::new(gray());
        mesh.add_vertex(Vec3::ZERO);
        let n = mesh.add_normal(Vec3::Y);
        mesh.add_triangle([0, 0, 7], [n, n, n]);
    }

    #[test]
    #[should_panic(expected = "normal index 3 out of range")]
    fn bad_normal_index_panics() {
        let mut mesh = PolyMesh::new(gray());
        mesh.add_vertex(Vec3::ZERO);
        let n = mesh.add_normal(Vec3::Y);
        mesh.add_triangle([0, 0, 0], [n, n, 3]);
    }

    // ---------------------------------------------------------------
    // Step 2: hit tests
    // ---------------------------------------------------------------

    const NO_LIMIT: f32 = f32::INFINITY;

    /// One triangle in the z = 0 plane with corners a = (0,0,0),
    /// b = (2,0,0), c = (0,2,0), facing +z. The 3 corner normals are
    /// given, so tests can check how they are blended.
    fn one_triangle(na: Vec3, nb: Vec3, nc: Vec3) -> PolyMesh {
        let mut mesh = PolyMesh::new(gray());
        mesh.add_vertex(Vec3::new(0.0, 0.0, 0.0));
        mesh.add_vertex(Vec3::new(2.0, 0.0, 0.0));
        mesh.add_vertex(Vec3::new(0.0, 2.0, 0.0));
        let n0 = mesh.add_normal(na);
        let n1 = mesh.add_normal(nb);
        let n2 = mesh.add_normal(nc);
        mesh.add_triangle([0, 1, 2], [n0, n1, n2]);
        mesh
    }

    fn flat_triangle() -> PolyMesh {
        one_triangle(Vec3::Z, Vec3::Z, Vec3::Z)
    }

    /// A ray straight down -z from height 5 above the point (x, y).
    fn ray_down_at(x: f32, y: f32) -> Ray {
        Ray::new(Vec3::new(x, y, 5.0), Vec3::new(0.0, 0.0, -1.0))
    }

    #[test]
    fn triangle_hit_inside() {
        let mesh = flat_triangle();
        let hit = mesh.triangles[0]
            .hit(&mesh, &ray_down_at(0.5, 0.5), EPS, NO_LIMIT)
            .expect("should hit");
        assert!((hit.t - 5.0).abs() < EPS);
        assert!(approx_eq(hit.point, Vec3::new(0.5, 0.5, 0.0)));
        assert!(approx_eq(hit.normal, Vec3::Z));
    }

    #[test]
    fn triangle_miss_outside() {
        // (1.5, 1.5) is past the long edge from b to c.
        let mesh = flat_triangle();
        let ray = ray_down_at(1.5, 1.5);
        assert!(mesh.triangles[0].hit(&mesh, &ray, EPS, NO_LIMIT).is_none());
        // (-0.5, 0.5) is past the edge from a to c.
        let ray = ray_down_at(-0.5, 0.5);
        assert!(mesh.triangles[0].hit(&mesh, &ray, EPS, NO_LIMIT).is_none());
    }

    #[test]
    fn triangle_parallel_ray_misses() {
        let mesh = flat_triangle();
        let ray = Ray::new(Vec3::new(-1.0, 0.5, 0.0), Vec3::X);
        assert!(mesh.triangles[0].hit(&mesh, &ray, EPS, NO_LIMIT).is_none());
    }

    #[test]
    fn triangle_respects_t_range() {
        let mesh = flat_triangle();
        let ray = ray_down_at(0.5, 0.5); // the hit is at t = 5
        assert!(mesh.triangles[0].hit(&mesh, &ray, EPS, 4.0).is_none());
        // A triangle behind the ray is not hit.
        let backwards = Ray::new(Vec3::new(0.5, 0.5, 5.0), Vec3::Z);
        assert!(
            mesh.triangles[0]
                .hit(&mesh, &backwards, EPS, NO_LIMIT)
                .is_none()
        );
    }

    #[test]
    fn normal_is_weighted_average_of_vertex_normals() {
        // At (0.5, 0.5): beta = 0.25 (weight of b), gamma = 0.25 (weight
        // of c), alpha = 1 - 0.25 - 0.25 = 0.5 (weight of a).
        let mesh = one_triangle(Vec3::Z, Vec3::X, Vec3::Y);
        let hit = mesh.triangles[0]
            .hit(&mesh, &ray_down_at(0.5, 0.5), EPS, NO_LIMIT)
            .expect("should hit");
        let expected = (0.5 * Vec3::Z + 0.25 * Vec3::X + 0.25 * Vec3::Y).normalize();
        assert!(approx_eq(hit.normal, expected));
    }

    #[test]
    fn normal_at_a_corner_is_that_corners_normal() {
        // Very close to corner b, the normal is almost exactly nb.
        let nb = Vec3::new(1.0, 0.0, 1.0).normalize();
        let mesh = one_triangle(Vec3::Z, nb, Vec3::Z);
        let hit = mesh.triangles[0]
            .hit(&mesh, &ray_down_at(1.9999, 0.00005), EPS, NO_LIMIT)
            .expect("should hit");
        assert!((hit.normal - nb).length() < 1e-3);
    }

    #[test]
    fn back_side_hit_flips_normal_toward_ray() {
        let mesh = flat_triangle();
        let from_below = Ray::new(Vec3::new(0.5, 0.5, -5.0), Vec3::Z);
        let hit = mesh.triangles[0]
            .hit(&mesh, &from_below, EPS, NO_LIMIT)
            .expect("should hit");
        assert!(approx_eq(hit.normal, -Vec3::Z));
    }

    #[test]
    fn mesh_hit_returns_the_nearest_triangle() {
        // Two triangles, one at z = 0 and one above it at z = 1. The far
        // one is added first; the near one (t = 4) must still win.
        let mut mesh = flat_triangle();
        mesh.add_vertex(Vec3::new(0.0, 0.0, 1.0)); // v3
        mesh.add_vertex(Vec3::new(2.0, 0.0, 1.0)); // v4
        mesh.add_vertex(Vec3::new(0.0, 2.0, 1.0)); // v5
        mesh.add_triangle([3, 4, 5], [0, 1, 2]);

        let hit = mesh
            .hit(&ray_down_at(0.5, 0.5), EPS, NO_LIMIT)
            .expect("should hit");
        assert!((hit.t - 4.0).abs() < EPS);
        assert!(approx_eq(hit.point, Vec3::new(0.5, 0.5, 1.0)));
    }

    #[test]
    fn mesh_hit_misses_when_no_triangle_is_hit() {
        let mesh = lecture_patch();
        let ray = ray_down_at(10.0, 10.0);
        assert!(mesh.hit(&ray, EPS, NO_LIMIT).is_none());
    }

    #[test]
    fn pyramid_side_hit_uses_that_faces_flat_normal() {
        // Looking straight down at (0.3, _, 0.1) hits the right side face
        // (corners (1,0,1), (1,0,-1), apex). Its plane is
        // 3(x - 1) + 2y = 0, so y = 1.5 * (1 - 0.3) = 1.05 there,
        // and its normal is (3, 2, 0), normalized.
        let mesh = flat_pyramid();
        let ray = Ray::new(Vec3::new(0.3, 5.0, 0.1), Vec3::new(0.0, -1.0, 0.0));
        let hit = mesh.hit(&ray, EPS, NO_LIMIT).expect("should hit");
        assert!(approx_eq(hit.point, Vec3::new(0.3, 1.05, 0.1)));
        assert!(approx_eq(hit.normal, Vec3::new(3.0, 2.0, 0.0).normalize()));
    }

    #[test]
    fn pyramid_hit_from_below_sees_the_base() {
        let mesh = flat_pyramid();
        let ray = Ray::new(Vec3::new(0.2, -5.0, 0.3), Vec3::Y);
        let hit = mesh.hit(&ray, EPS, NO_LIMIT).expect("should hit");
        assert!(approx_eq(hit.point, Vec3::new(0.2, 0.0, 0.3)));
        assert!(approx_eq(hit.normal, -Vec3::Y));
    }

    #[test]
    fn translation_moves_the_mesh() {
        let mut mesh = flat_triangle();
        mesh.transform.translation = Vec3::new(10.0, 0.0, 0.0);

        // The old spot is now empty...
        assert!(mesh.hit(&ray_down_at(0.5, 0.5), EPS, NO_LIMIT).is_none());
        // ...and the triangle is found 10 units to the right, with the
        // hit point reported in world space.
        let hit = mesh
            .hit(&ray_down_at(10.5, 0.5), EPS, NO_LIMIT)
            .expect("should hit");
        assert!((hit.t - 5.0).abs() < EPS);
        assert!(approx_eq(hit.point, Vec3::new(10.5, 0.5, 0.0)));
    }

    #[test]
    fn mesh_works_inside_a_scene() {
        // The mesh is a Shape, so it can go in the scene's shape list.
        use crate::scene::Scene;
        let mut scene = Scene::new(Color::BLACK, Color::BLACK);
        scene.add_shape(Box::new(flat_pyramid()));
        let ray = Ray::new(Vec3::new(0.3, 5.0, 0.1), Vec3::new(0.0, -1.0, 0.0));
        let hit = scene.nearest_hit(&ray, EPS, NO_LIMIT).expect("should hit");
        assert!(approx_eq(hit.point, Vec3::new(0.3, 1.05, 0.1)));
    }
}
