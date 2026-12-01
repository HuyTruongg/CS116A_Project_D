//! obj.rs
//!
//! Ray Tracer - Stage 3
//!
//! A simplified Wavefront .obj reader. It reads a text file into a `PolyMesh`.
//!
//! Supported lines:
//!   v  x y z     a vertex position
//!   vn x y z     a vertex normal
//!   f  a b c     a triangle; each corner can be written as
//!                  7        (vertex only)
//!                  7//2     (vertex // normal)
//!                  7/3/2    (vertex / texture / normal; texture ignored)
//!                  7/3      (vertex / texture; texture ignored)
//! Every other line (#, vt, g, o, s, mtllib, usemtl, ...) is skipped.
//!
//! Indices in a .obj file start at 1, but Rust vectors start at 0, so
//! every index has 1 subtracted.
//!
//! Faces with more than 3 corners are split into triangles as a fan.
//! If the file has faces without normals, smooth vertex normals are
//! computed for them.

use crate::material::Material;
use crate::polymesh::PolyMesh;
use glam::Vec3;

/// One face corner as read from an `f` line, already changed to
/// 0-based indices. `normal` is None when the corner has no normal.
#[derive(Debug, Clone, Copy)]
struct Corner {
    vertex: usize,
    normal: Option<usize>,
}

/// Read the .obj file at `path` into a mesh with the given material.
/// Panics with a message if the file can't be read or a line is wrong.
pub fn load_obj(path: &str, material: Material) -> PolyMesh {
    let text = std::fs::read_to_string(path).expect("could not read the .obj file");
    parse_obj(&text, material)
}

/// Read .obj text (the contents of a file) into a mesh.
pub fn parse_obj(text: &str, material: Material) -> PolyMesh {
    let mut mesh = PolyMesh::new(material);

    // Faces are collected first and turned into triangles at the end,
    // because some may need vertex normals computed from the whole mesh.
    let mut faces: Vec<[Corner; 3]> = Vec::new();

    let mut line_number = 0;
    for line in text.lines() {
        line_number += 1;

        // Split the line into words, e.g. "v 1.0 2.0 3.0" -> ["v", "1.0", "2.0", "3.0"]
        let mut words: Vec<&str> = Vec::new();
        for word in line.split_whitespace() {
            words.push(word);
        }
        if words.is_empty() {
            continue; // blank line
        }

        if words[0] == "v" {
            let point = read_vec3(&words, line_number);
            mesh.add_vertex(point);
        } else if words[0] == "vn" {
            let normal = read_vec3(&words, line_number);
            mesh.add_normal(normal);
        } else if words[0] == "f" {
            // Read every corner on the line.
            let mut corners: Vec<Corner> = Vec::new();
            for i in 1..words.len() {
                corners.push(read_corner(words[i], line_number));
            }
            if corners.len() < 3 {
                panic!("line {}: a face needs at least 3 corners", line_number);
            }
            // Split into triangles as a fan around the first corner:
            // (0,1,2), (0,2,3), ... A triangle gives exactly one
            for i in 1..(corners.len() - 1) {
                faces.push([corners[0], corners[i], corners[i + 1]]);
            }
        }
        // Any other kind of line is skipped
    }

    // If any corner has no normal, compute smooth vertex normals and add
    // them after the file's own normals: vertex k gets normal
    // `first_computed + k`.
    let mut first_computed = 0;
    let mut need_normals = false;
    for f in 0..faces.len() {
        for c in 0..3 {
            if faces[f][c].normal.is_none() {
                need_normals = true;
            }
        }
    }
    if need_normals {
        first_computed = mesh.normals.len();
        add_vertex_normals(&mut mesh, &faces);
    }

    // Build the triangles
    for f in 0..faces.len() {
        let mut vertex_ids = [0; 3];
        let mut normal_ids = [0; 3];
        for c in 0..3 {
            let corner = faces[f][c];
            vertex_ids[c] = corner.vertex;
            normal_ids[c] = match corner.normal {
                Some(n) => n,
                None => first_computed + corner.vertex,
            };
        }
        mesh.add_triangle(vertex_ids, normal_ids);
    }

    mesh
}

/// Read the 3 numbers after the first word of a `v` or `vn` line.
fn read_vec3(words: &Vec<&str>, line_number: usize) -> Vec3 {
    if words.len() < 4 {
        panic!(
            "line {}: expected 3 numbers after '{}'",
            line_number, words[0]
        );
    }
    let x = read_number(words[1], line_number);
    let y = read_number(words[2], line_number);
    let z = read_number(words[3], line_number);
    Vec3::new(x, y, z)
}

fn read_number(word: &str, line_number: usize) -> f32 {
    match word.parse::<f32>() {
        Ok(value) => value,
        Err(_) => panic!("line {}: '{}' is not a number", line_number, word),
    }
}

/// Read one face corner such as "7", "7//2", "7/3/2" or "7/3", and
/// change its 1-based indices to 0-based.
fn read_corner(word: &str, line_number: usize) -> Corner {
    // "7/3/2" -> ["7", "3", "2"];  "7//2" -> ["7", "", "2"];  "7" -> ["7"]
    let mut parts: Vec<&str> = Vec::new();
    for part in word.split('/') {
        parts.push(part);
    }

    let vertex = read_index(parts[0], line_number);
    let mut normal = None;
    if parts.len() >= 3 && !parts[2].is_empty() {
        normal = Some(read_index(parts[2], line_number));
    }
    Corner { vertex, normal }
}

/// Read a 1-based .obj index and return it 0-based.
fn read_index(word: &str, line_number: usize) -> usize {
    match word.parse::<usize>() {
        Ok(index) if index >= 1 => index - 1,
        _ => panic!(
            "line {}: '{}' is not a valid index (must be a whole number, 1 or more)",
            line_number, word
        ),
    }
}

/// Add one smooth normal per vertex to the mesh's normal table, in vertex
/// order:
///     Each vertex's normal is the sum of the face normals of the triangles around it, made unit length.
///     The face normals are not normalized first, so bigger triangles count more.
fn add_vertex_normals(mesh: &mut PolyMesh, faces: &Vec<[Corner; 3]>) {
    let mut sums = vec![Vec3::ZERO; mesh.vertices.len()];

    for f in 0..faces.len() {
        let a = faces[f][0].vertex;
        let b = faces[f][1].vertex;
        let c = faces[f][2].vertex;
        let pa = mesh.vertices[a];
        let pb = mesh.vertices[b];
        let pc = mesh.vertices[c];
        let face_normal = (pb - pa).cross(pc - pa); // length = 2 x area
        sums[a] += face_normal;
        sums[b] += face_normal;
        sums[c] += face_normal;
    }

    for k in 0..sums.len() {
        // A vertex that no triangle uses has a zero sum; give it any
        // unit normal so normalize() doesn't produce NaN.
        if sums[k].length() == 0.0 {
            mesh.add_normal(Vec3::Y);
        } else {
            mesh.add_normal(sums[k]);
        }
    }
}

/// The lowest y value of any vertex in the mesh, e.g. a model's bottom.
#[allow(dead_code)]
pub fn lowest_y(mesh: &PolyMesh) -> f32 {
    let mut lowest = f32::INFINITY;
    for i in 0..mesh.vertices.len() {
        if mesh.vertices[i].y < lowest {
            lowest = mesh.vertices[i].y;
        }
    }
    lowest
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::Ray;
    use crate::film::Color;
    use crate::shape::Shape;

    const EPS: f32 = 1e-5;

    fn gray() -> Material {
        Material::new(Color::new(0.5, 0.5, 0.5), Color::BLACK, 1.0)
    }

    fn approx_eq(a: Vec3, b: Vec3) -> bool {
        (a - b).length() < EPS
    }

    /// The square pyramid from Lecture 11 ("An .obj File: A Square
    /// Pyramid"), with one normal per face added (vertex//normal).
    const PYRAMID_OBJ: &str = "
# pyramid.obj - 5 vertices, 6 triangles
v -1.0  0.0   1.0
v  1.0  0.0   1.0
v  1.0  0.0  -1.0
v -1.0  0.0  -1.0
v  0.0  1.5   0.0

vn 0 -1 0
vn 0 0.8 1.2
vn 1.2 0.8 0
vn 0 0.8 -1.2
vn -1.2 0.8 0

f 1//1 4//1 3//1
f 1//1 3//1 2//1
f 1//2 2//2 5//2
f 2//3 3//3 5//3
f 3//4 4//4 5//4
f 4//5 1//5 5//5
";

    #[test]
    fn reads_vertices_normals_and_triangles() {
        let mesh = parse_obj(PYRAMID_OBJ, gray());
        assert_eq!(mesh.vertices.len(), 5);
        assert_eq!(mesh.normals.len(), 5);
        assert_eq!(mesh.triangle_count(), 6);
        assert!(approx_eq(mesh.vertices[4], Vec3::new(0.0, 1.5, 0.0)));
    }

    #[test]
    fn indices_change_from_1_based_to_0_based() {
        // "f 1//2 2//2 5//2" -> vertices [0, 1, 4], normals [1, 1, 1]
        let mesh = parse_obj(PYRAMID_OBJ, gray());
        assert_eq!(mesh.triangles[2].vertices, [0, 1, 4]);
        assert_eq!(mesh.triangles[2].normals, [1, 1, 1]);
    }

    #[test]
    fn file_normals_are_unit_length_and_match_the_faces() {
        let mesh = parse_obj(PYRAMID_OBJ, gray());
        for t in 0..mesh.triangle_count() {
            let normals = mesh.triangle_normals(t);
            assert!((normals[0].length() - 1.0).abs() < EPS);
            assert!(approx_eq(normals[0], mesh.face_normal(t)));
        }
    }

    #[test]
    fn all_corner_formats_are_read() {
        let text = "
v 0 0 0
v 1 0 0
v 0 1 0
vt 0 0
vn 0 0 1
f 1/1/1 2//1 3/1
";
        let mesh = parse_obj(text, gray());
        assert_eq!(mesh.triangle_count(), 1);
        assert_eq!(mesh.triangles[0].vertices, [0, 1, 2]);
        // Corners 1 and 2 use the file's normal (index 0). Corner 3 had
        // none, so it uses a computed normal: after the 1 file normal,
        // vertex 2 gets normal 1 + 2 = 3.
        assert_eq!(mesh.triangles[0].normals, [0, 0, 3]);
        assert!(approx_eq(mesh.normals[3], Vec3::Z));
    }

    #[test]
    fn missing_normals_are_computed_smooth() {
        // Two triangles folded along the edge from (0,0,0) to (0,0,1),
        // one facing +y and one facing +x, without any vn lines. The
        // shared edge vertices get the average of both faces.
        let text = "
v 0 0 0
v 0 0 1
v -1 0 0
v 0 -1 0
f 1 3 2
f 1 2 4
";
        let mesh = parse_obj(text, gray());
        assert_eq!(mesh.normals.len(), 4); // one per vertex
        let both = Vec3::new(1.0, 1.0, 0.0).normalize();
        assert!(approx_eq(mesh.normals[0], both));
        assert!(approx_eq(mesh.normals[1], both));
        assert!(approx_eq(mesh.normals[2], Vec3::Y)); // only in the +y face
        assert!(approx_eq(mesh.normals[3], Vec3::X)); // only in the +x face
    }

    #[test]
    fn quads_are_split_into_two_triangles() {
        let text = "
v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
f 1 2 3 4
";
        let mesh = parse_obj(text, gray());
        assert_eq!(mesh.triangle_count(), 2);
        assert_eq!(mesh.triangles[0].vertices, [0, 1, 2]);
        assert_eq!(mesh.triangles[1].vertices, [0, 2, 3]);
    }

    #[test]
    fn loaded_mesh_can_be_hit() {
        let mesh = parse_obj(PYRAMID_OBJ, gray());
        let ray = Ray::new(Vec3::new(0.3, 5.0, 0.1), Vec3::new(0.0, -1.0, 0.0));
        let hit = mesh.hit(&ray, 1e-4, f32::INFINITY).expect("should hit");
        assert!(approx_eq(hit.point, Vec3::new(0.3, 1.05, 0.1)));
    }

    #[test]
    #[should_panic(expected = "line 2: '0' is not a valid index")]
    fn index_zero_is_an_error() {
        parse_obj("v 0 0 0\nf 0 1 1", gray());
    }

    #[test]
    #[should_panic(expected = "line 1: 'abc' is not a number")]
    fn bad_number_is_an_error() {
        parse_obj("v abc 0 0", gray());
    }
}
