// C = A·B on 4×4 tiles.
//
// Every matrix is row-major and padded with zeros to multiples of 4, and
// each vec4 holds four neighbouring elements of one row.

struct Dims {
    rows: u32,  // rows of A and C, in tiles
    inner: u32, // columns of A and rows of B, in tiles
    cols: u32,  // columns of B and C, in tiles
    padding: u32,
}

@group(0) @binding(0) var<uniform> dims: Dims;
@group(0) @binding(1) var<storage, read> a: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> b: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> c: array<vec4<f32>>;

// One invocation computes one 4×4 tile of C.
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let row = id.y;
    let col = id.x;
    if (row >= dims.rows || col >= dims.cols) {
        return;
    }
    var tile = array<vec4<f32>, 4>();
    for (var k = 0u; k < dims.inner; k++) {
        let b0 = b[(4u * k + 0u) * dims.cols + col];
        let b1 = b[(4u * k + 1u) * dims.cols + col];
        let b2 = b[(4u * k + 2u) * dims.cols + col];
        let b3 = b[(4u * k + 3u) * dims.cols + col];
        for (var i = 0u; i < 4u; i++) {
            let a_row = a[(4u * row + i) * dims.inner + k];
            tile[i] += a_row.x * b0 + a_row.y * b1 + a_row.z * b2 + a_row.w * b3;
        }
    }
    for (var i = 0u; i < 4u; i++) {
        c[(4u * row + i) * dims.cols + col] = tile[i];
    }
}
