//! Cache-blocked matrix multiplication with packing (`docs/design.md` §7).

use rayon::prelude::*;

/// Rows of `C` computed by one micro-kernel call.
const MR: usize = 6;
/// Columns of `C` computed by one micro-kernel call.
const NR: usize = 8;
/// Depth of a block: one `KC × NR` sliver of `B` (16 KiB) stays in L1.
const KC: usize = 256;
/// Rows of `A` per block: a packed `MC × KC` block (192 KiB) stays in L2.
const MC: usize = 96;
/// Below this many multiply-adds, packing costs more than it saves.
const SMALL: usize = 8 * 8 * 8;
/// Fewest multiply-adds worth handing to a thread (roughly 80 µs of work).
/// With smaller pieces, waking threads costs more than they contribute.
pub(crate) const GRAIN: usize = 1 << 21;

/// A borrowed matrix, possibly read as its transpose without copying.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MatRef<'a> {
    data: &'a [f64],
    /// Rows and columns as seen by the product.
    rows: usize,
    cols: usize,
    /// Distance in `data` between vertical and horizontal neighbours.
    row_stride: usize,
    col_stride: usize,
}

impl<'a> MatRef<'a> {
    /// A row-major `rows × cols` matrix.
    pub(crate) fn new(data: &'a [f64], rows: usize, cols: usize) -> Self {
        debug_assert_eq!(data.len(), rows * cols);
        Self { data, rows, cols, row_stride: cols, col_stride: 1 }
    }

    /// The transpose: the same data with the axes swapped.
    pub(crate) fn t(self) -> Self {
        Self {
            data: self.data,
            rows: self.cols,
            cols: self.rows,
            row_stride: self.col_stride,
            col_stride: self.row_stride,
        }
    }

    fn at(&self, i: usize, j: usize) -> f64 {
        self.data[i * self.row_stride + j * self.col_stride]
    }
}

/// `a · b + c`, fused where the target has the instruction. Elsewhere
/// `mul_add` would call a slow software routine.
#[inline]
fn fmadd(a: f64, b: f64, c: f64) -> f64 {
    if cfg!(any(target_arch = "aarch64", target_feature = "fma")) {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

/// Appends a matrix to `out` as slivers `W` elements wide, in the order the
/// micro-kernel reads them. `get(p, w)` is the element at depth
/// `p` and position `w` across; short slivers are padded with zeros.
fn pack<const W: usize>(
    out: &mut Vec<f64>,
    depth: usize,
    width: usize,
    get: impl Fn(usize, usize) -> f64,
) {
    out.reserve(width.next_multiple_of(W) * depth);
    for start in (0..width).step_by(W) {
        let filled = W.min(width - start);
        for p in 0..depth {
            out.extend((0..filled).map(|w| get(p, start + w)));
            out.extend(std::iter::repeat_n(0.0, W - filled));
        }
    }
}

/// The micro-kernel: an `MR × NR` tile of `A·B` from two packed slivers.
///
/// The tile lives in local variables, so the compiler keeps it in vector
/// registers for the whole loop and touches memory only to read the slivers.
#[inline(never)]
fn micro(a: &[f64], b: &[f64]) -> [[f64; NR]; MR] {
    let mut tile = [[0.0; NR]; MR];
    for (a, b) in a.chunks_exact(MR).zip(b.chunks_exact(NR)) {
        let (Some(a), Some(b)) = (a.first_chunk::<MR>(), b.first_chunk::<NR>()) else { break };
        for (row, &ai) in tile.iter_mut().zip(a) {
            for (t, &bj) in row.iter_mut().zip(b) {
                *t = fmadd(ai, bj, *t);
            }
        }
    }
    tile
}

/// Plain i-k-j product for matrices too small to be worth packing.
fn small(a: MatRef<'_>, b: MatRef<'_>, c: &mut [f64]) {
    for (i, row) in c.chunks_exact_mut(b.cols).enumerate() {
        for k in 0..a.cols {
            let aik = a.at(i, k);
            for (j, c) in row.iter_mut().enumerate() {
                *c = fmadd(aik, b.at(k, j), *c);
            }
        }
    }
}

/// Adds `A·B` into the row-major `c`, on several threads if it is large.
///
/// Each output row is computed by one thread with the same operations in the
/// same order however the rows are divided, so the result does not depend on
/// the number of threads.
///
/// # Panics
///
/// Panics if the inner dimensions differ or `c` has the wrong length.
pub(crate) fn gemm(a: MatRef<'_>, b: MatRef<'_>, c: &mut [f64]) {
    let (m, k, n) = (a.rows, a.cols, b.cols);
    assert_eq!(k, b.rows, "inner dimensions must match");
    assert_eq!(c.len(), m * n, "output has the wrong size");
    if m * k * n == 0 {
        return;
    }
    if m * k * n <= SMALL {
        small(a, b, c);
        return;
    }
    // Pack all of B up front: one section per KC rows of B.
    let mut pb = Vec::with_capacity(k * n.next_multiple_of(NR));
    for k0 in (0..k).step_by(KC) {
        pack::<NR>(&mut pb, KC.min(k - k0), n, |p, j| b.at(k0 + p, j));
    }
    // Up to a few blocks per thread, so that slower cores can take fewer.
    let blocks = (m * k * n / GRAIN).min(3 * rayon::current_num_threads());
    if blocks > 1 {
        let rows = m.div_ceil(blocks).next_multiple_of(MR).min(MC);
        c.par_chunks_mut(rows * n).enumerate().for_each_init(Vec::new, |pa, (block, c)| {
            block_product(a, block * rows, &pb, pa, c, n);
        });
    } else {
        let mut pa = Vec::new();
        for (block, c) in c.chunks_mut(MC * n).enumerate() {
            block_product(a, block * MC, &pb, &mut pa, c, n);
        }
    }
}

/// Adds rows `i0..` of `A·B` into `c`, which holds as many rows as should be
/// computed. `pb` is all of `B`, packed; `pa` is scratch space.
fn block_product(a: MatRef<'_>, i0: usize, pb: &[f64], pa: &mut Vec<f64>, c: &mut [f64], n: usize) {
    let mc = c.len() / n;
    let section = KC * n.next_multiple_of(NR);
    for (s, pb) in pb.chunks(section).enumerate() {
        let k0 = s * KC;
        let kc = KC.min(a.cols - k0);
        pa.clear();
        pack::<MR>(pa, kc, mc, |p, i| a.at(i0 + i, k0 + p));
        for (jr, b_sliver) in pb.chunks_exact(kc * NR).enumerate() {
            let j = jr * NR;
            let width = NR.min(n - j);
            for (a_sliver, rows) in pa.chunks_exact(kc * MR).zip(c.chunks_mut(MR * n)) {
                let tile = micro(a_sliver, b_sliver);
                for (row, t) in rows.chunks_exact_mut(n).zip(&tile) {
                    for (c, t) in row[j..j + width].iter_mut().zip(t) {
                        *c += t;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    fn randn(n: usize, rng: &mut Rng) -> Vec<f64> {
        (0..n).map(|_| rng.normal()).collect()
    }

    fn transposed(x: &[f64], rows: usize, cols: usize) -> Vec<f64> {
        (0..cols).flat_map(|j| (0..rows).map(move |i| x[i * cols + j])).collect()
    }

    /// Compares `gemm` with the textbook definition for every combination of
    /// transposed inputs.
    fn check(m: usize, k: usize, n: usize) {
        let mut rng = Rng::new((m * 31 + k * 7 + n) as u64);
        let (a, b) = (randn(m * k, &mut rng), randn(k * n, &mut rng));
        let (at, bt) = (transposed(&a, m, k), transposed(&b, k, n));
        let mut want = vec![1.0; m * n];
        for i in 0..m {
            for j in 0..n {
                want[i * n + j] += (0..k).map(|p| a[i * k + p] * b[p * n + j]).sum::<f64>();
            }
        }
        for (ta, tb) in [(false, false), (true, false), (false, true), (true, true)] {
            let a = if ta { MatRef::new(&at, k, m).t() } else { MatRef::new(&a, m, k) };
            let b = if tb { MatRef::new(&bt, n, k).t() } else { MatRef::new(&b, k, n) };
            // Starting from ones also checks that the product is added.
            let mut got = vec![1.0; m * n];
            gemm(a, b, &mut got);
            for (x, y) in got.iter().zip(&want) {
                assert!((x - y).abs() < 1e-10, "{m}x{k}x{n} {ta} {tb}: {x} vs {y}");
            }
        }
    }

    #[test]
    fn matches_definition_around_tile_edges() {
        for m in [1, MR - 1, MR, MR + 1, 2 * MR + 1] {
            for n in [1, NR - 1, NR, NR + 1, 3 * NR + 2] {
                for k in [1, 9, 33] {
                    check(m, k, n);
                }
            }
        }
    }

    #[test]
    fn matches_definition_around_block_edges() {
        check(MC + 1, KC + 1, NR + 3);
        check(MC, KC, NR);
        check(2 * MC + 5, 3, 2 * NR + 1);
        check(5, 2 * KC + 7, 11);
    }

    #[test]
    fn result_is_identical_for_any_thread_count() {
        let (m, k, n) = (260, 270, 75);
        assert!(m * k * n >= 2 * GRAIN);
        let mut rng = Rng::new(8);
        let (a, b) = (randn(m * k, &mut rng), randn(k * n, &mut rng));
        let run = |threads| {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            let mut c = vec![0.0; m * n];
            pool.install(|| gemm(MatRef::new(&a, m, k), MatRef::new(&b, k, n), &mut c));
            c
        };
        let one = run(1);
        for threads in [2, 3, 7] {
            assert_eq!(one, run(threads), "{threads} threads");
        }
    }

    #[test]
    fn empty_products_leave_the_output_alone() {
        let mut c = [3.0, 4.0];
        gemm(MatRef::new(&[], 2, 0), MatRef::new(&[], 0, 1), &mut c);
        assert_eq!(c, [3.0, 4.0]);
        gemm(MatRef::new(&[], 0, 2), MatRef::new(&[1.0, 2.0], 2, 1), &mut []);
    }
}
