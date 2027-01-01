//! Shape, stride, and NumPy-style broadcasting utilities.

/// Computes the product of dimensions in `shape` (`1` for empty scalar shape `[]`).
#[inline]
pub fn numel(shape: &[usize]) -> usize {
    shape.iter().copied().product()
}

/// Computes row-major C-contiguous strides for `shape`.
pub fn compute_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; shape.len()];
    for i in (0..shape.len()).rev() {
        if i + 1 < shape.len() {
            strides[i] = strides[i + 1] * shape[i + 1];
        }
    }
    strides
}

/// Computes the NumPy broadcast shape of `a` and `b`.
///
/// # Panics
/// Panics if the shapes are not broadcast-compatible.
pub fn broadcast_shape(a: &[usize], b: &[usize]) -> Vec<usize> {
    let nd = a.len().max(b.len());
    let mut out = vec![0usize; nd];
    for i in 0..nd {
        let da = if i < nd - a.len() {
            1
        } else {
            a[i - (nd - a.len())]
        };
        let db = if i < nd - b.len() {
            1
        } else {
            b[i - (nd - b.len())]
        };
        if da == db {
            out[i] = da;
        } else if da == 1 {
            out[i] = db;
        } else if db == 1 {
            out[i] = da;
        } else {
            panic!("shapes {a:?} and {b:?} are not broadcast-compatible at axis {i}");
        }
    }
    out
}

/// Computes broadcast strides for indexing a tensor of shape `src_shape` inside a loop over
/// `target_shape` (`target_shape.len() >= src_shape.len()`). Broadcasted dimensions get stride `0`.
pub fn broadcast_strides(src_shape: &[usize], target_shape: &[usize]) -> Vec<usize> {
    let nd = target_shape.len();
    assert!(
        nd >= src_shape.len(),
        "cannot broadcast {src_shape:?} to lower-rank shape {target_shape:?}"
    );
    let src_strides = compute_strides(src_shape);
    let offset = nd - src_shape.len();
    let mut out = vec![0usize; nd];
    for i in 0..nd {
        if i < offset {
            out[i] = 0;
        } else {
            let si = i - offset;
            if src_shape[si] == target_shape[i] {
                out[i] = src_strides[si];
            } else if src_shape[si] == 1 {
                out[i] = 0;
            } else {
                panic!("cannot broadcast {src_shape:?} to {target_shape:?} at axis {i}");
            }
        }
    }
    out
}

/// Sums out broadcasted dimensions from `grad` (of shape `grad_shape`) so it matches `target_shape`.
pub fn unbroadcast_data(grad: &[f32], grad_shape: &[usize], target_shape: &[usize]) -> Vec<f32> {
    if grad_shape == target_shape {
        return grad.to_vec();
    }
    let target_n = numel(target_shape);
    let mut out = vec![0.0f32; target_n];
    if target_n == 0 || grad.is_empty() {
        return out;
    }
    let b_strides = broadcast_strides(target_shape, grad_shape);
    let nd = grad_shape.len();
    let mut coords = vec![0usize; nd];
    let mut dst_idx = 0usize;
    for &g in grad {
        out[dst_idx] += g;
        // Increment multi-index
        for d in (0..nd).rev() {
            coords[d] += 1;
            dst_idx += b_strides[d];
            if coords[d] < grad_shape[d] {
                break;
            }
            dst_idx -= coords[d] * b_strides[d];
            coords[d] = 0;
        }
    }
    out
}

/// Computes the flat index in `src` corresponding to every flat index in `target` via incremental
/// coordinate iteration (calls `f(flat_out, src_idx)`).
#[inline]
pub fn for_each_broadcast2<F>(a_shape: &[usize], b_shape: &[usize], out_shape: &[usize], mut f: F)
where
    F: FnMut(usize, usize, usize),
{
    let n = numel(out_shape);
    if n == 0 {
        return;
    }
    let nd = out_shape.len();
    if nd == 0 {
        f(0, 0, 0);
        return;
    }
    let sa = broadcast_strides(a_shape, out_shape);
    let sb = broadcast_strides(b_shape, out_shape);
    let mut coords = vec![0usize; nd];
    let mut ia = 0usize;
    let mut ib = 0usize;
    for io in 0..n {
        f(io, ia, ib);
        for d in (0..nd).rev() {
            coords[d] += 1;
            ia += sa[d];
            ib += sb[d];
            if coords[d] < out_shape[d] {
                break;
            }
            ia -= coords[d] * sa[d];
            ib -= coords[d] * sb[d];
            coords[d] = 0;
        }
    }
}
