//! Shape manipulation, indexing, slicing, masking, and top-k ops with exact autograd.

use std::cmp::Ordering;

use crate::autograd::BackwardFn;
use crate::shape::{broadcast_shape, broadcast_strides, compute_strides, numel, unbroadcast_data};
use crate::Tensor;

impl Tensor {
    /// Returns a tensor with the same data and `new_shape`.
    ///
    /// # Panics
    /// Panics if `numel(new_shape) != self.numel()`.
    pub fn reshape(&self, new_shape: &[usize]) -> Self {
        assert_eq!(
            numel(new_shape),
            self.numel(),
            "cannot reshape {:?} ({} elems) into {new_shape:?} ({} elems)",
            self.shape(),
            self.numel(),
            numel(new_shape)
        );
        let data = self.to_vec();
        if !Self::should_record(&[self]) {
            return Self::new_leaf(data, new_shape.to_vec(), false);
        }
        let orig_shape = self.shape().to_vec();
        let backward_fn: BackwardFn =
            Box::new(move |grad_out: &Tensor| vec![Some(grad_out.reshape(&orig_shape))]);
        Self::from_op(data, new_shape.to_vec(), vec![self.clone()], backward_fn)
    }

    /// Permutes tensor dimensions according to `dims`.
    ///
    /// # Panics
    /// Panics if `dims` is not a valid permutation of `0..self.ndim()`.
    pub fn permute(&self, dims: &[usize]) -> Self {
        let nd = self.ndim();
        assert_eq!(
            dims.len(),
            nd,
            "permute expected {nd} dims, got {}",
            dims.len()
        );
        let mut seen = vec![false; nd];
        let mut out_shape = vec![0usize; nd];
        let mut inv_dims = vec![0usize; nd];
        for (i, &d) in dims.iter().enumerate() {
            assert!(
                d < nd && !seen[d],
                "invalid permutation {dims:?} for rank {nd}"
            );
            seen[d] = true;
            out_shape[i] = self.shape()[d];
            inv_dims[d] = i;
        }

        let src_data = self.data_read();
        let src_strides = compute_strides(self.shape());
        let n = src_data.len();
        let mut out_data = vec![0.0f32; n];

        if n > 0 {
            if nd == 0 {
                out_data[0] = src_data[0];
            } else {
                let mapped_strides: Vec<usize> = dims.iter().map(|&d| src_strides[d]).collect();
                let mut coords = vec![0usize; nd];
                let mut src_idx = 0usize;
                for dst_val in out_data.iter_mut() {
                    *dst_val = src_data[src_idx];
                    for axis in (0..nd).rev() {
                        coords[axis] += 1;
                        src_idx += mapped_strides[axis];
                        if coords[axis] < out_shape[axis] {
                            break;
                        }
                        src_idx -= coords[axis] * mapped_strides[axis];
                        coords[axis] = 0;
                    }
                }
            }
        }
        drop(src_data);

        if !Self::should_record(&[self]) {
            return Self::new_leaf(out_data, out_shape, false);
        }
        let backward_fn: BackwardFn =
            Box::new(move |grad_out: &Tensor| vec![Some(grad_out.permute(&inv_dims))]);
        Self::from_op(out_data, out_shape, vec![self.clone()], backward_fn)
    }

    /// Swaps dimensions `d0` and `d1`.
    pub fn transpose(&self, d0: usize, d1: usize) -> Self {
        let nd = self.ndim();
        assert!(
            d0 < nd && d1 < nd,
            "transpose dims ({d0}, {d1}) out of bounds for rank {nd}"
        );
        let mut dims: Vec<usize> = (0..nd).collect();
        dims.swap(d0, d1);
        self.permute(&dims)
    }

    /// 2-D matrix transpose (equivalent to `transpose(0, 1)`).
    ///
    /// # Panics
    /// Panics if `self.ndim() != 2`.
    pub fn t(&self) -> Self {
        assert_eq!(
            self.ndim(),
            2,
            "t() requires a 2-D tensor, got {:?}",
            self.shape()
        );
        self.transpose(0, 1)
    }

    /// Inserts a dimension of size `1` at position `dim` (`0..=self.ndim()`).
    pub fn unsqueeze(&self, dim: usize) -> Self {
        assert!(
            dim <= self.ndim(),
            "unsqueeze dim {dim} out of bounds for rank {}",
            self.ndim()
        );
        let mut new_shape = self.shape().to_vec();
        new_shape.insert(dim, 1);
        self.reshape(&new_shape)
    }

    /// Removes a dimension of size `1` at position `dim`.
    ///
    /// # Panics
    /// Panics if `dim >= self.ndim()` or `self.shape()[dim] != 1`.
    pub fn squeeze(&self, dim: usize) -> Self {
        assert!(
            dim < self.ndim(),
            "squeeze dim {dim} out of bounds for rank {}",
            self.ndim()
        );
        assert_eq!(
            self.shape()[dim],
            1,
            "cannot squeeze dim {dim} of size {} in shape {:?}",
            self.shape()[dim],
            self.shape()
        );
        let mut new_shape = self.shape().to_vec();
        new_shape.remove(dim);
        self.reshape(&new_shape)
    }

    /// Broadcasts `self` to `target_shape` (NumPy broadcasting rules).
    pub fn expand(&self, target_shape: &[usize]) -> Self {
        if self.shape() == target_shape {
            let data = self.to_vec();
            if !Self::should_record(&[self]) {
                return Self::new_leaf(data, target_shape.to_vec(), false);
            }
            let backward_fn: BackwardFn =
                Box::new(|grad_out: &Tensor| vec![Some(grad_out.clone_detached())]);
            return Self::from_op(data, target_shape.to_vec(), vec![self.clone()], backward_fn);
        }

        let b_strides = broadcast_strides(self.shape(), target_shape);
        let out_n = numel(target_shape);
        let src_data = self.data_read();
        let mut out_data = vec![0.0f32; out_n];
        let nd = target_shape.len();

        if out_n > 0 {
            if nd == 0 {
                out_data[0] = src_data[0];
            } else {
                let mut coords = vec![0usize; nd];
                let mut src_idx = 0usize;
                for dst in out_data.iter_mut() {
                    *dst = src_data[src_idx];
                    for axis in (0..nd).rev() {
                        coords[axis] += 1;
                        src_idx += b_strides[axis];
                        if coords[axis] < target_shape[axis] {
                            break;
                        }
                        src_idx -= coords[axis] * b_strides[axis];
                        coords[axis] = 0;
                    }
                }
            }
        }
        drop(src_data);

        if !Self::should_record(&[self]) {
            return Self::new_leaf(out_data, target_shape.to_vec(), false);
        }
        let orig_shape = self.shape().to_vec();
        let out_shape_saved = target_shape.to_vec();
        let backward_fn: BackwardFn = Box::new(move |grad_out: &Tensor| {
            let g_data = grad_out.data_read();
            let unb = unbroadcast_data(&g_data, &out_shape_saved, &orig_shape);
            vec![Some(Tensor::from_vec(unb, &orig_shape))]
        });
        Self::from_op(
            out_data,
            target_shape.to_vec(),
            vec![self.clone()],
            backward_fn,
        )
    }

    /// Slices `[start .. start + len]` along dimension `dim`.
    pub fn narrow(&self, dim: usize, start: usize, len: usize) -> Self {
        assert!(
            dim < self.ndim(),
            "narrow dim {dim} out of bounds for rank {}",
            self.ndim()
        );
        let dim_size = self.shape()[dim];
        assert!(
            start + len <= dim_size,
            "narrow [{start}..{}] out of bounds for dim {dim} size {dim_size}",
            start + len
        );
        let outer: usize = self.shape()[..dim].iter().product();
        let inner: usize = self.shape()[dim + 1..].iter().product();
        let mut out_shape = self.shape().to_vec();
        out_shape[dim] = len;

        let src = self.data_read();
        let mut out = vec![0.0f32; outer * len * inner];
        for o in 0..outer {
            let src_off = (o * dim_size + start) * inner;
            let dst_off = o * len * inner;
            out[dst_off..dst_off + len * inner]
                .copy_from_slice(&src[src_off..src_off + len * inner]);
        }
        drop(src);

        if !Self::should_record(&[self]) {
            return Self::new_leaf(out, out_shape, false);
        }
        let orig_shape = self.shape().to_vec();
        let backward_fn: BackwardFn = Box::new(move |grad_out: &Tensor| {
            let g = grad_out.data_read();
            let mut gx = vec![0.0f32; outer * dim_size * inner];
            for o in 0..outer {
                let dst_off = (o * dim_size + start) * inner;
                let src_off = o * len * inner;
                gx[dst_off..dst_off + len * inner]
                    .copy_from_slice(&g[src_off..src_off + len * inner]);
            }
            vec![Some(Tensor::from_vec(gx, &orig_shape))]
        });
        Self::from_op(out, out_shape, vec![self.clone()], backward_fn)
    }

    /// Alias for [`Tensor::narrow`].
    pub fn slice_dim(&self, dim: usize, start: usize, len: usize) -> Self {
        self.narrow(dim, start, len)
    }

    /// Concatenates `tensors` along dimension `dim`.
    ///
    /// # Panics
    /// Panics if `tensors` is empty or shapes disagree on any non-`dim` axis.
    pub fn cat(tensors: &[&Tensor], dim: usize) -> Self {
        assert!(!tensors.is_empty(), "cat requires at least one tensor");
        let first_shape = tensors[0].shape();
        let nd = first_shape.len();
        assert!(dim < nd, "cat dim {dim} out of bounds for rank {nd}");

        let mut total_dim = 0usize;
        let mut lens = Vec::with_capacity(tensors.len());
        for t in tensors {
            assert_eq!(t.ndim(), nd, "cat rank mismatch");
            for d in 0..nd {
                if d != dim {
                    assert_eq!(
                        t.shape()[d],
                        first_shape[d],
                        "cat shape mismatch at axis {d}: {:?} vs {:?}",
                        t.shape(),
                        first_shape
                    );
                }
            }
            lens.push(t.shape()[dim]);
            total_dim += t.shape()[dim];
        }

        let outer: usize = first_shape[..dim].iter().product();
        let inner: usize = first_shape[dim + 1..].iter().product();
        let mut out_shape = first_shape.to_vec();
        out_shape[dim] = total_dim;

        let mut out = vec![0.0f32; outer * total_dim * inner];
        let mut offset_dim = 0usize;
        for (t, &len) in tensors.iter().zip(lens.iter()) {
            let src = t.data_read();
            for o in 0..outer {
                let dst_off = (o * total_dim + offset_dim) * inner;
                let src_off = o * len * inner;
                out[dst_off..dst_off + len * inner]
                    .copy_from_slice(&src[src_off..src_off + len * inner]);
            }
            offset_dim += len;
        }

        if !Self::should_record(tensors) {
            return Self::new_leaf(out, out_shape, false);
        }
        let inputs: Vec<Tensor> = tensors.iter().map(|t| (*t).clone()).collect();
        let req_flags: Vec<bool> = tensors.iter().map(|t| t.requires_grad()).collect();
        let backward_fn: BackwardFn = Box::new(move |grad_out: &Tensor| {
            let mut result = Vec::with_capacity(lens.len());
            let mut off = 0usize;
            for (&len, &req) in lens.iter().zip(req_flags.iter()) {
                if req {
                    result.push(Some(grad_out.narrow(dim, off, len)));
                } else {
                    result.push(None);
                }
                off += len;
            }
            result
        });
        Self::from_op(out, out_shape, inputs, backward_fn)
    }

    /// Stacks `tensors` along a new axis `dim` (`0..=rank`).
    pub fn stack(tensors: &[&Tensor], dim: usize) -> Self {
        assert!(!tensors.is_empty(), "stack requires at least one tensor");
        let unsqueezed: Vec<Tensor> = tensors.iter().map(|t| t.unsqueeze(dim)).collect();
        let refs: Vec<&Tensor> = unsqueezed.iter().collect();
        Self::cat(&refs, dim)
    }

    /// Splits `self` into up to `chunks` contiguous tensors along `dim`.
    pub fn chunk(&self, chunks: usize, dim: usize) -> Vec<Self> {
        assert!(chunks > 0, "chunk requires chunks > 0");
        assert!(
            dim < self.ndim(),
            "chunk dim {dim} out of bounds for rank {}",
            self.ndim()
        );
        let dim_size = self.shape()[dim];
        let chunk_size = dim_size.div_ceil(chunks);
        let mut out = Vec::new();
        let mut start = 0usize;
        while start < dim_size {
            let len = chunk_size.min(dim_size - start);
            out.push(self.narrow(dim, start, len));
            start += len;
        }
        out
    }

    /// Pads dimension `dim` with `pad_left` copies of `val` before and `pad_right` copies after.
    pub fn pad_dim(&self, dim: usize, pad_left: usize, pad_right: usize, val: f32) -> Self {
        assert!(
            dim < self.ndim(),
            "pad_dim {dim} out of bounds for rank {}",
            self.ndim()
        );
        let orig_dim = self.shape()[dim];
        let new_dim = orig_dim + pad_left + pad_right;
        let outer: usize = self.shape()[..dim].iter().product();
        let inner: usize = self.shape()[dim + 1..].iter().product();

        let mut out_shape = self.shape().to_vec();
        out_shape[dim] = new_dim;
        let mut out = vec![val; outer * new_dim * inner];

        let src = self.data_read();
        for o in 0..outer {
            let dst_off = (o * new_dim + pad_left) * inner;
            let src_off = o * orig_dim * inner;
            out[dst_off..dst_off + orig_dim * inner]
                .copy_from_slice(&src[src_off..src_off + orig_dim * inner]);
        }
        drop(src);

        if !Self::should_record(&[self]) {
            return Self::new_leaf(out, out_shape, false);
        }
        let backward_fn: BackwardFn =
            Box::new(move |grad_out: &Tensor| vec![Some(grad_out.narrow(dim, pad_left, orig_dim))]);
        Self::from_op(out, out_shape, vec![self.clone()], backward_fn)
    }

    /// Pads the last dimension with `pad_left` and `pad_right` copies of `val`.
    pub fn pad_last(&self, pad_left: usize, pad_right: usize, val: f32) -> Self {
        assert!(self.ndim() >= 1, "pad_last requires ndim >= 1");
        self.pad_dim(self.ndim() - 1, pad_left, pad_right, val)
    }

    /// PyTorch-style `gather`: selects values along `dim` using `indices` (shape `idx_shape`).
    ///
    /// `idx_shape.len()` must equal `self.ndim()`, and for `d != dim`, `idx_shape[d] <= self.shape()[d]`.
    pub fn gather(&self, dim: usize, indices: &[usize], idx_shape: &[usize]) -> Self {
        let nd = self.ndim();
        assert!(dim < nd, "gather dim {dim} out of bounds for rank {nd}");
        assert_eq!(idx_shape.len(), nd, "gather idx_shape rank mismatch");
        assert_eq!(
            indices.len(),
            numel(idx_shape),
            "gather indices length {} != numel({idx_shape:?})",
            indices.len()
        );
        for (d, &idim) in idx_shape.iter().enumerate().take(nd) {
            if d != dim {
                assert!(
                    idim <= self.shape()[d],
                    "gather idx_shape[{d}]={idim} > self.shape[{d}]={}",
                    self.shape()[d]
                );
            }
        }

        let src_shape = self.shape().to_vec();
        let src_strides = compute_strides(&src_shape);
        let src = self.data_read();
        let out_n = indices.len();
        let mut out = vec![0.0f32; out_n];
        let mut src_flat_map = vec![0usize; out_n];

        if out_n > 0 {
            let mut coords = vec![0usize; nd];
            for o in 0..out_n {
                let idx_val = indices[o];
                assert!(
                    idx_val < src_shape[dim],
                    "gather index {idx_val} out of bounds for dim {dim} size {}",
                    src_shape[dim]
                );
                let mut src_flat = 0usize;
                for d in 0..nd {
                    let c = if d == dim { idx_val } else { coords[d] };
                    src_flat += c * src_strides[d];
                }
                src_flat_map[o] = src_flat;
                out[o] = src[src_flat];

                for d in (0..nd).rev() {
                    coords[d] += 1;
                    if coords[d] < idx_shape[d] {
                        break;
                    }
                    coords[d] = 0;
                }
            }
        }
        drop(src);

        if !Self::should_record(&[self]) {
            return Self::new_leaf(out, idx_shape.to_vec(), false);
        }
        let orig_n = numel(&src_shape);
        let backward_fn: BackwardFn = Box::new(move |grad_out: &Tensor| {
            let g = grad_out.data_read();
            let mut gx = vec![0.0f32; orig_n];
            for (&sf, &gv) in src_flat_map.iter().zip(g.iter()) {
                gx[sf] += gv;
            }
            vec![Some(Tensor::from_vec(gx, &src_shape))]
        });
        Self::from_op(out, idx_shape.to_vec(), vec![self.clone()], backward_fn)
    }

    /// Selects slices along `dim` using 1-D `indices`.
    pub fn index_select(&self, dim: usize, indices: &[usize]) -> Self {
        assert!(
            dim < self.ndim(),
            "index_select dim {dim} out of bounds for rank {}",
            self.ndim()
        );
        let dim_size = self.shape()[dim];
        let outer: usize = self.shape()[..dim].iter().product();
        let inner: usize = self.shape()[dim + 1..].iter().product();
        let k = indices.len();

        for &idx in indices {
            assert!(
                idx < dim_size,
                "index_select index {idx} out of bounds for dim {dim} size {dim_size}"
            );
        }

        let mut out_shape = self.shape().to_vec();
        out_shape[dim] = k;
        let src = self.data_read();
        let mut out = vec![0.0f32; outer * k * inner];
        for o in 0..outer {
            for (j, &idx) in indices.iter().enumerate() {
                let src_off = (o * dim_size + idx) * inner;
                let dst_off = (o * k + j) * inner;
                out[dst_off..dst_off + inner].copy_from_slice(&src[src_off..src_off + inner]);
            }
        }
        drop(src);

        if !Self::should_record(&[self]) {
            return Self::new_leaf(out, out_shape, false);
        }
        let orig_shape = self.shape().to_vec();
        let idx_saved = indices.to_vec();
        let backward_fn: BackwardFn = Box::new(move |grad_out: &Tensor| {
            let g = grad_out.data_read();
            let mut gx = vec![0.0f32; outer * dim_size * inner];
            for o in 0..outer {
                for (j, &idx) in idx_saved.iter().enumerate() {
                    let dst_off = (o * dim_size + idx) * inner;
                    let src_off = (o * k + j) * inner;
                    for ii in 0..inner {
                        gx[dst_off + ii] += g[src_off + ii];
                    }
                }
            }
            vec![Some(Tensor::from_vec(gx, &orig_shape))]
        });
        Self::from_op(out, out_shape, vec![self.clone()], backward_fn)
    }

    /// Out-of-place differentiable `index_add` along `dim`: returns a copy of `self` with slices
    /// from `src` accumulated at positions `indices` along `dim`.
    ///
    /// Exact reverse-mode adjoint of [`Tensor::index_select`]: backward propagates `grad_out`
    /// unchanged to `self` and `grad_out.index_select(dim, indices)` to `src`.
    ///
    /// # Panics
    /// Panics if `dim >= self.ndim()`, shapes mismatch on any non-`dim` axis, `src.shape()[dim] !=
    /// indices.len()`, or any index is out of bounds for `self.shape()[dim]`.
    pub fn index_add(&self, dim: usize, indices: &[usize], src: &Tensor) -> Self {
        let nd = self.ndim();
        assert!(dim < nd, "index_add dim {dim} out of bounds for rank {nd}");
        assert_eq!(
            src.ndim(),
            nd,
            "index_add src rank {} != self rank {nd}",
            src.ndim()
        );
        let dim_size = self.shape()[dim];
        let k = indices.len();
        assert_eq!(
            src.shape()[dim],
            k,
            "index_add src.shape()[{dim}]={} != indices.len()={k}",
            src.shape()[dim]
        );
        for d in 0..nd {
            if d != dim {
                assert_eq!(
                    src.shape()[d],
                    self.shape()[d],
                    "index_add shape mismatch at axis {d}: self {:?} vs src {:?}",
                    self.shape(),
                    src.shape()
                );
            }
        }
        for &idx in indices {
            assert!(
                idx < dim_size,
                "index_add index {idx} out of bounds for dim {dim} size {dim_size}"
            );
        }

        let outer: usize = self.shape()[..dim].iter().product();
        let inner: usize = self.shape()[dim + 1..].iter().product();
        let out_shape = self.shape().to_vec();

        let mut out = self.to_vec();
        let s_data = src.data_read();
        for o in 0..outer {
            for (j, &idx) in indices.iter().enumerate() {
                let dst_off = (o * dim_size + idx) * inner;
                let src_off = (o * k + j) * inner;
                let dst_sl = &mut out[dst_off..dst_off + inner];
                let src_sl = &s_data[src_off..src_off + inner];
                for (dv, &sv) in dst_sl.iter_mut().zip(src_sl.iter()) {
                    *dv += sv;
                }
            }
        }
        drop(s_data);

        if !Self::should_record(&[self, src]) {
            return Self::new_leaf(out, out_shape, false);
        }
        let self_req = self.requires_grad();
        let src_req = src.requires_grad();
        let idx_saved = indices.to_vec();
        let backward_fn: BackwardFn = Box::new(move |grad_out: &Tensor| {
            let g_self = if self_req {
                Some(grad_out.clone_detached())
            } else {
                None
            };
            let g_src = if src_req {
                Some(grad_out.index_select(dim, &idx_saved))
            } else {
                None
            };
            vec![g_self, g_src]
        });
        Self::from_op(out, out_shape, vec![self.clone(), src.clone()], backward_fn)
    }

    /// Replaces elements with `val` wherever `mask` (broadcasted from `mask_shape`) is `true`.
    pub fn masked_fill(&self, mask: &[bool], mask_shape: &[usize], val: f32) -> Self {
        assert_eq!(
            mask.len(),
            numel(mask_shape),
            "masked_fill mask len {} != numel({mask_shape:?})",
            mask.len()
        );
        let out_shape = broadcast_shape(self.shape(), mask_shape);
        let out_n = numel(&out_shape);
        let src = self.data_read();
        let mut out = vec![0.0f32; out_n];
        let mut mask_expanded = vec![false; out_n];

        crate::shape::for_each_broadcast2(self.shape(), mask_shape, &out_shape, |io, is, im| {
            let m = mask[im];
            mask_expanded[io] = m;
            out[io] = if m { val } else { src[is] };
        });
        drop(src);

        if !Self::should_record(&[self]) {
            return Self::new_leaf(out, out_shape, false);
        }
        let orig_shape = self.shape().to_vec();
        let out_shape_saved = out_shape.clone();
        let backward_fn: BackwardFn = Box::new(move |grad_out: &Tensor| {
            let g = grad_out.data_read();
            let masked_g: Vec<f32> = g
                .iter()
                .zip(mask_expanded.iter())
                .map(|(&gv, &m)| if m { 0.0 } else { gv })
                .collect();
            let gx = unbroadcast_data(&masked_g, &out_shape_saved, &orig_shape);
            vec![Some(Tensor::from_vec(gx, &orig_shape))]
        });
        Self::from_op(out, out_shape, vec![self.clone()], backward_fn)
    }

    /// Elementwise conditional select: returns `self` where `mask` is `true`, `other` otherwise
    /// (with full NumPy broadcasting across `mask`, `self`, and `other`).
    pub fn where_cond(&self, mask: &[bool], mask_shape: &[usize], other: &Tensor) -> Self {
        assert_eq!(
            mask.len(),
            numel(mask_shape),
            "where_cond mask len {} != numel({mask_shape:?})",
            mask.len()
        );
        let ab_shape = broadcast_shape(self.shape(), other.shape());
        let out_shape = broadcast_shape(&ab_shape, mask_shape);
        let out_n = numel(&out_shape);

        let a_data = self.data_read();
        let b_data = other.data_read();
        let mut out = vec![0.0f32; out_n];
        let mut mask_expanded = vec![false; out_n];

        if out_n > 0 {
            let nd = out_shape.len();
            if nd == 0 {
                let m = mask[0];
                mask_expanded[0] = m;
                out[0] = if m { a_data[0] } else { b_data[0] };
            } else {
                let sa = broadcast_strides(self.shape(), &out_shape);
                let sb = broadcast_strides(other.shape(), &out_shape);
                let sm = broadcast_strides(mask_shape, &out_shape);
                let mut coords = vec![0usize; nd];
                let (mut ia, mut ib, mut im) = (0usize, 0usize, 0usize);
                for io in 0..out_n {
                    let m = mask[im];
                    mask_expanded[io] = m;
                    out[io] = if m { a_data[ia] } else { b_data[ib] };
                    for d in (0..nd).rev() {
                        coords[d] += 1;
                        ia += sa[d];
                        ib += sb[d];
                        im += sm[d];
                        if coords[d] < out_shape[d] {
                            break;
                        }
                        ia -= coords[d] * sa[d];
                        ib -= coords[d] * sb[d];
                        im -= coords[d] * sm[d];
                        coords[d] = 0;
                    }
                }
            }
        }
        drop(a_data);
        drop(b_data);

        if !Self::should_record(&[self, other]) {
            return Self::new_leaf(out, out_shape, false);
        }
        let a_req = self.requires_grad();
        let b_req = other.requires_grad();
        let a_shape = self.shape().to_vec();
        let b_shape = other.shape().to_vec();
        let out_shape_saved = out_shape.clone();
        let backward_fn: BackwardFn = Box::new(move |grad_out: &Tensor| {
            let g = grad_out.data_read();
            let ga = if a_req {
                let buf: Vec<f32> = g
                    .iter()
                    .zip(mask_expanded.iter())
                    .map(|(&gv, &m)| if m { gv } else { 0.0 })
                    .collect();
                Some(Tensor::from_vec(
                    unbroadcast_data(&buf, &out_shape_saved, &a_shape),
                    &a_shape,
                ))
            } else {
                None
            };
            let gb = if b_req {
                let buf: Vec<f32> = g
                    .iter()
                    .zip(mask_expanded.iter())
                    .map(|(&gv, &m)| if m { 0.0 } else { gv })
                    .collect();
                Some(Tensor::from_vec(
                    unbroadcast_data(&buf, &out_shape_saved, &b_shape),
                    &b_shape,
                ))
            } else {
                None
            };
            vec![ga, gb]
        });
        Self::from_op(
            out,
            out_shape,
            vec![self.clone(), other.clone()],
            backward_fn,
        )
    }

    /// Selects the `k` largest (or smallest if `!largest`) elements along dimension `dim`,
    /// returning `(values, flat_indices_along_dim)`.
    ///
    /// Ties break deterministically to the lower index. Gradients propagate through the selected
    /// values via `scatter_add`.
    pub fn topk(&self, dim: usize, k: usize, largest: bool) -> (Self, Vec<usize>) {
        assert!(
            dim < self.ndim(),
            "topk dim {dim} out of bounds for rank {}",
            self.ndim()
        );
        let dim_size = self.shape()[dim];
        assert!(
            k <= dim_size,
            "topk k={k} exceeds dim {dim} size {dim_size}"
        );

        let outer: usize = self.shape()[..dim].iter().product();
        let inner: usize = self.shape()[dim + 1..].iter().product();
        let mut out_shape = self.shape().to_vec();
        out_shape[dim] = k;

        let src = self.data_read();
        let mut out_vals = vec![0.0f32; outer * k * inner];
        let mut out_idx = vec![0usize; outer * k * inner];
        let mut buf: Vec<(f32, usize)> = Vec::with_capacity(dim_size);

        for o in 0..outer {
            for ii in 0..inner {
                buf.clear();
                for j in 0..dim_size {
                    let v = src[(o * dim_size + j) * inner + ii];
                    buf.push((v + 0.0f32, j));
                }
                buf.sort_by(|a, b| {
                    let ord = if largest {
                        b.0.total_cmp(&a.0)
                    } else {
                        a.0.total_cmp(&b.0)
                    };
                    if ord == Ordering::Equal {
                        a.1.cmp(&b.1)
                    } else {
                        ord
                    }
                });
                for (j, &(v, idx)) in buf.iter().enumerate().take(k) {
                    let pos = (o * k + j) * inner + ii;
                    out_vals[pos] = v;
                    out_idx[pos] = idx;
                }
            }
        }
        drop(src);

        if !Self::should_record(&[self]) {
            return (Self::new_leaf(out_vals, out_shape, false), out_idx);
        }
        let orig_shape = self.shape().to_vec();
        let idx_saved = out_idx.clone();
        let backward_fn: BackwardFn = Box::new(move |grad_out: &Tensor| {
            let g = grad_out.data_read();
            let mut gx = vec![0.0f32; outer * dim_size * inner];
            for o in 0..outer {
                for j in 0..k {
                    for ii in 0..inner {
                        let pos = (o * k + j) * inner + ii;
                        let idx = idx_saved[pos];
                        gx[(o * dim_size + idx) * inner + ii] += g[pos];
                    }
                }
            }
            vec![Some(Tensor::from_vec(gx, &orig_shape))]
        });
        let val_t = Self::from_op(out_vals, out_shape, vec![self.clone()], backward_fn);
        (val_t, out_idx)
    }
}
