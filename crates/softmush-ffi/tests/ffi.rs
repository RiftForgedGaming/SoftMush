//! C ABI verification suite for `softmush-ffi`:
//! 1. Full `rust-softmax` ABI & safety compatibility tests.
//! 2. `softmush_log_softmax_f32` / `f64` bit-exactness & safety checks.
//! 3. Opaque `SoftMushTensor` autograd forward + backward over C ABI.

use std::ptr::{null, null_mut};

use softmush_ffi::*;

// ---------------------------------------------------------------------------
// 1. Ported rust-softmax ABI tests
// ---------------------------------------------------------------------------

#[test]
fn same_bits_as_the_rust_functions() {
    let x = [1.0f32, -2.0, 0.5, 30.0];
    let (mut a, mut b, mut c) = ([0.0f32; 4], [0.0f32; 4], x);
    softmush_softmax::softmax_f32(&x, &mut a);
    unsafe {
        assert_eq!(
            rust_softmax_f32(x.as_ptr(), b.as_mut_ptr(), 4),
            RUST_SOFTMAX_OK
        );
        assert_eq!(
            rust_softmax_in_place_f32(c.as_mut_ptr(), 4),
            RUST_SOFTMAX_OK
        );
    }
    assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits));
    assert_eq!(a.map(f32::to_bits), c.map(f32::to_bits));

    let x = x.map(f64::from);
    let (mut a, mut b, mut c) = ([0.0f64; 4], [0.0f64; 4], x);
    softmush_softmax::softmax_f64(&x, &mut a);
    unsafe {
        assert_eq!(
            rust_softmax_f64(x.as_ptr(), b.as_mut_ptr(), 4),
            RUST_SOFTMAX_OK
        );
        assert_eq!(
            rust_softmax_in_place_f64(c.as_mut_ptr(), 4),
            RUST_SOFTMAX_OK
        );
    }
    assert_eq!(a.map(f64::to_bits), b.map(f64::to_bits));
    assert_eq!(a.map(f64::to_bits), c.map(f64::to_bits));
}

#[test]
fn bad_arguments_are_refused_and_write_nothing() {
    let mut v = [1.0f32, 2.0, 3.0, 4.0];
    let p = v.as_mut_ptr();
    let mut o = [7.0f32; 4];
    unsafe {
        assert_eq!(
            rust_softmax_f32(null(), o.as_mut_ptr(), 4),
            RUST_SOFTMAX_NULL_POINTER
        );
        assert_eq!(
            rust_softmax_f32(p, null_mut(), 4),
            RUST_SOFTMAX_NULL_POINTER
        );
        assert_eq!(
            rust_softmax_in_place_f64(null_mut(), 1),
            RUST_SOFTMAX_NULL_POINTER
        );
        assert_eq!(
            rust_softmax_in_place_f32(p.cast::<u8>().add(1).cast(), 2),
            RUST_SOFTMAX_MISALIGNED
        );
        let odd = o.as_mut_ptr().cast::<u8>().add(1).cast();
        assert_eq!(rust_softmax_f32(p, odd, 2), RUST_SOFTMAX_MISALIGNED);
        for len in [usize::MAX, usize::MAX / 4, isize::MAX as usize / 4 + 1] {
            assert_eq!(
                rust_softmax_f32(p, o.as_mut_ptr(), len),
                RUST_SOFTMAX_BAD_LENGTH
            );
        }
        assert_eq!(rust_softmax_f32(p, p, 4), RUST_SOFTMAX_OVERLAP);
        assert_eq!(rust_softmax_f32(p, p.add(1), 3), RUST_SOFTMAX_OVERLAP);
        assert_eq!(rust_softmax_f32(p.add(1), p, 3), RUST_SOFTMAX_OVERLAP);
    }
    assert_eq!(v, [1.0, 2.0, 3.0, 4.0]);
    assert_eq!(o, [7.0; 4]);
}

#[test]
fn neighbours_are_not_an_overlap() {
    let mut v = [1.0f32, 1.0, 9.0, 9.0];
    let p = v.as_mut_ptr();
    assert_eq!(unsafe { rust_softmax_f32(p, p.add(2), 2) }, RUST_SOFTMAX_OK);
    assert_eq!(v, [1.0, 1.0, 0.5, 0.5]);
}

#[test]
fn zero_length_ignores_the_pointers() {
    unsafe {
        assert_eq!(rust_softmax_f64(null(), null_mut(), 0), RUST_SOFTMAX_OK);
        assert_eq!(rust_softmax_in_place_f32(null_mut(), 0), RUST_SOFTMAX_OK);
        let mut v = [3.0f32];
        let p = v.as_mut_ptr();
        assert_eq!(rust_softmax_f32(p, p, 0), RUST_SOFTMAX_OK);
        assert_eq!(v, [3.0]);
    }
}

#[test]
fn version_matches_the_package() {
    let v_rs = unsafe { std::ffi::CStr::from_ptr(rust_softmax_version()) };
    let v_sm = unsafe { std::ffi::CStr::from_ptr(softmush_version()) };
    assert_eq!(v_rs.to_str().unwrap(), env!("CARGO_PKG_VERSION"));
    assert_eq!(v_sm.to_str().unwrap(), env!("CARGO_PKG_VERSION"));
}

// ---------------------------------------------------------------------------
// 2. softmush_log_softmax_f32 / f64
// ---------------------------------------------------------------------------

#[test]
fn log_softmax_f32_and_f64_bit_exact_and_safe() {
    let x32 = [1.0f32, -2.0, 0.5, 30.0, f32::NEG_INFINITY];
    let mut ref32 = [0.0f32; 5];
    let mut ffi32 = [0.0f32; 5];
    softmush_softmax::log_softmax_f32(&x32, &mut ref32);
    unsafe {
        assert_eq!(
            softmush_log_softmax_f32(x32.as_ptr(), ffi32.as_mut_ptr(), x32.len()),
            SOFTMUSH_OK
        );
    }
    assert_eq!(ref32.map(f32::to_bits), ffi32.map(f32::to_bits));

    let x64 = x32.map(f64::from);
    let mut ref64 = [0.0f64; 5];
    let mut ffi64 = [0.0f64; 5];
    softmush_softmax::log_softmax_f64(&x64, &mut ref64);
    unsafe {
        assert_eq!(
            softmush_log_softmax_f64(x64.as_ptr(), ffi64.as_mut_ptr(), x64.len()),
            SOFTMUSH_OK
        );
    }
    assert_eq!(ref64.map(f64::to_bits), ffi64.map(f64::to_bits));

    // Error safety: zero writes on null, misaligned, bad length, overlap
    let mut v = [1.0f32, 2.0, 3.0, 4.0];
    let p = v.as_mut_ptr();
    let mut o = [9.0f32; 4];
    unsafe {
        assert_eq!(
            softmush_log_softmax_f32(null(), o.as_mut_ptr(), 4),
            SOFTMUSH_NULL_POINTER
        );
        assert_eq!(
            softmush_log_softmax_f32(p, null_mut(), 4),
            SOFTMUSH_NULL_POINTER
        );
        let odd = o.as_mut_ptr().cast::<u8>().add(1).cast();
        assert_eq!(softmush_log_softmax_f32(p, odd, 2), SOFTMUSH_MISALIGNED);
        assert_eq!(
            softmush_log_softmax_f32(p, o.as_mut_ptr(), usize::MAX),
            SOFTMUSH_BAD_LENGTH
        );
        assert_eq!(softmush_log_softmax_f32(p, p, 4), SOFTMUSH_OVERLAP);
        assert_eq!(softmush_log_softmax_f32(p, p.add(1), 3), SOFTMUSH_OVERLAP);
        assert_eq!(softmush_log_softmax_f64(null(), null_mut(), 0), SOFTMUSH_OK);
    }
    assert_eq!(v, [1.0, 2.0, 3.0, 4.0]);
    assert_eq!(o, [9.0; 4]);
}

// ---------------------------------------------------------------------------
// 3. Opaque SoftMushTensor autograd over C ABI
// ---------------------------------------------------------------------------

#[test]
fn tensor_autograd_over_c_abi() {
    // Compute: y = sum(relu(softmax(x @ w + b, dim=1)) * target_scale)
    // and verify analytical gradients over C ABI match pure-Rust softmush-core!
    let x_data = [1.0f32, -0.5, 0.25, 2.0, -1.5, 0.75]; // [2, 3]
    let w_data = [0.4f32, -0.2, 0.1, 0.8, -0.5, 0.3]; // [3, 2]
    let b_data = [0.1f32, -0.2]; // [1, 2]
    let s_data = [2.0f32, -1.0, 0.5, 3.0]; // [2, 2]

    let x_shape = [2usize, 3];
    let w_shape = [3usize, 2];
    let b_shape = [1usize, 2];
    let s_shape = [2usize, 2];

    unsafe {
        let x = softmush_tensor_from_f32(x_data.as_ptr(), x_shape.as_ptr(), 2, true);
        let w = softmush_tensor_from_f32(w_data.as_ptr(), w_shape.as_ptr(), 2, true);
        let b = softmush_tensor_from_f32(b_data.as_ptr(), b_shape.as_ptr(), 2, false);
        let s = softmush_tensor_from_f32(s_data.as_ptr(), s_shape.as_ptr(), 2, false);
        assert!(!x.is_null() && !w.is_null() && !b.is_null() && !s.is_null());

        assert_eq!(softmush_tensor_numel(x), 6);
        assert_eq!(softmush_tensor_set_requires_grad(b, true), SOFTMUSH_OK);

        // Before backward, copy_grad returns SOFTMUSH_NO_GRAD and writes nothing
        let mut sentinel = [123.0f32; 6];
        assert_eq!(
            softmush_tensor_copy_grad(x, sentinel.as_mut_ptr(), 6),
            SOFTMUSH_NO_GRAD
        );
        assert_eq!(sentinel, [123.0; 6]);

        let xw = softmush_tensor_matmul(x, w);
        let z = softmush_tensor_add(xw, b);
        let p = softmush_tensor_softmax(z, 1);
        let r = softmush_tensor_relu(p);
        let m = softmush_tensor_mul(r, s);
        let loss = softmush_tensor_sum(m);
        assert!(!loss.is_null());
        assert_eq!(softmush_tensor_numel(loss), 1);

        // Non-scalar backward refused cleanly
        assert_eq!(softmush_tensor_backward(m), SOFTMUSH_INVALID_ARG);
        // Scalar backward succeeds
        assert_eq!(softmush_tensor_backward(loss), SOFTMUSH_OK);

        let mut loss_val = [0.0f32; 1];
        let mut gx_ffi = [0.0f32; 6];
        let mut gw_ffi = [0.0f32; 6];
        let mut gb_ffi = [0.0f32; 2];
        assert_eq!(
            softmush_tensor_copy_data(loss, loss_val.as_mut_ptr(), 1),
            SOFTMUSH_OK
        );
        assert_eq!(
            softmush_tensor_copy_grad(x, gx_ffi.as_mut_ptr(), 6),
            SOFTMUSH_OK
        );
        assert_eq!(
            softmush_tensor_copy_grad(w, gw_ffi.as_mut_ptr(), 6),
            SOFTMUSH_OK
        );
        assert_eq!(
            softmush_tensor_copy_grad(b, gb_ffi.as_mut_ptr(), 2),
            SOFTMUSH_OK
        );

        // Reference pure-Rust autograd calculation
        let rx = softmush_core::Tensor::from_slice(&x_data, &x_shape).with_requires_grad(true);
        let rw = softmush_core::Tensor::from_slice(&w_data, &w_shape).with_requires_grad(true);
        let rb = softmush_core::Tensor::from_slice(&b_data, &b_shape).with_requires_grad(true);
        let rs = softmush_core::Tensor::from_slice(&s_data, &s_shape);
        let rloss = rx.matmul(&rw).add(&rb).softmax(1).relu().mul(&rs).sum();
        rloss.backward();

        assert_eq!(loss_val[0].to_bits(), rloss.item().to_bits());
        assert_eq!(
            gx_ffi.map(f32::to_bits),
            rx.grad()
                .unwrap()
                .to_vec()
                .into_iter()
                .map(f32::to_bits)
                .collect::<Vec<_>>()
                .as_slice()
        );
        assert_eq!(
            gw_ffi.map(f32::to_bits),
            rw.grad()
                .unwrap()
                .to_vec()
                .into_iter()
                .map(f32::to_bits)
                .collect::<Vec<_>>()
                .as_slice()
        );
        assert_eq!(
            gb_ffi.map(f32::to_bits),
            rb.grad()
                .unwrap()
                .to_vec()
                .into_iter()
                .map(f32::to_bits)
                .collect::<Vec<_>>()
                .as_slice()
        );

        // zero_grad clears gradient
        assert_eq!(softmush_tensor_zero_grad(x), SOFTMUSH_OK);
        assert_eq!(
            softmush_tensor_copy_grad(x, gx_ffi.as_mut_ptr(), 6),
            SOFTMUSH_NO_GRAD
        );

        // Bad length / null safety checks
        assert_eq!(
            softmush_tensor_copy_data(x, gx_ffi.as_mut_ptr(), 3),
            SOFTMUSH_BAD_LENGTH
        );
        assert_eq!(softmush_tensor_numel(null()), 0);
        assert!(softmush_tensor_softmax(x, 99).is_null());
        assert!(softmush_tensor_matmul(x, x).is_null()); // [2,3] @ [2,3] invalid -> NULL, no panic!

        for h in [loss, m, r, p, z, xw, s, b, w, x] {
            softmush_tensor_free(h);
        }
        softmush_tensor_free(null_mut());
    }
}
