
/// Mamba-2 SSD scan in chunked form, linear in the sequence length. Inserted by
/// `conmamba-convert` in place of the exported quadratic form, which builds a
/// `[batch, T, T, heads]` matrix (and its `C Bᵀ` product once per head) in every layer.
///
/// Per head, with `Δ = dt`, `a_t = Σ_{r≤t} Δ_r A` and `h_t = e^{Δ_t A} h_{t-1} + Δ_t x_t B_tᵀ`:
/// `y_t = h_t C_t + D x_t`. The sequence is cut into chunks of `Q` steps; blocks of the
/// (lower-triangular) mixing matrix inside a chunk are computed densely, and everything
/// earlier reaches a chunk through the state `h` at its start (the "SSD" algorithm of
/// Mamba-2, `ssd_minimal_discrete`).
///
/// Shapes: `x [b, T, H, P]`, `dt [b, T, H]` (already softplus-ed, ≥ 0), `a [H]` (< 0),
/// `b_in`/`c_in [b, T, 1, N]` (one group shared by all heads), `d [H, 1]`;
/// returns `[b, T, H, P]`.
pub(crate) fn ssd_chunked(
    x: Tensor<4>,
    dt: Tensor<3>,
    a: Tensor<1>,
    b_in: Tensor<4>,
    c_in: Tensor<4>,
    d: Tensor<2>,
) -> Tensor<4> {
    const Q: usize = 64;
    let [bs, t, h, p] = x.dims();
    let n = b_in.dims()[3];
    let device = x.device();
    let nc = t.div_ceil(Q);
    let pad = nc * Q - t;
    let zero = || burn::tensor::ops::PadMode::Constant(0f32);

    let skip = x.clone().mul(d.unsqueeze_dims::<4>(&[0, 1]));
    // Padded steps have Δ = 0: they add nothing and do not decay the state.
    let x = x.pad([(0, 0), (0, pad), (0, 0), (0, 0)], zero());
    let dt = dt.pad([(0, 0), (0, pad), (0, 0)], zero());
    let b_in = b_in.pad([(0, 0), (0, pad), (0, 0), (0, 0)], zero());
    let c_in = c_in.pad([(0, 0), (0, pad), (0, 0), (0, 0)], zero());

    // Cumulative log-decay inside each chunk: acs [bs, H, nc, Q].
    let acs = dt
        .clone()
        .mul(a.unsqueeze_dims::<3>(&[0, 1]))
        .reshape([bs, nc, Q, h])
        .permute([0, 3, 1, 2])
        .cumsum(3);
    // Δ x per chunk and head: [bs, nc, H, Q, P].
    let xdt = x
        .mul(dt.unsqueeze_dim::<4>(3))
        .reshape([bs, nc, Q, h, p])
        .permute([0, 1, 3, 2, 4]);
    let b_c = b_in.reshape([bs, nc, 1, Q, n]);
    let c_c = c_in.reshape([bs, nc, 1, Q, n]);

    // 1. Inside each chunk: y = (L ∘ C Bᵀ) (Δ x), L_ij = e^{a_i - a_j} for j ≤ i.
    let cb = c_c.clone().matmul(b_c.clone().swap_dims(3, 4)); // [bs, nc, 1, Q, Q]
    let causal = Tensor::<2, Bool>::tril_mask([Q, Q], 0, &device).unsqueeze_dims::<5>(&[0, 1, 2]);
    let l = acs
        .clone()
        .unsqueeze_dim::<5>(4)
        .sub(acs.clone().unsqueeze_dim::<5>(3))
        .mask_fill(causal, f32::NEG_INFINITY)
        .exp()
        .permute([0, 2, 1, 3, 4]); // [bs, nc, H, Q, Q]
    let y_diag = l.mul(cb).matmul(xdt.clone()); // [bs, nc, H, Q, P]

    // 2. Each chunk's contribution to the state at its end:
    //    s_c = Σ_t e^{a_Q - a_t} Δ_t x_t B_tᵀ, [bs, nc, H, P, N].
    let last = acs.clone().slice([0..bs, 0..h, 0..nc, Q - 1..Q]); // [bs, H, nc, 1]
    let to_end = last
        .clone()
        .sub(acs.clone())
        .exp()
        .permute([0, 2, 1, 3])
        .unsqueeze_dim::<5>(4); // [bs, nc, H, Q, 1]
    let states = xdt.mul(to_end).swap_dims(3, 4).matmul(b_c);

    // 3. State at the start of chunk c: Σ_{c' < c} e^{g_{c-1} - g_{c'}} s_{c'}, with g the
    //    cumulative chunk decay.
    let last = last.squeeze_dim::<3>(3); // [bs, H, nc]
    let g = last.clone().cumsum(2);
    let before = Tensor::<2, Bool>::tril_mask([nc, nc], -1, &device).unsqueeze_dims::<4>(&[0, 1]);
    let w = g
        .clone()
        .sub(last)
        .unsqueeze_dim::<4>(3)
        .sub(g.unsqueeze_dim::<4>(2))
        .mask_fill(before, f32::NEG_INFINITY)
        .exp(); // [bs, H, nc, nc]
    let start = w
        .matmul(states.permute([0, 2, 1, 3, 4]).reshape([bs, h, nc, p * n]))
        .reshape([bs, h, nc, p, n])
        .permute([0, 2, 1, 3, 4]); // [bs, nc, H, P, N]

    // 4. What the start state gives inside the chunk: e^{a_t} C_t h.
    let y_off = c_c
        .matmul(start.swap_dims(3, 4))
        .mul(acs.exp().permute([0, 2, 1, 3]).unsqueeze_dim::<5>(4)); // [bs, nc, H, Q, P]

    y_diag
        .add(y_off)
        .permute([0, 1, 3, 2, 4])
        .reshape([bs, nc * Q, h, p])
        .slice([0..bs, 0..t, 0..h, 0..p])
        .add(skip)
}
