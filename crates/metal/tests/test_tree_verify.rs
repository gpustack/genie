//! On-device GPU parity and validation tests for equal-width best-first tree
//! verification kernels (`nn_gdn.metal`, `nn_core.metal`, `nn_attn_paged.metal`).
//!
//! Reference: sequential single-path execution (`conv1d_silu` + `normalize_qk` +
//! `gdn_step` for GDN; `rope_q` + `rope_k_paged` + `cache_write_v_paged` +
//! `attention_paged` for full attention) along each node's root-to-node path.
//! Tolerances: `< 1e-5` for FP32 GDN tree kernels, `< 1e-4` for paged tree
//! attention + RoPE + KV compaction.

use metal::attribution::KernelFamily;
use metal::kv_pool::{
    encode_attention_paged, encode_cache_write_v_paged, encode_rope_k_paged, multirow_attn_plan,
    KvFormat, KvPagePool, KvPoolLayout, PAGED_KV_KERNELS,
};
use metal::metallib::{GDN_TREE_KERNEL_FUNCTIONS, TREE_ATTN_KERNEL_FUNCTIONS};
use metal::nn::{
    encode_attention_multirow_paged_tree, encode_attention_paged_tree,
    encode_conv1d_silu_tree_deferred, encode_gdn_compact_tree_pending, encode_gdn_gather_rows_f32,
    encode_gdn_step, encode_gdn_step_tree_deferred, encode_kv_compact_tree_paged,
    encode_rope_k_paged_tree, encode_rope_q_tree, AttentionShape, Buffer, Device, GdnStepShape,
    GdnTreeDeferredShape, GDN_STEP_KERNEL, GDN_TREE_KERNELS, PAGED_TREE_ATTN_KERNELS,
};

struct TestTree {
    parent: Vec<i32>,
    depths: Vec<u32>,
}

impl TestTree {
    /// Branching 8-node tree:
    ///   0
    ///   ├── 1 -> 2 -> 3 -> 4  (main spine)
    ///   │        └── 6        (mid-depth side branch)
    ///   └── 5 -> 7            (root side branch)
    fn branching_8() -> Self {
        Self {
            parent: vec![-1, 0, 1, 2, 3, 0, 2, 5],
            depths: vec![0, 1, 2, 3, 4, 1, 3, 2],
        }
    }

    /// Branching 16-node tree exercising full `GDN_TREE_MAX_WIDTH = 16` / `TREE_ATTN_MAX_WIDTH = 16`.
    fn branching_16() -> Self {
        Self {
            parent: vec![-1, 0, 1, 2, 3, 4, 5, 6, 0, 8, 9, 1, 11, 2, 13, 3],
            depths: vec![0, 1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 2, 3, 3, 4, 4],
        }
    }

    fn width(&self) -> usize {
        self.parent.len()
    }

    fn path_to(&self, row: usize) -> Vec<usize> {
        let mut path = Vec::new();
        let mut cur = row;
        loop {
            path.push(cur);
            let p = self.parent[cur];
            if p < 0 {
                break;
            }
            cur = p as usize;
        }
        path.reverse();
        path
    }

    fn ancestor_masks(&self) -> Vec<u32> {
        let w = self.width();
        let mut masks = vec![0u32; w];
        for r in 0..w {
            let bit = 1u32 << r;
            let p = self.parent[r];
            masks[r] = if p < 0 { bit } else { masks[p as usize] | bit };
        }
        masks
    }

    fn conv_indices(&self, kernel_size: usize) -> Vec<i32> {
        let w = self.width();
        let state_rows = kernel_size - 1;
        let mut out = Vec::with_capacity(w * kernel_size);
        for r in 0..w {
            let mut seq: Vec<i32> = (0..state_rows as i32).collect();
            for node in self.path_to(r) {
                seq.push((state_rows + node) as i32);
            }
            out.extend_from_slice(&seq[seq.len() - kernel_size..]);
        }
        out
    }
}

fn lcg_f32(count: usize, seed: u64) -> Vec<f32> {
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..count)
        .map(|_| {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let bits = (state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as u32;
            (bits as f32 / 16_777_216.0) * 1.5 - 0.75
        })
        .collect()
}

fn positive_gates(count: usize, seed: u64) -> (Vec<f32>, Vec<f32>) {
    let rg = lcg_f32(count, seed);
    let rb = lcg_f32(count, seed ^ 0xA5A5_5A5A);
    let g = rg.into_iter().map(|x| (-x.abs() - 0.05).exp()).collect();
    let beta = rb.into_iter().map(|x| 1.0 / (1.0 + (-x).exp())).collect();
    (g, beta)
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn u32_bytes(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn i32_bytes(values: &[i32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn bf16_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

fn max_abs_diff(lhs: &[f32], rhs: &[f32]) -> f32 {
    assert_eq!(lhs.len(), rhs.len());
    let mut best = 0.0f32;
    for (&a, &b) in lhs.iter().zip(rhs) {
        assert!(
            a.is_finite() && b.is_finite(),
            "non-finite compare: {a} vs {b}"
        );
        best = best.max((a - b).abs());
    }
    best
}

fn shuffled_page_table(num_pages: usize, seed: u64) -> Vec<u32> {
    let mut slots: Vec<u32> = (0..num_pages as u32).collect();
    let mut state = seed;
    for i in (1..slots.len()).rev() {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let j = (state.wrapping_mul(0x2545_F491_4F6C_DD1D) as usize) % (i + 1);
        slots.swap(i, j);
    }
    slots
}

struct GdnGeom {
    k_heads: usize,
    k_dim: usize,
    v_heads: usize,
    v_dim: usize,
}

impl GdnGeom {
    fn key_total(&self) -> usize {
        self.k_heads * self.k_dim
    }
    fn val_total(&self) -> usize {
        self.v_heads * self.v_dim
    }
    fn conv_dim(&self) -> usize {
        2 * self.key_total() + self.val_total()
    }
}

fn run_serial_gdn_sequence(
    device: &Device,
    geom: &GdnGeom,
    conv_weight: &Buffer,
    seq_qkv: &[f32],
    seq_g: &[f32],
    seq_beta: &[f32],
    steps: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let conv_dim = geom.conv_dim();
    let val_total = geom.val_total();
    let conv_state = device.buffer(3 * conv_dim * 4).unwrap();
    let rec_state = device
        .buffer(geom.v_heads * geom.v_dim * geom.k_dim * 4)
        .unwrap();
    let qkv_buf = device.buffer(conv_dim * 4).unwrap();
    let conv_out_buf = device.buffer(conv_dim * 4).unwrap();
    let g_buf = device.buffer(geom.v_heads * 4).unwrap();
    let beta_buf = device.buffer(geom.v_heads * 4).unwrap();
    let out_buf = device.buffer(val_total * 4).unwrap();

    let mut outputs = Vec::with_capacity(steps * val_total);
    for t in 0..steps {
        let mut q = qkv_buf.clone();
        q.write_f32(&seq_qkv[t * conv_dim..(t + 1) * conv_dim])
            .unwrap();
        let mut g = g_buf.clone();
        g.write_f32(&seq_g[t * geom.v_heads..(t + 1) * geom.v_heads])
            .unwrap();
        let mut b = beta_buf.clone();
        b.write_f32(&seq_beta[t * geom.v_heads..(t + 1) * geom.v_heads])
            .unwrap();

        let enc = device.encode().unwrap();
        enc.bind(0, &qkv_buf);
        enc.bind(1, conv_weight);
        enc.bind(2, &conv_out_buf);
        enc.bind(3, &conv_state);
        enc.set_u32x2(4, [1, conv_dim as u32]);
        enc.dispatch("conv1d_silu", conv_dim, 1, 1).unwrap();

        enc.bind(0, &conv_out_buf);
        enc.bind_at(1, &conv_out_buf, geom.key_total() * 4);
        enc.set_u32x4(
            2,
            [1, geom.k_heads as u32, geom.k_dim as u32, conv_dim as u32],
        );
        enc.set_f32x2(3, [(geom.k_dim as f32).powf(-0.5), 1e-6]);
        enc.dispatch("normalize_qk", 1, 2 * geom.k_heads, 1)
            .unwrap();

        let shape = GdnStepShape::new(
            1,
            geom.v_heads,
            geom.v_dim,
            geom.k_dim,
            geom.k_heads,
            geom.key_total(),
        )
        .unwrap();
        encode_gdn_step(
            &enc,
            shape,
            &conv_out_buf,
            &g_buf,
            &beta_buf,
            &rec_state,
            &out_buf,
        )
        .unwrap();
        enc.finish().unwrap();

        outputs.extend_from_slice(&out_buf.read_f32().unwrap());
    }

    (
        outputs,
        conv_state.read_f32().unwrap(),
        rec_state.read_f32().unwrap(),
    )
}

#[test]
fn metallib_and_attribution_register_all_tree_kernels() {
    assert_eq!(GDN_TREE_KERNEL_FUNCTIONS, GDN_TREE_KERNELS);
    assert_eq!(TREE_ATTN_KERNEL_FUNCTIONS, PAGED_TREE_ATTN_KERNELS);

    for &name in GDN_TREE_KERNEL_FUNCTIONS {
        assert_eq!(
            KernelFamily::classify(name),
            KernelFamily::GatedDelta,
            "tree GDN kernel {name} must classify under GatedDelta"
        );
    }
    for &name in TREE_ATTN_KERNEL_FUNCTIONS {
        assert_eq!(
            KernelFamily::classify(name),
            KernelFamily::Attention,
            "tree attention kernel {name} must classify under Attention"
        );
    }

    let mut all = Vec::new();
    all.extend_from_slice(GDN_TREE_KERNEL_FUNCTIONS);
    all.extend_from_slice(TREE_ATTN_KERNEL_FUNCTIONS);
    let _device = Device::open(&all).expect("all tree kernels compile and load from metallib");
}

#[test]
fn gdn_tree_kernels_match_serial_per_path_and_compaction_on_branching_trees() {
    let mut kernels = vec!["conv1d_silu", "normalize_qk", GDN_STEP_KERNEL];
    kernels.extend_from_slice(GDN_TREE_KERNELS);
    let device = Device::open(&kernels).expect("open device");

    // Exercise both the NR=2 multirow schedule (k_dim == 128, v_dim % 2 == 0)
    // and the generic 1-simdgroup fallback (k_dim == 64).
    let geoms = [
        GdnGeom {
            k_heads: 4,
            k_dim: 128,
            v_heads: 8,
            v_dim: 64,
        },
        GdnGeom {
            k_heads: 2,
            k_dim: 64,
            v_heads: 4,
            v_dim: 32,
        },
    ];

    for tree in [TestTree::branching_8(), TestTree::branching_16()] {
        let w = tree.width();
        let conv_idx = tree.conv_indices(4);

        for (gi, geom) in geoms.iter().enumerate() {
            let conv_dim = geom.conv_dim();
            let val_total = geom.val_total();
            let conv_w = device
                .buffer_from_bytes(&bf16_bytes(&lcg_f32(conv_dim * 4, 10 + gi as u64)))
                .unwrap();

            let pending_len = 3usize;
            let pending_qkv = lcg_f32(pending_len * conv_dim, 100 + gi as u64);
            let (pending_g, pending_beta) =
                positive_gates(pending_len * geom.v_heads, 200 + gi as u64);

            let tree_qkv = lcg_f32(w * conv_dim, 300 + gi as u64);
            let (tree_g, tree_beta) = positive_gates(w * geom.v_heads, 400 + gi as u64);

            // Prepare pending_conv_out by running sequential over pending_len first to obtain
            // exact normalized pending_conv inputs for gdn_step_tree_deferred.
            let dummy_conv_state = device.buffer(3 * conv_dim * 4).unwrap();
            let pend_qkv_buf = device.buffer_from_bytes(&f32_bytes(&pending_qkv)).unwrap();
            let pend_conv_buf = device.buffer(pending_len * conv_dim * 4).unwrap();
            let pend_g_buf = device.buffer_from_bytes(&f32_bytes(&pending_g)).unwrap();
            let pend_beta_buf = device.buffer_from_bytes(&f32_bytes(&pending_beta)).unwrap();
            {
                let enc = device.encode().unwrap();
                enc.bind(0, &pend_qkv_buf);
                enc.bind(1, &conv_w);
                enc.bind(2, &pend_conv_buf);
                enc.bind(3, &dummy_conv_state);
                enc.set_u32x2(4, [pending_len as u32, conv_dim as u32]);
                enc.dispatch("conv1d_silu", conv_dim, 1, 1).unwrap();

                enc.bind(0, &pend_conv_buf);
                enc.bind_at(1, &pend_conv_buf, geom.key_total() * 4);
                enc.set_u32x4(
                    2,
                    [
                        pending_len as u32,
                        geom.k_heads as u32,
                        geom.k_dim as u32,
                        conv_dim as u32,
                    ],
                );
                enc.set_f32x2(3, [(geom.k_dim as f32).powf(-0.5), 1e-6]);
                enc.dispatch("normalize_qk", pending_len, 2 * geom.k_heads, 1)
                    .unwrap();
                enc.finish().unwrap();
            }

            // Run tree deferred pass from zero base state, folding `pending_len` rows first.
            let conv_state = device.buffer(3 * conv_dim * 4).unwrap();
            let rec_state = device
                .buffer(geom.v_heads * geom.v_dim * geom.k_dim * 4)
                .unwrap();
            let tree_qkv_buf = device.buffer_from_bytes(&f32_bytes(&tree_qkv)).unwrap();
            let tree_conv_buf = device.buffer(w * conv_dim * 4).unwrap();
            let tree_g_buf = device.buffer_from_bytes(&f32_bytes(&tree_g)).unwrap();
            let tree_beta_buf = device.buffer_from_bytes(&f32_bytes(&tree_beta)).unwrap();
            let tree_out_buf = device.buffer(w * val_total * 4).unwrap();
            let conv_idx_buf = device.buffer_from_bytes(&i32_bytes(&conv_idx)).unwrap();
            let parent_buf = device.buffer_from_bytes(&i32_bytes(&tree.parent)).unwrap();

            {
                let enc = device.encode().unwrap();
                encode_conv1d_silu_tree_deferred(
                    &enc,
                    pending_len,
                    w,
                    conv_dim,
                    &pend_qkv_buf,
                    &tree_qkv_buf,
                    &conv_w,
                    &conv_idx_buf,
                    &tree_conv_buf,
                    &conv_state,
                )
                .unwrap();

                enc.bind(0, &tree_conv_buf);
                enc.bind_at(1, &tree_conv_buf, geom.key_total() * 4);
                enc.set_u32x4(
                    2,
                    [
                        w as u32,
                        geom.k_heads as u32,
                        geom.k_dim as u32,
                        conv_dim as u32,
                    ],
                );
                enc.set_f32x2(3, [(geom.k_dim as f32).powf(-0.5), 1e-6]);
                enc.dispatch("normalize_qk", w, 2 * geom.k_heads, 1)
                    .unwrap();

                let shape = GdnTreeDeferredShape::new(
                    pending_len,
                    w,
                    geom.v_heads,
                    geom.v_dim,
                    geom.k_dim,
                    geom.k_heads,
                    geom.key_total(),
                )
                .unwrap();
                assert_eq!(shape.multirow_serves(), geom.k_dim == 128);
                encode_gdn_step_tree_deferred(
                    &enc,
                    shape,
                    &pend_conv_buf,
                    &pend_g_buf,
                    &pend_beta_buf,
                    &tree_conv_buf,
                    &tree_g_buf,
                    &tree_beta_buf,
                    &parent_buf,
                    &rec_state,
                    &tree_out_buf,
                )
                .unwrap();
                enc.finish().unwrap();
            }

            let got_tree_out = tree_out_buf.read_f32().unwrap();

            // Check every node r in 0..8 against serial single-token execution along
            // `pending_rows || path_to(r)`!
            for r in 0..w {
                let path = tree.path_to(r);
                let total_steps = pending_len + path.len();
                let mut seq_qkv = pending_qkv.clone();
                let mut seq_g = pending_g.clone();
                let mut seq_beta = pending_beta.clone();
                for &node in &path {
                    seq_qkv.extend_from_slice(&tree_qkv[node * conv_dim..(node + 1) * conv_dim]);
                    seq_g
                        .extend_from_slice(&tree_g[node * geom.v_heads..(node + 1) * geom.v_heads]);
                    seq_beta.extend_from_slice(
                        &tree_beta[node * geom.v_heads..(node + 1) * geom.v_heads],
                    );
                }
                let (serial_out, _, _) = run_serial_gdn_sequence(
                    &device,
                    geom,
                    &conv_w,
                    &seq_qkv,
                    &seq_g,
                    &seq_beta,
                    total_steps,
                );
                let want_row = &serial_out[(total_steps - 1) * val_total..total_steps * val_total];
                let got_row = &got_tree_out[r * val_total..(r + 1) * val_total];
                let err = max_abs_diff(want_row, got_row);
                assert!(
                err < 1e-5,
                "geom {gi} node {r} (path {path:?}): tree GDN output max_abs_diff {err} >= 1e-5"
            );
            }

            // Now test side-branch compaction (`accepted_rows = [0, 1, 2, 6]`) in-place
            // (`src == dst`) + `gdn_gather_rows_f32` + commit-only flush (`tokens = 0`)!
            let accepted_rows: [i32; 4] = if w == 8 { [0, 1, 2, 6] } else { [0, 1, 11, 12] };
            let row_idx_buf = device
                .buffer_from_bytes(&i32_bytes(&accepted_rows))
                .unwrap();
            let capture_hidden = 192usize;
            let capture_src = lcg_f32(w * capture_hidden, 999 + gi as u64);
            let capture_buf = device.buffer_from_bytes(&f32_bytes(&capture_src)).unwrap();

            {
                let enc = device.encode().unwrap();
                encode_gdn_compact_tree_pending(
                    &enc,
                    &tree_qkv_buf,
                    &tree_qkv_buf,
                    &tree_conv_buf,
                    &tree_conv_buf,
                    &tree_g_buf,
                    &tree_g_buf,
                    &tree_beta_buf,
                    &tree_beta_buf,
                    &row_idx_buf,
                    accepted_rows.len(),
                    conv_dim,
                    geom.v_heads,
                )
                .unwrap();
                encode_gdn_gather_rows_f32(
                    &enc,
                    &capture_buf,
                    &capture_buf,
                    &row_idx_buf,
                    accepted_rows.len(),
                    capture_hidden,
                )
                .unwrap();

                // Commit-only flush of the compacted 4-node side branch!
                encode_conv1d_silu_tree_deferred(
                    &enc,
                    accepted_rows.len(),
                    0,
                    conv_dim,
                    &tree_qkv_buf,
                    &tree_qkv_buf,
                    &conv_w,
                    &conv_idx_buf,
                    &tree_conv_buf,
                    &conv_state,
                )
                .unwrap();
                let flush_shape = GdnTreeDeferredShape::new(
                    accepted_rows.len(),
                    0,
                    geom.v_heads,
                    geom.v_dim,
                    geom.k_dim,
                    geom.k_heads,
                    geom.key_total(),
                )
                .unwrap();
                encode_gdn_step_tree_deferred(
                    &enc,
                    flush_shape,
                    &tree_conv_buf,
                    &tree_g_buf,
                    &tree_beta_buf,
                    &tree_conv_buf,
                    &tree_g_buf,
                    &tree_beta_buf,
                    &parent_buf,
                    &rec_state,
                    &tree_out_buf,
                )
                .unwrap();
                enc.finish().unwrap();
            }

            // Verify capture gather in-place exactness.
            let got_cap = capture_buf.read_f32().unwrap();
            for (dst_i, &src_r) in accepted_rows.iter().enumerate() {
                let want = &capture_src
                    [(src_r as usize) * capture_hidden..(src_r as usize + 1) * capture_hidden];
                let got = &got_cap[dst_i * capture_hidden..(dst_i + 1) * capture_hidden];
                assert_eq!(
                    want, got,
                    "capture row {dst_i} from {src_r} must match bit-for-bit"
                );
            }

            // Verify committed conv_state and rec_state after flushing side branch [0, 1, 2, 6]!
            let mut full_qkv = pending_qkv.clone();
            let mut full_g = pending_g.clone();
            let mut full_beta = pending_beta.clone();
            for &r in &accepted_rows {
                let ru = r as usize;
                full_qkv.extend_from_slice(&tree_qkv[ru * conv_dim..(ru + 1) * conv_dim]);
                full_g.extend_from_slice(&tree_g[ru * geom.v_heads..(ru + 1) * geom.v_heads]);
                full_beta.extend_from_slice(&tree_beta[ru * geom.v_heads..(ru + 1) * geom.v_heads]);
            }
            let (_, want_conv, want_rec) = run_serial_gdn_sequence(
                &device,
                geom,
                &conv_w,
                &full_qkv,
                &full_g,
                &full_beta,
                pending_len + accepted_rows.len(),
            );
            assert!(
                max_abs_diff(&want_conv, &conv_state.read_f32().unwrap()) < 1e-5,
                "geom {gi}: compacted conv state mismatch"
            );
            assert!(
                max_abs_diff(&want_rec, &rec_state.read_f32().unwrap()) < 1e-5,
                "geom {gi}: compacted recurrent state mismatch"
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_tree_attention_and_kv_compaction(
    device: &Device,
    fmt: KvFormat,
    head_dim: usize,
    prefix_len: usize,
    use_multirow: bool,
) {
    let qheads = 8usize;
    let kheads = 2usize;
    let page_size = 16usize;
    let rotary_dim = 64usize;
    let theta = 1_000_000.0f32;
    let scale = (head_dim as f32).powf(-0.5);

    let tree = if use_multirow {
        TestTree::branching_8()
    } else {
        TestTree::branching_16()
    };
    let w = tree.width();
    let masks = tree.ancestor_masks();

    let capacity = prefix_len + w + 8;
    let num_pages = capacity.div_ceil(page_size);
    let page_table =
        shuffled_page_table(num_pages, (prefix_len as u64) ^ (head_dim as u64) ^ 0x517C);
    let pt_buf = device.buffer_from_bytes(&u32_bytes(&page_table)).unwrap();

    // Use 2 attention layers to verify multi-layer KV compaction (`layer_stride`).
    let layout = KvPoolLayout::new(fmt, 2, page_size, kheads, head_dim).unwrap();
    let tree_pool = KvPagePool::new(device, layout, num_pages).unwrap();

    let prefix_k = lcg_f32(prefix_len * kheads * head_dim, 11 + head_dim as u64);
    let prefix_v = lcg_f32(prefix_len * kheads * head_dim, 22 + head_dim as u64);
    let tree_q = lcg_f32(w * qheads * head_dim, 33 + head_dim as u64);
    let tree_k = lcg_f32(w * kheads * head_dim, 44 + head_dim as u64);
    let tree_v = lcg_f32(w * kheads * head_dim, 55 + head_dim as u64);

    let prefix_k_buf = device.buffer_from_bytes(&f32_bytes(&prefix_k)).unwrap();
    let prefix_v_buf = device.buffer_from_bytes(&f32_bytes(&prefix_v)).unwrap();
    let tree_q_buf = device.buffer_from_bytes(&f32_bytes(&tree_q)).unwrap();
    let tree_q_rot_buf = device.buffer(w * qheads * head_dim * 4).unwrap();
    let tree_k_buf = device.buffer_from_bytes(&f32_bytes(&tree_k)).unwrap();
    let tree_v_buf = device.buffer_from_bytes(&f32_bytes(&tree_v)).unwrap();
    let tree_out_buf = device.buffer(w * qheads * head_dim * 4).unwrap();

    let shape =
        AttentionShape::new(w, qheads, head_dim, kheads, prefix_len, capacity, scale).unwrap();
    let max_threads = device
        .max_threads_per_threadgroup(if head_dim >= 256 {
            "attention_multirow_paged_tree_ds2_fp32"
        } else {
            "attention_multirow_paged_tree_ds1_fp32"
        })
        .unwrap_or(1024);
    let plan = multirow_attn_plan(shape, max_threads).unwrap();
    let partial = device.buffer((plan.partial_floats() * 4).max(64)).unwrap();
    let meta = device.buffer((plan.meta_floats() * 4).max(64)).unwrap();

    // Populate both attention layers (0 and 1) and evaluate layer 1 in tree mode.
    {
        let enc = device.encode().unwrap();
        for attn_layer in 0..2 {
            encode_rope_k_paged(
                &enc,
                layout,
                attn_layer,
                &prefix_k_buf,
                0,
                tree_pool.buffer(),
                &pt_buf,
                prefix_len,
                0,
                rotary_dim,
                0,
                theta,
            )
            .unwrap();
            encode_cache_write_v_paged(
                &enc,
                layout,
                attn_layer,
                &prefix_v_buf,
                0,
                tree_pool.buffer(),
                &pt_buf,
                prefix_len,
                0,
            )
            .unwrap();
            encode_rope_k_paged_tree(
                &enc,
                layout,
                attn_layer,
                &tree_k_buf,
                0,
                tree_pool.buffer(),
                &pt_buf,
                w,
                prefix_len,
                rotary_dim,
                prefix_len,
                theta,
                &tree.depths,
            )
            .unwrap();
            encode_cache_write_v_paged(
                &enc,
                layout,
                attn_layer,
                &tree_v_buf,
                0,
                tree_pool.buffer(),
                &pt_buf,
                w,
                prefix_len,
            )
            .unwrap();
        }
        encode_rope_q_tree(
            &enc,
            &tree_q_buf,
            0,
            &tree_q_rot_buf,
            0,
            qheads,
            head_dim,
            w,
            rotary_dim,
            prefix_len as u32,
            theta,
            &tree.depths,
        )
        .unwrap();
        if use_multirow {
            encode_attention_multirow_paged_tree(
                &enc,
                layout,
                1,
                shape,
                &masks,
                &tree_q_rot_buf,
                tree_pool.buffer(),
                &pt_buf,
                &partial,
                &meta,
                &tree_out_buf,
            )
            .unwrap();
        } else {
            encode_attention_paged_tree(
                &enc,
                layout,
                1,
                shape,
                &masks,
                &tree_q_rot_buf,
                tree_pool.buffer(),
                &pt_buf,
                &tree_out_buf,
            )
            .unwrap();
        }
        enc.finish().unwrap();
    }

    let got_tree_out = tree_out_buf.read_f32().unwrap();

    // Compare each node `r in 0..8` against serial per-path execution!
    let ref_pool = KvPagePool::new(device, layout, num_pages).unwrap();
    {
        let enc = device.encode().unwrap();
        for attn_layer in 0..2 {
            encode_rope_k_paged(
                &enc,
                layout,
                attn_layer,
                &prefix_k_buf,
                0,
                ref_pool.buffer(),
                &pt_buf,
                prefix_len,
                0,
                rotary_dim,
                0,
                theta,
            )
            .unwrap();
            encode_cache_write_v_paged(
                &enc,
                layout,
                attn_layer,
                &prefix_v_buf,
                0,
                ref_pool.buffer(),
                &pt_buf,
                prefix_len,
                0,
            )
            .unwrap();
        }
        enc.finish().unwrap();
    }

    for r in 0..w {
        let path = tree.path_to(r);
        let path_len = path.len();
        let mut path_q = Vec::with_capacity(path_len * qheads * head_dim);
        let mut path_k = Vec::with_capacity(path_len * kheads * head_dim);
        let mut path_v = Vec::with_capacity(path_len * kheads * head_dim);
        for &node in &path {
            path_q.extend_from_slice(
                &tree_q[node * qheads * head_dim..(node + 1) * qheads * head_dim],
            );
            path_k.extend_from_slice(
                &tree_k[node * kheads * head_dim..(node + 1) * kheads * head_dim],
            );
            path_v.extend_from_slice(
                &tree_v[node * kheads * head_dim..(node + 1) * kheads * head_dim],
            );
        }
        let pq_buf = device.buffer_from_bytes(&f32_bytes(&path_q)).unwrap();
        let pq_rot_buf = device.buffer(path_len * qheads * head_dim * 4).unwrap();
        let pk_buf = device.buffer_from_bytes(&f32_bytes(&path_k)).unwrap();
        let pv_buf = device.buffer_from_bytes(&f32_bytes(&path_v)).unwrap();
        let pout_buf = device.buffer(path_len * qheads * head_dim * 4).unwrap();
        let ref_shape = AttentionShape::new(
            path_len, qheads, head_dim, kheads, prefix_len, capacity, scale,
        )
        .unwrap();

        let enc = device.encode().unwrap();
        enc.bind(0, &pq_buf);
        enc.bind(1, &pq_rot_buf);
        enc.set_u32x3(2, [qheads as u32, head_dim as u32, path_len as u32]);
        enc.set_u32x3(3, [rotary_dim as u32, prefix_len as u32, 0]);
        enc.set_f32(4, theta);
        enc.dispatch("rope_q", path_len * qheads * head_dim, 1, 1)
            .unwrap();

        encode_rope_k_paged(
            &enc,
            layout,
            1,
            &pk_buf,
            0,
            ref_pool.buffer(),
            &pt_buf,
            path_len,
            prefix_len,
            rotary_dim,
            prefix_len,
            theta,
        )
        .unwrap();
        encode_cache_write_v_paged(
            &enc,
            layout,
            1,
            &pv_buf,
            0,
            ref_pool.buffer(),
            &pt_buf,
            path_len,
            prefix_len,
        )
        .unwrap();
        encode_attention_paged(
            &enc,
            layout,
            1,
            ref_shape,
            &pq_rot_buf,
            ref_pool.buffer(),
            &pt_buf,
            &pout_buf,
        )
        .unwrap();
        enc.finish().unwrap();

        let ref_out = pout_buf.read_f32().unwrap();
        let want_row = &ref_out[(path_len - 1) * qheads * head_dim..path_len * qheads * head_dim];
        let got_row = &got_tree_out[r * qheads * head_dim..(r + 1) * qheads * head_dim];
        let err = max_abs_diff(want_row, got_row);
        assert!(
            err < 1e-4,
            "fmt={fmt:?} hd={head_dim} multirow={use_multirow} node={r} (path={path:?}): err={err} >= 1e-4"
        );
    }

    // Now test in-place KV compaction of a winning side branch across
    // BOTH attention layers (0 and 1), followed by a subsequent decode query!
    let accepted: [usize; 3] = if w == 8 { [0, 5, 7] } else { [0, 8, 9] };
    {
        let enc = device.encode().unwrap();
        encode_kv_compact_tree_paged(
            &enc,
            layout,
            tree_pool.buffer(),
            &pt_buf,
            prefix_len,
            &accepted,
        )
        .unwrap();
        enc.finish().unwrap();
    }

    // Write `[0, 5, 7]` sequentially into `ref_pool` across both layers and run
    // a follow-up single-token decode query at `prefix_len + 3` on both pools!
    let mut acc_k = Vec::new();
    let mut acc_v = Vec::new();
    for &node in &accepted {
        acc_k.extend_from_slice(&tree_k[node * kheads * head_dim..(node + 1) * kheads * head_dim]);
        acc_v.extend_from_slice(&tree_v[node * kheads * head_dim..(node + 1) * kheads * head_dim]);
    }
    let ak_buf = device.buffer_from_bytes(&f32_bytes(&acc_k)).unwrap();
    let av_buf = device.buffer_from_bytes(&f32_bytes(&acc_v)).unwrap();

    let next_pos = prefix_len + accepted.len();
    let next_q = device
        .buffer_from_bytes(&f32_bytes(&lcg_f32(qheads * head_dim, 777)))
        .unwrap();
    let next_k = device
        .buffer_from_bytes(&f32_bytes(&lcg_f32(kheads * head_dim, 888)))
        .unwrap();
    let next_v = device
        .buffer_from_bytes(&f32_bytes(&lcg_f32(kheads * head_dim, 999)))
        .unwrap();
    let out_after_compact = device.buffer(qheads * head_dim * 4).unwrap();
    let out_after_serial = device.buffer(qheads * head_dim * 4).unwrap();
    let next_shape =
        AttentionShape::new(1, qheads, head_dim, kheads, next_pos, capacity, scale).unwrap();

    for attn_layer in 0..2 {
        let enc = device.encode().unwrap();
        encode_rope_k_paged(
            &enc,
            layout,
            attn_layer,
            &ak_buf,
            0,
            ref_pool.buffer(),
            &pt_buf,
            accepted.len(),
            prefix_len,
            rotary_dim,
            prefix_len,
            theta,
        )
        .unwrap();
        encode_cache_write_v_paged(
            &enc,
            layout,
            attn_layer,
            &av_buf,
            0,
            ref_pool.buffer(),
            &pt_buf,
            accepted.len(),
            prefix_len,
        )
        .unwrap();

        for (pool, out_buf) in [
            (tree_pool.buffer(), &out_after_compact),
            (ref_pool.buffer(), &out_after_serial),
        ] {
            encode_rope_k_paged(
                &enc, layout, attn_layer, &next_k, 0, pool, &pt_buf, 1, next_pos, rotary_dim,
                next_pos, theta,
            )
            .unwrap();
            encode_cache_write_v_paged(
                &enc, layout, attn_layer, &next_v, 0, pool, &pt_buf, 1, next_pos,
            )
            .unwrap();
            encode_attention_paged(
                &enc, layout, attn_layer, next_shape, &next_q, pool, &pt_buf, out_buf,
            )
            .unwrap();
        }
        enc.finish().unwrap();

        // Raw stored K/V + INT8 scale compaction preserves bit-exact KV bytes!
        assert_eq!(
            out_after_compact.read_f32().unwrap(),
            out_after_serial.read_f32().unwrap(),
            "fmt={fmt:?} hd={head_dim} layer={attn_layer}: post-compaction decode must be bit-exact"
        );
    }
}

#[test]
fn tree_attention_rope_and_kv_compaction_match_serial_across_formats_and_kv_lengths() {
    let mut kernels = vec!["rope_q"];
    kernels.extend_from_slice(PAGED_KV_KERNELS);
    kernels.extend_from_slice(PAGED_TREE_ATTN_KERNELS);
    let device = Device::open(&kernels).expect("open device");

    for fmt in [KvFormat::Fp32, KvFormat::Bf16, KvFormat::Int8] {
        for head_dim in [128, 256] {
            // Short-KV fast path (`prefix_len = 29` crosses 16-token page boundary)
            verify_tree_attention_and_kv_compaction(&device, fmt, head_dim, 29, false);
            // Long-KV multi-split MMA path (`prefix_len = 669` -> multiple splits)
            verify_tree_attention_and_kv_compaction(&device, fmt, head_dim, 669, true);
        }
    }
}

#[test]
fn tree_validation_gates_reject_invalid_widths_and_non_monotonic_compaction() {
    let mut kernels = Vec::new();
    kernels.extend_from_slice(GDN_TREE_KERNELS);
    kernels.extend_from_slice(PAGED_TREE_ATTN_KERNELS);
    let device = Device::open(&kernels).expect("open device");

    // Width > 16 must be rejected by GdnTreeDeferredShape.
    assert!(GdnTreeDeferredShape::new(0, 17, 4, 32, 64, 2, 128).is_err());

    let dummy = device.buffer(4096).unwrap();
    let layout = KvPoolLayout::new(KvFormat::Bf16, 1, 16, 2, 128).unwrap();
    let enc = device.encode().unwrap();

    // Width > 16 rejected by rope_q_tree and attention_paged_tree.
    assert!(
        encode_rope_q_tree(&enc, &dummy, 0, &dummy, 0, 2, 64, 17, 32, 0, 10000.0, &[0; 17],)
            .is_err()
    );
    let wide_shape = AttentionShape::new(17, 4, 128, 2, 16, 64, 0.125).unwrap();
    assert!(encode_attention_paged_tree(
        &enc, layout, 0, wide_shape, &[1; 17], &dummy, &dummy, &dummy, &dummy,
    )
    .is_err());

    // Non-root-zero or non-increasing accepted_rows rejected by kv_compact_tree_paged.
    assert!(encode_kv_compact_tree_paged(&enc, layout, &dummy, &dummy, 0, &[1, 2]).is_err());
    assert!(encode_kv_compact_tree_paged(&enc, layout, &dummy, &dummy, 0, &[0, 4, 3]).is_err());
    enc.finish().unwrap();
}
