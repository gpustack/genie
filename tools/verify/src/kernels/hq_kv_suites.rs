//! Shipped Metal kernel verification suite: `hq_kv`.
//!
//! Verifies universal Metal 3.1+ (`nn_hq_kv.metal`) and Apple10+ Metal 4
//! TensorOps (`nn_hq_kv_tensor.metal`) dense paged `HqK4V3` KV kernels against
//! independent CPU/FP64 references:
//! - Warp-register `Full-H_{128,256} + SO(2) 2x2 Haar` (`hq_rot_q_f32`,
//!   `hq_inv_rot_out_f32`, `hq_inv_rot_mul_sigmoid_f32`)
//! - Fused RoPE / M-RoPE / Tree RoPE + `K4` (`128x128 tau=4` shortlist + 1-pass
//!   `s_nc`) and `V3` split-plane `4+2` paged writes + `abort_flag` predicate
//! - Universal Metal 3.1 `attention_paged_hqk4v3`,
//!   `attention_split_online_paged_hqk4v3` (+ `attention_combine`),
//!   `attention_paged_tree_hqk4v3`, and multi-layer `kv_compact_tree_paged_hqk4v3`
//! - Apple10+ Metal 4 `_r1` decode, GQA-packed chunked prefill (`_m64` for `HD=128`,
//!   `_m32` for `HD=256`), GQA-packed branching tree verify, Split-KV combine,
//!   and PSO occupancy bounds (`>= 256`)
//! - `0x7E00` NaN sentinel padding in unused page slots
//! - Negative-control sensitivity (perturbed `V3` codebook centroid must fail).

use std::mem::size_of;

use metal::hq_kv::{
    encode_attention_paged_hqk4v3, encode_attention_paged_tree_hqk4v3,
    encode_attention_split_online_paged_hqk4v3, encode_cache_write_v_paged_hqk4v3,
    encode_hq_inv_rot_mul_sigmoid_f32, encode_hq_inv_rot_out_f32, encode_hq_rot_q_f32,
    encode_kv_compact_tree_paged_hqk4v3, encode_mrope_k_paged_hqk4v3, encode_rope_k_paged_hqk4v3,
    encode_rope_k_paged_tree_hqk4v3, hq_haar_pairs_for_head, hq_rotate_forward, hq_rotate_inverse,
    hq_sign_words_for_head, HqCodebookTables, HqHostCodec, HQ_KV_KERNELS,
};
use metal::kv_pool::{KvFormat, KvPagePool, KvPoolLayout};
use metal::nn::{
    encode_attention_combine, encode_attn_decode_tensor_paged_split_hqk4v3,
    encode_attn_hqk4v3_tensor_split_combine_f32, encode_attn_prefill_tensor_paged_split_hqk4v3,
    encode_attn_prefill_tensor_paged_split_tree_hqk4v3, hq_kv_tensor_split_scratch_bytes,
    AttentionSplitShape, Device, HQ_KV_TENSOR_KERNELS,
};

use super::{check_parity, f32_bytes, gpu_err, prng_f32, u32_bytes, SuiteOutcome};

const TOL_ABS: f32 = 5.0e-3;
const TOL_REL: f32 = 5.0e-3;
const F16_QNAN_POISON: u16 = 0x7E00;

fn fill_nan_sentinel(pool: &KvPagePool) -> Result<(), String> {
    let mut bytes = vec![0u8; pool.buffer().len()];
    for c in bytes.as_chunks_mut::<2>().0 {
        *c = F16_QNAN_POISON.to_le_bytes();
    }
    pool.buffer()
        .clone()
        .write_bytes(&bytes)
        .map_err(|e| gpu_err("hq_kv nan poison", e))
}

#[allow(clippy::too_many_arguments)]
fn decode_pool_head_rot(
    pool_bytes: &[u8],
    layout: KvPoolLayout,
    codec: &HqHostCodec,
    attn_layer: usize,
    phys: usize,
    in_page: usize,
    kvh: usize,
    is_v: bool,
) -> Vec<f32> {
    let slot_base = phys * layout.slot_bytes();
    let head_slot = in_page * layout.kv_heads + kvh;
    let mut out = vec![0.0f32; layout.head_dim];
    if !is_v {
        let kb = layout.format.k_row_bytes(layout.head_dim);
        let d_off = slot_base + layout.k_offset(attn_layer) as usize + head_slot * kb;
        let s_off = slot_base + layout.k_scale_offset(attn_layer) as usize + head_slot * 2;
        let sc = u16::from_le_bytes([pool_bytes[s_off], pool_bytes[s_off + 1]]);
        codec.decode_k4_rotated(&pool_bytes[d_off..d_off + kb], sc, &mut out);
    } else {
        let vb = layout.format.v_row_bytes(layout.head_dim);
        let d_off = slot_base + layout.v_offset(attn_layer) as usize + head_slot * vb;
        let s_off = slot_base + layout.v_scale_offset(attn_layer) as usize + head_slot * 2;
        let sc = u16::from_le_bytes([pool_bytes[s_off], pool_bytes[s_off + 1]]);
        codec.decode_v3_rotated(&pool_bytes[d_off..d_off + vb], sc, &mut out);
    }
    out
}

pub(super) fn verify_hq_kv(inject_perturbation: bool) -> Result<SuiteOutcome, String> {
    let mut kernels = HQ_KV_KERNELS.to_vec();
    kernels.extend_from_slice(HQ_KV_TENSOR_KERNELS);
    kernels.push("attention_combine");
    let device = Device::open(&kernels).map_err(|e| gpu_err("open hq_kv device", e))?;
    let has_tensor = device.supports_hq_kv_tensor();

    if has_tensor {
        for &k in HQ_KV_TENSOR_KERNELS {
            let max_t = device
                .max_threads_per_threadgroup(k)
                .ok_or_else(|| format!("missing PSO for {k}"))?;
            if max_t < 256 {
                return Err(format!(
                    "Apple10 HqK4V3 kernel {k} max_threads_per_threadgroup={max_t} < 256"
                ));
            }
        }
    }

    let codec = HqHostCodec::new();
    let mut worst_abs = 0.0f32;
    let mut worst_rel = 0.0f32;
    let mut cases = 0usize;

    // 1. Rotation bridge parity (`hq_rot_q_f32`, `hq_inv_rot_out_f32`, `hq_inv_rot_mul_sigmoid_f32`).
    for &(head_dim, num_q_heads, num_kv_heads) in &[(128usize, 8usize, 2usize), (256, 16, 2)] {
        let rows = 4usize;
        let stride = num_q_heads * head_dim;
        let tables = HqCodebookTables::new(&device, 2, num_kv_heads, head_dim)
            .map_err(|e| format!("HqCodebookTables: {e}"))?;
        let q = prng_f32(rows * stride, 0x4851_0001 + head_dim as u64, 0.8);
        let gate = prng_f32(rows * stride, 0x4851_0101 + head_dim as u64, 1.1);
        let q_buf = device
            .buffer_from_bytes(&f32_bytes(&q))
            .map_err(|e| gpu_err("rot q_buf", e))?;
        let gate_buf = device
            .buffer_from_bytes(&f32_bytes(&gate))
            .map_err(|e| gpu_err("rot gate_buf", e))?;
        let rot_buf = device
            .buffer(rows * stride * size_of::<f32>())
            .map_err(|e| gpu_err("rot_buf", e))?;
        let gated_buf = device
            .buffer(rows * stride * size_of::<f32>())
            .map_err(|e| gpu_err("gated_buf", e))?;
        let inv_buf = device
            .buffer(rows * stride * size_of::<f32>())
            .map_err(|e| gpu_err("inv_buf", e))?;

        let enc = device.encode().map_err(|e| gpu_err("rot enc", e))?;
        encode_hq_rot_q_f32(
            &enc,
            &tables,
            1,
            rows,
            num_q_heads,
            &q_buf,
            0,
            stride,
            &rot_buf,
            0,
            stride,
        )
        .map_err(|e| gpu_err("hq_rot_q_f32", e))?;
        encode_hq_inv_rot_out_f32(
            &enc,
            &tables,
            1,
            rows,
            num_q_heads,
            &rot_buf,
            0,
            stride,
            &inv_buf,
            0,
            stride,
        )
        .map_err(|e| gpu_err("hq_inv_rot_out_f32", e))?;
        encode_hq_inv_rot_mul_sigmoid_f32(
            &enc,
            &tables,
            1,
            rows,
            num_q_heads,
            &rot_buf,
            0,
            stride,
            &gate_buf,
            0,
            stride,
            &gated_buf,
            0,
            stride,
        )
        .map_err(|e| gpu_err("hq_inv_rot_mul_sigmoid_f32", e))?;
        enc.finish().map_err(|e| gpu_err("rot finish", e))?;

        let mut got_inv = inv_buf.read_f32().map_err(|e| gpu_err("read inv", e))?;
        let mut got_gated = gated_buf.read_f32().map_err(|e| gpu_err("read gated", e))?;
        let repeat = num_q_heads / num_kv_heads;
        let mut want_gated = vec![0.0f32; rows * stride];
        for r in 0..rows {
            for qh in 0..num_q_heads {
                let kvh = qh / repeat;
                let signs = hq_sign_words_for_head(1, kvh, head_dim);
                let haar = hq_haar_pairs_for_head(1, kvh, head_dim);
                let off = r * stride + qh * head_dim;
                let mut rot = vec![0.0f32; head_dim];
                let mut inv = vec![0.0f32; head_dim];
                hq_rotate_forward(&q[off..off + head_dim], &signs, &haar, &mut rot);
                hq_rotate_inverse(&rot, &signs, &haar, &mut inv);
                for d in 0..head_dim {
                    want_gated[off + d] = inv[d] / (1.0f32 + (-gate[off + d]).exp());
                }
            }
        }
        let (a1, r1) = check_parity(
            &format!("hq_rot_roundtrip(hd={head_dim})"),
            &q,
            &mut got_inv,
            1e-4,
            1e-4,
            false,
        )?;
        let (a2, r2) = check_parity(
            &format!("hq_inv_rot_mul_sigmoid(hd={head_dim})"),
            &want_gated,
            &mut got_gated,
            1e-4,
            1e-4,
            false,
        )?;
        worst_abs = worst_abs.max(a1).max(a2);
        worst_rel = worst_rel.max(r1).max(r2);
        cases += 2;
    }

    // 2. End-to-end paged write + Metal 3.1 dense/split/tree/compaction + Apple10 Metal 4 _r1/_m64/_m32/_tree.
    for &(head_dim, rotary_dim, num_q_heads, num_kv_heads) in &[
        (128usize, 128usize, 32usize, 2usize),
        (256, 64, 12, 2),
        (256, 64, 16, 2),
    ] {
        let page_size = 32usize;
        let num_layers = 2usize;
        let attn_layer = 0usize;
        let prefix = 83usize; // 2 full pages + 19 partial tokens
        let prefill_tokens = 39usize; // GQA-packed tail across all geometries: e.g. hd=128 gqa=16 -> 624 Q-rows (9 full BM=64 blocks + 48 tail), hd=256 gqa=6 -> 234 Q-rows (7 full BM=32 blocks + 10 tail)
        let total_seq = prefix + prefill_tokens; // 122 = 3 * 32 + 26 -> 6 NaN tail slots on page_table[3] + 2 poisoned pages page_table[4..6]
        let layout = KvPoolLayout::new(
            KvFormat::HqK4V3,
            num_layers,
            page_size,
            num_kv_heads,
            head_dim,
        )
        .map_err(|e| gpu_err("hq layout", e))?;
        let pool = KvPagePool::new(&device, layout, 6).map_err(|e| gpu_err("hq pool", e))?;
        fill_nan_sentinel(&pool)?;
        let page_table = [4u32, 1, 5, 2, 0, 3];
        let pt_buf = device
            .buffer_from_bytes(&u32_bytes(&page_table))
            .map_err(|e| gpu_err("hq pt", e))?;
        let tables = HqCodebookTables::new(&device, num_layers, num_kv_heads, head_dim)
            .map_err(|e| format!("HqCodebookTables: {e}"))?;

        let k_raw = prng_f32(
            total_seq * num_kv_heads * head_dim,
            0x4851_1000 + head_dim as u64,
            0.7,
        );
        let v_raw = prng_f32(
            total_seq * num_kv_heads * head_dim,
            0x4851_2000 + head_dim as u64,
            0.6,
        );
        let q_raw = prng_f32(
            prefill_tokens * num_q_heads * head_dim,
            0x4851_3000 + head_dim as u64,
            0.5,
        );
        let k_buf = device
            .buffer_from_bytes(&f32_bytes(&k_raw))
            .map_err(|e| gpu_err("hq k_buf", e))?;
        let v_buf = device
            .buffer_from_bytes(&f32_bytes(&v_raw))
            .map_err(|e| gpu_err("hq v_buf", e))?;
        let q_buf = device
            .buffer_from_bytes(&f32_bytes(&q_raw))
            .map_err(|e| gpu_err("hq q_buf", e))?;
        let stride = num_q_heads * head_dim;
        let q_rot_buf = device
            .buffer(prefill_tokens * stride * size_of::<f32>())
            .map_err(|e| gpu_err("hq q_rot", e))?;
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        // Populate layer 0 with RoPE+K4/V3 and layer 1 with M-RoPE+K4/V3.
        let mut positions = Vec::with_capacity(total_seq * 3);
        for p in 0..total_seq {
            positions.extend_from_slice(&[p as u32, (p / 2) as u32, (p % 5) as u32]);
        }
        let selector: Vec<u8> = (0..rotary_dim / 2).map(|i| (i % 3) as u8).collect();
        let pos_buf = device
            .buffer_from_bytes(&u32_bytes(&positions))
            .map_err(|e| gpu_err("hq pos", e))?;
        let sel_buf = device
            .buffer_from_bytes(&selector)
            .map_err(|e| gpu_err("hq sel", e))?;

        let enc = device.encode().map_err(|e| gpu_err("hq write enc", e))?;
        encode_rope_k_paged_hqk4v3(
            &enc,
            layout,
            &tables,
            attn_layer,
            &k_buf,
            0,
            num_kv_heads * head_dim,
            0,
            pool.buffer(),
            &pt_buf,
            total_seq,
            0,
            rotary_dim,
            0,
            10_000.0,
            None,
        )
        .map_err(|e| gpu_err("rope_k_paged_hqk4v3", e))?;
        encode_cache_write_v_paged_hqk4v3(
            &enc,
            layout,
            &tables,
            attn_layer,
            &v_buf,
            0,
            pool.buffer(),
            &pt_buf,
            total_seq,
            0,
        )
        .map_err(|e| gpu_err("cache_write_v_paged_hqk4v3", e))?;
        encode_mrope_k_paged_hqk4v3(
            &enc,
            layout,
            &tables,
            1,
            &k_buf,
            &pos_buf,
            &sel_buf,
            pool.buffer(),
            &pt_buf,
            total_seq,
            0,
            rotary_dim,
            10_000.0,
        )
        .map_err(|e| gpu_err("mrope_k_paged_hqk4v3", e))?;
        encode_cache_write_v_paged_hqk4v3(
            &enc,
            layout,
            &tables,
            1,
            &v_buf,
            0,
            pool.buffer(),
            &pt_buf,
            total_seq,
            0,
        )
        .map_err(|e| gpu_err("cache_write_v_paged_hqk4v3 L1", e))?;
        encode_hq_rot_q_f32(
            &enc,
            &tables,
            attn_layer,
            prefill_tokens,
            num_q_heads,
            &q_buf,
            0,
            stride,
            &q_rot_buf,
            0,
            stride,
        )
        .map_err(|e| gpu_err("hq_rot_q_f32", e))?;
        enc.finish().map_err(|e| gpu_err("hq write finish", e))?;

        let pool_bytes = pool.buffer().read_bytes();
        let poison = F16_QNAN_POISON.to_le_bytes();
        let kb = layout.format.k_row_bytes(head_dim);
        let vb = layout.format.v_row_bytes(head_dim);
        let tail_phys = page_table[total_seq / page_size] as usize;
        let tail_slot_base = tail_phys * layout.slot_bytes();
        for l in 0..num_layers {
            for in_page in (total_seq % page_size)..page_size {
                for kvh in 0..num_kv_heads {
                    let head_slot = in_page * num_kv_heads + kvh;
                    let ranges = [
                        (
                            "K data",
                            tail_slot_base + layout.k_offset(l) as usize + head_slot * kb,
                            kb,
                        ),
                        (
                            "K scale",
                            tail_slot_base + layout.k_scale_offset(l) as usize + head_slot * 2,
                            2,
                        ),
                        (
                            "V data",
                            tail_slot_base + layout.v_offset(l) as usize + head_slot * vb,
                            vb,
                        ),
                        (
                            "V scale",
                            tail_slot_base + layout.v_scale_offset(l) as usize + head_slot * 2,
                            2,
                        ),
                    ];
                    for (kind, off, len) in ranges {
                        if pool_bytes[off..off + len]
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .any(|c| *c != poison)
                        {
                            return Err(format!(
                                "hq_kv NaN sentinel clobbered in tail slot (hd={head_dim} layer={l} in_page={in_page} kvh={kvh} {kind})"
                            ));
                        }
                    }
                }
            }
        }
        for &unused_phys in &page_table[4..6] {
            let base = unused_phys as usize * layout.slot_bytes();
            if pool_bytes[base..base + layout.slot_bytes()]
                .as_chunks::<2>()
                .0
                .iter()
                .any(|c| *c != poison)
            {
                return Err(format!(
                    "hq_kv NaN sentinel clobbered in untouched physical page {unused_phys} (hd={head_dim})"
                ));
            }
        }
        let q_rot_host = q_rot_buf.read_f32().map_err(|e| gpu_err("read q_rot", e))?;

        // Exact FP64 reference over the decoded HqK4V3 pool for all `prefill_tokens`.
        let repeat = num_q_heads / num_kv_heads;
        let mut k_dec = vec![Vec::new(); total_seq * num_kv_heads];
        let mut v_dec = vec![Vec::new(); total_seq * num_kv_heads];
        for pos in 0..total_seq {
            let phys = page_table[pos / page_size] as usize;
            let in_page = pos % page_size;
            for kvh in 0..num_kv_heads {
                k_dec[pos * num_kv_heads + kvh] = decode_pool_head_rot(
                    &pool_bytes,
                    layout,
                    &codec,
                    attn_layer,
                    phys,
                    in_page,
                    kvh,
                    false,
                );
                v_dec[pos * num_kv_heads + kvh] = decode_pool_head_rot(
                    &pool_bytes,
                    layout,
                    &codec,
                    attn_layer,
                    phys,
                    in_page,
                    kvh,
                    true,
                );
            }
        }
        let mut want_causal = vec![0.0f32; prefill_tokens * stride];
        for t in 0..prefill_tokens {
            let visible = prefix + t + 1;
            for qh in 0..num_q_heads {
                let kvh = qh / repeat;
                let qr = &q_rot_host
                    [(t * num_q_heads + qh) * head_dim..(t * num_q_heads + qh + 1) * head_dim];
                let mut logits = vec![0.0f64; visible];
                let mut mx = f64::NEG_INFINITY;
                for pos in 0..visible {
                    let kr = &k_dec[pos * num_kv_heads + kvh];
                    let dot: f64 = qr
                        .iter()
                        .zip(kr.iter())
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .sum();
                    logits[pos] = dot * f64::from(scale);
                    mx = mx.max(logits[pos]);
                }
                let mut denom = 0.0f64;
                let mut acc = vec![0.0f64; head_dim];
                for pos in 0..visible {
                    let w = (logits[pos] - mx).exp();
                    denom += w;
                    let vr = &v_dec[pos * num_kv_heads + kvh];
                    for d in 0..head_dim {
                        acc[d] += w * f64::from(vr[d]);
                    }
                }
                let off = (t * num_q_heads + qh) * head_dim;
                for d in 0..head_dim {
                    want_causal[off + d] = (acc[d] / denom) as f32;
                }
            }
        }

        // Negative control: corrupt the V3 codebook centroids so GPU output must diverge!
        if inject_perturbation && head_dim == 128 {
            let mut corrupted = tables.v3_centroids.read_bytes();
            for b in &mut corrupted {
                *b ^= 0x3C;
            }
            tables
                .v3_centroids
                .clone()
                .write_bytes(&corrupted)
                .map_err(|e| gpu_err("perturb v3_centroids", e))?;
        }

        // Universal Metal 3.1 dense + Split-KV (+ combine) across all `prefill_tokens` rows.
        let out_m3_buf = device
            .buffer(prefill_tokens * stride * size_of::<f32>())
            .map_err(|e| gpu_err("out_m3", e))?;
        let out_m3_split_buf = device
            .buffer(prefill_tokens * stride * size_of::<f32>())
            .map_err(|e| gpu_err("out_m3_split", e))?;
        let splits_m3 = 4usize;
        let part_m3 = device
            .buffer(prefill_tokens * num_q_heads * splits_m3 * head_dim * size_of::<f32>())
            .map_err(|e| gpu_err("part_m3", e))?;
        let meta_m3 = device
            .buffer(prefill_tokens * num_q_heads * splits_m3 * 2 * size_of::<f32>())
            .map_err(|e| gpu_err("meta_m3", e))?;
        let split_shape = AttentionSplitShape::new(
            prefill_tokens,
            num_q_heads,
            head_dim,
            num_kv_heads,
            prefix,
            6 * page_size,
            scale,
            splits_m3,
        )
        .map_err(|e| gpu_err("split_shape", e))?;

        let enc = device.encode().map_err(|e| gpu_err("m3 attn enc", e))?;
        encode_attention_paged_hqk4v3(
            &enc,
            layout,
            &tables,
            attn_layer,
            prefill_tokens,
            num_q_heads,
            prefix,
            scale,
            &q_rot_buf,
            0,
            pool.buffer(),
            &pt_buf,
            &out_m3_buf,
            0,
        )
        .map_err(|e| gpu_err("attention_paged_hqk4v3", e))?;
        encode_attention_split_online_paged_hqk4v3(
            &enc,
            layout,
            &tables,
            attn_layer,
            prefill_tokens,
            num_q_heads,
            prefix,
            splits_m3,
            scale,
            &q_rot_buf,
            0,
            pool.buffer(),
            &pt_buf,
            &part_m3,
            &meta_m3,
        )
        .map_err(|e| gpu_err("attention_split_online_paged_hqk4v3", e))?;
        encode_attention_combine(&enc, split_shape, &part_m3, &meta_m3, &out_m3_split_buf)
            .map_err(|e| gpu_err("attention_combine", e))?;
        enc.finish().map_err(|e| gpu_err("m3 attn finish", e))?;

        let mut got_m3 = out_m3_buf.read_f32().map_err(|e| gpu_err("read m3", e))?;
        let mut got_m3_split = out_m3_split_buf
            .read_f32()
            .map_err(|e| gpu_err("read m3_split", e))?;
        let (a1, r1) = check_parity(
            &format!("attention_paged_hqk4v3(hd={head_dim})"),
            &want_causal,
            &mut got_m3,
            TOL_ABS,
            TOL_REL,
            false,
        )?;
        let (a2, r2) = check_parity(
            &format!("attention_split_online_paged_hqk4v3(hd={head_dim})"),
            &want_causal,
            &mut got_m3_split,
            TOL_ABS,
            TOL_REL,
            false,
        )?;
        worst_abs = worst_abs.max(a1).max(a2);
        worst_rel = worst_rel.max(r1).max(r2);
        cases += 2;

        // Apple10+ Metal 4 TensorOps (`_r1`, GQA-packed `_m64`/`_m32`, `_tree`, both ns=1 and ns>1).
        if has_tensor {
            let dec_rows = 2usize;
            let dec_out = device
                .buffer(dec_rows * stride * size_of::<f32>())
                .map_err(|e| gpu_err("dec_out", e))?;
            let (dp_b, ds_b) = hq_kv_tensor_split_scratch_bytes(dec_rows, num_q_heads, head_dim, 2)
                .map_err(|e| gpu_err("dec scratch", e))?;
            let dec_part = device.buffer(dp_b).map_err(|e| gpu_err("dec_part", e))?;
            let dec_stats = device.buffer(ds_b).map_err(|e| gpu_err("dec_stats", e))?;

            let enc = device.encode().map_err(|e| gpu_err("tensor dec enc", e))?;
            encode_attn_decode_tensor_paged_split_hqk4v3(
                &enc,
                layout,
                &tables,
                attn_layer,
                dec_rows,
                num_q_heads,
                stride,
                stride,
                prefix,
                2,
                64,
                scale,
                &q_rot_buf,
                0,
                pool.buffer(),
                &pt_buf,
                &dec_part,
                0,
                Some(&dec_stats),
            )
            .map_err(|e| gpu_err("tensor_decode_r1", e))?;
            encode_attn_hqk4v3_tensor_split_combine_f32(
                &enc,
                num_q_heads,
                dec_rows,
                head_dim,
                2,
                stride,
                &dec_part,
                &dec_stats,
                &dec_out,
                0,
            )
            .map_err(|e| gpu_err("tensor_decode_combine", e))?;
            enc.finish().map_err(|e| gpu_err("tensor dec finish", e))?;

            let mut got_dec = dec_out.read_f32().map_err(|e| gpu_err("read dec", e))?;
            let (ad, rd) = check_parity(
                &format!("attn_decode_tensor_hqk4v3_r1(hd={head_dim},gqa={repeat})"),
                &want_causal[..dec_rows * stride],
                &mut got_dec,
                TOL_ABS,
                TOL_REL,
                false,
            )?;
            worst_abs = worst_abs.max(ad);
            worst_rel = worst_rel.max(rd);
            cases += 1;

            // GQA-packed causal prefill across non-power-of-two & tail token counts (ns=1 and ns=2).
            let pre_tag = if head_dim == 128 { "m64" } else { "m32" };
            for &tok_n in &[7usize, 16, 37] {
                let pre_out1 = device
                    .buffer(tok_n * stride * size_of::<f32>())
                    .map_err(|e| gpu_err("pre_out1", e))?;
                let pre_out2 = device
                    .buffer(tok_n * stride * size_of::<f32>())
                    .map_err(|e| gpu_err("pre_out2", e))?;
                let (pp_b, ps_b) =
                    hq_kv_tensor_split_scratch_bytes(tok_n, num_q_heads, head_dim, 2)
                        .map_err(|e| gpu_err("pre scratch", e))?;
                let pre_part = device.buffer(pp_b).map_err(|e| gpu_err("pre_part", e))?;
                let pre_stats = device.buffer(ps_b).map_err(|e| gpu_err("pre_stats", e))?;

                let enc = device.encode().map_err(|e| gpu_err("tensor pre enc", e))?;
                encode_attn_prefill_tensor_paged_split_hqk4v3(
                    &enc,
                    layout,
                    &tables,
                    attn_layer,
                    tok_n,
                    num_q_heads,
                    stride,
                    stride,
                    prefix,
                    1,
                    256,
                    scale,
                    &q_rot_buf,
                    0,
                    pool.buffer(),
                    &pt_buf,
                    &pre_out1,
                    0,
                    None,
                )
                .map_err(|e| gpu_err("tensor_prefill_ns1", e))?;
                encode_attn_prefill_tensor_paged_split_hqk4v3(
                    &enc,
                    layout,
                    &tables,
                    attn_layer,
                    tok_n,
                    num_q_heads,
                    stride,
                    stride,
                    prefix,
                    2,
                    64,
                    scale,
                    &q_rot_buf,
                    0,
                    pool.buffer(),
                    &pt_buf,
                    &pre_part,
                    0,
                    Some(&pre_stats),
                )
                .map_err(|e| gpu_err("tensor_prefill_ns2", e))?;
                encode_attn_hqk4v3_tensor_split_combine_f32(
                    &enc,
                    num_q_heads,
                    tok_n,
                    head_dim,
                    2,
                    stride,
                    &pre_part,
                    &pre_stats,
                    &pre_out2,
                    0,
                )
                .map_err(|e| gpu_err("tensor_prefill_combine", e))?;
                enc.finish().map_err(|e| gpu_err("tensor pre finish", e))?;

                let mut got_pre1 = pre_out1.read_f32().map_err(|e| gpu_err("read pre1", e))?;
                let mut got_pre2 = pre_out2.read_f32().map_err(|e| gpu_err("read pre2", e))?;
                let (ap1, rp1) = check_parity(
                    &format!("attn_prefill_tensor_hqk4v3_{pre_tag}(hd={head_dim},gqa={repeat},t={tok_n},ns=1)"),
                    &want_causal[..tok_n * stride],
                    &mut got_pre1,
                    TOL_ABS,
                    TOL_REL,
                    false,
                )?;
                let (ap2, rp2) = check_parity(
                    &format!("attn_prefill_tensor_hqk4v3_{pre_tag}(hd={head_dim},gqa={repeat},t={tok_n},ns=2)"),
                    &want_causal[..tok_n * stride],
                    &mut got_pre2,
                    TOL_ABS,
                    TOL_REL,
                    false,
                )?;
                worst_abs = worst_abs.max(ap1).max(ap2);
                worst_rel = worst_rel.max(rp1).max(rp2);
                cases += 2;
            }

            // GQA-packed tree verify across non-power-of-two and full-width trees (ns=1 and ns=2).
            let make_tree_masks = |w: usize| -> Vec<u32> {
                let mut masks = vec![0u32; w];
                masks[0] = 1u32;
                for i in 1..w {
                    let parent = if i == 1 || i == (w / 2).max(2) {
                        0
                    } else {
                        i - 1
                    };
                    masks[i] = masks[parent] | (1u32 << i);
                }
                masks
            };
            for &tw in &[7usize, 16] {
                let anc_masks = make_tree_masks(tw);
                let tree_m3 = device
                    .buffer(tw * stride * size_of::<f32>())
                    .map_err(|e| gpu_err("tree_m3", e))?;
                let tree_t1 = device
                    .buffer(tw * stride * size_of::<f32>())
                    .map_err(|e| gpu_err("tree_t1", e))?;
                let tree_t2 = device
                    .buffer(tw * stride * size_of::<f32>())
                    .map_err(|e| gpu_err("tree_t2", e))?;
                let (tp_b, ts_b) = hq_kv_tensor_split_scratch_bytes(tw, num_q_heads, head_dim, 2)
                    .map_err(|e| gpu_err("tree scratch", e))?;
                let tree_part = device.buffer(tp_b).map_err(|e| gpu_err("tree_part", e))?;
                let tree_stats = device.buffer(ts_b).map_err(|e| gpu_err("tree_stats", e))?;

                let enc = device.encode().map_err(|e| gpu_err("tensor tree enc", e))?;
                encode_attention_paged_tree_hqk4v3(
                    &enc,
                    layout,
                    &tables,
                    attn_layer,
                    num_q_heads,
                    prefix,
                    scale,
                    &anc_masks,
                    &q_rot_buf,
                    0,
                    pool.buffer(),
                    &pt_buf,
                    &tree_m3,
                    0,
                )
                .map_err(|e| gpu_err("tree_m3", e))?;
                encode_attn_prefill_tensor_paged_split_tree_hqk4v3(
                    &enc,
                    layout,
                    &tables,
                    attn_layer,
                    num_q_heads,
                    stride,
                    stride,
                    prefix,
                    1,
                    256,
                    scale,
                    &anc_masks,
                    &q_rot_buf,
                    0,
                    pool.buffer(),
                    &pt_buf,
                    &tree_t1,
                    0,
                    None,
                )
                .map_err(|e| gpu_err("tensor_tree_ns1", e))?;
                encode_attn_prefill_tensor_paged_split_tree_hqk4v3(
                    &enc,
                    layout,
                    &tables,
                    attn_layer,
                    num_q_heads,
                    stride,
                    stride,
                    prefix,
                    2,
                    64,
                    scale,
                    &anc_masks,
                    &q_rot_buf,
                    0,
                    pool.buffer(),
                    &pt_buf,
                    &tree_part,
                    0,
                    Some(&tree_stats),
                )
                .map_err(|e| gpu_err("tensor_tree_ns2", e))?;
                encode_attn_hqk4v3_tensor_split_combine_f32(
                    &enc,
                    num_q_heads,
                    tw,
                    head_dim,
                    2,
                    stride,
                    &tree_part,
                    &tree_stats,
                    &tree_t2,
                    0,
                )
                .map_err(|e| gpu_err("tensor_tree_combine", e))?;
                enc.finish().map_err(|e| gpu_err("tensor tree finish", e))?;

                let want_tree = tree_m3.read_f32().map_err(|e| gpu_err("read tree_m3", e))?;
                let mut got_tree1 = tree_t1.read_f32().map_err(|e| gpu_err("read tree_t1", e))?;
                let mut got_tree2 = tree_t2.read_f32().map_err(|e| gpu_err("read tree_t2", e))?;

                let (at1, rt1) = check_parity(
                    &format!("attn_prefill_tensor_tree_hqk4v3_{pre_tag}(hd={head_dim},gqa={repeat},w={tw},ns=1)"),
                    &want_tree,
                    &mut got_tree1,
                    TOL_ABS,
                    TOL_REL,
                    false,
                )?;
                let (at2, rt2) = check_parity(
                    &format!("attn_prefill_tensor_tree_hqk4v3_{pre_tag}(hd={head_dim},gqa={repeat},w={tw},ns=2)"),
                    &want_tree,
                    &mut got_tree2,
                    TOL_ABS,
                    TOL_REL,
                    false,
                )?;
                worst_abs = worst_abs.max(at1).max(at2);
                worst_rel = worst_rel.max(rt1).max(rt2);
                cases += 2;
            }
        }

        // Tree write + multi-layer compaction bit-exact check.
        let depths = [0u32, 1, 1, 2, 2];
        let enc = device.encode().map_err(|e| gpu_err("tree write enc", e))?;
        encode_rope_k_paged_tree_hqk4v3(
            &enc,
            layout,
            &tables,
            0,
            &k_buf,
            0,
            pool.buffer(),
            &pt_buf,
            prefix,
            rotary_dim,
            prefix,
            10_000.0,
            &depths,
        )
        .map_err(|e| gpu_err("rope_k_paged_tree_hqk4v3", e))?;
        enc.finish().map_err(|e| gpu_err("tree write finish", e))?;

        let before = pool.buffer().read_bytes();
        let accepted = [0usize, 2, 4];
        let enc = device.encode().map_err(|e| gpu_err("compact enc", e))?;
        encode_kv_compact_tree_paged_hqk4v3(
            &enc,
            layout,
            pool.buffer(),
            &pt_buf,
            prefix,
            &accepted,
        )
        .map_err(|e| gpu_err("kv_compact_tree_paged_hqk4v3", e))?;
        enc.finish().map_err(|e| gpu_err("compact finish", e))?;

        let after = pool.buffer().read_bytes();
        for l in 0..num_layers {
            for (dst_i, &src_row) in accepted.iter().enumerate() {
                let src_pos = prefix + src_row;
                let dst_pos = prefix + dst_i;
                for kvh in 0..num_kv_heads {
                    for is_v in [false, true] {
                        let w = decode_pool_head_rot(
                            &before,
                            layout,
                            &codec,
                            l,
                            page_table[src_pos / page_size] as usize,
                            src_pos % page_size,
                            kvh,
                            is_v,
                        );
                        let g = decode_pool_head_rot(
                            &after,
                            layout,
                            &codec,
                            l,
                            page_table[dst_pos / page_size] as usize,
                            dst_pos % page_size,
                            kvh,
                            is_v,
                        );
                        if w != g {
                            return Err(format!(
                                "kv_compact_tree_paged_hqk4v3 mismatch hd={head_dim} layer={l} dst={dst_i} is_v={is_v}"
                            ));
                        }
                    }
                }
            }
        }
        cases += 1;
    }

    Ok(SuiteOutcome::Passed {
        cases,
        max_abs: worst_abs,
        max_rel: worst_rel,
        tol_abs: TOL_ABS,
        tol_rel: TOL_REL,
    })
}
