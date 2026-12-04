//! Apple10+ Metal 4 `Bf16` `HD = 256` paged tensor attention: production routing
//! parity and long-KV GPU timing.
//!
//! The routing mirrors what a caller does with the public `quant_tensor` surface:
//! causal chunks go to Split-KV when `uses_attention_prefill_tensor_paged_split`
//! says so and otherwise to the unsplit kernel with a `K` pre-quantization
//! workspace; tree-masked verify rows go to the tree Split-KV kernel.
//!
//! Reference: an FP64 CPU softmax over the BF16-rounded `K`/`V` cache. The `INT8`
//! `QK^T` paths quantize `Q` and `K` per row to `[-127, 127]`, so the tolerance is
//! `TOLERANCE_ABS = 2e-2` for causal rows and the exact BF16 tree path keeps
//! `3e-3`.
#![cfg(feature = "device-tests")]

use metal::kv_pool::{KvFormat, KvPoolLayout};
use metal::nn::quant_tensor::{
    encode_attention_prefill_tensor_paged_split, encode_attention_prefill_tensor_paged_split_tree,
    encode_attention_prefill_tensor_paged_with_scratch, supports_attention_prefill_tensor_paged,
    tensor_split_attn_plan, uses_attention_prefill_tensor_paged_split,
    uses_attention_prefill_tensor_paged_split_tree,
};
use metal::nn::{AttentionShape, Buffer, Device, GpuError, Q4_TENSOR_KERNEL};

const QHEADS: usize = 24;
const KV_HEADS: usize = 4;
const HEAD_DIM: usize = 256;
const PAGE_SIZE: usize = 32;
const TOLERANCE_ABS: f32 = 2.0e-2;
const TOLERANCE_TREE_ABS: f32 = 3.0e-3;

fn f32_to_bf16(x: f32) -> u16 {
    (x.to_bits() >> 16) as u16
}

fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits(u32::from(h) << 16)
}

struct Lcg(u64);

impl Lcg {
    fn next_unit(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((self.0 >> 40) as f32) / ((1u32 << 24) as f32);
        u * 2.0 - 1.0
    }
}

fn open_device() -> Option<Device> {
    let device = Device::open(&[Q4_TENSOR_KERNEL]).ok()?;
    device.supports_w4a8_mxu().then_some(device)
}

/// Fill `num_pages` pages of `layout` with deterministic BF16 `K`/`V`
/// (page table is reversed so physical pages are non-contiguous) and return
/// the BF16-rounded host copies for `attn_layer` (`[pos, kv_head, d]`).
fn fill_pool(
    device: &Device,
    layout: KvPoolLayout,
    num_pages: usize,
    attn_layer: usize,
    seed: u64,
    keep_host: bool,
) -> Result<(Buffer, Buffer, Vec<f32>, Vec<f32>), GpuError> {
    let slot = layout.slot_bytes();
    let mut pool = device.buffer(num_pages * slot)?;
    let pt: Vec<u32> = (0..num_pages).map(|p| (num_pages - 1 - p) as u32).collect();
    let pt_bytes: Vec<u8> = pt.iter().flat_map(|v| v.to_le_bytes()).collect();
    let page_table = device.buffer_from_bytes(&pt_bytes)?;
    let mut rng = Lcg(seed);
    let mut page = vec![0u8; slot];
    let tokens = num_pages * PAGE_SIZE;
    let (mut k_ref, mut v_ref) = if keep_host {
        (
            vec![0.0f32; tokens * KV_HEADS * HEAD_DIM],
            vec![0.0f32; tokens * KV_HEADS * HEAD_DIM],
        )
    } else {
        (Vec::new(), Vec::new())
    };
    let row_bytes = KV_HEADS * HEAD_DIM * 2;
    for (logical, &phys) in pt.iter().enumerate() {
        for b in page.as_chunks_mut::<2>().0 {
            b.copy_from_slice(&f32_to_bf16(rng.next_unit() * 0.65).to_le_bytes());
        }
        if keep_host {
            let k_off = layout.k_offset(attn_layer) as usize;
            let v_off = layout.v_offset(attn_layer) as usize;
            for in_page in 0..PAGE_SIZE {
                let pos = logical * PAGE_SIZE + in_page;
                for e in 0..KV_HEADS * HEAD_DIM {
                    let kb = k_off + in_page * row_bytes + e * 2;
                    let vb = v_off + in_page * row_bytes + e * 2;
                    k_ref[pos * KV_HEADS * HEAD_DIM + e] =
                        bf16_to_f32(u16::from_le_bytes([page[kb], page[kb + 1]]));
                    v_ref[pos * KV_HEADS * HEAD_DIM + e] =
                        bf16_to_f32(u16::from_le_bytes([page[vb], page[vb + 1]]));
                }
            }
        }
        pool.write_range(phys as usize * slot, &page)?;
    }
    Ok((pool, page_table, k_ref, v_ref))
}

fn random_q(device: &Device, tokens: usize, seed: u64) -> Result<(Buffer, Vec<f32>), GpuError> {
    let mut rng = Lcg(seed);
    let q: Vec<f32> = (0..tokens * QHEADS * HEAD_DIM)
        .map(|_| rng.next_unit() * 0.7)
        .collect();
    let bytes: Vec<u8> = q.iter().flat_map(|v| v.to_le_bytes()).collect();
    Ok((device.buffer_from_bytes(&bytes)?, q))
}

/// Production-equivalent causal routing (Split-KV or unsplit + `K` pre-quant).
#[allow(clippy::too_many_arguments)]
fn encode_causal(
    enc: &metal::nn::Encoder<'_>,
    layout: KvPoolLayout,
    attn_layer: usize,
    shape: AttentionShape,
    q: &Buffer,
    pool: &Buffer,
    page_table: &Buffer,
    partial: &Buffer,
    meta: &Buffer,
    k_ws: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    if uses_attention_prefill_tensor_paged_split(layout, shape) {
        encode_attention_prefill_tensor_paged_split(
            enc, layout, attn_layer, shape, q, pool, page_table, partial, meta, out,
        )
    } else {
        assert!(supports_attention_prefill_tensor_paged(layout, shape));
        encode_attention_prefill_tensor_paged_with_scratch(
            enc,
            layout,
            attn_layer,
            shape,
            q,
            pool,
            page_table,
            out,
            Some(k_ws),
        )
    }
}

/// Partial/meta scratch sized from the routed plan, as a caller sizes it.
fn split_scratch(
    device: &Device,
    layout: KvPoolLayout,
    shape: AttentionShape,
) -> Result<(Buffer, Buffer), GpuError> {
    if uses_attention_prefill_tensor_paged_split(layout, shape) {
        let plan = tensor_split_attn_plan(layout, shape)?;
        Ok((
            device.buffer(plan.partial_bytes)?,
            device.buffer(plan.meta_bytes)?,
        ))
    } else {
        Ok((device.buffer(16)?, device.buffer(16)?))
    }
}

fn k_ws_bytes(total_kv: usize) -> usize {
    let pad = total_kv.div_ceil(32) * 32;
    let a = |x: usize| x.div_ceil(256) * 256;
    a(pad * KV_HEADS * 4) + a(pad * KV_HEADS * HEAD_DIM)
}

fn cpu_ref(
    q: &[f32],
    k_ref: &[f32],
    v_ref: &[f32],
    tokens: usize,
    offset: usize,
    masks: Option<&[u32]>,
    rows: &[usize],
) -> Vec<(usize, usize, Vec<f32>)> {
    let gqa = QHEADS / KV_HEADS;
    let scale = (HEAD_DIM as f64).powf(-0.5);
    let mut outs = Vec::new();
    for &qi in rows {
        assert!(qi < tokens);
        for h in 0..QHEADS {
            let kh = h / gqa;
            let q_off = (qi * QHEADS + h) * HEAD_DIM;
            let visible: Vec<usize> = (0..offset + tokens)
                .filter(|&kp| match masks {
                    Some(m) => kp < offset || ((m[qi] >> (kp - offset)) & 1) != 0,
                    None => kp <= offset + qi,
                })
                .collect();
            let scores: Vec<f64> = visible
                .iter()
                .map(|&kp| {
                    let k_off = (kp * KV_HEADS + kh) * HEAD_DIM;
                    let dot: f64 = (0..HEAD_DIM)
                        .map(|d| f64::from(q[q_off + d]) * f64::from(k_ref[k_off + d]))
                        .sum();
                    dot * scale
                })
                .collect();
            let max_s = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut acc = vec![0.0f64; HEAD_DIM];
            let mut sum = 0.0f64;
            for (&kp, &s) in visible.iter().zip(&scores) {
                let w = (s - max_s).exp();
                sum += w;
                let v_off = (kp * KV_HEADS + kh) * HEAD_DIM;
                for (d, a) in acc.iter_mut().enumerate() {
                    *a += w * f64::from(v_ref[v_off + d]);
                }
            }
            outs.push((qi, h, acc.iter().map(|a| (a / sum) as f32).collect()));
        }
    }
    outs
}

fn max_abs_diff(got: &[f32], refs: &[(usize, usize, Vec<f32>)]) -> f32 {
    let mut worst = 0.0f32;
    for (qi, h, r) in refs {
        let base = (qi * QHEADS + h) * HEAD_DIM;
        for (d, rv) in r.iter().enumerate() {
            let g = got[base + d];
            assert!(g.is_finite(), "non-finite output at qi={qi} h={h} d={d}");
            worst = worst.max((g - rv).abs());
        }
    }
    worst
}

fn branching_masks(n: usize) -> Vec<u32> {
    let mut masks = vec![0u32; n];
    masks[0] = 1;
    for i in 1..n {
        let parent = if i == 1 || i == (n / 2).max(2) {
            0
        } else {
            i - 1
        };
        masks[i] = masks[parent] | (1u32 << i);
    }
    masks
}

/// Routed causal and tree attention match the FP64 reference across the
/// short-context unsplit regime, the long-KV `M = 128..832` regime, and
/// unaligned tails, and a perturbed `V` cache is rejected.
#[test]
fn bf16_hd256_routed_attention_matches_reference_and_rejects_perturbation() -> Result<(), GpuError>
{
    let Some(device) = open_device() else {
        return Ok(());
    };
    let layout = KvPoolLayout::new(KvFormat::Bf16, 1, PAGE_SIZE, KV_HEADS, HEAD_DIM)?;
    let max_kv = 20_544usize;
    let num_pages = max_kv.div_ceil(PAGE_SIZE);
    let (mut pool, pt, k_ref, v_ref) = fill_pool(&device, layout, num_pages, 0, 0x5eed_0256, true)?;
    let k_ws = device.buffer(k_ws_bytes(max_kv))?;

    // (offset, tokens): short unsplit, long-KV split M = 129..832, unaligned tails.
    let cases: &[(usize, usize)] = &[
        (0, 512),
        (3_584, 512),
        (16_384, 129),
        (16_400, 208),
        (17_001, 517),
        (19_712, 832),
    ];
    for &(offset, tokens) in cases {
        let shape = AttentionShape::new(
            tokens,
            QHEADS,
            HEAD_DIM,
            KV_HEADS,
            offset,
            max_kv,
            (HEAD_DIM as f32).powf(-0.5),
        )?;
        let (q, q_host) = random_q(&device, tokens, 0x9e37_79b9 ^ (offset + tokens) as u64)?;
        let out = device.buffer(tokens * QHEADS * HEAD_DIM * 4)?;
        let (partial, meta) = split_scratch(&device, layout, shape)?;
        let enc = device.encode()?;
        encode_causal(
            &enc, layout, 0, shape, &q, &pool, &pt, &partial, &meta, &k_ws, &out,
        )?;
        enc.finish()?;
        let got = out.read_f32()?;
        let rows = [0, tokens / 3, tokens / 2 + 1, tokens - 2, tokens - 1];
        let refs = cpu_ref(&q_host, &k_ref, &v_ref, tokens, offset, None, &rows);
        let diff = max_abs_diff(&got, &refs);
        assert!(
            diff < TOLERANCE_ABS,
            "causal offset={offset} tokens={tokens} split={} max_abs={diff:.5}",
            uses_attention_prefill_tensor_paged_split(layout, shape)
        );
    }

    // Tree-masked verify widths (exact BF16 Split-KV path).
    for &(offset, tokens) in &[(16_384usize, 8usize), (16_390, 10), (16_384, 16)] {
        let shape = AttentionShape::new(
            tokens,
            QHEADS,
            HEAD_DIM,
            KV_HEADS,
            offset,
            max_kv,
            (HEAD_DIM as f32).powf(-0.5),
        )?;
        assert!(uses_attention_prefill_tensor_paged_split_tree(
            layout, shape
        ));
        let masks = branching_masks(tokens);
        let (q, q_host) = random_q(&device, tokens, 0x7a11 ^ tokens as u64)?;
        let out = device.buffer(tokens * QHEADS * HEAD_DIM * 4)?;
        let plan = tensor_split_attn_plan(layout, shape)?;
        let partial = device.buffer(plan.partial_bytes)?;
        let meta = device.buffer(plan.meta_bytes)?;
        let enc = device.encode()?;
        encode_attention_prefill_tensor_paged_split_tree(
            &enc, layout, 0, shape, &masks, &q, &pool, &pt, &partial, &meta, &out,
        )?;
        enc.finish()?;
        let got = out.read_f32()?;
        let q_rounded: Vec<f32> = q_host
            .iter()
            .map(|&x| bf16_to_f32(f32_to_bf16(x)))
            .collect();
        let rows: Vec<usize> = (0..tokens).collect();
        let refs = cpu_ref(
            &q_rounded,
            &k_ref,
            &v_ref,
            tokens,
            offset,
            Some(&masks),
            &rows,
        );
        let diff = max_abs_diff(&got, &refs);
        assert!(
            diff < TOLERANCE_TREE_ABS,
            "tree offset={offset} W={tokens} max_abs={diff:.5}"
        );
    }

    // Negative control: perturb the four visible V pages before the chunk of the
    // long-KV split case; the routed output must move away from the reference.
    let (offset, tokens) = (19_712usize, 832usize);
    let shape = AttentionShape::new(
        tokens,
        QHEADS,
        HEAD_DIM,
        KV_HEADS,
        offset,
        max_kv,
        (HEAD_DIM as f32).powf(-0.5),
    )?;
    let (q, q_host) = random_q(&device, tokens, 0x9e37_79b9 ^ (offset + tokens) as u64)?;
    let big: Vec<u8> = (0..PAGE_SIZE * KV_HEADS * HEAD_DIM)
        .flat_map(|_| f32_to_bf16(64.0).to_le_bytes())
        .collect();
    for logical in (offset / PAGE_SIZE - 4)..(offset / PAGE_SIZE) {
        let phys = num_pages - 1 - logical;
        pool.write_range(
            phys * layout.slot_bytes() + layout.v_offset(0) as usize,
            &big,
        )?;
    }
    let out = device.buffer(tokens * QHEADS * HEAD_DIM * 4)?;
    let (partial, meta) = split_scratch(&device, layout, shape)?;
    let enc = device.encode()?;
    encode_causal(
        &enc, layout, 0, shape, &q, &pool, &pt, &partial, &meta, &k_ws, &out,
    )?;
    enc.finish()?;
    let got = out.read_f32()?;
    let refs = cpu_ref(&q_host, &k_ref, &v_ref, tokens, offset, None, &[tokens - 1]);
    let diff = max_abs_diff(&got, &refs);
    assert!(
        diff > 10.0 * TOLERANCE_ABS,
        "negative control did not diverge: max_abs={diff:.5}"
    );
    Ok(())
}

fn median_gpu_ms(
    device: &Device,
    mut encode: impl FnMut(&metal::nn::Encoder<'_>) -> Result<(), GpuError>,
) -> Result<f64, GpuError> {
    for _ in 0..2 {
        let enc = device.encode()?;
        encode(&enc)?;
        enc.finish()?;
    }
    let mut times = Vec::new();
    for _ in 0..5 {
        let enc = device.encode()?;
        encode(&enc)?;
        let t = enc.finish_timed()?;
        times.push((t.gpu_end_seconds - t.gpu_start_seconds) * 1000.0);
    }
    times.sort_by(f64::total_cmp);
    Ok(times[times.len() / 2])
}

/// `16`-layer GPU timing of the routed `Bf16` `HD = 256` attention on the
/// shapes a long-context incremental prefill and tree verify hit.
///
/// Run: `cargo test --release -p metal --test test_bf16_hd256_tensor_attention
/// -- --ignored --nocapture`.
#[test]
#[ignore = "GPU microbenchmark; run explicitly on an idle Apple10 device"]
fn bench_bf16_hd256_routed_attention_16l() -> Result<(), GpuError> {
    let Some(device) = open_device() else {
        return Ok(());
    };
    let layers = 16usize;
    let layout = KvPoolLayout::new(KvFormat::Bf16, layers, PAGE_SIZE, KV_HEADS, HEAD_DIM)?;
    let max_kv = 92_160usize;
    let num_pages = max_kv.div_ceil(PAGE_SIZE);
    let (pool, pt, _, _) = fill_pool(&device, layout, num_pages, 0, 0xbe_0256, false)?;
    let partial = device.buffer(256 * 1024 * 1024)?;
    let meta = device.buffer(8 * 1024 * 1024)?;
    let k_ws = device.buffer(k_ws_bytes(max_kv))?;
    let filter = std::env::var("GENIE_BENCH_FILTER").ok();

    let causal: &[(&str, usize, usize)] = &[
        ("short", 0, 512),
        ("short", 3_584, 512),
        ("short", 0, 2_048),
        ("short", 2_048, 2_048),
        ("short", 1_920, 128),
        ("short", 3_840, 256),
        ("long", 16_384, 512),
        ("long", 75_040, 208),
        ("long", 75_040, 832),
        ("long", 75_040, 1_024),
        ("long", 91_000, 1_024),
    ];
    for &(tag, offset, tokens) in causal {
        if filter.as_deref().is_some_and(|f| !tag.contains(f)) {
            continue;
        }
        let shape = AttentionShape::new(
            tokens,
            QHEADS,
            HEAD_DIM,
            KV_HEADS,
            offset,
            max_kv,
            (HEAD_DIM as f32).powf(-0.5),
        )?;
        let (q, _) = random_q(&device, tokens, 0x1234 ^ tokens as u64)?;
        let out = device.buffer(tokens * QHEADS * HEAD_DIM * 4)?;
        let force_unsplit = std::env::var("GENIE_BENCH_FORCE_UNSPLIT").is_ok();
        let split = !force_unsplit && uses_attention_prefill_tensor_paged_split(layout, shape);
        let splits = if split {
            tensor_split_attn_plan(layout, shape)?.splits
        } else {
            1
        };
        let ms = median_gpu_ms(&device, |enc| {
            for l in 0..layers {
                if force_unsplit {
                    encode_attention_prefill_tensor_paged_with_scratch(
                        enc,
                        layout,
                        l,
                        shape,
                        &q,
                        &pool,
                        &pt,
                        &out,
                        Some(&k_ws),
                    )?;
                } else {
                    encode_causal(
                        enc, layout, l, shape, &q, &pool, &pt, &partial, &meta, &k_ws, &out,
                    )?;
                }
            }
            Ok(())
        })?;
        println!(
            "causal kv={:6} M={tokens:5} split={split:5} splits={splits:3} 16L={ms:9.2} ms ({:.3} ms/tok)",
            offset + tokens,
            ms / tokens as f64
        );
    }

    if filter.as_deref().is_none_or(|f| "tree".contains(f)) {
        for &w in &[8usize, 10, 16] {
            let total = 79_152usize;
            let shape = AttentionShape::new(
                w,
                QHEADS,
                HEAD_DIM,
                KV_HEADS,
                total - w,
                max_kv,
                (HEAD_DIM as f32).powf(-0.5),
            )?;
            let masks = branching_masks(w);
            let (q, _) = random_q(&device, w, 0x7777 ^ w as u64)?;
            let out = device.buffer(w * QHEADS * HEAD_DIM * 4)?;
            let ms = median_gpu_ms(&device, |enc| {
                for l in 0..layers {
                    encode_attention_prefill_tensor_paged_split_tree(
                        enc, layout, l, shape, &masks, &q, &pool, &pt, &partial, &meta, &out,
                    )?;
                }
                Ok(())
            })?;
            let plan = tensor_split_attn_plan(layout, shape)?;
            println!(
                "tree   kv={total:6} W={w:3} q_blocks={} splits={:3} 16L={ms:7.2} ms",
                plan.q_blocks, plan.splits
            );
        }
    }
    Ok(())
}
