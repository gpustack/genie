//! The GQA prefill attention against the shipped attention, bit for bit.
//!
//! The GQA kernel gives one threadgroup a query row's whole query group and
//! reads the staged cache as float4 vectors; the shipped `attention` gives
//! one threadgroup a query head and reads the cache one float at a time.
//! Both fold the same terms in the same per-column order, so their outputs
//! agree bit for bit, and this file pins that agreement on the device.
//!
//! The comparison is deliberately byte-exact rather than a tolerance,
//! because the tolerance path already failed once: an earlier draft of the
//! vector fold collapsed each staged float4's four columns into one scalar
//! accumulator and broadcast the sum back over the columns, which passed
//! every aggregate check and still moved real generations. The values here
//! vary per column, so a scalar collapse cannot reproduce the reference's
//! bytes.
//!
//! The GQA kernel is routed for Apple8 machines alone, but the kernel runs
//! on any device — the dispatch below hands it its bindings the way the
//! host's router would — so the contract's test runs wherever the test
//! binary runs.
use metal::nn::{AttentionShape, Device, GpuError};

fn value(seq: &mut u64) -> f32 {
    *seq = seq
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let bits = ((*seq >> 33) as u32) & 0x7fff_ffff;
    (bits as f32) / 0x7fff_ffff as f32 * 2.0 - 1.0
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Both kernels' outputs are byte-identical on varying inputs.
///
/// The shapes walk a partial staging tile (visible rows that do not fill
/// the last tile), a zero offset, and a mid-cache offset, which are the
/// boundaries the staging and the fold actually branch on.
#[test]
fn the_gqa_attention_agrees_bit_for_bit_with_the_shipped_attention() -> Result<(), GpuError> {
    let device = Device::open(&["attention", "attention_gqa"])?;
    let (qheads, kv_heads, head_dim, capacity) = (24usize, 4usize, 256usize, 2048usize);
    for (tokens, offset) in [(7usize, 0usize), (46, 45), (129, 1919)] {
        let scale = 0.0625;
        let mut seq = 0x5eed_1234u64;
        let q: Vec<f32> = (0..tokens * qheads * head_dim)
            .map(|_| value(&mut seq))
            .collect();
        let words = capacity * kv_heads * head_dim;
        let keys: Vec<f32> = (0..words).map(|_| value(&mut seq)).collect();
        let values: Vec<f32> = (0..words).map(|_| value(&mut seq)).collect();
        let q_buffer = device.buffer_from_bytes(&f32_bytes(&q))?;
        let keys_buffer = device.buffer_from_bytes(&f32_bytes(&keys))?;
        let values_buffer = device.buffer_from_bytes(&f32_bytes(&values))?;
        let reference = device.buffer(tokens * qheads * head_dim * 4)?;
        let candidate = device.buffer(tokens * qheads * head_dim * 4)?;
        let shape =
            AttentionShape::new(tokens, qheads, head_dim, kv_heads, offset, capacity, scale)?;

        // The shipped kernel: one threadgroup a query head.
        let encoder = device.encode()?;
        encoder.bind(0, &q_buffer);
        encoder.bind(1, &keys_buffer);
        encoder.bind(2, &values_buffer);
        encoder.bind(3, &reference);
        encoder.set_u32x4(4, shape.config());
        encoder.set_u32x2(5, shape.config2());
        encoder.set_f32(6, scale);
        encoder.dispatch_threadgroups("attention", tokens, qheads, 32)?;

        // The GQA kernel: one threadgroup a query row's whole group, six
        // simdgroups wide at this geometry.
        encoder.bind(0, &q_buffer);
        encoder.bind(1, &keys_buffer);
        encoder.bind(2, &values_buffer);
        encoder.bind(3, &candidate);
        encoder.set_u32x4(4, shape.config());
        encoder.set_u32x2(5, shape.config2());
        encoder.set_f32(6, scale);
        encoder.dispatch_threadgroups("attention_gqa", tokens, kv_heads, 192)?;
        encoder.finish()?;

        assert_eq!(
            candidate.read_bytes(),
            reference.read_bytes(),
            "the GQA fold at {tokens} tokens offset {offset} left bytes the shipped \
             attention did not write"
        );
    }
    Ok(())
}
