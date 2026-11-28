use super::{RotaryOffset, ScalarKvWrite};

#[test]
fn post_image_text_uses_absolute_cache_rows_and_compact_angles() {
    let row_bytes = 4 * 256 * 4;
    for (row, angle) in [(200, 18), (231, 49), (278, 96)] {
        let write = ScalarKvWrite::new(
            RotaryOffset::new(row, -182),
            0,
            [4, 256, 1],
            279,
            row_bytes,
            279 * row_bytes,
        )
        .unwrap();
        assert_eq!(write.key_view_offset, Some(row * row_bytes));
        assert_eq!(write.angle, angle);
        assert_eq!(write.token_base, row);
        assert_eq!(write.shape, [4, 256, 1]);
    }
}

#[test]
fn each_request_uses_its_own_rows_on_a_block_or_replay() {
    let row_bytes = 2 * 8 * 4;
    let block = |state, request| {
        ScalarKvWrite::new(state, request, [2, 8, 3], 9, 6 * row_bytes, 9 * row_bytes).unwrap()
    };
    let mut state = RotaryOffset::new(4, -3);
    let first = block(state, 0);
    assert_eq!(
        (first.angle, first.key_view_offset),
        (1, Some(4 * row_bytes))
    );
    assert_eq!(first.source_offset, 0);
    assert_eq!(first.elements, 3 * 2 * 8);
    state.seek(6);
    let second = block(state, 1);
    assert_eq!(
        (second.angle, second.key_view_offset),
        (3, Some(6 * row_bytes))
    );
    assert_eq!(second.source_offset, 3 * row_bytes);
    state.seek(4);
    assert_eq!(block(state, 0).key_view_offset, first.key_view_offset);
    state.seek_rotary(0, 5);
    let positive = block(state, 1);
    assert_eq!((positive.angle, positive.key_view_offset), (5, Some(0)));
    for row in [0, 6] {
        let equal = block(RotaryOffset::text_only(row), 0);
        assert_eq!((equal.angle, equal.key_view_offset), (row as u32, None));
    }
}

#[test]
fn a_write_requires_full_input_and_cache_views_and_representable_indices() {
    let state = RotaryOffset::new(3, -2);
    // Each row holds two four-float heads. Request 1 begins at byte 64.
    let write = |source, cache| ScalarKvWrite::new(state, 1, [2, 4, 2], 5, source, cache);
    assert!(write(128, 160).is_ok());
    assert!(write(127, 160).is_err());
    assert!(write(128, 159).is_err());
    let checked = |row, delta, request, shape, context| {
        ScalarKvWrite::new(
            RotaryOffset::new(row, delta),
            request,
            shape,
            context,
            usize::MAX,
            usize::MAX,
        )
    };
    assert!(checked(0, 0, 0, [1, 2, 0], 1).is_err());
    assert!(checked(0, 0, 0, [0, 2, 1], 1).is_err());
    assert!(checked(3, -2, 0, [1, 2, 3], 5).is_err());
    assert!(checked(1, -2, 0, [1, 2, 1], 2).is_err());
    assert!(checked(1, i64::MAX, 0, [1, 2, 1], 2).is_err());
    assert!(checked(0, i64::from(u32::MAX), 0, [1, 2, 1], 1).is_ok());
    assert!(checked(0, i64::from(u32::MAX), 0, [1, 2, 2], 2).is_err());
    assert!(checked(0, i64::from(u32::MAX) + 1, 0, [1, 2, 1], 1).is_err());
    assert!(checked(0, 0, usize::MAX, [1, 2, 1], 1).is_err());
    assert!(checked(0, 0, 0, [usize::MAX, 2, 1], 1).is_err());
    assert!(checked(0, 0, 0, [1, 2, 1 << 31], 1 << 31).is_err());
    assert!(checked(1 << 31, 0, 0, [1, 2, 1], usize::MAX).is_err());
    assert!(checked(usize::MAX, 0, 0, [1, 2, 1], usize::MAX).is_err());
}

#[cfg(feature = "device-tests")]
#[test]
fn metal_scalar_key_writes_preserve_other_rows_and_rotate_each_head() {
    use metal::nn::Device;

    let device = Device::open(&["rope_k", "rope_q"]).unwrap();
    let (heads, dim, rows, capacity) = (2, 8, 2, 10);
    let width = heads * dim;
    let input: Vec<f32> = (0..2 * rows * width)
        .map(|i| (i + 1) as f32 / 8.0)
        .collect();
    let mut source = device.buffer(input.len() * 4).unwrap();
    source.write_f32(&input).unwrap();
    let mut expected = [
        vec![-123.0_f32; capacity * width],
        vec![-456.0_f32; capacity * width],
    ];
    let mut caches = [
        device.buffer(capacity * width * 4).unwrap(),
        device.buffer(capacity * width * 4).unwrap(),
    ];
    for (cache, initial) in caches.iter_mut().zip(&expected) {
        cache.write_f32(initial).unwrap();
    }
    // Two requests share input scratch. Rewrite A's block from different
    // input rows, then take its equal-coordinate path at the capacity edge.
    for (owner, request, row, delta) in [(0, 0, 5, -3), (1, 1, 0, 5), (0, 1, 5, -3), (0, 0, 8, 0)] {
        let write = ScalarKvWrite::new(
            RotaryOffset::new(row, delta),
            request,
            [heads, dim, rows],
            capacity,
            source.len(),
            caches[owner].len(),
        )
        .unwrap();
        let before = caches.each_ref().map(|cache| cache.read_f32().unwrap());
        let encoder = device.encode().unwrap();
        write
            .encode_key(&encoder, &source, &caches[owner], 4, 10_000.0)
            .unwrap();
        encoder.finish().unwrap();
        for t in 0..rows {
            for head in 0..heads {
                let src = (request * rows + t) * width + head * dim;
                let dst = (row + t) * width + head * dim;
                expected[owner][dst..dst + dim].copy_from_slice(&input[src..src + dim]);
                // FP64 scalar RoPE reference. Four rotated lanes give two pairs.
                for (pair, inverse_frequency) in [1.0, 0.01].into_iter().enumerate() {
                    let position = (row + t) as f64 + delta as f64;
                    let (sin, cos) = (position * inverse_frequency).sin_cos();
                    let x = f64::from(input[src + pair]);
                    let y = f64::from(input[src + pair + 2]);
                    expected[owner][dst + pair] = (x * cos - y * sin) as f32;
                    expected[owner][dst + pair + 2] = (x * sin + y * cos) as f32;
                }
            }
        }
        for (index, cache) in caches.iter().enumerate() {
            let actual = cache.read_f32().unwrap();
            assert_eq!(actual.len(), expected[index].len());
            for (i, (&value, &reference)) in actual.iter().zip(&expected[index]).enumerate() {
                if index != owner || !(row..row + rows).contains(&(i / width)) {
                    assert_eq!(
                        value.to_bits(),
                        before[index][i].to_bits(),
                        "cache {index} element {i}"
                    );
                } else if i % dim < 4 {
                    assert!(
                        (value - reference).abs() <= 1e-5 + 1e-5 * reference.abs(),
                        "cache {index} element {i}"
                    );
                } else {
                    assert_eq!(
                        value.to_bits(),
                        reference.to_bits(),
                        "cache {index} element {i}"
                    );
                }
            }
        }
    }
}
