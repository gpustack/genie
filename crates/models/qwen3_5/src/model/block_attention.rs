//! Causal attention on the scalar rotary path. A split uses the geometry of
//! one ordinary query and releases its scratch to the next query after combine.

use super::{Buffer, Encoder, GpuError, Scratch, TextConfig};
use metal::kv_pool::{
    encode_attention_gqa_paged, encode_attention_multirow_paged, encode_attention_paged,
    encode_attention_split_online_paged, supports_attention_multirow_paged, KvPoolLayout,
};
use metal::nn::{self, AttentionShape, AttentionSplitShape};

const UNSPLIT_LIMIT: usize = 2 * nn::ATTENTION_SPLIT_ROWS_PER_SLICE - 1;

/// Maximum visible KV length (`offset + tokens`) where 1-pass vectorized
/// `attention_paged` (`tokens * qheads` warps across all GPU cores, zero
/// barriers, zero combine) beats `attention_multirow_paged` (which launches
/// only `kheads * splits` <= 16 threadgroups at short KV).
pub(crate) const SHORT_KV_PAGED_MAX_VISIBLE: usize = 512;

pub(crate) const fn uses_short_kv_paged(shape: AttentionShape) -> bool {
    let visible = shape.offset + shape.tokens;
    visible <= SHORT_KV_PAGED_MAX_VISIBLE
        && (shape.head_dim == 128 || shape.head_dim == 256)
        && shape.tokens * shape.qheads >= 32
}

fn unsplit_rows(offset: usize, rows: usize, exact_block: bool) -> usize {
    if exact_block || rows == 1 {
        rows.min(UNSPLIT_LIMIT.saturating_sub(offset))
    } else {
        rows
    }
}

fn split_query(shape: AttentionShape, offset: usize) -> Result<AttentionSplitShape, GpuError> {
    AttentionSplitShape::new(
        1,
        shape.qheads,
        shape.head_dim,
        shape.kv_heads,
        offset,
        shape.capacity,
        shape.scale,
        nn::attention_split_count(offset + 1),
    )
}

// Reject unsupported long small-head blocks before creating an encoder.
pub(super) fn check_exact_end(
    config: &TextConfig,
    end: usize,
    capacity: usize,
) -> Result<(), GpuError> {
    let last = AttentionShape::new(
        1,
        config.num_attention_heads,
        config.head_dim,
        config.num_key_value_heads,
        end - 1,
        capacity,
        (config.head_dim as f32).powf(-0.5),
    )?;
    if end > UNSPLIT_LIMIT {
        split_query(last, last.offset)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn encode(
    encoder: &Encoder,
    layout: KvPoolLayout,
    attn_layer: usize,
    shape: AttentionShape,
    exact_block: bool,
    gqa: bool,
    q: &Buffer,
    pool: &Buffer,
    page_table: &Buffer,
    out: &Buffer,
    scratch: &Scratch,
) -> Result<(), GpuError> {
    if !exact_block
        && encoder.supports_w4a8_mxu()
        && nn::quant_tensor::uses_attention_prefill_tensor_paged_split(layout, shape)
    {
        return nn::quant_tensor::encode_attention_prefill_tensor_paged_split(
            encoder,
            layout,
            attn_layer,
            shape,
            q,
            pool,
            page_table,
            &scratch.multirow_partial,
            &scratch.multirow_meta,
            out,
        );
    }

    if !exact_block
        && encoder.device().supports_multirow_attn()
        && supports_attention_multirow_paged(shape)
    {
        if uses_short_kv_paged(shape) {
            return encode_attention_paged(
                encoder, layout, attn_layer, shape, q, pool, page_table, out,
            );
        }
        return encode_attention_multirow_paged(
            encoder,
            layout,
            attn_layer,
            shape,
            q,
            pool,
            page_table,
            &scratch.multirow_partial,
            &scratch.multirow_meta,
            out,
        );
    }

    let prefix = unsplit_rows(shape.offset, shape.tokens, exact_block);
    if prefix != 0 {
        let causal = AttentionShape {
            tokens: prefix,
            ..shape
        };
        if gqa {
            encode_attention_gqa_paged(
                encoder, layout, attn_layer, causal, q, pool, page_table, out,
            )?;
        } else {
            encode_attention_paged(
                encoder, layout, attn_layer, causal, q, pool, page_table, out,
            )?;
        }
    }

    let width = shape.qheads * shape.head_dim;
    let (partial, meta) = (&scratch.attn_partial, &scratch.attn_meta);
    for row in prefix..shape.tokens {
        let split = split_query(shape, shape.offset + row)?;
        check_split_scratch(split, partial.len(), meta.len())?;
        let q = q.f32_rows(row, 1, width)?;
        let out = out.f32_rows(row, 1, width)?;
        encode_attention_split_online_paged(
            encoder, layout, attn_layer, split, &q, pool, page_table, partial, meta,
        )?;
        nn::encode_attention_combine(encoder, split, partial, meta, &out)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn encode_tree(
    encoder: &Encoder,
    layout: KvPoolLayout,
    attn_layer: usize,
    shape: AttentionShape,
    exact_block: bool,
    anc_masks: &[u32],
    q: &Buffer,
    pool: &Buffer,
    page_table: &Buffer,
    out: &Buffer,
    scratch: &Scratch,
) -> Result<(), GpuError> {
    if !exact_block
        && encoder.supports_w4a8_mxu()
        && nn::quant_tensor::uses_attention_prefill_tensor_paged_split_tree(layout, shape)
    {
        return nn::quant_tensor::encode_attention_prefill_tensor_paged_split_tree(
            encoder,
            layout,
            attn_layer,
            shape,
            anc_masks,
            q,
            pool,
            page_table,
            &scratch.multirow_partial,
            &scratch.multirow_meta,
            out,
        );
    }

    if !exact_block
        && encoder.device().supports_multirow_attn()
        && supports_attention_multirow_paged(shape)
    {
        if uses_short_kv_paged(shape) {
            return nn::encode_attention_paged_tree(
                encoder, layout, attn_layer, shape, anc_masks, q, pool, page_table, out,
            );
        }
        return nn::encode_attention_multirow_paged_tree(
            encoder,
            layout,
            attn_layer,
            shape,
            anc_masks,
            q,
            pool,
            page_table,
            &scratch.multirow_partial,
            &scratch.multirow_meta,
            out,
        );
    }

    nn::encode_attention_paged_tree(
        encoder, layout, attn_layer, shape, anc_masks, q, pool, page_table, out,
    )
}

fn check_split_scratch(
    shape: AttentionSplitShape,
    partial_bytes: usize,
    meta_bytes: usize,
) -> Result<(), GpuError> {
    if shape.partial_floats() > partial_bytes / 4 || shape.meta_floats() > meta_bytes / 4 {
        return Err(GpuError::Encode(
            "single query attention split scratch is too short".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_attention_uses_each_absolute_visible_length() {
        assert_eq!(unsplit_rows(0, 64, true), 63);
        assert_eq!(unsplit_rows(59, 8, true), 4);
        assert_eq!(unsplit_rows(62, 1, true), 1);
        assert_eq!(unsplit_rows(63, 1, true), 0);
        assert_eq!(unsplit_rows(2047, 1, true), 0);
        assert_eq!(unsplit_rows(59, 8, false), 8);
        assert_eq!(unsplit_rows(63, 1, false), 0);

        for dim in [128, 256] {
            let shape = AttentionShape::new(8, 24, dim, 4, 59, 4096, 1.0).unwrap();
            for (visible, splits, chunk) in [
                (63, 1, 63),
                (64, 2, 32),
                (65, 2, 33),
                (511, 15, 35),
                (512, 16, 32),
                (513, 16, 33),
                (2048, 64, 32),
                (2049, 64, 33),
            ] {
                let split = split_query(shape, visible - 1).unwrap();
                assert_eq!((split.offset, split.tokens), (visible - 1, 1));
                assert_eq!((split.splits, split.chunk), (splits, chunk));
            }
            // A block-wide chunk from the next row would admit a different
            // fold at the 64th visible token.
            assert_ne!(split_query(shape, 63).unwrap().chunk, 33);
        }
    }

    #[test]
    fn exact_attention_preserves_unsplit_small_heads_and_checks_split_space() {
        let small = AttentionShape::new(1, 4, 32, 2, 62, 512, 1.0).unwrap();
        assert_eq!(unsplit_rows(small.offset, 1, true), 1);
        assert!(split_query(small, 63).is_err());
        let split = split_query(
            AttentionShape::new(1, 24, 256, 4, 2047, 4096, 1.0).unwrap(),
            2047,
        )
        .unwrap();
        let partial = split.partial_floats() * 4;
        let meta = split.meta_floats() * 4;
        assert_eq!((partial, meta), (1_572_864, 12_288));
        assert!(check_split_scratch(split, partial, meta).is_ok());
        assert!(check_split_scratch(split, partial - 1, meta).is_err());
        assert!(check_split_scratch(split, partial, meta - 1).is_err());
    }
}
