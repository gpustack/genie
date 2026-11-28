//! Bind a request's scalar RoPE angle and absolute KV rows.

use super::{block_end, Buffer, Encoder, GpuError, RotaryOffset};

#[derive(Debug)]
#[allow(dead_code)]
pub(super) struct ScalarKvWrite {
    pub(super) token_base: usize,
    pub(super) angle: u32,
    pub(super) source_offset: usize,
    // rope_k addresses the cache root. rope_q writes relative to a row view.
    key_view_offset: Option<usize>,
    shape: [u32; 3],
    elements: usize,
}

#[cfg(test)]
mod tests;

impl ScalarKvWrite {
    pub(super) fn new(
        rotary: RotaryOffset,
        request: usize,
        shape: [usize; 3],
        context: usize,
        source_bytes: usize,
        cache_bytes: usize,
    ) -> Result<Self, GpuError> {
        let [heads, head_dim, rows] = shape;
        let end = block_end(rotary.counter(), rows, context)
            .filter(|&n| u32::try_from(n).is_ok())
            .ok_or_else(|| GpuError::Encode("scalar KV rows exceed token capacity".into()))?;
        let angle = rotary
            .checked_scalar()
            .map_err(|error| GpuError::Encode(error.to_string()))?;
        if angle
            .checked_add(rows - 1)
            .and_then(|n| u32::try_from(n).ok())
            .is_none()
        {
            return Err(GpuError::Encode("scalar RoPE angle exceeds uint".into()));
        }

        let width = heads
            .checked_mul(head_dim)
            .filter(|&n| n > 0)
            .ok_or_else(|| GpuError::Encode("invalid scalar KV row width".into()))?;
        let elements = rows
            .checked_mul(width)
            .filter(|&n| u32::try_from(n).is_ok())
            .ok_or_else(|| GpuError::Encode("scalar KV dispatch exceeds uint".into()))?;
        // V and attention index the cache from its root using Metal uints.
        let cache_end = end
            .checked_mul(width)
            .filter(|&n| u32::try_from(n - 1).is_ok())
            .ok_or_else(|| GpuError::Encode("scalar KV cache index exceeds uint".into()))?;
        let block_bytes = elements * size_of::<f32>();
        if request >= source_bytes / block_bytes {
            return Err(GpuError::Encode(
                "scalar KV input does not hold the request's rows".into(),
            ));
        }
        let cache_end_bytes = cache_end * size_of::<f32>();
        if cache_end_bytes > cache_bytes {
            return Err(GpuError::Encode(
                "scalar KV cache does not hold the absolute rows".into(),
            ));
        }

        Ok(Self {
            token_base: rotary.counter(),
            angle: angle as u32,
            source_offset: request * block_bytes,
            key_view_offset: (angle != rotary.counter()).then_some(cache_end_bytes - block_bytes),
            shape: shape.map(|n| n as u32),
            elements,
        })
    }

    #[allow(dead_code)]
    pub(super) fn encode_key(
        &self,
        encoder: &Encoder,
        input: &Buffer,
        keys: &Buffer,
        rotary_dim: u32,
        theta: f32,
    ) -> Result<(), GpuError> {
        encoder.bind_at(0, input, self.source_offset);
        encoder.set_u32x3(2, self.shape);
        encoder.set_f32(4, theta);
        let kernel = match self.key_view_offset {
            None => {
                encoder.bind(1, keys);
                encoder.set_u32x2(3, [rotary_dim, self.angle]);
                "rope_k"
            }
            Some(offset) => {
                // The normalized K has the same contiguous head layout as Q.
                encoder.bind_at(1, keys, offset);
                encoder.set_u32x3(3, [rotary_dim, self.angle, 0]);
                "rope_q"
            }
        };
        encoder.dispatch(kernel, self.elements, 1, 1)
    }
}
