//! Re-export of the model-agnostic ANE FFN execution seam from `metal::ane_ffn`.

pub use metal::ane_ffn::{
    encode_ane_ffn_join_epilogue, run_ane_block_retryable, swa_ring_supports_zero_copy_retry,
    AneFfnEpilogue, AneFfnError, AneFfnExecutor, AneFfnHost, AneFfnLayerWeights, QuantizedTriple,
    SharedExecutor, DEFAULT_ANE_BLOCK_ROWS_LIMIT,
};
