//! The workspace-internal Metal runtime.
//!
//! This crate is the runtime that later specs call into. It owns the device,
//! the Metal 4 command queue and allocator, the residency sets attached to
//! that queue, the committed kernel library, and the host OS build string that
//! the pipeline namespace is keyed on.
//!
//! Module ownership moves one path at a time. `runtime` and `os` carry
//! behaviour now; `identity`, `pipeline`, `validate`, `readback`, `cache` and
//! `bench` are placeholders that the named task replaces wholesale, so no task
//! ever has to merge into another task's file.

pub mod attribution;
#[macro_use]
pub(crate) mod params;
// The ANE lane's staging, packing and joining kernels. The module binds the
// kernels and computes nothing; its only device access is the two event
// selectors `nn` messages on its behalf, so it carries the same checked
// device access `nn` documents.
#[allow(unsafe_code)]
pub mod ane_ffn;
pub mod bench;
pub mod cache;
// Shared Darwin virtual-memory helpers (`sysconf`, `mmap`, `munmap`, `madvise`)
// for demand-paged Metal buffers and page-aligned I/O scratch arenas.
#[allow(unsafe_code)]
pub(crate) mod darwin_vm;
pub mod dflash;
pub mod identity;
#[allow(unsafe_code)]
pub mod io;
#[allow(unsafe_code)]
pub mod kv_pool;
pub mod log;
pub mod metallib;
// `nn` is the device-access surface, and Metal's `contents()` hands back a raw
// pointer. The workspace ban stays in force for every other module here; this
// one carries the checked copies `nn` documents, whole-buffer and ranged.
#[allow(unsafe_code)]
pub mod nn;
#[allow(unsafe_code)]
pub mod os;
pub mod pipeline;
// The prefill's shape arithmetic and the host models of the kernels that
// serve it. The figures here are what a claim about the prefill's cost is
// made of, and the models are what a candidate kernel is compared against.
pub mod prefill;
pub mod readback;
pub mod routing;
pub mod runtime;
// The Metal 4 tensor bindings and the check that decides whether this device
// runs the tensor operations at all. The check reads a device buffer's
// contents, so this module carries the same checked device access `nn`
// documents; every other module stays under the workspace ban.
#[allow(unsafe_code)]
pub mod tensor;
pub mod validate;
// The validation gate and the switch protocol. `validate` is the per-key
// entry point; `validation` holds the modules it is built from.
pub mod validation;

pub use nn::q3_moe::{
    encode_moe_q3_g64_single_bucketed_mma, encode_moe_q3_g64_single_bucketed_mma_wave,
    encode_moe_q3_g64_single_bucketed_mma_with_ids, encode_moe_q3_g64_single_bucketed_tensor,
    encode_moe_q3_g64_single_bucketed_tensor_wave,
    encode_moe_q3_g64_single_bucketed_tensor_with_ids, encode_moe_q3_g64_single_indirect_gemv,
    encode_moe_q3_g64_single_indirect_gemv_planned_combine,
    encode_moe_q3_g64_single_indirect_gemv_planned_combine_buffers,
    encode_moe_q3_g64_single_indirect_gemv_wave, encode_moe_q3_g64_single_indirect_gemv_with_ids,
    eval_single_act_f64, moe_q3_g64_w1_tiles_per_expert, moe_q3_g64_w2_combine_tiles_per_expert,
    pack_q3_g64_group, q3_g64_matmul_reference_f64, required_moe_q3_single_kernels,
    unpack_q3_g64_group, MOE_Q3_SINGLE_KERNELS, MOE_Q3_SINGLE_KERNEL_STEM,
    MOE_Q3_SINGLE_TENSOR_KERNELS, MOE_Q3_SINGLE_TENSOR_KERNEL_STEM, Q3_G64_GROUP_SIZE,
    Q3_G64_PACKED_BYTES_PER_GROUP, Q3_G64_WORDS_PER_GROUP,
};
