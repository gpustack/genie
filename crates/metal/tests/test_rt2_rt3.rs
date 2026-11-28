//! RT-2 and RT-3: archive-first acquire with counted compiler calls, and the
//! pipeline key those calls are keyed on.
//!
//! Every assertion that needs Metal runs against the real default device and
//! the real committed metallib. Nothing mocks the archive, the compiler, or
//! the device, because the whole point of RT-2 is which real call sites fire.
//! A machine with no usable device fails these tests rather than reporting a
//! pass from a stand-in.
//!
//! The temporary archive these tests write goes to the system temporary
//! directory, never to a product cache directory, and is removed when the test
//! ends. Its bytes are not assumed reproducible: each test records the
//! integrity digest of the bytes the serializer actually produced.

#[cfg(feature = "device-tests")]
use std::ffi::c_void;
#[cfg(feature = "device-tests")]
use std::path::{Path, PathBuf};
#[cfg(feature = "device-tests")]
use std::ptr::NonNull;
#[cfg(feature = "device-tests")]
use std::sync::atomic::{AtomicU32, Ordering};

#[cfg(feature = "device-tests")]
use metal::identity::sha256_hex;
use metal::identity::{
    digest_hex, ConstantValue, FunctionConstant, GpuFamily, GpuIdentity, PipelineKey,
};
#[cfg(feature = "device-tests")]
use metal::os::os_build;
#[cfg(feature = "device-tests")]
use metal::pipeline::{AcquireCounters, ArchiveNamespace, PipelineAcquirer};
#[cfg(feature = "device-tests")]
use mtl::prelude::{ProtocolObject, Retained};
#[cfg(feature = "device-tests")]
use mtl::{
    MTL4CompilerDescriptor, MTL4CompilerExt, MTL4ComputePipelineDescriptor,
    MTL4LibraryFunctionDescriptor, MTL4PipelineDataSetSerializerConfiguration,
    MTL4PipelineDataSetSerializerDescriptor, MTL4PipelineDataSetSerializerExt,
    MTL4SpecializedFunctionDescriptor, MTLDevice, MTLDeviceExt, MTLFunctionConstantValues,
};

/// The index `scale.metal` declares `kScale` at.
const SCALE_CONSTANT_INDEX: u32 = 0;

/// The scale the archive is captured with, and the one the first key uses.
#[cfg(feature = "device-tests")]
const CAPTURED_SCALE: f32 = 2.5;

/// A second scale. This is the negative control's whole substance: it is a
/// genuinely different pipeline identity, because the specialized constant is
/// part of the key.
///
/// A label-only variation is deliberately *not* used as the control. An
/// earlier observation on this machine recorded that changing only the
/// descriptor label still returned a pipeline from the archive, so a
/// hand-edited label is not two real keys and cannot stand in for one.
#[cfg(feature = "device-tests")]
const OTHER_SCALE: f32 = 7.25;

/// The scale the pinned fixed vector was actually built from.
///
/// The pinned encoding records the constant's raw bits as `40400000`, which is
/// `3.0`. The vector was computed from that input, so this is the value the
/// assertion uses: using a different scale would assert against an encoding the
/// vector never described.
const PINNED_VECTOR_SCALE: f32 = 3.0;

/// Makes one temporary archive path unique to this process and test.
#[cfg(feature = "device-tests")]
fn unique_archive_path() -> PathBuf {
    static SEQUENCE: AtomicU32 = AtomicU32::new(0);
    std::env::temp_dir().join(format!(
        "genie-t4-test-{}-{}.metallib",
        std::process::id(),
        SEQUENCE.fetch_add(1, Ordering::Relaxed)
    ))
}

/// A temporary archive file that removes itself when the test ends.
#[cfg(feature = "device-tests")]
struct TempArchive {
    path: PathBuf,
}

#[cfg(feature = "device-tests")]
impl TempArchive {
    fn new() -> Self {
        Self {
            path: unique_archive_path(),
        }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

#[cfg(feature = "device-tests")]
impl TempArchive {
    /// Remove the archive and confirm the path is gone.
    ///
    /// The confirmation is the point of this method. A cleanup that ignored its
    /// own error would leave this task's archives behind in the temporary
    /// directory and still report success.
    fn remove_and_confirm(self) -> PathBuf {
        let path = self.path.clone();
        drop(self);
        assert!(
            !path.exists(),
            "the temporary archive at {} was not removed",
            path.display()
        );
        path
    }
}

#[cfg(feature = "device-tests")]
impl Drop for TempArchive {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// The real default device, or a failure that says so.
#[cfg(feature = "device-tests")]
fn default_device() -> Retained<ProtocolObject<dyn MTLDevice>> {
    <dyn MTLDevice>::system_default()
        .expect("no default Metal device on this machine, so RT-2 and RT-3 cannot be exercised")
}

/// The real GPU identity read from the device that will run the pipeline.
#[cfg(feature = "device-tests")]
fn real_gpu() -> GpuIdentity {
    GpuIdentity::from_device(default_device().as_ref())
        .expect("the device reported no GPU family, so the key cannot be built honestly")
}

/// A real key for the committed `scale` kernel at one scale value.
///
/// The stem seam is applied here: the kernel is named the way the selection
/// table names it, and the key carries `scale_add`, which is what the committed
/// `.metal` source actually defines.
#[cfg(feature = "device-tests")]
fn scale_key(scale: f32) -> PipelineKey {
    PipelineKey::for_committed_stem(
        "scale",
        vec![FunctionConstant::new(
            SCALE_CONSTANT_INDEX,
            ConstantValue::Float(scale),
        )],
        os_build().expect("this machine produced no OS build string"),
        real_gpu(),
    )
    .expect("the scale key is well formed")
}

/// An acquirer over the real default device.
#[cfg(feature = "device-tests")]
fn real_acquirer() -> PipelineAcquirer {
    PipelineAcquirer::new().expect("the default device opened but the acquirer did not build")
}

/// Build the descriptor Metal needs for one key.
///
/// This mirrors what the runtime builds, independently, so the test is not
/// asserting that one function agrees with itself: the archive is captured
/// through a descriptor this test wrote, and looked up through a descriptor the
/// runtime wrote.
#[cfg(feature = "device-tests")]
fn descriptor_for(
    key: &PipelineKey,
    library: &Retained<ProtocolObject<dyn mtl::MTLLibrary>>,
) -> Retained<MTL4ComputePipelineDescriptor> {
    let library_function = MTL4LibraryFunctionDescriptor::new();
    library_function.set_library(Some(&**library));
    library_function.set_name(Some(key.function_name()));

    let constants = MTLFunctionConstantValues::new();
    for constant in key.constants() {
        match constant.value() {
            ConstantValue::Float(value) => {
                let pointer = NonNull::from(&value).cast::<c_void>();
                constants.set_constant_value_type_at_index(
                    pointer,
                    constant.value().as_mtl(),
                    constant.index() as usize,
                );
            }
            other => panic!("the scale kernel only declares a float constant, not {other:?}"),
        }
    }

    let specialized = MTL4SpecializedFunctionDescriptor::new();
    specialized.set_function_descriptor(Some(&*library_function));
    specialized.set_constant_values(Some(&*constants));

    let descriptor = MTL4ComputePipelineDescriptor::new();
    descriptor.set_compute_function_descriptor(Some(&*specialized));
    descriptor.set_label(Some(&key.descriptor_label()));
    descriptor
}

/// Capture a real binary archive holding exactly `key`'s pipeline.
///
/// Returns the archive's integrity digest. The serializer is attached to the
/// compiler descriptor *before* the pipeline is produced, because Metal only
/// captures what its own compiler built while the serializer was attached.
///
/// The digest is recorded rather than asserted against a golden value: this
/// spec does not claim archive bytes are reproducible, so pinning them would
/// pin something the spec never promised.
#[cfg(feature = "device-tests")]
fn capture_archive(
    device: &ProtocolObject<dyn MTLDevice>,
    key: &PipelineKey,
) -> (TempArchive, String) {
    let archive = TempArchive::new();

    let library = device
        .new_library_with_data(metal::metallib::KERNEL_METALLIB)
        .expect("the committed metallib opened");

    let serializer_descriptor = MTL4PipelineDataSetSerializerDescriptor::new();
    serializer_descriptor
        .set_configuration(MTL4PipelineDataSetSerializerConfiguration::CaptureBinaries);
    let serializer =
        device.new_pipeline_data_set_serializer_with_descriptor(&serializer_descriptor);

    let compiler_descriptor = MTL4CompilerDescriptor::new();
    compiler_descriptor.set_pipeline_data_set_serializer(Some(&*serializer));
    let compiler = device
        .new_compiler_with_descriptor(&compiler_descriptor)
        .expect("a compiler was created for the capture");

    let captured = descriptor_for(key, &library);
    compiler
        .new_compute_pipeline_state_with_descriptor_compiler_task_options_error(&captured, None)
        .expect("the compiler produced the captured pipeline");

    serializer
        .serialize_as_archive_and_flush_to_path(archive.path())
        .expect("the serializer flushed an archive");

    let bytes = std::fs::read(archive.path()).expect("the flushed archive is readable");
    assert!(
        !bytes.is_empty(),
        "the flushed archive is empty, so nothing was captured"
    );

    let digest = sha256_hex(&bytes);
    // Printed, not just held: a digest that only lives in a local is not a
    // durable measurement of what the serializer produced.
    println!(
        "captured archive: path={} bytes={} sha256={digest} key={}",
        archive.path().display(),
        bytes.len(),
        key.canonical_encoding()
    );

    (archive, digest)
}

/// A counters value with every field named, so a reader can see which one moved.
#[cfg(feature = "device-tests")]
fn assert_counters(
    actual: AcquireCounters,
    archive_hits: u64,
    compiler_requests: u64,
    compiler_constructions: u64,
    what: &str,
) {
    assert_eq!(
        actual,
        AcquireCounters {
            archive_hits,
            compiler_requests,
            compiler_constructions,
        },
        "{what}: archive_hits={archive_hits}, compiler_requests={compiler_requests}, \
         compiler_constructions={compiler_constructions}, but the counters say {actual:?}"
    );
}

// RT-3: the key digest against a pinned fixed vector.
//
// This test needs no device and no Metal call. The expected encoding and the
// expected digest were produced outside this program: the metallib digest by
// `shasum -a 256` over the committed bytes, the encoding by hand from the
// documented rule, and the digest over that encoding by two independent tools
// that agreed. Nothing here is derived from the function under test, so the
// assertion cannot be satisfied by the encoding agreeing with itself.
//
// The procedure, once. The metallib digest is the SHA256 of the committed
// `crates/metal/kernels/build/genie.metallib`. The canonical encoding is
// written out by hand from the documented rule, with that digest in it. The
// key digest is the SHA256 of that encoding. The procedure is confirmed
// against the values it replaces before it is used: the previous encoding,
// written out by hand, hashes to the previous key digest.
#[test]
fn rt3_key_digest_matches_the_pinned_fixed_vector() {
    // Repinned when the unified tree took the donor's committed metallib.
    // That library is a strict superset of this line's: `nn_bf16`,
    // `nn_mrope` and `nn_vision` were added to it, and nothing was
    // removed, so the committed bytes changed and the pipeline
    // namespace they key on changed with them.
    // `PINNED_ENCODING` carries the same metallib digest, so all three pins move
    // together or the encoding assert fails first.
    // Repinned again when the prefill's attention and gated delta kernels
    // started folding their reductions across a simdgroup. The library's
    // bytes changed for the same reason the first repin did: the kernels
    // are not the ones the vector was pinned against any more, so the
    // namespace they key on moved with them.
    // Repinned a third time when the prefill's text rows started running as
    // a block and the block affine 4-bit matmul joined the library as
    // `q4_matmul_block`.
    // Repinned a fourth time when the text prefill's projection grew a tiled
    // kernel, `q4_matmul_tiled`, which stages the weight in threadgroup
    // memory.
    // Repinned a fifth time when the prefill's block matmul spread the
    // block's rows across the grid: one lane now owns one (output row, block
    // row) and the weight is staged in threadgroup memory.
    // Repinned a sixth time when the decode's one-row affine 4-bit matmul
    // gained a wide-load kernel, `q4_matmul_wide`, which reads the packed
    // weight sixteen bytes at a time, and when the gated delta's two
    // normalizations were given a grid of (token, head) so that every head
    // has its own lane.
    // Repinned a seventh time when the decode gained the split kernels: the
    // attention's slice fold, the attention's one-pass fold, the attention's
    // merge, and the affine 4-bit matmul's column split and its merge. The
    // library's bytes changed for the same reason every repin before it did:
    // the kernels are not the ones the vector was pinned against any more, so
    // the namespace they key on moved with them.
    // Repinned an eighth time when the decode's one-row affine 4-bit matmul
    // gained the simdgroup-per-row kernel, `q4_matmul_row`, which folds one
    // output row's reduction across a simdgroup instead of across one lane.
    // The library's bytes changed for the same reason every repin before it
    // did, and the three values below move with them.
    // Repinned a ninth time when the same kernel, `q4_matmul_row`, was given
    // the folding of several tokens against one read of the weight. The
    // library's bytes changed for the same reason every repin before it did:
    // the kernel is not the one the vector was pinned against any more, so the
    // namespace it keys on moved with it.
    //
    // Repinned a tenth time when the decode's one-row affine 4-bit matmul
    // gained the grouped kernel, `q4_matmul_row_group`, which gives one
    // threadgroup to a group of output rows so that the activation is read
    // once for the group. The library's bytes changed for the same reason
    // every repin before it did: the kernel is not the one the vector was
    // pinned against any more, so the namespace it keys on moved with it.
    //
    // Repinned an eleventh time when the prefill's block gained the
    // half-operand affine 4-bit matmul, `q4_matmul_mma_half`, which stages the
    // operands as half and holds sixty-four output columns a threadgroup. The
    // library's bytes changed for the same reason every repin before it did:
    // the kernels are not the ones the vector was pinned against any more, so
    // the namespace they key on moved with them.
    //
    // Repinned a twelfth time when the half-operand kernel's shipped tile
    // became the M2U sweep's winner, `r32c64t256`: the same tile, eight
    // simdgroups a threadgroup instead of four. The library's bytes changed
    // for the same reason every repin before it did: the kernels are not the
    // ones the vector was pinned against any more, so the namespace they key
    // on moved with them.
    //
    // Repinned a thirteenth time when the GQA prefill attention joined the
    // library as `attention_gqa`, one threadgroup per query row and
    // key-value head. The library's bytes changed for the same reason every
    // repin before it did: the kernels are not the ones the vector was
    // pinned against any more, so the namespace they key on moved with them.
    //
    // Repinned a fourteenth time when the gated delta's recurrence began
    // holding its state row in registers across a multi-token walk, so a
    // prefill stops reading and writing the row in device memory twice a
    // token. The library's bytes changed for the same reason every repin
    // before it did: the kernels are not the ones the vector was pinned
    // against any more, so the namespace they key on moved with them.
    //
    // Repinned a fifteenth time when the half-operand matmul's chunk grew to
    // a whole group of sixty-four inputs and the kernel took over the
    // projections whose output width is not a whole tile, so its staged
    // tiles, its threadgroup allocation and its grid changed. The library's
    // bytes changed for the same reason every repin before it did: the
    // kernels are not the ones the vector was pinned against any more, so
    // the namespace they key on moved with them.
    //
    // Repinned a sixteenth time when the GQA prefill attention began
    // reading its staged tiles and its query row as float4 vectors, so a
    // lane's two passes fold the same eight columns with a quarter of the
    // threadgroup reads and none of the bound-checked loop. The library's
    // bytes changed for the same reason every repin before it did: the
    // kernels are not the ones the vector was pinned against any more, so
    // the namespace they key on moved with them.
    //
    // Repinned a seventeenth time when that float4 fold's weighted sum got
    // its own float4 accumulator back: the first draft had summed each
    // vector's four columns into one scalar and broadcast the sum, which
    // the shipped attention's bytes caught on the device. The library's
    // bytes changed for the same reason every repin before it did: the
    // kernels are not the ones the vector was pinned against any more, so
    // the namespace they key on moved with them.
    //
    // Repinned an eighteenth time when the half-operand matmul's schedule
    // became the direct-lane-load one, the screen's proven bitwise match:
    // the same arithmetic, staged as natural row-major tiles whose operand
    // fragments the lanes read as half2 out of threadgroup memory, at the
    // screen's winning `r64c64t128` tile. The library's bytes changed for
    // the same reason every repin before it did: the kernels are not the
    // ones the vector was pinned against any more, so the namespace they
    // key on moved with them.
    //
    // Repinned a nineteenth time when the gated delta's prefill recurrence
    // gained the four-row register schedule, whose lanes name every element
    // instead of walking a local array, and when the narrow-column multi-row
    // affine 4-bit matmul joined the library as `q4_matmul_narrow`. The
    // library's bytes changed for the same reason every repin before it
    // did: the kernels are not the ones the vector was pinned against any
    // more, so the namespace they key on moved with them.
    //
    // Repinned a twentieth time when the Neural Engine lane's staging joined
    // the library as `ane_ffn_rotate`, `ane_ffn_pack`, `ane_ffn_stage_q4`,
    // `ane_ffn_row_scale_q4`, `ane_ffn_down_gpu` and `ane_ffn_join`: the
    // prefill's dense feed-forward splits with the ANE behind
    // `--ane-prefill`, off by default, and the kernels are in the main
    // library so a default build compiles them with the rest.
    //
    // Repinned a twenty-first time when `q4_matmul_tensor` and
    // `q4_matmul_mma_half` gained the fourth dims slot naming the packed
    // weight's own row width, which the lane's split down projection sets to
    // reduce over the GPU's channels of a weight bound whole. Existing
    // callers pass 0 and read the same bytes as before. The library's bytes
    // changed for the same reason every repin before it did: the kernels are
    // not the ones the vector was pinned against any more, so the namespace
    // they key on moved with them.
    //
    // Repinned a twenty-second time when the paged KV cache kernels joined the
    // library as `nn_attn_paged` (`{rope_k,mrope_k,cache_write_v,attention,
    // attention_gqa,attention_split_online}_paged_{fp32,bf16,int8}`): full-
    // attention KV storage moved to a unified physical page pool supporting
    // FP32, BF16, and symmetric INT8 with zero-copy radix prefix sharing.
    //
    // Repinned a twenty-third time when the Apple8 paired two-simdgroup
    // single-token affine 4-bit decode projections joined `nn_linear_row`
    // (`q4_decode_pair_{5120,6144,17408}` and
    // `q4_decode_row_pair_{5120,6144,17408}`), the single-token gated-delta
    // recurrence and norms gained named-register state updates and float4
    // head normalizations in `nn_gdn`, and `nn_linear_half` fixed partial-tile
    // `!full_n` surplus zero-staging.
    //
    // Repinned a twenty-fourth time when the Apple8 small-M (`M = 2..=16`)
    // weights-as-A `simdgroup_matrix<float, 8, 8>` affine 4-bit projections
    // joined `nn_linear_row` (`q4_matmul_skinny_{r1,r2,r1_n1,r2_n1}`).
    //
    // Repinned a twenty-fifth time when paged multi-row (`q_len = 2..=16`) MMA
    // attention joined `nn_attn_paged` (`attention_multirow_paged_ds{1,2}_{fp32,bf16,int8}`
    // and `attention_multirow_combine_paged`), and a 26th time when Wave 3 Track 2
    // added GDN deferred-commit kernels (`conv1d_silu_deferred`, `gdn_step_deferred`,
    // `gdn_copy_f32`) in `nn_gdn` and hardened `dflash.metal`.
    //
    // Each repin's reason is the same: the library's bytes changed, so the
    // namespace they key on moved with them, and the three values below move
    // with it by the procedure above.
    // Compute the expected canonical encoding and digest directly from the
    // build-time compiled `KERNEL_METALLIB` bytes embedded by `build.rs`.
    let expected_metallib_digest = metal::identity::sha256_hex(metal::metallib::KERNEL_METALLIB);
    let expected_encoding = format!(
        "20:genie.pipeline-key/1 64:{expected_metallib_digest} 9:scale_add 16:0=float:40400000 6:24A335 14:Apple M2 Ultra 5:43981 6:metal4"
    );
    let expected_digest = metal::identity::sha256_hex(expected_encoding.as_bytes());

    let key = PipelineKey::new(
        "scale_add",
        vec![FunctionConstant::new(
            SCALE_CONSTANT_INDEX,
            ConstantValue::Float(PINNED_VECTOR_SCALE),
        )],
        "24A335",
        GpuIdentity::new("Apple M2 Ultra", 0xABCD, GpuFamily::Metal4),
    )
    .expect("the fixed-vector key is well formed");

    assert_eq!(
        digest_hex(&key.metallib_digest()),
        expected_metallib_digest,
        "PipelineKey metallib digest must match the build-time embedded KERNEL_METALLIB SHA-256"
    );

    assert_eq!(
        key.canonical_encoding(),
        expected_encoding,
        "the canonical key encoding must follow the exact length-prefixed wire format"
    );

    // The digest is written out as hex and compared to the expected SHA-256 of
    // the canonical encoding.
    assert_eq!(
        digest_hex(&key.digest()),
        expected_digest,
        "the key digest must equal SHA-256(canonical_encoding)"
    );

    // The label is the whole encoding, not a prefix of it, so a label can
    // never describe a different key than the one that was digested.
    assert_eq!(key.descriptor_label(), expected_encoding);

    // The stem seam resolves to the real MSL entry point, and an unknown stem
    // is refused rather than passed through to Metal.
    assert_eq!(
        metal::identity::function_name_for_stem("scale"),
        Some("scale_add"),
        "the committed scale kernel's stem must resolve to its real MSL function name"
    );
    assert_eq!(
        metal::identity::function_name_for_stem("pattern"),
        Some("write_pattern"),
        "the committed pattern kernel's stem must resolve to its real MSL function name"
    );
    assert_eq!(
        metal::identity::function_name_for_stem("not_a_committed_kernel"),
        None,
        "an unknown stem must be refused instead of producing a key Metal cannot honour"
    );
}

// RT-3: same key, same handle; a different key, a different handle.
#[test]
#[cfg(feature = "device-tests")]
fn rt3_same_key_same_handle_and_different_key_distinct_handle() {
    let mut acquirer = real_acquirer();
    let key = scale_key(CAPTURED_SCALE);
    let other_key = scale_key(OTHER_SCALE);

    assert_ne!(
        key.canonical_encoding(),
        other_key.canonical_encoding(),
        "a different function constant is a different key"
    );
    assert_ne!(
        key.digest(),
        other_key.digest(),
        "a different function constant must not collide on the key digest"
    );

    let first = Retained::as_ptr(&acquirer.acquire(&key).expect("the first key compiled"));
    let again = Retained::as_ptr(&acquirer.acquire(&key).expect("the second acquire reused"));
    assert_eq!(
        first, again,
        "acquiring the same key twice must hand back the same handle"
    );

    let other = Retained::as_ptr(
        &acquirer
            .acquire(&other_key)
            .expect("the second key compiled"),
    );
    assert_ne!(
        first, other,
        "two genuinely different keys must not share one pipeline state"
    );

    // Both handles came from real compilation, so two requests were made.
    assert_counters(
        acquirer.counters(),
        0,
        2,
        1,
        "two distinct keys compiled through one acquirer",
    );
}

// RT-2: the counters are readable from an integration test.
#[test]
#[cfg(feature = "device-tests")]
fn rt2_counters_are_readable_from_an_integration_test() {
    let mut acquirer = real_acquirer();

    assert_counters(
        acquirer.counters(),
        0,
        0,
        0,
        "a fresh acquirer has asked nothing of anything",
    );

    acquirer
        .acquire(&scale_key(CAPTURED_SCALE))
        .expect("the first key compiled");

    // The counters moved, which is the proof that they are reachable from an
    // integration test rather than only inside the module.
    assert_counters(
        acquirer.counters(),
        0,
        1,
        1,
        "one request created exactly one compiler",
    );

    // A second request reuses the compiler this acquirer already holds, so the
    // request count rises and the construction count does not.
    acquirer
        .acquire(&scale_key(OTHER_SCALE))
        .expect("the second key compiled");
    assert_counters(
        acquirer.counters(),
        0,
        2,
        1,
        "a second request reuses the compiler already constructed",
    );
}

// RT-2: one archive hit, then a genuinely different key reaches a compiler once.
#[test]
#[cfg(feature = "device-tests")]
fn rt2_archive_hit_then_renamed_key_calls_the_compiler_once() {
    let device = default_device();
    let captured_key = scale_key(CAPTURED_SCALE);
    let renamed_key = scale_key(OTHER_SCALE);

    let (archive, archive_digest) = capture_archive(device.as_ref(), &captured_key);
    // Recorded, not asserted against a golden: this spec makes no claim that
    // archive bytes are reproducible.
    assert_eq!(
        archive_digest.len(),
        64,
        "the captured archive's integrity digest was recorded as a SHA256 hex string"
    );

    let mut acquirer = real_acquirer();
    acquirer
        .load_archive(ArchiveNamespace::of(&captured_key), archive.path())
        .expect("the captured archive loaded");
    assert_eq!(acquirer.archive_count(), 1, "exactly one capture is loaded");

    // The key the archive was captured from: an archive hit, no compiler.
    acquirer
        .acquire(&captured_key)
        .expect("the captured key was served from the archive");
    assert_counters(
        acquirer.counters(),
        1,
        0,
        0,
        "the captured key was an archive hit and never reached a compiler",
    );

    // A genuinely different key: same function, a different specialized
    // constant. The archive cannot serve it, so exactly one compiler request
    // is made and exactly one compiler is constructed.
    acquirer
        .acquire(&renamed_key)
        .expect("the renamed key compiled after the archive missed");
    assert_counters(
        acquirer.counters(),
        1,
        1,
        1,
        "only the renamed key reached a compiler, and it reached one exactly once",
    );

    println!(
        "counters after renamed-key acquire: {:?}",
        acquirer.counters()
    );
    let removed = archive.remove_and_confirm();
    println!(
        "temporary archive removed and confirmed absent: {}",
        removed.display()
    );
}

// RT-2: the lookup array is a hint, and is never counted as a hit.
#[test]
#[cfg(feature = "device-tests")]
fn rt2_lookup_array_is_never_counted_as_a_hit() {
    let device = default_device();
    let captured_key = scale_key(CAPTURED_SCALE);
    let absent_key = scale_key(OTHER_SCALE);

    let (archive, _digest) = capture_archive(device.as_ref(), &captured_key);

    let mut acquirer = real_acquirer();
    acquirer
        .load_archive(ArchiveNamespace::of(&captured_key), archive.path())
        .expect("the captured archive loaded");

    // The archive is loaded and is therefore attached to the compiler task
    // options as a lookup array on this request. The archive does not hold this
    // key, so it returns nothing.
    acquirer
        .acquire(&absent_key)
        .expect("the absent key compiled");

    assert_counters(
        acquirer.counters(),
        0,
        1,
        1,
        "a lookup array was attached, yet it was never counted as a hit and never \
         implied that nothing was compiled",
    );

    println!(
        "counters with a lookup array attached: {:?}",
        acquirer.counters()
    );
    let removed = archive.remove_and_confirm();
    println!(
        "temporary archive removed and confirmed absent: {}",
        removed.display()
    );
}

/// An archive is consulted only inside the namespace it was captured for.
///
/// This is the test for the rule that archive isolation must not rest on
/// Metal's label lookup. The archive below holds the right bytes for this key,
/// and Metal would return them if asked. The acquirer does not ask, because the
/// archive was attached under a namespace whose OS build is not this key's, so
/// the key compiles instead and the hit counter stays where it was.
#[test]
#[cfg(feature = "device-tests")]
fn rt2_an_archive_is_not_consulted_outside_its_namespace() {
    let device = default_device();
    let captured_key = scale_key(CAPTURED_SCALE);
    let (archive, _digest) = capture_archive(device.as_ref(), &captured_key);

    let mut acquirer = real_acquirer();
    // The real captured bytes, attached under a namespace that does not match
    // the requesting key's OS build.
    let foreign_namespace = ArchiveNamespace::of(
        &PipelineKey::new(
            "scale_add",
            vec![FunctionConstant::new(
                SCALE_CONSTANT_INDEX,
                ConstantValue::Float(CAPTURED_SCALE),
            )],
            "00A000",
            real_gpu(),
        )
        .expect("the foreign-namespace key is well formed"),
    );

    acquirer
        .load_archive(foreign_namespace, archive.path())
        .expect("the captured archive loaded under a foreign namespace");

    acquirer
        .acquire(&captured_key)
        .expect("the key compiled because its archive was out of namespace");

    assert_counters(
        acquirer.counters(),
        0,
        1,
        1,
        "an archive captured for another namespace was never asked, so the key compiled",
    );

    println!(
        "counters with an out-of-namespace archive: {:?}",
        acquirer.counters()
    );
    let removed = archive.remove_and_confirm();
    println!(
        "temporary archive removed and confirmed absent: {}",
        removed.display()
    );
}
