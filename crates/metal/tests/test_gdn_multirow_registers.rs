//! The four-row register schedule's bitwise contract for `gdn_step`.
//!
//! The prefill recurrence used to hold its lane's state elements in a local
//! array, and Metal kept that array in thread-local memory: every token paid
//! a stack load and a stack store per element, on every row of every layer.
//! The four-row schedule names every element instead — sixteen explicit
//! registers, four rows a simdgroup, four simdgroups a threadgroup — so the
//! array and its spill are gone.
//!
//! The contract this file pins is **bitwise**: the schedule must leave the
//! state and write the outputs the one-simdgroup dispatch it replaced
//! leaves and writes, to the last bit, at every shape a prefill dispatches.
//! The comparison runs the committed library against the frozen metallib
//! this schedule was cut from, on the same device with the same inputs, so
//! the pin does not depend on any host model agreeing with itself.
//!
//! The frozen library's bytes are the committed `genie.metallib` of
//! `887762b8`, whose digest the RT-3 fixed vector of that revision pinned as
//! `31c170a1...`; the fixture below is those bytes. A schedule change that
//! reordered a fold, renamed a lane's columns, or widened a `simd_sum`'s
//! tree breaks the equality, and the equality is the gate.
//!
//! # Device required
//!
//! These dispatch on the real default Metal device, so they need a machine
//! with one.

mod common;

use common::{GpuSeconds, RawLibrary};
use metal::identity::sha256_hex;
use metal::metallib::KERNEL_METALLIB;
use metal::nn::{encode_gdn_step, Device, GdnStepShape, GpuError};

/// The frozen `887762b8` library: the committed metallib whose recurrence
/// dispatch the four-row schedule replaced.
const GOLDEN: &[u8] = include_bytes!("fixtures/genie-887762b8.metallib");

/// The digest the frozen library's bytes must carry.
///
/// The value is the metallib digest the RT-3 fixed vector pinned at
/// `887762b8`, so a fixture that is not those bytes fails here before any
/// comparison can run against the wrong library.
const GOLDEN_DIGEST: &str = "31c170a1dedea9a3f1d7463da7b8734831a702ed630bc9f19df4250467f61a27";

/// The kernels the committed side of the comparisons needs.
const KERNELS: &[&str] = &["gdn_step"];

/// A guard value whose bit pattern no arithmetic of this kernel produces.
fn guard() -> f32 {
    f32::from_bits(0x4cf1_2345)
}

/// A deterministic set of values in the range the recurrence spans.
fn values(count: usize, seed: u64) -> Vec<f32> {
    let mut state = seed | 1;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (((state >> 33) as f32 / 2_147_483_648.0) - 0.5) * 2.0
        })
        .collect()
}

fn bytes_of_f32(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// One recurrence's inputs, deterministic in the shape.
struct Inputs {
    conv: Vec<f32>,
    g: Vec<f32>,
    beta: Vec<f32>,
    initial: Vec<f32>,
}

impl Inputs {
    #[allow(clippy::too_many_arguments)]
    fn new(
        tokens: usize,
        value_heads: usize,
        value_dim: usize,
        state_width: usize,
        key_heads: usize,
    ) -> Self {
        let key_total = key_heads * state_width;
        let value_total = value_heads * value_dim;
        Self {
            conv: values(tokens * (2 * key_total + value_total), 17),
            g: values(tokens * value_heads, 19),
            beta: values(tokens * value_heads, 23),
            initial: values(value_heads * value_dim * state_width, 29),
        }
    }
}

/// Whether two buffers agree bit for bit.
fn agree(left: &[u8], right: &[u8]) -> bool {
    left.len() == right.len() && left == right
}

/// Whether a guarded buffer's first and last rows still hold the guard.
fn guards_hold(guarded: &[u8], rows: usize, width: usize) -> bool {
    let stride = width * 4;
    let guards = guard().to_le_bytes();
    guarded[..stride]
        .as_chunks::<4>()
        .0
        .iter()
        .all(|chunk| *chunk == guards)
        && guarded[(rows + 1) * stride..]
            .as_chunks::<4>()
            .0
            .iter()
            .all(|chunk| *chunk == guards)
}

/// A guarded state buffer's bytes: the guard, the initial state, the guard.
fn guarded_state(initial: &[f32], state_rows: usize, state_width: usize) -> Vec<u8> {
    let mut guarded = vec![guard(); (state_rows + 2) * state_width];
    guarded[state_width..state_width + initial.len()].copy_from_slice(initial);
    bytes_of_f32(&guarded)
}

/// A guarded output buffer's bytes: every row the guard.
fn guarded_out(tokens: usize, value_heads: usize, value_dim: usize) -> Vec<u8> {
    bytes_of_f32(&vec![guard(); (tokens + 2) * value_heads * value_dim])
}

/// What one dispatch left in the guarded state and output.
struct Run {
    state: Vec<u8>,
    out: Vec<u8>,
}

/// The frozen library's digest is the one the pin names.
#[test]
fn the_frozen_library_is_the_bytes_the_pin_names() {
    assert_eq!(
        sha256_hex(GOLDEN),
        GOLDEN_DIGEST,
        "the fixture's bytes are not the metallib the RT-3 pin of 887762b8 named, so the \
         frozen side of these comparisons is not the library it claims to be"
    );
}

/// The committed dispatch and the frozen dispatch leave the same bits at the
/// production shapes.
///
/// The three token counts are the prefill's own: the `2048 → 1` resident
/// run's 512-row chunks, its ragged 511-row landing, and the `47 → 128`
/// guard's 46-row prefill. All three take the four-row schedule at the
/// committed configuration — forty-eight value heads of one hundred and
/// twenty-eight rows over a one-hundred-and-twenty-eight-wide state — so
/// each comparison is the schedule against the dispatch it replaced.
#[test]
fn the_four_row_schedule_matches_the_frozen_library_bit_for_bit() -> Result<(), GpuError> {
    let device = Device::open(KERNELS)?;
    let golden = RawLibrary::open(GOLDEN, "gdn_step");
    for tokens in [512usize, 511, 46] {
        let (value_heads, value_dim, state_width, key_heads) = (48usize, 128, 128, 16);
        let shape = GdnStepShape::new(
            tokens,
            value_heads,
            value_dim,
            state_width,
            key_heads,
            key_heads * state_width,
        )?;
        assert!(
            shape.multirow_serves(),
            "the {tokens}-token shape must take the four-row schedule, or this pin pins nothing"
        );
        let input = Inputs::new(tokens, value_heads, value_dim, state_width, key_heads);

        let committed = committed_run(&device, shape, &input)?;
        let frozen = frozen_run(&device, &golden, shape, &input);
        let state_rows = value_heads * value_dim;
        let out_width = value_heads * value_dim;

        assert!(
            agree(&committed.state, &frozen.state),
            "the four-row schedule's state at {tokens} tokens differs in a bit from the frozen \
             library's, so the recurrence moved"
        );
        assert!(
            agree(&committed.out, &frozen.out),
            "the four-row schedule's outputs at {tokens} tokens differ in a bit from the frozen \
             library's, so the recurrence moved"
        );
        assert!(
            guards_hold(&committed.state, state_rows, state_width)
                && guards_hold(&frozen.state, state_rows, state_width),
            "a state store landed outside the rows the recurrence owns at {tokens} tokens"
        );
        assert!(
            guards_hold(&committed.out, tokens, out_width)
                && guards_hold(&frozen.out, tokens, out_width),
            "an output store landed outside the rows the recurrence owns at {tokens} tokens"
        );
    }
    Ok(())
}

/// The shapes the schedule must not take run the frozen library's own path,
/// bit for bit.
///
/// A decode is one token, and a narrower state is a width the lanes cannot
/// name one element at a time; both keep the committed dispatch the shipped
/// library ran. Their arithmetic must not have moved with the file's bytes.
#[test]
fn the_untouched_paths_still_match_the_frozen_library() -> Result<(), GpuError> {
    let device = Device::open(KERNELS)?;
    let golden = RawLibrary::open(GOLDEN, "gdn_step");
    for (tokens, value_heads, value_dim, state_width, key_heads) in [
        (1usize, 48, 128, 128, 16),
        (3, 6, 4, 64, 3),
        (4, 3, 2, 96, 3),
    ] {
        let shape = GdnStepShape::new(
            tokens,
            value_heads,
            value_dim,
            state_width,
            key_heads,
            key_heads * state_width,
        )?;
        assert!(
            !shape.multirow_serves(),
            "the {tokens}-token {state_width}-wide shape must keep the one-simdgroup dispatch"
        );
        let input = Inputs::new(tokens, value_heads, value_dim, state_width, key_heads);
        let committed = committed_run(&device, shape, &input)?;
        let frozen = frozen_run(&device, &golden, shape, &input);
        assert!(
            agree(&committed.state, &frozen.state) && agree(&committed.out, &frozen.out),
            "the one-simdgroup dispatch at {tokens} tokens and width {state_width} differs in a \
             bit from the frozen library's, so an untouched path moved"
        );
    }
    Ok(())
}

/// The four-row schedule is quicker than the dispatch it replaced.
///
/// The schedule exists because the array spilled: a prefill paid a stack
/// load and a stack store per element per token, and read its `q` and `k`
/// once per row instead of once per four rows. This pin holds the schedule
/// to that on the running device, with the same inputs dispatched through
/// both libraries and the GPU's own timestamps for the answer.
#[test]
fn the_four_row_schedule_speeds_the_prefill_up() -> Result<(), GpuError> {
    let device = Device::open(KERNELS)?;
    let committed = RawLibrary::open(KERNEL_METALLIB, "gdn_step");
    let golden = RawLibrary::open(GOLDEN, "gdn_step");
    let (tokens, value_heads, value_dim, state_width, key_heads) = (512usize, 48, 128, 128, 16);
    let shape = GdnStepShape::new(
        tokens,
        value_heads,
        value_dim,
        state_width,
        key_heads,
        key_heads * state_width,
    )?;
    assert!(shape.multirow_serves());
    let input = Inputs::new(tokens, value_heads, value_dim, state_width, key_heads);
    let state_rows = value_heads * value_dim;

    let args = [
        (5usize, u32x4_bytes(&shape.config())),
        (6, u32x4_bytes(&shape.config2())),
    ];
    let (groups_x, groups_y, committed_threads) = shape.dispatch_groups();
    assert_eq!(
        (groups_x, groups_y),
        (
            value_heads,
            value_dim / metal::nn::GDN_MULTIROW_ROWS_PER_GROUP
        ),
        "the four-row schedule's grid is not the one its constants describe"
    );

    // One upload each; the dispatches overwrite the state and the output,
    // and their timing does not depend on what they write.
    let committed_buffers = [
        device.buffer_from_bytes(&bytes_of_f32(&input.conv))?,
        device.buffer_from_bytes(&bytes_of_f32(&input.g))?,
        device.buffer_from_bytes(&bytes_of_f32(&input.beta))?,
        device.buffer_from_bytes(&guarded_state(&input.initial, state_rows, state_width))?,
        device.buffer_from_bytes(&guarded_out(tokens, value_heads, value_dim))?,
    ];
    let frozen_buffers = [
        device.buffer_from_bytes(&bytes_of_f32(&input.conv))?,
        device.buffer_from_bytes(&bytes_of_f32(&input.g))?,
        device.buffer_from_bytes(&bytes_of_f32(&input.beta))?,
        device.buffer_from_bytes(&guarded_state(&input.initial, state_rows, state_width))?,
        device.buffer_from_bytes(&guarded_out(tokens, value_heads, value_dim))?,
    ];

    let mut committed_times = Vec::new();
    let mut frozen_times = Vec::new();
    for rep in 0..31 {
        let committed_time = committed.dispatch_threadgroups(
            &[
                (&committed_buffers[0], 0),
                (&committed_buffers[1], 0),
                (&committed_buffers[2], 0),
                (&committed_buffers[3], state_width * 4),
                (&committed_buffers[4], value_heads * value_dim * 4),
            ],
            &args,
            groups_x,
            groups_y,
            committed_threads,
        );
        let frozen_time = golden.dispatch_threadgroups(
            &[
                (&frozen_buffers[0], 0),
                (&frozen_buffers[1], 0),
                (&frozen_buffers[2], 0),
                (&frozen_buffers[3], state_width * 4),
                (&frozen_buffers[4], value_heads * value_dim * 4),
            ],
            &args,
            state_rows,
            1,
            metal::nn::GDN_LANES,
        );
        // The first rep warms both pipelines; the rest measure.
        if rep > 0 {
            committed_times.push(committed_time.0);
            frozen_times.push(frozen_time.0);
        }
    }

    let committed = median(&committed_times);
    let frozen = median(&frozen_times);
    println!(
        "gdn_step prefill, {tokens} tokens: frozen one-simdgroup {:.3} ms, four-row schedule \
         {:.3} ms, speedup {:.2}x",
        frozen * 1e3,
        committed * 1e3,
        frozen / committed
    );
    assert!(
        committed < frozen / 1.5,
        "the four-row schedule took {:.3} ms against the frozen dispatch's {:.3} ms, which is \
         not the speedup the spill's removal pays for",
        committed * 1e3,
        frozen * 1e3
    );
    Ok(())
}

/// The committed library's dispatch for one shape, through the encoding
/// helper the engine calls, so the pin covers the dispatch the production
/// path makes.
fn committed_run(device: &Device, shape: GdnStepShape, input: &Inputs) -> Result<Run, GpuError> {
    let state_rows = shape.rows();
    let state_width = shape.state_width;
    let tokens = shape.tokens;
    let out_width = shape.value_heads * shape.value_dim;
    let state =
        device.buffer_from_bytes(&guarded_state(&input.initial, state_rows, state_width))?;
    let state_view = state.f32_rows(1, state_rows, state_width)?;
    let out = device.buffer_from_bytes(&guarded_out(tokens, shape.value_heads, shape.value_dim))?;
    let out_view = out.f32_rows(1, tokens, out_width)?;
    let conv = device.buffer_from_bytes(&bytes_of_f32(&input.conv))?;
    let g = device.buffer_from_bytes(&bytes_of_f32(&input.g))?;
    let beta = device.buffer_from_bytes(&bytes_of_f32(&input.beta))?;
    let encoder = device.encode()?;
    encode_gdn_step(&encoder, shape, &conv, &g, &beta, &state_view, &out_view)?;
    encoder.finish()?;
    Ok(Run {
        state: state.read_bytes(),
        out: out.read_bytes(),
    })
}

/// The frozen library's dispatch for one shape: the one-simdgroup grid the
/// shipped revision ran, one threadgroup per state row and one simdgroup
/// wide. The buffers are the device's own, and the frozen pipeline binds
/// them through the seam the module keeps for these pins.
fn frozen_run(device: &Device, golden: &RawLibrary, shape: GdnStepShape, input: &Inputs) -> Run {
    let state_rows = shape.rows();
    let state_width = shape.state_width;
    let tokens = shape.tokens;
    let state = device
        .buffer_from_bytes(&guarded_state(&input.initial, state_rows, state_width))
        .expect("the frozen side's state buffer uploaded");
    let out = device
        .buffer_from_bytes(&guarded_out(tokens, shape.value_heads, shape.value_dim))
        .expect("the frozen side's output buffer uploaded");
    let conv = device
        .buffer_from_bytes(&bytes_of_f32(&input.conv))
        .expect("the frozen side's convolution uploaded");
    let g = device
        .buffer_from_bytes(&bytes_of_f32(&input.g))
        .expect("the frozen side's gates uploaded");
    let beta = device
        .buffer_from_bytes(&bytes_of_f32(&input.beta))
        .expect("the frozen side's betas uploaded");
    golden.dispatch_threadgroups(
        &[
            (&conv, 0),
            (&g, 0),
            (&beta, 0),
            (&state, state_width * 4),
            (&out, shape.value_heads * shape.value_dim * 4),
        ],
        &[
            (5usize, u32x4_bytes(&shape.config())),
            (6, u32x4_bytes(&shape.config2())),
        ],
        state_rows,
        1,
        metal::nn::GDN_LANES,
    );
    Run {
        state: state.read_bytes(),
        out: out.read_bytes(),
    }
}

/// The little-endian bytes of one `uint4` argument slot.
fn u32x4_bytes(value: &[u32; 4]) -> Vec<u8> {
    value.iter().flat_map(|word| word.to_le_bytes()).collect()
}

/// The median of a sample of seconds.
fn median(times: &[f64]) -> f64 {
    let mut times = times.to_vec();
    times.sort_by(|a, b| a.partial_cmp(b).expect("the GPU times are numbers"));
    times[times.len() / 2]
}

/// The harness's own sanity: a dispatch whose GPU timestamps did not move
/// cannot have measured anything, and the committed library's own dispatch
/// is the one the timing pin measures.
#[test]
fn the_gpu_seconds_of_one_dispatch_are_positive() {
    let device = Device::open(KERNELS).expect("a Metal device");
    let committed = RawLibrary::open(KERNEL_METALLIB, "gdn_step");
    let (tokens, value_heads, value_dim, state_width, key_heads) = (2usize, 2, 128, 128, 1);
    let input = Inputs::new(tokens, value_heads, value_dim, state_width, key_heads);
    let shape = GdnStepShape::new(
        tokens,
        value_heads,
        value_dim,
        state_width,
        key_heads,
        key_heads * state_width,
    )
    .expect("the shape is one the kernel can serve");
    let state_rows = shape.rows();
    let buffers = [
        device
            .buffer_from_bytes(&bytes_of_f32(&input.conv))
            .expect("the convolution uploaded"),
        device
            .buffer_from_bytes(&bytes_of_f32(&input.g))
            .expect("the gates uploaded"),
        device
            .buffer_from_bytes(&bytes_of_f32(&input.beta))
            .expect("the betas uploaded"),
        device
            .buffer_from_bytes(&guarded_state(&input.initial, state_rows, state_width))
            .expect("the state uploaded"),
        device
            .buffer_from_bytes(&guarded_out(tokens, value_heads, value_dim))
            .expect("the output uploaded"),
    ];
    let time: GpuSeconds = committed.dispatch_threadgroups(
        &[
            (&buffers[0], 0),
            (&buffers[1], 0),
            (&buffers[2], 0),
            (&buffers[3], state_width * 4),
            (&buffers[4], value_heads * value_dim * 4),
        ],
        &[
            (5, u32x4_bytes(&shape.config())),
            (6, u32x4_bytes(&shape.config2())),
        ],
        state_rows,
        1,
        metal::nn::GDN_LANES,
    );
    assert!(
        time.0 > 0.0,
        "a dispatch reported no GPU time, so the timestamps this file compares with are dead"
    );
}
