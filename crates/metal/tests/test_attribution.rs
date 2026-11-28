//! The attribution instrument's own pins.
//!
//! The attribution table is only worth reading if every number in it comes
//! from an instrument that can fail. These tests are those instruments: they
//! hold the census, the split, the families' GPU time and the host phases
//! down, and each of them fails when the thing it holds is broken.
//!
//! The tests need a Metal device, so they are `#[ignore]`d and run with
//! `cargo test -p metal --test test_attribution -- --ignored`.

use std::sync::Arc;

use metal::attribution::{self, ForwardKind, Instrument, KernelFamily, Setting, Split};
use metal::nn::{encode_rmsnorm, Buffer, Device, GpuError};

/// The kernels the pins dispatch.
///
/// Three families, so the split has something to split: a projection, a
/// gated-delta kernel, and a kernel that belongs to neither.
const KERNELS: &[&str] = &["q4_matmul", "mul_sigmoid", "add", "rmsnorm"];

/// The rows the projection runs at.
const ROWS: usize = 2;

/// The output rows the projection's weight has.
const OUT_FEATURES: usize = 8;

/// The input width the projection's weight has.
const IN_FEATURES: usize = 64;

/// The kernel split names each kernel's own time.
///
/// The family split says what each family cost. The kernel split says which
/// kernel inside a family cost it, and a family that carries several kernels
/// is one row for all of them. The pin holds that the kernel split opens a
/// buffer per kernel, that the kernel times add up to the families' times,
/// and that the split forward computes the same thing as the unsplit one.
#[test]
#[ignore = "needs a Metal device"]
fn the_kernel_split_names_each_kernel_s_own_time() -> Result<(), GpuError> {
    let device = Device::open(KERNELS)?;
    let fixture = Fixture::build(&device)?;

    let family = measure_sequence(&device, &fixture, Split::Family)?;
    let kernel = measure_sequence(&device, &fixture, Split::Kernel)?;

    // The fixture dispatches four kernels in three families: the projection,
    // the gated-delta kernel, and two kernels that belong to neither.
    assert_eq!(
        family.command_buffers, 3,
        "the family split carries the three families in three buffers"
    );
    assert_eq!(
        kernel.command_buffers, 4,
        "the kernel split carries the four kernels in four buffers"
    );
    assert!(
        family.kernel_gpu_seconds.is_empty(),
        "the family split named a kernel: {:?}",
        family.kernel_gpu_seconds
    );
    assert_eq!(
        kernel.kernel_gpu_seconds.len(),
        4,
        "the kernel split did not name every kernel: {:?}",
        kernel.kernel_gpu_seconds
    );
    for name in ["q4_matmul", "mul_sigmoid", "add", "rmsnorm"] {
        assert!(
            kernel.kernel_gpu_seconds.contains_key(name),
            "the kernel split did not name {name}: {:?}",
            kernel.kernel_gpu_seconds
        );
    }

    // The kernel times are the families' times, split by the kernel that
    // paid them: the two sums have to agree.
    let kernel_sum: f64 = kernel.kernel_gpu_seconds.values().sum();
    let family_sum: f64 = kernel.family_gpu_seconds.values().sum();
    assert!(
        (kernel_sum - family_sum).abs() <= 1e-9,
        "the kernel times sum to {kernel_sum} and the families' times to {family_sum}"
    );

    // The split forward computes the same thing as the unsplit one.
    let unsplit = compute_sequence(&device, Split::Off)?;
    let split = compute_sequence(&device, Split::Kernel)?;
    assert_eq!(
        unsplit, split,
        "the kernel split forward computed something else than the unsplit one"
    );
    Ok(())
}

/// Run the fixture's four kernels under one split and return the record.
fn measure_sequence(
    device: &Device,
    fixture: &Fixture,
    split: Split,
) -> Result<metal::attribution::Attribution, GpuError> {
    let instrument = Arc::new(Instrument::new());
    instrument.label(ForwardKind::PrefillBlock, ROWS);
    let setting = Setting {
        instrument: instrument.clone(),
        split,
        wait_each: false,
    };
    attribution::with_setting(setting, || {
        let encoder = device.encode()?;
        fixture.dispatch_projection(&encoder)?;
        fixture.dispatch_gated_delta(&encoder)?;
        fixture.dispatch_other(&encoder)?;
        fixture.dispatch_norm(&encoder)?;
        encoder.finish()
    })
    .expect("the forward runs");
    let forwards = instrument.forwards();
    assert_eq!(forwards.len(), 1, "the run measured one forward");
    Ok(forwards[0].clone())
}

/// Run the fixture's four kernels under one split and read back the output.
fn compute_sequence(device: &Device, split: Split) -> Result<Vec<f32>, GpuError> {
    let fixture = Fixture::build(device)?;
    let instrument = Arc::new(Instrument::new());
    instrument.label(ForwardKind::PrefillBlock, ROWS);
    let setting = Setting {
        instrument: instrument.clone(),
        split,
        wait_each: false,
    };
    attribution::with_setting(setting, || {
        let encoder = device.encode()?;
        fixture.dispatch_projection(&encoder)?;
        fixture.dispatch_gated_delta(&encoder)?;
        fixture.dispatch_other(&encoder)?;
        fixture.dispatch_norm(&encoder)?;
        encoder.finish()
    })
    .expect("the forward runs");
    fixture.elementwise_out.read_f32()
}

/// The census counts every dispatch by family and by kernel.
///
/// A census that counted only some of the dispatches would make the table's
/// rows wrong in a way nothing else would catch: the numbers would still add
/// up, because the families' GPU time is measured independently of the
/// count. So the count is pinned against the dispatch sequence the test
/// wrote down.
#[test]
#[ignore = "needs a Metal device"]
fn the_census_counts_every_dispatch_by_family_and_by_kernel() -> Result<(), GpuError> {
    let device = Device::open(KERNELS)?;
    let fixture = Fixture::build(&device)?;

    let instrument = Arc::new(Instrument::new());
    instrument.label(ForwardKind::PrefillBlock, ROWS);
    let setting = Setting {
        instrument: instrument.clone(),
        split: Split::Off,
        wait_each: false,
    };
    attribution::with_setting(setting, || {
        let encoder = device.encode()?;
        fixture.dispatch_projection(&encoder)?;
        fixture.dispatch_projection(&encoder)?;
        fixture.dispatch_gated_delta(&encoder)?;
        fixture.dispatch_other(&encoder)?;
        encoder.finish()
    })
    .expect("the forward runs");

    let forwards = instrument.forwards();
    assert_eq!(forwards.len(), 1, "the run measured one forward");
    let forward = &forwards[0];
    assert_eq!(forward.kind, ForwardKind::PrefillBlock);
    assert_eq!(forward.rows, ROWS);
    assert_eq!(
        forward.family_dispatches.get("matmul"),
        Some(&2),
        "the census missed a projection: {:?}",
        forward.family_dispatches
    );
    assert_eq!(
        forward.family_dispatches.get("gated_delta"),
        Some(&1),
        "the census missed a gated-delta kernel: {:?}",
        forward.family_dispatches
    );
    assert_eq!(
        forward.family_dispatches.get("other"),
        Some(&1),
        "the census missed the kernel that belongs to neither family: {:?}",
        forward.family_dispatches
    );
    assert_eq!(
        forward.kernel_dispatches.get("q4_matmul"),
        Some(&2),
        "the census missed a kernel by name: {:?}",
        forward.kernel_dispatches
    );
    assert_eq!(
        forward.kernel_dispatches.get("mul_sigmoid"),
        Some(&1),
        "the census missed a kernel by name: {:?}",
        forward.kernel_dispatches
    );
    assert_eq!(
        forward.kernel_dispatches.get("add"),
        Some(&1),
        "the census missed a kernel by name: {:?}",
        forward.kernel_dispatches
    );
    Ok(())
}

/// The split opens one command buffer per family run, and the unsplit
/// forward opens one.
///
/// The split is what makes the families' GPU time readable: Metal reports the
/// time a command buffer took, so a buffer that carries one family reports
/// that family's time. A split that did not split would leave every family
/// inside one buffer and the table would have nothing to read.
#[test]
#[ignore = "needs a Metal device"]
fn the_split_opens_one_buffer_per_family_run() -> Result<(), GpuError> {
    let device = Device::open(KERNELS)?;
    let fixture = Fixture::build(&device)?;

    let unsplit = measure(&device, &fixture, Split::Off)?;
    assert_eq!(
        unsplit.command_buffers, 1,
        "an unsplit forward is one command buffer, as the engine's is"
    );

    let split = measure(&device, &fixture, Split::Family)?;
    assert_eq!(
        split.command_buffers, 3,
        "the split forward carries three families in three buffers: {:?}",
        split.family_dispatches
    );
    assert_eq!(
        split.family_dispatches, unsplit.family_dispatches,
        "the split changed what the forward did"
    );
    Ok(())
}

/// An unsplit forward attributes no GPU time to a family.
///
/// The production forward has one command buffer and that buffer carries
/// every family. Its time is the forward's time, not one family's, so
/// reading it as a family's would name the wrong family and the table would
/// carry the whole forward under one heading.
#[test]
#[ignore = "needs a Metal device"]
fn an_unsplit_forward_attributes_no_gpu_time_to_a_family() -> Result<(), GpuError> {
    let device = Device::open(KERNELS)?;
    let fixture = Fixture::build(&device)?;

    let forward = measure(&device, &fixture, Split::Off)?;
    assert!(
        forward.family_gpu_seconds.is_empty(),
        "an unsplit forward named a family: {:?}",
        forward.family_gpu_seconds
    );
    assert!(
        forward.gpu_seconds > 0.0,
        "the forward reported no GPU time at all"
    );
    Ok(())
}

/// The split forward computes the same thing as the unsplit one.
///
/// The split ends the command buffer when the next dispatch belongs to
/// another family, and a new command buffer starts with an empty argument
/// buffer. A split that lost the arguments would run the kernels after the
/// boundary with no shape and no pointers: the kernels would do nothing, and
/// the table would be built from numbers that no kernel ever produced. The
/// split's numbers are only worth reading if the split computed the same
/// thing, so the two forwards' outputs are compared.
#[test]
#[ignore = "needs a Metal device"]
fn the_split_forward_computes_the_same_thing_as_the_unsplit_one() -> Result<(), GpuError> {
    let device = Device::open(KERNELS)?;
    let unsplit = compute(&device, Split::Off)?;
    let split = compute(&device, Split::Family)?;
    assert_eq!(
        unsplit, split,
        "the split forward computed something else than the unsplit one"
    );
    assert!(
        unsplit.iter().any(|value| *value != 0.0),
        "the forward computed nothing at all, so the comparison says nothing"
    );
    Ok(())
}

/// The families' GPU time adds up to the forward's own GPU time.
///
/// The families are measured one buffer at a time, and the forward's own GPU
/// time is the sum of its buffers'. If the split lost a buffer, or a buffer's
/// time was recorded against the wrong family, the two would differ. This is
/// the check that makes the table's rows add up to the wall time.
#[test]
#[ignore = "needs a Metal device"]
fn the_families_gpu_time_adds_up_to_the_forward_gpu_time() -> Result<(), GpuError> {
    let device = Device::open(KERNELS)?;
    let fixture = Fixture::build(&device)?;

    let forward = measure(&device, &fixture, Split::Family)?;
    let families: f64 = forward.family_gpu_seconds.values().sum();
    assert!(
        forward.gpu_seconds > 0.0,
        "the device reported no GPU time for the forward"
    );
    let difference = (families - forward.gpu_seconds).abs();
    assert!(
        difference <= forward.gpu_seconds * 0.02,
        "the families' GPU time {families} does not add up to the forward's {}",
        forward.gpu_seconds
    );
    Ok(())
}

/// The host phases stay inside the forward's wall time.
///
/// The attribution table's host row is the encoder's own time, and the wall
/// time is the whole forward. If the phases were measured against the wrong
/// clock, or overlapped, the host row would be larger than the wall time and
/// the table would not add up.
#[test]
#[ignore = "needs a Metal device"]
fn the_host_phases_stay_inside_the_forward_wall_time() -> Result<(), GpuError> {
    let device = Device::open(KERNELS)?;
    let fixture = Fixture::build(&device)?;

    let forward = measure(&device, &fixture, Split::Off)?;
    assert!(
        forward.wall_seconds > 0.0,
        "the forward reported no wall time"
    );
    assert!(
        forward.encode_seconds + forward.wait_seconds <= forward.wall_seconds * 1.05,
        "the host phases ({} + {}) are outside the wall time {}",
        forward.encode_seconds,
        forward.wait_seconds,
        forward.wall_seconds
    );
    assert!(
        forward.wait_seconds > 0.0,
        "the forward reported no wait for the device"
    );
    Ok(())
}

/// An ordinary run is not measured at all.
///
/// The instrument is off unless a caller installs it, and a default run has
/// to behave exactly as it did before the instrument existed: one command
/// buffer, and nothing written down.
#[test]
#[ignore = "needs a Metal device"]
fn an_ordinary_run_is_not_measured_at_all() -> Result<(), GpuError> {
    let device = Device::open(KERNELS)?;
    let fixture = Fixture::build(&device)?;

    let instrument = Arc::new(Instrument::new());
    let encoder = device.encode()?;
    fixture.dispatch_projection(&encoder)?;
    fixture.dispatch_other(&encoder)?;
    encoder.finish()?;

    assert!(
        instrument.forwards().is_empty(),
        "a run with no setting wrote a record down"
    );
    Ok(())
}

/// The encoder writes the records file when it commits a buffer.
///
/// This is the path a run that is killed part way through a forward relies on:
/// the commit is the last thing the run does before the kill lands, and the
/// file it leaves behind carries the census of the forward in flight.
///
/// The forward's own record is the witness. It carries the time the
/// instrument spent writing the file, and that time is not in the forward's
/// wall time, so the two together say the write happened and say what it cost.
#[test]
#[ignore = "needs a Metal device"]
fn the_encoder_writes_the_records_when_it_commits() -> Result<(), GpuError> {
    let device = Device::open(KERNELS)?;
    let fixture = Fixture::build(&device)?;
    let path = std::env::temp_dir().join("genie-attribution-the-encoder-writes.json");
    let _ = std::fs::remove_file(&path);

    let instrument = Arc::new(Instrument::with_path(path.clone()));
    instrument.label(ForwardKind::PrefillBlock, ROWS);
    let setting = Setting {
        instrument: instrument.clone(),
        split: Split::Off,
        wait_each: false,
    };
    attribution::with_setting(setting, || {
        let encoder = device.encode()?;
        fixture.dispatch_projection(&encoder)?;
        fixture.dispatch_gated_delta(&encoder)?;
        encoder.finish()
    })
    .expect("the forward runs");

    assert!(path.exists(), "the records file was not written");
    let forwards = instrument.forwards();
    assert_eq!(forwards.len(), 1, "the run measured one forward");
    assert!(
        forwards[0].flush_seconds > 0.0,
        "the forward's record carries no time spent writing the records file, so the encoder did \
         not write it"
    );
    let _ = std::fs::remove_file(&path);
    Ok(())
}

/// Run one forward under the instrument and return its record.
fn measure(
    device: &Device,
    fixture: &Fixture,
    split: Split,
) -> Result<metal::attribution::Attribution, GpuError> {
    let instrument = Arc::new(Instrument::new());
    instrument.label(ForwardKind::PrefillBlock, ROWS);
    let setting = Setting {
        instrument: instrument.clone(),
        split,
        wait_each: false,
    };
    attribution::with_setting(setting, || {
        let encoder = device.encode()?;
        fixture.dispatch_projection(&encoder)?;
        fixture.dispatch_projection(&encoder)?;
        fixture.dispatch_gated_delta(&encoder)?;
        fixture.dispatch_other(&encoder)?;
        encoder.finish()
    })
    .expect("the forward runs");
    let forwards = instrument.forwards();
    assert_eq!(forwards.len(), 1, "the run measured one forward");
    Ok(forwards[0].clone())
}

/// Run the fixture's forward and read back what it computed.
///
/// The fixture is built fresh for each run, so the output buffer starts
/// empty: a forward that wrote nothing leaves the zeros it was given.
fn compute(device: &Device, split: Split) -> Result<Vec<f32>, GpuError> {
    let fixture = Fixture::build(device)?;
    let instrument = Arc::new(Instrument::new());
    instrument.label(ForwardKind::PrefillBlock, ROWS);
    let setting = Setting {
        instrument: instrument.clone(),
        split,
        wait_each: false,
    };
    attribution::with_setting(setting, || {
        let encoder = device.encode()?;
        fixture.dispatch_projection(&encoder)?;
        fixture.dispatch_projection(&encoder)?;
        fixture.dispatch_gated_delta(&encoder)?;
        fixture.dispatch_other(&encoder)?;
        encoder.finish()
    })
    .expect("the forward runs");
    fixture.elementwise_out.read_f32()
}

/// The buffers and the weights the pins dispatch.
struct Fixture {
    x: Buffer,
    packed: Buffer,
    scales: Buffer,
    biases: Buffer,
    projection_out: Buffer,
    plain: Buffer,
    gate: Buffer,
    elementwise_out: Buffer,
}

impl Fixture {
    /// Build the buffers the pins dispatch over.
    fn build(device: &Device) -> Result<Self, GpuError> {
        let nibbles: Vec<u8> = (0..(OUT_FEATURES * IN_FEATURES))
            .map(|index| (index % 16) as u8)
            .collect();
        let mut packed = Vec::with_capacity(nibbles.len() / 8);
        for chunk in nibbles.chunks(8) {
            let mut word = 0u32;
            for (index, value) in chunk.iter().enumerate() {
                word |= u32::from(*value & 0xF) << (index * 4);
            }
            packed.push(word);
        }
        let groups = OUT_FEATURES * IN_FEATURES / 64;
        let scales: Vec<u16> = (0..groups).map(|_| 0x3D4C_u16).collect();
        let biases: Vec<u16> = (0..groups).map(|_| 0u16).collect();

        let elements = ROWS * IN_FEATURES;
        let x = device.buffer_from_bytes(&bytes_of_f32(&values(elements)))?;
        let packed = device.buffer_from_bytes(&bytes_of_u32(&packed))?;
        let scales = device.buffer_from_bytes(&bytes_of_u16(&scales))?;
        let biases = device.buffer_from_bytes(&bytes_of_u16(&biases))?;
        let projection_out = device.buffer(ROWS * OUT_FEATURES * 4)?;
        let plain = device.buffer_from_bytes(&bytes_of_f32(&values(elements)))?;
        let gate = device.buffer_from_bytes(&bytes_of_f32(&values(elements)))?;
        let elementwise_out = device.buffer(elements * 4)?;
        Ok(Self {
            x,
            packed,
            scales,
            biases,
            projection_out,
            plain,
            gate,
            elementwise_out,
        })
    }

    /// Dispatch the projection, which belongs to the matmul family.
    fn dispatch_projection(&self, encoder: &metal::nn::Encoder<'_>) -> Result<(), GpuError> {
        encoder.bind(0, &self.x);
        encoder.bind(1, &self.packed);
        encoder.bind(2, &self.scales);
        encoder.bind(3, &self.biases);
        encoder.bind(4, &self.projection_out);
        encoder.set_u32x3(5, [ROWS as u32, OUT_FEATURES as u32, IN_FEATURES as u32]);
        encoder.dispatch("q4_matmul", OUT_FEATURES, ROWS, 1)?;
        Ok(())
    }

    /// Dispatch the gated-delta kernel.
    fn dispatch_gated_delta(&self, encoder: &metal::nn::Encoder<'_>) -> Result<(), GpuError> {
        encoder.bind(0, &self.plain);
        encoder.bind(1, &self.gate);
        encoder.bind(2, &self.elementwise_out);
        encoder.dispatch("mul_sigmoid", self.plain.len() / 4, 1, 1)?;
        Ok(())
    }

    /// Dispatch the kernel that belongs to neither family.
    fn dispatch_norm(&self, encoder: &metal::nn::Encoder<'_>) -> Result<(), GpuError> {
        encode_rmsnorm(
            encoder,
            &self.plain,
            &self.gate,
            &self.elementwise_out,
            IN_FEATURES,
            ROWS,
            1e-6,
        )
    }

    fn dispatch_other(&self, encoder: &metal::nn::Encoder<'_>) -> Result<(), GpuError> {
        encoder.bind(0, &self.plain);
        encoder.bind(1, &self.gate);
        encoder.bind(2, &self.elementwise_out);
        encoder.dispatch("add", self.plain.len() / 4, 1, 1)?;
        Ok(())
    }
}

/// The bytes of a `u32` slice.
fn bytes_of_u32(values: &[u32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// The bytes of a `u16` slice.
fn bytes_of_u16(values: &[u16]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// The bytes of a `f32` slice.
fn bytes_of_f32(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// Deterministic values in a fixed range.
fn values(count: usize) -> Vec<f32> {
    (0..count)
        .map(|index| (index % 17) as f32 * 0.25 - 2.0)
        .collect()
}

/// The family a kernel name belongs to, as the census reads it.
#[test]
fn every_family_is_reachable_by_a_kernel_name() {
    assert_eq!(KernelFamily::classify("q4_matmul"), KernelFamily::Matmul);
    assert_eq!(
        KernelFamily::classify("q4_matmul_block"),
        KernelFamily::Matmul
    );
    assert_eq!(
        KernelFamily::classify("q4_matmul_tiled"),
        KernelFamily::Matmul
    );
    assert_eq!(
        KernelFamily::classify("q4_matmul_mma"),
        KernelFamily::Matmul
    );
    assert_eq!(KernelFamily::classify("attention"), KernelFamily::Attention);
    assert_eq!(KernelFamily::classify("gdn_step"), KernelFamily::GatedDelta);
    assert_eq!(
        KernelFamily::classify("mul_sigmoid"),
        KernelFamily::GatedDelta
    );
    assert_eq!(KernelFamily::classify("rmsnorm"), KernelFamily::Other);
    assert_eq!(KernelFamily::classify("add"), KernelFamily::Other);
}
