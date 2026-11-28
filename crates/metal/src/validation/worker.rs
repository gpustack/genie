//! The worker: the program the gate drives.
//!
//! The worker is the candidate's side of the protocol. It reads one request,
//! runs the host program the request names, and writes one answer. It holds
//! no reference, no threshold and no deadline, and it writes no verdict: the
//! answer type has nowhere to put one.
//!
//! # The host programs
//!
//! A host program is a host-side implementation of one committed kernel. It
//! exists so the gate's own machinery can be exercised without a device, and
//! so a deliberately wrong program can be built and shown to fail.
//!
//! Each program carries the source it implements. The worker reports the
//! digest of that source, so a candidate that declares one digest and runs
//! another is refused by the parent.
//!
//! Two of the programs are deliberately wrong, and they are wrong in the way
//! a real kernel goes wrong rather than by crashing:
//!
//! * `scale_add_tail` adds the wrong constant to the trailing partial tile,
//!   so a case with a whole number of tiles still passes and a case with a
//!   tail does not,
//! * `conv1d_silu_no_shift` does not shift the convolution state, so the
//!   state it leaves behind is wrong while its output looks plausible.
//!
//! # What the worker is not
//!
//! It is not a device executor. Running a candidate metallib on the GPU is
//! the coordinator's lane, and it plugs in as another worker program: the
//! protocol does not change, and neither does the parent.

use std::io::{Read, Write};

use crate::identity::sha256_hex;
use crate::validation::gate::{CaseDescriptor, GateRequest, GateResponse, PROTOCOL_VERSION};

/// The source of the `scale_add` host program.
const SCALE_ADD_SOURCE: &str = "\
kernel void scale_add(device const float* input [[buffer(0)]],
                     device float* output [[buffer(1)]],
                     uint index [[thread_position_in_grid]]) {
    output[index] = input[index] * kScale + 1.0f;
}
";

/// The source of the `scale_add_tail` host program.
///
/// The trailing partial tile adds two instead of one. A shape that is a whole
/// number of tiles has no trailing tile, so this program agrees with the
/// reference on every whole-tile case and disagrees on every tail case.
const SCALE_ADD_TAIL_SOURCE: &str = "\
kernel void scale_add_tail(device const float* input [[buffer(0)]],
                           device float* output [[buffer(1)]],
                           uint index [[thread_position_in_grid]]) {
    uint column = index % kColumns;
    float bias = (column >= kColumns - (kColumns % kTile)) ? 2.0f : 1.0f;
    output[index] = input[index] * kScale + bias;
}
";

/// The source of the `conv1d_silu` host program.
const CONV1D_SILU_SOURCE: &str = "\
kernel void conv1d_silu(device const float* qkv [[buffer(0)]],
                        device const ushort* weight [[buffer(1)]],
                        device float* out [[buffer(2)]],
                        device float* state [[buffer(3)]],
                        constant uint2& cfg [[buffer(4)]],
                        uint channel [[thread_position_in_grid]]) {
    uint tokens = cfg.x;
    uint channels = cfg.y;
    float w0 = gdn_bf16_to_f32(weight[channel * 4 + 0]);
    float w1 = gdn_bf16_to_f32(weight[channel * 4 + 1]);
    float w2 = gdn_bf16_to_f32(weight[channel * 4 + 2]);
    float w3 = gdn_bf16_to_f32(weight[channel * 4 + 3]);
    float s0 = state[0 * channels + channel];
    float s1 = state[1 * channels + channel];
    float s2 = state[2 * channels + channel];
    for (uint t = 0; t < tokens; ++t) {
        float x3 = qkv[t * channels + channel];
        float acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x3;
        out[t * channels + channel] = acc / (1.0f + exp(-acc));
        s0 = s1;
        s1 = s2;
        s2 = x3;
    }
    state[0 * channels + channel] = s0;
    state[1 * channels + channel] = s1;
    state[2 * channels + channel] = s2;
}
";

/// The source of the `conv1d_silu_no_shift` host program.
///
/// The state is never shifted, so the kernel keeps reading the same three
/// values it started with. The output is wrong from the second token on, and
/// the state it leaves behind is wrong too.
const CONV1D_SILU_NO_SHIFT_SOURCE: &str = "\
kernel void conv1d_silu_no_shift(device const float* qkv [[buffer(0)]],
                                device const ushort* weight [[buffer(1)]],
                                device float* out [[buffer(2)]],
                                device float* state [[buffer(3)]],
                                constant uint2& cfg [[buffer(4)]],
                                uint channel [[thread_position_in_grid]]) {
    uint tokens = cfg.x;
    uint channels = cfg.y;
    float w0 = gdn_bf16_to_f32(weight[channel * 4 + 0]);
    float w1 = gdn_bf16_to_f32(weight[channel * 4 + 1]);
    float w2 = gdn_bf16_to_f32(weight[channel * 4 + 2]);
    float w3 = gdn_bf16_to_f32(weight[channel * 4 + 3]);
    float s0 = state[0 * channels + channel];
    float s1 = state[1 * channels + channel];
    float s2 = state[2 * channels + channel];
    for (uint t = 0; t < tokens; ++t) {
        float x3 = qkv[t * channels + channel];
        float acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x3;
        out[t * channels + channel] = acc / (1.0f + exp(-acc));
    }
    state[0 * channels + channel] = s0;
    state[1 * channels + channel] = s1;
    state[2 * channels + channel] = s2;
}
";

/// The host programs the worker can run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostProgram {
    /// The correct implementation of `scale_add`.
    ScaleAdd,
    /// A deliberately wrong `scale_add` whose trailing tile is off by one.
    ScaleAddTail,
    /// The correct implementation of `conv1d_silu`.
    Conv1dSilu,
    /// A deliberately wrong `conv1d_silu` that never shifts its state.
    Conv1dSiluNoShift,
}

impl HostProgram {
    /// Every program the worker knows.
    pub const ALL: [HostProgram; 4] = [
        HostProgram::ScaleAdd,
        HostProgram::ScaleAddTail,
        HostProgram::Conv1dSilu,
        HostProgram::Conv1dSiluNoShift,
    ];

    /// The name this program is selected by.
    pub fn name(self) -> &'static str {
        match self {
            Self::ScaleAdd => "scale_add",
            Self::ScaleAddTail => "scale_add_tail",
            Self::Conv1dSilu => "conv1d_silu",
            Self::Conv1dSiluNoShift => "conv1d_silu_no_shift",
        }
    }

    /// The source this program implements.
    pub fn source(self) -> &'static str {
        match self {
            Self::ScaleAdd => SCALE_ADD_SOURCE,
            Self::ScaleAddTail => SCALE_ADD_TAIL_SOURCE,
            Self::Conv1dSilu => CONV1D_SILU_SOURCE,
            Self::Conv1dSiluNoShift => CONV1D_SILU_NO_SHIFT_SOURCE,
        }
    }

    /// The digest of the source this program implements.
    ///
    /// This is the digest the worker reports, and the digest a candidate has
    /// to declare for the parent to accept its answer.
    pub fn source_digest(self) -> String {
        sha256_hex(self.source().as_bytes())
    }

    /// The program with the given name.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .iter()
            .copied()
            .find(|program| program.name() == name)
    }
}

/// The answer one host program produced.
#[derive(Debug, Clone, PartialEq)]
pub struct HostOutcome {
    /// The values the program computed.
    pub output: Vec<f32>,
    /// The state the program left behind, for a stateful program.
    pub state: Option<Vec<f32>>,
}

/// Run one host program over one case.
///
/// The arithmetic is written independently of the frozen reference: the
/// reference walks the rows and the columns, and these walk the output index
/// and derive the position from it. Two expressions of the same kernel that
/// agree are evidence; one expression compared with itself is not.
pub fn run_host(program: HostProgram, request: &GateRequest) -> HostOutcome {
    match program {
        HostProgram::ScaleAdd => scale_add(request, false),
        HostProgram::ScaleAddTail => scale_add(request, true),
        HostProgram::Conv1dSilu => conv1d_silu(request, true),
        HostProgram::Conv1dSiluNoShift => conv1d_silu(request, false),
    }
}

/// `output[index] = input[index] * kScale + 1.0`.
///
/// With `tail_bias` set, the trailing partial tile adds two instead of one.
fn scale_add(request: &GateRequest, tail_bias: bool) -> HostOutcome {
    let case = &request.case;
    let scale = request
        .constants
        .iter()
        .find(|constant| constant.index == 0)
        .and_then(|constant| constant.as_float())
        .unwrap_or(1.0);

    let total = case.rows * case.cols;
    let tail = if tail_bias && case.tile > 0 {
        case.cols % case.tile
    } else {
        0
    };

    let mut output = vec![0.0_f32; total];
    for (index, slot) in output.iter_mut().enumerate() {
        let row = index / case.cols;
        let column = index % case.cols;
        let source = row * case.stride_row + column * case.stride_col;
        let bias = if tail != 0 && column >= case.cols - tail {
            2.0
        } else {
            1.0
        };
        *slot = request.input[source] * scale + bias;
    }

    HostOutcome {
        output,
        state: None,
    }
}

/// The state a convolution leaves behind when it never shifts.
///
/// The deliberately wrong transition, exposed so the stateful checks can
/// hold a state that is wrong in a way a reference comparison catches. A
/// kernel that never shifts keeps the three values it started with, so the
/// state it leaves behind is the state it found.
pub fn conv1d_silu_without_shift(
    input: &[f32],
    weights: &[f32],
    state: &[f32],
    tokens: usize,
    channels: usize,
    stride_row: usize,
    stride_col: usize,
) -> Vec<f32> {
    // The arguments describe the run the kernel would have made. A kernel
    // that never shifts leaves the state where it was, so the answer does not
    // depend on the input at all.
    let _ = (input, weights, tokens, channels, stride_row, stride_col);
    state.to_vec()
}

/// The causal depthwise convolution with a SiLU.
///
/// With `shift` set, the state shifts as the committed kernel does. Without
/// it, the state is never advanced and every token after the first reads the
/// same three values.
fn conv1d_silu(request: &GateRequest, shift: bool) -> HostOutcome {
    let case = &request.case;
    let tokens = case.rows;
    let channels = case.cols;

    let mut s0 = request.auxiliary.state[0..channels].to_vec();
    let mut s1 = request.auxiliary.state[channels..2 * channels].to_vec();
    let mut s2 = request.auxiliary.state[2 * channels..3 * channels].to_vec();

    let mut output = vec![0.0_f32; tokens * channels];
    for token in 0..tokens {
        for channel in 0..channels {
            let base = channel * 4;
            let x = request.input[token * case.stride_row + channel * case.stride_col];
            let accumulator = request.auxiliary.weights[base] * s0[channel]
                + request.auxiliary.weights[base + 1] * s1[channel]
                + request.auxiliary.weights[base + 2] * s2[channel]
                + request.auxiliary.weights[base + 3] * x;
            output[token * channels + channel] = accumulator / (1.0 + (-accumulator).exp());
            if shift {
                s0[channel] = s1[channel];
                s1[channel] = s2[channel];
                s2[channel] = x;
            }
        }
    }

    let mut state = Vec::with_capacity(channels * 3);
    state.extend_from_slice(&s0);
    state.extend_from_slice(&s1);
    state.extend_from_slice(&s2);

    HostOutcome {
        output,
        state: Some(state),
    }
}

/// Answer one request.
///
/// The answer names the case, the program and the source that ran. It does
/// not say whether the result was right: that is the parent's decision.
pub fn serve_once(request: &GateRequest) -> Result<GateResponse, WorkerError> {
    let program = HostProgram::from_name(&request.program)
        .ok_or_else(|| WorkerError::UnknownProgram(request.program.clone()))?;

    if request.protocol != PROTOCOL_VERSION {
        return Err(WorkerError::ProtocolVersion(request.protocol));
    }

    let outcome = run_host(program, request);
    Ok(GateResponse {
        protocol: PROTOCOL_VERSION,
        case_id: request.case.id.clone(),
        program: program.name().to_owned(),
        source_digest: program.source_digest(),
        output: outcome.output,
        state: outcome.state,
    })
}

/// The description of a case, rebuilt from a request.
///
/// The worker reads the case through this description, so the two sides of
/// the protocol agree on the shape of the case without the worker having to
/// know the reference's own types.
pub fn case_of(request: &GateRequest) -> CaseDescriptor {
    request.case.clone()
}

/// Run the worker: read one request, write one answer.
///
/// The exit status is the worker's own report. A request that cannot be read
/// or a program that is not known is a non-zero status, and the parent reads
/// a non-zero status as a failure rather than as an answer.
pub fn run_from_args() -> i32 {
    let mut payload = String::new();
    if std::io::stdin().read_to_string(&mut payload).is_err() {
        return 2;
    }

    let request: GateRequest = match serde_json::from_str(&payload) {
        Ok(request) => request,
        Err(_) => return 2,
    };

    let response = match serve_once(&request) {
        Ok(response) => response,
        Err(_) => return 3,
    };

    let stdout = std::io::stdout();
    let mut handle = stdout.lock();
    if serde_json::to_writer(&mut handle, &response).is_err() {
        return 4;
    }
    if handle.write_all(b"\n").is_err() {
        return 4;
    }
    0
}

/// Why the worker could not answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WorkerError {
    /// The request named a program the worker does not know.
    UnknownProgram(String),
    /// The request carried a protocol version the worker does not speak.
    ProtocolVersion(u32),
}

impl std::fmt::Display for WorkerError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownProgram(name) => write!(formatter, "no host program named '{name}'"),
            Self::ProtocolVersion(version) => write!(
                formatter,
                "the request carries the protocol version {version} and this worker speaks {PROTOCOL_VERSION}"
            ),
        }
    }
}

impl std::error::Error for WorkerError {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::validation::gate::CaseDescriptor;
    use crate::validation::operators::Auxiliary;
    use crate::validation::types::KernelDtype;

    fn request(program: &str) -> GateRequest {
        GateRequest {
            protocol: PROTOCOL_VERSION,
            program: program.to_owned(),
            case: CaseDescriptor {
                id: "case".to_owned(),
                operator: crate::validation::types::Operator::ScaleAdd,
                rows: 1,
                cols: 4,
                tile: 4,
                dtype: KernelDtype::F32,
                stride_row: 4,
                stride_col: 1,
                seed: 1,
                kind: crate::validation::case::CaseKind::Random,
            },
            input: vec![1.0, 2.0, 3.0, 4.0],
            auxiliary: Auxiliary::default(),
            constants: vec![crate::validation::gate::WireConstant {
                index: 0,
                type_name: "float".to_owned(),
                value: 0.5,
            }],
            declared_source_digest: String::new(),
        }
    }

    #[test]
    fn the_correct_program_computes_the_committed_arithmetic() {
        let outcome = run_host(HostProgram::ScaleAdd, &request("scale_add"));
        assert_eq!(outcome.output, vec![1.5, 2.0, 2.5, 3.0]);
    }

    #[test]
    fn the_wrong_program_differs_only_on_a_tail() {
        let whole = request("scale_add");
        let mut tail = request("scale_add_tail");
        tail.case.cols = 5;
        tail.case.tile = 4;
        tail.input = vec![1.0, 2.0, 3.0, 4.0, 5.0];

        let correct = run_host(HostProgram::ScaleAdd, &whole);
        assert_eq!(correct.output, vec![1.5, 2.0, 2.5, 3.0]);

        let wrong = run_host(HostProgram::ScaleAddTail, &tail);
        assert_eq!(wrong.output[3], 3.0);
        assert_eq!(wrong.output[4], 4.5);
    }

    #[test]
    fn two_programs_have_two_source_digests() {
        assert_ne!(
            HostProgram::ScaleAdd.source_digest(),
            HostProgram::ScaleAddTail.source_digest()
        );
    }

    #[test]
    fn an_unknown_program_is_refused() {
        assert!(serve_once(&request("no_such_program")).is_err());
    }
}
