//! The Neural Engine lane's seam with the model.
//!
//! The lane itself lives in `crates/models/ane` behind its own feature; this
//! module states what the model asks of it and what it hands over. One block
//! encodes into one Metal command buffer: for each layer, the lane rotates and
//! packs the inputs and signals the shared event so the ANE can begin at once,
//! the GPU runs its own leading-channel gate/up/SwiGLU/down projections and
//! stages the next layer's int8 weights in parallel, and the lane waits on the
//! event and joins the ANE partial output onto the GPU partial. After the
//! command buffer is committed deferred, the host enqueues all recorded ANE
//! evaluations before waiting on the command buffer and judging the results.

use std::sync::Arc;

use metal::nn::{Buffer, Encoder};

/// Why the lane refused or failed, as its own text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AneFfnError(pub String);

impl std::fmt::Display for AneFfnError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{}", self.0)
    }
}

/// The Neural Engine lane of a prefill block's dense feed-forward.
///
/// Per served block the model calls [`AneFfnExecutor::begin_block`]; per
/// served layer it calls [`AneFfnExecutor::encode_input`] (rotate, pack,
/// inline signal), then its own GPU FFN slice plus [`AneFfnExecutor::encode_stage`]
/// for layer `layer + 1`, then [`AneFfnExecutor::encode_join`] (inline wait,
/// join). After committing the single command buffer deferred, the model calls
/// [`AneFfnExecutor::enqueue`], waits for the command buffer, and calls
/// [`AneFfnExecutor::finish`].
pub trait AneFfnExecutor: Send + Sync {
    /// Whether a forward of `rows` rows takes the lane right now.
    fn splits(&self, rows: usize) -> bool;

    /// The intermediate channels the GPU keeps: the leading rows of the
    /// gate's and up's weights, and the leading inputs of down's.
    fn gpu_channels(&self) -> usize;

    /// Reset the block's own state before its first served layer.
    fn begin_block(&self) -> Result<(), AneFfnError>;

    /// Encode one layer's input rotation and packing into the lane's surfaces,
    /// then raise the shared event inline on the current command buffer and
    /// record the evaluation to be enqueued once the command buffer commits.
    fn encode_input(
        &self,
        encoder: &Encoder,
        layer: usize,
        normed: &Buffer,
        rows: usize,
    ) -> Result<(), AneFfnError>;

    /// Encode the staging of layer `next`'s int8 weights into the set that
    /// layer's evaluation reads. A `next` past the model's layers encodes
    /// nothing.
    fn encode_stage(&self, encoder: &Encoder, next: usize) -> Result<(), AneFfnError>;

    /// Wait inline on the shared event for the current layer's ANE evaluation
    /// and encode the fp32 join into `output`.
    fn encode_join(
        &self,
        encoder: &Encoder,
        output: &Buffer,
        rows: usize,
    ) -> Result<(), AneFfnError>;

    /// Enqueue every evaluation recorded during this block, immediately after
    /// the command buffer has been committed deferred.
    fn enqueue(&self) -> Result<(), AneFfnError>;

    /// The block's command buffer has completed: judge the evaluations'
    /// reports and the join's status word.
    ///
    /// An error means the block's results are unusable and the lane has
    /// retired itself; the caller re-runs the block on the GPU alone.
    fn finish(&self) -> Result<(), AneFfnError>;

    /// Retire the lane for the life of the process, with a reason. The GPU
    /// runs every later block's feed-forward alone.
    fn retire(&self, reason: &str);

    /// Whether the lane has retired.
    fn retired(&self) -> bool;

    /// Why the lane retired, the first failure's reason.
    fn reason(&self) -> Option<String>;

    /// One line of the lane's state, for a log.
    fn describe(&self) -> String;
}

/// One projection's three weight tensors, as the lane's staging reads them.
///
/// The buffers are the model's own uploads, borrowed by reference count: no
/// weight is copied, and the lane cannot outlive the model whose weights it
/// stages.
#[derive(Clone)]
pub struct QuantizedTriple {
    pub packed: Buffer,
    pub scales: Buffer,
    pub biases: Buffer,
    /// The projection's outputs (its packed rows).
    pub out: usize,
    /// The projection's inputs (its packed row width).
    pub input: usize,
}

/// One layer's gate, up and down, as the lane builds itself from them.
#[derive(Clone)]
pub struct AneFfnLayerWeights {
    pub gate: QuantizedTriple,
    pub up: QuantizedTriple,
    pub down: QuantizedTriple,
}

/// The installed lane, if one is.
pub type SharedExecutor = Arc<dyn AneFfnExecutor>;
