//! The vision encoder bucket: what one fixed-resolution bucket of the
//! in-tree visual tower would need as a Core ML program.
//!
//! This is a **mapping**, not a program and not a timing. It answers one
//! question: if the visual tower were compiled for one fixed-resolution
//! bucket, which of its operations would the Neural Engine be able to run,
//! and which would block it.
//!
//! # Where the dimensions come from
//!
//! Every width in this module is the tower's own, read from
//! `qwen3_5::vision`. The mapping is not a restatement of the tower: if the
//! tower's widths change, the shapes here change with them, and the tests
//! fail if the mapping stops agreeing with the tower's own weight schema.
//!
//! # The blocking item
//!
//! The tower's attention is **segmented**: one request carries several
//! images or a video, and each segment attends only within itself. The
//! segment lengths are a property of the request, not of the weights, so a
//! program compiled for one bucket cannot express them. A bucket that
//! carries a **single** segment can: the attention is then an ordinary
//! attention over the whole bucket. This is the one item that decides
//! whether a bucket is a candidate at all.

use qwen3_5::vision as tower;

/// Whether the Neural Engine can run an operation as it stands.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VisionVerdict {
    /// The operation has a direct Core ML equivalent.
    Representable,
    /// The operation has no single equivalent, but it decomposes into
    /// operations that do.
    Decomposed,
    /// The operation cannot be compiled for this bucket.
    Blocked {
        /// Why the operation is blocked.
        reason: String,
    },
}

impl VisionVerdict {
    /// Whether the operation can be compiled for this bucket.
    pub fn compiles(&self) -> bool {
        !matches!(self, Self::Blocked { .. })
    }
}

/// One operation of the tower, as a Core ML program would express it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisionOp {
    /// The tower's own name for the operation.
    pub name: String,
    /// The Core ML operations it would become.
    pub mil_ops: Vec<String>,
    /// The shape the operation reads.
    pub input: Vec<u64>,
    /// The shape the operation writes.
    pub output: Vec<u64>,
    /// Whether the Neural Engine can run it.
    pub verdict: VisionVerdict,
}

/// One fixed-resolution bucket of the tower.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bucket {
    /// The number of patch rows the bucket carries.
    pub patches: usize,
    /// The bucket's grid height, in patches.
    pub grid_rows: usize,
    /// The bucket's grid width, in patches.
    pub grid_cols: usize,
    /// Whether the bucket carries one segment or several.
    pub segments: usize,
}

impl Bucket {
    /// A bucket that carries one segment.
    pub fn single(patches: usize, grid_rows: usize, grid_cols: usize) -> Self {
        Self {
            patches,
            grid_rows,
            grid_cols,
            segments: 1,
        }
    }

    /// The number of merged tokens the bucket produces.
    pub fn merged_tokens(&self) -> usize {
        self.patches / tower::VISION_MERGE_AREA
    }
}

/// The mapping of one bucket onto a Core ML program.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisionMapping {
    /// The bucket the mapping is for.
    pub bucket: Bucket,
    /// The tower's operations, in the order the tower runs them.
    pub operations: Vec<VisionOp>,
    /// The items that block the bucket.
    pub blockers: Vec<String>,
}

impl VisionMapping {
    /// Whether the bucket could be compiled for the Neural Engine.
    pub fn compiles(&self) -> bool {
        self.blockers.is_empty()
    }
}

/// Map one bucket of the tower using the default 27B (`5120`) merger output
/// width.
///
/// The mapping is written against the tower's own block structure: a patch
/// projection, then the blocks, then the merger. The per-block operations
/// are listed once and carry the block count, because the twenty-seven
/// blocks are the same program run twenty-seven times.
pub fn mapping(bucket: Bucket) -> VisionMapping {
    mapping_for(bucket, tower::VISION_OUT_HIDDEN)
}

/// Map one bucket of the tower for a checkpoint declaring merger output width
/// `out_hidden_size` (e.g. `4096` on 9B / Clef-Flash or `5120` on 27B).
pub fn mapping_for(bucket: Bucket, out_hidden_size: usize) -> VisionMapping {
    let hidden = tower::VISION_HIDDEN as u64;
    let patches = bucket.patches as u64;
    let merged = bucket.merged_tokens() as u64;

    let mut operations = vec![VisionOp {
        name: "patch_embed.proj".into(),
        mil_ops: vec!["linear".into()],
        input: vec![patches, tower::VISION_PATCH_INPUT_COLUMNS as u64],
        output: vec![patches, hidden],
        verdict: VisionVerdict::Representable,
    }];
    operations.push(VisionOp {
        name: "pos_embed".into(),
        mil_ops: vec!["add".into()],
        input: vec![patches, hidden],
        output: vec![patches, hidden],
        verdict: VisionVerdict::Representable,
    });

    operations.push(VisionOp {
        name: "blocks.norm1".into(),
        mil_ops: vec!["layer_norm".into()],
        input: vec![patches, hidden],
        output: vec![patches, hidden],
        verdict: VisionVerdict::Representable,
    });
    operations.push(VisionOp {
        name: "blocks.attn.qkv".into(),
        mil_ops: vec!["linear".into()],
        input: vec![patches, hidden],
        output: vec![patches, tower::VISION_FUSED_QKV_OUT as u64],
        verdict: VisionVerdict::Representable,
    });
    operations.push(VisionOp {
        name: "blocks.attn.axial_rope".into(),
        mil_ops: vec!["slice".into(), "mul".into(), "add".into(), "concat".into()],
        input: vec![patches, hidden],
        output: vec![patches, hidden],
        verdict: VisionVerdict::Decomposed,
    });
    operations.push(VisionOp {
        name: "blocks.attn.seg_attention".into(),
        mil_ops: vec![
            "reshape".into(),
            "matmul".into(),
            "softmax".into(),
            "matmul".into(),
        ],
        input: vec![patches, tower::VISION_FUSED_QKV_OUT as u64],
        output: vec![patches, hidden],
        verdict: attention_verdict(bucket),
    });
    operations.push(VisionOp {
        name: "blocks.attn.proj".into(),
        mil_ops: vec!["linear".into()],
        input: vec![patches, hidden],
        output: vec![patches, hidden],
        verdict: VisionVerdict::Representable,
    });
    operations.push(VisionOp {
        name: "blocks.norm2".into(),
        mil_ops: vec!["layer_norm".into()],
        input: vec![patches, hidden],
        output: vec![patches, hidden],
        verdict: VisionVerdict::Representable,
    });
    operations.push(VisionOp {
        name: "blocks.mlp.fc1".into(),
        mil_ops: vec!["linear".into()],
        input: vec![patches, hidden],
        output: vec![patches, tower::VISION_MLP as u64],
        verdict: VisionVerdict::Representable,
    });
    operations.push(VisionOp {
        name: "blocks.mlp.act".into(),
        mil_ops: vec!["gelu".into()],
        input: vec![patches, tower::VISION_MLP as u64],
        output: vec![patches, tower::VISION_MLP as u64],
        verdict: VisionVerdict::Representable,
    });
    operations.push(VisionOp {
        name: "blocks.mlp.fc2".into(),
        mil_ops: vec!["linear".into()],
        input: vec![patches, tower::VISION_MLP as u64],
        output: vec![patches, hidden],
        verdict: VisionVerdict::Representable,
    });
    operations.push(VisionOp {
        name: "merger.norm".into(),
        mil_ops: vec!["layer_norm".into()],
        input: vec![patches, hidden],
        output: vec![patches, hidden],
        verdict: VisionVerdict::Representable,
    });
    operations.push(VisionOp {
        name: "merger.merge".into(),
        mil_ops: vec!["reshape".into(), "concat".into()],
        input: vec![patches, hidden],
        output: vec![merged, tower::VISION_MERGER_FC_WIDTH as u64],
        verdict: VisionVerdict::Representable,
    });
    operations.push(VisionOp {
        name: "merger.fc1".into(),
        mil_ops: vec!["linear".into()],
        input: vec![merged, tower::VISION_MERGER_FC_WIDTH as u64],
        output: vec![merged, tower::VISION_MERGER_FC_WIDTH as u64],
        verdict: VisionVerdict::Representable,
    });
    operations.push(VisionOp {
        name: "merger.act".into(),
        mil_ops: vec!["gelu".into()],
        input: vec![merged, tower::VISION_MERGER_FC_WIDTH as u64],
        output: vec![merged, tower::VISION_MERGER_FC_WIDTH as u64],
        verdict: VisionVerdict::Representable,
    });
    operations.push(VisionOp {
        name: "merger.fc2".into(),
        mil_ops: vec!["linear".into()],
        input: vec![merged, tower::VISION_MERGER_FC_WIDTH as u64],
        output: vec![merged, out_hidden_size as u64],
        verdict: VisionVerdict::Representable,
    });

    let mut blockers: Vec<String> = Vec::new();
    if bucket.segments != 1 {
        blockers.push(format!(
            "the bucket carries {} segments, and the segment lengths are a property of \
             the request rather than of the weights, so one compiled program cannot \
             express them",
            bucket.segments
        ));
    }
    if !bucket.patches.is_multiple_of(tower::VISION_MERGE_AREA) {
        blockers.push(format!(
            "the bucket carries {} patch rows, which is not a whole number of merge \
             groups of {}",
            bucket.patches,
            tower::VISION_MERGE_AREA
        ));
    }

    VisionMapping {
        bucket,
        operations,
        blockers,
    }
}

/// The verdict on the tower's segmented attention.
fn attention_verdict(bucket: Bucket) -> VisionVerdict {
    if bucket.segments == 1 {
        VisionVerdict::Representable
    } else {
        VisionVerdict::Blocked {
            reason: format!(
                "the attention is segmented into {} segments, and a program compiled for \
                 one bucket cannot carry the segment lengths",
                bucket.segments
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_mapping_uses_the_towers_own_widths() {
        let bucket = Bucket::single(1024, 32, 32);
        let mapping = mapping(bucket);
        let qkv = mapping
            .operations
            .iter()
            .find(|op| op.name == "blocks.attn.qkv")
            .expect("the qkv projection is mapped");
        assert_eq!(qkv.output[1], tower::VISION_FUSED_QKV_OUT as u64);
        let fc2 = mapping
            .operations
            .iter()
            .find(|op| op.name == "merger.fc2")
            .expect("the merger's second projection is mapped");
        assert_eq!(fc2.output[1], tower::VISION_OUT_HIDDEN as u64);
    }

    #[test]
    fn the_bucket_produces_merged_tokens() {
        let bucket = Bucket::single(1024, 32, 32);
        assert_eq!(bucket.merged_tokens(), 256);
    }

    #[test]
    fn a_single_segment_bucket_compiles() {
        let mapping = mapping(Bucket::single(1024, 32, 32));
        assert!(mapping.compiles());
        assert!(mapping.operations.iter().all(|op| op.verdict.compiles()));
    }

    #[test]
    fn a_multi_segment_bucket_is_blocked() {
        let mapping = mapping(Bucket {
            patches: 1024,
            grid_rows: 32,
            grid_cols: 32,
            segments: 4,
        });
        assert!(!mapping.compiles());
        assert_eq!(mapping.blockers.len(), 1);
        let attention = mapping
            .operations
            .iter()
            .find(|op| op.name == "blocks.attn.seg_attention")
            .expect("the attention is mapped");
        assert!(!attention.verdict.compiles());
    }

    #[test]
    fn a_bucket_that_is_not_a_whole_number_of_merge_groups_is_blocked() {
        let mapping = mapping(Bucket::single(1023, 32, 32));
        assert!(!mapping.compiles());
    }

    #[test]
    fn the_rope_is_decomposed_rather_than_blocked() {
        let mapping = mapping(Bucket::single(1024, 32, 32));
        let rope = mapping
            .operations
            .iter()
            .find(|op| op.name == "blocks.attn.axial_rope")
            .expect("the rope is mapped");
        assert_eq!(rope.verdict, VisionVerdict::Decomposed);
        assert!(rope.verdict.compiles());
    }

    #[test]
    fn every_operation_names_the_operations_it_becomes() {
        let mapping = mapping(Bucket::single(1024, 32, 32));
        for operation in &mapping.operations {
            assert!(
                !operation.mil_ops.is_empty(),
                "{} names no Core ML operation",
                operation.name
            );
        }
    }

    #[test]
    fn mapping_for_supports_4096_width_without_breaking_5120_default() {
        let bucket = Bucket::single(1024, 32, 32);
        let mapped_4096 = mapping_for(bucket, 4096);
        let fc2_4096 = mapped_4096
            .operations
            .iter()
            .find(|op| op.name == "merger.fc2")
            .expect("the merger's second projection is mapped");
        assert_eq!(fc2_4096.output, vec![256, 4096]);
        assert!(mapped_4096.compiles());

        let mapped_5120 = mapping(bucket);
        let fc2_5120 = mapped_5120
            .operations
            .iter()
            .find(|op| op.name == "merger.fc2")
            .expect("the merger's second projection is mapped");
        assert_eq!(fc2_5120.output, vec![256, tower::VISION_OUT_HIDDEN as u64]);
    }
}
