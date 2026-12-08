//! Eligibility is checked once against the buffers that stay resident with the model.
use super::{Buffer, Encoder, GpuError, LayerWeights, Model, QuantizedBuffer, Scratch};
use metal::nn::{DOWN_ADD_KERNEL, GATE_UP_ACT_KERNEL};

const HIDDEN: usize = 5120;
const INTERMEDIATE: usize = 17408;

#[derive(Clone, Copy)]
struct Allocation {
    address: u64,
    bytes: usize,
}

impl Allocation {
    fn of(buffer: &Buffer) -> Self {
        Self {
            address: buffer.gpu_address(),
            bytes: buffer.len(),
        }
    }

    fn valid(self, alignment: u64) -> bool {
        self.address != 0
            && self.address.is_multiple_of(alignment)
            && self.address.checked_add(self.bytes as u64).is_some()
    }

    fn disjoint(self, other: Self) -> bool {
        self.address.saturating_add(self.bytes as u64) <= other.address
            || other.address.saturating_add(other.bytes as u64) <= self.address
    }
}

#[derive(Clone, Copy)]
struct Matrix {
    packed_rank: usize,
    rows: usize,
    cols: usize,
    tensors: [Allocation; 3],
}

impl Matrix {
    fn of(weight: &QuantizedBuffer) -> Option<Self> {
        let (packed_rank, packed, scales, biases) = weight.q4_parts()?;
        Some(Self {
            packed_rank,
            rows: weight.out,
            cols: weight.input,
            tensors: [packed, scales, biases].map(Allocation::of),
        })
    }

    fn fits(self, rows: usize, cols: usize, writable: [Allocation; 2]) -> bool {
        if self.packed_rank != 2 || (self.rows, self.cols) != (rows, cols) {
            return false;
        }
        let bytes = [rows * cols / 2, rows * cols / 32, rows * cols / 32];
        self.tensors
            .into_iter()
            .zip(bytes)
            .zip([16, 2, 2])
            .all(|((tensor, len), alignment)| {
                tensor.bytes == len
                    && tensor.valid(alignment)
                    && writable.iter().all(|dst| dst.disjoint(tensor))
            })
    }
}

fn layer_fits(
    matrices: [Matrix; 3],
    norm: Allocation,
    act: Allocation,
    residual: Allocation,
) -> bool {
    let writable = [act, residual];
    norm.valid(16)
        && norm.bytes >= HIDDEN * 4
        && act.valid(16)
        && act.bytes >= INTERMEDIATE * 4
        && residual.valid(4)
        && residual.bytes >= HIDDEN * 4
        && act.disjoint(residual)
        && writable.iter().all(|dst| dst.disjoint(norm))
        && matrices[0].fits(INTERMEDIATE, HIDDEN, writable)
        && matrices[1].fits(INTERMEDIATE, HIDDEN, writable)
        && matrices[2].fits(HIDDEN, INTERMEDIATE, writable)
}

impl LayerWeights {
    fn mlp_weights(&self) -> [&QuantizedBuffer; 3] {
        match self {
            Self::Attention(w) => [&w.gate_proj, &w.up_proj, &w.down_proj],
            Self::Delta(w) => [&w.gate_proj, &w.up_proj, &w.down_proj],
        }
    }
}

impl Model {
    /// Prepare the optional pair for the eligible layers of this target.
    /// The resident calls this only for an opted-in target-only session.
    pub fn enable_fused_mlp(&mut self) -> bool {
        self.prepare_fused_mlp_with(metal::nn::Device::prepare_fused_mlp)
    }

    fn prepare_fused_mlp_with(
        &mut self,
        prepare: impl FnOnce(&mut metal::nn::Device) -> Result<(), GpuError>,
    ) -> bool {
        if !self.fused_mlp_layers.is_empty() {
            return true;
        }
        if (self.config.hidden_size, self.config.intermediate_size) != (HIDDEN, INTERMEDIATE)
            || !self.device.supports_fused_mlp()
        {
            return false;
        }
        let scratch = &self.scratch;
        let [norm, act, residual] = [&scratch.normed, &scratch.act, &scratch.x].map(Allocation::of);
        let eligible: Vec<_> = self
            .layers
            .iter()
            .map(|layer| {
                let [g, u, d] = layer.mlp_weights().map(Matrix::of);
                match (g, u, d) {
                    (Some(g), Some(u), Some(d)) => layer_fits([g, u, d], norm, act, residual),
                    _ => false,
                }
            })
            .collect();
        if !eligible.contains(&true) {
            return false;
        }
        if let Err(error) = prepare(&mut self.device) {
            metal::log_warn!(
                metal::log::LogDomain::Metal,
                model = "qwen3_5",
                "Apple8 MLP unavailable: {error}"
            );
            return false;
        }
        self.fused_mlp_layers = eligible;
        true
    }
}

pub(super) fn encode(
    encoder: &Encoder,
    scratch: &Scratch,
    gate: &QuantizedBuffer,
    up: &QuantizedBuffer,
    down: &QuantizedBuffer,
) -> Result<(), GpuError> {
    encode_gate_up(encoder, scratch, gate, up, INTERMEDIATE / 4)?;
    encoder.buffer_barrier(&scratch.act);
    encode_down(encoder, scratch, down)
}

fn encode_gate_up(
    encoder: &Encoder,
    scratch: &Scratch,
    gate: &QuantizedBuffer,
    up: &QuantizedBuffer,
    groups: usize,
) -> Result<(), GpuError> {
    let (_, gate_packed, gate_scales, gate_biases) = gate.require_q4()?;
    let (_, up_packed, up_scales, up_biases) = up.require_q4()?;
    for (slot, buffer) in [
        &scratch.normed,
        gate_packed,
        gate_scales,
        gate_biases,
        up_packed,
        up_scales,
        up_biases,
        &scratch.act,
    ]
    .into_iter()
    .enumerate()
    {
        encoder.bind(slot, buffer);
    }
    encoder.dispatch_threadgroups(GATE_UP_ACT_KERNEL, groups, 1, 64)
}

fn encode_down(
    encoder: &Encoder,
    scratch: &Scratch,
    down: &QuantizedBuffer,
) -> Result<(), GpuError> {
    let (_, down_packed, down_scales, down_biases) = down.require_q4()?;
    for (slot, buffer) in [
        &scratch.act,
        down_packed,
        down_scales,
        down_biases,
        &scratch.x,
    ]
    .into_iter()
    .enumerate()
    {
        encoder.bind(slot, buffer);
    }
    encoder.dispatch_threadgroups(DOWN_ADD_KERNEL, HIDDEN / 4, 1, 32)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn allocation(address: u64, bytes: usize) -> Allocation {
        Allocation { address, bytes }
    }

    #[test]
    fn fused_mlp_rejects_every_invalid_binding() {
        let matrix = |rows, cols| Matrix {
            packed_rank: 2,
            rows,
            cols,
            tensors: [
                allocation(0x1000_0000, rows * cols / 2),
                allocation(0x2000_0000, rows * cols / 32),
                allocation(0x3000_0000, rows * cols / 32),
            ],
        };
        let matrices = [
            matrix(INTERMEDIATE, HIDDEN),
            matrix(INTERMEDIATE, HIDDEN),
            matrix(HIDDEN, INTERMEDIATE),
        ];
        let scratch = [
            allocation(0x4000_0000, HIDDEN * 4),
            allocation(0x5000_0000, INTERMEDIATE * 4),
            allocation(0x6000_0000, HIDDEN * 4),
        ];
        let fits = |m, [n, a, x]: [Allocation; 3]| layer_fits(m, n, a, x);
        assert!(fits(matrices, scratch));
        for i in 0..3 {
            let mut wrong_rank = matrices;
            wrong_rank[i].packed_rank = 3;
            assert!(!fits(wrong_rank, scratch));
            let mut short = scratch;
            short[i].bytes -= 1;
            assert!(!fits(matrices, short));
            let mut unaligned = scratch;
            unaligned[i].address += 1;
            assert!(!fits(matrices, unaligned));
            for j in 0..3 {
                if i != j {
                    let mut aliases = scratch;
                    aliases[i].address = aliases[j].address;
                    assert!(!fits(matrices, aliases));
                }
            }
            let mut bad = matrices;
            bad[i].cols += 64;
            assert!(!fits(bad, scratch));
            let mut bad = matrices;
            bad[i].rows -= 4;
            assert!(!fits(bad, scratch));
            for slot in 0..3 {
                let mut bad = matrices;
                bad[i].tensors[slot].bytes -= 1;
                assert!(!fits(bad, scratch));
                for dst in &scratch[1..] {
                    let mut bad = matrices;
                    bad[i].tensors[slot].address = dst.address + 16;
                    assert!(!fits(bad, scratch));
                }
            }
        }
    }
}

#[cfg(all(test, feature = "device-tests"))]
mod device_tests;
