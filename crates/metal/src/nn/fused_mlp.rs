//! Optional pipelines for the fused single-token MLP.
use super::{
    gemv_p1_enabled, q4_row_consolidated, row_fused, row_splitk_enabled, specialized_function,
    Buffer, Device, Encoder, GpuError,
};
use crate::metallib::FUSED_MLP_METALLIB;
use mtl::prelude::ProtocolObject;
use mtl::{MTLBuffer, MTLComputeCommandEncoderExt, MTLComputePipelineState, MTLDeviceExt};

pub const GATE_UP_ACT_KERNEL: &str = "gate_up_act";
pub const DOWN_ADD_KERNEL: &str = "down_add";

fn pipeline_fits(width: usize, limit: usize, threads: usize) -> bool {
    width == 32 && limit >= threads
}

fn eligible(
    enabled: bool,
    table: bool,
    row: bool,
    consolidated: bool,
    fused: bool,
    split_k: bool,
    p1: bool,
) -> bool {
    enabled && table && row && consolidated && !fused && !split_k && !p1
}

impl Device {
    /// The device facts, selected projection and compiled variant admit the suffix.
    pub fn supports_fused_mlp(&self) -> bool {
        eligible(
            !self.overrides.disable_fused_mlp,
            self.routing.supports_fused_mlp(),
            self.supports_row_matmul(),
            q4_row_consolidated(),
            row_fused(),
            row_splitk_enabled(),
            gemv_p1_enabled(),
        )
    }

    /// Install the pair only after both pipelines have passed their geometry checks.
    pub fn prepare_fused_mlp(&mut self) -> Result<(), GpuError> {
        self.prepare_with_lookup(|name| name)
    }

    fn prepare_with_lookup(
        &mut self,
        mut lookup: impl FnMut(&'static str) -> &'static str,
    ) -> Result<(), GpuError> {
        if !self.supports_fused_mlp() {
            return Err(GpuError::Encode("fused MLP route unavailable".into()));
        }
        let library = self
            .metal
            .new_library_with_data(FUSED_MLP_METALLIB)
            .map_err(GpuError::Library)?;
        let mut prepare = |name, threads| {
            let function = specialized_function(&library, lookup(name))?;
            let state = self
                .metal
                .new_compute_pipeline_state_with_function(&function)
                .map_err(|source| GpuError::Pipeline {
                    kernel: name.to_string(),
                    source,
                })?;
            if !pipeline_fits(
                state.thread_execution_width(),
                state.max_total_threads_per_threadgroup(),
                threads,
            ) {
                return Err(GpuError::Encode(format!(
                    "unsupported threadgroup for {name}"
                )));
            }
            Ok((name, state))
        };
        let pair = [
            prepare(GATE_UP_ACT_KERNEL, 64)?,
            prepare(DOWN_ADD_KERNEL, 32)?,
        ];
        self.pipelines.extend(pair);
        Ok(())
    }
}

impl Buffer {
    /// GPU address of the byte range bound by `Encoder::bind`.
    pub fn gpu_address(&self) -> u64 {
        self.inner.gpu_address() + self.span.start() as u64
    }
}

impl Encoder<'_> {
    /// Make writes to this buffer visible to the next compute dispatch.
    pub fn buffer_barrier(&self, buffer: &Buffer) {
        self.open()
            .encoder
            .memory_barrier_with_resources(&[ProtocolObject::from_ref(&*buffer.inner)]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::identity::GpuFamily::{self, Apple10, Apple7, Apple8, Apple9, Metal3, Metal4};
    use crate::routing::{DeviceFacts, RoutingPlan};

    #[test]
    fn fused_mlp_requires_each_route_condition() {
        let supported = [true, true, true, true, false, false, false];
        let fits = |[enabled, table, row, consolidated, fused, split_k, p1]: [bool; 7]| {
            eligible(enabled, table, row, consolidated, fused, split_k, p1)
        };
        for i in 0..7 {
            let mut flags = supported;
            flags[i] = !flags[i];
            assert!(!fits(flags));
            flags[i] = !flags[i];
            assert!(fits(flags));
        }
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn kernel_overrides_disable_device_capabilities() {
        let mut device = Device::open(&[]).expect("Metal device opens");
        assert!(device.supports_gdn_decode_opt());

        device.set_overrides_for_test(crate::routing::KernelOverrides::parse(
            "fused_mlp,q4_decode_pair,gdn_decode_opt",
        ));
        assert!(!device.supports_fused_mlp());
        assert_eq!(device.q4_decode_pair_for(1, 5120, 5120), None);
        assert!(!device.supports_gdn_decode_opt());
    }

    #[cfg(feature = "device-tests")]
    #[test]
    #[ignore = "requires an eligible fused-MLP device"]
    fn fused_mlp_pair_builder_retries_after_each_lookup_failure() {
        let names = [GATE_UP_ACT_KERNEL, DOWN_ADD_KERNEL];
        for (index, missing) in names.into_iter().enumerate() {
            let mut device = Device::open(&[super::super::Q4_ROW_KERNEL]).unwrap();
            let before = device.pipelines.len();
            let mut seen = Vec::new();
            let result = device.prepare_with_lookup(|name| {
                seen.push(name);
                if name == missing {
                    "absent_for_test"
                } else {
                    name
                }
            });
            assert!(
                matches!(result, Err(GpuError::MissingKernel(name)) if name == "absent_for_test")
            );
            assert_eq!(seen, names[..=index]);
            assert_eq!(device.pipelines.len(), before);
            assert!(names.iter().all(|key| !device.pipelines.contains_key(key)));
            device.prepare_fused_mlp().unwrap();
            assert_eq!(device.pipelines.len(), before + 2);
            assert!(names.iter().all(|key| device.pipelines.contains_key(key)));
        }
        println!("lookup_failures=first,second retry=both");
    }

    #[test]
    fn fused_mlp_device_route_and_pipeline_limits() {
        for architecture in [
            None,
            Some(Apple7),
            Some(Apple8),
            Some(Apple9),
            Some(Apple10),
        ] {
            for metal_version in [None, Some(Metal3), Some(Metal4)] {
                let plan = RoutingPlan::resolve(DeviceFacts {
                    architecture,
                    metal_version,
                })
                .unwrap();
                assert_eq!(
                    plan.supports_fused_mlp(),
                    matches!(architecture, Some(GpuFamily::Apple8 | GpuFamily::Apple10))
                        && metal_version == Some(Metal4)
                );
            }
        }
        for threads in [32, 64] {
            assert!(pipeline_fits(32, threads, threads));
            assert!(!pipeline_fits(16, threads, threads));
            assert!(!pipeline_fits(32, threads - 1, threads));
        }
    }
}
