//! The routing probe.
//!
//! The program prints the routing this machine resolves to, and the routing
//! a set of other machines resolves to, as JSON on standard output, so two
//! machines can be compared without a bespoke parser.
//!
//! # What the routing is
//!
//! The routing says which kernel file serves each family on a device. It is
//! resolved once, when the device opens, and it is held for the life of the
//! process. The probe prints the plan the process resolved and the number of
//! times the plan was resolved, so the lock can be seen rather than believed.
//!
//! # What the other machines are
//!
//! The probe resolves the routing for a set of devices the machine it runs on
//! is not. The routing resolves over two facts and not over hardware, so
//! those plans are the plans those machines get. They cover the two machines
//! the per-machine selection table names and a chip the table does not name,
//! which is the case the fallback answers.
//!
//! # What the numbers mean
//!
//! There are no timings in this probe. The round is about which kernel a
//! device runs and not about what that kernel costs.

use std::process::ExitCode;

use metal::identity::GpuFamily;
use metal::metallib::machine_sections;
use metal::nn::Device;
use metal::routing::{self, DeviceFacts, RoutingOrigin, RoutingPlan};
use serde::Serialize;

/// The devices the probe resolves the routing for beside its own.
///
/// The two the table names come first, and the chip the table does not name
/// comes last with both Metal versions, because that is the case the
/// fallback answers.
const OTHER_DEVICES: &[(&str, GpuFamily, GpuFamily)] = &[
    ("the M5 Max", GpuFamily::Apple10, GpuFamily::Metal4),
    ("the M2 Ultra", GpuFamily::Apple8, GpuFamily::Metal4),
    (
        "a chip the table does not name",
        GpuFamily::Apple9,
        GpuFamily::Metal4,
    ),
    (
        "a chip the table does not name, on the older stack",
        GpuFamily::Apple9,
        GpuFamily::Metal3,
    ),
];

/// One family's chosen kernel.
#[derive(Debug, Serialize)]
struct FamilyRecord {
    /// The family's name.
    pub family: &'static str,
    /// The kernel file the family runs on.
    pub kernel: &'static str,
}

/// One device's resolved routing.
#[derive(Debug, Serialize)]
struct PlanRecord {
    /// The device the record is for.
    pub device: String,
    /// The chip's own generation.
    pub architecture: Option<&'static str>,
    /// The Metal version the device runs.
    pub metal_version: Option<&'static str>,
    /// Where the plan came from.
    pub origin: &'static str,
    /// Every family's chosen kernel.
    pub families: Vec<FamilyRecord>,
}

/// One section of the per-machine selection table.
#[derive(Debug, Serialize)]
struct SectionRecord {
    /// The architecture the section names.
    pub architecture: String,
    /// The Metal version the section names.
    pub metal_version: String,
    /// The kernels the section names.
    pub kernels: Vec<String>,
}

/// The whole payload.
#[derive(Debug, Serialize)]
struct Payload {
    /// The device the probe ran on.
    pub device: String,
    /// The routing this machine resolved to.
    pub routing: PlanRecord,
    /// How many times the process resolved its routing plan.
    pub resolution_count: usize,
    /// The routing other devices resolve to.
    pub other_devices: Vec<PlanRecord>,
    /// The sections of the per-machine selection table.
    pub table: Vec<SectionRecord>,
}

fn main() -> ExitCode {
    match run() {
        Ok(payload) => {
            println!("{payload}");
            ExitCode::SUCCESS
        }
        Err(message) => {
            eprintln!("route-probe: {message}");
            ExitCode::FAILURE
        }
    }
}

/// Run the probe and render its payload.
fn run() -> Result<String, String> {
    let device = Device::open(&[]).map_err(|error| error.to_string())?;
    let name = device.name();
    let plan = device.routing();

    let other_devices = OTHER_DEVICES
        .iter()
        .map(|(label, architecture, metal_version)| {
            let facts = DeviceFacts::stated(*architecture, *metal_version);
            let resolved = RoutingPlan::resolve(facts)
                .map_err(|error| error.to_string())
                .unwrap_or_else(|error| panic!("the routing does not resolve: {error}"));
            record(label, &resolved)
        })
        .collect();

    let payload = Payload {
        device: name.clone(),
        routing: record(&name, plan),
        resolution_count: routing::resolution_count(),
        other_devices,
        table: machine_sections()
            .into_iter()
            .map(|(architecture, metal_version, kernels)| SectionRecord {
                architecture,
                metal_version,
                kernels,
            })
            .collect(),
    };

    serde_json::to_string(&payload).map_err(|error| error.to_string())
}

/// Render one resolved routing.
fn record(device: &str, plan: &RoutingPlan) -> PlanRecord {
    PlanRecord {
        device: device.to_owned(),
        architecture: plan.architecture().map(GpuFamily::name),
        metal_version: plan.metal_version().map(GpuFamily::name),
        origin: match plan.origin() {
            RoutingOrigin::Table => "the table names this machine",
            RoutingOrigin::Fallback => {
                "no section names this chip, so the newest set its Metal version supports was taken"
            }
            RoutingOrigin::Unrouted => {
                "the device reported no chip and no Metal version, so the shipped kernels were taken"
            }
        },
        families: plan
            .choices()
            .iter()
            .map(|choice| FamilyRecord {
                family: choice.family,
                kernel: choice.kernel,
            })
            .collect(),
    }
}
