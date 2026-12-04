//! Archive-first pipeline acquisition, with the call sites counted.
//!
//! The rule this module exists to hold is the order of operations, not the
//! result. A loaded binary archive is asked first. A pipeline the archive
//! returns is a hit, because `MTL4Archive` holds only binaries it captured and
//! cannot silently fall back to compiling. Only when every loaded archive has
//! returned no pipeline is a compiler asked at all.
//!
//! Three counters record what actually happened, and each sits at exactly one
//! site:
//!
//! * [`AcquireCounters::archive_hits`] rises where a loaded archive returned a
//!   pipeline.
//! * [`AcquireCounters::compiler_requests`] rises at the one place a pipeline
//!   is requested from a compiler.
//! * [`AcquireCounters::compiler_constructions`] rises at the one place a
//!   compiler instance is created.
//!
//! The lookup array attached to the compiler task options is a speed hint
//! Metal documents for reducing compilation time. It is never counted as a hit
//! and never read as evidence that nothing was compiled: the header promises
//! no hit or miss report, so the counters are the only evidence.

use std::collections::HashMap;
use std::ffi::c_void;
use std::fmt;
use std::path::Path;
use std::ptr::NonNull;

use mtl::prelude::{ProtocolObject, Retained};
use mtl::{
    MTL4Archive, MTL4ArchiveExt, MTL4Compiler, MTL4CompilerDescriptor, MTL4CompilerExt,
    MTL4CompilerTaskOptions, MTL4ComputePipelineDescriptor, MTL4LibraryFunctionDescriptor,
    MTL4SpecializedFunctionDescriptor, MTLComputePipelineState, MTLDevice, MTLDeviceExt,
    MTLFunctionConstantValues, MetalError,
};

use crate::identity::{ConstantValue, FunctionConstant, GpuIdentity, PipelineKey};
use crate::metallib::KERNEL_METALLIB;

/// The namespace an archive's captured binaries belong to.
///
/// This is the part of the key that says *which machine and which metallib*
/// compiled the bytes. An archive is consulted only when this matches the
/// requesting key, so isolation never rests on Metal's own label lookup: the
/// label identifies a descriptor, and this tuple is what decides whether the
/// bytes behind it may be reused at all.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ArchiveNamespace {
    metallib_digest: [u8; 32],
    os_build: String,
    gpu: GpuIdentity,
}

impl ArchiveNamespace {
    /// The namespace a key's pipelines belong to.
    pub fn of(key: &PipelineKey) -> Self {
        Self {
            metallib_digest: key.metallib_digest(),
            os_build: key.os_build().to_owned(),
            gpu: key.gpu().clone(),
        }
    }
}

/// One loaded capture and the namespace it was compiled for.
struct LoadedArchive {
    namespace: ArchiveNamespace,
    archive: Retained<ProtocolObject<dyn MTL4Archive>>,
}

/// What the acquire path actually did.
///
/// Every field is a count of a real call site. Reading these is the only way
/// to tell a hit from a compile, because neither the lookup array nor the
/// task status reports it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AcquireCounters {
    /// Pipelines a loaded archive returned.
    pub archive_hits: u64,
    /// Requests made to a compiler for a pipeline.
    pub compiler_requests: u64,
    /// Compiler instances created.
    pub compiler_constructions: u64,
}

/// The runtime surface that hands out compute pipeline states.
///
/// It holds the loaded captures, creates a compiler only when a request
/// actually needs one, and reuses the pipeline state it already handed out for
/// a key it has seen.
pub struct PipelineAcquirer {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    archives: Vec<LoadedArchive>,
    compiler: Option<Retained<ProtocolObject<dyn MTL4Compiler>>>,
    pipelines: HashMap<PipelineKey, Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    counters: AcquireCounters,
}

impl PipelineAcquirer {
    /// Open an acquirer over the default device and the committed metallib.
    pub fn new() -> Result<Self, AcquireError> {
        crate::runtime::ensure_agx_watchdog_env();
        let device = <dyn MTLDevice>::system_default().ok_or(AcquireError::NoDefaultDevice)?;
        Ok(Self::with_device(device))
    }

    /// Open an acquirer over a device the caller already holds.
    pub fn with_device(device: Retained<ProtocolObject<dyn MTLDevice>>) -> Self {
        Self {
            device,
            archives: Vec::new(),
            compiler: None,
            pipelines: HashMap::new(),
            counters: AcquireCounters::default(),
        }
    }

    /// The device pipelines are compiled for.
    pub fn device(&self) -> &ProtocolObject<dyn MTLDevice> {
        &self.device
    }

    /// What the acquire path has done so far.
    pub fn counters(&self) -> AcquireCounters {
        self.counters
    }

    /// Load a captured archive from disk for one namespace.
    ///
    /// The caller states which namespace these bytes belong to. Nothing is
    /// inferred from the path or the bytes, because content identity is not
    /// ownership and a label is not a namespace.
    ///
    /// # Errors
    ///
    /// Returns [`AcquireError::Archive`] when Metal cannot load the path.
    pub fn load_archive(
        &mut self,
        namespace: ArchiveNamespace,
        path: &Path,
    ) -> Result<(), AcquireError> {
        let archive = self
            .device
            .new_archive_with_path(path)
            .map_err(AcquireError::Archive)?;
        self.archives.push(LoadedArchive { namespace, archive });
        Ok(())
    }

    /// How many archives are loaded, across every namespace.
    pub fn archive_count(&self) -> usize {
        self.archives.len()
    }

    /// Return the pipeline state for `key`.
    ///
    /// A key already handed out returns the same handle, so a caller that asks
    /// twice pays for one pipeline. Otherwise every loaded archive in this
    /// key's namespace is asked in turn. A pipeline any of them returns is a
    /// hit and ends the search. Only a search that comes back empty from all of
    /// them reaches a compiler.
    ///
    /// # Errors
    ///
    /// Returns [`AcquireError::Library`] when the committed metallib cannot be
    /// opened, and [`AcquireError::Compiler`] when every archive missed and
    /// the compiler refused the request.
    pub fn acquire(
        &mut self,
        key: &PipelineKey,
    ) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, AcquireError> {
        // The handle is returned by value. Handing back a borrow of the table
        // would keep `self` borrowed for the whole call and leave no room to
        // write the table or the counters on the paths below.
        if let Some(existing) = self.pipelines.get(key) {
            return Ok(existing.clone());
        }

        let library = self
            .device
            .new_library_with_data(KERNEL_METALLIB)
            .map_err(AcquireError::Library)?;
        let descriptor = descriptor_for(key, &library);

        let namespace = ArchiveNamespace::of(key);
        // The candidate handles are taken out of the acquirer first. Holding
        // the archives borrowed across the loop would keep `self` borrowed while
        // the counters and the handle table are written to.
        let candidates: Vec<_> = self
            .archives
            .iter()
            .filter(|loaded| loaded.namespace == namespace)
            .map(|loaded| loaded.archive.clone())
            .collect();

        for archive in &candidates {
            // `MTL4Archive` returns only binaries it captured, so a returned
            // pipeline cannot be a compile that happened to be reported here.
            if let Ok(pipeline) = archive.new_compute_pipeline_state_with_descriptor(&descriptor) {
                self.counters.archive_hits += 1;
                return Ok(self
                    .pipelines
                    .entry(key.clone())
                    .or_insert(pipeline)
                    .clone());
            }
        }

        // Every archive in this namespace returned no pipeline. This is the
        // only site that asks a compiler for a pipeline, and the only site
        // that counts having asked. The compiler handle is cloned out because
        // the request is counted on `self` before it is made.
        let compiler = self.compiler()?;
        self.counters.compiler_requests += 1;

        // The lookup array is a hint, and Metal documents it as able to reduce
        // compilation time by reusing data from the archives it is given. That
        // reuse is still reuse of binary data, so this array carries exactly the
        // namespace-filtered candidates the explicit lookup used — never an
        // archive from another namespace. Not counting the array as a hit is
        // not namespace isolation; passing it out-of-namespace archives would
        // defeat the isolation the filter above establishes.
        //
        // The array is never counted as a hit and never read as evidence that
        // nothing was compiled: the header promises no hit or miss report.
        let options = MTL4CompilerTaskOptions::new();
        if !candidates.is_empty() {
            let hints: Vec<_> = candidates.iter().map(|archive| archive.as_ref()).collect();
            options.set_lookup_archives(Some(&hints));
        }

        let pipeline = compiler
            .new_compute_pipeline_state_with_descriptor_compiler_task_options_error(
                &descriptor,
                Some(&options),
            )
            .map_err(AcquireError::Compiler)?;

        Ok(self
            .pipelines
            .entry(key.clone())
            .or_insert(pipeline)
            .clone())
    }

    /// The one site that creates a compiler instance.
    ///
    /// A compiler is created when a request first needs one and is kept after
    /// that, so a run that compiles twice constructs one compiler and counts
    /// one construction against two requests.
    fn compiler(&mut self) -> Result<Retained<ProtocolObject<dyn MTL4Compiler>>, AcquireError> {
        if self.compiler.is_none() {
            let descriptor = MTL4CompilerDescriptor::new();
            let compiler = self
                .device
                .new_compiler_with_descriptor(&descriptor)
                .map_err(AcquireError::CompilerConstruction)?;
            self.compiler = Some(compiler);
            self.counters.compiler_constructions += 1;
        }
        Ok(self.compiler.as_ref().expect("just set above").clone())
    }
}

/// Build the four descriptor layers Metal wants for one pipeline identity.
///
/// The descriptor label is the whole canonical key encoding, so the label and
/// the key always describe the same thing. Nothing in here writes a label by
/// hand: a caller cannot produce or separate a real key by editing one.
fn descriptor_for(
    key: &PipelineKey,
    library: &Retained<ProtocolObject<dyn mtl::MTLLibrary>>,
) -> Retained<MTL4ComputePipelineDescriptor> {
    let library_function = MTL4LibraryFunctionDescriptor::new();
    library_function.set_library(Some(&**library));
    library_function.set_name(Some(key.function_name()));

    let constants = MTLFunctionConstantValues::new();
    for constant in key.constants() {
        set_constant(&constants, *constant);
    }

    let specialized = MTL4SpecializedFunctionDescriptor::new();
    specialized.set_function_descriptor(Some(&*library_function));
    specialized.set_constant_values(Some(&*constants));

    let descriptor = MTL4ComputePipelineDescriptor::new();
    descriptor.set_compute_function_descriptor(Some(&*specialized));
    descriptor.set_label(Some(&key.descriptor_label()));
    descriptor
}

/// Hand one typed constant value to Metal at its index.
///
/// The setter takes a raw pointer, so the value it points at is an owned local
/// that outlives the call and matches the declared type. The pointer is built
/// from a safe reference, which is why this module contains no `unsafe`.
///
/// The device surface specializes the same way when it opens a device, so the
/// one implementation is shared rather than written twice.
pub(crate) fn set_constant(constants: &MTLFunctionConstantValues, constant: FunctionConstant) {
    // One arm per supported type, each binding the value the declared type
    // requires. The macro keeps the pointer construction and the index in one
    // place instead of repeating them per arm.
    macro_rules! set {
        ($value:expr) => {{
            let value = $value;
            let pointer = NonNull::from(&value).cast::<c_void>();
            constants.set_constant_value_type_at_index(
                pointer,
                constant.value().as_mtl(),
                constant.index() as usize,
            );
        }};
    }

    match constant.value() {
        ConstantValue::Float(value) => set!(value),
        ConstantValue::Int(value) => set!(value),
        ConstantValue::UInt(value) => set!(value),
        ConstantValue::Bool(value) => set!(value),
    }
}

/// Why a pipeline could not be handed out.
#[derive(Debug)]
pub enum AcquireError {
    /// No default Metal device on this machine.
    NoDefaultDevice,
    /// The committed metallib could not be opened.
    Library(MetalError),
    /// A captured archive could not be loaded.
    Archive(MetalError),
    /// A compiler could not be created.
    CompilerConstruction(MetalError),
    /// The compiler refused to produce the pipeline.
    Compiler(MetalError),
}

impl fmt::Display for AcquireError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoDefaultDevice => formatter.write_str("no default Metal device on this machine"),
            Self::Library(error) => {
                write!(formatter, "could not open the committed metallib: {error}")
            }
            Self::Archive(error) => write!(formatter, "could not load the archive: {error}"),
            Self::CompilerConstruction(error) => {
                write!(formatter, "could not create a compiler: {error}")
            }
            Self::Compiler(error) => write!(formatter, "the compiler refused the request: {error}"),
        }
    }
}

impl std::error::Error for AcquireError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::NoDefaultDevice => None,
            Self::Library(error)
            | Self::Archive(error)
            | Self::CompilerConstruction(error)
            | Self::Compiler(error) => Some(error),
        }
    }
}
