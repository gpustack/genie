//! One compiled, loaded program of the private interface.
//!
//! The program's source and constant blob live in the lane's per-user cache,
//! named by a digest of both, because the service keys its compilation on
//! exactly that pair. Compile, load and the description of the loaded
//! program's procedures run as one piece of the serial queue's work: a
//! service that stopped answering is found by the caller's deadline, not by
//! a hang. An evaluation is enqueued after its command buffer commits,
//! shares the handoff's event by its Mach port, and reports through its
//! completion handler once the service settles it.

use core::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use block2::RcBlock;
use objc2::rc::Retained;
use objc2::runtime::AnyObject;
use objc2_foundation::{NSArray, NSDictionary, NSNumber, NSURL};

use crate::private::handoff::{Handoff, Report};
use crate::private::queue::{SerialQueue, WaitError};
use crate::private::surface::Surface;
use crate::private::{call, check_client_result, ns_string, object, Api, Id, QOS_USER_INITIATED};

/// How the program could not be built, loaded or run.
pub type ProgramError = String;

/// Bound for unloading a compiled ANE program while idle (`~3-4 ms`) and
/// reloading it on wake (`~50-150 ms`).
///
/// Generous enough for a busy host while retiring a stalled ANE service
/// promptly instead of holding inference.
pub const RELOAD_LIMIT: Duration = Duration::from_secs(10);

/// The bounds a program's calls wait under.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    /// How long compile and load may take: several times the longest cold
    /// compile measured, so a busy Mac still finishes and only a service
    /// that stopped answering runs out of it.
    pub build: Duration,
    /// How long one evaluation's enqueue may take.
    pub evaluate: Duration,
}

/// One procedure of the loaded program, as the program's own description
/// states it: the function's name, its inputs' names and their symbol
/// indices, and its one output's symbol.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Procedure {
    pub function: String,
    pub inputs: Vec<String>,
    pub input_symbols: Vec<u32>,
    pub output_symbol: u32,
}

/// FNV-1a over `bytes`, continuing `hash`: the digest that names the cache's
/// directory and the service's key.
fn fnv1a(bytes: &[u8], hash: u64) -> u64 {
    let mut hash = hash;
    for byte in bytes {
        hash = (hash ^ u64::from(*byte)).wrapping_mul(10_995_116_282_111);
    }
    hash
}

fn hex(value: u64) -> String {
    format!("{value:016x}")
}

/// Whether `file` holds `bytes` and nothing else.
fn holds(file: &std::path::Path, bytes: &[u8]) -> bool {
    match std::fs::read(file) {
        Ok(contents) => contents == bytes,
        Err(_) => false,
    }
}

/// Write `file` whole, so a reader in another process never sees a partial
/// file.
fn write_whole(file: &std::path::Path, bytes: &[u8]) -> Result<(), ProgramError> {
    let partial = file.with_extension(format!("{}.partial", std::process::id()));
    std::fs::write(&partial, bytes)
        .map_err(|error| format!("unable to write {}: {error}", partial.display()))?;
    std::fs::rename(&partial, file)
        .map_err(|error| format!("unable to place {}: {error}", file.display()))?;
    Ok(())
}

/// The program's state, shared between the program and the queue's work.
struct Inner {
    api: &'static Api,
    model: Id,
    procedures: Vec<Procedure>,
    loaded: AtomicBool,
    serial: SerialQueue,
}

// SAFETY: the model object is retained, the queue owns its own thread, and
// the worker touches only these.
unsafe impl Send for Inner {}
unsafe impl Sync for Inner {}

/// The reference a binding holds to its program.
pub struct Binding {
    inner: Arc<Inner>,
    procedure: Id,
    inputs: Id,
    input_indices: Id,
    outputs: Id,
    output_indices: Id,
    /// The surfaces the request's arrays wrap, kept alive with the binding.
    _surfaces: Vec<Surface>,
}

// SAFETY: the request's arrays are immutable and the surfaces are shared
// with the service only through them.
unsafe impl Send for Binding {}
unsafe impl Sync for Binding {}

/// A loaded program.
pub struct Program {
    inner: Arc<Inner>,
}

// SAFETY: as `Inner`.
unsafe impl Send for Program {}
unsafe impl Sync for Program {}

impl Program {
    /// Write the source and the constants into the cache, then compile, load
    /// and describe the program, on the serial queue, under `limits.build`.
    pub fn build(mil: &str, constants: &[u8], limits: Limits) -> Result<Program, ProgramError> {
        let api = crate::private::api()?;
        let key = hex(fnv1a(
            constants,
            fnv1a(mil.as_bytes(), 14_695_981_039_346_656_037),
        ));
        let directory = crate::private::cache_directory()?.join(&key);
        std::fs::create_dir_all(&directory)
            .map_err(|error| format!("unable to create {}: {error}", directory.display()))?;
        let mil_path = directory.join("model.mil");
        let weights_path = directory.join("weights.bin");
        if !holds(&mil_path, mil.as_bytes()) {
            write_whole(&mil_path, mil.as_bytes())?;
        }
        if !holds(&weights_path, constants) {
            write_whole(&weights_path, constants)?;
        }
        let serial = api.queue.clone();
        let build = move || -> Result<(Id, Vec<Procedure>), ProgramError> {
            let url_directory = directory.clone();
            let key = key.clone();
            call(
                || {
                    let url = NSURL::fileURLWithPath_isDirectory(
                        &ns_string(&url_directory.to_string_lossy()),
                        true,
                    );
                    let key = ns_string(&key);
                    // SAFETY: the encodings are the checked ones; both
                    // arguments are live objects, and the selector returns a
                    // new reference the lane retains.
                    let model = unsafe {
                        crate::private::msg_send2::<*mut AnyObject, *mut AnyObject, *mut AnyObject>(
                            api.model,
                            "modelAtURL:key:",
                            object(&url),
                            object(&key),
                        )
                    };
                    if model.is_null() {
                        return Err("ANE model creation failed".into());
                    }
                    Ok(unsafe { Id::retain(model) })
                },
                "model creation",
            )
            .and_then(|model| {
                Self::compile_load_describe(api, &model).map(|procedures| (model, procedures))
            })
        };
        let (model, procedures) = serial.call(build, limits.build).map_err(|error| {
            wait_error(
                error,
                "the Neural Engine did not compile and load the program",
                limits.build,
            )
        })??;
        Ok(Program {
            inner: Arc::new(Inner {
                api,
                model,
                procedures,
                loaded: AtomicBool::new(true),
                serial,
            }),
        })
    }

    /// Compile if the service has no compilation of the model, load it, and
    /// read the loaded model's own description of its procedures.
    fn compile_load_describe(
        api: &'static Api,
        model: &Id,
    ) -> Result<Vec<Procedure>, ProgramError> {
        let compiled: bool = call(
            || {
                // SAFETY: one object argument, boolean result.
                let success = unsafe {
                    crate::private::msg_send1::<*mut AnyObject, bool>(
                        api.client.as_ptr(),
                        "compiledModelExistsFor:",
                        model.as_ptr(),
                    )
                };
                Ok(success)
            },
            "compiled model lookup",
        )?;
        if !compiled {
            call(
                || {
                    let mut error: *mut AnyObject = std::ptr::null_mut();
                    let options = compile_options()?;
                    // SAFETY: four arguments in the checked order: model,
                    // options, qos, error out-pointer.
                    let success = unsafe {
                        crate::private::msg_send4::<
                            *mut AnyObject,
                            *mut AnyObject,
                            u32,
                            *mut *mut AnyObject,
                            bool,
                        >(
                            api.client.as_ptr(),
                            "compileModel:options:qos:error:",
                            model.as_ptr(),
                            object(&options),
                            QOS_USER_INITIATED,
                            std::ptr::addr_of_mut!(error),
                        )
                    };
                    check_client_result(success, std::ptr::addr_of_mut!(error), "compilation")
                },
                "compilation",
            )?;
        }
        load_model(api, model)?;
        describe(api, model)
    }

    /// The procedures the loaded program describes, by index.
    pub fn procedures(&self) -> &[Procedure] {
        &self.inner.procedures
    }

    /// The index of the named function among the program's procedures.
    pub fn procedure(&self, function: &str) -> Result<usize, ProgramError> {
        self.inner
            .procedures
            .iter()
            .position(|procedure| procedure.function == function)
            .ok_or_else(|| format!("ANE program has no function {function}"))
    }

    /// The input names of one procedure, in the order its request binds.
    pub fn inputs(&self, procedure: usize) -> &[String] {
        &self.inner.procedures[procedure].inputs
    }

    /// Build the request's arrays for one procedure over `inputs` and
    /// `output`.
    ///
    /// The caller passes the surfaces in the order [`Program::inputs`]
    /// names, which is the description's own order; the request's indices
    /// are the description's own symbol indices.
    pub fn bind(
        &self,
        procedure: usize,
        inputs: &[Surface],
        output: &Surface,
    ) -> Result<Binding, ProgramError> {
        let called = &self.inner.procedures[procedure];
        if inputs.len() != called.inputs.len() {
            return Err(format!(
                "ANE program input count mismatch: the procedure takes {} and {} were bound",
                called.inputs.len(),
                inputs.len()
            ));
        }
        call(
            || {
                let mut objects: Vec<Retained<AnyObject>> = Vec::with_capacity(inputs.len() + 1);
                for surface in inputs.iter().chain(std::iter::once(output)) {
                    // SAFETY: one pointer argument; the class returns a new
                    // wrapper over the surface.
                    let object = unsafe {
                        crate::private::msg_send1::<*mut c_void, *mut AnyObject>(
                            self.inner.api.surface,
                            "objectWithIOSurface:",
                            surface.handle(),
                        )
                    };
                    if object.is_null() {
                        return Err("ANE surface object creation failed".into());
                    }
                    // SAFETY: a live object the caller may retain,
                    // and the +1 moves into the array's own
                    // reference.
                    let owned = unsafe { Id::retain(object) };
                    let retained = unsafe { owned.into_retained::<AnyObject>() };
                    objects.push(retained);
                }
                let count = inputs.len();
                let input_objects: Vec<&AnyObject> =
                    objects[..count].iter().map(|object| &**object).collect();
                let output_objects: Vec<&AnyObject> = vec![&*objects[count]];
                let indices: Vec<Retained<NSNumber>> = called
                    .input_symbols
                    .iter()
                    .map(|symbol| NSNumber::new_u32(*symbol))
                    .collect();
                let input_indices: Vec<&NSNumber> =
                    indices.iter().map(|number| &**number).collect();
                let output_index = NSNumber::new_u32(called.output_symbol);
                let output_indices: Vec<&NSNumber> = vec![&*output_index];
                let inputs_array = NSArray::from_slice(&input_objects);
                let input_indices_array = NSArray::from_slice(&input_indices);
                let outputs_array = NSArray::from_slice(&output_objects);
                let output_indices_array = NSArray::from_slice(&output_indices);
                let procedure_number = NSNumber::new_u32(procedure as u32);
                Ok(Binding {
                    inner: Arc::clone(&self.inner),
                    procedure: Id::from_retained(procedure_number),
                    inputs: Id::from_retained(inputs_array),
                    input_indices: Id::from_retained(input_indices_array),
                    outputs: Id::from_retained(outputs_array),
                    output_indices: Id::from_retained(output_indices_array),
                    _surfaces: inputs.to_vec(),
                })
            },
            "surface object creation",
        )
    }

    /// Enqueue one evaluation of `binding`, which starts once the shared
    /// event reaches `wait` and raises it to `signal` when done.
    ///
    /// The service requires a completion handler on an evaluation with
    /// shared events; the handoff's own report — which `queue` passes into
    /// the start closure — is what the handler calls on the service's
    /// thread. The request is built and enqueued on the serial queue, under
    /// `limits.evaluate`.
    pub fn enqueue(
        &self,
        binding: &Binding,
        event: &Handoff,
        wait: u64,
        signal: u64,
        limits: Limits,
    ) -> Result<u64, ProgramError> {
        if !self.inner.loaded.load(Ordering::SeqCst) {
            return Err("ANE program is not loaded".into());
        }
        let native = event.event();
        // The service shares the event by its Mach port, which an event
        // Metal's validation layer wraps lacks: it would raise an Objective-C
        // exception the lane's catch turns into an error, but the check says
        // so before the lane builds anything on it.
        let shareable: bool = call(
            || {
                // SAFETY: one selector-and-object pair, boolean result.
                let responds = unsafe {
                    crate::private::msg_send1::<*mut AnyObject, bool>(
                        object(&native),
                        "respondsToSelector:",
                        crate::private::selector("eventPort") as *mut AnyObject,
                    )
                };
                Ok(responds)
            },
            "event port lookup",
        )?;
        if !shareable {
            return Err(
                "the Neural Engine cannot share a Metal event the validation layer wraps".into(),
            );
        }
        let inner = Arc::clone(&self.inner);
        // The handles cross into the worker's closure as raw pointers; the
        // wrapper states what the lane's threading shape guarantees: every
        // object is retained by the binding, and the worker only passes them
        // back into message sends on its own serial thread.
        #[allow(unsafe_code)]
        struct SendHandles {
            event: *mut AnyObject,
            procedure: *mut AnyObject,
            inputs: *mut AnyObject,
            input_indices: *mut AnyObject,
            outputs: *mut AnyObject,
            output_indices: *mut AnyObject,
        }
        // SAFETY: the pointers name retained objects the binding keeps alive
        // for the enqueue's whole life, and the worker only sends messages
        // through them.
        unsafe impl Send for SendHandles {}
        impl SendHandles {
            /// Destructure and evaluate, in the worker's own frame.
            ///
            /// The destructure lives in a method rather than in the worker's
            /// closure, because a closure that takes the wrapper apart
            /// captures the raw fields themselves, and the wrapper is the
            /// whole point.
            fn dispatch(
                self,
                inner: &Arc<Inner>,
                wait: u64,
                signal: u64,
                report: Report,
            ) -> Result<(), ProgramError> {
                let SendHandles {
                    event,
                    procedure,
                    inputs,
                    input_indices,
                    outputs,
                    output_indices,
                } = self;
                evaluate(
                    inner,
                    procedure,
                    inputs,
                    input_indices,
                    outputs,
                    output_indices,
                    event,
                    wait,
                    signal,
                    report,
                )
            }
        }
        let handles = SendHandles {
            event: object(&native),
            procedure: binding.procedure.as_ptr(),
            inputs: binding.inputs.as_ptr(),
            input_indices: binding.input_indices.as_ptr(),
            outputs: binding.outputs.as_ptr(),
            output_indices: binding.output_indices.as_ptr(),
        };
        let binding_inner = Arc::clone(&binding.inner);
        let start = move |shared_event: &mtl::prelude::ProtocolObject<dyn mtl::MTLSharedEvent>,
                          ready: u64,
                          done: u64,
                          report: Report| {
            // The handoff passes the same event object the lane hands to the
            // service; the values carry the ordering.
            let _ = (ready, done);
            let _ = shared_event;
            binding_inner
                .serial
                .call(
                    move || handles.dispatch(&inner, wait, signal, report),
                    limits.evaluate,
                )
                .map_err(|error| match error {
                    WaitError::Deadline => format!(
                        "the Neural Engine did not take the evaluation within {:?}",
                        limits.evaluate
                    ),
                    WaitError::WorkerGone => "the lane's worker thread is gone".to_string(),
                })?
        };
        event
            .queue(wait, signal, start)
            .map_err(|error| error.to_string())
    }

    /// The lane's per-layer wait, through the handoff the evaluation was
    /// queued on.
    pub fn wait(&self, event: &Handoff, job: u64, limits: Limits) -> Result<(), ProgramError> {
        let _ = (self, limits);
        event.wait_job(job).map_err(|error| error.to_string())
    }

    /// Whether the compiled program is currently loaded in ANE memory.
    pub fn is_loaded(&self) -> bool {
        self.inner.loaded.load(Ordering::SeqCst)
    }

    /// Unload the compiled program from ANE memory while keeping its compiled
    /// artifact cached for fast [`Program::restore`], bounded by `limit`.
    pub fn release(&self, limit: Duration) -> Result<(), ProgramError> {
        if !self.inner.loaded.load(Ordering::SeqCst) {
            return Ok(());
        }
        let inner = Arc::clone(&self.inner);
        self.inner
            .serial
            .call(
                move || {
                    if !inner.loaded.load(Ordering::SeqCst) {
                        return Ok(());
                    }
                    let result = unload_model(inner.api, &inner.model);
                    if result.is_ok() {
                        inner.loaded.store(false, Ordering::SeqCst);
                    }
                    result
                },
                limit,
            )
            .map_err(|error| {
                wait_error(error, "the Neural Engine did not unload the program", limit)
            })?
    }

    /// Reload an already-compiled program into ANE memory without triggering a
    /// cold recompile, bounded by `limit`.
    ///
    /// Verifies that the reloaded program describes the exact same procedures;
    /// on any mismatch or error, unloads again before returning `Err`.
    pub fn restore(&self, limit: Duration) -> Result<(), ProgramError> {
        if self.inner.loaded.load(Ordering::SeqCst) {
            return Ok(());
        }
        let inner = Arc::clone(&self.inner);
        self.inner
            .serial
            .call(
                move || {
                    if inner.loaded.load(Ordering::SeqCst) {
                        return Ok(());
                    }
                    let compiled: bool = call(
                        || {
                            // SAFETY: one object argument, boolean result.
                            let success = unsafe {
                                crate::private::msg_send1::<*mut AnyObject, bool>(
                                    inner.api.client.as_ptr(),
                                    "compiledModelExistsFor:",
                                    inner.model.as_ptr(),
                                )
                            };
                            Ok(success)
                        },
                        "compiled model lookup",
                    )?;
                    if !compiled {
                        return Err("ANE program is not compiled".into());
                    }
                    load_existing_model(inner.api, &inner.model)?;
                    match describe(inner.api, &inner.model) {
                        Ok(procedures) if procedures == inner.procedures => {
                            inner.loaded.store(true, Ordering::SeqCst);
                            Ok(())
                        }
                        Ok(_) => {
                            let _ = unload_model(inner.api, &inner.model);
                            Err("ANE program describes other procedures once loaded again".into())
                        }
                        Err(error) => {
                            let _ = unload_model(inner.api, &inner.model);
                            Err(error)
                        }
                    }
                },
                limit,
            )
            .map_err(|error| {
                wait_error(error, "the Neural Engine did not load the program", limit)
            })?
    }

    /// Unload the model, on the serial queue.
    pub fn unload(&self, limits: Limits) -> Result<(), ProgramError> {
        self.release(limits.build)
    }

    /// Load the model again, on the serial queue.
    ///
    /// The procedures a loaded model describes must be the ones it described
    /// the first time; anything else is a different program wearing this
    /// one's key.
    pub fn load(&self, limits: Limits) -> Result<(), ProgramError> {
        self.restore(limits.build)
    }
}

fn wait_error(error: WaitError, what: &str, bound: Duration) -> ProgramError {
    match error {
        WaitError::Deadline => format!("{what} within {bound:?}"),
        WaitError::WorkerGone => "the lane's worker thread is gone".to_string(),
    }
}

/// One evaluation on the serial queue: build the shared events, the request
/// and its completion handler, and ask the client to evaluate.
#[allow(clippy::too_many_arguments)]
fn evaluate(
    inner: &Arc<Inner>,
    procedure: *mut AnyObject,
    inputs: *mut AnyObject,
    input_indices: *mut AnyObject,
    outputs: *mut AnyObject,
    output_indices: *mut AnyObject,
    event: *mut AnyObject,
    wait: u64,
    signal: u64,
    report: Report,
) -> Result<(), ProgramError> {
    let events = call(
        || {
            // SAFETY: the encodings are the checked ones; every argument is
            // a live object or a plain integer.
            let signal_event = unsafe {
                crate::private::msg_send4::<u64, u32, i64, *mut AnyObject, *mut AnyObject>(
                    inner.api.signal_event,
                    "signalEventWithValue:symbolIndex:eventType:sharedEvent:",
                    signal,
                    0,
                    0,
                    event,
                )
            };
            if signal_event.is_null() {
                return Err("ANE event creation failed".into());
            }
            let wait_event = unsafe {
                crate::private::msg_send3::<u64, *mut AnyObject, u64, *mut AnyObject>(
                    inner.api.wait_event,
                    "waitEventWithValue:sharedEvent:eventType:",
                    wait,
                    event,
                    0,
                )
            };
            if wait_event.is_null() {
                return Err("ANE event creation failed".into());
            }
            let signal = unsafe { Id::retain(signal_event) };
            let wait = unsafe { Id::retain(wait_event) };
            // The constructor takes two arrays of events, one per side, each
            // holding this evaluation's single event.
            let signal_object = unsafe { signal.clone_id().into_retained::<AnyObject>() };
            let wait_object = unsafe { wait.clone_id().into_retained::<AnyObject>() };
            let signal_array = NSArray::from_slice(&[&*signal_object]);
            let wait_array = NSArray::from_slice(&[&*wait_object]);
            // SAFETY: two live array objects.
            let shared_events = unsafe {
                crate::private::msg_send2::<*mut AnyObject, *mut AnyObject, *mut AnyObject>(
                    inner.api.events,
                    "sharedEventsWithSignalEvents:waitEvents:",
                    object(&signal_array),
                    object(&wait_array),
                )
            };
            if shared_events.is_null() {
                return Err("ANE event creation failed".into());
            }
            Ok(unsafe { Id::retain(shared_events) })
        },
        "event creation",
    )?;
    let request = call(
        || {
            // SAFETY: nine arguments in the checked order; the weights
            // buffer, the perf stats and the transaction handle are absent
            // objects, sent as null.
            let request = unsafe {
                crate::private::msg_send9::<
                    *mut AnyObject,
                    *mut AnyObject,
                    *mut AnyObject,
                    *mut AnyObject,
                    *mut AnyObject,
                    *mut AnyObject,
                    *mut AnyObject,
                    *mut AnyObject,
                    *mut AnyObject,
                    *mut AnyObject,
                >(
                    inner.api.request,
                    "requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:sharedEvents:transactionHandle:",
                    inputs,
                    input_indices,
                    outputs,
                    output_indices,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    procedure,
                    events.as_ptr(),
                    std::ptr::null_mut(),
                )
            };
            if request.is_null() {
                return Err("ANE request creation failed".into());
            }
            Ok(unsafe { Id::retain(request) })
        },
        "request creation",
    )?;
    call(
        || {
            // The completion handler is a block the request retains; the
            // report runs once, on the service's thread. The block owns one
            // clone of the report, so the handoff keeps hearing about the
            // evaluation after the caller's frame is gone.
            let shared_report = Arc::clone(&report);
            let handler: RcBlock<dyn Fn(objc2::runtime::Bool, *mut objc2_foundation::NSError)> =
                RcBlock::new(
                    move |success: objc2::runtime::Bool, error: *mut objc2_foundation::NSError| {
                        let _ = error;
                        shared_report(success.as_bool());
                    },
                );
            // SAFETY: one object argument, the block; the selector's encoding
            // is `v@:@?`, a block argument.
            unsafe {
                crate::private::msg_send1::<*mut AnyObject, ()>(
                    request.as_ptr(),
                    "setCompletionHandler:",
                    &*handler
                        as *const block2::Block<
                            dyn Fn(objc2::runtime::Bool, *mut objc2_foundation::NSError),
                        > as *mut AnyObject,
                );
            }
            let mut error: *mut AnyObject = std::ptr::null_mut();
            let empty = empty_options()?;
            // SAFETY: five arguments in the checked order: model, options,
            // request, qos, error out-pointer.
            let success = unsafe {
                crate::private::msg_send5::<
                    *mut AnyObject,
                    *mut AnyObject,
                    *mut AnyObject,
                    u32,
                    *mut *mut AnyObject,
                    bool,
                >(
                    inner.api.client.as_ptr(),
                    "evaluateWithModel:options:request:qos:error:",
                    inner.model.as_ptr(),
                    object(&empty),
                    request.as_ptr(),
                    QOS_USER_INITIATED,
                    std::ptr::addr_of_mut!(error),
                )
            };
            check_client_result(success, std::ptr::addr_of_mut!(error), "evaluation")
        },
        "evaluation",
    )
}

/// Unload a loaded model from ANE memory without purging its compiled cache.
fn unload_model(api: &'static Api, model: &Id) -> Result<(), ProgramError> {
    call(
        || {
            let mut error: *mut AnyObject = std::ptr::null_mut();
            let empty = empty_options()?;
            // SAFETY: four arguments in the checked order.
            let success = unsafe {
                crate::private::msg_send4::<
                    *mut AnyObject,
                    *mut AnyObject,
                    u32,
                    *mut *mut AnyObject,
                    bool,
                >(
                    api.client.as_ptr(),
                    "unloadModel:options:qos:error:",
                    model.as_ptr(),
                    object(&empty),
                    QOS_USER_INITIATED,
                    std::ptr::addr_of_mut!(error),
                )
            };
            check_client_result(success, std::ptr::addr_of_mut!(error), "unload")
        },
        "unload",
    )
}

/// Load the model from its existing compiled artifact without purging or
/// recompiling.
fn load_existing_model(api: &'static Api, model: &Id) -> Result<(), ProgramError> {
    call(
        || {
            let mut error: *mut AnyObject = std::ptr::null_mut();
            let empty = empty_options()?;
            // SAFETY: four arguments in the checked order.
            let success = unsafe {
                crate::private::msg_send4::<
                    *mut AnyObject,
                    *mut AnyObject,
                    u32,
                    *mut *mut AnyObject,
                    bool,
                >(
                    api.client.as_ptr(),
                    "loadModel:options:qos:error:",
                    model.as_ptr(),
                    object(&empty),
                    QOS_USER_INITIATED,
                    std::ptr::addr_of_mut!(error),
                )
            };
            if success {
                return Ok(());
            }
            Err(format!(
                "ANE load failed{}",
                crate::private::error_text(std::ptr::addr_of_mut!(error))
            ))
        },
        "load",
    )
}

/// Load the model with its existing compilation, purging and recompiling once
/// if a stale cached artifact cannot be loaded.
fn load_model(api: &'static Api, model: &Id) -> Result<(), ProgramError> {
    load_existing_model(api, model).or_else(|first| {
        // The service may hold a compilation it cannot load, from another
        // compiler's output: purge, compile again, load again.
        call(
            || {
                // SAFETY: one object argument, void result.
                unsafe {
                    crate::private::msg_send1::<*mut AnyObject, ()>(
                        api.client.as_ptr(),
                        "purgeCompiledModel:",
                        model.as_ptr(),
                    )
                };
                Ok(())
            },
            "purge",
        )?;
        call(
            || {
                let mut error: *mut AnyObject = std::ptr::null_mut();
                let options = compile_options()?;
                // SAFETY: four arguments in the checked order.
                let success = unsafe {
                    crate::private::msg_send4::<
                        *mut AnyObject,
                        *mut AnyObject,
                        u32,
                        *mut *mut AnyObject,
                        bool,
                    >(
                        api.client.as_ptr(),
                        "compileModel:options:qos:error:",
                        model.as_ptr(),
                        object(&options),
                        QOS_USER_INITIATED,
                        std::ptr::addr_of_mut!(error),
                    )
                };
                check_client_result(success, std::ptr::addr_of_mut!(error), "recompilation")
            },
            "recompilation",
        )?;
        load_model(api, model).map_err(|second| {
            format!("ANE load failed again after a purge and a recompile: {second} ({first})")
        })
    })
}

/// The compile options the MIL source needs: the model type and the file the
/// program's text lives in.
fn compile_options() -> Result<Retained<AnyObject>, ProgramError> {
    let keys = [
        ns_string("kANEFModelType"),
        ns_string("kANEFNetPlistFilenameKey"),
    ];
    let values = [ns_string("kANEFModelMIL"), ns_string("model.mil")];
    let keys: Vec<&objc2_foundation::NSString> = keys.iter().map(|key| &**key).collect();
    let values: Vec<&objc2_foundation::NSString> = values.iter().map(|value| &**value).collect();
    let dictionary = NSDictionary::from_slices(&keys, &values);
    Ok(unsafe { Retained::cast_unchecked::<AnyObject>(dictionary) })
}

/// The empty options every load and unload takes.
fn empty_options() -> Result<Retained<AnyObject>, ProgramError> {
    let dictionary = NSDictionary::<AnyObject, AnyObject>::new();
    Ok(unsafe { Retained::cast_unchecked::<AnyObject>(dictionary) })
}

/// The loaded model's own description of its procedures.
fn describe(api: &'static Api, model: &Id) -> Result<Vec<Procedure>, ProgramError> {
    let attributes: Retained<NSDictionary<AnyObject, AnyObject>> = call(
        || {
            // SAFETY: no arguments; the selector returns the model's own
            // attributes dictionary, autoreleased, which the lane retains.
            let raw = unsafe {
                crate::private::msg_send0::<*mut AnyObject>(model.as_ptr(), "modelAttributes")
            };
            if raw.is_null() {
                return Err("ANE program does not describe its procedures".into());
            }
            let owned = unsafe { Id::retain(raw) };
            let pointer =
                owned.as_ptr() as *mut objc2_foundation::NSDictionary<AnyObject, AnyObject>;
            // SAFETY: the +1 moves from the `Id` into the `Retained`, which
            // releases it.
            std::mem::forget(owned);
            // SAFETY: the pointer is checked non-null above.
            Ok(unsafe { Retained::from_raw(pointer).expect("the attributes pointer is not null") })
        },
        "model attributes",
    )?;
    let undescribed = || "ANE program does not describe its procedures".to_string();
    let description = attributes
        .objectForKey(&ns_string("ANEFModelDescription"))
        .map(|object| unsafe {
            Retained::cast_unchecked::<NSDictionary<AnyObject, AnyObject>>(object)
        })
        .ok_or_else(undescribed)?;
    let symbols = description
        .objectForKey(&ns_string("kANEFModelInputSymbolsArrayKey"))
        .map(|object| unsafe {
            Retained::cast_unchecked::<objc2_foundation::NSArray<objc2_foundation::NSString>>(
                object,
            )
        })
        .ok_or_else(undescribed)?;
    let functions: Retained<NSDictionary<AnyObject, AnyObject>> = description
        .objectForKey(&ns_string("kANEFModelProcedureNameToIDMapKey"))
        .map(|object| unsafe {
            Retained::cast_unchecked::<NSDictionary<AnyObject, AnyObject>>(object)
        })
        .ok_or_else(undescribed)?;
    let entries = description
        .objectForKey(&ns_string("ANEFModelProcedures"))
        .map(|object| unsafe {
            Retained::cast_unchecked::<objc2_foundation::NSArray<objc2_foundation::NSDictionary>>(
                object,
            )
        })
        .ok_or_else(undescribed)?;
    if entries.len() != functions.len() {
        return Err(undescribed());
    }
    let mut result: Vec<Procedure> = (0..entries.len())
        .map(|_| Procedure {
            function: String::new(),
            inputs: Vec::new(),
            input_symbols: Vec::new(),
            output_symbol: 0,
        })
        .collect();
    for name in functions.keys() {
        let name = unsafe { Retained::cast_unchecked::<objc2_foundation::NSString>(name) };
        let Some(index) = functions.objectForKey(&name) else {
            return Err(undescribed());
        };
        let index = unsafe { Retained::cast_unchecked::<NSNumber>(index) };
        let position = index.as_u32() as usize;
        if position >= entries.len() {
            return Err("ANE program names an unknown procedure".into());
        }
        result[position].function = name.to_string();
    }
    for entry in entries.iter() {
        let entry =
            unsafe { Retained::cast_unchecked::<NSDictionary<AnyObject, AnyObject>>(entry) };
        let index = entry
            .objectForKey(&ns_string("ANEFModelProcedureID"))
            .map(|number| unsafe { Retained::cast_unchecked::<NSNumber>(number) })
            .ok_or_else(undescribed)?;
        let outputs = entry
            .objectForKey(&ns_string("ANEFModelOutputSymbolIndexArray"))
            .map(|array| unsafe {
                Retained::cast_unchecked::<objc2_foundation::NSArray<NSNumber>>(array)
            })
            .ok_or_else(undescribed)?;
        let input_indices = entry
            .objectForKey(&ns_string("ANEFModelInputSymbolIndexArray"))
            .map(|array| unsafe {
                Retained::cast_unchecked::<objc2_foundation::NSArray<NSNumber>>(array)
            })
            .ok_or_else(undescribed)?;
        if outputs.len() != 1 {
            return Err("ANE program has a procedure of other than one output".into());
        }
        let output = outputs.objectAtIndex(0);
        let position = index.as_u32() as usize;
        if position >= entries.len() {
            return Err("ANE program names an unknown procedure".into());
        }
        let mut inputs = Vec::with_capacity(input_indices.len());
        let mut input_symbols = Vec::with_capacity(input_indices.len());
        for position in 0..input_indices.len() {
            let symbol = input_indices.objectAtIndex(position);
            let symbol_index = symbol.as_u32() as usize;
            if symbol_index >= symbols.len() {
                return Err("ANE program names an unknown input".into());
            }
            let name = symbols.objectAtIndex(symbol_index);
            inputs.push(name.to_string());
            input_symbols.push(symbol_index as u32);
        }
        let procedure = &mut result[position];
        procedure.output_symbol = output.as_u32();
        procedure.inputs = inputs;
        procedure.input_symbols = input_symbols;
    }
    if api.model.is_null() {
        return Err(undescribed());
    }
    Ok(result)
}
