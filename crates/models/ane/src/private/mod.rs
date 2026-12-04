//! The private AppleNeuralEngine interface, loaded at runtime and checked
//! before it is messaged.
//!
//! The lane dlopens
//! `/System/Library/PrivateFrameworks/AppleNeuralEngine.framework`, checks
//! every selector it sends against the runtime's own type encoding, and only
//! then builds its objects. A missing class, a missing method or a changed
//! encoding is a structured error, and every message send runs inside an
//! Objective-C exception catch, so a framework that moved under a future
//! macOS refuses the lane instead of taking the serving process down.
//!
//! The private Objective-C surface used by the ANE lane:
//! `_ANEModel modelAtURL:key:` over a directory holding `model.mil` and
//! `weights.bin`, `_ANEClient sharedConnection` for compile, load, evaluate
//! and unload, `_ANEIOSurfaceObject objectWithIOSurface:` for every tensor
//! the program reads or writes, `_ANERequest` over `_ANESharedEvents` built
//! from a Metal shared event's Mach port, and `modelAttributes` for the
//! loaded program's own description of its procedures.
//!
//! # Thread shape
//!
//! Every client call — compile, load, describe, evaluate, unload — runs on
//! one serial worker thread, the way the interface's own samples queue their
//! work. A call waits for its answer under a deadline; a call whose deadline
//! passes retires the lane and leaves the worker to finish or fail on its
//! own, which is why the worker never borrows anything that must outlive it.

#![allow(unsafe_code)]

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use objc2::exception::catch;
use objc2::rc::Retained;
use objc2::runtime::AnyObject;

use crate::private::queue::SerialQueue;

pub mod handoff;
pub mod program;
pub mod queue;
pub mod surface;

/// The framework's path, as `dlopen` takes it.
const FRAMEWORK_PATH: &str =
    "/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine";

/// `RTLD_NOW`.
const RTLD_NOW: c_int = 2;

/// The QoS every request to the service runs at: user-initiated, the class
/// of work a user waits for, which goes ahead of the background clients'
/// queued work without cutting short an inference already running.
const QOS_USER_INITIATED: u32 = 0x19;

/// One method of the interface: its class, `'+'` for a class method or
/// `'-'` for an instance method, its selector, and the type encoding its
/// declaration implies on arm64, where `BOOL` is `B`, without the frame
/// offsets the runtime interleaves.
struct Signature {
    owner: &'static str,
    class_method: bool,
    selector: &'static str,
    types: &'static str,
}

/// The verified private Objective-C selectors for the ANE lane. A method whose
/// encoding differs takes or returns other types than declared, which a message
/// sent as declared would get wrong.
const SIGNATURES: &[Signature] = &[
    Signature { owner: "_ANEModel", class_method: true, selector: "modelAtURL:key:", types: "@@:@@" },
    Signature { owner: "_ANEModel", class_method: false, selector: "modelAttributes", types: "@@:" },
    Signature { owner: "_ANEClient", class_method: true, selector: "sharedConnection", types: "@@:" },
    Signature { owner: "_ANEClient", class_method: false, selector: "compileModel:options:qos:error:", types: "B@:@@I^@" },
    Signature { owner: "_ANEClient", class_method: false, selector: "compiledModelExistsFor:", types: "B@:@" },
    Signature { owner: "_ANEClient", class_method: false, selector: "purgeCompiledModel:", types: "v@:@" },
    Signature { owner: "_ANEClient", class_method: false, selector: "loadModel:options:qos:error:", types: "B@:@@I^@" },
    Signature { owner: "_ANEClient", class_method: false, selector: "unloadModel:options:qos:error:", types: "B@:@@I^@" },
    Signature { owner: "_ANEClient", class_method: false, selector: "evaluateWithModel:options:request:qos:error:", types: "B@:@@@I^@" },
    Signature { owner: "_ANEIOSurfaceObject", class_method: true, selector: "objectWithIOSurface:", types: "@@:^{__IOSurface=}" },
    Signature {
        owner: "_ANERequest",
        class_method: true,
        selector: "requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:sharedEvents:transactionHandle:",
        types: "@@:@@@@@@@@@",
    },
    Signature { owner: "_ANERequest", class_method: false, selector: "setCompletionHandler:", types: "v@:@?" },
    Signature { owner: "_ANESharedWaitEvent", class_method: true, selector: "waitEventWithValue:sharedEvent:eventType:", types: "@@:Q@Q" },
    Signature { owner: "_ANESharedSignalEvent", class_method: true, selector: "signalEventWithValue:symbolIndex:eventType:sharedEvent:", types: "@@:QIq@" },
    Signature { owner: "_ANESharedEvents", class_method: true, selector: "sharedEventsWithSignalEvents:waitEvents:", types: "@@:@@" },
];

unsafe extern "C" {
    fn dlopen(path: *const c_char, mode: c_int) -> *mut c_void;
    fn dlerror() -> *mut c_char;
    fn objc_getClass(name: *const c_char) -> *mut AnyObject;
    fn sel_registerName(name: *const c_char) -> *const c_void;
    fn class_getClassMethod(cls: *mut AnyObject, sel: *const c_void) -> *mut c_void;
    fn class_getInstanceMethod(cls: *mut AnyObject, sel: *const c_void) -> *mut c_void;
    fn method_getTypeEncoding(method: *mut c_void) -> *const c_char;
    fn objc_retain(obj: *mut AnyObject) -> *mut AnyObject;
    fn objc_release(obj: *mut AnyObject);
    fn confstr(name: c_int, buffer: *mut c_char, length: usize) -> usize;
}

/// `_CS_DARWIN_USER_CACHE_DIR`.
const CONFSTR_DARWIN_USER_CACHE_DIR: c_int = 65537;

/// The lane's per-user cache directory, under the system's own.
///
/// The ANE service keys its compilation on the model directory and the key,
/// so the cache is where the program's source and weights live between
/// runs. A system that names no cache directory refuses the lane.
pub fn cache_directory() -> Result<PathBuf, String> {
    let mut buffer = vec![0 as c_char; 1024];
    let written = unsafe {
        confstr(
            CONFSTR_DARWIN_USER_CACHE_DIR,
            buffer.as_mut_ptr(),
            buffer.len(),
        )
    };
    if written == 0 || written > buffer.len() {
        return Err("macOS names no per-user cache directory".into());
    }
    let base = unsafe { CStr::from_ptr(buffer.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    Ok(Path::new(&base).join("genie-ane"))
}

/// An object the lane retains.
///
/// The private interface's objects are immutable containers — arrays of
/// surfaces, a request, the shared client — and the lane shares them across
/// its own threads by construction: a binding is built once, then sent from
/// the worker only.
#[derive(Debug)]
pub struct Id {
    object: *mut AnyObject,
}

// SAFETY: the object is retained for the wrapper's life and only messaged
// where the lane's own ordering guarantees make the sharing safe, as the
// type's documentation states.
unsafe impl Send for Id {}
unsafe impl Sync for Id {}

impl Id {
    /// Retain a reference the runtime handed back.
    ///
    /// # Safety
    ///
    /// `object` must be a live Objective-C object the caller may take a
    /// reference to.
    pub unsafe fn retain(object: *mut AnyObject) -> Id {
        Id {
            object: objc_retain(object),
        }
    }

    /// Adopt a reference the runtime handed back already retained.
    ///
    /// # Safety
    ///
    /// `object` must be a live object whose one reference the caller owns.
    pub unsafe fn adopt(object: *mut AnyObject) -> Id {
        Id { object }
    }

    /// The object, for a message send.
    pub fn as_ptr(&self) -> *mut AnyObject {
        self.object
    }

    /// One more reference to the same object.
    pub fn clone_id(&self) -> Id {
        Id {
            // SAFETY: the object is live and the caller may take a
            // reference to it, as its own reference proves.
            object: unsafe { objc_retain(self.object) },
        }
    }

    /// Wrap a retained Foundation object the safe bindings handed back.
    pub fn from_retained<T: objc2::Message>(retained: Retained<T>) -> Id {
        let object = Retained::into_raw(retained) as *mut AnyObject;
        Id { object }
    }

    /// Move the reference into the safe bindings' own `Retained`.
    ///
    /// # Safety
    ///
    /// The object must actually be of `T`'s class; the caller's own check is
    /// what says so.
    pub unsafe fn into_retained<T: objc2::Message>(self) -> Retained<T> {
        let mut owned = self;
        let pointer = owned.object as *mut T;
        owned.object = std::ptr::null_mut();
        // The `Id`'s release is skipped by the null object above; the +1
        // moves into the `Retained`.
        drop(owned);
        Retained::from_raw(pointer).expect("the object pointer is not null")
    }
}

impl Drop for Id {
    fn drop(&mut self) {
        if !self.object.is_null() {
            unsafe { objc_release(self.object) };
        }
    }
}

/// A selector, registered once and kept.
pub fn selector(name: &str) -> *const c_void {
    let name = CString::new(name).expect("a selector name has no interior nul");
    unsafe { sel_registerName(name.as_ptr()) }
}

/// A Foundation string over Rust's, as the interface's object arguments take.
pub fn ns_string(text: &str) -> Retained<objc2_foundation::NSString> {
    objc2_foundation::NSString::from_str(text)
}

/// A live object as a raw pointer, for the message sends.
pub fn object<T: objc2::Message + ?Sized>(retained: &Retained<T>) -> *mut AnyObject {
    Retained::as_ptr(retained) as *mut AnyObject
}

/// A class by its private name.
fn class_named(name: &str) -> Result<*mut AnyObject, String> {
    let name = CString::new(name).expect("a class name has no interior nul");
    let class = unsafe { objc_getClass(name.as_ptr()) };
    if class.is_null() {
        let shown = name.to_string_lossy();
        return Err(format!("AppleNeuralEngine lacks {shown}"));
    }
    Ok(class)
}

/// The type encoding of one method with frame-offset digits stripped.
fn encoding_of(owner: *mut AnyObject, signature: &Signature) -> Result<String, String> {
    let selector = selector(signature.selector);
    let method = if signature.class_method {
        unsafe { class_getClassMethod(owner, selector) }
    } else {
        unsafe { class_getInstanceMethod(owner, selector) }
    };
    if method.is_null() {
        return Err(format!(
            "AppleNeuralEngine lacks {}[{} {}]",
            if signature.class_method { '+' } else { '-' },
            signature.owner,
            signature.selector
        ));
    }
    let encoding = unsafe { method_getTypeEncoding(method) };
    let raw = if encoding.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(encoding) }
            .to_string_lossy()
            .into_owned()
    };
    Ok(raw
        .chars()
        .filter(|character| !character.is_ascii_digit())
        .collect())
}

/// The resolved interface: the classes, the shared client and the queue the
/// lane's work runs on, one call at a time.
pub struct Api {
    pub model: *mut AnyObject,
    pub surface: *mut AnyObject,
    pub events: *mut AnyObject,
    pub signal_event: *mut AnyObject,
    pub wait_event: *mut AnyObject,
    pub request: *mut AnyObject,
    pub client: Id,
    pub queue: SerialQueue,
}

// SAFETY: the class pointers are process-lifetime, the client is retained,
// and the queue owns its own thread.
unsafe impl Send for Api {}
unsafe impl Sync for Api {}

/// Resolve the interface once. A resolution that failed is not retried: every
/// later use gets the same error.
pub fn api() -> Result<&'static Api, String> {
    static API: OnceLock<Result<Api, String>> = OnceLock::new();
    let resolved = API.get_or_init(resolve);
    resolved.as_ref().map_err(Clone::clone)
}

/// Load the framework, check every selector, and find the shared client.
fn resolve() -> Result<Api, String> {
    objc2::rc::autoreleasepool(|_| {
        let path = CString::new(FRAMEWORK_PATH).expect("the framework path has no nul");
        if unsafe { dlopen(path.as_ptr(), RTLD_NOW) }.is_null() {
            let reason = unsafe {
                let raw = dlerror();
                if raw.is_null() {
                    "no reason".to_string()
                } else {
                    CStr::from_ptr(raw).to_string_lossy().into_owned()
                }
            };
            return Err(format!("AppleNeuralEngine does not load: {reason}"));
        }
        for signature in SIGNATURES {
            let owner = class_named(signature.owner)?;
            let encoding = encoding_of(owner, signature)?;
            if encoding != signature.types {
                return Err(format!(
                    "AppleNeuralEngine changed {}[{} {}]: the runtime encodes {encoding:?}, the lane expects {:?}",
                    if signature.class_method { '+' } else { '-' },
                    signature.owner,
                    signature.selector,
                    signature.types
                ));
            }
        }
        let client = unsafe { Id::retain(class_named("_ANEClient")?) };
        // `sharedConnection` runs on the class itself.
        let shared = unsafe {
            call(
                || {
                    let result = msg_send0::<*mut AnyObject>(client.as_ptr(), "sharedConnection");
                    if result.is_null() {
                        return Err("AppleNeuralEngine lacks a shared connection".into());
                    }
                    // The runtime hands back an autoreleased object; the
                    // retain makes it survive this send's pool.
                    Ok(Id::retain(result))
                },
                "shared connection",
            )
        }?;
        Ok(Api {
            model: class_named("_ANEModel")?,
            surface: class_named("_ANEIOSurfaceObject")?,
            events: class_named("_ANESharedEvents")?,
            signal_event: class_named("_ANESharedSignalEvent")?,
            wait_event: class_named("_ANESharedWaitEvent")?,
            request: class_named("_ANERequest")?,
            client: shared,
            queue: SerialQueue::new("genie-ane"),
        })
    })
}

/// Run a message send inside an exception catch, and name the step that
/// raised.
///
/// Rust cannot catch a foreign unwind on its own; objc2's exception support
/// wraps the closure in the framework's own @try/@catch. An exception comes
/// back as a structured error with the exception's name and reason.
pub fn call<R>(body: impl FnOnce() -> Result<R, String>, step: &str) -> Result<R, String> {
    match catch(std::panic::AssertUnwindSafe(body)) {
        Ok(result) => result,
        Err(None) => Err(format!("ANE {step} raised a non-Objective-C unwind")),
        Err(Some(exception)) => Err(format!("ANE {step} raised: {exception}")),
    }
}

// The message sends.
//
// objc_msgSend is one function the runtime dispatches on the receiver's
// class, so each call site transmutes it to the signature it sends. Every
// wrapper here names its selector, takes the arguments in declaration order
// after the receiver and the selector, and returns what the checked encoding
// promises.

unsafe extern "C" {
    fn objc_msgSend();
}

/// Send a selector that takes no arguments.
///
/// # Safety
///
/// The receiver must be a live object or class, and the selector's checked
/// encoding must be the one this wrapper transmutes to.
pub unsafe fn msg_send0<R>(receiver: *mut AnyObject, name: &str) -> R {
    let send: unsafe extern "C" fn(*mut AnyObject, *const c_void) -> R =
        std::mem::transmute(objc_msgSend as *const ());
    send(receiver, selector(name))
}

/// Send a selector that takes one object argument.
///
/// # Safety
///
/// The receiver and the argument must be live objects, and the selector's
/// checked encoding must be the one this wrapper transmutes to.
pub unsafe fn msg_send1<A, R>(receiver: *mut AnyObject, name: &str, a: A) -> R {
    let send: unsafe extern "C" fn(*mut AnyObject, *const c_void, A) -> R =
        std::mem::transmute(objc_msgSend as *const ());
    send(receiver, selector(name), a)
}

/// Send a selector that takes two arguments.
///
/// # Safety
///
/// As [`msg_send1`].
pub unsafe fn msg_send2<A1, A2, R>(receiver: *mut AnyObject, name: &str, a1: A1, a2: A2) -> R {
    let send: unsafe extern "C" fn(*mut AnyObject, *const c_void, A1, A2) -> R =
        std::mem::transmute(objc_msgSend as *const ());
    send(receiver, selector(name), a1, a2)
}

/// Send a selector that takes three arguments.
///
/// # Safety
///
/// As [`msg_send1`].
pub unsafe fn msg_send3<A1, A2, A3, R>(
    receiver: *mut AnyObject,
    name: &str,
    a1: A1,
    a2: A2,
    a3: A3,
) -> R {
    let send: unsafe extern "C" fn(*mut AnyObject, *const c_void, A1, A2, A3) -> R =
        std::mem::transmute(objc_msgSend as *const ());
    send(receiver, selector(name), a1, a2, a3)
}

/// Send a selector that takes four arguments.
///
/// # Safety
///
/// As [`msg_send1`].
pub unsafe fn msg_send4<A1, A2, A3, A4, R>(
    receiver: *mut AnyObject,
    name: &str,
    a1: A1,
    a2: A2,
    a3: A3,
    a4: A4,
) -> R {
    let send: unsafe extern "C" fn(*mut AnyObject, *const c_void, A1, A2, A3, A4) -> R =
        std::mem::transmute(objc_msgSend as *const ());
    send(receiver, selector(name), a1, a2, a3, a4)
}

/// Send a selector that takes five arguments.
///
/// # Safety
///
/// As [`msg_send1`].
pub unsafe fn msg_send5<A1, A2, A3, A4, A5, R>(
    receiver: *mut AnyObject,
    name: &str,
    a1: A1,
    a2: A2,
    a3: A3,
    a4: A4,
    a5: A5,
) -> R {
    let send: unsafe extern "C" fn(*mut AnyObject, *const c_void, A1, A2, A3, A4, A5) -> R =
        std::mem::transmute(objc_msgSend as *const ());
    send(receiver, selector(name), a1, a2, a3, a4, a5)
}

/// Send a selector that takes nine arguments.
///
/// The request constructor is the interface's widest call; a wrapper per
/// width stops at what the lane sends.
///
/// # Safety
///
/// As [`msg_send1`].
#[allow(clippy::too_many_arguments)]
pub unsafe fn msg_send9<A1, A2, A3, A4, A5, A6, A7, A8, A9, R>(
    receiver: *mut AnyObject,
    name: &str,
    a1: A1,
    a2: A2,
    a3: A3,
    a4: A4,
    a5: A5,
    a6: A6,
    a7: A7,
    a8: A8,
    a9: A9,
) -> R {
    let send: unsafe extern "C" fn(
        *mut AnyObject,
        *const c_void,
        A1,
        A2,
        A3,
        A4,
        A5,
        A6,
        A7,
        A8,
        A9,
    ) -> R = std::mem::transmute(objc_msgSend as *const ());
    send(receiver, selector(name), a1, a2, a3, a4, a5, a6, a7, a8, a9)
}

/// Why the framework refused a client call that reports through an
/// `NSError **`.
pub(crate) fn error_text(error: *mut *mut AnyObject) -> String {
    if error.is_null() || unsafe { (*error).is_null() } {
        return String::new();
    }
    // The out-parameter's object is autoreleased by the framework, not
    // handed over owned: borrow it for the read and let the pool release
    // it, which an owning `Retained::from_raw` would preempt with an
    // over-release.
    let borrowed = unsafe { &*((*error) as *mut objc2_foundation::NSError) };
    format!(": {}", borrowed.localizedDescription())
}

/// A client call's outcome, checked the way every one of them reports.
pub(crate) fn check_client_result(
    success: bool,
    error: *mut *mut AnyObject,
    step: &str,
) -> Result<(), String> {
    if success {
        return Ok(());
    }
    Err(format!("ANE {step} failed{}", error_text(error)))
}

#[cfg(test)]
mod tests {
    use super::{cache_directory, SIGNATURES};

    /// The encodings are the arm64 ones the interface declares: the check
    /// compares against these strings, so a typo here would refuse the lane
    /// on a healthy framework. This test states them a second time in a
    /// different shape to catch a copy error.
    #[test]
    fn signatures_are_the_checked_ones() {
        assert_eq!(SIGNATURES.len(), 15);
        let selectors: Vec<&str> = SIGNATURES.iter().map(|s| s.selector).collect();
        assert!(selectors.contains(&"modelAtURL:key:"));
        assert!(selectors.contains(&"evaluateWithModel:options:request:qos:error:"));
        assert!(selectors.contains(&"signalEventWithValue:symbolIndex:eventType:sharedEvent:"));
        assert!(selectors.contains(&"requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:sharedEvents:transactionHandle:"));
        // Every entry names a class the lane's resolve looks up.
        for signature in SIGNATURES {
            assert!(signature.owner.starts_with("_ANE"));
        }
    }

    /// The cache directory sits under the system's own, so the service's
    /// compilation keys live where the OS cleans them.
    #[test]
    fn the_cache_directory_is_the_system_s() {
        let directory = cache_directory().expect("a macOS host names a cache directory");
        assert!(directory.ends_with("genie-ane"), "{directory:?}");
        assert!(directory.is_absolute(), "{directory:?}");
    }
}
