//! An IOSurface the service reads and the GPU reads through one buffer.
//!
//! The interface's tensors are IOSurfaces wrapped by `_ANEIOSurfaceObject`;
//! the GPU reads the same memory through a Metal buffer over the surface's
//! own bytes, which [`metal::nn::Device::buffer_zero_copy`] makes without a
//! copy. The Metal buffer owns the surface: its deallocator releases the
//! surface when Metal releases the buffer, so the two views' lifetimes are
//! one lifetime and the lanes cannot disagree about who holds the memory.

use core::ffi::c_void;
use std::ffi::{c_char, CString};

// CoreVideo hands out the IOSurfaces the lane stages into; macOS 26 refuses
// a direct `IOSurfaceCreate` from a plain process.
#[link(name = "CoreVideo", kind = "framework")]
unsafe extern "C" {
    fn CVPixelBufferCreate(
        allocator: *mut c_void,
        width: isize,
        height: isize,
        pixel_format: u32,
        attributes: *mut c_void,
        buffer_out: *mut *mut c_void,
    ) -> i32;
    fn CVPixelBufferGetIOSurface(pixel_buffer: *mut c_void) -> *mut c_void;
    fn CVPixelBufferRelease(pixel_buffer: *mut c_void);
}

use metal::nn::{Buffer, Device, GpuError};

use crate::mil_text::{row_bytes, Element};

unsafe extern "C" {
    fn IOSurfaceGetBaseAddress(surface: *mut c_void) -> *mut c_void;
    fn IOSurfaceGetBytesPerRow(surface: *mut c_void) -> usize;
    fn IOSurfaceGetAllocSize(surface: *mut c_void) -> usize;
    fn CFRetain(cf: *mut c_void) -> *mut c_void;
    fn CFRelease(cf: *mut c_void);
    fn CFDictionaryCreateMutable(
        allocator: *mut c_void,
        capacity: isize,
        key_callbacks: *mut c_void,
        value_callbacks: *mut c_void,
    ) -> *mut c_void;
    fn CFDictionarySetValue(dictionary: *mut c_void, key: *mut c_void, value: *mut c_void);
    fn CFStringCreateWithCString(
        allocator: *mut c_void,
        bytes: *const c_char,
        encoding: u32,
    ) -> *mut c_void;
    static kCFTypeDictionaryKeyCallBacks: u8;
    static kCFTypeDictionaryValueCallBacks: u8;
}

/// The allocator argument `null` means "the default".
const K_CF_ALLOCATOR_DEFAULT: *mut c_void = std::ptr::null_mut();

/// `kCFStringEncodingUTF8`.
const K_CF_UTF8: u32 = 0x0800_0200;

/// One retained IOSurface reference.
struct SurfaceRef(*mut c_void);

// SAFETY: an IOSurface is a ref-counted Core Foundation object the system
// hands out for cross-process sharing; the reference is released exactly
// once, on the thread `Drop` runs on, which is how Core Foundation's own
// clients treat it.
unsafe impl Send for SurfaceRef {}
unsafe impl Sync for SurfaceRef {}

impl Drop for SurfaceRef {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { CFRelease(self.0) };
        }
    }
}

/// A surface property key, as a CFString the dictionary owns.
fn key(name: &str) -> *mut c_void {
    let name = CString::new(name).expect("a surface key has no interior nul");
    unsafe { CFStringCreateWithCString(K_CF_ALLOCATOR_DEFAULT, name.as_ptr(), K_CF_UTF8) }
}

/// Why the lane could not make a surface.
pub type SurfaceError = String;

/// One surface of the lane: `rows` rows of `width` elements of `element`,
/// read by the service as a tensor and by the GPU as a buffer.
pub struct Surface {
    /// The Metal buffer over the surface's bytes, whose deallocator owns one
    /// reference to the surface.
    buffer: Buffer,
    /// The surface's own retained reference, for the service's wrapper.
    surface: SurfaceRef,
    /// The base address, valid while `buffer` is.
    base: *mut c_void,
    /// The surface's row stride, in bytes and in elements.
    stride_bytes: usize,
    rows: usize,
    width: usize,
    element: Element,
}

// SAFETY: the buffer is Send, the base pointer is only dereferenced through
// this type's own methods, and the surface outlives them by construction.
unsafe impl Send for Surface {}
unsafe impl Sync for Surface {}

impl Clone for Surface {
    /// One more reference to the same surface: the buffer is shared by
    /// reference count and the surface retains its own, so a clone keeps the
    /// memory exactly as long as the original does.
    fn clone(&self) -> Surface {
        Surface {
            buffer: self.buffer.clone(),
            surface: SurfaceRef(unsafe { CFRetain(self.surface.0) }),
            base: self.base,
            stride_bytes: self.stride_bytes,
            rows: self.rows,
            width: self.width,
            element: self.element,
        }
    }
}

impl Surface {
    /// Create a surface of `rows` rows of `width` elements, and the buffer
    /// over it.
    ///
    /// The pixel format names the element size the service expects, and the
    /// row stride is the sixty-four-byte aligned width every IOSurface
    /// carries. The surface comes out of a CoreVideo pixel buffer, because
    /// macOS 26 refuses a direct `IOSurfaceCreate` from a plain process; the
    /// pixel buffer's own format is exactly the one the lane names, and its
    /// row stride is the same alignment. The device wraps the surface's own
    /// bytes, so nothing is copied and both readers see one memory.
    pub fn create(
        device: &Device,
        rows: usize,
        width: usize,
        element: Element,
    ) -> Result<Surface, SurfaceError> {
        objc2::rc::autoreleasepool(|_| {
            let stride = row_bytes(width, element);
            let alloc_size = stride as u64 * rows as u64;
            let pixel_format: u32 = match element {
                Element::Int8 => 0x4C30_3038,    // 'L008'
                Element::Float16 => 0x4C30_3068, // 'L00h'
            };
            let mut pixel_buffer: *mut c_void = std::ptr::null_mut();
            // The IOSurface-properties attribute is what makes the pixel
            // buffer IOSurface-backed: the key holds an empty dictionary,
            // which asks for the defaults.
            let attributes = unsafe {
                CFDictionaryCreateMutable(
                    K_CF_ALLOCATOR_DEFAULT,
                    0,
                    std::ptr::addr_of!(kCFTypeDictionaryKeyCallBacks)
                        .cast_mut()
                        .cast(),
                    std::ptr::addr_of!(kCFTypeDictionaryValueCallBacks)
                        .cast_mut()
                        .cast(),
                )
            };
            if attributes.is_null() {
                return Err("the pixel buffer's attributes could not be made".into());
            }
            let iosurface_key = key("IOSurfaceProperties");
            let empty = unsafe {
                CFDictionaryCreateMutable(
                    K_CF_ALLOCATOR_DEFAULT,
                    0,
                    std::ptr::addr_of!(kCFTypeDictionaryKeyCallBacks)
                        .cast_mut()
                        .cast(),
                    std::ptr::addr_of!(kCFTypeDictionaryValueCallBacks)
                        .cast_mut()
                        .cast(),
                )
            };
            unsafe { CFDictionarySetValue(attributes, iosurface_key, empty) };
            unsafe { CFRelease(iosurface_key) };
            unsafe { CFRelease(empty) };
            let created = unsafe {
                CVPixelBufferCreate(
                    K_CF_ALLOCATOR_DEFAULT,
                    width as isize,
                    rows as isize,
                    pixel_format,
                    attributes,
                    std::ptr::addr_of_mut!(pixel_buffer),
                )
            };
            unsafe { CFRelease(attributes) };
            if created != 0 || pixel_buffer.is_null() {
                return Err(format!(
                    "the surface's pixel buffer did not create: CoreVideo returned {created}"
                ));
            }
            let surface = unsafe { CVPixelBufferGetIOSurface(pixel_buffer) };
            if surface.is_null() {
                unsafe { CVPixelBufferRelease(pixel_buffer) };
                return Err("the pixel buffer carries no IOSurface".into());
            }
            // The lane's own reference outlives the pixel buffer.
            let owned = unsafe { CFRetain(surface) };
            unsafe { CVPixelBufferRelease(pixel_buffer) };
            let actual_stride = unsafe { IOSurfaceGetBytesPerRow(owned) };
            let actual_size = unsafe { IOSurfaceGetAllocSize(owned) };
            // The allocation may pad past the asked size (a small header is
            // common); the stride is the contract the kernels read by, and
            // the buffer wraps the whole allocation either way.
            if actual_stride != stride || (actual_size as u64) < alloc_size {
                unsafe { CFRelease(owned) };
                return Err(format!(
                    "IOSurface took another row stride or size: asked {stride} bytes per row and \
                     {alloc_size} bytes, got {actual_stride} and {actual_size}"
                ));
            }
            let base = unsafe { IOSurfaceGetBaseAddress(owned) };
            if base.is_null() {
                unsafe { CFRelease(owned) };
                return Err("IOSurface named no base address".into());
            }
            // The buffer's deallocator takes one reference and the surface
            // keeps another, so the wrapper may borrow the handle for as
            // long as either lives. The deallocator is a shared closure by
            // its own contract, so the reference it releases waits behind a
            // mutex and is taken once.
            let for_wrapper = SurfaceRef(unsafe { CFRetain(owned) });
            let released = std::sync::Arc::new(std::sync::Mutex::new(Some(SurfaceRef(owned))));
            let released_for_deallocator = std::sync::Arc::clone(&released);
            let buffer = device
                .buffer_zero_copy(
                    core::ptr::NonNull::new(base).expect("a checked base address"),
                    actual_size,
                    move |_pointer: *mut c_void, _bytes: usize| {
                        if let Ok(mut slot) = released_for_deallocator.lock() {
                            *slot = None;
                        }
                    },
                )
                .map_err(|error: GpuError| format!("the surface's buffer did not wrap: {error}"))?;
            Ok(Surface {
                buffer,
                surface: for_wrapper,
                base,
                stride_bytes: stride,
                rows,
                width,
                element,
            })
        })
    }

    /// The IOSurface reference, as the service's wrapper takes it.
    ///
    /// The reference is borrowed: the surface keeps it alive, and the
    /// service's wrapper retains its own.
    pub fn handle(&self) -> *mut c_void {
        self.surface.0
    }

    /// The buffer the GPU binds.
    pub fn buffer(&self) -> &Buffer {
        &self.buffer
    }

    /// The surface's row stride, in bytes.
    pub fn stride_bytes(&self) -> usize {
        self.stride_bytes
    }

    /// The surface's rows.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// The surface's width, in elements.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Write fp16 bits at `row`, `column`.
    ///
    /// The lane's own staging writes whole buffers through kernels; the
    /// host's writes are the verify path's NaN prefill and nothing else.
    pub fn write_f16_bits(&self, row: usize, column: usize, bits: u16) {
        debug_assert_eq!(self.element, Element::Float16);
        debug_assert!(row < self.rows && column < self.width);
        // SAFETY: the base address is live while the buffer is, and the
        // bounds above name one element of this surface's own row.
        unsafe {
            let target = self
                .base
                .cast::<u16>()
                .add(row * (self.stride_bytes / 2) + column);
            std::ptr::write_volatile(target, bits);
        }
    }

    /// Read fp16 bits at `row`, `column`.
    pub fn read_f16_bits(&self, row: usize, column: usize) -> u16 {
        debug_assert_eq!(self.element, Element::Float16);
        debug_assert!(row < self.rows && column < self.width);
        // SAFETY: as `write_f16_bits`.
        unsafe {
            let source = self
                .base
                .cast::<u16>()
                .add(row * (self.stride_bytes / 2) + column);
            std::ptr::read_volatile(source)
        }
    }

    /// Read int8 values at `row`, over `count` columns from `start`.
    pub fn read_i8(&self, row: usize, start: usize, count: usize) -> Vec<i8> {
        debug_assert_eq!(self.element, Element::Int8);
        debug_assert!(row < self.rows && start + count <= self.width);
        // SAFETY: as `write_f16_bits`, over a checked range.
        unsafe {
            let source = self.base.cast::<i8>().add(row * self.stride_bytes + start);
            std::slice::from_raw_parts(source, count).to_vec()
        }
    }

    /// Read fp16 values of one row, as bits.
    pub fn read_f16_row(&self, row: usize, count: usize) -> Vec<u16> {
        debug_assert_eq!(self.element, Element::Float16);
        debug_assert!(row < self.rows && count <= self.width);
        // SAFETY: as `write_f16_bits`, over a checked range.
        unsafe {
            let source = self.base.cast::<u16>().add(row * (self.stride_bytes / 2));
            std::slice::from_raw_parts(source, count).to_vec()
        }
    }
}
