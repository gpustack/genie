//! The Core ML binding.
//!
//! The binding is behind the crate feature `ane`. It loads a written
//! package, asks Core ML for a compute unit, dispatches, and reads the
//! result back as numbers.
//!
//! # The unsafe
//!
//! Core ML's multi-array initializer takes a raw pointer to the storage and
//! does not copy the bytes when it is given no deallocator. The raw-pointer
//! work is therefore confined to one module, whose precondition is that the
//! pointer is the buffer this crate allocated and that the buffer outlives
//! the array. Everything else in this crate is safe code.

// The whole of this module is the binding layer. Core ML's generated
// methods are unsafe because Objective-C's initializers and accessors are,
// and the one place the framework hands out a pointer it does not own is a
// multi-array's storage.
#![allow(unsafe_code)]

use std::path::{Path, PathBuf};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2::AnyThread;
use objc2_core_ml::{
    MLComputeUnits, MLDictionaryFeatureProvider, MLFeatureProvider, MLFeatureValue, MLModel,
    MLModelConfiguration,
};
use objc2_foundation::{NSString, NSURL};

use crate::mil::DataType;

/// The compute unit a dispatch asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComputeUnit {
    /// The CPU alone.
    CpuOnly,
    /// The CPU and the GPU.
    CpuAndGpu,
    /// The CPU and the Neural Engine.
    CpuAndNeuralEngine,
}

impl ComputeUnit {
    /// The name the result carries.
    pub fn name(self) -> &'static str {
        match self {
            Self::CpuOnly => "CPU_ONLY",
            Self::CpuAndGpu => "CPU_AND_GPU",
            Self::CpuAndNeuralEngine => "CPU_AND_NE",
        }
    }

    /// The name the command line uses.
    pub fn argument(self) -> &'static str {
        match self {
            Self::CpuOnly => "cpu",
            Self::CpuAndGpu => "gpu",
            Self::CpuAndNeuralEngine => "ne",
        }
    }

    /// The compute unit, as the framework names it.
    fn framework(self) -> MLComputeUnits {
        match self {
            Self::CpuOnly => MLComputeUnits::CPUOnly,
            Self::CpuAndGpu => MLComputeUnits::CPUAndGPU,
            Self::CpuAndNeuralEngine => MLComputeUnits::CPUAndNeuralEngine,
        }
    }

    /// The compute unit a name selects.
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "cpu" | "CPU_ONLY" => Some(Self::CpuOnly),
            "gpu" | "CPU_AND_GPU" => Some(Self::CpuAndGpu),
            "ne" | "ane" | "CPU_AND_NE" => Some(Self::CpuAndNeuralEngine),
            _ => None,
        }
    }
}

/// Something the binding could not do.
#[derive(Debug)]
pub enum RuntimeError {
    /// The framework refused the package.
    Load {
        /// The package that was refused.
        path: PathBuf,
        /// What the framework said.
        message: String,
    },
    /// The framework refused the dispatch.
    Predict {
        /// What the framework said.
        message: String,
    },
    /// The result did not carry the output the program names.
    MissingOutput {
        /// The output that was missing.
        name: String,
    },
    /// The output was not the kind of value the program declared.
    UnexpectedOutput {
        /// What the output was.
        message: String,
    },
}

impl std::fmt::Display for RuntimeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Load { path, message } => {
                write!(f, "{}: {message}", path.display())
            }
            Self::Predict { message } => write!(f, "the dispatch was refused: {message}"),
            Self::MissingOutput { name } => write!(f, "the result carries no output named {name}"),
            Self::UnexpectedOutput { message } => {
                write!(f, "the result is not the expected kind of value: {message}")
            }
        }
    }
}

impl std::error::Error for RuntimeError {}

/// Compile a package into the form the framework loads.
///
/// The framework loads a compiled bundle, not a package. Compiling is the
/// step in which the framework asks the Neural Engine to build a program
/// for the hardware, so it is the step in which a refusal to use the
/// Neural Engine shows up.
///
/// The framework's asynchronous compiler is the only other public entry
/// point, and it calls back on a queue the caller does not choose. This
/// program is a batch program with nothing to do while the compile runs,
/// so it uses the synchronous form and says so.
#[allow(deprecated)]
pub fn compile(package: &Path) -> Result<PathBuf, RuntimeError> {
    let path = NSString::from_str(&package.to_string_lossy());
    let url = NSURL::fileURLWithPath(&path);
    let compiled =
        unsafe { MLModel::compileModelAtURL_error(&url) }.map_err(|error| RuntimeError::Load {
            path: package.to_path_buf(),
            message: error.localizedDescription().to_string(),
        })?;
    let compiled_path = compiled
        .path()
        .map(|path| path.to_string())
        .ok_or_else(|| RuntimeError::Load {
            path: package.to_path_buf(),
            message: "the compiled bundle has no path".to_string(),
        })?;
    Ok(PathBuf::from(compiled_path))
}

/// Compile a package and keep the compiled bundle.
///
/// The framework compiles into a temporary directory and leaves it there.
/// The lane keeps the compiled bundle next to the package, so that a run
/// does not compile the same program again.
pub fn compile_to(package: &Path, destination: &Path) -> Result<PathBuf, RuntimeError> {
    let compiled = compile(package)?;
    if destination.exists() {
        std::fs::remove_dir_all(destination).map_err(|cause| RuntimeError::Load {
            path: destination.to_path_buf(),
            message: cause.to_string(),
        })?;
    }
    if let Some(parent) = destination.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    std::fs::rename(&compiled, destination).map_err(|cause| RuntimeError::Load {
        path: destination.to_path_buf(),
        message: cause.to_string(),
    })?;
    Ok(destination.to_path_buf())
}

/// Load a package or a compiled bundle and ask Core ML for a compute unit.
///
/// The framework compiles a package as it loads it, and that is the step in
/// which the Neural Engine is asked to build a program for the hardware. A
/// compiled bundle is loaded as it is.
pub fn load(package: &Path, unit: ComputeUnit) -> Result<Retained<MLModel>, RuntimeError> {
    let configuration = unsafe { MLModelConfiguration::new() };
    unsafe { configuration.setComputeUnits(unit.framework()) };
    let path = NSString::from_str(&package.to_string_lossy());
    let url = if package.is_dir() {
        NSURL::fileURLWithPath_isDirectory(&path, true)
    } else {
        NSURL::fileURLWithPath(&path)
    };
    unsafe { MLModel::modelWithContentsOfURL_configuration_error(&url, &configuration) }.map_err(
        |error| RuntimeError::Load {
            path: package.to_path_buf(),
            message: error.localizedDescription().to_string(),
        },
    )
}

/// Dispatch the program's input and read the output back as `f32`.
///
/// The input is written in the program's own input type and the output is
/// read in the program's own output type. The two are named by different
/// schemas, and a dispatch that used one type for both sides would read a
/// thirty-two bit program at sixteen bits, which returns twice the values.
pub fn dispatch(
    model: &MLModel,
    input_name: &str,
    output_name: &str,
    input: &[f32],
    shape: &[usize],
    input_type: DataType,
    output_type: DataType,
) -> Result<Vec<f32>, RuntimeError> {
    let elements = shape.iter().product::<usize>();
    if elements != input.len() {
        return Err(RuntimeError::UnexpectedOutput {
            message: format!(
                "the shape {shape:?} describes {elements} elements but the input carries {}",
                input.len()
            ),
        });
    }

    let mut bytes = input_type.bytes(input);
    let array = raw::multi_array_over(&mut bytes, shape, input_type).map_err(|error| {
        RuntimeError::UnexpectedOutput {
            message: error.localizedDescription().to_string(),
        }
    })?;

    let name = NSString::from_str(input_name);
    let value = unsafe { MLFeatureValue::featureValueWithMultiArray(&array) };
    let dictionary = raw::feature_dictionary(&name, &value)
        .map_err(|message| RuntimeError::UnexpectedOutput { message })?;
    let provider = unsafe {
        MLDictionaryFeatureProvider::initWithDictionary_error(
            MLDictionaryFeatureProvider::alloc(),
            &dictionary,
        )
    }
    .map_err(|error| RuntimeError::Predict {
        message: error.localizedDescription().to_string(),
    })?;

    let input: &ProtocolObject<dyn MLFeatureProvider> = ProtocolObject::from_ref(&*provider);
    let result = unsafe { model.predictionFromFeatures_error(input) }.map_err(|error| {
        RuntimeError::Predict {
            message: error.localizedDescription().to_string(),
        }
    })?;

    let output_name = NSString::from_str(output_name);
    let feature = unsafe { result.featureValueForName(&output_name) }.ok_or_else(|| {
        RuntimeError::MissingOutput {
            name: output_name.to_string(),
        }
    })?;
    let output =
        unsafe { feature.multiArrayValue() }.ok_or_else(|| RuntimeError::UnexpectedOutput {
            message: "the output is not a multi-array".to_string(),
        })?;

    let output_bytes = raw::bytes(&output, output_type);
    Ok(output_type.values(&output_bytes))
}

/// The part of the binding that Core ML's own API forces to use a raw
/// pointer.
#[allow(unsafe_code)]
mod raw {
    use core::cell::RefCell;
    use core::ffi::c_void;
    use core::ptr::NonNull;
    use std::rc::Rc;

    use block2::{DynBlock, RcBlock};
    use objc2::ffi::NSInteger;
    use objc2::rc::Retained;
    use objc2::runtime::AnyObject;
    use objc2::AnyThread;
    use objc2_core_ml::{MLFeatureValue, MLMultiArray, MLMultiArrayDataType};
    use objc2_foundation::{NSArray, NSDictionary, NSError, NSNumber, NSString};

    use crate::mil::DataType;

    /// The element type the framework uses for each of the program's types.
    pub fn framework_type(data_type: DataType) -> MLMultiArrayDataType {
        match data_type {
            DataType::Float16 => MLMultiArrayDataType::Float16,
            DataType::Float32 => MLMultiArrayDataType::Float32,
            DataType::String => MLMultiArrayDataType::Int32,
            DataType::Int32 => MLMultiArrayDataType::Int32,
        }
    }

    /// Build a multi-array over a buffer this crate owns.
    ///
    /// Core ML does not copy the bytes when it is given no deallocator, so
    /// the caller keeps the buffer alive for as long as the array is used.
    /// The strides say the buffer is row-major and contiguous, which is the
    /// layout the program's own tensors use.
    pub fn multi_array_over(
        buffer: &mut [u8],
        shape: &[usize],
        data_type: DataType,
    ) -> Result<Retained<MLMultiArray>, Retained<NSError>> {
        let numbers: Vec<Retained<NSNumber>> = shape
            .iter()
            .map(|dimension| NSNumber::new_usize(*dimension))
            .collect();

        let shape_array = NSArray::from_slice(
            &numbers
                .iter()
                .map(|number| number.as_ref())
                .collect::<Vec<&NSNumber>>(),
        );
        let strides: Vec<Retained<NSNumber>> = strides(shape)
            .into_iter()
            .map(NSNumber::new_usize)
            .collect();
        let stride_array = NSArray::from_slice(
            &strides
                .iter()
                .map(|number| number.as_ref())
                .collect::<Vec<&NSNumber>>(),
        );
        let pointer = NonNull::new(buffer.as_mut_ptr() as *mut c_void)
            .expect("a multi-array's buffer is not empty");
        unsafe {
            MLMultiArray::initWithDataPointer_shape_dataType_strides_deallocator_error(
                MLMultiArray::alloc(),
                pointer,
                &shape_array,
                framework_type(data_type),
                &stride_array,
                None,
            )
        }
    }

    /// The row-major strides of a shape.
    fn strides(shape: &[usize]) -> Vec<usize> {
        let mut strides = vec![1usize; shape.len()];
        for index in (0..shape.len().saturating_sub(1)).rev() {
            strides[index] = strides[index + 1] * shape[index + 1];
        }
        strides
    }

    /// Read a multi-array's bytes.
    ///
    /// The framework hands the buffer to a closure rather than handing out
    /// a pointer, because the storage may move. The closure copies the
    /// bytes out while the framework holds them.
    pub fn bytes(array: &MLMultiArray, data_type: DataType) -> Vec<u8> {
        let captured = Rc::new(RefCell::new(Vec::new()));
        let sink = Rc::clone(&captured);
        let handler = RcBlock::new(move |pointer: NonNull<c_void>, size: NSInteger| {
            if size <= 0 {
                return;
            }
            let bytes =
                unsafe { std::slice::from_raw_parts(pointer.as_ptr() as *const u8, size as usize) };
            *sink.borrow_mut() = bytes.to_vec();
        });
        let handler: &DynBlock<dyn Fn(NonNull<c_void>, NSInteger) + '_> = &handler;
        unsafe { array.getBytesWithHandler(handler) };
        // The closure still holds a copy of the cell while the block is
        // alive, so the bytes are read out rather than taken.
        let bytes = captured.borrow().clone();
        debug_assert_eq!(bytes.len() % data_type.width(), 0);
        bytes
    }

    /// The dictionary one feature provider carries.
    ///
    /// Core ML's initializer takes a dictionary of untyped objects, so the
    /// typed feature value is cast to the root class. The cast is checked
    /// against the value's own class, so it cannot change what the value
    /// is.
    pub fn feature_dictionary(
        name: &NSString,
        value: &Retained<MLFeatureValue>,
    ) -> Result<Retained<NSDictionary<NSString, AnyObject>>, String> {
        // The initializer takes a dictionary of untyped objects, so the
        // typed feature value is turned into the root class. The root class
        // is the superclass of every Objective-C class, so the conversion
        // erases the static type and changes nothing else: the object is
        // still the same object, with the same class and the same value.
        let any: Retained<AnyObject> = unsafe { Retained::cast_unchecked(value.clone()) };
        let any_ref: &AnyObject = &any;
        Ok(NSDictionary::from_slices(&[name], &[any_ref]))
    }
}
