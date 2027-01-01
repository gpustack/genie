#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::mem::size_of;

use metal::nn::{Buffer, Device, Encoder, GpuError};

use crate::audio::{TinyAsrFeatures, TINYASR_BINS};
use crate::config::TinyAsrConfig;
use crate::encoder::load_tensor;
use crate::tensor::TensorError;
use crate::weights::TinyAsrWeights;

mod decoder;

const KERNELS: &[&str] = &[
    "audio_elementwise_f32",
    "audio_select_columns_f32",
    "audio_select_rows_f32",
    "audio_concat_columns_f32",
    "audio_pad_columns_f32",
    "audio_repeat_frames_f32",
    "audio_flatten_image_f32",
    "audio_downsample_f32",
    "audio_softmax_f32",
    "audio_bias_norm_f32",
    "audio_conv2d_f32",
    "audio_depthwise_conv1d_f32",
    "audio_relative_gather_f32",
    "audio_chunk_scale_f32",
    "audio_grouped_decoder_conv_f32",
    "audio_matmul_f32",
];

const OP_ADD: u32 = 0;
const OP_MULTIPLY: u32 = 2;
const OP_ADD_BIAS: u32 = 4;
const OP_RESIDUAL_SCALE: u32 = 5;
const OP_SWOOSH_LEFT: u32 = 6;
const OP_SWOOSH_RIGHT: u32 = 7;
const OP_SIGMOID: u32 = 8;
const OP_TANH: u32 = 9;
const OP_GATED_TANH: u32 = 10;
const OP_MUL_SIGMOID: u32 = 11;
const OP_SCALE_SCALAR: u32 = 12;

#[derive(Clone)]
struct GpuTensor {
    buffer: Buffer,
    shape: Vec<usize>,
}

impl GpuTensor {
    fn new(device: &Device, shape: Vec<usize>, data: &[f32]) -> Result<Self, TensorError> {
        let count = element_count(&shape)?;
        if count == 0 {
            return Err(TensorError::Invalid(
                "GPU tensors must contain at least one value".to_owned(),
            ));
        }
        if count != data.len() {
            return Err(TensorError::Invalid(format!(
                "shape {:?} does not match {} values",
                shape,
                data.len()
            )));
        }
        let mut buffer = device.buffer(
            count
                .checked_mul(size_of::<f32>())
                .ok_or_else(|| TensorError::Invalid("tensor byte length overflow".to_owned()))?,
        )?;
        buffer.write_f32(data)?;
        Ok(Self { buffer, shape })
    }

    fn empty(device: &Device, shape: Vec<usize>) -> Result<Self, TensorError> {
        let count = element_count(&shape)?;
        if count == 0 {
            return Err(TensorError::Invalid(
                "GPU tensors must contain at least one value".to_owned(),
            ));
        }
        let mut buffer = device.buffer(
            count
                .checked_mul(size_of::<f32>())
                .ok_or_else(|| TensorError::Invalid("tensor byte length overflow".to_owned()))?,
        )?;
        buffer.zero();
        Ok(Self { buffer, shape })
    }

    fn from_buffer(buffer: Buffer, shape: Vec<usize>) -> Result<Self, TensorError> {
        let count = element_count(&shape)?;
        if buffer.len()
            < count
                .checked_mul(size_of::<f32>())
                .ok_or_else(|| TensorError::Invalid("tensor byte length overflow".to_owned()))?
        {
            return Err(TensorError::Invalid(
                "GPU buffer is smaller than its tensor shape".to_owned(),
            ));
        }
        Ok(Self { buffer, shape })
    }

    fn len(&self) -> usize {
        element_count(&self.shape).unwrap_or(usize::MAX)
    }

    fn rows(&self) -> usize {
        self.shape.first().copied().unwrap_or(1)
    }

    fn cols(&self) -> usize {
        if self.shape.len() >= 2 {
            self.shape[1]
        } else if self.shape.len() == 1 {
            self.shape[0]
        } else {
            1
        }
    }

    fn matrix(&self) -> Result<(), TensorError> {
        if self.shape.len() != 2 {
            return Err(TensorError::Invalid(format!(
                "expected a matrix, got shape {:?}",
                self.shape
            )));
        }
        Ok(())
    }

    fn reshape(&self, shape: Vec<usize>) -> Result<Self, TensorError> {
        if element_count(&shape)? != self.len() {
            return Err(TensorError::Invalid(
                "reshape changes the tensor element count".to_owned(),
            ));
        }
        Ok(Self {
            buffer: self.buffer.clone(),
            shape,
        })
    }

    fn view_rows(&self, rows: usize, columns: usize) -> Result<Self, TensorError> {
        if rows == 0 || columns == 0 || rows > self.rows() || columns != self.cols() {
            return Err(TensorError::Invalid("invalid GPU row view".to_owned()));
        }
        let buffer = self.buffer.f32_rows(0, rows, columns)?;
        Self::from_buffer(buffer, vec![rows, columns])
    }

    fn read(&self) -> Result<Vec<f32>, TensorError> {
        Ok(self.buffer.read_f32()?)
    }
}

fn element_count(shape: &[usize]) -> Result<usize, TensorError> {
    shape.iter().try_fold(1usize, |acc, &dimension| {
        acc.checked_mul(dimension)
            .ok_or_else(|| TensorError::Invalid("tensor shape element count overflow".to_owned()))
    })
}

fn param(value: usize) -> Result<u32, TensorError> {
    u32::try_from(value).map_err(|_| TensorError::Invalid("GPU parameter exceeds u32".to_owned()))
}

fn upload_u32(device: &Device, values: &[u32]) -> Result<Buffer, TensorError> {
    let mut buffer =
        device.buffer(values.len().checked_mul(size_of::<u32>()).ok_or_else(|| {
            TensorError::Invalid("index buffer byte length overflow".to_owned())
        })?)?;
    buffer.write_u32(values)?;
    Ok(buffer)
}

struct GpuWeights {
    tensors: BTreeMap<String, GpuTensor>,
}

impl GpuWeights {
    fn load(device: &Device, weights: &TinyAsrWeights) -> Result<Self, TensorError> {
        let mut tensors = BTreeMap::new();
        for name in weights.tensors().keys() {
            let tensor = load_tensor(weights, name)?;
            let gpu = GpuTensor::new(device, tensor.shape().to_vec(), tensor.data())?;
            tensors.insert(name.clone(), gpu);
        }
        Ok(Self { tensors })
    }

    fn get(&self, name: &str) -> Result<&GpuTensor, TensorError> {
        self.tensors
            .get(name)
            .ok_or_else(|| TensorError::MissingTensor(name.to_owned()))
    }

    fn optional(&self, name: &str) -> Option<&GpuTensor> {
        self.tensors.get(name)
    }

    fn scalar(&self, name: &str) -> Result<f32, TensorError> {
        let values = self.get(name)?.read()?;
        if values.len() != 1 {
            return Err(TensorError::Invalid(format!(
                "tensor '{name}' is not a scalar"
            )));
        }
        Ok(values[0])
    }
}

fn empty_like(device: &Device, tensor: &GpuTensor) -> Result<GpuTensor, TensorError> {
    GpuTensor::empty(device, tensor.shape.clone())
}

type ElementwiseTensors<'a> = (&'a GpuTensor, &'a GpuTensor, &'a GpuTensor, &'a GpuTensor);

fn elementwise(
    encoder: &Encoder<'_>,
    op: u32,
    tensors: ElementwiseTensors<'_>,
    columns: usize,
    scalar: f32,
) -> Result<(), TensorError> {
    let (a, b, c, out) = tensors;
    let count = out.len();
    if count == 0 || columns == 0 {
        return Err(TensorError::Invalid(
            "elementwise dispatch requires nonzero dimensions".to_owned(),
        ));
    }
    encoder.bind(0, &a.buffer);
    encoder.bind(1, &b.buffer);
    encoder.bind(2, &c.buffer);
    encoder.bind(3, &out.buffer);
    encoder.set_u32(4, param(count)?);
    encoder.set_u32(5, param(columns)?);
    encoder.set_u32(6, op);
    encoder.set_f32(7, scalar);
    encoder.dispatch_1d("audio_elementwise_f32", count)?;
    Ok(())
}

fn binary(
    encoder: &Encoder<'_>,
    op: u32,
    left: &GpuTensor,
    right: &GpuTensor,
) -> Result<GpuTensor, TensorError> {
    if left.shape != right.shape {
        return Err(TensorError::Invalid("tensor shapes differ".to_owned()));
    }
    let out = empty_like(encoder.device(), left)?;
    elementwise(encoder, op, (left, right, left, &out), left.cols(), 0.0)?;
    Ok(out)
}

fn add(
    left: &GpuTensor,
    right: &GpuTensor,
    encoder: &Encoder<'_>,
) -> Result<GpuTensor, TensorError> {
    binary(encoder, OP_ADD, left, right)
}

fn multiply(
    left: &GpuTensor,
    right: &GpuTensor,
    encoder: &Encoder<'_>,
) -> Result<GpuTensor, TensorError> {
    binary(encoder, OP_MULTIPLY, left, right)
}

fn unary(
    encoder: &Encoder<'_>,
    op: u32,
    input: &GpuTensor,
    scalar: f32,
) -> Result<GpuTensor, TensorError> {
    let out = empty_like(encoder.device(), input)?;
    elementwise(
        encoder,
        op,
        (input, input, input, &out),
        input.cols(),
        scalar,
    )?;
    Ok(out)
}

fn add_bias(
    encoder: &Encoder<'_>,
    input: &GpuTensor,
    bias: &GpuTensor,
) -> Result<GpuTensor, TensorError> {
    input.matrix()?;
    if bias.len() != input.cols() {
        return Err(TensorError::Invalid("bias shape mismatch".to_owned()));
    }
    let out = empty_like(encoder.device(), input)?;
    elementwise(
        encoder,
        OP_ADD_BIAS,
        (input, bias, input, &out),
        input.cols(),
        0.0,
    )?;
    Ok(out)
}

fn residual_scale(
    encoder: &Encoder<'_>,
    original: &GpuTensor,
    current: &GpuTensor,
    scale: &GpuTensor,
) -> Result<GpuTensor, TensorError> {
    if original.shape != current.shape {
        return Err(TensorError::Invalid("tensor shapes differ".to_owned()));
    }
    original.matrix()?;
    if scale.len() != original.cols() {
        return Err(TensorError::Invalid(
            "channel scale shape mismatch".to_owned(),
        ));
    }
    let out = empty_like(encoder.device(), original)?;
    elementwise(
        encoder,
        OP_RESIDUAL_SCALE,
        (original, current, scale, &out),
        original.cols(),
        0.0,
    )?;
    Ok(out)
}

fn scale_scalar(
    encoder: &Encoder<'_>,
    input: &GpuTensor,
    scale: f32,
) -> Result<GpuTensor, TensorError> {
    unary(encoder, OP_SCALE_SCALAR, input, scale)
}

fn select_columns(
    encoder: &Encoder<'_>,
    input: &GpuTensor,
    start: usize,
    width: usize,
) -> Result<GpuTensor, TensorError> {
    input.matrix()?;
    if input.rows() == 0 || input.cols() == 0 || width == 0 {
        return Err(TensorError::Invalid(
            "column selection requires nonzero dimensions".to_owned(),
        ));
    }
    if start
        .checked_add(width)
        .is_none_or(|end| end > input.cols())
    {
        return Err(TensorError::Invalid(
            "column selection is out of range".to_owned(),
        ));
    }
    let rows = input.rows();
    let out = GpuTensor::empty(encoder.device(), vec![rows, width])?;
    encoder.bind(0, &input.buffer);
    encoder.bind(1, &out.buffer);
    encoder.set_u32(2, param(rows)?);
    encoder.set_u32(3, param(input.cols())?);
    encoder.set_u32(4, param(start)?);
    encoder.set_u32(5, param(width)?);
    encoder.dispatch_1d("audio_select_columns_f32", out.len())?;
    Ok(out)
}

fn select_rows(
    encoder: &Encoder<'_>,
    input: &GpuTensor,
    rows: &[u32],
) -> Result<GpuTensor, TensorError> {
    let vector = input.shape.len() == 1;
    if !vector {
        input.matrix()?;
    }
    if input.len() == 0 || rows.iter().any(|row| *row as usize >= input.rows()) {
        return Err(TensorError::Invalid(
            "row selection is out of range".to_owned(),
        ));
    }
    let indices = upload_u32(encoder.device(), rows)?;
    let output_shape = if vector {
        vec![rows.len()]
    } else {
        vec![rows.len(), input.cols()]
    };
    let out = GpuTensor::empty(encoder.device(), output_shape)?;
    encoder.bind(0, &input.buffer);
    encoder.bind(1, &indices);
    encoder.bind(2, &out.buffer);
    encoder.set_u32(3, param(input.rows())?);
    encoder.set_u32(4, param(if vector { 1 } else { input.cols() })?);
    encoder.set_u32(5, param(rows.len())?);
    encoder.set_u32(6, u32::from(vector));
    encoder.dispatch_1d("audio_select_rows_f32", out.len())?;
    Ok(out)
}

fn concat_columns(
    encoder: &Encoder<'_>,
    left: &GpuTensor,
    right: &GpuTensor,
) -> Result<GpuTensor, TensorError> {
    left.matrix()?;
    right.matrix()?;
    if left.rows() != right.rows() {
        return Err(TensorError::Invalid(
            "cannot concatenate different row counts".to_owned(),
        ));
    }
    let rows = left.rows();
    let left_cols = left.cols();
    let right_cols = right.cols();
    let out = GpuTensor::empty(encoder.device(), vec![rows, left_cols + right_cols])?;
    encoder.bind(0, &left.buffer);
    encoder.bind(1, &right.buffer);
    encoder.bind(2, &out.buffer);
    encoder.set_u32(3, param(rows)?);
    encoder.set_u32(4, param(left_cols)?);
    encoder.set_u32(5, param(right_cols)?);
    encoder.dispatch_1d("audio_concat_columns_f32", out.len())?;
    Ok(out)
}

fn pad_columns(
    encoder: &Encoder<'_>,
    input: &GpuTensor,
    output_columns: usize,
) -> Result<GpuTensor, TensorError> {
    input.matrix()?;
    if output_columns < input.cols() {
        return select_columns(encoder, input, 0, output_columns);
    }
    let rows = input.rows();
    let out = GpuTensor::empty(encoder.device(), vec![rows, output_columns])?;
    encoder.bind(0, &input.buffer);
    encoder.bind(1, &out.buffer);
    encoder.set_u32(2, param(rows)?);
    encoder.set_u32(3, param(input.cols())?);
    encoder.set_u32(4, param(output_columns)?);
    encoder.dispatch_1d("audio_pad_columns_f32", out.len())?;
    Ok(out)
}

fn repeat_frames(
    encoder: &Encoder<'_>,
    input: &GpuTensor,
    factor: usize,
) -> Result<GpuTensor, TensorError> {
    input.matrix()?;
    if factor == 0 {
        return Err(TensorError::Invalid(
            "repeat factor must be positive".to_owned(),
        ));
    }
    let rows = input.rows();
    let columns = input.cols();
    if rows == 0 || columns == 0 {
        return Err(TensorError::Invalid(
            "repeat requires nonzero dimensions".to_owned(),
        ));
    }
    let output_rows = rows
        .checked_mul(factor)
        .ok_or_else(|| TensorError::Invalid("repeat row count overflow".to_owned()))?;
    let out = GpuTensor::empty(encoder.device(), vec![output_rows, columns])?;
    encoder.bind(0, &input.buffer);
    encoder.bind(1, &out.buffer);
    encoder.set_u32(2, param(rows)?);
    encoder.set_u32(3, param(columns)?);
    encoder.set_u32(4, param(factor)?);
    encoder.dispatch_1d("audio_repeat_frames_f32", out.len())?;
    Ok(out)
}

fn flatten_image(encoder: &Encoder<'_>, input: &GpuTensor) -> Result<GpuTensor, TensorError> {
    if input.shape.len() != 3 {
        return Err(TensorError::Invalid("expected an NHWC image".to_owned()));
    }
    let height = input.shape[0];
    let width = input.shape[1];
    let channels = input.shape[2];
    let out = GpuTensor::empty(encoder.device(), vec![height, width * channels])?;
    encoder.bind(0, &input.buffer);
    encoder.bind(1, &out.buffer);
    encoder.set_u32(2, param(height)?);
    encoder.set_u32(3, param(width)?);
    encoder.set_u32(4, param(channels)?);
    encoder.dispatch_1d("audio_flatten_image_f32", out.len())?;
    Ok(out)
}

fn downsample(
    encoder: &Encoder<'_>,
    input: &GpuTensor,
    weights: &GpuTensor,
) -> Result<GpuTensor, TensorError> {
    input.matrix()?;
    let rows = input.rows();
    let columns = input.cols();
    let factor = weights.len();
    if rows == 0 || columns == 0 {
        return Err(TensorError::Invalid(
            "downsample requires nonzero dimensions".to_owned(),
        ));
    }
    if factor == 0 {
        return Err(TensorError::Invalid(
            "downsample factor must be positive".to_owned(),
        ));
    }
    let output_rows = rows.div_ceil(factor);
    let out = GpuTensor::empty(encoder.device(), vec![output_rows, columns])?;
    encoder.bind(0, &input.buffer);
    encoder.bind(1, &weights.buffer);
    encoder.bind(2, &out.buffer);
    encoder.set_u32(3, param(rows)?);
    encoder.set_u32(4, param(columns)?);
    encoder.set_u32(5, param(factor)?);
    encoder.dispatch_1d("audio_downsample_f32", out.len())?;
    Ok(out)
}

fn softmax(encoder: &Encoder<'_>, input: &GpuTensor) -> Result<GpuTensor, TensorError> {
    input.matrix()?;
    let rows = input.rows();
    let columns = input.cols();
    if rows == 0 || columns == 0 {
        return Err(TensorError::Invalid(
            "softmax requires nonzero dimensions".to_owned(),
        ));
    }
    let out = empty_like(encoder.device(), input)?;
    encoder.bind(0, &input.buffer);
    encoder.bind(1, &out.buffer);
    encoder.set_u32(2, param(rows)?);
    encoder.set_u32(3, param(columns)?);
    encoder.dispatch_1d("audio_softmax_f32", rows)?;
    Ok(out)
}

fn bias_norm(
    encoder: &Encoder<'_>,
    input: &GpuTensor,
    bias: &GpuTensor,
    log_scale: f32,
) -> Result<GpuTensor, TensorError> {
    input.matrix()?;
    if input.rows() == 0 || input.cols() == 0 || bias.len() != input.cols() {
        return Err(TensorError::Invalid("bias norm shape mismatch".to_owned()));
    }
    let rows = input.rows();
    let columns = input.cols();
    let out = empty_like(encoder.device(), input)?;
    encoder.bind(0, &input.buffer);
    encoder.bind(1, &bias.buffer);
    encoder.bind(2, &out.buffer);
    encoder.set_u32(3, param(rows)?);
    encoder.set_u32(4, param(columns)?);
    encoder.set_f32(5, log_scale);
    encoder.dispatch_1d("audio_bias_norm_f32", rows)?;
    Ok(out)
}

fn conv2d(
    encoder: &Encoder<'_>,
    input: &GpuTensor,
    weight: &GpuTensor,
    bias: Option<&GpuTensor>,
    stride: (usize, usize),
    padding: (usize, usize),
    depthwise: bool,
) -> Result<GpuTensor, TensorError> {
    if input.shape.len() != 3 || weight.shape.len() != 4 || stride.0 == 0 || stride.1 == 0 {
        return Err(TensorError::Invalid(
            "invalid convolution shape or stride".to_owned(),
        ));
    }
    let height = input.shape[0];
    let width = input.shape[1];
    let channels = input.shape[2];
    let out_channels = weight.shape[0];
    let kernel_height = weight.shape[2];
    let kernel_width = weight.shape[3];
    if depthwise {
        if weight.shape[1] != 1 || channels != out_channels {
            return Err(TensorError::Invalid(
                "depthwise convolution shape mismatch".to_owned(),
            ));
        }
    } else if weight.shape[1] != channels {
        return Err(TensorError::Invalid(
            "convolution input channel mismatch".to_owned(),
        ));
    }
    if bias.is_some_and(|tensor| tensor.len() != out_channels) {
        return Err(TensorError::Invalid(
            "convolution bias length mismatch".to_owned(),
        ));
    }
    if height == 0
        || width == 0
        || channels == 0
        || out_channels == 0
        || kernel_height == 0
        || kernel_width == 0
    {
        return Err(TensorError::Invalid(
            "convolution dimensions must be nonzero".to_owned(),
        ));
    }
    let padded_height = height
        .checked_add(
            padding
                .0
                .checked_mul(2)
                .ok_or_else(|| TensorError::Invalid("convolution padding overflow".to_owned()))?,
        )
        .ok_or_else(|| TensorError::Invalid("convolution geometry overflow".to_owned()))?;
    let padded_width = width
        .checked_add(
            padding
                .1
                .checked_mul(2)
                .ok_or_else(|| TensorError::Invalid("convolution padding overflow".to_owned()))?,
        )
        .ok_or_else(|| TensorError::Invalid("convolution geometry overflow".to_owned()))?;
    if padded_height < kernel_height || padded_width < kernel_width {
        return Err(TensorError::Invalid(
            "convolution kernel exceeds the padded input".to_owned(),
        ));
    }
    let out_height = (padded_height - kernel_height) / stride.0 + 1;
    let out_width = (padded_width - kernel_width) / stride.1 + 1;
    let out = GpuTensor::empty(encoder.device(), vec![out_height, out_width, out_channels])?;
    encoder.bind(0, &input.buffer);
    encoder.bind(1, &weight.buffer);
    encoder.bind(
        2,
        bias.map(|tensor| &tensor.buffer).unwrap_or(&input.buffer),
    );
    encoder.bind(3, &out.buffer);
    for (index, value) in [
        height,
        width,
        channels,
        out_channels,
        kernel_height,
        kernel_width,
        stride.0,
        stride.1,
        padding.0,
        padding.1,
        out_height,
        out_width,
        usize::from(depthwise),
        usize::from(bias.is_some()),
    ]
    .into_iter()
    .enumerate()
    {
        encoder.set_u32(4 + index, param(value)?);
    }
    encoder.dispatch_1d("audio_conv2d_f32", out.len())?;
    Ok(out)
}

fn depthwise_conv1d(
    encoder: &Encoder<'_>,
    input: &GpuTensor,
    weight: &GpuTensor,
    bias: Option<&GpuTensor>,
    causal: bool,
) -> Result<GpuTensor, TensorError> {
    input.matrix()?;
    if weight.shape.len() != 3 || weight.shape[1] != 1 || weight.shape[0] != input.cols() {
        return Err(TensorError::Invalid("invalid depthwise shapes".to_owned()));
    }
    if bias.is_some_and(|tensor| tensor.len() != input.cols()) {
        return Err(TensorError::Invalid(
            "depthwise bias length mismatch".to_owned(),
        ));
    }
    let frames = input.rows();
    let channels = input.cols();
    let kernel = weight.shape[2];
    if frames == 0 || channels == 0 || kernel == 0 {
        return Err(TensorError::Invalid(
            "depthwise convolution dimensions must be nonzero".to_owned(),
        ));
    }
    let padding = if causal { kernel - 1 } else { kernel / 2 };
    let out = empty_like(encoder.device(), input)?;
    encoder.bind(0, &input.buffer);
    encoder.bind(1, &weight.buffer);
    encoder.bind(
        2,
        bias.map(|tensor| &tensor.buffer).unwrap_or(&input.buffer),
    );
    encoder.bind(3, &out.buffer);
    encoder.set_u32(4, param(frames)?);
    encoder.set_u32(5, param(channels)?);
    encoder.set_u32(6, param(kernel)?);
    encoder.set_u32(7, param(padding)?);
    encoder.set_u32(8, u32::from(bias.is_some()));
    encoder.dispatch_1d("audio_depthwise_conv1d_f32", out.len())?;
    Ok(out)
}

fn relative_gather(
    encoder: &Encoder<'_>,
    offsets: &GpuTensor,
    frames: usize,
) -> Result<GpuTensor, TensorError> {
    offsets.matrix()?;
    if frames == 0 {
        return Err(TensorError::Invalid(
            "relative attention requires nonzero frames".to_owned(),
        ));
    }
    if offsets.rows() != frames || offsets.cols() != 2 * frames - 1 {
        return Err(TensorError::Invalid(
            "invalid relative position shape".to_owned(),
        ));
    }
    let out = GpuTensor::empty(encoder.device(), vec![frames, frames])?;
    encoder.bind(0, &offsets.buffer);
    encoder.bind(1, &out.buffer);
    encoder.set_u32(2, param(frames)?);
    encoder.dispatch_1d("audio_relative_gather_f32", out.len())?;
    Ok(out)
}

fn chunk_scale(
    encoder: &Encoder<'_>,
    input: &GpuTensor,
    edge: &GpuTensor,
) -> Result<GpuTensor, TensorError> {
    input.matrix()?;
    if edge.shape.len() != 3 || edge.shape[0] != 2 || edge.shape[1] != input.cols() {
        return Err(TensorError::Invalid("invalid chunk edge shape".to_owned()));
    }
    let frames = input.rows();
    let channels = input.cols();
    let kernel = edge.shape[2];
    if frames == 0 || channels == 0 || kernel == 0 {
        return Err(TensorError::Invalid(
            "chunk scale dimensions must be nonzero".to_owned(),
        ));
    }
    let out = empty_like(encoder.device(), input)?;
    encoder.bind(0, &input.buffer);
    encoder.bind(1, &edge.buffer);
    encoder.bind(2, &out.buffer);
    encoder.set_u32(3, param(frames)?);
    encoder.set_u32(4, param(channels)?);
    encoder.set_u32(5, param(kernel)?);
    encoder.dispatch_1d("audio_chunk_scale_f32", out.len())?;
    Ok(out)
}

fn grouped_decoder_conv(
    encoder: &Encoder<'_>,
    input: &GpuTensor,
    weight: &GpuTensor,
) -> Result<GpuTensor, TensorError> {
    input.matrix()?;
    if input.rows() < 2
        || weight.shape.len() != 3
        || weight.shape[0] != input.cols()
        || weight.shape[1] != 4
        || weight.shape[2] != 2
    {
        return Err(TensorError::Invalid(
            "invalid decoder convolution geometry".to_owned(),
        ));
    }
    let channels = input.cols();
    let out = GpuTensor::empty(encoder.device(), vec![1, channels])?;
    encoder.bind(0, &input.buffer);
    encoder.bind(1, &weight.buffer);
    encoder.bind(2, &out.buffer);
    encoder.set_u32(3, param(input.rows())?);
    encoder.set_u32(4, param(channels)?);
    encoder.dispatch_1d("audio_grouped_decoder_conv_f32", channels)?;
    Ok(out)
}

fn matmul(
    encoder: &Encoder<'_>,
    left: &GpuTensor,
    right: &GpuTensor,
    transpose_right: bool,
) -> Result<GpuTensor, TensorError> {
    matmul_with_bias(encoder, left, right, transpose_right, None)
}

fn matmul_with_bias(
    encoder: &Encoder<'_>,
    left: &GpuTensor,
    right: &GpuTensor,
    transpose_right: bool,
    bias: Option<&GpuTensor>,
) -> Result<GpuTensor, TensorError> {
    left.matrix()?;
    right.matrix()?;
    if left.rows() == 0 || left.cols() == 0 || right.len() == 0 {
        return Err(TensorError::Invalid(
            "matmul requires nonzero dimensions".to_owned(),
        ));
    }
    let (right_inner, columns) = if transpose_right {
        (right.cols(), right.rows())
    } else {
        (right.rows(), right.cols())
    };
    if left.cols() != right_inner || columns == 0 {
        return Err(TensorError::Invalid(
            "matmul inner dimensions differ".to_owned(),
        ));
    }
    if bias.is_some_and(|tensor| tensor.len() != columns) {
        return Err(TensorError::Invalid(
            "linear bias length mismatch".to_owned(),
        ));
    }
    let rows = left.rows();
    let inner = left.cols();
    let out = GpuTensor::empty(encoder.device(), vec![rows, columns])?;
    encoder.bind(0, &left.buffer);
    encoder.bind(1, &right.buffer);
    encoder.bind(2, bias.map(|tensor| &tensor.buffer).unwrap_or(&left.buffer));
    encoder.bind(3, &out.buffer);
    encoder.set_u32(4, param(rows)?);
    encoder.set_u32(5, param(inner)?);
    encoder.set_u32(6, param(columns)?);
    encoder.set_u32(7, u32::from(transpose_right));
    encoder.set_u32(8, u32::from(bias.is_some()));
    encoder.dispatch_1d("audio_matmul_f32", out.len())?;
    Ok(out)
}

fn linear(
    encoder: &Encoder<'_>,
    input: &GpuTensor,
    weight: &GpuTensor,
    bias: Option<&GpuTensor>,
) -> Result<GpuTensor, TensorError> {
    input.matrix()?;
    let weight = if weight.shape.len() == 4 && weight.shape[2] == 1 && weight.shape[3] == 1 {
        weight.reshape(vec![weight.shape[0], weight.shape[1]])?
    } else {
        weight.clone()
    };
    weight.matrix()?;
    let weight = if weight.cols() > input.cols() {
        select_columns(encoder, &weight, 0, input.cols())?
    } else {
        weight
    };
    if weight.cols() != input.cols() {
        return Err(TensorError::Invalid(
            "linear input and weight columns differ".to_owned(),
        ));
    }
    matmul_with_bias(encoder, input, &weight, true, bias)
}

fn linear_named(
    encoder: &Encoder<'_>,
    weights: &GpuWeights,
    input: &GpuTensor,
    prefix: &str,
) -> Result<GpuTensor, TensorError> {
    let weight = weights.get(&format!("{prefix}.weight"))?;
    let bias = weights.optional(&format!("{prefix}.bias"));
    linear(encoder, input, weight, bias)
}

fn linear_image(
    encoder: &Encoder<'_>,
    input: &GpuTensor,
    weight: &GpuTensor,
    bias: Option<&GpuTensor>,
) -> Result<GpuTensor, TensorError> {
    if input.shape.len() != 3 {
        return Err(TensorError::Invalid("expected an NHWC image".to_owned()));
    }
    let height = input.shape[0];
    let width = input.shape[1];
    let channels = input.shape[2];
    let rows = height * width;
    let matrix = input.reshape(vec![rows, channels])?;
    let output = linear(encoder, &matrix, weight, bias)?;
    output.reshape(vec![height, width, output.cols()])
}

fn encoder_embed(
    encoder: &Encoder<'_>,
    weights: &GpuWeights,
    image: &GpuTensor,
    language: usize,
) -> Result<GpuTensor, TensorError> {
    let mut image = image.clone();
    for (index, (stride_h, stride_w)) in [(1, 1), (2, 2), (1, 2)].into_iter().enumerate() {
        let prefix = format!("encoder_embed.conv.{}", [0, 4, 7][index]);
        let weight = weights.get(&format!("{prefix}.weight"))?;
        let bias = weights.optional(&format!("{prefix}.bias"));
        let padding = if index == 0 { (0, 1) } else { (0, 0) };
        image = conv2d(
            encoder,
            &image,
            weight,
            bias,
            (stride_h, stride_w),
            padding,
            false,
        )?;
        image = unary(encoder, OP_SWOOSH_RIGHT, &image, 0.0)?;
    }

    let prefix = "encoder_embed.convnext";
    let residual_base = image.clone();
    let depthwise = weights.get(&format!("{prefix}.depthwise_conv.weight"))?;
    let depthwise_bias = weights.optional(&format!("{prefix}.depthwise_conv.bias"));
    image = conv2d(
        encoder,
        &image,
        depthwise,
        depthwise_bias,
        (1, 1),
        (3, 3),
        true,
    )?;
    let pointwise1 = weights.get(&format!("{prefix}.pointwise_conv1.weight"))?;
    let pointwise1_bias = weights.optional(&format!("{prefix}.pointwise_conv1.bias"));
    let mut projected = linear_image(encoder, &image, pointwise1, pointwise1_bias)?;
    projected = unary(encoder, OP_SWOOSH_LEFT, &projected, 0.0)?;
    let pointwise2 = weights.get(&format!("{prefix}.pointwise_conv2.weight"))?;
    let pointwise2_bias = weights.optional(&format!("{prefix}.pointwise_conv2.bias"));
    let residual = linear_image(encoder, &projected, pointwise2, pointwise2_bias)?;
    image = add(&residual_base, &residual, encoder)?;

    let flattened = flatten_image(encoder, &image)?;
    let output_weight = weights.get("encoder_embed.out.weight")?;
    let output_bias = weights.optional("encoder_embed.out.bias");
    let output = linear(encoder, &flattened, output_weight, output_bias)?;
    let norm_bias = weights.get("encoder_embed.out_norm.bias")?;
    let log_scale = weights.scalar("encoder_embed.out_norm.log_scale")?;
    let output = bias_norm(encoder, &output, norm_bias, log_scale)?;
    let language_embedding = weights.get("lang_embed.weight")?;
    if language >= language_embedding.rows() {
        return Err(TensorError::Invalid(
            "language index is out of range".to_owned(),
        ));
    }
    let language_row = select_rows(encoder, language_embedding, &[language as u32])?;
    let language_row = repeat_frames(encoder, &language_row, output.rows())?;
    add(&output, &language_row, encoder)
}

fn feed_forward(
    encoder: &Encoder<'_>,
    weights: &GpuWeights,
    input: &GpuTensor,
    prefix: &str,
) -> Result<GpuTensor, TensorError> {
    let hidden = linear_named(encoder, weights, input, &format!("{prefix}.in_proj"))?;
    let activated = unary(encoder, OP_SWOOSH_LEFT, &hidden, 0.0)?;
    let output = linear_named(encoder, weights, &activated, &format!("{prefix}.out_proj"))?;
    add(input, &output, encoder)
}

#[derive(Clone, Copy)]
struct AttentionGeometry {
    num_heads: usize,
    query_dim: usize,
    pos_head_dim: usize,
}

fn attention(
    encoder: &Encoder<'_>,
    weights: &GpuWeights,
    input: &GpuTensor,
    positions: &GpuTensor,
    prefix: &str,
    geometry: AttentionGeometry,
) -> Result<Vec<GpuTensor>, TensorError> {
    let AttentionGeometry {
        num_heads,
        query_dim,
        pos_head_dim,
    } = geometry;
    let qkv = linear_named(encoder, weights, input, &format!("{prefix}.in_proj"))?;
    let position = linear_named(encoder, weights, positions, &format!("{prefix}.linear_pos"))?;
    let query = select_columns(encoder, &qkv, 0, num_heads * query_dim)?;
    let key = select_columns(encoder, &qkv, num_heads * query_dim, num_heads * query_dim)?;
    let relative = select_columns(
        encoder,
        &qkv,
        2 * num_heads * query_dim,
        num_heads * pos_head_dim,
    )?;
    let frames = input.rows();
    let mut output = Vec::with_capacity(num_heads);
    for head in 0..num_heads {
        let query = select_columns(encoder, &query, head * query_dim, query_dim)?;
        let key = select_columns(encoder, &key, head * query_dim, query_dim)?;
        let relative = select_columns(encoder, &relative, head * pos_head_dim, pos_head_dim)?;
        let position = select_columns(encoder, &position, head * pos_head_dim, pos_head_dim)?;
        let scores = matmul(encoder, &query, &key, true)?;
        let offsets = matmul(encoder, &relative, &position, true)?;
        let gathered = relative_gather(encoder, &offsets, frames)?;
        let scores = add(&scores, &gathered, encoder)?;
        output.push(softmax(encoder, &scores)?);
    }
    Ok(output)
}

fn attend(
    encoder: &Encoder<'_>,
    weights: &[GpuTensor],
    values: &GpuTensor,
    num_heads: usize,
    value_dim: usize,
) -> Result<GpuTensor, TensorError> {
    let mut combined: Option<GpuTensor> = None;
    for (head, attention) in weights.iter().enumerate().take(num_heads) {
        let values = select_columns(encoder, values, head * value_dim, value_dim)?;
        let attended = matmul(encoder, attention, &values, false)?;
        combined = Some(match combined {
            Some(previous) => concat_columns(encoder, &previous, &attended)?,
            None => attended,
        });
    }
    combined.ok_or_else(|| TensorError::Invalid("attention has no heads".to_owned()))
}

fn convolution_module(
    encoder: &Encoder<'_>,
    weights: &GpuWeights,
    input: &GpuTensor,
    prefix: &str,
) -> Result<GpuTensor, TensorError> {
    let joined = linear_named(encoder, weights, input, &format!("{prefix}.in_proj"))?;
    let channels = joined.cols() / 2;
    let value = select_columns(encoder, &joined, 0, channels)?;
    let gate = select_columns(encoder, &joined, channels, channels)?;
    let value = {
        let out = empty_like(encoder.device(), &value)?;
        elementwise(
            encoder,
            OP_MUL_SIGMOID,
            (&value, &gate, &value, &out),
            channels,
            0.0,
        )?;
        out
    };
    let causal_weight = weights.get(&format!("{prefix}.depthwise_conv.causal_conv.weight"))?;
    let causal_bias = weights.optional(&format!("{prefix}.depthwise_conv.causal_conv.bias"));
    let causal = depthwise_conv1d(encoder, &value, causal_weight, causal_bias, true)?;
    let chunk_weight = weights.get(&format!("{prefix}.depthwise_conv.chunkwise_conv.weight"))?;
    let chunk_bias = weights.optional(&format!("{prefix}.depthwise_conv.chunkwise_conv.bias"));
    let chunk = depthwise_conv1d(encoder, &value, chunk_weight, chunk_bias, false)?;
    let edge = weights.get(&format!("{prefix}.depthwise_conv.chunkwise_conv_scale"))?;
    let scaled = chunk_scale(encoder, &chunk, edge)?;
    let combined = add(&causal, &scaled, encoder)?;
    let activated = unary(encoder, OP_SWOOSH_RIGHT, &combined, 0.0)?;
    let output = linear_named(encoder, weights, &activated, &format!("{prefix}.out_proj"))?;
    add(input, &output, encoder)
}

fn apply_norm(
    encoder: &Encoder<'_>,
    weights: &GpuWeights,
    input: &GpuTensor,
    prefix: &str,
) -> Result<GpuTensor, TensorError> {
    let bias = weights.get(&format!("{prefix}.bias"))?;
    let log_scale = weights.scalar(&format!("{prefix}.log_scale"))?;
    bias_norm(encoder, input, bias, log_scale)
}

fn zip_layer(
    encoder: &Encoder<'_>,
    input: &GpuTensor,
    weights: &GpuWeights,
    prefix: &str,
    positions: &GpuTensor,
    geometry: AttentionGeometry,
) -> Result<GpuTensor, TensorError> {
    let num_heads = geometry.num_heads;
    let original = input.clone();
    let attention = attention(
        encoder,
        weights,
        input,
        positions,
        &format!("{prefix}self_attn_weights"),
        geometry,
    )?;
    let mut x = feed_forward(encoder, weights, input, &format!("{prefix}feed_forward1"))?;
    let joined = linear_named(
        encoder,
        weights,
        &x,
        &format!("{prefix}nonlin_attention.in_proj"),
    )?;
    let hidden = joined.cols() / 3;
    let gate = select_columns(encoder, &joined, 0, hidden)?;
    let value = select_columns(encoder, &joined, hidden, hidden)?;
    let z = select_columns(encoder, &joined, 2 * hidden, hidden)?;
    let gated = {
        let out = empty_like(encoder.device(), &gate)?;
        elementwise(
            encoder,
            OP_GATED_TANH,
            (&gate, &value, &gate, &out),
            hidden,
            0.0,
        )?;
        out
    };
    let attended = matmul(encoder, &attention[0], &gated, false)?;
    let weighted = multiply(&attended, &z, encoder)?;
    let projected = linear_named(
        encoder,
        weights,
        &weighted,
        &format!("{prefix}nonlin_attention.out_proj"),
    )?;
    x = add(&x, &projected, encoder)?;

    for index in 1..=2 {
        let self_attention = format!("{prefix}self_attn{index}");
        let value = linear_named(encoder, weights, &x, &format!("{self_attention}.in_proj"))?;
        let value_dim = value.cols() / num_heads;
        let attended = attend(encoder, &attention, &value, num_heads, value_dim)?;
        let projected = linear_named(
            encoder,
            weights,
            &attended,
            &format!("{self_attention}.out_proj"),
        )?;
        x = add(&x, &projected, encoder)?;
        x = convolution_module(encoder, weights, &x, &format!("{prefix}conv_module{index}"))?;
        x = feed_forward(
            encoder,
            weights,
            &x,
            &format!("{prefix}feed_forward{}", index + 1),
        )?;
        if index == 1 {
            let scale = weights.get(&format!("{prefix}bypass_mid.bypass_scale"))?;
            x = residual_scale(encoder, &original, &x, scale)?;
        }
    }

    let normalized = apply_norm(encoder, weights, &x, &format!("{prefix}norm"))?;
    let scale = weights.get(&format!("{prefix}bypass.bypass_scale"))?;
    let output = residual_scale(encoder, &original, &normalized, scale)?;
    Ok(output)
}

fn softmax_cpu(values: &[f32]) -> Vec<f32> {
    let maximum = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut output: Vec<f32> = values.iter().map(|value| (value - maximum).exp()).collect();
    let sum: f32 = output.iter().sum();
    for value in &mut output {
        *value /= sum;
    }
    output
}

fn downsample_with_bias(
    encoder: &Encoder<'_>,
    input: &GpuTensor,
    bias: &GpuTensor,
) -> Result<GpuTensor, TensorError> {
    let weights = GpuTensor::new(
        encoder.device(),
        vec![bias.len()],
        &softmax_cpu(&bias.read()?),
    )?;
    downsample(encoder, input, &weights)
}

fn encode(
    encoder: &Encoder<'_>,
    weights: &GpuWeights,
    config: &TinyAsrConfig,
    image: &GpuTensor,
    language: usize,
) -> Result<GpuTensor, TensorError> {
    let mut x = encoder_embed(encoder, weights, image, language)?;
    let stacks = crate::encoder::layer::runtime_usize(config, "n_stacks")?;
    let mut outputs = Vec::with_capacity(stacks);
    for stack in 0..stacks {
        let dim = crate::encoder::layer::runtime_usize(config, &format!("encoder_dim.{stack}"))?;
        let layers =
            crate::encoder::layer::runtime_usize(config, &format!("num_encoder_layers.{stack}"))?;
        let downsample_factor =
            crate::encoder::layer::runtime_usize(config, &format!("downsampling_factor.{stack}"))?;
        let num_heads =
            crate::encoder::layer::runtime_usize(config, &format!("num_heads.{stack}"))?;
        let query_dim =
            crate::encoder::layer::runtime_usize(config, &format!("query_head_dim.{stack}"))?;
        let pos_head_dim =
            crate::encoder::layer::runtime_usize(config, &format!("pos_head_dim.{stack}"))?;
        let pos_dim = crate::encoder::layer::runtime_usize(config, "pos_dim")?;
        let stack_input = if downsample_factor > 1 {
            pad_columns(encoder, &x, dim)?
        } else {
            x.clone()
        };
        let mut y = if downsample_factor > 1 {
            let bias = weights.get(&format!("encoder.encoders.{stack}.downsample.bias"))?;
            downsample_with_bias(encoder, &stack_input, bias)?
        } else {
            stack_input.clone()
        };
        let position_data = crate::encoder::layer::positions(y.rows(), pos_dim)?;
        let positions = GpuTensor::new(
            encoder.device(),
            position_data.shape().to_vec(),
            position_data.data(),
        )?;
        for layer in 0..layers {
            let prefix = if downsample_factor > 1 {
                format!("encoder.encoders.{stack}.encoder.layers.{layer}.")
            } else {
                format!("encoder.encoders.{stack}.layers.{layer}.")
            };
            y = zip_layer(
                encoder,
                &y,
                weights,
                &prefix,
                &positions,
                AttentionGeometry {
                    num_heads,
                    query_dim,
                    pos_head_dim,
                },
            )?;
        }
        x = if downsample_factor > 1 {
            let upsampled = repeat_frames(encoder, &y, downsample_factor)?;
            let upsampled = upsampled.view_rows(stack_input.rows(), stack_input.cols())?;
            let scale = weights.get(&format!(
                "encoder.encoders.{stack}.out_combiner.bypass_scale"
            ))?;
            residual_scale(encoder, &stack_input, &upsampled, scale)?
        } else {
            y
        };
        outputs.push(x.clone());
    }
    for earlier in outputs[..outputs.len().saturating_sub(1)].iter().rev() {
        if earlier.cols() > x.cols() {
            let extra = select_columns(encoder, earlier, x.cols(), earlier.cols() - x.cols())?;
            x = concat_columns(encoder, &x, &extra)?;
        }
    }
    let bias = weights.get("encoder.downsample_output.bias")?;
    downsample_with_bias(encoder, &x, bias)
}

pub struct GpuRuntime {
    device: Device,
    weights: GpuWeights,
}

impl GpuRuntime {
    pub fn open(weights: &TinyAsrWeights) -> Result<Option<Self>, TensorError> {
        let device = match Device::open(KERNELS) {
            Ok(device) => device,
            Err(GpuError::NoDevice) => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        let weights = GpuWeights::load(&device, weights)?;
        Ok(Some(Self { device, weights }))
    }

    pub fn transcribe(
        &self,
        config: &TinyAsrConfig,
        features: &TinyAsrFeatures,
        language: usize,
        tokens: &[String],
    ) -> Result<String, TensorError> {
        let image = GpuTensor::new(
            &self.device,
            vec![features.num_frames(), TINYASR_BINS, 1],
            features.data(),
        )?;
        let encoder = self.device.encode()?;
        let encoded = encode(&encoder, &self.weights, config, &image, language)?;
        encoder.finish()?;
        decoder::decode(
            &self.device,
            &self.weights,
            config,
            &encoded,
            language,
            tokens,
        )
    }
}

pub fn transcribe(
    weights: &TinyAsrWeights,
    config: &TinyAsrConfig,
    features: &TinyAsrFeatures,
    language: usize,
    tokens: &[String],
) -> Result<Option<String>, TensorError> {
    let Some(runtime) = GpuRuntime::open(weights)? else {
        return Ok(None);
    };
    runtime
        .transcribe(config, features, language, tokens)
        .map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::{linear as cpu_linear, Tensor};

    fn device() -> Option<Device> {
        match Device::open(KERNELS) {
            Ok(device) => Some(device),
            Err(GpuError::NoDevice) => None,
            Err(error) => panic!("Metal device setup failed: {error}"),
        }
    }

    fn assert_close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            let tolerance = 0.0005 * expected.abs().max(1.0);
            assert!(
                (actual - expected).abs() <= tolerance,
                "index {index}: GPU {actual}, CPU {expected}"
            );
        }
    }

    fn gpu_tensor(device: &Device, tensor: &Tensor) -> GpuTensor {
        GpuTensor::new(device, tensor.shape().to_vec(), tensor.data()).unwrap()
    }

    #[test]
    fn linear_residual_and_large_tanh_match_cpu() {
        let Some(device) = device() else { return };
        let input = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, -1.0, 0.5, 2.0]).unwrap();
        let weight = Tensor::new(vec![2, 3], vec![0.5, -1.0, 2.0, 1.5, 0.25, -0.75]).unwrap();
        let bias = Tensor::new(vec![2], vec![0.25, -0.5]).unwrap();
        let expected = cpu_linear(&input, &weight, Some(&bias)).unwrap();
        let encoder = device.encode().unwrap();
        let actual = linear(
            &encoder,
            &gpu_tensor(&device, &input),
            &gpu_tensor(&device, &weight),
            Some(&gpu_tensor(&device, &bias)),
        )
        .unwrap();
        encoder.finish().unwrap();
        assert_close(&actual.read().unwrap(), expected.data());

        let original = Tensor::new(vec![1, 4], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let current = Tensor::new(vec![1, 4], vec![2.0, 4.0, 6.0, 8.0]).unwrap();
        let scale = Tensor::new(vec![4], vec![0.5, 1.0, 1.5, 2.0]).unwrap();
        let expected: Vec<f32> = original
            .data()
            .iter()
            .zip(current.data())
            .zip(scale.data().iter().cycle())
            .map(|((original, current), scale)| original + (current - original) * scale)
            .collect();
        let large = Tensor::new(vec![1, 4], vec![44.465588, -44.465588, 0.0, 1.0]).unwrap();
        let expected_tanh: Vec<f32> = large.data().iter().map(|value| value.tanh()).collect();
        let encoder = device.encode().unwrap();
        let residual = residual_scale(
            &encoder,
            &gpu_tensor(&device, &original),
            &gpu_tensor(&device, &current),
            &gpu_tensor(&device, &scale),
        )
        .unwrap();
        let tanh = unary(&encoder, OP_TANH, &gpu_tensor(&device, &large), 0.0).unwrap();
        encoder.finish().unwrap();
        assert_close(&residual.read().unwrap(), &expected);
        assert_close(&tanh.read().unwrap(), &expected_tanh);
    }

    #[test]
    fn convolution_and_depthwise_match_cpu() {
        let Some(device) = device() else { return };
        let input = Tensor::new(
            vec![2, 3, 2],
            vec![
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
            ],
        )
        .unwrap();
        let weight = Tensor::new(
            vec![2, 2, 2, 2],
            vec![
                0.5, -1.0, 0.25, 2.0, 1.0, 0.5, -0.75, 1.25, -0.5, 1.5, 0.75, -1.25, 2.0, -0.25,
                0.5, 1.0,
            ],
        )
        .unwrap();
        let bias = Tensor::new(vec![2], vec![0.25, -0.5]).unwrap();
        let expected = reference_conv2d(&input, &weight, Some(&bias), false);
        let depthwise_weight =
            Tensor::new(vec![2, 1, 3], vec![0.5, -1.0, 0.25, 1.0, 0.5, -0.75]).unwrap();
        let depthwise_bias = Tensor::new(vec![2], vec![0.25, -0.5]).unwrap();
        let depthwise_input = Tensor::new(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let expected_depthwise = reference_depthwise(
            &depthwise_input,
            &depthwise_weight,
            Some(&depthwise_bias),
            false,
        );
        let encoder = device.encode().unwrap();
        let actual = conv2d(
            &encoder,
            &gpu_tensor(&device, &input),
            &gpu_tensor(&device, &weight),
            Some(&gpu_tensor(&device, &bias)),
            (1, 1),
            (0, 0),
            false,
        )
        .unwrap();
        let actual_depthwise = depthwise_conv1d(
            &encoder,
            &gpu_tensor(&device, &depthwise_input),
            &gpu_tensor(&device, &depthwise_weight),
            Some(&gpu_tensor(&device, &depthwise_bias)),
            false,
        )
        .unwrap();
        encoder.finish().unwrap();
        assert_close(&actual.read().unwrap(), expected.data());
        assert_close(&actual_depthwise.read().unwrap(), expected_depthwise.data());
    }

    #[test]
    fn softmax_and_bias_norm_match_cpu() {
        let Some(device) = device() else { return };
        let input = Tensor::new(vec![2, 4], vec![1.0, 2.0, 3.0, 4.0, -1.0, 0.0, 1.0, 2.0]).unwrap();
        let bias = Tensor::new(vec![4], vec![0.5, -1.0, 2.0, 0.25]).unwrap();
        let expected_softmax = reference_softmax(&input);
        let expected_norm = reference_bias_norm(&input, &bias, -0.3);
        let encoder = device.encode().unwrap();
        let softmax = softmax(&encoder, &gpu_tensor(&device, &input)).unwrap();
        let norm = bias_norm(
            &encoder,
            &gpu_tensor(&device, &input),
            &gpu_tensor(&device, &bias),
            -0.3,
        )
        .unwrap();
        encoder.finish().unwrap();
        assert_close(&softmax.read().unwrap(), &expected_softmax);
        assert_close(&norm.read().unwrap(), &expected_norm);
    }

    fn reference_conv2d(
        input: &Tensor,
        weight: &Tensor,
        bias: Option<&Tensor>,
        depthwise: bool,
    ) -> Tensor {
        let height = input.shape()[0];
        let width = input.shape()[1];
        let channels = input.shape()[2];
        let out_channels = weight.shape()[0];
        let kernel_height = weight.shape()[2];
        let kernel_width = weight.shape()[3];
        let out_height = height - kernel_height + 1;
        let out_width = width - kernel_width + 1;
        let mut output = vec![0.0; out_height * out_width * out_channels];
        for y in 0..out_height {
            for x in 0..out_width {
                for out_channel in 0..out_channels {
                    let mut value = bias.map(|tensor| tensor.data()[out_channel]).unwrap_or(0.0);
                    for kernel_y in 0..kernel_height {
                        for kernel_x in 0..kernel_width {
                            for input_channel in 0..if depthwise { 1 } else { channels } {
                                let source_channel = if depthwise {
                                    out_channel
                                } else {
                                    input_channel
                                };
                                let weight_channel = if depthwise { 0 } else { input_channel };
                                value += input.data()[((y + kernel_y) * width + x + kernel_x)
                                    * channels
                                    + source_channel]
                                    * weight.data()[((out_channel
                                        * if depthwise { 1 } else { channels }
                                        + weight_channel)
                                        * kernel_height
                                        + kernel_y)
                                        * kernel_width
                                        + kernel_x];
                            }
                        }
                    }
                    output[(y * out_width + x) * out_channels + out_channel] = value;
                }
            }
        }
        Tensor::new(vec![out_height, out_width, out_channels], output).unwrap()
    }

    fn reference_depthwise(
        input: &Tensor,
        weight: &Tensor,
        bias: Option<&Tensor>,
        causal: bool,
    ) -> Tensor {
        let frames = input.shape()[0];
        let channels = input.shape()[1];
        let kernel = weight.shape()[2];
        let padding = if causal { kernel - 1 } else { kernel / 2 };
        let mut output = vec![0.0; frames * channels];
        for frame in 0..frames {
            for channel in 0..channels {
                let mut value = bias.map(|tensor| tensor.data()[channel]).unwrap_or(0.0);
                for tap in 0..kernel {
                    let source = frame as isize + tap as isize - padding as isize;
                    if source >= 0 && source < frames as isize {
                        value += input.data()[source as usize * channels + channel]
                            * weight.data()[channel * kernel + tap];
                    }
                }
                output[frame * channels + channel] = value;
            }
        }
        Tensor::new(vec![frames, channels], output).unwrap()
    }

    fn reference_softmax(input: &Tensor) -> Vec<f32> {
        let rows = input.shape()[0];
        let columns = input.shape()[1];
        let mut output = vec![0.0; rows * columns];
        for row in 0..rows {
            let values = &input.data()[row * columns..(row + 1) * columns];
            let maximum = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0;
            for (column, value) in values.iter().enumerate() {
                let exponential = (value - maximum).exp();
                output[row * columns + column] = exponential;
                sum += exponential;
            }
            for value in &mut output[row * columns..(row + 1) * columns] {
                *value /= sum;
            }
        }
        output
    }

    fn reference_bias_norm(input: &Tensor, bias: &Tensor, log_scale: f32) -> Vec<f32> {
        let rows = input.shape()[0];
        let columns = input.shape()[1];
        let mut output = input.data().to_vec();
        for row in 0..rows {
            let mut variance = 0.0;
            for column in 0..columns {
                let difference = output[row * columns + column] - bias.data()[column];
                variance += difference * difference;
            }
            variance /= columns as f32;
            let multiplier = log_scale.exp() / variance.sqrt();
            for column in 0..columns {
                output[row * columns + column] *= multiplier;
            }
        }
        output
    }
}
