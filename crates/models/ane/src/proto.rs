//! A minimal protocol-buffer writer and reader.
//!
//! Core ML's MLProgram is a protobuf. This crate writes the subset of the
//! MIL schema that a gated feed-forward block needs, so it carries its own
//! wire-format code rather than a protobuf code generator and the runtime
//! that generator would pull in.
//!
//! The reader exists so that a written package can be inspected without
//! Core ML. The coordinator uses it to confirm that the package on disk says
//! what the harness meant to write.

use std::fmt;

/// The wire types this crate writes and reads.
pub mod wire {
    /// A variable-length integer.
    pub const VARINT: u8 = 0;
    /// A fixed 64-bit value.
    pub const FIXED64: u8 = 1;
    /// A length-delimited value: a string, a byte string, or a nested message.
    pub const LENGTH: u8 = 2;
    /// A fixed 32-bit value.
    pub const FIXED32: u8 = 5;
}

/// A protobuf writer.
///
/// The writer appends to a byte vector. A nested message is built into its
/// own writer first, because its length has to be written before its body.
#[derive(Debug, Default, Clone)]
pub struct Writer {
    bytes: Vec<u8>,
}

impl Writer {
    /// An empty writer.
    pub fn new() -> Self {
        Self { bytes: Vec::new() }
    }

    /// The bytes written so far.
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// The bytes written so far, consumed.
    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }

    /// The number of bytes written so far.
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    /// Whether nothing has been written.
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    fn key(&mut self, field: u32, wire: u8) {
        self.varint((u64::from(field) << 3) | u64::from(wire));
    }

    /// Write a variable-length integer.
    pub fn varint(&mut self, mut value: u64) {
        loop {
            let byte = (value & 0x7f) as u8;
            value >>= 7;
            if value == 0 {
                self.bytes.push(byte);
                return;
            }
            self.bytes.push(byte | 0x80);
        }
    }

    /// Write an unsigned 64-bit field.
    pub fn uint64(&mut self, field: u32, value: u64) {
        self.key(field, wire::VARINT);
        self.varint(value);
    }

    /// Write an unsigned 32-bit field.
    pub fn uint32(&mut self, field: u32, value: u32) {
        self.uint64(field, u64::from(value));
    }

    /// Write a signed 64-bit field. A negative value is written as its
    /// ten-byte two's-complement form, which is what the wire format asks
    /// for.
    pub fn int64(&mut self, field: u32, value: i64) {
        self.key(field, wire::VARINT);
        self.varint(value as u64);
    }

    /// Write a signed 32-bit field.
    pub fn int32(&mut self, field: u32, value: i32) {
        self.int64(field, i64::from(value));
    }

    /// Write a boolean field.
    pub fn bool(&mut self, field: u32, value: bool) {
        self.key(field, wire::VARINT);
        self.varint(u64::from(value));
    }

    /// Write a length-delimited field.
    pub fn bytes(&mut self, field: u32, value: &[u8]) {
        self.key(field, wire::LENGTH);
        self.varint(value.len() as u64);
        self.bytes.extend_from_slice(value);
    }

    /// Write a string field.
    pub fn string(&mut self, field: u32, value: &str) {
        self.bytes(field, value.as_bytes());
    }

    /// Write a nested message.
    ///
    /// The nested message is built first so that its length is known before
    /// the key is written.
    pub fn message(&mut self, field: u32, build: impl FnOnce(&mut Writer)) {
        let mut inner = Writer::new();
        build(&mut inner);
        self.bytes(field, inner.as_bytes());
    }

    /// Write one entry of a map field.
    ///
    /// A protobuf map is a repeated message whose first field is the key and
    /// whose second field is the value.
    pub fn map_entry(&mut self, field: u32, key: &str, value: impl FnOnce(&mut Writer)) {
        self.message(field, |entry| {
            entry.string(1, key);
            entry.message(2, value);
        });
    }

    /// Write one entry of a map whose values are strings.
    ///
    /// A string-valued map writes its value as a string. Writing it as a
    /// message would nest the value one level too deep, and a reader would
    /// read the nesting rather than the value.
    pub fn map_string_entry(&mut self, field: u32, key: &str, value: &str) {
        self.message(field, |entry| {
            entry.string(1, key);
            entry.string(2, value);
        });
    }

    /// Write a repeated float field.
    ///
    /// The wire format allows a repeated numeric field to be packed into one
    /// length-delimited run, and Core ML's own writer packs it.
    pub fn repeated_f32(&mut self, field: u32, values: &[f32]) {
        if values.is_empty() {
            return;
        }
        let mut packed = Writer::new();
        for value in values {
            packed.bytes.extend_from_slice(&value.to_le_bytes());
        }
        self.bytes(field, packed.as_bytes());
    }

    /// Write a repeated 32-bit integer field.
    ///
    /// The field is packed into one length-delimited run, the way Core ML's
    /// own writer packs it. A negative value is written as its ten-byte
    /// two's-complement form, because a packed integer is sign-extended to
    /// sixty-four bits.
    pub fn repeated_i32(&mut self, field: u32, values: &[i32]) {
        if values.is_empty() {
            return;
        }
        let mut packed = Writer::new();
        for value in values {
            packed.varint(*value as i64 as u64);
        }
        self.bytes(field, packed.as_bytes());
    }
}

/// A protobuf value read back from a message.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    /// A variable-length integer.
    Varint(u64),
    /// A length-delimited value.
    Bytes(Vec<u8>),
    /// A fixed 64-bit value.
    Fixed64(u64),
    /// A fixed 32-bit value.
    Fixed32(u32),
}

impl Value {
    /// The integer this value carries, if it carries one.
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Varint(value) => Some(*value),
            Self::Fixed64(value) => Some(*value),
            Self::Fixed32(value) => Some(u64::from(*value)),
            Self::Bytes(_) => None,
        }
    }

    /// The bytes this value carries, if it carries any.
    pub fn as_bytes(&self) -> Option<&[u8]> {
        match self {
            Self::Bytes(value) => Some(value),
            _ => None,
        }
    }

    /// This value read as a string.
    pub fn as_str(&self) -> Option<&str> {
        std::str::from_utf8(self.as_bytes()?).ok()
    }
}

/// One field read back from a message.
#[derive(Debug, Clone, PartialEq)]
pub struct Field {
    /// The field number.
    pub number: u32,
    /// The wire type the field was written with.
    pub wire: u8,
    /// The value the field carries.
    pub value: Value,
}

/// A malformed message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DecodeError {
    /// The message ended inside a value.
    Truncated,
    /// The message carried a wire type this reader does not know.
    UnknownWireType(u8),
    /// A length-delimited value claimed more bytes than the message holds.
    LengthOverrun {
        /// The length the value claimed.
        claimed: u64,
        /// The bytes that were left.
        available: usize,
    },
    /// A nested message was malformed.
    Nested(&'static str, Box<DecodeError>),
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated => write!(f, "the message ended inside a value"),
            Self::UnknownWireType(wire) => write!(f, "unknown wire type {wire}"),
            Self::LengthOverrun { claimed, available } => {
                write!(
                    f,
                    "a value claimed {claimed} bytes but only {available} were left"
                )
            }
            Self::Nested(what, cause) => write!(f, "{what}: {cause}"),
        }
    }
}

impl std::error::Error for DecodeError {}

/// A protobuf reader.
#[derive(Debug, Clone)]
pub struct Reader<'a> {
    bytes: &'a [u8],
}

impl<'a> Reader<'a> {
    /// A reader over a message body.
    pub fn new(bytes: &'a [u8]) -> Self {
        Self { bytes }
    }

    /// Read every field in the message, in the order it was written.
    pub fn fields(&self) -> Result<Vec<Field>, DecodeError> {
        let mut fields = Vec::new();
        let mut cursor = 0usize;
        while cursor < self.bytes.len() {
            let key = self.varint_at(&mut cursor)?;
            let number = u32::try_from(key >> 3).map_err(|_| DecodeError::Truncated)?;
            let wire = (key & 0x7) as u8;
            let value = match wire {
                wire::VARINT => Value::Varint(self.varint_at(&mut cursor)?),
                wire::LENGTH => {
                    let length = self.varint_at(&mut cursor)? as usize;
                    let end = cursor
                        .checked_add(length)
                        .ok_or(DecodeError::LengthOverrun {
                            claimed: length as u64,
                            available: self.bytes.len() - cursor,
                        })?;
                    if end > self.bytes.len() {
                        return Err(DecodeError::LengthOverrun {
                            claimed: length as u64,
                            available: self.bytes.len() - cursor,
                        });
                    }
                    let slice = &self.bytes[cursor..end];
                    cursor = end;
                    Value::Bytes(slice.to_vec())
                }
                wire::FIXED64 => {
                    let end = cursor + 8;
                    if end > self.bytes.len() {
                        return Err(DecodeError::Truncated);
                    }
                    let mut buffer = [0u8; 8];
                    buffer.copy_from_slice(&self.bytes[cursor..end]);
                    cursor = end;
                    Value::Fixed64(u64::from_le_bytes(buffer))
                }
                wire::FIXED32 => {
                    let end = cursor + 4;
                    if end > self.bytes.len() {
                        return Err(DecodeError::Truncated);
                    }
                    let mut buffer = [0u8; 4];
                    buffer.copy_from_slice(&self.bytes[cursor..end]);
                    cursor = end;
                    Value::Fixed32(u32::from_le_bytes(buffer))
                }
                other => return Err(DecodeError::UnknownWireType(other)),
            };
            fields.push(Field {
                number,
                wire,
                value,
            });
        }
        Ok(fields)
    }

    fn varint_at(&self, cursor: &mut usize) -> Result<u64, DecodeError> {
        let mut value = 0u64;
        let mut shift = 0u32;
        loop {
            let byte = *self.bytes.get(*cursor).ok_or(DecodeError::Truncated)?;
            *cursor += 1;
            value |= u64::from(byte & 0x7f) << shift;
            if byte & 0x80 == 0 {
                return Ok(value);
            }
            shift += 7;
            if shift >= 64 {
                return Err(DecodeError::Truncated);
            }
        }
    }
}

/// Read every field in a message body.
pub fn fields(bytes: &[u8]) -> Result<Vec<Field>, DecodeError> {
    Reader::new(bytes).fields()
}

/// The values a repeated field carries, in order.
pub fn repeated(fields: &[Field], number: u32) -> Vec<&Value> {
    fields
        .iter()
        .filter(|field| field.number == number)
        .map(|field| &field.value)
        .collect()
}

/// The values a packed run of 32-bit integers carries.
///
/// A packed run holds its values back to back, with no field header between
/// them, so the run is read as a sequence of integers.
pub fn packed_i32(bytes: &[u8]) -> Result<Vec<i32>, DecodeError> {
    let reader = Reader::new(bytes);
    let mut cursor = 0usize;
    let mut values = Vec::new();
    while cursor < bytes.len() {
        let value = reader.varint_at(&mut cursor)?;
        values.push(value as u32 as i32);
    }
    Ok(values)
}

/// The first value a field carries.
pub fn first(fields: &[Field], number: u32) -> Option<&Value> {
    fields
        .iter()
        .find(|field| field.number == number)
        .map(|field| &field.value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_varint_round_trips() {
        for value in [0u64, 1, 127, 128, 300, u64::from(u32::MAX), u64::MAX] {
            let mut writer = Writer::new();
            writer.uint64(1, value);
            let bytes = writer.into_bytes();
            let read = fields(&bytes).expect("a single varint reads back");
            assert_eq!(read.len(), 1);
            assert_eq!(read[0].value.as_u64(), Some(value));
        }
    }

    #[test]
    fn a_negative_int64_round_trips() {
        let mut writer = Writer::new();
        writer.int64(1, -7);
        let bytes = writer.into_bytes();
        let read = fields(&bytes).expect("a negative int64 reads back");
        assert_eq!(read[0].value.as_u64(), Some((-7i64) as u64));
    }

    #[test]
    fn a_nested_message_carries_its_length() {
        let mut writer = Writer::new();
        writer.message(3, |inner| {
            inner.string(1, "hello");
            inner.uint32(2, 9);
        });
        let bytes = writer.into_bytes();
        let read = fields(&bytes).expect("the outer message reads back");
        assert_eq!(read.len(), 1);
        assert_eq!(read[0].number, 3);
        let inner = read[0]
            .value
            .as_bytes()
            .expect("a nested message is length-delimited");
        let inner = fields(inner).expect("the nested message reads back");
        assert_eq!(first(&inner, 1).and_then(Value::as_str), Some("hello"));
        assert_eq!(first(&inner, 2).and_then(Value::as_u64), Some(9));
    }

    #[test]
    fn a_truncated_message_is_refused() {
        let bytes = [0x0a, 0x05, b'a'];
        assert_eq!(
            fields(&bytes),
            Err(DecodeError::LengthOverrun {
                claimed: 5,
                available: 1,
            })
        );
    }

    #[test]
    fn a_truncated_varint_is_refused() {
        assert_eq!(fields(&[0x08]), Err(DecodeError::Truncated));
    }

    #[test]
    fn a_map_entry_reads_back_its_key_and_value() {
        let mut writer = Writer::new();
        writer.map_entry(2, "gate", |value| {
            value.uint32(1, 5120);
        });
        let bytes = writer.into_bytes();
        let read = fields(&bytes).expect("the map reads back");
        let entry = fields(read[0].value.as_bytes().expect("a map entry is a message"))
            .expect("the map entry reads back");
        assert_eq!(first(&entry, 1).and_then(Value::as_str), Some("gate"));
    }

    #[test]
    fn a_string_valued_map_entry_reads_back_its_value() {
        let mut writer = Writer::new();
        writer.map_string_entry(100, "genie.d_ffn", "17408");
        let bytes = writer.into_bytes();
        let read = fields(&bytes).expect("the map reads back");
        let entry = fields(read[0].value.as_bytes().expect("a map entry is a message"))
            .expect("the map entry reads back");
        assert_eq!(
            first(&entry, 1).and_then(Value::as_str),
            Some("genie.d_ffn")
        );
        assert_eq!(first(&entry, 2).and_then(Value::as_str), Some("17408"));
    }

    #[test]
    fn a_packed_run_of_integers_carries_every_value() {
        let mut writer = Writer::new();
        writer.repeated_i32(1, &[1, 1, 0, 2]);
        let bytes = writer.into_bytes();
        let read = fields(&bytes).expect("the packed run reads back");
        assert_eq!(read.len(), 1);
        let run = read[0].value.as_bytes().expect("a packed run is a message");
        // The run is packed, so it holds the values back to back rather than
        // one field per value.
        assert_eq!(run, [1, 1, 0, 2]);
    }

    #[test]
    fn a_packed_run_of_integers_is_empty_when_there_are_no_values() {
        let mut writer = Writer::new();
        writer.repeated_i32(1, &[]);
        assert!(writer.into_bytes().is_empty());
    }
}
