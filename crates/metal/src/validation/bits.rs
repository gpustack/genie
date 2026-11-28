//! Float vectors that survive a JSON round trip exactly.
//!
//! JSON has no way to write a NaN or a negative zero, and a JSON codec that
//! follows the usual rules writes a NaN as `null`. A reference and a gate
//! answer both carry values that can be NaN — the boundary cases exist
//! precisely to produce them — so the values travel as their bit patterns
//! and are read back as the same bits.
//!
//! This is not a workaround for a codec's limits. A record that cannot hold
//! a NaN cannot describe a kernel that produces one, and a record that
//! cannot hold a negative zero cannot tell the two apart.

use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// Serialize a float vector as its bit patterns.
pub fn serialize<S>(values: &[f32], serializer: S) -> Result<S::Ok, S::Error>
where
    S: Serializer,
{
    let bits: Vec<u32> = values.iter().map(|value| value.to_bits()).collect();
    bits.serialize(serializer)
}

/// Read a float vector back from its bit patterns.
pub fn deserialize<'de, D>(deserializer: D) -> Result<Vec<f32>, D::Error>
where
    D: Deserializer<'de>,
{
    let bits = Vec::<u32>::deserialize(deserializer)?;
    Ok(bits.into_iter().map(f32::from_bits).collect())
}

/// The same, for a float vector that may be absent.
pub mod optional {
    use super::{Deserialize, Deserializer, Serializer};

    /// Serialize an optional float vector as its bit patterns.
    pub fn serialize<S>(values: &Option<Vec<f32>>, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        match values {
            Some(values) => {
                let bits: Vec<u32> = values.iter().map(|value| value.to_bits()).collect();
                serializer.serialize_some(&bits)
            }
            None => serializer.serialize_none(),
        }
    }

    /// Read an optional float vector back from its bit patterns.
    pub fn deserialize<'de, D>(deserializer: D) -> Result<Option<Vec<f32>>, D::Error>
    where
        D: Deserializer<'de>,
    {
        let bits = Option::<Vec<u32>>::deserialize(deserializer)?;
        Ok(bits.map(|bits| bits.into_iter().map(f32::from_bits).collect()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    struct Holder {
        #[serde(with = "crate::validation::bits")]
        values: Vec<f32>,
        #[serde(with = "crate::validation::bits::optional", default)]
        absent: Option<Vec<f32>>,
    }

    #[test]
    fn a_nan_survives_the_round_trip() {
        let holder = Holder {
            values: vec![f32::NAN, -0.0, f32::INFINITY],
            absent: None,
        };
        let json = serde_json::to_string(&holder).expect("the holder encodes");
        let read: Holder = serde_json::from_str(&json).expect("the holder parses");
        assert_eq!(
            read.values[0].to_bits(),
            holder.values[0].to_bits(),
            "the NaN kept its payload"
        );
        assert_eq!(read.values[1].to_bits(), (-0.0_f32).to_bits());
        assert_eq!(read.values[2].to_bits(), f32::INFINITY.to_bits());
        assert!(read.absent.is_none());
    }
}
