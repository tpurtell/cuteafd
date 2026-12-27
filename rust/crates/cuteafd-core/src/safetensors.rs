//! Safetensors framing for diagnostic dumps. Callers own the payload and validate its shapes.
use serde_json::{json, Map, Value};

pub struct Header {
    entries: Map<String, Value>,
    offset: usize,
}

impl Header {
    /// Safetensors metadata is a string-to-string map, even for numeric fields.
    pub fn new<'a>(metadata: impl IntoIterator<Item = (&'a str, String)>) -> Self {
        let metadata = metadata.into_iter().map(|(key, value)| (key.into(), Value::String(value))).collect();
        let mut entries = Map::new();
        entries.insert("__metadata__".into(), Value::Object(metadata));
        Self { entries, offset: 0 }
    }

    /// Register each tensor once, in payload order.
    pub fn add(&mut self, name: String, dtype: &str, shape: &[usize], bytes: usize) {
        let start = self.offset;
        self.offset += bytes;
        self.entries.insert(name, json!({
            "dtype": dtype, "shape": shape, "data_offsets": [start, self.offset]
        }));
    }

    /// Little-endian length followed by the space-padded JSON. Payload offsets start after this prefix.
    pub fn prefix(self) -> serde_json::Result<Vec<u8>> {
        let mut out = vec![0; 8];
        serde_json::to_writer(&mut out, &self.entries)?;
        out.resize(out.len().next_multiple_of(8), b' ');
        let len = (out.len() - 8) as u64;
        out[..8].copy_from_slice(&len.to_le_bytes());
        Ok(out)
    }
}
