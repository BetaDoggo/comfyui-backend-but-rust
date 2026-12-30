//! Debug dumps can include a complete decoded video. Write the existing tensor
//! buffers in header order without building a second copy of the file.
use anyhow::{Context, Result};
use std::collections::BTreeMap;
use std::io::{BufWriter, Write};
use std::path::Path;

pub(crate) fn write_safetensors(path: &Path, tensors: &BTreeMap<String, (String, Vec<usize>, Vec<u8>)>) -> Result<()> {
    let mut header = serde_json::Map::new();
    let mut offset = 0usize;
    for (k, (dt, shape, data)) in tensors {
        let end = offset.checked_add(data.len()).context("dump offsets overflow")?;
        header.insert(k.clone(), serde_json::json!({"dtype": dt, "shape": shape, "data_offsets": [offset, end]}));
        offset = end;
    }
    let mut h = serde_json::to_vec(&serde_json::Value::Object(header))?;
    while h.len() % 8 != 0 {
        h.push(b' ');
    }
    let file = std::fs::File::create(path).with_context(|| format!("creating {}", path.display()))?;
    let mut out = BufWriter::new(file);
    out.write_all(&(h.len() as u64).to_le_bytes())?;
    out.write_all(&h)?;
    for (_, _, data) in tensors.values() {
        out.write_all(data)?;
    }
    out.flush().with_context(|| format!("writing {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn debug_dump_round_trips_across_buffer_boundaries() -> Result<()> {
        let path = std::env::temp_dir().join(format!("cli_debug_dump_{}.bin", std::process::id()));
        let data = vec![73; 65537];
        let tensors = BTreeMap::from([
            ("z".into(), ("F32".into(), vec![1], 0.5f32.to_le_bytes().to_vec())),
            ("a".into(), ("U8".into(), vec![data.len()], data.clone())),
            ("empty".into(), ("I32".into(), vec![0], Vec::new())),
        ]);
        write_safetensors(&path, &tensors)?;
        let file = diffusion::st::SafeTensors::open(&path)?;
        assert_eq!(file.bytes("a")?, data);
        assert_eq!(file.bytes("z")?, 0.5f32.to_le_bytes());
        assert!(file.bytes("empty")?.is_empty());
        drop(file);
        std::fs::remove_file(path)?;
        Ok(())
    }
}
