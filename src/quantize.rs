//! bf16 weights quantized to NVFP4 with ConvRot's rotation as a model loads. [`crate::formats`] quantizes to int8.

use crate::cuda::{DevBuf, Stream};
use crate::ffi::{k, s, DT_F32, PRO_PLAIN};
use crate::st::{Dt, SafeTensors};
use anyhow::{bail, Result};

pub use crate::formats::to_int8;

/// Quantize the weights of these modules of a bf16 file to NVFP4 in RAM, for `gpu_fp4_gemm`: rotated in groups of 256 as
/// ConvRot rotates them, then e2m1 with an e4m3 scale per 16 of each row, relative to the row's abs-max / (6 * 448).
/// Each module gets `weight` (U8 [rows, cols / 2], two values a byte, the first in the low nibble), `weight_scale` (F32
/// [rows]) and `weight_block_scale` (U8 [cols / 128, rows, 8]). Rows must be a multiple of 128. The file is only read.
pub fn to_fp4(st: &mut SafeTensors, label: &str, names: &[String], s0: &Stream) -> Result<()> {
    let t0 = std::time::Instant::now();
    let shapes = names.iter().map(|n| {
        let i = st.info(&format!("{n}.weight"))?;
        match i.shape[..] {
            [rows, cols] if i.dtype == Dt::BF16 && cols % 256 == 0 && rows % 128 == 0 => Ok((rows, cols)),
            _ => bail!("{n}.weight: {:?} {:?}, not a bf16 matrix NVFP4 can take", i.dtype, i.shape),
        }
    }).collect::<Result<Vec<_>>>()?;
    let mut tensors = Vec::new();
    for (stem, &(rows, cols)) in names.iter().zip(&shapes) {
        tensors.push((format!("{stem}.weight"), Dt::U8, vec![rows, cols / 2]));
        tensors.push((format!("{stem}.weight_scale"), Dt::F32, vec![rows]));
        tensors.push((format!("{stem}.weight_block_scale"), Dt::U8, vec![cols / 128, rows, 8]));
    }
    let largest = shapes.iter().map(|(r, c)| r * c).max().unwrap_or(0);
    let max_rows = shapes.iter().map(|s| s.0).max().unwrap_or(0);
    let w = DevBuf::alloc(largest * 2)?;
    let wf = DevBuf::alloc(largest * 4)?;
    let q = DevBuf::alloc(largest / 2)?;
    let sf = DevBuf::alloc(largest / 16)?;
    let sc = DevBuf::alloc(max_rows * 4)?;
    // each weight comes before its scales
    let (mut scales, mut blocks) = (Vec::new(), Vec::new());
    st.add_memory(tensors, |st, name, dst| {
        if name.ends_with("_block_scale") {
            dst.copy_from_slice(&blocks);
            return Ok(());
        }
        if name.ends_with("_scale") {
            dst.copy_from_slice(&scales);
            return Ok(());
        }
        // still the file's bf16 weight: the new tensors replace it once all are filled
        let (src, i) = (st.bytes(name)?, st.info(name)?);
        let (n, kk) = (i.shape[0], i.shape[1]);
        w.upload(0, src, s0)?;
        k!(gpu_bf16_to_f32(w.ptr(), wf.ptr(), (n * kk) as i64, s(s0)))?;
        let null = std::ptr::null();
        k!(gpu_quant_rows_fp4(DT_F32, PRO_PLAIN, wf.ptr(), kk as i64, null, 0.0, null, null, q.ptr(), sf.ptr(), sc.ptr(), n as i32,
            kk as i32, n as i32, 1, s(s0)))?;
        q.download(0, dst, s0)?;
        scales.resize(n * 4, 0);
        sc.download(0, &mut scales, s0)?;
        blocks.resize(n * kk / 16, 0);
        sf.download(0, &mut blocks, s0)?;
        st.evict(name);
        Ok(())
    })?;
    eprintln!("[{label}] {} block weights quantized to NVFP4 in {:.1}s", names.len(), t0.elapsed().as_secs_f64());
    Ok(())
}
