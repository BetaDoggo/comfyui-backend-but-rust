//! MAGI-2's trellis-coded experts as int8 rows: every value within half a step of the code's own, and each expert's columns
//! in their place.
use diffusion::cuda::{self, DevBuf, Stream};
use diffusion::ffi::*;

fn bytes(seed: &mut u32, n: usize) -> Vec<u8> {
    (0..n).map(|_| {
        *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (*seed >> 24) as u8
    }).collect()
}

fn e4m3(v: u8) -> f32 {
    let (e, m) = ((v >> 3 & 15) as i32, (v & 7) as f32);
    if e == 0 { m / 8.0 * 2f32.powi(-6) } else { (1.0 + m / 8.0) * 2f32.powi(e - 7) }
}

/// The 10-bit windows of a row's bit stream, two values to each.
fn edges(row: &[u8], triplets: bool) -> Vec<usize> {
    let (bits, step): (Vec<usize>, usize) = if triplets {
        (row.iter().flat_map(|b| (0..8).rev().map(move |i| (b >> i & 1) as usize)).collect(), 3)
    } else {
        (row.iter().flat_map(|b| [b & 15, b >> 4]).flat_map(|n| (0..4).rev().map(move |i| (n >> i & 1) as usize)).collect(), 4)
    };
    (1..=bits.len() / step).map(|s| (0..10).fold(0, |v, i| v << 1 | (s * step + i).checked_sub(10).map_or(0, |at| bits[at]))).collect()
}

#[test]
fn trellis_codes_decode_to_their_int8_grid() -> anyhow::Result<()> {
    cuda::init(0)?;
    let st = Stream::new()?;
    let upload = |bytes: &[u8]| -> anyhow::Result<DevBuf> {
        let buf = DevBuf::alloc(bytes.len())?;
        buf.upload(0, bytes, &st)?;
        Ok(buf)
    };
    let f32s = |v: &[f32]| v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
    let mut seed = 7u32;
    let book: Vec<f32> = (0..2048).map(|i| (i as f32 * 0.37).sin() * 3.3).collect();
    let peak = book.iter().fold(0f32, |m, v| m.max(v.abs()));
    for (triplets, n, k, joined) in [(false, 70usize, 512usize, 1usize), (true, 70, 512, 1), (false, 33, 2048, 8), (true, 33, 2048, 8)] {
        let (rows, each) = (n * joined, if triplets { k / 16 * 3 } else { k / 4 });
        let q = bytes(&mut seed, rows * each);
        let rel: Vec<u8> = bytes(&mut seed, rows * k / 64).iter().map(|b| 0x30 + b % 0x18).collect();
        let scale: Vec<f32> = (0..rows).map(|r| 0.01 + (r % 17) as f32 * 0.001).collect();
        let (out, ws) = (DevBuf::alloc(rows * k)?, DevBuf::alloc(n * 4)?);
        let (dq, drel, dscale, dbook) = (upload(&q)?, upload(&rel)?, upload(&f32s(&scale))?, upload(&f32s(&book))?);
        let rc = unsafe {
            gpu_magi2_trellis_decode(dq.ptr(), drel.ptr(), dscale.ptr(), dbook.ptr(), peak, triplets as i32, out.ptr(), ws.ptr(), n as i64, k as i32,
                joined as i32, st.raw())
        };
        assert_eq!(rc, 0);
        let (mut got, mut grid) = (vec![0u8; rows * k], vec![0u8; n * 4]);
        out.download(0, &mut got, &st)?;
        ws.download(0, &mut grid, &st)?;
        st.sync()?;
        for r in 0..rows {
            let (e, row) = (r / n, r % n);
            let step = f32::from_le_bytes(grid[row * 4..][..4].try_into()?);
            for (s, edge) in edges(&q[r * each..][..each], triplets).into_iter().enumerate() {
                for j in 0..2 {
                    let c = s * 2 + j;
                    let want = book[edge * 2 + j] * e4m3(rel[r * (k / 64) + c / 64]) * scale[r];
                    let v = got[row * joined * k + e * k + c] as i8 as f32 * step;
                    assert!((v - want).abs() <= step * 0.501, "expert {e} row {row} column {c}: {v}, not {want}, in steps of {step}");
                }
            }
        }
    }
    Ok(())
}
