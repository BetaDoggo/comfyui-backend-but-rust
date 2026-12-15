//! Compare Anima's fixed-width quantizers and batched cross-attention with the original calls.
use diffusion::cuda::{self, DevBuf, Stream};
use diffusion::ffi::*;
use half::bf16;

fn input(n: usize, st: &Stream) -> DevBuf {
    let mut seed = 17u32;
    let bytes: Vec<_> = (0..n).flat_map(|_| {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        bf16::from_f32((seed as i32 as f32) / 2147483648.0).to_le_bytes()
    }).collect();
    let buf = DevBuf::alloc(bytes.len()).unwrap();
    buf.upload(0, &bytes, st).unwrap();
    buf
}

fn read(buf: &DevBuf, st: &Stream) -> Vec<u8> {
    let mut bytes = vec![0; buf.size()];
    buf.download(0, &mut bytes, st).unwrap();
    st.sync().unwrap();
    bytes
}

#[test]
fn quantization_matches_generic_codes_and_scales() {
    cuda::init(0).unwrap();
    let st = Stream::new().unwrap();
    let rows = 129;
    for (pro, width) in [(PRO_PLAIN, 2048), (PRO_LAYERNORM, 2048), (PRO_GELU, 8192)] {
        let x = input(rows * width, &st);
        let modulation = input(width * 2, &st);
        let (scale, shift) = if pro == PRO_LAYERNORM {
            (modulation.ptr() as P, modulation.at(width * 2) as P)
        } else {
            (null(), null())
        };
        let run = |specialized: bool| {
            let q = DevBuf::alloc(rows * width).unwrap();
            let xs = DevBuf::alloc(rows * 4).unwrap();
            let rc = unsafe {
                if specialized {
                    gpu_anima_quant(pro, x.ptr(), scale, shift, 1e-6, q.ptr(), xs.ptr(), rows as i32, width as i32, st.raw())
                } else {
                    gpu_quant_rows(DT_BF16, pro, x.ptr(), width as i64, null(), 0, 0, null(), 1e-6, scale, shift,
                        q.ptr(), xs.ptr(), rows as i32, width as i32, 1, st.raw())
                }
            };
            assert_eq!(rc, 0);
            (read(&q, &st), read(&xs, &st))
        };
        assert!(run(false) == run(true), "prologue {pro}");
    }
}

#[test]
fn aligned_queries_share_prompt_keys_and_values() {
    cuda::init(0).unwrap();
    let st = Stream::new().unwrap();
    let (batch, rows, width) = (3, 384, 2048);
    let q = input(batch * rows * width, &st);
    let kv = input(512 * width * 2, &st);
    let norm = DevBuf::alloc(128 * 4).unwrap();
    norm.upload(0, &1f32.to_le_bytes().repeat(128), &st).unwrap();
    let ws = DevBuf::alloc(unsafe { gpu_int8_attn_workspace(batch as i32, 16, 16, rows as i32, 512) } as usize).unwrap();
    let run = |calls| {
        let out = DevBuf::alloc(q.size()).unwrap();
        let len = batch * rows / calls;
        let stride = (len * width) as i64;
        for i in 0..calls {
            let offset = i * len * width * 2;
            let rc = unsafe {
                gpu_int8_attn_norm_rope(q.at(offset), kv.ptr(), kv.at(width * 2), out.at(offset), ws.ptr(), 1, len as i32, 512,
                    16, 16, stride, 2048, 128, 0, 4096, 128, 0, 4096, 128, stride, 2048, 128, 1.0 / 128f32.sqrt(),
                    norm.ptr(), null(), 1e-6, null(), 0, st.raw())
            };
            assert_eq!(rc, 0);
        }
        read(&out, &st)
    };
    assert!(run(batch) == run(1));
}
