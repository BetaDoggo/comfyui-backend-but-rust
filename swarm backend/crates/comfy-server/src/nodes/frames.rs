//! Frame selection and rate conversion without constructing a list of indices.
use swarm_engine_api::{ImageBatch, PixelData};

use super::{input_err, NodeError};
use crate::env::FrameLimit;

type Result<T> = std::result::Result<T, NodeError>;

fn buffer<T>(frames: &ImageBatch, count: u32, limit: FrameLimit) -> Result<Vec<T>> {
    let shape = [count as usize, frames.height as usize, frames.width as usize, frames.channels as usize];
    let source_len = shape[1..].iter().copied().try_fold(frames.count as usize, usize::checked_mul);
    if source_len != Some(frames.data.len()) || shape[1..].contains(&0) {
        return Err(input_err("invalid source frame layout"));
    }
    let len = limit.elements::<T>(shape).map_err(input_err)?;
    let mut out = Vec::new();
    out.try_reserve_exact(len).map_err(|e| input_err(format!("cannot allocate frame batch: {e}")))?;
    Ok(out)
}

fn select(
    frames: &ImageBatch, count: u32, limit: FrameLimit,
    index: impl Fn(u32) -> u32, check: impl Fn() -> Result<()>,
) -> Result<ImageBatch> {
    fn copy<T: Copy>(
        source: &[T], frames: &ImageBatch, count: u32, limit: FrameLimit,
        index: impl Fn(u32) -> u32, check: impl Fn() -> Result<()>,
    ) -> Result<Vec<T>> {
        let mut data = buffer::<T>(frames, count, limit)?;
        let len = frames.frame_len();
        for i in 0..count {
            check()?;
            let offset = index(i) as usize * len;
            data.extend_from_slice(&source[offset..offset + len]);
        }
        Ok(data)
    }

    let (h, w, c) = (frames.height, frames.width, frames.channels);
    Ok(match &frames.data {
        PixelData::U8(p) => ImageBatch::from_u8(count, h, w, c, copy(p, frames, count, limit, index, check)?),
        PixelData::F32(p) => ImageBatch::from_f32(count, h, w, c, copy(p, frames, count, limit, index, check)?),
    })
}

pub(super) fn repeat(
    frames: &ImageBatch, repetitions: u32, reverse_alternate: bool, limit: FrameLimit, check: impl Fn() -> Result<()>,
) -> Result<ImageBatch> {
    if frames.count == 0 || repetitions == 1 {
        return Ok(frames.clone());
    }
    let count = frames.count.checked_mul(repetitions).ok_or_else(|| input_err("too many repeated frames"))?;
    select(frames, count, limit, |i| {
        let offset = i % frames.count;
        if reverse_alternate && (i / frames.count) % 2 == 1 { frames.count - 1 - offset } else { offset }
    }, check)
}

pub(super) fn resample(
    frames: &ImageBatch, fps_in: f64, fps_out: f64, method: &str, limit: FrameLimit, check: impl Fn() -> Result<()>,
) -> Result<ImageBatch> {
    if ![fps_in, fps_out].iter().all(|&f| f.is_finite() && f > 0.) {
        return Err(input_err("frame rates must be finite and positive"));
    }
    if !matches!(method, "linear" | "nearest") {
        return Err(swarm_engine_api::EngineError::Unsupported(format!("frame rate conversion method {method}")).into());
    }
    if frames.count == 0 || (fps_in - fps_out).abs() < 1e-6 {
        return Ok(frames.clone());
    }
    let requested = (frames.count as f64 / fps_in * fps_out).round().max(1.);
    if requested > u32::MAX as f64 {
        return Err(input_err("frame rate conversion produces too many frames"));
    }
    let count = requested as u32;
    let last = frames.count - 1;
    let position = |i: u32| (i as f64 * fps_in / fps_out).min(last as f64);
    if method == "nearest" {
        return select(frames, count, limit, |i| position(i).round() as u32, check);
    }
    let mut data = buffer::<f32>(frames, count, limit)?;
    let len = frames.frame_len();
    for i in 0..count {
        check()?;
        let pos = position(i);
        let a = pos.floor() as u32;
        let t = (pos - a as f64) as f32;
        let start = a as usize * len;
        if t == 0. || a == last {
            match &frames.data {
                PixelData::U8(p) => data.extend(p[start..start + len].iter().map(|&v| v as f32 / 255.)),
                PixelData::F32(p) => data.extend_from_slice(&p[start..start + len]),
            }
        } else {
            let blend = |x: f32, y: f32| x * (1. - t) + y * t;
            match &frames.data {
                PixelData::U8(p) => {
                    let (left, right) = p[start..].split_at(len);
                    data.extend(left.iter().zip(right).map(|(&x, &y)| blend(x as f32 / 255., y as f32 / 255.)));
                }
                PixelData::F32(p) => {
                    let (left, right) = p[start..].split_at(len);
                    data.extend(left.iter().zip(right).map(|(&x, &y)| blend(x, y)));
                }
            }
        }
    }
    Ok(ImageBatch::from_f32(count, frames.height, frames.width, frames.channels, data))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::sync::Arc;

    #[test]
    fn nearest_and_linear_follow_source_positions() {
        let limit = FrameLimit::new(1).unwrap();
        let bytes = ImageBatch::from_u8(3, 1, 1, 1, vec![0, 255, 0]);
        let floats = ImageBatch::from_f32(3, 1, 1, 1, vec![0., 1., 0.]);
        for b in [&bytes, &floats] {
            let nearest = resample(b, 12., 24., "nearest", limit, || Ok(())).unwrap();
            assert_eq!(std::mem::discriminant(&nearest.data), std::mem::discriminant(&b.data));
            assert_eq!(&*nearest.all_u8(), &[0, 255, 255, 0, 0, 0]);
            let linear = resample(b, 12., 24., "linear", limit, || Ok(())).unwrap();
            let PixelData::F32(data) = linear.data else { panic!() };
            assert_eq!(&**data, &[0., 0.5, 1., 0.5, 0., 0.]);
            let short = resample(b, 60., 1., "linear", limit, || Ok(())).unwrap();
            assert_eq!(short.count, 1);
        }
    }

    #[test]
    fn repeat_and_boomerang_preserve_storage_and_endpoints() {
        let limit = FrameLimit::new(1).unwrap();
        let empty = ImageBatch::from_u8(0, 1, 1, 1, vec![]);
        assert_eq!(repeat(&empty, 2, true, limit, || Ok(())).unwrap().count, 0);
        assert_eq!(resample(&empty, 24., 12., "linear", limit, || Ok(())).unwrap().count, 0);
        let b = ImageBatch::from_u8(3, 1, 1, 1, vec![10, 20, 30]);
        assert_eq!(&*repeat(&b, 2, false, limit, || Ok(())).unwrap().all_u8(), &[10, 20, 30, 10, 20, 30]);
        assert_eq!(&*repeat(&b, 2, true, limit, || Ok(())).unwrap().all_u8(), &[10, 20, 30, 30, 20, 10]);
        let same = repeat(&b, 1, false, limit, || Ok(())).unwrap();
        let (PixelData::U8(a), PixelData::U8(b)) = (&b.data, &same.data) else { panic!() };
        assert!(Arc::ptr_eq(a, b));
    }

    #[test]
    fn frame_limits_apply_before_allocating_or_copying() {
        assert!(FrameLimit::new(0).is_err());
        assert!(FrameLimit::new(usize::MAX).is_err());
        let limit = FrameLimit::new(1).unwrap();
        assert!(limit.elements::<u8>([usize::MAX, 2, 1, 1]).is_err());
        let b = ImageBatch::from_u8(2, 1, 1, 1, vec![0, 1]);
        assert_eq!(limit.elements::<f32>([1, 512, 512, 1]).unwrap(), 262144);
        assert!(limit.elements::<f32>([1, 513, 512, 1]).is_err());
        let malformed = ImageBatch { width: 2, ..b.clone() };
        assert!(repeat(&malformed, 2, false, limit, || panic!()).is_err());
        assert!(repeat(&b, u32::MAX, false, limit, || panic!()).is_err());
        assert!(repeat(&b, 524289, false, limit, || panic!()).is_err());
        for fps in [0., f64::NAN, f64::INFINITY, 99999., 1e15] {
            assert!(resample(&b, 0.01, fps, "linear", limit, || panic!()).is_err());
        }
        assert!(resample(&b, 24., 24., "other", limit, || panic!()).is_err());
    }

    #[test]
    fn conversion_checks_for_cancellation_between_frames() {
        let b = ImageBatch::from_u8(2, 1, 1, 1, vec![0, 255]);
        for method in ["nearest", "linear"] {
            let calls = Cell::new(0);
            let err = resample(&b, 1., 60., method, FrameLimit::new(1).unwrap(), || {
                calls.set(calls.get() + 1);
                if calls.get() == 3 { return Err(swarm_engine_api::EngineError::Interrupted.into()); }
                Ok(())
            }).unwrap_err();
            assert!(err.is_interrupt());
            assert_eq!(calls.get(), 3);
        }
    }
}
