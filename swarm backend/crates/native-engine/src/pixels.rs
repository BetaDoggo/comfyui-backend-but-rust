//! Image batches as the pixels the pipelines take.

use diffusion::vision::PromptImage;
use swarm_engine_api::*;

/// The first frame of a batch as RGB, its alpha dropped as `image[..., :3]` does.
pub(crate) fn first_rgb(b: &ImageBatch) -> PromptImage {
    let channels = b.channels as usize;
    let rgb = b.frame_f32(0).chunks_exact(channels).flat_map(|px| [0, 1, 2].map(|c| px[c.min(channels - 1)])).collect();
    PromptImage { width: b.width as usize, height: b.height as usize, rgb }
}

/// Every frame of a batch as RGB, its alpha dropped as `frames[..., :3]` does.
pub(crate) fn rgb_frames(b: &ImageBatch) -> impl Iterator<Item = PromptImage> + '_ {
    let channels = b.channels as usize;
    (0..b.count)
        .map(move |i| PromptImage {
            width: b.width as usize,
            height: b.height as usize,
            rgb: b.frame_f32(i).chunks_exact(channels).flat_map(|px| [0, 1, 2].map(|c| px[c.min(channels - 1)])).collect(),
        })
}

/// RGB frames of a batch, with alpha over white as SwarmTextEncodeAdvanced does.
pub(crate) fn prompt_images(b: &ImageBatch) -> Vec<PromptImage> {
    let channels = b.channels as usize;
    (0..b.count).map(|i| {
        let rgb = b.frame_f32(i).chunks_exact(channels).flat_map(|px| {
            let a = if channels == 4 { px[3] } else { 1.0 };
            let c = |v: usize| px[v.min(channels.min(3) - 1)] * a + 1.0 - a;
            [c(0), c(1), c(2)]
        }).collect();
        PromptImage { width: b.width as usize, height: b.height as usize, rgb }
    }).collect()
}

/// A picture's RGB as f32 [h][w][3]: the node takes the first three channels as they are.
pub(crate) fn rgb_f32(b: &ImageBatch) -> Vec<f32> {
    let c = b.channels as usize;
    b.frame_f32(0).chunks_exact(c).flat_map(|px| [px[0], px[1.min(c - 1)], px[2.min(c - 1)]]).collect()
}

/// A batch's pixels, f32 [count][height][width][channels].
pub(crate) fn frames_f32(b: &ImageBatch) -> Vec<f32> {
    (0..b.count).flat_map(|f| b.frame_f32(f).into_owned()).collect()
}
