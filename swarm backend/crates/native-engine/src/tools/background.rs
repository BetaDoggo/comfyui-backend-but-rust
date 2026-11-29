//! Background removal with BiRefNet.

use std::sync::Arc;

use swarm_engine_api::*;

use crate::detect::read_header;
use crate::{internal, unsupported, NativeEngine};

impl NativeEngine {
    pub(crate) fn remove_background(&self, model: &AddonHandle, images: &ImageBatch) -> EngineResult<Mask> {
        let file = &model.source;
        let header = read_header(&file.path).map_err(|e| unsupported(format!("{}: not a readable safetensors file ({e})", file.name)))?;
        if !diffusion::birefnet::is_birefnet(|k| header.get(k).is_some()) {
            return Err(unsupported(format!("{}: not a BiRefNet background removal model", file.name)));
        }
        let c = images.channels as usize;
        if c < 3 {
            return Err(unsupported("background removal of a greyscale image"));
        }
        let frames: Vec<Vec<f32>> =
            (0..images.count).map(|f| images.frame_f32(f).chunks_exact(c).flat_map(|p| [p[0], p[1], p[2]]).collect()).collect();
        // the model takes what the GPU has free: the image models go, and load again when next used
        let mut gen = self.gen();
        gen.unload().map_err(internal)?;
        let masks = diffusion::birefnet::remove_backgrounds(&file.path, &frames, images.width as usize, images.height as usize).map_err(internal)?;
        drop(gen);
        Ok(Mask { count: images.count, height: images.height, width: images.width, data: Arc::new(masks.concat()) })
    }
}
