//! Media encoding/decoding at the SwarmUI boundary: decoding base64 inputs and
//! encoding outputs in the formats `SwarmSave*WS` produce. Images and WAV are
//! handled natively; video and compressed audio go through ffmpeg exactly the
//! way SwarmUI's own Python nodes call it.

#[path = "../../../../src/media_process.rs"]
mod media_process;

mod audio;
mod ffmpeg;
mod images;
mod video;

pub use audio::{decode_audio, decode_wav, encode_audio, ffmpeg_audio, try_wav, wav};
pub(crate) use ffmpeg::with_queue;
pub(crate) use images::batch_images;
pub use images::{bmp, decode_image, gif_animated, jpeg, png16, png8, resize, resize_mask};
pub use video::{compress_still, decode_video, encode_video, AnimationOptions};

#[cfg(test)]
mod tests;
