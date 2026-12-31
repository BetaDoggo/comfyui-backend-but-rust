# Long Video for SwarmUI

A SwarmUI extension that adds a **Long Video** tab: a long video made as a row of sections. Each section is a MiniMax H3
clip that gets the end of the section before it as a reference video. It runs only on the **comfy-rust** backend.

## Install

1. Copy this folder into `SwarmUI/src/Extensions/`, then restart SwarmUI. It rebuilds with the extension.

   SwarmUI names each compiled extension after its folder's git commit and reuses it. So after changing the C# of an
   extension that isn't its own git repository, delete `SwarmUI/src/bin/extensions/SwarmExtensionlongvideo-extension`
   before restarting. (The tab's JavaScript and HTML are read from the folder and need no rebuild.)
2. Have a comfy-rust backend running, a MiniMax H3 model (base H3, HyperFlow, or base H3 with a pi-H3 adapter as a LoRA),
   and `ffmpeg` where SwarmUI finds it.

## Use

* **The cog** holds what every section shares: one video model and its LoRAs, and optionally an image model and its
  LoRAs. Choosing HyperFlow or a pi-H3 adapter sets the steps, sampler, scheduler and CFG of sections that have no takes.
  A pi-H3 adapter whose name starts `pi_h3_1_5_` gets pi-H3 1.5's `piflow_1_5` scheduler, any other `piflow`.
* **Sections** run left to right. Click one to open it, and **+** to add one at the end. Each has its own steps, sampler,
  scheduler, CFG, size, length, seed and prompt, and its **Run** runs that section alone. A new section copies the settings
  of the one before it.
* **Resolution** works as SwarmUI's does: an **Aspect Ratio** with a **Side Length**, or **Custom** with a width and a height, and
  the size they make above them. Sizes are the ones SwarmUI makes of the same two, rounded to multiples of 32 for video and to
  what the image model takes for a picture. Choosing an image model sets section 1's side length to the model's own until
  the picture has been run, unless the size is custom. A project from before this opens with the ratio and side length that
  make its size, or as Custom.
* **Run all** runs every section in order, each as a new take (a first section of your own footage stays as it is). **Run
  remaining** runs those that haven't been run or are out of date. Changing a prompt or a setting doesn't put a section out of
  date; changing the take it was made from does. Both join the video at the end, and stop at the first section that fails.
  **Stop all**, or the running section's **Stop**, ends the row. A stop requested while connecting is sent when
  the socket opens. Cancellation also covers waiting for FFmpeg, conversion and joining. The server checks again
  before saving. A save already in progress can still finish.
* **Pictures of your own**: paste pictures into a section's prompt box, or drop files or pictures from SwarmUI's history on it.
  They are that section's references, after those it gets from other sections, named `<Picture 1>` and so on in the prompt.
  Webp, gif and other formats are sent as PNG, and an animation as its first frame. MiniMax H3 takes 9 in all. They can be
  added while something runs. Where section 1 makes a picture they go to the image model as SwarmUI's prompt images, which
  some image models don't use.
* **Section 1** makes a video or a picture, or takes your own: **Add your own**, or drop files on it. A picture is a
  reference for the sections after it and isn't in the final video. The cog's **Give section 1's picture to every
  section** decides whether only section 2 gets it. Your own video is in the final video unless you untick that.
* **Overlap** is how much of the end of the previous section's video the section gets as `<Video 1>`. Lengths are
  H3's own (5, 22, 39 frames and so on), no longer than the previous clip or the new one. The new clip is all new
  footage: nothing is trimmed when joining. A longer overlap takes longer to encode and to sample.
* **Start from the last frame** also pins the section's first frame to the previous section's last, scaled and cropped to
  the section's size.
* The prompt is sent as you wrote it. The buttons above it insert the names of the references the section has.
* While a section runs, its player shows the stage (prepare, load, encode, sample, decode, save) with what it is doing,
  the step or chunk it is at, the time so far, and once two steps are known an estimate of what is left of the stage. The bar
  gives each stage a fixed share of the run, so it is only a rough guide. Server versions from before these reports show the
  sampling steps alone, and an image model shows its sampling steps and decode but not its loading and encoding apart.
* The bottom of a section says how long its chosen take took to generate: the backend's time, with any loading in it, then the
  whole run's. Takes from before this was kept, and your own files, show none.
* Running a section again adds a **take**. The chosen take is the one the next section continues. Sections made from a
  take that is no longer chosen are **out of date** and need running again; choosing the old take brings them back.
* **Outputs** lists the videos made of every section. One is joined when a run leaves every section up to date. It takes
  the place of a listed video that it only adds sections to. Clicking one plays it. **Join now** appears when another
  choice of takes makes a whole video that isn't listed.
* **Brightness.** A section comes out a little darker than what it continues: with pi-H3's 4-step adapter, 5 to 10 levels of
  255, which adds up from section to section. With the cog's **Match each section's brightness to the one before it** (on by
  default), the new clip's first frame is compared with the frame it continues, and a curve per channel raises the whole
  clip by the difference. The clip is encoded once more for that, at a higher quality than it came in. Where the first frame
  isn't the same picture (an overlap without **Start from the last frame**, usually), pi-H3 runs get the usual curve and
  others are left alone. A take says what it was raised by. Section 1 and takes made before aren't changed.
* **Sound** is off by default, in the cog: sections play muted and joined videos have none. The sections' files keep theirs,
  so turning it on needs no new run, only **Join now**. It is encoded again when joining, with a 0.02 s fade at each end of a
  clip.
* **Blend the sound between sections**, in the cog and off by default, fades each section's sound into the next when joining,
  over up to half a second on each side of a join, in place of those short fades. Sections share no sound to fade with, so each
  is carried past its end, and before its start, with a mirrored copy of its own, which keeps the picture and sound in step
  and leaves no dip. That suits steady sound; speech or a sharp noise right at a join can be heard backwards under the other
  section. Turning it on or off needs no new run, only **Join now**.
* **Pass the sound from the previous section**, in the cog and off by default, sends the overlap's sound with its video, as
  `<Audio 1>`, so that the new section's sound can follow it. Without it a section's sound takes nothing from the one
  before. **Sound** is on while it is. It needs an overlap, and does nothing after a clip without sound. H3 makes new sound that refers to it rather than
  carrying the same sound on, so a join can still be heard. A longer overlap gives it more to follow. It needs a
  comfy-server with reference audio; older ones refuse it with an error.
* Clips of one size are joined without encoding the video again. Others are scaled to fit the first clip's size.
* **Paste project** opens a project an LLM wrote. **Copy instructions for an LLM** in it copies what the LLM needs: the
  project's format, how to write H3's prompts (from MiniMax's prompt guides: the plain format for a section made from its
  prompt alone, and the reference format, as a video continuation, for one that continues another), and the current project, so it can write a new one or change this one. Give it
  those and say what video you want, then paste its reply and **Open** it. The JSON is taken from the reply, so text around it
  is fine. Sections may give only a prompt, a length, an aspect ratio and side length, an overlap and **Start from the last
  frame**; the rest comes from the cog's models, as for a new section. The cog's settings stay unless the pasted project has
  its own. The format is the one **Save project** writes, described under [Project files](#project-files).
* **Save project** downloads a JSON file of the settings, prompts, takes and outputs. It names the clips' files but
  doesn't hold them, so **Load project** needs those files to still be there. The browser also keeps the
  current project for the next time the page opens.

Files go to your output folder under `longvideo/<project name>/`. With **Save Files** off in your user settings they go to
SwarmUI's data folder instead, under `LongVideo/<user>/<project name>/`, and don't show in the image history. The tab needs
them somewhere: the next section, the joined video and a reopened project are made from them. A project can hold
files of both kinds. **Clear cached videos** in the cog deletes what is in that folder, for every project of yours. It
deletes only picture and video files (`mp4`, `webm`, `mov`, `png`, `jpg`, `jpeg`, `webp`, `gif`): other files and the folders
stay, links aren't followed, and your output folder isn't touched. Removing a take, a section or an output only removes it
from the project.

## Project files

**Save project** writes, and **Load project** and **Paste project** read, one JSON object. Anything left out takes its
default, and values out of range are brought into it.

| Field | What it is |
|---|---|
| `format`, `version` | `"longvideo"` and `1` |
| `name` | The project's name, and its folder |
| `settings` | The cog: `video_model`, `video_loras` and `image_model`, `image_loras` (lists of `{ "name", "weight" }`), and `anchor`, `match_brightness`, `sound`, `pass_sound`, `blend_sound` (true or false) |
| `sections` | The sections, in order |
| `focused` | The `id` of the section that is open |
| `outputs` | The joined videos: `path`, `width`, `height`, `frames`, and `key`, which says what they were joined from |

A section:

| Field | What it is |
|---|---|
| `id` | Any text that names it within the project |
| `mode` | `"video"`, or `"image"` for a picture in section 1 |
| `prompt` | The prompt. `<Video 1>` is the overlap, and `<Picture n>` the pictures, as the tab's buttons insert them |
| `video` | `frames` (5, 22, 39 and so on: 17 more each time, up to 362), `aspect` (`1:1`, `4:3`, `3:2`, `8:5`, `16:9`, `21:9`, `3:4`, `2:3`, `5:8`, `9:16`, `9:21` or `Custom`), `side`, `width`, `height`, `steps`, `sampler`, `scheduler`, `cfg` and `seed` (-1 for a new one each run) |
| `image` | The same for section 1's picture, without `frames` |
| `overlap` | Frames of the previous clip it gets as `<Video 1>`, from the lengths above, or 0 |
| `start_frame` | Start from the previous section's last frame |
| `include` | Whether a first section of your own video is in the joined video |
| `images` | Its own pictures, as `{ "path" }` |
| `takes`, `selected` | Its takes, and the `id` of the chosen one. A take is a file the tab made or saved |

With an aspect ratio, a size given only by `side` is worked out as SwarmUI does, rounded to multiples of 32. Paths must be
SwarmUI's (`View/...`, `Output/...`) or the tab's own store (`LongVideoFile/...`); others are dropped.

## Measurements

* **Blend the sound between sections**, on three real clips: jumps of 5 to 9 dB at the joins became ramps of a second
  without a dip, and the length stayed the same.
* **Brightness matching**, on ten real clips: where the first frame was the previous clip's last, the difference fell from
  6 to 8 levels of 255 to 2 to 3. In a chain of four 22-frame sections, first frames stayed within 6 levels of the first
  keyframe, where an unmatched chain lost 14 to 22.
* **Cutting and joining:** the overlap's frames, and joined clips of one size, are identical to their sources. The
  overlap's sound is cut within 0.2 ms of its time.

## Checking Stop

Run `node --test tests/stop.test.cjs` from this folder to check the tab's connection and cancellation logic
with a simulated socket. These checks do not exercise the extension server or FFmpeg.

## Files

| Path | What it is |
|---|---|
| `LongVideoExtension.cs` | The API calls, the references, and the steps that add the first-frame keyframe and the overlap's sound to SwarmUI's workflow |
| `SectionProgress.cs` | What a run is doing, from SwarmUI's status and the backend's messages |
| `ClipStore.cs` | The folder used where Save Files is off |
| `BrightnessMatch.cs` | Measuring and undoing the darkening of a section that continues another |
| `ClipJoin.cs` | H3's clip lengths, and ffmpeg's arguments for cutting and joining |
| `Tabs/Text2Image/Long Video.html` | The tab |
| `Assets/longvideo.js`, `Assets/longvideo.css` | The project's rules and the page, and styles |

API calls: `LongVideoInfo` lists the models, LoRAs, samplers and schedulers. `LongVideoCache` says how much the store
holds, and `LongVideoClearCache` clears it. The websocket calls are
`LongVideoRunSectionWS` (runs a section through SwarmUI's own generation, restricted to comfy-rust backends),
`LongVideoUploadWS` (saves a picture or video of the user's, or a section's pasted picture, videos at 24 fps) and `LongVideoJoinWS`.

The overlap is cut losslessly before it is sent, because the engine would otherwise keep the start of a reference that is
too long. Its sound is cut to a WAV and added to SwarmUI's `SwarmMiniMaxH3CollectReferences` as the video's soundtrack by a
workflow step, because SwarmUI sends reference videos without theirs.

## License

GPL-3.0, like the repository it comes from.
