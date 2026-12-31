# Long Video for SwarmUI

A SwarmUI extension that adds a **Long Video** tab: a long video made as a row of sections. Each section is a MiniMax H3
clip that gets the end of the section before it as a reference video. It runs only on the **comfy-rust** backend.

## Install

1. Copy this folder into `SwarmUI/src/Extensions/`, then restart SwarmUI. It rebuilds with the extension.

   After updating it, delete `SwarmUI/src/bin/extensions/SwarmExtensionlongvideo-extension` before restarting.
2. Have a comfy-rust backend running, a MiniMax H3 model (base H3, HyperFlow, or base H3 with a pi-H3 adapter as a LoRA),
   and `ffmpeg` where SwarmUI finds it.

## Use

**The cog** holds what every section shares: the video model and its LoRAs, an optional image model for section 1, and the
options below. Choosing HyperFlow or a pi-H3 adapter sets the steps, sampler, scheduler and CFG of new sections. Keep `pi_h3_1_5_` at the start of a pi-H3 1.5 adapter's file name: the tab picks
the scheduler by it.

**Sections** run left to right. Click one to open it, and **+** to add one. Each has its own prompt, length, size, seed and
sampling settings.

* **Run** makes that section alone. **Run all** makes every one, and **Run remaining** those that haven't been run or are
  out of date. **Stop all** ends the row.
* **Section 1** makes a video or a picture, or takes your own file. A picture is a reference for the sections after it and
  isn't in the final video.
* **Overlap** is how much of the previous section's end this one sees, as `<Video 1>`. All of the new clip is new footage.
  A longer overlap is slower.
* **Start from the last frame** also makes the section begin with the previous one's last frame.
* **Pictures of your own**: paste or drop them on a section's prompt box. They are `<Picture 1>` and so on in the prompt, 9
  at most.
* **Takes**: running a section again adds a take. The next section continues the chosen one. Sections made from another
  take are out of date until they are run again.
* **Outputs** lists the joined videos. One is made when every section is up to date. **Join now** joins the current takes. Clips of
  another size are scaled to fit the first one's.
* Removing a take, section or output only removes it from the project, not from disk.

Options in the cog:

| Option | Default | Effect |
|---|---|---|
| Give section 1's picture to every section | On | Otherwise only section 2 gets it |
| Match each section's brightness to the one before it | On | Corrects the slight darkening each section adds |
| Sound | Off | Plays the sections with sound, and gives joined videos theirs. Needs no new run |
| Blend the sound between sections | Off | Fades between sections instead of a short cut. Suits steady sound more than speech |
| Pass the sound from the previous section | Off | Lets a section's sound follow the one before. Needs an overlap |

**Save project** downloads the settings, prompts and takes as a JSON file, without the clips. **Load project** needs the
clips to still be there. The browser also remembers the current project.

**Paste project** opens a project an LLM wrote. **Copy instructions for an LLM** copies what it needs to know, with the
current project. Give it those and say what video you want, then paste its reply.

Clips go to your output folder under `longvideo/<project name>/`. With **Save Files** off in SwarmUI, they go to its data
folder instead, and **Clear cached videos** in the cog deletes them, for all your projects.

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

## License

GPL-3.0, like the repository it comes from.
