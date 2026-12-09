# Yet Another Bounding Box Extension

Yet another bounding box extension for SwarmUI, YABBE for short. This one draws the boxes straight over the Generate tab's image, with no
separate tab or canvas to keep in step. The boxes are SwarmUI's own `<bbox[x1,y1,x2,y2]:description>` prompt tags, so they
are saved with each image and come back with **Reuse Parameters**.

It works with every model SwarmUI has a box format for: MOSS Image, Ideogram 4, FLUX 3, Fibo 2 and Ming Image. For MOSS
Image, boxes can also be characters or text, with colors, sent in the model's own layout prompt; for Ideogram, text, with
colors, sent in its JSON caption.

## Install

Copy this folder into `SwarmUI/src/Extensions/` and restart SwarmUI. Boxes work on ComfyUI and comfy-rust backends.

After changing the C#, delete `SwarmUI/src/bin/extensions/SwarmExtensionyabbe-extension` before restarting.
SwarmUI keeps the script and style in memory, so changes to them need a restart too.

## Use

Click **Boxes** in the top right of the image area to draw; hovering it shows the boxes over the image.

* **Drag** to draw a box, even inside another one. Shift keeps it square; Alt turns off snapping.
* **Click** a box to pick it, then drag it or its handles. Its editor opens beside it: the description, and for MOSS
  Image and Ideogram the kind, a text box's words and up to five colors. Its arrows move the box earlier or later in the prompt; put
  the background first.
* Keys: arrows nudge, Delete removes, Ctrl+D duplicates, Tab picks the next box, Ctrl+Z and Ctrl+Shift+Z undo and redo,
  and Esc deselects, then stops drawing.

Every change goes into the prompt as it happens, and editing a tag in the prompt moves its box. The marks
`[character]`, `[object]`, `[text "words"]` and `[palette #rrggbb ...]` only work with MOSS Image and Ideogram (not
`[character]`, which Ideogram hasn't); other models refuse them with an error.

## Other models

SwarmUI converts its x1,y1,x2,y2 fractions into each model's own format, so boxes never need flipping. Any other model
gets SwarmUI's generic `{"bbox":[x1,y1,x2,y2],"desc":"..."}`. For a model that reads boxes in a format SwarmUI doesn't
know it uses, choose one with the **YABBE Box Format** parameter, in the **YABBE** group.

## MOSS Image

SwarmUI writes MOSS Image's boxes as bare items in the plain prompt. This extension sends the whole layout prompt
instead, as MOSS-Image's
[`compile_prompt.py`](https://github.com/OpenMOSS/MOSS-Image/blob/main/skills/moss-image-prompt-enhancer/scripts/compile_prompt.py)
and ComfyUI's `MOSSImageLayoutPrompt` write it: the rest of the prompt as the summary caption, and each box as an item
in centered pixels, y before x.

## Ideogram

SwarmUI writes Ideogram 4's boxes as bare elements in the plain prompt, but the model reads a JSON caption, as
[Ideogram's prompting guide](https://github.com/ideogram-oss/ideogram4.6/blob/main/docs/prompting.md) describes. This
extension sends the whole caption instead: the rest of the prompt as its `high_level_description`, a line starting
`background:` as its `background`, and each box as an element in the caption's key order, `obj` or `text`, y before x on
a 0 to 1000 grid, with up to five uppercase colors. A prompt that is a JSON caption already, with boxes where its elements
go, keeps its own shape. **Ideogram 4, SwarmUI's bare elements** in **YABBE Box Format** writes them as SwarmUI does.

With prompt images, Ideogram edits, and its documented edit prompt, the instruction caption, has no boxes: positions are
in words. YABBE still sends boxes on an edit, as a caption of elements, since neither Ideogram's pipeline nor ComfyUI
refuses that, but the model wasn't trained on it, so the boxes may do little.

## Status

Tested in SwarmUI with comfy-rust: the layout prompt matches `MOSSImageLayoutPrompt`'s arithmetic, and two MOSS Image
images put their subjects in the boxes. Ideogram's caption hasn't been built or run yet. Ideogram 4, FLUX 3, Fibo 2, Ming Image, refiners and a chosen **YABBE Box
Format** weren't tried with real images. See [STATUS](../../docs/STATUS.md).

## License

GPL-3.0, like the repository it comes from.
