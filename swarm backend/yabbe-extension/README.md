# Yet Another Bounding Box Extension

Yet another bounding box extension for SwarmUI, YABBE for short. This one draws the boxes straight over the Generate tab's image, with no
separate tab or canvas to keep in step. The boxes are SwarmUI's own `<bbox[x1,y1,x2,y2]:description>` prompt tags, so they
are saved with each image and come back with **Reuse Parameters**.

It works with every model SwarmUI has a box format for: MOSS Image, Ideogram 4, FLUX 3, Fibo 2 and Ming Image. For MOSS
Image, boxes can also be characters or text, with colors, sent in the model's own layout prompt.

## Install

Copy this folder into `SwarmUI/src/Extensions/` and restart SwarmUI. Boxes work on ComfyUI and comfy-rust backends.

After changing the C#, delete `SwarmUI/src/bin/extensions/SwarmExtensionyabbe-extension` before restarting.
SwarmUI keeps the script and style in memory, so changes to them need a restart too.

## Use

Click **Boxes** in the top right of the image area to draw; hovering it shows the boxes over the image.

* **Drag** to draw a box, even inside another one. Shift keeps it square; Alt turns off snapping.
* **Click** a box to pick it, then drag it or its handles. Its editor opens beside it: the description, and for MOSS
  Image the kind, a text box's words and up to five colors. Its arrows move the box earlier or later in the prompt; put
  the background first.
* Keys: arrows nudge, Delete removes, Ctrl+D duplicates, Tab picks the next box, Ctrl+Z and Ctrl+Shift+Z undo and redo,
  and Esc deselects, then stops drawing.

Every change goes into the prompt as it happens, and editing a tag in the prompt moves its box. The marks
`[character]`, `[object]`, `[text "words"]` and `[palette #rrggbb ...]` only work with MOSS Image; other models refuse
them with an error.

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

## Status

Tested in SwarmUI with comfy-rust: the layout prompt matches `MOSSImageLayoutPrompt`'s arithmetic, and two MOSS Image
images put their subjects in the boxes. Ideogram 4, FLUX 3, Fibo 2, Ming Image, refiners and a chosen **YABBE Box
Format** weren't tried with real images. See [STATUS](../../docs/STATUS.md).

## License

GPL-3.0, like the repository it comes from.
