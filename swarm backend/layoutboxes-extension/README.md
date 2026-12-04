# Layout Boxes for SwarmUI

A SwarmUI extension for drawing bounding boxes straight over the Generate tab's image, for models that place things by
boxes in the prompt: MOSS Image, Ideogram 4, FLUX 3, Fibo 2 and Ming Image. There's no separate tab or canvas to keep in
step: the boxes are SwarmUI's own `<bbox[x1,y1,x2,y2]:description>` prompt tags, so they are saved with each image, come
back with **Reuse Parameters**, and work on any backend.

For MOSS Image, boxes can also be characters or text, with colors, and the prompt goes to the model in its own layout
format (see [MOSS Image](#moss-image)).

## Install

Copy this folder into `SwarmUI/src/Extensions/`, then restart SwarmUI. It rebuilds with the extension.

SwarmUI names each compiled extension after its folder's git commit and reuses it. So after changing the C# of an
extension that isn't its own git repository, delete `SwarmUI/src/bin/extensions/SwarmExtensionlayoutboxes-extension`
before restarting. SwarmUI also keeps the extension's script and style in memory, so changes to them need a restart too.

## Drawing

**Boxes** sits in the top right corner of the image area, with the number of boxes in the prompt. Hovering it shows them
over the image.

Clicking it turns the image area into a drawing canvas, the shape of the Width and Height being generated. The current
image is behind it when it has that shape, and a grid when it doesn't. A new image that finishes while drawing shows up
behind the boxes.

* **Drag** to draw a box. Shift keeps it square. Edges snap to the canvas edges and middle, and to other boxes' edges;
  Alt turns that off.
* **Click** a box to pick it, and **drag** it to move it or its handles to resize it. A drag anywhere else draws a new box,
  even inside another box, so a background box can be drawn first and the rest inside it. A click where boxes overlap picks
  the smallest.
* The picked box's editor opens beside it: the description, and for MOSS Image the kind (object, character or text), the
  words of a text box, and up to five colors. Double-click a box to type in it. Enter closes the editor; Shift+Enter
  starts a new line in a text box's words.
* The editor's arrows move the box earlier or later in the prompt. MOSS Image is trained with the background first and
  what stands in front of it after.
* Keys: arrows nudge the picked box (Shift for bigger steps), Delete removes it, Ctrl+D duplicates it, Tab goes to the
  next box, Ctrl+Z and Ctrl+Shift+Z undo and redo, and Esc deselects, then stops drawing.

Every change is written to the prompt box as it happens, one tag a line at the end, and editing a tag in the prompt moves
its box. Undo covers the canvas's own changes; typing in the prompt yourself starts it over, so an undo never throws that
typing away.

The bar over the canvas says how many boxes there are, the size being made and the model. A model that doesn't read boxes
is shown in amber there and on the **Boxes** button: SwarmUI would put the boxes into its prompt as plain JSON.

## The tags

```
<bbox[0.050,0.450,0.450,0.950]:a small round robot>
<bbox[0.050,0.450,0.450,0.950]:[character] a small round robot>
<bbox[0.550,0.080,0.950,0.300]:[text "OPEN 24H"] [palette #ff3355 #222222] neon sign lettering>
```

The coordinates are fractions of the image from its top left, as SwarmUI's tag takes them. The marks before the
description are this extension's: `[character]` or `[object]`, `[text "words"]` with the words as a JSON string, and
`[palette #rrggbb ...]`. A description can't hold `<` or `>`, which would end the tag; a text box's words can, as
`<` and `>`, which the editor writes for you.

Only MOSS Image has a place for the marks. With any other model, a prompt that uses them is refused with an error saying
so, rather than sent with the marks as words.

## MOSS Image

SwarmUI writes each box of a MOSS Image prompt as a bare item inside the plain-text prompt. MOSS Image is trained on a
whole layout prompt instead, the one MOSS-Image's
[`compile_prompt.py`](https://github.com/OpenMOSS/MOSS-Image/blob/main/skills/moss-image-prompt-enhancer/scripts/compile_prompt.py)
and ComfyUI's `MOSSImageLayoutPrompt` node write, so this extension sends that:

```json
{"summary":{"caption":"a quiet harbor town at dusk, no people"},"items":[{"label":"character","caption":"a small round robot","bbox":[-308,-615,410,0]}],"bbox_coord_space":"abs_centralized","bbox_format":"yxyx"}
```

The rest of the prompt is the summary caption. Each box is an item labelled object, character or text, with its text and
palette, and a box in pixels from the image's center, y before x, rounded outward as `compile_prompt.py` does. It is
built for each stage at the size SwarmUI gives that stage, so a refiner that upscales should get boxes at its own size;
that wasn't tried. Prompts without boxes are left alone.

## Status

* The C# builds against SwarmUI, and the layout prompt was checked against `MOSSImageLayoutPrompt`'s arithmetic: a box
  from 0.1 to 0.5 across and 0.2 to 0.9 down on 1536x1024 gives `[-308,-615,410,0]` in both.
* In a separate SwarmUI instance with comfy-rust, `ComfyGetGeneratedWorkflow` showed the layout prompt in MOSS Image's text
  encode node, plain object boxes on Anima in SwarmUI's generic format, and character boxes on Anima refused.
* Two MOSS Image Base images were generated there from the canvas, with a character box, a text box, a palette and a
  background box. The robot, the neon "OPEN 24H" sign, the window and the cat landed in their boxes. The carved "QUIET"
  sign came out faint. Not compared with an image from ComfyUI's node.
* Drawing, moving, resizing, nested boxes, the editor, undo and redo, the keys, Reuse Parameters and changing the aspect
  ratio were tried in that instance's page. Ideogram 4, FLUX 3, Fibo 2 and Ming Image weren't tried: their boxes are
  SwarmUI's own formats, which this extension only draws.
* Not tried: touch screens, the Simple tab, video models, and light themes. The colors come from the theme's variables.
