# Yet Another Bounding Box Extension

Yet another bounding box extension for SwarmUI, YABBE for short. This one draws the boxes straight over the Generate tab's
image, with no separate tab or canvas to keep in step. The boxes are SwarmUI's own `<bbox[x1,y1,x2,y2]:description>`
prompt tags, so they are saved with each image and come back with **Reuse Parameters**.

YABBE only draws and edits the tags. SwarmUI turns them into each model's own format: it has one for MOSS Image,
Ideogram 4, FLUX 3, Fibo 2 and Ming Image, and gives any other model its generic
`{"bbox":[x1,y1,x2,y2],"desc":"..."}`. For such a model the image area warns that SwarmUI doesn't know it reads boxes.

## Install

Copy this folder into `SwarmUI/src/Extensions/` and restart SwarmUI.

After changing the C#, delete `SwarmUI/src/bin/extensions/SwarmExtensionyabbe-extension` before restarting.
SwarmUI keeps the script and style in memory, so changes to them need a restart too.

## Use

Click **Boxes** in the top right of the image area to draw; hovering it shows the boxes over the image.

* **Drag** to draw a box, even inside another one. Shift keeps it square; Alt turns off snapping.
* **Click** a box to pick it, then drag it or its handles. Its editor opens beside it with the box's description. Its
  arrows move the box earlier or later in the prompt; put the background first.
* Keys: arrows nudge, Delete removes, Ctrl+D duplicates, Tab picks the next box, Ctrl+Z and Ctrl+Shift+Z undo and redo,
  and Esc deselects, then stops drawing.

Every change goes into the prompt as it happens, and editing a tag in the prompt moves its box.

## Status

The canvas has been used in SwarmUI. Images were made with MOSS Image when YABBE still sent its own layout prompt; since
it leaves the format to SwarmUI, no model has been tried with real images. See [STATUS](../../docs/STATUS.md).

## License

GPL-3.0, like the repository it comes from.
