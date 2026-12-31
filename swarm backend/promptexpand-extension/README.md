# Expand Prompt for SwarmUI

A SwarmUI extension that adds an **Expand Prompt** button above the prompt box, an **Auto Expand Prompt** switch in the
sidebar, and a **Text Chat** tab. The button rewrites the prompt in more detail with a text encoder the **comfy-rust**
backend already has, so it needs no other program, model or API key, or expands its booru tags with [TIPO](#tipo). The
switch does the same for every image, as it is made. The tab is a plain chat with the text encoders, for testing them.

## Install

1. Copy this folder into `SwarmUI/src/Extensions/`, then restart SwarmUI. It rebuilds with the extension.

   After updating it, delete `SwarmUI/src/bin/extensions/SwarmExtensionpromptexpand-extension` before restarting.
2. Use comfy-rust built with the native engine, with a Qwen3-VL 4B (Krea 2's) or 8B, or a Qwen3.5 9B (MOSS
   Image's), text encoder in the text encoder folder, or TIPO v2.1 there (see [TIPO](#tipo)).

There is no address to set: the extension finds the running backend, either the self-starting one or a **ComfyUI API By
URL** one that points at `comfy-server`.

## Expand Prompt

* **Expand Prompt** replaces the prompt with the model's version. Ctrl+Z in the prompt box takes it back. Each click writes
  a different one.
* **Stop Writing** keeps the prompt as it is.
* The cog chooses the model and the instruction it follows.
* **Think first** in the cog has the model reason before it writes. Only the Qwen3.5 9B can. It is slow, and sometimes never
  gets to the reply.

Pick the encoder your image model uses, the 4B for Krea 2, so it isn't loaded twice. The first reply can take more than a
minute from a slow drive.

`<lora:...>`, `<embed:...>` and similar tags are kept after the new text. From the first `<segment:...>`, `<region:...>`,
`<break>` or other section on, the prompt is left as it is. `<random:...>` and `<wildcard:...>` are refused, because the
model can't keep them.

If a reply is cut off or fails, nothing changes. The permission is **Expand Prompts**.

## Auto Expand Prompt

**Auto Expand Prompt**, in the sidebar, expands the prompt of every image just before it is made, with the model and
settings from the button's cog. The prompt box keeps what you wrote.

* Each image of a batch gets its own expansion. The same seed gives the same one again.
* Wildcards and `<random:...>` work here, because SwarmUI fills them in first.
* The image's metadata has both prompts, and **Reuse parameters** brings back yours.
* If the expansion fails, the image fails with the reason.

API callers can send the settings in the hidden **Expand Prompt Settings** parameter, as JSON: `model`, `instruction`,
`thinking`, `tipo_caption`, `tipo_new_only`, `tipo_ignore_at` and `tipo_length`.

## TIPO

[TIPO v2.1](https://huggingface.co/KBlueLeaf/TIPO-v2.1-1B-A200M) is a small model made to expand booru tags. Put its
`model.safetensors` and `tokenizer.json` together in a folder of the text encoder folder, such as
`clip/TIPO-v2.1-1B-A200M/`, and choose it in the cog. It keeps your tags as written and adds its own after them.

| Setting | Effect |
|---|---|
| Write a caption | Adds a caption after the tags, in place of any sentences the prompt had |
| Length | Very short to very long |
| Leave out the prompt's own tags | Keeps only what TIPO added |
| Ignore @ tags | Keeps tags such as `@artist` or `(@artist:1.2)` away from TIPO and puts them first. The button then also keeps `<wildcard:...>` and `<random:...>` |

Quality and rating tags, such as `masterpiece` and `safe`, and the image's shape steer what it writes. A click takes about
1.3 s.

## Text Chat

A plain chat with the text encoders. Enter sends, Shift+Enter starts a new line, **Stop** gives the message back, and
**Retry reply** writes the last one again. **Think first** works as above.

The chat is lost when the page reloads. It has to fit 8192 tokens, the longest reply included. The permissions are **View
Extension Tab Text Chat** and **Expand Prompts**.
