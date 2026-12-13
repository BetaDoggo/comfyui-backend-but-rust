# Expand Prompt for SwarmUI

A SwarmUI extension that adds an **Expand Prompt** button above the prompt box, an **Auto Expand Prompt** switch in the
sidebar, and a **Text Chat** tab. The button rewrites the prompt in more detail with a text encoder the **comfy-rust**
backend already has, so it needs no other program, model or API key, or expands its booru tags with [TIPO](#tipo). The
switch does the same for every image, as it is made. The tab is a plain chat with the text encoders, for testing them.

## Install

1. Copy this folder into `SwarmUI/src/Extensions/`, then restart SwarmUI. It rebuilds with the extension.

   SwarmUI names each compiled extension after its folder's git commit and reuses it. So after changing the C# of an
   extension that isn't its own git repository, delete `SwarmUI/src/bin/extensions/SwarmExtensionpromptexpand-extension`
   before restarting.
2. Use comfy-rust built with the native engine, with a Qwen3-VL 4B (Krea 2's) or 8B, or a Qwen3.5 9B (MOSS
   Image's), text encoder in the text encoder folder, or TIPO v2.1 there (see [TIPO](#tipo)).

There is no address to set: the extension finds the running backend, either the self-starting one or a **ComfyUI API By
URL** one that points at `comfy-server`.

## Expand Prompt

* **Expand Prompt** replaces the prompt with the model's. Ctrl+Z in the prompt box takes it back. Each click writes a
  different one.
* While it works the button is **Stop Writing**, which keeps the prompt as it is.
* The cog chooses the model and the instruction it follows. Both are kept in the browser. Without a choice, the first
  model in the list is used.
* **Think first** in the cog has the model reason before it writes, and its thoughts are left out. Only the Qwen3.5 9B can. It
  took 17 to 50 s for most prompts, and some never got to the reply.

Pick the encoder your image model uses, the 4B for Krea 2: with the 8B, it has to be read from disk, and so does the next
image's. The 9B is held beside the image model's encoder, so only its first reply reads it. A reply waits for the generation that is running, but not for queued ones. The first one also loads the encoder,
which can take more than a minute from a slow drive.

The model sees only the prompt's words:

* `<lora:...>`, `<embed:...>`, `<preset:...>`, `<trigger>`, `<comment:...>` and `<param[...]:...>` go after the new text.
* From the first `<segment:...>`, `<region:...>`, `<object:...>`, `<break>`, `<base>`, `<refiner>`, `<video>` or other
  section on, the prompt is left as it is.
* Tags that stand for words, such as `<random:...>` and `<wildcard:...>`, are refused with an error, because the model
  can't keep them. TIPO with **Ignore @ tags** keeps them as written (see [TIPO](#tipo)).

Nothing is changed if the model's reply is cut off at 1024 tokens (6144 with **Think first**) or anything fails. The permission is **Expand Prompts**.

## Auto Expand Prompt

**Auto Expand Prompt**, in the sidebar's **Expand Prompt** group, expands the prompt of every image just before it is made,
with the model and settings chosen in the button's cog. The prompt box keeps what you wrote.

* Each image's seed is the expansion's seed, so the images of a batch each get their own expansion, and the same seed gives
  the same one again. With TIPO, two requests with the same seed gave the same text and another seed different text,
  through the server.
* SwarmUI reads the prompt's tags first, so wildcards and `<random:...>` are filled in before the model sees the text, and
  `<lora:...>` and the like are applied as usual. `<embed:...>` goes after the new text. From the first `<segment:...>`,
  `<region:...>`, `<bbox>` or other section on, the prompt is left as it is.
* The image's metadata has the expanded prompt as its prompt, the prompt as written as its original, which **Reuse
  parameters** brings back, and the model as `prompt_expand_model`.
* If the expansion fails, or the reply is cut off, the image fails with the reason. **Interrupt** stops the expansion too.
* Each expansion runs before the image takes a backend: about 1.3 s with TIPO, and a reply's length with a text encoder.

The page sends the cog's settings with each generation, in the hidden **Expand Prompt Settings** parameter, as JSON
(`model`, `instruction`, `thinking`, `tipo_caption`, `tipo_new_only`, `tipo_ignore_at`, `tipo_length`). API callers can send it themselves; without it, the
first model and the default instruction are used.

## TIPO

[TIPO v2.1](https://huggingface.co/KBlueLeaf/TIPO-v2.1-1B-A200M) is a small model made to expand booru tags. Put its
`model.safetensors` and `tokenizer.json` together in a folder of the text encoder folder, such as
`clip/TIPO-v2.1-1B-A200M/`, and choose it in the cog. It is listed after the text encoders, and the Text Chat tab doesn't
offer it.

With TIPO chosen, the cog has **Write a caption** and **Length** (very short to very long) in place of the instruction and
**Think first**. The button keeps the prompt's tags as written, adds TIPO's after them, and with **Write a caption** a
caption after a blank line, which replaces any sentences the prompt had. **Leave out the prompt's own tags** keeps only
what TIPO added: its new tags, and its caption if one is written. It applies to Auto Expand Prompt too.

**Ignore @ tags** keeps tags that start with `@`, such as `@artist` or `(@artist:1.2)`, away from TIPO, and puts them at the
start of the result, also with **Leave out the prompt's own tags**. An `@` tag starts at the start of a line or after a
space or comma, and runs to the next comma or line end, so `girl reading @artist name, scenery` keeps `@artist name`. On
the button, a `<wildcard:...>` or `<random:...>` is kept the same way, as written, so each generation picks its own: for
example `<wildcard:artists>, scenery, lake`. Auto Expand Prompt sees the prompt after SwarmUI has filled in the wildcards, so the
`@` tags they picked are kept. A prompt of `@` tags alone is expanded from nothing. Quality and rating tags of TIPO's vocabulary
(`masterpiece`, `newest`, `safe` and the like) and the image's width and height are passed to the model. Each click writes
different tags. SwarmUI's own tags are handled as for the text encoders: `<lora:...>` and the like go after the result, and
the sections are left alone.

A click took about 1.3 s through the server alone, most of it reading TIPO's 2 GB of weights into VRAM, which it lets go
after. [Models](../../docs/MODELS.md#tipo) says how the prompt is read and what KGen does that this doesn't.

## Text Chat

The whole chat is sent with each message, after the system message if there is one. Enter sends, Shift+Enter starts a new
line, and **Stop** gives the message back. **Retry reply** writes the last one again, the same one if the seed is set. Each
reply says which model wrote it, its tokens and the time from sending it, waiting included.

**Think first** is there too, apart from the button's. An empty **Longest reply** is 1024 tokens, or 6144 with thinking, which
counts. Later messages don't see the earlier thoughts.

The chat is text alone, and Markdown is shown as written. It lives in the page: reloading it, or **Clear chat**, ends it. A
chat and its longest reply have to fit 8192 tokens, and a longer one is refused. Its model is chosen apart from the
button's. The permissions are **View Extension Tab Text Chat** and **Expand Prompts**.

## Status

* The extension builds against SwarmUI.
* In a separate SwarmUI instance, with a self-starting comfy-rust backend, the button rewrote prompts, kept a `<segment>`
  section and stopped. Ctrl+Z and the cog were checked on SwarmUI's own markup outside it.
* There too, the chat kept earlier messages, followed the system message, repeated a reply with the same seed, stopped, and
  showed cut-off replies and refusals. Only with the 4B.
* Through the extension's API calls there, a rewrite sent during a Krea 2 image waited for it and left it unchanged byte
  for byte, and the 8B replied beside the loaded Krea 2.
* The Qwen3.5 9B was run through the server, but not through SwarmUI. **Think first** was checked with it on SwarmUI's own
  markup outside it, in the cog, the button and the chat.
* Not tried by the maintainer yet.
* Auto Expand Prompt with TIPO, **Leave out the prompt's own tags** and **Ignore @ tags** ran in SwarmUI: an Anima image
  of `no humans, scenery, quiet library reading room @tsukumizu yuu,` was made from `@tsukumizu yuu` and TIPO's tags, and
  the metadata had both prompts. The button kept the `@` tag the same way. Auto Expand with a Qwen encoder hasn't run
  there.
* TIPO: the C# compiles against SwarmUI, the page's script parses, and the server's `/tipo` ran on the real engine over
  HTTP. The button and cog with TIPO haven't run in SwarmUI.
