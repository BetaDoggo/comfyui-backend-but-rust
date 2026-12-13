// Expand Prompt: rewrites the prompt with a text model on the comfy-rust backend, or expands its tags with TIPO.

/** The tags of a prompt, which the model shouldn't see. */
class PromptExpandText {
    /** Tags that say what part of the image or generation the text after them is for. From the first one on, the prompt stays as it is. */
    static Sections = ['base', 'refiner', 'pixeldecoder', 'video', 'videoswap', 'segment', 'object', 'region', 'extend', 'clear', 'edit', 'break'];

    /** Tags whose place in the text doesn't matter, put after the new text. Any other tag stands for words of the prompt. */
    static Movable = ['lora', 'embed', 'embedding', 'preset', 'p', 'trigger', 'comment'];

    /** Tags that pick words, left in the text: TIPO with "Ignore @ tags" keeps them as written, as they often pick @ tags. Any
     * other model refuses them (see wordTag). */
    static Picking = ['wildcard', 'wc', 'random'];

    /** Splits a prompt into the text to rewrite, its tags, and the sections after it. Throws on tags that stand for words, but
     * those of Picking, which stay in the text. */
    static split(prompt) {
        let text = '', tags = [], at = 0;
        while (at < prompt.length) {
            let match = /^<([a-z]+)(\[[^\]]*\])?[:>]/i.exec(prompt.substring(at));
            if (!match) {
                text += prompt[at++];
                continue;
            }
            let name = match[1].toLowerCase();
            if (this.Sections.includes(name)) {
                break;
            }
            let end = at, depth = 0;
            do {
                depth += prompt[end] == '<' ? 1 : prompt[end] == '>' ? -1 : 0;
                end++;
            } while (depth > 0 && end < prompt.length);
            let tag = prompt.substring(at, end);
            if (this.Picking.includes(name)) {
                text += tag;
                at = end;
                continue;
            }
            // <param[x]:y> sets a parameter, <param:x> is replaced by one's value
            if (!this.Movable.includes(name) && !(name == 'param' && match[2])) {
                throw new Error(`The model can't rewrite a prompt with ${tag} in it. Take it out first, and add it to the result.`);
            }
            tags.push(tag);
            at = end;
        }
        return { text: text.trim(), tags: tags, rest: prompt.substring(at) };
    }

    /** The first tag left in text to rewrite, a tag of Picking, or null. */
    static wordTag(text) {
        let match = /<[a-z]+(\[[^\]]*\])?:[^>]*>?/i.exec(text);
        return match ? match[0] : null;
    }

    /** For "Ignore @ tags": takes the tags that start with @, such as `@artist` or `(@artist:1.2)`, and the tags of Picking out of
     * the text. Each starts after a space or comma, or at the start of a line, and runs to the next comma or line end, so
     * `girl reading @artist name, scenery` keeps `@artist name`. Returns them, in order, and the text left, its comma lists
     * tidied. */
    static takeAtTags(text) {
        let kept = [], out = '', at = 0;
        while (at < text.length) {
            let rest = text.substring(at);
            let starts = (at == 0 || /[\s,]/.test(text[at - 1])) && (/^\(*@/.test(rest) || this.Picking.some(n => new RegExp(`^<${n}(\\[[^\\]]*\\])?:`, 'i').test(rest)));
            if (!starts) {
                out += text[at++];
                continue;
            }
            let end = at, depth = 0;
            while (end < text.length && !(depth == 0 && (text[end] == ',' || text[end] == '\n'))) {
                depth = Math.max(0, depth + (text[end] == '<' ? 1 : text[end] == '>' ? -1 : 0));
                end++;
            }
            kept.push(text.substring(at, end).trim());
            at = end;
        }
        let lines = out.split('\n').map(line => line.split(',').map(p => p.trim()).filter(p => p).join(', ')).filter(line => line);
        return { kept: kept, text: lines.join('\n') };
    }

    /** Puts kept tags in front of a TIPO result's first line of tags. */
    static withKept(kept, text) {
        let cut = text.indexOf('\n\n');
        let line = cut < 0 ? text : text.substring(0, cut), after = cut < 0 ? '' : text.substring(cut);
        return [kept.join(', '), line].filter(p => p).join(', ') + after;
    }

    static join(text, parts) {
        return [text, ...parts.tags, parts.rest].filter(p => p).join(' ');
    }
}

/** The calls to SwarmUI, which passes them on to comfy-rust. */
class PromptExpandServer {
    /** The models there are, the one to use (the saved one, or the first), those that can think before they reply, and, with
     * `withTipo`, the TIPO ones, which are listed last. */
    static models(savedKey, withTipo = false) {
        return new Promise((resolve, reject) => genericRequest('PromptExpandModels', {}, data => {
            let tipo = withTipo ? data.tipo || [] : [];
            let models = [...data.models, ...tipo];
            if (models.length == 0) {
                reject(new Error('comfy-rust found no text encoder that can write text. It needs a Qwen3-VL 4B or 8B or a Qwen3.5 9B file in the text encoder folder'
                    + (withTipo ? ', or TIPO v2.1 (its model.safetensors and tokenizer.json, in a folder there).' : '.')));
                return;
            }
            let saved = localStorage.getItem(savedKey);
            resolve([models, models.includes(saved) ? saved : models[0], data.thinking, tipo]);
        }, 0, e => reject(new Error(`${e}`))));
    }

    /** Has the request's model think first. The reply leaves the thinking out. */
    static think(request) {
        request.chat_template_kwargs = { enable_thinking: true };
    }

    /** Keeps a Think First box saved, and off while the model can't. Returns what to call with whether it can. */
    static thinkingBox(box, savedKey) {
        box.onchange = () => localStorage.setItem(savedKey, box.checked);
        return canThink => {
            box.disabled = !canThink;
            box.checked = canThink && localStorage.getItem(savedKey) == 'true';
            box.title = canThink ? 'Slower: the model reasons before it replies. Its thoughts are left out.' : "This model can't think before it replies. Qwen3.5 can.";
        };
    }

    /** A model's reply, or with `call` 'PromptExpandTipo', TIPO's. genericRequest can't be stopped, so this is its own request.
     * Calling models() first renews the session. */
    static async write(request, signal, call = 'PromptExpandWrite') {
        let response = await fetch(`API/${call}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ session_id: session_id, ...request }),
            signal: signal
        });
        let data = await response.json();
        if (data.error) {
            throw new Error(data.error);
        }
        return data;
    }
}

class PromptExpand {
    /** The same as the CLI's, in src/textgen.rs. */
    static DefaultInstruction = "You write prompts for a text-to-image model. Rewrite the user's idea as one detailed prompt. Keep every subject, action, "
        + "style, color, count and piece of text the user gave, in the meaning they gave it, and invent no new main subjects. Where the idea is vague, add concrete "
        + "visual detail: composition and viewpoint, setting, lighting, colors, materials, textures, mood and, if none is given, a fitting visual style. Write plain "
        + "descriptive sentences in one paragraph of 60 to 150 words. Answer with the prompt alone: no title, no quotes around it, no explanation.";

    constructor() {
        this.box = getRequiredElementById('alt_prompt_textbox');
        /** Stops the request being waited for, or null. */
        this.running = null;
        let buttons = createDiv('promptexpand_buttons', 'promptexpand-buttons');
        this.button = document.createElement('button');
        this.button.className = 'basic-button';
        this.button.onclick = () => this.running ? this.running.abort() : this.expand();
        let cog = document.createElement('button');
        cog.className = 'basic-button';
        cog.innerHTML = '&#9881;';
        cog.title = 'Choose the model and the instruction it follows';
        cog.onclick = () => this.showSettings();
        buttons.append(this.button, cog);
        getRequiredElementById('alt_prompt_extra_area').prepend(buttons);
        this.setRunning(null);
        document.body.insertAdjacentHTML('beforeend', `${modalHeader('promptexpand_modal', 'Expand Prompt')}
            <div class="modal-body">
                <label for="promptexpand_model" class="translate">Model</label>
                <select id="promptexpand_model" class="auto-dropdown"></select>
                <div id="promptexpand_chat_settings">
                    <label><input type="checkbox" id="promptexpand_thinking" autocomplete="off"> <span class="translate">Think first</span></label>
                    <br><br><label for="promptexpand_instruction" class="translate">Instruction</label>
                    <textarea id="promptexpand_instruction" class="auto-text"></textarea>
                </div>
                <div id="promptexpand_tipo_settings" style="display: none">
                    <p class="translate">TIPO adds booru tags after the prompt's own, and can write a caption after them.</p>
                    <label><input type="checkbox" id="promptexpand_tipo_caption" autocomplete="off"> <span class="translate">Write a caption</span></label>
                    <br><label title="The result is TIPO's new tags alone, and its caption if one is written: the prompt's own tags and sentences are left out."><input type="checkbox" id="promptexpand_tipo_new_only" autocomplete="off"> <span class="translate">Leave out the prompt's own tags</span></label>
                    <br><label title="Tags that start with @, such as artists, aren't shown to TIPO and are kept at the start of the result, also when the prompt's own tags are left out. Wildcard and random tags in the comma list are kept the same way, so each image can pick its own @ tag."><input type="checkbox" id="promptexpand_tipo_ignore_at" autocomplete="off"> <span class="translate">Ignore @ tags</span></label>
                    <br><br><label for="promptexpand_tipo_length" class="translate">Length</label>
                    <select id="promptexpand_tipo_length" class="auto-dropdown">
                        <option value="very_short">Very short</option>
                        <option value="short">Short</option>
                        <option value="long">Long</option>
                        <option value="very_long">Very long</option>
                    </select>
                </div>
            </div>
            <div class="modal-footer">
                <button type="button" class="btn btn-secondary basic-button translate" id="promptexpand_reset">Default Instruction</button>
                <button type="button" class="btn btn-primary basic-button translate" onclick="$('#promptexpand_modal').modal('hide')">Done</button>
            </div>${modalFooter()}`);
        this.modelSelect = getRequiredElementById('promptexpand_model');
        this.instructionBox = getRequiredElementById('promptexpand_instruction');
        this.thinking = [];
        this.tipo = [];
        this.setThinking = PromptExpandServer.thinkingBox(getRequiredElementById('promptexpand_thinking'), 'promptexpand_thinking');
        this.modelSelect.onchange = () => {
            localStorage.setItem('promptexpand_model', this.modelSelect.value);
            this.showModel(this.modelSelect.value);
        };
        let caption = getRequiredElementById('promptexpand_tipo_caption');
        caption.checked = localStorage.getItem('promptexpand_tipo_caption') == 'true';
        caption.onchange = () => localStorage.setItem('promptexpand_tipo_caption', caption.checked);
        let newOnly = getRequiredElementById('promptexpand_tipo_new_only');
        newOnly.checked = localStorage.getItem('promptexpand_tipo_new_only') == 'true';
        newOnly.onchange = () => localStorage.setItem('promptexpand_tipo_new_only', newOnly.checked);
        let ignoreAt = getRequiredElementById('promptexpand_tipo_ignore_at');
        ignoreAt.checked = localStorage.getItem('promptexpand_tipo_ignore_at') == 'true';
        ignoreAt.onchange = () => localStorage.setItem('promptexpand_tipo_ignore_at', ignoreAt.checked);
        let length = getRequiredElementById('promptexpand_tipo_length');
        length.value = localStorage.getItem('promptexpand_tipo_length') || 'long';
        length.onchange = () => localStorage.setItem('promptexpand_tipo_length', length.value);
        this.instructionBox.onchange = () => this.saveInstruction();
        getRequiredElementById('promptexpand_reset').onclick = () => {
            this.instructionBox.value = PromptExpand.DefaultInstruction;
            this.saveInstruction();
        };
        // the row above the prompt box has grown
        genTabLayout.altPromptSizeHandle();
    }

    setRunning(abort) {
        this.running = abort;
        this.box.readOnly = abort != null;
        this.button.innerText = abort ? 'Stop Writing' : 'Expand Prompt';
        this.button.title = abort ? 'Stop, and keep the prompt as it is' : 'Rewrite the prompt in more detail. Ctrl+Z in the prompt box takes it back.';
    }

    saveInstruction() {
        let text = this.instructionBox.value.trim();
        if (!text || text == PromptExpand.DefaultInstruction) {
            localStorage.removeItem('promptexpand_instruction');
        }
        else {
            localStorage.setItem('promptexpand_instruction', text);
        }
    }

    instruction() {
        return localStorage.getItem('promptexpand_instruction') || PromptExpand.DefaultInstruction;
    }

    /** The cog's settings, for Auto Expand Prompt, with which the server expands each image's prompt. An empty model is the first one. */
    settings() {
        return JSON.stringify({
            model: localStorage.getItem('promptexpand_model') || '',
            instruction: this.instruction(),
            thinking: localStorage.getItem('promptexpand_thinking') == 'true',
            tipo_caption: localStorage.getItem('promptexpand_tipo_caption') == 'true',
            tipo_new_only: localStorage.getItem('promptexpand_tipo_new_only') == 'true',
            tipo_ignore_at: localStorage.getItem('promptexpand_tipo_ignore_at') == 'true',
            tipo_length: localStorage.getItem('promptexpand_tipo_length') || 'long'
        });
    }

    /** Shows the settings of the chosen model: a chat model's, or TIPO's. */
    showModel(model) {
        let tipo = this.tipo.includes(model);
        getRequiredElementById('promptexpand_chat_settings').style.display = tipo ? 'none' : '';
        getRequiredElementById('promptexpand_reset').style.display = tipo ? 'none' : '';
        getRequiredElementById('promptexpand_tipo_settings').style.display = tipo ? '' : 'none';
        this.setThinking(this.thinking.includes(model));
    }

    showSettings() {
        this.instructionBox.value = this.instruction();
        this.modelSelect.replaceChildren();
        this.setThinking(false);
        PromptExpandServer.models('promptexpand_model', true).then(([models, chosen, thinking, tipo]) => {
            this.modelSelect.replaceChildren(...models.map(m => new Option(m, m, false, m == chosen)));
            this.thinking = thinking;
            this.tipo = tipo;
            this.showModel(chosen);
        }).catch(e => showError(e.message));
        $('#promptexpand_modal').modal('show');
    }

    expand() {
        let parts;
        try {
            parts = PromptExpandText.split(this.box.value);
        }
        catch (e) {
            showError(e.message);
            return;
        }
        if (!parts.text) {
            showError('Type a prompt to expand first.');
            return;
        }
        let abort = new AbortController();
        this.setRunning(abort);
        this.write(parts.text, abort.signal).then(text => {
            this.setRunning(null);
            this.replace(PromptExpandText.join(text, parts));
        }).catch(e => {
            this.setRunning(null);
            if (!abort.signal.aborted) {
                showError(e.message);
            }
        });
    }

    async write(prompt, signal) {
        let [_, model, thinking, tipo] = await PromptExpandServer.models('promptexpand_model', true);
        if (tipo.includes(model)) {
            return await this.writeTipo(model, prompt, signal);
        }
        let tag = PromptExpandText.wordTag(prompt);
        if (tag) {
            throw new Error(`The model can't rewrite a prompt with ${tag} in it. Take it out first, and add it to the result.`);
        }
        let request = { model: model, messages: [{ role: 'system', content: this.instruction() }, { role: 'user', content: prompt }] };
        if (thinking.includes(model) && localStorage.getItem('promptexpand_thinking') == 'true') {
            PromptExpandServer.think(request);
        }
        let reply = await PromptExpandServer.write(request, signal);
        if (reply.cut_off) {
            throw new Error("The model's reply was cut off at its longest length, so the prompt was left alone. Try again, or ask for less in the instruction.");
        }
        return reply.text;
    }

    /** TIPO's expansion: the prompt's tags, the new ones, then the caption if one is asked for. With "Leave out the prompt's own
     * tags", the new tags and the caption alone. With "Ignore @ tags", the prompt's @ tags and wildcards come first, unseen by TIPO. */
    async writeTipo(model, prompt, signal) {
        let kept = [];
        if (localStorage.getItem('promptexpand_tipo_ignore_at') == 'true') {
            ({ kept, text: prompt } = PromptExpandText.takeAtTags(prompt));
        }
        let tag = PromptExpandText.wordTag(prompt);
        if (tag) {
            throw new Error(`TIPO can't expand a prompt with ${tag} in it. Take it out first and add it to the result, or, if it picks @ tags, give it its own place in the comma list and turn on Ignore @ tags in the cog.`);
        }
        let request = {
            model: model,
            prompt: prompt,
            caption: localStorage.getItem('promptexpand_tipo_caption') == 'true',
            length: localStorage.getItem('promptexpand_tipo_length') || 'long'
        };
        // the image's shape, which the model is told
        let width = parseFloat(document.getElementById('input_width')?.value), height = parseFloat(document.getElementById('input_height')?.value);
        if (width > 0 && height > 0) {
            request.aspect_ratio = width / height;
        }
        let reply = await PromptExpandServer.write(request, signal, 'PromptExpandTipo');
        if (reply.cut_off) {
            throw new Error("TIPO's reply was cut off at its longest length, so the prompt was left alone. Try again, or ask for a shorter length.");
        }
        if (localStorage.getItem('promptexpand_tipo_new_only') != 'true') {
            return PromptExpandText.withKept(kept, reply.text);
        }
        if (!reply.tags?.length && !reply.caption) {
            throw new Error("TIPO added nothing to the prompt, so it was left alone. Try again, or keep the prompt's own tags.");
        }
        // as the server joins them in reply.text
        return [[...kept, ...reply.tags || []].join(', '), reply.caption || ''].filter(p => p).join('\n\n');
    }

    /** Types the new prompt over the old one, so that the browser's own undo takes it back. */
    replace(prompt) {
        this.box.focus();
        this.box.select();
        // without the focus, as on another tab, the text would go elsewhere
        if (document.activeElement != this.box || !document.execCommand('insertText', false, prompt) || this.box.value != prompt) {
            this.box.value = prompt;
        }
        triggerChangeFor(this.box);
    }
}

let promptExpand = null;
sessionReadyCallbacks.push(() => {
    promptExpand = new PromptExpand();
    // every generation sends the cog's settings as they are then, in the hidden Expand Prompt Settings parameter
    let genInput = getGenInput;
    getGenInput = function (...args) {
        let box = document.getElementById('input_expandpromptsettings');
        if (box) {
            box.value = promptExpand.settings();
        }
        return genInput(...args);
    };
});
