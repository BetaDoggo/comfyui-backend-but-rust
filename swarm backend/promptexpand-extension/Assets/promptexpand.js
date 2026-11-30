// Expand Prompt: rewrites the prompt with a text model on the comfy-rust backend.

/** The tags of a prompt, which the model shouldn't see. */
class PromptExpandText {
    /** Tags that say what part of the image or generation the text after them is for. From the first one on, the prompt stays as it is. */
    static Sections = ['base', 'refiner', 'pixeldecoder', 'video', 'videoswap', 'segment', 'object', 'region', 'extend', 'clear', 'edit', 'break'];

    /** Tags whose place in the text doesn't matter, put after the new text. Any other tag stands for words of the prompt. */
    static Movable = ['lora', 'embed', 'embedding', 'preset', 'p', 'trigger', 'comment'];

    /** Splits a prompt into the text to rewrite, its tags, and the sections after it. Throws on tags that stand for words. */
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
            // <param[x]:y> sets a parameter, <param:x> is replaced by one's value
            if (!this.Movable.includes(name) && !(name == 'param' && match[2])) {
                throw new Error(`The model can't rewrite a prompt with ${tag} in it. Take it out first, and add it to the result.`);
            }
            tags.push(tag);
            at = end;
        }
        return { text: text.trim(), tags: tags, rest: prompt.substring(at) };
    }

    static join(text, parts) {
        return [text, ...parts.tags, parts.rest].filter(p => p).join(' ');
    }
}

/** The calls to SwarmUI, which passes them on to comfy-rust. */
class PromptExpandServer {
    /** The models there are, and the one to use: the saved one, or the first. */
    static models(savedKey) {
        return new Promise((resolve, reject) => genericRequest('PromptExpandModels', {}, data => {
            if (data.models.length == 0) {
                reject(new Error('comfy-rust found no text encoder that can write text. It needs a Qwen3-VL 4B or 8B file in the text encoder folder.'));
                return;
            }
            let saved = localStorage.getItem(savedKey);
            resolve([data.models, data.models.includes(saved) ? saved : data.models[0]]);
        }, 0, e => reject(new Error(`${e}`))));
    }

    /** A model's reply. genericRequest can't be stopped, so this is its own request. Calling models() first renews the session. */
    static async write(request, signal) {
        let response = await fetch('API/PromptExpandWrite', {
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
                <br><br><label for="promptexpand_instruction" class="translate">Instruction</label>
                <textarea id="promptexpand_instruction" class="auto-text"></textarea>
            </div>
            <div class="modal-footer">
                <button type="button" class="btn btn-secondary basic-button translate" id="promptexpand_reset">Default Instruction</button>
                <button type="button" class="btn btn-primary basic-button translate" onclick="$('#promptexpand_modal').modal('hide')">Done</button>
            </div>${modalFooter()}`);
        this.modelSelect = getRequiredElementById('promptexpand_model');
        this.instructionBox = getRequiredElementById('promptexpand_instruction');
        this.modelSelect.onchange = () => localStorage.setItem('promptexpand_model', this.modelSelect.value);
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

    showSettings() {
        this.instructionBox.value = this.instruction();
        this.modelSelect.replaceChildren();
        PromptExpandServer.models('promptexpand_model').then(([models, chosen]) => {
            this.modelSelect.replaceChildren(...models.map(m => new Option(m, m, false, m == chosen)));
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
        let [_, model] = await PromptExpandServer.models('promptexpand_model');
        let messages = [{ role: 'system', content: this.instruction() }, { role: 'user', content: prompt }];
        let reply = await PromptExpandServer.write({ model: model, messages: messages }, signal);
        if (reply.cut_off) {
            throw new Error("The model's reply was cut off at its longest length, so the prompt was left alone. Try again, or ask for less in the instruction.");
        }
        return reply.text;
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
});
