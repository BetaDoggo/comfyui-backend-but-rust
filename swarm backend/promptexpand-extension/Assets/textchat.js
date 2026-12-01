// The Text Chat tab: a plain chat with a text model on the comfy-rust backend. The chat lives in the page alone.

class TextChat {
    constructor() {
        /** The chat so far, as { role, content } with a reply's note. */
        this.turns = [];
        /** Stops the reply being waited for, or null. */
        this.running = null;
        let elem = id => getRequiredElementById(`textchat_${id}`);
        this.model = elem('model');
        this.system = elem('system');
        this.temperature = elem('temperature');
        this.maxTokens = elem('max_tokens');
        this.seed = elem('seed');
        this.log = elem('log');
        this.box = elem('box');
        this.sendButton = elem('send');
        this.againButton = elem('again');
        this.clearButton = elem('clear');
        this.status = elem('status');
        this.thinking = [];
        this.thinkingBox = elem('thinking');
        this.setThinking = PromptExpandServer.thinkingBox(this.thinkingBox, 'promptexpand_chat_thinking');
        this.setThinking(false);
        this.model.onchange = () => {
            localStorage.setItem('promptexpand_chat_model', this.model.value);
            this.setThinking(this.thinking.includes(this.model.value));
        };
        this.sendButton.onclick = () => this.running ? this.running.abort() : this.send();
        this.againButton.onclick = () => this.again();
        this.clearButton.onclick = () => {
            this.turns = [];
            this.status.innerText = '';
            this.render(this.turns);
        };
        this.box.addEventListener('keydown', e => {
            if (e.key == 'Enter' && !e.shiftKey && !e.isComposing) {
                e.preventDefault();
                if (!this.running) {
                    this.send();
                }
            }
        });
        this.render(this.turns);
        let tab = getRequiredElementById('maintab_textchat');
        tab.addEventListener('shown.bs.tab', () => this.loadModels());
        if (tab.classList.contains('active')) {
            this.loadModels();
        }
    }

    async loadModels() {
        try {
            let [models, chosen, thinking] = await PromptExpandServer.models('promptexpand_chat_model');
            this.model.replaceChildren(...models.map(m => new Option(m, m, false, m == chosen)));
            this.thinking = thinking;
            this.setThinking(thinking.includes(chosen));
            this.status.innerText = '';
        }
        catch (e) {
            this.status.innerText = e.message;
        }
    }

    /** Shows the chat, with a line for the reply being waited for. */
    render(turns) {
        this.log.replaceChildren(...turns.map(t => this.bubble(t.role, t.content, t.note)));
        if (this.running) {
            this.log.append(this.bubble('assistant', '...', ''));
        }
        this.log.scrollTop = this.log.scrollHeight;
        this.sendButton.innerText = this.running ? 'Stop' : 'Send';
        this.clearButton.disabled = this.running != null;
        this.againButton.disabled = this.running != null || turns.length == 0;
    }

    bubble(role, text, note) {
        let div = createDiv(null, `textchat-turn textchat-${role}`);
        let body = createDiv(null, 'textchat-text');
        body.textContent = text;
        div.append(body);
        if (note) {
            let line = createDiv(null, 'textchat-note');
            line.textContent = note;
            div.append(line);
        }
        return div;
    }

    async send() {
        let text = this.box.value.trim();
        if (!text) {
            return;
        }
        this.box.value = '';
        if (!await this.reply([...this.turns, { role: 'user', content: text }]) && !this.box.value) {
            this.box.value = text;
        }
    }

    async again() {
        await this.reply(this.turns.slice(0, -1));
    }

    request(turns, model, canThink) {
        let messages = turns.map(t => ({ role: t.role, content: t.content }));
        let system = this.system.value.trim();
        if (system) {
            messages.unshift({ role: 'system', content: system });
        }
        let request = { model: model, messages: messages };
        for (let [key, input] of [['temperature', this.temperature], ['max_tokens', this.maxTokens], ['seed', this.seed]]) {
            // a number box is also empty when it holds something else
            if (input.validity.badInput) {
                throw new Error(`The ${key.replace('_', ' ')} isn't a number.`);
            }
            if (input.value != '') {
                request[key] = Number(input.value);
            }
        }
        if (canThink && this.thinkingBox.checked) {
            PromptExpandServer.think(request);
        }
        return request;
    }

    /** Adds a reply to turns, which become the chat. False, with the chat as it was, if there is none. */
    async reply(turns) {
        let abort = new AbortController();
        this.running = abort;
        this.status.innerText = '';
        this.render(turns);
        try {
            let [_, model, thinking] = await PromptExpandServer.models('promptexpand_chat_model');
            let start = Date.now();
            let reply = await PromptExpandServer.write(this.request(turns, model, thinking.includes(model)), abort.signal);
            let seconds = (Date.now() - start) / 1000;
            let note = `${model}: ${reply.prompt_tokens} tokens read, ${reply.tokens} written, ${seconds.toFixed(1)} s${reply.cut_off ? '. Cut off at the longest reply.' : ''}`;
            this.turns = [...turns, { role: 'assistant', content: reply.text, note: note }];
            return true;
        }
        catch (e) {
            this.status.innerText = abort.signal.aborted ? 'Stopped.' : e.message;
            return false;
        }
        finally {
            this.running = null;
            this.render(this.turns);
        }
    }
}

let textChat = null;
sessionReadyCallbacks.push(() => {
    // a user may lack the tab's permission
    if (document.getElementById('maintab_textchat')) {
        textChat = new TextChat();
    }
});
