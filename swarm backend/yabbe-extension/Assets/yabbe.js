// Yet Another Bounding Box Extension (YABBE): draws SwarmUI's <bbox[x1,y1,x2,y2]:description> prompt tags straight over the Generate tab's image.
// The prompt is the only store: drawing writes tags into it, and typing tags into it moves the boxes.

/** One box, in fractions of the image from its top left, and what goes in it. */
class YabbeBox {
    constructor(x1, y1, x2, y2) {
        this.x1 = x1;
        this.y1 = y1;
        this.x2 = x2;
        this.y2 = y2;
        /** object, character or text. Only MOSS Image tells them apart; Ideogram has objects and text. */
        this.label = 'object';
        /** The words a text box writes. */
        this.text = '';
        /** #rrggbb colors, at most 5. */
        this.palette = [];
        this.caption = '';
    }

    clone() {
        return Object.assign(new YabbeBox(), this, { palette: [...this.palette] });
    }

    contains(x, y) {
        return x >= this.x1 && x <= this.x2 && y >= this.y1 && y <= this.y2;
    }

    /** Moves the box, as far as it can go without leaving the image. */
    shift(dx, dy) {
        dx = Math.max(-this.x1, Math.min(1 - this.x2, dx));
        dy = Math.max(-this.y1, Math.min(1 - this.y2, dy));
        this.x1 += dx;
        this.x2 += dx;
        this.y1 += dy;
        this.y2 += dy;
    }
}

/** Reads and writes the tags in the prompt. */
class YabbeTags {
    /** Where a JSON string that opens at `start` ends, or -1. */
    static stringEnd(text, start) {
        for (let i = start + 1; i < text.length; i++) {
            if (text[i] == '\\') {
                i++;
            }
            else if (text[i] == '"') {
                return i + 1;
            }
        }
        return -1;
    }

    /** The valid tags in a prompt, in order: [{start, end, box}]. Others are left alone. */
    static find(prompt) {
        let found = [];
        let pattern = /<bbox\[([^\]]*)\]:/gi;
        let match;
        while ((match = pattern.exec(prompt))) {
            let start = match.index, end = -1, depth = 0;
            for (let i = start; i < prompt.length; i++) {
                if (prompt[i] == '<') {
                    depth++;
                }
                else if (prompt[i] == '>' && --depth == 0) {
                    end = i + 1;
                    break;
                }
            }
            if (end == -1) {
                break;
            }
            pattern.lastIndex = end;
            let nums = match[1].split(',').map(v => parseFloat(v));
            if (nums.length != 4 || nums.some(v => !isFinite(v) || v < 0 || v > 1) || nums[0] >= nums[2] || nums[1] >= nums[3]) {
                continue;
            }
            let box = new YabbeBox(...nums);
            this.readMarks(prompt.substring(start + match[0].length, end - 1), box);
            found.push({ start: start, end: end, box: box });
        }
        return found;
    }

    /** The same marks as YabbeExtension.Marks reads on the server. */
    static readMarks(description, box) {
        let rest = description.trimStart();
        while (rest.startsWith('[')) {
            let low = rest.toLowerCase();
            if (low.startsWith('[character]') || low.startsWith('[object]')) {
                let close = rest.indexOf(']');
                box.label = low.substring(1, close);
                rest = rest.substring(close + 1);
            }
            else if (low.startsWith('[text ')) {
                let after = rest.substring(6).trimStart();
                let quoteEnd = after.startsWith('"') ? this.stringEnd(after, 0) : -1;
                if (quoteEnd == -1) {
                    break;
                }
                let words;
                try {
                    words = JSON.parse(after.substring(0, quoteEnd));
                }
                catch {
                    break;
                }
                after = after.substring(quoteEnd).trimStart();
                if (!after.startsWith(']')) {
                    break;
                }
                box.label = 'text';
                box.text = words;
                rest = after.substring(1);
            }
            else if (low.startsWith('[palette ')) {
                let close = rest.indexOf(']');
                if (close == -1) {
                    break;
                }
                let colors = rest.substring(9, close).split(' ').filter(c => c);
                if (colors.some(c => !/^#[0-9a-f]{6}$/i.test(c))) {
                    break;
                }
                box.palette = colors.map(c => c.toLowerCase());
                rest = rest.substring(close + 1);
            }
            else {
                break;
            }
            rest = rest.trimStart();
        }
        box.caption = rest.trim();
    }

    static coord(v) {
        return (Math.round(Math.min(1, Math.max(0, v)) * 1000) / 1000).toFixed(3);
    }

    /** A caption can't hold < or >, which would end the tag. */
    static cleanCaption(text) {
        return text.replace(/[<>]/g, '').replace(/\s*\n\s*/g, ' ');
    }

    static write(box) {
        let marks = '';
        if (box.label == 'character') {
            marks += '[character] ';
        }
        else if (box.label == 'text') {
            marks += `[text ${JSON.stringify(box.text).replaceAll('<', '\\u003c').replaceAll('>', '\\u003e')}] `;
        }
        if (box.palette.length > 0) {
            marks += `[palette ${box.palette.join(' ')}] `;
        }
        return `<bbox[${this.coord(box.x1)},${this.coord(box.y1)},${this.coord(box.x2)},${this.coord(box.y2)}]:${marks}${this.cleanCaption(box.caption).trim()}>`;
    }

    /** The prompt with its tags (`slots`, from find) replaced by `boxes` in order: extra boxes go at the end, one to a line, and
     * slots left over are taken out. */
    static apply(prompt, slots, boxes) {
        let out = '', at = 0;
        slots.forEach((slot, i) => {
            out += prompt.substring(at, slot.start);
            at = slot.end;
            if (i < boxes.length) {
                out += this.write(boxes[i]);
            }
            else {
                out = out.replace(/[ \t]*(\r?\n)?[ \t]*$/, '');
                if (out == '') {
                    at += prompt.substring(at).length - prompt.substring(at).trimStart().length;
                }
            }
        });
        out += prompt.substring(at);
        for (let i = slots.length; i < boxes.length; i++) {
            out = out.trimEnd();
            out += (out ? '\n' : '') + this.write(boxes[i]);
        }
        return out;
    }
}

/** Small stroke icons, drawn in the text color. */
const YabbeIcons = (() => {
    let svg = (body, size = 14) => `<svg viewBox="0 0 16 16" width="${size}" height="${size}" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${body}</svg>`;
    return {
        undo: svg('<path d="M5.5 3.5 2.5 6.5l3 3"/><path d="M2.5 6.5h7a4 4 0 0 1 0 8h-2"/>'),
        redo: svg('<path d="m10.5 3.5 3 3-3 3"/><path d="M13.5 6.5h-7a4 4 0 0 0 0 8h2"/>'),
        back: svg('<path d="M8 2.5v8M4.5 7 8 10.5 11.5 7M3 13.5h10"/>'),
        front: svg('<path d="M8 13.5v-8M4.5 9 8 5.5 11.5 9M3 2.5h10"/>'),
        copy: svg('<rect x="5.5" y="5.5" width="8" height="8" rx="1.5"/><path d="M10.5 3V2.5h-8v8H3"/>'),
        trash: svg('<path d="M2.5 4.5h11M6 4.5V3h4v1.5M4 4.5l.7 9h6.6l.7-9"/>'),
        object: svg('<rect x="2.5" y="2.5" width="11" height="11" rx="2"/>', 11),
        character: svg('<circle cx="8" cy="5" r="2.6"/><path d="M3 14c.6-3 2.6-4.5 5-4.5s4.4 1.5 5 4.5"/>', 11),
        text: svg('<path d="M3 4V2.5h10V4M8 2.5v11M6 13.5h4"/>', 11)
    };
})();

/** Black or white, whichever reads better on a #rrggbb color. */
function yabbeInk(hex) {
    let n = parseInt(hex.slice(1), 16);
    let [r, g, b] = [n >> 16, (n >> 8) & 255, n & 255].map(c => {
        c /= 255;
        return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
    });
    return 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.22 ? '#111' : '#fff';
}

/** The overlay, its toolbar and the box editor. */
class YabbeCanvas {
    static Colors = ['#4f9dff', '#ff6b6b', '#2fcf7a', '#f6c343', '#c46cf0', '#26c6c6', '#ff9f43', '#8e9aff'];

    static Handles = ['nw', 'n', 'ne', 'e', 'se', 's', 'sw', 'w'];

    constructor() {
        this.promptBox = getRequiredElementById('alt_prompt_textbox');
        this.area = getRequiredElementById('current_image');
        /** Compat class ID to bounding box format ID, from the server. */
        this.formats = {};
        /** Bounding box format ID to its name in the YABBE Box Format parameter. */
        this.labels = {};
        this.active = false;
        this.boxes = [];
        this.slots = [];
        this.selected = -1;
        this.undoStack = [];
        this.redoStack = [];
        /** The last change that made or joined an undo step, {group, time}, so that the next of its group can join it. */
        this.lastChange = null;
        /** The prompt as the canvas last wrote it. Any other prompt was typed or set elsewhere. */
        this.ownPrompt = null;
        /** The pointer action under way, or null. */
        this.drag = null;
        /** The box under the pointer, outlined to show a click would pick it. */
        this.hovered = -1;
        this.frame = null;
        /** Everything the overlay's placement depends on, to place it again only when that changes. */
        this.placedKey = null;
        this.lastPrompt = null;
        this.build();
        this.readPrompt();
        this.promptBox.addEventListener('input', () => this.readPrompt());
        this.promptBox.addEventListener('change', () => this.readPrompt());
        document.addEventListener('keydown', e => this.onKey(e), true);
        // The parameter list is rebuilt now and then, so listen on the document.
        document.addEventListener('change', e => {
            if (e.target.id == 'input_yabbeboxformat') {
                this.render(true);
            }
        });
        genericRequest('YabbeFormats', {}, data => {
            this.formats = data.formats;
            this.labels = data.labels;
            this.render();
        });
        let tick = () => {
            this.place();
            requestAnimationFrame(tick);
        };
        requestAnimationFrame(tick);
    }

    build() {
        this.root = createDiv('yabbe_root', 'yabbe-root');
        this.stage = createDiv(null, 'yabbe-stage');
        this.canvas = createDiv(null, 'yabbe-canvas');
        this.canvasLabel = createDiv(null, 'yabbe-canvas-label');
        this.canvas.append(this.canvasLabel);
        this.boxLayer = createDiv(null, 'yabbe-boxes');
        this.draft = createDiv(null, 'yabbe-draft');
        this.guideX = createDiv(null, 'yabbe-guide yabbe-guide-x');
        this.guideY = createDiv(null, 'yabbe-guide yabbe-guide-y');
        this.stage.append(this.canvas, this.boxLayer, this.draft, this.guideX, this.guideY);
        this.stage.addEventListener('pointerdown', e => this.onPointerDown(e));
        this.stage.addEventListener('pointermove', e => this.onPointerMove(e));
        this.stage.addEventListener('pointerup', e => this.onPointerUp(e));
        this.stage.addEventListener('pointercancel', e => this.onPointerUp(e));
        this.stage.addEventListener('dblclick', e => {
            e.stopPropagation();
            if (this.active && this.selected >= 0) {
                (this.boxes[this.selected].label == 'text' ? this.wordsInput : this.captionInput).focus();
            }
        });
        this.stage.addEventListener('pointerleave', () => {
            if (!this.drag && this.hovered >= 0) {
                this.boxLayer.children[this.hovered]?.classList.remove('yabbe-hovered');
                this.hovered = -1;
            }
        });

        this.toolbar = createDiv(null, 'yabbe-toolbar');
        this.toggleButton = this.button('yabbe-toggle', '', 'Draw bounding boxes over the image', () => this.setActive(!this.active));
        this.toggleButton.addEventListener('mouseenter', () => this.root.classList.add('yabbe-peek'));
        this.toggleButton.addEventListener('mouseleave', () => this.root.classList.remove('yabbe-peek'));
        this.undoButton = this.button('yabbe-tool yabbe-icon-button', YabbeIcons.undo, 'Undo (Ctrl+Z)', () => this.undo());
        this.redoButton = this.button('yabbe-tool yabbe-icon-button', YabbeIcons.redo, 'Redo (Ctrl+Shift+Z)', () => this.redo());
        this.clearButton = this.button('yabbe-tool', 'Clear', 'Remove every box from the prompt', () => this.change(() => {
            this.boxes = [];
            this.selected = -1;
        }));
        this.status = createDiv(null, 'yabbe-status');
        this.toolbar.append(this.status, this.undoButton, this.redoButton, this.clearButton, this.toggleButton);
        this.hint = createDiv(null, 'yabbe-hint');

        this.editor = this.buildEditor();
        this.root.append(this.stage, this.toolbar, this.hint);
        // outside the root, which clips to the image area, so it's never cut off
        document.body.append(this.root, this.editor);
    }

    button(cls, html, title, action) {
        let button = document.createElement('button');
        button.type = 'button';
        button.className = cls;
        button.innerHTML = html;
        button.title = title;
        button.addEventListener('click', e => {
            e.stopPropagation();
            action();
        });
        return button;
    }

    buildEditor() {
        let editor = createDiv(null, 'yabbe-editor');
        editor.innerHTML = `
            <div class="yabbe-editor-head">
                <span class="yabbe-editor-num"></span>
                <div class="yabbe-kinds" role="radiogroup">
                    <button type="button" data-kind="object" title="Anything that isn't a character or text">${YabbeIcons.object}Object</button>
                    <button type="button" data-kind="character" title="A person, creature or mascot">${YabbeIcons.character}Character</button>
                    <button type="button" data-kind="text" title="Words written in the image">${YabbeIcons.text}Text</button>
                </div>
            </div>
            <textarea class="yabbe-words" rows="1" placeholder="Words to write, exactly. Shift+Enter for a new line" spellcheck="false"></textarea>
            <textarea class="yabbe-caption" rows="2" placeholder="What's in this box"></textarea>
            <div class="yabbe-warn"></div>
            <div class="yabbe-editor-foot">
                <span class="yabbe-palette-label">Colors</span>
                <div class="yabbe-palette" title="Colors for this box, up to 5. Click one to remove it."></div>
                <span class="yabbe-spacer"></span>
            </div>`;
        this.kinds = editor.querySelector('.yabbe-kinds');
        this.wordsInput = editor.querySelector('.yabbe-words');
        this.captionInput = editor.querySelector('.yabbe-caption');
        this.warn = editor.querySelector('.yabbe-warn');
        this.paletteLabel = editor.querySelector('.yabbe-palette-label');
        this.paletteRow = editor.querySelector('.yabbe-palette');
        this.numLabel = editor.querySelector('.yabbe-editor-num');
        editor.querySelector('.yabbe-editor-head').append(this.button('yabbe-close', '&times;', 'Close (Esc)', () => this.select(-1)));
        this.backButton = this.button('', YabbeIcons.back, 'Send back: earlier in the prompt, behind later boxes', () => this.reorder(-1));
        this.frontButton = this.button('', YabbeIcons.front, 'Bring forward: later in the prompt, in front of earlier boxes', () => this.reorder(1));
        editor.querySelector('.yabbe-editor-foot').append(this.backButton, this.frontButton,
            this.button('', YabbeIcons.copy, 'Duplicate (Ctrl+D)', () => this.duplicate()),
            this.button('yabbe-delete', YabbeIcons.trash, 'Delete (Del)', () => this.remove()));
        editor.addEventListener('pointerdown', e => e.stopPropagation());
        for (let kind of this.kinds.querySelectorAll('button')) {
            kind.addEventListener('click', () => this.edit(box => {
                box.label = kind.dataset.kind;
            }));
        }
        this.wordsInput.addEventListener('input', () => {
            this.autoGrow(this.wordsInput);
            this.edit(box => {
                box.text = this.wordsInput.value;
            }, `words ${this.selected}`);
        });
        this.captionInput.addEventListener('input', () => {
            this.autoGrow(this.captionInput);
            this.edit(box => {
                box.caption = this.captionInput.value;
            }, `caption ${this.selected}`);
        });
        for (let input of [this.wordsInput, this.captionInput]) {
            input.addEventListener('keydown', e => {
                if (e.key == 'Enter' && !e.shiftKey) {
                    e.preventDefault();
                    this.select(-1);
                }
            });
        }
        return editor;
    }

    /** The format the YABBE Box Format parameter chose, null for the model's own. */
    chosenFormat() {
        let value = document.getElementById('input_yabbeboxformat')?.value;
        return value && value != 'default' ? value : null;
    }

    /** The format the boxes are written in, null if the model reads none and none was chosen. */
    format() {
        return this.chosenFormat() ?? this.formats[currentModelHelper.curCompatClass] ?? null;
    }

    isMoss() {
        return this.format() == 'moss-image-layout';
    }

    isIdeogram() {
        return this.format() == 'ideogram-4-caption';
    }

    colorOf(box, i) {
        return box.palette[0] || YabbeCanvas.Colors[i % YabbeCanvas.Colors.length];
    }

    // ---- the prompt ----

    readPrompt() {
        if (this.drag || this.promptBox.value == this.lastPrompt) {
            return;
        }
        this.lastPrompt = this.promptBox.value;
        if (this.lastPrompt != this.ownPrompt) {
            // typed or set elsewhere: undoing to an older prompt would throw that away
            this.undoStack = [];
            this.redoStack = [];
            this.lastChange = null;
            this.ownPrompt = null;
        }
        this.slots = YabbeTags.find(this.lastPrompt);
        this.boxes = this.slots.map(s => s.box);
        if (this.selected >= this.boxes.length) {
            this.selected = -1;
        }
        this.render();
    }

    writePrompt() {
        let prompt = YabbeTags.apply(this.promptBox.value, this.slots, this.boxes);
        if (prompt == this.promptBox.value) {
            return;
        }
        this.promptBox.value = prompt;
        this.lastPrompt = null;
        this.ownPrompt = prompt;
        triggerChangeFor(this.promptBox);
    }

    /** Runs a change to the boxes and writes it to the prompt, as an undo step. */
    change(action, group = null, within = Infinity) {
        let before = this.promptBox.value;
        action();
        this.writePrompt();
        this.commit(before, group, within);
        this.render();
    }

    /** Makes the step from `before` to the prompt now an undo step. A change of the same `group` as the one before it, within
     * `within` ms, joins that one's step instead: typing in one field of one box, or arrow presses close together. */
    commit(before, group = null, within = Infinity) {
        if (this.promptBox.value == before) {
            return;
        }
        let now = Date.now();
        if (!group || this.lastChange?.group != group || now - this.lastChange.time >= within) {
            this.undoStack.push(before);
            this.undoStack = this.undoStack.slice(-100);
            this.redoStack = [];
        }
        this.lastChange = { group: group, time: now };
    }

    /** Changes the selected box from the editor. */
    edit(action, group = null) {
        let box = this.boxes[this.selected];
        if (box) {
            this.change(() => action(box), group);
        }
    }

    restore(from, to) {
        if (from.length == 0) {
            return;
        }
        to.push(this.promptBox.value);
        this.promptBox.value = from.pop();
        this.lastPrompt = null;
        this.ownPrompt = this.promptBox.value;
        this.lastChange = null;
        // reads the prompt back through the change listener
        triggerChangeFor(this.promptBox);
    }

    undo() {
        this.restore(this.undoStack, this.redoStack);
    }

    redo() {
        this.restore(this.redoStack, this.undoStack);
    }

    // ---- actions ----

    setActive(active) {
        this.active = active;
        if (!active) {
            this.select(-1);
        }
        this.root.classList.toggle('yabbe-active', active);
        this.render();
    }

    select(i) {
        if (i != this.selected) {
            this.lastChange = null;
        }
        if (i < 0 && this.editor.contains(document.activeElement)) {
            document.activeElement.blur();
        }
        this.selected = i;
        this.render(true);
    }

    reorder(step) {
        let i = this.selected, j = i + step;
        if (i < 0 || j < 0 || j >= this.boxes.length) {
            return;
        }
        this.change(() => {
            [this.boxes[i], this.boxes[j]] = [this.boxes[j], this.boxes[i]];
            this.selected = j;
        });
    }

    duplicate() {
        let box = this.boxes[this.selected];
        if (!box) {
            return;
        }
        let copy = box.clone();
        copy.shift(0.03, 0.03);
        this.change(() => {
            this.boxes.splice(this.selected + 1, 0, copy);
            this.selected++;
        });
    }

    remove() {
        if (this.selected < 0) {
            return;
        }
        this.change(() => {
            this.boxes.splice(this.selected, 1);
            this.selected = -1;
        });
    }

    /** Moves the selected box by arrow keys. Presses close together are one undo step. */
    nudge(dx, dy) {
        let box = this.boxes[this.selected];
        this.change(() => box.shift(dx, dy), `nudge ${this.selected}`, 800);
    }

    onKey(e) {
        if (!this.active || !this.root.classList.contains('yabbe-shown')) {
            return;
        }
        let typing = e.target.closest && e.target.closest('input, textarea, select, [contenteditable="true"]');
        let ctrl = e.ctrlKey || e.metaKey;
        if (e.key == 'Escape' && (!typing || this.editor.contains(e.target))) {
            e.preventDefault();
            e.stopPropagation();
            if (this.selected >= 0) {
                this.select(-1);
            }
            else {
                this.setActive(false);
            }
            return;
        }
        if (typing) {
            return;
        }
        let handled = true;
        if (ctrl && e.key.toLowerCase() == 'z') {
            e.shiftKey ? this.redo() : this.undo();
        }
        else if (ctrl && e.key.toLowerCase() == 'y') {
            this.redo();
        }
        else if (ctrl && e.key.toLowerCase() == 'd') {
            this.duplicate();
        }
        else if ((e.key == 'Delete' || e.key == 'Backspace') && this.selected >= 0) {
            this.remove();
        }
        else if (e.key.startsWith('Arrow') && this.selected >= 0) {
            let step = e.shiftKey ? 0.01 : 0.001;
            this.nudge(e.key == 'ArrowLeft' ? -step : e.key == 'ArrowRight' ? step : 0, e.key == 'ArrowUp' ? -step : e.key == 'ArrowDown' ? step : 0);
        }
        else if (e.key == 'Tab' && this.boxes.length > 0) {
            this.select((this.selected + (e.shiftKey ? this.boxes.length - 1 : 1)) % this.boxes.length);
        }
        else {
            handled = false;
        }
        if (handled) {
            e.preventDefault();
            e.stopPropagation();
        }
    }

    // ---- pointer ----

    /** A pointer event's position in fractions of the frame. */
    point(e) {
        let r = this.stage.getBoundingClientRect();
        return [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height];
    }

    /** The box a click at (x, y) means: the smallest one there, so boxes inside a background box can be reached. */
    boxAt(x, y) {
        let best = -1, bestArea = Infinity;
        this.boxes.forEach((b, i) => {
            let area = (b.x2 - b.x1) * (b.y2 - b.y1);
            if (b.contains(x, y) && area < bestArea) {
                best = i;
                bestArea = area;
            }
        });
        return best;
    }

    /** The selected box moves under the pointer. Anywhere else a drag draws a new box, even over another box, and a click
     * selects the box there. */
    onPointerDown(e) {
        if (!this.active || e.button != 0) {
            return;
        }
        e.preventDefault();
        // preventDefault keeps the focus where it was, which would keep keys going to the editor's fields
        if (this.editor.contains(document.activeElement)) {
            document.activeElement.blur();
        }
        this.stage.setPointerCapture(e.pointerId);
        let [x, y] = this.point(e);
        let handle = e.target.dataset?.handle;
        let sel = this.boxes[this.selected];
        if (handle || sel?.contains(x, y)) {
            this.drag = { type: handle ? 'resize' : 'move', handle: handle, x: x, y: y, start: sel.clone(), before: this.promptBox.value, moved: false };
        }
        else {
            this.drag = { type: 'draw', x: x, y: y, moved: false, under: this.boxAt(x, y) };
        }
        this.root.classList.add('yabbe-dragging');
    }

    /** Shows what a press would do: the box it would pick, and the cursor for moving, resizing or drawing. */
    hover(e) {
        let [x, y] = this.point(e);
        let onSelected = !!this.boxes[this.selected]?.contains(x, y);
        let under = onSelected ? -1 : this.boxAt(x, y);
        this.stage.style.cursor = e.target.dataset?.handle ? '' : onSelected ? 'move' : under >= 0 ? 'pointer' : 'crosshair';
        if (under != this.hovered) {
            this.hovered = under;
            [...this.boxLayer.children].forEach((elem, i) => elem.classList.toggle('yabbe-hovered', i == under));
        }
    }

    /** Snaps an edge to the frame, its middle or another box's edges within 6 pixels, unless Alt is held. */
    snap(value, axis, e, skip) {
        if (e.altKey) {
            return [value, null];
        }
        let size = axis == 'x' ? this.frame.width : this.frame.height;
        let best = null, bestDist = 6 / size;
        let consider = t => {
            let d = Math.abs(t - value);
            if (d < bestDist) {
                best = t;
                bestDist = d;
            }
        };
        [0, 0.5, 1].forEach(consider);
        this.boxes.forEach((b, i) => {
            if (i != skip) {
                (axis == 'x' ? [b.x1, b.x2] : [b.y1, b.y2]).forEach(consider);
            }
        });
        return best === null ? [value, null] : [best, best];
    }

    /** Snaps a span of the selected box that starts at `start`: whichever of its two edges is nearer something. Returns the
     * new start and the guide to show. */
    snapSpan(start, size, axis, e) {
        let [a, guideA] = this.snap(start, axis, e, this.selected);
        if (guideA !== null) {
            return [a, guideA];
        }
        let [b, guideB] = this.snap(start + size, axis, e, this.selected);
        return guideB !== null ? [b - size, guideB] : [start, null];
    }

    onPointerMove(e) {
        if (!this.drag) {
            if (this.active) {
                this.hover(e);
            }
            return;
        }
        let d = this.drag;
        let [x, y] = this.point(e);
        x = Math.max(0, Math.min(1, x));
        y = Math.max(0, Math.min(1, y));
        if (!d.moved && Math.hypot((x - d.x) * this.frame.width, (y - d.y) * this.frame.height) < 3) {
            return;
        }
        if (!d.moved && d.type == 'draw' && this.selected >= 0) {
            this.select(-1);
        }
        d.moved = true;
        let gx = null, gy = null;
        if (d.type == 'draw') {
            [x, gx] = this.snap(x, 'x', e, -1);
            [y, gy] = this.snap(y, 'y', e, -1);
            if (e.shiftKey) {
                let side = Math.max(Math.abs(x - d.x) * this.frame.width, Math.abs(y - d.y) * this.frame.height);
                x = d.x + Math.sign(x - d.x || 1) * side / this.frame.width;
                y = d.y + Math.sign(y - d.y || 1) * side / this.frame.height;
                gx = gy = null;
            }
            d.rect = [Math.min(d.x, x), Math.min(d.y, y), Math.max(d.x, x), Math.max(d.y, y)].map(v => Math.max(0, Math.min(1, v)));
            this.showDraft(d.rect);
        }
        else if (d.type == 'move') {
            let s = d.start, w = s.x2 - s.x1, h = s.y2 - s.y1;
            let nx, ny;
            [nx, gx] = this.snapSpan(Math.max(0, Math.min(1 - w, s.x1 + x - d.x)), w, 'x', e);
            [ny, gy] = this.snapSpan(Math.max(0, Math.min(1 - h, s.y1 + y - d.y)), h, 'y', e);
            Object.assign(this.boxes[this.selected], { x1: nx, y1: ny, x2: nx + w, y2: ny + h });
        }
        else {
            let s = d.start, box = this.boxes[this.selected], hd = d.handle;
            let minW = 8 / this.frame.width, minH = 8 / this.frame.height;
            let r = { x1: s.x1, y1: s.y1, x2: s.x2, y2: s.y2 };
            if (hd.includes('w')) {
                [r.x1, gx] = this.snap(Math.min(s.x1 + x - d.x, s.x2 - minW), 'x', e, this.selected);
            }
            if (hd.includes('e')) {
                [r.x2, gx] = this.snap(Math.max(s.x2 + x - d.x, s.x1 + minW), 'x', e, this.selected);
            }
            if (hd.includes('n')) {
                [r.y1, gy] = this.snap(Math.min(s.y1 + y - d.y, s.y2 - minH), 'y', e, this.selected);
            }
            if (hd.includes('s')) {
                [r.y2, gy] = this.snap(Math.max(s.y2 + y - d.y, s.y1 + minH), 'y', e, this.selected);
            }
            for (let k of ['x1', 'y1', 'x2', 'y2']) {
                r[k] = Math.max(0, Math.min(1, r[k]));
            }
            Object.assign(box, r);
        }
        this.showGuides(gx, gy);
        if (d.type != 'draw') {
            this.render();
        }
    }

    onPointerUp(e) {
        let d = this.drag;
        if (!d) {
            return;
        }
        this.drag = null;
        this.root.classList.remove('yabbe-dragging');
        this.showGuides(null, null);
        this.draft.style.display = 'none';
        if (d.type == 'draw') {
            let r = d.rect;
            if (d.moved && r && (r[2] - r[0]) * this.frame.width >= 8 && (r[3] - r[1]) * this.frame.height >= 8) {
                this.change(() => {
                    this.boxes.push(new YabbeBox(...r));
                    this.selected = this.boxes.length - 1;
                });
                this.captionInput.focus();
            }
            else if (!d.moved) {
                // a click: picks the box under it, or nothing
                this.select(d.under);
            }
            return;
        }
        if (d.moved) {
            this.writePrompt();
            this.commit(d.before);
        }
        this.readPrompt();
        this.render();
    }

    showDraft(r) {
        let s = this.draft.style;
        s.display = 'block';
        s.left = `${r[0] * 100}%`;
        s.top = `${r[1] * 100}%`;
        s.width = `${(r[2] - r[0]) * 100}%`;
        s.height = `${(r[3] - r[1]) * 100}%`;
        let px = Math.round((r[2] - r[0]) * this.targetSize()[0]), py = Math.round((r[3] - r[1]) * this.targetSize()[1]);
        this.draft.dataset.size = `${px} × ${py}`;
    }

    showGuides(gx, gy) {
        this.guideX.style.display = gx === null ? 'none' : 'block';
        this.guideX.style.left = `${gx * 100}%`;
        this.guideY.style.display = gy === null ? 'none' : 'block';
        this.guideY.style.top = `${gy * 100}%`;
    }

    // ---- drawing ----

    /** The size the next image will be, from the Width and Height parameters. */
    targetSize() {
        let w = parseInt(document.getElementById('input_width')?.value) || 1024;
        let h = parseInt(document.getElementById('input_height')?.value) || 1024;
        return [w, h];
    }

    /** The image being shown, if it has the shape being made, so the boxes can be drawn on it. */
    matchingImage() {
        let img = document.getElementById('current_image_img');
        let [tw, th] = this.targetSize();
        if (img && img.tagName == 'IMG' && img.naturalWidth > 0 && img.isConnected && Math.abs(img.naturalWidth / img.naturalHeight - tw / th) < 0.01) {
            return img;
        }
        return null;
    }

    /** Keeps the overlay over the image area. Drawing, the frame fills the area with the image behind it; peeking, it lies
     * over SwarmUI's own image. */
    place() {
        let area = this.area.getBoundingClientRect();
        let shown = this.area.offsetParent !== null && area.width > 40 && area.height > 40 && !document.querySelector('.modal.show');
        this.root.classList.toggle('yabbe-shown', shown);
        if (!shown) {
            this.editor.classList.remove('yabbe-editor-shown');
            return;
        }
        let [tw, th] = this.targetSize();
        let img = this.matchingImage();
        let inner = { left: area.left + this.area.clientLeft, top: area.top + this.area.clientTop, width: this.area.clientWidth, height: this.area.clientHeight };
        let frame = null, backdrop = '';
        if (!this.active && img) {
            let r = img.getBoundingClientRect();
            let scale = Math.min(r.width / img.naturalWidth, r.height / img.naturalHeight);
            frame = { left: r.left, top: r.top, width: img.naturalWidth * scale, height: img.naturalHeight * scale };
        }
        else {
            // room for the toolbar above and the hint below
            let pad = 10, bar = this.active ? this.toolbar.offsetHeight + 8 : 0, foot = this.active ? this.hint.offsetHeight + 6 : 0;
            let w = inner.width - pad * 2, h = inner.height - bar - foot - pad * 2;
            let scale = Math.max(0.01, Math.min(w / tw, h / th));
            frame = { left: inner.left + pad + (w - tw * scale) / 2, top: inner.top + bar + pad + (h - th * scale) / 2, width: tw * scale, height: th * scale };
            backdrop = img ? img.src : '';
        }
        let key = [inner.left, inner.top, inner.width, inner.height, frame.left, frame.top, frame.width, frame.height, backdrop, tw, th, this.active, currentModelHelper.curArch].join();
        if (key == this.placedKey) {
            return;
        }
        this.placedKey = key;
        this.frame = frame;
        Object.assign(this.root.style, { left: `${inner.left}px`, top: `${inner.top}px`, width: `${inner.width}px`, height: `${inner.height}px` });
        Object.assign(this.stage.style, { left: `${frame.left - inner.left}px`, top: `${frame.top - inner.top}px`, width: `${frame.width}px`, height: `${frame.height}px` });
        this.canvas.style.backgroundImage = backdrop ? `url("${backdrop.replaceAll('"', '%22')}")` : '';
        this.canvas.classList.toggle('yabbe-canvas-empty', !backdrop && !(!this.active && img));
        this.canvasLabel.textContent = `${tw} × ${th}`;
        this.render();
    }

    render(rebuildEditor = false) {
        if (!this.frame) {
            return;
        }
        let count = this.boxes.length;
        let format = this.format(), chosen = this.chosenFormat(), formatName = this.labels[format] ?? format;
        let noFormat = "SwarmUI doesn't know this model reads boxes. If it does, choose a YABBE Box Format for it.";
        this.toggleButton.innerHTML = this.active ? '&#x2713; Done' : `<span class="yabbe-icon"></span>Boxes${count ? ` <b>${count}</b>` : ''}`;
        this.toggleButton.classList.toggle('yabbe-toggle-on', this.active);
        this.toggleButton.classList.toggle('yabbe-toggle-has', count > 0);
        this.toggleButton.classList.toggle('yabbe-toggle-warn', count > 0 && !format);
        this.toggleButton.title = count > 0 && !format ? noFormat
            : this.active ? 'Stop drawing (Esc)' : 'Draw bounding boxes over the image';
        this.undoButton.disabled = this.undoStack.length == 0;
        this.redoButton.disabled = this.redoStack.length == 0;
        this.clearButton.disabled = count == 0;
        let model = currentModelHelper.curArch ? (modelsHelpers.modelClasses[currentModelHelper.curArch]?.name ?? currentModelHelper.curArch) : 'No model';
        this.status.innerHTML = '';
        this.status.append(Object.assign(document.createElement('b'), { textContent: 'YABBE' }),
            ` ${count} box${count == 1 ? '' : 'es'} · ${this.targetSize().join(' × ')} · `,
            Object.assign(document.createElement('span'), { textContent: !format ? `${model} doesn't read boxes` : chosen ? `${model} · ${formatName}` : model, className: format ? '' : 'yabbe-warn-text' }));
        this.status.title = !format ? noFormat : chosen ? `The boxes are written as ${formatName}, the chosen YABBE Box Format.` : `${model} reads the boxes as ${formatName}.`;
        this.hint.textContent = count == 0 ? 'Drag on the image to draw a box. Put the background first, then what stands in front of it.'
            : this.selected >= 0 ? 'Drag the box to move it · Arrows nudge · Del removes · Ctrl+D duplicates · Esc deselects'
            : 'Drag to draw, even inside a box · Click a box to pick it · Shift: square · Alt: no snapping · Esc when done';
        this.root.classList.toggle('yabbe-has', count > 0);
        this.boxLayer.classList.toggle('yabbe-has-selection', this.selected >= 0 && this.active);
        while (this.boxLayer.children.length > count) {
            this.boxLayer.lastChild.remove();
        }
        while (this.boxLayer.children.length < count) {
            let elem = createDiv(null, 'yabbe-box');
            elem.innerHTML = `<div class="yabbe-chip"><span class="yabbe-num"></span><span class="yabbe-kind"></span><span class="yabbe-label"></span></div>`
                + YabbeCanvas.Handles.map(h => `<div class="yabbe-handle yabbe-handle-${h}" data-handle="${h}"></div>`).join('');
            this.boxLayer.append(elem);
        }
        this.boxes.forEach((box, i) => {
            let elem = this.boxLayer.children[i];
            let color = this.colorOf(box, i);
            elem.dataset.index = i;
            elem.classList.toggle('yabbe-selected', i == this.selected);
            elem.classList.toggle('yabbe-empty', !box.caption.trim() && !(box.label == 'text' && box.text));
            Object.assign(elem.style, { left: `${box.x1 * 100}%`, top: `${box.y1 * 100}%`, width: `${(box.x2 - box.x1) * 100}%`, height: `${(box.y2 - box.y1) * 100}%` });
            elem.style.setProperty('--yabbe-color', color);
            elem.style.setProperty('--yabbe-ink', yabbeInk(color));
            elem.querySelector('.yabbe-num').textContent = i + 1;
            let kind = elem.querySelector('.yabbe-kind');
            if (kind.dataset.label != box.label) {
                kind.dataset.label = box.label;
                kind.innerHTML = box.label == 'object' ? '' : YabbeIcons[box.label];
            }
            let label = box.label == 'text' && box.text ? `\u201c${box.text.replaceAll('\n', ' ')}\u201d ${box.caption}` : box.caption;
            elem.querySelector('.yabbe-label').textContent = label.trim() || 'no description';
        });
        this.renderEditor(rebuildEditor);
    }

    renderEditor(rebuild) {
        let box = this.boxes[this.selected];
        let show = this.active && box && !this.drag;
        this.editor.classList.toggle('yabbe-editor-shown', !!show);
        if (!show) {
            return;
        }
        let moss = this.isMoss(), ideogram = this.isIdeogram(), rich = moss || ideogram;
        this.numLabel.textContent = this.selected + 1;
        this.numLabel.style.background = this.colorOf(box, this.selected);
        this.numLabel.style.color = yabbeInk(this.colorOf(box, this.selected));
        this.kinds.style.display = rich || box.label != 'object' ? '' : 'none';
        for (let kind of this.kinds.querySelectorAll('button')) {
            kind.classList.toggle('yabbe-kind-on', kind.dataset.kind == box.label);
            // Ideogram has no characters: the button stays only for a box that is one, to turn it into another kind
            kind.style.display = ideogram && kind.dataset.kind == 'character' && box.label != 'character' ? 'none' : '';
        }
        this.wordsInput.style.display = box.label == 'text' ? '' : 'none';
        this.captionInput.placeholder = box.label == 'text' ? 'How the words look: lettering, color, surface' : box.label == 'character' ? 'Who this is and how they look' : "What's in this box";
        if (rebuild || document.activeElement != this.wordsInput) {
            this.wordsInput.value = box.text;
        }
        if (rebuild || document.activeElement != this.captionInput) {
            this.captionInput.value = box.caption;
        }
        // after the editor is shown, so the heights are real
        this.autoGrow(this.wordsInput);
        this.autoGrow(this.captionInput);
        let warnings = [];
        if (/[<>]/.test(box.caption)) {
            warnings.push('< and > are left out of the prompt.');
        }
        if (box.label == 'text' && !box.text) {
            warnings.push('A text box needs the words to write.');
        }
        if (!rich && (box.label != 'object' || box.palette.length > 0)) {
            warnings.push('Only MOSS Image and Ideogram read text and colors, and only MOSS Image characters. Other models refuse them.');
        }
        if (ideogram && box.label == 'character') {
            warnings.push("Ideogram has no character boxes: make this an object.");
        }
        this.warn.textContent = warnings.join(' ');
        this.warn.style.display = warnings.length ? '' : 'none';
        this.renderPalette(box, rich);
        this.backButton.disabled = this.selected == 0;
        this.frontButton.disabled = this.selected == this.boxes.length - 1;
        this.positionEditor(box);
    }

    renderPalette(box, moss) {
        this.paletteRow.style.display = moss || box.palette.length > 0 ? '' : 'none';
        this.paletteLabel.style.display = this.paletteRow.style.display;
        this.paletteRow.innerHTML = '';
        box.palette.forEach((color, i) => {
            let swatch = document.createElement('button');
            swatch.type = 'button';
            swatch.className = 'yabbe-swatch';
            swatch.style.background = color;
            swatch.title = `${color}: click to remove`;
            swatch.addEventListener('click', () => this.edit(b => b.palette.splice(i, 1)));
            this.paletteRow.append(swatch);
        });
        if (box.palette.length < 5) {
            let add = document.createElement('label');
            add.className = 'yabbe-swatch yabbe-swatch-add';
            add.title = 'Add a color';
            add.innerHTML = '+<input type="color">';
            let input = add.querySelector('input');
            input.value = box.palette.at(-1) || '#808080';
            input.addEventListener('change', () => this.edit(b => b.palette.push(input.value.toLowerCase())));
            this.paletteRow.append(add);
        }
    }

    autoGrow(input) {
        input.style.height = 'auto';
        input.style.height = `${Math.min(160, input.scrollHeight + 2)}px`;
    }

    /** Puts the editor where it covers neither the box nor the rest of the page: beside the box, then under or over it,
     * inside the image area if it fits there, else anywhere in the window. */
    positionEditor(box) {
        let w = this.editor.offsetWidth, h = this.editor.offsetHeight, gap = 10;
        let f = this.frame, area = this.root.getBoundingClientRect();
        let b = { left: f.left + box.x1 * f.width, top: f.top + box.y1 * f.height, right: f.left + box.x2 * f.width, bottom: f.top + box.y2 * f.height };
        let candidates = [
            [b.right + gap, b.top], [b.left - w - gap, b.top],
            [b.left, b.bottom + gap], [b.left, b.top - h - gap]
        ];
        let fits = (r, [x, y]) => x >= r.left + 4 && y >= r.top + 4 && x + w <= r.right - 4 && y + h <= r.bottom - 4;
        let view = { left: 0, top: 0, right: window.innerWidth, bottom: window.innerHeight };
        let clampY = ([x, y], r) => [x, Math.max(r.top + 4, Math.min(r.bottom - h - 4, y))];
        // beside the box may slide up or down to fit; under and over it may slide sideways
        let place = candidates.map((c, i) => i < 2 ? clampY(c, area) : [Math.max(area.left + 4, Math.min(area.right - w - 4, c[0])), c[1]]).find(c => fits(area, c))
            ?? candidates.map(c => clampY(c, view)).find(c => fits(view, c))
            ?? [Math.max(4, Math.min(view.right - w - 4, b.left)), Math.max(4, Math.min(view.bottom - h - 4, b.bottom + gap))];
        this.editor.style.left = `${place[0]}px`;
        this.editor.style.top = `${place[1]}px`;
    }
}

let yabbe = null;
sessionReadyCallbacks.push(() => {
    yabbe = new YabbeCanvas();
});
