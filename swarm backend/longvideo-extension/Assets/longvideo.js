// The Long Video tab: a row of sections, each a MiniMax H3 clip that continues the one before it.

/** The project: plain data, saved as JSON, and the rules about it. Nothing here touches the page. */
class LongVideoProject {
    static MinFrames = 5;
    static MaxFrames = 362;
    /** The reference pictures MiniMax H3 takes. */
    static MaxPictures = 9;

    /** SwarmUI's aspect ratios, as sizes for a side length of 512. They must match its params.js. */
    static Aspects = {
        '1:1': [512, 512],
        '4:3': [576, 448],
        '3:2': [608, 416],
        '8:5': [608, 384],
        '16:9': [672, 384],
        '21:9': [768, 320],
        '3:4': [448, 576],
        '2:3': [416, 608],
        '5:8': [384, 608],
        '9:16': [384, 672],
        '9:21': [320, 768]
    };

    /** What sizes are rounded to for MiniMax H3's video, which takes no others. */
    static VideoPrecision = 32;

    /** Its widest ratios stay within the 8192 a width or height can be. */
    static MaxSide = 4096;

    constructor(data = null) {
        Object.assign(this, LongVideoProject.clean(data ?? {}));
    }

    static newId() {
        return `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 8)}`;
    }

    /** Clip lengths MiniMax H3 makes: 17k + 5 frames. */
    static lengths(max = LongVideoProject.MaxFrames) {
        let list = [];
        for (let f = LongVideoProject.MinFrames; f <= max; f += 17) {
            list.push(f);
        }
        return list;
    }

    static alignDown(frames) {
        return frames < LongVideoProject.MinFrames ? 0 : Math.floor((frames - LongVideoProject.MinFrames) / 17) * 17 + LongVideoProject.MinFrames;
    }

    static defaultVideo() {
        return { steps: 4, sampler: 'res_multistep', scheduler: 'simple', cfg: 1, aspect: '3:2', side: 640, width: 768, height: 512, frames: 124, seed: -1 };
    }

    static defaultImage() {
        return { steps: 20, sampler: '', scheduler: '', cfg: 4, aspect: '1:1', side: 1024, width: 1024, height: 1024, seed: -1 };
    }

    /** The width and height SwarmUI makes of an aspect ratio and a side length. */
    static size(aspect, side, precision) {
        return LongVideoProject.Aspects[aspect].map(v => Math.max(precision, Math.round(v * side / 512 / precision) * precision));
    }

    /** The aspect ratio and side length that make a size, or 'Custom' and the nearest side length. */
    static aspectOf(width, height) {
        let near = Math.max(64, Math.round(Math.sqrt(width * height) / 32) * 32);
        let off = a => Math.abs(Math.log(LongVideoProject.Aspects[a][0] / LongVideoProject.Aspects[a][1] * height / width));
        for (let aspect of Object.keys(LongVideoProject.Aspects).sort((a, b) => off(a) - off(b))) {
            for (let by of [0, 32, -32, 64, -64, 96, -96, 128, -128]) {
                for (let precision of [LongVideoProject.VideoPrecision, 16]) {
                    let [w, h] = LongVideoProject.size(aspect, near + by, precision);
                    if (w == width && h == height) {
                        return { aspect: aspect, side: near + by };
                    }
                }
            }
        }
        return { aspect: 'Custom', side: near };
    }

    /** Sets the width and height a section's aspect ratio and side length make. Custom ones stay. */
    static applySide(params, precision) {
        if (params.aspect != 'Custom') {
            [params.width, params.height] = LongVideoProject.size(params.aspect, params.side, precision);
        }
    }

    static newSection(like = null) {
        return {
            id: LongVideoProject.newId(),
            mode: 'video',
            prompt: '',
            video: { ...LongVideoProject.defaultVideo(), ...(like ? like.video : {}), seed: -1 },
            image: { ...LongVideoProject.defaultImage(), ...(like ? like.image : {}), seed: -1 },
            overlap: like ? like.overlap : 22,
            start_frame: like ? like.start_frame : false,
            include: true,
            images: [],
            takes: [],
            selected: null
        };
    }

    /** Whatever was loaded, as a complete project. Throws when it isn't one. */
    static clean(data) {
        function fail() {
            throw new Error('That file isn\'t a Long Video project.');
        }
        if (typeof data != 'object' || data == null || (data.format && data.format != 'longvideo')) {
            fail();
        }
        if (data.version > 1) {
            throw new Error('That project was saved by a newer version of the Long Video tab.');
        }
        let text = (v, or = '') => typeof v == 'string' ? v : or;
        let number = (v, or, min, max) => typeof v == 'number' && isFinite(v) ? Math.min(max, Math.max(min, v)) : or;
        let isPath = v => typeof v == 'string' && /^(View|Output|LongVideoFile)\//.test(v) && !v.includes('..');
        let list = v => Array.isArray(v) ? v.filter(x => typeof x == 'object' && x != null) : [];
        let params = (v, or) => {
            v = typeof v == 'object' && v != null ? v : {};
            let result = {
                steps: Math.round(number(v.steps, or.steps, 1, 500)),
                sampler: text(v.sampler, or.sampler),
                scheduler: text(v.scheduler, or.scheduler),
                cfg: number(v.cfg, or.cfg, 0, 100),
                width: Math.round(number(v.width, or.width, 64, 8192)),
                height: Math.round(number(v.height, or.height, 64, 8192)),
                seed: Math.round(number(v.seed, -1, -1, Number.MAX_SAFE_INTEGER))
            };
            // projects from before sections had an aspect ratio have only the size
            let found = LongVideoProject.aspectOf(result.width, result.height);
            result.aspect = v.aspect == 'Custom' || Object.hasOwn(LongVideoProject.Aspects, text(v.aspect)) ? v.aspect : found.aspect;
            result.side = Math.round(number(v.side, found.side, 64, LongVideoProject.MaxSide));
            // a project written by hand or by an LLM may give only the aspect ratio and side length
            if (result.aspect != 'Custom' && (typeof v.width != 'number' || typeof v.height != 'number')) {
                [result.width, result.height] = LongVideoProject.size(result.aspect, result.side, LongVideoProject.VideoPrecision);
            }
            if (or.frames) {
                result.frames = LongVideoProject.alignDown(number(v.frames, or.frames, LongVideoProject.MinFrames, LongVideoProject.MaxFrames));
            }
            return result;
        };
        let loras = v => list(v).filter(l => text(l.name)).map(l => ({ name: l.name, weight: number(l.weight, 1, -20, 20) }));
        let settings = typeof data.settings == 'object' && data.settings != null ? data.settings : {};
        let sections = list(data.sections).map(s => {
            let takes = list(s.takes).filter(t => isPath(t.path)).map(t => ({
                id: text(t.id) || LongVideoProject.newId(),
                path: t.path,
                kind: t.kind == 'image' ? 'image' : 'video',
                seed: number(t.seed, -1, -1, Number.MAX_SAFE_INTEGER),
                width: number(t.width, 0, 0, 1e6),
                height: number(t.height, 0, 0, 1e6),
                frames: number(t.frames, 0, 0, 1e9),
                overlap: number(t.overlap, 0, 0, 1e9),
                uploaded: t.uploaded === true,
                gen_ms: number(t.gen_ms, -1, -1, 1e12),
                total_ms: number(t.total_ms, -1, -1, 1e12),
                has_sound: t.has_sound !== false,
                brightness: number(t.brightness, null, -255, 255),
                brightness_typical: t.brightness_typical === true,
                basis: text(t.basis) || null,
                anchor: text(t.anchor) || null
            }));
            return {
                id: text(s.id) || LongVideoProject.newId(),
                mode: s.mode == 'image' ? 'image' : 'video',
                prompt: text(s.prompt),
                video: params(s.video, LongVideoProject.defaultVideo()),
                image: params(s.image, LongVideoProject.defaultImage()),
                overlap: LongVideoProject.alignDown(number(s.overlap, 22, 0, LongVideoProject.MaxFrames)),
                start_frame: s.start_frame === true,
                include: s.include !== false,
                images: list(s.images).filter(m => isPath(m.path)).map(m => ({ path: m.path })),
                takes: takes,
                selected: takes.some(t => t.id == s.selected) ? s.selected : (takes.length ? takes[takes.length - 1].id : null)
            };
        });
        if (sections.length == 0) {
            if (data.format) {
                fail();
            }
            sections = [LongVideoProject.newSection()];
        }
        return {
            format: 'longvideo',
            version: 1,
            name: text(data.name).trim().slice(0, 60) || 'Untitled',
            settings: {
                video_model: text(settings.video_model),
                video_loras: loras(settings.video_loras),
                image_model: text(settings.image_model),
                image_loras: loras(settings.image_loras),
                anchor: settings.anchor !== false,
                match_brightness: settings.match_brightness !== false,
                sound: settings.sound === true,
                pass_sound: settings.pass_sound === true,
                blend_sound: settings.blend_sound === true
            },
            sections: sections,
            focused: sections.some(s => s.id == data.focused) ? data.focused : sections[0].id,
            outputs: list(data.outputs).filter(o => isPath(o.path)).map(o => ({ path: o.path, key: text(o.key), width: number(o.width, 0, 0, 1e6), height: number(o.height, 0, 0, 1e6), frames: number(o.frames, 0, 0, 1e9) }))
        };
    }

    /** A project an LLM wrote, from its reply: the JSON object in it. The current project's settings stay where it gives none,
     * and sections without their own steps, sampler, scheduler or CFG get the video model's. Throws when there is none. */
    static fromText(text, current) {
        let start = text.indexOf('{'), end = text.lastIndexOf('}');
        if (start < 0 || end < start) {
            throw new Error('There is no project in that text. It needs a JSON object.');
        }
        let data;
        try {
            data = JSON.parse(text.slice(start, end + 1));
        }
        catch (e) {
            throw new Error(`That isn't valid JSON: ${e.message}`);
        }
        if (typeof data != 'object' || data == null || !Array.isArray(data.sections) || !data.sections.some(s => typeof s == 'object' && s != null)) {
            throw new Error('That project has no sections.');
        }
        let given = typeof data.settings == 'object' && data.settings != null ? data.settings : {};
        let project = new LongVideoProject({ ...data, settings: { ...current.settings, ...given } });
        let family = project.family();
        data.sections.filter(s => typeof s == 'object' && s != null).forEach((s, i) => {
            for (let key of Object.keys(family)) {
                if (typeof s.video?.[key] != (key == 'cfg' || key == 'steps' ? 'number' : 'string')) {
                    project.sections[i].video[key] = family[key];
                }
            }
        });
        return project;
    }

    /** What an LLM needs to write a project: the format, then the current project. */
    instructions() {
        let lengths = LongVideoProject.lengths().map(f => `${f} (${(f / 24).toFixed(1)} s)`).join(', ');
        return `Write a project for SwarmUI's Long Video tab, as one JSON object in a code block. The tab makes a long video in sections with MiniMax H3, a model that makes video with sound from a prompt. Each section is a clip, and each continues the one before it. The clips are joined in order.

The shape, with every field a section can have:

{
  "format": "longvideo",
  "version": 1,
  "name": "Lighthouse",
  "sections": [
    { "mode": "video", "prompt": "...", "video": { "frames": 124, "aspect": "16:9", "side": 640 } },
    { "prompt": "...", "video": { "frames": 124, "aspect": "16:9", "side": 640 }, "overlap": 22, "start_frame": true }
  ]
}

- frames: the clip's length, at 24 frames a second. H3 makes only these: ${lengths}. Others are rounded down to one of them.
- overlap, for every section but the first: how many frames of the end of the previous clip the section gets as a reference video, from the same list, or 0. A longer one follows the motion better but runs slower. 22 is usual.
- start_frame, for every section but the first: true makes the section start on the previous clip's last frame, so there is no cut. Use it unless a cut is wanted.
- aspect is one of ${Object.keys(LongVideoProject.Aspects).join(', ')}. side is the side length in pixels: 512 to 960 suits video. Give every section the same size: the joined video takes the first clip's.
- mode "image" on the first section makes a still picture with an image model instead of a clip, sized by "image": { "aspect": "16:9", "side": 1024 }. It isn't in the joined video: it sets the look of the sections after it, which get it as <Picture 1>. Only use it if asked, since it needs an image model chosen in the tab.
- Leave out "settings", "steps", "sampler", "scheduler", "cfg" and "seed": the tab's models set them. If you change the project below, keep each section's "id", "takes" and "selected" as they are, and the project's "outputs".

Writing the prompts

They follow MiniMax's own guides for H3, which you can read for more: https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md for a clip made from text alone, and https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md for one made with references. A prompt is one JSON string, with a blank line (\\n\\n) between its parts. Write in English, apart from speech and text seen on screen, which stay in their own language.

A section made from its prompt alone (the first, or one with overlap 0) has three parts, each starting with its name:

integrated_multimodal_description: [Shot 1] then the style and the opening composition (live-action, cinematic, 2D-animated, 3D CG, claymation, watercolor, vintage film...), then everything seen and heard, in time order: the people and things, what they do, the camera, and any speech or singing.
overall_soundscape: one to four sentences of ambience, the sounds of actions, and non-verbal sounds such as breathing or laughter. No speech or music.
non_diegetic_music: one to three sentences on the score only the audience hears: instruments, tempo and dynamics, not mood words. N/A if there is none. Music the people in the scene can hear goes in the description.

A section that continues another has the end of the previous clip as <Video 1> and six parts:

subject_definitions: one line for each person, animal, thing or place that has to stay the same, as "<Subject 1> is the lighthouse keeper from <Video 1>, an older man with a grey beard and a yellow raincoat." In the description, call it <Subject 1> again rather than describing it anew.
summary: starts with the task, [video continuation], then a sentence on what happens in the new clip.
retention_analysis: what is kept from each reference, as "<Video 1>: partially_preserved - the keeper, the lighthouse and the stormy dusk carry on from its end." The markers are fully_preserved, partially_preserved, attribute_transfer and weak_reference.
detailed_description: one or two sentences of style, then [Shot 1] and the clip in the same detail as above, starting from where <Video 1> ends. MiniMax's guide asks for 350 to 500 words here.
overall_soundscape and non_diegetic_music: as above.
${this.settings.pass_sound ? `
This project passes each overlap's sound on as well, as <Audio 1>: make the task [video continuation + audio reference], and add "<Audio 1>: reference - ..." to retention_analysis, saying what the new sound takes from it.
` : ''}
After a first-section picture, section 2 has the picture as <Picture 1> and no <Video 1>. With start_frame its task is [keyframe completion], and it says "<Picture 1> is the first frame of [Shot 1]". Without, its task is [reference generation], and the picture is named in a subject line. ${this.settings.anchor ? 'Every later section also gets that picture as <Picture 1>, before its <Video 1>: name it in a subject line, as "<Subject 1> is the keeper in <Picture 1>, ...".' : 'Later sections don\'t get the picture.'}

In every prompt:
- Speech: give each speaker an ID, (S1), (S2), and on their first line describe them and their voice: age, gender, on or off screen, pitch, timbre, pace, accent. The words go in <d>, with their language: The old keeper with a low, rough voice (S1) says: <d>[English] Hold the light steady.</d> Two speaking together are (S1,S2). For a voice over, write "says in an off-screen voiceover:" and after the <d> block that the person's lips stay closed. Keep a speaker's ID and voice the same in every section.
- Camera: say the move in a sentence, with its size and speed only where they matter: "The camera pushes in with small amplitude at slow speed toward the lamp." Moves: zoom in or out, push in, pull out, pan, truck, tilt, pedestal, arc shot, tracking shot, static shot, slight or strong shake, POV, roll.
- Cuts: a later shot starts "[Shot 2] At 00:03.500, the camera cuts to ...", at a time within the clip's length. Only cut to show something new; otherwise move the camera. Joins between sections aren't cuts: the end of one section carries on into the next.
- Text on screen goes in double quotes, exactly as it appears.
- Describe only what can be seen or heard. Each clip knows nothing but its prompt and its references, so keep each subject's look, clothes and colours the same from section to section.

The current project:

${this.toJson()}
`;
    }

    /** Whether sections play and join with their sound. Passing it from section to section needs it on. */
    get hasSound() {
        return this.settings.sound || this.settings.pass_sound;
    }

    index(id) {
        return this.sections.findIndex(s => s.id == id);
    }

    take(i) {
        let s = this.sections[i];
        return s ? s.takes.find(t => t.id == s.selected) ?? null : null;
    }

    /** Only the first section can be a picture. */
    mode(i) {
        return i == 0 ? this.sections[i].mode : 'video';
    }

    /** Section 1's picture, where the project keeps it as every later section's reference. */
    anchorTake() {
        let first = this.take(0);
        return this.settings.anchor && first?.kind == 'image' ? first : null;
    }

    /** The most overlap section i can have: no longer than the previous clip or its own. */
    maxOverlap(i) {
        let previous = this.take(i - 1);
        let own = this.sections[i].video.frames;
        return LongVideoProject.alignDown(previous?.kind == 'video' ? Math.min(previous.frames, own) : own);
    }

    /** What section i is made from, as the server takes it, and the takes its result depends on. Of the pictures, the first
     * `automatic` are other sections' and the rest the user's own. */
    references(i) {
        let refs = this.automaticReferences(i);
        refs.automatic = refs.pictures.length;
        refs.pictures.push(...this.sections[i].images.map(m => m.path));
        return refs;
    }

    automaticReferences(i) {
        let refs = { pictures: [], reference: '', overlap: 0, sound: false, start_frame: false, basis: null, anchor: null };
        if (i == 0) {
            return refs;
        }
        let s = this.sections[i], previous = this.take(i - 1), anchor = this.anchorTake();
        if (anchor && i >= 2) {
            refs.pictures.push(anchor.path);
            refs.anchor = anchor.id;
        }
        if (!previous) {
            return refs;
        }
        if (previous.kind == 'image') {
            refs.pictures.push(previous.path);
            refs.basis = previous.id;
        }
        else if (s.overlap > 0) {
            refs.reference = previous.path;
            refs.overlap = Math.min(s.overlap, this.maxOverlap(i));
            refs.sound = this.settings.pass_sound === true && refs.overlap > 0 && previous.has_sound !== false;
            refs.basis = previous.id;
        }
        if (s.start_frame) {
            refs.reference = previous.path;
            refs.start_frame = true;
            refs.basis = previous.id;
        }
        return refs;
    }

    /** Whether section i needs the section before it to be made first. */
    needsPrevious(i) {
        if (i == 0) {
            return false;
        }
        let s = this.sections[i];
        return s.overlap > 0 || s.start_frame || (i == 1 && this.mode(0) == 'image');
    }

    matches(i, take) {
        if (i == 0) {
            return true;
        }
        if (take.basis && take.basis != this.sections[i - 1].selected) {
            return false;
        }
        return !take.anchor || take.anchor == this.anchorTake()?.id;
    }

    /** 'empty', 'stale' (made from something that has since changed) or 'ready'. */
    status(i) {
        let take = this.take(i);
        if (!take) {
            return 'empty';
        }
        if (!this.matches(i, take)) {
            return 'stale';
        }
        return take.basis && i > 0 && this.status(i - 1) != 'ready' ? 'stale' : 'ready';
    }

    /** What section i lacks whatever the other sections are, or null. */
    missing(i) {
        let mode = this.mode(i);
        if (mode == 'video' && !this.settings.video_model) {
            return 'Choose a video model in the settings (the cog) first.';
        }
        if (mode == 'image' && !this.settings.image_model) {
            return 'Choose an image model in the settings (the cog) first.';
        }
        let pictures = this.references(i).pictures.length;
        if (mode == 'video' && pictures > LongVideoProject.MaxPictures) {
            return `MiniMax H3 takes ${LongVideoProject.MaxPictures} reference pictures, and section ${i + 1} has ${pictures}.`;
        }
        return null;
    }

    /** Why section i can't run, or null. */
    blocker(i) {
        let missing = this.missing(i);
        if (missing) {
            return missing;
        }
        if (this.needsPrevious(i) && this.status(i - 1) != 'ready') {
            return this.status(i - 1) == 'stale' ? `Section ${i} is out of date. Run it again first.` : `Run section ${i} first.`;
        }
        return null;
    }

    /** The sections to run, in order: all of them but a first section of the user's own footage, or those that aren't ready.
     * `done` holds the IDs of those already run. */
    toRun(all, done = new Set()) {
        return this.sections.map((_, i) => i).filter(i => !done.has(this.sections[i].id) && (all ? !(i == 0 && this.take(0)?.uploaded) : this.status(i) != 'ready'));
    }

    /** Chooses a take, and for the sections after it their newest take that was made from that choice. */
    select(i, takeId) {
        this.sections[i].selected = takeId;
        for (let j = i + 1; j < this.sections.length; j++) {
            let fitting = this.sections[j].takes.filter(t => this.matches(j, t));
            if (fitting.length && !fitting.some(t => t.id == this.sections[j].selected)) {
                this.sections[j].selected = fitting[fitting.length - 1].id;
            }
        }
    }

    addTake(i, take, refs) {
        take.id = LongVideoProject.newId();
        take.basis = refs?.basis ?? null;
        take.anchor = refs?.anchor ?? null;
        this.sections[i].takes.push(take);
        this.select(i, take.id);
    }

    removeTake(i, takeId) {
        let s = this.sections[i];
        s.takes = s.takes.filter(t => t.id != takeId);
        if (s.selected == takeId) {
            let last = s.takes[s.takes.length - 1];
            this.select(i, last ? last.id : null);
        }
    }

    insert(i) {
        let s = LongVideoProject.newSection(this.sections[i - 1] ?? null);
        this.sections.splice(i, 0, s);
        this.focused = s.id;
    }

    remove(i) {
        this.sections.splice(i, 1);
        if (this.sections.length == 0) {
            this.sections.push(LongVideoProject.newSection());
        }
        this.focused = this.sections[Math.min(i, this.sections.length - 1)].id;
    }

    /** The section whose clip the final video starts with, or is going to; -1 for none. */
    firstClip() {
        return this.sections.findIndex((s, i) => {
            let take = this.take(i);
            return take ? take.kind == 'video' && (!take.uploaded || s.include) : this.mode(i) == 'video';
        });
    }

    /** Forgets the takes, pictures and outputs in the extension's own store, once it has been cleared. */
    dropCached() {
        let cached = x => x.path.startsWith('LongVideoFile/');
        for (let s of this.sections) {
            s.takes = s.takes.filter(t => !cached(t));
            s.images = s.images.filter(m => !cached(m));
            if (!s.takes.some(t => t.id == s.selected)) {
                s.selected = s.takes.length ? s.takes[s.takes.length - 1].id : null;
            }
        }
        this.outputs = this.outputs.filter(o => !cached(o));
    }

    /** The clips of the whole video, when every section is ready; otherwise null. */
    clips() {
        if (this.sections.some((_, i) => this.status(i) != 'ready')) {
            return null;
        }
        let takes = this.sections.map((s, i) => ({ take: this.take(i), include: s.include })).filter(t => t.take.kind == 'video' && (!t.take.uploaded || t.include));
        return takes.length ? takes.map(t => t.take) : null;
    }

    /** What an output is made of. */
    outputKey(clips) {
        return (this.hasSound ? (this.settings.blend_sound ? 'blended sound ' : 'sound ') : '') + clips.map(t => t.id).join(' ');
    }

    /** The clips to join now: a whole video of at least two sections that isn't among the outputs yet. */
    unjoined() {
        let clips = this.clips();
        if (!clips || this.sections.length < 2) {
            return null;
        }
        let key = this.outputKey(clips);
        return this.outputs.some(o => o.key == key) ? null : clips;
    }

    /** Adds a joined video in place of those it only adds sections to, so that building section by section lists one. */
    addOutput(output) {
        this.outputs = this.outputs.filter(o => !output.key.startsWith(`${o.key} `));
        this.outputs.push(output);
    }

    /** The sampling a video model and its LoRAs are made for. */
    family() {
        let names = this.settings.video_loras.map(l => l.name.toLowerCase());
        let pi = names.find(n => /pi[-_]?h3/.test(n));
        if (pi) {
            // pi-H3 1.5's adapters are named pi_h3_1_5_..., and take their own schedule
            let scheduler = /pi[-_]?h3[-_]1[-_.]5/.test(pi) ? 'piflow_1_5' : 'piflow';
            return { steps: parseInt(pi.match(/(\d+)[-_]?step/)?.[1] ?? '4'), sampler: 'euler', scheduler, cfg: 1 };
        }
        if (this.settings.video_model.toLowerCase().includes('hyperflow')) {
            return { steps: 6, sampler: 'euler', scheduler: 'hyperflow', cfg: 1 };
        }
        return { steps: 4, sampler: 'res_multistep', scheduler: 'simple', cfg: 1 };
    }

    /** Gives the sections without takes the sampling of the chosen model. */
    applyFamily() {
        for (let s of this.sections.filter(s => s.takes.length == 0)) {
            Object.assign(s.video, this.family());
        }
    }

    toJson() {
        return JSON.stringify(this, null, 2);
    }
}

/** How far a section's run is, from the server's stages. */
class LongVideoProgress {
    /** The groups of stages, in order, with the share of a run each is taken to be. The shares only move the bar: the real ones
     * depend on the model, the steps and what is already loaded. */
    static GROUPS = [
        { id: 'prepare', name: 'Prepare', share: 0.03 },
        { id: 'load', name: 'Load', share: 0.07 },
        { id: 'encode', name: 'Encode', share: 0.1 },
        { id: 'sample', name: 'Sample', share: 0.6 },
        { id: 'decode', name: 'Decode', share: 0.15 },
        { id: 'save', name: 'Save', share: 0.05 }
    ];

    constructor(now) {
        this.started = now;
        this.group = 'prepare';
        this.text = 'Starting';
        this.value = 0;
        this.max = 0;
        this.furthest = 0;
        this.counts = []; // [value, time] of each count of the current stage
    }

    index(group) {
        return LongVideoProgress.GROUPS.findIndex(g => g.id == group);
    }

    /** Takes a stage message. */
    update(stage, now) {
        if (this.index(stage.group) < 0) {
            return;
        }
        if (stage.group != this.group || stage.text != this.text || stage.max != this.max || stage.value < this.value) {
            this.counts = [];
        }
        Object.assign(this, { group: stage.group, text: stage.text, value: stage.value, max: stage.max });
        if (stage.max > 0 && (this.counts.length == 0 || this.counts[this.counts.length - 1][0] != stage.value)) {
            this.counts.push([stage.value, now]);
        }
        this.overall();
    }

    /** 'done', 'current' or 'next'. A group that had nothing to do counts as done. */
    state(group) {
        let a = this.index(group), b = this.index(this.group);
        return a < b ? 'done' : a == b ? 'current' : 'next';
    }

    /** How much of the whole run is done, 0 to 1. It never goes back. */
    overall() {
        let done = 0;
        for (let g of LongVideoProgress.GROUPS) {
            if (g.id == this.group) {
                done += this.max > 0 ? g.share * Math.min(1, this.value / this.max) : 0;
                break;
            }
            done += g.share;
        }
        this.furthest = Math.max(this.furthest, done);
        return this.furthest;
    }

    describe() {
        if (this.max <= 0) {
            return `${this.text}...`;
        }
        return this.group == 'sample' ? `${this.text}: step ${this.value} of ${this.max}` : `${this.text}: ${this.value} of ${this.max}`;
    }

    brief() {
        let name = LongVideoProgress.GROUPS[this.index(this.group)].name;
        return this.max > 0 ? `${name} ${this.value}/${this.max}` : name;
    }

    /** Milliseconds the current stage needs for what is left of its count, or null where that isn't known yet. The first step
     * isn't counted once there are later ones: it can include more than a step does. */
    remaining(now) {
        let c = this.counts;
        if (this.max <= 0 || this.value >= this.max || c.length < 2) {
            return null;
        }
        let first = c.length > 2 ? c[1] : c[0], last = c[c.length - 1];
        let per = (last[1] - first[1]) / (last[0] - first[0]);
        return Math.max(0, per * (this.max - this.value) - (now - last[1]));
    }

    static clock(ms) {
        let t = Math.round(ms / 1000), pad = n => `${n}`.padStart(2, '0');
        let h = Math.floor(t / 3600), m = Math.floor(t / 60) % 60;
        return h > 0 ? `${h}:${pad(m)}:${pad(t % 60)}` : `${m}:${pad(t % 60)}`;
    }

    times(now) {
        let left = this.remaining(now);
        let elapsed = `${LongVideoProgress.clock(now - this.started)} so far`;
        return left === null ? elapsed : `${elapsed}, about ${LongVideoProgress.clock(left)} left of this stage`;
    }
}

/** The tab. */
class LongVideoTab {
    constructor() {
        this.ready = false;
        this.info = { video_models: [], image_models: [], loras: [], samplers: [], schedulers: [], has_backend: false };
        this.queue = null; // { all, done: IDs of the sections run, follow: the section in view }, while several sections run in a row
        this.adding = new Map(); // by section ID, the promises of the pictures being added
        this.running = null; // { kind: 'section' | 'join' | 'upload', section, socket, preview, progress: LongVideoProgress }
        this.storageKey = 'longvideo_project';
    }

    el(id) {
        return document.getElementById(`longvideo_${id}`);
    }

    /** Makes an element. Text is always set as text, never as HTML. */
    make(tag, props = {}, ...children) {
        let e = document.createElement(tag);
        for (let [key, value] of Object.entries(props)) {
            if (key.startsWith('on')) {
                e.addEventListener(key.slice(2), value);
            }
            else if (key == 'class') {
                e.className = value;
            }
            else if (key in e) {
                e[key] = value;
            }
            else {
                e.setAttribute(key, value);
            }
        }
        e.append(...children.filter(c => c != null && c !== false));
        return e;
    }

    url(path) {
        return path.split('/').map(encodeURIComponent).join('/');
    }

    seconds(frames) {
        return `${(frames / 24).toFixed(1)} s`;
    }

    init() {
        if (this.ready || !this.el('root')) {
            return;
        }
        this.ready = true;
        this.project = new LongVideoProject();
        try {
            let saved = localStorage.getItem(this.storageKey);
            if (saved) {
                this.project = new LongVideoProject(JSON.parse(saved));
            }
        }
        catch (e) {
            console.log(`Long Video: couldn't restore the last project: ${e}`);
        }
        this.el('name').addEventListener('input', e => {
            this.project.name = e.target.value.trim() || 'Untitled';
            this.store();
        });
        this.el('new').addEventListener('click', () => this.newProject());
        this.el('save').addEventListener('click', () => this.saveProject());
        this.el('load').addEventListener('click', () => this.el('load_file').click());
        this.el('load_file').addEventListener('change', e => {
            if (e.target.files[0]) {
                this.loadProject(e.target.files[0]);
            }
            e.target.value = '';
        });
        this.setupPaste();
        // SwarmUI opens every dropdown as a popover in the body, which a modal <dialog> would cover and make unclickable.
        // So the settings are an overlay of the body's, under the popovers
        let overlay = this.el('settings_overlay');
        document.body.append(overlay);
        let closeSettings = () => {
            overlay.hidden = true;
            this.render();
        };
        this.el('settings').addEventListener('click', () => {
            overlay.hidden = false;
            this.renderSettings();
            this.loadCache();
            this.el('settings_panel').focus();
        });
        this.el('settings_close').addEventListener('click', closeSettings);
        overlay.addEventListener('mousedown', e => {
            if (e.target == overlay) {
                closeSettings();
            }
        });
        // before the popover's own handler: an Escape that closes an open dropdown leaves the settings open
        document.addEventListener('keydown', e => {
            if (e.key == 'Escape' && !overlay.hidden && !document.querySelector('.sui-popover-visible')) {
                closeSettings();
            }
        }, true);
        this.el('settings_refresh').addEventListener('click', () => this.loadInfo(() => this.renderSettings()));
        this.el('join').addEventListener('click', () => this.join());
        this.el('run_all').addEventListener('click', () => this.queue ? this.stop() : this.runSeveral(true));
        this.el('run_remaining').addEventListener('click', () => this.runSeveral(false));
        this.el('upload_file').addEventListener('change', e => {
            this.upload([...e.target.files]);
            e.target.value = '';
        });
        this.el('viewer_close').addEventListener('click', () => this.el('viewer').close());
        this.el('viewer').addEventListener('close', () => {
            let video = this.el('viewer_video');
            video.pause();
            video.removeAttribute('src');
            video.load();
        });
        this.el('viewer').addEventListener('click', e => {
            if (e.target == this.el('viewer')) {
                this.el('viewer').close();
            }
        });
        this.render();
        this.loadInfo();
    }

    status(text, error = false) {
        this.el('status').textContent = text;
        this.el('status').classList.toggle('longvideo-error', error);
    }

    loadInfo(then = null) {
        genericRequest('LongVideoInfo', {}, data => {
            this.info = data;
            if (!data.has_backend) {
                this.status('No comfy-rust backend is running. This tab needs one.', true);
            }
            else if (this.el('status').classList.contains('longvideo-error')) {
                this.status('');
            }
            this.render();
            then?.();
        }, 0, e => this.status(`${e}`, true));
    }

    /** Keeps the project for the next time the page opens. */
    store() {
        try {
            localStorage.setItem(this.storageKey, this.project.toJson());
        }
        catch (e) {
            console.log(`Long Video: couldn't keep the project in the browser: ${e}`);
        }
    }

    // ---- projects ----

    /** Whether a run, join or upload is going, or the next of several is about to. */
    get busy() {
        return !!this.running || !!this.queue;
    }

    busyRefuses() {
        if (this.busy) {
            this.status('Wait for the current run to finish, or stop it.', true);
            return true;
        }
        return false;
    }

    newProject() {
        if (this.busyRefuses() || !confirm('Start an empty project? The current one is only kept if you saved it. Its files are kept.')) {
            return;
        }
        let settings = this.project.settings;
        this.project = new LongVideoProject();
        this.project.settings = settings;
        this.project.applyFamily();
        this.status('');
        this.render();
    }

    saveProject() {
        let link = this.make('a', { href: URL.createObjectURL(new Blob([this.project.toJson()], { type: 'application/json' })), download: `${this.project.name.replace(/[^\w\- ]+/g, '_')}.longvideo.json` });
        document.body.append(link);
        link.click();
        link.remove();
        setTimeout(() => URL.revokeObjectURL(link.href), 10000);
    }

    async loadProject(file) {
        if (this.busyRefuses()) {
            return;
        }
        try {
            let data = JSON.parse(await file.text());
            if (data?.format != 'longvideo') {
                throw new Error('That file isn\'t a Long Video project.');
            }
            this.project = new LongVideoProject(data);
            this.status(`Loaded ${this.project.name}.`);
            this.render();
        }
        catch (e) {
            this.status(e instanceof SyntaxError ? 'That file isn\'t a Long Video project.' : e.message, true);
        }
    }

    /** The Paste project dialog, an overlay of the body's like the settings. */
    setupPaste() {
        let overlay = this.el('paste_overlay'), text = this.el('paste_text');
        document.body.append(overlay);
        let say = (message, error = false) => {
            this.el('paste_status').textContent = message;
            this.el('paste_status').classList.toggle('longvideo-paste-error', error);
        };
        let close = () => {
            overlay.hidden = true;
        };
        this.el('paste').addEventListener('click', () => {
            say('');
            overlay.hidden = false;
            text.focus();
        });
        this.el('paste_cancel').addEventListener('click', close);
        overlay.addEventListener('mousedown', e => {
            if (e.target == overlay) {
                close();
            }
        });
        overlay.addEventListener('keydown', e => {
            if (e.key == 'Escape') {
                close();
            }
        });
        this.el('paste_copy').addEventListener('click', async () => {
            let brief = this.project.instructions();
            try {
                await navigator.clipboard.writeText(brief);
            }
            catch {
                // the clipboard API needs a secure page, which SwarmUI over plain http on another machine isn't
                let area = this.make('textarea', { value: brief });
                document.body.append(area);
                area.select();
                let copied = document.execCommand('copy');
                area.remove();
                if (!copied) {
                    say('The browser didn\'t allow copying.', true);
                    return;
                }
            }
            say('Copied.');
        });
        this.el('paste_open').addEventListener('click', () => {
            if (this.busy) {
                say('Wait for the current run to finish, or stop it.', true);
                return;
            }
            try {
                this.project = LongVideoProject.fromText(text.value, this.project);
            }
            catch (e) {
                say(e.message, true);
                return;
            }
            close();
            text.value = '';
            this.status(`Opened ${this.project.name}, ${this.project.sections.length} section${this.project.sections.length == 1 ? '' : 's'}.`);
            this.render();
        });
    }

    // ---- running ----

    /** Opens one of the server's websocket calls as the current run. `done` gets its last message, `failed` is told of a
     * failure, which the status line has shown. */
    start(call, input, run, resultKey, done, failed = null) {
        this.running = { preview: null, progress: new LongVideoProgress(Date.now()), ...run };
        let running = this.running, over = false;
        let ticking = setInterval(() => this.updateProgress(), 1000);
        let finish = (error, data) => {
            if (over) {
                return;
            }
            over = true;
            if (running.stopping) {
                error = 'Interrupted.';
            }
            clearInterval(ticking);
            this.running = null;
            if (error) {
                this.status(error, error != 'Interrupted.');
                failed?.(error);
            }
            else {
                this.status('');
                done(data);
            }
            this.render();
        };
        running.socket = makeWSRequest(call, input, data => {
            if (data[resultKey]) {
                finish(null, data[resultKey]);
            }
            else if (data.stage) {
                running.progress.update(data.stage, Date.now());
                this.updateProgress();
            }
            else if (data.gen_progress) {
                running.preview = data.gen_progress.preview ?? running.preview;
                this.updateProgress();
            }
        }, 0, e => finish(`${e}`));
        running.socket?.addEventListener('close', () => finish('The server closed the connection.'));
        this.render();
    }

    /** Stops the run, and the sections after it. */
    stop() {
        this.queue = null;
        if (!this.running) {
            this.status('Stopped.');
            this.render();
        }
        const run = this.running;
        if (!run || run.stopping) {
            return;
        }
        run.stopping = true;
        this.status('Stopping...');
        const interrupt = () => {
            if (this.running === run && run.socket.readyState === WebSocket.OPEN) {
                run.socket.send(JSON.stringify({ interrupt: true }));
            }
        };
        if (run.socket?.readyState === WebSocket.CONNECTING) {
            run.socket.addEventListener('open', interrupt, { once: true });
        }
        else if (run.socket) {
            interrupt();
        }
    }

    /** Runs several sections one after another, then joins them: all, or those that haven't been run or are out of date. */
    runSeveral(all) {
        if (this.busyRefuses()) {
            return;
        }
        let list = this.project.toRun(all);
        let missing = list.map(i => this.project.missing(i)).find(m => m);
        if (missing || list.length == 0) {
            this.status(missing ?? 'Every section is up to date.', !!missing);
            return;
        }
        this.queue = { all: all, done: new Set(), follow: this.project.focused };
        this.next();
    }

    /** Runs the queue's next section, or ends it. */
    async next() {
        let queue = this.queue;
        let waiting = this.project.toRun(queue.all, queue.done)[0];
        if (waiting !== undefined) {
            let adding = this.adding.get(this.project.sections[waiting].id);
            if (adding) {
                this.status(`Adding section ${waiting + 1}'s pictures...`);
                this.render();
            }
            await Promise.all(adding ?? []);
        }
        if (this.queue != queue || this.running) {
            return; // stopped meanwhile
        }
        let i = this.project.toRun(queue.all, queue.done)[0];
        if (i === undefined) {
            this.queue = null;
            this.status('Every section has been run.');
            this.join();
            this.render();
            return;
        }
        let id = this.project.sections[i].id;
        // the view goes along, unless the user has opened another section or is writing
        if (this.project.focused == queue.follow && document.activeElement?.tagName != 'TEXTAREA') {
            this.project.focused = queue.follow = id;
        }
        queue.done.add(id);
        if (!this.runSection(i)) {
            this.queue = null;
            this.render();
        }
    }

    run(i) {
        if (!this.busyRefuses()) {
            this.runSection(i);
        }
    }

    /** Starts section i and returns whether it could. */
    runSection(i) {
        let blocker = this.adding.has(this.project.sections[i].id) ? 'Wait for the section\'s pictures to be added.' : this.project.blocker(i);
        if (blocker) {
            this.status(blocker, true);
            return false;
        }
        let s = this.project.sections[i], mode = this.project.mode(i), settings = this.project.settings;
        let refs = this.project.references(i);
        let params = mode == 'image' ? s.image : s.video;
        let left = this.queue ? this.project.toRun(this.queue.all, this.queue.done).filter(n => n != i).length : 0;
        this.status(`Running section ${i + 1}${left ? `, then ${left} more` : ''}...`);
        this.start('LongVideoRunSectionWS', {
            project: this.project.name,
            label: `section ${i + 1}`,
            kind: mode,
            model: mode == 'image' ? settings.image_model : settings.video_model,
            match_brightness: settings.match_brightness,
            loras: mode == 'image' ? settings.image_loras : settings.video_loras,
            prompt: s.prompt,
            ...params,
            pictures: refs.pictures,
            reference: refs.reference,
            overlap: refs.overlap,
            pass_sound: refs.sound,
            start_frame: refs.start_frame
        }, { kind: 'section', section: s.id }, 'take', take => {
            let now = this.project.index(s.id);
            if (now < 0) {
                this.status('The section was removed while it ran. Its file is kept.');
            }
            else {
                this.project.addTake(now, take, refs);
                this.store();
            }
            if (this.queue) {
                this.next();
            }
            else if (now >= 0) {
                this.join();
            }
        }, error => {
            if (this.queue) {
                this.queue = null;
                this.status(`Section ${i + 1}: ${error}`, true);
            }
        });
        return true;
    }

    /** Adds pictures to show section s's model, as files or as files SwarmUI already serves. */
    addImages(s, files, paths = []) {
        let room = LongVideoProject.MaxPictures - this.project.references(this.project.index(s.id)).pictures.length - (this.adding.get(s.id)?.length ?? 0);
        if (files.length + paths.length > room) {
            this.status(`A section takes ${LongVideoProject.MaxPictures} reference pictures, with those from other sections.`, true);
            return;
        }
        s.images.push(...paths.map(path => ({ path: path })));
        for (let file of files) {
            // one after another, so that they keep their order
            let before = this.adding.get(s.id)?.at(-1) ?? Promise.resolve();
            let added = before.then(() => this.sendImage(file)).then(take => {
                s.images.push({ path: take.path });
            }).catch(e => this.status(`Couldn't add the picture: ${e}`, true)).finally(() => {
                let rest = (this.adding.get(s.id) ?? []).filter(p => p != added);
                if (rest.length) {
                    this.adding.set(s.id, rest);
                }
                else {
                    this.adding.delete(s.id);
                }
                this.render();
            });
            this.adding.set(s.id, [...(this.adding.get(s.id) ?? []), added]);
        }
        this.render();
    }

    /** Saves a picture on the server, beside any run that is going. */
    async sendImage(file) {
        let data = await new Promise((resolve, reject) => {
            let reader = new FileReader();
            reader.onload = () => resolve(reader.result);
            reader.onerror = () => reject(reader.error);
            reader.readAsDataURL(file);
        });
        return await new Promise((resolve, reject) => {
            let socket = makeWSRequest('LongVideoUploadWS', { project: this.project.name, data: data, label: 'reference' }, message => {
                if (message.take) {
                    resolve(message.take);
                }
            }, 0, reject);
            socket?.addEventListener('close', () => reject('The server closed the connection.'));
        });
    }

    /** Joins the whole video, if every section is ready and it isn't joined yet. */
    join() {
        let clips = this.project.unjoined();
        if (!clips || this.busy) {
            return;
        }
        let key = this.project.outputKey(clips);
        this.status('Joining the sections...');
        this.start('LongVideoJoinWS', { project: this.project.name, clips: clips.map(t => t.path), sound: this.project.hasSound, blend_sound: this.project.settings.blend_sound }, { kind: 'join' }, 'output', output => {
            this.project.addOutput({ ...output, key: key });
            this.status('The video is in the outputs.');
        });
    }

    /** Adds the user's files as takes of section 1, one after another. */
    async upload(files) {
        for (let file of files) {
            if (this.busyRefuses()) {
                return;
            }
            let data = await new Promise((resolve, reject) => {
                let reader = new FileReader();
                reader.onload = () => resolve(reader.result);
                reader.onerror = () => reject(reader.error);
                reader.readAsDataURL(file);
            }).catch(e => this.status(`Couldn't read ${file.name}: ${e}`, true));
            if (!data || this.busyRefuses()) {
                return;
            }
            this.status(`Adding ${file.name}...`);
            let ok = await new Promise(resolve => {
                this.start('LongVideoUploadWS', { project: this.project.name, data: data }, { kind: 'upload' }, 'take', take => {
                    this.project.addTake(0, take, null);
                    resolve(true);
                }, () => resolve(false));
            });
            if (!ok) {
                return;
            }
        }
    }

    // ---- drawing ----

    render() {
        if (!this.ready) {
            return;
        }
        this.store();
        if (document.activeElement != this.el('name')) {
            this.el('name').value = this.project.name;
        }
        let timeline = this.el('timeline');
        let scroll = timeline.scrollLeft;
        // a run that ends while the user writes or watches another section mustn't interrupt them
        let active = timeline.contains(document.activeElement) ? document.activeElement : null;
        let typing = active?.tagName == 'TEXTAREA' ? { id: this.drawn, start: active.selectionStart, end: active.selectionEnd } : null;
        if (active?.tagName == 'INPUT') {
            active.blur(); // keeps what was typed
        }
        let old = timeline.querySelector('.longvideo-player video');
        let playing = old ? { src: old.src, time: old.currentTime, paused: old.paused, muted: old.muted } : null;
        this.drawn = this.project.focused;
        let columns = this.project.sections.map((s, i) => s.id == this.project.focused ? this.focusedSection(s, i) : this.collapsedSection(s, i));
        columns.push(this.make('button', { class: 'longvideo-add', title: 'Add a section at the end', 'aria-label': 'Add a section', onclick: () => {
            this.project.insert(this.project.sections.length);
            this.render();
            this.el('timeline').querySelector('.longvideo-focused')?.scrollIntoView({ inline: 'nearest', block: 'nearest' });
        } }, '+'));
        timeline.replaceChildren(...columns);
        timeline.scrollLeft = scroll;
        let area = timeline.querySelector('textarea');
        if (typing && typing.id == this.drawn) {
            area.focus({ preventScroll: true });
            area.setSelectionRange(typing.start, typing.end);
        }
        let video = timeline.querySelector('.longvideo-player video');
        if (video && playing?.src == video.src) {
            video.currentTime = playing.time;
            video.muted = playing.muted;
            if (!playing.paused) {
                video.play().catch(() => {});
            }
        }
        this.renderOutputs();
        this.renderRunButtons();
        this.updateProgress();
    }

    renderRunButtons() {
        let all = this.el('run_all'), remaining = this.el('run_remaining'), left = this.project.toRun(false).length;
        all.textContent = this.queue ? 'Stop all' : 'Run all';
        all.disabled = this.busy && !this.queue;
        remaining.textContent = left ? `Run remaining (${left})` : 'Run remaining';
        remaining.disabled = this.busy || left == 0;
    }

    isRunning(s) {
        return this.running?.kind == 'section' && this.running.section == s.id;
    }

    label(s, i) {
        let state = this.isRunning(s) ? 'running' : this.project.status(i);
        let text = { running: 'running', ready: 'ready', stale: 'out of date', empty: '' }[state];
        return this.make('div', { class: 'longvideo-label' }, `S${i + 1}`, this.make('span', { class: `longvideo-state longvideo-state-${state}` }, text));
    }

    /** A still of a take: a picture, or a clip's first frame. */
    thumb(take) {
        if (take.kind == 'image') {
            return this.make('img', { class: 'longvideo-thumb', src: this.url(take.path), alt: '' });
        }
        return this.make('video', { class: 'longvideo-thumb', src: this.url(take.path), muted: true, preload: 'metadata', tabIndex: -1 });
    }

    collapsedSection(s, i) {
        let take = this.project.take(i);
        return this.make('button', { class: 'longvideo-section longvideo-collapsed', title: `Open section ${i + 1}`, onclick: () => {
            this.project.focused = s.id;
            this.render();
        } },
        this.label(s, i),
        take ? this.thumb(take) : this.make('div', { class: 'longvideo-thumb' }),
        this.isRunning(s) && this.make('div', { id: 'longvideo_progress_brief', class: 'longvideo-hint' }, this.running.progress.brief()),
        this.make('div', { class: 'longvideo-hint' }, take ? (take.kind == 'image' ? 'Picture' : this.seconds(take.frames)) : (this.project.mode(i) == 'image' ? 'Picture' : this.seconds(s.video.frames))),
        this.make('div', { class: 'longvideo-prompt-excerpt' }, s.prompt),
        take && this.tookTime(take, true));
    }

    /** How long a take took to make, or null where it isn't known: the user's own, and takes from before it was kept. */
    tookTime(take, brief = false) {
        if (!(take.gen_ms >= 0)) {
            return null;
        }
        let time = ms => ms < 59950 ? `${(ms / 1000).toFixed(1)} s` : LongVideoProgress.clock(ms);
        let whole = take.total_ms >= 0 ? `${time(take.total_ms)} with waiting, references and saving` : '';
        return brief
            ? this.make('div', { class: 'longvideo-hint longvideo-time', title: whole }, `Took ${time(take.gen_ms)}`)
            : this.make('div', { class: 'longvideo-hint longvideo-time' }, `Generated in ${time(take.gen_ms)}${whole ? ` (${whole})` : ''}`);
    }

    focusedSection(s, i) {
        let running = this.isRunning(s), take = this.project.take(i);
        let header = this.make('div', { class: 'longvideo-header' }, this.label(s, i),
            i == 0 && this.modeSelect(s),
            i == 0 && this.make('button', { class: 'basic-button', title: 'Use a picture or video of your own as section 1', disabled: this.busy, onclick: () => this.el('upload_file').click() }, 'Add your own'),
            running
                ? this.make('button', { class: 'basic-button longvideo-run', onclick: () => this.stop() }, 'Stop')
                : this.make('button', { class: 'basic-button longvideo-run', disabled: this.busy, title: this.project.blocker(i) ?? '', onclick: () => this.run(i) }, `Run S${i + 1}`),
            this.make('button', { class: 'basic-button', title: 'Insert a section after this one', onclick: () => {
                this.project.insert(i + 1);
                this.render();
            } }, 'Insert after'),
            this.make('button', { class: 'basic-button', title: 'Remove this section', disabled: running, onclick: () => {
                if ((s.takes.length == 0 && !s.prompt) || confirm(`Remove section ${i + 1}? Its files are kept.`)) {
                    this.project.remove(i);
                    this.render();
                }
            } }, 'Remove'));
        return this.make('div', { class: 'longvideo-section longvideo-focused' }, header, this.player(s, i, running), this.takes(s, i), this.parameters(s, i), this.promptBox(s, i), take && this.tookTime(take));
    }

    modeSelect(s) {
        let select = this.make('select', { title: 'What section 1 makes. A picture is a reference for the next section, and isn\'t in the final video.', onchange: e => {
            s.mode = e.target.value;
            this.render();
        } }, this.make('option', { value: 'video' }, 'Video'), this.make('option', { value: 'image' }, 'Picture'));
        select.value = s.mode;
        return select;
    }

    player(s, i, running) {
        let take = this.project.take(i);
        let box = this.make('div', { class: 'longvideo-player' });
        if (running && this.running.preview) {
            box.append(this.make('img', { id: 'longvideo_preview', src: this.running.preview, alt: 'Preview' }));
        }
        else if (take) {
            let media = take.kind == 'image'
                ? this.make('img', { src: this.url(take.path), alt: `Section ${i + 1}'s picture` })
                : this.make('video', { src: this.url(take.path), controls: true, loop: true, muted: !this.project.hasSound, preload: 'metadata' });
            media.addEventListener('error', () => box.append(this.make('div', { class: 'longvideo-missing' }, 'This take\'s file can\'t be opened. It may have been moved or deleted.')));
            box.append(media);
        }
        else if (!running) {
            box.append(this.make('div', { class: 'longvideo-hint' }, i == 0
                ? 'Run this section to see it here, or drop a picture or video of your own.'
                : 'Run this section to see it here.'));
        }
        if (running) {
            box.append(this.progressPanel());
        }
        if (i == 0) {
            box.addEventListener('dragover', e => {
                e.preventDefault();
                box.classList.add('longvideo-dragover');
            });
            box.addEventListener('dragleave', () => box.classList.remove('longvideo-dragover'));
            box.addEventListener('drop', e => {
                e.preventDefault();
                e.stopPropagation();
                box.classList.remove('longvideo-dragover');
                this.upload([...e.dataTransfer.files].filter(f => /^(image|video)\//.test(f.type)));
            });
        }
        return box;
    }

    /** What the run is doing, over the player: the current stage with its steps, the time, and the stages. */
    progressPanel() {
        let panel = this.make('div', { id: 'longvideo_progress', class: 'longvideo-progress' },
            this.make('div', { class: 'longvideo-progress-line' },
                this.make('span', { id: 'longvideo_progress_text', class: 'longvideo-progress-text' }),
                this.make('span', { id: 'longvideo_progress_time' })),
            this.make('div', { class: 'longvideo-progress-track' }, this.make('div', { id: 'longvideo_progress_bar', class: 'longvideo-progress-bar' })),
            this.make('div', { class: 'longvideo-progress-stages' }, ...LongVideoProgress.GROUPS.map(g => {
                let span = this.make('span', {}, g.name);
                span.dataset.group = g.id;
                return span;
            })));
        this.fillProgress(panel);
        return panel;
    }

    fillProgress(panel) {
        let progress = this.running.progress;
        let set = (selector, text) => {
            let element = panel.querySelector(selector);
            if (element.textContent != text) {
                element.textContent = text;
            }
        };
        set('#longvideo_progress_text', progress.describe());
        set('#longvideo_progress_time', progress.times(Date.now()));
        panel.querySelector('#longvideo_progress_bar').style.width = `${(progress.overall() * 100).toFixed(1)}%`;
        for (let span of panel.querySelectorAll('[data-group]')) {
            span.className = `longvideo-stage-${progress.state(span.dataset.group)}`;
        }
    }

    updateProgress() {
        if (!this.running) {
            return;
        }
        let brief = this.el('progress_brief');
        if (brief) {
            brief.textContent = this.running.progress.brief();
        }
        let panel = this.el('progress');
        if (!panel) {
            return;
        }
        this.fillProgress(panel);
        if (this.running.preview) {
            let image = this.el('preview');
            if (!image) {
                panel.parentElement.replaceChildren(this.make('img', { id: 'longvideo_preview', src: this.running.preview, alt: 'Preview' }), panel);
            }
            else if (image.getAttribute('src') != this.running.preview) {
                image.src = this.running.preview;
            }
        }
    }

    takes(s, i) {
        if (s.takes.length == 0) {
            return null;
        }
        let take = this.project.take(i);
        let row = this.make('div', { class: 'longvideo-takes' }, this.make('span', { class: 'longvideo-hint' }, 'Takes'));
        s.takes.forEach((t, n) => {
            row.append(this.make('span', { class: `longvideo-take${t.id == s.selected ? ' longvideo-current' : ''}` },
                this.make('button', { class: 'basic-button', title: `${t.kind == 'image' ? 'Picture' : `Video, ${this.seconds(t.frames)}`}, ${t.width}x${t.height}${t.uploaded ? ', your own' : `, seed ${t.seed}`}`, onclick: () => {
                    this.project.select(i, t.id);
                    this.render();
                } }, `${n + 1}${this.project.matches(i, t) ? '' : ' (out of date)'}`),
                this.make('button', { class: 'basic-button', title: 'Remove this take from the project. Its file is kept', 'aria-label': `Remove take ${n + 1}`, onclick: () => {
                    this.project.removeTake(i, t.id);
                    this.render();
                } }, '×')));
        });
        if (take && !take.uploaded) {
            row.append(this.make('button', { class: 'basic-button', title: 'Use the chosen take\'s seed for the next run', onclick: () => {
                (take.kind == 'image' ? s.image : s.video).seed = take.seed;
                this.render();
            } }, `Reuse seed ${take.seed}`));
        }
        if (i == 0 && take?.uploaded && take.kind == 'video') {
            row.append(this.make('label', { class: 'longvideo-hint' }, this.make('input', { type: 'checkbox', checked: s.include, onchange: e => {
                s.include = e.target.checked;
                this.render();
            } }), ' In the final video'));
        }
        if (take?.brightness != null) {
            let levels = Math.round(take.brightness);
            row.append(this.make('span', { class: 'longvideo-hint', title: take.brightness_typical
                ? 'The first frame isn\'t the previous section\'s last, so what pi-H3 usually darkens by was undone.'
                : 'Levels of 255 the clip was raised by, to match the frame it continues.' }, `Brightness ${levels >= 0 ? '+' : ''}${levels}`));
        }
        return row;
    }

    number(label, object, key, props, title = '') {
        return this.make('label', { title: title }, label, this.make('input', { type: 'number', value: object[key], ...props, onchange: e => {
            let value = parseFloat(e.target.value);
            if (!isFinite(value)) {
                value = object[key];
            }
            value = Math.min(props.max ?? Infinity, Math.max(props.min ?? -Infinity, value));
            if (props.round) {
                value = Math.round(value / props.round) * props.round;
            }
            object[key] = value;
            e.target.value = value;
            this.store();
        } }));
    }

    choice(label, value, options, set, title = '') {
        let select = this.make('select', { onchange: e => set(e.target.value) }, ...options.map(o => this.make('option', { value: `${o[0]}` }, o[1])));
        select.value = `${value}`;
        return this.make('label', { title: title }, label, select);
    }

    /** Options of SwarmUI's 'id///Name' lists, with the current value even where the backend doesn't list it. */
    listOptions(list, value) {
        let options = [['', 'Default'], ...list.map(v => [v.split('///')[0], v.split('///')[1] ?? v])];
        if (!options.some(o => o[0] == value)) {
            options.push([value, value]);
        }
        return options;
    }

    parameters(s, i) {
        let isImage = this.project.mode(i) == 'image';
        let p = isImage ? s.image : s.video;
        let grid = this.make('div', { class: 'longvideo-params' },
            this.number('Steps', p, 'steps', { min: 1, max: 500, step: 1, round: 1 }),
            this.choice('Sampler', p.sampler, this.listOptions(this.info.samplers, p.sampler), v => {
                p.sampler = v;
                this.store();
            }),
            this.choice('Scheduler', p.scheduler, this.listOptions(this.info.schedulers, p.scheduler), v => {
                p.scheduler = v;
                this.store();
            }),
            this.number('CFG', p, 'cfg', { min: 0, max: 100, step: 0.5 }));
        if (!isImage) {
            grid.append(this.choice('Length', p.frames, LongVideoProject.lengths().map(f => [f, `${this.seconds(f)} (${f})`]), v => {
                p.frames = parseInt(v);
                this.render();
            }, 'How long this section is, in seconds and frames at 24 fps'));
        }
        grid.append(this.number('Seed', p, 'seed', { min: -1, step: 1, round: 1 }, '-1 for a new seed every run'));
        let previous = this.project.take(i - 1);
        let afterImage = i == 1 && (previous ? previous.kind == 'image' : this.project.mode(0) == 'image');
        if (i > 0 && !afterImage) {
            let max = this.project.maxOverlap(i);
            let options = [[0, 'Off'], ...LongVideoProject.lengths(max).map(f => [f, `${this.seconds(f)} (${f})`])];
            grid.append(this.choice('Overlap', Math.min(s.overlap, max), options, v => {
                s.overlap = parseInt(v);
                this.render();
            }, 'How much of the end of the previous section\'s video this one gets as a reference video. Longer is slower'));
        }
        if (i > 0) {
            grid.append(this.make('label', { class: 'longvideo-check', title: 'Also pins this section\'s first frame to the last frame of the previous section, so there is no cut' },
                this.make('input', { type: 'checkbox', checked: s.start_frame, onchange: e => {
                    s.start_frame = e.target.checked;
                    this.render();
                } }), afterImage ? ' Start from the picture' : ' Start from the last frame'));
        }
        let notes = this.make('div');
        let sized = () => {
            notes.replaceChildren();
            if (!isImage) {
                let first = this.project.firstClip(), size = first >= 0 && first < i ? this.project.take(first) ?? this.project.sections[first].video : null;
                if (size && (size.width != p.width || size.height != p.height)) {
                    notes.append(this.make('div', { class: 'longvideo-note' }, `S${first + 1} is ${size.width}x${size.height}: joined videos are scaled to fit the first clip's size.`));
                }
            }
        };
        sized();
        return this.make('div', {}, grid, this.resolution(p, isImage ? this.imagePrecision() : LongVideoProject.VideoPrecision, sized), notes);
    }

    /** What SwarmUI rounds the image model's sizes to. */
    imagePrecision() {
        let model = this.info.image_models.find(m => m.name == this.project.settings.image_model);
        let compat = typeof modelsHelpers == 'undefined' ? null : modelsHelpers.compatClasses[model?.class];
        return compat?.resolutionPrecision || 16;
    }

    /** A section's size the way SwarmUI's Resolution group has it: an aspect ratio with a side length, or Custom with a width and height. */
    resolution(p, precision, changed) {
        let box = this.make('div', { class: 'longvideo-resolution' });
        let heading = this.make('div', { class: 'longvideo-resolution-heading' });
        let show = () => {
            heading.textContent = `Resolution: ${p.aspect == 'Custom' ? describeAspectRatio(p.width, p.height) : p.aspect} (${p.width}x${p.height})`;
            changed();
        };
        let names = { '1:1': '1:1 (Square)', '4:3': '4:3 (Old PC)', '3:2': '3:2 (Semi-wide)', '16:9': '16:9 (Standard Widescreen)', '21:9': '21:9 (Ultra-Widescreen)', '2:3': '2:3 (Semi-tall)', '9:16': '9:16 (Tall)', '9:21': '9:21 (Ultra-Tall)' };
        let build = () => {
            let row = this.make('div', { class: 'longvideo-sizes' }, this.choice('Aspect Ratio', p.aspect, [...Object.keys(LongVideoProject.Aspects), 'Custom'].map(a => [a, names[a] ?? a]), v => {
                p.aspect = v;
                LongVideoProject.applySide(p, precision);
                this.store();
                build();
                box.querySelector('select').focus();
            }, 'The shape of the picture. Custom sets a width and height instead'));
            if (p.aspect == 'Custom') {
                row.append(this.slider('Width', p, 'width', 32, 8192, show), this.slider('Height', p, 'height', 32, 8192, show),
                    this.make('button', { class: 'basic-button longvideo-swap', title: 'Swap the width and the height', 'aria-label': 'Swap the width and the height', onclick: () => {
                        [p.width, p.height] = [p.height, p.width];
                        this.store();
                        build();
                        box.querySelector('.longvideo-swap').focus();
                    } }, '\u21C6'));
            }
            else {
                row.append(this.slider('Side Length', p, 'side', 1, LongVideoProject.MaxSide, () => {
                    LongVideoProject.applySide(p, precision);
                    show();
                }, 'The side of a square with about as many pixels as the picture'));
            }
            box.replaceChildren(heading, row);
            show();
        };
        build();
        return box;
    }

    /** A number with SwarmUI's power-of-two slider below it, which steps between the powers of two. Other numbers can be typed. */
    slider(label, object, key, round, limit, changed, title = '') {
        let min = 256, max = 2048;
        let range = this.make('input', { class: 'auto-slider-range', type: 'range', min: min, max: max, step: 1, 'aria-label': `${label} slider` });
        let follow = () => {
            range.value = potToLinear(Math.min(max, Math.max(min, object[key])), max, min, 32);
            updateRangeStyle(range);
        };
        let set = value => {
            object[key] = Math.min(limit, Math.max(64, Math.round(value / round) * round));
            changed();
        };
        let number = this.make('input', { type: 'number', value: object[key], min: 64, max: limit, step: 32, onchange: () => {
            let value = parseFloat(number.value);
            set(isFinite(value) ? value : object[key]);
            number.value = object[key];
            follow();
            this.store();
        } });
        range.addEventListener('input', () => {
            set(linearToPot(parseInt(range.value), max, min, 32));
            number.value = object[key];
            follow();
        });
        range.addEventListener('change', () => this.store());
        let box = this.make('div', { class: 'longvideo-slider', title: title }, this.make('label', {}, label, number), this.make('div', { class: 'auto-slider-range-wrapper' }, range));
        follow();
        return box;
    }

    promptBox(s, i) {
        let area = this.make('textarea', { value: s.prompt, placeholder: 'Prompt. Paste or drop pictures here to add them as references.', 'aria-label': `Section ${i + 1}'s prompt`, oninput: e => {
            s.prompt = e.target.value;
            this.store();
        }, onpaste: e => {
            let files = [...(e.clipboardData?.files ?? [])].filter(f => f.type.startsWith('image/'));
            if (files.length) {
                this.addImages(s, files);
            }
        } });
        let tags = this.make('div', { class: 'longvideo-tags' });
        let refs = this.project.references(i);
        let names = [];
        let isVideo = this.project.mode(i) == 'video';
        if (isVideo) {
            refs.pictures.forEach((path, n) => names.push([`<Picture ${n + 1}>`, n >= refs.automatic ? 'your picture' : path == this.project.take(0)?.path ? 'section 1\'s picture' : 'the previous section\'s picture']));
        }
        if (refs.overlap > 0) {
            names.push(['<Video 1>', `the last ${this.seconds(refs.overlap)} of section ${i}`]);
            if (refs.sound) {
                names.push(['<Audio 1>', 'its sound']);
            }
        }
        if (names.length) {
            tags.append(this.make('span', { class: 'longvideo-hint' }, 'References, to name in the prompt:'));
        }
        for (let [tag, what] of names) {
            tags.append(this.make('button', { class: 'basic-button', title: `Insert ${tag}: ${what}`, onclick: () => {
                area.setRangeText(tag, area.selectionStart, area.selectionEnd, 'end');
                s.prompt = area.value;
                this.store();
                area.focus();
            } }, tag));
        }
        let images = this.make('div', { class: 'longvideo-images' });
        s.images.forEach((m, n) => {
            let name = isVideo ? `Picture ${refs.automatic + n + 1}` : `Picture ${n + 1}`;
            let image = this.make('img', { src: this.url(m.path), alt: name, title: name });
            image.addEventListener('error', () => image.replaceWith(this.make('span', { class: 'longvideo-missing-image', title: 'Its file may have been moved or deleted.' }, 'File not found')));
            images.append(this.make('div', { class: 'longvideo-image' }, image, this.make('div', { class: 'longvideo-image-caption' }, name,
                this.make('button', { class: 'basic-button', title: 'Remove this picture from the section. Its file is kept', 'aria-label': `Remove ${name}`, onclick: () => {
                    s.images = s.images.filter(x => x != m);
                    this.render();
                } }, '×'))));
        });
        if (this.adding.has(s.id)) {
            images.append(this.make('div', { class: 'longvideo-hint' }, 'Adding...'));
        }
        if (s.images.length && !isVideo) {
            images.append(this.make('div', { class: 'longvideo-hint' }, 'Only for image models that take prompt images.'));
        }
        let box = this.make('div', { class: 'longvideo-prompt-box' }, tags, images.childElementCount > 0 && images, area);
        box.addEventListener('dragover', e => {
            e.preventDefault();
            box.classList.add('longvideo-dragover');
        });
        box.addEventListener('dragleave', () => box.classList.remove('longvideo-dragover'));
        box.addEventListener('drop', e => {
            box.classList.remove('longvideo-dragover');
            let files = [...e.dataTransfer.files].filter(f => f.type.startsWith('image/'));
            let path = this.draggedMedia(e);
            if (files.length || path) {
                e.preventDefault();
                e.stopPropagation();
                this.addImages(s, path ? [] : files, path ? [path] : []);
            }
        });
        return box;
    }

    /** The URL of a picture dragged from SwarmUI's own history or image view, or null. */
    draggedMedia(e) {
        if (typeof swarmMediaPathDataType == 'undefined') {
            return null;
        }
        let path = e.dataTransfer.getData(swarmMediaPathDataType);
        return path && isValidMediaPath(path) && getMediaType(path).startsWith('image') ? `${getImageOutPrefix()}/${path}` : null;
    }

    renderOutputs() {
        this.el('join').style.display = this.project.unjoined() ? '' : 'none';
        this.el('join').disabled = this.busy;
        let list = [...this.project.outputs].reverse().map(o => this.make('div', { class: 'longvideo-output' },
            this.make('button', { title: 'Play', onclick: () => this.view(o) }, this.make('video', { class: 'longvideo-thumb', src: this.url(o.path), muted: true, preload: 'metadata', tabIndex: -1 }), this.seconds(o.frames)),
            this.make('button', { class: 'basic-button longvideo-remove', title: 'Remove from this list. The file is kept', 'aria-label': 'Remove from this list', onclick: () => {
                this.project.outputs = this.project.outputs.filter(x => x != o);
                this.render();
            } }, '×')));
        if (this.running?.kind == 'join') {
            list.unshift(this.make('div', { class: 'longvideo-hint' }, 'Joining...'));
        }
        else if (list.length == 0) {
            list.push(this.make('div', { class: 'longvideo-hint' }, 'Videos made of every section appear here.'));
        }
        this.el('outputs').replaceChildren(...list);
    }

    view(output) {
        let video = this.el('viewer_video');
        video.src = this.url(output.path);
        this.el('viewer_info').textContent = `${this.seconds(output.frames)}, ${output.width}x${output.height}`;
        this.el('viewer_download').href = this.url(output.path);
        this.el('viewer').showModal();
        video.play().catch(() => {});
    }

    // ---- settings ----

    renderSettings() {
        let settings = this.project.settings;
        let modelOptions = (names, value, none) => {
            let options = [['', none], ...names.map(n => [n, n])];
            if (value && !names.includes(value)) {
                options.push([value, `${value} (not found)`]);
            }
            return options;
        };
        let changed = () => {
            let before = JSON.stringify(this.lastFamily ?? null);
            this.lastFamily = this.project.family();
            if (JSON.stringify(this.lastFamily) != before) {
                this.project.applyFamily();
            }
            this.store();
            this.renderSettings();
        };
        this.lastFamily = this.project.family();
        let loraList = (key, classes) => {
            let box = this.make('div');
            settings[key].forEach((l, n) => box.append(this.make('div', { class: 'longvideo-lora' }, this.make('span', {}, l.name),
                this.make('input', { type: 'number', value: l.weight, step: 0.05, min: -20, max: 20, title: 'Weight', 'aria-label': `Weight of ${l.name}`, onchange: e => {
                    let weight = parseFloat(e.target.value);
                    l.weight = isFinite(weight) ? weight : 1;
                    e.target.value = l.weight;
                    this.store();
                } }),
                this.make('button', { class: 'basic-button', 'aria-label': `Remove ${l.name}`, onclick: () => {
                    settings[key].splice(n, 1);
                    changed();
                } }, '×'))));
            let available = this.info.loras.filter(l => (!l.class || classes.includes(l.class)) && !settings[key].some(x => x.name == l.name));
            box.append(this.make('select', { 'aria-label': 'Add a LoRA', onchange: e => {
                if (e.target.value) {
                    settings[key].push({ name: e.target.value, weight: 1 });
                    changed();
                }
            } }, this.make('option', { value: '' }, 'Add a LoRA...'), ...available.map(l => this.make('option', { value: l.name }, l.name))));
            return box;
        };
        let select = (key, names, none) => {
            let box = this.make('select', { onchange: e => {
                settings[key] = e.target.value;
                if (key == 'image_model') {
                    this.applyImageSize();
                }
                changed();
            } }, ...modelOptions(names, settings[key], none).map(o => this.make('option', { value: o[0] }, o[1])));
            box.value = settings[key];
            return box;
        };
        let muteSections = () => {
            let video = this.el('timeline').querySelector('.longvideo-player video');
            if (video) {
                video.muted = !this.project.hasSound;
            }
        };
        let imageClass = this.info.image_models.find(m => m.name == settings.image_model)?.class ?? '';
        let groups = [
            this.make('div', { class: 'longvideo-group' }, this.make('label', {}, 'Video model', select('video_model', this.info.video_models, 'Choose a MiniMax H3 model...')), loraList('video_loras', ['minimax-h3'])),
            this.make('div', { class: 'longvideo-group' }, this.make('label', {}, 'Image model (optional)', select('image_model', this.info.image_models.map(m => m.name), 'None')),
                settings.image_model && loraList('image_loras', [imageClass]),
                this.make('div', { class: 'longvideo-hint' }, 'Used when section 1 makes a picture.')),
            this.make('div', { class: 'longvideo-group' }, this.make('label', { class: 'longvideo-check' }, this.make('input', { type: 'checkbox', checked: settings.anchor, onchange: e => {
                settings.anchor = e.target.checked;
                this.store();
            } }), ' Give section 1\'s picture to every section as a reference')),
            this.make('div', { class: 'longvideo-group' },
                this.make('label', { class: 'longvideo-check' }, this.make('input', { type: 'checkbox', checked: settings.match_brightness, onchange: e => {
                    settings.match_brightness = e.target.checked;
                    this.store();
                } }), ' Match each section\'s brightness to the one before it'),
                this.make('div', { class: 'longvideo-hint' }, 'Sections come out a little darker than what they continue, and that adds up. This applies to sections run from now on.'),
                this.make('label', { class: 'longvideo-check' }, this.make('input', { type: 'checkbox', checked: this.project.hasSound, disabled: settings.pass_sound, onchange: e => {
                    settings.sound = e.target.checked;
                    muteSections();
                    this.render();
                    this.renderSettings();
                } }), ' Sound'),
                this.make('div', { class: 'longvideo-hint' }, 'Off, sections play muted and joined videos have no sound. The sections\' files keep theirs.'),
                this.make('label', { class: 'longvideo-check' }, this.make('input', { type: 'checkbox', checked: settings.blend_sound, disabled: !this.project.hasSound, onchange: e => {
                    settings.blend_sound = e.target.checked;
                    this.render();
                } }), ' Blend the sound between sections'),
                this.make('div', { class: 'longvideo-hint' }, 'Joined videos fade each section\'s sound into the next over a second. Needs no new run, only Join now.'),
                this.make('label', { class: 'longvideo-check' }, this.make('input', { type: 'checkbox', checked: settings.pass_sound, onchange: e => {
                    settings.pass_sound = e.target.checked;
                    muteSections();
                    this.render();
                    this.renderSettings();
                } }), ' Pass the sound from the previous section'),
                this.make('div', { class: 'longvideo-hint' }, 'The overlap\'s sound goes with its video, as <Audio 1>, for the new section\'s own sound to follow. Only where there is an overlap. Turns Sound on.'))
        ];
        let size = this.cache ? `${this.cache.files} ${this.cache.files == 1 ? 'file' : 'files'}, ${this.megabytes(this.cache.bytes)}` : '';
        groups.push(this.make('div', { class: 'longvideo-group' },
            this.make('div', { class: 'longvideo-lora' }, this.make('span', {}, `Cached videos and pictures: ${size || '...'}`),
                this.make('button', { class: 'basic-button', disabled: !this.cache?.files || this.busy, onclick: () => this.clearCache() }, 'Clear cached videos')),
            this.make('div', { class: 'longvideo-hint' }, 'Files made while SwarmUI\'s Save Files is off, in every project. Your outputs folder isn\'t touched.')));
        if (this.info.video_models.length == 0) {
            groups.unshift(this.make('div', { class: 'longvideo-note' }, 'SwarmUI lists no MiniMax H3 models.'));
        }
        this.el('settings_body').replaceChildren(...groups);
    }

    megabytes(bytes) {
        return bytes >= 1e9 ? `${(bytes / 1e9).toFixed(2)} GB` : `${(bytes / 1e6).toFixed(1)} MB`;
    }

    /** Reads how much is cached, for the settings. */
    loadCache() {
        genericRequest('LongVideoCache', {}, data => {
            this.cache = data;
            if (!this.el('settings_overlay').hidden) {
                this.renderSettings();
            }
        }, 0, e => this.status(`${e}`, true));
    }

    clearCache() {
        if (this.busyRefuses() || !confirm(`Delete all ${this.cache.files} cached videos and pictures (${this.megabytes(this.cache.bytes)})?\n\nThis includes every project's takes, pasted images and joined videos that were made with Save Files off, saved projects and this one too. It can't be undone.`)) {
            return;
        }
        genericRequest('LongVideoClearCache', {}, data => {
            this.project.dropCached();
            this.status(`Deleted ${data.deleted} cached files.${data.failed ? ` ${data.failed} couldn't be deleted.` : ''}`, data.failed > 0);
            this.render();
            this.loadCache();
        }, 0, e => this.status(`${e}`, true));
    }

    /** Section 1's picture starts at the image model's own side length, until it has been run. A custom size stays. */
    applyImageSize() {
        let model = this.info.image_models.find(m => m.name == this.project.settings.image_model);
        let first = this.project.sections[0];
        if (model?.width > 0 && model?.height > 0 && !first.takes.some(t => t.kind == 'image')) {
            first.image.side = Math.round(Math.sqrt(model.width * model.height));
            LongVideoProject.applySide(first.image, this.imagePrecision());
        }
    }
}

let longVideoTab = new LongVideoTab();

document.addEventListener('DOMContentLoaded', () => {
    let tab = document.getElementById('maintab_longvideo');
    if (tab) {
        // SwarmUI's session isn't open yet when the page loads, so the lists are read when the tab is first shown
        tab.addEventListener('shown.bs.tab', () => {
            if (longVideoTab.ready) {
                longVideoTab.loadInfo();
            }
            else {
                longVideoTab.init();
            }
        });
        if (tab.classList.contains('active')) {
            longVideoTab.init();
        }
    }
});
