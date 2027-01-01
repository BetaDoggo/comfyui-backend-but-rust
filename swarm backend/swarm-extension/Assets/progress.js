// The standard Generate handler owns the preview and removes its progress
// wrapper at completion. Keep the stage in that wrapper for this batch only.
sessionReadyCallbacks.push(() => {
    if (typeof mainGenHandler === 'undefined') return;
    const handler = mainGenHandler;
    if (handler.comfyRustStages || typeof handler.internalHandleData !== 'function' || typeof handler.getDiv !== 'function') return;
    handler.comfyRustStages = true;
    const original = handler.internalHandleData;
    handler.internalHandleData = function (...args) {
        const result = original.apply(this, args);
        const [data, images] = args;
        const progress = data?.gen_progress;
        if (typeof progress?.comfy_rust_stage !== 'string') return result;
        const holder = images?.[progress.batch_index];
        const bar = holder && this.getDiv(holder)?.querySelector('.image-preview-progress-wrapper');
        if (bar) {
            const seconds = progress.comfy_rust_eta;
            let text = progress.comfy_rust_stage;
            if (text && Number.isFinite(seconds) && seconds > 0) {
                const eta = seconds < 60 ? `${seconds}s` : `${Math.floor(seconds / 60)}m ${seconds % 60}s`;
                text += ` · ~${eta}`;
            }
            if (text) bar.dataset.rustStage = text;
            else delete bar.dataset.rustStage;
        }
        return result;
    };
});
