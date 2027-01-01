// SwarmUI replaces cards when settings change. Reattach on its list refresh.
(() => {
    let state = { running: false }, initialized = false;
    // SwarmUI can serve new JS alongside a DLL cached by Git revision.
    // Never send a calibration or rollback to a route that used to update unconditionally.
    const routes = {
        update: 'ComfyRustRebuildBackend',
        calibrate: 'ComfyRustCalibrateGPU',
        rollback: 'ComfyRustRollbackBackend'
    };
    const actions = {
        update: ['Update Backend', 'Updating…', 'Fetch origin/master and rebuild the linked server? Idle backends using this script or the default launcher will restart. Local changes and busy backends block the update.'],
        calibrate: ['Calibrate GPU', 'Calibrating…', 'Benchmark the selected GPU and apply a new profile? This stops and restarts idle comfy-rust backends on this GPU. Close other GPU workloads first. The previous profile file is kept. An explicit --gpu-profile moves from ExtraArgs into GPUProfile.'],
        rollback: ['Roll Back', 'Restoring…', 'Restore the previous server executable and restart backends using this script or the default launcher? Git, extension files and settings will stay as they are.']
    };
    function render() {
        if (!permissions.hasPermission('manage_extensions') || !permissions.hasPermission('restart_backends')) return;
        for (const backend of Object.values(backends_loaded)) {
            if (backend.type !== 'comfy_rust_selfstart') continue;
            const card = document.getElementById('backend-card-' + backend.id);
            const logs = card?.querySelector('.backend-log-view-button');
            if (!logs) continue;
            for (const [action, [title, busy]] of Object.entries(actions)) {
                const cls = 'comfy-rust-' + action;
                let button = card.querySelector('.' + cls);
                if (!button) {
                    button = document.createElement('button');
                    button.type = 'button';
                    button.className = 'basic-button comfy-rust-update-action ' + cls;
                    button.addEventListener('click', () => start(backend.id, action));
                    if (action === 'update') logs.after(button);
                    else logs.parentElement.insertBefore(button, card.querySelector('.backend-last-used-time'));
                }
                button.hidden = (action === 'rollback' && !state.rollback)
                    || (action === 'calibrate' && !permissions.hasPermission('edit_backends'));
                button.disabled = state.running || !backend.enabled || !['running', 'errored'].includes(backend.status);
                button.textContent = state.running && state.operation === action ? busy : title;
            }
            if (!card.querySelector('.comfy-rust-update-status')) {
                const line = document.createElement('div');
                line.className = 'comfy-rust-update-status';
                line.setAttribute('role', 'status');
                logs.parentElement.after(line);
            }
            const status = card.querySelector('.comfy-rust-update-status');
            const text = String(state.backend) === String(backend.id) ? state.message : '';
            if (status.textContent !== text) status.textContent = text;
            status.hidden = !text;
            if (!initialized) {
                initialized = true;
                poll();
            }
        }
    }
    function receive(data) {
        state = data;
        render();
        if (data.running) setTimeout(poll, 2000);
    }
    function poll() {
        const previous = state;
        genericRequest('ComfyRustUpdateStatus', {}, data => {
            if (state === previous) receive(data);
        }, 0, () => {
            if (state === previous && state.running) {
                state.message = 'Waiting for backend status. Check Server → Logs if this continues.';
                render();
                setTimeout(poll, 5000);
            }
        });
    }
    function start(backend, action) {
        if (state.running || !confirm(actions[action][2])) return;
        state = { ...state, backend, operation: action, running: true, message: 'Starting…' };
        render();
        genericRequest(routes[action], { backend }, receive, 0,
            error => receive({ ...state, backend, running: false, message: String(error) }));
    }
    sessionReadyCallbacks.push(() => {
        if (typeof backendsRevisedCallbacks === 'undefined') return;
        if (!backendsRevisedCallbacks.includes(render)) backendsRevisedCallbacks.push(render);
        render();
    });
})();
