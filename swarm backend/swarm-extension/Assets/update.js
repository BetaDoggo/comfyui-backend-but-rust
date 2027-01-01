// SwarmUI replaces cards when settings change. Reattach on its list refresh.
(() => {
    let state = { running: false }, initialized = false;
    function render() {
        if (!permissions.hasPermission('manage_extensions') || !permissions.hasPermission('restart_backends')) return;
        for (const backend of Object.values(backends_loaded)) {
            if (backend.type !== 'comfy_rust_selfstart') continue;
            const card = document.getElementById('backend-card-' + backend.id);
            const logs = card?.querySelector('.backend-log-view-button');
            if (!logs) continue;
            let button = card.querySelector('.comfy-rust-update');
            if (!button) {
                button = document.createElement('button');
                button.type = 'button';
                button.className = 'basic-button comfy-rust-update';
                button.addEventListener('click', () => start(backend.id));
                logs.after(button);
                const status = document.createElement('div');
                status.className = 'comfy-rust-update-status';
                status.setAttribute('role', 'status');
                logs.parentElement.after(status);
            }
            button.disabled = state.running || !backend.enabled || !['running', 'errored'].includes(backend.status);
            button.textContent = state.running ? 'Updating…' : 'Update Backend';
            button.title = 'Fetch origin/master and rebuild the installer-linked server';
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
                state.message = 'Waiting for update status. Check Server → Logs if this continues.';
                render();
                setTimeout(poll, 5000);
            }
        });
    }
    function start(backend) {
        if (state.running || !confirm('Update the linked repository from origin/master and rebuild? This updates the extension’s checkout. Check that your Start Script uses it. Enabled backends using this script or the default launcher will restart with their existing settings. This may take several minutes. Busy backends and local changes block the update.')) return;
        state = { backend, running: true, message: 'Requesting update…' };
        render();
        genericRequest('ComfyRustUpdateBackend', { backend }, receive, 0,
            error => receive({ backend, running: false, message: String(error) }));
    }
    sessionReadyCallbacks.push(() => {
        if (typeof backendsRevisedCallbacks === 'undefined') return;
        if (!backendsRevisedCallbacks.includes(render)) backendsRevisedCallbacks.push(render);
        render();
    });
})();
