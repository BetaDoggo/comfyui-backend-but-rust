const test = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const fs = require('node:fs');

test('update button checks permissions, survives card refresh and tracks the shared update', () => {
    const requests = [], timers = [], sessionReadyCallbacks = [], backendsRevisedCallbacks = [];
    const elements = {};
    let allowed = false, confirmed = false, insertions = 0;
    const card = { querySelector: key => elements[key] };
    elements['.backend-log-view-button'] = {
        after(button) { elements['.comfy-rust-update'] = button; insertions++; },
        parentElement: {
            after(status) { elements['.comfy-rust-update-status'] = status; },
            insertBefore(button) { elements['.' + button.className.split(' ').at(-1)] = button; }
        }
    };
    vm.runInNewContext(fs.readFileSync(require.resolve('../swarm-extension/Assets/update.js'), 'utf8'), {
        sessionReadyCallbacks, backendsRevisedCallbacks,
        backends_loaded: {
            4: { id: 4, type: 'comfy_rust_selfstart', enabled: true, status: 'running' },
            5: { id: 5, type: 'comfyui', enabled: true, status: 'running' }
        },
        permissions: { hasPermission: p => p === 'manage_extensions' || allowed },
        document: {
            getElementById(id) { assert.equal(id, 'backend-card-4'); return card; },
            createElement() { return { setAttribute() {}, addEventListener(k, f) { this[k] = f; } }; }
        },
        confirm: () => confirmed,
        setTimeout: f => timers.push(f),
        genericRequest: (route, args, ok) => requests.push({ route, args, ok })
    });
    sessionReadyCallbacks[0]();
    assert.equal(insertions, 0);
    allowed = true;
    const render = backendsRevisedCallbacks[0];
    render();
    render();
    assert.equal(insertions, 1);
    assert.equal(elements['.comfy-rust-rollback'].hidden, true);
    assert.equal(elements['.comfy-rust-calibrate'].hidden, false);
    const button = elements['.comfy-rust-update'];
    button.click();
    assert.equal(requests.length, 1);
    confirmed = true;
    button.click();
    button.click();
    assert.equal(requests.length, 2);
    assert.equal(requests[1].route, 'ComfyRustRebuildBackend');
    assert.equal(requests[1].args.backend, 4);
    requests[1].ok({ running: true, backend: 4, message: 'Building' });
    requests[0].ok({ running: false });
    assert.equal(button.disabled, true);
    delete elements['.comfy-rust-update'];
    render();
    assert.equal(elements['.comfy-rust-update-status'].textContent, 'Building');
    timers.shift()();
    assert.equal(requests[2].route, 'ComfyRustUpdateStatus');
    requests[2].ok({ running: false, backend: 4, message: 'Build failed' });
    assert.equal(elements['.comfy-rust-update'].disabled, false);
    assert.equal(elements['.comfy-rust-update-status'].textContent, 'Build failed');
    // A backend restart can replace the card between calibrations.
    for (let attempt = 0; attempt < 2; attempt++) {
        const count = requests.length;
        elements['.comfy-rust-calibrate'].click();
        elements['.comfy-rust-calibrate'].click();
        assert.equal(requests.length, count + 1);
        const request = requests[count];
        assert.equal(request.route, 'ComfyRustCalibrateGPU');
        assert.equal(request.args.backend, 4);
        request.ok({ running: true, backend: 4, operation: 'calibrate' });
        delete elements['.comfy-rust-calibrate'];
        render();
        assert.equal(elements['.comfy-rust-calibrate'].textContent, 'Calibrating…');
        assert.equal(elements['.comfy-rust-update'].textContent, 'Update Backend');
        timers.shift()();
        assert.equal(requests.at(-1).route, 'ComfyRustUpdateStatus');
        requests.at(-1).ok({ running: false, backend: 4, rollback: true, message: 'Done' });
    }
    assert.equal(elements['.comfy-rust-rollback'].hidden, false);
    elements['.comfy-rust-rollback'].click();
    assert.equal(requests.at(-1).route, 'ComfyRustRollbackBackend');
});
