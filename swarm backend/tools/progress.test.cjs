const test = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const fs = require('node:fs');

test('only active Rust batches get a stage, and the existing handler still runs once', () => {
    const ready = [], images = {}, requests = [];
    const handler = {
        getDiv: holder => ({ querySelector: () => holder.bar }),
        internalHandleData(data, batch) {
            requests.push(data);
            const id = data.gen_progress.batch_index;
            batch[id] ??= { bar: { dataset: {} } };
            return id;
        }
    };
    vm.runInNewContext(fs.readFileSync(require.resolve('../swarm-extension/Assets/progress.js'), 'utf8'),
        { sessionReadyCallbacks: ready, mainGenHandler: handler });
    ready[0]();
    ready[0]();
    const send = (batch_index, comfy_rust_stage) =>
        handler.internalHandleData({ gen_progress: { batch_index, comfy_rust_stage } }, images);
    assert.equal(send(1, 'Loading model'), 1);
    send(2);
    assert.equal(images[1].bar.dataset.rustStage, 'Loading model');
    assert.deepEqual(images[2].bar.dataset, {});
    handler.internalHandleData({ gen_progress: { batch_index: 1, comfy_rust_stage: 'Sampling', comfy_rust_eta: 63 } }, images);
    assert.equal(images[1].bar.dataset.rustStage, 'Sampling · ~1m 3s');
    send(1, 'Sampling');
    assert.equal(images[1].bar.dataset.rustStage, 'Sampling');
    send(1, '');
    assert.deepEqual(images[1].bar.dataset, {});
    assert.equal(requests.length, 5);
});
