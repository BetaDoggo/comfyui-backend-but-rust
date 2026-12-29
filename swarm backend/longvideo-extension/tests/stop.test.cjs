// Exercise the tab's WebSocket state transitions without opening a connection or starting SwarmUI.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { test } = require('node:test');
const vm = require('node:vm');

const source = fs.readFileSync(path.join(__dirname, '../Assets/longvideo.js'), 'utf8');
const WebSocket = { CONNECTING: 0, OPEN: 1 };

function start(readyState) {
    const events = { sent: [], done: [], errors: [] };
    const socket = new EventTarget();
    socket.readyState = readyState;
    socket.send = message => events.sent.push(JSON.parse(message));
    const tab = vm.runInNewContext(source + '\nlongVideoTab', {
        WebSocket,
        document: { addEventListener() {} },
        makeWSRequest(call, input, receive) {
            socket.receive = receive;
            return socket;
        },
        setInterval() { return 1; },
        clearInterval() {}
    });
    tab.render = tab.status = () => {};
    tab.start('test', {}, {}, 'take', take => events.done.push(take), error => events.errors.push(error));
    return { tab, socket, events };
}

for (const state of ['CONNECTING', 'OPEN']) {
    test('Stop during ' + state + ' sends one interrupt and suppresses a late take', () => {
        const { tab, socket, events } = start(WebSocket[state]);
        tab.queue = {};
        tab.stop();
        tab.stop();
        assert.equal(tab.queue, null);
        if (state === 'CONNECTING') {
            assert.equal(events.sent.length, 0);
            socket.readyState = WebSocket.OPEN;
            socket.dispatchEvent(new Event('open'));
        }
        socket.receive({ take: { path: 'late.mp4' } });
        socket.dispatchEvent(new Event('close'));
        assert.deepEqual(events, { sent: [{ interrupt: true }], done: [], errors: ['Interrupted.'] });
        assert.equal(tab.running, null);
    });
}

test('A normal take completes once even when followed by close', () => {
    const { tab, socket, events } = start(WebSocket.OPEN);
    const take = { path: 'clip.mp4' };
    socket.receive({ take });
    socket.dispatchEvent(new Event('close'));
    assert.deepEqual(events, { sent: [], done: [take], errors: [] });
    assert.equal(tab.running, null);
});
