import assert from 'node:assert/strict';
import test from 'node:test';
import { playSample } from '../lib/sample.ts';

test('switching between raw and clean keeps one playback clock and releases audio on stop', async (t) => {
  const channels = [];
  let starts = 0;
  let closes = 0;
  const original = globalThis.AudioContext;
  t.after(() => { globalThis.AudioContext = original; });
  t.mock.method(globalThis, 'fetch', async () => new Response(new Uint8Array()));
  globalThis.AudioContext = class {
    resume() {}
    decodeAudioData() { return { numberOfChannels: 2 }; }
    createBufferSource() { return { connect() {}, start() { starts++; } }; }
    createChannelSplitter() { return { connect(node, i) { channels[i] = node.gain; } }; }
    createGain() { return { connect() {}, gain: { setTargetAtTime(value) { this.value = value; } } }; }
    createAnalyser() { return { connect() {} }; }
    close() { closes++; }
  };
  const controller = new AbortController();
  const sample = await playSample(false, controller.signal, () => {});
  const levels = () => channels.map(gain => gain.value);
  assert.deepEqual(levels(), [1, 0]);
  sample.setOn(true);
  assert.deepEqual(levels(), [0, 1]);
  sample.setOn(false);
  assert.deepEqual(levels(), [1, 0]);
  assert.equal(starts, 1);
  sample.stop();
  controller.abort();
  assert.equal(closes, 1);
});
