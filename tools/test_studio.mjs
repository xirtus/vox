// Exercise the shipped controller, worklet and WASM without an audio device.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';

const read = file => fs.readFileSync(new URL('../docs/' + file, import.meta.url));
const page = read('index.html').toString().split('<script>')[1].split('</script>')[0];
new vm.Script(page);
let Processor;
vm.runInNewContext(read('vox-worklet.js').toString(), {
  sampleRate: 48000, WebAssembly,
  AudioWorkletProcessor: class { port = { postMessage() {} }; },
  registerProcessor(name, ctor) {
    assert.equal(name, 'vox-rt-processor');
    Processor = ctor;
  }
});
const processor = new Processor();
await processor.port.onmessage({data: {type: 'init', voiceIdx: 0, wasmBytes: read('moan_vox.wasm')}});
assert.ok(processor.ready);
const state = { voiceIdx: 0, selectedMode: 'Natural', modeWeights: {Natural:{pitch:1,timbre:1,pron:1}},
  params:{loudness:0,tension:0,breath:0.16,voicing:0.94,gender:0,toneShift:0,mouth:0.6,
          vibRate:5.6,vibDepth:0.28,choir:1,choirSep:0.35,pitchDevCents:0},
  vowelXY:{x:0.6,y:0.8},fx:{revMix:26},singMode:'sing'};
const engine = vm.runInNewContext(page.slice(page.indexOf('const PHONEME_INDEX_MAP'),
  page.indexOf('const engine = new MoanVoxWasmEngine')) + '\nnew MoanVoxWasmEngine()', {
    state, TextEncoder, getEffectiveParams:()=>state.params, computeFormantsFromXY:()=>({f:[]}), midiToHz:()=>196
});
engine.ctx = {state:'running'};
engine.wasmReady = true;
const messages = [];
engine.node = {port:{postMessage(data) {messages.push(data); processor.port.onmessage({data});}}};
const signatures = new Set();
for (let i=0;i<12;i++) {
  state.voiceIdx = i;
  messages.length = 0;
  engine.noteOn('key', 55, {lyric:'sing'});
  assert.equal(messages.find(m=>m.type==='loadVoice').voiceIdx, i);
  assert.equal(messages.find(m=>m.cc===11).val,89);
  assert.ok(messages.every(m=>m.type!=='cc'||Number.isFinite(m.val)));
  const out = [new Float32Array(128),new Float32Array(128)];
  let energy=0;
  for (let block=0;block<140;block++) {
    processor.process([], [out]);
    for(const channel of out) for(const x of channel) {
      assert.ok(Number.isFinite(x) && Math.abs(x)<=1);
      energy+=x*x;
    }
  }
  assert.ok(energy>0);
  signatures.add(energy);
  engine.noteOff('key');
}
assert.equal(signatures.size,12);
console.log('12 studio presets routed, 12 distinct non-silent stereo renders');
