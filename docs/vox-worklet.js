// AudioWorkletProcessor for moan_vox.wasm (Pure-Rust physical-modeling human voice).
class VoxRtProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ready = false;
    this.exp = null;
    this.outL = null;
    this.outR = null;
    this.tract = null;
    this.frameTick = 0;

    this.port.onmessage = async (ev) => {
      const msg = ev.data;
      if (!msg) return;
      if (msg.type === 'init') {
        try {
          const { instance } = await WebAssembly.instantiate(msg.wasmBytes, {});
          this.exp = instance.exports;
          this.exp.vox_init(sampleRate, msg.voiceIdx || 0);
          const mem = this.exp.memory.buffer;
          this.outL = new Float32Array(mem, this.exp.vox_out_l_ptr(), 128);
          this.outR = new Float32Array(mem, this.exp.vox_out_r_ptr(), 128);
          this.tract = new Float32Array(mem, this.exp.vox_tract_profile_ptr(), 16);
          this.ready = true;
          this.port.postMessage({ type: 'ready' });
        } catch (err) {
          this.port.postMessage({ type: 'error', message: String(err) });
        }
        return;
      }
      if (!this.ready || !this.exp) return;

      switch (msg.type) {
        case 'loadVoice':
          this.exp.vox_load_voice(msg.voiceIdx | 0);
          break;
        case 'noteOn':
          this.exp.vox_note_on(msg.note & 127, msg.vel & 127);
          break;
        case 'noteOff':
          this.exp.vox_note_off(msg.note & 127);
          break;
        case 'cc':
          this.exp.vox_cc(msg.cc & 127, msg.val & 127);
          break;
        case 'pitchBend':
          this.exp.vox_pitch_bend(msg.val14 | 0);
          break;
        case 'setPhoneme':
          this.exp.vox_set_phoneme(msg.idx | 0);
          break;
        case 'clearPhonemes':
          this.exp.vox_clear_phonemes();
          break;
        case 'setMode':
          this.exp.vox_set_mode(msg.modeIdx | 0);
          break;
        case 'singWord': {
          const raw = msg.bytes;
          const len = Math.min(raw.length, 512);
          if (len > 0 && this.exp.vox_text_buf_ptr && this.exp.vox_sing_word) {
            const ptr = this.exp.vox_text_buf_ptr();
            new Uint8Array(this.exp.memory.buffer, ptr, len).set(raw.subarray(0, len));
            this.exp.vox_sing_word(ptr, len, msg.durMs || 450);
          }
          break;
        }
        case 'queuePhoneme':
          this.exp.vox_queue_phoneme(msg.idx | 0, msg.durMs || 120, msg.strength || 0.75);
          break;
        case 'panic':
          this.exp.vox_panic();
          break;
      }
    };
  }

  process(_inputs, outputs) {
    const out = outputs[0];
    if (!out || out.length === 0) return true;
    const chL = out[0];
    const chR = out[1] || out[0];
    if (!this.ready || !this.exp) {
      chL.fill(0);
      if (out[1]) chR.fill(0);
      return true;
    }

    const n = Math.min(128, chL.length);
    this.exp.vox_render(n);

    // Refresh views if WASM memory grew
    if (this.outL.buffer !== this.exp.memory.buffer) {
      const mem = this.exp.memory.buffer;
      this.outL = new Float32Array(mem, this.exp.vox_out_l_ptr(), 128);
      this.outR = new Float32Array(mem, this.exp.vox_out_r_ptr(), 128);
      this.tract = new Float32Array(mem, this.exp.vox_tract_profile_ptr(), 16);
    }

    chL.set(this.outL.subarray(0, n));
    if (out[1]) chR.set(this.outR.subarray(0, n));

    this.frameTick++;
    if ((this.frameTick & 3) === 0) {
      this.port.postMessage({ type: 'tract', profile: Array.from(this.tract) });
    }
    return true;
  }
}

registerProcessor('vox-rt-processor', VoxRtProcessor);
