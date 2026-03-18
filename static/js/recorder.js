/**
 * recorder.js — AudioWorklet + ScriptProcessor fallback
 * getRMS() for live volume meter (#1)
 */
class Recorder {
  constructor(workletUrl) {
    this._workletUrl = workletUrl;
    this._audioCtx = this._analyser = this._worklet = this._processor = this._stream = null;
    this._pcmChunks = []; this._sampleRate = 0; this._method = null;
    this._rmsBuf = new Uint8Array(0);
  }
  get sampleRate() { return this._sampleRate; }
  get method()     { return this._method; }

  async start(stream) {
    this._pcmChunks = []; this._stream = stream;
    this._audioCtx  = new (window.AudioContext || window.webkitAudioContext)();
    if (this._audioCtx.state === 'suspended') await this._audioCtx.resume();
    this._sampleRate = this._audioCtx.sampleRate;
    const src = this._audioCtx.createMediaStreamSource(stream);
    this._analyser = this._audioCtx.createAnalyser();
    this._analyser.fftSize = 512; this._analyser.smoothingTimeConstant = 0.25;
    this._rmsBuf = new Uint8Array(this._analyser.frequencyBinCount);
    src.connect(this._analyser);

    if (window.AudioWorklet && this._workletUrl) {
      try {
        await this._audioCtx.audioWorklet.addModule(this._workletUrl);
        this._worklet = new AudioWorkletNode(this._audioCtx, 'pcm-processor');
        this._worklet.port.onmessage = ({ data }) => {
          if (data.type === 'pcm') this._pcmChunks.push(new Float32Array(data.chunk));
        };
        src.connect(this._worklet); this._worklet.connect(this._audioCtx.destination);
        this._method = 'worklet'; return this._analyser;
      } catch (err) {
        console.warn('AudioWorklet failed, using ScriptProcessor:', err.message);
        if (this._worklet) { try { this._worklet.disconnect(); } catch(_){} this._worklet = null; }
      }
    }
    this._processor = this._audioCtx.createScriptProcessor(4096, 1, 1);
    this._processor.onaudioprocess = e =>
      this._pcmChunks.push(new Float32Array(e.inputBuffer.getChannelData(0)));
    src.connect(this._processor); this._processor.connect(this._audioCtx.destination);
    this._method = 'script-processor'; return this._analyser;
  }

  getRMS() {
    if (!this._analyser) return 0;
    this._analyser.getByteTimeDomainData(this._rmsBuf);
    let sum = 0;
    for (let i = 0; i < this._rmsBuf.length; i++) { const s=(this._rmsBuf[i]-128)/128; sum+=s*s; }
    return Math.sqrt(sum / this._rmsBuf.length);
  }

  stop() {
    return new Promise(resolve => {
      const finish = () => {
        const total = this._pcmChunks.reduce((s,c) => s+c.length, 0);
        const merged = new Float32Array(total); let pos = 0;
        for (const c of this._pcmChunks) { merged.set(c, pos); pos += c.length; }
        resolve(encodeWAV(merged, this._sampleRate)); this._cleanup();
      };
      if (this._worklet)   { try { this._worklet.disconnect();   } catch(_){} }
      if (this._processor) { try { this._processor.disconnect(); } catch(_){} }
      if (this._stream)    { this._stream.getTracks().forEach(t => t.stop()); }
      setTimeout(finish, this._method === 'worklet' ? 80 : 0);
    });
  }
  getAnalyser() { return this._analyser; }
  _cleanup() {
    if (this._audioCtx) this._audioCtx.close().catch(()=>{});
    this._audioCtx = this._analyser = this._worklet = this._processor = this._stream = null;
    this._pcmChunks = [];
  }
}

function encodeWAV(samples, sr) {
  const ch=1,bps=16,bl=2,br=sr*2,dl=samples.length*2;
  const buf=new ArrayBuffer(44+dl); const v=new DataView(buf);
  const ws=(o,s)=>{for(let i=0;i<s.length;i++) v.setUint8(o+i,s.charCodeAt(i));};
  ws(0,'RIFF'); v.setUint32(4,36+dl,true); ws(8,'WAVE'); ws(12,'fmt ');
  v.setUint32(16,16,true); v.setUint16(20,1,true); v.setUint16(22,ch,true);
  v.setUint32(24,sr,true); v.setUint32(28,br,true); v.setUint16(32,bl,true);
  v.setUint16(34,bps,true); ws(36,'data'); v.setUint32(40,dl,true);
  let off=44;
  for(let i=0;i<samples.length;i++,off+=2){
    const s=Math.max(-1,Math.min(1,samples[i]));
    v.setInt16(off,s<0?s*0x8000:s*0x7FFF,true);
  }
  return new Blob([buf],{type:'audio/wav'});
}
