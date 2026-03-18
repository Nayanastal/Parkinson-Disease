/**
 * worklet-processor.js
 * AudioWorklet processor — runs in the audio rendering thread.
 * Streams raw PCM chunks back to the main thread via postMessage.
 *
 * Registered as: 'pcm-processor'
 *
 * NOTE: This file MUST be served over HTTP(S) (not file://).
 * In development, Flask serves it as a static asset.
 */
class PCMProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super(options);
    // No internal buffer needed — we stream chunks directly
  }

  /**
   * Called by the audio engine every ~128 samples (at 44.1 kHz ≈ 2.9 ms).
   * @param {Float32Array[][]} inputs  - [channel][samples]
   * @returns {boolean} true = keep processor alive
   */
  process(inputs) {
    const input = inputs[0];
    if (input && input.length > 0 && input[0].length > 0) {
      // Clone — the engine reuses the underlying buffer after this call
      this.port.postMessage({ type: 'pcm', chunk: input[0].slice() });
    }
    return true;
  }
}

registerProcessor('pcm-processor', PCMProcessor);
