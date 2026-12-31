/**
 * Kaldi-compatible 80-bin log-mel filterbank for TinyASR Zipformer2:
 * 25 ms Povey window every 10 ms (160 samples @ 16 kHz), DC removal,
 * pre-emphasis 0.97, 512-point power spectrum, 80 mel bins [20, 7600] Hz,
 * `snip_edges = false` with mirrored boundaries.
 */

const FBANK_BINS = 80;
const FRAME_LEN = 400;
const FRAME_SHIFT = 160;
const FFT_SIZE = 512;
const HALF_FFT = FFT_SIZE >> 1; // 256
const F32_EPSILON = 1.1920929e-7;

interface MelBin {
  first: number;
  weights: Float32Array;
}

function melScale(freqHz: number): number {
  return 1127 * Math.log(1 + freqHz / 700);
}

export class KaldiFbank {
  private readonly window: Float32Array;
  private readonly mel: MelBin[];
  private readonly twCos: Float32Array;
  private readonly twSin: Float32Array;
  private readonly bitRev: Uint16Array;

  constructor() {
    this.window = new Float32Array(FRAME_LEN);
    for (let i = 0; i < FRAME_LEN; i++) {
      const h = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (FRAME_LEN - 1));
      this.window[i] = Math.pow(h, 0.85);
    }

    const lo = melScale(20);
    const hi = melScale(7600);
    const delta = (hi - lo) / (FBANK_BINS + 1);
    this.mel = [];
    for (let b = 0; b < FBANK_BINS; b++) {
      const l = lo + b * delta;
      const c = lo + (b + 1) * delta;
      const r = lo + (b + 2) * delta;
      let first = -1;
      const w: number[] = [];
      for (let i = 0; i < HALF_FFT; i++) {
        const m = melScale((i * 16000) / FFT_SIZE);
        if (m > l && m < r) {
          if (first === -1) first = i;
          w.push(m <= c ? (m - l) / (c - l) : (r - m) / (r - c));
        }
      }
      this.mel.push({
        first: first === -1 ? 0 : first,
        weights: new Float32Array(w),
      });
    }

    this.twCos = new Float32Array(HALF_FFT);
    this.twSin = new Float32Array(HALF_FFT);
    for (let k = 0; k < HALF_FFT; k++) {
      const a = (-2 * Math.PI * k) / FFT_SIZE;
      this.twCos[k] = Math.cos(a);
      this.twSin[k] = Math.sin(a);
    }

    this.bitRev = new Uint16Array(HALF_FFT);
    let j = 0;
    for (let i = 0; i < HALF_FFT; i++) {
      this.bitRev[i] = j;
      let bit = HALF_FFT >> 1;
      while (j & bit) {
        j ^= bit;
        bit >>= 1;
      }
      j |= bit;
    }
  }

  static numFrames(numSamples: number): number {
    return Math.floor((numSamples + (FRAME_SHIFT >> 1)) / FRAME_SHIFT);
  }

  compute(pcm: Float32Array): { feats: Float32Array; numFrames: number } {
    const n = pcm.length;
    const numFrames = KaldiFbank.numFrames(n);
    const out = new Float32Array(numFrames * FBANK_BINS);
    if (numFrames === 0 || n === 0) return { feats: out, numFrames };

    const w = new Float32Array(FRAME_LEN);
    const re = new Float32Array(HALF_FFT);
    const im = new Float32Array(HALF_FFT);
    const pow = new Float32Array(HALF_FFT);
    const win = this.window;
    const twCos = this.twCos;
    const twSin = this.twSin;
    const bitRev = this.bitRev;
    const mel = this.mel;

    for (let f = 0; f < numFrames; f++) {
      const start = f * FRAME_SHIFT + (FRAME_SHIFT >> 1) - (FRAME_LEN >> 1);
      if (start >= 0 && start + FRAME_LEN <= n) {
        w.set(pcm.subarray(start, start + FRAME_LEN));
      } else {
        for (let j = 0; j < FRAME_LEN; j++) {
          let s = start + j;
          while (s < 0 || s >= n) {
            s = s < 0 ? -s - 1 : 2 * n - 1 - s;
          }
          w[j] = pcm[s];
        }
      }

      let sum = 0;
      for (let j = 0; j < FRAME_LEN; j++) sum += w[j];
      const mean = sum / FRAME_LEN;
      for (let j = 0; j < FRAME_LEN; j++) w[j] -= mean;

      for (let j = FRAME_LEN - 1; j >= 1; j--) {
        w[j] -= 0.97 * w[j - 1];
      }
      w[0] -= 0.97 * w[0];

      // Pack 400 real samples (zero-padded to 512) into 256 complex samples
      re.fill(0);
      im.fill(0);
      for (let k = 0; k < FRAME_LEN >> 1; k++) {
        const dst = bitRev[k];
        re[dst] = w[2 * k] * win[2 * k];
        im[dst] = w[2 * k + 1] * win[2 * k + 1];
      }

      // Radix-2 256-point complex FFT
      for (let len = 2; len <= HALF_FFT; len <<= 1) {
        const half = len >> 1;
        const step = FFT_SIZE / len;
        for (let s = 0; s < HALF_FFT; s += len) {
          for (let k = 0; k < half; k++) {
            const c = twCos[k * step];
            const d = twSin[k * step];
            const a = s + k;
            const b = a + half;
            const rb = re[b];
            const ib = im[b];
            const xr = rb * c - ib * d;
            const xi = rb * d + ib * c;
            re[b] = re[a] - xr;
            im[b] = im[a] - xi;
            re[a] += xr;
            im[a] += xi;
          }
        }
      }

      // Unpack 512-point real FFT power spectrum [0..255]
      const x0 = re[0] + im[0];
      pow[0] = x0 * x0;
      const q = HALF_FFT >> 1; // 128
      for (let k = 1; k < q; k++) {
        const nk = HALF_FFT - k;
        const zr = re[k];
        const zi = im[k];
        const znr = re[nk];
        const zni = im[nk];
        const er = 0.5 * (zr + znr);
        const ei = 0.5 * (zi - zni);
        const or = 0.5 * (zi + zni);
        const oi = 0.5 * (znr - zr);
        const c = twCos[k];
        const s = twSin[k];
        const tr = or * c - oi * s;
        const ti = or * s + oi * c;
        const ar = er + tr;
        const ai = ei + ti;
        const br = er - tr;
        const bi = ti - ei;
        pow[k] = ar * ar + ai * ai;
        pow[nk] = br * br + bi * bi;
      }
      pow[q] = re[q] * re[q] + im[q] * im[q];

      const outBase = f * FBANK_BINS;
      for (let b = 0; b < FBANK_BINS; b++) {
        const mb = mel[b];
        const mw = mb.weights;
        const first = mb.first;
        let energy = 0;
        for (let k = 0; k < mw.length; k++) {
          energy += mw[k] * pow[first + k];
        }
        out[outBase + b] = Math.log(
          energy > F32_EPSILON ? energy : F32_EPSILON,
        );
      }
    }

    return { feats: out, numFrames };
  }
}
