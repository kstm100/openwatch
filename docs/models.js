// 브라우저/노드 공용 추론 코드 (케라스 가중치를 그대로 옮겨 순전파)
(function (root) {
  function f16(buf) {
    const u = new Uint16Array(buf), out = new Float32Array(u.length);
    for (let i = 0; i < u.length; i++) {
      const h = u[i], s = (h & 0x8000) ? -1 : 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
      out[i] = e === 0 ? s * m * Math.pow(2, -24) : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * Math.pow(2, e - 15);
    }
    return out;
  }
  function split(arr, shapes) {
    const res = []; let o = 0;
    for (const sh of shapes) { const n = sh.reduce((a, b) => a * b, 1); res.push(arr.subarray(o, o + n)); o += n; }
    if (o !== arr.length) throw new Error("가중치 크기가 맞지 않습니다");
    return res;
  }
  const LSTM_SHAPES = [[6, 256], [64, 256], [256], [64, 128], [32, 128], [128], [32, 16], [16], [16, 1], [1]];
  const CNN_SHAPES = [[3, 3, 3, 32], [32], [3, 3, 32, 64], [64], [3, 3, 64, 128], [128], [3, 3, 128, 128], [128], [128, 3], [3]];

  const sig = x => 1 / (1 + Math.exp(-x));

  // 케라스 LSTM: 게이트 순서 i, f, c, o
  function lstmLayer(seq, W, U, b, units, returnSeq) {
    let h = new Float32Array(units), c = new Float32Array(units);
    const outs = [];
    const nin = seq[0].length, z = new Float32Array(4 * units);
    for (const x of seq) {
      for (let j = 0; j < 4 * units; j++) {
        let s = b[j];
        for (let k = 0; k < nin; k++) s += x[k] * W[k * 4 * units + j];
        for (let k = 0; k < units; k++) s += h[k] * U[k * 4 * units + j];
        z[j] = s;
      }
      const nh = new Float32Array(units), nc = new Float32Array(units);
      for (let j = 0; j < units; j++) {
        const i = sig(z[j]), f = sig(z[units + j]), g = Math.tanh(z[2 * units + j]), o = sig(z[3 * units + j]);
        nc[j] = f * c[j] + i * g; nh[j] = o * Math.tanh(nc[j]);
      }
      h = nh; c = nc; if (returnSeq) outs.push(h);
    }
    return returnSeq ? outs : h;
  }
  function makeLSTM(buf) {
    const [W1, U1, b1, W2, U2, b2, D1, d1, D2, d2] = split(new Float32Array(buf), LSTM_SHAPES);
    return function predict(seq) {
      const s1 = lstmLayer(seq, W1, U1, b1, 64, true);
      const h2 = lstmLayer(s1, W2, U2, b2, 32, false);
      let out = d2[0];
      for (let j = 0; j < 16; j++) {
        let s = d1[j];
        for (let k = 0; k < 32; k++) s += h2[k] * D1[k * 16 + j];
        out += Math.max(0, s) * D2[j];
      }
      return sig(out);
    };
  }
  // 특징: 시각(사인·코사인), 요일(사인·코사인, 월=0), 개봉까지 남은 날/30, 주말 여부
  function timeFeatures(t, release) {
    const hour = t.getHours() + t.getMinutes() / 60;
    const dow = (t.getDay() + 6) % 7;
    const dday = (release - t) / 86400000;
    return [Math.sin(2 * Math.PI * hour / 24), Math.cos(2 * Math.PI * hour / 24),
            Math.sin(2 * Math.PI * dow / 7), Math.cos(2 * Math.PI * dow / 7),
            Math.min(45, Math.max(-5, dday)) / 30, dow >= 5 ? 1 : 0];
  }
  function sequenceAt(now, release) {
    const seq = [];
    for (let i = 0; i < 24; i++) seq.push(timeFeatures(new Date(now.getTime() - (23 - i) * 3600000), release));
    return seq;
  }

  // 소형 CNN: [합성곱 3×3(same)+ReLU → 최대 풀링]×3 → 합성곱 128 → 전역 평균 → 소프트맥스
  function conv(x, H, Wd, C, K, b, F) {
    const out = new Float32Array(H * Wd * F);
    for (let y = 0; y < H; y++) for (let xx = 0; xx < Wd; xx++) {
      const o = (y * Wd + xx) * F;
      for (let f = 0; f < F; f++) out[o + f] = b[f];
      for (let dy = 0; dy < 3; dy++) {
        const yy = y + dy - 1; if (yy < 0 || yy >= H) continue;
        for (let dx = 0; dx < 3; dx++) {
          const xq = xx + dx - 1; if (xq < 0 || xq >= Wd) continue;
          const ib = (yy * Wd + xq) * C, kb = (dy * 3 + dx) * C * F;
          for (let c = 0; c < C; c++) {
            const v = x[ib + c]; if (v === 0) continue;
            const kk = kb + c * F;
            for (let f = 0; f < F; f++) out[o + f] += v * K[kk + f];
          }
        }
      }
      for (let f = 0; f < F; f++) if (out[o + f] < 0) out[o + f] = 0;
    }
    return out;
  }
  function pool(x, H, Wd, C) {
    const h2 = H >> 1, w2 = Wd >> 1, out = new Float32Array(h2 * w2 * C);
    for (let y = 0; y < h2; y++) for (let xx = 0; xx < w2; xx++) for (let c = 0; c < C; c++) {
      const a = x[((2 * y) * Wd + 2 * xx) * C + c], b = x[((2 * y) * Wd + 2 * xx + 1) * C + c],
            d = x[((2 * y + 1) * Wd + 2 * xx) * C + c], e = x[((2 * y + 1) * Wd + 2 * xx + 1) * C + c];
      out[(y * w2 + xx) * C + c] = Math.max(a, b, d, e);
    }
    return out;
  }
  function makeCNN(buf) {
    const w = split(f16(buf), CNN_SHAPES);
    return function predict(rgb) { // rgb: 160*160*3, 0~255
      let x = new Float32Array(rgb.length);
      for (let i = 0; i < rgb.length; i++) x[i] = rgb[i] / 255;
      x = pool(conv(x, 160, 160, 3, w[0], w[1], 32), 160, 160, 32);
      x = pool(conv(x, 80, 80, 32, w[2], w[3], 64), 80, 80, 64);
      x = pool(conv(x, 40, 40, 64, w[4], w[5], 128), 40, 40, 128);
      x = conv(x, 20, 20, 128, w[6], w[7], 128);
      const g = new Float32Array(128);
      for (let i = 0; i < 400; i++) for (let c = 0; c < 128; c++) g[c] += x[i * 128 + c] / 400;
      const z = [0, 1, 2].map(j => { let s = w[9][j]; for (let c = 0; c < 128; c++) s += g[c] * w[8][c * 3 + j]; return s; });
      const m = Math.max(...z), e = z.map(v => Math.exp(v - m)), t = e[0] + e[1] + e[2];
      return e.map(v => v / t);
    };
  }
  root.OpenModels = { makeLSTM, makeCNN, sequenceAt, timeFeatures };
})(typeof window !== "undefined" ? window : globalThis);
