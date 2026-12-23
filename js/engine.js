/* Headcounter engine: a small convolutional head detector, executed entirely on this device.
   No libraries. The inner loop is a hand-assembled WebAssembly SIMD kernel, with a plain JS fallback.
   Works in a page, a Web Worker, and Node (for tools/evaluate.js). */
function headEngineFactory(root) {
  'use strict';

  // ---------- network definition (must match tools/train.swift) ----------
  // name, kernel, in, out, stride, dilation
  const LAYERS = [
    ['a1', 3, 3, 24, 2, 1], ['a2', 3, 24, 24, 1, 1], ['b1', 3, 24, 48, 2, 1], ['b2', 3, 48, 48, 1, 1],
    ['c1', 3, 48, 96, 2, 1], ['c2', 3, 96, 96, 1, 1], ['d1', 3, 96, 128, 2, 1], ['d2', 3, 128, 128, 1, 1],
    ['d3', 3, 128, 128, 1, 2], ['uc', 1, 128, 96, 1, 1], ['c3', 3, 96, 96, 1, 1], ['ub', 1, 96, 48, 1, 1],
    ['b3', 3, 48, 48, 1, 1], ['ua', 1, 48, 24, 1, 1], ['a3', 3, 24, 24, 1, 1], ['hd', 1, 24, 2, 1, 1]
  ];

  // ---------- WASM SIMD micro-kernel ----------
  // kernel(in, inStrideBytes, w, K, out, outStrideBytes, bias): 4 pixels x 8 output channels
  function buildKernel() {
    const leb = n => { const o = []; do { let b = n & 127; n >>>= 7; if (n) b |= 128; o.push(b); } while (n); return o; };
    const sec = (id, body) => [id, ...leb(body.length), ...body];
    const simd = op => [0xfd, ...leb(op)];
    const get = i => [0x20, ...leb(i)], set = i => [0x21, ...leb(i)];
    const V = 12; // first v128 local: acc[p*2+h] = V+p*2+h, then w0, w1, x
    const W0 = V + 8, W1 = V + 9, X = V + 10;
    const c = [];
    // i32 locals 7..11: in1, in2, in3, end, tmp
    c.push(...get(0), ...get(1), 0x6a, ...set(7), ...get(7), ...get(1), 0x6a, ...set(8), ...get(8), ...get(1), 0x6a, ...set(9));
    for (let p = 0; p < 4; p++) for (let h = 0; h < 2; h++) c.push(...get(6), ...simd(0), 2, ...leb(h * 16), ...set(V + p * 2 + h));
    c.push(...get(2), ...get(3), 0x41, 5, 0x74, 0x6a, ...set(10)); // end = w + K*32
    c.push(0x03, 0x40); // loop
    c.push(...get(2), ...simd(0), 2, 0, ...set(W0), ...get(2), ...simd(0), 2, 16, ...set(W1));
    [0, 7, 8, 9].forEach((ptr, p) => {
      c.push(...get(ptr), ...simd(9), 2, 0, ...set(X)); // v128.load32_splat
      for (let h = 0; h < 2; h++) c.push(...get(V + p * 2 + h), ...get(X), ...get(W0 + h), ...simd(0xe6), ...simd(0xe4), ...set(V + p * 2 + h));
      c.push(...get(ptr), 0x41, 4, 0x6a, ...set(ptr));
    });
    c.push(...get(2), 0x41, 32, 0x6a, 0x22, 2, ...get(10), 0x49, 0x0d, 0, 0x0b); // w+=32; br_if w<end
    for (let p = 0; p < 4; p++) {
      for (let h = 0; h < 2; h++) c.push(...get(4), ...get(V + p * 2 + h), ...simd(11), 2, ...leb(h * 16));
      c.push(...get(4), ...get(5), 0x6a, ...set(4));
    }
    c.push(0x0b);
    const body = [2, 5, 0x7f, 11, 0x7b, ...c];
    const str = s => [s.length, ...[...s].map(x => x.charCodeAt(0))];
    return new Uint8Array([0, 0x61, 0x73, 0x6d, 1, 0, 0, 0,
      ...sec(1, [1, 0x60, 7, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0]),
      ...sec(2, [1, ...str('e'), ...str('m'), 2, 0, 1]),
      ...sec(3, [1, 0]), ...sec(7, [1, ...str('k'), 0, 0]),
      ...sec(10, [1, ...leb(body.length), ...body])]);
  }

  function halfToFloat(h) {
    const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, f = h & 1023;
    return e === 0 ? s * f * 2 ** -24 : e === 31 ? 0 : s * (1 + f / 1024) * 2 ** (e - 15);
  }

  class Net {
    // half: Uint16Array of float16 parameters, in LAYERS order (weights HWIO, then bias)
    constructor(half, size) {
      this.size = size; // square input side, multiple of 16
      const S = size, blk = o => Math.ceil(o / 8);
      let bytes = 64;
      const alloc = n => { const p = bytes; bytes += Math.ceil(n * 4 / 16) * 16; return p; };
      this.layers = {};
      let off = 0;
      const plan = [];
      for (const [n, k, i, o, s, d] of LAYERS) {
        const L = { n, k, i, o, s, d, K: k * k * i, O8: blk(o) * 8 };
        L.w = alloc(L.K * L.O8); L.b = alloc(L.O8);
        plan.push([L, off]); off += L.K * o + o;
        this.layers[n] = L;
      }
      if (half.length !== off) throw new Error('Model file does not match this version of the app');
      const act = (side, ch) => ({ p: alloc((side * side + 4) * ch), side, ch });
      this.t = {
        x: act(S, 3), a1: act(S / 2, 24), a2: act(S / 2, 24), b1: act(S / 4, 48), b2: act(S / 4, 48), c1: act(S / 8, 96), c2: act(S / 8, 96),
        d1: act(S / 16, 128), d2: act(S / 16, 128), d3: act(S / 16, 128), uc: act(S / 16, 96), c3: act(S / 8, 96), ub: act(S / 8, 48),
        b3: act(S / 4, 48), ua: act(S / 4, 24), a3: act(S / 2, 24), hd: act(S / 2, 8)
      };
      this.line = alloc(4 * 9 * 128); this.tmp = alloc(4 * 8);
      this.mem = new WebAssembly.Memory({ initial: Math.ceil(bytes / 65536) + 1 });
      this.f = new Float32Array(this.mem.buffer);
      for (const [L, start] of plan) {
        for (let q = 0; q < L.K; q++) for (let o = 0; o < L.o; o++)
          this.f[(L.w >> 2) + (o >> 3) * L.K * 8 + q * 8 + (o & 7)] = halfToFloat(half[start + q * L.o + o]);
        for (let o = 0; o < L.o; o++) this.f[(L.b >> 2) + o] = halfToFloat(half[start + L.K * L.o + o]);
      }
      this.simd = false;
      try {
        this.kern = new WebAssembly.Instance(new WebAssembly.Module(buildKernel()), { e: { m: this.mem } }).exports.k;
        this.simd = true;
      } catch (e) { this.kern = this.jsKernel.bind(this); }
    }
    jsKernel(inp, is, w, K, out, os, b) {
      const f = this.f; inp >>= 2; is >>= 2; w >>= 2; out >>= 2; os >>= 2; b >>= 2;
      for (let p = 0; p < 4; p++) for (let o = 0; o < 8; o++) {
        let a = f[b + o];
        for (let q = 0, i = inp + p * is, j = w + o; q < K; q++, j += 8) a += f[i + q] * f[j];
        f[out + p * os + o] = a;
      }
    }
    conv(name, src, dst, act = true) {
      const L = this.layers[name], f = this.f, { k, i: ci, s, d, K, O8 } = L, side = dst.side, ss = src.side;
      const sp = src.p >> 2, dp = dst.p >> 2, ln = this.line >> 2, tp = this.tmp >> 2, r = k >> 1;
      for (let y = 0; y < side; y++) for (let x = 0; x < side; x += 4) {
        const n = Math.min(4, side - x);
        let inp = this.line, ist = K * 4;
        if (k === 1) { inp = src.p + (y * ss + x) * ci * 4; ist = ci * 4; }
        else for (let p = 0; p < n; p++) {
          const cx = (x + p) * s, cy = y * s; let q = ln + p * K;
          for (let j = -r; j <= r; j++) {
            const yy = cy + j * d;
            if (yy < 0 || yy >= ss) { f.fill(0, q, q + k * ci); q += k * ci; continue; }
            if (d === 1 && cx > 0 && cx + 1 < ss) {
              const a = sp + (yy * ss + cx - 1) * ci, m = 3 * ci; for (let c = 0; c < m; c++) f[q + c] = f[a + c]; q += m; continue;
            }
            for (let i = -r; i <= r; i++, q += ci) {
              const xx = cx + i * d;
              if (xx < 0 || xx >= ss) f.fill(0, q, q + ci); else { const a = sp + (yy * ss + xx) * ci; for (let c = 0; c < ci; c++) f[q + c] = f[a + c]; }
            }
          }
        }
        for (let o = 0; o < O8; o += 8) {
          if (n === 4) this.kern(inp, ist, L.w + o * K * 4, K, dst.p + ((y * side + x) * O8 + o) * 4, O8 * 4, L.b + o * 4);
          else {
            this.kern(inp, ist, L.w + o * K * 4, K, this.tmp, 32, L.b + o * 4);
            for (let p = 0; p < n; p++) for (let c = 0; c < 8; c++) f[dp + (y * side + x + p) * O8 + o + c] = f[tp + p * 8 + c];
          }
        }
      }
      if (act) for (let i = dp, e = dp + side * side * O8; i < e; i++) if (f[i] < 0) f[i] *= 0.1;
    }
    add(a, b) { const f = this.f, x = a.p >> 2, y = b.p >> 2, n = a.side * a.side * a.ch; for (let i = 0; i < n; i++) f[x + i] += f[y + i]; }
    addUp(dst, lo) { // dst += nearest-upsampled lo
      const f = this.f, c = dst.ch, S = dst.side; let q = dst.p >> 2; const l = lo.p >> 2;
      for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) { const a = l + ((y >> 1) * lo.side + (x >> 1)) * c; for (let k = 0; k < c; k++) f[q++] += f[a + k]; }
    }
    input() { const p = this.t.x.p >> 2; return this.f.subarray(p, p + this.size * this.size * 3); }
    // returns interleaved [logit, logSize, ...6 unused] at half resolution
    run() {
      const t = this.t;
      this.conv('a1', t.x, t.a1); this.conv('a2', t.a1, t.a2); this.conv('b1', t.a2, t.b1); this.conv('b2', t.b1, t.b2);
      this.conv('c1', t.b2, t.c1); this.conv('c2', t.c1, t.c2); this.conv('d1', t.c2, t.d1);
      this.conv('d2', t.d1, t.d2); this.add(t.d2, t.d1); this.conv('d3', t.d2, t.d3); this.add(t.d3, t.d2);
      this.conv('uc', t.d3, t.uc); this.addUp(t.c2, t.uc); this.conv('c3', t.c2, t.c3);
      this.conv('ub', t.c3, t.ub); this.addUp(t.b2, t.ub); this.conv('b3', t.b2, t.b3);
      this.conv('ua', t.b3, t.ua); this.addUp(t.a2, t.ua); this.conv('a3', t.a2, t.a3);
      this.conv('hd', t.a3, t.hd, false);
      const p = t.hd.p >> 2; return this.f.subarray(p, p + t.hd.side * t.hd.side * 8);
    }
  }

  // ---------- tiling ----------
  const PAD = 64, TILE = 448, CORE = TILE - 2 * PAD;
  function planTiles(w, h) {
    const t = []; for (let y = 0; y < h; y += CORE) for (let x = 0; x < w; x += CORE) t.push({ x, y, w: Math.min(CORE, w - x), h: Math.min(CORE, h - y) });
    return t;
  }
  // rgba: tile pixels of TILE x TILE whose top-left is (tile.x-PAD, tile.y-PAD); alpha 0 = outside the photo
  function detectTile(net, rgba, tile, floor) {
    const inp = net.input(), n = TILE * TILE;
    for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) inp[i * 3 + c] = ((rgba[i * 4 + 3] ? rgba[i * 4 + c] / 255 : 0) - 0.4) * 3;
    const o = net.run(), H = TILE / 2, out = [], lt = Math.log(floor / (1 - floor));
    const x0 = PAD / 2, y0 = PAD / 2, x1 = x0 + Math.ceil(tile.w / 2), y1 = y0 + Math.ceil(tile.h / 2);
    for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) {
      const v = o[(y * H + x) * 8]; if (v < lt) continue;
      let ok = true;
      for (let j = -1; j <= 1 && ok; j++) for (let i = -1; i <= 1; i++) if ((i || j)) { const u = o[((y + j) * H + x + i) * 8]; if (u > v || (u === v && (j < 0 || (j === 0 && i < 0)))) { ok = false; break; } }
      if (!ok) continue;
      const g = (i, j) => o[((y + j) * H + x + i) * 8];
      const sub = (a, b, c) => { const d = a - 2 * b + c; return d < 0 ? Math.max(-0.5, Math.min(0.5, 0.5 * (a - c) / d)) : 0; };
      out.push({ x: tile.x - PAD + (x + 0.5 + sub(g(-1, 0), v, g(1, 0))) * 2, y: tile.y - PAD + (y + 0.5 + sub(g(0, -1), v, g(0, 1))) * 2,
        s: 1 / (1 + Math.exp(-v)), d: 16 * Math.exp(Math.max(-1.6, Math.min(1.8, o[(y * H + x) * 8 + 1]))) });
    }
    return out;
  }
  // Greedy suppression: strongest first, no two heads closer than `sep` head-diameters.
  function suppress(c, sep) {
    c = c.slice().sort((a, b) => b.s - a.s); const keep = [], grid = new Map(), G = 40;
    for (const p of c) {
      const gx = Math.floor(p.x / G), gy = Math.floor(p.y / G); let ok = true;
      for (let j = -2; j <= 2 && ok; j++) for (let i = -2; i <= 2 && ok; i++) for (const q of grid.get((gx + i) + ',' + (gy + j)) || [])
        if (Math.hypot(p.x - q.x, p.y - q.y) < sep * Math.max(p.d, q.d)) { ok = false; break; }
      if (ok) { keep.push(p); const k = gx + ',' + gy; grid.has(k) ? grid.get(k).push(p) : grid.set(k, [p]); }
    }
    return keep;
  }
  root.HeadEngine = { LAYERS, Net, planTiles, detectTile, suppress, PAD, TILE, CORE };
}
// Kept as a named function so app.js can hand its source to Web Workers without a second download.
headEngineFactory(globalThis);
if (typeof module !== 'undefined') module.exports = globalThis.HeadEngine;
