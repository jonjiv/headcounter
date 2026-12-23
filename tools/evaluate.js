// Scores the shipped model against the hand labels. Usage: node tools/evaluate.js   (macOS: uses `sips` to decode)
'use strict';
const { Worker, isMainThread, parentPort, workerData } = require('worker_threads');
const fs = require('fs'), path = require('path'), os = require('os'), { execFileSync } = require('child_process');
const E = require('../js/engine.js'), M = require('../js/model.js'), root = path.join(__dirname, '..');
const PHOTOS = { theatre: '8.39.24', festival: '8.40.11', stadium: '8.40.34' };

function pixels(name) { // decode to 8-bit sRGB through a temporary BMP
  const dir = path.join(root, 'Crowd examples'), file = fs.readdirSync(dir).find(f => f.includes(PHOTOS[name]));
  const tmp = path.join(fs.mkdtempSync(path.join(os.tmpdir(), 'heads-')), 'p.bmp');
  execFileSync('sips', ['-m', '/System/Library/ColorSync/Profiles/sRGB Profile.icc', '-s', 'format', 'bmp', path.join(dir, file), '--out', tmp], { stdio: 'ignore' });
  const b = fs.readFileSync(tmp); fs.rmSync(path.dirname(tmp), { recursive: true });
  const off = b.readUInt32LE(10), w = b.readInt32LE(18), hh = b.readInt32LE(22), h = Math.abs(hh), bpp = b.readUInt16LE(28) / 8, row = Math.ceil(w * bpp / 4) * 4;
  const px = new Uint8Array(w * h * 4);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const s = off + (hh > 0 ? h - 1 - y : y) * row + x * bpp, d = (y * w + x) * 4; px[d] = b[s + 2]; px[d + 1] = b[s + 1]; px[d + 2] = b[s]; px[d + 3] = 255; }
  return { px, w, h };
}
function run(name) {
  const { px, w, h } = pixels(name), T = E.TILE, net = new E.Net(new Uint16Array(new Uint8Array(Buffer.from(M.data, 'base64')).buffer), T), buf = new Uint8Array(T * T * 4), c = [];
  for (const t of E.planTiles(w, h)) {
    buf.fill(0);
    for (let y = 0; y < T; y++) { const Y = t.y - E.PAD + y; if (Y < 0 || Y >= h) continue; const a = Math.max(0, t.x - E.PAD), z = Math.min(w, t.x - E.PAD + T); buf.set(px.subarray((Y * w + a) * 4, (Y * w + z) * 4), (y * T + a - t.x + E.PAD) * 4); }
    c.push(...E.detectTile(net, buf, t, M.threshold));
  }
  const all = E.suppress(c, M.sep), R = [], G = [];
  for (const l of fs.readFileSync(path.join(__dirname, 'labels', name + '.txt'), 'utf8').split('\n')) { const v = l.split(' ').slice(1).map(Number); if (l[0] === 'R') R.push(v); else if (l[0] === 'P') G.push(v); }
  const found = all.filter(p => R.some(r => p.x >= r[0] && p.y >= r[1] && p.x < r[0] + r[2] && p.y < r[1] + r[3]));
  const pairs = []; found.forEach((p, i) => G.forEach((q, j) => { const d = Math.hypot(p.x - q[0], p.y - q[1]); if (d < q[2] * 0.7) pairs.push([d, i, j]); }));
  pairs.sort((a, b) => a[0] - b[0]); const A = new Set(), B = new Set(); for (const [, i, j] of pairs) if (!A.has(i) && !B.has(j)) { A.add(i); B.add(j); }
  return { photo: name, 'hand count (labelled area)': G.length, 'app count (same area)': found.length, 'difference %': +((found.length / G.length - 1) * 100).toFixed(1), 'real heads among marks %': Math.round(A.size / found.length * 100), 'heads found %': Math.round(A.size / G.length * 100), 'app count (whole photo)': all.length };
}
if (!isMainThread) parentPort.postMessage(run(workerData));
else Promise.all(Object.keys(PHOTOS).map(n => new Promise((ok, bad) => new Worker(__filename, { workerData: n }).on('message', ok).on('error', bad)))).then(r => r.forEach(x => console.log(x)));
