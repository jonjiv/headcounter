// Packs trained weights (a folder of .bin files from train.swift) into js/model.js as float16.
// Usage: node tools/export-model.js <weights folder> <threshold> <separation>
'use strict';
const fs = require('fs'), path = require('path'), E = require('../js/engine.js');
const [, , dir, threshold, sep] = process.argv;
const fb = new Float32Array(1), ib = new Uint32Array(fb.buffer), out = [];
function half(v) {
  fb[0] = v; const x = ib[0], s = (x >> 16) & 0x8000, e = ((x >> 23) & 255) - 112; let m = x & 0x7fffff;
  if (e <= 0) { if (e < -10) return s; m |= 0x800000; return s | ((m >> (14 - e)) + ((m >> (13 - e)) & 1)); }
  return e > 30 ? s | 0x7bff : (s | (e << 10) | (m >> 13)) + ((m >> 12) & 1);
}
for (const l of E.LAYERS) for (const k of ['_w', '_b']) { const b = fs.readFileSync(path.join(dir, l[0] + k + '.bin')); for (let i = 0; i < b.length; i += 4) out.push(half(b.readFloatLE(i))); }
fs.writeFileSync(path.join(__dirname, '../js/model.js'), `// Trained weights for js/engine.js (float16). Rebuild with tools/train.swift and tools/export-model.js.\nglobalThis.HEAD_MODEL = { threshold: ${+threshold}, sep: ${+sep}, data: "${Buffer.from(new Uint16Array(out).buffer).toString('base64')}" };\nif (typeof module !== 'undefined') module.exports = globalThis.HEAD_MODEL;\n`);
console.log(out.length, 'parameters written');
