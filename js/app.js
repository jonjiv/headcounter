'use strict';
(() => {
  const $ = id => document.getElementById(id), body = document.body, E = globalThis.HeadEngine, M = globalThis.HEAD_MODEL;
  const calm = matchMedia('(prefers-reduced-motion: reduce)');
  const SAMPLES = [
    { name: 'Theatre', file: 'Crowd examples/Screenshot 2026-12-23 at 8.39.24\u202fAM.png' },
    { name: 'Festival', file: 'Crowd examples/Screenshot 2026-12-23 at 8.40.11\u202fAM.png' },
    { name: 'Stadium', file: 'Crowd examples/Screenshot 2026-12-23 at 8.40.34\u202fAM.png' }
  ];
  const FLOOR = 0.12, MAX_PIXELS = 16e6; // 16 MP is the largest canvas every browser accepts

  // ---------- state ----------
  let photo = null;      // {canvas, w, h, name}
  let cands = [];        // raw detections in photo pixels
  let heads = [];        // what is counted now
  let added = [], removed = [];
  let tiles = [];        // {x,y,w,h,state,t}
  let threshold = M.threshold, marks = 'rings', run = 0;
  let checked = new WeakSet(); // heads the user has passed the cursor over
  const born = new WeakMap();
  const isChecked = p => p.hand || checked.has(p); // someone who added a head by hand has already looked at it

  // ---------- tally wheels ----------
  const reels = [];
  for (let i = 0; i < 4; i++) addReel();
  function addReel() {
    const r = document.createElement('div'), s = document.createElement('i'); r.className = 'reel idle';
    s.innerHTML = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9].map(n => `<b>${n}</b>`).join(''); r.append(s); $('reels').prepend(r); reels.unshift({ r, s });
  }
  function tally(n) {
    const d = String(n); while (reels.length < d.length) addReel();
    const p = d.padStart(reels.length, '0');
    reels.forEach(({ r, s }, i) => { s.style.transform = `translateY(${-10 * p[i]}%)`; r.classList.toggle('idle', i < reels.length - d.length || n === 0); });
  }
  function progress(f, text) {
    $('fill').style.transform = `scaleX(${f})`; $('bar').setAttribute('aria-valuenow', Math.round(f * 100)); if (text) $('status').textContent = text;
  }

  // ---------- workers ----------
  function workerMain() {
    let net;
    onmessage = e => {
      const m = e.data;
      if (m.model) { net = new HeadEngine.Net(m.model, HeadEngine.TILE); postMessage({ ready: true }); return; }
      const t = performance.now();
      postMessage({ id: m.id, run: m.run, found: HeadEngine.detectTile(net, new Uint8ClampedArray(m.px), m.tile, m.floor), ms: performance.now() - t });
    };
  }
  let pool = null;
  function getPool() {
    if (pool) return pool;
    const bin = atob(M.data), bytes = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const model = new Uint16Array(bytes.buffer);
    const url = URL.createObjectURL(new Blob([`(${headEngineFactory})(self);(${workerMain})();`], { type: 'text/javascript' }));
    const n = Math.max(1, Math.min(8, (navigator.hardwareConcurrency || 4) - 1));
    pool = Promise.all(Array.from({ length: n }, () => new Promise((ok, bad) => {
      const w = new Worker(url); w.onmessage = () => ok(w); w.onerror = e => bad(new Error(e.message || 'worker failed')); w.postMessage({ model });
    })));
    pool.catch(() => { pool = null; });
    return pool;
  }

  // Scan the photo at one scale; calls back as each tile starts and finishes. Results are in photo pixels.
  async function scan(id, scale, onStart, onTile) {
    const workers = await getPool();
    const w = Math.round(photo.w * scale), h = Math.round(photo.h * scale);
    let src = photo.canvas;
    if (scale !== 1) src = resize(photo.canvas, w, h);
    const list = E.planTiles(w, h), cut = Object.assign(document.createElement('canvas'), { width: E.TILE, height: E.TILE });
    const cx = cut.getContext('2d', { willReadFrequently: true });
    onStart(list.map(t => ({ x: t.x / scale, y: t.y / scale, w: t.w / scale, h: t.h / scale, state: 0, t: 0 })));
    let next = 0;
    await Promise.all(workers.map(async wk => {
      while (next < list.length && id === run) {
        const i = next++, t = list[i];
        cx.clearRect(0, 0, E.TILE, E.TILE); cx.drawImage(src, E.PAD - t.x, E.PAD - t.y);
        const px = cx.getImageData(0, 0, E.TILE, E.TILE).data.buffer;
        onTile(i, null);
        const found = await new Promise((ok, bad) => { wk.onmessage = e => ok(e.data.found); wk.onerror = bad; wk.postMessage({ px, tile: t, id: i, floor: FLOOR }, [px]); });
        if (id === run) onTile(i, found.map(p => ({ x: p.x / scale, y: p.y / scale, d: p.d / scale, s: p.s })).filter(p => p.x >= 0 && p.y >= 0 && p.x < photo.w && p.y < photo.h));
      }
    }));
  }
  function resize(src, w, h) { // halve repeatedly, so shrinking averages pixels instead of skipping them
    let c = src;
    while (c.width / 2 > w) { const n = document.createElement('canvas'); n.width = Math.ceil(c.width / 2); n.height = Math.ceil(c.height / 2); const x = n.getContext('2d'); x.imageSmoothingQuality = 'high'; x.drawImage(c, 0, 0, n.width, n.height); c = n; }
    const o = document.createElement('canvas'); o.width = w; o.height = h; const x = o.getContext('2d'); x.imageSmoothingQuality = 'high'; x.drawImage(c, 0, 0, w, h); return o;
  }
  const median = a => a.length ? a.slice().sort((p, q) => p - q)[a.length >> 1] : 0;

  // The detector is built for heads roughly 8 to 55 px across, so find out how big they are first.
  async function pickScale(id) {
    let s = Math.min(1, 900 / Math.max(photo.w, photo.h)), size = 0;
    for (let i = 0; i < 3; i++) {
      const got = []; await scan(id, s, () => {}, (_, f) => f && got.push(...f)); if (id !== run) return 1;
      const sure = E.suppress(got, M.sep).filter(p => p.s > 0.45);
      if (sure.length >= 3) { size = median(sure.map(p => p.d)); if (size * s > 40) { s /= 2; continue; } break; }
      if (s === 1) break; s = Math.min(1, s * 2);
    }
    if (!size) return 1;
    if (size > 38) return Math.max(0.1, 26 / size);
    if (size < 16 && photo.w * photo.h < 1.8e6) return Math.min(2, 19 / size);
    return 1;
  }

  // ---------- counting ----------
  async function count() {
    const id = ++run; cands = []; heads = []; added = []; removed = []; checked = new WeakSet(); tiles = []; threshold = M.threshold; $('strict').value = toSlider(threshold); $('edit').checked = false; view.classList.remove('edit');
    body.dataset.state = 'counting'; tally(0); progress(0, 'Sizing up the crowd'); fit(); draw();
    const t0 = performance.now();
    try {
      const scale = await pickScale(id); if (id !== run) return;
      let done = 0;
      await scan(id, scale, t => { tiles = t; }, (i, found) => {
        const t = tiles[i];
        if (!found) { t.state = 1; draw(); return; }
        t.state = 2; t.t = performance.now(); done++;
        cands.push(...found); recount();
        const now = performance.now(); let k = 0; for (const p of heads) if (!born.has(p)) born.set(p, now + (calm.matches ? 0 : (k++ % 24) * 9));
        progress(done / tiles.length, `Scanned ${done} of ${tiles.length} sections`); animate(700);
      });
      if (id !== run) return;
      tiles = []; body.dataset.state = 'done';
      progress(1, `Finished in ${((performance.now() - t0) / 1000).toFixed(1)} seconds`);
      recount(); $('live').textContent = `${heads.length} people counted`; requestAnimationFrame(() => { measure(); draw(); });
    } catch (e) { if (id === run) { console.error(e); progress(0, 'The count could not finish. Try the photo again, or a smaller copy of it.'); } }
  }
  function recount() {
    const r = p => removed.some(q => Math.hypot(p.x - q.x, p.y - q.y) < 0.4 * q.d);
    heads = E.suppress(cands.filter(p => p.s >= threshold), M.sep).filter(p => !r(p)).concat(added);
    tally(heads.length); facts();
  }
  function facts() {
    if (body.dataset.state !== 'done') return;
    const auto = heads.filter(p => !p.hand), clear = auto.filter(p => p.s >= 0.6).length, f = n => n.toLocaleString();
    const seen = heads.filter(isChecked).length; $('uncheck').hidden = !auto.some(isChecked);
    const rows = [['Checked by you', `${f(seen)} of ${f(heads.length)}`], ['Clear heads', f(clear)], ['Partly hidden or faint', f(auto.length - clear)]];
    if (added.length) rows.push(['Added by hand', f(added.length)]); if (removed.length) rows.push(['Removed by hand', f(removed.length)]);
    $('facts').innerHTML = rows.map(([a, b]) => `<dt>${a}</dt><dd>${b}</dd>`).join('');
    $('strictout').textContent = threshold === M.threshold ? 'Recommended' : `${toSlider(threshold)}%`;
  }
  const toSlider = t => Math.round((t - FLOOR) / (0.85 - FLOOR) * 100), fromSlider = v => FLOOR + v / 100 * (0.85 - FLOOR);

  // ---------- drawing ----------
  const view = $('view'), g = view.getContext('2d'); let W = 0, H = 0, z = 1, ox = 0, oy = 0, fitted = true, until = 0, raf = 0;
  function measure() { const r = view.getBoundingClientRect(), d = devicePixelRatio || 1; W = r.width; H = r.height; if (view.width !== Math.round(W * d) || view.height !== Math.round(H * d)) { view.width = Math.round(W * d); view.height = Math.round(H * d); if (fitted) fitNow(); } }
  const fitZoom = () => Math.min(W / photo.w, H / photo.h);
  function fitNow() { if (!photo || !W) return; z = fitZoom(); ox = (W - photo.w * z) / 2; oy = (H - photo.h * z) / 2; fitted = true; }
  function fit() { measure(); fitNow(); draw(); }
  function zoomAt(f, x = W / 2, y = H / 2) {
    if (!photo) return; const n = Math.max(fitZoom(), Math.min(12, z * f)); ox = x - (x - ox) * n / z; oy = y - (y - oy) * n / z; z = n; fitted = n === fitZoom(); if (fitted) fitNow(); clamp(); draw();
  }
  function clamp() { const pw = photo.w * z, ph = photo.h * z; ox = pw <= W ? (W - pw) / 2 : Math.min(0, Math.max(W - pw, ox)); oy = ph <= H ? (H - ph) / 2 : Math.min(0, Math.max(H - ph, oy)); }
  function animate(ms) { until = Math.max(until, performance.now() + ms); draw(); }
  function draw() { if (!raf) raf = requestAnimationFrame(t => { raf = 0; paint(performance.now()); if (performance.now() < until) draw(); }); }
  function paint(now) {
    const d = devicePixelRatio || 1; g.setTransform(d, 0, 0, d, 0, 0); g.clearRect(0, 0, W, H); if (!photo) return;
    g.imageSmoothingEnabled = z < 3; g.drawImage(photo.canvas, ox, oy, photo.w * z, photo.h * z);
    const busy = body.dataset.state === 'counting';
    if (busy) {
      if (!tiles.length) { g.fillStyle = 'rgba(16,30,38,.5)'; g.fillRect(ox, oy, photo.w * z, photo.h * z); }
      for (const t of tiles) {
        const a = t.state === 2 ? Math.max(0, 1 - (now - t.t) / 350) * .5 : .5; if (a <= 0) continue;
        g.fillStyle = `rgba(16,30,38,${t.state === 1 ? .22 : a})`; g.fillRect(ox + t.x * z, oy + t.y * z, t.w * z + .5, t.h * z + .5);
      }
      g.strokeStyle = '#43e0f5'; g.lineWidth = 2; g.beginPath();
      for (const t of tiles) if (t.state === 1) { // corner brackets on the sections being read right now
        const x = ox + t.x * z + 3, y = oy + t.y * z + 3, w = t.w * z - 6, h = t.h * z - 6, l = Math.min(16, w / 3, h / 3);
        for (const [a, b, i, j] of [[x, y, 1, 1], [x + w, y, -1, 1], [x, y + h, 1, -1], [x + w, y + h, -1, -1]]) { g.moveTo(a + i * l, b); g.lineTo(a, b); g.lineTo(a, b + j * l); }
      }
      g.stroke();
    }
    if (marks !== 'off') paintMarks(g, now, z, ox, oy, W, H);
  }
  function paintMarks(g, now, z, ox, oy, W, H) {
    const under = new Path2D(), over = new Path2D(), hand = new Path2D(), seen = new Path2D(), pops = [];
    for (const p of heads) {
      const x = ox + p.x * z, y = oy + p.y * z, r0 = marks === 'dots' ? Math.max(1.6, Math.min(5, p.d * z * .16)) : Math.max(2.2, p.d * z * .52);
      if (x < -r0 || y < -r0 || x > W + r0 || y > H + r0) continue;
      const age = now - (born.get(p) ?? -1e9); if (age < 0) continue;
      if (age < 320) { const e = age / 320; pops.push([x, y, r0 * (2.1 - 1.1 * (1 - (1 - e) ** 3)), e]); continue; }
      const q = p.hand ? hand : checked.has(p) ? seen : over; q.moveTo(x + r0, y); q.arc(x, y, r0, 0, 7); under.moveTo(x + r0, y); under.arc(x, y, r0, 0, 7);
    }
    const lw = Math.max(1.2, Math.min(3, 1 + z * .6));
    if (marks === 'dots') { g.lineWidth = 2; g.strokeStyle = 'rgba(6,24,31,.8)'; g.stroke(under); g.fillStyle = '#43e0f5'; g.fill(over); g.fillStyle = '#ffd84a'; g.fill(hand); g.fillStyle = '#ff5cc8'; g.fill(seen); }
    else { g.lineWidth = lw + 1.6; g.strokeStyle = 'rgba(6,24,31,.55)'; g.stroke(under); g.lineWidth = lw; g.strokeStyle = '#43e0f5'; g.stroke(over); g.strokeStyle = '#ffd84a'; g.stroke(hand); g.lineWidth = lw + 1; g.strokeStyle = '#ff5cc8'; g.stroke(seen); }
    for (const [x, y, r, e] of pops) { g.beginPath(); g.arc(x, y, r, 0, 7); g.lineWidth = lw + 1; g.strokeStyle = `rgba(200,248,255,${.35 + .65 * e})`; g.stroke(); }
  }

  // ---------- loading ----------
  async function load(blob, name) {
    run++; let bmp;
    try { bmp = await createImageBitmap(blob); } catch { body.dataset.state = photo ? body.dataset.state : 'empty'; $('status').textContent = 'That file is not a photo this browser can open. Try a JPEG or PNG.'; return; }
    const s = Math.min(1, Math.sqrt(MAX_PIXELS / (bmp.width * bmp.height))), w = Math.round(bmp.width * s), h = Math.round(bmp.height * s);
    const c = document.createElement('canvas'); c.width = w; c.height = h; const x = c.getContext('2d'); x.imageSmoothingQuality = 'high'; x.drawImage(bmp, 0, 0, w, h); bmp.close();
    photo = { canvas: c, w, h, name: (name || 'crowd').replace(/\.[^.]+$/, '') }; fitted = true; count();
  }
  for (const s of SAMPLES) {
    const b = document.createElement('button'); b.type = 'button'; b.innerHTML = `<img alt="" src="${encodeURI(s.file)}">${s.name}`;
    b.onclick = async () => {
      try { const r = await fetch(encodeURI(s.file)); if (!r.ok) throw 0; load(await r.blob(), s.name); }
      catch { $('status').textContent = 'The examples need the app to run from a web server. Choose the photo from your computer instead.'; }
    };
    b.querySelector('img').onerror = () => b.remove(); // the example photos are not part of the public repository
    $('samples').append(b);
  }
  $('choose').onclick = () => $('file').click(); $('file').onchange = e => { const f = e.target.files[0]; if (f) load(f, f.name); e.target.value = ''; };
  $('another').onclick = () => { run++; photo = null; heads = []; cands = []; body.dataset.state = 'empty'; tally(0); progress(0, 'Waiting for a photo'); };
  addEventListener('paste', e => { const f = [...e.clipboardData.files].find(f => f.type.startsWith('image/')); if (f) load(f, 'pasted photo'); });
  let depth = 0;
  addEventListener('dragenter', e => { e.preventDefault(); depth++; $('stage').classList.add('dropping'); });
  addEventListener('dragleave', () => { if (--depth <= 0) { depth = 0; $('stage').classList.remove('dropping'); } });
  addEventListener('dragover', e => e.preventDefault());
  addEventListener('drop', e => { e.preventDefault(); depth = 0; $('stage').classList.remove('dropping'); const f = e.dataTransfer.files[0]; if (f) load(f, f.name); });

  // ---------- controls ----------
  $('strict').oninput = e => { const v = +e.target.value; threshold = v === toSlider(M.threshold) ? M.threshold : fromSlider(v); recount(); draw(); };
  $('strict').onchange = () => { $('live').textContent = `${heads.length} people counted`; };
  $('marks').onchange = e => { marks = e.target.value; draw(); };
  $('edit').onchange = e => view.classList.toggle('edit', e.target.checked);
  $('uncheck').onclick = () => { checked = new WeakSet(); facts(); draw(); };
  $('zin').onclick = () => zoomAt(1.6); $('zout').onclick = () => zoomAt(1 / 1.6); $('zfit').onclick = fit;
  view.addEventListener('wheel', e => { e.preventDefault(); const r = view.getBoundingClientRect(); zoomAt(Math.exp(-e.deltaY * (e.ctrlKey ? .01 : .002)), e.clientX - r.left, e.clientY - r.top); }, { passive: false });
  view.addEventListener('keydown', e => {
    const s = 60, k = { ArrowLeft: [s, 0], ArrowRight: [-s, 0], ArrowUp: [0, s], ArrowDown: [0, -s] }[e.key];
    if (k && photo) { e.preventDefault(); ox += k[0]; oy += k[1]; clamp(); draw(); } else if (e.key === '+' || e.key === '=') zoomAt(1.4); else if (e.key === '-') zoomAt(1 / 1.4); else if (e.key === '0') fit();
  });
  const ptr = new Map(); let moved = 0, pinch = 0, last = null; // last: where the hovering cursor was, in view pixels
  // Check every head the cursor crossed since its last position, so a quick sweep does not skip any.
  function hover(e) {
    if (body.dataset.state !== 'done' || marks === 'off') { last = null; return; }
    const r = view.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top, a = last || { x, y }, dx = x - a.x, dy = y - a.y, len = dx * dx + dy * dy; let hit = false;
    for (const p of heads) {
      if (isChecked(p)) continue;
      const px = ox + p.x * z, py = oy + p.y * z, t = len ? Math.max(0, Math.min(1, ((px - a.x) * dx + (py - a.y) * dy) / len)) : 0;
      if (Math.hypot(a.x + t * dx - px, a.y + t * dy - py) <= Math.max(4, p.d * z * .52)) { checked.add(p); hit = true; }
    }
    last = { x, y }; if (hit) { facts(); draw(); }
  }
  view.addEventListener('pointerleave', () => { last = null; });
  view.addEventListener('pointerdown', e => { view.setPointerCapture(e.pointerId); ptr.set(e.pointerId, e); moved = 0; pinch = 0; last = null; view.classList.add('drag'); });
  view.addEventListener('pointermove', e => {
    const p = ptr.get(e.pointerId); if (!photo) return; if (!p) { hover(e); return; } // a drag pans, so it checks nothing const r = view.getBoundingClientRect();
    if (ptr.size === 2) {
      ptr.set(e.pointerId, e); const [a, b] = [...ptr.values()], d = Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY);
      if (pinch) zoomAt(d / pinch, (a.clientX + b.clientX) / 2 - r.left, (a.clientY + b.clientY) / 2 - r.top); pinch = d; moved = 99; return;
    }
    const dx = e.clientX - p.clientX, dy = e.clientY - p.clientY; moved += Math.abs(dx) + Math.abs(dy); ptr.set(e.pointerId, e);
    if (moved > 4) { ox += dx; oy += dy; clamp(); draw(); }
  });
  const up = e => { const had = ptr.delete(e.pointerId); if (!ptr.size) view.classList.remove('drag'); if (had && e.type === 'pointerup' && moved <= 4 && !ptr.size && body.dataset.state === 'done') { if ($('edit').checked) correct(e); else hover(e); } }; // touch has no hover, so a tap checks
  view.addEventListener('pointerup', up); view.addEventListener('pointercancel', up);
  function correct(e) {
    const r = view.getBoundingClientRect(), x = (e.clientX - r.left - ox) / z, y = (e.clientY - r.top - oy) / z; if (x < 0 || y < 0 || x > photo.w || y > photo.h) return;
    let hit = null, best = 1; for (const p of heads) { const q = Math.hypot(p.x - x, p.y - y) / Math.max(p.d * .55, 7 / z); if (q < best) { best = q; hit = p; } }
    if (hit) { if (hit.hand) added = added.filter(p => p !== hit); else removed.push(hit); }
    else { const near = heads.slice().sort((a, b) => Math.hypot(a.x - x, a.y - y) - Math.hypot(b.x - x, b.y - y)).slice(0, 7); const p = { x, y, d: median(near.map(q => q.d)) || 24, s: 1, hand: true }; added.push(p); born.set(p, performance.now()); }
    recount(); animate(400); $('live').textContent = `${heads.length} people counted`;
  }

  // ---------- saving ----------
  function save(blob, name) { const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 5000); }
  $('savepng').onclick = () => {
    const c = document.createElement('canvas'), bar = Math.round(Math.max(44, photo.w * .035)); c.width = photo.w; c.height = photo.h + bar; const q = c.getContext('2d'); q.drawImage(photo.canvas, 0, 0);
    const keep = marks; if (marks === 'off') marks = 'rings'; paintMarks(q, 1e12, 1, 0, 0, photo.w, photo.h); marks = keep;
    q.fillStyle = '#14232c'; q.fillRect(0, photo.h, photo.w, bar); q.fillStyle = '#fff'; q.font = `600 ${Math.round(bar * .5)}px "Avenir Next", "Segoe UI", sans-serif`; q.textBaseline = 'middle'; q.fillText(`${heads.length.toLocaleString()} people counted`, bar * .4, photo.h + bar / 2);
    c.toBlob(b => save(b, `${photo.name} - ${heads.length} people.png`));
  };
  $('savecsv').onclick = () => save(new Blob(['x,y,head_size_px,confidence,source\n' + heads.map(p => [p.x.toFixed(1), p.y.toFixed(1), p.d.toFixed(1), p.hand ? '' : p.s.toFixed(3), p.hand ? 'hand' : 'auto'].join(',')).join('\n') + '\n'], { type: 'text/csv' }), `${photo.name} - positions.csv`);

  new ResizeObserver(() => { measure(); if (photo) { if (!fitted) clamp(); draw(); } }).observe(view);
  tally(0);
})();
