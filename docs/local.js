/* The online version's backend: the same API as helioscan/api.py, running in the visitor's browser.
   Photos and results are kept in this browser's IndexedDB and are never sent anywhere. */

const get = async (url) => { const r = await fetch(url); if (!r.ok) throw fail(`${url} could not be loaded.`, r.status); return r; };
const fail = (msg, status) => Object.assign(new Error(msg), { status });
const config = get('config.json').then((r) => r.json());

/* ---------- Model ---------- */
let session;
export function loadModel() {
  session ??= (async () => {
    const ort = await import('./ort/ort.wasm.min.mjs');
    ort.env.wasm.wasmPaths = new URL('ort/', document.baseURI).href;
    ort.env.wasm.numThreads = 1; // threads need special server headers that free static hosts don't send
    const bytes = new Uint8Array(await (await get('model.onnx')).arrayBuffer());
    return { ort, run: await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] }) };
  })().catch((e) => { session = undefined; console.error(e); throw fail('The model couldn’t be loaded. Check your connection and try again.', 500); });
  return session;
}

/* Pillow's bicubic resize, reproduced so photos look the same to the model here as in training. */
function weights(from, to) {
  const scale = from / to, f = Math.max(scale, 1), out = [];
  const cubic = (x) => { x = Math.abs(x); return x < 1 ? (1.5 * x - 2.5) * x * x + 1 : x < 2 ? ((-.5 * x + 2.5) * x - 4) * x + 2 : 0; };
  for (let i = 0; i < to; i++) {
    const c = (i + .5) * scale, lo = Math.max(0, Math.trunc(c - 2 * f + .5)), hi = Math.min(from, Math.trunc(c + 2 * f + .5)), w = [];
    let sum = 0;
    for (let x = lo; x < hi; x++) { const v = cubic((x + .5 - c) / f); w.push(v); sum += v; }
    out.push([lo, w.map((v) => v / sum)]);
  }
  return out;
}
export function resize(src, sw, sh, dw, dh, step, channels, bytes) {
  const Type = bytes ? Uint8ClampedArray : Float32Array, fix = bytes ? (v) => Math.floor(v + .5) : (v) => v;
  const mid = new Type(dw * sh * channels), out = new Type(dw * dh * channels), wx = weights(sw, dw), wy = weights(sh, dh);
  for (let y = 0; y < sh; y++) for (let x = 0; x < dw; x++) for (let c = 0; c < channels; c++) {
    const [lo, w] = wx[x]; let v = 0;
    for (let k = 0; k < w.length; k++) v += src[(y * sw + lo + k) * step + c] * w[k];
    mid[(y * dw + x) * channels + c] = fix(v);
  }
  for (let y = 0; y < dh; y++) { const [lo, w] = wy[y];
    for (let x = 0; x < dw * channels; x++) { let v = 0; for (let k = 0; k < w.length; k++) v += mid[(lo + k) * dw * channels + x] * w[k]; out[y * dw * channels + x] = fix(v); } }
  return out;
}

const canvas = (w, h) => Object.assign(document.createElement('canvas'), { width: w, height: h });
const toBlob = (c, type, q) => new Promise((ok, no) => c.toBlob((b) => (b ? ok(b) : no(fail('The photo couldn’t be saved.', 500))), type, q));

async function decode(file) {
  if (file.size > 20 * 1024 * 1024) throw fail('File is larger than 20 MB.', 422);
  try { return await createImageBitmap(file, { imageOrientation: 'from-image', colorSpaceConversion: 'none' }); }
  catch { throw fail('Not a readable image. Use JPEG, PNG or WebP.', 422); }
}
export async function classify(bitmap) {
  const { card } = await config, { ort, run } = await loadModel(), S = card.input_size;
  const fit = Math.min(1, 4000 / Math.max(bitmap.width, bitmap.height)), w = Math.max(1, Math.round(bitmap.width * fit)), h = Math.max(1, Math.round(bitmap.height * fit));
  const ctx = canvas(w, h).getContext('2d', { willReadFrequently: true });
  ctx.drawImage(bitmap, 0, 0, w, h);
  const start = performance.now(), small = resize(ctx.getImageData(0, 0, w, h).data, w, h, S, S, 4, 3, true), input = new Float32Array(3 * S * S);
  for (let i = 0; i < S * S; i++) for (let c = 0; c < 3; c++) input[c * S * S + i] = (small[i * 3 + c] / 255 - card.mean[c]) / card.std[c];
  const out = await run.run({ image: new ort.Tensor('float32', input, [1, 3, S, S]) });
  const z = Array.from(out.logits.data, (v) => v / card.temperature), top = Math.max(...z), e = z.map((v) => Math.exp(v - top)), sum = e.reduce((a, b) => a + b, 0);
  const probs = e.map((v) => v / sum), best = probs.indexOf(Math.max(...probs)), [, , ch, cw] = out.cam.dims;
  return { label: card.classes[best], confidence: probs[best], probabilities: Object.fromEntries(card.classes.map((c, i) => [c, probs[i]])),
    low: probs[best] < card.confidence_threshold, cam: out.cam.data.slice(best * ch * cw, (best + 1) * ch * cw), cw, ch, ms: Math.round((performance.now() - start) * 100) / 100 };
}
const STOPS = [0, 96, 176, 255], HEAT = [[255, 255, 249, 220], [214, 190, 115, 38], [10, 11, 22, 38], [0, 60, 145, 190]];
function ramp(v, c) { let i = 0; while (i < 2 && v > STOPS[i + 1]) i++; return HEAT[c][i] + ((v - STOPS[i]) / (STOPS[i + 1] - STOPS[i])) * (HEAT[c][i + 1] - HEAT[c][i]); }
function heatmap(p, w, h) {
  const lo = Math.min(...p.cam), span = Math.max(...p.cam) - lo, norm = p.cam.map((v) => (span > 1e-6 ? (v - lo) / span : 0));
  const big = resize(norm, p.cw, p.ch, w, h, 1, 1, false), c = canvas(w, h), ctx = c.getContext('2d'), img = ctx.createImageData(w, h);
  for (let i = 0; i < big.length; i++) { const v = Math.floor(Math.min(1, Math.max(0, big[i])) * 255); for (let k = 0; k < 4; k++) img.data[i * 4 + k] = ramp(v, k); }
  ctx.putImageData(img, 0, 0);
  return toBlob(c, 'image/png');
}

/* ---------- Storage ---------- */
const db = new Promise((ok, no) => {
  const r = indexedDB.open('helioscan', 1);
  r.onupgradeneeded = () => { r.result.createObjectStore('inspections', { keyPath: 'id' }); r.result.createObjectStore('settings'); };
  r.onsuccess = () => ok(r.result); r.onerror = () => no(r.error);
});
db.catch(() => {});
async function tx(store, mode, act) {
  let d; try { d = await db; } catch { throw fail('This browser is blocking storage, so results can’t be saved. Try a normal (not private) window.', 500); }
  return new Promise((ok, no) => {
    const t = d.transaction(store, mode), r = act(t.objectStore(store));
    t.oncomplete = () => ok(r.result); t.onerror = t.onabort = () => no(fail('Results couldn’t be saved. This browser may be out of space.', 500));
  });
}
const all = async () => (await tx('inspections', 'readonly', (s) => s.getAll())).sort((a, b) => b.created_at.localeCompare(a.created_at));
const settings = async () => ({ ...(await config).settings, ...(await tx('settings', 'readonly', (s) => s.get('values'))) });
const urls = new Map();
function links(r) { if (!urls.has(r.id)) urls.set(r.id, [URL.createObjectURL(r.photo), URL.createObjectURL(r.heat)]); return urls.get(r.id); }

const round = (v) => Math.round(v * 100) / 100;
function loss(label, s, { faults, days }, panels = 1) {
  const kwh = faults[label].loss_pct.map((p) => (s.panel_watts / 1000) * s.sun_hours * days * panels * (p / 100));
  return { est_loss_kwh_month: kwh.map(round), est_loss_inr_month: kwh.map((v) => round(v * s.tariff_inr)) };
}
function present(r, s, cfg) {
  const { photo, heat, low, ...item } = r, effective_label = r.corrected_label ?? r.label, f = cfg.faults[effective_label], [image_url, heatmap_url] = links(r);
  return { ...item, effective_label, needs_review: low && !r.corrected_label, priority: f.priority, action: f.action, loss_pct_range: f.loss_pct, ...loss(effective_label, s, cfg), image_url, heatmap_url };
}

/* ---------- API ---------- */
async function inspect(form) {
  const file = form.get('files'), bitmap = await decode(file);
  try {
    const p = await classify(bitmap), k = Math.min(1, 1600 / Math.max(bitmap.width, bitmap.height)), w = Math.max(1, Math.round(bitmap.width * k)), h = Math.max(1, Math.round(bitmap.height * k));
    const c = canvas(w, h); c.getContext('2d').drawImage(bitmap, 0, 0, w, h);
    const r = { id: Array.from(crypto.getRandomValues(new Uint8Array(16)), (b) => b.toString(16).padStart(2, '0')).join(''), source: 'model', filename: file.name, created_at: new Date().toISOString(), width: bitmap.width, height: bitmap.height,
      label: p.label, confidence: p.confidence, probabilities: p.probabilities, low: p.low, corrected_label: null, latency_ms: p.ms,
      photo: await toBlob(c, 'image/jpeg', .88), heat: await heatmap(p, Math.max(1, Math.round(w / 2)), Math.max(1, Math.round(h / 2))) };
    await tx('inspections', 'readwrite', (s) => s.put(r));
    return { results: [present(r, await settings(), await config)], errors: [] };
  } finally { bitmap.close(); }
}
const localDay = (d) => `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`;
async function summary() {
  const cfg = await config, s = await settings(), rows = await all(), by_label = Object.fromEntries(Object.keys(cfg.faults).map((c) => [c, 0]));
  const by_priority = { critical: 0, high: 0, medium: 0, low: 0, none: 0 }, days = new Map();
  for (let n = 13; n >= 0; n--) { const d = new Date(); d.setHours(12); d.setDate(d.getDate() - n); days.set(localDay(d), { date: localDay(d), total: 0, faults: 0 }); }
  for (const r of rows) {
    const l = r.corrected_label ?? r.label, d = days.get(localDay(new Date(r.created_at)));
    by_label[l]++; by_priority[cfg.faults[l].priority]++;
    if (d) { d.total++; d.faults += l !== 'Clean'; }
  }
  const sums = Object.entries(by_label).map(([l, n]) => loss(l, s, cfg, n)), add = (k) => [0, 1].map((i) => round(sums.reduce((a, x) => a + x[k][i], 0)));
  return { total: rows.length, faults: rows.length - by_label.Clean, needs_review: rows.filter((r) => r.low && !r.corrected_label).length, by_label, by_priority,
    est_loss_kwh_month: add('est_loss_kwh_month'), est_loss_inr_month: add('est_loss_inr_month'), daily: [...days.values()] };
}
export async function exportCsv() {
  const cfg = await config, s = await settings(), cols = ['id', 'created_at', 'filename', 'effective_label', 'label', 'corrected_label', 'confidence', 'needs_review', 'priority', 'action'];
  const cell = (v) => { v = String(v ?? ''); if (/^\s*[=+\-@]/.test(v)) v = `'${v}`; return /[",\r\n]/.test(v) ? `"${v.replaceAll('"', '""')}"` : v; };
  const rows = (await all()).map((r) => { const x = present(r, s, cfg); return [...cols.map((c) => x[c]), ...x.loss_pct_range, ...x.est_loss_kwh_month, ...x.est_loss_inr_month]; });
  const head = [...cols, ...['assumed_loss_pct', 'est_loss_kwh_month', 'est_loss_inr_month'].flatMap((n) => [`${n}_low`, `${n}_high`])];
  return new Blob([`\ufeff${[head, ...rows].map((r) => r.map(cell).join(',')).join('\r\n')}\r\n`], { type: 'text/csv' });
}
async function one(id) { const r = await tx('inspections', 'readonly', (s) => s.get(id)); if (!r) throw fail('Inspection not found.', 404); return r; }

export async function request(path, { method = 'GET', body } = {}) {
  const [route, query] = path.split('?'), [name, raw] = route.split('/'), id = raw && decodeURIComponent(raw), q = new URLSearchParams(query);
  if (name === 'health') { const { card } = await config; return { status: 'ok', demo: false, model_loaded: true, model: { name: card.name, version: card.version, input_size: card.input_size, classes: card.classes, threshold: card.confidence_threshold } }; }
  if (name === 'metrics') return (await get('metrics.json')).json();
  if (name === 'inspect') return inspect(body);
  if (name === 'summary') return summary();
  if (name === 'settings') { if (method === 'PUT') await tx('settings', 'readwrite', (s) => s.put(JSON.parse(body), 'values')); return settings(); }
  if (name !== 'inspections') throw fail('Not found.', 404);
  if (!id) { const rows = await all(), at = +q.get('offset') || 0, s = await settings(), cfg = await config; return { total: rows.length, items: rows.slice(at, at + (+q.get('limit') || 50)).map((r) => present(r, s, cfg)) }; }
  const r = await one(id);
  if (method === 'DELETE') { await tx('inspections', 'readwrite', (s) => s.delete(id)); links(r).forEach((u) => URL.revokeObjectURL(u)); urls.delete(id); return null; }
  if (method === 'PATCH') { r.corrected_label = JSON.parse(body).corrected_label; await tx('inspections', 'readwrite', (s) => s.put(r)); }
  return present(r, await settings(), await config);
}
