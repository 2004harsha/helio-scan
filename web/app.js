'use strict';
/* HelioScan front end. Every string from the server or the user goes in as a text node, never as HTML. */

const CLASSES = {
  'Electrical-damage': 'Electrical damage', 'Physical-Damage': 'Physical damage', 'Bird-drop': 'Bird droppings',
  'Snow-Covered': 'Snow cover', 'Dusty': 'Dust', 'Clean': 'Clean',
};
const MODEL_ORDER = ['Bird-drop', 'Clean', 'Dusty', 'Electrical-damage', 'Physical-Damage', 'Snow-Covered'];
const PRIORITY = { critical: ['Critical', 0], high: ['High', 1], medium: ['Medium', 2], low: ['Low', 3], none: ['No action', 4] };
const cname = (c) => (Object.hasOwn(CLASSES, c) ? CLASSES[c] : String(c ?? 'Unknown'));
const pkey = (p) => (Object.hasOwn(PRIORITY, p) ? p : 'none');

/* ---------- DOM ---------- */
const $ = (s, r = document) => r.querySelector(s);
function put(el, kids) {
  for (const k of kids.flat(Infinity)) if (k != null && k !== false && k !== '') el.append(k instanceof Node ? k : document.createTextNode(String(k)));
  return el;
}
function h(tag, props, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null || v === false) continue;
    if (k === 'class') el.className = v;
    else if (k === 'style') Object.assign(el.style, v);
    else if (k === 'tip') el.dataset.tip = v;
    else if (k.startsWith('on')) el.addEventListener(k.slice(2), v);
    else if (k === 'value' || k === 'disabled') el[k] = v;
    else el.setAttribute(k, v === true ? '' : v);
  }
  return put(el, kids);
}
const button = (text, onclick, cls = 'btn', props = {}) => h('button', { type: 'button', class: cls, onclick, ...props }, text);
const SHAPES = {
  critical: 'M5 1h6l4 4v6l-4 4H5l-4-4V5z', high: 'M8 1.5 15.5 14.5H.5z', medium: 'M8 .8 15.2 8 8 15.2.8 8z',
  low: 'M8 2a6 6 0 1 0 0 12A6 6 0 0 0 8 2zm0 2.4a3.6 3.6 0 1 1 0 7.2 3.6 3.6 0 0 1 0-7.2z', none: 'm6.2 13.4-5-5 1.9-1.9 3.1 3.1 6.7-6.8 1.9 1.9z',
};
/* Priority is always shape + colour + words; `text` replaces the visible words and keeps the priority for screen readers. */
function priority(p, text) {
  const key = pkey(p), ns = 'http://www.w3.org/2000/svg', name = PRIORITY[key][0];
  const svg = document.createElementNS(ns, 'svg'), path = document.createElementNS(ns, 'path');
  svg.setAttribute('viewBox', '0 0 16 16'); svg.setAttribute('aria-hidden', 'true');
  path.setAttribute('d', SHAPES[key]); path.setAttribute('fill', 'currentColor'); svg.append(path);
  return h('span', { class: `pri p-${key}` }, svg, h('span', null, text ?? name, text && h('span', { class: 'vh' }, `, priority: ${name}`)));
}

/* ---------- Formatting ---------- */
const isNum = (v) => typeof v === 'number' && Number.isFinite(v);
const nf = (d = 0) => new Intl.NumberFormat('en-IN', { maximumFractionDigits: d });
const int = (v) => (isNum(v) ? nf().format(v) : 'Not recorded');
const pct = (v, d = 1) => (isNum(v) ? `${(v * 100).toFixed(d)}%` : 'Not recorded');
const small = (v) => nf(v < 10 ? 1 : 0).format(v);
function range(v, pre = '', post = '') {
  const [a, b] = Array.isArray(v) ? v : [v, v];
  if (!isNum(a) || !isNum(b)) return 'Not available';
  return `${pre}${small(a)}${small(a) === small(b) ? '' : `–${small(b)}`}${post}`;
}
const hi = (v) => (Array.isArray(v) ? v[1] : v) || 0;
function toDate(iso) { const s = String(iso ?? ''); return new Date(/T/.test(s) && !/(Z|[+-]\d\d:?\d\d)$/.test(s) ? `${s}Z` : s); }
function when(iso, opts = { day: 'numeric', month: 'short', year: 'numeric', hour: 'numeric', minute: '2-digit' }) {
  const d = toDate(iso); return isNaN(d) ? 'Unknown date' : d.toLocaleString(undefined, opts);
}
const DAY = { day: 'numeric', month: 'short' };
const dayName = (s) => { const d = new Date(`${s}T00:00:00`); return isNaN(d) ? String(s) : d.toLocaleDateString(undefined, DAY); };
const plural = (n, one, many = `${one}s`) => `${nf().format(n)} ${n === 1 ? one : many}`;
const needsLook = (r) => r.needs_review && !r.corrected_label;

/* ---------- API ---------- */
const NO_MODEL = 'The app hasn’t been trained yet, so it can’t check photos.';
const TRAIN = 'Close it, run train.bat (Windows) or sh train.sh (Mac, Linux) in the project folder, then start it again.';
class ApiError extends Error { constructor(msg, status) { super(msg); this.status = status; } }
/* The online version has no server: local.js answers the same requests inside the browser. */
const LOCAL = $('meta[name=helioscan-mode]') ? await import('./local.js') : null;
async function api(path, opts) {
  if (LOCAL) {
    try { return await LOCAL.request(path, opts); }
    catch (e) { if (!e.status) console.error(e); throw new ApiError(e.status ? e.message : 'Something went wrong. Reload the page and try again.', e.status || 500); }
  }
  let res;
  try { res = await fetch(`api/${path}`, opts); } catch { throw new ApiError('HelioScan isn’t running.', 0); }
  if (res.status === 204) return null;
  const body = await res.json().catch(() => null);
  if (res.ok) return body;
  if (res.status === 503) throw new ApiError(`${NO_MODEL} ${TRAIN}`, 503);
  let d = body?.errors?.[0]?.detail ?? body?.detail;
  if (Array.isArray(d)) d = d.map((x) => x?.msg ?? x?.detail).filter(Boolean).join('. ');
  throw new ApiError(typeof d === 'string' && d ? d : `Something went wrong on the server (error ${res.status}).`, res.status);
}
const send = (path, method, data) => api(path, { method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data) });
const itemPath = (id) => `inspections/${encodeURIComponent(id)}`;
const itemHref = (r) => `#/inspection/${encodeURIComponent(r.id)}`;

/* ---------- Shared ---------- */
const main = $('#main');
let toastTimer;
function toast(msg) { const t = $('#toast'); t.textContent = msg; clearTimeout(toastTimer); toastTimer = setTimeout(() => { t.textContent = ''; }, 4500); }
const blank = (title, text, ...rest) => h('div', { class: 'blank' }, h('h1', { tabindex: '-1' }, title), text && h('p', { class: 'lead' }, text), rest);
const steps = (rows) => h('ul', { class: 'steps' }, rows.map(([a, ...b]) => h('li', null, h('strong', null, a), h('span', null, b))));
const code = (s) => h('code', null, s);
function failed(err) {
  if (err.status === 0) return blank('HelioScan isn’t running', 'This page needs the app behind it. Start it from the project folder, then open the address it prints.',
    steps([['With sample data', code('python -m helioscan --demo')], ['With your own', code('python -m helioscan')]]), h('div', { class: 'row' }, button('Try again', () => start(), 'btn primary')));
  return blank(err.status === 404 ? 'That inspection is gone' : 'That didn’t load', err.status === 404 ? 'It may have been deleted.' : err.message,
    h('div', { class: 'row' }, err.status !== 404 && button('Try again', route, 'btn primary'), h('a', { class: 'btn', href: '#/fleet' }, 'Go to fleet')));
}
const loading = (...hs) => h('div', { class: 'skels', 'aria-busy': 'true' }, h('span', { class: 'vh', role: 'status' }, 'Loading'), hs.map((x) => h('div', { class: 'skel', style: { height: `${x}px` } })));
/* Skeletons only appear if loading takes long enough to notice. */
function waiting(fresh, ...hs) { setTimeout(() => { if (fresh.pending && fresh()) main.replaceChildren(loading(...hs)); }, 180); }
const focusTitle = () => $('h1', main)?.focus({ preventScroll: true });
const photo = (r, alt = '', props = {}) => h('img', { src: r.image_url, alt, ...props });

async function remove(item) {
  const d = $('#confirm');
  $('#confirm-text').textContent = `${item.filename} and its result will be removed. This can’t be undone.`;
  const yes = await new Promise((resolve) => {
    let ok = false;
    $('#confirm-no').onclick = () => d.close();
    $('#confirm-yes').onclick = () => { ok = true; d.close(); };
    d.addEventListener('close', () => resolve(ok), { once: true });
    d.showModal(); $('#confirm-no').focus();
  });
  if (!yes) return false;
  try { await api(itemPath(item.id), { method: 'DELETE' }); } catch (e) { if (e.status !== 404) { toast(`Not deleted. ${e.message}`); return false; } }
  state.cache.delete(item.id); state.order = state.order.filter((x) => x !== item.id);
  state.queue = state.queue.filter((q) => q.result?.id !== item.id);
  if (!state.queue.includes(state.selected)) state.selected = state.queue.find((q) => q.result) || null;
  toast('Inspection deleted.');
  return true;
}

/* Tooltip for [data-tip] marks */
const tip = $('#tip');
document.addEventListener('pointermove', (e) => {
  const el = e.target.closest?.('[data-tip]');
  tip.hidden = !el; if (!el) return;
  tip.textContent = el.dataset.tip;
  const r = tip.getBoundingClientRect();
  tip.style.left = `${Math.max(8, Math.min(e.clientX + 12, innerWidth - r.width - 8))}px`;
  tip.style.top = `${e.clientY - r.height - 12 < 8 ? e.clientY + 18 : e.clientY - r.height - 12}px`;
});
addEventListener('scroll', () => { tip.hidden = true; }, true);

/* ---------- State ---------- */
const state = {
  health: null, cache: new Map(), order: [], queue: [], selected: null, running: 0, opacity: 55,
  filters: { label: '', review: '' }, sort: { key: 'priority', dir: 1 }, layout: 'photos',
};
let token = 0;

async function saveCsv() {
  const url = URL.createObjectURL(await LOCAL.exportCsv());
  h('a', { href: url, download: 'helioscan-inspections.csv' }).click();
  setTimeout(() => URL.revokeObjectURL(url), 60000);
}

/* ---------- Fleet ---------- */
const FETCH = 200, FLEET_CAP = 2000;
async function allInspections() {
  const items = []; let total = 0;
  do {
    const r = await api(`inspections?limit=${FETCH}&offset=${items.length}`);
    total = r.total; items.push(...r.items);
    if (!r.items.length) break;
  } while (items.length < total && items.length < FLEET_CAP);
  state.cache = new Map(items.map((r) => [r.id, r]));
  return { items, total };
}
async function fleetView(fresh) {
  waiting(fresh, 56, 72, 420);
  const [sum, data] = await Promise.all([api('summary'), allInspections()]);
  if (!fresh()) return;
  if (!data.total) {
    const ready = state.health?.model_loaded;
    return main.replaceChildren(blank('Nothing inspected yet', 'Every photo you check is kept here, with the most urgent faults first.',
      !ready && steps([['See it with samples', 'Restart with ', code('python -m helioscan --demo')], ['Use it for real', TRAIN]]),
      ready && h('div', { class: 'row' }, h('a', { class: 'btn primary', href: '#/inspect' }, 'Inspect photos'))));
  }
  const p = sum.by_priority || {}, urgent = (p.critical || 0) + (p.high || 0), list = workList(data);
  main.replaceChildren(
    h('h1', { tabindex: '-1' }, urgent ? `${plural(urgent, 'panel')} ${urgent === 1 ? 'needs' : 'need'} attention now` : sum.faults ? 'Nothing urgent right now' : 'All clear'),
    h('p', { class: 'lead' }, urgent ? [p.critical ? `${p.critical} critical` : '', p.critical && p.high ? ' and ' : '', p.high ? `${p.high} high priority` : '', '. The most serious come first below.'] : sum.faults ? 'The faults found so far can wait for the next planned visit.' : 'None of the panels checked so far shows a fault.'),
    h('dl', { class: 'kpis' }, kpi('Checked', int(sum.total)), kpi('With a fault', int(sum.faults)), kpi('To double-check', int(sum.needs_review)),
      kpi('Estimated loss a month', range(sum.est_loss_inr_month, '₹'), `${range(sum.est_loss_kwh_month, '', ' kWh')}, based on assumed loss rates`)),
    list.node, h('div', { class: 'charts' }, faultsChart(sum, list.setLabel), trendChart(sum.daily || [])));
}
const kpi = (k, v, note) => h('div', { class: 'kpi' }, h('dt', null, k), h('dd', null, v, note && h('small', null, note)));

function faultsChart(sum, setLabel) {
  const rows = Object.entries(sum.by_label || {}).filter(([k]) => k !== 'Clean').sort((a, b) => b[1] - a[1]), max = Math.max(1, ...rows.map((r) => r[1]));
  return h('section', null, h('h2', null, 'Faults by type'), h('div', { class: 'bars' }, rows.map(([k, n]) =>
    h('button', { class: 'bar', type: 'button', 'aria-label': `${cname(k)}, ${n}. Show only these`, onclick: () => setLabel(k), tip: `${plural(n, 'panel')}${sum.total ? `, ${pct(n / sum.total, 0)} of all checked` : ''}\nSelect to show only these` },
      h('span', null, cname(k)), h('span', { class: 'track' }, n > 0 && h('i', { class: 'fill', style: { width: `${(n / max) * 100}%` } })), h('span', { class: 'val' }, int(n))))));
}
function trendChart(daily) {
  const max = Math.max(1, ...daily.map((d) => d.total)), mag = 10 ** Math.floor(Math.log10(max / 3));
  const step = Math.max(1, [1, 2, 5, 10].map((m) => m * mag).find((s) => s >= max / 3)), ceil = Math.ceil(max / step) * step;
  const node = h('section', null, h('h2', null, `Checked in the last ${daily.length} days`));
  if (!daily.some((d) => d.total)) return put(node, [h('p', { class: 'muted', style: { marginTop: '8px' } }, 'No inspections in this period.')]);
  const seg = (n, color) => n > 0 && h('i', { style: { height: `${(n / ceil) * 100}%`, background: color } });
  return put(node, [
    h('div', { class: 'legend' }, h('span', null, h('i', { style: { background: 'var(--accent)' } }), 'With a fault'), h('span', null, h('i', { style: { background: 'var(--quiet)' } }), 'Clean')),
    h('div', { class: 'plot', role: 'img', 'aria-label': 'Panels checked each day. The table below has every value.' },
      Array.from({ length: Math.round(ceil / step) + 1 }, (_, i) => h('div', { class: 'gl', style: { bottom: `${((i * step) / ceil) * 100}%` } }, h('span', null, int(i * step)))),
      h('div', { class: 'cols' }, daily.map((d) => h('div', { class: 'col', tip: `${dayName(d.date)}\n${d.faults} with a fault\n${d.total - d.faults} clean` }, seg(d.total - d.faults, 'var(--quiet)'), seg(d.faults, 'var(--accent)'))))),
    h('div', { class: 'xax' }, h('span', null, dayName(daily[0].date)), daily.length > 1 && h('span', null, dayName(daily.at(-1).date))),
    h('details', { class: 'no-print' }, h('summary', null, 'Show as a table'), simpleTable(['Day', 'Checked', 'With a fault'], daily.filter((d) => d.total).reverse().map((d) => [dayName(d.date), int(d.total), int(d.faults)])))]);
}
const simpleTable = (heads, rows) => h('div', { class: 'scroll' }, h('table', null, h('thead', null, h('tr', null, heads.map((x, i) => h('th', { scope: 'col', class: i ? 'r' : null }, x)))),
  h('tbody', null, rows.map((r) => h('tr', null, r.map((c, i) => (i ? h('td', { class: 'r' }, c) : h('th', { scope: 'row' }, c))))))));

const COLUMNS = [
  { key: 'label', name: 'Diagnosis', get: (r) => cname(r.effective_label) },
  { key: 'priority', name: 'Priority', get: (r) => PRIORITY[pkey(r.priority)][1] },
  { key: 'confidence', name: 'Confidence', get: (r) => r.confidence, num: true, opt: true },
  { key: 'loss', name: 'Est. loss a month', get: (r) => hi(r.est_loss_inr_month), num: true, opt: true },
  { key: 'created', name: 'Checked', get: (r) => toDate(r.created_at).getTime(), num: true, opt: true },
];
function workList({ items, total }) {
  const f = state.filters, size = () => (state.layout === 'photos' ? 12 : 25);
  let shown = size();
  const pick = (key, label, opts) => { const s = h('select', { 'aria-label': label, onchange: () => { f[key] = s.value; shown = size(); draw(); } }, opts.map(([v, t]) => h('option', { value: v }, t))); s.value = f[key]; return s; };
  const sel = {
    label: pick('label', 'Diagnosis', [['', 'All conditions'], ...Object.entries(CLASSES)]),
    review: pick('review', 'Review', [['', 'Checked or not'], ['yes', 'To double-check'], ['no', 'Settled']]),
  };
  const clear = button('Clear', () => { for (const k in sel) { f[k] = ''; sel[k].value = ''; } draw(); sel.label.focus(); }, 'link');
  const modes = ['photos', 'table'].map((m) => button(m === 'photos' ? 'Photos' : 'Table', () => { state.layout = m; shown = size(); draw(); }));
  const out = h('div'), count = h('p', { class: 'vh', role: 'status' });
  const node = h('section', { 'aria-label': 'Inspections' }, h('div', { class: 'tools no-print' }, sel.label, sel.review, clear, h('div', { class: 'seg', role: 'group', 'aria-label': 'Layout' }, modes)), count, out);

  function rows() {
    const col = COLUMNS.find((c) => c.key === state.sort.key), cmp = (a, b) => (typeof a === 'string' ? a.localeCompare(b) : a - b);
    return items.filter((r) => (!f.label || r.effective_label === f.label) && (!f.review || (f.review === 'yes') === Boolean(needsLook(r))))
      .sort((a, b) => cmp(col.get(a), col.get(b)) * state.sort.dir || toDate(b.created_at) - toDate(a.created_at));
  }
  function draw(focusKey) {
    if (state.layout === 'photos') state.sort = { key: 'priority', dir: 1 };
    const list = rows(), page = list.slice(0, shown);
    state.order = list.map((r) => r.id);
    clear.hidden = !(f.label || f.review);
    modes.forEach((b, i) => { b.className = ''; b.setAttribute('aria-pressed', String((i === 0) === (state.layout === 'photos'))); });
    count.textContent = plural(list.length, 'inspection');
    if (!list.length) return out.replaceChildren(h('div', { class: 'none' }, h('h2', null, 'No matches'), h('p', { class: 'muted' }, 'Change a filter, or clear them to see everything.')));
    out.replaceChildren(state.layout === 'photos' ? h('ul', { class: 'shots-grid' }, page.map((r) => h('li', null, card(r)))) : table(page),
      h('div', { class: 'more no-print' }, list.length > shown && button(`Show ${Math.min(size(), list.length - shown)} more`, () => {
        const at = shown; shown += size(); draw(); out.querySelectorAll('.card, .triage tbody a')[at]?.focus({ preventScroll: true });
      })), items.length < total ? h('p', { class: 'muted small' }, `From the latest ${int(items.length)} of ${int(total)}.`) : '');
    if (focusKey) $(`[data-sort="${focusKey}"]`, out)?.focus();
  }
  const card = (r) => h('a', { class: 'card', href: itemHref(r), 'data-id': r.id }, h('span', { class: 'pic' }, photo(r, '', { loading: 'lazy' })),
    h('span', { class: 'cap' }, priority(r.priority, cname(r.effective_label)), needsLook(r) && h('span', { class: 'flag' }, 'Double-check')),
    h('span', { class: 'ell muted small' }, when(r.created_at, DAY)));
  const table = (page) => h('div', { class: 'scroll' }, h('table', { class: 'triage' }, h('caption', { class: 'vh' }, 'Inspections'),
    h('thead', null, h('tr', null, h('th', { scope: 'col' }, h('span', { class: 'vh' }, 'Photo')), COLUMNS.map((c) => {
      const on = state.sort.key === c.key;
      return h('th', { scope: 'col', class: `${c.num ? 'r' : ''}${c.opt ? ' opt' : ''}`, 'aria-sort': on ? (state.sort.dir > 0 ? 'ascending' : 'descending') : null },
        h('button', { type: 'button', 'data-sort': c.key, onclick: () => { state.sort = { key: c.key, dir: on ? -state.sort.dir : c.num ? -1 : 1 }; draw(c.key); } }, c.name, on && h('span', { 'aria-hidden': 'true' }, state.sort.dir > 0 ? ' ↑' : ' ↓')));
    }), h('th', { scope: 'col', class: 'no-print' }, h('span', { class: 'vh' }, 'Delete')))),
    h('tbody', null, page.map((r) => h('tr', { onclick: (e) => { if (!e.target.closest('a, button')) location.hash = itemHref(r); } },
      h('td', null, h('span', { class: 'pic' }, photo(r, '', { loading: 'lazy' }))),
      h('td', null, h('a', { href: itemHref(r) }, cname(r.effective_label)), h('span', { class: 'ell muted small', title: r.filename }, needsLook(r) ? 'Double-check' : r.filename)),
      h('td', null, priority(r.priority)),
      h('td', { class: 'r opt' }, pct(r.confidence, 0)), h('td', { class: 'r opt' }, hi(r.est_loss_inr_month) ? range(r.est_loss_inr_month, '₹') : 'None'), h('td', { class: 'r opt' }, when(r.created_at, DAY)),
      h('td', { class: 'r no-print' }, button('Delete', async () => { if (await remove(r)) route(); }, 'link gone', { 'aria-label': `Delete ${r.filename}` })))))),
    h('p', { style: { marginTop: '18px' }, class: 'no-print' }, LOCAL ? button('Download all inspections as CSV', saveCsv, 'link') : h('a', { href: 'api/export.csv', download: 'helioscan-inspections.csv' }, 'Download all inspections as CSV')));
  draw();
  return { node, setLabel: (k) => { f.label = k; sel.label.value = k; shown = size(); draw(); node.scrollIntoView({ block: 'start', behavior: 'smooth' }); sel.label.focus({ preventScroll: true }); } };
}

/* ---------- One inspection ---------- */
function resultCard(r, { level, onchange, ondelete }) {
  const card = h('article', { class: 'result' });
  const draw = () => {
    const ratio = r.width && r.height ? r.width / r.height : 4 / 3, noLoss = hi(r.est_loss_kwh_month) === 0;
    const box = { aspectRatio: String(ratio), maxWidth: `calc(76vh * ${ratio.toFixed(4)})` }, alt = `Panel photo, ${r.filename}`;
    const probs = Object.entries(r.probabilities || {}).sort((a, b) => b[1] - a[1]);
    let overlay, heat;
    if (r.heatmap_url) {
      overlay = h('img', { src: r.heatmap_url, alt: '', style: { opacity: state.opacity / 100 } });
      const out = h('output', { class: 'num muted', for: 'op' }, `${state.opacity}%`);
      const slider = h('input', { type: 'range', id: 'op', min: '0', max: '100', step: '5', value: state.opacity, 'aria-describedby': 'op-note', oninput: () => { state.opacity = +slider.value; overlay.style.opacity = state.opacity / 100; out.textContent = `${state.opacity}%`; } });
      heat = h('div', { class: 'no-print' }, h('div', { class: 'opacity' }, h('label', { for: 'op' }, 'Heatmap'), slider, out), h('p', { class: 'muted small', id: 'op-note' }, 'Warmer areas influenced the model most. They don’t outline the damage.'));
      overlay.addEventListener('error', () => { overlay.remove(); heat.remove(); });
    }
    card.replaceChildren(
      h('div', { class: 'print-only' }, h('div', { class: 'rep' }, h('strong', null, 'HelioScan inspection report'), h('span', null, r.id)),
        h('div', { class: 'shots' }, h('figure', null, h('div', { class: 'stage', style: { aspectRatio: box.aspectRatio } }, photo(r, alt)), h('figcaption', null, 'Photo')),
          r.heatmap_url && h('figure', null, h('div', { class: 'stage', style: { aspectRatio: box.aspectRatio } }, photo(r), h('img', { src: r.heatmap_url, alt: '', style: { opacity: .55 } })), h('figcaption', null, 'Areas that influenced the model most')))),
      h('div', { class: 'look no-print' }, h('div', { class: 'stage', style: { ...box, viewTransitionName: 'photo' } }, photo(r, alt), overlay), heat),
      h('div', { class: 'diag' },
        h('div', null, priority(r.priority, r.priority === 'none' ? 'No action needed' : `${PRIORITY[pkey(r.priority)][0]} priority`),
          h(level, { class: 'title', tabindex: '-1' }, cname(r.effective_label || r.label)), h('p', { class: 'act' }, r.action)),
        needsLook(r) && h('div', { class: 'notice' }, h('h3', null, 'Double-check this one'), h('p', { class: 'muted' }, `At ${pct(r.confidence, 0)}, the confidence is too low to rely on. Look at the photo or the panel, then confirm or change the label below.`)),
        h('dl', { class: 'facts' },
          fact('Estimated loss', noLoss ? 'None expected' : `${range(r.est_loss_inr_month, '₹')} a month`, !noLoss && Array.isArray(r.loss_pct_range) && `${range(r.est_loss_kwh_month, '', ' kWh')}. Assumes this fault costs one panel ${r.loss_pct_range[0]}–${r.loss_pct_range[1]}% of its output. Not measured.`),
          fact('Checked', when(r.created_at)), fact('Photo', r.filename), isNum(r.latency_ms) && fact('Model time', `${nf().format(r.latency_ms)} ms`),
          r.corrected_label && fact('Label', r.corrected_label === r.label ? 'Confirmed by a person' : 'Changed by a person', r.corrected_label !== r.label && `First diagnosis: ${cname(r.label)}`)),
        h('section', null, h('h3', null, 'Confidence'), h('div', { class: 'bars' }, probs.map(([k, p], i) => bar(cname(k), p, pct(p), i > 0)))),
        correction(),
        h('div', { class: 'foot no-print' }, button('Print report', printReport), button('Delete', async () => { if (await remove(r)) ondelete(); }, 'link gone'))));
  };
  function correction() {
    const sel = h('select', { id: 'fix' }, Object.entries(CLASSES).map(([v, t]) => h('option', { value: v }, t)));
    sel.value = r.corrected_label || r.label;
    const btn = button('', () => save(sel.value));
    const name = () => { btn.textContent = sel.value === r.corrected_label ? 'Saved' : sel.value === r.label ? 'Confirm' : 'Save change'; btn.disabled = sel.value === r.corrected_label; };
    sel.addEventListener('change', name); name();
    async function save(v) {
      btn.disabled = true;
      try { r = await send(itemPath(r.id), 'PATCH', { corrected_label: v }); state.cache.set(r.id, r); onchange?.(r); draw(); $('#fix', card)?.focus({ preventScroll: true }); toast(v === null ? 'Back to the first diagnosis.' : 'Label saved.'); }
      catch (e) { name(); toast(`Label not saved. ${e.message}`); }
    }
    return h('div', { class: 'fix no-print' }, h('label', { for: 'fix' }, 'Is this label right?'), h('div', { class: 'row' }, sel, btn, r.corrected_label && button('Undo', () => save(null), 'link')));
  }
  draw();
  return card;
}
const fact = (k, v, note) => h('div', null, h('dt', null, k), h('dd', null, v, note && h('small', null, note)));
const bar = (name, frac, text, dim) => h('div', { class: `bar${dim ? '' : ' on'}` }, h('span', null, name), h('span', { class: 'track' }, frac > 0 && h('i', { class: `fill${dim ? ' dim' : ''}`, style: { width: `${Math.min(1, frac) * 100}%` } })), h('span', { class: 'val' }, text));
async function printReport() {
  await Promise.all([...document.querySelectorAll('.print-only img')].map((i) => i.decode().catch(() => {})));
  print();
}
function neighbours(id) { const i = state.order.indexOf(id); return i < 0 ? [] : [state.order[i - 1], state.order[i + 1]]; }
async function detailView(fresh, id) {
  const show = (r) => {
    const [prev, next] = neighbours(id), link = (x, t) => x && h('a', { href: itemHref({ id: x }) }, t);
    main.replaceChildren(h('nav', { class: 'crumbs no-print', 'aria-label': 'Inspections' }, h('a', { href: '#/fleet' }, '← Fleet'), h('div', null, link(prev, 'Previous'), link(next, 'Next'))),
      resultCard(r, { level: 'h1', ondelete: () => { location.hash = '#/fleet'; }, onchange: (n) => { const q = state.queue.find((x) => x.result?.id === n.id); if (q) q.result = n; } }));
  };
  const hit = state.cache.get(id);
  if (hit) return show(hit);
  waiting(fresh, 24, 480);
  const r = await api(itemPath(id));
  if (fresh()) show(r);
}

/* ---------- Inspect ---------- */
const MAX_FILES = 50;
let view = null;
function addFiles(list) {
  const all = [...list], files = all.filter((f) => f.type.startsWith('image/'));
  if (!all.length) return;
  if (!files.length) return toast('Those aren’t images. Add JPEG or PNG photos.');
  if (files.length > MAX_FILES) toast(`Only the first ${MAX_FILES} photos were added.`);
  else if (files.length < all.length) toast(`${plural(all.length - files.length, 'file')} skipped. Only images can be checked.`);
  for (const file of files.slice(0, MAX_FILES)) {
    const q = { file, url: URL.createObjectURL(file), name: file.name || 'Pasted photo', status: 'waiting' };
    q.node = button('', () => { state.selected = q; drawQueue(); }, 'q');
    state.queue.push(q);
  }
  pump();
  if (view) route(); else location.hash = '#/inspect';
}
function pump() {
  while (state.running < 2) {
    const q = state.queue.find((x) => x.status === 'waiting');
    if (!q) return;
    state.running++; run(q).finally(() => { state.running--; pump(); });
  }
}
async function run(q) {
  q.status = 'running'; q.error = null;
  const body = new FormData();
  body.append('files', q.file, q.name);
  try {
    const r = await api('inspect', { method: 'POST', body });
    if (!r?.results?.[0]) throw new ApiError(r?.errors?.[0]?.detail || 'This photo couldn’t be read.', 422);
    q.result = r.results[0]; q.status = 'done'; state.selected ??= q;
  } catch (e) { q.status = 'error'; q.error = e.message; }
  drawQueue();
}
function drawQueue() {
  if (!view?.film) return;
  const n = state.queue.length, over = state.queue.filter((q) => q.status === 'done' || q.status === 'error').length;
  if (over === n) state.selected ??= state.queue[0];
  for (const q of state.queue) {
    q.node.className = `q${q.result ? '' : ' wait'}`; q.node.setAttribute('aria-current', String(q === state.selected));
    q.node.replaceChildren(h('span', { class: 'pic' }, h('img', { src: q.url, alt: '' })), q.result ? h('span', null, cname(q.result.effective_label)) : h('span', { class: q.error ? 'err' : null }, { waiting: 'Waiting', running: 'Checking', error: 'Not checked' }[q.status]), h('span', { class: 'vh' }, `, ${q.name}`));
    if (q.node.parentNode !== view.film) view.film.append(q.node);
  }
  view.count.textContent = over < n ? `Checking ${over + 1} of ${n}` : `${plural(n, 'photo')}`;
  view.clear.hidden = over < n;
  const s = state.selected, key = s && `${state.queue.indexOf(s)}${s.status}`;
  if (view.key === key && key) return;
  view.key = key;
  if (!s) view.detail.replaceChildren(loading(420));
  else if (s.result) view.detail.replaceChildren(resultCard(s.result, { level: 'h2', onchange: (r) => { s.result = r; drawQueue(); }, ondelete: () => route() }));
  else view.detail.replaceChildren(h('div', { class: 'none' }, h('h2', null, s.status === 'error' ? 'This photo wasn’t checked' : 'Checking'), LOCAL && s.status !== 'error' && h('p', { class: 'muted', style: { marginTop: '6px' } }, 'The first photo takes longer, because the model has to download.'), s.error && h('p', { class: 'muted', style: { margin: '6px 0 18px' } }, s.error), s.error && button('Try again', () => { s.status = 'waiting'; s.error = null; pump(); drawQueue(); })));
}
function picker(text) {
  const input = h('input', { type: 'file', class: 'vh', accept: 'image/*', multiple: true, onchange: () => { const files = [...input.files]; input.value = ''; addFiles(files); } });
  return h('label', { class: 'btn primary file-btn' }, input, text);
}
async function inspectView(fresh) {
  if (!state.health) await checkHealth();
  if (!fresh()) return;
  view = {};
  if (!state.queue.length) {
    main.replaceChildren(h('h1', { tabindex: '-1' }, 'Fault in your solar panel?', h('br'), 'Check here.'), h('p', { class: 'lead' }, 'One photo is all it takes. See what’s wrong in seconds, from a layer of dust to electrical damage.'),
      state.health.model_loaded ? '' : h('div', { class: 'notice', style: { marginTop: '28px' } }, h('h2', { style: { fontSize: '1.0625rem' } }, 'One step left: train the app'), h('p', { class: 'muted' }, `${NO_MODEL} ${TRAIN} You only do this once.`)),
      h('div', { class: 'drop' }, h('h2', null, 'Drop photos here'), h('p', { class: 'muted' }, `One panel per photo, up to ${MAX_FILES} at a time. ${LOCAL ? 'Photos stay on your device.' : 'You can paste too.'}`), picker('Upload photos')));
    return;
  }
  Object.assign(view, { film: h('div', { class: 'film', role: 'group', 'aria-label': 'Photos' }), count: h('h1', { tabindex: '-1', role: 'status', style: { fontSize: '1.375rem', letterSpacing: '-.014em' } }), detail: h('div'),
    clear: button('Start over', () => { state.queue.forEach((q) => URL.revokeObjectURL(q.url)); state.queue = []; state.selected = null; route(); toast('Results are still in Fleet.'); }) });
  main.replaceChildren(h('div', { class: 'bar-top no-print' }, view.count, h('div', { class: 'row' }, view.clear, picker('Add photos'))), h('div', { class: 'no-print' }, view.film), view.detail);
  drawQueue();
}

/* ---------- Model ---------- */
async function modelView(fresh) {
  waiting(fresh, 56, 220, 320);
  let m;
  try { m = await api('metrics'); } catch (e) {
    if (e.status !== 404) throw e;
    if (fresh()) main.replaceChildren(blank('Not measured yet', 'This page shows how far you can trust the model. It stays empty until a trained model has been tested on photos it has never seen.',
      steps([['Overall accuracy', 'With the range the true figure likely sits in'], ['Each condition', 'How many real cases it finds, and how often it’s right'], ['Mix-ups', 'Which conditions it confuses with each other'], ['Confidence', 'Whether 90% sure really means right 9 times in 10']]),
      h('p', { class: 'muted small', style: { marginTop: '24px' } }, 'Figures are read from ', code('reports/metrics.json'), '.')));
    return;
  }
  if (!fresh()) return;
  m = m || {};
  const f = m.final || {}, has = (...v) => v.some(isNum);
  const sec = (name, intro, ok, build) => h('section', { class: 'sec' }, h('div', null, h('h2', null, name), intro && h('p', { class: 'muted' }, intro)), h('div', null, ok ? build() : h('p', { class: 'muted' }, 'Not in this test run.')));
  main.replaceChildren(h('h1', { tabindex: '-1' }, isNum(f.accuracy) ? `Right ${pct(f.accuracy)} of the time` : 'How the model performs'),
    h('p', { class: 'lead' }, 'Measured on photos it never saw in training.', f.name && ` Model: ${f.name}.`),
    sec('Overall', 'Lines show the 95% confidence interval. Macro-F1 gives every condition equal weight.', has(f.accuracy, f.macro_f1, f.fault_recall, f.fault_precision), () => intervals(f)),
    sec('Each condition', 'Precision: when it names this, how often it’s right. Recall: how many real cases it finds. F1 combines both.', f.per_class && Object.keys(f.per_class).length > 0,
      () => meterTable(['Condition', 'Precision', 'Recall', 'F1', 'Photos'], MODEL_ORDER.filter((c) => f.per_class[c]).map((c) => { const p = f.per_class[c]; return [cname(c), { v: p.precision }, { v: p.recall }, { v: p.f1 }, int(p.support)]; }))),
    sec('Mix-ups', 'Rows are the true condition, columns are the model’s answer. Numbers are photos.', Array.isArray(f.confusion) && f.confusion.length === 6, () => confusion(f.confusion)),
    sec('When it’s unsure', isNum(f.threshold) ? `Below ${pct(f.threshold, 0)} confidence, the photo goes to a person.` : 'Unsure photos go to a person.', has(f.coverage, f.selective_accuracy), () => h('div', { class: 'bars' },
      isNum(f.coverage) && bar('Decides alone', f.coverage, pct(f.coverage)), isNum(f.selective_accuracy) && bar('Right on those', f.selective_accuracy, pct(f.selective_accuracy)), isNum(f.accuracy) && bar('Right on all', f.accuracy, pct(f.accuracy), true))),
    sec('Honest confidence', 'The average gap between how sure it is and how often it’s right (ECE). Smaller is better.', has(f.ece_before, f.ece_after), () => {
      const max = Math.max(f.ece_before || 0, f.ece_after || 0, 1e-6);
      return h('div', { class: 'bars' }, isNum(f.ece_before) && bar('Before calibrating', f.ece_before / max, pct(f.ece_before), true), isNum(f.ece_after) && bar('After calibrating', f.ece_after / max, pct(f.ece_after)));
    }),
    sec('Models compared', 'All tested on the same photos.', m.models?.length > 0, () => meterTable(['Model', 'Type', 'Parameters', 'Accuracy', 'Macro-F1'], [...m.models].sort((a, b) => (b.test_macro_f1 || 0) - (a.test_macro_f1 || 0)).map((x) => [x.name, x.kind || 'Not recorded', isNum(x.params_m) ? `${nf(2).format(x.params_m)}M` : 'Not recorded', { v: x.test_accuracy }, { v: x.test_macro_f1 }]))),
    sec('Poor photos', 'The same test photos, altered to mimic problems in the field.', m.robustness?.length > 0, () => meterTable(['Change', 'Accuracy', 'Macro-F1'], m.robustness.map((x) => [x.condition, { v: x.accuracy }, { v: x.macro_f1 }]))),
    sec('Speed', null, has(m.latency?.p50_ms, m.latency?.p95_ms, m.latency?.model_size_mb), () => { const l = m.latency; return facts([['Typical photo', isNum(l.p50_ms) && `${nf(1).format(l.p50_ms)} ms`], ['95% finish within', isNum(l.p95_ms) && `${nf(1).format(l.p95_ms)} ms`], ['Model file', isNum(l.model_size_mb) && `${nf(1).format(l.model_size_mb)} MB`], ['Measured on', l.device]]); }),
    sec('Photo set', 'Copies are removed so the same photo can’t be in both training and test.', m.dataset != null, () => {
      const d = m.dataset, n = (v) => isNum(v) && int(v);
      return [facts([['Source', d.name], ['Collected', n(d.raw_images)], ['Exact copies', n(d.exact_duplicates)], ['Near copies', n(d.near_duplicates)], ['Conflicting labels', n(d.conflicting_labels)], ['Kept', n(d.clean_images)], ['Train, validate, test', d.splits && [d.splits.train, d.splits.val, d.splits.test].map(int).join(', ')]]),
        d.per_class && h('details', null, h('summary', null, 'Photos per condition'), simpleTable(['Condition', 'Photos'], Object.entries(d.per_class).map(([k, v]) => [cname(k), int(v)])))];
    }));
}
const facts = (rows) => h('dl', { class: 'facts' }, rows.filter(([, v]) => v).map(([k, v]) => fact(k, v)));
function intervals(f) {
  const rows = [['Accuracy', f.accuracy, f.accuracy_ci95], ['Macro-F1', f.macro_f1, f.macro_f1_ci95], ['Faults caught', f.fault_recall], ['Fault alarms right', f.fault_precision]].filter((r) => isNum(r[1]));
  const lo = Math.max(0, Math.floor((Math.min(...rows.map((r) => Math.min(r[1], r[2]?.[0] ?? 1))) - .02) * 10) / 10), x = (v) => `${((v - lo) / (1 - lo)) * 100}%`;
  return h('div', { class: 'ci' }, rows.map(([n, v, ci]) => {
    const ok = Array.isArray(ci) && isNum(ci[0]) && isNum(ci[1]), txt = ok && `${pct(ci[0])} to ${pct(ci[1])}`;
    return h('div', { class: 'ci-row' }, h('span', null, n, ok && h('span', { class: 'muted small num', style: { display: 'block' } }, txt)), h('b', { class: 'num' }, pct(v)),
      h('div', { class: 'ci-ax', tip: `${pct(v)}\n${n}${ok ? `\n95% interval ${txt}` : ''}` }, ok && h('i', { style: { left: x(ci[0]), width: `${((ci[1] - ci[0]) / (1 - lo)) * 100}%` } }), h('b', { style: { left: x(v) } })));
  }), h('div', { class: 'ci-row', 'aria-hidden': 'true' }, h('div', { class: 'ci-scale num' }, h('span', null, pct(lo, 0)), h('span', null, '100%'))));
}
const scroller = (label, kid) => h('div', { class: 'scroll', tabindex: '0', role: 'group', 'aria-label': label }, kid);
const meterTable = (heads, rows) => scroller(heads[0], h('table', null, h('thead', null, h('tr', null, heads.map((x) => h('th', { scope: 'col' }, x)))),
  h('tbody', null, rows.map((r) => h('tr', null, r.map((c, i) => (!i ? h('th', { scope: 'row' }, c) : h('td', null, c && typeof c === 'object' ? (isNum(c.v) ? h('div', { class: 'meter' }, h('span', { class: 'track' }, h('i', { class: 'fill', style: { width: `${c.v * 100}%` } })), h('span', null, pct(c.v))) : 'Not recorded') : c))))))));
function confusion(m) {
  const shade = (v) => (v < .5 ? v * 1.1 : .8 + (v - .5) * .4);
  return scroller('Confusion matrix', h('table', { class: 'cm' }, h('thead', null, h('tr', null, h('td', { style: { width: 'auto' } }), MODEL_ORDER.map((c) => h('th', { scope: 'col' }, cname(c))))),
    h('tbody', null, m.map((row, i) => { const sum = row.reduce((a, b) => a + b, 0) || 1; return h('tr', null, h('th', { scope: 'row' }, cname(MODEL_ORDER[i])), row.map((n, j) => { const v = n / sum; return h('td', { tip: `${plural(n, 'photo')}, ${pct(v)} of the row\nTrue: ${cname(MODEL_ORDER[i])}\nModel: ${cname(MODEL_ORDER[j])}`, style: { background: `color-mix(in srgb, var(--heat) ${shade(v) * 100}%, var(--sunk))`, color: v >= .5 ? '#fff' : n ? 'var(--ink)' : 'var(--ink-2)' } }, int(n)); })); }))));
}

/* ---------- Settings ---------- */
const FIELDS = [
  { key: 'panel_watts', name: 'Panel rating', unit: 'watts', hint: 'On the label on the back of the panel.', max: 2000, step: '1' },
  { key: 'sun_hours', name: 'Full-sun hours a day', unit: 'hours', hint: 'Yearly average where the panels are.', max: 24, step: '0.1' },
  { key: 'tariff_inr', name: 'Electricity price', unit: '₹ per kWh', hint: 'What you pay for each unit.', max: 1000, step: '0.01' },
];
async function settingsView(fresh) {
  waiting(fresh, 56, 320);
  const s = await api('settings');
  if (!fresh()) return;
  const inputs = {}, errs = {}, sum = h('p', { class: 'lead', role: 'status' }), save = h('button', { class: 'btn primary', type: 'submit' }, 'Save');
  const problem = (f) => { const v = inputs[f.key].valueAsNumber; return !(v > 0) ? 'Enter a number above 0.' : v > f.max ? `Enter ${nf().format(f.max)} or less.` : ''; };
  const preview = () => {
    if (FIELDS.some(problem)) { sum.textContent = 'Fill in all three to estimate losses.'; return; }
    const kwh = (inputs.panel_watts.valueAsNumber * inputs.sun_hours.valueAsNumber * 30) / 1000;
    sum.textContent = `At these values, one healthy panel makes ${small(kwh)} kWh a month, worth ₹${small(kwh * inputs.tariff_inr.valueAsNumber)}.`;
  };
  const form = h('form', { novalidate: true, onsubmit: async (e) => {
    e.preventDefault();
    let first;
    for (const f of FIELDS) { const p = problem(f); errs[f.key].textContent = p; inputs[f.key].setAttribute('aria-invalid', String(Boolean(p))); if (p) first ??= inputs[f.key]; }
    if (first) return first.focus();
    save.disabled = true;
    try { await send('settings', 'PUT', Object.fromEntries(FIELDS.map((f) => [f.key, inputs[f.key].valueAsNumber]))); state.cache.clear(); toast('Saved. All estimates now use these values.'); } catch (x) { toast(`Not saved. ${x.message}`); }
    save.disabled = false;
  } }, FIELDS.map((f) => {
    inputs[f.key] = h('input', { type: 'number', id: f.key, min: '0', max: f.max, step: f.step, inputmode: 'decimal', value: s[f.key] ?? '', 'aria-describedby': `${f.key}-h ${f.key}-e`, oninput: preview });
    errs[f.key] = h('p', { class: 'err small', id: `${f.key}-e` });
    return h('div', { class: 'field' }, h('label', { for: f.key }, f.name), h('div', { class: 'unit' }, inputs[f.key], h('span', { class: 'muted' }, f.unit)), h('p', { class: 'muted small', id: `${f.key}-h` }, f.hint), errs[f.key]);
  }), h('div', { style: { marginTop: '32px' } }, save));
  preview();
  main.replaceChildren(h('h1', { tabindex: '-1' }, 'What a panel is worth'), sum, h('section', { class: 'sec' }, h('div', null, h('h2', null, 'Your panels'), h('p', { class: 'muted' }, 'These turn a fault into an estimated monthly loss.')), form));
}

/* ---------- Routing and start-up ---------- */
const parse = () => location.hash.replace(/^#\/?/, '').split('/');
async function route() {
  const mine = ++token, fresh = () => mine === token;
  fresh.pending = true;
  let [name, id] = parse();
  if (!name) name = 'inspect';
  const views = { fleet: fleetView, inspection: detailView, model: modelView, settings: settingsView }, on = name === 'inspection' ? 'fleet' : Object.hasOwn(views, name) ? name : 'inspect';
  view = null; tip.hidden = true;
  document.querySelectorAll('[data-nav]').forEach((a) => (a.dataset.nav === on ? a.setAttribute('aria-current', 'page') : a.removeAttribute('aria-current')));
  document.title = `${{ fleet: 'Fleet', model: 'Model', settings: 'Settings', inspect: 'Upload' }[on]} · HelioScan`;
  try { id = id && decodeURIComponent(id); } catch { /* keep it as typed */ }
  try { await (views[name] || inspectView)(fresh, id); } catch (e) { if (!(e instanceof ApiError)) console.error(e); if (fresh()) main.replaceChildren(failed(e)); }
  fresh.pending = false;
}
/* Opening a saved inspection grows its thumbnail into the full photo. */
let scrollBack = 0;
addEventListener('hashchange', (e) => {
  const [name, id] = parse(), from = new URL(e.oldURL).hash;
  if (!from.startsWith('#/inspection')) scrollBack = /^#\/fleet/.test(from) || !from ? scrollY : 0;
  const thumb = name === 'inspection' && [...document.querySelectorAll('.card')].find((c) => c.dataset.id === decodeURIComponent(id || ''))?.firstChild;
  const back = name === 'fleet' && from.startsWith('#/inspection');
  const go = async () => { if (thumb) thumb.style.viewTransitionName = ''; await route(); scrollTo(0, back ? scrollBack : 0); };
  if (thumb && document.startViewTransition && !matchMedia('(prefers-reduced-motion: reduce)').matches) { thumb.style.viewTransitionName = 'photo'; document.startViewTransition(go).finished.then(focusTitle, focusTitle); }
  else go().then(focusTitle);
});
$('.skip').addEventListener('click', (e) => { e.preventDefault(); main.focus(); });
async function checkHealth() { state.health = await api('health'); $('#demo').hidden = !state.health.demo; }
async function start() {
  LOCAL?.loadModel().catch(() => {}); // get ahead of the first upload
  main.replaceChildren(loading(56, 420)); try { await checkHealth(); await route(); } catch (e) { main.replaceChildren(failed(e)); } }

const hasFiles = (e) => [...(e.dataTransfer?.types || [])].includes('Files');
document.addEventListener('dragover', (e) => { if (hasFiles(e)) { e.preventDefault(); main.classList.add('over'); } });
document.addEventListener('dragleave', (e) => { if (!e.relatedTarget) main.classList.remove('over'); });
document.addEventListener('drop', (e) => { if (!hasFiles(e)) return; e.preventDefault(); main.classList.remove('over'); addFiles(e.dataTransfer.files); });
document.addEventListener('paste', (e) => { const files = [...(e.clipboardData?.files || [])]; if (files.length) { e.preventDefault(); addFiles(files); } });

start();
