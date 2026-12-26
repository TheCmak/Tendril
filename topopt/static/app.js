import { Viewer, KIND } from './viewer.js';

const $ = s => document.querySelector(s), esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const n = (v, d = 1) => Number(v).toLocaleString('en-CA', { maximumFractionDigits: d, minimumFractionDigits: 0 });
const css = k => getComputedStyle(document.documentElement).getPropertyValue(k).trim();

// ------------------------------------------------------------------ data
const MATERIALS = {
  asa: { name: 'ASA', E: 2450, nu: .37, sxy: 37, sz: 31, rho: 1.05, src: 'Bambu Lab ASA data sheet.' },
  plaplus: { name: 'SUNLU PLA+ 2.0', E: 2750, nu: .35, sxy: 46, sz: 32, rho: 1.21, src: 'SUNLU data sheet. Layer strength is not published, so 70% of XY is assumed.' },
  plahs: { name: 'SUNLU High Speed PLA+', E: 2600, nu: .35, sxy: 38, sz: 27, rho: 1.23, src: 'XY strength from the SUNLU data sheet. Stiffness, density and layer strength are estimates.' },
  petg: { name: 'PETG (generic)', E: 2000, nu: .38, sxy: 42, sz: 29, rho: 1.27, src: 'Typical values, not from a specific data sheet.' },
};
const DEFAULT_CFG = {
  goal: 'weight', mass_limit: .4, sf: 2, balance: .5, mode: 'free', axis: 'z', resolution: 'auto', device: 'auto', threads: 0,
  printer: { material_id: 'asa', material: { ...MATERIALS.asa }, nozzle: .4, layer: .2, walls: 3, infill: 100, build: '+z', supports: true, auto_feature: true, min_feature: 2.5 },
};
const KINDS = { fixtures: ['Fixture', 'Fixtures'], loads: ['Load', 'Loads'], keeps: ['Keep face', 'Keep'] };
const DIRS = { '+x': [1, 0, 0], '-x': [-1, 0, 0], '+y': [0, 1, 0], '-y': [0, -1, 0], '+z': [0, 0, 1], '-z': [0, 0, -1] };
const UNIT = { N: 1, kgf: 9.80665, lbf: 4.44822 };
const PAGES = [['viewer', 'Viewer'], ['setup', 'Setup'], ['optimize', 'Optimize'], ['run', 'Run']];
const merge = (a, b) => { for (const k in b) a[k] = b[k] && typeof b[k] === 'object' && !Array.isArray(b[k]) ? merge({ ...a[k] }, b[k]) : b[k]; return a; };
const blank = () => ({ fixtures: [], loads: [], keeps: [], symmetry: { x: null, y: null, z: null } });

const S = {
  page: 'viewer', part: null, setup: blank(), cfg: merge(structuredClone(DEFAULT_CFG), JSON.parse(localStorage.cfg || '{}')),
  tool: 'fixtures', active: null, view: 'model', pre: null, sys: {}, job: null, cur: null, follow: true, stress: true, ghost: true, mouse: {}, busy: '', symAxis: 'x', match: {},
};
if (!localStorage.autoMesh) { S.cfg.resolution = 'auto'; localStorage.autoMesh = 1; if (localStorage.cfg) localStorage.cfg = JSON.stringify(S.cfg); } // settings saved before Auto existed
const V = new Viewer($('#view'));
V.smOpt = { ...V.smOpt, ...JSON.parse(localStorage.sm || '{}') };
window.__app = { S, V };

const save = () => { localStorage.cfg = JSON.stringify(S.cfg); if (S.part) { localStorage['setup:' + S.part.id] = JSON.stringify(S.setup); localStorage.last = JSON.stringify({ id: S.part.id, name: S.part.name }); } };
let tt; const toast = (t, ms = 5000) => { const e = $('#toast'); e.textContent = t; e.hidden = false; clearTimeout(tt); tt = setTimeout(() => e.hidden = true, ms); };
async function api(url, body, raw) {
  const r = await fetch(url, body === undefined ? {} : body instanceof FormData ? { method: 'POST', body } : { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) });
  if (!r.ok) { let m = r.statusText; try { m = (await r.json()).detail || m; } catch { } throw new Error(typeof m === 'string' ? m : 'Request failed'); }
  return raw ? unpack(await r.arrayBuffer()) : r.json();
}
function unpack(buf) {
  const len = new DataView(buf).getUint32(0, true), meta = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, len))); let o = 4 + len;
  const A = meta.arrays.map(([t, c]) => { const a = new (t === 'f4' ? Float32Array : Uint32Array)(buf, o, c); o += c * 4; return a; });
  return Object.assign(A, { meta });
}

// ------------------------------------------------------------------ part
async function openPart(get, name) {
  S.busy = 'Reading STEP file'; render();
  try {
    const p = await get(); p.name = name; const geo = await api(`/api/part/${p.id}/mesh`, undefined, true);
    S.part = p; S.setup = { ...blank(), ...JSON.parse(localStorage['setup:' + p.id] || '{}') }; S.active = null; S.pre = null; S.match = {}; S.view = 'model'; S.cur = null;
    V.setPart(p, geo); save(); $('#secAxis').value = ''; $('#secPos').hidden = true; V.section('');
    if (p.solids > 1) toast(`This file has ${p.solids} bodies. They will be treated as one part.`);
  } catch (e) { toast(e.message, 8000); }
  S.busy = ''; render();
  if (S.page === 'run' && S.job?.frames.length) showFrame(S.job.frames.at(-1)); // reopening the part must not blank a result that is on screen
}
const upload = f => { if (!f) return; if (!/\.(step|stp)$/i.test(f.name)) return toast('Choose a .step or .stp file.'); if (f.size > 1e8) return toast('That file is over 100 MB. Simplify it and export again.'); const d = new FormData(); d.append('file', f); openPart(() => api('/api/upload', d), f.name); };

const face = id => S.part.faces[id];
const faceName = f => `${f.type} ${f.id + 1}`;
const faceText = f => `${faceName(f)}, ${f.radius ? `Ø${n(f.radius * 2, 2)} mm, ` : ''}${n(f.area)} mm²`;
const faceDir = it => { const f = it.faces.length && face(it.faces[0]); return f ? f.normal || f.axis || [0, 0, 1] : [0, 0, 1]; };
function dirOf(it) {
  if (it.type === 'torque') return faceDir(it).map(v => v * (it.flip ? -1 : 1));
  if (it.type === 'pressure') return faceDir(it).map(v => -v);
  if (it.dir === 'in') return faceDir(it).map(v => -v); if (it.dir === 'out') return faceDir(it);
  return it.dir === 'custom' ? it.vec : DIRS[it.dir];
}
const centre = it => { let a = 0, c = [0, 0, 0]; for (const i of it.faces) { const f = face(i); a += f.area; f.center.forEach((v, k) => c[k] += v * f.area); } return c.map(v => v / a); };
function wire() { // setup as the solver wants it
  const base = it => ({ name: it.name, faces: it.faces, keep: +it.keep });
  return {
    fixtures: S.setup.fixtures.filter(i => i.faces.length).map(i => ({ ...base(i), lock: i.lock })),
    loads: S.setup.loads.filter(i => i.faces.length).map(i => ({ ...base(i), type: i.type, case: +i.case, direction: dirOf(i), origin: i.type === 'torque' ? face(i.faces[0]).origin || centre(i) : null, value: i.type === 'force' ? i.value * UNIT[i.unit] : +i.value })),
    keeps: S.setup.keeps.filter(i => i.faces.length).map(base),
    symmetry: S.setup.symmetry,
  };
}
const wireCfg = () => { const c = structuredClone(S.cfg); if (c.printer.auto_feature) c.printer.min_feature = null; return c; };
const autoFeature = () => { const p = S.cfg.printer; return Math.max(2 * p.walls * 1.05 * p.nozzle, 4 * p.nozzle); };
const missing = () => [!S.part && 'a STEP file', S.part && !wire().fixtures.length && 'a fixture', S.part && !wire().loads.length && 'a load'].filter(Boolean);

function newItem(kind) {
  const c = S.setup[kind].length + 1, it = { id: Date.now() + Math.random(), name: `${KINDS[kind][0]} ${c}`, faces: [], keep: 2 };
  if (kind === 'fixtures') it.lock = [true, true, true];
  if (kind === 'loads') Object.assign(it, { type: 'force', value: 100, unit: 'N', dir: '-z', vec: [0, 0, -1], case: 1, flip: false });
  S.setup[kind].push(it); S.active = it.id; return it;
}
function pickFace(id) {
  if (S.page !== 'setup' || S.view !== 'model') return;
  if (S.tool === 'symmetry') return symFace(face(id));
  const L = S.setup[S.tool]; let it = L.find(i => i.id === S.active) || newItem(S.tool);
  const has = it.faces.includes(id); for (const o of L) o.faces = o.faces.filter(f => f !== id); // one owner per kind
  if (!has) it.faces.push(id); changed();
}
// ---- symmetry: at most one plane per axis, stored as a position in mm (null = off)
const symOn = () => ['x', 'y', 'z'].filter(a => S.setup.symmetry[a] !== null);
const mid = a => { const k = 'xyz'.indexOf(a), [lo, hi] = S.part.bounds; return (lo[k] + hi[k]) / 2; };
function symFace(f) {
  const a = S.symAxis, k = 'xyz'.indexOf(a), [lo, hi] = S.part.bounds;
  const p = f.radius && f.origin && f.axis && Math.abs(f.axis[k]) < .01 ? f.origin[k] : f.center[k];
  if (p <= lo[k] + 1e-3 || p >= hi[k] - 1e-3) return toast(`That face is on the outside of the part. Pick a hole or a face that straddles the ${a.toUpperCase()} plane.`);
  S.setup.symmetry[a] = +p.toFixed(4); changed();
}
function matchCheck() {
  if (!S.part || S.page !== 'setup' || S.tool !== 'symmetry') return;
  for (const a of symOn()) {
    const key = a + S.setup.symmetry[a], pid = S.part.id; if (S.match[key] !== undefined) continue; S.match[key] = null;
    api('/api/symmetry', { part: pid, symmetry: { [a]: S.setup.symmetry[a] } }).then(r => { if (S.part.id === pid) { S.match[key] = r[a]; render(); } }).catch(() => delete S.match[key]);
  }
}
function symSide() {
  return `<h2>Symmetry</h2><p class="muted">The optimized shape will be mirrored across each plane you turn on. Click a hole or face to centre the selected plane on it.</p>
    ${['x', 'y', 'z'].map(a => {
      const v = S.setup.symmetry[a], on = v !== null, k = 'xyz'.indexOf(a), m = S.match[a + v], A = a.toUpperCase();
      return `<div class="item ${on && a === S.symAxis ? 'on' : ''}" style="--k:var(--sym)"><button data-sym="${a}" aria-pressed="${on}"><span class="sw" ${on ? '' : 'style="opacity:.25"'}></span>Mirror across ${A}<small>${on ? `${A} = ${n(v, 2)} mm` : 'off'}</small></button>
        ${on && a === S.symAxis ? `<div class="body">${num('Plane position', 'setup.symmetry.' + a, 'mm', { min: S.part.bounds[0][k], max: S.part.bounds[1][k] })}
          <p class="small ${m != null && m < .98 ? 'bad' : 'muted'}">${m == null ? 'Checking the part…' : m >= .98 ? 'The part itself is symmetric here.' : `Only ${n(m * 100, 0)}% of the part has a mirror image here. The rest is optimized without a match.`}</p>
          <div class="unit"><button data-symmid="${a}">Centre on part</button><button class="quiet" data-symoff="${a}">Turn off</button></div></div>` : ''}</div>`;
    }).join('')}
    <p class="muted small">Only the shape is mirrored. Fixtures and loads stay as you set them, so add a load on both sides if both sides are loaded. Kept material is mirrored too.</p>
    <div class="stack"><button class="primary wide" data-go="optimize" ${missing().length ? 'disabled' : ''}>Continue to Optimize</button>${missing().length ? `<span class="small muted">Still needs ${missing().join(' and ')}.</span>` : ''}</div>`;
}
const symText = () => symOn().map(a => a.toUpperCase()).join(', ');
function changed() { save(); S.pre = null; render(); }

let preT, preSeq = 0;
function premesh() {
  clearTimeout(preT); if (!S.part || S.page !== 'setup' || S.view !== 'mesh' || S.pre) return;
  const my = ++preSeq; S.pre = { busy: true };
  preT = setTimeout(async () => {
    try { const d = await api('/api/premesh', { part: S.part.id, setup: wire(), cfg: wireCfg() }, true); if (my !== preSeq) return; S.pre = d.meta; V.setPremesh(d); }
    catch (e) { if (my !== preSeq) return; S.pre = { error: e.message }; V.clear('mesh'); }
    render();
  }, 120);
}

// ------------------------------------------------------------------ form helpers
const get = p => p.split('.').reduce((o, k) => o[k], S);
const set = (p, v) => { const k = p.split('.'), l = k.pop(); k.reduce((o, q) => o[q], S)[l] = v; };
const num = (label, path, unit = '', o = {}) => `<div class="row"><label for="${path}">${label}</label><div class="unit"><input type="number" id="${path}" data-n="${path}" value="${+(+get(path)).toFixed(4)}" step="${o.step || 'any'}" min="${o.min ?? ''}" max="${o.max ?? ''}">${unit && `<span>${unit}</span>`}</div></div>`;
const sel = (label, path, opts) => `<div class="row"><label for="${path}">${label}</label><select id="${path}" data-s="${path}">${opts.map(([v, t]) => `<option value="${v}" ${String(get(path)) === String(v) ? 'selected' : ''}>${t}</option>`).join('')}</select></div>`;
const seg = (path, opts) => `<div class="seg">${opts.map(([v, t]) => `<button data-set="${path}" data-v="${v}" aria-pressed="${String(get(path)) === String(v)}">${t}</button>`).join('')}</div>`;
const chk = (label, path) => `<label class="check"><input type="checkbox" data-c="${path}" ${get(path) ? 'checked' : ''}>${label}</label>`;
const RESO = [['auto', 'Auto'], ['draft', 'Draft, 40k'], ['standard', 'Standard, 150k'], ['fine', 'Fine, 500k'], ['ultra', 'Ultra, 1.2M']];
const AXES = [['x', 'X'], ['y', 'Y'], ['z', 'Z']];

let planKey = '';
const planText = () => {
  const p = S.plan; if (!p) return ''; if (p.error) return `<p class="bad small">${esc(p.error)}</p>`;
  const slow = p.device !== 'gpu' && p.voxels > 250e3;
  return `<p class="muted small">About ${n(Math.round(p.voxels / 1000), 0)}k voxels of ${n(p.h, 2)} mm, ${n(p.feature / p.h, 1)} across your ${n(p.feature, 2)} mm minimum thickness.</p>
    ${p.coarse ? `<p class="bad small">Too coarse for that thickness: members will be about ${n(p.thinnest, 1)} mm or thicker. ${p.auto ? 'This part is too large for a finer Auto mesh.' : 'Auto picks a mesh that matches it.'}</p>` : ''}
    ${slow ? '<p class="bad small">This is a large mesh for a CPU, so expect a long run. Draft is quicker for a first look.</p>' : ''}`;
};
async function plan() { // voxel size the server would use for these settings
  if (!S.part || S.page !== 'optimize') return;
  const c = wireCfg(), body = { part: S.part.id, cfg: c }, key = JSON.stringify([S.part.id, c.resolution, c.device, c.printer]); if (key === planKey) return; planKey = key;
  let r; try { r = await api('/api/meshplan', body); } catch (e) { r = { error: e.message }; }
  if (key === planKey) { S.plan = r; if ($('#plan')) $('#plan').innerHTML = planText(); }
}

// ------------------------------------------------------------------ sidebars
const side = {
  viewer() {
    if (!S.part) return `<h2>No part open</h2><p class="muted">Open a STEP file to begin. Your fixtures and loads are remembered per file.</p>`;
    const p = S.part, d = p.bounds[1].map((v, i) => v - p.bounds[0][i]), m = S.cfg.printer.material;
    return `<h2>${esc(p.name)}</h2><dl><dt>Size</dt><dd>${d.map(v => n(v)).join(' × ')} mm</dd><dt>Volume</dt><dd>${n(p.volume / 1000, 2)} cm³</dd>
      <dt>Solid weight, ${m.name}</dt><dd>${n(p.volume * m.rho / 1000)} g</dd><dt>Faces</dt><dd>${p.faces.length}</dd>${p.solids > 1 ? `<dt>Bodies</dt><dd>${p.solids}</dd>` : ''}</dl>
      <div class="stack"><button class="primary wide" data-go="setup">Set fixtures and loads</button><button class="wide" data-act="open">Open another file</button></div>
      <h2>Navigation</h2><dl class="small"><dt>Rotate</dt><dd>Left drag</dd><dt>Pan</dt><dd>Right drag, or Shift + drag</dd><dt>Zoom</dt><dd>Scroll wheel</dd><dt>Fit</dt><dd>F or double-click</dd><dt>SpaceMouse</dt><dd>${S.mouse.connected ? 'Connected' : 'Plug in any time'}</dd></dl>`;
  },
  setup() {
    if (!S.part) return needPart();
    if (S.view === 'mesh') return meshSide();
    if (S.tool === 'symmetry') return symSide();
    const k = S.tool, L = S.setup[k], v = `--k:var(${KIND[k]})`;
    const intro = { fixtures: 'Click the faces that are bolted down or held.', loads: 'Click the faces where force is applied.', keeps: 'Click faces that must survive, such as mating or sealing surfaces. Faces with fixtures and loads are kept already.' }[k];
    return `<h2>${{ fixtures: 'Fixtures', loads: 'Loads', keeps: 'Faces to keep' }[k]}</h2><p class="muted">${intro}</p>
      ${L.map((it, i) => `<div class="item ${it.id === S.active ? 'on' : ''}" style="${v}"><button data-sel="${it.id}"><span class="sw"></span>${esc(it.name)}<small>${summary(k, it)}</small></button>${it.id === S.active ? editor(k, it, `setup.${k}.${i}`) : ''}</div>`).join('') || `<div class="hint">None yet. Click a face in the model to add one.</div>`}
      ${L.length ? `<button class="wide" data-act="add">Add another ${KINDS[k][0].toLowerCase()}</button>` : ''}
      <div class="stack"><button class="primary wide" data-go="optimize" ${missing().length ? 'disabled' : ''}>Continue to Optimize</button>${missing().length ? `<span class="small muted">Still needs ${missing().join(' and ')}.</span>` : ''}</div>`;
  },
  optimize() {
    if (!S.part) return needPart();
    const c = S.cfg, p = c.printer, m = p.material, d = S.part.bounds[1].map((v, i) => v - S.part.bounds[0][i]), ax = 'xyz'.indexOf(p.build[1]), foot = d.filter((_, i) => i !== ax);
    const fits = foot.every(v => v <= 256) && d[ax] <= 256, ex = c.mode === 'extrude';
    const goal = { weight: 'Removes as much material as it can while staying at or above the safety factor.', strength: 'Uses the weight you allow and arranges it for the lowest peak stress.', combined: 'Meets the safety factor, stays under the weight limit, and uses the slider to decide where to land between them.' }[c.goal];
    return `<h2>Goal</h2>${seg('cfg.goal', [['weight', 'Weight'], ['strength', 'Strength'], ['combined', 'Combined']])}<p class="muted small" style="margin-top:8px">${goal}</p>
      ${c.goal !== 'strength' ? num('Safety factor', 'cfg.sf', '', { min: 1, step: .1 }) : ''}
      ${c.goal !== 'weight' ? `<div class="row"><label for="ml">Keep at most</label><span style="text-align:right"><output>${Math.round(c.mass_limit * 100)}%</output> of weight</span></div><input id="ml" type="range" min=".1" max=".9" step=".01" value="${c.mass_limit}" data-r="cfg.mass_limit" data-f="pct">` : ''}
      ${c.goal === 'combined' ? `<input type="range" aria-label="Lighter or stronger" min="0" max="1" step=".05" value="${c.balance}" data-r="cfg.balance"><div class="unit" style="justify-content:space-between"><span>Lighter</span><span>Stronger</span></div>` : ''}
      <h2>Geometry</h2>${seg('cfg.mode', [['free', 'Free form'], ['extrude', 'Extruded']])}
      ${ex ? `<div class="row"><span>Constant along</span>${seg('cfg.axis', AXES)}</div><p class="muted small">One 2D profile cut straight through. Exports as a clean CAD solid. Every fixture, load and kept face is preserved along the full length of this axis.</p>` : `<p class="muted small" style="margin-top:8px">Material can vary in every direction.</p>`}
      ${symOn().length ? `<p class="small">Mirrored across ${symText()}. Change this on the Setup page.</p>` : ''}
      <h2>Printer: Bambu X1 Carbon</h2>
      ${sel('Material', 'cfg.printer.material_id', [...Object.entries(MATERIALS).map(([k, v]) => [k, v.name]), ['custom', 'Custom']])}
      ${num('Stiffness', 'cfg.printer.material.E', 'MPa')}${num('Strength in layer', 'cfg.printer.material.sxy', 'MPa')}${num('Strength between layers', 'cfg.printer.material.sz', 'MPa')}${num('Density', 'cfg.printer.material.rho', 'g/cm³')}
      <p class="muted small">${MATERIALS[p.material_id]?.src || 'Your own values.'}</p>
      ${sel('Nozzle', 'cfg.printer.nozzle', [[.2, '0.2 mm'], [.4, '0.4 mm'], [.6, '0.6 mm'], [.8, '0.8 mm']])}${num('Layer height', 'cfg.printer.layer', 'mm', { step: .04, min: .04 })}<p class="muted small">Layer height is only checked against the nozzle. It does not change the result.</p>${num('Wall loops', 'cfg.printer.walls', '', { step: 1, min: 1 })}${num('Infill', 'cfg.printer.infill', '%', { min: 5, max: 100, step: 5 })}
      ${sel('Up on the build plate', 'cfg.printer.build', Object.keys(DIRS).map(k => [k, k[0].replace('-', '−') + k[1].toUpperCase()]))}
      ${chk('Minimum thickness from nozzle and walls', 'cfg.printer.auto_feature')}
      ${p.auto_feature ? `<div class="row"><span>Minimum thickness</span><span style="text-align:right">${n(autoFeature(), 2)} mm</span></div>` : num('Minimum thickness', 'cfg.printer.min_feature', 'mm', { min: .4, step: .1 })}
      ${p.layer > p.nozzle * .75 ? `<p class="bad small">Layer height is over 75% of the nozzle size. Layers will bond poorly.</p>` : ''}
      ${ex ? `<p class="muted small">${p.build[1] === c.axis ? 'Printing along the extrusion axis, so the new cut-outs need no supports.' : `Set “up” to ${c.axis.toUpperCase()} to print the new cut-outs without supports.`}</p>` : chk('Allow supports', 'cfg.printer.supports') + (p.supports ? '' : `<p class="muted small">Steers new material away from overhangs past 45°, for a somewhat heavier part. A few can remain, mostly around kept faces, so check the slicer preview. Overhangs already in your model stay.</p>` + (S.setup.symmetry[p.build[1]] !== null ? `<p class="bad small">You are mirroring across ${p.build[1].toUpperCase()}, which is also the print direction. Both cannot hold, so the 45° limit will be ignored. Choose another “up” direction to keep it.</p>` : ''))}
      <p class="${fits ? 'muted' : 'bad'} small">${fits ? 'Fits' : 'Does not fit'} the 256 mm build volume (${foot.map(v => n(v)).join(' × ')}, ${n(d[ax])} mm tall).</p>
      <h2>Solver</h2>${sel('Mesh', 'cfg.resolution', RESO)}<div id="plan">${planText()}</div>
      ${sel('Run on', 'cfg.device', [['auto', S.sys.gpu ? 'Auto (GPU)' : 'Auto (CPU)'], ...(S.sys.gpu ? [['gpu', 'GPU']] : []), ['cpu', 'CPU']])}
      ${S.sys.threads ? `<p class="muted small">${S.sys.gpu ? `Found ${esc(S.sys.gpu)}. Auto uses it, or the CPU if its memory is full.` : 'No NVIDIA GPU here, so this runs on the CPU.'}</p>` : ''}
      ${sel('CPU workers', 'cfg.threads', [[0, `All (${S.sys.threads || '?'})`], ...[2, 4, 6, 8, 12, 16, 24].filter(t => t < (S.sys.threads || 99)).map(t => [t, t])])}
      <div class="stack">${runBtn()}</div>`;
  },
  run() {
    const j = S.job; if (!S.part && !j) return needPart();
    if (!j) return `<h2>Ready to run</h2><dl><dt>Goal</dt><dd>${goalText(S.cfg)}</dd><dt>Geometry</dt><dd>${S.cfg.mode === 'free' ? 'Free form' : `Extruded along ${S.cfg.axis.toUpperCase()}`}</dd>${symOn().length ? `<dt>Symmetry</dt><dd>${symText()}</dd>` : ''}<dt>Material</dt><dd>${esc(S.cfg.printer.material.name)}</dd><dt>Mesh</dt><dd>${RESO.find(r => r[0] === S.cfg.resolution)[1]}${S.cfg.resolution === 'auto' ? '' : ' voxels'}</dd></dl><div class="stack">${runBtn()}</div>`;
    const E = t => j.events.filter(e => e.type === t), it = E('iter').at(-1), info = E('info')[0], done = E('done')[0], err = E('error')[0], stage = E('stage').at(-1), live = j.state === 'running';
    let h = '';
    if (live) h += `<h2>Optimizing ${esc(j.name)}</h2><p>${esc(it && !/final|files/i.test(stage?.text) ? `Step ${it.it} of about ${it.of}` : stage?.text || 'Starting')}</p><progress max="1" ${it ? `value="${Math.min(.98, it.it / it.of)}"` : ''}></progress>
      <div class="stack"><button data-act="finish" ${it ? '' : 'disabled'}>Finish now with this shape</button><button data-act="cancel">Cancel</button></div>`;
    if (err) h += `<h2 class="bad">Run failed</h2><p>${esc(err.text)}</p>`;
    if (j.state === 'cancelled') h += `<h2>Cancelled</h2><p class="muted">Finished steps can still be viewed below.</p>`;
    if (done) {
      const cut = 1 - done.mass / done.mass0;
      h += `<p class="result">${n(done.mass)} g</p><p>${n(cut * 100, 0)}% lighter than the solid part (${n(done.mass0)} g)</p>
        <p class="${done.ok ? 'good' : 'bad'}">Safety factor ${n(done.sf, 2)}${done.goal === 'strength' ? '' : done.ok ? `, target ${n(done.target_sf, 2)} met` : `. Target ${n(done.target_sf, 2)} was not reached: use a stronger material, a higher weight limit or a larger starting part.`}</p>
        ${done.sf_range && done.sf_range[1] - done.sf_range[0] > .005 ? `<p class="muted small">Two meshes gave ${n(done.sf_range[0], 2)} and ${n(done.sf_range[1], 2)}. The lower one is used.</p>` : ''}
        <div class="stack"><button class="primary" data-exp="step" ${done.step_kind ? '' : 'disabled'}>Export STEP</button><button data-exp="stl">Export STL, original position</button><button data-exp="stl_bed">Export STL, turned for the build plate</button></div>
        <p class="muted small">${done.step_kind === 'exact' ? 'The STEP keeps your original CAD faces and holes.' : done.step_kind ? 'Free-form shapes export as a faceted STEP solid. Flat faces stay flat; curved ones are small facets.' : 'STEP export failed for this shape.'}</p>
        <dl><dt>Peak stress</dt><dd>${n(done.peak_mpa)} MPa</dd><dt>Highest single point</dt><dd>${n(done.max_mpa)} MPa</dd><dt>Deflection</dt><dd>${n(done.disp, 2)} mm</dd><dt>Size</dt><dd>${done.dims.map(v => n(v)).join(' × ')} mm</dd><dt>Overhang past 45°</dt><dd>${n(done.overhang / 100)} cm²</dd><dt>Time</dt><dd>${time(done.elapsed)}</dd></dl>
        <p class="muted small" style="margin-top:10px">Stress comes from a separate analysis of the exported shape, weakest layer direction included. Peak ignores the top 0.2% of voxels. Test a print before trusting it with anything that matters.</p>`;
    }
    if (!live) h += `<div class="stack">${runBtn(done ? 'Run again' : 'Run')}</div>`;
    h += `<h2>Display</h2>${chk('Color by stress', 'stress')}${chk('Show original outline', 'ghost')}`;
    if (info) h += `<h2>Details</h2><dl class="small"><dt>Solver</dt><dd>${{ gpu: 'GPU', cpu: 'CPU', cpu_busy: 'CPU (video memory is in use)' }[info.device]}</dd><dt>Voxels</dt><dd>${n(info.voxels, 0)} at ${n(info.h, 2)} mm</dd><dt>Minimum thickness</dt><dd>${n(info.feature, 2)} mm</dd>${it ? `<dt>Time per step</dt><dd>${n(it.dt, 2)} s</dd>` : ''}</dl>`;
    const log = j.events.filter(e => e.type === 'warn' || e.type === 'check').reverse();
    if (log.length) h += `<h2>Checks</h2><ul class="log">${log.map(e => `<li>${e.type === 'warn' ? esc(e.text) : `Step ${e.it}: ${n(e.mass)} g, safety factor ${n(e.sf, 2)}`}</li>`).join('')}</ul>`;
    return h;
  },
};
const needPart = () => `<h2>No part open</h2><p class="muted">Open a STEP file first.</p><button class="primary wide" data-act="open">Open STEP file</button>`;
const goalText = c => ({ weight: `Lightest at safety factor ${n(c.sf, 2)}`, strength: `Strongest at ${Math.round(c.mass_limit * 100)}% weight`, combined: `Combined, up to ${Math.round(c.mass_limit * 100)}% weight` }[c.goal]);
const time = s => s < 90 ? `${n(s, 0)} s` : `${Math.floor(s / 60)} min ${Math.round(s % 60)} s`;
const runBtn = (t = 'Run optimization') => { const m = missing(), live = S.job?.state === 'running'; return `<button class="primary wide" data-act="run" ${m.length || live ? 'disabled' : ''}>${live ? 'Running' : t}</button>${m.length ? `<span class="small muted">Still needs ${m.join(' and ')}.</span>` : ''}`; };
function summary(k, it) {
  if (!it.faces.length) return 'no faces'; if (k === 'loads') return it.type === 'force' ? `${n(it.value)} ${it.unit}` : it.type === 'pressure' ? `${n(it.value, 3)} MPa` : `${n(it.value, 2)} N·m`;
  if (k === 'fixtures' && !it.lock.every(Boolean)) return 'locks ' + (['X', 'Y', 'Z'].filter((_, i) => it.lock[i]).join('') || 'nothing');
  return `${it.faces.length} face${it.faces.length > 1 ? 's' : ''}`;
}
function editor(k, it, p) {
  let h = `<div class="body"><div class="faces">${it.faces.map(f => `<button data-unface="${f}" title="Remove this face">${faceName(face(f))} ×</button>`).join('') || '<span class="muted small">Click faces in the model.</span>'}</div>
    <div class="row"><label for="${p}.name">Name</label><input type="text" id="${p}.name" data-t="${p}.name" value="${esc(it.name)}"></div>`;
  if (k === 'fixtures') h += `<div class="row"><span>Locked directions</span><div class="unit">${['X', 'Y', 'Z'].map((a, i) => `<label class="unit"><input type="checkbox" data-c="${p}.lock.${i}" ${it.lock[i] ? 'checked' : ''}>${a}</label>`).join('')}</div></div>`;
  if (k === 'loads') {
    h += seg(p + '.type', [['force', 'Force'], ['pressure', 'Pressure'], ['torque', 'Torque']]);
    if (it.type === 'force') {
      h += `<div class="row"><label for="${p}.value">Total force</label><div class="unit"><input type="number" id="${p}.value" data-n="${p}.value" value="${it.value}" step="any"><select data-s="${p}.unit" aria-label="Unit">${Object.keys(UNIT).map(u => `<option ${u === it.unit ? 'selected' : ''}>${u}</option>`).join('')}</select></div></div>`;
      h += sel('Direction', p + '.dir', [...Object.keys(DIRS).map(d => [d, d[0].replace('-', '−') + d[1].toUpperCase()]), ['in', 'Push into face'], ['out', 'Pull off face'], ['custom', 'Custom vector']]);
      if (it.dir === 'custom') h += `<div class="unit">${[0, 1, 2].map(i => `<input type="number" step="any" aria-label="${'XYZ'[i]}" data-n="${p}.vec.${i}" value="${it.vec[i]}">`).join('')}</div>`;
    }
    if (it.type === 'pressure') h += num('Pressure', p + '.value', 'MPa');
    if (it.type === 'torque') h += num('Torque', p + '.value', 'N·m') + chk('Reverse direction', p + '.flip') + `<p class="muted small">Acts about the hole axis, or the normal of a flat face.</p>`;
    h += sel('Load case', p + '.case', [1, 2, 3, 4].map(i => [i, i]));
    if (new Set(S.setup.loads.map(l => +l.case)).size > 1 || +it.case > 1) h += `<p class="muted small">Loads in the same case act together. Different cases happen at different times, and the part must survive each one.</p>`;
  }
  return h + num('Keep solid depth', p + '.keep', 'mm', { min: 0, step: .5 }) + `<button class="quiet" data-act="del">Delete</button></div>`;
}
function meshSide() {
  const m = S.pre; let h = `<h2>Mesh preview</h2><p class="muted">This is what the solver sees. Colored voxels stay solid. Dots are the points that are held.${symOn().length ? ' Green also marks material kept because its mirror image is.' : ''}</p>${sel('Mesh', 'cfg.resolution', RESO)}`;
  if (!m || m.busy) return h + '<p class="muted">Meshing…</p>'; if (m.error) return h + `<p class="bad">${esc(m.error)}</p>`;
  const vox = m.feature / m.h;
  h += `<dl><dt>Voxels</dt><dd>${n(m.voxels, 0)}</dd><dt>Voxel size</dt><dd>${n(m.h, 2)} mm</dd><dt>Volume vs CAD</dt><dd>${m.volume_error >= 0 ? '+' : '−'}${n(Math.abs(m.volume_error) * 100)}%</dd><dt>Locked as solid</dt><dd>${n(m.locked * 100)}%</dd><dt>Minimum thickness</dt><dd>${n(m.feature, 2)} mm (${n(vox)} voxels)</dd></dl>`;
  if (m.note) h += `<p class="bad" style="margin-top:12px">${esc(m.note)}</p>`;
  if (vox < 1.96) h += `<p class="small muted" style="margin-top:12px">This mesh is too coarse for your minimum thickness, so members will be about ${n(2 * m.h, 1)} mm or thicker. ${S.cfg.resolution === 'auto' ? 'The part is too large for a finer Auto mesh.' : 'Auto picks a mesh that matches it.'}</p>`;
  if (Math.abs(m.volume_error) > .05) h += `<p class="small muted" style="margin-top:12px">The mesh misses some detail in this part. Try a finer one.</p>`;
  if (m.totals.length) h += `<h2>Applied loads</h2><dl>${m.totals.map(t => `<dt>${esc(t.name)}</dt><dd>${Math.hypot(...t.force) > 1e-3 * Math.hypot(...t.moment) ? `${n(Math.hypot(...t.force))} N` : `${n(Math.hypot(...t.moment) / 1000, 2)} N·m`}</dd>`).join('')}</dl>`;
  return h + `<div class="stack"><button class="primary wide" data-go="optimize" ${missing().length ? 'disabled' : ''}>Continue to Optimize</button></div>`;
}

// ------------------------------------------------------------------ render
function render() {
  const live = S.job?.state === 'running', ok = { viewer: !!S.part, setup: S.part && !missing().length, optimize: false, run: S.job?.state === 'done' };
  $('#tabs').innerHTML = PAGES.map(([k, t]) => `<a href="#${k}" ${S.page === k ? 'aria-current="page"' : ''}>${k === 'optimize' ? '' : `<span class="dot ${k === 'run' && live ? 'live' : ok[k] ? 'ok' : ''}"></span>`}${t}</a>`).join('');
  $('#file').textContent = S.part?.name || ''; $('#themeBtn').textContent = document.documentElement.dataset.theme === 'dark' ? 'Light mode' : 'Dark mode';
  $('#smBtn').innerHTML = `SpaceMouse ${S.mouse.connected && V.smOpt.on ? '<span class="good">on</span>' : 'off'}`;
  const a = $('#side'), y = a.scrollTop, f = document.activeElement?.id; a.innerHTML = side[S.page](); a.scrollTop = y; if (f && a.contains(document.getElementById(f))) document.getElementById(f).focus();
  const d = $('#drop'); d.hidden = !!(S.part && !S.busy) || (S.page === 'run' && !!S.job && !S.busy); d.classList.toggle('veil', !!S.part);
  d.innerHTML = S.busy ? `<h1>${S.busy}…</h1>` : `<h1>Drop a STEP file here</h1><button class="primary" data-act="open">Choose file</button><button class="quiet" data-act="sample">or try the sample bracket</button>`;
  $('#cam').hidden = !d.hidden; tools(); scene(); timeline(); premesh(); matchCheck(); plan();
}
function tools() {
  $('#tools').innerHTML = S.page !== 'setup' || !S.part ? '' : `<div class="seg" role="toolbar" aria-label="What to place">${Object.keys(KINDS).map(k => `<button data-tool="${k}" aria-pressed="${S.tool === k && S.view === 'model'}" style="--k:var(${KIND[k]})"><span class="sw"></span>${KINDS[k][1]}</button>`).join('')}<button data-tool="symmetry" aria-pressed="${S.tool === 'symmetry' && S.view === 'model'}" style="--k:var(--sym)"><span class="sw"></span>Symmetry</button></div>${seg('view', [['model', 'Model'], ['mesh', 'Mesh preview']])}`;
}
function scene() {
  if (!S.part && S.page !== 'run') return V.show({});
  const run = S.page === 'run' && S.job, mesh = S.page === 'setup' && S.view === 'mesh', samePart = run && S.part?.id === S.job.part;
  V.show({ part: !run && !mesh, edges: !run && !mesh, mesh, result: run, ghost: run && S.ghost && samePart, glyphs: S.page !== 'viewer' && (!run || samePart) });
  const map = {}, G = [];
  if (S.part && S.page !== 'viewer') {
    for (const k of ['keeps', 'loads', 'fixtures']) for (const it of S.setup[k]) for (const f of it.faces) if (!(map[f] && k !== S.tool)) map[f] = KIND[k];
    for (const it of S.setup.loads) if (it.faces.length) { const dir = dirOf(it); if (Math.hypot(...dir) > 0) G.push({ kind: it.type === 'torque' ? 'torque' : 'arrow', at: centre(it), dir: dir.map(v => v * (it.type !== 'torque' && it.value < 0 ? -1 : 1)), color: KIND.loads, into: it.type === 'pressure' || it.dir === 'in' || it.type === 'force' && it.faces.every(f => face(f).normal) && face(it.faces[0]).normal.reduce((a, v, i) => a + v * dir[i], 0) < 0 }); }
    for (const a of symOn()) G.push({ kind: 'mirror', at: [0, 0, 0], axis: 'xyz'.indexOf(a), pos: S.setup.symmetry[a], color: '--sym', active: S.tool === 'symmetry' && a === S.symAxis });
    if (S.page === 'optimize') G.push({ kind: 'plate', dir: DIRS[S.cfg.printer.build], at: [0, 0, 0], color: '--muted' });
  }
  if (S.part) { V.paint(map, V.hover); if (!run || samePart) V.setGlyphs(run ? [] : G); }
  const L = $('#legend'); L.hidden = !(run && S.stress && S.job.frames.length);
  const sf = run ? +S.job.cfg.sf : 2; if (!L.hidden) L.innerHTML = `Stress vs allowable<div class="bar"></div><div class="ends"><span>0</span><span>${n(S.job.cfg.printer.material.sxy / sf)} MPa</span></div>`;
  if (V.showStress !== S.stress || V.sf !== sf) { V.showStress = S.stress; V.sf = sf; V.colorResult(); }
}

// ------------------------------------------------------------------ run: frames and timeline
const cache = new Map(); let want = null, loading = false, playing = null;
async function showFrame(i) {
  S.cur = i; want = i; drawTimeline(); if (loading) return; loading = true;
  while (want !== null) {
    const k = want; want = null; const id = S.job.id + '/' + k;
    try {
      let f = cache.get(id); if (!f) { f = await api(`/api/job/${S.job.id}/frame/${k}`, undefined, true); cache.set(id, f); if (cache.size > 120) cache.delete(cache.keys().next().value); }
      if (S.job && id.startsWith(S.job.id)) { if (!V.lo) { frameBounds(f[0]); } V.setResult(f, S.job.events.some(e => e.type === 'done' && e.frame === k)); }
    } catch (e) { }
  }
  loading = false;
}
function frameBounds(p) { // run page opened without its part
  const lo = [1e9, 1e9, 1e9], hi = lo.map(v => -v); for (let i = 0; i < p.length; i++) { const k = i % 3; lo[k] = Math.min(lo[k], p[i]); hi[k] = Math.max(hi[k], p[i]); }
  V.center.set(...lo.map((v, i) => (v + hi[i]) / 2)); V.size = Math.hypot(...hi.map((v, i) => v - lo[i])); V.lo = V.center.clone().set(...lo); V.hi = V.center.clone().set(...hi); V.cam.near = V.size / 500; V.cam.far = V.size * 60; V.cam.updateProjectionMatrix(); V.fit([-1, -1.35, .85]);
}
function timeline() {
  const el = $('#timeline'), j = S.job; el.hidden = !(S.page === 'run' && j && j.frames.length); if (el.hidden) return;
  if (!el.innerHTML) {
    el.innerHTML = `<div class="scrub"><button id="play">Play</button><input type="range" id="scrub" min="0" step="1" aria-label="Step"><b id="stepNo"></b><button id="live">Latest</button></div><div class="plots"><figure id="p1"></figure><figure id="p2"></figure></div>`;
    $('#scrub').oninput = e => { stop(); S.follow = false; showFrame(S.job.frames[+e.target.value]); };
    $('#live').onclick = () => { stop(); S.follow = true; showFrame(S.job.frames.at(-1)); };
    $('#play').onclick = () => { if (playing) return stop(); S.follow = false; let k = S.job.frames.indexOf(S.cur); if (k >= S.job.frames.length - 1) k = -1; $('#play').textContent = 'Pause'; playing = setInterval(() => { if (loading) return; if (++k >= S.job.frames.length) return stop(); showFrame(S.job.frames[k]); }, 110); };
    for (const id of ['#p1', '#p2']) $(id).onpointerdown = $(id).onpointermove = e => { if (e.type === 'pointermove' && !e.buttons) return; const s = $(id + ' svg').getBoundingClientRect(), k = Math.round(Math.min(1, Math.max(0, (e.clientX - s.left - 34) / (s.width - 40))) * (S.job.frames.length - 1)); stop(); S.follow = false; showFrame(S.job.frames[k]); };
  }
  drawTimeline();
}
const stop = () => { clearInterval(playing); playing = null; if ($('#play')) $('#play').textContent = 'Play'; };
function drawTimeline() {
  const j = S.job; if (!$('#scrub') || !j) return; const F = j.frames, k = Math.max(0, F.indexOf(S.cur)), done = j.events.find(e => e.type === 'done'), final = done && S.cur === done.frame;
  $('#scrub').max = F.length - 1; $('#scrub').value = k; $('#stepNo').textContent = final ? 'Final shape' : `Step ${S.cur ?? 0} of ${F.at(-1) - (done ? 1 : 0)}`;
  const I = j.events.filter(e => e.type === 'iter'), at = I.find(e => e.it === S.cur) || I.at(-1); if (!I.length) return;
  plot('#p1', 'Material left', I.map(e => e.volume * 100), v => n(v, 0) + '%', final ? done.volume_frac * 100 : at.volume * 100, k, F.length, null, 100);
  plot('#p2', 'Estimated safety factor', I.map(e => e.sf), v => n(v, 1), final ? done.sf : at.sf, k, F.length, j.cfg.goal === 'strength' ? null : +j.cfg.sf);
}
function plot(id, title, Y, fmt, now, k, N, target, top) {
  const w = $(id).clientWidth || 400, h = 92, L = 34, R = w - 6, T = 8, B = h - 8, hi = top || Math.max(...Y, target || 0) * 1.08, X = i => L + (R - L) * i / Math.max(1, N - 1), P = v => B - (B - T) * v / hi;
  $(id).innerHTML = `<figcaption>${title}<b>${fmt(now)}</b></figcaption><svg viewBox="0 0 ${w} ${h}"><line x1="${L}" x2="${R}" y1="${B}" y2="${B}" stroke="var(--line)"/><line x1="${L}" x2="${R}" y1="${P(hi / 2)}" y2="${P(hi / 2)}" stroke="var(--line)"/>
    <text x="${L - 6}" y="${B + 3}" text-anchor="end">0</text><text x="${L - 6}" y="${P(hi / 2) + 4}" text-anchor="end">${fmt(hi / 2)}</text>${target ? `<line x1="${L}" x2="${R}" y1="${P(target)}" y2="${P(target)}" stroke="var(--good)" stroke-dasharray="4 3"/><text x="${R}" y="${P(target) - 4}" text-anchor="end">target</text>` : ''}
    <polyline fill="none" stroke="var(--ink)" stroke-width="1.6" points="${Y.map((v, i) => `${X(i).toFixed(1)},${P(v).toFixed(1)}`).join(' ')}"/><line x1="${X(k)}" x2="${X(k)}" y1="${T}" y2="${B}" stroke="var(--load)" stroke-width="1.5"/></svg>`;
}
let rq = false; const soon = () => { if (rq) return; rq = true; setTimeout(() => { rq = false; if (S.page === 'run') render(); else render(); }, 200); };
function onEvent(e) {
  if (e.type === 'sm') { V.space(e); if (!V.smOpt.on) return; if (e.b & 1 && !(S.btn & 1)) V.fit(); if (e.b & 2 && !(S.btn & 2)) V.fit([-1, -1.35, .85]); S.btn = e.b; return; }
  if (e.type === 'sm_status') { S.mouse = e; if (!$('#smPop').hidden) smPop(); render(); return; }
  if (!S.job || e.job !== S.job.id) return;
  if (e.type === 'frame') { if (!S.job.frames.includes(e.i)) S.job.frames.push(e.i); if (S.follow && S.page === 'run') showFrame(e.i); return; }
  S.job.events.push(e); if (['done', 'error', 'cancelled'].includes(e.type)) { S.job.state = e.type; if (S.page !== 'run') toast(e.type === 'done' ? 'Optimization finished. See the Run page.' : e.text || 'Run cancelled.'); }
  if (e.type === 'done' && S.follow) showFrame(e.frame); soon();
}
async function run() {
  try { S.job = await api('/api/run', { part: S.part.id, name: S.part.name, setup: wire(), cfg: wireCfg() }); S.cur = null; S.follow = true; cache.clear(); V.setResult(null); stop(); location.hash = 'run'; render(); }
  catch (e) { toast(e.message, 8000); }
}
async function resync() { const j = await api('/api/job'); if (j.id) { S.job = j; if (S.follow && j.frames.length && S.page === 'run') showFrame(j.frames.at(-1)); render(); } }

// ------------------------------------------------------------------ events
function smPop() {
  const m = S.mouse, o = V.smOpt; $('#smPop').innerHTML = `<h2>SpaceMouse</h2><p class="${m.error ? 'bad' : 'muted'}">${m.connected ? `Connected: ${esc(m.name)}` : m.error ? esc(m.error) : 'Not found. Plug it in and it connects by itself.'}</p>
    <label class="check"><input type="checkbox" data-sm="on" ${o.on ? 'checked' : ''}>Use SpaceMouse</label>
    <div class="row"><label for="sms">Speed</label><input id="sms" type="range" min=".2" max="3" step=".1" value="${o.speed}" data-sm="speed"></div>
    <label class="check"><input type="checkbox" data-sm="level" ${o.level ? 'checked' : ''}>Keep the model upright</label><label class="check"><input type="checkbox" data-sm="flip" ${o.flip ? 'checked' : ''}>Move the camera instead of the part</label>
    <p class="small muted">Left button fits the view. Right button resets to the angled view. If the page also scrolls or zooms by itself, turn off this browser in the 3Dconnexion driver settings.</p>`;
}
document.addEventListener('click', e => {
  const b = e.target.closest('button'); if (!e.target.closest('#smPop,#smBtn')) $('#smPop').hidden = true; if (!b) return; const d = b.dataset;
  if (b.id === 'themeBtn') { const t = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark'; document.documentElement.dataset.theme = localStorage.theme = t; V.theme(); render(); }
  else if (b.id === 'smBtn') { const p = $('#smPop'), r = b.getBoundingClientRect(); p.hidden = !p.hidden; p.style.top = r.bottom + 8 + 'px'; p.style.right = Math.max(12, innerWidth - r.right) + 'px'; smPop(); }
  else if (d.go) location.hash = d.go;
  else if (d.view) ({ fit: () => V.fit(), iso: () => V.fit([-1, -1.35, .85]), front: () => V.fit([0, -1, 0]), top: () => V.fit([0, 0, 1], [0, 1, 0]), right: () => V.fit([1, 0, 0]) })[d.view]();
  else if (d.tool) { S.tool = d.tool; S.view = 'model'; S.active = S.setup[d.tool].at?.(-1)?.id ?? null; render(); }
  else if (d.sym) { S.symAxis = d.sym; if (S.setup.symmetry[d.sym] === null) { S.setup.symmetry[d.sym] = +mid(d.sym).toFixed(4); changed(); } else render(); }
  else if (d.symmid) { S.setup.symmetry[d.symmid] = +mid(d.symmid).toFixed(4); changed(); }
  else if (d.symoff) { S.setup.symmetry[d.symoff] = null; changed(); }
  else if (d.set) { set(d.set, d.v); if (d.set !== 'view') { S.pre = null; save(); } if (d.set.endsWith('.type')) { const it = get(d.set.replace('.type', '')); it.value = { force: 100, pressure: .1, torque: 1 }[d.v]; } render(); }
  else if (d.sel) { S.active = String(S.active) === d.sel ? null : +d.sel; render(); }
  else if (d.unface) { const it = S.setup[S.tool].find(i => i.id === S.active); it.faces = it.faces.filter(f => f !== +d.unface); changed(); }
  else if (d.exp) { const a = document.createElement('a'); a.href = `/api/job/${S.job.id}/export/${d.exp}`; a.download = ''; a.click(); }
  else if (d.act) ({ open: () => $('#pick').click(), sample: () => openPart(() => api('/api/sample', {}), 'wall_bracket.step'), add: () => { newItem(S.tool); changed(); }, del: () => { S.setup[S.tool] = S.setup[S.tool].filter(i => i.id !== S.active); S.active = null; changed(); }, run, finish: () => { api('/api/stop', { finish: true }); toast('Finishing with the current shape.'); }, cancel: () => api('/api/stop', {}) })[d.act]();
});
document.addEventListener('change', e => {
  const t = e.target, d = t.dataset;
  if (t.id === 'pick') { upload(t.files[0]); t.value = ''; return; }
  if (t.id === 'secAxis') { $('#secPos').hidden = !t.value; V.section(t.value, +$('#secPos').value); return; }
  if (d.sm) { V.smOpt[d.sm] = t.type === 'checkbox' ? t.checked : +t.value; localStorage.sm = JSON.stringify(V.smOpt); V.space({ t: [0, 0, 0], r: [0, 0, 0] }); render(); return; }
  const p = d.n || d.s || d.t || d.c || d.r; if (!p) return;
  if (d.n) { let v = parseFloat(t.value); if (!isFinite(v)) return render(); if (t.min !== '') v = Math.max(+t.min, v); if (t.max !== '') v = Math.min(+t.max, v); if (p.endsWith('walls')) v = Math.round(v); set(p, v); }
  else if (d.c) set(p, t.checked); else if (d.t) set(p, t.value.trim() || 'Unnamed'); else if (d.r) set(p, +t.value);
  else set(p, /nozzle|threads|case/.test(p) ? +t.value : t.value);
  if (p === 'cfg.printer.material_id' && MATERIALS[t.value]) S.cfg.printer.material = { ...MATERIALS[t.value] };
  if (/printer\.material\./.test(p) && S.cfg.printer.material_id !== 'custom') { S.cfg.printer.material_id = 'custom'; S.cfg.printer.material.name = 'Custom'; }
  if (p === 'cfg.printer.material_id' && t.value === 'custom') S.cfg.printer.material.name = 'Custom';
  if (p === 'stress' || p === 'ghost') render(); else changed();
});
document.addEventListener('input', e => { const t = e.target; if (t.id === 'secPos') V.section($('#secAxis').value, +t.value); if (t.dataset.f === 'pct') t.previousElementSibling.querySelector('output').textContent = Math.round(t.value * 100) + '%'; });
document.addEventListener('keydown', e => { if (/INPUT|SELECT/.test(e.target.tagName)) return; if (e.key === 'f') V.fit(); if (e.key === 'Escape') { S.active = null; $('#smPop').hidden = true; render(); } if (S.page === 'run' && S.job?.frames.length && /Arrow(Left|Right)/.test(e.key)) { stop(); S.follow = false; const F = S.job.frames, k = F.indexOf(S.cur) + (e.key === 'ArrowRight' ? 1 : -1); if (F[k] !== undefined) showFrame(F[k]); } });
for (const t of ['dragover', 'dragleave', 'drop']) document.addEventListener(t, e => { e.preventDefault(); $('#drop').classList.toggle('over', t === 'dragover'); if (t === 'drop') upload(e.dataTransfer.files[0]); });
V.onPick = pickFace;
V.onHover = f => { const t = $('#tip'), on = f !== null && S.part && S.page !== 'run'; t.hidden = !on; if (on) t.textContent = faceText(face(f)); const h = S.page === 'setup' ? f : null; if (h !== V.hover) V.paint(V.painted || {}, h); };
new ResizeObserver(() => drawTimeline()).observe($('#stage'));
const route = () => { S.page = PAGES.some(p => p[0] === location.hash.slice(1)) ? location.hash.slice(1) : 'viewer'; if (S.page !== 'run') stop(); $('#side').scrollTop = 0; render(); if (S.page === 'run' && S.job?.frames.length && (S.follow || S.cur === null)) showFrame(S.job.frames.at(-1)); };
addEventListener('hashchange', route);

function connect() {
  const w = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws`); w.onmessage = m => onEvent(JSON.parse(m.data)); w.onopen = () => resync().catch(() => { });
  w.onclose = () => { V.space({ t: [0, 0, 0], r: [0, 0, 0] }); setTimeout(connect, 1500); };
}
route(); connect(); api('/api/system').then(s => { S.sys = s; render(); }).catch(() => { });
try { const l = JSON.parse(localStorage.last || 'null'); if (l) fetch('/api/part/' + l.id).then(r => { if (r.ok) openPart(() => r.json(), l.name); }); } catch { }
