// 3D viewport: camera, picking, SpaceMouse, and all scene layers.
import * as THREE from './vendor/three.module.js';

const V3 = THREE.Vector3;
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
export const KIND = { fixtures: '--fix', loads: '--load', keeps: '--keep' };

// blue -> yellow -> red, utilisation relative to the allowable stress
const RAMP = [[0, .19, .37, .71], [.35, .38, .69, .80], [.6, .95, .87, .52], [.85, .93, .49, .24], [1, .76, .10, .16]];
export function ramp(t) {
  t = Math.min(1, Math.max(0, t));
  for (let i = 1; i < RAMP.length; i++) if (t <= RAMP[i][0]) {
    const a = RAMP[i - 1], b = RAMP[i], f = (t - a[0]) / (b[0] - a[0]);
    return [1, 2, 3].map(k => a[k] + (b[k] - a[k]) * f);
  }
  return RAMP.at(-1).slice(1);
}

export class Viewer {
  constructor(el) {
    this.el = el;
    this.r = new THREE.WebGLRenderer({ antialias: true, stencil: false });
    this.r.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.r.localClippingEnabled = true;
    this.r.autoClear = false;
    el.prepend(this.r.domElement);
    this.scene = new THREE.Scene();
    this.cam = new THREE.PerspectiveCamera(32, 1, .1, 1e4);
    this.cam.up.set(0, 0, 1);
    this.head = new THREE.Group();                     // lights follow the camera
    const key = new THREE.DirectionalLight(0xffffff, 2.1); key.position.set(-.5, .9, 1);
    const fill = new THREE.DirectionalLight(0xffffff, .7); fill.position.set(1, -.3, .6);
    this.head.add(key, key.target, fill, fill.target);
    this.scene.add(this.head, new THREE.HemisphereLight(0xffffff, 0x9aa4ad, 1.25));
    this.target = new V3(); this.size = 100; this.center = new V3();
    this.plane = new THREE.Plane(new V3(-1, 0, 0), 0); this.clip = [];
    this.L = {};                                       // named layers
    for (const k of ['part', 'edges', 'mesh', 'result', 'ghost', 'glyphs']) this.scene.add(this.L[k] = new THREE.Group());
    this.sm = { t: [0, 0, 0], r: [0, 0, 0], on: false };
    this.smOpt = { on: true, speed: 1, level: false, flip: false };
    this.ray = new THREE.Raycaster();
    this.triad();
    this.mouse();
    new ResizeObserver(() => this.resize()).observe(el);
    this.resize(); this.theme();
    this.dirty = true; this.last = performance.now();
    const loop = now => {
      const dt = Math.min(.05, (now - this.last) / 1000); this.last = now;
      if (this.sm.on) this.fly(dt);
      if (this.dirty) { this.dirty = false; this.draw(); }
      requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
  }
  resize() {
    const w = this.el.clientWidth, h = this.el.clientHeight; if (!w || !h) return;
    this.r.setSize(w, h); this.cam.aspect = w / h; this.cam.updateProjectionMatrix(); this.dirty = true;
  }
  theme() {
    this.scene.background = null;
    this.r.setClearColor(css('--view'), 1);
    this.base = new THREE.Color(css('--part'));
    if (this.partMesh) this.paint(this.painted || {}, this.hover);
    for (const l of [this.edgeObj, this.meshLines]) l?.material.color.set(css('--edge'));
    this.L.ghost.traverse(o => o.material?.color.set(css('--edge')));
    if (this.resPlain) this.colorResult();
    this.dirty = true;
  }

  // ---------------------------------------------------------------- camera
  fit(dir, up) {
    const d = dir ? new V3(...dir).normalize() : this.cam.position.clone().sub(this.target).normalize();
    if (up) this.cam.up.set(...up); else if (dir) this.cam.up.set(0, 0, 1);
    this.target.copy(this.center);
    const f = Math.tan(this.cam.fov * Math.PI / 360) * Math.min(1, this.cam.aspect);
    this.cam.position.copy(this.target).addScaledVector(d, this.size / 2 / f * 1.08);
    this.look();
  }
  look() { this.cam.lookAt(this.target); this.dirty = true; }
  get dist() { return this.cam.position.distanceTo(this.target); }
  axes() { const e = new THREE.Matrix4().extractRotation(this.cam.matrix).elements; return [new V3(e[0], e[1], e[2]), new V3(e[4], e[5], e[6]), new V3(e[8], e[9], e[10])]; }
  spin(axis, a) {
    const q = new THREE.Quaternion().setFromAxisAngle(axis, a), o = this.cam.position.clone().sub(this.target).applyQuaternion(q);
    this.cam.up.applyQuaternion(q).normalize(); this.cam.position.copy(this.target).add(o); this.look();
  }
  orbit(dx, dy) {
    // turntable: horizontal drag about the model's Z, vertical about the screen's X
    const [x, y] = this.axes(); const s = y.z >= 0 ? 1 : -1;
    this.spin(new V3(0, 0, 1), -dx * .008 * s); this.spin(this.axes()[0], -dy * .008);
  }
  pan(dx, dy) {
    const [x, y] = this.axes(), k = 2 * this.dist * Math.tan(this.cam.fov * Math.PI / 360) / this.el.clientHeight;
    const m = x.multiplyScalar(-dx * k).add(y.multiplyScalar(dy * k)); this.target.add(m); this.cam.position.add(m); this.look();
  }
  zoom(f, px, py) {
    const nd = Math.min(this.size * 40, Math.max(this.size * .01, this.dist * f)); f = nd / this.dist;
    if (px !== undefined) {                            // keep the point under the cursor still
      const [x, y] = this.axes(), k = 2 * this.dist * Math.tan(this.cam.fov * Math.PI / 360) / this.el.clientHeight * (1 - f);
      const m = x.multiplyScalar((px - this.el.clientWidth / 2) * k).add(y.multiplyScalar(-(py - this.el.clientHeight / 2) * k));
      this.target.add(m); this.cam.position.add(m);
    }
    this.cam.position.sub(this.target).multiplyScalar(f).add(this.target); this.look();
  }
  space(e) { if (!this.smOpt.on) e = { t: [0, 0, 0], r: [0, 0, 0] }; this.sm.t = e.t; this.sm.r = e.r; this.sm.on = [...e.t, ...e.r].some(v => Math.abs(v) > .02); }
  fly(dt) {
    // The cap moves the object: X right, Y up, Z toward the viewer.
    const o = this.smOpt, s = o.speed * (o.flip ? -1 : 1), c = v => Math.sign(v) * Math.pow(Math.max(0, Math.abs(v) - .02), 1.4);
    const t = this.sm.t.map(c), r = this.sm.r.map(c), [x, y, z] = this.axes();
    const k = this.dist * Math.tan(this.cam.fov * Math.PI / 360) * 2 * dt * s;
    const m = x.clone().multiplyScalar(-t[0] * k).add(y.clone().multiplyScalar(-t[1] * k));
    this.target.add(m); this.cam.position.add(m);
    const w = 2.6 * dt * s;
    if (o.level) this.orbit(r[1] * w / .008, r[0] * w / .008);
    else { const a = x.multiplyScalar(-r[0]).add(y.multiplyScalar(-r[1])).add(z.multiplyScalar(-r[2])), l = a.length(); if (l > 1e-5) this.spin(a.divideScalar(l), l * w); }
    this.zoom(Math.exp(-t[2] * 1.8 * dt * s));
  }
  mouse() {
    const c = this.r.domElement; let b = -1, x = 0, y = 0, moved = 0;
    c.addEventListener('contextmenu', e => e.preventDefault());
    c.addEventListener('pointerdown', e => { b = e.button; x = e.clientX; y = e.clientY; moved = 0; c.setPointerCapture(e.pointerId); if (b === 1) e.preventDefault(); });
    c.addEventListener('pointermove', e => {
      if (b < 0) { const h = this.onHover && this.pick(e); if (this.onHover) this.onHover(h ?? null); return; }
      const dx = e.clientX - x, dy = e.clientY - y; moved += Math.abs(dx) + Math.abs(dy); x = e.clientX; y = e.clientY;
      if (moved < 4) return;
      if (b === 2 || e.shiftKey || (b === 1 && e.ctrlKey)) this.pan(dx, dy); else this.orbit(dx, dy);
    });
    const up = e => { if (b === 0 && moved < 4 && this.onPick) { const f = this.pick(e); if (f !== null) this.onPick(f); } b = -1; };
    c.addEventListener('pointerup', up); c.addEventListener('pointercancel', () => b = -1);
    c.addEventListener('pointerleave', () => { if (b < 0) this.onHover?.(null); });
    c.addEventListener('wheel', e => { e.preventDefault(); const q = c.getBoundingClientRect(); this.zoom(Math.exp(Math.max(-60, Math.min(60, e.deltaY)) * .0022), e.clientX - q.left, e.clientY - q.top); }, { passive: false });
    c.addEventListener('dblclick', () => this.fit());
  }
  pick(e) {
    if (!this.partMesh || !this.L.part.visible) return null;
    const q = this.r.domElement.getBoundingClientRect();
    this.ray.setFromCamera(new THREE.Vector2((e.clientX - q.left) / q.width * 2 - 1, 1 - (e.clientY - q.top) / q.height * 2), this.cam);
    const h = this.ray.intersectObject(this.partMesh).find(h => !this.clip.length || this.plane.distanceToPoint(h.point) >= 0);
    return h ? this.triFace[h.faceIndex] : null;
  }

  // ---------------------------------------------------------------- layers
  mat(o = {}) { return new THREE.MeshStandardMaterial({ roughness: .62, metalness: .05, side: THREE.DoubleSide, clippingPlanes: this.clip, ...o }); }
  clear(k) { for (const c of [...this.L[k].children]) { this.L[k].remove(c); c.traverse(o => { o.geometry?.dispose(); o.material?.dispose?.(); }); } this.dirty = true; }
  setPart(info, [pos, idx, tri, edges]) {
    ['part', 'edges', 'mesh', 'result', 'ghost', 'glyphs'].forEach(k => this.clear(k)); this.resPlain = null; this.meshLines = null;
    const [lo, hi] = info.bounds.map(b => new V3(...b)); this.center.addVectors(lo, hi).multiplyScalar(.5); this.size = lo.distanceTo(hi); this.lo = lo; this.hi = hi;
    this.cam.near = this.size / 500; this.cam.far = this.size * 60; this.cam.updateProjectionMatrix();
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(pos, 3)); g.setIndex(new THREE.BufferAttribute(idx, 1)); g.computeVertexNormals();
    g.setAttribute('color', new THREE.BufferAttribute(new Float32Array(pos.length), 3));
    this.triFace = tri; this.vface = new Uint32Array(pos.length / 3); for (let i = 0; i < idx.length; i++) this.vface[idx[i]] = tri[(i / 3) | 0];
    this.partMesh = new THREE.Mesh(g, this.mat({ vertexColors: true, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 })); this.L.part.add(this.partMesh);
    const eg = new THREE.BufferGeometry(); eg.setAttribute('position', new THREE.BufferAttribute(edges, 3));
    this.edgeObj = new THREE.LineSegments(eg, new THREE.LineBasicMaterial({ color: css('--edge'), clippingPlanes: this.clip })); this.L.edges.add(this.edgeObj);
    this.L.ghost.add(new THREE.LineSegments(eg.clone(), new THREE.LineBasicMaterial({ color: css('--edge'), transparent: true, opacity: .3 })));
    this.paint({}); this.fit([-1, -1.35, .85]);
  }
  paint(map, hover = null) {
    this.painted = map; this.hover = hover; if (!this.partMesh) return;
    const a = this.partMesh.geometry.attributes.color, cache = {}, hi = new THREE.Color(css('--hover'));
    for (let i = 0; i < this.vface.length; i++) {
      const f = this.vface[i]; let c = cache[f];
      if (!c) { c = (map[f] ? new THREE.Color(css(map[f])) : this.base.clone()); if (f === hover) c.lerp(hi, map[f] ? .35 : .6); cache[f] = c; }
      a.setXYZ(i, c.r, c.g, c.b);
    }
    a.needsUpdate = true; this.dirty = true;
  }
  setPremesh([pos, cls, nodes]) {
    this.clear('mesh'); const q = cls.length, col = new Float32Array(pos.length), idx = new Uint32Array(q * 6), ln = new Uint32Array(q * 8);
    const C = ['--part', '--fix', '--load', '--keep'].map(k => new THREE.Color(css(k)));
    for (let i = 0; i < q; i++) {
      const c = C[cls[i]], v = i * 4; for (let k = 0; k < 4; k++) { col.set([c.r, c.g, c.b], (v + k) * 3); ln.set([v + k, v + (k + 1) % 4], i * 8 + k * 2); }
      idx.set([v, v + 1, v + 2, v, v + 2, v + 3], i * 6);
    }
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(pos, 3)); g.setAttribute('color', new THREE.BufferAttribute(col, 3)); g.setIndex(new THREE.BufferAttribute(idx, 1)); g.computeVertexNormals();
    this.L.mesh.add(new THREE.Mesh(g, this.mat({ vertexColors: true, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 })));
    const lg = new THREE.BufferGeometry(); lg.setAttribute('position', g.attributes.position); lg.setIndex(new THREE.BufferAttribute(ln, 1));
    this.meshLines = new THREE.LineSegments(lg, new THREE.LineBasicMaterial({ color: css('--edge'), transparent: true, opacity: .35, clippingPlanes: this.clip })); this.L.mesh.add(this.meshLines);
    if (nodes.length) {
      const ng = new THREE.BufferGeometry(); ng.setAttribute('position', new THREE.BufferAttribute(nodes, 3));
      this.L.mesh.add(new THREE.Points(ng, new THREE.PointsMaterial({ color: css('--fix'), size: 4, sizeAttenuation: false, clippingPlanes: this.clip })));
    }
  }
  /** Separate vertices so edges sharper than ~35 degrees stay crisp and flat faces look flat. */
  crease([pos, idx, util]) {
    const m = idx.length, P = new Float32Array(m * 3), N = new Float32Array(m * 3), U = new Float32Array(m), fn = new Float32Array(m), nv = pos.length / 3;
    for (let t = 0; t < m; t += 3) {
      const [a, b, c] = [idx[t] * 3, idx[t + 1] * 3, idx[t + 2] * 3], ux = pos[b] - pos[a], uy = pos[b + 1] - pos[a + 1], uz = pos[b + 2] - pos[a + 2], vx = pos[c] - pos[a], vy = pos[c + 1] - pos[a + 1], vz = pos[c + 2] - pos[a + 2];
      fn[t] = uy * vz - uz * vy; fn[t + 1] = uz * vx - ux * vz; fn[t + 2] = ux * vy - uy * vx; // area weighted
    }
    const start = new Uint32Array(nv + 1), list = new Uint32Array(m); for (const i of idx) start[i + 1]++; for (let i = 0; i < nv; i++) start[i + 1] += start[i];
    const fill = start.slice(); for (let k = 0; k < m; k++) list[fill[idx[k]]++] = k - k % 3;
    for (let k = 0; k < m; k++) {
      const i = idx[k], t = k - k % 3, l = Math.hypot(fn[t], fn[t + 1], fn[t + 2]) || 1; let x = 0, y = 0, z = 0;
      for (let q = start[i]; q < start[i + 1]; q++) { const s = list[q], d = fn[s] * fn[t] + fn[s + 1] * fn[t + 1] + fn[s + 2] * fn[t + 2]; if (d > .82 * l * Math.hypot(fn[s], fn[s + 1], fn[s + 2])) { x += fn[s]; y += fn[s + 1]; z += fn[s + 2]; } }
      const h = Math.hypot(x, y, z) || 1; N.set([x / h, y / h, z / h], k * 3); P.set([pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]], k * 3); U[k] = util[i];
    }
    return [P, Uint32Array.from({ length: m }, (_, k) => k), U, N];
  }
  setResult(f, sharp) {
    if (!f) { this.clear('result'); this.resPlain = null; return; }
    const [pos, idx, util, nor] = sharp ? this.crease(f) : f; let g = this.L.result.children[0]?.geometry; const n = new THREE.BufferGeometry();
    n.setAttribute('position', new THREE.BufferAttribute(pos, 3)); n.setIndex(new THREE.BufferAttribute(idx, 1)); if (nor) n.setAttribute('normal', new THREE.BufferAttribute(nor, 3)); else n.computeVertexNormals();
    n.setAttribute('color', new THREE.BufferAttribute(new Float32Array(pos.length), 3));
    if (g) { g.dispose(); this.L.result.children[0].geometry = n; } else this.L.result.add(new THREE.Mesh(n, this.mat({ vertexColors: true })));
    this.resPlain = util; this.colorResult();
  }
  colorResult() {
    const a = this.L.result.children[0]?.geometry.attributes.color; if (!a) return;
    const u = this.resPlain, tmp = new THREE.Color(), lut = Array.from({ length: 65 }, (_, i) => { tmp.setRGB(...ramp(i / 64), THREE.SRGBColorSpace); return [tmp.r, tmp.g, tmp.b]; });
    const p = new THREE.Color(css('--result'));
    for (let i = 0; i < u.length; i++) { if (this.showStress) { const c = lut[Math.min(64, Math.max(0, Math.round(u[i] * this.sf * 64)))]; a.setXYZ(i, ...c); } else a.setXYZ(i, p.r, p.g, p.b); }
    a.needsUpdate = true; this.dirty = true;
  }
  show(o) { for (const k in this.L) this.L[k].visible = !!o[k]; this.dirty = true; }

  arrow(from, dir, len, color) {
    const g = new THREE.Group(), m = new THREE.MeshBasicMaterial({ color, depthTest: false, transparent: true }), r = this.size * .006;
    const s = new THREE.Mesh(new THREE.CylinderGeometry(r, r, len * .72, 12), m), c = new THREE.Mesh(new THREE.ConeGeometry(r * 3, len * .28, 16), m);
    s.position.y = len * .36; c.position.y = len * .86; g.add(s, c); g.position.copy(from);
    g.quaternion.setFromUnitVectors(new V3(0, 1, 0), dir.clone().normalize()); g.renderOrder = 5; g.traverse(o => o.renderOrder = 5); return g;
  }
  /** items: {kind:'arrow'|'torque'|'lock', at, dir, color, into} */
  setGlyphs(items) {
    this.clear('glyphs'); const s = this.size * .16;
    for (const i of items) {
      const at = new V3(...i.at), d = i.dir && new V3(...i.dir).normalize(), color = new THREE.Color(css(i.color));
      if (i.kind === 'arrow') this.L.glyphs.add(this.arrow(i.into ? at.clone().addScaledVector(d, -s) : at, d, s, color));
      if (i.kind === 'torque') {
        const m = new THREE.MeshBasicMaterial({ color, depthTest: false, transparent: true }), g = new THREE.Group(), R = s * .55, a = Math.PI * 1.55;
        const t = new THREE.Mesh(new THREE.TorusGeometry(R, this.size * .005, 8, 48, a), m), c = new THREE.Mesh(new THREE.ConeGeometry(this.size * .017, s * .26, 16), m);
        c.position.set(Math.cos(a) * R, Math.sin(a) * R, 0); c.rotation.z = a; g.add(t, c); g.position.copy(at); g.quaternion.setFromUnitVectors(new V3(0, 0, 1), d); g.traverse(o => o.renderOrder = 5); this.L.glyphs.add(g);
      }
      if (i.kind === 'mirror') {
        const p = [0, 1, 2].filter(k => k !== i.axis), pad = this.size * .06, c = [[0, 0], [1, 0], [1, 1], [0, 1]].map(q => { const v = new V3(); v.setComponent(i.axis, i.pos); p.forEach((k, n) => v.setComponent(k, q[n] ? this.hi.getComponent(k) + pad : this.lo.getComponent(k) - pad)); return v; });
        const g = new THREE.BufferGeometry().setFromPoints(c); g.setIndex([0, 1, 2, 0, 2, 3]);
        const m = new THREE.Mesh(g, new THREE.MeshBasicMaterial({ color, transparent: true, opacity: i.active ? .3 : .16, side: THREE.DoubleSide, depthWrite: false })); m.renderOrder = 3;
        this.L.glyphs.add(m, new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(c), new THREE.LineBasicMaterial({ color })));
      }
      if (i.kind === 'plate') {
        // build plate outline under the part, seen along the build direction
        const ax = d.x ? 0 : d.y ? 1 : 2, up = d.getComponent(ax) > 0, p = [0, 1, 2].filter(k => k !== ax), pad = this.size * .08, z = up ? this.lo.getComponent(ax) : this.hi.getComponent(ax), pts = [];
        const n = 8, a0 = this.lo.getComponent(p[0]) - pad, a1 = this.hi.getComponent(p[0]) + pad, b0 = this.lo.getComponent(p[1]) - pad, b1 = this.hi.getComponent(p[1]) + pad;
        const P = (a, b) => { const v = new V3(); v.setComponent(ax, z); v.setComponent(p[0], a); v.setComponent(p[1], b); return v; };
        for (let k = 0; k <= n; k++) { const f = k / n; pts.push(P(a0 + (a1 - a0) * f, b0), P(a0 + (a1 - a0) * f, b1), P(a0, b0 + (b1 - b0) * f), P(a1, b0 + (b1 - b0) * f)); }
        this.L.glyphs.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color, transparent: true, opacity: .55 })));
      }
    }
  }
  section(axis, f) {
    if (!axis || !this.lo) this.clip.length = 0;
    else {
      const k = 'xyz'.indexOf(axis), lo = this.lo.getComponent(k), hi = this.hi.getComponent(k), n = new V3(); n.setComponent(k, -1);
      this.plane.set(n, lo + (hi - lo) * f + 1e-4); if (!this.clip.length) this.clip.push(this.plane);
    }
    this.scene.traverse(o => { if (o.material) o.material.needsUpdate = true; }); this.dirty = true;
  }
  triad() {
    this.ts = new THREE.Scene(); this.tc = new THREE.OrthographicCamera(-1.5, 1.5, 1.5, -1.5, .1, 10);
    [['X', 0xd0453a, [1, 0, 0]], ['Y', 0x3c9a4e, [0, 1, 0]], ['Z', 0x3a6fd0, [0, 0, 1]]].forEach(([n, c, d]) => {
      const g = new THREE.BufferGeometry().setFromPoints([new V3(), new V3(...d)]); this.ts.add(new THREE.Line(g, new THREE.LineBasicMaterial({ color: c })));
      const cv = document.createElement('canvas'); cv.width = cv.height = 64; const x = cv.getContext('2d'); x.font = '600 44px sans-serif'; x.textAlign = 'center'; x.textBaseline = 'middle'; x.fillStyle = '#' + c.toString(16).padStart(6, '0'); x.fillText(n, 32, 34);
      const t = new THREE.CanvasTexture(cv); t.colorSpace = THREE.SRGBColorSpace; const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: t })); s.scale.setScalar(.5); s.position.set(...d).multiplyScalar(1.25); this.ts.add(s);
    });
  }
  draw() {
    this.cam.updateMatrixWorld(); this.head.position.copy(this.cam.position); this.head.quaternion.copy(this.cam.quaternion);
    const w = this.el.clientWidth, h = this.el.clientHeight; this.r.setViewport(0, 0, w, h); this.r.clear(); this.r.render(this.scene, this.cam);
    this.tc.position.copy(this.cam.position).sub(this.target).normalize().multiplyScalar(5); this.tc.up.copy(this.cam.up); this.tc.lookAt(0, 0, 0);
    this.r.clearDepth(); this.r.setViewport(8, 8, 84, 84); this.r.render(this.ts, this.tc); this.r.setViewport(0, 0, w, h);
  }
}
