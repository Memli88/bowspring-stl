// The figure: one continuous skinned female body (sculpted offline, see tools/bake_figure.py),
// articulated hands and feet, the muscle map painted on the skin, a female bone schematic, bandha overlays and floor.
import { V, Q, M, D2R, clamp } from './math.js';
import { sphere, torus, disc, roundedSlab, loft, SpriteBatch } from './gl.js';
import { BONES, B, bind, frames, boneDQ, skin } from './rig.js';
import { pose as handPose, SHAPES } from './hand.js';

export const MUSCLES = ['gmax', 'gmed', 'quad', 'ham', 'add', 'calf', 'tib', 'foot', 'erec', 'mult', 'obl', 'serr', 'lat', 'trap', 'pec',
  'delt', 'tri', 'bic', 'fore', 'cuff', 'rect', 'tva', 'pelv', 'diaph'];
export const actColor = (a) => {
  a = clamp(a, 0, 1);
  const k = [[0, [.50, .20, .22]], [.45, [.90, .17, .15]], [.75, [1, .50, .07]], [1, [1, .90, .30]]];
  const i = Math.max(1, k.findIndex((x) => x[0] >= a)), [p, c0] = k[i - 1], [q, c1] = k[i], t = (a - p) / (q - p);
  return c0.map((v, j) => v + (c1[j] - v) * t);
};
export const BAND_COL = { mula: [.35, 1, .55], udd: [.2, .95, 1], jal: [.55, .45, 1], maha: [.95, .9, 1] };

// ---------------------------------------------------------------- model file
const TYPES = { i2: Int16Array, i1: Int8Array, u1: Uint8Array, u2: Uint16Array };
function parseModel(buf) {
  const n = new DataView(buf).getUint32(0, true);
  const head = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, n)));
  const base = 4 + n, out = {};
  for (const name in head) {
    const src = {}; for (const key in head[name]) { const [off, count, dt] = head[name][key]; src[key] = new TYPES[dt](buf, base + off, count); }
    const scale = (a, k) => { const r = new Float32Array(a.length); for (let i = 0; i < a.length; i++) r[i] = a[i] * k; return r; };
    const g = { pos: scale(src.pos, 1e-4), nor: scale(src.nor, 1 / 127), col: scale(src.col, 1 / 255), idx: src.idx, bi: src.bi, bw: src.bw };
    if (src.mus) { g.mus = new Float32Array(src.mus.length); for (let i = 0; i < src.mus.length; i += 4) g.mus.set([src.mus[i], src.mus[i + 1] / 255, src.mus[i + 2], src.mus[i + 3] / 255], i); }
    if (src.ext) { g.ext = new Float32Array(src.ext.length); for (let i = 0; i < src.ext.length; i += 4) g.ext.set([src.ext[i] * 1e-3, src.ext[i + 1] * 1e-4, src.ext[i + 2] * 1e-3, src.ext[i + 3] * 1e-4], i); }
    if (src.swell) g.swell = scale(src.swell, 1 / 255);
    out[name] = g;
  }
  return out;
}
const mirrorGeo = (g) => {
  const flip = (a) => { const r = a.slice(); for (let i = 0; i < r.length; i += 3) r[i] = -r[i]; return r; };
  const idx = g.idx.slice(); for (let i = 0; i < idx.length; i += 3) { const t = idx[i + 1]; idx[i + 1] = idx[i + 2]; idx[i + 2] = t; }
  return { ...g, pos: flip(g.pos), nor: flip(g.nor), idx };
};
// rigid transforms {q, t} -> dual quaternions
export function toDQ(list, out = new Float32Array(list.length * 8)) {
  list.forEach(({ q: r, t }, i) => {
    const o = i * 8;
    out.set([r[0], r[1], r[2], r[3],
      .5 * (t[0] * r[3] + t[1] * r[2] - t[2] * r[1]), .5 * (-t[0] * r[2] + t[1] * r[3] + t[2] * r[0]),
      .5 * (t[0] * r[1] - t[1] * r[0] + t[2] * r[3]), -.5 * (t[0] * r[0] + t[1] * r[1] + t[2] * r[2])], o);
  });
  return out;
}
export const toeDQ = (te) => {
  const h = [0, -.060, .135], q = Q.axis([1, 0, 0], -te * D2R), r = Q.rot(q, h);
  return toDQ([{ q: [0, 0, 0, 1], t: [0, 0, 0] }, { q, t: V.sub(h, r) }]);
};

export class Figure {
  constructor(R) {
    this.R = R;
    this.mat4 = () => ({ model: M.ident(), nm: new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1]) });
    const mi = (mesh, o) => ({ mesh, ...this.mat4(), ...o });
    this._mi = mi;
    this.mDome = R.mesh(domeGeo()); this.mThin = R.mesh(torus(1, .035, 56, 8));
    this.rings = { mula: mi(this.mThin, { unlit: true, additive: true }), jal: mi(this.mThin, { unlit: true, additive: true }) };
    this.domes = [0, 1].map(() => mi(this.mDome, { unlit: true, vcol: true }));
    this.mat = mi(R.mesh(roundedSlab(.61, 1.86, .012, .05)), { color: [.14, .30, .33], spec: .12, shin: 14, wrap: .2, layer: 'ground' });
    this.matEdge = mi(R.mesh(roundedSlab(.635, 1.885, .008, .055)), { color: [.07, .15, .17], wrap: .2, layer: 'ground' });
    const gd = disc(2.6, 64, 0); for (let i = 0; i < gd.col.length; i += 3) { const c = i === 0 ? 1 : 0; gd.col[i] = gd.col[i + 1] = gd.col[i + 2] = c; }
    this.glow = mi(R.mesh(gd), { unlit: true, vcol: true, color: [.07, .11, .15], layer: 'ground', zwrite: false });
    this.mDisc = R.mesh(disc(1, 24, 0));
    this.blobs = Array.from({ length: 24 }, () => mi(this.mDisc, { unlit: true, color: [0, 0, 0], alpha: .12, layer: 'ground', zwrite: false }));
    this.bolster = mi(R.mesh(loft([-.5, -.46, -.3, 0, .3, .46, .5].map((y, i) => ({ y: y * .5, rx: [.02, .06, .085, .09, .085, .06, .02][i], rz: [.02, .06, .085, .09, .085, .06, .02][i], c: [.5, .35, .3] })), 20)), { color: [.62, .42, .34], wrap: .4, spec: .05 });
    this.sprites = new SpriteBatch(220);
    this.musU = new Float32Array(48 * 4);
    this.parts = null;
    this.ready = fetch(new URL('../assets/figure.bin', import.meta.url)).then((r) => { if (!r.ok) throw new Error('figure.bin ' + r.status); return r.arrayBuffer(); }).then((b) => this._build(parseModel(b)));
  }
  _build(G) {
    this.G = G;
    const R = this.R;
    const part = (g, o) => ({ g, out: { pos: g.pos.slice(), nor: g.nor.slice() }, key: null, it: { mesh: R.figMesh(g), ...this.mat4(), ...o } });
    const bonePart = (g) => ({ g, out: { pos: g.pos.slice(), nor: g.nor.slice() }, key: null, it: { mesh: R.mesh(g, true), ...this.mat4(), color: [1, 1, 1], vcol: true, spec: .22, shin: 30, wrap: .5, rim: .25, rimCol: [.7, .85, 1] } });
    this.parts = {
      body: part(G.body, { fig: true, shadow: true }), head: part(G.head, { fig: true, shadow: true }),
      handR: part(G.hand, { fig: true, shadow: true }), handL: part(mirrorGeo(G.hand), { fig: true, shadow: true }),
      footR: part(G.foot, { fig: true, shadow: true }), footL: part(mirrorGeo(G.foot), { fig: true, shadow: true }),
      skel: bonePart(G.skel), bhandR: bonePart(G.handB), bhandL: bonePart(mirrorGeo(G.handB)), bfootR: bonePart(G.footB), bfootL: bonePart(mirrorGeo(G.footB)),
    };
    const hb = bind().F[B.head]; this.head0 = { p: hb.p, q: hb.q };
    this.dq = new Float32Array(BONES.length * 8);
  }
  // skin a part in its own space when `key` (anything describing its shape) has changed
  _deform(p, key, dq, swell, amount, mirror) {
    if (p.key === key) return;
    p.key = key;
    const g = p.g;
    if (mirror) {          // left hand / foot: deform the right-side bind shape, then reflect
      const m = p.src || (p.src = mirrorGeo(g));
      skin(dq, m.pos, m.nor, g.bi, g.bw, p.out.pos, p.out.nor);
      for (let i = 0; i < p.out.pos.length; i += 3) { p.out.pos[i] = -p.out.pos[i]; p.out.nor[i] = -p.out.nor[i]; }
    } else skin(dq, g.pos, g.nor, g.bi, g.bw, p.out.pos, p.out.nor, swell, amount);
    this.R.update(p.it.mesh, p.out.pos, p.out.nor);
  }
  // the head is rigid; when lying down, hair that would sink through the mat is pressed flat against it
  _head(p, t, q, hc) {
    const low = hc[1] < .24, key = low ? [...t, ...q].map((v) => Math.round(v * 2000)).join() : null;
    if (!low) {
      if (p.key !== null) { p.key = null; this.R.update(p.it.mesh, p.g.pos, p.g.nor); }
      Figure.place(p.it, t, q, [1, 1, 1]); return;
    }
    p.it.model.set(M.ident()); p.it.nm.set([1, 0, 0, 0, 1, 0, 0, 0, 1]);
    if (p.key === key) return; p.key = key;
    const { pos, nor } = p.g, o = p.out;
    for (let i = 0; i < pos.length; i += 3) {
      const v = Q.rot(q, [pos[i], pos[i + 1], pos[i + 2]]), n = Q.rot(q, [nor[i], nor[i + 1], nor[i + 2]]);
      o.pos[i] = v[0] + t[0]; o.pos[i + 1] = Math.max(.0015, v[1] + t[1]); o.pos[i + 2] = v[2] + t[2];
      o.nor[i] = n[0]; o.nor[i + 1] = n[1]; o.nor[i + 2] = n[2];
    }
    this.R.update(p.it.mesh, o.pos, o.nor);
  }
  static place(it, pos, q, s) { M.fromQTS(q, pos, s, it.model); M.normalMat(q, s, it.nm); it.center = pos; }

  muscleUniforms(mus, t) {
    const u = this.musU, dd = this.dd;
    MUSCLES.forEach((id, m) => {
      const arr = mus[id], up = dd ? dd.w(id) : 0;
      for (let side = 0; side < 2; side++) {
        const a = arr ? arr[side] : .1, act = Math.min(1, a * (dd ? .7 : 1) + up * .55);
        const pulse = 1 + up * .25 + (act > .45 ? .12 * Math.sin(t * 3.2 + m) * (act - .4) : 0);
        const c = actColor(act), o = (side * 24 + m) * 4;
        u[o] = c[0] * pulse; u[o + 1] = c[1] * pulse; u[o + 2] = c[2] * pulse; u[o + 3] = act;
      }
    });
    return u;
  }

  update(S, ctx) {
    const { layers, breath = 0, t = 0, mus, band, props = [] } = ctx;
    const items = [], sp = this.sprites; sp.clear();
    const place = Figure.place, ID = [0, 0, 0, 1], one = [1, 1, 1];
    const O = S.O, qp = S.qp, sq = S.sq, sj = S.sj, hc = S.head, hq = sq[5];
    const skinA = layers.skin ? layers.skinAlpha : 0, musOn = !!layers.muscle, showFig = skinA > .002 || musOn;
    // ---------------- figure ----------------
    const P = this.parts;
    if (P && (showFig || layers.bone)) {
      const dq = boneDQ(S, this.dq);
      let key = ''; for (let i = 0; i < dq.length; i += 1) key += (dq[i] * 700 | 0) + ',';
      const fig = (p, alpha) => { p.it.skin = alpha == null ? skinA : alpha; p.it.musOn = musOn; items.push(p.it); };
      if (showFig) {
        this._deform(P.body, key + (breath * 12 | 0), dq, P.body.g.swell, .0045 * breath);
        fig(P.body);
        const fh = frames(S)[B.head], q = Q.mul(fh.q, [-this.head0.q[0], -this.head0.q[1], -this.head0.q[2], this.head0.q[3]]);
        this._head(P.head, V.sub(fh.p, Q.rot(q, this.head0.p)), q, hc);
        P.head.it.center = hc; fig(P.head, skinA > .002 ? skinA : .96);
      }
      if (layers.bone) { this._deform(P.skel, key, dq); items.push(P.skel.it); }
      for (const k of ['R', 'L']) {
        const H = S.H[k], F = S.F[k], left = k === 'L';
        const sh = H.shape || SHAPES.rest, hkey = sh.map((v) => Math.round(v * 4)).join(), te = Math.round(F.te);
        const handA = this.focus === 1 && !layers.bone && skinA > .002 ? .98 : null;
        if (showFig) {
          const p = P['hand' + k]; this._deform(p, hkey, toDQ(handPose(sh)), null, 0, left); place(p.it, H.wrist, H.qHand, one); fig(p, handA);
          const f = P['foot' + k]; this._deform(f, 't' + te, toeDQ(te), null, 0, left); place(f.it, F.ankle, F.qFoot, one); fig(f);
        }
        if (layers.bone) {
          const p = P['bhand' + k]; this._deform(p, hkey, toDQ(handPose(sh)), null, 0, left); place(p.it, H.wrist, H.qHand, one); items.push(p.it);
          const f = P['bfoot' + k]; this._deform(f, 't' + te, toeDQ(te), null, 0, left); place(f.it, F.ankle, F.qFoot, one); items.push(f.it);
        }
      }
    }
    // ---------------- props ----------------
    for (const p of props) { place(this.bolster, p.pos, Q.axis([0, 0, 1], Math.PI / 2), one); items.push(this.bolster); }
    // ---------------- bandha ----------------
    this.bandPos = null;
    if (layers.bandha && band) {
      const ma = band[3], [mu, ud, ja] = (this.bandNow || band).map((v) => (v > .5 ? v : 0)), pulse = .65 + .35 * Math.sin(t * 2.4);
      const cm = BAND_COL.mula, cu = BAND_COL.udd, cj = BAND_COL.jal;
      const mp = V.add(O, Q.rot(qp, [0, -.050, -.022]));
      const pu = V.add(sj[2], Q.rot(sq[2], [0, .01, .005])), pj = V.add(sj[4], Q.rot(sq[3], [0, .02, .048]));
      if (mu > .02) {
        const r = this.rings.mula; place(r, mp, qp, [.056, .056, .056 * (1 + .08 * mu)]);
        r.color = cm; r.alpha = clamp(.35 + .6 * mu * pulse, 0, 1); items.push(r);
        sp.add(mp, .14 * (1 + .25 * mu), [cm[0], cm[1], cm[2], .55 * mu * pulse], 0);
      }
      if (ud > .02) sp.add(V.add(sj[2], Q.rot(sq[2], [0, .015, .012])), .16 * (1 + .2 * ud + .1 * breath), [cu[0], cu[1], cu[2], .45 * ud * pulse], 0);
      if (ja > .02) {
        const r = this.rings.jal; place(r, pj, sq[4], [.052, .052, .052]); r.color = cj; r.alpha = clamp(.3 + .6 * ja * pulse, 0, 1); items.push(r);
        sp.add(pj, .085 * (1 + .2 * ja), [cj[0], cj[1], cj[2], .5 * ja * pulse], 0);
      }
      if (ma > .02) {
        const path = [mp, V.add(sj[0], Q.rot(sq[0], [0, 0, -.012])), sj[1], sj[2], sj[3], sj[4], sj[5], V.add(hc, Q.rot(hq, [0, .10, 0]))];
        const N = 36;
        for (let i = 0; i < N; i++) {
          const u = (i / (N - 1)) * (path.length - 1), k = Math.min(path.length - 2, Math.floor(u)), f = u - k;
          const p = V.lerp(path[k], path[k + 1], f);
          const col = u < 2.5 ? V.lerp(cm, cu, u / 2.5) : u < 5 ? V.lerp(cu, cj, (u - 2.5) / 2.5) : V.lerp(cj, [.95, .9, 1], (u - 5) / 2.5);
          const wave = .5 + .5 * Math.sin(u * 2.2 - t * 4.5 - breath * 3);
          sp.add(p, .020 + .012 * wave, [col[0], col[1], col[2], ma * (.35 + .55 * wave)], 2);
        }
      }
      if (this.bandNow) {
        this.bandPos = [V.add(O, Q.rot(qp, [0, -.05, -.015])), pu, pj];
        const show = (n, i, pos, q, sc) => {
          const v = this.bandNow[i]; if (v <= .5) return; const d = this.domes[n];
          place(d, pos, q, sc); d.color = [cm, cu, cj][i]; d.emis = d.color.map((c) => c * (.45 + .25 * Math.sin(t * 4))); d.alpha = .25 + .4 * v; items.push(d);
        };
        show(0, 0, V.add(this.bandPos[0], Q.rot(qp, [0, .01, 0])), qp, [.070, -(.052 - .024 * this.bandNow[0]), .056]);
        show(1, 1, V.add(pu, Q.rot(sq[2], [0, -.02 + .035 * this.bandNow[1], 0])), sq[2], [.090, .03 + .05 * this.bandNow[1], .066]);
      }
    }
    // dig & drag markers, energy lines of the free arms
    if (this.dd) for (const k of ['R', 'L']) if (S.contact['F' + k]) {
      const dig = this.dd.dig > .02, w = dig ? this.dd.dig : this.dd.drag; if (w < .02) continue;
      for (let i = 0; i < 6; i++) { const u = (t * .9 + i / 6) % 1, z = dig ? .09 + u * .12 : .15 - u * .16, y = dig ? -.035 - u * .035 : -.06 + u * .05;
        sp.add(V.add(S.F[k].ankle, Q.rot(S.F[k].qFoot, [0, y, z])), .018 + .014 * w, dig ? [1, .72, .2, w * (1 - u * .5)] : [.25, .85, 1, w * (1 - u * .5)], 2); }
    }
    for (const k of ['R', 'L']) {
      if (this.dd && this.dd.drag > .02 && S.contact['F' + k]) { const path = [S.F[k].ankle, S.F[k].knee, O, sj[2]]; for (let i = 0; i < 9; i++) { const u = ((t * .8 + i / 9) % 1) * 3, n = Math.min(2, Math.floor(u)); sp.add(V.add(V.lerp(path[n], path[n + 1], u - n), [0, 0, -.06]), .028, [1, .55, .15, this.dd.drag * .8], 2); } }
      if (!S.contact['H' + k]) for (let i = 0; i < 5; i++) { const u = (t * .6 + i / 5) % 1, h = S.H[k], tip = V.add(h.wrist, Q.rot(h.qHand, [0, -.02, .14])); sp.add(u < .45 ? V.lerp(tip, h.wrist, u / .45) : V.lerp(h.wrist, h.elbow, (u - .45) / .55), .009, [.5, 1, .85, .75], 2); }
    }
    // ---------------- ground (top of the mat is exactly y = 0, where hands and feet stand) ----------------
    place(this.glow, [0, -.014, 0], ID, one); place(this.mat, [0, -.006, 0], ID, one); place(this.matEdge, [0, -.0048, 0], ID, one);
    items.unshift(this.mat, this.matEdge, this.glow);
    let bi = 0; const blob = (p, r) => { if (bi >= this.blobs.length) return; const it = this.blobs[bi++]; place(it, [p[0], .0008, p[2]], ID, [r, 1, r]); it.alpha = .15; items.splice(3, 0, it); };
    for (const k of ['R', 'L']) {
      if (S.contact['H' + k]) { const q = S.H[k].qHand; for (const z of [.02, .13]) blob(V.add(S.H[k].wrist, Q.rot(q, [0, 0, z])), .045); }
      if (S.contact['F' + k]) { const q = S.F[k].qFoot; for (const z of [-.04, .13]) blob(V.add(S.F[k].ankle, Q.rot(q, [0, 0, z])), .05); }
      if (S.F[k].knee[1] < .10) blob(S.F[k].knee, .07);
      if (S.H[k].elbow[1] < .08) blob(S.H[k].elbow, .05);
    }
    if (O[1] < .16) blob(O, .12); if (hc[1] < .16) blob(hc, .09);
    return { items, sprites: sp, mus: P && mus ? this.muscleUniforms(mus, t) : null };
  }
}

// ribbed dome used for the bandha "lifting" overlay
function domeGeo() {
  const rings = 12, seg = 36, pos = [], nor = [], col = [], idx = [];
  for (let i = 0; i <= rings; i++) for (let j = 0; j <= seg; j++) {
    const u = i / rings, a = (j / seg) * Math.PI * 2, s = Math.cos(a * 12) > .6 || u > .93 ? 1.5 : .75;
    pos.push(u * Math.cos(a), 1 - u * u, u * Math.sin(a)); col.push(s, s, s);
    const n = V.norm([2 * u * Math.cos(a), 1, 2 * u * Math.sin(a)]); nor.push(...n);
  }
  for (let i = 0; i < rings; i++) for (let j = 0; j < seg; j++) { const a = i * (seg + 1) + j, b = a + seg + 1; idx.push(a, a + 1, b, a + 1, b + 1, b); }
  return { pos: new Float32Array(pos), nor: new Float32Array(nor), col: new Float32Array(col), idx: new Uint16Array(idx) };
}
