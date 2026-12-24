// Pose solver: spine FK + two-bone IK (with pole vectors) + hand/foot frames, ground contact & joint angles.
import { V, Q, D2R, clamp } from './math.js';
import { contactPts, SHAPES } from './hand.js';

export const DIM = {
  hipHalf: .088, thigh: .43, shin: .41, ua: .285, fa: .25,
  base: [0, .07, -.02], seg: [.10, .10, .11, .11, .10], headUp: .115,
  shX: .168, shY: -.04,
};
export const SIDE = { R: -1, L: 1 };           // world-X direction of each side (figure faces +Z; right = -X)
export const ARM = DIM.ua + DIM.fa, LEG = DIM.thigh + DIM.shin;

export function footPts(s, te) {
  const a = te * D2R, rel = [0, -.012, .058];
  const ry = rel[1] * Math.cos(a) + rel[2] * Math.sin(a), rz = -rel[1] * Math.sin(a) + rel[2] * Math.cos(a);
  return [[0, -.074, -.05], [.03 * s, -.070, -.05], [-.03 * s, -.066, -.05], [.045 * s, -.066, .135],
    [-.040 * s, -.062, .135], [.052 * s, -.058, .045], [0, -.062 + ry, .135 + rz]];
}
export function handPts(s, shape = SHAPES.dome) { return contactPts(shape, s); }
function minY(q, pts) { let m = 1e9; for (const p of pts) m = Math.min(m, Q.rot(q, p)[1]); return m; }

function ik(R, T, l1, l2, pole, maxExt) {
  const dv = V.sub(T, R), d = V.len(dv) || 1e-6, dir = V.scale(dv, 1 / d), reach = l1 + l2;
  const err = { d, reach, excess: Math.max(0, d - reach), soft: Math.max(0, d - reach * maxExt) };
  const dd = clamp(d, Math.abs(l1 - l2) + .01, reach - .0005);
  const a = (l1 * l1 - l2 * l2 + dd * dd) / (2 * dd), h = Math.sqrt(Math.max(0, l1 * l1 - a * a));
  let p = V.sub(pole, V.scale(dir, V.dot(pole, dir)));
  if (V.len(p) < 1e-4) { p = V.sub([0, 0, 1], V.scale(dir, dir[2])); if (V.len(p) < 1e-4) p = [1, 0, 0]; }
  p = V.norm(p);
  return { joint: V.madd(V.madd(R, dir, a), p, h), end: V.madd(R, dir, dd), err, pole: p };
}
export function boneQ(a, b, pole, flip) {
  const y = V.norm(V.sub(b, a));
  let z = V.sub(pole, V.scale(y, V.dot(pole, y)));
  if (V.len(z) < 1e-4) z = [0, 0, 1];
  z = V.norm(z); if (flip) z = V.scale(z, -1);
  return Q.fromBasis(V.cross(y, z), y, z);
}
const deg = (x) => x / D2R;
const angBetween = (a, b) => Math.acos(clamp(V.dot(V.norm(a), V.norm(b)), -1, 1));

export function solve(P) {
  const S = { errList: [], H: {}, F: {}, ang: {}, contact: {} };
  const qp = P.pq, O = P.pel.slice(0, 3);
  S.O = O; S.qp = qp;
  const sq = [], sj = [];
  sj[0] = V.add(O, Q.rot(qp, DIM.base));
  let q = qp;
  for (let i = 0; i < 6; i++) {
    q = Q.mul(q, Q.xzy(P.sp[i * 3], P.sp[i * 3 + 1], P.sp[i * 3 + 2]));
    sq[i] = q;
    if (i < 5) sj[i + 1] = V.add(sj[i], Q.rot(q, [0, DIM.seg[i], 0]));
  }
  S.sq = sq; S.sj = sj;
  S.head = V.add(sj[5], Q.rot(sq[5], [0, DIM.headUp, .012]));
  const wing = P.wing || [0, 0];
  for (const k of ['R', 'L']) {
    const sg = SIDE[k];
    // shoulder girdle ("collar blades"): wing = [wider, lifted]; the clavicle pivots at the sternum
    const sh = V.add(sj[4], Q.rot(sq[3], [sg * (DIM.shX + wing[0]), DIM.shY + wing[1], 0]));
    const cl = V.add(sj[4], Q.rot(sq[3], [sg * .018, -.058, .045]));
    const hip = V.add(O, Q.rot(qp, [sg * DIM.hipHalf, 0, 0]));
    // ---------- arm ----------
    {
      const h = P.H[k];
      let d = h.dir, pole = h.pole;    // cf = 1: direction and elbow pole are given in the ribcage frame
      if (h.cf > 0) { d = V.lerp(d, Q.rot(sq[3], d), h.cf); pole = V.lerp(pole, Q.rot(sq[3], pole), h.cf); }
      d = V.norm(d);
      const pFree = V.madd(sh, d, h.ext * ARM);
      const qg = Q.eul(h.o[0], h.o[1], h.o[2]);
      const pGround = [h.p[0], -minY(qg, handPts(sg, h.sh)) + h.lift, h.p[2]];
      const T = V.lerp(pFree, pGround, h.g);
      const r = ik(sh, T, DIM.ua, DIM.fa, pole, h.maxExt || .996);
      S.errList.push(r.err); S.H[k] = {};
      const f = V.norm(V.sub(r.end, r.joint));
      let palm = h.palm; if (h.cf > 0) palm = V.lerp(palm, Q.rot(sq[3], palm), h.cf);
      let pl = V.sub(palm, V.scale(f, V.dot(palm, f))); if (V.len(pl) < 1e-4) pl = [0, -1, 0]; pl = V.norm(pl);
      const yd0 = V.scale(pl, -1), w = h.wr * D2R;
      const fd = V.add(V.scale(f, Math.cos(w)), V.scale(yd0, Math.sin(w)));
      const yd = V.add(V.scale(f, -Math.sin(w)), V.scale(yd0, Math.cos(w)));
      let qf = Q.fromBasis(V.cross(yd, fd), yd, fd);
      if (h.dev) qf = Q.mul(Q.axis(yd, h.dev * D2R), qf);   // radial / ulnar deviation
      const qh = h.g >= .999 ? qg : (h.g <= .001 ? qf : Q.slerp(qf, qg, h.g));
      Object.assign(S.H[k], { cl, shape: h.sh, sh, elbow: r.joint, wrist: r.end, qUA: boneQ(sh, r.joint, r.pole, true), qFA: boneQ(r.joint, r.end, r.pole, true), qHand: qh, err: r.err });
      const hf = Q.rot(qh, [0, 0, 1]), hy = Q.rot(qh, [0, 1, 0]), fa = V.norm(V.sub(r.end, r.joint));
      const wext = angBetween(fa, hf) * Math.sign(V.dot(V.sub(hf, fa), hy) || 1);
      S.ang['H' + k] = { wrist: deg(wext), elbow: 180 - deg(angBetween(V.sub(sh, r.joint), V.sub(r.end, r.joint))) };
      let mn = 1e9; for (const p of handPts(sg, h.sh)) mn = Math.min(mn, V.add(r.end, Q.rot(qh, p))[1]);
      S.contact['H' + k] = mn < .014;
    }
    // ---------- leg ----------
    {
      const f = P.F[k];
      let d = f.dir; if (f.cf > 0) d = V.lerp(d, Q.rot(qp, d), f.cf); d = V.norm(d);
      const pFree = V.madd(hip, d, f.ext * LEG);
      const qg = Q.eul(f.o[0], f.o[1], f.o[2]);
      const teG = clamp(f.o[1], 0, 85);
      const pGround = [f.p[0], -minY(qg, footPts(SIDE[k], teG)) + f.lift, f.p[2]];
      const T = V.lerp(pFree, pGround, f.g);
      const r = ik(hip, T, DIM.thigh, DIM.shin, f.pole, f.maxExt || .985);
      S.errList.push(r.err);
      const s = V.norm(V.sub(r.end, r.joint));
      let n = V.sub(f.pole, V.scale(s, V.dot(f.pole, s))); n = V.norm(n.some(isNaN) ? [0, 0, 1] : n);
      const pf = f.pf * D2R;
      const fd = V.add(V.scale(n, Math.cos(pf)), V.scale(s, Math.sin(pf)));
      const yd = V.add(V.scale(s, -Math.cos(pf)), V.scale(n, Math.sin(pf)));
      const qf = Q.fromBasis(V.cross(yd, fd), yd, fd);
      const qft = f.g >= .999 ? qg : (f.g <= .001 ? qf : Q.slerp(qf, qg, f.g));
      const te = (1 - f.g) * (f.te || 0) + f.g * teG;
      S.F[k] = { hip, knee: r.joint, ankle: r.end, qTh: boneQ(hip, r.joint, r.pole, false), qSh: boneQ(r.joint, r.end, r.pole, false), qFoot: qft, te, err: r.err };
      const ff = Q.rot(qft, [0, 0, 1]);
      S.ang['F' + k] = { ankle: 90 - deg(angBetween(s, ff)), knee: 180 - deg(angBetween(V.sub(hip, r.joint), V.sub(r.end, r.joint))) };
      let mn = 1e9; for (const p of footPts(SIDE[k], te)) mn = Math.min(mn, V.add(r.end, Q.rot(qft, p))[1]);
      S.contact['F' + k] = mn < .014;
    }
  }
  S.ang.lumbarExt = -(P.sp[0] + P.sp[3]);
  S.ang.thoracicExt = -(P.sp[6] + P.sp[9]);
  S.ang.sideBend = P.sp[1] + P.sp[4] + P.sp[7] + P.sp[10];
  S.ang.twist = P.sp[2] + P.sp[5] + P.sp[8] + P.sp[11];
  S.ang.neckExt = -(P.sp[12] + P.sp[15]);
  return S;
}

// ---------- pose helpers ----------
export const clone = (o) => JSON.parse(JSON.stringify(o));
export function fitPelvis(P, iters = 160, maxStep = .12) {
  const p0 = P.pel.slice(0, 3);
  const cost = (x) => {
    P.pel[0] = x[0]; P.pel[1] = x[1]; P.pel[2] = x[2];
    const S = solve(P); let c = 0;
    for (const e of S.errList) c += e.excess * e.excess * 2000 + e.soft * e.soft * 80;
    return c + .02 * ((x[0] - p0[0]) ** 2 + (x[1] - p0[1]) ** 2 + (x[2] - p0[2]) ** 2);
  };
  let x = p0.slice(), best = cost(x), step = maxStep;
  for (let it = 0; it < iters && step > 1e-4; it++) {
    let moved = false;
    for (let a = 0; a < 3; a++) for (const sg of [1, -1]) {
      const y = x.slice(); y[a] += sg * step; const c = cost(y);
      if (c < best - 1e-12) { best = c; x = y; moved = true; }
    }
    if (!moved) step *= .6;
  }
  P.pel[0] = x[0]; P.pel[1] = x[1]; P.pel[2] = x[2];
  return best;
}
export function mirrorPose(P) {
  const m = clone(P), mx = (v) => [-v[0], v[1], v[2]];
  m.pel = [-P.pel[0], P.pel[1], P.pel[2]]; m.pq = [P.pq[0], -P.pq[1], -P.pq[2], P.pq[3]];
  for (let i = 0; i < 6; i++) { m.sp[i * 3 + 1] = -P.sp[i * 3 + 1]; m.sp[i * 3 + 2] = -P.sp[i * 3 + 2]; }
  for (const grp of ['H', 'F']) for (const [a, b] of [['R', 'L'], ['L', 'R']]) {
    const e = clone(P[grp][a]);
    e.p = mx(e.p); e.dir = mx(e.dir); e.pole = mx(e.pole); if (e.palm) e.palm = mx(e.palm);
    e.o = [-e.o[0], e.o[1], -e.o[2]];
    m[grp][b] = e;
  }
  for (const k in m.mus) m.mus[k] = [P.mus[k][1], P.mus[k][0]];
  return m;
}
const lerpAny = (a, b, t) => {
  if (typeof a === 'number') return a + (b - a) * t;
  if (Array.isArray(a)) return a.map((v, i) => lerpAny(v, b[i], t));
  if (a && typeof a === 'object') { const o = {}; for (const k in a) o[k] = lerpAny(a[k], b[k], t); return o; }
  return t < .5 ? a : b;
};
export function blend(a, b, t) {
  const r = lerpAny(a, b, t);
  r.pq = Q.slerp(a.pq, b.pq, t);
  for (const grp of ['H', 'F']) for (const k of ['R', 'L']) {
    const ea = a[grp][k], eb = b[grp][k];
    if (ea.g > .5 && eb.g > .5) {
      const d = Math.hypot(ea.p[0] - eb.p[0], ea.p[2] - eb.p[2]);
      if (d > .1) r[grp][k].lift = Math.sin(Math.PI * t) * Math.min(.2, d * .4);
    }
  }
  return r;
}
export function boundsOf(S) {
  const pts = [S.O, S.head, V.add(S.head, Q.rot(S.sq[5], [0, .12, 0])), ...S.sj];
  for (const k of ['R', 'L']) pts.push(S.H[k].wrist, S.H[k].elbow, S.F[k].ankle, S.F[k].knee,
    V.add(S.H[k].wrist, Q.rot(S.H[k].qHand, [0, 0, .17])), V.add(S.F[k].ankle, Q.rot(S.F[k].qFoot, [0, -.06, .17])));
  const lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9];
  for (const p of pts) for (let i = 0; i < 3; i++) { lo[i] = Math.min(lo[i], p[i]); hi[i] = Math.max(hi[i], p[i]); }
  return { lo, hi };
}
