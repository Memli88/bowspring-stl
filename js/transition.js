// Natural transitions: stepping order, soft timing, nothing below the mat, limbs pass around each other, body stays on the mat.
import { solve, blend, clone, boneQ, SIDE } from './skeleton.js';

const soft = (t) => t * t * t * (t * (6 * t - 15) + 10), c01 = (t) => Math.max(0, Math.min(1, t));
const LIMBS = [['H', 'R'], ['H', 'L'], ['F', 'R'], ['F', 'L']];
function seg(p, a, b) {
  const u = [0, 1, 2].map((i) => b[i] - a[i]), t = c01(u.reduce((s, v, i) => s + v * (p[i] - a[i]), 0) / u.reduce((s, v) => s + v * v, 1e-9));
  return Math.hypot(...[0, 1, 2].map((i) => p[i] - a[i] - u[i] * t));
}
// how far (m) the body is under the mat, and how far the legs run into each other
export function faults(S) {
  const low = [[S.head, .085], ...S.sj.map((p) => [p, .06]), [S.O, .07]], ends = [];
  for (const k of ['R', 'L']) { low.push([S.F[k].knee, .038], [S.H[k].elbow, .026]); ends.push([S.F[k].ankle, .027], [S.H[k].wrist, .012]); }
  const depth = (list) => Math.max(0, ...list.map(([p, r]) => r - p[1]));
  let cross = 0;
  for (const [a, b] of [['R', 'L'], ['L', 'R']]) cross = Math.max(cross, .085 - seg(S.F[a].knee, S.F[b].knee, S.F[b].ankle), .065 - seg(S.F[a].ankle, S.F[b].knee, S.F[b].ankle));
  return { body: depth(low), ends: depth(ends), cross };
}
function onMat(P) {
  const S = solve(P), pts = [S.head, S.O, S.F.R.knee, S.F.L.knee, S.F.R.ankle, S.F.L.ankle];
  for (const [axis, half] of [[0, .29], [2, .90]]) {
    const v = pts.map((p) => p[axis]), lo = Math.min(...v), hi = Math.max(...v);
    const d = hi - lo > 2 * half ? -(hi + lo) / 2 : lo < -half ? -half - lo : hi > half ? half - hi : 0;
    if (d) { P.pel[axis] += d; for (const [g, k] of LIMBS) P[g][k].p[axis] += d; }
  }
}
function apply(P, up, air, wide) {
  P.pel[1] += up;
  for (const [g, k] of LIMBS) {
    const e = P[g][k]; e.lift += e.g > .5 ? air : 0;
    if (g === 'F' && wide) { e.p[0] += SIDE[k] * wide; e.dir = [e.dir[0] + SIDE[k] * wide * 2.5, e.dir[1], e.dir[2]]; e.pole = [e.pole[0] + SIDE[k] * wide * 3, e.pole[1], e.pole[2]]; }
  }
  return P;
}
// amounts of lift / spread that clear a single frame
function need(P) {
  let up = 0, air = 0, wide = 0;
  for (let i = 0; i < 12; i++) {
    const f = faults(solve(apply(clone(P), up, air, wide)));
    if (f.body < .004 && f.ends < .006 && f.cross < .015) break;
    up += f.body + (i > 2 ? f.ends : 0); air += f.ends; if (f.cross >= .015) wide = Math.min(.2, wide + .025);
  }
  return [Math.min(up, .25), Math.min(air, .2), wide];
}
export function settle(pose) { const P = clone(pose); onMat(P); return apply(P, ...need(P)); }

function raw(a, b, t) {
  const P = blend(a, b, soft(t));
  for (const g of ['F', 'H']) {
    const moves = ['R', 'L'].map((k) => a[g][k].g > .5 && b[g][k].g > .5 && Math.hypot(a[g][k].p[0] - b[g][k].p[0], a[g][k].p[2] - b[g][k].p[2]) > .1);
    if (!(moves[0] && moves[1])) continue;      // both sides travel: step one after the other, never both in the air
    ['R', 'L'].forEach((k, i) => {
      const u = c01((t - i * .42) / .58), e = blend(a, b, soft(u))[g][k], d = Math.hypot(a[g][k].p[0] - b[g][k].p[0], a[g][k].p[2] - b[g][k].p[2]);
      e.lift = (a[g][k].lift || 0) * (1 - u) + (b[g][k].lift || 0) * u + Math.sin(Math.PI * u) * Math.min(.12, d * .3);
      P[g][k] = e;
    });
  }
  return P;
}
// A knee or elbow flips when its pole lines up with the limb. Limit how fast each joint may travel so no flip shows as a jump.
export function calm(S, key, t) {
  const prev = calm.last, now = { key, t, p: {} };
  for (const k of ['R', 'L']) for (const [g, mid, end, root, q1, q2] of [['F', 'knee', 'ankle', 'hip', 'qTh', 'qSh'], ['H', 'elbow', 'wrist', 'sh', 'qUA', 'qFA']]) {
    const L = S[g][k], id = g + k;
    const A = L[root], B = L[end], u = [0, 1, 2].map((i) => B[i] - A[i]), n = Math.hypot(...u) || 1e-6, d = u.map((v) => v / n);
    const h = [0, 1, 2].map((i) => L[mid][i] - A[i]), along = h.reduce((x, v, i) => x + v * d[i], 0);
    let side = h.map((v, i) => v - along * d[i]); const r = Math.hypot(...side);
    const was = prev && prev.key === key && Math.abs(prev.t - t) < .1 ? prev.p[id] : null;
    if (was && r > .004) {
      let dir = side.map((v) => v / r);
      const c = Math.max(-1, Math.min(1, dir.reduce((x, v, i) => x + v * was[i], 0))), ang = Math.acos(c), max = Math.abs(t - prev.t) * 14;
      if (ang > max && max > 0) {
        let w = was.map((v, i) => v - d[i] * was.reduce((x, y, j) => x + y * d[j], 0)); const wl = Math.hypot(...w) || 1; w = w.map((v) => v / wl);
        let x = [d[1] * w[2] - d[2] * w[1], d[2] * w[0] - d[0] * w[2], d[0] * w[1] - d[1] * w[0]];
        if (x.reduce((y, v, i) => y + v * dir[i], 0) < 0) x = x.map((v) => -v);
        dir = w.map((v, i) => v * Math.cos(max) + x[i] * Math.sin(max));
        side = dir.map((v) => v * r);
        const m = [0, 1, 2].map((i) => A[i] + along * d[i] + side[i]);
        L[q1] = boneQ(A, m, side, g === 'H'); L[q2] = boneQ(m, B, side, g === 'H'); L[mid] = m;
      }
      now.p[id] = dir;
    } else now.p[id] = r > .004 ? side.map((v) => v / r) : was;
  }
  calm.last = now;
  return S;
}

const N = 20, cache = new Map();
export function between(a, b, t, key) {
  if (t >= 1) return b;
  if (t <= 0) return a;
  let fix = cache.get(key);
  if (!fix) {
    const need_ = Array.from({ length: N + 1 }, (_, i) => (i === 0 || i === N ? [0, 0, 0] : need(raw(a, b, i / N))));
    fix = [0, 1, 2].map((j) => {       // spread each correction over its neighbours so it never pops
      let v = need_.map((n) => n[j]);
      for (let r = 0; r < 4; r++) v = v.map((x, i) => (i === 0 || i === N ? 0 : Math.max(x, (v[i - 1] + v[i + 1]) / 2)));
      return v;
    });
    cache.set(key, fix);
  }
  const x = t * N, i = Math.floor(x), f = x - i;
  const r = apply(raw(a, b, t), ...fix.map((v) => v[i] * (1 - f) + v[i + 1] * f));
  onMat(r);
  return r;
}
