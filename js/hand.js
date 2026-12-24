// Articulated hand: joint layout, hand shapes (mudras) and forward kinematics.
// Local frame of the RIGHT hand: origin = wrist joint, +z = toward fingers, +y = back of hand, +x = thumb side.
// The left hand is the mirror image (x -> -x).
import { Q, D2R, clamp } from './math.js';

export const HEEL = .019;            // palmar depth at the heel of the hand: wrist height above the floor
export const TIP_R = .0066;

export const FINGERS = [
  { cmc: [.013, 0, .020], mcp: [.026, 0, .088], len: [.037, .023, .018], r: [.0094, .0084, .0076, .0066], yaw: 9 },   // index
  { cmc: [.001, 0, .020], mcp: [.006, 0, .092], len: [.041, .027, .019], r: [.0096, .0086, .0078, .0067], yaw: 2 },   // middle
  { cmc: [-.011, 0, .020], mcp: [-.014, 0, .087], len: [.038, .025, .019], r: [.0090, .0081, .0073, .0064], yaw: -7 }, // ring
  { cmc: [-.021, 0, .020], mcp: [-.031, 0, .078], len: [.030, .019, .017], r: [.0081, .0072, .0066, .0058], yaw: -16 },// little
];
export const THUMB = { cmc: [.019, -.005, .026], len: [.038, .030, .025], r: [.0130, .0108, .0092, .0076], yaw: 46, step: 11 };

// shape = [metacarpal rise, proximal, middle, distal (absolute pitch, deg; + = toward back of hand),
//          spread, thumb yaw, thumb pitch, thumb curl, grounded 0..1]
export const SHAPES = {
  dome: [11, -26, -26, -14, 1.0, 46, -15, -3, 1],   // weight-bearing: pads, knuckles and heel share the load
  seed: [3, -18, -42, -62, .5, 20, -10, 0, 0],   // soft curl, even tone
  globe: [2, -14, -32, -46, .9, 44, -34, -8, 0],    // cupped around a ball
  rest: [0, -16, -34, -48, .6, 34, -18, -10, 0],    // relaxed, palm up
  soft: [3, -10, -16, -20, .9, 40, -12, -4, 1],     // palm down, resting on the floor
};

const dirOf = (yaw, pitch) => { const y = yaw * D2R, p = pitch * D2R; return [Math.sin(y) * Math.cos(p), Math.sin(p), Math.cos(y) * Math.cos(p)]; };
const add = (a, d, l) => [a[0] + d[0] * l, a[1] + d[1] * l, a[2] + d[2] * l];
const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const yawOf = (a, b) => Math.atan2(b[0] - a[0], b[2] - a[2]) / D2R;
const asinDeg = (v) => Math.asin(clamp(v, -.97, .97)) / D2R;

// joint positions for a shape. chains[f] = [cmc, mcp, pip, dip, tip]; chains[4] = thumb [cmc, mcp, ip, tip]
export function joints(sh) {
  const [m, p1, p2, p3, spread, ty, tm, tc, gnd] = sh;
  const floor = -HEEL + TIP_R;
  const chains = FINGERS.map((F) => {
    const metaL = dist(F.cmc, F.mcp), metaYaw = yawOf(F.cmc, F.mcp);
    const mcp = add(F.cmc, dirOf(metaYaw, m), metaL);
    let a = p1;
    if (gnd > 0) {
      const s = (floor - mcp[1] - F.len[1] * Math.sin(p2 * D2R) - F.len[2] * Math.sin(p3 * D2R)) / F.len[0];
      a = p1 + (asinDeg(s) - p1) * gnd;
    }
    const yaw = F.yaw * spread, c = [F.cmc.slice(), mcp];
    [a, p2, p3].forEach((p, i) => c.push(add(c[c.length - 1], dirOf(yaw, p), F.len[i])));
    return c;
  });
  const t = [THUMB.cmc.slice()];
  let pitch = [tm, tm + tc, tm + 2 * tc];
  if (gnd > 0) {   // lower the thumb until its pad reaches the floor
    const need = floor - THUMB.cmc[1];
    let lo = -70, hi = 20;
    for (let i = 0; i < 24; i++) { const mid = (lo + hi) / 2, y = THUMB.len.reduce((s, l, j) => s + l * Math.sin((mid + j * tc) * D2R), 0); if (y > need) hi = mid; else lo = mid; }
    pitch = pitch.map((p, j) => p + (lo + j * tc - p) * gnd);
  }
  pitch.forEach((p, j) => t.push(add(t[j], dirOf(ty - j * THUMB.step, p), THUMB.len[j])));
  chains.push(t);
  return chains;
}

// bind pose: flat hand, fingers slightly apart
export const BIND_SHAPE = [0, 0, 0, 0, 1.0, 46, -4, -2, 0];
export const BIND = joints(BIND_SHAPE);
export const BONES = (() => { const b = [{ f: -1, s: 0 }]; BIND.forEach((c, f) => { for (let s = 0; s < c.length - 1; s++) b.push({ f, s }); }); return b; })();
export const boneIndex = (f, s) => 1 + f * 4 + s;   // fingers: s 0..3, thumb (f=4): s 0..2

const angles = (a, b) => { const d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], l = Math.hypot(...d); return [Math.atan2(d[0], d[2]) / D2R, Math.asin(d[1] / l) / D2R]; };
const qOf = (yaw, pitch) => Q.mul(Q.axis([0, 1, 0], yaw * D2R), Q.axis([1, 0, 0], -pitch * D2R));
const conj = (q) => [-q[0], -q[1], -q[2], q[3]];

// per-bone rigid transforms {q, t} mapping bind space -> posed space
export function pose(sh) {
  const J = joints(sh);
  return BONES.map(({ f, s }) => {
    if (f < 0) return { q: [0, 0, 0, 1], t: [0, 0, 0] };
    const b0 = BIND[f][s], b1 = BIND[f][s + 1], a = J[f][s], c = J[f][s + 1];
    const q = Q.mul(qOf(...angles(a, c)), conj(qOf(...angles(b0, b1)))), r = Q.rot(q, b0);
    return { q, t: [a[0] - r[0], a[1] - r[1], a[2] - r[2]] };
  });
}

// points used to set the hand on the floor (palm down or palm up)
export function contactPts(sh, s) {
  const J = joints(sh), mx = s > 0 ? -1 : 1;   // s = world side (-1 right, +1 left)
  const pts = [[0, -HEEL, .022], [.024, -.017, .020], [-.024, -.017, .020], [0, .016, .012], [.022, .014, .06], [-.022, .014, .06]];
  J.forEach((c, f) => {
    const tip = c[c.length - 1], mcp = c[1];
    pts.push([tip[0], tip[1] - TIP_R, tip[2]], [tip[0], tip[1] + TIP_R, tip[2]]);
    if (f < 4) pts.push([mcp[0], mcp[1] + .011, mcp[2]], [mcp[0], mcp[1] - .011, mcp[2]]);
  });
  return pts.map((p) => [p[0] * mx, p[1], p[2]]);
}
