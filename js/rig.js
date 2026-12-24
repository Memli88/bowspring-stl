// Skeleton rig for the skinned figure: bind pose + per-bone rigid transforms (as dual quaternions).
import { V, Q, D2R } from './math.js';
import { solve } from './skeleton.js';
import { SHAPES } from './hand.js';

export const BONES = [
  'pelvis', 's0', 's1', 's2', 's3', 'neck', 'head', 'clavR', 'clavL',
  'uaR', 'faR', 'twR', 'uaL', 'faL', 'twL',
  'thR', 'snR', 'ftR', 'thL', 'snL', 'ftL', 'handR', 'handL',
  'hipR', 'hipL', 'kneeR', 'kneeL', 'elbR', 'elbL', 'shoR', 'shoL',
];
export const B = Object.fromEntries(BONES.map((n, i) => [n, i]));

const bindArm = (s) => ({ g: 0, p: [0, 0, 0], o: [0, 0, 0], dir: [s * Math.sin(55 * D2R), -Math.cos(55 * D2R), 0], cf: 0, ext: .999, pole: [0, 0, -1], palm: [0, 0, 1], wr: 0, sh: SHAPES.seed, lift: 0, maxExt: .999 });
const bindLeg = (s) => ({ g: 0, p: [0, 0, 0], o: [0, 0, 0], dir: [s * .14, -.99, 0], cf: 0, ext: .9999, pole: [0, 0, 1], pf: 0, te: 0, lift: 0 });
export const BIND_POSE = {
  pel: [0, .914, 0], pq: [0, 0, 0, 1], sp: new Array(18).fill(0), wing: [0, 0],
  H: { R: bindArm(-1), L: bindArm(1) }, F: { R: bindLeg(-1), L: bindLeg(1) },
};

const conj = (q) => [-q[0], -q[1], -q[2], q[3]];
function clavQ(a, b, up) {
  const x = V.norm(V.sub(b, a)), y = V.norm(V.sub(up, V.scale(x, V.dot(up, x))));
  return Q.fromBasis(x, y, V.cross(x, y));
}

// absolute joint position + orientation of every primary bone for a solved pose
export function frames(S) {
  const F = new Array(23), set = (n, p, q) => { F[B[n]] = { p, q }; };
  set('pelvis', S.O, S.qp);
  ['s0', 's1', 's2', 's3', 'neck'].forEach((n, i) => set(n, S.sj[i], S.sq[i]));
  set('head', S.sj[5], S.sq[5]);
  const up = Q.rot(S.sq[3], [0, 1, 0]);
  for (const k of ['R', 'L']) {
    const h = S.H[k], f = S.F[k];
    set('clav' + k, h.cl, clavQ(h.cl, h.sh, up));
    set('ua' + k, h.sh, h.qUA); set('fa' + k, h.elbow, h.qFA); set('tw' + k, h.elbow, h.qFA); set('hand' + k, h.wrist, h.qHand);
    set('th' + k, f.hip, f.qTh); set('sn' + k, f.knee, f.qSh); set('ft' + k, f.ankle, f.qFoot);
  }
  return F;
}

let BIND = null;
export function bind() {
  if (!BIND) { const S = solve(BIND_POSE); BIND = { S, F: frames(S) }; }
  return BIND;
}

// dual quaternions (8 floats per bone) taking bind-space points to the current pose
export function boneDQ(S, out = new Float32Array(BONES.length * 8)) {
  const { F: F0, S: S0 } = bind(), F = frames(S), D = [], T = [];
  const rigid = (i, q, pNow, pBind) => { D[i] = q; T[i] = V.sub(pNow, Q.rot(q, pBind)); };
  for (let i = 0; i < 23; i++) rigid(i, Q.mul(F[i].q, conj(F0[i].q)), F[i].p, F0[i].p);
  // forearm twist: share pronation / supination between elbow and wrist
  for (const k of ['R', 'L']) {
    const fa = B['fa' + k], tw = B['tw' + k], h = S.H[k];
    const axis = V.norm(V.sub(h.wrist, h.elbow)), flat = (v) => V.norm(V.sub(v, V.scale(axis, V.dot(v, axis))));
    const want = flat(Q.rot(h.qHand, [1, 0, 0])), have = flat(Q.rot(D[fa], Q.rot(S0.H[k].qHand, [1, 0, 0])));
    let ang = Math.atan2(V.dot(V.cross(have, want), axis), V.dot(have, want));
    const mid = (k === 'R' ? 1 : -1) * Math.PI / 2;           // pronated half of the range
    while (ang - mid > Math.PI) ang -= 2 * Math.PI; while (ang - mid < -Math.PI) ang += 2 * Math.PI;
    rigid(tw, Q.mul(Q.axis(axis, ang * .85), D[fa]), F[tw].p, F0[tw].p);
  }
  // half-way helper joints keep volume at deeply bent joints
  const half = (name, a, b, joint) => {
    const i = B[name], q = Q.slerp(D[B[a]], D[B[b]], .5);
    rigid(i, q, F[B[joint]].p, F0[B[joint]].p);
  };
  for (const k of ['R', 'L']) {
    half('hip' + k, 'pelvis', 'th' + k, 'th' + k); half('knee' + k, 'th' + k, 'sn' + k, 'sn' + k);
    half('elb' + k, 'ua' + k, 'fa' + k, 'fa' + k); half('sho' + k, 'clav' + k, 'ua' + k, 'ua' + k);
  }
  for (let i = 0; i < BONES.length; i++) {
    const r = D[i], t = T[i], o = i * 8;
    out[o] = r[0]; out[o + 1] = r[1]; out[o + 2] = r[2]; out[o + 3] = r[3];
    out[o + 4] = .5 * (t[0] * r[3] + t[1] * r[2] - t[2] * r[1]);
    out[o + 5] = .5 * (-t[0] * r[2] + t[1] * r[3] + t[2] * r[0]);
    out[o + 6] = .5 * (t[0] * r[1] - t[1] * r[0] + t[2] * r[3]);
    out[o + 7] = -.5 * (t[0] * r[0] + t[1] * r[1] + t[2] * r[2]);
  }
  return out;
}

// dual-quaternion skinning of a whole mesh. swell: per-vertex outward offset weight (breathing)
export function skin(dq, pos, nor, bi, bw, outPos, outNor, swell, amount = 0) {
  const n = pos.length / 3;
  for (let v = 0; v < n; v++) {
    let rx = 0, ry = 0, rz = 0, rw = 0, dx = 0, dy = 0, dz = 0, dw = 0, ref = bi[v * 4] * 8;
    for (let j = 0; j < 4; j++) {
      let w = bw[v * 4 + j]; if (!w) continue;
      const o = bi[v * 4 + j] * 8;
      if (dq[o] * dq[ref] + dq[o + 1] * dq[ref + 1] + dq[o + 2] * dq[ref + 2] + dq[o + 3] * dq[ref + 3] < 0) w = -w;
      rx += w * dq[o]; ry += w * dq[o + 1]; rz += w * dq[o + 2]; rw += w * dq[o + 3];
      dx += w * dq[o + 4]; dy += w * dq[o + 5]; dz += w * dq[o + 6]; dw += w * dq[o + 7];
    }
    const il = 1 / Math.sqrt(rx * rx + ry * ry + rz * rz + rw * rw);
    rx *= il; ry *= il; rz *= il; rw *= il; dx *= il; dy *= il; dz *= il; dw *= il;
    const i = v * 3, nx = nor[i], ny = nor[i + 1], nz = nor[i + 2], g = swell ? swell[v] * amount : 0;
    const px = pos[i] + nx * g, py = pos[i + 1] + ny * g, pz = pos[i + 2] + nz * g;
    let cx = ry * pz - rz * py + rw * px, cy = rz * px - rx * pz + rw * py, cz = rx * py - ry * px + rw * pz;
    outPos[i] = px + 2 * (ry * cz - rz * cy) + 2 * (rw * dx - dw * rx + ry * dz - rz * dy);
    outPos[i + 1] = py + 2 * (rz * cx - rx * cz) + 2 * (rw * dy - dw * ry + rz * dx - rx * dz);
    outPos[i + 2] = pz + 2 * (rx * cy - ry * cx) + 2 * (rw * dz - dw * rz + rx * dy - ry * dx);
    cx = ry * nz - rz * ny + rw * nx; cy = rz * nx - rx * nz + rw * ny; cz = rx * ny - ry * nx + rw * nz;
    outNor[i] = nx + 2 * (ry * cz - rz * cy); outNor[i + 1] = ny + 2 * (rz * cx - rx * cz); outNor[i + 2] = nz + 2 * (rx * cy - ry * cx);
  }
}
