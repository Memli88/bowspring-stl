// Minimal vec / quat / mat4 helpers (no dependencies)
export const D2R = Math.PI / 180;
export const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
export const V = {
  add: (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]],
  sub: (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]],
  scale: (a, s) => [a[0] * s, a[1] * s, a[2] * s],
  madd: (a, b, s) => [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s],
  dot: (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2],
  cross: (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]],
  len: (a) => Math.hypot(a[0], a[1], a[2]),
  norm: (a) => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; },
  lerp: (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t],
  dist: (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]),
};
export const Q = {
  id: () => [0, 0, 0, 1],
  axis(ax, ang) { const s = Math.sin(ang / 2); return [ax[0] * s, ax[1] * s, ax[2] * s, Math.cos(ang / 2)]; },
  mul(a, b) {
    return [
      a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
      a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
      a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
      a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]];
  },
  rot(q, v) {
    const u = [q[0], q[1], q[2]], w = q[3];
    const c1 = V.cross(u, v);
    const t = [c1[0] + w * v[0], c1[1] + w * v[1], c1[2] + w * v[2]];
    const c2 = V.cross(u, t);
    return [v[0] + 2 * c2[0], v[1] + 2 * c2[1], v[2] + 2 * c2[2]];
  },
  // angles in degrees: R = Ry(yaw) * Rx(pitch) * Rz(roll)
  eul(yaw, pitch, roll) {
    const qy = Q.axis([0, 1, 0], yaw * D2R), qx = Q.axis([1, 0, 0], pitch * D2R), qz = Q.axis([0, 0, 1], roll * D2R);
    return Q.mul(qy, Q.mul(qx, qz));
  },
  // joint rotation: Rx(pitch) * Rz(roll) * Ry(yaw)
  xzy(pitch, roll, yaw) {
    const qy = Q.axis([0, 1, 0], yaw * D2R), qx = Q.axis([1, 0, 0], pitch * D2R), qz = Q.axis([0, 0, 1], roll * D2R);
    return Q.mul(qx, Q.mul(qz, qy));
  },
  fromBasis(x, y, z) {
    const m00 = x[0], m01 = y[0], m02 = z[0], m10 = x[1], m11 = y[1], m12 = z[1], m20 = x[2], m21 = y[2], m22 = z[2];
    const tr = m00 + m11 + m22; let q;
    if (tr > 0) { const s = Math.sqrt(tr + 1) * 2; q = [(m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25 * s]; }
    else if (m00 > m11 && m00 > m22) { const s = Math.sqrt(1 + m00 - m11 - m22) * 2; q = [0.25 * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s]; }
    else if (m11 > m22) { const s = Math.sqrt(1 + m11 - m00 - m22) * 2; q = [(m01 + m10) / s, 0.25 * s, (m12 + m21) / s, (m02 - m20) / s]; }
    else { const s = Math.sqrt(1 + m22 - m00 - m11) * 2; q = [(m02 + m20) / s, (m12 + m21) / s, 0.25 * s, (m10 - m01) / s]; }
    const l = Math.hypot(q[0], q[1], q[2], q[3]); return [q[0] / l, q[1] / l, q[2] / l, q[3] / l];
  },
  slerp(a, b, t) {
    let d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    let bb = b; if (d < 0) { d = -d; bb = [-b[0], -b[1], -b[2], -b[3]]; }
    let s0, s1;
    if (d > 0.9995) { s0 = 1 - t; s1 = t; }
    else { const th = Math.acos(d), sn = Math.sin(th); s0 = Math.sin((1 - t) * th) / sn; s1 = Math.sin(t * th) / sn; }
    const r = [a[0] * s0 + bb[0] * s1, a[1] * s0 + bb[1] * s1, a[2] * s0 + bb[2] * s1, a[3] * s0 + bb[3] * s1];
    const l = Math.hypot(r[0], r[1], r[2], r[3]); return [r[0] / l, r[1] / l, r[2] / l, r[3] / l];
  },
};
// mat4: column-major Float32Array(16)
export const M = {
  ident() { const m = new Float32Array(16); m[0] = m[5] = m[10] = m[15] = 1; return m; },
  perspective(fovy, asp, n, f) {
    const t = 1 / Math.tan(fovy / 2), m = new Float32Array(16);
    m[0] = t / asp; m[5] = t; m[10] = (f + n) / (n - f); m[11] = -1; m[14] = 2 * f * n / (n - f); return m;
  },
  lookAt(e, c, up) {
    const z = V.norm(V.sub(e, c)), x = V.norm(V.cross(up, z)), y = V.cross(z, x), m = new Float32Array(16);
    m[0] = x[0]; m[1] = y[0]; m[2] = z[0]; m[4] = x[1]; m[5] = y[1]; m[6] = z[1]; m[8] = x[2]; m[9] = y[2]; m[10] = z[2];
    m[12] = -V.dot(x, e); m[13] = -V.dot(y, e); m[14] = -V.dot(z, e); m[15] = 1; return m;
  },
  mul(a, b, out) {
    out = out || new Float32Array(16);
    for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
      out[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
    }
    return out;
  },
  fromQTS(q, t, s, out) {
    out = out || new Float32Array(16); s = s || [1, 1, 1];
    const x = Q.rot(q, [1, 0, 0]), y = Q.rot(q, [0, 1, 0]), z = Q.rot(q, [0, 0, 1]);
    out[0] = x[0] * s[0]; out[1] = x[1] * s[0]; out[2] = x[2] * s[0]; out[3] = 0;
    out[4] = y[0] * s[1]; out[5] = y[1] * s[1]; out[6] = y[2] * s[1]; out[7] = 0;
    out[8] = z[0] * s[2]; out[9] = z[1] * s[2]; out[10] = z[2] * s[2]; out[11] = 0;
    out[12] = t[0]; out[13] = t[1]; out[14] = t[2]; out[15] = 1; return out;
  },
  normalMat(q, s, out) {
    out = out || new Float32Array(9); s = s || [1, 1, 1];
    const x = Q.rot(q, [1 / s[0], 0, 0]), y = Q.rot(q, [0, 1 / s[1], 0]), z = Q.rot(q, [0, 0, 1 / s[2]]);
    out.set([x[0], x[1], x[2], y[0], y[1], y[2], z[0], z[1], z[2]]); return out;
  },
};
