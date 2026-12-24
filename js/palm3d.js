// 3D close-up of the right palm / sole: muscles painted on the real mesh, Taco (left) beside Hero (right).
import { Q, M, D2R, clamp } from './math.js';
import { skin } from './rig.js';
import { pose as handPose } from './hand.js';
import { toDQ, toeDQ, Figure } from './figure.js';

// capsule on the bind-pose palm/sole: [x0, z0, x1, z1, radius, tacoLevel, heroLevel]  (+x = thumb / big toe)
const PAINT = {
  hand: [
    ...[[.026, .088], [.006, .092], [-.014, .087], [-.031, .078]].flatMap(([x, z]) => [[0, .004, x, z, .0028, 2, 1], [x, z, x * 1.25, z + .068, .0042, 2, 1]]),
    [.022, .012, .046, .05, .012, 2, 1], [.006, .064, .036, .052, .008, 2, 0], [-.024, .012, -.033, .062, .01, 2, 1],
    [.014, .052, .017, .082, .0034, 1, 2], [-.003, .052, -.004, .084, .0034, 1, 2], [-.019, .05, -.023, .078, .0034, 1, 2],
    [.01, .048, .03, .084, .0045, 0, 2], [.003, .05, .01, .09, .0045, 0, 2], [-.006, .05, -.01, .086, .0045, 0, 2], [-.015, .048, -.027, .076, .0045, 0, 2],
  ],
  foot: [
    ...[[.025, .17], [.004, .165], [-.012, .156], [-.026, .145], [-.038, .13]].map(([x, z]) => [0, -.045, x, z, .0028, 2, 1]),
    [.002, -.035, -.002, .025, .015, 0, 1], [0, -.035, -.006, .095, .01, 2, 1], [.014, -.04, .029, .105, .009, 0, 2], [-.014, -.04, -.035, .095, .008, 1, 1],
    [.016, .07, .025, .125, .008, 1, 2], [-.004, .05, .02, .112, .0055, 1, 2], [-.028, .112, .016, .122, .0045, 1, 2], [-.032, .06, -.036, .108, .005, 1, 1],
  ],
};
const COL = [[.55, .29, .34], [.90, .25, .23], [1, .58, .12]];
const g2 = (x, z, cx, cz, sx, sz) => Math.exp(-(((x - cx) / sx) ** 2) - ((z - cz) / sz) ** 2);

function normals(pos, idx) {
  const n = new Float32Array(pos.length);
  for (let i = 0; i < idx.length; i += 3) {
    const [a, b, c] = [idx[i] * 3, idx[i + 1] * 3, idx[i + 2] * 3];
    const u = [0, 1, 2].map((k) => pos[b + k] - pos[a + k]), v = [0, 1, 2].map((k) => pos[c + k] - pos[a + k]);
    const f = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    for (const j of [a, b, c]) for (let k = 0; k < 3; k++) n[j + k] += f[k];
  }
  for (let i = 0; i < n.length; i += 3) { const l = Math.hypot(n[i], n[i + 1], n[i + 2]) || 1; n[i] /= l; n[i + 1] /= l; n[i + 2] /= l; }
  return n;
}

function build(g, part, hero) {
  const hand = part === 'hand', pos = g.pos.slice(), nor = g.nor.slice(), col = g.col.slice();
  const dq = hand ? toDQ(handPose(hero ? [3, -8, -12, -8, .9, 40, -14, -6, 0] : [12, -48, -62, -45, .25, 24, -30, -18, 0])) : toeDQ(hero ? 8 : -38);
  skin(dq, g.pos, g.nor, g.bi, g.bw, pos, nor);
  for (let i = 0; i < pos.length; i += 3) {
    const x = g.pos[i], y = g.pos[i + 1], z = g.pos[i + 2], under = g.nor[i + 1] < -.2 && (hand || y < -.025);
    if (hand) {
      if (hero) {   // hollow centre, raised mounds
        pos[i + 1] += .011 * g2(x, z, 0, .048, .022, .03);
        if (under) pos[i + 1] -= .004 * (g2(x, z, .032, .03, .014, .022) + g2(x, z, -.03, .035, .011, .03) + g2(x, z, -.002, .086, .034, .009));
      } else if (z < .11) pos[i + 1] -= 9 * Math.min(Math.abs(x), .045) ** 2;   // the whole palm folds into a C
    } else if (hero) {   // lifted arch, higher on the inner side
      pos[i + 1] += .017 * Math.exp(-(((z - .04) / .042) ** 2)) * (.45 + .55 * clamp((x + .03) / .06, 0, 1)) * clamp((-.02 - y) / .04, 0, 1);
    } else pos[i + 1] -= 1.7 * (z - .055) ** 2;   // heel and ball draw toward each other
    if (!under) continue;
    for (const [x0, z0, x1, z1, r, t, h] of PAINT[part]) {
      const dx = x1 - x0, dz = z1 - z0, u = clamp(((x - x0) * dx + (z - z0) * dz) / (dx * dx + dz * dz), 0, 1);
      const d = Math.hypot(x - x0 - u * dx, z - z0 - u * dz), w = r * (.55 + .45 * Math.sin(Math.PI * (.12 + .76 * u)));
      if (d > w) continue;
      const k = (d > w * .78 ? .55 : .86 + .14 * Math.cos((x * dz - z * dx) / Math.hypot(dx, dz) * 1500));   // fibres and border
      for (let j = 0; j < 3; j++) col[i + j] = COL[hero ? h : t][j] * k;
    }
  }
  return { pos, nor: normals(pos, g.idx), col, idx: g.idx };
}

const cache = {};
export function closeItems(fig, part, yaw, pit) {
  if (!fig.G) return [];
  const list = cache[part] || (cache[part] = [false, true].map((hero) => ({
    mesh: fig.R.mesh(build(fig.G[part], part, hero)), model: M.ident(), nm: new Float32Array(9),
    color: [1, 1, 1], vcol: true, spec: .15, shin: 24, wrap: .45, rim: .2, rimCol: [.7, .85, 1],
  })));
  const q = Q.mul(Q.axis([0, 1, 0], -yaw * D2R), Q.mul(Q.axis([1, 0, 0], pit * D2R), Q.axis([1, 0, 0], -Math.PI / 2)));
  const c = part === 'hand' ? [.008, 0, .065] : [0, -.03, .058], r = Q.rot(q, c);
  list.forEach((it, i) => Figure.place(it, [(i ? .11 : -.11) - r[0], 1 - r[1], -r[2]], q, [1, 1, 1]));
  return list;
}
