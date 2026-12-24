// Writes the bind-pose joint positions used by bake_figure.py (run: node tools/export-rig.mjs > tools/bind.json)
import { bind } from '../js/rig.js';
import { BIND, FINGERS, THUMB } from '../js/hand.js';
const { S } = bind();
const out = { O: S.O, sj: S.sj, head: S.head, hand: { joints: BIND, r: [...FINGERS.map((F) => F.r), THUMB.r] } };
for (const k of ['R', 'L']) out[k] = { cl: S.H[k].cl, sh: S.H[k].sh, elbow: S.H[k].elbow, wrist: S.H[k].wrist, hip: S.F[k].hip, knee: S.F[k].knee, ankle: S.F[k].ankle, qHand: S.H[k].qHand };
console.log(JSON.stringify(out));
